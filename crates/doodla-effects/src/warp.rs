//! Resampling a layer under a coordinate mapping, shared by every distortion.
//!
//! A warp is an inverse map: for each output pixel, the position in the source it
//! takes its color from. The sampler is sharp when magnifying (Catmull-Rom bicubic)
//! and does not alias when minifying: the map's local Jacobian gives each output
//! pixel's footprint in the source, which is filtered by trilinear lookups in a
//! prefiltered pyramid, with up to sixteen lookups spread along the long axis of an
//! anisotropic footprint (so a strip squeezed along one axis is not blurred along
//! the other). Jacobians are taken from one-sided differences, choosing
//! the smaller side, so seams in a map (kaleidoscope folds, wrap-around) stay sharp.
//!
// TODO(consolidate): the pyramid sampler is general and could live in doodla-core.

use doodla_core::Layer;
use doodla_core::{color, par};

/// What lies beyond the source's edges when a warp samples outside it.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Edges {
    /// Nothing: transparent.
    #[default]
    Transparent,
    /// The edge pixels repeat outward.
    Extend,
    /// The image repeats (for tiles).
    Wrap,
    /// The image repeats, mirrored, so there is no seam.
    Mirror,
}

impl Edges {
    /// Names used by ops.
    pub const NAMES: [&'static str; 4] = ["transparent", "extend", "wrap", "mirror"];

    /// Looks up an edge mode by name (unknown names give `Transparent`).
    pub fn from_name(name: &str) -> Self {
        match name {
            "extend" => Edges::Extend,
            "wrap" => Edges::Wrap,
            "mirror" => Edges::Mirror,
            _ => Edges::Transparent,
        }
    }

    /// Maps an index that may be outside `0..n` to a valid one, or `None` for nothing.
    #[inline]
    pub fn index(self, i: isize, n: usize) -> Option<usize> {
        let ni = n as isize;
        if (0..ni).contains(&i) {
            return Some(i as usize);
        }
        match self {
            Edges::Transparent => None,
            Edges::Extend => Some(i.clamp(0, ni - 1) as usize),
            Edges::Wrap => Some(i.rem_euclid(ni) as usize),
            Edges::Mirror => {
                let m = i.rem_euclid(2 * ni);
                Some(if m >= ni { 2 * ni - 1 - m } else { m } as usize)
            }
        }
    }
}

/// One level of the pyramid: premultiplied RGBA.
struct Level {
    w: usize,
    h: usize,
    data: Vec<f32>,
}

/// Most lookups spread along an anisotropic footprint.
const MAX_ANISO: f32 = 16.0;

/// A source image prepared for filtered lookups at any scale.
pub struct Sampler {
    levels: Vec<Level>,
    ex: Edges,
    ey: Edges,
    /// Pixels of padding before level 0's first column and row in the coarser levels,
    /// so their texels line up with the document's pixel lattice.
    phase: (f32, f32),
}

/// Plain bicubic up to this much (isotropic) shrinking: sharper than any prefilter,
/// and the aliasing it allows is negligible.
const BICUBIC_UP_TO: f32 = 1.25;

/// How a footprint with axes `major >= minor` (pixels) is filtered: the number of
/// lookups spread along the major axis and the footprint width of each lookup, or
/// `None` for one plain bicubic lookup. The warp counts pyramid levels with the same
/// rule the sampler uses, so a region render filters every pixel as the full one does.
#[inline]
fn footprint_plan(major: f32, minor: f32) -> Option<(f32, f32)> {
    let minor = minor.max(1.0);
    let ratio = major / minor;
    let n = if ratio <= 1.4 { 1.0 } else { ratio.round().clamp(2.0, MAX_ANISO) };
    let width = (major / n).max(minor);
    (n > 1.0 || width > BICUBIC_UP_TO).then_some((n, width))
}

#[inline]
fn catmull_rom(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [0.5 * (-t3 + 2.0 * t2 - t), 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0), 0.5 * (-3.0 * t3 + 4.0 * t2 + t), 0.5 * (t3 - t2)]
}

impl Sampler {
    /// A sampler over `data` (`w x h` premultiplied RGBA) with `levels` pyramid levels
    /// in total (at least 1).
    pub fn new(data: Vec<f32>, w: usize, h: usize, ex: Edges, ey: Edges, levels: usize) -> Self {
        Self::with_phase(data, w, h, ex, ey, levels, (0, 0))
    }

    /// Like [`Sampler::new`], with the coarser levels built as if `phase` more pixels
    /// (filled by the edge modes) came before the first column and row. A phase of the
    /// layer's document pixel modulo the coarsest texel size makes every level's texels
    /// line up with the document, so a region render filters exactly like a full one.
    pub fn with_phase(
        data: Vec<f32>,
        w: usize,
        h: usize,
        ex: Edges,
        ey: Edges,
        levels: usize,
        phase: (usize, usize),
    ) -> Self {
        let mut s = Self { levels: vec![Level { w, h, data }], ex, ey, phase: (phase.0 as f32, phase.1 as f32) };
        if levels <= 1 || w == 0 || h == 0 {
            return s;
        }
        let first = if phase == (0, 0) {
            s.downsample(&s.levels[0])
        } else {
            let (px, py) = phase;
            let (pw, ph) = (w + px, h + py);
            let l0 = &s.levels[0];
            let mut padded = vec![0.0f32; pw * ph * 4];
            par::rows_mut(&mut padded, pw * 4, |j, row| {
                for i in 0..pw {
                    let p = s.fetch(l0, i as isize - px as isize, j as isize - py as isize);
                    row[i * 4..i * 4 + 4].copy_from_slice(&p);
                }
            });
            s.downsample(&Level { w: pw, h: ph, data: padded })
        };
        s.levels.push(first);
        while s.levels.len() < levels {
            let last = s.levels.last().unwrap();
            if last.w <= 1 && last.h <= 1 {
                break;
            }
            let next = s.downsample(last);
            s.levels.push(next);
        }
        s
    }

    /// Halves a level with a fast single-pass 2x2 box filter.
    fn downsample(&self, l: &Level) -> Level {
        let (w, h) = (l.w, l.h);
        let (w2, h2) = (w.div_ceil(2), h.div_ceil(2));
        let mut out = vec![0.0f32; w2 * h2 * 4];
        par::rows_mut(&mut out, w2 * 4, |y, row| {
            let y0 = 2 * y;
            let y1 = (y0 + 1).min(h - 1);
            let r0 = &l.data[y0 * w * 4..(y0 + 1) * w * 4];
            let r1 = &l.data[y1 * w * 4..(y1 + 1) * w * 4];
            let even_w = w / 2;
            for x in 0..even_w {
                let i0 = (2 * x) * 4;
                let i1 = i0 + 4;
                let o = &mut row[x * 4..x * 4 + 4];
                o[0] = 0.25 * (r0[i0] + r0[i1] + r1[i0] + r1[i1]);
                o[1] = 0.25 * (r0[i0 + 1] + r0[i1 + 1] + r1[i0 + 1] + r1[i1 + 1]);
                o[2] = 0.25 * (r0[i0 + 2] + r0[i1 + 2] + r1[i0 + 2] + r1[i1 + 2]);
                o[3] = 0.25 * (r0[i0 + 3] + r0[i1 + 3] + r1[i0 + 3] + r1[i1 + 3]);
            }
            if even_w < w2 {
                let i0 = (w - 1) * 4;
                let o = &mut row[even_w * 4..even_w * 4 + 4];
                for c in 0..4 {
                    o[c] = 0.5 * (r0[i0 + c] + r1[i0 + c]);
                }
            }
        });
        Level { w: w2, h: h2, data: out }
    }

    /// `v` brought into `0..n` for the repeating edge modes; unchanged otherwise.
    #[inline]
    fn fold(e: Edges, v: f32, n: f32) -> f32 {
        match e {
            Edges::Wrap => v.rem_euclid(n),
            Edges::Mirror => {
                let m = v.rem_euclid(2.0 * n);
                if m >= n { 2.0 * n - m } else { m }
            }
            _ => v,
        }
    }

    /// Width and height of the full-resolution source.
    pub fn size(&self) -> (usize, usize) {
        (self.levels[0].w, self.levels[0].h)
    }

    #[inline]
    fn fetch(&self, l: &Level, i: isize, j: isize) -> [f32; 4] {
        match (self.ex.index(i, l.w), self.ey.index(j, l.h)) {
            (Some(i), Some(j)) => {
                let k = (j * l.w + i) * 4;
                [l.data[k], l.data[k + 1], l.data[k + 2], l.data[k + 3]]
            }
            _ => [0.0; 4],
        }
    }

    /// Bilinear lookup in pyramid level `lvl` at full-resolution pixel coordinates
    /// (pixel centers at `i + 0.5`).
    #[inline]
    pub fn bilinear(&self, lvl: usize, x: f32, y: f32) -> [f32; 4] {
        let lvl = lvl.min(self.levels.len() - 1);
        let l = &self.levels[lvl];
        let s = 1.0 / (1u32 << lvl) as f32;
        // Coarser levels of an odd-sized image have a padded last texel, so their own
        // width is not the image's period: wrap and mirror at full resolution first.
        let (x, y) = if lvl > 0 {
            let (w0, h0) = (self.levels[0].w as f32, self.levels[0].h as f32);
            (Self::fold(self.ex, x, w0) + self.phase.0, Self::fold(self.ey, y, h0) + self.phase.1)
        } else {
            (x, y)
        };
        let gx = x * s - 0.5;
        let gy = y * s - 0.5;
        let x0 = gx.floor();
        let y0 = gy.floor();
        let (tx, ty) = (gx - x0, gy - y0);
        let (i, j) = (x0 as isize, y0 as isize);
        if i >= 0 && j >= 0 && ((i + 1) as usize) < l.w && ((j + 1) as usize) < l.h {
            let k = (j as usize * l.w + i as usize) * 4;
            let k2 = k + l.w * 4;
            let d = &l.data;
            let mut o = [0.0; 4];
            for c in 0..4 {
                let a = d[k + c] + (d[k + 4 + c] - d[k + c]) * tx;
                let b = d[k2 + c] + (d[k2 + 4 + c] - d[k2 + c]) * tx;
                o[c] = a + (b - a) * ty;
            }
            return o;
        }
        let p00 = self.fetch(l, i, j);
        let p10 = self.fetch(l, i + 1, j);
        let p01 = self.fetch(l, i, j + 1);
        let p11 = self.fetch(l, i + 1, j + 1);
        let mut o = [0.0; 4];
        for c in 0..4 {
            let a = p00[c] + (p10[c] - p00[c]) * tx;
            let b = p01[c] + (p11[c] - p01[c]) * tx;
            o[c] = a + (b - a) * ty;
        }
        o
    }

    /// Catmull-Rom bicubic lookup at full resolution.
    #[inline]
    pub fn bicubic(&self, x: f32, y: f32) -> [f32; 4] {
        let l = &self.levels[0];
        let gx = x - 0.5;
        let gy = y - 0.5;
        let x0 = gx.floor();
        let y0 = gy.floor();
        let wx = catmull_rom(gx - x0);
        let wy = catmull_rom(gy - y0);
        let (i, j) = (x0 as isize, y0 as isize);
        let mut o = [0.0f32; 4];
        if i >= 1 && j >= 1 && ((i + 2) as usize) < l.w && ((j + 2) as usize) < l.h {
            for (dj, wyj) in wy.iter().enumerate() {
                let base = ((j as usize + dj - 1) * l.w + i as usize - 1) * 4;
                let r = &l.data[base..base + 16];
                for c in 0..4 {
                    let v = wx[0] * r[c] + wx[1] * r[4 + c] + wx[2] * r[8 + c] + wx[3] * r[12 + c];
                    o[c] += wyj * v;
                }
            }
            return o;
        }
        for (dj, wyj) in wy.iter().enumerate() {
            let mut row = [0.0f32; 4];
            for (di, wxi) in wx.iter().enumerate() {
                let p = self.fetch(l, i + di as isize - 1, j + dj as isize - 1);
                for c in 0..4 {
                    row[c] += wxi * p[c];
                }
            }
            for c in 0..4 {
                o[c] += wyj * row[c];
            }
        }
        o
    }

    /// A lookup filtered to a footprint `2^lod` pixels wide: bicubic at `lod <= 0`,
    /// trilinear above, blended continuously.
    #[inline]
    pub fn at_lod(&self, x: f32, y: f32, lod: f32) -> [f32; 4] {
        if lod <= 0.0 || self.levels.len() == 1 {
            return self.bicubic(x, y);
        }
        let top = (self.levels.len() - 1) as f32;
        let lod = lod.min(top);
        let l0 = lod.floor() as usize;
        let f = lod - l0 as f32;
        let a = if l0 == 0 { self.bicubic(x, y) } else { self.bilinear(l0, x, y) };
        if f <= 1e-4 || l0 + 1 >= self.levels.len() {
            return a;
        }
        let b = self.bilinear(l0 + 1, x, y);
        [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f, a[3] + (b[3] - a[3]) * f]
    }

    /// A lookup filtered over the footprint of one output pixel whose edges map to the
    /// source vectors `(ax, ay)` and `(bx, by)`.
    #[inline]
    pub fn footprint(&self, x: f32, y: f32, ax: f32, ay: f32, bx: f32, by: f32) -> [f32; 4] {
        let la = ax * ax + ay * ay;
        let lb = bx * bx + by * by;
        let (major2, minor2, dx, dy) = if la >= lb { (la, lb, ax, ay) } else { (lb, la, bx, by) };
        let Some((n, width)) = footprint_plan(major2.sqrt(), minor2.sqrt()).filter(|_| self.levels.len() > 1) else {
            return self.bicubic(x, y);
        };
        let lod = width.log2();
        if n <= 1.0 {
            return self.at_lod(x, y, lod);
        }
        let k = n as usize;
        let top = (self.levels.len() - 1) as f32;
        let lod = lod.clamp(0.0, top);
        let l0 = lod.floor() as usize;
        let f = lod - l0 as f32;
        let mut acc = [0.0f32; 4];
        if f <= 1e-4 || l0 + 1 >= self.levels.len() {
            for s in 0..k {
                let t = (s as f32 + 0.5) / n - 0.5;
                let p = self.bilinear(l0, x + dx * t, y + dy * t);
                for c in 0..4 {
                    acc[c] += p[c];
                }
            }
        } else {
            for s in 0..k {
                let t = (s as f32 + 0.5) / n - 0.5;
                let a = self.bilinear(l0, x + dx * t, y + dy * t);
                let b = self.bilinear(l0 + 1, x + dx * t, y + dy * t);
                for c in 0..4 {
                    acc[c] += a[c] + (b[c] - a[c]) * f;
                }
            }
        }
        let inv = 1.0 / n;
        [acc[0] * inv, acc[1] * inv, acc[2] * inv, acc[3] * inv]
    }
}

/// How a warp treats the source.
#[derive(Clone, Copy, Debug)]
pub struct WarpOpts {
    /// Beyond the left and right edges.
    pub edges_x: Edges,
    /// Beyond the top and bottom edges.
    pub edges_y: Edges,
    /// Filter in linear light.
    pub linear: bool,
}

impl WarpOpts {
    /// The same edge mode on both axes.
    pub fn new(edges: Edges, linear: bool) -> Self {
        Self { edges_x: edges, edges_y: edges, linear }
    }
}

/// Warps `layer` in place: `map(x, y)` gives, for the output pixel center `(x, y)` in
/// pixel coordinates, the source position to read (pixel coordinates; NaN for none).
pub fn warp_fn(layer: &mut Layer, opts: WarpOpts, map: impl Fn(f32, f32) -> [f32; 2] + Sync + Send) {
    let w = layer.width;
    let mut m = vec![[0.0f32; 2]; w * layer.height];
    par::rows_mut(&mut m, w, |y, row| {
        let fy = y as f32 + 0.5;
        for (x, v) in row.iter_mut().enumerate() {
            *v = map(x as f32 + 0.5, fy);
        }
    });
    warp_map(layer, opts, &m);
}

/// The source step between neighbors `a` (here) and `b` (one pixel away), or `None`.
#[inline]
fn step(a: [f32; 2], b: [f32; 2]) -> Option<[f32; 2]> {
    let d = [b[0] - a[0], b[1] - a[1]];
    (d[0].is_finite() && d[1].is_finite()).then_some(d)
}

#[inline]
fn smaller(a: Option<[f32; 2]>, b: Option<[f32; 2]>) -> [f32; 2] {
    match (a, b) {
        (Some(a), Some(b)) => {
            if a[0] * a[0] + a[1] * a[1] <= b[0] * b[0] + b[1] * b[1] {
                a
            } else {
                b
            }
        }
        (Some(a), None) | (None, Some(a)) => a,
        (None, None) => [1.0, 0.0],
    }
}

/// The two footprint vectors of the map at `(x, y)`.
#[inline]
fn jacobian(m: &[[f32; 2]], w: usize, h: usize, x: usize, y: usize) -> ([f32; 2], [f32; 2]) {
    let c = m[y * w + x];
    let fx = (x + 1 < w).then(|| step(c, m[y * w + x + 1])).flatten();
    let bx = (x > 0).then(|| step(m[y * w + x - 1], c)).flatten();
    let fy = (y + 1 < h).then(|| step(c, m[(y + 1) * w + x])).flatten();
    let by = (y > 0).then(|| step(m[(y - 1) * w + x], c)).flatten();
    let a = smaller(fx, bx);
    let b = smaller(fy, by);
    (a, if fy.is_none() && by.is_none() { [0.0, 1.0] } else { b })
}

/// Warps `layer` in place with a precomputed map (one source position per output
/// pixel, row-major; NaN for none). See [`warp_fn`].
pub fn warp_map(layer: &mut Layer, opts: WarpOpts, m: &[[f32; 2]]) {
    let (ox, oy) = crate::util::doc_px_origin(layer);
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return;
    }
    // How far the map minifies anywhere decides how many pyramid levels are needed
    // (none when every pixel takes a plain bicubic lookup).
    let rows_max = par::map(h, |y| {
        let mut hi = 0.0f32;
        for x in 0..w {
            if !m[y * w + x][0].is_finite() {
                continue;
            }
            let (a, b) = jacobian(m, w, h, x, y);
            let (la, lb) = ((a[0] * a[0] + a[1] * a[1]).sqrt(), (b[0] * b[0] + b[1] * b[1]).sqrt());
            if let Some((_, width)) = footprint_plan(la.max(lb), la.min(lb)) {
                hi = hi.max(width);
            }
        }
        hi
    });
    let foot = rows_max.into_iter().fold(0.0f32, f32::max);
    let levels = if foot == 0.0 { 1 } else { foot.max(1.0).log2().ceil() as usize + 2 };
    let mut src = std::mem::take(&mut layer.data);
    // An image whose colors all lie within their alpha keeps that through the warp:
    // the bicubic's negative lobes must not leave color on a pixel with less alpha.
    let in_gamut = par::map(h, |y| {
        src[y * w * 4..(y + 1) * w * 4].chunks_exact(4).all(|p| p[0] <= p[3] && p[1] <= p[3] && p[2] <= p[3])
    })
    .into_iter()
    .all(|b| b);
    if opts.linear {
        color::to_linear_premul(&mut src);
    }
    let tile = 1i64 << (levels - 1).min(30);
    let phase = (ox.rem_euclid(tile) as usize, oy.rem_euclid(tile) as usize);
    let sampler = Sampler::with_phase(src, w, h, opts.edges_x, opts.edges_y, levels, phase);
    let settle = |p: &mut [f32; 4]| {
        p[3] = p[3].clamp(0.0, 1.0);
        let hi = if in_gamut { p[3] } else { f32::INFINITY };
        for c in &mut p[..3] {
            *c = c.clamp(0.0, hi);
        }
    };
    let mut out = vec![0.0f32; w * h * 4];
    if levels == 1 {
        par::rows_mut(&mut out, w * 4, |y, row| {
            for x in 0..w {
                let s = m[y * w + x];
                if !(s[0].is_finite() && s[1].is_finite()) {
                    continue;
                }
                let mut p = sampler.bicubic(s[0], s[1]);
                settle(&mut p);
                row[x * 4..x * 4 + 4].copy_from_slice(&p);
            }
        });
    } else {
        par::rows_mut(&mut out, w * 4, |y, row| {
            for x in 0..w {
                let s = m[y * w + x];
                if !(s[0].is_finite() && s[1].is_finite()) {
                    continue;
                }
                let (a, b) = jacobian(m, w, h, x, y);
                let mut p = sampler.footprint(s[0], s[1], a[0], a[1], b[0], b[1]);
                settle(&mut p);
                row[x * 4..x * 4 + 4].copy_from_slice(&p);
            }
        });
    }
    if opts.linear {
        color::to_srgb_premul(&mut out);
    }
    layer.data = out;
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Color;

    #[test]
    fn identity_map_keeps_pixels() {
        let mut l = Layer::new(16, 9, 1.0);
        for (i, v) in l.data.iter_mut().enumerate() {
            *v = ((i * 37) % 101) as f32 / 101.0;
        }
        for px in l.data.chunks_exact_mut(4) {
            px[3] = 1.0;
        }
        let orig = l.clone();
        warp_fn(&mut l, WarpOpts::new(Edges::Extend, false), |x, y| [x, y]);
        for (a, b) in l.data.iter().zip(&orig.data) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn minifying_a_checker_averages_to_gray() {
        let mut l = Layer::new(256, 256, 1.0);
        for y in 0..256 {
            for x in 0..256 {
                let v = ((x + y) % 2) as f32;
                l.set_pixel(x, y, [v, v, v, 1.0]);
            }
        }
        // Shrink 8x about the origin with wrap: every output pixel covers 64 source pixels.
        warp_fn(&mut l, WarpOpts::new(Edges::Wrap, false), |x, y| [x * 8.0, y * 8.0]);
        for y in 2..30 {
            for x in 2..30 {
                let p = l.pixel(x, y);
                assert!((p[0] - 0.5).abs() < 0.03, "{x},{y}: {p:?}");
            }
        }
    }

    #[test]
    fn phased_pyramid_matches_the_uncropped_one() {
        // A crop starting at document pixel (6, 10), phased to the document, filters
        // exactly like the whole image at the same document points.
        let (w, h) = (64usize, 48usize);
        let img: Vec<f32> = (0..w * h * 4).map(|i| ((i * 7919) % 1013) as f32 / 1013.0).collect();
        let (cx, cy, cw, ch) = (6usize, 10usize, 40usize, 30usize);
        let mut crop = vec![0.0f32; cw * ch * 4];
        for y in 0..ch {
            crop[y * cw * 4..(y + 1) * cw * 4]
                .copy_from_slice(&img[((y + cy) * w + cx) * 4..((y + cy) * w + cx + cw) * 4]);
        }
        let full = Sampler::new(img, w, h, Edges::Extend, Edges::Extend, 4);
        let part = Sampler::with_phase(crop, cw, ch, Edges::Extend, Edges::Extend, 4, (cx % 8, cy % 8));
        for k in 0..200 {
            let x = 10.0 + (k * 37 % 200) as f32 * 0.1;
            let y = 8.0 + (k * 53 % 140) as f32 * 0.1;
            for (ax, ay, bx, by) in [(3.0, 0.5, -0.5, 2.0), (6.0, 1.0, 0.0, 1.0), (1.5, 1.5, -1.5, 1.5)] {
                let a = full.footprint(x + cx as f32, y + cy as f32, ax, ay, bx, by);
                let b = part.footprint(x, y, ax, ay, bx, by);
                for c in 0..4 {
                    assert!((a[c] - b[c]).abs() < 1e-5, "{x},{y}: {a:?} vs {b:?}");
                }
            }
        }
    }

    #[test]
    fn edge_modes_index() {
        assert_eq!(Edges::Wrap.index(-1, 4), Some(3));
        assert_eq!(Edges::Mirror.index(-1, 4), Some(0));
        assert_eq!(Edges::Mirror.index(5, 4), Some(2));
        assert_eq!(Edges::Extend.index(9, 4), Some(3));
        assert_eq!(Edges::Transparent.index(4, 4), None);
        let _ = Color::WHITE;
    }
}
