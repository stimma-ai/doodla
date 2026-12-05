//! Relief lighting: shading a layer by a height field.
//!
//! The pieces are computed once per call and are public so other crates can use
//! them in their own compositing ([`relief_terms`]):
//!
//! - **normals** from the height field (heights in document units, so slopes do
//!   not change with density);
//! - **cast shadows** from a horizon sweep toward the light: each pixel keeps the
//!   highest shadow line cast by everything between it and the light, found in one
//!   pass by stepping one pixel at a time toward the light (exact for a directional
//!   light, constant cost per pixel at any light angle), softened into a penumbra;
//! - **ambient occlusion** from how far each point sits below the average of its
//!   surroundings at two scales.
//!
//! [`shade_relief`] combines them in linear light with Lambert diffuse, a Blinn
//! highlight, and colored key and ambient light. By default flat areas keep their
//! own color exactly (`keep_flat`), so relief can be added to finished artwork.

use crate::distance::transpose;
use crate::surface::lighting_margin_px;
use doodla_core::blur;
use doodla_core::{Field, Layer, Rect, color, par};
use std::borrow::Cow;

/// Returns `field` borrowed when it already matches `layer`'s grid, or resampled otherwise.
pub(crate) fn on_grid_cow<'a>(field: &'a Field, layer: &Layer) -> Cow<'a, Field> {
    let ext = layer.extent();
    if field.width == layer.width && field.height == layer.height && field.extent == ext {
        Cow::Borrowed(field)
    } else {
        Cow::Owned(field.on_grid_of(layer))
    }
}

/// A light. Directions are in canvas coordinates: x right, y down, z toward the viewer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    /// Where the light comes from in the canvas plane, radians: 0 from the right,
    /// `-PI/2` from the top, `-3PI/4` from the top left.
    pub angle: f64,
    /// Height of the light above the horizon, radians (0 grazing, `PI/2` overhead).
    pub elevation: f64,
    /// A positioned light at `(x, y, z)` in document units (`z` above the surface);
    /// when set it replaces `angle` and `elevation`.
    pub position: Option<[f64; 3]>,
    /// Light color, linear RGB.
    pub color: [f32; 3],
    /// Brightness multiplier.
    pub intensity: f32,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            angle: -0.75 * std::f64::consts::PI,
            elevation: 35f64.to_radians(),
            position: None,
            color: [1.0; 3],
            intensity: 1.0,
        }
    }
}

impl Light {
    /// A directional light from `angle` at `elevation` (radians).
    pub fn directional(angle: f64, elevation: f64) -> Self {
        Self { angle, elevation, ..Default::default() }
    }

    /// Unit vector toward a directional light.
    fn directional_vec(angle: f64, elevation: f64) -> [f32; 3] {
        let (se, ce) = elevation.sin_cos();
        let (sa, ca) = angle.sin_cos();
        [(ce * ca) as f32, (ce * sa) as f32, se as f32]
    }

    /// Unit vector from document point `(x, y)` at height `z` toward the light.
    #[inline]
    pub fn dir_at(&self, x: f64, y: f64, z: f64) -> [f32; 3] {
        match self.position {
            None => Self::directional_vec(self.angle, self.elevation),
            Some([lx, ly, lz]) => {
                let v = [lx - x, ly - y, lz - z];
                let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
                [(v[0] / n) as f32, (v[1] / n) as f32, (v[2] / n) as f32]
            }
        }
    }

    /// The direction used for cast shadows: exact for a directional light; for a
    /// positioned light, the direction seen from the middle of `extent`.
    fn shadow_dir(&self, cx: f64, cy: f64) -> [f32; 3] {
        self.dir_at(cx, cy, 0.0)
    }
}

/// How a relief is lit. Lengths are in document units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReliefShading {
    /// Multiplies the heights (exaggeration).
    pub strength: f32,
    /// Share of light that comes from everywhere (0..1); the rest is the key light.
    pub ambient: f32,
    /// Ambient light color, linear RGB.
    pub ambient_color: [f32; 3],
    /// Highlight strength.
    pub specular: f32,
    /// Highlight tightness, 0 broad and dull to 1 tight and glassy.
    pub gloss: f32,
    /// How dark cast shadows are, 0..1.
    pub shadow: f32,
    /// Penumbra width.
    pub shadow_softness: f64,
    /// How dark valleys get from ambient occlusion, 0..1.
    pub occlusion: f32,
    /// Size of the valleys occlusion looks for.
    pub occlusion_radius: f64,
    /// Keep flat areas exactly their own color; slopes get lighter or darker.
    pub keep_flat: bool,
    /// Light in linear light (true) or on the encoded values.
    pub linear: bool,
}

impl Default for ReliefShading {
    fn default() -> Self {
        Self {
            strength: 1.0,
            ambient: 0.35,
            ambient_color: [1.0; 3],
            specular: 0.15,
            gloss: 0.35,
            shadow: 0.5,
            shadow_softness: 1.0,
            occlusion: 0.3,
            occlusion_radius: 3.0,
            keep_flat: true,
            linear: true,
        }
    }
}

/// Per-pixel lighting inputs on a layer's grid.
#[derive(Clone, Debug, Default)]
pub struct ReliefTerms {
    /// Pixels across.
    pub width: usize,
    /// Pixels down.
    pub height: usize,
    /// Unit surface normals.
    pub normals: Vec<[f32; 3]>,
    /// Direct light reaching each pixel, 1 lit to 0 fully shadowed.
    pub lit: Vec<f32>,
    /// Ambient light reaching each pixel, 1 open to 0 fully occluded.
    pub open: Vec<f32>,
}

/// Exponent for a Blinn highlight from gloss 0..1.
#[inline]
pub(crate) fn gloss_exponent(gloss: f32) -> f32 {
    (2.0f32).powf(1.0 + 10.0 * gloss.clamp(0.0, 1.0))
}

/// Precomputed constants for fast directional Blinn highlights.
#[derive(Clone, Copy)]
pub(crate) struct BlinnPrep {
    pub hx: f32,
    pub hy: f32,
    pub hz: f32,
    pub exp: f32,
    pub norm: f32,
}

impl BlinnPrep {
    #[inline]
    pub fn new(l: [f32; 3], exp: f32) -> Self {
        let (hx, hy, hz) = (l[0], l[1], l[2] + 1.0);
        let inv = 1.0 / (hx * hx + hy * hy + hz * hz).sqrt().max(1e-6);
        Self { hx: hx * inv, hy: hy * inv, hz: hz * inv, exp, norm: ((exp + 2.0) / 4.0).sqrt() }
    }

    #[inline]
    pub fn eval(&self, n: [f32; 3], nl: f32) -> f32 {
        if nl <= 0.0 {
            return 0.0;
        }
        let nh = (n[0] * self.hx + n[1] * self.hy + n[2] * self.hz).max(0.0);
        if nh <= 0.0 {
            return 0.0;
        }
        nh.powf(self.exp) * self.norm * nl.min(1.0).sqrt()
    }
}

/// Blinn highlight for normal `n`, light `l`, viewer straight above, with a mild
/// normalization so tighter highlights are brighter.
#[inline]
pub(crate) fn blinn(n: [f32; 3], l: [f32; 3], exp: f32) -> f32 {
    let nl = n[0] * l[0] + n[1] * l[1] + n[2] * l[2];
    if nl <= 0.0 {
        return 0.0;
    }
    BlinnPrep::new(l, exp).eval(n, nl)
}

#[inline]
fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------
// Fast single-channel Gaussian blur (transpose-free small kernels + pyramid)

const PYRAMID_ABOVE: f32 = 2.5;

fn gauss_kernel_1d(sigma: f32) -> Vec<f32> {
    let rad = (sigma * 3.5).ceil().max(1.0) as i64;
    let s = sigma as f64;
    let inv = 1.0 / (s * std::f64::consts::SQRT_2);
    let cdf = |x: f64| 0.5 * (1.0 + blur::erf(x * inv));
    let k: Vec<f64> = (-rad..=rad).map(|i| cdf(i as f64 + 0.5) - cdf(i as f64 - 0.5)).collect();
    let sum: f64 = k.iter().sum();
    k.into_iter().map(|v| (v / sum) as f32).collect()
}

/// Direct separable Gaussian blur with `Edge::Extend`, avoiding transposes by
/// reading `2*rad + 1` contiguous rows directly in the vertical pass.
fn blur_direct_1ch(data: &mut [f32], w: usize, h: usize, sigma: f32) {
    if !(sigma > 0.0) || w == 0 || h == 0 {
        return;
    }
    let k = gauss_kernel_1d(sigma);
    let rad = k.len() / 2;
    let center_w = k[rad];

    // Horizontal pass: data -> tmp
    let mut tmp = vec![0.0f32; w * h];
    par::rows_mut(&mut tmp, w, |y, out| {
        let src = &data[y * w..(y + 1) * w];
        let lo = rad.min(w);
        let hi = w.saturating_sub(rad).max(lo);
        let last = w as isize - 1;
        for (x, o) in out[..lo].iter_mut().enumerate() {
            let xi = x as isize;
            let mut acc = center_w * src[x];
            for j in 1..=rad {
                let ji = j as isize;
                let a = src[(xi - ji).clamp(0, last) as usize];
                let b = src[(xi + ji).clamp(0, last) as usize];
                acc += k[rad - j] * (a + b);
            }
            *o = acc;
        }
        for x in lo..hi {
            let mut acc = center_w * src[x];
            for j in 1..=rad {
                acc += k[rad - j] * (src[x - j] + src[x + j]);
            }
            out[x] = acc;
        }
        for x in hi..w {
            let xi = x as isize;
            let mut acc = center_w * src[x];
            for j in 1..=rad {
                let ji = j as isize;
                let a = src[(xi - ji).clamp(0, last) as usize];
                let b = src[(xi + ji).clamp(0, last) as usize];
                acc += k[rad - j] * (a + b);
            }
            out[x] = acc;
        }
    });

    // Vertical pass: tmp -> data (reads 2*rad + 1 contiguous rows per output row, no transpose)
    let last_y = h as isize - 1;
    par::rows_mut(data, w, |y, out| {
        let yi = y as isize;
        let rc = &tmp[y * w..(y + 1) * w];
        for (o, &v) in out.iter_mut().zip(rc) {
            *o = center_w * v;
        }
        for j in 1..=rad {
            let ji = j as isize;
            let ya = (yi - ji).clamp(0, last_y) as usize;
            let yb = (yi + ji).clamp(0, last_y) as usize;
            let ra = &tmp[ya * w..(ya + 1) * w];
            let rb = &tmp[yb * w..(yb + 1) * w];
            let wj = k[rad - j];
            for x in 0..w {
                out[x] += wj * (ra[x] + rb[x]);
            }
        }
    });
}

/// 2x box reduction of a single-channel buffer with `Edge::Extend`.
fn reduce2_1ch(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let rw = w.div_ceil(2);
    let rh = h.div_ceil(2);
    let mut out = vec![0.0f32; rw * rh];
    par::rows_mut(&mut out, rw, |j, row| {
        let y0 = j * 2;
        let y1 = (y0 + 1).min(h - 1);
        let r0 = &src[y0 * w..(y0 + 1) * w];
        let r1 = &src[y1 * w..(y1 + 1) * w];
        let full = w / 2;
        for i in 0..full {
            let x0 = i * 2;
            row[i] = 0.25 * (r0[x0] + r0[x0 + 1] + r1[x0] + r1[x0 + 1]);
        }
        if rw > full {
            let x0 = w - 1;
            row[full] = 0.5 * (r0[x0] + r1[x0]);
        }
    });
    (out, rw, rh)
}

/// Precomputed 1D bilinear expand taps `(idx0, idx1, frac)` for factor `f`.
fn expand_taps(n: usize, f: usize, rn: usize) -> Vec<(usize, usize, f32)> {
    let last = rn as isize - 1;
    let inv = 1.0 / f as f32;
    (0..n)
        .map(|x| {
            let u = (x as f32 + 0.5) * inv - 0.5;
            let i0 = u.floor();
            let a = (i0 as isize).clamp(0, last) as usize;
            let b = (i0 as isize + 1).clamp(0, last) as usize;
            (a, b, u - i0)
        })
        .collect()
}

/// Bilinear expansion of a reduced 1-channel buffer back to `w x h`.
fn expand_1ch(small: &[f32], rw: usize, rh: usize, f: usize, dst: &mut [f32], w: usize, h: usize) {
    let tx = expand_taps(w, f, rw);
    let ty = expand_taps(h, f, rh);
    par::rows_mut(dst, w, |y, row| {
        let (r0, r1, t) = ty[y];
        let a = &small[r0 * rw..(r0 + 1) * rw];
        let b = &small[r1 * rw..(r1 + 1) * rw];
        for (x, &(c0, c1, s)) in tx.iter().enumerate() {
            let top = a[c0] + (a[c1] - a[c0]) * s;
            let bot = b[c0] + (b[c1] - b[c0]) * s;
            row[x] = top + (bot - top) * t;
        }
    });
}

/// Fast variance-compensated Gaussian blur for a single-channel buffer (`Edge::Extend`).
/// Uses direct transpose-free convolution for small sigmas and a power-of-two Gaussian
/// pyramid above [`PYRAMID_ABOVE`].
// TODO(consolidate): fold the transpose-free small blur and lower pyramid threshold
// into `doodla_core::blur`.
pub(crate) fn fast_blur_1ch(data: &mut [f32], w: usize, h: usize, sigma: f32) {
    if !(sigma > 0.0) || w == 0 || h == 0 {
        return;
    }
    if sigma < PYRAMID_ABOVE || w < 8 || h < 8 {
        blur_direct_1ch(data, w, h, sigma);
        return;
    }
    let mut f = 1usize;
    let mut cur = Vec::new();
    let (mut cw, mut ch) = (w, h);
    while sigma / f as f32 >= PYRAMID_ABOVE && cw >= 8 && ch >= 8 {
        let (next, nw, nh) = if f == 1 { reduce2_1ch(data, w, h) } else { reduce2_1ch(&cur, cw, ch) };
        cur = next;
        cw = nw;
        ch = nh;
        f *= 2;
    }
    let f2 = (f * f) as f32;
    let rest = ((sigma * sigma - (f2 - 1.0) / 12.0 - f2 / 6.0).max(0.0)).sqrt() / f as f32;
    blur_direct_1ch(&mut cur, cw, ch, rest);
    expand_1ch(&cur, cw, ch, f, data, w, h);
}

/// Builds a reduced blurred version `(buf, rw, rh, factor)` of `src` with target `sigma`,
/// leaving it at its reduced resolution for fused bilinear lookup.
fn reduced_blur_1ch(src: &[f32], w: usize, h: usize, sigma: f32) -> (Vec<f32>, usize, usize, usize) {
    if sigma < PYRAMID_ABOVE || w < 8 || h < 8 {
        let mut out = src.to_vec();
        blur_direct_1ch(&mut out, w, h, sigma);
        return (out, w, h, 1);
    }
    let mut f = 1usize;
    let mut cur = Vec::new();
    let (mut cw, mut ch) = (w, h);
    while sigma / f as f32 >= PYRAMID_ABOVE && cw >= 8 && ch >= 8 {
        let (next, nw, nh) = if f == 1 { reduce2_1ch(src, w, h) } else { reduce2_1ch(&cur, cw, ch) };
        cur = next;
        cw = nw;
        ch = nh;
        f *= 2;
    }
    let f2 = (f * f) as f32;
    let rest = ((sigma * sigma - (f2 - 1.0) / 12.0 - f2 / 6.0).max(0.0)).sqrt() / f as f32;
    blur_direct_1ch(&mut cur, cw, ch, rest);
    (cur, cw, ch, f)
}

// ---------------------------------------------------------------------------
// Fast Sobel normals

/// Fast interior-slice Sobel normals, mathematically identical to
/// `doodla_core::normals::normals_from_height`.
// TODO(consolidate): move interior-slice optimization into `doodla_core::normals`.
fn normals_fast(height: &Field, scale: f32) -> Vec<[f32; 3]> {
    let (w, h) = (height.width, height.height);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let sx = scale * height.density_x() as f32 / 8.0;
    let sy = scale * height.density_y() as f32 / 8.0;
    let data = &height.data;
    let mut out = vec![[0.0, 0.0, 1.0]; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(h - 1);
        let rp = &data[ym1 * w..(ym1 + 1) * w];
        let rc = &data[y * w..(y + 1) * w];
        let rn = &data[yp1 * w..(yp1 + 1) * w];
        let calc = |xm1: usize, x: usize, xp1: usize| -> [f32; 3] {
            let gx = (rp[xp1] + 2.0 * rc[xp1] + rn[xp1]) - (rp[xm1] + 2.0 * rc[xm1] + rn[xm1]);
            let gy = (rn[xm1] + 2.0 * rn[x] + rn[xp1]) - (rp[xm1] + 2.0 * rp[x] + rp[xp1]);
            let vx = -gx * sx;
            let vy = -gy * sy;
            if vx == 0.0 && vy == 0.0 {
                return [0.0, 0.0, 1.0];
            }
            let inv = 1.0 / (vx * vx + vy * vy + 1.0).sqrt();
            [vx * inv, vy * inv, inv]
        };
        row[0] = calc(0, 0, (1).min(w - 1));
        if w > 2 {
            for x in 1..w - 1 {
                row[x] = calc(x - 1, x, x + 1);
            }
        }
        if w > 1 {
            row[w - 1] = calc(w - 2, w - 1, w - 1);
        }
    });
    out
}

// ---------------------------------------------------------------------------
// Parallel banded horizon shadow sweep

/// Computes `(min, max)` of a slice in parallel.
fn min_max_par(data: &[f32]) -> (f32, f32) {
    const CHUNK: usize = 16384;
    let n = data.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let chunks = n.div_ceil(CHUNK);
    par::map(chunks, |c| {
        let s = &data[c * CHUNK..((c + 1) * CHUNK).min(n)];
        s.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)))
    })
    .into_iter()
    .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), (a, b)| (lo.min(a), hi.max(b)))
}

/// Sweeps one row forward from `prev` into `cur` and writes `f(m - hv)` into `orow`.
#[inline]
fn sweep_one_row(
    hrow: &[f32],
    prev: &[f32],
    cur: &mut [f32],
    orow: &mut [f32],
    ki: isize,
    t: f32,
    drop: f32,
    mut map_out: impl FnMut(f32) -> f32,
) {
    let w = hrow.len();
    let last = w as isize - 1;
    // Interior x where 0 <= x + ki and x + ki + 1 <= w - 1
    let x_lo = (-ki).max(0) as usize;
    let x_hi = ((w as isize) - 1 - ki).clamp(0, w as isize) as usize;
    let x_lo = x_lo.min(w);
    let x_hi = x_hi.max(x_lo).min(w);

    for x in 0..x_lo {
        let x0 = x as isize + ki;
        let i0 = x0.clamp(0, last) as usize;
        let i1 = (x0 + 1).clamp(0, last) as usize;
        let m = prev[i0] + (prev[i1] - prev[i0]) * t - drop;
        let hv = hrow[x];
        orow[x] = map_out(m - hv);
        cur[x] = hv.max(m);
    }
    if x_lo < x_hi {
        let p0 = &prev[(x_lo as isize + ki) as usize..(x_hi as isize + ki) as usize];
        let p1 = &prev[(x_lo as isize + ki + 1) as usize..(x_hi as isize + ki + 1) as usize];
        let hr = &hrow[x_lo..x_hi];
        let cr = &mut cur[x_lo..x_hi];
        let or = &mut orow[x_lo..x_hi];
        for i in 0..hr.len() {
            let m = p0[i] + (p1[i] - p0[i]) * t - drop;
            let hv = hr[i];
            or[i] = map_out(m - hv);
            cr[i] = hv.max(m);
        }
    }
    for x in x_hi..w {
        let x0 = x as isize + ki;
        let i0 = x0.clamp(0, last) as usize;
        let i1 = (x0 + 1).clamp(0, last) as usize;
        let m = prev[i0] + (prev[i1] - prev[i0]) * t - drop;
        let hv = hrow[x];
        orow[x] = map_out(m - hv);
        cur[x] = hv.max(m);
    }
}

/// Same as `sweep_one_row`, updating `cur` only (used during band warmup).
#[inline]
fn sweep_warmup_row(hrow: &[f32], prev: &[f32], cur: &mut [f32], ki: isize, t: f32, drop: f32) {
    let w = hrow.len();
    let last = w as isize - 1;
    let x_lo = ((-ki).max(0) as usize).min(w);
    let x_hi = (((w as isize) - 1 - ki).clamp(0, w as isize) as usize).max(x_lo).min(w);
    for x in 0..x_lo {
        let x0 = x as isize + ki;
        let i0 = x0.clamp(0, last) as usize;
        let i1 = (x0 + 1).clamp(0, last) as usize;
        let m = prev[i0] + (prev[i1] - prev[i0]) * t - drop;
        cur[x] = hrow[x].max(m);
    }
    if x_lo < x_hi {
        let p0 = &prev[(x_lo as isize + ki) as usize..(x_hi as isize + ki) as usize];
        let p1 = &prev[(x_lo as isize + ki + 1) as usize..(x_hi as isize + ki + 1) as usize];
        let hr = &hrow[x_lo..x_hi];
        let cr = &mut cur[x_lo..x_hi];
        for i in 0..hr.len() {
            let m = p0[i] + (p1[i] - p0[i]) * t - drop;
            cr[i] = hr[i].max(m);
        }
    }
    for x in x_hi..w {
        let x0 = x as isize + ki;
        let i0 = x0.clamp(0, last) as usize;
        let i1 = (x0 + 1).clamp(0, last) as usize;
        let m = prev[i0] + (prev[i1] - prev[i0]) * t - drop;
        cur[x] = hrow[x].max(m);
    }
}

/// How far each pixel lies below the shadow line cast toward it, in pixels
/// (positive: in shadow). `hp` holds heights in pixels; `(dx, dy)` points toward the
/// light in the canvas plane and `tan_e` is the tangent of its elevation.
pub fn shadow_depth(hp: &[f32], w: usize, h: usize, dx: f32, dy: f32, tan_e: f32) -> Vec<f32> {
    if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
        return vec![f32::NEG_INFINITY; w * h];
    }
    let (h_min, h_max) = min_max_par(hp);
    let range = h_max - h_min;
    if range <= 1e-6 {
        return vec![f32::NEG_INFINITY; w * h];
    }
    if dx.abs() > dy.abs() + 1e-6 {
        let t = transpose(hp, w, h);
        let d = sweep_rows_mapped(&t, h, w, dy, dx, tan_e, range, f32::NEG_INFINITY, |v| v);
        return transpose(&d, h, w);
    }
    sweep_rows_mapped(hp, w, h, dx, dy, tan_e, range, f32::NEG_INFINITY, |v| v)
}

/// Parallel banded horizon sweep for lights with `|dy| >= |dx|`.
/// Each horizontal band warms up for `ceil(range / drop)` rows ahead of itself so the
/// result is mathematically bit-identical to a full sequential sweep across all rows.
#[allow(clippy::too_many_arguments)]
fn sweep_rows_mapped(
    hp: &[f32],
    w: usize,
    h: usize,
    dx: f32,
    dy: f32,
    tan_e: f32,
    range: f32,
    first_val: f32,
    map_out: impl Fn(f32) -> f32 + Sync + Send,
) -> Vec<f32> {
    let k = dx / dy.abs();
    let drop = (1.0 + k * k).sqrt() * tan_e;
    let ki = k.floor() as isize;
    let t = k - ki as f32;
    let mut out = vec![0.0f32; w * h];
    let warmup = if drop > 1e-5 { (range / drop).ceil() as usize } else { h };
    const BAND: usize = 64;

    if warmup <= 256 && h > BAND {
        let top_down = dy < 0.0;
        par::bands_mut(&mut out, w, BAND, |y0, band| {
            let bh = band.len() / w;
            let mut prev = vec![0.0f32; w];
            let mut cur = vec![0.0f32; w];
            if top_down {
                let start = y0.saturating_sub(warmup);
                prev.copy_from_slice(&hp[start * w..(start + 1) * w]);
                for y in start + 1..y0 {
                    sweep_warmup_row(&hp[y * w..(y + 1) * w], &prev, &mut cur, ki, t, drop);
                    std::mem::swap(&mut prev, &mut cur);
                }
                for ly in 0..bh {
                    let y = y0 + ly;
                    let orow = &mut band[ly * w..(ly + 1) * w];
                    if y == 0 {
                        orow.fill(first_val);
                        cur.copy_from_slice(&hp[0..w]);
                    } else {
                        sweep_one_row(&hp[y * w..(y + 1) * w], &prev, &mut cur, orow, ki, t, drop, &map_out);
                    }
                    std::mem::swap(&mut prev, &mut cur);
                }
            } else {
                let y_end = y0 + bh - 1;
                let start = (y_end + warmup).min(h - 1);
                prev.copy_from_slice(&hp[start * w..(start + 1) * w]);
                for y in (y_end + 1..start).rev() {
                    sweep_warmup_row(&hp[y * w..(y + 1) * w], &prev, &mut cur, ki, t, drop);
                    std::mem::swap(&mut prev, &mut cur);
                }
                for ly in (0..bh).rev() {
                    let y = y0 + ly;
                    let orow = &mut band[ly * w..(ly + 1) * w];
                    if y == h - 1 {
                        orow.fill(first_val);
                        cur.copy_from_slice(&hp[(h - 1) * w..h * w]);
                    } else {
                        sweep_one_row(&hp[y * w..(y + 1) * w], &prev, &mut cur, orow, ki, t, drop, &map_out);
                    }
                    std::mem::swap(&mut prev, &mut cur);
                }
            }
        });
        return out;
    }

    // Fallback for extreme grazing angles with very tall relief.
    let mut prev = vec![0.0f32; w];
    let mut cur = vec![0.0f32; w];
    for i in 0..h {
        let y = if dy < 0.0 { i } else { h - 1 - i };
        let hrow = &hp[y * w..(y + 1) * w];
        let orow = &mut out[y * w..(y + 1) * w];
        if i == 0 {
            cur.copy_from_slice(hrow);
            orow.fill(first_val);
        } else {
            sweep_one_row(hrow, &prev, &mut cur, orow, ki, t, drop, &map_out);
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    out
}

/// Computes normals, cast shadow and ambient occlusion for `height` (document
/// units) resampled onto the grid of `layer`.
pub fn relief_terms(layer: &Layer, height: &Field, light: &Light, s: &ReliefShading) -> ReliefTerms {
    let hf = on_grid_cow(height, layer);
    terms_on_grid(&hf, layer.density, light, s)
}

/// [`relief_terms`] for a height field already on the target grid.
pub(crate) fn terms_on_grid(hf: &Field, density: f64, light: &Light, s: &ReliefShading) -> ReliefTerms {
    let (w, h) = (hf.width, hf.height);
    let normals = normals_fast(hf, s.strength);
    let k = (density * s.strength as f64) as f32;
    let need_px = s.shadow > 0.0 || s.occlusion > 0.0;
    let mut hp = Vec::new();
    let mut h_range = 0.0f32;
    if need_px {
        hp = vec![0.0f32; w * h];
        let src = &hf.data;
        par::rows_mut(&mut hp, w, |y, row| {
            let srow = &src[y * w..(y + 1) * w];
            for (o, &v) in row.iter_mut().zip(srow) {
                *o = v * k;
            }
        });
        let (lo, hi) = min_max_par(&hp);
        h_range = hi - lo;
    }

    // Run cast shadow and ambient occlusion concurrently.
    let (lit, open) = par::join(
        || {
            if s.shadow <= 0.0 || h_range <= 1e-6 {
                return vec![1.0; w * h];
            }
            let e = hf.extent;
            let l = light.shadow_dir(e.x + e.w * 0.5, e.y + e.h * 0.5);
            let horiz = (l[0] * l[0] + l[1] * l[1]).sqrt();
            if horiz < 1e-4 || l[2] <= 0.0 {
                return vec![1.0; w * h];
            }
            let tan_e = l[2] / horiz;
            let soft_px = (s.shadow_softness * density).max(0.5) as f32;
            let inv_ramp = 1.0 / (soft_px * tan_e).max(0.02);
            let mut amt = if l[0].abs() > l[1].abs() + 1e-6 {
                let t = transpose(&hp, w, h);
                let d = sweep_rows_mapped(&t, h, w, l[1], l[0], tan_e, h_range, 0.0, |d| smoothstep01(d * inv_ramp));
                transpose(&d, h, w)
            } else {
                sweep_rows_mapped(&hp, w, h, l[0], l[1], tan_e, h_range, 0.0, |d| smoothstep01(d * inv_ramp))
            };
            fast_blur_1ch(&mut amt, w, h, soft_px * 0.5);
            let sh = s.shadow.clamp(0.0, 1.0);
            par::rows_mut(&mut amt, w, |_, row| {
                for v in row.iter_mut() {
                    *v = 1.0 - sh * *v;
                }
            });
            amt
        },
        || {
            if s.occlusion <= 0.0 || h_range <= 1e-6 {
                return vec![1.0; w * h];
            }
            let r = (s.occlusion_radius * density).max(1.0) as f32;
            let ((b1, rw1, rh1, f1), (b2, rw2, rh2, f2)) =
                par::join(|| reduced_blur_1ch(&hp, w, h, r), || reduced_blur_1ch(&hp, w, h, 3.0 * r));
            let occ = s.occlusion.clamp(0.0, 1.0);
            let w1 = 0.6 / r;
            let w2 = 0.4 / (3.0 * r);
            let mut out = vec![0.0f32; w * h];
            if f1 == 1 && f2 == 1 {
                par::rows_mut(&mut out, w, |y, row| {
                    let off = y * w;
                    for x in 0..w {
                        let i = off + x;
                        let v = hp[i];
                        let depth = (b1[i] - v).max(0.0) * w1 + (b2[i] - v).max(0.0) * w2;
                        row[x] = 1.0 - occ * smoothstep01(depth * 2.5);
                    }
                });
            } else {
                let tx1 = (f1 > 1).then(|| expand_taps(w, f1, rw1));
                let ty1 = (f1 > 1).then(|| expand_taps(h, f1, rh1));
                let tx2 = (f2 > 1).then(|| expand_taps(w, f2, rw2));
                let ty2 = (f2 > 1).then(|| expand_taps(h, f2, rh2));
                par::rows_mut(&mut out, w, |y, row| {
                    let hp_row = &hp[y * w..(y + 1) * w];
                    let b1_full = if f1 == 1 { Some(&b1[y * w..(y + 1) * w]) } else { None };
                    let b1_pair = ty1.as_ref().map(|ty| {
                        let (r0, r1, t) = ty[y];
                        (&b1[r0 * rw1..(r0 + 1) * rw1], &b1[r1 * rw1..(r1 + 1) * rw1], t)
                    });
                    let b2_full = if f2 == 1 { Some(&b2[y * w..(y + 1) * w]) } else { None };
                    let b2_pair = ty2.as_ref().map(|ty| {
                        let (r0, r1, t) = ty[y];
                        (&b2[r0 * rw2..(r0 + 1) * rw2], &b2[r1 * rw2..(r1 + 1) * rw2], t)
                    });
                    for x in 0..w {
                        let v = hp_row[x];
                        let v1 = match (b1_full, b1_pair, tx1.as_ref()) {
                            (Some(r), _, _) => r[x],
                            (_, Some((a, b, t)), Some(tx)) => {
                                let (c0, c1, s) = tx[x];
                                let top = a[c0] + (a[c1] - a[c0]) * s;
                                let bot = b[c0] + (b[c1] - b[c0]) * s;
                                top + (bot - top) * t
                            }
                            _ => v,
                        };
                        let v2 = match (b2_full, b2_pair, tx2.as_ref()) {
                            (Some(r), _, _) => r[x],
                            (_, Some((a, b, t)), Some(tx)) => {
                                let (c0, c1, s) = tx[x];
                                let top = a[c0] + (a[c1] - a[c0]) * s;
                                let bot = b[c0] + (b[c1] - b[c0]) * s;
                                top + (bot - top) * t
                            }
                            _ => v,
                        };
                        let depth = (v1 - v).max(0.0) * w1 + (v2 - v).max(0.0) * w2;
                        row[x] = 1.0 - occ * smoothstep01(depth * 2.5);
                    }
                });
            }
            out
        },
    );
    ReliefTerms { width: w, height: h, normals, lit, open }
}

#[inline]
pub(crate) fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Lights `layer` in place by `height` (a field in document units, any grid).
pub fn shade_relief(layer: &mut Layer, height: &Field, light: &Light, s: &ReliefShading) {
    let hf = on_grid_cow(height, layer);
    let (w, h) = (hf.width, hf.height);
    if w == 0 || h == 0 {
        return;
    }
    if s.keep_flat && light.position.is_none() && w * h >= 4096 {
        let base = hf.data[0];
        let src = &hf.data;
        let rows: Vec<(usize, usize, f32, f32)> = par::map(h, |y| {
            let row = &src[y * w..(y + 1) * w];
            let (mut x0, mut x1) = (w, 0usize);
            let (mut lo, mut hi) = (base, base);
            for (x, &v) in row.iter().enumerate() {
                if (v - base).abs() > 1e-6 {
                    if x0 == w {
                        x0 = x;
                    }
                    x1 = x;
                    lo = lo.min(v);
                    hi = hi.max(v);
                }
            }
            (x0, x1, lo, hi)
        });
        let (mut bx0, mut bx1, mut by0, mut by1) = (w, 0usize, h, 0usize);
        let (mut lo, mut hi) = (base, base);
        for (y, &(rx0, rx1, rlo, rhi)) in rows.iter().enumerate() {
            if rx0 < w {
                bx0 = bx0.min(rx0);
                bx1 = bx1.max(rx1);
                if by0 == h {
                    by0 = y;
                }
                by1 = y;
                lo = lo.min(rlo);
                hi = hi.max(rhi);
            }
        }
        if bx0 >= w {
            return;
        }
        let pad = (lighting_margin_px((hi - lo) as f64, layer.density, light, layer.extent(), s) + 2.0).ceil() as usize;
        let px0 = bx0.saturating_sub(pad);
        let py0 = by0.saturating_sub(pad);
        let px1 = (bx1 + 1 + pad).min(w);
        let py1 = (by1 + 1 + pad).min(h);
        let bw = px1 - px0;
        let bh = py1 - py0;
        if bw * bh * 100 < w * h * 85 {
            let mut sub = vec![0.0f32; bw * bh];
            par::rows_mut(&mut sub, bw, |ly, dst| {
                let row = &src[(py0 + ly) * w + px0..(py0 + ly) * w + px0 + bw];
                dst.copy_from_slice(row);
            });
            let sub_hf = Field::from_data(bw, bh, sub_extent(layer, px0, py0, bw, bh), sub);
            let terms = terms_on_grid(&sub_hf, layer.density, light, s);
            apply_terms_fused_sub(layer, px0, py0, &sub_hf, &terms, light, s, s.linear, None);
            return;
        }
    }
    let terms = terms_on_grid(&hf, layer.density, light, s);
    apply_terms_fused_sub(layer, 0, 0, &hf, &terms, light, s, s.linear, None);
}

/// Lights a blind emboss/deboss on the full grid with feature-size-adapted shoulder
/// and shadow readability on near-white stock.
pub(crate) fn shade_press(layer: &mut Layer, hf: &Field, thin: &[f32], light: &Light, s: &ReliefShading) {
    let terms = terms_on_grid(hf, layer.density, light, s);
    apply_terms_fused_sub(layer, 0, 0, hf, &terms, light, s, s.linear, Some(thin));
}

/// Lights a blind emboss/deboss on a sub-rectangle `(x0..x0+hf.width, y0..y0+hf.height)`
/// with feature-size-adapted shoulder and shadow readability on near-white stock.
pub(crate) fn shade_press_sub(
    layer: &mut Layer,
    x0: usize,
    y0: usize,
    hf: &Field,
    thin: &[f32],
    light: &Light,
    s: &ReliefShading,
) {
    let terms = terms_on_grid(hf, layer.density, light, s);
    apply_terms_fused_sub(layer, x0, y0, hf, &terms, light, s, s.linear, Some(thin));
}

/// Shades `layer` with precomputed terms, in whatever encoding the layer is in.
/// `hf` is the height on the layer's grid (used for positioned lights).
pub fn apply_terms_linear(layer: &mut Layer, hf: &Field, t: &ReliefTerms, light: &Light, s: &ReliefShading) {
    apply_terms_fused_sub(layer, 0, 0, hf, t, light, s, false, None);
}

/// Shades a sub-rectangle `(x0..x0+bw, y0..y0+bh)` of `layer` (already in linear light)
/// using `t` and `hf` computed on that exact sub-rectangle.
pub(crate) fn apply_terms_linear_sub(
    layer: &mut Layer,
    x0: usize,
    y0: usize,
    hf: &Field,
    t: &ReliefTerms,
    light: &Light,
    s: &ReliefShading,
) {
    apply_terms_fused_sub(layer, x0, y0, hf, t, light, s, false, None);
}

/// Shades a sub-rectangle `(x0..x0+bw, y0..y0+bh)` of `layer`, optionally fusing
/// sRGB -> linear -> sRGB conversion per pixel so untouched flat pixels skip all work.
#[allow(clippy::too_many_arguments)]
fn apply_terms_fused_sub(
    layer: &mut Layer,
    x0: usize,
    y0: usize,
    hf: &Field,
    t: &ReliefTerms,
    light: &Light,
    s: &ReliefShading,
    convert_srgb: bool,
    thin: Option<&[f32]>,
) {
    let lw = layer.width;
    let bw = t.width;
    let bh = t.height;
    let ext = layer.extent();
    let (cx, cy) = (ext.x + ext.w * 0.5, ext.y + ext.h * 0.5);
    let lref = light.dir_at(cx, cy, 0.0);
    let amb = s.ambient.clamp(0.0, 1.0);
    let dif = 1.0 - amb;
    let lcol = light.color.map(|c| c * light.intensity);
    let acol = s.ambient_color;
    let exp = gloss_exponent(s.gloss);
    let bprep = BlinnPrep::new(lref, exp);
    let flat = [0.0, 0.0, 1.0];
    let norm: [f32; 3] = if s.keep_flat {
        std::array::from_fn(|c| 1.0 / (amb * acol[c] + dif * lcol[c] * lref[2].max(0.0)).max(1e-3))
    } else {
        [1.0; 3]
    };
    let spec_off = if s.keep_flat && s.specular > 0.0 { s.specular * bprep.eval(flat, lref[2].max(0.0)) } else { 0.0 };
    let positioned = light.position.is_some();
    let density = layer.density;
    let origin = layer.origin;
    let strength = s.strength as f64;
    let skip_flat = s.keep_flat && !positioned;
    let has_spec = s.specular > 0.0;

    let slice = &mut layer.data[y0 * lw * 4..(y0 + bh) * lw * 4];
    par::rows_mut(slice, lw * 4, |ly, row| {
        let y = y0 + ly;
        let mut l = lref;
        for lx in 0..bw {
            let i = ly * bw + lx;
            let n = t.normals[i];
            let lit = t.lit[i];
            let open = t.open[i];
            if skip_flat && n[0] == 0.0 && n[1] == 0.0 && lit == 1.0 && open == 1.0 {
                continue;
            }
            let x = x0 + lx;
            if positioned {
                let px = origin.0 + (x as f64 + 0.5) / density;
                let py = origin.1 + (y as f64 + 0.5) / density;
                l = light.dir_at(px, py, hf.data[i] as f64 * strength);
            }
            let nl = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
            let spec = if has_spec {
                let b = if positioned { blinn(n, l, exp) } else { bprep.eval(n, nl) };
                s.specular * b * lit - spec_off
            } else {
                0.0
            };
            let p = &mut row[x * 4..x * 4 + 4];
            let a = p[3];
            let th = thin.map_or(0.0, |tb| tb[i]);
            if convert_srgb {
                let (lin_rgb, unpremul) = if a > 0.0 && a != 1.0 {
                    let inv = 1.0 / a;
                    (
                        [
                            color::srgb_to_linear_fast(p[0] * inv),
                            color::srgb_to_linear_fast(p[1] * inv),
                            color::srgb_to_linear_fast(p[2] * inv),
                        ],
                        true,
                    )
                } else {
                    (
                        [
                            color::srgb_to_linear_fast(p[0]),
                            color::srgb_to_linear_fast(p[1]),
                            color::srgb_to_linear_fast(p[2]),
                        ],
                        false,
                    )
                };
                // On near-white stock, thin blind-embossed strokes lose their lit side to
                // clipping; strengthen their shadow side and add a subtle fiber-compression
                // darkening on sloped shoulders, leaving broad shapes (th ≈ 0) untouched.
                let (sh_boost, shoulder_dark, white_w) = if th > 1e-3 {
                    let lum = luminance(lin_rgb);
                    let ws = smoothstep01((lum - 0.50) * (1.0 / 0.45));
                    let w = th * ws;
                    if w > 1e-3 {
                        let slope = smoothstep01((1.0 - n[2]).max(0.0).sqrt() * 1.5);
                        (0.78 * w, 0.16 * w * slope, w)
                    } else {
                        (0.0, 0.0, 0.0)
                    }
                } else {
                    (0.0, 0.0, 0.0)
                };
                let spec_a = if unpremul { 1.0 } else { a };
                for c in 0..3 {
                    let mut light_c = (amb * acol[c] * open + dif * lcol[c] * nl * lit) * norm[c];
                    if white_w > 0.0 {
                        if light_c < 1.0 {
                            light_c = (1.0 - (1.0 - light_c) * (1.0 + sh_boost)).max(0.0);
                            light_c *= 1.0 - shoulder_dark;
                        } else if shoulder_dark > 0.0 {
                            // On the lit shoulder of near-white stock, highlights clip to 1.0;
                            // gently pull down the compressed shoulder so the stroke edge reads.
                            let clipped = (lin_rgb[c] * light_c).min(1.0);
                            let toned = clipped * (1.0 - 0.85 * shoulder_dark);
                            light_c = toned / lin_rgb[c].max(1e-4);
                        }
                    }
                    let out = (lin_rgb[c] * light_c + spec * lcol[c] * spec_a).max(0.0);
                    let srgb = color::linear_to_srgb_fast(out);
                    p[c] = if unpremul { srgb * a } else { srgb };
                }
            } else {
                for c in 0..3 {
                    let light_c = (amb * acol[c] * open + dif * lcol[c] * nl * lit) * norm[c];
                    p[c] = (p[c] * light_c + spec * lcol[c] * a).max(0.0);
                }
            }
        }
    });
}

/// Direct separable Gaussian blur for packed RGBA pixels with `Edge::Extend`,
/// avoiding transposes by reading contiguous rows in the vertical pass.
fn blur_direct_rgba(data: &mut [[f32; 4]], w: usize, h: usize, sigma: f32) {
    if !(sigma > 0.0) || w == 0 || h == 0 {
        return;
    }
    let k = gauss_kernel_1d(sigma);
    let rad = k.len() / 2;
    let cw = k[rad];

    let mut tmp = vec![[0.0f32; 4]; w * h];
    par::rows_mut(&mut tmp, w, |y, out| {
        let src = &data[y * w..(y + 1) * w];
        let lo = rad.min(w);
        let hi = w.saturating_sub(rad).max(lo);
        let last = w as isize - 1;
        for (x, o) in out[..lo].iter_mut().enumerate() {
            let xi = x as isize;
            let s = src[x];
            let mut acc = [cw * s[0], cw * s[1], cw * s[2], cw * s[3]];
            for j in 1..=rad {
                let ji = j as isize;
                let a = src[(xi - ji).clamp(0, last) as usize];
                let b = src[(xi + ji).clamp(0, last) as usize];
                let wj = k[rad - j];
                for c in 0..4 {
                    acc[c] += wj * (a[c] + b[c]);
                }
            }
            *o = acc;
        }
        for x in lo..hi {
            let s = src[x];
            let mut acc = [cw * s[0], cw * s[1], cw * s[2], cw * s[3]];
            for j in 1..=rad {
                let a = src[x - j];
                let b = src[x + j];
                let wj = k[rad - j];
                for c in 0..4 {
                    acc[c] += wj * (a[c] + b[c]);
                }
            }
            out[x] = acc;
        }
        for x in hi..w {
            let xi = x as isize;
            let s = src[x];
            let mut acc = [cw * s[0], cw * s[1], cw * s[2], cw * s[3]];
            for j in 1..=rad {
                let ji = j as isize;
                let a = src[(xi - ji).clamp(0, last) as usize];
                let b = src[(xi + ji).clamp(0, last) as usize];
                let wj = k[rad - j];
                for c in 0..4 {
                    acc[c] += wj * (a[c] + b[c]);
                }
            }
            out[x] = acc;
        }
    });

    let last_y = h as isize - 1;
    par::rows_mut(data, w, |y, out| {
        let yi = y as isize;
        let center = &tmp[y * w..(y + 1) * w];
        for (o, s) in out.iter_mut().zip(center) {
            *o = [cw * s[0], cw * s[1], cw * s[2], cw * s[3]];
        }
        for j in 1..=rad {
            let ji = j as isize;
            let ya = (yi - ji).clamp(0, last_y) as usize;
            let yb = (yi + ji).clamp(0, last_y) as usize;
            let ra = &tmp[ya * w..(ya + 1) * w];
            let rb = &tmp[yb * w..(yb + 1) * w];
            let wj = k[rad - j];
            for x in 0..w {
                let a = ra[x];
                let b = rb[x];
                let o = &mut out[x];
                for c in 0..4 {
                    o[c] += wj * (a[c] + b[c]);
                }
            }
        }
    });
}

fn reduce2_rgba(src: &[[f32; 4]], w: usize, h: usize) -> (Vec<[f32; 4]>, usize, usize) {
    let rw = w.div_ceil(2);
    let rh = h.div_ceil(2);
    let mut out = vec![[0.0f32; 4]; rw * rh];
    par::rows_mut(&mut out, rw, |j, row| {
        let y0 = j * 2;
        let y1 = (y0 + 1).min(h - 1);
        let r0 = &src[y0 * w..(y0 + 1) * w];
        let r1 = &src[y1 * w..(y1 + 1) * w];
        let full = w / 2;
        for i in 0..full {
            let x0 = i * 2;
            let (a, b, c, d) = (r0[x0], r0[x0 + 1], r1[x0], r1[x0 + 1]);
            row[i] = [
                0.25 * (a[0] + b[0] + c[0] + d[0]),
                0.25 * (a[1] + b[1] + c[1] + d[1]),
                0.25 * (a[2] + b[2] + c[2] + d[2]),
                0.25 * (a[3] + b[3] + c[3] + d[3]),
            ];
        }
        if rw > full {
            let x0 = w - 1;
            let (a, c) = (r0[x0], r1[x0]);
            row[full] = [0.5 * (a[0] + c[0]), 0.5 * (a[1] + c[1]), 0.5 * (a[2] + c[2]), 0.5 * (a[3] + c[3])];
        }
    });
    (out, rw, rh)
}

/// Extracts and blurs the sub-rectangle `(px0..px0+pw, py0..py0+ph)` of `layer`,
/// returning `(buf, rw, rh, factor)` at reduced resolution when `sigma >= PYRAMID_ABOVE`.
fn reduced_blur_rgba_sub(
    layer: &Layer,
    px0: usize,
    py0: usize,
    pw: usize,
    ph: usize,
    sigma: f32,
) -> (Vec<[f32; 4]>, usize, usize, usize) {
    let lw = layer.width;
    if sigma < PYRAMID_ABOVE || pw < 8 || ph < 8 {
        let mut buf = vec![[0.0f32; 4]; pw * ph];
        par::rows_mut(&mut buf, pw, |sy, row| {
            let src = &layer.data[((py0 + sy) * lw + px0) * 4..((py0 + sy) * lw + px0 + pw) * 4];
            for (o, s) in row.iter_mut().zip(src.chunks_exact(4)) {
                *o = [s[0], s[1], s[2], s[3]];
            }
        });
        blur_direct_rgba(&mut buf, pw, ph, sigma);
        return (buf, pw, ph, 1);
    }
    // First 2x box reduction directly from layer.data (avoids full-res intermediate copy).
    let rw0 = pw.div_ceil(2);
    let rh0 = ph.div_ceil(2);
    let mut cur = vec![[0.0f32; 4]; rw0 * rh0];
    let full = pw / 2;
    par::rows_mut(&mut cur, rw0, |j, row| {
        let y0 = py0 + j * 2;
        let y1 = py0 + (j * 2 + 1).min(ph - 1);
        let r0 = &layer.data[(y0 * lw + px0) * 4..(y0 * lw + px0 + pw) * 4];
        let r1 = &layer.data[(y1 * lw + px0) * 4..(y1 * lw + px0 + pw) * 4];
        for (i, slot) in row[..full].iter_mut().enumerate() {
            let b0 = i * 8;
            let b1 = b0 + 4;
            *slot = [
                0.25 * (r0[b0] + r0[b1] + r1[b0] + r1[b1]),
                0.25 * (r0[b0 + 1] + r0[b1 + 1] + r1[b0 + 1] + r1[b1 + 1]),
                0.25 * (r0[b0 + 2] + r0[b1 + 2] + r1[b0 + 2] + r1[b1 + 2]),
                0.25 * (r0[b0 + 3] + r0[b1 + 3] + r1[b0 + 3] + r1[b1 + 3]),
            ];
        }
        if rw0 > full {
            let b0 = (pw - 1) * 4;
            row[full] = [
                0.5 * (r0[b0] + r1[b0]),
                0.5 * (r0[b0 + 1] + r1[b0 + 1]),
                0.5 * (r0[b0 + 2] + r1[b0 + 2]),
                0.5 * (r0[b0 + 3] + r1[b0 + 3]),
            ];
        }
    });
    let mut f = 2usize;
    let (mut cw, mut ch) = (rw0, rh0);
    while sigma / f as f32 >= PYRAMID_ABOVE && cw >= 8 && ch >= 8 {
        let (next, nw, nh) = reduce2_rgba(&cur, cw, ch);
        cur = next;
        cw = nw;
        ch = nh;
        f *= 2;
    }
    let f2 = (f * f) as f32;
    let rest = ((sigma * sigma - (f2 - 1.0) / 12.0 - f2 / 6.0).max(0.0)).sqrt() / f as f32;
    blur_direct_rgba(&mut cur, cw, ch, rest);
    (cur, cw, ch, f)
}

/// Finds the tight bounding box `(ax0, ay0, ax1, ay1)` inside `data` (`w x h`) where `v * k > 0`.
fn active_bbox(data: &[f32], w: usize, h: usize, k: f32) -> Option<(usize, usize, usize, usize)> {
    let row_bounds: Vec<(usize, usize)> = par::map(h, |y| {
        let r = &data[y * w..(y + 1) * w];
        let Some(a) = r.iter().position(|&v| v * k > 0.0) else {
            return (usize::MAX, 0);
        };
        let b = r.iter().rposition(|&v| v * k > 0.0).unwrap_or(a);
        (a, b + 1)
    });
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for (y, &(a, b)) in row_bounds.iter().enumerate() {
        if a < b {
            x0 = x0.min(a);
            x1 = x1.max(b);
            y0 = y0.min(y);
            y1 = y1.max(y + 1);
        }
    }
    (x0 < x1).then_some((x0, y0, x1, y1))
}

/// Irons a surface's own texture flat where it is pressed: mixes `layer` toward a
/// blurred copy (`radius` pixels) by `amount` times how far each pixel has moved,
/// `height / depth` (0 untouched, 1 fully pressed). This is what a die does to the
/// tooth of a sheet on the face it presses.
pub fn burnish(layer: &mut Layer, height: &Field, depth: f32, amount: f32, radius: f32) {
    if amount <= 0.0 || depth == 0.0 || radius < 0.3 {
        return;
    }
    let hf = on_grid_cow(height, layer);
    burnish_sub(layer, &hf, 0, 0, depth, amount, radius);
}

/// Burnishes `layer` using a height field positioned at `(hx0, hy0)` on `layer`.
pub(crate) fn burnish_sub(layer: &mut Layer, hf: &Field, hx0: usize, hy0: usize, depth: f32, amount: f32, radius: f32) {
    if amount <= 0.0 || depth == 0.0 || radius < 0.3 {
        return;
    }
    let k = amount.clamp(0.0, 1.0) / depth;
    let Some((ax0, ay0, ax1, ay1)) = active_bbox(&hf.data, hf.width, hf.height, k) else {
        return;
    };
    let (lw, lh) = (layer.width, layer.height);
    let (x0, y0) = (hx0 + ax0, hy0 + ay0);
    let (bw, bh) = (ax1 - ax0, ay1 - ay0);
    let pad = (radius * 3.5).ceil() as usize;
    let px0 = x0.saturating_sub(pad);
    let py0 = y0.saturating_sub(pad);
    let px1 = (x0 + bw + pad).min(lw);
    let py1 = (y0 + bh + pad).min(lh);
    let (pw, ph) = (px1 - px0, py1 - py0);

    let (blurred, rw, rh, factor) = reduced_blur_rgba_sub(layer, px0, py0, pw, ph, radius);
    let ox = x0 - px0;
    let oy = y0 - py0;
    let hw = hf.width;
    let slice = &mut layer.data[y0 * lw * 4..(y0 + bh) * lw * 4];
    if factor == 1 {
        par::rows_mut(slice, lw * 4, |ly, row| {
            let srow = &blurred[(oy + ly) * rw..(oy + ly + 1) * rw];
            let hrow = &hf.data[(ay0 + ly) * hw + ax0..(ay0 + ly) * hw + ax1];
            for lx in 0..bw {
                let t = (hrow[lx] * k).clamp(0.0, 1.0);
                if t <= 0.0 {
                    continue;
                }
                let di = (x0 + lx) * 4;
                let s = srow[ox + lx];
                for c in 0..4 {
                    row[di + c] += (s[c] - row[di + c]) * t;
                }
            }
        });
    } else {
        let tx = expand_taps(pw, factor, rw);
        let ty = expand_taps(ph, factor, rh);
        par::rows_mut(slice, lw * 4, |ly, row| {
            let (r0, r1, fy) = ty[oy + ly];
            let a_row = &blurred[r0 * rw..(r0 + 1) * rw];
            let b_row = &blurred[r1 * rw..(r1 + 1) * rw];
            let hrow = &hf.data[(ay0 + ly) * hw + ax0..(ay0 + ly) * hw + ax1];
            for lx in 0..bw {
                let t = (hrow[lx] * k).clamp(0.0, 1.0);
                if t <= 0.0 {
                    continue;
                }
                let (c0, c1, fx) = tx[ox + lx];
                let (p00, p01, p10, p11) = (a_row[c0], a_row[c1], b_row[c0], b_row[c1]);
                let di = (x0 + lx) * 4;
                for c in 0..4 {
                    let top = p00[c] + (p01[c] - p00[c]) * fx;
                    let bot = p10[c] + (p11[c] - p10[c]) * fx;
                    let s = top + (bot - top) * fy;
                    row[di + c] += (s - row[di + c]) * t;
                }
            }
        });
    }
}

/// Converts a sub-rectangle `(x0..x0+bw, y0..y0+bh)` of premultiplied sRGB `layer` to linear.
pub(crate) fn to_linear_sub(layer: &mut Layer, x0: usize, y0: usize, bw: usize, bh: usize) {
    let lw = layer.width;
    let slice = &mut layer.data[y0 * lw * 4..(y0 + bh) * lw * 4];
    par::rows_mut(slice, lw * 4, |_, row| {
        for p in row[x0 * 4..(x0 + bw) * 4].chunks_exact_mut(4) {
            let a = p[3];
            if a > 0.0 && a != 1.0 {
                let inv = 1.0 / a;
                for c in &mut p[..3] {
                    *c = color::srgb_to_linear_fast(*c * inv) * a;
                }
            } else {
                for c in &mut p[..3] {
                    *c = color::srgb_to_linear_fast(*c);
                }
            }
        }
    });
}

/// Converts a sub-rectangle `(x0..x0+bw, y0..y0+bh)` of premultiplied linear `layer` to sRGB.
pub(crate) fn to_srgb_sub(layer: &mut Layer, x0: usize, y0: usize, bw: usize, bh: usize) {
    let lw = layer.width;
    let slice = &mut layer.data[y0 * lw * 4..(y0 + bh) * lw * 4];
    par::rows_mut(slice, lw * 4, |_, row| {
        for p in row[x0 * 4..(x0 + bw) * 4].chunks_exact_mut(4) {
            let a = p[3];
            if a > 0.0 && a != 1.0 {
                let inv = 1.0 / a;
                for c in &mut p[..3] {
                    *c = color::linear_to_srgb_fast(*c * inv) * a;
                }
            } else {
                for c in &mut p[..3] {
                    *c = color::linear_to_srgb_fast(*c);
                }
            }
        }
    });
}

/// Builds a `Rect` describing the document-space extent of sub-window `(x0, y0, bw, bh)`.
pub(crate) fn sub_extent(layer: &Layer, x0: usize, y0: usize, bw: usize, bh: usize) -> Rect {
    let inv = 1.0 / layer.density;
    Rect::new(layer.origin.0 + x0 as f64 * inv, layer.origin.1 + y0 as f64 * inv, bw as f64 * inv, bh as f64 * inv)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::{Color, Rect};

    fn bump(n: usize) -> Field {
        let mut f = Field::new(n, n, Rect::new(0.0, 0.0, n as f64, n as f64));
        let c = n as f32 / 2.0;
        for y in 0..n {
            for x in 0..n {
                let d = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)).sqrt();
                f.data[y * n + x] = (8.0 - d).clamp(0.0, 4.0);
            }
        }
        f
    }

    #[test]
    fn flat_stays_its_color_and_slopes_change() {
        let n = 48;
        let mut l = Layer::filled(n, n, 1.0, Color::rgb(0.6, 0.5, 0.4));
        let before = l.pixel(2, 2);
        shade_relief(&mut l, &bump(n), &Light::default(), &ReliefShading::default());
        let after = l.pixel(2, 2);
        for c in 0..4 {
            assert!((before[c] - after[c]).abs() < 2e-3, "{before:?} {after:?}");
        }
        // Light from the top left: the upper-left slope is lighter, the lower-right darker.
        let c = n / 2;
        assert!(l.pixel(c - 6, c - 6)[0] > before[0] + 0.05);
        assert!(l.pixel(c + 6, c + 6)[0] < before[0] - 0.05);
    }

    #[test]
    fn shadow_falls_away_from_the_light() {
        // A wall along x = 20; light from the left, low.
        let (w, h) = (64, 8);
        let mut hp = vec![0.0f32; w * h];
        for y in 0..h {
            hp[y * w + 20] = 10.0;
        }
        let tan_e = 0.5;
        let d = shadow_depth(&hp, w, h, -1.0, 0.0, tan_e);
        // Right of the wall: shadowed out to 10 / 0.5 = 20 px.
        assert!(d[4 * w + 30] > 0.0 && d[4 * w + 39] > 0.0);
        assert!(d[4 * w + 42] < 0.0);
        // Left of the wall (light side): lit.
        assert!(d[4 * w + 10] < 0.0);
        // Diagonal light from the top left also works.
        let d = shadow_depth(&hp, w, h, -1.0, -0.3, tan_e);
        assert!(d[4 * w + 30] > 0.0 && d[4 * w + 10] < 0.0);
    }
}
