//! Shared helpers for imagekit ops: content bounds, growing layers, sampling,
//! compositing, masks, shadows and small signed-distance shapes.
//!
//! Every op in this crate lights its objects from the top left, so shadows fall down
//! and to the right unless the caller says otherwise.

use doodla_core::blur::{self, Edge};
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::{Color, Layer, par};

/// Unit vector in the image plane pointing toward the light (up and to the left).
pub const LIGHT: [f32; 2] = [-0.6, -0.8];

/// A pixel rectangle `[x0, x1) x [y0, y1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Bounds {
    /// Left column.
    pub x0: usize,
    /// Top row.
    pub y0: usize,
    /// One past the right column.
    pub x1: usize,
    /// One past the bottom row.
    pub y1: usize,
}

impl Bounds {
    /// Width in pixels.
    pub fn w(&self) -> usize {
        self.x1 - self.x0
    }
    /// Height in pixels.
    pub fn h(&self) -> usize {
        self.y1 - self.y0
    }
    /// The shorter side in pixels.
    pub fn min_side(&self) -> f32 {
        self.w().min(self.h()) as f32
    }
    /// The whole layer.
    pub fn of(l: &Layer) -> Self {
        Self { x0: 0, y0: 0, x1: l.width, y1: l.height }
    }
}

/// Pixel bounds of everything with alpha above `thr`, or `None` for an empty layer.
pub fn alpha_bounds(l: &Layer, thr: f32) -> Option<Bounds> {
    let w = l.width;
    let rows: Vec<Option<(usize, usize)>> = par::map(l.height, |y| {
        let r = l.row(y);
        let lo = (0..w).find(|&x| r[x * 4 + 3] > thr)?;
        let hi = (0..w).rev().find(|&x| r[x * 4 + 3] > thr)? + 1;
        Some((lo, hi))
    });
    let mut b: Option<Bounds> = None;
    for (y, r) in rows.iter().enumerate() {
        if let Some((lo, hi)) = *r {
            b = Some(match b {
                None => Bounds { x0: lo, y0: y, x1: hi, y1: y + 1 },
                Some(b) => Bounds { x0: b.x0.min(lo), y0: b.y0, x1: b.x1.max(hi), y1: y + 1 },
            });
        }
    }
    b
}

/// Pixel bounds of everything with alpha above `thr` and above `0.0` in one pass.
pub fn alpha_bounds_dual(l: &Layer, thr: f32) -> (Option<Bounds>, Option<Bounds>) {
    let w = l.width;
    type RowSpan = Option<(usize, usize)>;
    let rows: Vec<(RowSpan, RowSpan)> = par::map(l.height, |y| {
        let r = l.row(y);
        let mut lo0 = usize::MAX;
        let mut hi0 = 0usize;
        let mut lot = usize::MAX;
        let mut hit = 0usize;
        for x in 0..w {
            let a = r[x * 4 + 3];
            if a > 0.0 {
                if lo0 == usize::MAX {
                    lo0 = x;
                }
                hi0 = x + 1;
                if a > thr {
                    if lot == usize::MAX {
                        lot = x;
                    }
                    hit = x + 1;
                }
            }
        }
        let r0 = (lo0 != usize::MAX).then_some((lo0, hi0));
        let rt = (lot != usize::MAX).then_some((lot, hit));
        (rt, r0)
    });
    let mut bt: Option<Bounds> = None;
    let mut b0: Option<Bounds> = None;
    for (y, &(rt, r0)) in rows.iter().enumerate() {
        if let Some((lo, hi)) = rt {
            bt = Some(match bt {
                None => Bounds { x0: lo, y0: y, x1: hi, y1: y + 1 },
                Some(b) => Bounds { x0: b.x0.min(lo), y0: b.y0, x1: b.x1.max(hi), y1: y + 1 },
            });
        }
        if let Some((lo, hi)) = r0 {
            b0 = Some(match b0 {
                None => Bounds { x0: lo, y0: y, x1: hi, y1: y + 1 },
                Some(b) => Bounds { x0: b.x0.min(lo), y0: b.y0, x1: b.x1.max(hi), y1: y + 1 },
            });
        }
    }
    (bt, b0)
}

/// Returns true if every pixel inside `b` has alpha >= `thr` and every pixel outside has alpha < `thr`.
pub fn is_solid_rect(l: &Layer, b: Bounds, thr: f32) -> bool {
    let w = l.width;
    let ok = par::map(l.height, |y| {
        let r = l.row(y);
        if y < b.y0 || y >= b.y1 {
            (0..w).all(|x| r[x * 4 + 3] < thr)
        } else {
            (0..b.x0).all(|x| r[x * 4 + 3] < thr)
                && (b.x0..b.x1).all(|x| r[x * 4 + 3] >= thr)
                && (b.x1..w).all(|x| r[x * 4 + 3] < thr)
        }
    });
    ok.into_iter().all(|v| v)
}

/// Refuses a `w x h` pixel raster that would be absurdly large for `op`.
pub fn check_raster(op: &str, what: &str, w: usize, h: usize) -> doodla_core::Result<()> {
    doodla_core::op::check_grid(op, what, w, h, doodla_core::op::MAX_PIXELS)?;
    doodla_core::op::check_alloc(op, what, w * h, 16, doodla_core::op::MAX_BYTES)?;
    Ok(())
}

/// Adds transparent pixels around `l`: `add` is (left, top, right, bottom). The origin
/// moves so the existing pixels keep their document position. `op` names the caller
/// in the error when the grown layer would be absurdly large.
pub fn pad(op: &str, l: &mut Layer, add: [usize; 4]) -> doodla_core::Result<()> {
    if add == [0; 4] {
        return Ok(());
    }
    let (ow, oh) = (l.width, l.height);
    let nw = ow.saturating_add(add[0]).saturating_add(add[2]);
    let nh = oh.saturating_add(add[1]).saturating_add(add[3]);
    check_raster(op, "grown layer", nw, nh)?;
    let mut out = Layer::new(nw, nh, l.density);
    out.origin = (l.origin.0 - add[0] as f64 / l.density, l.origin.1 - add[1] as f64 / l.density);
    let src = &l.data;
    par::rows_mut(&mut out.data, nw * 4, |y, row| {
        if y < add[1] || y >= add[1] + oh {
            return;
        }
        let sy = y - add[1];
        row[add[0] * 4..(add[0] + ow) * 4].copy_from_slice(&src[sy * ow * 4..(sy + 1) * ow * 4]);
    });
    *l = out;
    Ok(())
}

/// Grows `l` just enough that `need` pixels (left, top, right, bottom) of empty space
/// surround the content bounds `b` (the `alpha > 0` bounds). Returns how many pixels
/// were added on the left and top.
pub fn ensure_margin_with_bounds(
    op: &str,
    l: &mut Layer,
    b: Bounds,
    need: [f32; 4],
) -> doodla_core::Result<(usize, usize)> {
    let have = [b.x0, b.y0, l.width - b.x1, l.height - b.y1];
    let add: [usize; 4] = std::array::from_fn(|i| (need[i].clamp(0.0, 1.0e12).ceil() as usize).saturating_sub(have[i]));
    pad(op, l, add)?;
    Ok((add[0], add[1]))
}

/// The alpha channel of a layer, extracted in parallel.
pub fn alpha_of(l: &Layer) -> Vec<f32> {
    let (w, h) = (l.width, l.height);
    let mut out = vec![0.0f32; w * h];
    let src = &l.data;
    par::rows_mut(&mut out, w, |y, row| {
        let s = &src[y * w * 4..(y + 1) * w * 4];
        for (x, o) in row.iter_mut().enumerate() {
            *o = s[x * 4 + 3];
        }
    });
    out
}

/// Bilinear sample of a premultiplied layer at continuous pixel coordinates (pixel
/// centers at `i + 0.5`); transparent outside.
#[inline]
pub fn sample(l: &Layer, x: f32, y: f32) -> [f32; 4] {
    let (w, h) = (l.width, l.height);
    let fx = x - 0.5;
    let fy = y - 0.5;
    if fx <= -1.0 || fy <= -1.0 || fx >= w as f32 || fy >= h as f32 {
        return [0.0; 4];
    }
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let (xi, yi) = (x0 as isize, y0 as isize);
    if xi >= 0 && yi >= 0 && (xi as usize) + 1 < w && (yi as usize) + 1 < h {
        let x = xi as usize;
        let y = yi as usize;
        let i00 = (y * w + x) * 4;
        let i01 = i00 + 4;
        let i10 = i00 + w * 4;
        let i11 = i10 + 4;
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w01 = tx * (1.0 - ty);
        let w10 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let d = &l.data;
        return [
            d[i00] * w00 + d[i01] * w01 + d[i10] * w10 + d[i11] * w11,
            d[i00 + 1] * w00 + d[i01 + 1] * w01 + d[i10 + 1] * w10 + d[i11 + 1] * w11,
            d[i00 + 2] * w00 + d[i01 + 2] * w01 + d[i10 + 2] * w10 + d[i11 + 2] * w11,
            d[i00 + 3] * w00 + d[i01 + 3] * w01 + d[i10 + 3] * w10 + d[i11 + 3] * w11,
        ];
    }
    let mut acc = [0.0f32; 4];
    for (dy, wy) in [(0isize, 1.0 - ty), (1, ty)] {
        let yy = yi + dy;
        if yy < 0 || yy >= h as isize || wy <= 0.0 {
            continue;
        }
        for (dx, wx) in [(0isize, 1.0 - tx), (1, tx)] {
            let xx = xi + dx;
            if xx < 0 || xx >= w as isize || wx <= 0.0 {
                continue;
            }
            let i = (yy as usize * w + xx as usize) * 4;
            let k = wx * wy;
            for c in 0..4 {
                acc[c] += l.data[i + c] * k;
            }
        }
    }
    acc
}

/// Bilinear sample of a one-channel mask at continuous pixel coordinates; zero outside.
#[inline]
pub fn sample_mask(m: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let fx = x - 0.5;
    let fy = y - 0.5;
    if fx <= -1.0 || fy <= -1.0 || fx >= w as f32 || fy >= h as f32 {
        return 0.0;
    }
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let (xi, yi) = (x0 as isize, y0 as isize);
    if xi >= 0 && yi >= 0 && (xi as usize) + 1 < w && (yi as usize) + 1 < h {
        let i00 = yi as usize * w + xi as usize;
        let i10 = i00 + w;
        let a = m[i00] + (m[i00 + 1] - m[i00]) * tx;
        let b = m[i10] + (m[i10 + 1] - m[i10]) * tx;
        return a + (b - a) * ty;
    }
    let at = |i: isize, j: isize| -> f32 {
        if i < 0 || j < 0 || i >= w as isize || j >= h as isize { 0.0 } else { m[j as usize * w + i as usize] }
    };
    let a = at(xi, yi) + (at(xi + 1, yi) - at(xi, yi)) * tx;
    let b = at(xi, yi + 1) + (at(xi + 1, yi + 1) - at(xi, yi + 1)) * tx;
    a + (b - a) * ty
}

/// Source-over of a premultiplied pixel.
#[inline]
pub fn over(dst: &mut [f32], src: [f32; 4]) {
    let k = 1.0 - src[3];
    for c in 0..4 {
        dst[c] = src[c] + dst[c] * k;
    }
}

/// A straight color times a coverage, premultiplied.
#[inline]
pub fn premul(rgb: [f32; 3], a: f32) -> [f32; 4] {
    [rgb[0] * a, rgb[1] * a, rgb[2] * a, a]
}

/// The straight RGB of a color.
#[inline]
pub fn rgb(c: Color) -> [f32; 3] {
    [c.r, c.g, c.b]
}

/// Linear interpolation of two RGB triples.
#[inline]
pub fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Scales an RGB triple.
#[inline]
pub fn scale3(a: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

/// Hermite smoothstep from `e0` to `e1` (either order).
#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Coverage of a signed distance in pixels (positive inside), antialiased over one pixel.
#[inline]
pub fn cover(sd: f32) -> f32 {
    (sd + 0.5).clamp(0.0, 1.0)
}

/// Gaussian blur of a one-channel mask, transparent beyond the edges.
pub fn blur_mask(m: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma > 0.05 {
        blur::gaussian_planes::<1>(m, w, h, sigma, sigma, Edge::Transparent);
    }
}

/// The mask moved by `(dx, dy)` pixels (bilinear), zero where nothing moves in.
pub fn shifted(m: &[f32], w: usize, h: usize, dx: f32, dy: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let sy = y as f32 + 0.5 - dy;
        for (x, o) in row.iter_mut().enumerate() {
            *o = sample_mask(m, w, h, x as f32 + 0.5 - dx, sy);
        }
    });
    out
}

/// A soft shadow of `alpha`: moved by `(dx, dy)`, blurred by `sigma` pixels and scaled
/// by `opacity`.
pub fn cast(alpha: &[f32], w: usize, h: usize, dx: f32, dy: f32, sigma: f32, opacity: f32) -> Vec<f32> {
    let mut m = if dx == 0.0 && dy == 0.0 { alpha.to_vec() } else { shifted(alpha, w, h, dx, dy) };
    blur_mask(&mut m, w, h, sigma);
    par::chunks_mut(&mut m, 4096, |_, chunk| {
        for v in chunk {
            *v = (*v * opacity).clamp(0.0, 1.0);
        }
    });
    m
}

/// Combines shadow masks as overlapping translucent layers (`1 - prod(1 - m)`).
pub fn screen_into(acc: &mut [f32], m: &[f32]) {
    par::chunks_mut(acc, 4096, |i, chunk| {
        let b = &m[i * 4096..i * 4096 + chunk.len()];
        for (a, &bv) in chunk.iter_mut().zip(b) {
            *a = 1.0 - (1.0 - *a) * (1.0 - bv);
        }
    });
}

/// Puts a shadow of color `c` with coverage `mask` underneath the layer's pixels.
pub fn put_under(l: &mut Layer, mask: &[f32], c: Color) {
    let w = l.width;
    let sc = rgb(c);
    par::rows_mut(&mut l.data, w * 4, |y, row| {
        let mrow = &mask[y * w..(y + 1) * w];
        for x in 0..w {
            let px = &mut row[x * 4..x * 4 + 4];
            let k = 1.0 - px[3];
            if k <= 0.0 {
                continue;
            }
            let m = mrow[x] * c.a;
            if m <= 0.0 {
                continue;
            }
            let mk = m * k;
            px[0] += sc[0] * mk;
            px[1] += sc[1] * mk;
            px[2] += sc[2] * mk;
            px[3] += mk;
        }
    });
}

/// Puts a pre-blurred shadow mask underneath `l`, shifted by `(dx, dy)` and scaled by `opacity`,
/// without allocating a separate shifted buffer.
pub fn put_under_shifted(l: &mut Layer, mask: &[f32], dx: f32, dy: f32, opacity: f32, c: Color) {
    let (w, h) = (l.width, l.height);
    let sc = rgb(c);
    let op = opacity * c.a;
    par::rows_mut(&mut l.data, w * 4, |y, row| {
        let sy = y as f32 + 0.5 - dy;
        if sy <= -0.5 || sy >= h as f32 + 0.5 {
            return;
        }
        for x in 0..w {
            let px = &mut row[x * 4..x * 4 + 4];
            let k = 1.0 - px[3];
            if k <= 0.0 {
                continue;
            }
            let m = (sample_mask(mask, w, h, x as f32 + 0.5 - dx, sy) * op).clamp(0.0, 1.0);
            if m <= 0.0 {
                continue;
            }
            let mk = m * k;
            px[0] += sc[0] * mk;
            px[1] += sc[1] * mk;
            px[2] += sc[2] * mk;
            px[3] += mk;
        }
    });
}

/// Fractal gradient noise in roughly `-1..1` at `(x, y)` in units of the base cell.
#[inline]
pub fn fbm(n: &Noise, x: f64, y: f64, octaves: f32) -> f32 {
    n.fbm2(NoiseKind::Gradient, x, y, octaves, 0.5)
}

/// Signed distance (positive inside) to a rounded rectangle centered at the origin
/// with half sizes `hx`, `hy` and corner radius `r`.
#[inline]
pub fn rounded_rect_sd(px: f32, py: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let r = r.min(hx).min(hy).max(0.0);
    let qx = px.abs() - (hx - r);
    let qy = py.abs() - (hy - r);
    let outside = qx.max(0.0).hypot(qy.max(0.0));
    let inside = qx.max(qy).min(0.0);
    r - outside - inside
}

/// Distance from `p` to the segment `a`-`b`, and the parameter of the closest point.
#[inline]
pub fn seg_dist(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> (f32, f32) {
    let (vx, vy) = (bx - ax, by - ay);
    let len2 = vx * vx + vy * vy;
    let t = if len2 > 0.0 { (((px - ax) * vx + (py - ay) * vy) / len2).clamp(0.0, 1.0) } else { 0.0 };
    ((px - ax - vx * t).hypot(py - ay - vy * t), t)
}

/// Parses a `sides` argument: `"all"` or any of top, bottom, left, right separated by
/// spaces, commas or `+`. Returns `[left, top, right, bottom]`.
pub fn parse_sides(op: &str, s: &str) -> doodla_core::Result<[bool; 4]> {
    let mut out = [false; 4];
    for word in s.split(|c: char| c == ',' || c == '+' || c.is_whitespace()).filter(|w| !w.is_empty()) {
        match word.to_ascii_lowercase().as_str() {
            "all" => out = [true; 4],
            "left" => out[0] = true,
            "top" => out[1] = true,
            "right" => out[2] = true,
            "bottom" => out[3] = true,
            other => {
                let hint = doodla_core::op::did_you_mean(other, ["all", "top", "bottom", "left", "right"].into_iter());
                return Err(doodla_core::Error::value(format!(
                    "{op}: sides takes 'all' or any of top, bottom, left, right; got '{other}'.{hint}"
                )));
            }
        }
    }
    if out == [false; 4] {
        return Err(doodla_core::Error::value(format!("{op}: sides is empty; use 'all' or e.g. 'top bottom'")));
    }
    Ok(out)
}

/// Draws into `l` a shape given by a function returning a premultiplied color for each
/// pixel center (in layer pixel coordinates) inside the pixel rectangle `[x0, x1) x
/// [y0, y1)`, clipped to the layer. The color is composited source-over.
pub fn paint(l: &mut Layer, rect: [f32; 4], f: impl Fn(f32, f32) -> [f32; 4] + Sync + Send) {
    let (w, h) = (l.width as f32, l.height as f32);
    let x0 = rect[0].floor().clamp(0.0, w) as usize;
    let y0 = rect[1].floor().clamp(0.0, h) as usize;
    let x1 = rect[2].ceil().clamp(0.0, w) as usize;
    let y1 = rect[3].ceil().clamp(0.0, h) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let stride = l.width * 4;
    let band = &mut l.data[y0 * stride..y1 * stride];
    par::rows_mut(band, stride, |j, row| {
        let y = (y0 + j) as f32 + 0.5;
        for x in x0..x1 {
            let c = f(x as f32 + 0.5, y);
            if c[3] != 0.0 || c[0] != 0.0 || c[1] != 0.0 || c[2] != 0.0 {
                over(&mut row[x * 4..x * 4 + 4], c);
            }
        }
    });
}

/// Like [`paint`], but the function edits the destination pixel directly.
pub fn edit(l: &mut Layer, rect: [f32; 4], f: impl Fn(f32, f32, &mut [f32]) + Sync + Send) {
    let (w, h) = (l.width as f32, l.height as f32);
    let x0 = rect[0].floor().clamp(0.0, w) as usize;
    let y0 = rect[1].floor().clamp(0.0, h) as usize;
    let x1 = rect[2].ceil().clamp(0.0, w) as usize;
    let y1 = rect[3].ceil().clamp(0.0, h) as usize;
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let stride = l.width * 4;
    let band = &mut l.data[y0 * stride..y1 * stride];
    par::rows_mut(band, stride, |j, row| {
        let y = (y0 + j) as f32 + 0.5;
        for x in x0..x1 {
            f(x as f32 + 0.5, y, &mut row[x * 4..x * 4 + 4]);
        }
    });
}

/// A small one-channel raster positioned in a layer's pixel space, used to build
/// shadows of drawn objects without touching the whole layer.
pub struct Patch {
    /// Left pixel of the patch in layer pixels.
    pub x0: i64,
    /// Top pixel of the patch in layer pixels.
    pub y0: i64,
    /// Width.
    pub w: usize,
    /// Height.
    pub h: usize,
    /// Coverage values.
    pub data: Vec<f32>,
}

impl Patch {
    /// A patch covering `rect` (x0, y0, x1, y1 in layer pixels) filled by `f` at pixel centers.
    pub fn new(rect: [f32; 4], f: impl Fn(f32, f32) -> f32 + Sync + Send) -> Self {
        let x0 = rect[0].floor() as i64;
        let y0 = rect[1].floor() as i64;
        let w = (rect[2].ceil() as i64 - x0).max(1) as usize;
        let h = (rect[3].ceil() as i64 - y0).max(1) as usize;
        let mut data = vec![0.0f32; w * h];
        par::rows_mut(&mut data, w, |j, row| {
            let y = (y0 + j as i64) as f32 + 0.5;
            for (i, v) in row.iter_mut().enumerate() {
                *v = f((x0 + i as i64) as f32 + 0.5, y);
            }
        });
        Self { x0, y0, w, h, data }
    }

    /// Like [`Patch::new`], with `rect` first clipped to a `w x h` layer grown by
    /// `margin` pixels on every side (what a blur and offset of the patch can still
    /// carry onto the layer). Refuses an absurdly large patch.
    pub fn within(
        op: &str,
        w: usize,
        h: usize,
        rect: [f32; 4],
        margin: f32,
        f: impl Fn(f32, f32) -> f32 + Sync + Send,
    ) -> doodla_core::Result<Self> {
        let m = margin.max(0.0);
        let r = [
            rect[0].max(-m),
            rect[1].max(-m),
            rect[2].min(w as f32 + m).max(rect[0].max(-m)),
            rect[3].min(h as f32 + m).max(rect[1].max(-m)),
        ];
        // Counted with room for a blur of up to `margin` around it.
        let pw = (r[2].ceil() - r[0].floor()).max(1.0) + 2.0 * m;
        let ph = (r[3].ceil() - r[1].floor()).max(1.0) + 2.0 * m;
        let pw = doodla_core::op::check_count_f64(op, "shadow patch width", pw as f64, doodla_core::op::MAX_PIXELS)?;
        let ph = doodla_core::op::check_count_f64(op, "shadow patch height", ph as f64, doodla_core::op::MAX_PIXELS)?;
        check_raster(op, "shadow patch", pw, ph)?;
        Ok(Self::new(r, f))
    }

    /// Sample at layer pixel coordinates (bilinear, zero outside).
    #[inline]
    pub fn at(&self, x: f32, y: f32) -> f32 {
        sample_mask(&self.data, self.w, self.h, x - self.x0 as f32, y - self.y0 as f32)
    }

    /// The patch as a shadow: blurred by `sigma` and grown so the blur has room.
    pub fn blurred(&self, sigma: f32) -> Patch {
        let m = (sigma * 3.0).ceil() as usize + 1;
        let (w, h) = (self.w + 2 * m, self.h + 2 * m);
        let mut data = vec![0.0f32; w * h];
        for y in 0..self.h {
            data[(y + m) * w + m..(y + m) * w + m + self.w].copy_from_slice(&self.data[y * self.w..(y + 1) * self.w]);
        }
        blur_mask(&mut data, w, h, sigma);
        Patch { x0: self.x0 - m as i64, y0: self.y0 - m as i64, w, h, data }
    }

    /// Darkens `l` with this patch as a shadow mask moved by `(dx, dy)` pixels.
    pub fn shade(&self, l: &mut Layer, dx: f32, dy: f32, opacity: f32, c: Color) {
        let rect = [
            self.x0 as f32 + dx,
            self.y0 as f32 + dy,
            self.x0 as f32 + dx + self.w as f32,
            self.y0 as f32 + dy + self.h as f32,
        ];
        let col = rgb(c);
        paint(l, rect, |x, y| {
            let m = self.at(x - dx, y - dy) * opacity * c.a;
            premul(col, m.clamp(0.0, 1.0))
        });
    }
}
