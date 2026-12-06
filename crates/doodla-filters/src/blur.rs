//! Blurs: Gaussian (constant or per-pixel radius), box, motion, spin and zoom.
//!
//! All of them model light, so by default they run in linear light.

use crate::sep;
use crate::simd;
use crate::util::{self, idx, sample4};
use doodla_core::Layer;
use doodla_core::blur::{self as core_blur, Edge};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Scalar, Value};
use doodla_core::par;

/// Adds the blur ops.
pub fn register(reg: &mut Registry) {
    for op in [BLUR, BOX_BLUR, MOTION_BLUR, SPIN_BLUR, ZOOM_BLUR] {
        reg.add(op);
    }
}

const F: &str = "filters";

/// Edge choices for every blur: `auto` repeats the edge pixels outward, so a photo
/// keeps its edges and artwork that runs off the layer stays solid where it is cut
/// (empty edge pixels repeat as empty, so artwork away from the edge is unaffected).
pub const EDGES: [&str; 4] = ["auto", "transparent", "extend", "wrap"];

pub(crate) const EDGES_DOC: &str = "Beyond the layer edge: auto (the edge pixels repeat; artwork cut by the edge stays solid), transparent (fades at the edge), extend or wrap (for tiles).";

/// Resolves an `edges` argument for a layer. `auto` reads only the edge pixels
/// themselves, so a region of a render decides it the same way as the whole.
pub fn edge_for(_layer: &Layer, name: &str) -> Edge {
    match name {
        "auto" => Edge::Extend,
        n => Edge::from_name(n).unwrap_or_default(),
    }
}

/// Gaussian blur.
pub const BLUR: OpSpec = OpSpec {
    name: "blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Gaussian blur. The radius is the standard deviation, as in CSS blur(); pass a Field to blur some places more than others (depth of field from a mask).",
    params: &[
        ParamSpec::length("radius", 4.0)
            .varying()
            .range(0.0, 1.0e5)
            .sweep(0.0, 40.0)
            .doc("Blur radius (Gaussian standard deviation) in document units, or a Field of radii."),
        ParamSpec::bool("linear", true).doc("Blur in linear light, like real defocus. False blurs the encoded values."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: blur_op,
};

fn blur_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let radius = p.len_scalar("radius");
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    // A flat Field is the same blur as a number: give it the same kernel.
    let flat = match radius.constant() {
        Some(r) => Some(r as f32),
        None => {
            let r = radius.on_grid_of(layer);
            let r0 = r.first().copied().unwrap_or(0.0);
            r.iter().all(|&v| v == r0).then_some(r0)
        }
    };
    match flat {
        Some(r) => {
            let r = if r > 0.0 { r.min((util::MAX_RADIUS * layer.density) as f32) } else { 0.0 };
            if r > 0.0 && layer.width > 0 && layer.height > 0 {
                let (w, h) = (layer.width, layer.height);
                util::in_linear(layer, linear, |l| {
                    let mut tmp = vec![0.0f32; l.data.len()];
                    sep::gauss_planes_in_place::<4>(&mut l.data, &mut tmp, w, h, r, edge);
                });
            }
        }
        None => blur_varying(layer, &radius, edge, linear),
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Fast inline bilinear sampling for RGBA buffers

#[inline(always)]
fn sample4_fast(src: &[f32], w: usize, h: usize, x: f32, y: f32, edge: Edge) -> [f32; 4] {
    let u = x - 0.5;
    let v = y - 0.5;
    if u >= 0.0 && v >= 0.0 {
        let ix = u as usize;
        let iy = v as usize;
        if ix + 1 < w && iy + 1 < h {
            let fx = u - ix as f32;
            let fy = v - iy as f32;
            let omx = 1.0 - fx;
            let omy = 1.0 - fy;
            let w00 = omx * omy;
            let w01 = fx * omy;
            let w10 = omx * fy;
            let w11 = fx * fy;
            let r0 = (iy * w + ix) * 4;
            let r1 = r0 + w * 4;
            unsafe {
                let p00 = src.as_ptr().add(r0);
                let p01 = p00.add(4);
                let p10 = src.as_ptr().add(r1);
                let p11 = p10.add(4);
                return [
                    w00 * *p00 + w01 * *p01 + w10 * *p10 + w11 * *p11,
                    w00 * *p00.add(1) + w01 * *p01.add(1) + w10 * *p10.add(1) + w11 * *p11.add(1),
                    w00 * *p00.add(2) + w01 * *p01.add(2) + w10 * *p10.add(2) + w11 * *p11.add(2),
                    w00 * *p00.add(3) + w01 * *p01.add(3) + w10 * *p10.add(3) + w11 * *p11.add(3),
                ];
            }
        }
    }
    sample4(src, w, h, x, y, edge)
}

// ---------------------------------------------------------------------------
// Variable-radius Gaussian

/// A Gaussian level of the pyramid: the image blurred to variance `var` (full-res
/// pixels squared), stored on the centered grid `g` (cells of `g.f` pixels starting
/// `g.ox`, `g.oy` full-res pixels before the image).
struct Level {
    var: f32,
    g: sep::Grid,
    inv_f: f32,
    data: Vec<f32>,
}

impl Level {
    /// The level reconstructed at full-resolution pixel `(x, y)`.
    #[inline(always)]
    fn at(&self, x: usize, y: usize, edge: Edge) -> [f32; 4] {
        if self.g.f == 1 {
            let i = (y * self.g.w + x) * 4;
            return [self.data[i], self.data[i + 1], self.data[i + 2], self.data[i + 3]];
        }
        sample4_fast(
            &self.data,
            self.g.w,
            self.g.h,
            (x as f32 + 0.5 + self.g.ox) * self.inv_f,
            (y as f32 + 0.5 + self.g.oy) * self.inv_f,
            edge,
        )
    }
}

/// Ratio between the standard deviations of neighboring levels. Each pixel mixes the
/// two levels around its radius by variance, so the mix has exactly the requested
/// variance; at this spacing the mixed kernel's peak stays within about 5% of a true
/// Gaussian's.
const LEVEL_RATIO: f32 = 1.25;
/// A level is stored at the coarsest power-of-two grid on which its deviation still
/// spans this many cells, which keeps bilinear reconstruction invisible.
const CELLS_PER_SIGMA: f32 = 2.0;

/// Blur whose radius (standard deviation, in pixels) varies per pixel.
///
/// Builds a pyramid of Gaussian levels whose deviations grow by [`LEVEL_RATIO`],
/// each blurred incrementally from the one before and stored as coarse as its blur
/// allows. Every pixel then mixes the two levels that bracket its own radius, with
/// weights chosen so the result has exactly the requested variance. The cost is a
/// few full-resolution passes plus one gather, whatever the largest radius.
pub fn blur_varying(layer: &mut Layer, radius: &Scalar, edge: Edge, linear: bool) {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return;
    }
    let mut r = radius.on_grid_of(layer);
    util::sanitize_radii(&mut r, layer.density);
    let hi = r.iter().fold(0.0f32, |a, &b| a.max(b));
    if !(hi > 0.0) {
        return;
    }
    let kv = KernelVariance::new();
    util::in_linear(layer, linear, |layer| {
        let levels = build_levels(&layer.data, w, h, hi, edge, &kv);
        let vars: Vec<f32> = levels.iter().map(|l| l.var).collect();
        let inv_span: Vec<f32> =
            (0..levels.len()).map(|k| if k == 0 { 0.0 } else { 1.0 / (vars[k] - vars[k - 1]).max(1e-12) }).collect();
        let last = levels.len() - 1;
        let rr = &r;
        let lv = &levels;
        let kv = &kv;
        par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
            let rows = band.len() / (w * 4);
            for dy in 0..rows {
                let y = y0 + dy;
                let row = &mut band[dy * w * 4..(dy + 1) * w * 4];
                let rrow = &rr[y * w..(y + 1) * w];
                let mut k_hint = 1usize;
                for x in 0..w {
                    let s = rrow[x];
                    if !(s > 0.0) {
                        continue;
                    }
                    let v = kv.at(s);
                    // Neighboring pixels usually land in the same level bracket.
                    let mut k = k_hint;
                    while k < last && vars[k] < v {
                        k += 1;
                    }
                    while k > 1 && vars[k - 1] >= v {
                        k -= 1;
                    }
                    k_hint = k;
                    let a = &lv[k - 1];
                    let b = &lv[k];
                    let t = ((v - vars[k - 1]) * inv_span[k]).clamp(0.0, 1.0);
                    let pb = b.at(x, y, edge);
                    let px = &mut row[x * 4..x * 4 + 4];
                    let pa = if k == 1 { [px[0], px[1], px[2], px[3]] } else { a.at(x, y, edge) };
                    px[0] = pa[0] + (pb[0] - pa[0]) * t;
                    px[1] = pa[1] + (pb[1] - pa[1]) * t;
                    px[2] = pa[2] + (pb[2] - pa[2]) * t;
                    px[3] = pa[3] + (pb[3] - pa[3]) * t;
                }
            }
        });
    });
}

/// Discrete variance of the direct Gaussian kernel for deviation `s` (its taps
/// integrate the Gaussian over each pixel).
fn direct_kernel_variance(s: f64) -> f64 {
    let rad = (s * 3.5).ceil().max(1.0) as i64;
    let cdf = |x: f64| 0.5 * (1.0 + core_blur::erf(x / (s * std::f64::consts::SQRT_2)));
    let (mut sum, mut var) = (0.0, 0.0);
    for i in -rad..=rad {
        let k = cdf(i as f64 + 0.5) - cdf(i as f64 - 0.5);
        sum += k;
        var += k * (i * i) as f64;
    }
    var / sum
}

/// The variance (pixels squared) of the blur a single radius gives, so a Field of
/// radii matches the scalar blur: the pixel-integrated Gaussian's discrete variance,
/// which tends to `s^2 + 1/12` and to zero for tiny radii.
struct KernelVariance {
    table: Vec<f32>,
}

impl KernelVariance {
    const TOP: f32 = 2.5;
    const N: usize = 256;

    fn new() -> Self {
        let table = (0..=Self::N)
            .map(|i| direct_kernel_variance((i as f64 * Self::TOP as f64 / Self::N as f64).max(1e-4)) as f32)
            .collect();
        KernelVariance { table }
    }

    #[inline(always)]
    fn at(&self, s: f32) -> f32 {
        if s >= Self::TOP {
            return s * s + 1.0 / 12.0;
        }
        let u = s.max(0.0) * (Self::N as f32 / Self::TOP);
        let i = (u as usize).min(Self::N - 1);
        let t = u - i as f32;
        self.table[i] + (self.table[i + 1] - self.table[i]) * t
    }
}

/// The deviation to ask the direct kernel for so the blur adds exactly
/// `var` (pixels squared). Above a few pixels this is `sqrt(var - 1/12)`; below, the
/// discrete kernel departs from that and is solved for.
fn direct_sigma(var: f32) -> f32 {
    let var = var as f64;
    if var > 4.0 {
        return (var - 1.0 / 12.0).sqrt() as f32;
    }
    let (mut lo, mut hi) = (1e-4f64, 2.5f64);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if direct_kernel_variance(mid) < var { lo = mid } else { hi = mid }
    }
    (0.5 * (lo + hi)) as f32
}

fn build_levels(src: &[f32], w: usize, h: usize, hi: f32, edge: Edge, kv: &KernelVariance) -> Vec<Level> {
    // Level 0 is the image itself (it is read from the layer, so no copy is kept).
    let mut levels = vec![Level { var: 0.0, g: sep::Grid::identity(w, h), inv_f: 1.0, data: Vec::new() }];
    let cap = w.max(h).next_power_of_two();
    let mut sigma = 0.5f32;
    // The current working grid (in full-res units) and its variance per axis.
    let mut g = sep::Grid::identity(w, h);
    let (mut cvx, mut cvy) = (0.0f32, 0.0f32);
    let mut tmp = vec![0.0f32; w * h * 4];
    // A reduced copy not yet stored as a level.
    let mut reduced: Option<Vec<f32>> = None;
    loop {
        let var = kv.at(sigma);
        let mut f = 1usize;
        while sigma / (2 * f) as f32 >= CELLS_PER_SIGMA && f < cap {
            f *= 2;
        }
        while g.f < f {
            let prev: &[f32] = match &reduced {
                Some(v) => v,
                None if levels.len() == 1 => src,
                None => &levels.last().unwrap().data,
            };
            let (d, g2) = sep::reduce_centered::<4>(prev, g.w, g.h, 2, edge);
            let cf = g.f as f32;
            cvx += g2.vx * cf * cf;
            cvy += g2.vy * cf * cf;
            g = sep::Grid {
                w: g2.w,
                h: g2.h,
                f: g.f * 2,
                ox: g.ox + g2.ox * cf,
                oy: g.oy + g2.oy * cf,
                vx: 0.0,
                vy: 0.0,
            };
            reduced = Some(d);
        }
        // Bilinear reconstruction from a coarse grid adds f^2 / 6 of variance.
        let cf2 = (g.f * g.f) as f32;
        let recon = if g.f > 1 { cf2 / 6.0 } else { 0.0 };
        let want = var - recon;
        let (ix, iy) = ((want - cvx) / cf2, (want - cvy) / cf2);
        let cur_len = g.w * g.h * 4;
        let next_data = if ix > 1e-4 || iy > 1e-4 {
            let hx = (ix > 1e-4).then(|| sep::gauss_half_kernel(direct_sigma(ix) as f64));
            let hy = (iy > 1e-4).then(|| sep::gauss_half_kernel(direct_sigma(iy) as f64));
            let mut dst = vec![0.0f32; cur_len];
            // Small images can grow when reduced (the grid keeps a margin cell per side).
            if tmp.len() < cur_len {
                tmp.resize(cur_len, 0.0);
            }
            let prev: &[f32] = match &reduced {
                Some(v) => v,
                None if levels.len() == 1 => src,
                None => &levels.last().unwrap().data,
            };
            sep::gauss_direct_xy_into::<4>(
                prev,
                &mut dst,
                &mut tmp[..cur_len],
                g.w,
                g.h,
                hx.as_deref(),
                hy.as_deref(),
                edge,
            );
            reduced = None;
            dst
        } else if let Some(d) = reduced.take() {
            d
        } else if levels.len() == 1 {
            src.to_vec()
        } else {
            levels.last().unwrap().data.clone()
        };
        cvx = cvx.max(want);
        cvy = cvy.max(want);
        levels.push(Level { var: 0.5 * (cvx + cvy) + recon, g, inv_f: 1.0 / g.f as f32, data: next_data });
        if sigma >= hi {
            break;
        }
        sigma *= LEVEL_RATIO;
    }
    levels
}

// ---------------------------------------------------------------------------
// Box blur

/// Box blur.
pub const BOX_BLUR: OpSpec = OpSpec {
    name: "box_blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Box blur: the plain average of a square around each pixel. passes=3 approaches a Gaussian; one pass gives the hard-edged look of a cheap blur.",
    params: &[
        ParamSpec::length("radius", 4.0)
            .range(0.0, 1.0e5)
            .sweep(0.0, 30.0)
            .doc("Half the box width, in document units."),
        ParamSpec::int("passes", 1).range(1.0, 6.0).sweep(1.0, 3.0).doc("How many times to apply the box."),
        ParamSpec::bool("linear", true).doc("Blur in linear light."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: box_blur,
};

fn box_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let passes = p.i("passes") as usize;
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    let rad = (r - 0.5).max(0.0);
    if rad > 0.0 && passes > 0 && layer.width > 0 && layer.height > 0 {
        let (w, h) = (layer.width, layer.height);
        util::in_linear(layer, linear, |l| {
            sep::box_planes_in_place::<4>(&mut l.data, w, h, rad, passes, edge);
        });
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Motion, spin and zoom blur
//
// A uniform average over n = 2^k taps along a path can be built from k radix-2 passes
// or k/2 radix-4 passes (each averaging 4 shifted copies at offsets {-3, -1, +1, +3} * d).
// Combining pairs of radix-2 passes halves the number of full-image passes and memory
// traffic while producing the exact same tap positions.

/// Number of radix-2 halving levels so neighboring taps sit at most `spacing` pixels apart
/// along a path of length `len` pixels.
fn passes_for(len: f32, spacing: f32) -> u32 {
    let mut k = 0;
    while len / (1u32 << k) as f32 > spacing && k < 16 {
        k += 1;
    }
    k
}

/// Runs radix-2 halving passes (ping-ponging buffers without copies).
#[cfg(test)]
fn halving_passes(layer: &mut Layer, k: u32, edge: Edge, warp: impl Fn(u32, f32, f32, f32) -> (f32, f32) + Sync) {
    let (w, h) = (layer.width, layer.height);
    let mut src = layer.data.clone();
    let mut dst = vec![0.0f32; layer.data.len()];
    for j in 0..k {
        let s = &src;
        par::bands_mut(&mut dst, w * 4, 16, |y0, band| {
            let rows = band.len() / (w * 4);
            for dy in 0..rows {
                let py = (y0 + dy) as f32 + 0.5;
                let row = &mut band[dy * w * 4..(dy + 1) * w * 4];
                for x in 0..w {
                    let px = x as f32 + 0.5;
                    let (ax, ay) = warp(j, 1.0, px, py);
                    let (bx, by) = warp(j, -1.0, px, py);
                    let a = sample4_fast(s, w, h, ax, ay, edge);
                    let b = sample4_fast(s, w, h, bx, by, edge);
                    for c in 0..4 {
                        row[x * 4 + c] = 0.5 * (a[c] + b[c]);
                    }
                }
            }
        });
        std::mem::swap(&mut src, &mut dst);
    }
    layer.data = src;
}

/// A precomputed translation tap `(ox, oy)` decomposed into integer pixel shift +
/// constant bilinear weights across the whole image.
#[derive(Clone, Copy)]
struct ShiftTap {
    ix: isize,
    iy: isize,
    w00: f32,
    w01: f32,
    w10: f32,
    w11: f32,
}

impl ShiftTap {
    fn new(ox: f32, oy: f32) -> Self {
        let ix = ox.floor() as isize;
        let iy = oy.floor() as isize;
        let fx = ox - ix as f32;
        let fy = oy - iy as f32;
        let omx = 1.0 - fx;
        let omy = 1.0 - fy;
        Self { ix, iy, w00: omx * omy, w01: fx * omy, w10: omx * fy, w11: fx * fy }
    }
}

/// Applies a constant-shift multi-tap pass (`N` = 2 or 4 taps averaged uniformly) with
/// AVX2 row-constant FMA on the interior and exact edge handling on borders.
fn shift_pass<const N: usize>(src: &[f32], dst: &mut [f32], w: usize, h: usize, taps: [ShiftTap; N], edge: Edge) {
    let scale = 1.0 / N as f32;
    let wi = w as isize;
    // Interior x range where x + tap.ix in [0, w - 2] for all taps.
    let mut x_lo = 0isize;
    let mut x_hi = wi;
    for t in &taps {
        x_lo = x_lo.max(-t.ix);
        x_hi = x_hi.min(wi - 1 - t.ix);
    }
    let x_lo = x_lo.clamp(0, wi) as usize;
    let x_hi = x_hi.clamp(x_lo as isize, wi) as usize;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = simd::has_neon();

    par::bands_mut(dst, w * 4, 16, |y0, band| {
        let rows = band.len() / (w * 4);
        for dy in 0..rows {
            let y = (y0 + dy) as isize;
            let row = &mut band[dy * w * 4..(dy + 1) * w * 4];
            let mut y_rows: [(Option<usize>, Option<usize>); N] = [(None, None); N];
            let mut all_y_valid = true;
            for k in 0..N {
                let r0 = idx(y + taps[k].iy, h, edge);
                let r1 = idx(y + taps[k].iy + 1, h, edge);
                y_rows[k] = (r0, r1);
                if r0.is_none() || r1.is_none() {
                    all_y_valid = false;
                }
            }
            let eval_border_x = |x: usize, out: &mut [f32]| {
                let xi = x as isize;
                let mut acc = [0.0f32; 4];
                for k in 0..N {
                    let t = taps[k];
                    let (r0, r1) = y_rows[k];
                    let c0 = idx(xi + t.ix, w, edge);
                    let c1 = idx(xi + t.ix + 1, w, edge);
                    let mut add = |ro: Option<usize>, co: Option<usize>, wt: f32| {
                        if let (Some(ry), Some(cx)) = (ro, co) {
                            let i = (ry * w + cx) * 4;
                            acc[0] += wt * src[i];
                            acc[1] += wt * src[i + 1];
                            acc[2] += wt * src[i + 2];
                            acc[3] += wt * src[i + 3];
                        }
                    };
                    add(r0, c0, t.w00);
                    add(r0, c1, t.w01);
                    add(r1, c0, t.w10);
                    add(r1, c1, t.w11);
                }
                out[0] = acc[0] * scale;
                out[1] = acc[1] * scale;
                out[2] = acc[2] * scale;
                out[3] = acc[3] * scale;
            };

            if !all_y_valid || x_lo >= x_hi {
                for x in 0..w {
                    eval_border_x(x, &mut row[x * 4..x * 4 + 4]);
                }
                continue;
            }
            for x in 0..x_lo {
                eval_border_x(x, &mut row[x * 4..x * 4 + 4]);
            }
            // Fast interior: all tap rows and columns are in-bounds!
            let mut tap_ptrs = [(std::ptr::null::<f32>(), std::ptr::null::<f32>()); N];
            for k in 0..N {
                let r0 = y_rows[k].0.unwrap();
                let r1 = y_rows[k].1.unwrap();
                let x_off = (x_lo as isize + taps[k].ix) as usize;
                tap_ptrs[k] = (unsafe { src.as_ptr().add((r0 * w + x_off) * 4) }, unsafe {
                    src.as_ptr().add((r1 * w + x_off) * 4)
                });
            }
            let count = x_hi - x_lo;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    avx2_blur::shift_interior::<N>(&mut row[x_lo * 4..x_hi * 4], count, &taps, &tap_ptrs, scale);
                }
            } else {
                shift_interior_scalar::<N>(&mut row[x_lo * 4..x_hi * 4], count, &taps, &tap_ptrs, scale);
            }
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe {
                    neon_blur::shift_interior::<N>(&mut row[x_lo * 4..x_hi * 4], count, &taps, &tap_ptrs, scale);
                }
            } else {
                shift_interior_scalar::<N>(&mut row[x_lo * 4..x_hi * 4], count, &taps, &tap_ptrs, scale);
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            shift_interior_scalar::<N>(&mut row[x_lo * 4..x_hi * 4], count, &taps, &tap_ptrs, scale);

            for x in x_hi..w {
                eval_border_x(x, &mut row[x * 4..x * 4 + 4]);
            }
        }
    });
}

fn shift_interior_scalar<const N: usize>(
    out: &mut [f32],
    count: usize,
    taps: &[ShiftTap; N],
    ptrs: &[(*const f32, *const f32); N],
    scale: f32,
) {
    for x in 0..count {
        let mut acc = [0.0f32; 4];
        let o = x * 4;
        for k in 0..N {
            let t = taps[k];
            let (p0, p1) = ptrs[k];
            unsafe {
                for c in 0..4 {
                    acc[c] += t.w00 * *p0.add(o + c)
                        + t.w01 * *p0.add(o + 4 + c)
                        + t.w10 * *p1.add(o + c)
                        + t.w11 * *p1.add(o + 4 + c);
                }
            }
        }
        for c in 0..4 {
            out[o + c] = acc[c] * scale;
        }
    }
}

/// The passes of a path blur with `k` radix-2 halving levels, paired into radix-4
/// passes: `(level, taps)`, finest first. Running the coarse pass last means content
/// carried off the layer by the earlier, short passes is never more than a short
/// reach away, so a small margin (see [`reach_before_last`]) keeps every path intact.
fn pass_groups(k: u32) -> Vec<(u32, usize)> {
    let mut g = Vec::new();
    let mut j = 0;
    while j + 2 <= k {
        g.push((j, 4));
        j += 2;
    }
    if j < k {
        g.push((j, 2));
    }
    g.reverse();
    g
}

/// How far, as a fraction of the whole path, all passes but the last can carry a point.
fn reach_before_last(groups: &[(u32, usize)]) -> f32 {
    let n = groups.len().saturating_sub(1);
    groups[..n]
        .iter()
        .map(|&(j, taps)| if taps == 4 { 3.0 / (1u32 << (j + 3)) as f32 } else { 1.0 / (1u32 << (j + 2)) as f32 })
        .sum()
}

/// Margin in pixels for an intermediate reach of `reach` pixels (none for tiles, which
/// wrap). Bounded so absurd lengths cannot allocate without limit; past the bound only
/// paths that leave and re-enter a far larger area lose their outside stretch.
fn pad_px(reach: f32, w: usize, h: usize, edge: Edge) -> usize {
    if edge == Edge::Wrap || !(reach > 0.0) {
        return 0;
    }
    let cap = w.max(h).max(64) as f32;
    (reach.min(cap).ceil() + 2.0) as usize
}

/// Runs `passes` on a copy of the layer grown by `pad` pixels per side (filled by the
/// edge rule), then crops back. `passes` gets ping-pong buffers and the padded size,
/// and must leave its result in the first buffer.
fn with_padding(
    l: &mut Layer,
    pad: (usize, usize),
    edge: Edge,
    passes: impl FnOnce(&mut Vec<f32>, &mut Vec<f32>, usize, usize),
) {
    let (w, h) = (l.width, l.height);
    let (px, py) = pad;
    if px == 0 && py == 0 {
        let mut src = std::mem::take(&mut l.data);
        let mut dst = vec![0.0f32; src.len()];
        passes(&mut src, &mut dst, w, h);
        l.data = src;
        return;
    }
    let (pw, ph) = (w + 2 * px, h + 2 * py);
    let mut src = vec![0.0f32; pw * ph * 4];
    let data = &l.data;
    par::rows_mut(&mut src, pw * 4, |y, row| {
        if let Some(sy) = idx(y as isize - py as isize, h, edge) {
            for x in 0..pw {
                if let Some(sx) = idx(x as isize - px as isize, w, edge) {
                    row[x * 4..x * 4 + 4].copy_from_slice(&data[(sy * w + sx) * 4..(sy * w + sx) * 4 + 4]);
                }
            }
        }
    });
    let mut dst = vec![0.0f32; src.len()];
    passes(&mut src, &mut dst, pw, ph);
    par::rows_mut(&mut l.data, w * 4, |y, row| {
        let o = ((y + py) * pw + px) * 4;
        row.copy_from_slice(&src[o..o + w * 4]);
    });
}

/// Motion blur.
pub const MOTION_BLUR: OpSpec = OpSpec {
    name: "motion_blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Motion blur: streaks every point along a straight line, as if the camera moved during the exposure.",
    params: &[
        ParamSpec::length("distance", 20.0)
            .range(0.0, 1.0e5)
            .sweep(0.0, 80.0)
            .doc("Length of the streak in document units."),
        ParamSpec::angle("angle", 0.0)
            .range(-100.0, 100.0)
            .sweep(0.0, std::f64::consts::PI)
            .doc("Direction of motion in radians (0 is horizontal)."),
        ParamSpec::bool("linear", true).doc("Blur in linear light."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: motion_blur,
};

fn motion_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let len = p.len("distance") as f32;
    let (s, c) = (p.angle("angle") as f32).sin_cos();
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    let k = passes_for(len, 0.5);
    if k == 0 || layer.width == 0 || layer.height == 0 {
        return Ok(Value::None);
    }
    let (w, h) = (layer.width, layer.height);
    let groups = pass_groups(k);
    let rest = len * reach_before_last(&groups);
    let pad = (pad_px(rest * c.abs(), w, h, edge), pad_px(rest * s.abs(), w, h, edge));
    util::in_linear(layer, linear, |l| {
        with_padding(l, pad, edge, |src, dst, pw, ph| {
            for &(j, n) in &groups {
                if n == 4 {
                    let d = len / (1u32 << (j + 3)) as f32;
                    let taps = [
                        ShiftTap::new(-3.0 * d * c, -3.0 * d * s),
                        ShiftTap::new(-d * c, -d * s),
                        ShiftTap::new(d * c, d * s),
                        ShiftTap::new(3.0 * d * c, 3.0 * d * s),
                    ];
                    shift_pass(src, dst, pw, ph, taps, edge);
                } else {
                    let d = len / (1u32 << (j + 2)) as f32;
                    let taps = [ShiftTap::new(-d * c, -d * s), ShiftTap::new(d * c, d * s)];
                    shift_pass(src, dst, pw, ph, taps, edge);
                }
                std::mem::swap(src, dst);
            }
        });
    });
    Ok(Value::None)
}

/// Document point to pixel coordinates, defaulting to the layer center.
pub(crate) fn center_px(layer: &Layer, p: &Params, xn: &str, yn: &str) -> (f32, f32) {
    let d = layer.density;
    let cx = if p.is_set(xn) { ((p.f(xn) - layer.origin.0) * d) as f32 } else { layer.width as f32 * 0.5 };
    let cy = if p.is_set(yn) { ((p.f(yn) - layer.origin.1) * d) as f32 } else { layer.height as f32 * 0.5 };
    (cx, cy)
}

fn farthest_corner(layer: &Layer, cx: f32, cy: f32) -> f32 {
    let (w, h) = (layer.width as f32, layer.height as f32);
    [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].iter().map(|&(x, y)| (x - cx).hypot(y - cy)).fold(0.0, f32::max)
}

/// Spin blur.
pub const SPIN_BLUR: OpSpec = OpSpec {
    name: "spin_blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Spin blur: smears every point along a circle around a center, like a spinning wheel or a twisted camera.",
    params: &[
        ParamSpec::angle("angle", 0.2)
            .range(0.0, 6.3)
            .sweep(0.0, 0.8)
            .doc("Total arc each point sweeps, in radians (or '10deg')."),
        ParamSpec::length("x", 0.0)
            .optional()
            .sweep(0.0, 1000.0)
            .doc("Center x in document units (default: layer center)."),
        ParamSpec::length("y", 0.0)
            .optional()
            .sweep(0.0, 1000.0)
            .doc("Center y in document units (default: layer center)."),
        ParamSpec::bool("linear", true).doc("Blur in linear light."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: spin_blur,
};

fn spin_pass<const N: usize>(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    sc: [(f32, f32); N],
    edge: Edge,
) {
    let inv_n = 1.0 / N as f32;
    par::bands_mut(dst, w * 4, 16, |y0, band| {
        let rows = band.len() / (w * 4);
        for dy_row in 0..rows {
            let dy = (y0 + dy_row) as f32 + 0.5 - cy;
            let row = &mut band[dy_row * w * 4..(dy_row + 1) * w * 4];
            // Precompute row-constant base positions for x = 0.
            let mut bx = [0.0f32; N];
            let mut by = [0.0f32; N];
            for k in 0..N {
                let (s, c) = sc[k];
                let dx0 = 0.5 - cx;
                bx[k] = cx + dx0 * c - dy * s;
                by[k] = cy + dx0 * s + dy * c;
            }
            for x in 0..w {
                let mut acc = [0.0f32; 4];
                for k in 0..N {
                    let p = sample4_fast(src, w, h, bx[k], by[k], edge);
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    acc[3] += p[3];
                    bx[k] += sc[k].1;
                    by[k] += sc[k].0;
                }
                let d = x * 4;
                row[d] = acc[0] * inv_n;
                row[d + 1] = acc[1] * inv_n;
                row[d + 2] = acc[2] * inv_n;
                row[d + 3] = acc[3] * inv_n;
            }
        }
    });
}

fn spin_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let a = p.angle("angle") as f32;
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    let (cx, cy) = center_px(layer, p, "x", "y");
    let k = passes_for(a * farthest_corner(layer, cx, cy), 0.6);
    if k == 0 || layer.width == 0 || layer.height == 0 {
        return Ok(Value::None);
    }
    let (w, h) = (layer.width, layer.height);
    let groups = pass_groups(k);
    let reach = farthest_corner(layer, cx, cy) * a.min(std::f32::consts::PI) * reach_before_last(&groups);
    let pad = (pad_px(reach, w, h, edge), pad_px(reach, w, h, edge));
    util::in_linear(layer, linear, |l| {
        let (cx, cy) = (cx + pad.0 as f32, cy + pad.1 as f32);
        with_padding(l, pad, edge, |src, dst, pw, ph| {
            for &(j, n) in &groups {
                if n == 4 {
                    let da = a / (1u32 << (j + 3)) as f32;
                    let sc = [(-3.0 * da).sin_cos(), (-da).sin_cos(), da.sin_cos(), (3.0 * da).sin_cos()];
                    spin_pass(src, dst, pw, ph, cx, cy, sc, edge);
                } else {
                    let da = a / (1u32 << (j + 2)) as f32;
                    let sc = [(-da).sin_cos(), da.sin_cos()];
                    spin_pass(src, dst, pw, ph, cx, cy, sc, edge);
                }
                std::mem::swap(src, dst);
            }
        });
    });
    Ok(Value::None)
}

/// Zoom blur.
pub const ZOOM_BLUR: OpSpec = OpSpec {
    name: "zoom_blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Zoom blur: streaks every point along the line toward a center, like zooming the lens during the exposure. Streaks grow with distance from the center.",
    params: &[
        ParamSpec::float("strength", 0.15)
            .range(0.0, 4.0)
            .sweep(0.0, 0.5)
            .doc("Length of the streaks as a fraction of the distance from the center."),
        ParamSpec::length("x", 0.0)
            .optional()
            .sweep(0.0, 1000.0)
            .doc("Center x in document units (default: layer center)."),
        ParamSpec::length("y", 0.0)
            .optional()
            .sweep(0.0, 1000.0)
            .doc("Center y in document units (default: layer center)."),
        ParamSpec::bool("linear", true).doc("Blur in linear light."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: zoom_blur,
};

fn zoom_pass<const N: usize>(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    cx: f32,
    cy: f32,
    scales: [f32; N],
    edge: Edge,
) {
    let inv_n = 1.0 / N as f32;
    par::bands_mut(dst, w * 4, 16, |y0, band| {
        let rows = band.len() / (w * 4);
        for dy_row in 0..rows {
            let py = (y0 + dy_row) as f32 + 0.5;
            let row = &mut band[dy_row * w * 4..(dy_row + 1) * w * 4];
            let mut sy = [0.0f32; N];
            let mut sx = [0.0f32; N];
            for k in 0..N {
                let m = scales[k];
                sy[k] = cy + (py - cy) * m;
                sx[k] = cx + (0.5 - cx) * m;
            }
            for x in 0..w {
                let mut acc = [0.0f32; 4];
                for k in 0..N {
                    let p = sample4_fast(src, w, h, sx[k], sy[k], edge);
                    acc[0] += p[0];
                    acc[1] += p[1];
                    acc[2] += p[2];
                    acc[3] += p[3];
                    sx[k] += scales[k];
                }
                let d = x * 4;
                row[d] = acc[0] * inv_n;
                row[d + 1] = acc[1] * inv_n;
                row[d + 2] = acc[2] * inv_n;
                row[d + 3] = acc[3] * inv_n;
            }
        }
    });
}

fn zoom_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let lam = (1.0 + p.f("strength") as f32).ln();
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    let (cx, cy) = center_px(layer, p, "x", "y");
    let k = passes_for(lam * farthest_corner(layer, cx, cy), 0.6);
    if k == 0 || layer.width == 0 || layer.height == 0 {
        return Ok(Value::None);
    }
    let (w, h) = (layer.width, layer.height);
    let groups = pass_groups(k);
    let reach = farthest_corner(layer, cx, cy) * ((lam * reach_before_last(&groups)).exp() - 1.0);
    let pad = (pad_px(reach, w, h, edge), pad_px(reach, w, h, edge));
    util::in_linear(layer, linear, |l| {
        let (cx, cy) = (cx + pad.0 as f32, cy + pad.1 as f32);
        with_padding(l, pad, edge, |src, dst, pw, ph| {
            for &(j, n) in &groups {
                if n == 4 {
                    let dl = lam / (1u32 << (j + 3)) as f32;
                    let scales = [(-3.0 * dl).exp(), (-dl).exp(), dl.exp(), (3.0 * dl).exp()];
                    zoom_pass(src, dst, pw, ph, cx, cy, scales, edge);
                } else {
                    let dl = lam / (1u32 << (j + 2)) as f32;
                    let scales = [(-dl).exp(), dl.exp()];
                    zoom_pass(src, dst, pw, ph, cx, cy, scales, edge);
                }
                std::mem::swap(src, dst);
            }
        });
    });
    Ok(Value::None)
}

#[cfg(target_arch = "x86_64")]
mod avx2_blur {
    use super::ShiftTap;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn shift_interior<const N: usize>(
        out: &mut [f32],
        count: usize,
        taps: &[ShiftTap; N],
        ptrs: &[(*const f32, *const f32); N],
        scale: f32,
    ) {
        unsafe {
            let vscale = _mm256_set1_ps(scale);
            let op = out.as_mut_ptr();
            let mut x = 0usize;
            while x + 2 <= count {
                let o = x * 4;
                let mut acc = _mm256_setzero_ps();
                for k in 0..N {
                    let t = taps[k];
                    let (p0, p1) = ptrs[k];
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(t.w00), _mm256_loadu_ps(p0.add(o)), acc);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(t.w01), _mm256_loadu_ps(p0.add(o + 4)), acc);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(t.w10), _mm256_loadu_ps(p1.add(o)), acc);
                    acc = _mm256_fmadd_ps(_mm256_set1_ps(t.w11), _mm256_loadu_ps(p1.add(o + 4)), acc);
                }
                _mm256_storeu_ps(op.add(o), _mm256_mul_ps(acc, vscale));
                x += 2;
            }
            while x < count {
                let o = x * 4;
                let mut acc = [0.0f32; 4];
                for k in 0..N {
                    let t = taps[k];
                    let (p0, p1) = ptrs[k];
                    for c in 0..4 {
                        acc[c] += t.w00 * *p0.add(o + c)
                            + t.w01 * *p0.add(o + 4 + c)
                            + t.w10 * *p1.add(o + c)
                            + t.w11 * *p1.add(o + 4 + c);
                    }
                }
                for c in 0..4 {
                    out[o + c] = acc[c] * scale;
                }
                x += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_blur {
    use super::ShiftTap;
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn shift_interior<const N: usize>(
        out: &mut [f32],
        count: usize,
        taps: &[ShiftTap; N],
        ptrs: &[(*const f32, *const f32); N],
        scale: f32,
    ) {
        let vscale = vdupq_n_f32(scale);
        let op = out.as_mut_ptr();
        let mut x = 0usize;
        while x + 2 <= count {
            let o = x * 4;
            let mut acc0 = vdupq_n_f32(0.0);
            let mut acc1 = vdupq_n_f32(0.0);
            for k in 0..N {
                let t = taps[k];
                let (p0, p1) = ptrs[k];
                let w00 = vdupq_n_f32(t.w00);
                let w01 = vdupq_n_f32(t.w01);
                let w10 = vdupq_n_f32(t.w10);
                let w11 = vdupq_n_f32(t.w11);
                let (a0, a1, a2, b0, b1, b2) = unsafe {
                    (
                        vld1q_f32(p0.add(o)),
                        vld1q_f32(p0.add(o + 4)),
                        vld1q_f32(p0.add(o + 8)),
                        vld1q_f32(p1.add(o)),
                        vld1q_f32(p1.add(o + 4)),
                        vld1q_f32(p1.add(o + 8)),
                    )
                };
                acc0 = vfmaq_f32(acc0, w00, a0);
                acc0 = vfmaq_f32(acc0, w01, a1);
                acc0 = vfmaq_f32(acc0, w10, b0);
                acc0 = vfmaq_f32(acc0, w11, b1);
                acc1 = vfmaq_f32(acc1, w00, a1);
                acc1 = vfmaq_f32(acc1, w01, a2);
                acc1 = vfmaq_f32(acc1, w10, b1);
                acc1 = vfmaq_f32(acc1, w11, b2);
            }
            unsafe {
                vst1q_f32(op.add(o), vmulq_f32(acc0, vscale));
                vst1q_f32(op.add(o + 4), vmulq_f32(acc1, vscale));
            }
            x += 2;
        }
        while x < count {
            let o = x * 4;
            let mut acc = vdupq_n_f32(0.0);
            for k in 0..N {
                let t = taps[k];
                let (p0, p1) = ptrs[k];
                let (a0, a1, b0, b1) = unsafe {
                    (vld1q_f32(p0.add(o)), vld1q_f32(p0.add(o + 4)), vld1q_f32(p1.add(o)), vld1q_f32(p1.add(o + 4)))
                };
                acc = vfmaq_f32(acc, vdupq_n_f32(t.w00), a0);
                acc = vfmaq_f32(acc, vdupq_n_f32(t.w01), a1);
                acc = vfmaq_f32(acc, vdupq_n_f32(t.w10), b0);
                acc = vfmaq_f32(acc, vdupq_n_f32(t.w11), b1);
            }
            unsafe { vst1q_f32(op.add(o), vmulq_f32(acc, vscale)) };
            x += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Field;
    use doodla_core::Rect;
    use std::sync::Arc;

    fn impulse(n: usize) -> Layer {
        let mut l = Layer::new(n, n, 1.0);
        l.set_pixel(n / 2, n / 2, [1.0, 1.0, 1.0, 1.0]);
        l
    }

    fn moments(l: &Layer) -> (f64, f64, f64) {
        let (mut m, mut vx, mut vy) = (0.0, 0.0, 0.0);
        let c = (l.width / 2) as f64;
        for y in 0..l.height {
            for x in 0..l.width {
                let v = l.pixel(x, y)[3] as f64;
                m += v;
                vx += v * (x as f64 - c).powi(2);
                vy += v * (y as f64 - c).powi(2);
            }
        }
        (m, vx / m, vy / m)
    }

    #[test]
    fn varying_blur_hits_the_requested_variance() {
        for sigma in [0.7f32, 1.3, 2.9, 4.4, 7.0, 13.0, 22.0] {
            let mut l = impulse(257);
            let f = Field::from_data(257, 257, Rect::new(0.0, 0.0, 257.0, 257.0), vec![sigma; 257 * 257]);
            // A field forces the varying path even though it is uniform.
            blur_varying(&mut l, &Scalar::Field { field: Arc::new(f), scale: 1.0 }, Edge::Transparent, false);
            let (m, vx, vy) = moments(&l);
            // The same variance as the scalar blur's kernel.
            let want = direct_kernel_variance(sigma as f64);
            assert!((m - 1.0).abs() < 2e-3, "mass {sigma}: {m}");
            assert!(
                (vx - want).abs() / want < 0.03 && (vy - want).abs() / want < 0.03,
                "sigma {sigma}: {vx} {vy} want {want}"
            );
        }
    }

    #[test]
    fn motion_blur_is_a_line() {
        let mut l = impulse(129);
        halving_passes(&mut l, passes_for(40.0, 0.5), Edge::Transparent, |j, s, x, y| {
            (x + s * 40.0 / (1u32 << (j + 2)) as f32, y)
        });
        let (m, vx, vy) = moments(&l);
        assert!((m - 1.0).abs() < 1e-3);
        // A box of length L has variance L^2 / 12.
        assert!((vx - 40.0f64.powi(2) / 12.0).abs() < 4.0, "{vx}");
        assert!(vy < 0.3, "{vy}");
    }
}
