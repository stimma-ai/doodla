//! Lens blur: defocus through a real aperture, with bokeh discs.
//!
//! Each pixel gathers the weighted average of the image over the aperture shape (a circle,
//! a straight polygon, or a curved-blade polygon, optionally clipped into a tangential
//! cat's-eye toward the frame corners) scaled to its own radius, so a Field of radii gives
//! depth of field. A slight bright outer rim models spherical aberration by subtracting
//! concentric inner spans from the outer aperture.
//!
//! For uniform radii without cat's-eye vignetting, horizontal running sums are computed
//! one L1-resident row at a time in `f64` and accumulated across output bands with AVX2.
//! Variable radii and cat's-eye use banded 4-channel `f64` running sums with AVX2.

use crate::blur::{EDGES, EDGES_DOC, edge_for};
use crate::util::{self, idx, smoothstep};
use doodla_core::blur::Edge;
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::par;

/// Adds the lens blur op.
pub fn register(reg: &mut Registry) {
    reg.add(LENS_BLUR);
}

/// Lens blur.
pub const LENS_BLUR: OpSpec = OpSpec {
    name: "lens_blur",
    family: "filters",
    kind: OpKind::Filter,
    doc: "Camera defocus: every point spreads into the shape of the lens aperture, and bright highlights bloom into crisp bokeh discs with a slight bright rim. Pass a Field of radii for depth of field.",
    params: &[
        ParamSpec::length("radius", 8.0)
            .varying()
            .range(0.0, 1.0e5)
            .sweep(0.0, 30.0)
            .doc("Radius of the aperture disc in document units, or a Field of radii."),
        ParamSpec::int("blades", 0)
            .range(0.0, 16.0)
            .sweep(0.0, 8.0)
            .doc("Aperture blades: 0 for a round disc, or 3 to 16 for a polygon."),
        ParamSpec::float("curvature", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Rounding of bladed apertures (0 for straight polygon sides, 1 for a circle)."),
        ParamSpec::angle("rotation", 0.0)
            .range(-100.0, 100.0)
            .sweep(0.0, 1.0)
            .doc("Rotation of a bladed aperture, in radians."),
        ParamSpec::float("cats_eye", 0.0).range(0.0, 1.0).sweep(0.0, 1.0).doc(
            "Optical vignetting toward the frame corners: clips bokeh discs into tangential cat's-eye ovals (0 off).",
        ),
        ParamSpec::float("rim", 0.25)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Bright outer rim on bokeh discs from spherical aberration (0 flat disc, 1 strong soap-bubble ring)."),
        ParamSpec::float("highlights", 1.0)
            .range(0.0, 20.0)
            .sweep(0.0, 4.0)
            .doc("How much brighter highlights become in their bokeh discs (0 leaves them as they are)."),
        ParamSpec::float("threshold", 0.85)
            .range(0.0, 1.0)
            .sweep(0.5, 1.0)
            .doc("Brightness above which a pixel counts as a highlight."),
        ParamSpec::bool("linear", true).doc("Blur in linear light, like real optics."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: lens_blur,
};

/// The aperture shape at unit radius: its half height and, for rows across that
/// height, the left and right extents.
struct Shape {
    left: Vec<f32>,
    right: Vec<f32>,
    /// Half height of the shape at unit radius.
    hh: f32,
    /// Widest extent from the origin at unit radius.
    reach: f32,
}

const AP_N: usize = 512;

impl Shape {
    fn new(blades: usize, rotation: f32, curvature: f32) -> Self {
        let curv = curvature.clamp(0.0, 1.0);
        let verts: Vec<(f32, f32)> = if blades >= 3 && curv < 1.0 - 1e-5 {
            let n = blades as f32;
            if curv <= 1e-5 {
                let area_unit = 0.5 * n * (std::f32::consts::TAU / n).sin();
                let rc = (std::f32::consts::PI / area_unit).sqrt();
                (0..blades)
                    .map(|i| {
                        let a = rotation - std::f32::consts::FRAC_PI_2 + i as f32 * std::f32::consts::TAU / n;
                        (rc * a.cos(), rc * a.sin())
                    })
                    .collect()
            } else {
                // Curved blades: smoothly bow each polygon side toward a circle while
                // normalizing area to pi so brightness and apparent size stay constant.
                let alpha = std::f32::consts::PI / n;
                let cos_a = alpha.cos();
                let exp = 1.0 - curv;
                const QUAD: usize = 256;
                let dphi = alpha / QUAD as f32;
                let mut half_sector_area = 0.0f64;
                for q in 0..QUAD {
                    let phi = (q as f32 + 0.5) * dphi;
                    let r = (cos_a / phi.cos()).powf(exp) as f64;
                    half_sector_area += 0.5 * r * r * dphi as f64;
                }
                let area = 2.0 * n as f64 * half_sector_area;
                let scale = (std::f64::consts::PI / area).sqrt() as f32;
                let subs = 32usize;
                let total = blades * subs;
                let mut v = Vec::with_capacity(total);
                for b in 0..blades {
                    let a0 = rotation - std::f32::consts::FRAC_PI_2 + b as f32 * std::f32::consts::TAU / n;
                    for s in 0..subs {
                        let u = s as f32 / subs as f32;
                        let phi = (u - 0.5) * 2.0 * alpha;
                        let r = scale * (cos_a / phi.cos()).powf(exp);
                        let a = a0 + u * 2.0 * alpha;
                        v.push((r * a.cos(), r * a.sin()));
                    }
                }
                v
            }
        } else {
            Vec::new()
        };
        let hh = if verts.is_empty() { 1.0 } else { verts.iter().map(|p| p.1.abs()).fold(0.0, f32::max) };
        let mut left = vec![0.0f32; AP_N + 1];
        let mut right = vec![0.0f32; AP_N + 1];
        for i in 0..=AP_N {
            let v = -1.0 + 2.0 * i as f32 / AP_N as f32;
            if verts.is_empty() {
                let x = (1.0 - v * v).max(0.0).sqrt();
                left[i] = x;
                right[i] = x;
            } else {
                let (lo, hi) = poly_span(&verts, v * hh);
                left[i] = -lo;
                right[i] = hi;
            }
        }
        let reach = left.iter().chain(&right).fold(hh, |a, &b| a.max(b));
        Self { left, right, hh, reach }
    }

    /// Left and right extents (unit radius) at height `y` in units of the radius.
    #[inline]
    fn span(&self, y: f32) -> (f32, f32) {
        let v = (y / self.hh).clamp(-1.0, 1.0);
        let f = (v + 1.0) * 0.5 * AP_N as f32;
        let i = (f as usize).min(AP_N - 1);
        let t = f - i as f32;
        let l = self.left[i] + (self.left[i + 1] - self.left[i]) * t;
        let r = self.right[i] + (self.right[i + 1] - self.right[i]) * t;
        (l, r)
    }

    #[inline]
    fn reach(&self) -> f32 {
        self.reach
    }
}

/// Horizontal extent of a convex polygon at height `y` (empty gives (0, 0)).
fn poly_span(v: &[(f32, f32)], y: f32) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for i in 0..v.len() {
        let (a, b) = (v[i], v[(i + 1) % v.len()]);
        let (y0, y1) = (a.1.min(b.1), a.1.max(b.1));
        if y < y0 - 1e-6 || y > y1 + 1e-6 {
            continue;
        }
        if (b.1 - a.1).abs() < 1e-9 {
            lo = lo.min(a.0.min(b.0));
            hi = hi.max(a.0.max(b.0));
            continue;
        }
        let x = a.0 + (b.0 - a.0) * (y - a.1) / (b.1 - a.1);
        lo = lo.min(x);
        hi = hi.max(x);
    }
    if lo > hi { (0.0, 0.0) } else { (lo, hi) }
}

/// Concentric aperture layers `(scale, weight)` forming a crisp outer edge with a smooth
/// bright rim. All layers share the same shape; total interior weight stays >= 0.15.
#[inline]
fn rim_layers(rim: f32, rad: f32) -> ([(f32, f32); 3], usize) {
    let eff = rim.clamp(0.0, 1.0) * smoothstep(1.5, 4.0, rad);
    if eff <= 1e-4 {
        ([(1.0, 1.0), (0.0, 0.0), (0.0, 0.0)], 1)
    } else {
        ([(1.0, 1.0), (0.90, -0.55 * eff), (0.78, -0.30 * eff)], 3)
    }
}

fn lens_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let radius = p.len_scalar("radius");
    let blades = p.i("blades") as usize;
    let blades = if blades < 3 { 0 } else { blades };
    let curvature = p.f("curvature") as f32;
    let rot = p.angle("rotation") as f32;
    let cats_eye = p.f("cats_eye") as f32;
    let rim = p.f("rim") as f32;
    let boost = p.f("highlights") as f32;
    let thr = p.f("threshold") as f32;
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    let mut r = radius.on_grid_of(layer);
    crate::util::sanitize_radii(&mut r, layer.density);
    let (mut lo, mut hi) = (f32::INFINITY, 0.0f32);
    for &v in &r {
        lo = lo.min(v);
        hi = hi.max(v);
    }
    if !(hi >= 0.5) {
        return Ok(Value::None);
    }
    let uniform = (hi - lo).abs() <= 1e-4;
    let shape = Shape::new(blades, rot, curvature);

    util::in_linear(layer, linear, |l| {
        // Highlight boost. A highlight is a pixel that is bright (decided on encoded
        // values, so the threshold reads the way it looks) and small next to its
        // bokeh disc: a lamp, a glint. Broad bright areas such as a white wall or sky
        // are not boosted, and neither is anything in focus.
        if boost > 0.0 {
            boost_highlights(l, &r, hi, boost, thr, linear);
        }

        // Very large discs run on a reduced copy (2x2 box-averaged, bilinearly upsampled
        // with zero ringing) while keeping small-radius regions sharp at full resolution.
        let mut f = 1usize;
        while hi / f as f32 > 48.0 {
            f *= 2;
        }
        if f == 1 {
            l.data = if uniform && cats_eye <= 1e-4 {
                gather_uniform(&l.data, l.width, l.height, hi, &shape, rim, edge)
            } else {
                gather_varying(&l.data, l.width, l.height, &r, &shape, rim, cats_eye, edge)
            };
        } else {
            let (mut sw, mut sh) = (l.width, l.height);
            let mut small = l.data.clone();
            let mut step = 1usize;
            while step < f {
                let (next, nw, nh) = crate::sep::reduce2::<4>(&small, sw, sh, edge);
                small = next;
                sw = nw;
                sh = nh;
                step *= 2;
            }
            let blurred = if uniform && cats_eye <= 1e-4 {
                gather_uniform(&small, sw, sh, hi / f as f32, &shape, rim, edge)
            } else {
                let (w, h) = (l.width, l.height);
                let mut rs = vec![0.0f32; sw * sh];
                par::bands_mut(&mut rs, sw, 16, |y0, band| {
                    for (dy, row) in band.chunks_exact_mut(sw).enumerate() {
                        let sy = ((y0 + dy) * f + f / 2).min(h - 1);
                        for (x, dst) in row.iter_mut().enumerate() {
                            let sx = (x * f + f / 2).min(w - 1);
                            *dst = r[sy * w + sx] / f as f32;
                        }
                    }
                });
                gather_varying(&small, sw, sh, &rs, &shape, rim, cats_eye, edge)
            };
            // Bilinear upsampling (ringing-free around bright bokeh discs).
            let mut big = vec![0.0f32; l.width * l.height * 4];
            crate::sep::expand_f::<4>(&blurred, sw, sh, f, &mut big, l.width, l.height, edge);
            if uniform {
                l.data = big;
            } else {
                // Keep small-radius pixels sharp/exact at full resolution and blend smoothly
                // into the reduced-copy result over [2f, 4f].
                let blend_hi = 4.0 * f as f32;
                let blend_lo = 2.0 * f as f32;
                let has_small = lo < blend_hi;
                if !has_small {
                    l.data = big;
                } else {
                    let small_r: Vec<f32> = r.iter().map(|&v| if v < blend_hi { v } else { 0.0 }).collect();
                    let near = gather_varying(&l.data, l.width, l.height, &small_r, &shape, rim, cats_eye, edge);
                    let w = l.width;
                    par::bands_mut(&mut l.data, w * 4, 16, |y0, band| {
                        for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
                            let y = y0 + dy;
                            for x in 0..w {
                                let rad = r[y * w + x];
                                let t = smoothstep(blend_lo, blend_hi, rad);
                                let i = (y * w + x) * 4;
                                for c in 0..4 {
                                    row[x * 4 + c] = near[i + c] + (big[i + c] - near[i + c]) * t;
                                }
                            }
                        }
                    });
                }
            }
        }
    });
    Ok(Value::None)
}

fn boost_highlights(l: &mut doodla_core::Layer, r: &[f32], hi: f32, boost: f32, thr: f32, linear: bool) {
    let (w, h) = (l.width, l.height);
    let n = w * h;
    let mut m = vec![0.0f32; n];
    par::bands_mut(&mut m, w, 16, |y0, band| {
        let src = &l.data[y0 * w * 4..];
        for (k, dst) in band.iter_mut().enumerate() {
            let px = &src[k * 4..k * 4 + 4];
            let a = px[3];
            if a <= 0.0 {
                *dst = 0.0;
            } else {
                let mx = (px[0].max(px[1]).max(px[2]) / a).clamp(0.0, 1.0);
                // The threshold reads encoded values; the data is only linear here
                // when the blur runs in linear light.
                *dst = if linear { doodla_core::color::linear_to_srgb_fast(mx) } else { mx };
            }
        }
    });
    if !m.iter().any(|&v| v > thr) {
        return;
    }
    let sigma = (0.3 * hi).max(2.0);
    let mut local = vec![0.0f32; n];
    let mut tmp = vec![0.0f32; n];
    crate::sep::gauss_planes_into::<1>(&m, &mut local, &mut tmp, w, h, sigma, Edge::Extend);
    let stops = 4.0 * boost;
    par::bands_mut(&mut l.data, w * 4, 16, |y0, band| {
        let base = y0 * w;
        for (k, px) in band.chunks_exact_mut(4).enumerate() {
            let i = base + k;
            let e = m[i];
            if e <= thr {
                continue;
            }
            let bright = smoothstep(thr, 1.0, e);
            let isolated = 1.0 - smoothstep(0.25, 0.6, local[i] / e.max(1e-4));
            let focus = smoothstep(0.5, 2.0, r[i]);
            let g = 2f32.powf(stops * bright * bright * isolated * focus);
            px[0] *= g;
            px[1] *= g;
            px[2] *= g;
        }
    });
}

// ---------------------------------------------------------------------------
// Fast uniform-radius banded L1-resident gather

#[derive(Clone, Copy)]
struct SpanOp {
    off_l: usize,
    fl: f64,
    off_r: usize,
    fr: f64,
    weight: f64,
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn accum_span_f64_avx2(
    acc: &mut [f64],
    rsum: &[f64],
    off_l: usize,
    fl: f64,
    off_r: usize,
    fr: f64,
    weight: f64,
) {
    use std::arch::x86_64::*;
    unsafe {
        let w = acc.len();
        let vfl = _mm256_set1_pd(fl);
        let vfr = _mm256_set1_pd(fr);
        let vw = _mm256_set1_pd(weight);
        let a_ptr = acc.as_mut_ptr();
        let l_ptr = rsum.as_ptr().add(off_l);
        let r_ptr = rsum.as_ptr().add(off_r);
        let mut x = 0usize;
        while x + 4 <= w {
            let r0 = _mm256_loadu_pd(r_ptr.add(x));
            let r1 = _mm256_loadu_pd(r_ptr.add(x + 1));
            let vr = _mm256_fmadd_pd(_mm256_sub_pd(r1, r0), vfr, r0);
            let l0 = _mm256_loadu_pd(l_ptr.add(x));
            let l1 = _mm256_loadu_pd(l_ptr.add(x + 1));
            let vl = _mm256_fmadd_pd(_mm256_sub_pd(l1, l0), vfl, l0);
            let cur = _mm256_loadu_pd(a_ptr.add(x));
            let next = _mm256_fmadd_pd(_mm256_sub_pd(vr, vl), vw, cur);
            _mm256_storeu_pd(a_ptr.add(x), next);
            x += 4;
        }
        while x < w {
            let r0 = *r_ptr.add(x);
            let r1 = *r_ptr.add(x + 1);
            let vr = r0 + (r1 - r0) * fr;
            let l0 = *l_ptr.add(x);
            let l1 = *l_ptr.add(x + 1);
            let vl = l0 + (l1 - l0) * fl;
            *a_ptr.add(x) += (vr - vl) * weight;
            x += 1;
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn accum_span_f64_neon(
    acc: &mut [f64],
    rsum: &[f64],
    off_l: usize,
    fl: f64,
    off_r: usize,
    fr: f64,
    weight: f64,
) {
    use std::arch::aarch64::*;
    let w = acc.len();
    let vfl = vdupq_n_f64(fl);
    let vfr = vdupq_n_f64(fr);
    let vw = vdupq_n_f64(weight);
    let a_ptr = acc.as_mut_ptr();
    let l_ptr = unsafe { rsum.as_ptr().add(off_l) };
    let r_ptr = unsafe { rsum.as_ptr().add(off_r) };
    let mut x = 0usize;
    while x + 4 <= w {
        let (r0, r1, r2, r3, l0, l1, l2, l3, cur0, cur1) = unsafe {
            (
                vld1q_f64(r_ptr.add(x)),
                vld1q_f64(r_ptr.add(x + 1)),
                vld1q_f64(r_ptr.add(x + 2)),
                vld1q_f64(r_ptr.add(x + 3)),
                vld1q_f64(l_ptr.add(x)),
                vld1q_f64(l_ptr.add(x + 1)),
                vld1q_f64(l_ptr.add(x + 2)),
                vld1q_f64(l_ptr.add(x + 3)),
                vld1q_f64(a_ptr.add(x)),
                vld1q_f64(a_ptr.add(x + 2)),
            )
        };
        let vr0 = vfmaq_f64(r0, vsubq_f64(r1, r0), vfr);
        let vr1 = vfmaq_f64(r2, vsubq_f64(r3, r2), vfr);
        let vl0 = vfmaq_f64(l0, vsubq_f64(l1, l0), vfl);
        let vl1 = vfmaq_f64(l2, vsubq_f64(l3, l2), vfl);
        let next0 = vfmaq_f64(cur0, vsubq_f64(vr0, vl0), vw);
        let next1 = vfmaq_f64(cur1, vsubq_f64(vr1, vl1), vw);
        unsafe {
            vst1q_f64(a_ptr.add(x), next0);
            vst1q_f64(a_ptr.add(x + 2), next1);
        }
        x += 4;
    }
    while x + 2 <= w {
        let (r0, r1, l0, l1, cur) = unsafe {
            (
                vld1q_f64(r_ptr.add(x)),
                vld1q_f64(r_ptr.add(x + 1)),
                vld1q_f64(l_ptr.add(x)),
                vld1q_f64(l_ptr.add(x + 1)),
                vld1q_f64(a_ptr.add(x)),
            )
        };
        let vr = vfmaq_f64(r0, vsubq_f64(r1, r0), vfr);
        let vl = vfmaq_f64(l0, vsubq_f64(l1, l0), vfl);
        let next = vfmaq_f64(cur, vsubq_f64(vr, vl), vw);
        unsafe { vst1q_f64(a_ptr.add(x), next) };
        x += 2;
    }
    while x < w {
        unsafe {
            let r0 = *r_ptr.add(x);
            let r1 = *r_ptr.add(x + 1);
            let vr = r0 + (r1 - r0) * fr;
            let l0 = *l_ptr.add(x);
            let l1 = *l_ptr.add(x + 1);
            let vl = l0 + (l1 - l0) * fl;
            *a_ptr.add(x) += (vr - vl) * weight;
        }
        x += 1;
    }
}

#[inline]
fn accum_span_f64_scalar(acc: &mut [f64], rsum: &[f64], op: SpanOp) {
    let w = acc.len();
    let rl = &rsum[op.off_l..op.off_l + w + 1];
    let rr = &rsum[op.off_r..op.off_r + w + 1];
    for x in 0..w {
        let vr = rr[x] + (rr[x + 1] - rr[x]) * op.fr;
        let vl = rl[x] + (rl[x + 1] - rl[x]) * op.fl;
        acc[x] += (vr - vl) * op.weight;
    }
}

/// Uniform-radius aperture gather without cat's-eye. Computes each padded input row's
/// 4-plane `f64` prefix sum once in L1 cache and scatters it across all output rows in
/// the current band using AVX2/NEON.
fn gather_uniform(data: &[f32], w: usize, h: usize, rad: f32, shape: &Shape, rim: f32, edge: Edge) -> Vec<f32> {
    let rr = rad.max(0.5);
    let pad = (rr * shape.reach()).ceil() as usize + 2;
    let n_pad = w + 2 * pad;
    let half = rr * shape.hh;
    let top = (half + 0.5).floor() as isize;
    let row_count = (2 * top + 1) as usize;

    let (layers, n_layers) = rim_layers(rim, rr);
    let mut row_spans: Vec<([SpanOp; 3], usize)> =
        vec![([SpanOp { off_l: 0, fl: 0.0, off_r: 0, fr: 0.0, weight: 0.0 }; 3], 0,); row_count];
    let mut wsum = 0.0f64;
    for dy in -top..=top {
        let slot = &mut row_spans[(dy + top) as usize];
        let (y0, y1) = (dy as f32 - 0.5, dy as f32 + 0.5);
        for &(scale, lw) in &layers[..n_layers] {
            let sr = rr * scale;
            let sh = sr * shape.hh;
            let (a, b) = (y0.max(-sh), y1.min(sh));
            let cov = b - a;
            if cov <= 0.0 {
                continue;
            }
            let ym = 0.5 * (a + b) / sr;
            let (l, rt) = shape.span(ym);
            let xa0 = pad as f64 + 0.5 - (l * sr) as f64;
            let xb0 = pad as f64 + 0.5 + (rt * sr) as f64;
            let width = xb0 - xa0;
            if width <= 0.0 {
                continue;
            }
            let il = xa0.floor().clamp(0.0, (n_pad - 1) as f64) as usize;
            let ir = xb0.floor().clamp(0.0, (n_pad - 1) as f64) as usize;
            let weight = (cov * lw) as f64;
            slot.0[slot.1] = SpanOp { off_l: il, fl: xa0 - il as f64, off_r: ir, fr: xb0 - ir as f64, weight };
            slot.1 += 1;
            wsum += width * weight;
        }
    }

    let inv_wsum = if wsum > 0.0 { 1.0 / wsum } else { 0.0 };
    let blend_t = if rad < 0.5 { rad * 2.0 } else { 1.0 };
    let mut out = vec![0.0f32; data.len()];

    #[cfg(target_arch = "x86_64")]
    let use_avx2 = crate::simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = crate::simd::has_neon();

    const BAND_H: usize = 16;
    par::bands_mut(&mut out, w * 4, BAND_H, |y0, band| {
        let bh = band.len() / (w * 4);
        let mut acc = vec![0.0f64; 4 * bh * w];
        let mut rsum = vec![0.0f64; 4 * (n_pad + 1)];
        let sy_start = y0 as isize - top;
        let sy_end = (y0 + bh - 1) as isize + top;

        for sy_raw in sy_start..=sy_end {
            let Some(sy) = idx(sy_raw, h, edge) else {
                continue;
            };
            // Build 4-plane f64 prefix sums for input row `sy` (L1-resident).
            let src = &data[sy * w * 4..(sy + 1) * w * 4];
            let sstride = n_pad + 1;
            let mut run = [0.0f64; 4];
            rsum[0] = 0.0;
            rsum[sstride] = 0.0;
            rsum[2 * sstride] = 0.0;
            rsum[3 * sstride] = 0.0;
            // Left pad
            for i in 0..pad {
                if let Some(sx) = idx(i as isize - pad as isize, w, edge) {
                    let p = sx * 4;
                    run[0] += src[p] as f64;
                    run[1] += src[p + 1] as f64;
                    run[2] += src[p + 2] as f64;
                    run[3] += src[p + 3] as f64;
                }
                let o = i + 1;
                rsum[o] = run[0];
                rsum[sstride + o] = run[1];
                rsum[2 * sstride + o] = run[2];
                rsum[3 * sstride + o] = run[3];
            }
            // Interior (no clamping)
            for x in 0..w {
                let p = x * 4;
                run[0] += src[p] as f64;
                run[1] += src[p + 1] as f64;
                run[2] += src[p + 2] as f64;
                run[3] += src[p + 3] as f64;
                let o = pad + x + 1;
                rsum[o] = run[0];
                rsum[sstride + o] = run[1];
                rsum[2 * sstride + o] = run[2];
                rsum[3 * sstride + o] = run[3];
            }
            // Right pad
            for i in (pad + w)..n_pad {
                if let Some(sx) = idx(i as isize - pad as isize, w, edge) {
                    let p = sx * 4;
                    run[0] += src[p] as f64;
                    run[1] += src[p + 1] as f64;
                    run[2] += src[p + 2] as f64;
                    run[3] += src[p + 3] as f64;
                }
                let o = i + 1;
                rsum[o] = run[0];
                rsum[sstride + o] = run[1];
                rsum[2 * sstride + o] = run[2];
                rsum[3 * sstride + o] = run[3];
            }

            // Scatter this row's prefix sums to every output row `y` in the band that
            // needs `dy = sy_raw - y in [-top, top]`. For every fixed `y`, `sy_raw` visits
            // `y - top ..= y + top` in exact ascending order, independent of thread count.
            let ry_lo = (sy_raw - top - y0 as isize).max(0) as usize;
            let ry_hi = ((sy_raw + top - y0 as isize).min(bh as isize - 1) + 1).max(0) as usize;
            for ry in ry_lo..ry_hi {
                let dy = sy_raw - (y0 + ry) as isize;
                let (ops, count) = row_spans[(dy + top) as usize];
                if count == 0 {
                    continue;
                }
                for c in 0..4 {
                    let rs = &rsum[c * sstride..(c + 1) * sstride];
                    let dst = &mut acc[(c * bh + ry) * w..(c * bh + ry + 1) * w];
                    for &op in &ops[..count] {
                        #[cfg(target_arch = "x86_64")]
                        if use_avx2 {
                            unsafe {
                                accum_span_f64_avx2(dst, rs, op.off_l, op.fl, op.off_r, op.fr, op.weight);
                            }
                            continue;
                        }
                        #[cfg(target_arch = "aarch64")]
                        if use_neon {
                            unsafe {
                                accum_span_f64_neon(dst, rs, op.off_l, op.fl, op.off_r, op.fr, op.weight);
                            }
                            continue;
                        }
                        accum_span_f64_scalar(dst, rs, op);
                    }
                }
            }
        }

        // Write normalized interleaved RGBA for this band.
        for ry in 0..bh {
            let row = &mut band[ry * w * 4..(ry + 1) * w * 4];
            let a0 = &acc[ry * w..(ry + 1) * w];
            let a1 = &acc[(bh + ry) * w..(bh + ry + 1) * w];
            let a2 = &acc[(2 * bh + ry) * w..(2 * bh + ry + 1) * w];
            let a3 = &acc[(3 * bh + ry) * w..(3 * bh + ry + 1) * w];
            if blend_t < 1.0 {
                let src = &data[(y0 + ry) * w * 4..(y0 + ry + 1) * w * 4];
                for x in 0..w {
                    let o = x * 4;
                    let v0 = (a0[x] * inv_wsum) as f32;
                    let v1 = (a1[x] * inv_wsum) as f32;
                    let v2 = (a2[x] * inv_wsum) as f32;
                    let v3 = (a3[x] * inv_wsum) as f32;
                    row[o] = src[o] + (v0 - src[o]) * blend_t;
                    row[o + 1] = src[o + 1] + (v1 - src[o + 1]) * blend_t;
                    row[o + 2] = src[o + 2] + (v2 - src[o + 2]) * blend_t;
                    row[o + 3] = src[o + 3] + (v3 - src[o + 3]) * blend_t;
                }
            } else {
                for x in 0..w {
                    let o = x * 4;
                    row[o] = (a0[x] * inv_wsum) as f32;
                    row[o + 1] = (a1[x] * inv_wsum) as f32;
                    row[o + 2] = (a2[x] * inv_wsum) as f32;
                    row[o + 3] = (a3[x] * inv_wsum) as f32;
                }
            }
        }
    });
    out
}

// ---------------------------------------------------------------------------
// Banded 4-channel AVX2 gather for variable-radius DoF and cat's-eye vignetting

#[inline]
fn build_row_sum4(src: &[f32], w: usize, pad: usize, edge: Edge, dst: &mut [f64]) {
    let n = w + 2 * pad;
    dst[0..4].fill(0.0);
    let mut acc = [0.0f64; 4];
    for i in 0..pad {
        if let Some(sx) = idx(i as isize - pad as isize, w, edge) {
            let p = sx * 4;
            for c in 0..4 {
                acc[c] += src[p + c] as f64;
            }
        }
        dst[(i + 1) * 4..(i + 2) * 4].copy_from_slice(&acc);
    }
    for x in 0..w {
        let p = x * 4;
        for c in 0..4 {
            acc[c] += src[p + c] as f64;
        }
        let o = (pad + x + 1) * 4;
        dst[o..o + 4].copy_from_slice(&acc);
    }
    for i in (pad + w)..n {
        if let Some(sx) = idx(i as isize - pad as isize, w, edge) {
            let p = sx * 4;
            for c in 0..4 {
                acc[c] += src[p + c] as f64;
            }
        }
        dst[(i + 1) * 4..(i + 2) * 4].copy_from_slice(&acc);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[inline]
unsafe fn add_integral4_avx2(row: &[f64], n_pad: usize, pad_f: f64, xa: f64, xb: f64, w_mul: f64, acc: &mut [f64; 4]) {
    use std::arch::x86_64::*;
    unsafe {
        let max_u = n_pad as f64;
        let max_i = n_pad - 1;
        let ua = (xa + pad_f).clamp(0.0, max_u);
        let ia = (ua as usize).min(max_i);
        let fa = _mm256_set1_pd(ua - ia as f64);
        let ub = (xb + pad_f).clamp(0.0, max_u);
        let ib = (ub as usize).min(max_i);
        let fb = _mm256_set1_pd(ub - ib as f64);

        let ptr = row.as_ptr();
        let a0 = _mm256_loadu_pd(ptr.add(ia * 4));
        let a1 = _mm256_loadu_pd(ptr.add((ia + 1) * 4));
        let va = _mm256_fmadd_pd(_mm256_sub_pd(a1, a0), fa, a0);
        let b0 = _mm256_loadu_pd(ptr.add(ib * 4));
        let b1 = _mm256_loadu_pd(ptr.add((ib + 1) * 4));
        let vb = _mm256_fmadd_pd(_mm256_sub_pd(b1, b0), fb, b0);

        let cur = _mm256_loadu_pd(acc.as_ptr());
        let next = _mm256_fmadd_pd(_mm256_sub_pd(vb, va), _mm256_set1_pd(w_mul), cur);
        _mm256_storeu_pd(acc.as_mut_ptr(), next);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[inline]
unsafe fn add_integral4_neon(row: &[f64], n_pad: usize, pad_f: f64, xa: f64, xb: f64, w_mul: f64, acc: &mut [f64; 4]) {
    use std::arch::aarch64::*;
    let max_u = n_pad as f64;
    let max_i = n_pad - 1;
    let ua = (xa + pad_f).clamp(0.0, max_u);
    let ia = (ua as usize).min(max_i);
    let fa = vdupq_n_f64(ua - ia as f64);
    let ub = (xb + pad_f).clamp(0.0, max_u);
    let ib = (ub as usize).min(max_i);
    let fb = vdupq_n_f64(ub - ib as f64);
    let vw = vdupq_n_f64(w_mul);

    let ptr = row.as_ptr();
    let (a0_lo, a0_hi, a1_lo, a1_hi, b0_lo, b0_hi, b1_lo, b1_hi, cur_lo, cur_hi) = unsafe {
        (
            vld1q_f64(ptr.add(ia * 4)),
            vld1q_f64(ptr.add(ia * 4 + 2)),
            vld1q_f64(ptr.add((ia + 1) * 4)),
            vld1q_f64(ptr.add((ia + 1) * 4 + 2)),
            vld1q_f64(ptr.add(ib * 4)),
            vld1q_f64(ptr.add(ib * 4 + 2)),
            vld1q_f64(ptr.add((ib + 1) * 4)),
            vld1q_f64(ptr.add((ib + 1) * 4 + 2)),
            vld1q_f64(acc.as_ptr()),
            vld1q_f64(acc.as_ptr().add(2)),
        )
    };
    let va_lo = vfmaq_f64(a0_lo, vsubq_f64(a1_lo, a0_lo), fa);
    let va_hi = vfmaq_f64(a0_hi, vsubq_f64(a1_hi, a0_hi), fa);
    let vb_lo = vfmaq_f64(b0_lo, vsubq_f64(b1_lo, b0_lo), fb);
    let vb_hi = vfmaq_f64(b0_hi, vsubq_f64(b1_hi, b0_hi), fb);
    let next_lo = vfmaq_f64(cur_lo, vsubq_f64(vb_lo, va_lo), vw);
    let next_hi = vfmaq_f64(cur_hi, vsubq_f64(vb_hi, va_hi), vw);
    unsafe {
        vst1q_f64(acc.as_mut_ptr(), next_lo);
        vst1q_f64(acc.as_mut_ptr().add(2), next_hi);
    }
}

#[inline]
fn add_integral4_scalar(row: &[f64], n_pad: usize, pad_f: f64, xa: f64, xb: f64, w_mul: f64, acc: &mut [f64; 4]) {
    let max_u = n_pad as f64;
    let max_i = n_pad - 1;
    let ua = (xa + pad_f).clamp(0.0, max_u);
    let ia = (ua as usize).min(max_i);
    let fa = ua - ia as f64;
    let ub = (xb + pad_f).clamp(0.0, max_u);
    let ib = (ub as usize).min(max_i);
    let fb = ub - ib as f64;
    let a0 = ia * 4;
    let b0 = ib * 4;
    for c in 0..4 {
        let va = row[a0 + c] + (row[a0 + 4 + c] - row[a0 + c]) * fa;
        let vb = row[b0 + c] + (row[b0 + 4 + c] - row[b0 + c]) * fb;
        acc[c] += (vb - va) * w_mul;
    }
}

/// Variable-radius and/or cat's-eye aperture gather.
#[allow(clippy::too_many_arguments)]
fn gather_varying(
    data: &[f32],
    w: usize,
    h: usize,
    r: &[f32],
    shape: &Shape,
    rim: f32,
    cats_eye: f32,
    edge: Edge,
) -> Vec<f32> {
    let mut out = vec![0.0f32; data.len()];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = crate::simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = crate::simd::has_neon();

    let use_cat = cats_eye > 1e-4;
    let inv_w = 2.0 / w.max(1) as f32;
    let inv_h = 2.0 / h.max(1) as f32;
    let cat_rv = shape.reach().max(1.0);
    let cat_shift = 0.72 * cats_eye * cat_rv;
    let cat_max_shift = 1.12 * cat_rv;

    const BAND_H: usize = 16;
    par::bands_mut(&mut out, w * 4, BAND_H, |y0, band| {
        let bh = band.len() / (w * 4);
        // Find max radius needed inside this band so the local Sums slab stays tiny.
        let mut band_hi = 0.0f32;
        for &rv in &r[y0 * w..(y0 + bh) * w] {
            band_hi = band_hi.max(rv);
        }
        if band_hi <= 0.0 {
            band.copy_from_slice(&data[y0 * w * 4..(y0 + bh) * w * 4]);
            return;
        }
        let max_rr = band_hi.max(0.5);
        let pad = (max_rr * shape.reach()).ceil() as usize + 2;
        let n_pad = w + 2 * pad;
        let stride = (n_pad + 1) * 4;
        let pad_f = pad as f64;
        let max_top = (max_rr * shape.hh + 0.5).floor() as isize;
        let sy_start = y0 as isize - max_top;
        let sy_end = (y0 + bh - 1) as isize + max_top;
        let num_rows = (sy_end - sy_start + 1) as usize;
        let mut slab = vec![0.0f64; num_rows * stride];
        let mut valid = vec![false; num_rows];
        for (ri, sy_raw) in (sy_start..=sy_end).enumerate() {
            if let Some(sy) = idx(sy_raw, h, edge) {
                valid[ri] = true;
                build_row_sum4(
                    &data[sy * w * 4..(sy + 1) * w * 4],
                    w,
                    pad,
                    edge,
                    &mut slab[ri * stride..(ri + 1) * stride],
                );
            }
        }

        for ry in 0..bh {
            let y = y0 + ry;
            let ny = (y as f32 + 0.5) * inv_h - 1.0;
            let row = &mut band[ry * w * 4..(ry + 1) * w * 4];
            for x in 0..w {
                let rad = r[y * w + x];
                let i = (y * w + x) * 4;
                if rad <= 0.0 {
                    row[x * 4..x * 4 + 4].copy_from_slice(&data[i..i + 4]);
                    continue;
                }
                let rr = rad.max(0.5);
                let half = rr * shape.hh;
                let top = (half + 0.5).floor() as isize;
                let (layers, n_layers) = rim_layers(rim, rr);

                let (ox, oy) = if use_cat {
                    let nx = (x as f32 + 0.5) * inv_w - 1.0;
                    let mut sx = nx * cat_shift;
                    let mut sy_c = ny * cat_shift;
                    let mag = sx.hypot(sy_c);
                    if mag > cat_max_shift {
                        let k = cat_max_shift / mag;
                        sx *= k;
                        sy_c *= k;
                    }
                    (sx, sy_c)
                } else {
                    (0.0, 0.0)
                };

                let mut acc = [0.0f64; 4];
                let mut wsum = 0.0f64;
                let cx = x as f32 + 0.5;
                for dy in -top..=top {
                    let sy_raw = y as isize + dy;
                    let ri = (sy_raw - sy_start) as usize;
                    let has_row = valid[ri];
                    let srow = &slab[ri * stride..(ri + 1) * stride];
                    let (ry0, ry1) = (dy as f32 - 0.5, dy as f32 + 0.5);

                    for &(scale, lw) in &layers[..n_layers] {
                        let sr = rr * scale;
                        let sh = sr * shape.hh;
                        let (a, b) = (ry0.max(-sh), ry1.min(sh));
                        let cov = b - a;
                        if cov <= 0.0 {
                            continue;
                        }
                        let ym = 0.5 * (a + b) / sr;
                        let (l, rt) = shape.span(ym);
                        let (mut u_lo, mut u_hi) = (-l * scale, rt * scale);
                        if use_cat {
                            // Clip against the shifted circular vignetting pupil scaled
                            // with this rim ring so the bright rim follows the cat's-eye edge.
                            let vy = (ym * scale) - oy;
                            let r_eff = cat_rv * scale;
                            let rem = r_eff * r_eff - vy * vy;
                            if rem <= 0.0 {
                                continue;
                            }
                            let hw_v = rem.sqrt();
                            u_lo = u_lo.max(ox - hw_v);
                            u_hi = u_hi.min(ox + hw_v);
                            if u_lo >= u_hi {
                                continue;
                            }
                        }
                        let xa = (cx + u_lo * rr) as f64;
                        let xb = (cx + u_hi * rr) as f64;
                        let width = xb - xa;
                        if width <= 0.0 {
                            continue;
                        }
                        let weight = (cov * lw) as f64;
                        if has_row {
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                unsafe {
                                    add_integral4_avx2(srow, n_pad, pad_f, xa, xb, weight, &mut acc);
                                }
                            } else {
                                add_integral4_scalar(srow, n_pad, pad_f, xa, xb, weight, &mut acc);
                            }
                            #[cfg(target_arch = "aarch64")]
                            if use_neon {
                                unsafe {
                                    add_integral4_neon(srow, n_pad, pad_f, xa, xb, weight, &mut acc);
                                }
                            } else {
                                add_integral4_scalar(srow, n_pad, pad_f, xa, xb, weight, &mut acc);
                            }
                            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                            add_integral4_scalar(srow, n_pad, pad_f, xa, xb, weight, &mut acc);
                        }
                        wsum += width * weight;
                    }
                }
                if wsum > 0.0 {
                    let inv = 1.0 / wsum;
                    let t = if rad < 0.5 { rad * 2.0 } else { 1.0 };
                    for c in 0..4 {
                        let v = (acc[c] * inv) as f32;
                        row[x * 4 + c] = if t < 1.0 { data[i + c] + (v - data[i + c]) * t } else { v };
                    }
                } else {
                    row[x * 4..x * 4 + 4].copy_from_slice(&data[i..i + 4]);
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disc_keeps_mass_and_size() {
        let n = 101;
        let mut img = vec![0.0f32; n * n * 4];
        let c = (50 * n + 50) * 4;
        img[c..c + 4].copy_from_slice(&[1.0; 4]);
        for (blades, curv, rim) in [(0usize, 0.0f32, 0.0f32), (6, 0.0, 0.25), (6, 0.5, 0.25)] {
            let out = gather_uniform(&img, n, n, 10.0, &Shape::new(blades, 0.3, curv), rim, Edge::Transparent);
            let mass: f32 = out.chunks_exact(4).map(|p| p[3]).sum();
            assert!((mass - 1.0).abs() < 0.02, "mass {blades} {curv} {rim}: {mass}");
            // Area of the disc is pi r^2 = 314 pixels: the impulse spreads across it.
            let lit = out.chunks_exact(4).filter(|p| p[3] > 0.5 / 314.0).count();
            assert!((lit as f32 - 314.0).abs() < 25.0, "lit {blades} {curv} {rim}: {lit}");
        }
    }

    #[test]
    fn flat_stays_flat() {
        let n = 40;
        let img = vec![0.5f32; n * n * 4];
        let r: Vec<f32> = (0..n * n).map(|i| (i % n) as f32 * 0.4).collect();
        let out = gather_varying(&img, n, n, &r, &Shape::new(5, 0.0, 0.4), 0.25, 0.6, Edge::Extend);
        for v in out {
            assert!((v - 0.5).abs() < 1e-4, "flat drifted: {v}");
        }
    }

    #[test]
    fn uniform_matches_varying_exact() {
        let (w, h) = (64, 48);
        let mut img = vec![0.0f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let i = (y * w + x) * 4;
                img[i] = ((x * 7 + y * 13) % 29) as f32 / 28.0;
                img[i + 1] = ((x * 11 + y * 5) % 31) as f32 / 30.0;
                img[i + 2] = if x == 20 && y == 18 { 200.0 } else { 0.2 };
                img[i + 3] = 1.0;
            }
        }
        let shape = Shape::new(6, 0.2, 0.4);
        let r = vec![7.5f32; w * h];
        let u = gather_uniform(&img, w, h, 7.5, &shape, 0.25, Edge::Extend);
        let v = gather_varying(&img, w, h, &r, &shape, 0.25, 0.0, Edge::Extend);
        let mut max_err = 0.0f32;
        for (a, b) in u.iter().zip(&v) {
            max_err = max_err.max((a - b).abs());
        }
        assert!(max_err < 1e-4, "uniform vs varying max_err = {max_err}");
    }
}
