//! Noise you add: film grain, plain noise, salt and pepper, dust and scratches.
//!
//! Grain and dust are sized in document units, so a preview and a final render show
//! the same grain, only sharper. Grain finer than a pixel is averaged away at the
//! strength a real scan at that resolution would show. All randomness is hashed
//! from the seed and the position.

use crate::util::{self, luma, smoothstep};
use doodla_core::blur::{self as core_blur, Edge};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::rng::{self, hash2, hash3, unit_f32};
use doodla_core::{Field, Rect, par};

/// Adds the noise ops.
pub fn register(reg: &mut Registry) {
    for op in [GRAIN, ADD_NOISE, SALT_AND_PEPPER, DUST] {
        reg.add(op);
    }
}

const F: &str = "filters";

/// Keeps noise from pushing a value past black or white (values already outside
/// 0..1, such as bright light, keep their own range).
#[inline]
fn in_range(c: [f32; 3], o: [f32; 3]) -> [f32; 3] {
    std::array::from_fn(|k| o[k].clamp(c[k].min(0.0), c[k].max(1.0)))
}

/// A standard normal value from a hash.
#[inline]
fn normal(h: u64) -> f32 {
    let u1 = ((h >> 40) as f32 + 0.5) * (1.0 / (1u64 << 24) as f32);
    let u2 = ((h & 0xff_ffff) as f32) * (1.0 / (1u64 << 24) as f32);
    (-2.0 * u1.ln()).sqrt() * (std::f32::consts::TAU * u2).cos()
}

/// White Gaussian noise on a pixel grid, then shaped to correlation length `size_px`
/// (pixels) and unit standard deviation. Grain finer than a pixel is returned
/// unblurred with its standard deviation scaled down as averaging would.
fn grain_plane(w: usize, h: usize, seed: u64, stream: i64, size_px: f32) -> Vec<f32> {
    let mut d = vec![0.0f32; w * h];
    par::rows_mut(&mut d, w, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = normal(hash3(seed, x as i64, y as i64, stream));
        }
    });
    if size_px <= 1.0 {
        let k = size_px.max(0.0);
        d.iter_mut().for_each(|v| *v *= k);
        return d;
    }
    // Two scales give the clumped look of real silver grain.
    let sigma = 0.5 * size_px;
    let mut a = Field::from_data(w, h, Rect::new(0.0, 0.0, w as f64, h as f64), d.clone());
    core_blur::gaussian_field(&mut a, sigma, sigma, Edge::Wrap);
    let mut b = Field::from_data(w, h, Rect::new(0.0, 0.0, w as f64, h as f64), d);
    core_blur::gaussian_field(&mut b, sigma * 2.2, sigma * 2.2, Edge::Wrap);
    let norm = |f: &Field| {
        let n = f.data.len() as f64;
        let ss = par::sum_f64(f.data.len(), |i| (f.data[i] as f64).powi(2));
        (1.0 / (ss / n).sqrt().max(1e-12)) as f32
    };
    let (ka, kb) = (norm(&a), norm(&b));
    let mut out: Vec<f32> = a.data.iter().zip(&b.data).map(|(x, y)| 0.85 * x * ka + 0.55 * y * kb).collect();
    let k = norm(&Field::from_data(w, h, Rect::new(0.0, 0.0, w as f64, h as f64), out.clone()));
    // Slightly skewed like real grain: dense clumps are darker than the gaps are light.
    out.iter_mut().for_each(|v| {
        let u = *v * k;
        *v = u - 0.12 * (u * u - 1.0);
    });
    let mean = (par::sum_f64(out.len(), |i| out[i] as f64) / out.len() as f64) as f32;
    out.iter_mut().for_each(|v| *v -= mean);
    let k = norm(&Field::from_data(w, h, Rect::new(0.0, 0.0, w as f64, h as f64), out.clone()));
    out.iter_mut().for_each(|v| *v *= k);
    out
}

/// Film grain.
pub const GRAIN: OpSpec = OpSpec {
    name: "grain",
    family: F,
    kind: OpKind::Filter,
    doc: "Film grain: clumpy, sized grain strongest in the midtones, like a photographic emulsion. size is in document units, so previews and finals match.",
    params: &[
        ParamSpec::float("strength", 0.35).range(0.0, 2.0).sweep(0.0, 1.0).doc("How visible the grain is."),
        ParamSpec::length("size", 1.2).range(0.0, 1.0e3).sweep(0.5, 4.0).doc("Grain size in document units."),
        ParamSpec::float("chroma", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("0 is monochrome grain; 1 gives each color channel its own grain, as color film does."),
        ParamSpec::float("shadows", 0.45)
            .range(0.0, 2.0)
            .sweep(0.0, 1.5)
            .doc("Grain in the shadows relative to the midtones."),
        ParamSpec::float("highlights", 0.3)
            .range(0.0, 2.0)
            .sweep(0.0, 1.5)
            .doc("Grain in the highlights relative to the midtones."),
        ParamSpec::seed("seed").doc("Grain pattern; defaults to the program seed."),
    ],
    run: grain,
};

fn grain(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let s = p.f("strength") as f32 * 0.16;
    let size = p.len("size") as f32;
    let chroma = p.f("chroma") as f32;
    let (sh, hi) = (p.f("shadows") as f32, p.f("highlights") as f32);
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if s == 0.0 {
        return Ok(Value::None);
    }
    let lum = grain_plane(w, h, seed, 0, size);
    let col: Vec<Vec<f32>> =
        if chroma > 0.0 { (1..=3).map(|k| grain_plane(w, h, seed, k, size)).collect() } else { Vec::new() };
    // Color film's dye clouds differ between layers but stay correlated: even full
    // chroma keeps most of the grain shared.
    let kc = 0.55 * chroma;
    let km = (1.0 - kc * kc).sqrt();
    util::map_rgb_xy(layer, |x, y, c| {
        let i = y * w + x;
        let l = luma(c).clamp(0.0, 1.0);
        // Bernstein blend of shadow, midtone and highlight response.
        let t = sh * (1.0 - l) * (1.0 - l) + 2.0 * l * (1.0 - l) + hi * l * l;
        let a = s * t * 1.4;
        let n = lum[i];
        let o = if col.is_empty() {
            [c[0] + a * n, c[1] + a * n, c[2] + a * n]
        } else {
            [
                c[0] + a * (km * n + kc * col[0][i]),
                c[1] + a * (km * n + kc * col[1][i]),
                c[2] + a * (km * n + kc * col[2][i]),
            ]
        };
        in_range(c, o)
    });
    Ok(Value::None)
}

const DISTRIBUTIONS: [&str; 2] = ["gaussian", "uniform"];

/// Plain per-pixel noise.
pub const ADD_NOISE: OpSpec = OpSpec {
    name: "add_noise",
    family: F,
    kind: OpKind::Filter,
    doc: "Adds digital noise, independent at every pixel. For sized, photographic noise use grain.",
    params: &[
        ParamSpec::float("strength", 0.08)
            .range(0.0, 2.0)
            .sweep(0.0, 0.3)
            .doc("Standard deviation of the noise (0..1 of full range)."),
        ParamSpec::choice("distribution", &DISTRIBUTIONS, "gaussian").doc("gaussian or uniform."),
        ParamSpec::bool("monochrome", false).doc("The same noise in every channel (gray noise) instead of colored."),
        ParamSpec::seed("seed").doc("Noise pattern; defaults to the program seed."),
    ],
    run: add_noise,
};

fn add_noise(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let s = p.f("strength") as f32;
    let uniform = p.s("distribution") == "uniform";
    let mono = p.b("monochrome");
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    if s == 0.0 {
        return Ok(Value::None);
    }
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2_fma() {
        let w = layer.width;
        par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
            for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
                unsafe { add_noise_row_avx2(row, w, y0 + dy, seed, s, uniform, mono) };
            }
        });
        return Ok(Value::None);
    }
    let draw = move |hsh: u64| if uniform { (unit_f32(hsh) * 2.0 - 1.0) * 3f32.sqrt() } else { normal(hsh) };
    util::map_rgb_xy(layer, |x, y, c| {
        let base = hash2(seed, x as i64, y as i64);
        let n: [f32; 3] =
            std::array::from_fn(|k| draw(rng::mix64(base ^ ((if mono { 0 } else { k } as u64 + 1) * 0x9e37_79b9))));
        in_range(c, [c[0] + s * n[0], c[1] + s * n[1], c[2] + s * n[2]])
    });
    Ok(Value::None)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn add_noise_row_avx2(
    row: &mut [f32],
    w: usize,
    y: usize,
    seed: u64,
    s: f32,
    uniform: bool,
    mono: bool,
) {
    use crate::simd::avx2::{load_rgba8, normal8, store_rgba8};
    use std::arch::x86_64::*;

    unsafe {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let vs = _mm256_set1_ps(s);
        let sqrt3 = 3f32.sqrt();
        let yi = y as i64;
        let ptr = row.as_mut_ptr();
        let mut x = 0usize;
        while x + 8 <= w {
            let p = ptr.add(x * 4);
            let (pr, pg, pb, a) = load_rgba8(p);
            let opaque = _mm256_movemask_ps(_mm256_cmp_ps(a, one, _CMP_EQ_OQ)) == 0xff;
            let (r, g, b) = if opaque {
                (pr, pg, pb)
            } else {
                let pos = _mm256_cmp_ps(a, zero, _CMP_GT_OQ);
                let inv_a = _mm256_and_ps(pos, _mm256_div_ps(one, _mm256_blendv_ps(one, a, pos)));
                (_mm256_mul_ps(pr, inv_a), _mm256_mul_ps(pg, inv_a), _mm256_mul_ps(pb, inv_a))
            };
            let (nr, ng, nb) = if mono {
                let mut h = [0u64; 8];
                for i in 0..8 {
                    h[i] = rng::mix64(hash2(seed, (x + i) as i64, yi) ^ 0x9e37_79b9);
                }
                let n = if uniform {
                    let mut u = [0.0f32; 8];
                    for i in 0..8 {
                        u[i] = (unit_f32(h[i]) * 2.0 - 1.0) * sqrt3;
                    }
                    _mm256_loadu_ps(u.as_ptr())
                } else {
                    normal8(h)
                };
                (n, n, n)
            } else {
                let mut hr = [0u64; 8];
                let mut hg = [0u64; 8];
                let mut hb = [0u64; 8];
                for i in 0..8 {
                    let base = hash2(seed, (x + i) as i64, yi);
                    hr[i] = rng::mix64(base ^ 0x9e37_79b9);
                    hg[i] = rng::mix64(base ^ (2 * 0x9e37_79b9));
                    hb[i] = rng::mix64(base ^ (3 * 0x9e37_79b9));
                }
                if uniform {
                    let mut ur = [0.0f32; 8];
                    let mut ug = [0.0f32; 8];
                    let mut ub = [0.0f32; 8];
                    for i in 0..8 {
                        ur[i] = (unit_f32(hr[i]) * 2.0 - 1.0) * sqrt3;
                        ug[i] = (unit_f32(hg[i]) * 2.0 - 1.0) * sqrt3;
                        ub[i] = (unit_f32(hb[i]) * 2.0 - 1.0) * sqrt3;
                    }
                    (_mm256_loadu_ps(ur.as_ptr()), _mm256_loadu_ps(ug.as_ptr()), _mm256_loadu_ps(ub.as_ptr()))
                } else {
                    (normal8(hr), normal8(hg), normal8(hb))
                }
            };
            let clamp_in = |c: __m256, o: __m256| {
                _mm256_min_ps(_mm256_max_ps(o, _mm256_min_ps(c, zero)), _mm256_max_ps(c, one))
            };
            let or = clamp_in(r, _mm256_fmadd_ps(vs, nr, r));
            let og = clamp_in(g, _mm256_fmadd_ps(vs, ng, g));
            let ob = clamp_in(b, _mm256_fmadd_ps(vs, nb, b));
            if opaque {
                store_rgba8(p, or, og, ob, a);
            } else {
                store_rgba8(p, _mm256_mul_ps(or, a), _mm256_mul_ps(og, a), _mm256_mul_ps(ob, a), a);
            }
            x += 8;
        }
        let draw = |hsh: u64| if uniform { (unit_f32(hsh) * 2.0 - 1.0) * sqrt3 } else { normal(hsh) };
        while x < w {
            let px = &mut row[x * 4..x * 4 + 4];
            let a = px[3];
            if a > 0.0 {
                let inv = 1.0 / a;
                let c = [px[0] * inv, px[1] * inv, px[2] * inv];
                let base = hash2(seed, x as i64, yi);
                let n: [f32; 3] = std::array::from_fn(|k| {
                    draw(rng::mix64(base ^ ((if mono { 0 } else { k } as u64 + 1) * 0x9e37_79b9)))
                });
                let o = in_range(c, [c[0] + s * n[0], c[1] + s * n[1], c[2] + s * n[2]]);
                px[0] = o[0] * a;
                px[1] = o[1] * a;
                px[2] = o[2] * a;
            }
            x += 1;
        }
    }
}

/// Salt and pepper noise.
pub const SALT_AND_PEPPER: OpSpec = OpSpec {
    name: "salt_and_pepper",
    family: F,
    kind: OpKind::Filter,
    doc: "Sets a random fraction of pixels to pure white or black, like transmission errors or a dusty sensor.",
    params: &[
        ParamSpec::float("density", 0.02).range(0.0, 1.0).sweep(0.0, 0.1).doc("Fraction of pixels hit."),
        ParamSpec::float("salt", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Share of hits that are white (the rest are black)."),
        ParamSpec::seed("seed").doc("Pattern; defaults to the program seed."),
    ],
    run: salt_and_pepper,
};

fn salt_and_pepper(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let d = p.f("density") as f32;
    let salt = p.f("salt") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    if d <= 0.0 {
        return Ok(Value::None);
    }
    let w = layer.width;
    par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
            let yi = (y0 + dy) as i64;
            for x in 0..w {
                let hsh = hash2(seed, x as i64, yi);
                if unit_f32(hsh) < d {
                    let px = &mut row[x * 4..x * 4 + 4];
                    let a = px[3];
                    if a > 0.0 {
                        let v = if unit_f32(rng::mix64(hsh)) < salt { a } else { 0.0 };
                        px[0] = v;
                        px[1] = v;
                        px[2] = v;
                    }
                }
            }
        }
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Dust and scratches

/// Dust and scratches.
pub const DUST: OpSpec = OpSpec {
    name: "dust",
    family: F,
    kind: OpKind::Filter,
    doc: "Adds dust specks, fibers and long scratches like an old film scan or a dusty print. White marks read as dust on a negative; black as dust on a slide or print.",
    params: &[
        ParamSpec::float("density", 4.0).range(0.0, 1000.0).sweep(0.0, 20.0).doc("Specks per square inch."),
        ParamSpec::length("size", 1.5)
            .range(0.0, 1.0e3)
            .sweep(0.5, 4.0)
            .doc("Typical speck size in document units (a few are much larger)."),
        ParamSpec::float("fibers", 0.15)
            .range(0.0, 1.0)
            .sweep(0.0, 0.5)
            .doc("Share of specks that are curly hairs and fibers."),
        ParamSpec::int("scratches", 2).range(0.0, 100.0).sweep(0.0, 8.0).doc("Long scratches running down the frame."),
        ParamSpec::color("color", "white").doc("Color of the dust."),
        ParamSpec::float("opacity", 0.85).range(0.0, 1.0).sweep(0.2, 1.0).doc("Strongest speck opacity."),
        ParamSpec::seed("seed").doc("Pattern; defaults to the program seed."),
    ],
    run: dust,
};

/// Coverage canvas for the marks, in pixels.
struct Cover {
    w: usize,
    h: usize,
    c: Vec<f32>,
}

impl Cover {
    /// Paints coverage `f(px, py)` (0..1) over a pixel box, keeping the maximum.
    fn paint(&mut self, x0: f32, y0: f32, x1: f32, y1: f32, f: impl Fn(f32, f32) -> f32) {
        let xa = x0.floor().max(0.0) as usize;
        let ya = y0.floor().max(0.0) as usize;
        let xb = (x1.ceil().max(0.0) as usize).min(self.w);
        let yb = (y1.ceil().max(0.0) as usize).min(self.h);
        for y in ya..yb {
            for x in xa..xb {
                let v = f(x as f32 + 0.5, y as f32 + 0.5);
                if v > 0.0 {
                    let i = y * self.w + x;
                    self.c[i] = self.c[i].max(v.min(1.0));
                }
            }
        }
    }
}

/// Distance from `p` to the segment `a`..`b`.
#[inline]
fn seg_dist(px: f32, py: f32, ax: f32, ay: f32, bx: f32, by: f32) -> f32 {
    let (dx, dy) = (bx - ax, by - ay);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((px - ax) * dx + (py - ay) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (px - ax - t * dx).hypot(py - ay - t * dy)
}

/// Antialiased coverage of a mark of half width `hw` (pixels) at distance `d`. Marks
/// thinner than a pixel fade instead of vanishing.
#[inline]
fn line_cov(d: f32, hw: f32) -> f32 {
    let hw2 = hw.max(0.5);
    (hw2 + 0.5 - d).clamp(0.0, 1.0) * (hw / hw2).min(1.0)
}

fn dust(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let density = p.f("density");
    let size = p.len("size") as f32;
    let fibers = p.f("fibers") as f32;
    let scratches = p.i("scratches") as u64;
    let color = p.color("color");
    let opacity = p.f("opacity") as f32;
    let seed = p.seed("seed");
    let inch = ctx.inch;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let ext = layer.extent();
    let mut cov = Cover { w, h, c: vec![0.0; w * h] };
    let area_in2 = ext.w * ext.h / (inch * inch);
    let n = (density * area_in2).round() as u64;
    let mut r = rng::rng(seed, 0x0d57);
    // Positions are drawn in document fractions so the layout is the same at any
    // density.
    for _ in 0..n {
        let (fx, fy) = (r.f32(), r.f32());
        let (cx, cy) = (fx * w as f32, fy * h as f32);
        // Log-uniform sizes: many tiny specks, a few big ones.
        let s = size * 0.35 * (r.f32() * 2.4).exp();
        let op = opacity * (0.45 + 0.55 * r.f32());
        if r.f32() < fibers {
            // A curly fiber: a wandering polyline.
            let len = s * (6.0 + 14.0 * r.f32());
            let segs = 14;
            let mut ang = r.f32() * std::f32::consts::TAU;
            let turn = (r.f32() - 0.5) * 0.9;
            let mut pts = vec![(cx, cy)];
            for _ in 0..segs {
                ang += turn + (r.f32() - 0.5) * 0.5;
                let (lx, ly) = *pts.last().unwrap();
                pts.push((lx + ang.cos() * len / segs as f32, ly + ang.sin() * len / segs as f32));
            }
            let hw = (0.18 * s).max(0.15 * size) * 0.5;
            let (mut x0, mut y0, mut x1, mut y1) = (f32::MAX, f32::MAX, f32::MIN, f32::MIN);
            for &(x, y) in &pts {
                x0 = x0.min(x);
                y0 = y0.min(y);
                x1 = x1.max(x);
                y1 = y1.max(y);
            }
            let m = hw + 2.0;
            cov.paint(x0 - m, y0 - m, x1 + m, y1 + m, |px, py| {
                let mut dm = f32::MAX;
                for k in 0..pts.len() - 1 {
                    dm = dm.min(seg_dist(px, py, pts[k].0, pts[k].1, pts[k + 1].0, pts[k + 1].1));
                }
                line_cov(dm, hw) * op
            });
        } else {
            // An irregular blob: a disc whose edge wobbles with a few harmonics.
            let rad = 0.5 * s;
            let ph: [f32; 3] = [r.f32() * 6.3, r.f32() * 6.3, r.f32() * 6.3];
            let amp: [f32; 3] = [0.18 * r.f32(), 0.12 * r.f32(), 0.08 * r.f32()];
            let m = rad * 1.5 + 2.0;
            cov.paint(cx - m, cy - m, cx + m, cy + m, |px, py| {
                let (dx, dy) = (px - cx, py - cy);
                let a = dy.atan2(dx);
                let rr = rad
                    * (1.0
                        + amp[0] * (2.0 * a + ph[0]).sin()
                        + amp[1] * (3.0 * a + ph[1]).sin()
                        + amp[2] * (5.0 * a + ph[2]).sin());
                let dd = dx.hypot(dy) - rr;
                // Small specks have a soft core like out-of-focus dust.
                let edge = (0.5 - dd).clamp(0.0, 1.0);
                let core = if rr < 1.0 { rr.max(0.25) } else { 1.0 };
                edge * core * op
            });
        }
    }
    // Scratches: long, nearly vertical, thin, with wobble and breaks.
    let mut rs = rng::rng(seed, 0x5c7a);
    for _ in 0..scratches {
        let x = rs.f32() * w as f32;
        let ya = rs.f32() * 0.4 * h as f32;
        let yb = h as f32 * (0.6 + 0.4 * rs.f32());
        let tilt = (rs.f32() - 0.5) * 0.04;
        let hw = size * (0.12 + 0.2 * rs.f32());
        let op = opacity * (0.4 + 0.5 * rs.f32());
        let (f1, f2, ph) = (rs.f32() * 3.0 + 1.0, rs.f32() * 9.0 + 4.0, rs.f32() * 6.3);
        let wob = size * 2.0;
        let sseed = rs.next_u64();
        let hh = h as f32;
        cov.paint(x - wob - 4.0 - tilt.abs() * hh, ya, x + wob + 4.0 + tilt.abs() * hh, yb, |px, py| {
            let t = py / hh;
            let cxl = x + tilt * (py - ya) + wob * ((t * f1 + ph).sin() * 0.6 + (t * f2).sin() * 0.25);
            let dd = (px - cxl).abs();
            // Breaks and uneven depth along the length.
            let seg = (py / (size * 6.0)).floor() as i64;
            let gate = unit_f32(hash2(sseed, seg, 0));
            let depth = smoothstep(0.15, 0.35, gate) * (0.6 + 0.4 * unit_f32(hash2(sseed, seg, 1)));
            let fade = smoothstep(ya, ya + hh * 0.05, py) * (1.0 - smoothstep(yb - hh * 0.05, yb, py));
            line_cov(dd, hw) * op * depth * fade
        });
    }
    let cprem = [color.r, color.g, color.b];
    let ca = color.a;
    let c = &cov.c;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let k = c[y * w + x] * ca;
            if k <= 0.0 {
                continue;
            }
            let px = &mut row[x * 4..x * 4 + 4];
            for i in 0..3 {
                px[i] = cprem[i] * k + px[i] * (1.0 - k);
            }
            px[3] = k + px[3] * (1.0 - k);
        }
    });
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grain_plane_has_unit_spread() {
        for size in [0.5f32, 2.0, 6.0] {
            let g = grain_plane(256, 256, 7, 0, size);
            let n = g.len() as f64;
            let mean: f64 = g.iter().map(|&v| v as f64).sum::<f64>() / n;
            let var: f64 = g.iter().map(|&v| (v as f64 - mean).powi(2)).sum::<f64>() / n;
            let want = if size <= 1.0 { (size * size) as f64 } else { 1.0 };
            assert!(mean.abs() < 0.05 && (var - want).abs() < 0.1 * want.max(0.25), "{size}: {mean} {var}");
        }
    }

    #[test]
    fn normals_look_normal() {
        let v: Vec<f32> = (0..20000).map(|i| normal(rng::hash1(1, i))).collect();
        let m = v.iter().sum::<f32>() / v.len() as f32;
        let s = (v.iter().map(|x| (x - m) * (x - m)).sum::<f32>() / v.len() as f32).sqrt();
        assert!(m.abs() < 0.03 && (s - 1.0).abs() < 0.03);
    }
}
