//! Noise you add: film grain, plain noise, salt and pepper, dust and scratches.
//!
//! Grain and dust are sized in document units, so a preview and a final render show
//! the same grain, only sharper. Grain finer than a pixel is averaged away at the
//! strength a real scan at that resolution would show. All randomness is hashed
//! from the seed and the position.

use crate::util::{self, luma, smoothstep};
use doodla_core::blur::Edge;
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::par;
use doodla_core::rng::{self, hash2, hash3, unit_f32};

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

/// The document pixel of the layer's first pixel, so per-pixel noise hashed from
/// document pixels is the same in a region of a render as in the whole.
fn doc_pixel(l: &doodla_core::Layer) -> (i64, i64) {
    ((l.origin.0 * l.density).round() as i64, (l.origin.1 * l.density).round() as i64)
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
    let n = w * h;
    let mut d = vec![0.0f32; n];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = crate::simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = crate::simd::has_neon();
    par::bands_mut(&mut d, w, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w).enumerate() {
            let yi = (y0 + dy) as i64;
            let mut x = 0usize;
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    use std::arch::x86_64::_mm256_storeu_ps;
                    while x + 8 <= w {
                        let mut hs = [0u64; 8];
                        for k in 0..8 {
                            hs[k] = hash3(seed, (x + k) as i64, yi, stream);
                        }
                        let v = crate::simd::avx2::normal8(hs);
                        _mm256_storeu_ps(row.as_mut_ptr().add(x), v);
                        x += 8;
                    }
                }
            }
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe {
                    use std::arch::aarch64::vst1q_f32;
                    while x + 4 <= w {
                        let mut hs = [0u64; 4];
                        for k in 0..4 {
                            hs[k] = hash3(seed, (x + k) as i64, yi, stream);
                        }
                        let v = crate::simd::neon::normal4(hs);
                        vst1q_f32(row.as_mut_ptr().add(x), v);
                        x += 4;
                    }
                }
            }
            while x < w {
                row[x] = normal(hash3(seed, x as i64, yi, stream));
                x += 1;
            }
        }
    });
    if size_px <= 1.0 {
        let k = size_px.max(0.0);
        par::bands_mut(&mut d, w, 16, |_, band| {
            for v in band.iter_mut() {
                *v *= k;
            }
        });
        return d;
    }
    // Grains at the given size, a crisp finer share (single small grains) and only a
    // faint coarser share (clumps): real emulsion reads as sand, not as mottle.
    let sigma = 0.5 * size_px;
    let mut a = vec![0.0f32; n];
    let mut b = vec![0.0f32; n];
    let mut c = vec![0.0f32; n];
    let mut tmp = vec![0.0f32; n];
    crate::sep::gauss_planes_into::<1>(&d, &mut a, &mut tmp, w, h, sigma, Edge::Wrap);
    crate::sep::gauss_planes_into::<1>(&d, &mut b, &mut tmp, w, h, sigma * 2.0, Edge::Wrap);
    let fine = sigma * 0.45;
    if fine > 0.3 {
        crate::sep::gauss_planes_into::<1>(&d, &mut c, &mut tmp, w, h, fine, Edge::Wrap);
    } else {
        c.copy_from_slice(&d);
    }

    let inv_rms = |buf: &[f32]| -> f32 {
        let ss = par::sum_f64(buf.len(), |i| (buf[i] as f64) * (buf[i] as f64));
        (1.0 / (ss / buf.len() as f64).sqrt().max(1e-12)) as f32
    };
    let ka = 0.85 * inv_rms(&a);
    let kb = 0.22 * inv_rms(&b);
    let kc = 0.45 * inv_rms(&c);
    par::bands_mut(&mut d, w, 16, |y0, band| {
        let base = y0 * w;
        for (i, dst) in band.iter_mut().enumerate() {
            *dst = a[base + i] * ka + b[base + i] * kb + c[base + i] * kc;
        }
    });
    let k1 = inv_rms(&d);
    // Slightly skewed like real grain: dense clumps are darker than the gaps are light.
    par::bands_mut(&mut d, w, 16, |_, band| {
        for v in band.iter_mut() {
            let u = *v * k1;
            *v = u - 0.12 * (u * u - 1.0);
        }
    });
    let mean = (par::sum_f64(n, |i| d[i] as f64) / n as f64) as f32;
    let ss = par::sum_f64(n, |i| {
        let v = d[i] as f64 - mean as f64;
        v * v
    });
    let k2 = (1.0 / (ss / n as f64).sqrt().max(1e-12)) as f32;
    par::bands_mut(&mut d, w, 16, |_, band| {
        for v in band.iter_mut() {
            *v = (*v - mean) * k2;
        }
    });
    d
}

/// Film grain.
pub const GRAIN: OpSpec = OpSpec {
    name: "grain",
    family: F,
    kind: OpKind::Filter,
    doc: "Film grain: clumpy, sized grain strongest in the midtones, like a photographic emulsion. size is in document units, so previews and finals match.",
    params: &[
        ParamSpec::float("strength", 0.35).range(0.0, 2.0).sweep(0.0, 1.0).doc(
            "How visible the grain is. On a near-black surface (a night wall, a dark sign) small steps show \
             strongly: 0.03 to 0.06 with shadows=0.3 is a fine texture; 0.12 and up reads rough.",
        ),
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
    if s == 0.0 || w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let lum = grain_plane(w, h, seed, 0, size);
    let col: Vec<Vec<f32>> =
        if chroma > 0.0 { (1..=3).map(|k| grain_plane(w, h, seed, k, size)).collect() } else { Vec::new() };
    // Color film's dye clouds differ between layers but stay correlated: even full
    // chroma keeps most of the grain shared.
    let kc = 0.55 * chroma;
    let km = (1.0 - kc * kc).sqrt();
    let s14 = s * 1.4;
    let has_col = !col.is_empty();
    par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
        let base = y0 * w;
        for (idx_px, px) in band.chunks_exact_mut(4).enumerate() {
            let alpha = px[3];
            if alpha <= 0.0 {
                continue;
            }
            let inv_a = 1.0 / alpha;
            let c = [px[0] * inv_a, px[1] * inv_a, px[2] * inv_a];
            let l = luma(c).clamp(0.0, 1.0);
            let om = 1.0 - l;
            let t = sh * om * om + 2.0 * l * om + hi * l * l;
            let amp = s14 * t;
            let i = base + idx_px;
            let n = lum[i];
            let o = if !has_col {
                [c[0] + amp * n, c[1] + amp * n, c[2] + amp * n]
            } else {
                [
                    c[0] + amp * (km * n + kc * col[0][i]),
                    c[1] + amp * (km * n + kc * col[1][i]),
                    c[2] + amp * (km * n + kc * col[2][i]),
                ]
            };
            let clamped = in_range(c, o);
            px[0] = clamped[0] * alpha;
            px[1] = clamped[1] * alpha;
            px[2] = clamped[2] * alpha;
        }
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
        ParamSpec::float("strength", 0.02)
            .varying()
            .range(0.0, 2.0)
            .sweep(0.0, 0.3)
            .doc("Standard deviation of the noise (0..1 of full range), or a Field of them. 0.02 is a fine texture; 0.08 is heavy."),
        ParamSpec::choice("distribution", &DISTRIBUTIONS, "gaussian").doc("gaussian or uniform."),
        ParamSpec::bool("monochrome", true).doc("The same noise in every channel (gray noise); False gives colored noise."),
        ParamSpec::seed("seed").doc("Noise pattern; defaults to the program seed."),
    ],
    run: add_noise,
};

fn add_noise(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let strength = p.scalar("strength");
    let uniform = p.s("distribution") == "uniform";
    let mono = p.b("monochrome");
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let Some(s) = strength.constant() else {
        // Strength that varies per pixel.
        let f = strength.on_grid_of(layer);
        let (ox, oy) = doc_pixel(layer);
        let w = layer.width;
        let draw = move |hsh: u64| if uniform { (unit_f32(hsh) * 2.0 - 1.0) * 3f32.sqrt() } else { normal(hsh) };
        util::map_rgb_xy(layer, |x, y, c| {
            let s = f[y * w + x].max(0.0);
            let base = hash2(seed, x as i64 + ox, y as i64 + oy);
            let n: [f32; 3] =
                std::array::from_fn(|k| draw(rng::mix64(base ^ ((if mono { 0 } else { k } as u64 + 1) * 0x9e37_79b9))));
            in_range(c, [c[0] + s * n[0], c[1] + s * n[1], c[2] + s * n[2]])
        });
        return Ok(Value::None);
    };
    let s = s as f32;
    if s == 0.0 {
        return Ok(Value::None);
    }
    let (ox, oy) = doc_pixel(layer);
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2_fma() {
        let w = layer.width;
        par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
            for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
                unsafe { add_noise_row_avx2(row, w, y0 + dy, (ox, oy), seed, s, uniform, mono) };
            }
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::has_neon() {
        let w = layer.width;
        par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
            for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
                unsafe { add_noise_row_neon(row, w, y0 + dy, (ox, oy), seed, s, uniform, mono) };
            }
        });
        return Ok(Value::None);
    }
    let draw = move |hsh: u64| if uniform { (unit_f32(hsh) * 2.0 - 1.0) * 3f32.sqrt() } else { normal(hsh) };
    util::map_rgb_xy(layer, |x, y, c| {
        let base = hash2(seed, x as i64 + ox, y as i64 + oy);
        let n: [f32; 3] =
            std::array::from_fn(|k| draw(rng::mix64(base ^ ((if mono { 0 } else { k } as u64 + 1) * 0x9e37_79b9))));
        in_range(c, [c[0] + s * n[0], c[1] + s * n[1], c[2] + s * n[2]])
    });
    Ok(Value::None)
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn add_noise_row_avx2(
    row: &mut [f32],
    w: usize,
    y: usize,
    origin: (i64, i64),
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
        let yi = y as i64 + origin.1;
        let xo = origin.0;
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
                    h[i] = rng::mix64(hash2(seed, (x + i) as i64 + xo, yi) ^ 0x9e37_79b9);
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
                    let base = hash2(seed, (x + i) as i64 + xo, yi);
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
            let clamp_in =
                |c: __m256, o: __m256| _mm256_min_ps(_mm256_max_ps(o, _mm256_min_ps(c, zero)), _mm256_max_ps(c, one));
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
                let base = hash2(seed, x as i64 + xo, yi);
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

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn add_noise_row_neon(
    row: &mut [f32],
    w: usize,
    y: usize,
    origin: (i64, i64),
    seed: u64,
    s: f32,
    uniform: bool,
    mono: bool,
) {
    use crate::simd::neon::{load_rgba4, normal4, store_rgba4};
    use std::arch::aarch64::*;

    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let vs = vdupq_n_f32(s);
    let sqrt3 = 3f32.sqrt();
    let yi = y as i64 + origin.1;
    let xo = origin.0;
    let ptr = row.as_mut_ptr();
    let mut x = 0usize;
    while x + 4 <= w {
        let p = unsafe { ptr.add(x * 4) };
        let (pr, pg, pb, a) = unsafe { load_rgba4(p) };
        let opaque = vminvq_u32(vceqq_f32(a, one)) != 0;
        let (r, g, b) = if opaque {
            (pr, pg, pb)
        } else {
            let pos = vcgtq_f32(a, zero);
            let inv_a =
                vreinterpretq_f32_u32(vandq_u32(pos, vreinterpretq_u32_f32(vdivq_f32(one, vbslq_f32(pos, a, one)))));
            (vmulq_f32(pr, inv_a), vmulq_f32(pg, inv_a), vmulq_f32(pb, inv_a))
        };
        let (nr, ng, nb) = if mono {
            let mut h = [0u64; 4];
            for i in 0..4 {
                h[i] = rng::mix64(hash2(seed, (x + i) as i64 + xo, yi) ^ 0x9e37_79b9);
            }
            let n = if uniform {
                let mut u = [0.0f32; 4];
                for i in 0..4 {
                    u[i] = (unit_f32(h[i]) * 2.0 - 1.0) * sqrt3;
                }
                unsafe { vld1q_f32(u.as_ptr()) }
            } else {
                unsafe { normal4(h) }
            };
            (n, n, n)
        } else {
            let mut hr = [0u64; 4];
            let mut hg = [0u64; 4];
            let mut hb = [0u64; 4];
            for i in 0..4 {
                let base = hash2(seed, (x + i) as i64 + xo, yi);
                hr[i] = rng::mix64(base ^ 0x9e37_79b9);
                hg[i] = rng::mix64(base ^ (2 * 0x9e37_79b9));
                hb[i] = rng::mix64(base ^ (3 * 0x9e37_79b9));
            }
            if uniform {
                let mut ur = [0.0f32; 4];
                let mut ug = [0.0f32; 4];
                let mut ub = [0.0f32; 4];
                for i in 0..4 {
                    ur[i] = (unit_f32(hr[i]) * 2.0 - 1.0) * sqrt3;
                    ug[i] = (unit_f32(hg[i]) * 2.0 - 1.0) * sqrt3;
                    ub[i] = (unit_f32(hb[i]) * 2.0 - 1.0) * sqrt3;
                }
                unsafe { (vld1q_f32(ur.as_ptr()), vld1q_f32(ug.as_ptr()), vld1q_f32(ub.as_ptr())) }
            } else {
                unsafe { (normal4(hr), normal4(hg), normal4(hb)) }
            }
        };
        let or = vminnmq_f32(vmaxnmq_f32(vfmaq_f32(r, vs, nr), vminnmq_f32(r, zero)), vmaxnmq_f32(r, one));
        let og = vminnmq_f32(vmaxnmq_f32(vfmaq_f32(g, vs, ng), vminnmq_f32(g, zero)), vmaxnmq_f32(g, one));
        let ob = vminnmq_f32(vmaxnmq_f32(vfmaq_f32(b, vs, nb), vminnmq_f32(b, zero)), vmaxnmq_f32(b, one));
        if opaque {
            unsafe { store_rgba4(p, or, og, ob, a) };
        } else {
            unsafe { store_rgba4(p, vmulq_f32(or, a), vmulq_f32(og, a), vmulq_f32(ob, a), a) };
        }
        x += 4;
    }
    let draw = |hsh: u64| if uniform { (unit_f32(hsh) * 2.0 - 1.0) * sqrt3 } else { normal(hsh) };
    while x < w {
        let px = &mut row[x * 4..x * 4 + 4];
        let a = px[3];
        if a > 0.0 {
            let inv = 1.0 / a;
            let c = [px[0] * inv, px[1] * inv, px[2] * inv];
            let base = hash2(seed, x as i64 + xo, yi);
            let n: [f32; 3] =
                std::array::from_fn(|k| draw(rng::mix64(base ^ ((if mono { 0 } else { k } as u64 + 1) * 0x9e37_79b9))));
            let o = in_range(c, [c[0] + s * n[0], c[1] + s * n[1], c[2] + s * n[2]]);
            px[0] = o[0] * a;
            px[1] = o[1] * a;
            px[2] = o[2] * a;
        }
        x += 1;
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
    let (ox, oy) = doc_pixel(layer);
    par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
            let yi = (y0 + dy) as i64 + oy;
            for x in 0..w {
                let hsh = hash2(seed, x as i64 + ox, yi);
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
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let ext = layer.extent();
    let mut cov = Cover { w, h, c: vec![0.0; w * h] };
    let area_in2 = ext.w * ext.h / (inch * inch);
    // Specks and fibers of no size leave no mark.
    let n = if size > 0.0 { (density * area_in2).round() as u64 } else { 0 };
    let mut r = rng::rng(seed, 0x0d57);
    // Positions are drawn in document fractions so the layout is the same at any
    // density.
    for _ in 0..n {
        let (fx, fy) = (r.f32(), r.f32());
        let (cx, cy) = (fx * w as f32, fy * h as f32);
        // Heavy tail toward tiny pinpricks with occasional larger flecks.
        let s = size * 0.28 * (r.f32().powf(1.35) * 2.5).exp();
        let op = opacity * (0.45 + 0.55 * r.f32());
        if r.f32() < fibers {
            // A real hair or lint fiber: a smooth, gently curved cubic Bezier arc
            // (C-curve or subtle S-bend, never tight spirals or jagged scribbles) with
            // slight taper toward both tips.
            let len = s * (5.5 + 14.5 * r.f32());
            let ang = r.f32() * std::f32::consts::TAU;
            let (dx, dy) = (ang.cos(), ang.sin());
            let (nx, ny) = (-dy, dx);
            let bend1 = len * (r.f32() - 0.5) * 0.48;
            let bend2 = bend1 * (0.4 + 0.6 * r.f32()) + len * (r.f32() - 0.5) * 0.22;
            let p0 = (cx, cy);
            let p1 = (cx + dx * (len * 0.33) + nx * bend1, cy + dy * (len * 0.33) + ny * bend1);
            let p2 = (cx + dx * (len * 0.67) + nx * bend2, cy + dy * (len * 0.67) + ny * bend2);
            let p3 = (cx + dx * len, cy + dy * len);
            const SEGS: usize = 12;
            let mut pts = [(0.0f32, 0.0f32); SEGS + 1];
            for k in 0..=SEGS {
                let t = k as f32 / SEGS as f32;
                let u = 1.0 - t;
                let b0 = u * u * u;
                let b1 = 3.0 * u * u * t;
                let b2 = 3.0 * u * t * t;
                let b3 = t * t * t;
                pts[k] = (b0 * p0.0 + b1 * p1.0 + b2 * p2.0 + b3 * p3.0, b0 * p0.1 + b1 * p1.1 + b2 * p2.1 + b3 * p3.1);
            }
            let hw_base = (0.14 * s).max(0.14 * size).min(0.85 * size.max(0.5)) * 0.5;
            for k in 0..SEGS {
                let (ax, ay) = pts[k];
                let (bx, by) = pts[k + 1];
                let tm = (k as f32 + 0.5) / SEGS as f32;
                let taper = 0.55 + 0.45 * (tm * std::f32::consts::PI).sin();
                let hw = hw_base * taper;
                let m = hw + 1.5;
                cov.paint(ax.min(bx) - m, ay.min(by) - m, ax.max(bx) + m, ay.max(by) + m, |px, py| {
                    let dm = seg_dist(px, py, ax, ay, bx, by);
                    line_cov(dm, hw) * op
                });
            }
        } else {
            // An irregular, slightly elongated organic dust fleck.
            let rad = 0.48 * s;
            let aspect = 1.0 + 0.85 * r.f32();
            let ang = r.f32() * std::f32::consts::TAU;
            let (ca, sa) = (ang.cos(), ang.sin());
            let ph: [f32; 3] = [r.f32() * 6.3, r.f32() * 6.3, r.f32() * 6.3];
            let amp: [f32; 3] = [0.20 * r.f32(), 0.14 * r.f32(), 0.09 * r.f32()];
            let inv_aspect = 1.0 / aspect;
            let m = rad * aspect * 1.45 + 2.0;
            cov.paint(cx - m, cy - m, cx + m, cy + m, |px, py| {
                let (ox, oy) = (px - cx, py - cy);
                let lx = (ox * ca + oy * sa) * inv_aspect;
                let ly = -ox * sa + oy * ca;
                let a = ly.atan2(lx);
                let rr = rad
                    * (1.0
                        + amp[0] * (2.0 * a + ph[0]).sin()
                        + amp[1] * (3.0 * a + ph[1]).sin()
                        + amp[2] * (5.0 * a + ph[2]).sin());
                let dd = lx.hypot(ly) - rr;
                let edge = (0.5 - dd).clamp(0.0, 1.0);
                // Pinpricks below a pixel fade with their size instead of vanishing.
                let core = rad.min(1.0);
                edge * core * op
            });
        }
    }
    // Scratches: long, nearly straight vertical film-transport hairlines with smooth
    // organic depth variation and occasional faint companion tracks.
    let mut rs = rng::rng(seed, 0x5c7a);
    let paint_scratch = |cov: &mut Cover,
                         x: f32,
                         ya: f32,
                         yb: f32,
                         tilt: f32,
                         hw: f32,
                         op: f32,
                         f1: f32,
                         f2: f32,
                         ph: f32,
                         wob: f32,
                         sseed: u64| {
        let hh = cov.h as f32;
        let seg_len = (size * 14.0).max(16.0);
        let x_lo = x.min(x + tilt * (yb - ya)) - wob - hw - 2.0;
        let x_hi = x.max(x + tilt * (yb - ya)) + wob + hw + 2.0;
        cov.paint(x_lo, ya, x_hi, yb, |px, py| {
            let t = py / hh;
            let cxl = x + tilt * (py - ya) + wob * ((t * f1 + ph).sin() * 0.65 + (t * f2 + ph * 1.7).sin() * 0.35);
            let dd = (px - cxl).abs();
            // Smooth continuous value-noise depth modulation (no chunky dashed breaks).
            let u = py / seg_len;
            let s0 = u.floor() as i64;
            let frac = u - s0 as f32;
            let sf = frac * frac * (3.0 - 2.0 * frac);
            let g0 = unit_f32(hash2(sseed, s0, 0));
            let g1 = unit_f32(hash2(sseed, s0 + 1, 0));
            let gate = g0 + (g1 - g0) * sf;
            let d0 = unit_f32(hash2(sseed, s0, 1));
            let d1 = unit_f32(hash2(sseed, s0 + 1, 1));
            let depth = smoothstep(0.18, 0.45, gate) * (0.45 + 0.55 * (d0 + (d1 - d0) * sf));
            let fade = smoothstep(ya, ya + hh * 0.04, py) * (1.0 - smoothstep(yb - hh * 0.04, yb, py));
            line_cov(dd, hw) * op * depth * fade
        });
    };
    for _ in 0..scratches {
        let x = rs.f32() * w as f32;
        let ya = rs.f32() * 0.25 * h as f32;
        let yb = h as f32 * (0.72 + 0.28 * rs.f32());
        let tilt = (rs.f32() - 0.5) * 0.008;
        let hw = (size * (0.09 + 0.14 * rs.f32())).clamp(0.18, 1.2);
        let op = opacity * (0.38 + 0.52 * rs.f32());
        let (f1, f2, ph) = (rs.f32() * 2.5 + 0.8, rs.f32() * 6.0 + 3.0, rs.f32() * 6.3);
        let wob = (size * 0.35).min(1.5);
        let sseed = rs.next_u64();
        paint_scratch(&mut cov, x, ya, yb, tilt, hw, op, f1, f2, ph, wob, sseed);
        if rs.f32() < 0.45 {
            let offset = (if rs.f32() < 0.5 { -1.0 } else { 1.0 }) * (1.4 + 2.2 * rs.f32());
            paint_scratch(
                &mut cov,
                x + offset,
                ya + 0.05 * h as f32,
                yb - 0.05 * h as f32,
                tilt,
                hw * 0.65,
                op * 0.4,
                f1,
                f2,
                ph,
                wob,
                sseed ^ 0x9e37_79b9_7f4a_7c15,
            );
        }
    }
    let cprem = [color.r, color.g, color.b];
    let ca = color.a;
    let c = &cov.c;
    par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
            let y = y0 + dy;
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
