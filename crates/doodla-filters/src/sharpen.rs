//! Sharpening: unsharp mask, high pass, clarity (local contrast) and smart sharpen
//! (deconvolution).

use crate::sep;
use crate::simd;
use crate::smooth::guided1;
use crate::util::{LUMA, luma, smoothstep, unpremul};
use doodla_core::blur::Edge;
use doodla_core::color::{linear_to_srgb_fast as linear_to_srgb, srgb_to_linear_fast};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::{Layer, par};

/// Adds the sharpening ops.
pub fn register(reg: &mut Registry) {
    for op in [SHARPEN, HIGH_PASS, CLARITY, SMART_SHARPEN] {
        reg.add(op);
    }
}

const F: &str = "filters";
const CHUNK_PX: usize = 4096;

/// Straight encoded luma of every pixel.
fn luma_plane(l: &Layer) -> Vec<f32> {
    let n = l.width * l.height;
    let mut out = vec![0.0f32; n];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = simd::has_neon();
    par::chunks_mut(&mut out, CHUNK_PX, |ci, ch| {
        let base = ci * CHUNK_PX;
        let src = &l.data[base * 4..(base + ch.len()) * 4];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { avx2_sharpen::luma_plane_chunk(src, ch) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { neon_sharpen::luma_plane_chunk(src, ch) };
            return;
        }
        for (k, v) in ch.iter_mut().enumerate() {
            let (c, _) = unpremul(&src[k * 4..k * 4 + 4]);
            *v = luma(c);
        }
    });
    out
}

/// Gives every empty pixel of a per-pixel plane the value `f` takes on the color
/// spread smoothly into it from the visible pixels around, so blurs of the plane see
/// no dark rim around cutouts. Does nothing on a layer without empty pixels.
fn fill_empty_plane(plane: &mut [f32], l: &Layer, f: impl Fn([f32; 3]) -> f32 + Sync) {
    if !l.data.chunks_exact(4).any(|p| p[3] <= 0.0) {
        return;
    }
    let filled = crate::alpha::pull_push(&l.data, l.width, l.height);
    par::chunks_mut(plane, CHUNK_PX, |ci, ch| {
        let base = ci * CHUNK_PX;
        for (k, v) in ch.iter_mut().enumerate() {
            let i = (base + k) * 4;
            let fa = filled[i + 3];
            if l.data[i + 3] <= 0.0 && fa > 0.0 {
                *v = f([filled[i] / fa, filled[i + 1] / fa, filled[i + 2] / fa]);
            }
        }
    });
}

/// Straight encoded luma, with empty pixels filled from their neighbors.
fn luma_plane_filled(l: &Layer) -> Vec<f32> {
    let mut p = luma_plane(l);
    fill_empty_plane(&mut p, l, luma);
    p
}

/// Unsharp mask.
pub const SHARPEN: OpSpec = OpSpec {
    name: "sharpen",
    family: F,
    kind: OpKind::Filter,
    doc: "Unsharp mask: exaggerates the difference between the image and a blurred copy, crisping detail at the scale of the radius. threshold leaves low-contrast texture (skin, sky noise) alone.",
    params: &[
        ParamSpec::float("strength", 1.0)
            .varying()
            .range(0.0, 20.0)
            .sweep(0.0, 3.0)
            .doc("How much to boost detail; 1 doubles it. A Field sharpens some places more than others."),
        ParamSpec::length("radius", 1.0)
            .range(0.0, 1.0e4)
            .sweep(0.3, 6.0)
            .doc("Scale of the detail to sharpen, in document units."),
        ParamSpec::float("threshold", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 0.1)
            .doc("Differences smaller than this (0..1) are not sharpened."),
        ParamSpec::bool("luminance", true)
            .doc("Sharpen brightness only (no color fringes); False sharpens each channel."),
    ],
    run: sharpen,
};

fn sharpen(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let strength = p.scalar("strength");
    let r = p.len("radius") as f32;
    let t = p.f("threshold") as f32;
    let lum = p.b("luminance");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    // A Field of strengths: sharpen at full strength 1, then scale each pixel's change.
    let (s, field) = match strength.constant() {
        Some(v) => (v as f32, None),
        None => (1.0, Some(strength.on_grid_of(layer))),
    };
    if r <= 0.0 || s == 0.0 || w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let before = field.as_ref().map(|_| layer.data.clone());
    let gate = move |d: f32| if t > 0.0 { d * smoothstep(t * 0.5, t, d.abs()) } else { d };
    if lum {
        let l = luma_plane(layer);
        let mut b = vec![0.0f32; l.len()];
        let mut tmp = vec![0.0f32; l.len()];
        if layer.data.chunks_exact(4).any(|p| p[3] < 1.0) {
            // Coverage-weighted blur of the luma, so empty pixels around a cutout are
            // not read as black (and the result only depends on nearby pixels).
            let n = l.len();
            let mut wl = vec![0.0f32; n * 2];
            for i in 0..n {
                let a = layer.data[i * 4 + 3].clamp(0.0, 1.0);
                wl[i * 2] = l[i] * a;
                wl[i * 2 + 1] = a;
            }
            let mut bw = vec![0.0f32; n * 2];
            let mut tmp2 = vec![0.0f32; n * 2];
            sep::gauss_planes_into::<2>(&wl, &mut bw, &mut tmp2, w, h, r, Edge::Extend);
            for i in 0..n {
                b[i] = if bw[i * 2 + 1] > 1e-6 { bw[i * 2] / bw[i * 2 + 1] } else { l[i] };
            }
        } else {
            sep::gauss_planes_into::<1>(&l, &mut b, &mut tmp, w, h, r, Edge::Extend);
        }
        par::chunks_mut(&mut layer.data, CHUNK_PX * 4, |ci, ch| {
            let base = ci * CHUNK_PX;
            let cnt = ch.len() / 4;
            for k in 0..cnt {
                let d = s * gate(l[base + k] - b[base + k]);
                let px = &mut ch[k * 4..k * 4 + 4];
                let a = px[3];
                if a == 1.0 {
                    px[0] += d;
                    px[1] += d;
                    px[2] += d;
                } else if a > 0.0 {
                    px[0] += d * a;
                    px[1] += d * a;
                    px[2] += d * a;
                }
            }
        });
    } else {
        let mut b = vec![0.0f32; layer.data.len()];
        let mut tmp = vec![0.0f32; layer.data.len()];
        sep::gauss_planes_into::<4>(&layer.data, &mut b, &mut tmp, w, h, r, Edge::Extend);
        par::chunks_mut(&mut layer.data, CHUNK_PX * 4, |ci, ch| {
            let base = ci * CHUNK_PX * 4;
            for k in 0..ch.len() / 4 {
                let o = k * 4;
                let px = &mut ch[o..o + 4];
                let a = px[3];
                if a <= 0.0 {
                    continue;
                }
                let (bc, ba) = unpremul(&b[base + o..base + o + 4]);
                if ba <= 0.0 {
                    continue;
                }
                if a == 1.0 {
                    px[0] += s * gate(px[0] - bc[0]);
                    px[1] += s * gate(px[1] - bc[1]);
                    px[2] += s * gate(px[2] - bc[2]);
                } else {
                    let inv = 1.0 / a;
                    let c = [px[0] * inv, px[1] * inv, px[2] * inv];
                    px[0] = (c[0] + s * gate(c[0] - bc[0])) * a;
                    px[1] = (c[1] + s * gate(c[1] - bc[1])) * a;
                    px[2] = (c[2] + s * gate(c[2] - bc[2])) * a;
                }
            }
        });
    }
    if let (Some(f), Some(b)) = (field, before) {
        par::chunks_mut(&mut layer.data, CHUNK_PX * 4, |ci, ch| {
            let base = ci * CHUNK_PX;
            for (k, px) in ch.chunks_exact_mut(4).enumerate() {
                let k0 = f[base + k].max(0.0);
                let o = (base + k) * 4;
                for c in 0..3 {
                    px[c] = b[o + c] + (px[c] - b[o + c]) * k0;
                }
            }
        });
    }
    Ok(Value::None)
}

/// High pass.
pub const HIGH_PASS: OpSpec = OpSpec {
    name: "high_pass",
    family: F,
    kind: OpKind::Filter,
    doc: "Keeps only detail finer than the radius, on middle gray. Blend the result over the original with overlay or soft light to sharpen, or use it to find edges and texture.",
    params: &[ParamSpec::length("radius", 3.0)
        .range(0.0, 1.0e4)
        .sweep(0.5, 20.0)
        .doc("Detail coarser than this is removed, in document units.")],
    run: high_pass,
};

fn high_pass(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let mut b = vec![0.0f32; layer.data.len()];
    let mut tmp = vec![0.0f32; layer.data.len()];
    sep::gauss_planes_into::<4>(&layer.data, &mut b, &mut tmp, w, h, r, Edge::Extend);
    par::chunks_mut(&mut layer.data, CHUNK_PX * 4, |ci, ch| {
        let base = ci * CHUNK_PX * 4;
        for k in 0..ch.len() / 4 {
            let o = k * 4;
            let px = &mut ch[o..o + 4];
            let a = px[3];
            if a <= 0.0 {
                continue;
            }
            let (bc, ba) = unpremul(&b[base + o..base + o + 4]);
            if ba <= 0.0 {
                px[0] = 0.5 * a;
                px[1] = 0.5 * a;
                px[2] = 0.5 * a;
            } else if a == 1.0 {
                px[0] = 0.5 + px[0] - bc[0];
                px[1] = 0.5 + px[1] - bc[1];
                px[2] = 0.5 + px[2] - bc[2];
            } else {
                let inv = 1.0 / a;
                px[0] = (0.5 + px[0] * inv - bc[0]) * a;
                px[1] = (0.5 + px[1] * inv - bc[1]) * a;
                px[2] = (0.5 + px[2] * inv - bc[2]) * a;
            }
        }
    });
    Ok(Value::None)
}

/// Clarity.
pub const CLARITY: OpSpec = OpSpec {
    name: "clarity",
    family: F,
    kind: OpKind::Filter,
    doc: "Local contrast: deepens the midtone contrast of mid-sized detail (texture, clouds, faces) without halos at strong edges. Negative values soften for a dreamy glow.",
    params: &[
        ParamSpec::float("strength", 0.5)
            .range(-1.0, 3.0)
            .sweep(-1.0, 1.5)
            .doc("-1 softens, 0 does nothing, 1 is strong."),
        ParamSpec::length("radius", 25.0)
            .range(0.0, 1.0e4)
            .sweep(5.0, 60.0)
            .doc("Size of the detail to bring out, in document units."),
    ],
    run: clarity,
};

fn clarity(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let s = p.f("strength") as f32;
    let r = p.len("radius").round().max(1.0) as usize;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 || s == 0.0 {
        return Ok(Value::None);
    }
    let l = luma_plane_filled(layer);
    // Edge-aware base: strong edges belong to the base, so the detail layer (and the
    // boost) carries no halo around them.
    let base = guided1(&l, w, h, r, 0.012);
    par::chunks_mut(&mut layer.data, CHUNK_PX * 4, |ci, ch| {
        let off = ci * CHUNK_PX;
        for k in 0..ch.len() / 4 {
            let v = l[off + k];
            let m = 1.0 - (2.0 * v.clamp(0.0, 1.0) - 1.0).powi(2);
            let d = s * 1.5 * (v - base[off + k]) * (0.25 + 0.75 * m);
            let px = &mut ch[k * 4..k * 4 + 4];
            let a = px[3];
            if a == 1.0 {
                px[0] += d;
                px[1] += d;
                px[2] += d;
            } else if a > 0.0 {
                px[0] += d * a;
                px[1] += d * a;
                px[2] += d * a;
            }
        }
    });
    Ok(Value::None)
}

/// Smart sharpen.
pub const SMART_SHARPEN: OpSpec = OpSpec {
    name: "smart_sharpen",
    family: F,
    kind: OpKind::Filter,
    doc: "Deconvolution sharpening: estimates the image before a Gaussian blur of the given radius and restores it, recovering soft focus and blurred type with fewer halos than sharpen.",
    params: &[
        ParamSpec::length("radius", 1.5)
            .range(0.0, 50.0)
            .sweep(0.5, 4.0)
            .doc("Radius of the blur to undo, in document units."),
        ParamSpec::float("strength", 1.0)
            .range(0.0, 3.0)
            .sweep(0.0, 2.0)
            .doc("How much of the restored detail to apply."),
        ParamSpec::int("iterations", 10)
            .range(1.0, 100.0)
            .sweep(2.0, 30.0)
            .doc("More iterations restore more detail (and more noise)."),
    ],
    run: smart_sharpen,
};

fn smart_sharpen(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let s = p.f("strength") as f32;
    let n = p.i("iterations") as usize;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if r <= 0.0 || s == 0.0 || w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let npix = w * h;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = simd::has_neon();

    // Richardson-Lucy on linear luminance.
    let mut y = vec![0.0f32; npix];
    par::chunks_mut(&mut y, CHUNK_PX, |ci, ch| {
        let base = ci * CHUNK_PX;
        let src = &layer.data[base * 4..(base + ch.len()) * 4];
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { avx2_sharpen::linear_luma_chunk(src, ch) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { neon_sharpen::linear_luma_chunk(src, ch) };
            return;
        }
        for (k, v) in ch.iter_mut().enumerate() {
            let (c, _) = unpremul(&src[k * 4..k * 4 + 4]);
            *v = (LUMA[0] * srgb_to_linear_fast(c[0])
                + LUMA[1] * srgb_to_linear_fast(c[1])
                + LUMA[2] * srgb_to_linear_fast(c[2]))
            .max(0.0)
                + 1e-4;
        }
    });

    fill_empty_plane(&mut y, layer, |c| {
        (LUMA[0] * srgb_to_linear_fast(c[0])
            + LUMA[1] * srgb_to_linear_fast(c[1])
            + LUMA[2] * srgb_to_linear_fast(c[2]))
        .max(0.0)
            + 1e-4
    });
    let mut u = y.clone();
    let mut est = vec![0.0f32; npix];
    let mut corr = vec![0.0f32; npix];
    let mut tmp = vec![0.0f32; npix];

    // Precompute half-kernel once when r < 8 (the common case).
    let direct_hk = if r < 8.0 { Some(sep::gauss_half_kernel(r as f64)) } else { None };
    for _ in 0..n {
        if let Some(ref hk) = direct_hk {
            sep::gauss_direct_into::<1>(&u, &mut est, &mut tmp, w, h, hk, Edge::Extend);
        } else {
            sep::gauss_planes_into::<1>(&u, &mut est, &mut tmp, w, h, r, Edge::Extend);
        }
        // Compute ratio in-place inside `est`.
        par::chunks_mut(&mut est, CHUNK_PX, |ci, ch| {
            let base = ci * CHUNK_PX;
            let ys = &y[base..base + ch.len()];
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { avx2_sharpen::rl_ratio_chunk(ys, ch) };
                return;
            }
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe { neon_sharpen::rl_ratio_chunk(ys, ch) };
                return;
            }
            for k in 0..ch.len() {
                ch[k] = (ys[k] / ch[k].max(1e-5)).clamp(0.2, 5.0);
            }
        });
        if let Some(ref hk) = direct_hk {
            sep::gauss_direct_into::<1>(&est, &mut corr, &mut tmp, w, h, hk, Edge::Extend);
        } else {
            sep::gauss_planes_into::<1>(&est, &mut corr, &mut tmp, w, h, r, Edge::Extend);
        }
        par::chunks_mut(&mut u, CHUNK_PX, |ci, ch| {
            let base = ci * CHUNK_PX;
            let cs = &corr[base..base + ch.len()];
            for k in 0..ch.len() {
                ch[k] *= cs[k];
            }
        });
    }

    par::chunks_mut(&mut layer.data, CHUNK_PX * 4, |ci, ch| {
        let base = ci * CHUNK_PX;
        let cnt = ch.len() / 4;
        #[cfg(target_arch = "x86_64")]
        if use_avx2 {
            unsafe { avx2_sharpen::apply_linear_delta_chunk(ch, &u[base..base + cnt], &y[base..base + cnt], s) };
            return;
        }
        #[cfg(target_arch = "aarch64")]
        if use_neon {
            unsafe { neon_sharpen::apply_linear_delta_chunk(ch, &u[base..base + cnt], &y[base..base + cnt], s) };
            return;
        }
        for k in 0..cnt {
            let d = s * (u[base + k] - y[base + k]);
            let px = &mut ch[k * 4..k * 4 + 4];
            let (c, a) = unpremul(px);
            if a > 0.0 {
                let lin = c.map(|v| srgb_to_linear_fast(v) + d);
                let out = lin.map(linear_to_srgb);
                px[0] = out[0] * a;
                px[1] = out[1] * a;
                px[2] = out[2] * a;
            }
        }
    });
    Ok(Value::None)
}

#[cfg(target_arch = "x86_64")]
mod avx2_sharpen {
    use crate::simd::avx2::{linear_to_srgb8, load_rgba8, srgb_to_linear8, store_rgba8};
    use crate::util::{LUMA, luma, unpremul};
    use doodla_core::color::{linear_to_srgb_fast as linear_to_srgb, srgb_to_linear_fast};
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn luma_plane_chunk(src: &[f32], dst: &mut [f32]) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let lr = _mm256_set1_ps(LUMA[0]);
            let lg = _mm256_set1_ps(LUMA[1]);
            let lb = _mm256_set1_ps(LUMA[2]);
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let n = dst.len();
            let mut i = 0usize;
            while i + 8 <= n {
                let (pr, pg, pb, a) = load_rgba8(sp.add(i * 4));
                let unpre = _mm256_and_ps(_mm256_cmp_ps(a, zero, _CMP_GT_OQ), _mm256_cmp_ps(a, one, _CMP_NEQ_OQ));
                let (r, g, b) = if _mm256_movemask_ps(unpre) == 0 {
                    (pr, pg, pb)
                } else {
                    let scale = _mm256_blendv_ps(one, _mm256_div_ps(one, _mm256_blendv_ps(one, a, unpre)), unpre);
                    (_mm256_mul_ps(pr, scale), _mm256_mul_ps(pg, scale), _mm256_mul_ps(pb, scale))
                };
                let l = _mm256_fmadd_ps(lr, r, _mm256_fmadd_ps(lg, g, _mm256_mul_ps(lb, b)));
                _mm256_storeu_ps(dp.add(i), l);
                i += 8;
            }
            while i < n {
                let (c, _) = unpremul(&src[i * 4..i * 4 + 4]);
                dst[i] = luma(c);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn linear_luma_chunk(src: &[f32], dst: &mut [f32]) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let eps = _mm256_set1_ps(1e-4);
            let lr = _mm256_set1_ps(LUMA[0]);
            let lg = _mm256_set1_ps(LUMA[1]);
            let lb = _mm256_set1_ps(LUMA[2]);
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let n = dst.len();
            let mut i = 0usize;
            while i + 8 <= n {
                let (pr, pg, pb, a) = load_rgba8(sp.add(i * 4));
                let unpre = _mm256_and_ps(_mm256_cmp_ps(a, zero, _CMP_GT_OQ), _mm256_cmp_ps(a, one, _CMP_NEQ_OQ));
                let (r, g, b) = if _mm256_movemask_ps(unpre) == 0 {
                    (pr, pg, pb)
                } else {
                    let scale = _mm256_blendv_ps(one, _mm256_div_ps(one, _mm256_blendv_ps(one, a, unpre)), unpre);
                    (_mm256_mul_ps(pr, scale), _mm256_mul_ps(pg, scale), _mm256_mul_ps(pb, scale))
                };
                let rl = srgb_to_linear8(r);
                let gl = srgb_to_linear8(g);
                let bl = srgb_to_linear8(b);
                let l = _mm256_fmadd_ps(lr, rl, _mm256_fmadd_ps(lg, gl, _mm256_mul_ps(lb, bl)));
                _mm256_storeu_ps(dp.add(i), _mm256_add_ps(_mm256_max_ps(zero, l), eps));
                i += 8;
            }
            while i < n {
                let (c, _) = unpremul(&src[i * 4..i * 4 + 4]);
                dst[i] = (LUMA[0] * srgb_to_linear_fast(c[0])
                    + LUMA[1] * srgb_to_linear_fast(c[1])
                    + LUMA[2] * srgb_to_linear_fast(c[2]))
                .max(0.0)
                    + 1e-4;
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn rl_ratio_chunk(y: &[f32], est: &mut [f32]) {
        unsafe {
            let eps = _mm256_set1_ps(1e-5);
            let lo = _mm256_set1_ps(0.2);
            let hi = _mm256_set1_ps(5.0);
            let yp = y.as_ptr();
            let ep = est.as_mut_ptr();
            let n = est.len();
            let mut i = 0usize;
            while i + 8 <= n {
                let yv = _mm256_loadu_ps(yp.add(i));
                let ev = _mm256_max_ps(eps, _mm256_loadu_ps(ep.add(i)));
                let r = _mm256_min_ps(hi, _mm256_max_ps(lo, _mm256_div_ps(yv, ev)));
                _mm256_storeu_ps(ep.add(i), r);
                i += 8;
            }
            while i < n {
                est[i] = (y[i] / est[i].max(1e-5)).clamp(0.2, 5.0);
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn apply_linear_delta_chunk(data: &mut [f32], u: &[f32], y: &[f32], s: f32) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let vs = _mm256_set1_ps(s);
            let dp = data.as_mut_ptr();
            let up = u.as_ptr();
            let yp = y.as_ptr();
            let n = u.len();
            let mut i = 0usize;
            while i + 8 <= n {
                let p = dp.add(i * 4);
                let (pr, pg, pb, a) = load_rgba8(p);
                let d = _mm256_mul_ps(vs, _mm256_sub_ps(_mm256_loadu_ps(up.add(i)), _mm256_loadu_ps(yp.add(i))));
                let opaque = _mm256_movemask_ps(_mm256_cmp_ps(a, one, _CMP_EQ_OQ)) == 0xff;
                if opaque {
                    let or = linear_to_srgb8(_mm256_add_ps(srgb_to_linear8(pr), d));
                    let og = linear_to_srgb8(_mm256_add_ps(srgb_to_linear8(pg), d));
                    let ob = linear_to_srgb8(_mm256_add_ps(srgb_to_linear8(pb), d));
                    store_rgba8(p, or, og, ob, a);
                } else {
                    let pos = _mm256_cmp_ps(a, zero, _CMP_GT_OQ);
                    let inv_a = _mm256_and_ps(pos, _mm256_div_ps(one, _mm256_blendv_ps(one, a, pos)));
                    let r = _mm256_mul_ps(pr, inv_a);
                    let g = _mm256_mul_ps(pg, inv_a);
                    let b = _mm256_mul_ps(pb, inv_a);
                    let or = _mm256_blendv_ps(
                        pr,
                        _mm256_mul_ps(linear_to_srgb8(_mm256_add_ps(srgb_to_linear8(r), d)), a),
                        pos,
                    );
                    let og = _mm256_blendv_ps(
                        pg,
                        _mm256_mul_ps(linear_to_srgb8(_mm256_add_ps(srgb_to_linear8(g), d)), a),
                        pos,
                    );
                    let ob = _mm256_blendv_ps(
                        pb,
                        _mm256_mul_ps(linear_to_srgb8(_mm256_add_ps(srgb_to_linear8(b), d)), a),
                        pos,
                    );
                    store_rgba8(p, or, og, ob, a);
                }
                i += 8;
            }
            while i < n {
                let d = s * (u[i] - y[i]);
                let px = &mut data[i * 4..i * 4 + 4];
                let (c, a) = unpremul(px);
                if a > 0.0 {
                    let lin = c.map(|v| srgb_to_linear_fast(v) + d);
                    let out = lin.map(linear_to_srgb);
                    px[0] = out[0] * a;
                    px[1] = out[1] * a;
                    px[2] = out[2] * a;
                }
                i += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_sharpen {
    use crate::simd::neon::{linear_to_srgb4, load_rgba4, srgb_to_linear4, store_rgba4};
    use crate::util::{LUMA, luma, unpremul};
    use doodla_core::color::{linear_to_srgb_fast as linear_to_srgb, srgb_to_linear_fast};
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn luma_plane_chunk(src: &[f32], dst: &mut [f32]) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let lr = vdupq_n_f32(LUMA[0]);
        let lg = vdupq_n_f32(LUMA[1]);
        let lb = vdupq_n_f32(LUMA[2]);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let n = dst.len();
        let mut i = 0usize;
        while i + 4 <= n {
            let (pr, pg, pb, a) = unsafe { load_rgba4(sp.add(i * 4)) };
            let unpre = vandq_u32(vcgtq_f32(a, zero), vmvnq_u32(vceqq_f32(a, one)));
            let (r, g, b) = if vmaxvq_u32(unpre) == 0 {
                (pr, pg, pb)
            } else {
                let safe_a = vbslq_f32(unpre, a, one);
                let scale = vbslq_f32(unpre, vdivq_f32(one, safe_a), one);
                (vmulq_f32(pr, scale), vmulq_f32(pg, scale), vmulq_f32(pb, scale))
            };
            let l = vfmaq_f32(vfmaq_f32(vmulq_f32(lb, b), lg, g), lr, r);
            unsafe { vst1q_f32(dp.add(i), l) };
            i += 4;
        }
        while i < n {
            let (c, _) = unpremul(&src[i * 4..i * 4 + 4]);
            dst[i] = luma(c);
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn linear_luma_chunk(src: &[f32], dst: &mut [f32]) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let eps = vdupq_n_f32(1e-4);
        let lr = vdupq_n_f32(LUMA[0]);
        let lg = vdupq_n_f32(LUMA[1]);
        let lb = vdupq_n_f32(LUMA[2]);
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let n = dst.len();
        let mut i = 0usize;
        while i + 4 <= n {
            let (pr, pg, pb, a) = unsafe { load_rgba4(sp.add(i * 4)) };
            let unpre = vandq_u32(vcgtq_f32(a, zero), vmvnq_u32(vceqq_f32(a, one)));
            let (r, g, b) = if vmaxvq_u32(unpre) == 0 {
                (pr, pg, pb)
            } else {
                let safe_a = vbslq_f32(unpre, a, one);
                let scale = vbslq_f32(unpre, vdivq_f32(one, safe_a), one);
                (vmulq_f32(pr, scale), vmulq_f32(pg, scale), vmulq_f32(pb, scale))
            };
            let (rl, gl, bl) = unsafe { (srgb_to_linear4(r), srgb_to_linear4(g), srgb_to_linear4(b)) };
            let l = vfmaq_f32(vfmaq_f32(vmulq_f32(lb, bl), lg, gl), lr, rl);
            unsafe { vst1q_f32(dp.add(i), vaddq_f32(vmaxnmq_f32(zero, l), eps)) };
            i += 4;
        }
        while i < n {
            let (c, _) = unpremul(&src[i * 4..i * 4 + 4]);
            dst[i] = (LUMA[0] * srgb_to_linear_fast(c[0])
                + LUMA[1] * srgb_to_linear_fast(c[1])
                + LUMA[2] * srgb_to_linear_fast(c[2]))
            .max(0.0)
                + 1e-4;
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn rl_ratio_chunk(y: &[f32], est: &mut [f32]) {
        let eps = vdupq_n_f32(1e-5);
        let lo = vdupq_n_f32(0.2);
        let hi = vdupq_n_f32(5.0);
        let yp = y.as_ptr();
        let ep = est.as_mut_ptr();
        let n = est.len();
        let mut i = 0usize;
        while i + 4 <= n {
            let (yv, ev_raw) = unsafe { (vld1q_f32(yp.add(i)), vld1q_f32(ep.add(i))) };
            let ev = vmaxnmq_f32(eps, ev_raw);
            let r = vminnmq_f32(hi, vmaxnmq_f32(lo, vdivq_f32(yv, ev)));
            unsafe { vst1q_f32(ep.add(i), r) };
            i += 4;
        }
        while i < n {
            est[i] = (y[i] / est[i].max(1e-5)).clamp(0.2, 5.0);
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn apply_linear_delta_chunk(data: &mut [f32], u: &[f32], y: &[f32], s: f32) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let vs = vdupq_n_f32(s);
        let dp = data.as_mut_ptr();
        let up = u.as_ptr();
        let yp = y.as_ptr();
        let n = u.len();
        let mut i = 0usize;
        while i + 4 <= n {
            let p = unsafe { dp.add(i * 4) };
            let (pr, pg, pb, a) = unsafe { load_rgba4(p) };
            let (uv, yv) = unsafe { (vld1q_f32(up.add(i)), vld1q_f32(yp.add(i))) };
            let d = vmulq_f32(vs, vsubq_f32(uv, yv));
            let opaque = vminvq_u32(vceqq_f32(a, one)) != 0;
            if opaque {
                let (or, og, ob) = unsafe {
                    (
                        linear_to_srgb4(vaddq_f32(srgb_to_linear4(pr), d)),
                        linear_to_srgb4(vaddq_f32(srgb_to_linear4(pg), d)),
                        linear_to_srgb4(vaddq_f32(srgb_to_linear4(pb), d)),
                    )
                };
                unsafe { store_rgba4(p, or, og, ob, a) };
            } else {
                let pos = vcgtq_f32(a, zero);
                let safe_a = vbslq_f32(pos, a, one);
                let inv_a = vbslq_f32(pos, vdivq_f32(one, safe_a), zero);
                let r = vmulq_f32(pr, inv_a);
                let g = vmulq_f32(pg, inv_a);
                let b = vmulq_f32(pb, inv_a);
                let (sr, sg, sb) = unsafe {
                    (
                        linear_to_srgb4(vaddq_f32(srgb_to_linear4(r), d)),
                        linear_to_srgb4(vaddq_f32(srgb_to_linear4(g), d)),
                        linear_to_srgb4(vaddq_f32(srgb_to_linear4(b), d)),
                    )
                };
                let or = vbslq_f32(pos, vmulq_f32(sr, a), pr);
                let og = vbslq_f32(pos, vmulq_f32(sg, a), pg);
                let ob = vbslq_f32(pos, vmulq_f32(sb, a), pb);
                unsafe { store_rgba4(p, or, og, ob, a) };
            }
            i += 4;
        }
        while i < n {
            let d = s * (u[i] - y[i]);
            let px = &mut data[i * 4..i * 4 + 4];
            let (c, a) = unpremul(px);
            if a > 0.0 {
                let lin = c.map(|v| srgb_to_linear_fast(v) + d);
                let out = lin.map(linear_to_srgb);
                px[0] = out[0] * a;
                px[1] = out[1] * a;
                px[2] = out[2] * a;
            }
            i += 1;
        }
    }
}
