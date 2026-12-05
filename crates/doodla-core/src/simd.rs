//! Portable runtime-dispatched SIMD helpers for core kernels.
//!
//! Uses runtime `avx2` + `fma` detection on `x86_64` and clean auto-vectorizable
//! fallbacks on other targets (including `aarch64` NEON and `wasm32`).

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Returns true when the current CPU supports AVX2 and FMA and the vector paths are
/// enabled. Setting the environment variable `DOODLA_SIMD=0` before the first call
/// forces the portable scalar fallback everywhere (used to test it on machines that
/// have AVX2).
#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *ENABLED.get_or_init(|| {
            std::env::var("DOODLA_SIMD").map_or(true, |v| v != "0")
                && std::arch::is_x86_feature_detected!("avx2")
                && std::arch::is_x86_feature_detected!("fma")
        })
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// Multiply-add as a plain multiply and add. `f32::mul_add` always fuses, which on a
/// CPU without FMA (the portable x86-64 baseline this crate builds for) is a libm call
/// per element; scalar code uses this instead and keeps fused operations inside the
/// runtime-detected AVX2 + FMA paths.
pub(crate) trait MulAdd {
    /// `self * a + b`.
    fn madd(self, a: Self, b: Self) -> Self;
}

impl MulAdd for f32 {
    #[inline(always)]
    fn madd(self, a: f32, b: f32) -> f32 {
        self * a + b
    }
}

impl MulAdd for f64 {
    #[inline(always)]
    fn madd(self, a: f64, b: f64) -> f64 {
        self * a + b
    }
}

/// `x.floor()` without a libm call on the SSE2 baseline (which has no floor
/// instruction). Exact for every input, including huge values and NaN.
#[inline(always)]
pub(crate) fn fast_floor(x: f64) -> f64 {
    if x.abs() < 4.5e15 {
        let t = x as i64 as f64;
        if t > x { t - 1.0 } else { t }
    } else {
        x // already a whole number (or NaN / infinite)
    }
}

// ---------------------------------------------------------------------------
// sRGB <-> linear polynomial coefficients (Chebyshev minimax, max f32 err < 5e-7)

// sRGB -> linear on [0.04045, 1.0] in s = sqrt(x + 0.055):
pub(crate) const S2L_C6: f32 = -0.029_887_954;
pub(crate) const S2L_C5: f32 = 0.705_798_57;
pub(crate) const S2L_C4: f32 = 0.281_998_75;
pub(crate) const S2L_C3: f32 = -0.103_922_15;
pub(crate) const S2L_C2: f32 = 0.030_261_85;
pub(crate) const S2L_C1: f32 = -0.005_224_936_6;
pub(crate) const S2L_C0: f32 = 0.000_391_395_3;

// linear -> sRGB on [0.0031308, 1.0] in q = sqrt(sqrt(x)):
pub(crate) const L2S_C7: f32 = -0.067_992_26;
pub(crate) const L2S_C6: f32 = 0.358_946_38;
pub(crate) const L2S_C5: f32 = -0.833_786_55;
pub(crate) const L2S_C4: f32 = 1.146_515;
pub(crate) const L2S_C3: f32 = -1.120_849_3;
pub(crate) const L2S_C2: f32 = 1.450_242;
pub(crate) const L2S_C1: f32 = 0.125_506_09;
pub(crate) const L2S_C0: f32 = -0.058_581_68;

/// Fast scalar sRGB decode on `[0, 1]` (max error < 5e-7).
#[inline(always)]
pub(crate) fn srgb_to_linear_unit(x: f32) -> f32 {
    if x <= 0.04045 {
        x * (1.0 / 12.92)
    } else {
        let s = (x + 0.055).sqrt();
        let p = S2L_C6.madd(s, S2L_C5);
        let p = p.madd(s, S2L_C4);
        let p = p.madd(s, S2L_C3);
        let p = p.madd(s, S2L_C2);
        let p = p.madd(s, S2L_C1);
        p.madd(s, S2L_C0)
    }
}

/// Fast scalar sRGB encode on `[0, 1]` (max error < 5e-7).
#[inline(always)]
pub(crate) fn linear_to_srgb_unit(x: f32) -> f32 {
    if x <= 0.003_130_8 {
        x * 12.92
    } else {
        let q = x.sqrt().sqrt();
        let p = L2S_C7.madd(q, L2S_C6);
        let p = p.madd(q, L2S_C5);
        let p = p.madd(q, L2S_C4);
        let p = p.madd(q, L2S_C3);
        let p = p.madd(q, L2S_C2);
        let p = p.madd(q, L2S_C1);
        p.madd(q, L2S_C0)
    }
}

/// Converts premultiplied sRGB RGBA slice in place to premultiplied linear light.
pub(crate) fn to_linear_premul_slice(data: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            to_linear_premul_avx2(data);
        }
        return;
    }
    to_linear_premul_scalar(data);
}

/// Converts premultiplied linear RGBA slice in place to premultiplied sRGB.
pub(crate) fn to_srgb_premul_slice(data: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            to_srgb_premul_avx2(data);
        }
        return;
    }
    to_srgb_premul_scalar(data);
}

/// Copies `src` into `dst` and converts premultiplied sRGB RGBA to linear light in one pass.
pub(crate) fn copy_to_linear_premul_slice(src: &[f32], dst: &mut [f32]) {
    dst.copy_from_slice(src);
    to_linear_premul_slice(dst);
}

#[inline]
fn to_linear_premul_scalar(data: &mut [f32]) {
    for p in data.chunks_exact_mut(4) {
        let a = p[3];
        if a > 0.0 && a != 1.0 {
            for c in &mut p[..3] {
                let v = *c / a;
                *c =
                    if (0.0..=1.0).contains(&v) { srgb_to_linear_unit(v) } else { crate::color::srgb_to_linear(v) } * a;
            }
        } else {
            for c in &mut p[..3] {
                let v = *c;
                *c = if (0.0..=1.0).contains(&v) { srgb_to_linear_unit(v) } else { crate::color::srgb_to_linear(v) };
            }
        }
    }
}

#[inline]
fn to_srgb_premul_scalar(data: &mut [f32]) {
    for p in data.chunks_exact_mut(4) {
        let a = p[3];
        if a > 0.0 && a != 1.0 {
            for c in &mut p[..3] {
                let v = *c / a;
                *c =
                    if (0.0..=1.0).contains(&v) { linear_to_srgb_unit(v) } else { crate::color::linear_to_srgb(v) } * a;
            }
        } else {
            for c in &mut p[..3] {
                let v = *c;
                *c = if (0.0..=1.0).contains(&v) { linear_to_srgb_unit(v) } else { crate::color::linear_to_srgb(v) };
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn to_linear_premul_avx2(data: &mut [f32]) {
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let thresh = _mm256_set1_ps(0.04045);
    let inv1292 = _mm256_set1_ps(1.0 / 12.92);
    let c055 = _mm256_set1_ps(0.055);
    let c6 = _mm256_set1_ps(S2L_C6);
    let c5 = _mm256_set1_ps(S2L_C5);
    let c4 = _mm256_set1_ps(S2L_C4);
    let c3 = _mm256_set1_ps(S2L_C3);
    let c2 = _mm256_set1_ps(S2L_C2);
    let c1 = _mm256_set1_ps(S2L_C1);
    let c0 = _mm256_set1_ps(S2L_C0);

    let n = data.len() & !7;
    let mut i = 0;
    while i < n {
        // SAFETY: `i + 8 <= data.len()`.
        let (ptr, v) = unsafe {
            let ptr = data.as_mut_ptr().add(i);
            (ptr, _mm256_loadu_ps(ptr))
        };
        let a = _mm256_permute_ps(v, 0xFF);
        let need_unpremul = _mm256_and_ps(_mm256_cmp_ps(a, zero, _CMP_GT_OQ), _mm256_cmp_ps(a, one, _CMP_NEQ_OQ));
        let (x, mul_a) = if _mm256_movemask_ps(need_unpremul) == 0 {
            (v, one)
        } else {
            let safe_a = _mm256_blendv_ps(one, a, need_unpremul);
            (_mm256_div_ps(v, safe_a), safe_a)
        };
        let out_lo = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
        let out_hi = _mm256_cmp_ps(x, one, _CMP_GT_OQ);
        let out_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
        let bad = _mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(out_lo, out_hi), out_nan)) & 0b0111_0111;
        if bad != 0 {
            to_linear_premul_scalar(&mut data[i..i + 8]);
            i += 8;
            continue;
        }
        let lin_lo = _mm256_mul_ps(x, inv1292);
        let s = _mm256_sqrt_ps(_mm256_add_ps(x, c055));
        let mut p = _mm256_fmadd_ps(c6, s, c5);
        p = _mm256_fmadd_ps(p, s, c4);
        p = _mm256_fmadd_ps(p, s, c3);
        p = _mm256_fmadd_ps(p, s, c2);
        p = _mm256_fmadd_ps(p, s, c1);
        p = _mm256_fmadd_ps(p, s, c0);
        let hi_mask = _mm256_cmp_ps(x, thresh, _CMP_GT_OQ);
        let res = _mm256_mul_ps(_mm256_blendv_ps(lin_lo, p, hi_mask), mul_a);
        let out = _mm256_blend_ps(res, v, 0b1000_1000);
        // SAFETY: `ptr` points to 8 valid f32 elements in `data`.
        unsafe { _mm256_storeu_ps(ptr, out) };
        i += 8;
    }
    if i < data.len() {
        to_linear_premul_scalar(&mut data[i..]);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn to_srgb_premul_avx2(data: &mut [f32]) {
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let thresh = _mm256_set1_ps(0.003_130_8);
    let k1292 = _mm256_set1_ps(12.92);
    let c7 = _mm256_set1_ps(L2S_C7);
    let c6 = _mm256_set1_ps(L2S_C6);
    let c5 = _mm256_set1_ps(L2S_C5);
    let c4 = _mm256_set1_ps(L2S_C4);
    let c3 = _mm256_set1_ps(L2S_C3);
    let c2 = _mm256_set1_ps(L2S_C2);
    let c1 = _mm256_set1_ps(L2S_C1);
    let c0 = _mm256_set1_ps(L2S_C0);

    let n = data.len() & !7;
    let mut i = 0;
    while i < n {
        // SAFETY: `i + 8 <= data.len()`.
        let (ptr, v) = unsafe {
            let ptr = data.as_mut_ptr().add(i);
            (ptr, _mm256_loadu_ps(ptr))
        };
        let a = _mm256_permute_ps(v, 0xFF);
        let need_unpremul = _mm256_and_ps(_mm256_cmp_ps(a, zero, _CMP_GT_OQ), _mm256_cmp_ps(a, one, _CMP_NEQ_OQ));
        let (x, mul_a) = if _mm256_movemask_ps(need_unpremul) == 0 {
            (v, one)
        } else {
            let safe_a = _mm256_blendv_ps(one, a, need_unpremul);
            (_mm256_div_ps(v, safe_a), safe_a)
        };
        let out_lo = _mm256_cmp_ps(x, zero, _CMP_LT_OQ);
        let out_hi = _mm256_cmp_ps(x, one, _CMP_GT_OQ);
        let out_nan = _mm256_cmp_ps(x, x, _CMP_UNORD_Q);
        let bad = _mm256_movemask_ps(_mm256_or_ps(_mm256_or_ps(out_lo, out_hi), out_nan)) & 0b0111_0111;
        if bad != 0 {
            to_srgb_premul_scalar(&mut data[i..i + 8]);
            i += 8;
            continue;
        }
        let lin_lo = _mm256_mul_ps(x, k1292);
        let q = _mm256_sqrt_ps(_mm256_sqrt_ps(_mm256_max_ps(x, zero)));
        let mut p = _mm256_fmadd_ps(c7, q, c6);
        p = _mm256_fmadd_ps(p, q, c5);
        p = _mm256_fmadd_ps(p, q, c4);
        p = _mm256_fmadd_ps(p, q, c3);
        p = _mm256_fmadd_ps(p, q, c2);
        p = _mm256_fmadd_ps(p, q, c1);
        p = _mm256_fmadd_ps(p, q, c0);
        let hi_mask = _mm256_cmp_ps(x, thresh, _CMP_GT_OQ);
        let res = _mm256_mul_ps(_mm256_blendv_ps(lin_lo, p, hi_mask), mul_a);
        let out = _mm256_blend_ps(res, v, 0b1000_1000);
        // SAFETY: `ptr` points to 8 valid f32 elements in `data`.
        unsafe { _mm256_storeu_ps(ptr, out) };
        i += 8;
    }
    if i < data.len() {
        to_srgb_premul_scalar(&mut data[i..]);
    }
}

// ---------------------------------------------------------------------------
// Symmetric separable convolution (Gaussian blur horizontal & vertical)

/// Horizontal symmetric convolution on a padded row of `C`-channel pixels.
/// `padded` has length `(n + 2 * rad) * C`; `half` has length `rad + 1` where
/// `half[0]` is the center weight and `half[d]` is the weight at `±d`.
pub(crate) fn convolve_sym_h<const C: usize>(padded: &[f32], out: &mut [f32], n: usize, half: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            if C == 4 {
                convolve_sym_h4_avx2(padded, out, n, half);
                return;
            } else if C == 1 {
                convolve_sym_h1_avx2(padded, out, n, half);
                return;
            }
        }
    }
    convolve_sym_h_scalar::<C>(padded, out, n, half);
}

#[inline]
fn convolve_sym_h_scalar<const C: usize>(padded: &[f32], out: &mut [f32], n: usize, half: &[f32]) {
    let rad = half.len() - 1;
    let w0 = half[0];
    for i in 0..n {
        let c0 = (i + rad) * C;
        let mut acc = [0.0f32; C];
        for c in 0..C {
            acc[c] = padded[c0 + c] * w0;
        }
        for d in 1..=rad {
            let w = half[d];
            let l = (i + rad - d) * C;
            let r = (i + rad + d) * C;
            for c in 0..C {
                acc[c] = (padded[l + c] + padded[r + c]).madd(w, acc[c]);
            }
        }
        out[i * C..i * C + C].copy_from_slice(&acc);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_sym_h4_avx2(padded: &[f32], out: &mut [f32], n: usize, half: &[f32]) {
    let rad = half.len() - 1;
    let w0 = _mm256_set1_ps(half[0]);
    let mut i = 0usize;
    let p_base = padded.as_ptr();
    let o_base = out.as_mut_ptr();
    // 4 RGBA pixels (16 floats) per iteration.
    while i + 4 <= n {
        let c0 = (i + rad) * 4;
        // SAFETY: `c0 + rad * 4 + 16 <= padded.len()` and `(i + 4) * 4 <= out.len()`.
        unsafe {
            let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(p_base.add(c0)), w0);
            let mut acc1 = _mm256_mul_ps(_mm256_loadu_ps(p_base.add(c0 + 8)), w0);
            for d in 1..=rad {
                let w = _mm256_set1_ps(*half.get_unchecked(d));
                let off = d * 4;
                let s0 = _mm256_add_ps(_mm256_loadu_ps(p_base.add(c0 - off)), _mm256_loadu_ps(p_base.add(c0 + off)));
                let s1 =
                    _mm256_add_ps(_mm256_loadu_ps(p_base.add(c0 + 8 - off)), _mm256_loadu_ps(p_base.add(c0 + 8 + off)));
                acc0 = _mm256_fmadd_ps(s0, w, acc0);
                acc1 = _mm256_fmadd_ps(s1, w, acc1);
            }
            _mm256_storeu_ps(o_base.add(i * 4), acc0);
            _mm256_storeu_ps(o_base.add(i * 4 + 8), acc1);
        }
        i += 4;
    }
    // 2 RGBA pixels (8 floats).
    if i + 2 <= n {
        let c0 = (i + rad) * 4;
        unsafe {
            let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(p_base.add(c0)), w0);
            for d in 1..=rad {
                let w = _mm256_set1_ps(*half.get_unchecked(d));
                let off = d * 4;
                let s0 = _mm256_add_ps(_mm256_loadu_ps(p_base.add(c0 - off)), _mm256_loadu_ps(p_base.add(c0 + off)));
                acc0 = _mm256_fmadd_ps(s0, w, acc0);
            }
            _mm256_storeu_ps(o_base.add(i * 4), acc0);
        }
        i += 2;
    }
    if i < n {
        convolve_sym_h_scalar::<4>(&padded[i * 4..], &mut out[i * 4..], n - i, half);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_sym_h1_avx2(padded: &[f32], out: &mut [f32], n: usize, half: &[f32]) {
    let rad = half.len() - 1;
    let w0 = _mm256_set1_ps(half[0]);
    let mut i = 0usize;
    let p_base = padded.as_ptr();
    let o_base = out.as_mut_ptr();
    while i + 16 <= n {
        let c0 = i + rad;
        unsafe {
            let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(p_base.add(c0)), w0);
            let mut acc1 = _mm256_mul_ps(_mm256_loadu_ps(p_base.add(c0 + 8)), w0);
            for d in 1..=rad {
                let w = _mm256_set1_ps(*half.get_unchecked(d));
                let s0 = _mm256_add_ps(_mm256_loadu_ps(p_base.add(c0 - d)), _mm256_loadu_ps(p_base.add(c0 + d)));
                let s1 =
                    _mm256_add_ps(_mm256_loadu_ps(p_base.add(c0 + 8 - d)), _mm256_loadu_ps(p_base.add(c0 + 8 + d)));
                acc0 = _mm256_fmadd_ps(s0, w, acc0);
                acc1 = _mm256_fmadd_ps(s1, w, acc1);
            }
            _mm256_storeu_ps(o_base.add(i), acc0);
            _mm256_storeu_ps(o_base.add(i + 8), acc1);
        }
        i += 16;
    }
    while i + 8 <= n {
        let c0 = i + rad;
        unsafe {
            let mut acc0 = _mm256_mul_ps(_mm256_loadu_ps(p_base.add(c0)), w0);
            for d in 1..=rad {
                let w = _mm256_set1_ps(*half.get_unchecked(d));
                let s0 = _mm256_add_ps(_mm256_loadu_ps(p_base.add(c0 - d)), _mm256_loadu_ps(p_base.add(c0 + d)));
                acc0 = _mm256_fmadd_ps(s0, w, acc0);
            }
            _mm256_storeu_ps(o_base.add(i), acc0);
        }
        i += 8;
    }
    if i < n {
        convolve_sym_h_scalar::<1>(&padded[i..], &mut out[i..], n - i, half);
    }
}

/// Vertical symmetric convolution of one strip row `y` from `padded` (stride `sf` floats per row)
/// into `out` (`sf` floats). `center_row = y + rad`.
pub(crate) fn convolve_sym_v_row(padded: &[f32], sf: usize, center_row: usize, out: &mut [f32], half: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            convolve_sym_v_row_avx2(padded, sf, center_row, out, half);
        }
        return;
    }
    convolve_sym_v_row_scalar(padded, sf, center_row, out, half);
}

#[inline]
fn convolve_sym_v_row_scalar(padded: &[f32], sf: usize, center_row: usize, out: &mut [f32], half: &[f32]) {
    let rad = half.len() - 1;
    let w0 = half[0];
    let c_row = &padded[center_row * sf..(center_row + 1) * sf];
    for i in 0..sf {
        out[i] = c_row[i] * w0;
    }
    for d in 1..=rad {
        let w = half[d];
        let t_row = &padded[(center_row - d) * sf..(center_row - d + 1) * sf];
        let b_row = &padded[(center_row + d) * sf..(center_row + d + 1) * sf];
        for i in 0..sf {
            out[i] = (t_row[i] + b_row[i]).madd(w, out[i]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn convolve_sym_v_row_avx2(padded: &[f32], sf: usize, center_row: usize, out: &mut [f32], half: &[f32]) {
    let rad = half.len() - 1;
    let w0 = _mm256_set1_ps(half[0]);
    let p_base = padded.as_ptr();
    let o_base = out.as_mut_ptr();
    let mut x = 0usize;
    while x + 16 <= sf {
        let c_off = center_row * sf + x;
        unsafe {
            let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(p_base.add(c_off)), w0);
            let mut a1 = _mm256_mul_ps(_mm256_loadu_ps(p_base.add(c_off + 8)), w0);
            for d in 1..=rad {
                let w = _mm256_set1_ps(*half.get_unchecked(d));
                let t_off = (center_row - d) * sf + x;
                let b_off = (center_row + d) * sf + x;
                let s0 = _mm256_add_ps(_mm256_loadu_ps(p_base.add(t_off)), _mm256_loadu_ps(p_base.add(b_off)));
                let s1 = _mm256_add_ps(_mm256_loadu_ps(p_base.add(t_off + 8)), _mm256_loadu_ps(p_base.add(b_off + 8)));
                a0 = _mm256_fmadd_ps(s0, w, a0);
                a1 = _mm256_fmadd_ps(s1, w, a1);
            }
            _mm256_storeu_ps(o_base.add(x), a0);
            _mm256_storeu_ps(o_base.add(x + 8), a1);
        }
        x += 16;
    }
    while x + 8 <= sf {
        let c_off = center_row * sf + x;
        unsafe {
            let mut a0 = _mm256_mul_ps(_mm256_loadu_ps(p_base.add(c_off)), w0);
            for d in 1..=rad {
                let w = _mm256_set1_ps(*half.get_unchecked(d));
                let t_off = (center_row - d) * sf + x;
                let b_off = (center_row + d) * sf + x;
                let s0 = _mm256_add_ps(_mm256_loadu_ps(p_base.add(t_off)), _mm256_loadu_ps(p_base.add(b_off)));
                a0 = _mm256_fmadd_ps(s0, w, a0);
            }
            _mm256_storeu_ps(o_base.add(x), a0);
        }
        x += 8;
    }
    if x < sf {
        let w0s = half[0];
        let c_row = &padded[center_row * sf..(center_row + 1) * sf];
        for i in x..sf {
            out[i] = c_row[i] * w0s;
        }
        for d in 1..=rad {
            let w = half[d];
            let t_row = &padded[(center_row - d) * sf..(center_row - d + 1) * sf];
            let b_row = &padded[(center_row + d) * sf..(center_row + d + 1) * sf];
            for i in x..sf {
                out[i] = (t_row[i] + b_row[i]).mul_add(w, out[i]);
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Resampling weighted row combination (vertical & horizontal)

/// Computes one output row `out[0..row_len]` as a weighted sum of `weights.len()`
/// consecutive rows starting at `src[start_row * row_len..]`.
pub(crate) fn resample_v_row(src: &[f32], row_len: usize, start_row: usize, weights: &[f32], out: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            resample_v_row_avx2(src, row_len, start_row, weights, out);
        }
        return;
    }
    resample_v_row_scalar(src, row_len, start_row, weights, out);
}

#[inline]
fn resample_v_row_scalar(src: &[f32], row_len: usize, start_row: usize, weights: &[f32], out: &mut [f32]) {
    out.fill(0.0);
    for (k, &w) in weights.iter().enumerate() {
        if w == 0.0 {
            continue;
        }
        let srow = &src[(start_row + k) * row_len..(start_row + k + 1) * row_len];
        for i in 0..row_len {
            out[i] = srow[i].madd(w, out[i]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn resample_v_row_avx2(src: &[f32], row_len: usize, start_row: usize, weights: &[f32], out: &mut [f32]) {
    let s_base = src.as_ptr();
    let o_base = out.as_mut_ptr();
    let count = weights.len();
    let mut x = 0usize;
    // Tile across x in chunks of 32 floats so all `count` source rows stay in L1 cache.
    while x + 16 <= row_len {
        let mut a0 = _mm256_setzero_ps();
        let mut a1 = _mm256_setzero_ps();
        unsafe {
            for k in 0..count {
                let w = *weights.get_unchecked(k);
                let wv = _mm256_set1_ps(w);
                let off = (start_row + k) * row_len + x;
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s_base.add(off)), wv, a0);
                a1 = _mm256_fmadd_ps(_mm256_loadu_ps(s_base.add(off + 8)), wv, a1);
            }
            _mm256_storeu_ps(o_base.add(x), a0);
            _mm256_storeu_ps(o_base.add(x + 8), a1);
        }
        x += 16;
    }
    while x + 8 <= row_len {
        let mut a0 = _mm256_setzero_ps();
        unsafe {
            for k in 0..count {
                let wv = _mm256_set1_ps(*weights.get_unchecked(k));
                let off = (start_row + k) * row_len + x;
                a0 = _mm256_fmadd_ps(_mm256_loadu_ps(s_base.add(off)), wv, a0);
            }
            _mm256_storeu_ps(o_base.add(x), a0);
        }
        x += 8;
    }
    if x < row_len {
        for v in &mut out[x..row_len] {
            *v = 0.0;
        }
        for (k, &w) in weights.iter().enumerate() {
            let srow = &src[(start_row + k) * row_len..(start_row + k + 1) * row_len];
            for i in x..row_len {
                out[i] = srow[i].mul_add(w, out[i]);
            }
        }
    }
}

/// Horizontal resample of one RGBA row (`C = 4`).
pub(crate) fn resample_h4_row(srow: &[f32], out: &mut [f32], start: &[usize], weights: &[f32], stride: usize) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            resample_h4_row_avx2(srow, out, start, weights, stride);
        }
        return;
    }
    resample_h4_row_scalar(srow, out, start, weights, stride);
}

fn resample_h4_row_scalar(srow: &[f32], out: &mut [f32], start: &[usize], weights: &[f32], stride: usize) {
    for (o, &s) in start.iter().enumerate() {
        let wslice = &weights[o * stride..(o + 1) * stride];
        let mut acc = [0.0f32; 4];
        for (k, &w) in wslice.iter().enumerate() {
            let base = (s + k) * 4;
            acc[0] = srow[base].madd(w, acc[0]);
            acc[1] = srow[base + 1].madd(w, acc[1]);
            acc[2] = srow[base + 2].madd(w, acc[2]);
            acc[3] = srow[base + 3].madd(w, acc[3]);
        }
        out[o * 4..o * 4 + 4].copy_from_slice(&acc);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn resample_h4_row_avx2(srow: &[f32], out: &mut [f32], start: &[usize], weights: &[f32], stride: usize) {
    let s_base = srow.as_ptr();
    let o_base = out.as_mut_ptr();
    let pairs = stride / 2;
    let rem = stride & 1;
    for (o, &s) in start.iter().enumerate() {
        let w_ptr = unsafe { weights.as_ptr().add(o * stride) };
        let mut acc = _mm256_setzero_ps();
        let mut k = 0usize;
        for _ in 0..pairs {
            unsafe {
                let px = _mm256_loadu_ps(s_base.add((s + k) * 4));
                let w0 = _mm_broadcast_ss(&*w_ptr.add(k));
                let w1 = _mm_broadcast_ss(&*w_ptr.add(k + 1));
                let wv = _mm256_set_m128(w1, w0);
                acc = _mm256_fmadd_ps(px, wv, acc);
            }
            k += 2;
        }
        let lo = _mm256_castps256_ps128(acc);
        let hi = _mm256_extractf128_ps(acc, 1);
        let mut sum = _mm_add_ps(lo, hi);
        if rem != 0 {
            unsafe {
                let px = _mm_loadu_ps(s_base.add((s + k) * 4));
                let w = _mm_broadcast_ss(&*w_ptr.add(k));
                sum = _mm_fmadd_ps(px, w, sum);
            }
        }
        unsafe { _mm_storeu_ps(o_base.add(o * 4), sum) };
    }
}

// ---------------------------------------------------------------------------
// Normals from height (Sobel interior row)

/// Computes unit normals for interior columns `1..w-1` of one row.
pub(crate) fn sobel_normals_interior(top: &[f32], mid: &[f32], bot: &[f32], out: &mut [[f32; 3]], sx: f32, sy: f32) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            sobel_normals_interior_avx2(top, mid, bot, out, sx, sy);
        }
        return;
    }
    sobel_normals_interior_scalar(top, mid, bot, out, sx, sy);
}

#[inline]
fn sobel_normals_interior_scalar(top: &[f32], mid: &[f32], bot: &[f32], out: &mut [[f32; 3]], sx: f32, sy: f32) {
    let w = top.len();
    for x in 1..w - 1 {
        let tl = top[x - 1];
        let tc = top[x];
        let tr = top[x + 1];
        let ml = mid[x - 1];
        let mr = mid[x + 1];
        let bl = bot[x - 1];
        let bc = bot[x];
        let br = bot[x + 1];
        let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
        let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
        let nx = -gx * sx;
        let ny = -gy * sy;
        let inv = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
        out[x] = [nx * inv, ny * inv, inv];
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn sobel_normals_interior_avx2(top: &[f32], mid: &[f32], bot: &[f32], out: &mut [[f32; 3]], sx: f32, sy: f32) {
    let w = top.len();
    if w < 3 {
        return;
    }
    let nsx = _mm256_set1_ps(-sx);
    let nsy = _mm256_set1_ps(-sy);
    let two = _mm256_set1_ps(2.0);
    let one = _mm256_set1_ps(1.0);

    let mut x = 1usize;
    let end = w - 1;
    let mut rx = [0.0f32; 8];
    let mut ry = [0.0f32; 8];
    let mut rz = [0.0f32; 8];

    while x + 8 <= end {
        // SAFETY: `x >= 1` and `x + 8 <= w - 1`, so `x - 1 .. x + 9` is in bounds for all three rows.
        unsafe {
            let tl = _mm256_loadu_ps(top.as_ptr().add(x - 1));
            let tc = _mm256_loadu_ps(top.as_ptr().add(x));
            let tr = _mm256_loadu_ps(top.as_ptr().add(x + 1));
            let ml = _mm256_loadu_ps(mid.as_ptr().add(x - 1));
            let mr = _mm256_loadu_ps(mid.as_ptr().add(x + 1));
            let bl = _mm256_loadu_ps(bot.as_ptr().add(x - 1));
            let bc = _mm256_loadu_ps(bot.as_ptr().add(x));
            let br = _mm256_loadu_ps(bot.as_ptr().add(x + 1));

            let gx = _mm256_sub_ps(
                _mm256_add_ps(_mm256_fmadd_ps(two, mr, tr), br),
                _mm256_add_ps(_mm256_fmadd_ps(two, ml, tl), bl),
            );
            let gy = _mm256_sub_ps(
                _mm256_add_ps(_mm256_fmadd_ps(two, bc, bl), br),
                _mm256_add_ps(_mm256_fmadd_ps(two, tc, tl), tr),
            );
            let nx = _mm256_mul_ps(gx, nsx);
            let ny = _mm256_mul_ps(gy, nsy);
            let len2 = _mm256_fmadd_ps(ny, ny, _mm256_fmadd_ps(nx, nx, one));
            let inv = _mm256_div_ps(one, _mm256_sqrt_ps(len2));

            _mm256_storeu_ps(rx.as_mut_ptr(), _mm256_mul_ps(nx, inv));
            _mm256_storeu_ps(ry.as_mut_ptr(), _mm256_mul_ps(ny, inv));
            _mm256_storeu_ps(rz.as_mut_ptr(), inv);
        }
        for k in 0..8 {
            out[x + k] = [rx[k], ry[k], rz[k]];
        }
        x += 8;
    }
    for x in x..end {
        let tl = top[x - 1];
        let tc = top[x];
        let tr = top[x + 1];
        let ml = mid[x - 1];
        let mr = mid[x + 1];
        let bl = bot[x - 1];
        let bc = bot[x];
        let br = bot[x + 1];
        let gx = (tr + 2.0 * mr + br) - (tl + 2.0 * ml + bl);
        let gy = (bl + 2.0 * bc + br) - (tl + 2.0 * tc + tr);
        let nx = -gx * sx;
        let ny = -gy * sy;
        let inv = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
        out[x] = [nx * inv, ny * inv, inv];
    }
}

// ---------------------------------------------------------------------------
// Compositing, blend modes, and mask/amount mixing

use crate::blend::BlendMode;

/// Composites `src` onto `dst` for one span of RGBA pixels (`dst.len() == src.len() == n * 4`).
pub(crate) fn composite_row(mode: BlendMode, dst: &mut [f32], src: &[f32], opacity: f32, mask: Option<&[f32]>) {
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            composite_row_avx2(mode, dst, src, opacity, mask);
        }
        return;
    }
    composite_row_scalar(mode, dst, src, opacity, mask);
}

fn composite_row_scalar(mode: BlendMode, dst: &mut [f32], src: &[f32], opacity: f32, mask: Option<&[f32]>) {
    let n = dst.len() / 4;
    if let Some(m) = mask {
        for x in 0..n {
            let cover = opacity * m[x].clamp(0.0, 1.0);
            crate::blend::composite_pixel(mode, &mut dst[x * 4..x * 4 + 4], &src[x * 4..x * 4 + 4], cover);
        }
    } else {
        for x in 0..n {
            crate::blend::composite_pixel(mode, &mut dst[x * 4..x * 4 + 4], &src[x * 4..x * 4 + 4], opacity);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn composite_row_avx2(mode: BlendMode, dst: &mut [f32], src: &[f32], opacity: f32, mask: Option<&[f32]>) {
    match mode {
        BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity => {
            unsafe { composite_nonsep_avx2(mode, dst, src, opacity, mask) };
            return;
        }
        _ => {}
    }

    let n = dst.len() / 4;
    let pairs = n / 2;
    let d_ptr = dst.as_mut_ptr();
    let s_ptr = src.as_ptr();
    let one = _mm256_set1_ps(1.0);
    let zero = _mm256_setzero_ps();
    let two = _mm256_set1_ps(2.0);
    let op_v = _mm256_set1_ps(opacity);

    macro_rules! run_sep {
        ($body:expr) => {{
            if let Some(m) = mask {
                let m_ptr = m.as_ptr();
                for p in 0..pairs {
                    let off = p * 8;
                    unsafe {
                        let c0 = (*m_ptr.add(p * 2)).clamp(0.0, 1.0) * opacity;
                        let c1 = (*m_ptr.add(p * 2 + 1)).clamp(0.0, 1.0) * opacity;
                        let cov = _mm256_set_m128(_mm_set1_ps(c1), _mm_set1_ps(c0));
                        let s = _mm256_mul_ps(_mm256_loadu_ps(s_ptr.add(off)), cov);
                        let d = _mm256_loadu_ps(d_ptr.add(off));
                        let out = ($body)(d, s);
                        _mm256_storeu_ps(d_ptr.add(off), out);
                    }
                }
            } else if opacity == 1.0 {
                for p in 0..pairs {
                    let off = p * 8;
                    unsafe {
                        let s = _mm256_loadu_ps(s_ptr.add(off));
                        let d = _mm256_loadu_ps(d_ptr.add(off));
                        let out = ($body)(d, s);
                        _mm256_storeu_ps(d_ptr.add(off), out);
                    }
                }
            } else {
                for p in 0..pairs {
                    let off = p * 8;
                    unsafe {
                        let s = _mm256_mul_ps(_mm256_loadu_ps(s_ptr.add(off)), op_v);
                        let d = _mm256_loadu_ps(d_ptr.add(off));
                        let out = ($body)(d, s);
                        _mm256_storeu_ps(d_ptr.add(off), out);
                    }
                }
            }
        }};
    }

    match mode {
        BlendMode::Normal => {
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let inv_sa = _mm256_sub_ps(one, sa);
                _mm256_fmadd_ps(d, inv_sa, s)
            });
        }
        BlendMode::Multiply => {
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let ba = _mm256_permute_ps(d, 0xFF);
                let inv_sa = _mm256_sub_ps(one, sa);
                let inv_ba = _mm256_sub_ps(one, ba);
                let rgb = _mm256_fmadd_ps(d, s, _mm256_fmadd_ps(s, inv_ba, _mm256_mul_ps(d, inv_sa)));
                let alpha = _mm256_fmadd_ps(ba, inv_sa, sa);
                _mm256_blend_ps::<0x88>(rgb, alpha)
            });
        }
        BlendMode::Screen => {
            run_sep!(|d: __m256, s: __m256| {
                // For alpha lane too: sa + ba - sa*ba!
                _mm256_fnmadd_ps(d, s, _mm256_add_ps(s, d))
            });
        }
        BlendMode::Add => {
            run_sep!(|d: __m256, s: __m256| {
                // Premultiplied sum; coverage adds up to 1.
                let sum = _mm256_add_ps(s, d);
                _mm256_blend_ps::<0x88>(sum, _mm256_min_ps(sum, one))
            });
        }
        BlendMode::Darken => {
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let ba = _mm256_permute_ps(d, 0xFF);
                let mx = _mm256_max_ps(_mm256_mul_ps(d, sa), _mm256_mul_ps(s, ba));
                let rgb = _mm256_sub_ps(_mm256_add_ps(s, d), mx);
                let alpha = _mm256_fnmadd_ps(sa, ba, _mm256_add_ps(sa, ba));
                _mm256_blend_ps::<0x88>(rgb, alpha)
            });
        }
        BlendMode::Lighten => {
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let ba = _mm256_permute_ps(d, 0xFF);
                let mn = _mm256_min_ps(_mm256_mul_ps(d, sa), _mm256_mul_ps(s, ba));
                let rgb = _mm256_sub_ps(_mm256_add_ps(s, d), mn);
                let alpha = _mm256_fnmadd_ps(sa, ba, _mm256_add_ps(sa, ba));
                _mm256_blend_ps::<0x88>(rgb, alpha)
            });
        }
        BlendMode::Difference => {
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let ba = _mm256_permute_ps(d, 0xFF);
                let mn = _mm256_min_ps(_mm256_mul_ps(d, sa), _mm256_mul_ps(s, ba));
                let rgb = _mm256_fnmadd_ps(two, mn, _mm256_add_ps(s, d));
                let alpha = _mm256_fnmadd_ps(sa, ba, _mm256_add_ps(sa, ba));
                _mm256_blend_ps::<0x88>(rgb, alpha)
            });
        }
        BlendMode::Exclusion => {
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let ba = _mm256_permute_ps(d, 0xFF);
                let rgb = _mm256_fnmadd_ps(two, _mm256_mul_ps(d, s), _mm256_add_ps(s, d));
                let alpha = _mm256_fnmadd_ps(sa, ba, _mm256_add_ps(sa, ba));
                _mm256_blend_ps::<0x88>(rgb, alpha)
            });
        }
        BlendMode::Overlay => {
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let ba = _mm256_permute_ps(d, 0xFF);
                let inv_sa = _mm256_sub_ps(one, sa);
                let inv_ba = _mm256_sub_ps(one, ba);
                let base = _mm256_fmadd_ps(s, inv_ba, _mm256_mul_ps(d, inv_sa));
                let both = _mm256_mul_ps(sa, ba);
                let lo = _mm256_mul_ps(two, _mm256_mul_ps(d, s));
                let hi = _mm256_fnmadd_ps(two, _mm256_mul_ps(_mm256_sub_ps(ba, d), _mm256_sub_ps(sa, s)), both);
                let cond = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_mul_ps(two, d), ba);
                let rgb = _mm256_add_ps(base, _mm256_blendv_ps(hi, lo, cond));
                let alpha = _mm256_sub_ps(_mm256_add_ps(sa, ba), both);
                _mm256_blend_ps::<0x88>(rgb, alpha)
            });
        }
        BlendMode::HardLight => {
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let ba = _mm256_permute_ps(d, 0xFF);
                let inv_sa = _mm256_sub_ps(one, sa);
                let inv_ba = _mm256_sub_ps(one, ba);
                let base = _mm256_fmadd_ps(s, inv_ba, _mm256_mul_ps(d, inv_sa));
                let both = _mm256_mul_ps(sa, ba);
                let lo = _mm256_mul_ps(two, _mm256_mul_ps(d, s));
                let hi = _mm256_fnmadd_ps(two, _mm256_mul_ps(_mm256_sub_ps(ba, d), _mm256_sub_ps(sa, s)), both);
                let cond = _mm256_cmp_ps::<_CMP_LE_OQ>(_mm256_mul_ps(two, s), sa);
                let rgb = _mm256_add_ps(base, _mm256_blendv_ps(hi, lo, cond));
                let alpha = _mm256_sub_ps(_mm256_add_ps(sa, ba), both);
                _mm256_blend_ps::<0x88>(rgb, alpha)
            });
        }
        BlendMode::ColorDodge => {
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let ba = _mm256_permute_ps(d, 0xFF);
                let inv_sa = _mm256_sub_ps(one, sa);
                let inv_ba = _mm256_sub_ps(one, ba);
                let base = _mm256_fmadd_ps(s, inv_ba, _mm256_mul_ps(d, inv_sa));
                let both = _mm256_mul_ps(sa, ba);
                let denom = _mm256_sub_ps(sa, s);
                let safe_den = _mm256_blendv_ps(one, denom, _mm256_cmp_ps::<_CMP_GT_OQ>(denom, zero));
                let quot = _mm256_div_ps(_mm256_mul_ps(d, _mm256_mul_ps(sa, sa)), safe_den);
                let mid = _mm256_min_ps(quot, both);
                // If s >= sa -> both; if d <= 0 -> 0.
                let ge = _mm256_cmp_ps::<_CMP_GE_OQ>(s, sa);
                let mixed = _mm256_blendv_ps(mid, both, ge);
                let mixed = _mm256_blendv_ps(mixed, zero, _mm256_cmp_ps::<_CMP_LE_OQ>(d, zero));
                let rgb = _mm256_add_ps(base, mixed);
                let alpha = _mm256_sub_ps(_mm256_add_ps(sa, ba), both);
                _mm256_blend_ps::<0x88>(rgb, alpha)
            });
        }
        BlendMode::ColorBurn => {
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let ba = _mm256_permute_ps(d, 0xFF);
                let inv_sa = _mm256_sub_ps(one, sa);
                let inv_ba = _mm256_sub_ps(one, ba);
                let base = _mm256_fmadd_ps(s, inv_ba, _mm256_mul_ps(d, inv_sa));
                let both = _mm256_mul_ps(sa, ba);
                let safe_s = _mm256_blendv_ps(one, s, _mm256_cmp_ps::<_CMP_GT_OQ>(s, zero));
                let quot = _mm256_div_ps(_mm256_mul_ps(_mm256_sub_ps(ba, d), _mm256_mul_ps(sa, sa)), safe_s);
                let mid = _mm256_sub_ps(both, _mm256_min_ps(quot, both));
                // If s <= 0 -> 0; if d >= ba -> both.
                let mixed = _mm256_blendv_ps(mid, zero, _mm256_cmp_ps::<_CMP_LE_OQ>(s, zero));
                let mixed = _mm256_blendv_ps(mixed, both, _mm256_cmp_ps::<_CMP_GE_OQ>(d, ba));
                let rgb = _mm256_add_ps(base, mixed);
                let alpha = _mm256_sub_ps(_mm256_add_ps(sa, ba), both);
                _mm256_blend_ps::<0x88>(rgb, alpha)
            });
        }
        BlendMode::SoftLight => {
            let c16 = _mm256_set1_ps(16.0);
            let c12 = _mm256_set1_ps(-12.0);
            let c4 = _mm256_set1_ps(4.0);
            let q25 = _mm256_set1_ps(0.25);
            run_sep!(|d: __m256, s: __m256| {
                let sa = _mm256_permute_ps(s, 0xFF);
                let ba = _mm256_permute_ps(d, 0xFF);
                let inv_sa = _mm256_sub_ps(one, sa);
                let inv_ba = _mm256_sub_ps(one, ba);
                let base = _mm256_fmadd_ps(s, inv_ba, _mm256_mul_ps(d, inv_sa));
                let ba_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(ba, zero);
                let safe_ba = _mm256_blendv_ps(one, ba, ba_pos);
                let cb = _mm256_and_ps(_mm256_div_ps(d, safe_ba), ba_pos);
                let two_s = _mm256_mul_ps(two, s);
                // Case 2*s <= sa: br*sa - (sa - 2*s) * br * (1 - cb)
                let lo = _mm256_fnmadd_ps(
                    _mm256_sub_ps(sa, two_s),
                    _mm256_mul_ps(d, _mm256_sub_ps(one, cb)),
                    _mm256_mul_ps(d, sa),
                );
                // Case 2*s > sa: br*sa + (2*s - sa) * (dd*ba - br)
                let poly = _mm256_mul_ps(_mm256_fmadd_ps(_mm256_fmadd_ps(c16, cb, c12), cb, c4), cb);
                let sq = _mm256_sqrt_ps(_mm256_max_ps(cb, zero));
                let dd = _mm256_blendv_ps(sq, poly, _mm256_cmp_ps::<_CMP_LE_OQ>(cb, q25));
                let hi = _mm256_fmadd_ps(_mm256_sub_ps(two_s, sa), _mm256_fmsub_ps(dd, ba, d), _mm256_mul_ps(d, sa));
                let mixed = _mm256_blendv_ps(hi, lo, _mm256_cmp_ps::<_CMP_LE_OQ>(two_s, sa));
                let rgb = _mm256_add_ps(base, mixed);
                let alpha = _mm256_fnmadd_ps(sa, ba, _mm256_add_ps(sa, ba));
                _mm256_blend_ps::<0x88>(rgb, alpha)
            });
        }
        BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity => unreachable!(),
    }

    if n & 1 != 0 {
        let x = n - 1;
        let cover = match mask {
            Some(m) => opacity * m[x].clamp(0.0, 1.0),
            None => opacity,
        };
        crate::blend::composite_pixel(mode, &mut dst[x * 4..x * 4 + 4], &src[x * 4..x * 4 + 4], cover);
    }
}

/// 8-wide SOA AVX2 compositing for non-separable W3C HSL modes (Hue, Saturation, Color, Luminosity).
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn composite_nonsep_avx2(mode: BlendMode, dst: &mut [f32], src: &[f32], opacity: f32, mask: Option<&[f32]>) {
    let n = dst.len() / 4;
    let chunks = n / 8;
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let lr = _mm256_set1_ps(0.3);
    let lg = _mm256_set1_ps(0.59);
    let lb = _mm256_set1_ps(0.11);

    let lum8 = |r: __m256, g: __m256, b: __m256| -> __m256 {
        _mm256_fmadd_ps(lr, r, _mm256_fmadd_ps(lg, g, _mm256_mul_ps(lb, b)))
    };
    let set_lum8 = |r: __m256, g: __m256, b: __m256, l: __m256| -> (__m256, __m256, __m256) {
        let d = _mm256_sub_ps(l, lum8(r, g, b));
        let mut r = _mm256_add_ps(r, d);
        let mut g = _mm256_add_ps(g, d);
        let mut b = _mm256_add_ps(b, d);
        let mn = _mm256_min_ps(_mm256_min_ps(r, g), b);
        let mx = _mm256_max_ps(_mm256_max_ps(r, g), b);
        let ln = _mm256_sub_ps(l, mn);
        let m_lo = _mm256_and_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(mn, zero), _mm256_cmp_ps::<_CMP_GT_OQ>(ln, zero));
        let k_lo = _mm256_blendv_ps(one, _mm256_div_ps(l, _mm256_blendv_ps(one, ln, m_lo)), m_lo);
        r = _mm256_fmadd_ps(_mm256_sub_ps(r, l), k_lo, l);
        g = _mm256_fmadd_ps(_mm256_sub_ps(g, l), k_lo, l);
        b = _mm256_fmadd_ps(_mm256_sub_ps(b, l), k_lo, l);

        let xl = _mm256_sub_ps(mx, l);
        let m_hi = _mm256_and_ps(_mm256_cmp_ps::<_CMP_GT_OQ>(mx, one), _mm256_cmp_ps::<_CMP_GT_OQ>(xl, zero));
        let k_hi = _mm256_blendv_ps(one, _mm256_div_ps(_mm256_sub_ps(one, l), _mm256_blendv_ps(one, xl, m_hi)), m_hi);
        r = _mm256_fmadd_ps(_mm256_sub_ps(r, l), k_hi, l);
        g = _mm256_fmadd_ps(_mm256_sub_ps(g, l), k_hi, l);
        b = _mm256_fmadd_ps(_mm256_sub_ps(b, l), k_hi, l);
        (r, g, b)
    };
    let set_sat8 = |r: __m256, g: __m256, b: __m256, s: __m256| -> (__m256, __m256, __m256) {
        let mx = _mm256_max_ps(_mm256_max_ps(r, g), b);
        let mn = _mm256_min_ps(_mm256_min_ps(r, g), b);
        let diff = _mm256_sub_ps(mx, mn);
        let pos = _mm256_cmp_ps::<_CMP_GT_OQ>(diff, zero);
        let k = _mm256_and_ps(_mm256_div_ps(s, _mm256_blendv_ps(one, diff, pos)), pos);
        (
            _mm256_mul_ps(_mm256_sub_ps(r, mn), k),
            _mm256_mul_ps(_mm256_sub_ps(g, mn), k),
            _mm256_mul_ps(_mm256_sub_ps(b, mn), k),
        )
    };
    let sat8 = |r: __m256, g: __m256, b: __m256| -> __m256 {
        _mm256_sub_ps(_mm256_max_ps(_mm256_max_ps(r, g), b), _mm256_min_ps(_mm256_min_ps(r, g), b))
    };

    let mut d_r = [0.0f32; 8];
    let mut d_g = [0.0f32; 8];
    let mut d_b = [0.0f32; 8];
    let mut d_a = [0.0f32; 8];
    let mut s_r = [0.0f32; 8];
    let mut s_g = [0.0f32; 8];
    let mut s_b = [0.0f32; 8];
    let mut s_a = [0.0f32; 8];
    let mut cov_a = [opacity; 8];

    for c in 0..chunks {
        let base_px = c * 8;
        for k in 0..8 {
            let off = (base_px + k) * 4;
            d_r[k] = dst[off];
            d_g[k] = dst[off + 1];
            d_b[k] = dst[off + 2];
            d_a[k] = dst[off + 3];
            s_r[k] = src[off];
            s_g[k] = src[off + 1];
            s_b[k] = src[off + 2];
            s_a[k] = src[off + 3];
        }
        if let Some(m) = mask {
            for k in 0..8 {
                cov_a[k] = opacity * m[base_px + k].clamp(0.0, 1.0);
            }
        }
        unsafe {
            let cov = _mm256_loadu_ps(cov_a.as_ptr());
            let br = _mm256_loadu_ps(d_r.as_ptr());
            let bg = _mm256_loadu_ps(d_g.as_ptr());
            let bb = _mm256_loadu_ps(d_b.as_ptr());
            let ba = _mm256_loadu_ps(d_a.as_ptr());
            let sr0 = _mm256_loadu_ps(s_r.as_ptr());
            let sg0 = _mm256_loadu_ps(s_g.as_ptr());
            let sb0 = _mm256_loadu_ps(s_b.as_ptr());
            let sa0 = _mm256_loadu_ps(s_a.as_ptr());

            let sa = _mm256_mul_ps(sa0, cov);
            let s_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(sa0, zero);
            let b_pos = _mm256_cmp_ps::<_CMP_GT_OQ>(ba, zero);
            // Divide (not multiply by a reciprocal) so subnormal alphas stay finite.
            let safe_sa = _mm256_blendv_ps(one, sa0, s_pos);
            let safe_ba = _mm256_blendv_ps(one, ba, b_pos);
            let csr = _mm256_and_ps(_mm256_div_ps(sr0, safe_sa), s_pos);
            let csg = _mm256_and_ps(_mm256_div_ps(sg0, safe_sa), s_pos);
            let csb = _mm256_and_ps(_mm256_div_ps(sb0, safe_sa), s_pos);
            let cbr = _mm256_and_ps(_mm256_div_ps(br, safe_ba), b_pos);
            let cbg = _mm256_and_ps(_mm256_div_ps(bg, safe_ba), b_pos);
            let cbb = _mm256_and_ps(_mm256_div_ps(bb, safe_ba), b_pos);

            let (mr, mg, mb) = match mode {
                BlendMode::Hue => {
                    let (tr, tg, tb) = set_sat8(csr, csg, csb, sat8(cbr, cbg, cbb));
                    set_lum8(tr, tg, tb, lum8(cbr, cbg, cbb))
                }
                BlendMode::Saturation => {
                    let (tr, tg, tb) = set_sat8(cbr, cbg, cbb, sat8(csr, csg, csb));
                    set_lum8(tr, tg, tb, lum8(cbr, cbg, cbb))
                }
                BlendMode::Color => set_lum8(csr, csg, csb, lum8(cbr, cbg, cbb)),
                _ => set_lum8(cbr, cbg, cbb, lum8(csr, csg, csb)),
            };

            let inv_sa = _mm256_sub_ps(one, sa);
            let inv_ba = _mm256_sub_ps(one, ba);
            let both = _mm256_mul_ps(sa, ba);
            let sa_inv_ba = _mm256_mul_ps(sa, inv_ba);

            let or = _mm256_fmadd_ps(both, mr, _mm256_fmadd_ps(csr, sa_inv_ba, _mm256_mul_ps(br, inv_sa)));
            let og = _mm256_fmadd_ps(both, mg, _mm256_fmadd_ps(csg, sa_inv_ba, _mm256_mul_ps(bg, inv_sa)));
            let ob = _mm256_fmadd_ps(both, mb, _mm256_fmadd_ps(csb, sa_inv_ba, _mm256_mul_ps(bb, inv_sa)));
            let oa = _mm256_sub_ps(_mm256_add_ps(sa, ba), both);

            _mm256_storeu_ps(d_r.as_mut_ptr(), or);
            _mm256_storeu_ps(d_g.as_mut_ptr(), og);
            _mm256_storeu_ps(d_b.as_mut_ptr(), ob);
            _mm256_storeu_ps(d_a.as_mut_ptr(), oa);
        }
        for k in 0..8 {
            let off = (base_px + k) * 4;
            dst[off] = d_r[k];
            dst[off + 1] = d_g[k];
            dst[off + 2] = d_b[k];
            dst[off + 3] = d_a[k];
        }
    }

    for x in (chunks * 8)..n {
        let cover = match mask {
            Some(m) => opacity * m[x].clamp(0.0, 1.0),
            None => opacity,
        };
        crate::blend::composite_pixel(mode, &mut dst[x * 4..x * 4 + 4], &src[x * 4..x * 4 + 4], cover);
    }
}

/// Linearly mixes `out[i] = orig[i] + (out[i] - orig[i]) * t` for a flat float slice.
pub(crate) fn mix_const_slice(out: &mut [f32], orig: &[f32], t: f32) {
    debug_assert_eq!(out.len(), orig.len());
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            mix_const_slice_avx2(out, orig, t);
        }
        return;
    }
    mix_const_slice_scalar(out, orig, t);
}

fn mix_const_slice_scalar(out: &mut [f32], orig: &[f32], t: f32) {
    for (o, &b) in out.iter_mut().zip(orig) {
        *o = (*o - b).madd(t, b);
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mix_const_slice_avx2(out: &mut [f32], orig: &[f32], t: f32) {
    let n = out.len();
    let tv = _mm256_set1_ps(t);
    let o_ptr = out.as_mut_ptr();
    let b_ptr = orig.as_ptr();
    let mut i = 0usize;
    while i + 16 <= n {
        unsafe {
            let o0 = _mm256_loadu_ps(o_ptr.add(i));
            let b0 = _mm256_loadu_ps(b_ptr.add(i));
            let o1 = _mm256_loadu_ps(o_ptr.add(i + 8));
            let b1 = _mm256_loadu_ps(b_ptr.add(i + 8));
            _mm256_storeu_ps(o_ptr.add(i), _mm256_fmadd_ps(_mm256_sub_ps(o0, b0), tv, b0));
            _mm256_storeu_ps(o_ptr.add(i + 8), _mm256_fmadd_ps(_mm256_sub_ps(o1, b1), tv, b1));
        }
        i += 16;
    }
    while i + 8 <= n {
        unsafe {
            let o0 = _mm256_loadu_ps(o_ptr.add(i));
            let b0 = _mm256_loadu_ps(b_ptr.add(i));
            _mm256_storeu_ps(o_ptr.add(i), _mm256_fmadd_ps(_mm256_sub_ps(o0, b0), tv, b0));
        }
        i += 8;
    }
    while i < n {
        out[i] = (out[i] - orig[i]).mul_add(t, orig[i]);
        i += 1;
    }
}

/// Mixes RGBA row `out` toward `orig` by `mask[x].clamp(0, 1) * amount`.
pub(crate) fn mix_rgba_mask_row(out: &mut [f32], orig: &[f32], mask: &[f32], amount: f32) {
    debug_assert_eq!(out.len(), orig.len());
    debug_assert_eq!(out.len(), mask.len() * 4);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            mix_rgba_mask_row_avx2(out, orig, mask, amount);
        }
        return;
    }
    mix_rgba_mask_row_scalar(out, orig, mask, amount);
}

fn mix_rgba_mask_row_scalar(out: &mut [f32], orig: &[f32], mask: &[f32], amount: f32) {
    for (x, &m) in mask.iter().enumerate() {
        let t = m.clamp(0.0, 1.0) * amount;
        let base = x * 4;
        for c in 0..4 {
            out[base + c] = (out[base + c] - orig[base + c]).madd(t, orig[base + c]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn mix_rgba_mask_row_avx2(out: &mut [f32], orig: &[f32], mask: &[f32], amount: f32) {
    let n = mask.len();
    let pairs = n / 2;
    let o_ptr = out.as_mut_ptr();
    let b_ptr = orig.as_ptr();
    let m_ptr = mask.as_ptr();
    for p in 0..pairs {
        let off = p * 8;
        unsafe {
            let t0 = (*m_ptr.add(p * 2)).clamp(0.0, 1.0) * amount;
            let t1 = (*m_ptr.add(p * 2 + 1)).clamp(0.0, 1.0) * amount;
            let tv = _mm256_set_m128(_mm_set1_ps(t1), _mm_set1_ps(t0));
            let ov = _mm256_loadu_ps(o_ptr.add(off));
            let bv = _mm256_loadu_ps(b_ptr.add(off));
            _mm256_storeu_ps(o_ptr.add(off), _mm256_fmadd_ps(_mm256_sub_ps(ov, bv), tv, bv));
        }
    }
    if n & 1 != 0 {
        let x = n - 1;
        let t = mask[x].clamp(0.0, 1.0) * amount;
        let base = x * 4;
        for c in 0..4 {
            out[base + c] = (out[base + c] - orig[base + c]).mul_add(t, orig[base + c]);
        }
    }
}

/// Every vector kernel against its scalar fallback on random inputs, including the
/// awkward values (zero and full alpha, out-of-gamut color, subnormal alpha) and
/// lengths that leave a scalar tail.
#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use crate::blend::BlendMode;

    fn avx() -> bool {
        std::arch::is_x86_feature_detected!("avx2") && std::arch::is_x86_feature_detected!("fma")
    }

    /// Premultiplied RGBA pixels, mostly valid, with edge cases mixed in.
    fn pixels(n: usize, seed: u64) -> Vec<f32> {
        let mut r = crate::rng::rng(seed, 0);
        let mut out = Vec::with_capacity(n * 4);
        for i in 0..n {
            let a = match i % 7 {
                0 => 0.0,
                1 => 1.0,
                2 => 1.0e-40,
                _ => r.f32(),
            };
            let over = if i % 11 == 3 { 1.6 } else { 1.0 };
            for _ in 0..3 {
                out.push(r.f32() * a * over);
            }
            out.push(a);
        }
        out
    }

    fn close(a: &[f32], b: &[f32], tol: f32, what: &str) {
        assert_eq!(a.len(), b.len(), "{what}: lengths");
        for (i, (x, y)) in a.iter().zip(b).enumerate() {
            let ok = (x - y).abs() <= tol * (1.0 + x.abs().max(y.abs())) || (x.is_nan() && y.is_nan());
            assert!(ok, "{what}: index {i}: vector {x} vs scalar {y}");
            assert!(x.is_finite(), "{what}: index {i} is not finite: {x}");
        }
    }

    #[test]
    fn color_conversion_matches_scalar() {
        if !avx() {
            return;
        }
        for n in [1, 7, 8, 9, 63, 64, 257] {
            let src = pixels(n, n as u64);
            let (mut a, mut b) = (src.clone(), src.clone());
            unsafe { to_linear_premul_avx2(&mut a) };
            to_linear_premul_scalar(&mut b);
            close(&a, &b, 2e-6, "to_linear");
            let (mut a, mut b) = (src.clone(), src.clone());
            unsafe { to_srgb_premul_avx2(&mut a) };
            to_srgb_premul_scalar(&mut b);
            close(&a, &b, 2e-6, "to_srgb");
        }
    }

    #[test]
    fn subnormal_alpha_stays_finite() {
        let mut px = vec![1.0e-40f32, 0.0, 0.0, 1.0e-40];
        to_linear_premul_scalar(&mut px);
        assert!(px.iter().all(|v| v.is_finite()), "{px:?}");
        let mut px = vec![1.0e-40f32, 0.0, 0.0, 1.0e-40];
        to_srgb_premul_scalar(&mut px);
        assert!(px.iter().all(|v| v.is_finite()), "{px:?}");
        let c = crate::color::Color::from_premultiplied([1.0e-40, 0.0, 0.0, 1.0e-40]);
        assert!((c.r - 1.0).abs() < 1e-6 && c.g == 0.0, "{c:?}");
    }

    #[test]
    fn convolution_matches_scalar() {
        if !avx() {
            return;
        }
        let half = [0.4f32, 0.2, 0.08, 0.02];
        let rad = half.len() - 1;
        for n in [1usize, 5, 8, 13, 64] {
            let padded = pixels(n + 2 * rad, 3);
            let (mut a, mut b) = (vec![0.0; n * 4], vec![0.0; n * 4]);
            unsafe { convolve_sym_h4_avx2(&padded, &mut a, n, &half) };
            convolve_sym_h_scalar::<4>(&padded, &mut b, n, &half);
            close(&a, &b, 1e-6, "convolve_h4");
            let padded1: Vec<f32> = padded.iter().step_by(4).copied().collect();
            let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
            unsafe { convolve_sym_h1_avx2(&padded1, &mut a, n, &half) };
            convolve_sym_h_scalar::<1>(&padded1, &mut b, n, &half);
            close(&a, &b, 1e-6, "convolve_h1");
            let sf = n * 4;
            let rows = pixels((2 * rad + 1) * n, 5);
            let (mut a, mut b) = (vec![0.0; sf], vec![0.0; sf]);
            unsafe { convolve_sym_v_row_avx2(&rows, sf, rad, &mut a, &half) };
            convolve_sym_v_row_scalar(&rows, sf, rad, &mut b, &half);
            close(&a, &b, 1e-6, "convolve_v");
        }
    }

    #[test]
    fn resampling_matches_scalar() {
        if !avx() {
            return;
        }
        let weights = [-0.05f32, 0.3, 0.55, 0.25, -0.05];
        for n in [1usize, 3, 8, 21] {
            let src = pixels(n * weights.len(), 9);
            let rl = n * 4;
            let (mut a, mut b) = (vec![0.0; rl], vec![0.0; rl]);
            unsafe { resample_v_row_avx2(&src, rl, 0, &weights, &mut a) };
            resample_v_row_scalar(&src, rl, 0, &weights, &mut b);
            close(&a, &b, 1e-6, "resample_v");
            let row = pixels(n + weights.len(), 10);
            let start: Vec<usize> = (0..n).collect();
            let wts: Vec<f32> = (0..n).flat_map(|_| weights).collect();
            let (mut a, mut b) = (vec![0.0; rl], vec![0.0; rl]);
            unsafe { resample_h4_row_avx2(&row, &mut a, &start, &wts, weights.len()) };
            resample_h4_row_scalar(&row, &mut b, &start, &wts, weights.len());
            close(&a, &b, 1e-6, "resample_h4");
        }
    }

    #[test]
    fn blend_modes_match_scalar() {
        if !avx() {
            return;
        }
        for (name, mode) in BlendMode::ALL {
            for n in [1usize, 2, 3, 8, 17, 64] {
                let dst = pixels(n, 21 + n as u64);
                let src = pixels(n, 77 + n as u64);
                let mask: Vec<f32> = (0..n).map(|i| [0.0, 1.0, 0.3, 1.4, -0.2][i % 5]).collect();
                for (opacity, m) in [(1.0, None), (0.6, None), (1.0, Some(&mask[..])), (0.5, Some(&mask[..]))] {
                    let (mut a, mut b) = (dst.clone(), dst.clone());
                    unsafe { composite_row_avx2(mode, &mut a, &src, opacity, m) };
                    composite_row_scalar(mode, &mut b, &src, opacity, m);
                    close(&a, &b, 2e-5, &format!("blend {name} n={n} opacity={opacity} mask={}", m.is_some()));
                }
            }
        }
    }

    #[test]
    fn mixing_matches_scalar() {
        if !avx() {
            return;
        }
        for n in [1usize, 3, 8, 33] {
            let out = pixels(n, 1);
            let orig = pixels(n, 2);
            let (mut a, mut b) = (out.clone(), out.clone());
            unsafe { mix_const_slice_avx2(&mut a, &orig, 0.37) };
            mix_const_slice_scalar(&mut b, &orig, 0.37);
            close(&a, &b, 1e-6, "mix_const");
            let mask: Vec<f32> = (0..n).map(|i| (i as f32 * 0.31) % 1.3 - 0.1).collect();
            let (mut a, mut b) = (out.clone(), out.clone());
            unsafe { mix_rgba_mask_row_avx2(&mut a, &orig, &mask, 0.8) };
            mix_rgba_mask_row_scalar(&mut b, &orig, &mask, 0.8);
            close(&a, &b, 1e-6, "mix_mask");
        }
    }

    #[test]
    fn normals_match_scalar() {
        if !avx() {
            return;
        }
        for w in [3usize, 9, 10, 40] {
            let rows: Vec<Vec<f32>> = (0..3).map(|k| pixels(w, 40 + k).iter().step_by(4).copied().collect()).collect();
            let (mut a, mut b) = (vec![[0.0f32; 3]; w], vec![[0.0f32; 3]; w]);
            unsafe { sobel_normals_interior_avx2(&rows[0], &rows[1], &rows[2], &mut a, 2.0, 1.5) };
            sobel_normals_interior_scalar(&rows[0], &rows[1], &rows[2], &mut b, 2.0, 1.5);
            close(&a.concat(), &b.concat(), 1e-6, "normals");
        }
    }
}
