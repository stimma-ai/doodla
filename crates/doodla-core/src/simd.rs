//! Portable runtime-dispatched SIMD helpers for core kernels.
//!
//! Uses runtime `avx2` + `fma` detection on `x86_64`, mandatory NEON + FMA on
//! `aarch64`, and clean auto-vectorizable fallbacks on other targets.

#[cfg(target_arch = "x86_64")]
use std::arch::x86_64::*;

/// Returns true when the current CPU supports AVX2 and FMA and the vector paths are
/// enabled. Setting the environment variable `DOODLA_SIMD=0` before the first call
/// forces the portable scalar fallback everywhere (used to test it on machines that
/// have AVX2).
#[cfg(target_arch = "x86_64")]
#[inline]
pub fn has_avx2_fma() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| {
        std::env::var("DOODLA_SIMD").map_or(true, |v| v != "0")
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    })
}

/// Returns true when NEON + FMA vector paths are enabled on `aarch64`. Setting
/// `DOODLA_SIMD=0` before the first call forces the portable scalar fallback so
/// parity tests can compare NEON against scalar.
#[cfg(target_arch = "aarch64")]
#[inline]
pub fn has_neon() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var("DOODLA_SIMD").map_or(true, |v| v != "0"))
}

/// Multiply-add helper. Uses a plain multiply + add rather than `mul_add` so
/// scalar code avoids libm calls on x86-64 SSE2 and keeps scalar rounding
/// bit-identical between x86-64 and `aarch64` (vector kernels use hardware FMA
/// explicitly on both architectures).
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::to_linear_premul(data);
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::to_srgb_premul(data);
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            if C == 4 {
                neon::convolve_sym_h4(padded, out, n, half);
                return;
            } else if C == 1 {
                neon::convolve_sym_h1(padded, out, n, half);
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::convolve_sym_v_row(padded, sf, center_row, out, half);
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::resample_v_row(src, row_len, start_row, weights, out);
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::resample_h4_row(srow, out, start, weights, stride);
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::sobel_normals_interior(top, mid, bot, out, sx, sy);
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::composite_row(mode, dst, src, opacity, mask);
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::mix_const_slice(out, orig, t);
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
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::mix_rgba_mask_row(out, orig, mask, amount);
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

// ---------------------------------------------------------------------------
// Premultiplied f32 RGBA -> 8-bit u8 RGBA (premultiplied or straight)

/// Converts one row of premultiplied sRGB `f32` RGBA samples into 8-bit `u8` RGBA
/// (premultiplied when `premultiplied` is true, straight alpha otherwise), without
/// dithering. `src` and `dst` must have equal lengths that are a multiple of 4.
pub(crate) fn rgba_f32_to_u8_row(src: &[f32], dst: &mut [u8], premultiplied: bool) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(src.len() % 4, 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            rgba_f32_to_u8_row_avx2(src, dst, premultiplied);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::rgba_f32_to_u8_row(src, dst, premultiplied);
        }
        return;
    }
    rgba_f32_to_u8_row_scalar(src, dst, premultiplied);
}

#[inline(always)]
fn quantize_u8_scalar(v: f32) -> u8 {
    if v <= 0.0 || v.is_nan() {
        0
    } else if v >= 1.0 {
        255
    } else {
        v.madd(255.0, 0.5) as u8
    }
}

#[inline]
fn rgba_f32_to_u8_row_scalar(src: &[f32], dst: &mut [u8], premultiplied: bool) {
    if premultiplied {
        for (p, o) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
            o[0] = quantize_u8_scalar(p[0]);
            o[1] = quantize_u8_scalar(p[1]);
            o[2] = quantize_u8_scalar(p[2]);
            o[3] = quantize_u8_scalar(p[3]);
        }
    } else {
        for (p, o) in src.chunks_exact(4).zip(dst.chunks_exact_mut(4)) {
            let a = p[3];
            if a >= 1.0 {
                o[0] = quantize_u8_scalar(p[0]);
                o[1] = quantize_u8_scalar(p[1]);
                o[2] = quantize_u8_scalar(p[2]);
                o[3] = 255;
            } else if a > 0.0 {
                o[0] = quantize_u8_scalar(p[0] / a);
                o[1] = quantize_u8_scalar(p[1] / a);
                o[2] = quantize_u8_scalar(p[2] / a);
                o[3] = quantize_u8_scalar(a);
            } else {
                o.copy_from_slice(&[0; 4]);
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rgba_f32_to_u8_row_avx2(src: &[f32], dst: &mut [u8], premultiplied: bool) {
    let n = src.len();
    let s_ptr = src.as_ptr();
    let d_ptr = dst.as_mut_ptr();
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let k255 = _mm256_set1_ps(255.0);
    let half = _mm256_set1_ps(0.5);
    let zero128 = _mm_setzero_si128();
    let mut i = 0usize;

    if premultiplied {
        while i + 16 <= n {
            unsafe {
                let v0 = _mm256_loadu_ps(s_ptr.add(i));
                let v1 = _mm256_loadu_ps(s_ptr.add(i + 8));
                let z = _mm256_castps_si256(_mm256_or_ps(v0, v1));
                if _mm256_testz_si256(z, z) != 0 {
                    _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, zero128);
                } else {
                    // Put `zero` second in maxps so NaN yields 0.0.
                    let c0 = _mm256_min_ps(_mm256_max_ps(v0, zero), one);
                    let c1 = _mm256_min_ps(_mm256_max_ps(v1, zero), one);
                    let i0 = _mm256_cvttps_epi32(_mm256_fmadd_ps(c0, k255, half));
                    let i1 = _mm256_cvttps_epi32(_mm256_fmadd_ps(c1, k255, half));
                    let p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(i0, i1), 0xD8);
                    let lo = _mm256_castsi256_si128(p16);
                    let hi = _mm256_extracti128_si256(p16, 1);
                    _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, _mm_packus_epi16(lo, hi));
                }
            }
            i += 16;
        }
    } else {
        while i + 16 <= n {
            unsafe {
                let v0 = _mm256_loadu_ps(s_ptr.add(i));
                let v1 = _mm256_loadu_ps(s_ptr.add(i + 8));
                let z = _mm256_castps_si256(_mm256_or_ps(v0, v1));
                if _mm256_testz_si256(z, z) != 0 {
                    _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, zero128);
                } else {
                    let unp = |v: __m256| -> __m256 {
                        let a = _mm256_permute_ps(v, 0xFF);
                        let pos = _mm256_cmp_ps(a, zero, _CMP_GT_OQ);
                        let need_div = _mm256_and_ps(pos, _mm256_cmp_ps(a, one, _CMP_LT_OQ));
                        let u = if _mm256_movemask_ps(need_div) == 0 {
                            v
                        } else {
                            let safe_a = _mm256_blendv_ps(one, a, need_div);
                            let div = _mm256_div_ps(v, safe_a);
                            _mm256_blend_ps(div, v, 0b1000_1000)
                        };
                        _mm256_and_ps(u, pos)
                    };
                    let u0 = unp(v0);
                    let u1 = unp(v1);
                    let c0 = _mm256_min_ps(_mm256_max_ps(u0, zero), one);
                    let c1 = _mm256_min_ps(_mm256_max_ps(u1, zero), one);
                    let i0 = _mm256_cvttps_epi32(_mm256_fmadd_ps(c0, k255, half));
                    let i1 = _mm256_cvttps_epi32(_mm256_fmadd_ps(c1, k255, half));
                    let p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(i0, i1), 0xD8);
                    let lo = _mm256_castsi256_si128(p16);
                    let hi = _mm256_extracti128_si256(p16, 1);
                    _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, _mm_packus_epi16(lo, hi));
                }
            }
            i += 16;
        }
    }

    if i < n {
        rgba_f32_to_u8_row_scalar(&src[i..], &mut dst[i..], premultiplied);
    }
}

/// Converts one row of premultiplied sRGB `f32` RGBA samples into 8-bit `u8` RGBA
/// (premultiplied when `premultiplied` is true, straight alpha otherwise), without
/// dithering, and zeroes non-zero blocks in `src` in place while they are hot in cache.
pub(crate) fn rgba_f32_to_u8_and_clear_row(src: &mut [f32], dst: &mut [u8], premultiplied: bool) {
    debug_assert_eq!(src.len(), dst.len());
    debug_assert_eq!(src.len() % 4, 0);
    #[cfg(target_arch = "x86_64")]
    if has_avx2_fma() {
        // SAFETY: AVX2 and FMA were checked at runtime.
        unsafe {
            rgba_f32_to_u8_and_clear_row_avx2(src, dst, premultiplied);
        }
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if has_neon() {
        // SAFETY: NEON and FMA are mandatory on aarch64.
        unsafe {
            neon::rgba_f32_to_u8_and_clear_row(src, dst, premultiplied);
        }
        return;
    }
    rgba_f32_to_u8_and_clear_row_scalar(src, dst, premultiplied);
}

#[inline]
fn rgba_f32_to_u8_and_clear_row_scalar(src: &mut [f32], dst: &mut [u8], premultiplied: bool) {
    rgba_f32_to_u8_row_scalar(src, dst, premultiplied);
    for v in src.iter_mut() {
        if *v != 0.0 {
            *v = 0.0;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn rgba_f32_to_u8_and_clear_row_avx2(src: &mut [f32], dst: &mut [u8], premultiplied: bool) {
    let n = src.len();
    let s_ptr = src.as_mut_ptr();
    let d_ptr = dst.as_mut_ptr();
    let zero = _mm256_setzero_ps();
    let one = _mm256_set1_ps(1.0);
    let k255 = _mm256_set1_ps(255.0);
    let half = _mm256_set1_ps(0.5);
    let zero128 = _mm_setzero_si128();
    let mut i = 0usize;

    if premultiplied {
        while i + 16 <= n {
            unsafe {
                let v0 = _mm256_loadu_ps(s_ptr.add(i));
                let v1 = _mm256_loadu_ps(s_ptr.add(i + 8));
                let z = _mm256_castps_si256(_mm256_or_ps(v0, v1));
                if _mm256_testz_si256(z, z) != 0 {
                    _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, zero128);
                } else {
                    let c0 = _mm256_min_ps(_mm256_max_ps(v0, zero), one);
                    let c1 = _mm256_min_ps(_mm256_max_ps(v1, zero), one);
                    let i0 = _mm256_cvttps_epi32(_mm256_fmadd_ps(c0, k255, half));
                    let i1 = _mm256_cvttps_epi32(_mm256_fmadd_ps(c1, k255, half));
                    let p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(i0, i1), 0xD8);
                    let lo = _mm256_castsi256_si128(p16);
                    let hi = _mm256_extracti128_si256(p16, 1);
                    _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, _mm_packus_epi16(lo, hi));
                    _mm256_storeu_ps(s_ptr.add(i), zero);
                    _mm256_storeu_ps(s_ptr.add(i + 8), zero);
                }
            }
            i += 16;
        }
    } else {
        while i + 16 <= n {
            unsafe {
                let v0 = _mm256_loadu_ps(s_ptr.add(i));
                let v1 = _mm256_loadu_ps(s_ptr.add(i + 8));
                let z = _mm256_castps_si256(_mm256_or_ps(v0, v1));
                if _mm256_testz_si256(z, z) != 0 {
                    _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, zero128);
                } else {
                    let unp = |v: __m256| -> __m256 {
                        let a = _mm256_permute_ps(v, 0xFF);
                        let pos = _mm256_cmp_ps(a, zero, _CMP_GT_OQ);
                        let need_div = _mm256_and_ps(pos, _mm256_cmp_ps(a, one, _CMP_LT_OQ));
                        let u = if _mm256_movemask_ps(need_div) == 0 {
                            v
                        } else {
                            let safe_a = _mm256_blendv_ps(one, a, need_div);
                            let div = _mm256_div_ps(v, safe_a);
                            _mm256_blend_ps(div, v, 0b1000_1000)
                        };
                        _mm256_and_ps(u, pos)
                    };
                    let u0 = unp(v0);
                    let u1 = unp(v1);
                    let c0 = _mm256_min_ps(_mm256_max_ps(u0, zero), one);
                    let c1 = _mm256_min_ps(_mm256_max_ps(u1, zero), one);
                    let i0 = _mm256_cvttps_epi32(_mm256_fmadd_ps(c0, k255, half));
                    let i1 = _mm256_cvttps_epi32(_mm256_fmadd_ps(c1, k255, half));
                    let p16 = _mm256_permute4x64_epi64(_mm256_packus_epi32(i0, i1), 0xD8);
                    let lo = _mm256_castsi256_si128(p16);
                    let hi = _mm256_extracti128_si256(p16, 1);
                    _mm_storeu_si128(d_ptr.add(i) as *mut __m128i, _mm_packus_epi16(lo, hi));
                    _mm256_storeu_ps(s_ptr.add(i), zero);
                    _mm256_storeu_ps(s_ptr.add(i + 8), zero);
                }
            }
            i += 16;
        }
    }

    if i < n {
        rgba_f32_to_u8_and_clear_row_scalar(&mut src[i..], &mut dst[i..], premultiplied);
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

    #[test]
    fn rgba_f32_to_u8_matches_scalar() {
        if !avx() {
            return;
        }
        for n in [1usize, 2, 3, 4, 5, 7, 8, 9, 17, 64] {
            let mut src = pixels(n, 101 + n as u64);
            // Mix in pure transparent blocks, negative values, >1, and NaN.
            if n >= 8 {
                for v in &mut src[16..32] {
                    *v = 0.0;
                }
            }
            if n >= 5 {
                src[0] = -0.25;
                src[1] = f32::NAN;
                src[2] = 1.5;
                src[3] = 1.2;
            }
            for premul in [false, true] {
                let (mut a, mut b, mut c) = (vec![0u8; n * 4], vec![0u8; n * 4], vec![0u8; n * 4]);
                unsafe { rgba_f32_to_u8_row_avx2(&src, &mut a, premul) };
                rgba_f32_to_u8_row_scalar(&src, &mut b, premul);
                let mut src_mut = src.clone();
                unsafe { rgba_f32_to_u8_and_clear_row_avx2(&mut src_mut, &mut c, premul) };
                assert_eq!(a, c);
                assert!(src_mut.iter().all(|&v| v == 0.0 && !v.is_sign_negative()));
                for (idx, (&x, &y)) in a.iter().zip(&b).enumerate() {
                    assert!(
                        x.abs_diff(y) <= 1,
                        "rgba_f32_to_u8 premul={premul} n={n} idx={idx}: avx={x} scalar={y} src={:?}",
                        &src[(idx / 4) * 4..(idx / 4) * 4 + 4]
                    );
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon {
    use super::*;
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    #[inline]
    fn mask_and(mask: uint32x4_t, val: float32x4_t) -> float32x4_t {
        vreinterpretq_f32_u32(vandq_u32(mask, vreinterpretq_u32_f32(val)))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn eval_s2l(x: float32x4_t) -> float32x4_t {
        let lin_lo = vmulq_f32(x, vdupq_n_f32(1.0 / 12.92));
        let s = vsqrtq_f32(vaddq_f32(x, vdupq_n_f32(0.055)));
        let mut p = vfmaq_f32(vdupq_n_f32(S2L_C5), vdupq_n_f32(S2L_C6), s);
        p = vfmaq_f32(vdupq_n_f32(S2L_C4), p, s);
        p = vfmaq_f32(vdupq_n_f32(S2L_C3), p, s);
        p = vfmaq_f32(vdupq_n_f32(S2L_C2), p, s);
        p = vfmaq_f32(vdupq_n_f32(S2L_C1), p, s);
        p = vfmaq_f32(vdupq_n_f32(S2L_C0), p, s);
        vbslq_f32(vcgtq_f32(x, vdupq_n_f32(0.04045)), p, lin_lo)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn eval_l2s(x: float32x4_t) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let lin_lo = vmulq_f32(x, vdupq_n_f32(12.92));
        let q = vsqrtq_f32(vsqrtq_f32(vmaxnmq_f32(x, zero)));
        let mut p = vfmaq_f32(vdupq_n_f32(L2S_C6), vdupq_n_f32(L2S_C7), q);
        p = vfmaq_f32(vdupq_n_f32(L2S_C5), p, q);
        p = vfmaq_f32(vdupq_n_f32(L2S_C4), p, q);
        p = vfmaq_f32(vdupq_n_f32(L2S_C3), p, q);
        p = vfmaq_f32(vdupq_n_f32(L2S_C2), p, q);
        p = vfmaq_f32(vdupq_n_f32(L2S_C1), p, q);
        p = vfmaq_f32(vdupq_n_f32(L2S_C0), p, q);
        vbslq_f32(vcgtq_f32(x, vdupq_n_f32(0.003_130_8)), p, lin_lo)
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn to_linear_premul(data: &mut [f32]) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);

        let n = data.len() & !15;
        let mut i = 0usize;
        while i < n {
            // SAFETY: `i + 16 <= data.len()`.
            let (ptr, px) = unsafe {
                let ptr = data.as_mut_ptr().add(i);
                (ptr, vld4q_f32(ptr))
            };
            let a = px.3;
            let need_unpremul = vandq_u32(vcgtq_f32(a, zero), vmvnq_u32(vceqq_f32(a, one)));
            let any_unpremul = vmaxvq_u32(need_unpremul) != 0;
            let (r, g, b, mul_a) = if any_unpremul {
                let safe_a = vbslq_f32(need_unpremul, a, one);
                (vdivq_f32(px.0, safe_a), vdivq_f32(px.1, safe_a), vdivq_f32(px.2, safe_a), safe_a)
            } else {
                (px.0, px.1, px.2, one)
            };
            let ok_r = vandq_u32(vcgeq_f32(r, zero), vcleq_f32(r, one));
            let ok_g = vandq_u32(vcgeq_f32(g, zero), vcleq_f32(g, one));
            let ok_b = vandq_u32(vcgeq_f32(b, zero), vcleq_f32(b, one));
            if vminvq_u32(vandq_u32(vandq_u32(ok_r, ok_g), ok_b)) == 0 {
                to_linear_premul_scalar(&mut data[i..i + 16]);
                i += 16;
                continue;
            }
            let (or, og, ob) = if any_unpremul {
                (vmulq_f32(eval_s2l(r), mul_a), vmulq_f32(eval_s2l(g), mul_a), vmulq_f32(eval_s2l(b), mul_a))
            } else {
                (eval_s2l(r), eval_s2l(g), eval_s2l(b))
            };
            // SAFETY: `ptr` points to 16 valid f32 elements in `data`.
            unsafe { vst4q_f32(ptr, float32x4x4_t(or, og, ob, a)) };
            i += 16;
        }
        if i < data.len() {
            to_linear_premul_scalar(&mut data[i..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn to_srgb_premul(data: &mut [f32]) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);

        let n = data.len() & !15;
        let mut i = 0usize;
        while i < n {
            // SAFETY: `i + 16 <= data.len()`.
            let (ptr, px) = unsafe {
                let ptr = data.as_mut_ptr().add(i);
                (ptr, vld4q_f32(ptr))
            };
            let a = px.3;
            let need_unpremul = vandq_u32(vcgtq_f32(a, zero), vmvnq_u32(vceqq_f32(a, one)));
            let any_unpremul = vmaxvq_u32(need_unpremul) != 0;
            let (r, g, b, mul_a) = if any_unpremul {
                let safe_a = vbslq_f32(need_unpremul, a, one);
                (vdivq_f32(px.0, safe_a), vdivq_f32(px.1, safe_a), vdivq_f32(px.2, safe_a), safe_a)
            } else {
                (px.0, px.1, px.2, one)
            };
            let ok_r = vandq_u32(vcgeq_f32(r, zero), vcleq_f32(r, one));
            let ok_g = vandq_u32(vcgeq_f32(g, zero), vcleq_f32(g, one));
            let ok_b = vandq_u32(vcgeq_f32(b, zero), vcleq_f32(b, one));
            if vminvq_u32(vandq_u32(vandq_u32(ok_r, ok_g), ok_b)) == 0 {
                to_srgb_premul_scalar(&mut data[i..i + 16]);
                i += 16;
                continue;
            }
            let (or, og, ob) = if any_unpremul {
                (vmulq_f32(eval_l2s(r), mul_a), vmulq_f32(eval_l2s(g), mul_a), vmulq_f32(eval_l2s(b), mul_a))
            } else {
                (eval_l2s(r), eval_l2s(g), eval_l2s(b))
            };
            // SAFETY: `ptr` points to 16 valid f32 elements in `data`.
            unsafe { vst4q_f32(ptr, float32x4x4_t(or, og, ob, a)) };
            i += 16;
        }
        if i < data.len() {
            to_srgb_premul_scalar(&mut data[i..]);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn convolve_sym_h4(padded: &[f32], out: &mut [f32], n: usize, half: &[f32]) {
        let rad = half.len() - 1;
        let w0 = vdupq_n_f32(half[0]);
        let mut i = 0usize;
        let p_base = padded.as_ptr();
        let o_base = out.as_mut_ptr();
        // 4 RGBA pixels (16 floats) per iteration.
        while i + 4 <= n {
            let c0 = (i + rad) * 4;
            unsafe {
                let mut a0 = vmulq_f32(vld1q_f32(p_base.add(c0)), w0);
                let mut a1 = vmulq_f32(vld1q_f32(p_base.add(c0 + 4)), w0);
                let mut a2 = vmulq_f32(vld1q_f32(p_base.add(c0 + 8)), w0);
                let mut a3 = vmulq_f32(vld1q_f32(p_base.add(c0 + 12)), w0);
                for d in 1..=rad {
                    let w = vdupq_n_f32(*half.get_unchecked(d));
                    let off = d * 4;
                    let pl = p_base.add(c0 - off);
                    let pr = p_base.add(c0 + off);
                    a0 = vfmaq_f32(a0, vaddq_f32(vld1q_f32(pl), vld1q_f32(pr)), w);
                    a1 = vfmaq_f32(a1, vaddq_f32(vld1q_f32(pl.add(4)), vld1q_f32(pr.add(4))), w);
                    a2 = vfmaq_f32(a2, vaddq_f32(vld1q_f32(pl.add(8)), vld1q_f32(pr.add(8))), w);
                    a3 = vfmaq_f32(a3, vaddq_f32(vld1q_f32(pl.add(12)), vld1q_f32(pr.add(12))), w);
                }
                let dst = o_base.add(i * 4);
                vst1q_f32(dst, a0);
                vst1q_f32(dst.add(4), a1);
                vst1q_f32(dst.add(8), a2);
                vst1q_f32(dst.add(12), a3);
            }
            i += 4;
        }
        while i < n {
            let c0 = (i + rad) * 4;
            unsafe {
                let mut a0 = vmulq_f32(vld1q_f32(p_base.add(c0)), w0);
                for d in 1..=rad {
                    let w = vdupq_n_f32(*half.get_unchecked(d));
                    let off = d * 4;
                    let s0 = vaddq_f32(vld1q_f32(p_base.add(c0 - off)), vld1q_f32(p_base.add(c0 + off)));
                    a0 = vfmaq_f32(a0, s0, w);
                }
                vst1q_f32(o_base.add(i * 4), a0);
            }
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn convolve_sym_h1(padded: &[f32], out: &mut [f32], n: usize, half: &[f32]) {
        let rad = half.len() - 1;
        let w0 = vdupq_n_f32(half[0]);
        let mut i = 0usize;
        let p_base = padded.as_ptr();
        let o_base = out.as_mut_ptr();
        while i + 16 <= n {
            let c0 = i + rad;
            unsafe {
                let mut a0 = vmulq_f32(vld1q_f32(p_base.add(c0)), w0);
                let mut a1 = vmulq_f32(vld1q_f32(p_base.add(c0 + 4)), w0);
                let mut a2 = vmulq_f32(vld1q_f32(p_base.add(c0 + 8)), w0);
                let mut a3 = vmulq_f32(vld1q_f32(p_base.add(c0 + 12)), w0);
                for d in 1..=rad {
                    let w = vdupq_n_f32(*half.get_unchecked(d));
                    let pl = p_base.add(c0 - d);
                    let pr = p_base.add(c0 + d);
                    a0 = vfmaq_f32(a0, vaddq_f32(vld1q_f32(pl), vld1q_f32(pr)), w);
                    a1 = vfmaq_f32(a1, vaddq_f32(vld1q_f32(pl.add(4)), vld1q_f32(pr.add(4))), w);
                    a2 = vfmaq_f32(a2, vaddq_f32(vld1q_f32(pl.add(8)), vld1q_f32(pr.add(8))), w);
                    a3 = vfmaq_f32(a3, vaddq_f32(vld1q_f32(pl.add(12)), vld1q_f32(pr.add(12))), w);
                }
                let dst = o_base.add(i);
                vst1q_f32(dst, a0);
                vst1q_f32(dst.add(4), a1);
                vst1q_f32(dst.add(8), a2);
                vst1q_f32(dst.add(12), a3);
            }
            i += 16;
        }
        while i + 4 <= n {
            let c0 = i + rad;
            unsafe {
                let mut a0 = vmulq_f32(vld1q_f32(p_base.add(c0)), w0);
                for d in 1..=rad {
                    let w = vdupq_n_f32(*half.get_unchecked(d));
                    let s0 = vaddq_f32(vld1q_f32(p_base.add(c0 - d)), vld1q_f32(p_base.add(c0 + d)));
                    a0 = vfmaq_f32(a0, s0, w);
                }
                vst1q_f32(o_base.add(i), a0);
            }
            i += 4;
        }
        if i < n {
            convolve_sym_h_scalar::<1>(&padded[i..], &mut out[i..], n - i, half);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn convolve_sym_v_row(
        padded: &[f32],
        sf: usize,
        center_row: usize,
        out: &mut [f32],
        half: &[f32],
    ) {
        let rad = half.len() - 1;
        let w0 = vdupq_n_f32(half[0]);
        let p_base = padded.as_ptr();
        let o_base = out.as_mut_ptr();
        let mut x = 0usize;
        while x + 16 <= sf {
            let c_off = center_row * sf + x;
            unsafe {
                let mut a0 = vmulq_f32(vld1q_f32(p_base.add(c_off)), w0);
                let mut a1 = vmulq_f32(vld1q_f32(p_base.add(c_off + 4)), w0);
                let mut a2 = vmulq_f32(vld1q_f32(p_base.add(c_off + 8)), w0);
                let mut a3 = vmulq_f32(vld1q_f32(p_base.add(c_off + 12)), w0);
                for d in 1..=rad {
                    let w = vdupq_n_f32(*half.get_unchecked(d));
                    let pt = p_base.add((center_row - d) * sf + x);
                    let pb = p_base.add((center_row + d) * sf + x);
                    a0 = vfmaq_f32(a0, vaddq_f32(vld1q_f32(pt), vld1q_f32(pb)), w);
                    a1 = vfmaq_f32(a1, vaddq_f32(vld1q_f32(pt.add(4)), vld1q_f32(pb.add(4))), w);
                    a2 = vfmaq_f32(a2, vaddq_f32(vld1q_f32(pt.add(8)), vld1q_f32(pb.add(8))), w);
                    a3 = vfmaq_f32(a3, vaddq_f32(vld1q_f32(pt.add(12)), vld1q_f32(pb.add(12))), w);
                }
                let dst = o_base.add(x);
                vst1q_f32(dst, a0);
                vst1q_f32(dst.add(4), a1);
                vst1q_f32(dst.add(8), a2);
                vst1q_f32(dst.add(12), a3);
            }
            x += 16;
        }
        while x + 4 <= sf {
            let c_off = center_row * sf + x;
            unsafe {
                let mut a0 = vmulq_f32(vld1q_f32(p_base.add(c_off)), w0);
                for d in 1..=rad {
                    let w = vdupq_n_f32(*half.get_unchecked(d));
                    let t_off = (center_row - d) * sf + x;
                    let b_off = (center_row + d) * sf + x;
                    let s0 = vaddq_f32(vld1q_f32(p_base.add(t_off)), vld1q_f32(p_base.add(b_off)));
                    a0 = vfmaq_f32(a0, s0, w);
                }
                vst1q_f32(o_base.add(x), a0);
            }
            x += 4;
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

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn resample_v_row(
        src: &[f32],
        row_len: usize,
        start_row: usize,
        weights: &[f32],
        out: &mut [f32],
    ) {
        let s_base = src.as_ptr();
        let o_base = out.as_mut_ptr();
        let count = weights.len();
        let mut x = 0usize;
        while x + 16 <= row_len {
            let mut a0 = vdupq_n_f32(0.0);
            let mut a1 = vdupq_n_f32(0.0);
            let mut a2 = vdupq_n_f32(0.0);
            let mut a3 = vdupq_n_f32(0.0);
            unsafe {
                for k in 0..count {
                    let wv = vdupq_n_f32(*weights.get_unchecked(k));
                    let p = s_base.add((start_row + k) * row_len + x);
                    a0 = vfmaq_f32(a0, vld1q_f32(p), wv);
                    a1 = vfmaq_f32(a1, vld1q_f32(p.add(4)), wv);
                    a2 = vfmaq_f32(a2, vld1q_f32(p.add(8)), wv);
                    a3 = vfmaq_f32(a3, vld1q_f32(p.add(12)), wv);
                }
                let dst = o_base.add(x);
                vst1q_f32(dst, a0);
                vst1q_f32(dst.add(4), a1);
                vst1q_f32(dst.add(8), a2);
                vst1q_f32(dst.add(12), a3);
            }
            x += 16;
        }
        while x + 4 <= row_len {
            let mut a0 = vdupq_n_f32(0.0);
            unsafe {
                for k in 0..count {
                    let wv = vdupq_n_f32(*weights.get_unchecked(k));
                    let p = s_base.add((start_row + k) * row_len + x);
                    a0 = vfmaq_f32(a0, vld1q_f32(p), wv);
                }
                vst1q_f32(o_base.add(x), a0);
            }
            x += 4;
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

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn resample_h4_row(
        srow: &[f32],
        out: &mut [f32],
        start: &[usize],
        weights: &[f32],
        stride: usize,
    ) {
        let s_base = srow.as_ptr();
        let o_base = out.as_mut_ptr();
        let pairs = stride / 2;
        let rem = stride & 1;
        for (o, &s) in start.iter().enumerate() {
            unsafe {
                let w_ptr = weights.as_ptr().add(o * stride);
                let mut acc0 = vdupq_n_f32(0.0);
                let mut acc1 = vdupq_n_f32(0.0);
                let mut k = 0usize;
                for _ in 0..pairs {
                    let p = s_base.add((s + k) * 4);
                    acc0 = vfmaq_f32(acc0, vld1q_f32(p), vdupq_n_f32(*w_ptr.add(k)));
                    acc1 = vfmaq_f32(acc1, vld1q_f32(p.add(4)), vdupq_n_f32(*w_ptr.add(k + 1)));
                    k += 2;
                }
                let mut sum = vaddq_f32(acc0, acc1);
                if rem != 0 {
                    let p = s_base.add((s + k) * 4);
                    sum = vfmaq_f32(sum, vld1q_f32(p), vdupq_n_f32(*w_ptr.add(k)));
                }
                vst1q_f32(o_base.add(o * 4), sum);
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn sobel_normals_interior(
        top: &[f32],
        mid: &[f32],
        bot: &[f32],
        out: &mut [[f32; 3]],
        sx: f32,
        sy: f32,
    ) {
        let w = top.len();
        if w < 3 {
            return;
        }
        let nsx = vdupq_n_f32(-sx);
        let nsy = vdupq_n_f32(-sy);
        let two = vdupq_n_f32(2.0);
        let one = vdupq_n_f32(1.0);

        let mut x = 1usize;
        let end = w - 1;
        while x + 4 <= end {
            // SAFETY: `x >= 1` and `x + 4 <= w - 1`, so `x - 1 .. x + 5` is in bounds.
            unsafe {
                let tl = vld1q_f32(top.as_ptr().add(x - 1));
                let tc = vld1q_f32(top.as_ptr().add(x));
                let tr = vld1q_f32(top.as_ptr().add(x + 1));
                let ml = vld1q_f32(mid.as_ptr().add(x - 1));
                let mr = vld1q_f32(mid.as_ptr().add(x + 1));
                let bl = vld1q_f32(bot.as_ptr().add(x - 1));
                let bc = vld1q_f32(bot.as_ptr().add(x));
                let br = vld1q_f32(bot.as_ptr().add(x + 1));

                let gx = vsubq_f32(vaddq_f32(vfmaq_f32(tr, two, mr), br), vaddq_f32(vfmaq_f32(tl, two, ml), bl));
                let gy = vsubq_f32(vaddq_f32(vfmaq_f32(bl, two, bc), br), vaddq_f32(vfmaq_f32(tl, two, tc), tr));
                let nx = vmulq_f32(gx, nsx);
                let ny = vmulq_f32(gy, nsy);
                let len2 = vfmaq_f32(vfmaq_f32(one, nx, nx), ny, ny);
                let inv = vdivq_f32(one, vsqrtq_f32(len2));
                let rx = vmulq_f32(nx, inv);
                let ry = vmulq_f32(ny, inv);
                vst3q_f32(out.as_mut_ptr().add(x) as *mut f32, float32x4x3_t(rx, ry, inv));
            }
            x += 4;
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

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn composite_row(
        mode: BlendMode,
        dst: &mut [f32],
        src: &[f32],
        opacity: f32,
        mask: Option<&[f32]>,
    ) {
        match mode {
            BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity => {
                unsafe { composite_nonsep(mode, dst, src, opacity, mask) };
                return;
            }
            _ => {}
        }

        let n = dst.len() / 4;
        let pairs = n / 2;
        let d_ptr = dst.as_mut_ptr();
        let s_ptr = src.as_ptr();
        let one = vdupq_n_f32(1.0);
        let zero = vdupq_n_f32(0.0);
        let two = vdupq_n_f32(2.0);
        let op_v = vdupq_n_f32(opacity);

        macro_rules! run_sep {
            ($d:ident, $s:ident => $body:expr) => {{
                if let Some(m) = mask {
                    let m_ptr = m.as_ptr();
                    for p in 0..pairs {
                        let off = p * 8;
                        unsafe {
                            let c0 = vdupq_n_f32((*m_ptr.add(p * 2)).clamp(0.0, 1.0) * opacity);
                            let c1 = vdupq_n_f32((*m_ptr.add(p * 2 + 1)).clamp(0.0, 1.0) * opacity);
                            let r0 = {
                                let $s = vmulq_f32(vld1q_f32(s_ptr.add(off)), c0);
                                let $d = vld1q_f32(d_ptr.add(off));
                                $body
                            };
                            let r1 = {
                                let $s = vmulq_f32(vld1q_f32(s_ptr.add(off + 4)), c1);
                                let $d = vld1q_f32(d_ptr.add(off + 4));
                                $body
                            };
                            vst1q_f32(d_ptr.add(off), r0);
                            vst1q_f32(d_ptr.add(off + 4), r1);
                        }
                    }
                    if n & 1 != 0 {
                        let x = n - 1;
                        let off = x * 4;
                        unsafe {
                            let c0 = vdupq_n_f32((*m_ptr.add(x)).clamp(0.0, 1.0) * opacity);
                            let r0 = {
                                let $s = vmulq_f32(vld1q_f32(s_ptr.add(off)), c0);
                                let $d = vld1q_f32(d_ptr.add(off));
                                $body
                            };
                            vst1q_f32(d_ptr.add(off), r0);
                        }
                    }
                } else if opacity == 1.0 {
                    for p in 0..pairs {
                        let off = p * 8;
                        unsafe {
                            let r0 = {
                                let $s = vld1q_f32(s_ptr.add(off));
                                let $d = vld1q_f32(d_ptr.add(off));
                                $body
                            };
                            let r1 = {
                                let $s = vld1q_f32(s_ptr.add(off + 4));
                                let $d = vld1q_f32(d_ptr.add(off + 4));
                                $body
                            };
                            vst1q_f32(d_ptr.add(off), r0);
                            vst1q_f32(d_ptr.add(off + 4), r1);
                        }
                    }
                    if n & 1 != 0 {
                        let off = (n - 1) * 4;
                        unsafe {
                            let r0 = {
                                let $s = vld1q_f32(s_ptr.add(off));
                                let $d = vld1q_f32(d_ptr.add(off));
                                $body
                            };
                            vst1q_f32(d_ptr.add(off), r0);
                        }
                    }
                } else {
                    for p in 0..pairs {
                        let off = p * 8;
                        unsafe {
                            let r0 = {
                                let $s = vmulq_f32(vld1q_f32(s_ptr.add(off)), op_v);
                                let $d = vld1q_f32(d_ptr.add(off));
                                $body
                            };
                            let r1 = {
                                let $s = vmulq_f32(vld1q_f32(s_ptr.add(off + 4)), op_v);
                                let $d = vld1q_f32(d_ptr.add(off + 4));
                                $body
                            };
                            vst1q_f32(d_ptr.add(off), r0);
                            vst1q_f32(d_ptr.add(off + 4), r1);
                        }
                    }
                    if n & 1 != 0 {
                        let off = (n - 1) * 4;
                        unsafe {
                            let r0 = {
                                let $s = vmulq_f32(vld1q_f32(s_ptr.add(off)), op_v);
                                let $d = vld1q_f32(d_ptr.add(off));
                                $body
                            };
                            vst1q_f32(d_ptr.add(off), r0);
                        }
                    }
                }
            }};
        }

        match mode {
            BlendMode::Normal => {
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let inv_sa = vsubq_f32(one, sa);
                    vfmaq_f32(s, d, inv_sa)
                });
            }
            BlendMode::Multiply => {
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let ba = vdupq_laneq_f32::<3>(d);
                    let inv_sa = vsubq_f32(one, sa);
                    let inv_ba = vsubq_f32(one, ba);
                    let rgb = vfmaq_f32(vfmaq_f32(vmulq_f32(d, inv_sa), s, inv_ba), d, s);
                    let alpha = vfmaq_f32(sa, ba, inv_sa);
                    vcopyq_laneq_f32::<3, 3>(rgb, alpha)
                });
            }
            BlendMode::Screen => {
                run_sep!(d, s => vfmsq_f32(vaddq_f32(s, d), d, s));
            }
            BlendMode::Add => {
                run_sep!(d, s => {
                    let sum = vaddq_f32(s, d);
                    vcopyq_laneq_f32::<3, 3>(sum, vminnmq_f32(sum, one))
                });
            }
            BlendMode::Darken => {
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let ba = vdupq_laneq_f32::<3>(d);
                    let mx = vmaxnmq_f32(vmulq_f32(d, sa), vmulq_f32(s, ba));
                    let rgb = vsubq_f32(vaddq_f32(s, d), mx);
                    let alpha = vfmsq_f32(vaddq_f32(sa, ba), sa, ba);
                    vcopyq_laneq_f32::<3, 3>(rgb, alpha)
                });
            }
            BlendMode::Lighten => {
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let ba = vdupq_laneq_f32::<3>(d);
                    let mn = vminnmq_f32(vmulq_f32(d, sa), vmulq_f32(s, ba));
                    let rgb = vsubq_f32(vaddq_f32(s, d), mn);
                    let alpha = vfmsq_f32(vaddq_f32(sa, ba), sa, ba);
                    vcopyq_laneq_f32::<3, 3>(rgb, alpha)
                });
            }
            BlendMode::Difference => {
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let ba = vdupq_laneq_f32::<3>(d);
                    let mn = vminnmq_f32(vmulq_f32(d, sa), vmulq_f32(s, ba));
                    let rgb = vfmsq_f32(vaddq_f32(s, d), two, mn);
                    let alpha = vfmsq_f32(vaddq_f32(sa, ba), sa, ba);
                    vcopyq_laneq_f32::<3, 3>(rgb, alpha)
                });
            }
            BlendMode::Exclusion => {
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let ba = vdupq_laneq_f32::<3>(d);
                    let rgb = vfmsq_f32(vaddq_f32(s, d), two, vmulq_f32(d, s));
                    let alpha = vfmsq_f32(vaddq_f32(sa, ba), sa, ba);
                    vcopyq_laneq_f32::<3, 3>(rgb, alpha)
                });
            }
            BlendMode::Overlay => {
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let ba = vdupq_laneq_f32::<3>(d);
                    let inv_sa = vsubq_f32(one, sa);
                    let inv_ba = vsubq_f32(one, ba);
                    let base = vfmaq_f32(vmulq_f32(d, inv_sa), s, inv_ba);
                    let both = vmulq_f32(sa, ba);
                    let lo = vmulq_f32(two, vmulq_f32(d, s));
                    let hi = vfmsq_f32(both, two, vmulq_f32(vsubq_f32(ba, d), vsubq_f32(sa, s)));
                    let cond = vcleq_f32(vmulq_f32(two, d), ba);
                    let rgb = vaddq_f32(base, vbslq_f32(cond, lo, hi));
                    let alpha = vsubq_f32(vaddq_f32(sa, ba), both);
                    vcopyq_laneq_f32::<3, 3>(rgb, alpha)
                });
            }
            BlendMode::HardLight => {
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let ba = vdupq_laneq_f32::<3>(d);
                    let inv_sa = vsubq_f32(one, sa);
                    let inv_ba = vsubq_f32(one, ba);
                    let base = vfmaq_f32(vmulq_f32(d, inv_sa), s, inv_ba);
                    let both = vmulq_f32(sa, ba);
                    let lo = vmulq_f32(two, vmulq_f32(d, s));
                    let hi = vfmsq_f32(both, two, vmulq_f32(vsubq_f32(ba, d), vsubq_f32(sa, s)));
                    let cond = vcleq_f32(vmulq_f32(two, s), sa);
                    let rgb = vaddq_f32(base, vbslq_f32(cond, lo, hi));
                    let alpha = vsubq_f32(vaddq_f32(sa, ba), both);
                    vcopyq_laneq_f32::<3, 3>(rgb, alpha)
                });
            }
            BlendMode::ColorDodge => {
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let ba = vdupq_laneq_f32::<3>(d);
                    let inv_sa = vsubq_f32(one, sa);
                    let inv_ba = vsubq_f32(one, ba);
                    let base = vfmaq_f32(vmulq_f32(d, inv_sa), s, inv_ba);
                    let both = vmulq_f32(sa, ba);
                    let denom = vsubq_f32(sa, s);
                    let safe_den = vbslq_f32(vcgtq_f32(denom, zero), denom, one);
                    let quot = vdivq_f32(vmulq_f32(d, vmulq_f32(sa, sa)), safe_den);
                    let mid = vminnmq_f32(quot, both);
                    let mixed = vbslq_f32(vcgeq_f32(s, sa), both, mid);
                    let mixed = vbslq_f32(vcleq_f32(d, zero), zero, mixed);
                    let rgb = vaddq_f32(base, mixed);
                    let alpha = vsubq_f32(vaddq_f32(sa, ba), both);
                    vcopyq_laneq_f32::<3, 3>(rgb, alpha)
                });
            }
            BlendMode::ColorBurn => {
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let ba = vdupq_laneq_f32::<3>(d);
                    let inv_sa = vsubq_f32(one, sa);
                    let inv_ba = vsubq_f32(one, ba);
                    let base = vfmaq_f32(vmulq_f32(d, inv_sa), s, inv_ba);
                    let both = vmulq_f32(sa, ba);
                    let safe_s = vbslq_f32(vcgtq_f32(s, zero), s, one);
                    let quot = vdivq_f32(vmulq_f32(vsubq_f32(ba, d), vmulq_f32(sa, sa)), safe_s);
                    let mid = vsubq_f32(both, vminnmq_f32(quot, both));
                    let mixed = vbslq_f32(vcleq_f32(s, zero), zero, mid);
                    let mixed = vbslq_f32(vcgeq_f32(d, ba), both, mixed);
                    let rgb = vaddq_f32(base, mixed);
                    let alpha = vsubq_f32(vaddq_f32(sa, ba), both);
                    vcopyq_laneq_f32::<3, 3>(rgb, alpha)
                });
            }
            BlendMode::SoftLight => {
                let c16 = vdupq_n_f32(16.0);
                let c12 = vdupq_n_f32(-12.0);
                let c4 = vdupq_n_f32(4.0);
                let q25 = vdupq_n_f32(0.25);
                run_sep!(d, s => {
                    let sa = vdupq_laneq_f32::<3>(s);
                    let ba = vdupq_laneq_f32::<3>(d);
                    let inv_sa = vsubq_f32(one, sa);
                    let inv_ba = vsubq_f32(one, ba);
                    let base = vfmaq_f32(vmulq_f32(d, inv_sa), s, inv_ba);
                    let ba_pos = vcgtq_f32(ba, zero);
                    let safe_ba = vbslq_f32(ba_pos, ba, one);
                    let cb = mask_and(ba_pos, vdivq_f32(d, safe_ba));
                    let two_s = vmulq_f32(two, s);
                    let lo = vfmsq_f32(vmulq_f32(d, sa), vsubq_f32(sa, two_s), vmulq_f32(d, vsubq_f32(one, cb)));
                    let poly = vmulq_f32(vfmaq_f32(c4, vfmaq_f32(c12, c16, cb), cb), cb);
                    let sq = vsqrtq_f32(vmaxnmq_f32(cb, zero));
                    let dd = vbslq_f32(vcleq_f32(cb, q25), poly, sq);
                    let hi = vfmaq_f32(vmulq_f32(d, sa), vsubq_f32(two_s, sa), vfmaq_f32(vnegq_f32(d), dd, ba));
                    let mixed = vbslq_f32(vcleq_f32(two_s, sa), lo, hi);
                    let rgb = vaddq_f32(base, mixed);
                    let alpha = vfmsq_f32(vaddq_f32(sa, ba), sa, ba);
                    vcopyq_laneq_f32::<3, 3>(rgb, alpha)
                });
            }
            BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity => unreachable!(),
        }
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn lum4(r: float32x4_t, g: float32x4_t, b: float32x4_t) -> float32x4_t {
        vfmaq_f32(vfmaq_f32(vmulq_f32(vdupq_n_f32(0.11), b), vdupq_n_f32(0.59), g), vdupq_n_f32(0.3), r)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn set_lum4(
        r: float32x4_t,
        g: float32x4_t,
        b: float32x4_t,
        l: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let d = vsubq_f32(l, lum4(r, g, b));
        let mut r = vaddq_f32(r, d);
        let mut g = vaddq_f32(g, d);
        let mut b = vaddq_f32(b, d);
        let mn = vminnmq_f32(vminnmq_f32(r, g), b);
        let mx = vmaxnmq_f32(vmaxnmq_f32(r, g), b);
        let ln = vsubq_f32(l, mn);
        let m_lo = vandq_u32(vcltq_f32(mn, zero), vcgtq_f32(ln, zero));
        let k_lo = vbslq_f32(m_lo, vdivq_f32(l, vbslq_f32(m_lo, ln, one)), one);
        r = vfmaq_f32(l, vsubq_f32(r, l), k_lo);
        g = vfmaq_f32(l, vsubq_f32(g, l), k_lo);
        b = vfmaq_f32(l, vsubq_f32(b, l), k_lo);

        let xl = vsubq_f32(mx, l);
        let m_hi = vandq_u32(vcgtq_f32(mx, one), vcgtq_f32(xl, zero));
        let k_hi = vbslq_f32(m_hi, vdivq_f32(vsubq_f32(one, l), vbslq_f32(m_hi, xl, one)), one);
        r = vfmaq_f32(l, vsubq_f32(r, l), k_hi);
        g = vfmaq_f32(l, vsubq_f32(g, l), k_hi);
        b = vfmaq_f32(l, vsubq_f32(b, l), k_hi);
        (r, g, b)
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn set_sat4(
        r: float32x4_t,
        g: float32x4_t,
        b: float32x4_t,
        s: float32x4_t,
    ) -> (float32x4_t, float32x4_t, float32x4_t) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let mx = vmaxnmq_f32(vmaxnmq_f32(r, g), b);
        let mn = vminnmq_f32(vminnmq_f32(r, g), b);
        let diff = vsubq_f32(mx, mn);
        let pos = vcgtq_f32(diff, zero);
        let k = mask_and(pos, vdivq_f32(s, vbslq_f32(pos, diff, one)));
        (vmulq_f32(vsubq_f32(r, mn), k), vmulq_f32(vsubq_f32(g, mn), k), vmulq_f32(vsubq_f32(b, mn), k))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    fn sat4(r: float32x4_t, g: float32x4_t, b: float32x4_t) -> float32x4_t {
        vsubq_f32(vmaxnmq_f32(vmaxnmq_f32(r, g), b), vminnmq_f32(vminnmq_f32(r, g), b))
    }

    /// 4-wide SoA NEON compositing for non-separable W3C HSL modes using hardware `ld4`/`st4`.
    #[target_feature(enable = "neon")]
    unsafe fn composite_nonsep(mode: BlendMode, dst: &mut [f32], src: &[f32], opacity: f32, mask: Option<&[f32]>) {
        let n = dst.len() / 4;
        let chunks = n / 4;
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let op_v = vdupq_n_f32(opacity);

        let d_ptr = dst.as_mut_ptr();
        let s_ptr = src.as_ptr();
        for c in 0..chunks {
            let base_px = c * 4;
            let off = base_px * 4;
            unsafe {
                let cov = match mask {
                    Some(m) => {
                        let mv = vminnmq_f32(one, vmaxnmq_f32(zero, vld1q_f32(m.as_ptr().add(base_px))));
                        vmulq_f32(mv, op_v)
                    }
                    None => op_v,
                };
                let dp = vld4q_f32(d_ptr.add(off));
                let sp = vld4q_f32(s_ptr.add(off));
                let (br, bg, bb, ba) = (dp.0, dp.1, dp.2, dp.3);
                let (sr0, sg0, sb0, sa0) = (sp.0, sp.1, sp.2, sp.3);

                let sa = vmulq_f32(sa0, cov);
                let s_pos = vcgtq_f32(sa0, zero);
                let b_pos = vcgtq_f32(ba, zero);
                let safe_sa = vbslq_f32(s_pos, sa0, one);
                let safe_ba = vbslq_f32(b_pos, ba, one);
                let csr = mask_and(s_pos, vdivq_f32(sr0, safe_sa));
                let csg = mask_and(s_pos, vdivq_f32(sg0, safe_sa));
                let csb = mask_and(s_pos, vdivq_f32(sb0, safe_sa));
                let cbr = mask_and(b_pos, vdivq_f32(br, safe_ba));
                let cbg = mask_and(b_pos, vdivq_f32(bg, safe_ba));
                let cbb = mask_and(b_pos, vdivq_f32(bb, safe_ba));

                let (mr, mg, mb) = match mode {
                    BlendMode::Hue => {
                        let (tr, tg, tb) = set_sat4(csr, csg, csb, sat4(cbr, cbg, cbb));
                        set_lum4(tr, tg, tb, lum4(cbr, cbg, cbb))
                    }
                    BlendMode::Saturation => {
                        let (tr, tg, tb) = set_sat4(cbr, cbg, cbb, sat4(csr, csg, csb));
                        set_lum4(tr, tg, tb, lum4(cbr, cbg, cbb))
                    }
                    BlendMode::Color => set_lum4(csr, csg, csb, lum4(cbr, cbg, cbb)),
                    _ => set_lum4(cbr, cbg, cbb, lum4(csr, csg, csb)),
                };

                let inv_sa = vsubq_f32(one, sa);
                let inv_ba = vsubq_f32(one, ba);
                let both = vmulq_f32(sa, ba);
                let sa_inv_ba = vmulq_f32(sa, inv_ba);

                let or = vfmaq_f32(vfmaq_f32(vmulq_f32(br, inv_sa), csr, sa_inv_ba), both, mr);
                let og = vfmaq_f32(vfmaq_f32(vmulq_f32(bg, inv_sa), csg, sa_inv_ba), both, mg);
                let ob = vfmaq_f32(vfmaq_f32(vmulq_f32(bb, inv_sa), csb, sa_inv_ba), both, mb);
                let oa = vsubq_f32(vaddq_f32(sa, ba), both);

                vst4q_f32(d_ptr.add(off), float32x4x4_t(or, og, ob, oa));
            }
        }
        for x in (chunks * 4)..n {
            let cover = match mask {
                Some(m) => opacity * m[x].clamp(0.0, 1.0),
                None => opacity,
            };
            crate::blend::composite_pixel(mode, &mut dst[x * 4..x * 4 + 4], &src[x * 4..x * 4 + 4], cover);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn mix_const_slice(out: &mut [f32], orig: &[f32], t: f32) {
        let n = out.len();
        let tv = vdupq_n_f32(t);
        let o_ptr = out.as_mut_ptr();
        let b_ptr = orig.as_ptr();
        let mut i = 0usize;
        while i + 16 <= n {
            unsafe {
                let o0 = vld1q_f32(o_ptr.add(i));
                let b0 = vld1q_f32(b_ptr.add(i));
                let o1 = vld1q_f32(o_ptr.add(i + 4));
                let b1 = vld1q_f32(b_ptr.add(i + 4));
                let o2 = vld1q_f32(o_ptr.add(i + 8));
                let b2 = vld1q_f32(b_ptr.add(i + 8));
                let o3 = vld1q_f32(o_ptr.add(i + 12));
                let b3 = vld1q_f32(b_ptr.add(i + 12));
                vst1q_f32(o_ptr.add(i), vfmaq_f32(b0, vsubq_f32(o0, b0), tv));
                vst1q_f32(o_ptr.add(i + 4), vfmaq_f32(b1, vsubq_f32(o1, b1), tv));
                vst1q_f32(o_ptr.add(i + 8), vfmaq_f32(b2, vsubq_f32(o2, b2), tv));
                vst1q_f32(o_ptr.add(i + 12), vfmaq_f32(b3, vsubq_f32(o3, b3), tv));
            }
            i += 16;
        }
        while i + 4 <= n {
            unsafe {
                let o0 = vld1q_f32(o_ptr.add(i));
                let b0 = vld1q_f32(b_ptr.add(i));
                vst1q_f32(o_ptr.add(i), vfmaq_f32(b0, vsubq_f32(o0, b0), tv));
            }
            i += 4;
        }
        while i < n {
            out[i] = (out[i] - orig[i]).mul_add(t, orig[i]);
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn mix_rgba_mask_row(out: &mut [f32], orig: &[f32], mask: &[f32], amount: f32) {
        let n = mask.len();
        let pairs = n / 2;
        let o_ptr = out.as_mut_ptr();
        let b_ptr = orig.as_ptr();
        let m_ptr = mask.as_ptr();
        for p in 0..pairs {
            let off = p * 8;
            unsafe {
                let t0 = vdupq_n_f32((*m_ptr.add(p * 2)).clamp(0.0, 1.0) * amount);
                let t1 = vdupq_n_f32((*m_ptr.add(p * 2 + 1)).clamp(0.0, 1.0) * amount);
                let o0 = vld1q_f32(o_ptr.add(off));
                let b0 = vld1q_f32(b_ptr.add(off));
                let o1 = vld1q_f32(o_ptr.add(off + 4));
                let b1 = vld1q_f32(b_ptr.add(off + 4));
                vst1q_f32(o_ptr.add(off), vfmaq_f32(b0, vsubq_f32(o0, b0), t0));
                vst1q_f32(o_ptr.add(off + 4), vfmaq_f32(b1, vsubq_f32(o1, b1), t1));
            }
        }
        if n & 1 != 0 {
            let x = n - 1;
            let off = x * 4;
            unsafe {
                let t0 = vdupq_n_f32((*m_ptr.add(x)).clamp(0.0, 1.0) * amount);
                let o0 = vld1q_f32(o_ptr.add(off));
                let b0 = vld1q_f32(b_ptr.add(off));
                vst1q_f32(o_ptr.add(off), vfmaq_f32(b0, vsubq_f32(o0, b0), t0));
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn rgba_f32_to_u8_row(src: &[f32], dst: &mut [u8], premultiplied: bool) {
        let n = src.len();
        let s_ptr = src.as_ptr();
        let d_ptr = dst.as_mut_ptr();
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let k255 = vdupq_n_f32(255.0);
        let half = vdupq_n_f32(0.5);
        let z8 = vdupq_n_u8(0);
        let alpha_mask: uint32x4_t = vld1q_u32([0u32, 0, 0, u32::MAX].as_ptr());
        let mut i = 0usize;

        while i + 16 <= n {
            unsafe {
                let v0 = vld1q_f32(s_ptr.add(i));
                let v1 = vld1q_f32(s_ptr.add(i + 4));
                let v2 = vld1q_f32(s_ptr.add(i + 8));
                let v3 = vld1q_f32(s_ptr.add(i + 12));
                let bits = vorrq_u32(
                    vorrq_u32(vreinterpretq_u32_f32(v0), vreinterpretq_u32_f32(v1)),
                    vorrq_u32(vreinterpretq_u32_f32(v2), vreinterpretq_u32_f32(v3)),
                );
                if vmaxvq_u32(bits) == 0 {
                    vst1q_u8(d_ptr.add(i), z8);
                    i += 16;
                    continue;
                }
                let prep = |v: float32x4_t| -> uint32x4_t {
                    let u = if premultiplied {
                        v
                    } else {
                        let a = vdupq_laneq_f32::<3>(v);
                        let pos = vcgtq_f32(a, zero);
                        let need_div = vandq_u32(pos, vcltq_f32(a, one));
                        let safe_a = vbslq_f32(need_div, a, one);
                        let div = vdivq_f32(v, safe_a);
                        let keep_a = vbslq_f32(alpha_mask, v, div);
                        mask_and(pos, keep_a)
                    };
                    // Clean NaN to 0 via comparison against 0.
                    let clamped = vminq_f32(vmaxq_f32(mask_and(vcgtq_f32(u, zero), u), zero), one);
                    vcvtq_u32_f32(vfmaq_f32(half, clamped, k255))
                };
                let q0 = vqmovn_u32(prep(v0));
                let q1 = vqmovn_u32(prep(v1));
                let q2 = vqmovn_u32(prep(v2));
                let q3 = vqmovn_u32(prep(v3));
                let lo = vqmovn_u16(vcombine_u16(q0, q1));
                let hi = vqmovn_u16(vcombine_u16(q2, q3));
                vst1q_u8(d_ptr.add(i), vcombine_u8(lo, hi));
            }
            i += 16;
        }
        if i < n {
            rgba_f32_to_u8_row_scalar(&src[i..], &mut dst[i..], premultiplied);
        }
    }

    #[target_feature(enable = "neon")]
    pub(super) unsafe fn rgba_f32_to_u8_and_clear_row(src: &mut [f32], dst: &mut [u8], premultiplied: bool) {
        let n = src.len();
        let s_ptr = src.as_mut_ptr();
        let d_ptr = dst.as_mut_ptr();
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let k255 = vdupq_n_f32(255.0);
        let half = vdupq_n_f32(0.5);
        let z8 = vdupq_n_u8(0);
        let alpha_mask: uint32x4_t = vld1q_u32([0u32, 0, 0, u32::MAX].as_ptr());
        let mut i = 0usize;

        while i + 16 <= n {
            unsafe {
                let v0 = vld1q_f32(s_ptr.add(i));
                let v1 = vld1q_f32(s_ptr.add(i + 4));
                let v2 = vld1q_f32(s_ptr.add(i + 8));
                let v3 = vld1q_f32(s_ptr.add(i + 12));
                let bits = vorrq_u32(
                    vorrq_u32(vreinterpretq_u32_f32(v0), vreinterpretq_u32_f32(v1)),
                    vorrq_u32(vreinterpretq_u32_f32(v2), vreinterpretq_u32_f32(v3)),
                );
                if vmaxvq_u32(bits) == 0 {
                    vst1q_u8(d_ptr.add(i), z8);
                    i += 16;
                    continue;
                }
                let prep = |v: float32x4_t| -> uint32x4_t {
                    let u = if premultiplied {
                        v
                    } else {
                        let a = vdupq_laneq_f32::<3>(v);
                        let pos = vcgtq_f32(a, zero);
                        let need_div = vandq_u32(pos, vcltq_f32(a, one));
                        let safe_a = vbslq_f32(need_div, a, one);
                        let div = vdivq_f32(v, safe_a);
                        let keep_a = vbslq_f32(alpha_mask, v, div);
                        mask_and(pos, keep_a)
                    };
                    let clamped = vminq_f32(vmaxq_f32(mask_and(vcgtq_f32(u, zero), u), zero), one);
                    vcvtq_u32_f32(vfmaq_f32(half, clamped, k255))
                };
                let q0 = vqmovn_u32(prep(v0));
                let q1 = vqmovn_u32(prep(v1));
                let q2 = vqmovn_u32(prep(v2));
                let q3 = vqmovn_u32(prep(v3));
                let lo = vqmovn_u16(vcombine_u16(q0, q1));
                let hi = vqmovn_u16(vcombine_u16(q2, q3));
                vst1q_u8(d_ptr.add(i), vcombine_u8(lo, hi));
                vst1q_f32(s_ptr.add(i), zero);
                vst1q_f32(s_ptr.add(i + 4), zero);
                vst1q_f32(s_ptr.add(i + 8), zero);
                vst1q_f32(s_ptr.add(i + 12), zero);
            }
            i += 16;
        }
        if i < n {
            rgba_f32_to_u8_and_clear_row_scalar(&mut src[i..], &mut dst[i..], premultiplied);
        }
    }
}

#[cfg(all(test, target_arch = "aarch64"))]
mod neon_tests {
    use super::*;
    use crate::blend::BlendMode;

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
        for n in [1, 3, 4, 7, 8, 9, 63, 64, 257] {
            let src = pixels(n, n as u64);
            let (mut a, mut b) = (src.clone(), src.clone());
            unsafe { neon::to_linear_premul(&mut a) };
            to_linear_premul_scalar(&mut b);
            close(&a, &b, 2e-6, "to_linear");
            let (mut a, mut b) = (src.clone(), src.clone());
            unsafe { neon::to_srgb_premul(&mut a) };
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
        let half = [0.4f32, 0.2, 0.08, 0.02];
        let rad = half.len() - 1;
        for n in [1usize, 3, 4, 5, 8, 13, 64] {
            let padded = pixels(n + 2 * rad, 3);
            let (mut a, mut b) = (vec![0.0; n * 4], vec![0.0; n * 4]);
            unsafe { neon::convolve_sym_h4(&padded, &mut a, n, &half) };
            convolve_sym_h_scalar::<4>(&padded, &mut b, n, &half);
            close(&a, &b, 1e-6, "convolve_h4");
            let padded1: Vec<f32> = padded.iter().step_by(4).copied().collect();
            let (mut a, mut b) = (vec![0.0; n], vec![0.0; n]);
            unsafe { neon::convolve_sym_h1(&padded1, &mut a, n, &half) };
            convolve_sym_h_scalar::<1>(&padded1, &mut b, n, &half);
            close(&a, &b, 1e-6, "convolve_h1");
            let sf = n * 4;
            let rows = pixels((2 * rad + 1) * n, 5);
            let (mut a, mut b) = (vec![0.0; sf], vec![0.0; sf]);
            unsafe { neon::convolve_sym_v_row(&rows, sf, rad, &mut a, &half) };
            convolve_sym_v_row_scalar(&rows, sf, rad, &mut b, &half);
            close(&a, &b, 1e-6, "convolve_v");
        }
    }

    #[test]
    fn resampling_matches_scalar() {
        let weights = [-0.05f32, 0.3, 0.55, 0.25, -0.05];
        for n in [1usize, 3, 4, 8, 21] {
            let src = pixels(n * weights.len(), 9);
            let rl = n * 4;
            let (mut a, mut b) = (vec![0.0; rl], vec![0.0; rl]);
            unsafe { neon::resample_v_row(&src, rl, 0, &weights, &mut a) };
            resample_v_row_scalar(&src, rl, 0, &weights, &mut b);
            close(&a, &b, 1e-6, "resample_v");
            let row = pixels(n + weights.len(), 10);
            let start: Vec<usize> = (0..n).collect();
            let wts: Vec<f32> = (0..n).flat_map(|_| weights).collect();
            let (mut a, mut b) = (vec![0.0; rl], vec![0.0; rl]);
            unsafe { neon::resample_h4_row(&row, &mut a, &start, &wts, weights.len()) };
            resample_h4_row_scalar(&row, &mut b, &start, &wts, weights.len());
            close(&a, &b, 1e-6, "resample_h4");
        }
    }

    #[test]
    fn blend_modes_match_scalar() {
        for (name, mode) in BlendMode::ALL {
            for n in [1usize, 2, 3, 4, 8, 17, 64] {
                let dst = pixels(n, 21 + n as u64);
                let src = pixels(n, 77 + n as u64);
                let mask: Vec<f32> = (0..n).map(|i| [0.0, 1.0, 0.3, 1.4, -0.2][i % 5]).collect();
                for (opacity, m) in [(1.0, None), (0.6, None), (1.0, Some(&mask[..])), (0.5, Some(&mask[..]))] {
                    let (mut a, mut b) = (dst.clone(), dst.clone());
                    unsafe { neon::composite_row(mode, &mut a, &src, opacity, m) };
                    composite_row_scalar(mode, &mut b, &src, opacity, m);
                    close(&a, &b, 2e-5, &format!("blend {name} n={n} opacity={opacity} mask={}", m.is_some()));
                }
            }
        }
    }

    #[test]
    fn mixing_matches_scalar() {
        for n in [1usize, 3, 4, 8, 33] {
            let out = pixels(n, 1);
            let orig = pixels(n, 2);
            let (mut a, mut b) = (out.clone(), out.clone());
            unsafe { neon::mix_const_slice(&mut a, &orig, 0.37) };
            mix_const_slice_scalar(&mut b, &orig, 0.37);
            close(&a, &b, 1e-6, "mix_const");
            let mask: Vec<f32> = (0..n).map(|i| (i as f32 * 0.31) % 1.3 - 0.1).collect();
            let (mut a, mut b) = (out.clone(), out.clone());
            unsafe { neon::mix_rgba_mask_row(&mut a, &orig, &mask, 0.8) };
            mix_rgba_mask_row_scalar(&mut b, &orig, &mask, 0.8);
            close(&a, &b, 1e-6, "mix_mask");
        }
    }

    #[test]
    fn normals_match_scalar() {
        for w in [3usize, 5, 9, 10, 40] {
            let rows: Vec<Vec<f32>> = (0..3).map(|k| pixels(w, 40 + k).iter().step_by(4).copied().collect()).collect();
            let (mut a, mut b) = (vec![[0.0f32; 3]; w], vec![[0.0f32; 3]; w]);
            unsafe { neon::sobel_normals_interior(&rows[0], &rows[1], &rows[2], &mut a, 2.0, 1.5) };
            sobel_normals_interior_scalar(&rows[0], &rows[1], &rows[2], &mut b, 2.0, 1.5);
            close(&a.concat(), &b.concat(), 1e-6, "normals");
        }
    }

    #[test]
    fn rgba_f32_to_u8_matches_scalar() {
        for n in [1usize, 2, 3, 4, 5, 7, 8, 9, 17, 64] {
            let mut src = pixels(n, 101 + n as u64);
            if n >= 8 {
                for v in &mut src[16..32] {
                    *v = 0.0;
                }
            }
            for premul in [false, true] {
                let (mut a, mut b) = (vec![0u8; n * 4], vec![0u8; n * 4]);
                unsafe { neon::rgba_f32_to_u8_row(&src, &mut a, premul) };
                rgba_f32_to_u8_row_scalar(&src, &mut b, premul);
                for (idx, (&x, &y)) in a.iter().zip(&b).enumerate() {
                    assert!(x.abs_diff(y) <= 1, "rgba_f32_to_u8 premul={premul} n={n} idx={idx}: neon={x} scalar={y}");
                }
            }
        }
    }
}
