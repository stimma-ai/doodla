//! Runtime-dispatched SIMD helpers for filters.
//!
//! On `x86_64` CPUs with AVX2 and FMA, kernels process 8 pixels at a time in
//! structure-of-arrays (SoA) registers; other targets and tail pixels fall back
//! cleanly to scalar code. All routines are deterministic and produce identical
//! results regardless of thread count.

static FORCE_SCALAR: std::sync::atomic::AtomicBool = std::sync::atomic::AtomicBool::new(false);

/// Makes [`has_avx2_fma`] report `false`, so tests can check every vector path
/// against its scalar twin.
#[doc(hidden)]
pub fn force_scalar(on: bool) {
    FORCE_SCALAR.store(on, std::sync::atomic::Ordering::SeqCst);
}

/// Returns `true` when AVX2 + FMA instructions are available at runtime.
#[inline]
pub fn has_avx2_fma() -> bool {
    #[cfg(target_arch = "x86_64")]
    {
        !FORCE_SCALAR.load(std::sync::atomic::Ordering::Relaxed)
            && std::arch::is_x86_feature_detected!("avx2")
            && std::arch::is_x86_feature_detected!("fma")
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        false
    }
}

/// AVX2 + FMA 8-wide primitives.
#[cfg(target_arch = "x86_64")]
pub mod avx2 {
    use doodla_core::color::{linear_to_srgb, srgb_to_linear};
    use std::arch::x86_64::*;

    /// Deinterleaves 8 RGBA pixels (32 floats) into SoA `(r, g, b, a)` registers.
    ///
    /// # Safety
    /// Caller must ensure `ptr` is valid for reading 32 `f32` values and AVX2 is enabled.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn load_rgba8(ptr: *const f32) -> (__m256, __m256, __m256, __m256) {
        unsafe {
            // Load 8 pixels across four 256-bit vectors:
            // v0 = [r0 g0 b0 a0 | r1 g1 b1 a1]
            // v1 = [r2 g2 b2 a2 | r3 g3 b3 a3]
            // v2 = [r4 g4 b4 a4 | r5 g5 b5 a5]
            // v3 = [r6 g6 b6 a6 | r7 g7 b7 a7]
            let v0 = _mm256_loadu_ps(ptr);
            let v1 = _mm256_loadu_ps(ptr.add(8));
            let v2 = _mm256_loadu_ps(ptr.add(16));
            let v3 = _mm256_loadu_ps(ptr.add(24));

            // Reorder lanes so each 128-bit half holds pixels (0,1,4,5) and (2,3,6,7)
            // -> after transpose we get [0,1,2,3 | 4,5,6,7] directly!
            let p0 = _mm256_permute2f128_ps(v0, v2, 0x20); // [px0 | px4]
            let p1 = _mm256_permute2f128_ps(v0, v2, 0x31); // [px1 | px5]
            let p2 = _mm256_permute2f128_ps(v1, v3, 0x20); // [px2 | px6]
            let p3 = _mm256_permute2f128_ps(v1, v3, 0x31); // [px3 | px7]

            let t0 = _mm256_unpacklo_ps(p0, p1); // [r0 r1 g0 g1 | r4 r5 g4 g5]
            let t1 = _mm256_unpackhi_ps(p0, p1); // [b0 b1 a0 a1 | b4 b5 a4 a5]
            let t2 = _mm256_unpacklo_ps(p2, p3); // [r2 r3 g2 g3 | r6 r7 g6 g7]
            let t3 = _mm256_unpackhi_ps(p2, p3); // [b2 b3 a2 a3 | b6 b7 a6 a7]

            let r = _mm256_shuffle_ps(t0, t2, 0x44); // [r0 r1 r2 r3 | r4 r5 r6 r7]
            let g = _mm256_shuffle_ps(t0, t2, 0xEE); // [g0 g1 g2 g3 | g4 g5 g6 g7]
            let b = _mm256_shuffle_ps(t1, t3, 0x44); // [b0 b1 b2 b3 | b4 b5 b6 b7]
            let a = _mm256_shuffle_ps(t1, t3, 0xEE); // [a0 a1 a2 a3 | a4 a5 a6 a7]
            (r, g, b, a)
        }
    }

    /// Interleaves SoA `(r, g, b, a)` registers back into 8 RGBA pixels (32 floats).
    ///
    /// # Safety
    /// Caller must ensure `ptr` is valid for writing 32 `f32` values and AVX2 is enabled.
    #[target_feature(enable = "avx2")]
    #[inline]
    pub unsafe fn store_rgba8(ptr: *mut f32, r: __m256, g: __m256, b: __m256, a: __m256) {
        unsafe {
            let rg0 = _mm256_unpacklo_ps(r, g); // [r0 g0 r1 g1 | r4 g4 r5 g5]
            let rg1 = _mm256_unpackhi_ps(r, g); // [r2 g2 r3 g3 | r6 g6 r7 g7]
            let ba0 = _mm256_unpacklo_ps(b, a); // [b0 a0 b1 a1 | b4 a4 b5 a5]
            let ba1 = _mm256_unpackhi_ps(b, a); // [b2 a2 b3 a3 | b6 a6 b7 a7]

            let p0 = _mm256_shuffle_ps(rg0, ba0, 0x44); // [px0 | px4]
            let p1 = _mm256_shuffle_ps(rg0, ba0, 0xEE); // [px1 | px5]
            let p2 = _mm256_shuffle_ps(rg1, ba1, 0x44); // [px2 | px6]
            let p3 = _mm256_shuffle_ps(rg1, ba1, 0xEE); // [px3 | px7]

            let v0 = _mm256_permute2f128_ps(p0, p1, 0x20); // [px0 | px1]
            let v1 = _mm256_permute2f128_ps(p2, p3, 0x20); // [px2 | px3]
            let v2 = _mm256_permute2f128_ps(p0, p1, 0x31); // [px4 | px5]
            let v3 = _mm256_permute2f128_ps(p2, p3, 0x31); // [px6 | px7]

            _mm256_storeu_ps(ptr, v0);
            _mm256_storeu_ps(ptr.add(8), v1);
            _mm256_storeu_ps(ptr.add(16), v2);
            _mm256_storeu_ps(ptr.add(24), v3);
        }
    }

    /// Cubic smoothstep `smoothstep(a, b, x)` for 8 lanes.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn smoothstep8(a: __m256, b: __m256, x: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let inv = _mm256_div_ps(one, _mm256_sub_ps(b, a));
        let t = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_mul_ps(_mm256_sub_ps(x, a), inv)));
        let t2 = _mm256_mul_ps(t, t);
        _mm256_mul_ps(t2, _mm256_fnmadd_ps(_mm256_set1_ps(2.0), t, _mm256_set1_ps(3.0)))
    }

    /// Exact sRGB decode on `[0, 1]` via degree-8 minimax polynomial (max error 2.9e-6,
    /// pinned at 0 and 1), with exact scalar fallback for any lane outside `[0, 1]`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn srgb_to_linear8(x: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let out_of_range = _mm256_or_ps(_mm256_cmp_ps(x, zero, _CMP_LT_OQ), _mm256_cmp_ps(x, one, _CMP_GT_OQ));
        let lin_lo = _mm256_mul_ps(x, _mm256_set1_ps(1.0 / 12.92));
        // Horner evaluation of degree-8 polynomial for ((x + 0.055)/1.055)^2.4 on [0.04045, 1.0].
        let mut p = _mm256_set1_ps(-0.065_135_67);
        p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.324_178_4));
        p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(-0.707_908_4));
        p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.915_485_86));
        p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(-0.843_380_6));
        p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.853_494));
        p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.487_294_32));
        p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.035_110_26));
        p = _mm256_fmadd_ps(p, x, _mm256_set1_ps(0.000_861_83));
        let hi_mask = _mm256_cmp_ps(x, _mm256_set1_ps(0.04045), _CMP_GT_OQ);
        let res = _mm256_blendv_ps(lin_lo, p, hi_mask);
        let mask = _mm256_movemask_ps(out_of_range);
        if mask == 0 {
            return res;
        }
        let mut xv = [0.0f32; 8];
        let mut rv = [0.0f32; 8];
        unsafe {
            _mm256_storeu_ps(xv.as_mut_ptr(), x);
            _mm256_storeu_ps(rv.as_mut_ptr(), res);
            for i in 0..8 {
                if (mask & (1 << i)) != 0 {
                    rv[i] = srgb_to_linear(xv[i]);
                }
            }
            _mm256_loadu_ps(rv.as_ptr())
        }
    }

    /// Exact sRGB encode on `[0, 1]` via degree-8 minimax polynomial in `x^(1/4)`
    /// (max error 4.1e-7, pinned at 0 and 1), with exact scalar fallback outside `[0, 1]`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn linear_to_srgb8(x: __m256) -> __m256 {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let out_of_range = _mm256_or_ps(_mm256_cmp_ps(x, zero, _CMP_LT_OQ), _mm256_cmp_ps(x, one, _CMP_GT_OQ));
        let xc = _mm256_max_ps(x, zero);
        let lin_lo = _mm256_mul_ps(xc, _mm256_set1_ps(12.92));
        let t = _mm256_sqrt_ps(_mm256_sqrt_ps(xc));
        let mut p = _mm256_set1_ps(0.083_359_581);
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.482_140_24));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.234_933_4));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.861_567_3));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.876_266_5));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-1.441_122_2));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(1.534_89));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(0.113_211_505));
        p = _mm256_fmadd_ps(p, t, _mm256_set1_ps(-0.057_831_408));
        let hi_mask = _mm256_cmp_ps(xc, _mm256_set1_ps(0.003_130_8), _CMP_GT_OQ);
        let res = _mm256_blendv_ps(lin_lo, p, hi_mask);
        let mask = _mm256_movemask_ps(out_of_range);
        if mask == 0 {
            return res;
        }
        let mut xv = [0.0f32; 8];
        let mut rv = [0.0f32; 8];
        unsafe {
            _mm256_storeu_ps(xv.as_mut_ptr(), x);
            _mm256_storeu_ps(rv.as_mut_ptr(), res);
            for i in 0..8 {
                if (mask & (1 << i)) != 0 {
                    rv[i] = linear_to_srgb(xv[i]);
                }
            }
            _mm256_loadu_ps(rv.as_ptr())
        }
    }

    /// Cube root of 8 floats via bit-level initial guess + 2 Halley steps (rel err ~1e-7).
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn cbrt8(x: __m256) -> __m256 {
        let sign_bit = _mm256_set1_ps(-0.0);
        let sign = _mm256_and_ps(x, sign_bit);
        let a = _mm256_andnot_ps(sign_bit, x);
        let is_zero = _mm256_cmp_ps(a, _mm256_setzero_ps(), _CMP_EQ_OQ);
        // Divide unsigned 32-bit representation by 3 via 64-bit magic multiply (0x55555556).
        let ai = _mm256_castps_si256(a);
        let magic = _mm256_set1_epi32(0x5555_5556u32 as i32);
        let lo = _mm256_srli_epi64(_mm256_mul_epu32(ai, magic), 32);
        let hi = _mm256_mul_epu32(_mm256_srli_epi64(ai, 32), magic);
        let div3 = _mm256_blend_epi32(lo, hi, 0b1010_1010);
        let yi = _mm256_add_epi32(div3, _mm256_set1_epi32(709_921_077));
        let mut y = _mm256_castsi256_ps(yi);
        let two = _mm256_set1_ps(2.0);
        for _ in 0..2 {
            let y3 = _mm256_mul_ps(_mm256_mul_ps(y, y), y);
            let num = _mm256_fmadd_ps(two, a, y3);
            let den = _mm256_fmadd_ps(two, y3, a);
            y = _mm256_mul_ps(y, _mm256_div_ps(num, den));
        }
        let signed = _mm256_or_ps(y, sign);
        _mm256_andnot_ps(is_zero, signed)
    }

    /// `exp(-x)` for `x >= 0` on 8 lanes (relative error ~1e-5).
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn exp_neg8(x: __m256) -> __m256 {
        let clamped = _mm256_min_ps(x, _mm256_set1_ps(88.0));
        let t = _mm256_mul_ps(clamped, _mm256_set1_ps(-std::f32::consts::LOG2_E));
        let i = _mm256_round_ps(t, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let f = _mm256_sub_ps(t, i);
        let mut p = _mm256_set1_ps(0.001_339_53);
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.009_670_77));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.055_503_41));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.240_222_12));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(std::f32::consts::LN_2));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0));
        let exp_i =
            _mm256_max_epi32(_mm256_add_epi32(_mm256_cvtps_epi32(i), _mm256_set1_epi32(127)), _mm256_setzero_si256());
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(exp_i, 23));
        let res = _mm256_mul_ps(p, pow2);
        let huge = _mm256_cmp_ps(x, _mm256_set1_ps(80.0), _CMP_GT_OQ);
        _mm256_andnot_ps(huge, res)
    }

    /// `2^x` for 8 floats (relative error < 1e-6).
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn exp2_8(x: __m256) -> __m256 {
        let clamped = _mm256_max_ps(_mm256_min_ps(x, _mm256_set1_ps(126.0)), _mm256_set1_ps(-126.0));
        let i = _mm256_round_ps(clamped, _MM_FROUND_TO_NEAREST_INT | _MM_FROUND_NO_EXC);
        let f = _mm256_sub_ps(clamped, i);
        let mut p = _mm256_set1_ps(0.001_339_53);
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.009_670_77));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.055_503_41));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(0.240_222_12));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(std::f32::consts::LN_2));
        p = _mm256_fmadd_ps(p, f, _mm256_set1_ps(1.0));
        let exp_i = _mm256_add_epi32(_mm256_cvtps_epi32(i), _mm256_set1_epi32(127));
        let pow2 = _mm256_castsi256_ps(_mm256_slli_epi32(exp_i, 23));
        _mm256_mul_ps(p, pow2)
    }

    /// `log2(x)` for positive 8 floats (max error ~5e-6).
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn log2_8(x: __m256) -> __m256 {
        let xi = _mm256_castps_si256(x);
        let exp_i = _mm256_sub_epi32(_mm256_srli_epi32(xi, 23), _mm256_set1_epi32(127));
        let e = _mm256_cvtepi32_ps(exp_i);
        let mant_i =
            _mm256_or_si256(_mm256_and_si256(xi, _mm256_set1_epi32(0x007f_ffff)), _mm256_set1_epi32(0x3f80_0000));
        let u = _mm256_sub_ps(_mm256_castsi256_ps(mant_i), _mm256_set1_ps(1.0));
        let mut p = _mm256_set1_ps(-0.024_826_4);
        p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(0.117_908_72));
        p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-0.272_358_79));
        p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(0.453_860_4));
        p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(-0.716_988_3));
        p = _mm256_fmadd_ps(p, u, _mm256_set1_ps(1.442_395_7));
        _mm256_fmadd_ps(p, u, e)
    }

    /// `cos(2 * pi * u)` for `u` in `[0, 1]` on 8 lanes (max error ~2e-5).
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn cos_tau8(u: __m256) -> __m256 {
        // Fold u in [0, 1] -> t in [-0.25, 0.25] with sign flip when |u - 0.5| < 0.25.
        let half = _mm256_set1_ps(0.5);
        let q = _mm256_set1_ps(0.25);
        let one = _mm256_set1_ps(1.0);
        let sign_bit = _mm256_set1_ps(-0.0);
        // Distance to nearest of {0, 1}: d in [0, 0.5]
        let d = _mm256_min_ps(u, _mm256_sub_ps(one, u));
        // If d > 0.25, mirror around 0.5 -> d2 = 0.5 - d in [0, 0.25], flip sign.
        let flip = _mm256_cmp_ps(d, q, _CMP_GT_OQ);
        let d2 = _mm256_blendv_ps(d, _mm256_sub_ps(half, d), flip);
        let x = _mm256_mul_ps(d2, _mm256_set1_ps(std::f32::consts::TAU));
        let x2 = _mm256_mul_ps(x, x);
        // Degree-6 minimax for cos(x) on [0, pi/2].
        let mut p = _mm256_set1_ps(-0.001_360_67);
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(0.041_655_68));
        p = _mm256_fmadd_ps(p, x2, _mm256_set1_ps(-0.499_996_5));
        p = _mm256_fmadd_ps(p, x2, one);
        _mm256_xor_ps(p, _mm256_and_ps(flip, sign_bit))
    }

    /// Vectorized Box-Muller normal transform from 8 hashes matching `grain::normal`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn normal8(hashes: [u64; 8]) -> __m256 {
        let mut u1 = [0.0f32; 8];
        let mut u2 = [0.0f32; 8];
        let scale = 1.0 / (1u64 << 24) as f32;
        for i in 0..8 {
            let h = hashes[i];
            u1[i] = ((h >> 40) as f32 + 0.5) * scale;
            u2[i] = ((h & 0xff_ffff) as f32) * scale;
        }
        unsafe {
            let v1 = _mm256_loadu_ps(u1.as_ptr());
            let v2 = _mm256_loadu_ps(u2.as_ptr());
            let neg2_ln2 = _mm256_set1_ps(-2.0 * std::f32::consts::LN_2);
            let r = _mm256_sqrt_ps(_mm256_max_ps(_mm256_setzero_ps(), _mm256_mul_ps(neg2_ln2, log2_8(v1))));
            _mm256_mul_ps(r, cos_tau8(v2))
        }
    }

    /// Encoded straight sRGB `(r, g, b)` to OKLab `(l, a, b)` for 8 pixels.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn to_oklab8(r: __m256, g: __m256, b: __m256) -> (__m256, __m256, __m256) {
        unsafe {
            let rl = srgb_to_linear8(r);
            let gl = srgb_to_linear8(g);
            let bl = srgb_to_linear8(b);

            let l = cbrt8(_mm256_fmadd_ps(
                _mm256_set1_ps(0.412_221_46),
                rl,
                _mm256_fmadd_ps(_mm256_set1_ps(0.536_332_55), gl, _mm256_mul_ps(_mm256_set1_ps(0.051_445_995), bl)),
            ));
            let m = cbrt8(_mm256_fmadd_ps(
                _mm256_set1_ps(0.211_903_5),
                rl,
                _mm256_fmadd_ps(_mm256_set1_ps(0.680_699_5), gl, _mm256_mul_ps(_mm256_set1_ps(0.107_396_96), bl)),
            ));
            let s = cbrt8(_mm256_fmadd_ps(
                _mm256_set1_ps(0.088_302_46),
                rl,
                _mm256_fmadd_ps(_mm256_set1_ps(0.281_718_85), gl, _mm256_mul_ps(_mm256_set1_ps(0.629_978_7), bl)),
            ));

            let ol = _mm256_fmadd_ps(
                _mm256_set1_ps(0.210_454_26),
                l,
                _mm256_fmadd_ps(_mm256_set1_ps(0.793_617_8), m, _mm256_mul_ps(_mm256_set1_ps(-0.004_072_047), s)),
            );
            let oa = _mm256_fmadd_ps(
                _mm256_set1_ps(1.977_998_5),
                l,
                _mm256_fmadd_ps(_mm256_set1_ps(-2.428_592_2), m, _mm256_mul_ps(_mm256_set1_ps(0.450_593_7), s)),
            );
            let ob = _mm256_fmadd_ps(
                _mm256_set1_ps(0.025_904_037),
                l,
                _mm256_fmadd_ps(_mm256_set1_ps(0.782_771_77), m, _mm256_mul_ps(_mm256_set1_ps(-0.808_675_77), s)),
            );
            (ol, oa, ob)
        }
    }

    /// OKLab `(l, a, b)` to linear sRGB `(r, g, b)` for 8 pixels.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn oklab_to_linear8(ol: __m256, oa: __m256, ob: __m256) -> (__m256, __m256, __m256) {
        let l =
            _mm256_fmadd_ps(_mm256_set1_ps(0.396_337_78), oa, _mm256_fmadd_ps(_mm256_set1_ps(0.215_803_76), ob, ol));
        let m =
            _mm256_fmadd_ps(_mm256_set1_ps(-0.105_561_346), oa, _mm256_fmadd_ps(_mm256_set1_ps(-0.063_854_17), ob, ol));
        let s =
            _mm256_fmadd_ps(_mm256_set1_ps(-0.089_484_18), oa, _mm256_fmadd_ps(_mm256_set1_ps(-1.291_485_5), ob, ol));

        let l3 = _mm256_mul_ps(_mm256_mul_ps(l, l), l);
        let m3 = _mm256_mul_ps(_mm256_mul_ps(m, m), m);
        let s3 = _mm256_mul_ps(_mm256_mul_ps(s, s), s);

        let r = _mm256_fmadd_ps(
            _mm256_set1_ps(4.076_741_7),
            l3,
            _mm256_fmadd_ps(_mm256_set1_ps(-3.307_711_6), m3, _mm256_mul_ps(_mm256_set1_ps(0.230_969_94), s3)),
        );
        let g = _mm256_fmadd_ps(
            _mm256_set1_ps(-1.268_438),
            l3,
            _mm256_fmadd_ps(_mm256_set1_ps(2.609_757_4), m3, _mm256_mul_ps(_mm256_set1_ps(-0.341_319_38), s3)),
        );
        let b = _mm256_fmadd_ps(
            _mm256_set1_ps(-0.004_196_086_3),
            l3,
            _mm256_fmadd_ps(_mm256_set1_ps(-0.703_418_6), m3, _mm256_mul_ps(_mm256_set1_ps(1.707_614_7), s3)),
        );
        (r, g, b)
    }

    /// OKLab `(l, a, b)` to encoded sRGB, pulling out-of-gamut colors along constant
    /// lightness and hue. Fast path when all 8 lanes are in gamut.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn from_oklab_gamut8(ol: __m256, oa: __m256, ob: __m256) -> (__m256, __m256, __m256) {
        unsafe {
            let (rl, gl, bl) = oklab_to_linear8(ol, oa, ob);
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let lo = _mm256_set1_ps(-2e-3);
            let hi = _mm256_set1_ps(1.002);
            let mn = _mm256_min_ps(rl, _mm256_min_ps(gl, bl));
            let mx = _mm256_max_ps(rl, _mm256_max_ps(gl, bl));
            let oob = _mm256_or_ps(_mm256_cmp_ps(mn, lo, _CMP_LT_OQ), _mm256_cmp_ps(mx, hi, _CMP_GT_OQ));
            let in_l = _mm256_and_ps(_mm256_cmp_ps(ol, zero, _CMP_GE_OQ), _mm256_cmp_ps(ol, one, _CMP_LE_OQ));
            let rl_c = _mm256_blendv_ps(rl, _mm256_min_ps(one, _mm256_max_ps(zero, rl)), in_l);
            let gl_c = _mm256_blendv_ps(gl, _mm256_min_ps(one, _mm256_max_ps(zero, gl)), in_l);
            let bl_c = _mm256_blendv_ps(bl, _mm256_min_ps(one, _mm256_max_ps(zero, bl)), in_l);
            let need_clamp_mask = _mm256_and_ps(oob, in_l);
            let need_clamp = _mm256_movemask_ps(need_clamp_mask);
            if need_clamp == 0 {
                return (linear_to_srgb8(rl_c), linear_to_srgb8(gl_c), linear_to_srgb8(bl_c));
            }
            let half = _mm256_set1_ps(0.5);
            let mut lo_s = zero;
            let mut hi_s = one;
            for _ in 0..10 {
                let mid = _mm256_mul_ps(_mm256_add_ps(lo_s, hi_s), half);
                let (tr, tg, tb) = oklab_to_linear8(ol, _mm256_mul_ps(oa, mid), _mm256_mul_ps(ob, mid));
                let tmn = _mm256_min_ps(tr, _mm256_min_ps(tg, tb));
                let tmx = _mm256_max_ps(tr, _mm256_max_ps(tg, tb));
                let ok = _mm256_and_ps(_mm256_cmp_ps(tmn, lo, _CMP_GE_OQ), _mm256_cmp_ps(tmx, hi, _CMP_LE_OQ));
                lo_s = _mm256_blendv_ps(lo_s, mid, ok);
                hi_s = _mm256_blendv_ps(mid, hi_s, ok);
            }
            let (tr, tg, tb) = oklab_to_linear8(ol, _mm256_mul_ps(oa, lo_s), _mm256_mul_ps(ob, lo_s));
            let fr = _mm256_blendv_ps(rl_c, _mm256_min_ps(one, _mm256_max_ps(zero, tr)), need_clamp_mask);
            let fg = _mm256_blendv_ps(gl_c, _mm256_min_ps(one, _mm256_max_ps(zero, tg)), need_clamp_mask);
            let fb = _mm256_blendv_ps(bl_c, _mm256_min_ps(one, _mm256_max_ps(zero, tb)), need_clamp_mask);
            (linear_to_srgb8(fr), linear_to_srgb8(fg), linear_to_srgb8(fb))
        }
    }

    /// HSV hue (degrees in `0..360`) and `max - min` saturation for 8 encoded RGB pixels.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn hue_sat8(r: __m256, g: __m256, b: __m256) -> (__m256, __m256) {
        let max = _mm256_max_ps(r, _mm256_max_ps(g, b));
        let min = _mm256_min_ps(r, _mm256_min_ps(g, b));
        let d = _mm256_sub_ps(max, min);
        let valid = _mm256_cmp_ps(d, _mm256_set1_ps(1e-6), _CMP_GT_OQ);
        let safe_d = _mm256_blendv_ps(_mm256_set1_ps(1.0), d, valid);
        let inv_d = _mm256_div_ps(_mm256_set1_ps(1.0), safe_d);

        let hr_raw = _mm256_mul_ps(_mm256_sub_ps(g, b), inv_d);
        let hr = _mm256_blendv_ps(
            hr_raw,
            _mm256_add_ps(hr_raw, _mm256_set1_ps(6.0)),
            _mm256_cmp_ps(hr_raw, _mm256_setzero_ps(), _CMP_LT_OQ),
        );
        let hg = _mm256_fmadd_ps(_mm256_sub_ps(b, r), inv_d, _mm256_set1_ps(2.0));
        let hb = _mm256_fmadd_ps(_mm256_sub_ps(r, g), inv_d, _mm256_set1_ps(4.0));

        let is_r = _mm256_cmp_ps(max, r, _CMP_EQ_OQ);
        let is_g = _mm256_cmp_ps(max, g, _CMP_EQ_OQ);
        let h6 = _mm256_blendv_ps(_mm256_blendv_ps(hb, hg, is_g), hr, is_r);
        let h = _mm256_and_ps(valid, _mm256_mul_ps(h6, _mm256_set1_ps(60.0)));
        let s = _mm256_and_ps(valid, d);
        (h, s)
    }

    /// Hue band weight for 8 hues (degrees) around `center` with full weight within
    /// `inner` and zero past `outer`.
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn hue_band8(h: __m256, center: f32, inner: f32, outer: f32) -> __m256 {
        unsafe {
            let v = _mm256_add_ps(_mm256_sub_ps(h, _mm256_set1_ps(center)), _mm256_set1_ps(540.0));
            let k = _mm256_floor_ps(_mm256_mul_ps(v, _mm256_set1_ps(1.0 / 360.0)));
            let wrapped = _mm256_sub_ps(_mm256_fnmadd_ps(k, _mm256_set1_ps(360.0), v), _mm256_set1_ps(180.0));
            let d = _mm256_andnot_ps(_mm256_set1_ps(-0.0), wrapped);
            let sm = smoothstep8(_mm256_set1_ps(inner), _mm256_set1_ps(outer.max(inner + 1e-3)), d);
            _mm256_sub_ps(_mm256_set1_ps(1.0), sm)
        }
    }

    /// Applies an 8-wide straight-RGB transform to a slice of premultiplied RGBA pixels,
    /// keeping alpha unchanged. Fast-paths blocks where all 8 pixels are opaque (`a == 1`).
    ///
    /// # Safety
    /// Caller must ensure AVX2 and FMA are enabled.
    #[target_feature(enable = "avx2,fma")]
    #[inline]
    pub unsafe fn map_rgb_slice_avx2(
        chunk: &mut [f32],
        f8: impl Fn(__m256, __m256, __m256) -> (__m256, __m256, __m256),
        f1: impl Fn([f32; 3]) -> [f32; 3],
    ) {
        let one = _mm256_set1_ps(1.0);
        let zero = _mm256_setzero_ps();
        let n_px = chunk.len() / 4;
        let vec_px = n_px & !7;
        let ptr = chunk.as_mut_ptr();
        let mut i = 0usize;
        while i < vec_px {
            unsafe {
                let p = ptr.add(i * 4);
                let (r, g, b, a) = load_rgba8(p);
                let eq1 = _mm256_movemask_ps(_mm256_cmp_ps(a, one, _CMP_EQ_OQ));
                if eq1 == 0xff {
                    let (or, og, ob) = f8(r, g, b);
                    store_rgba8(p, or, og, ob, a);
                } else {
                    let pos = _mm256_cmp_ps(a, zero, _CMP_GT_OQ);
                    let pos_mask = _mm256_movemask_ps(pos);
                    if pos_mask != 0 {
                        let safe_a = _mm256_blendv_ps(one, a, pos);
                        let inv_a = _mm256_div_ps(one, safe_a);
                        let sr = _mm256_mul_ps(r, inv_a);
                        let sg = _mm256_mul_ps(g, inv_a);
                        let sb = _mm256_mul_ps(b, inv_a);
                        let (or, og, ob) = f8(sr, sg, sb);
                        let pr = _mm256_blendv_ps(r, _mm256_mul_ps(or, a), pos);
                        let pg = _mm256_blendv_ps(g, _mm256_mul_ps(og, a), pos);
                        let pb = _mm256_blendv_ps(b, _mm256_mul_ps(ob, a), pos);
                        store_rgba8(p, pr, pg, pb, a);
                    }
                }
            }
            i += 8;
        }
        while i < n_px {
            let p = &mut chunk[i * 4..i * 4 + 4];
            let a = p[3];
            if a > 0.0 {
                let c = if a == 1.0 {
                    [p[0], p[1], p[2]]
                } else {
                    let inv = 1.0 / a;
                    [p[0] * inv, p[1] * inv, p[2] * inv]
                };
                let o = f1(c);
                p[0] = o[0] * a;
                p[1] = o[1] * a;
                p[2] = o[2] * a;
            }
            i += 1;
        }
    }
}

#[cfg(all(test, target_arch = "x86_64"))]
mod tests {
    use super::*;
    use doodla_core::color::{Color, linear_to_srgb, srgb_to_linear};

    #[test]
    fn avx2_transfer_and_oklab_are_exact() {
        if !has_avx2_fma() {
            return;
        }
        unsafe {
            use std::arch::x86_64::*;
            // Check sRGB <-> linear across [0, 1] and out-of-range values.
            let mut max_s2l = 0.0f32;
            let mut max_l2s = 0.0f32;
            for base in (0..1000).step_by(8) {
                let xs: [f32; 8] = std::array::from_fn(|k| (base + k) as f32 / 999.0);
                let v = _mm256_loadu_ps(xs.as_ptr());
                let mut out_l = [0.0f32; 8];
                let mut out_s = [0.0f32; 8];
                _mm256_storeu_ps(out_l.as_mut_ptr(), avx2::srgb_to_linear8(v));
                _mm256_storeu_ps(out_s.as_mut_ptr(), avx2::linear_to_srgb8(v));
                for k in 0..8 {
                    max_s2l = max_s2l.max((out_l[k] - srgb_to_linear(xs[k])).abs());
                    max_l2s = max_l2s.max((out_s[k] - linear_to_srgb(xs[k])).abs());
                }
            }
            assert!(max_s2l < 5e-5, "max_s2l={max_s2l}");
            assert!(max_l2s < 3e-5, "max_l2s={max_l2s}");

            // Check out-of-range fallback.
            let hdr = [-0.2f32, 0.0, 0.5, 1.0, 1.5, 3.0, -1.0, 0.02];
            let v = _mm256_loadu_ps(hdr.as_ptr());
            let mut out = [0.0f32; 8];
            _mm256_storeu_ps(out.as_mut_ptr(), avx2::srgb_to_linear8(v));
            for k in 0..8 {
                assert!((out[k] - srgb_to_linear(hdr[k])).abs() < 5e-5);
            }

            // Check RGBA load/store roundtrip.
            let src: [f32; 32] = std::array::from_fn(|i| i as f32 * 0.03);
            let mut dst = [0.0f32; 32];
            let (r, g, b, a) = avx2::load_rgba8(src.as_ptr());
            avx2::store_rgba8(dst.as_mut_ptr(), r, g, b, a);
            assert_eq!(src, dst);

            // Check OKLab accuracy.
            let rs = [0.1f32, 0.9, 0.2, 0.5, 1.0, 0.0, 0.7, 0.3];
            let gs = [0.4, 0.2, 0.8, 0.5, 1.0, 0.0, 0.1, 0.9];
            let bs = [0.8, 0.1, 0.3, 0.5, 1.0, 0.0, 0.6, 0.2];
            let (ol, oa, ob) = avx2::to_oklab8(
                _mm256_loadu_ps(rs.as_ptr()),
                _mm256_loadu_ps(gs.as_ptr()),
                _mm256_loadu_ps(bs.as_ptr()),
            );
            let (mut lv, mut av, mut bv) = ([0.0; 8], [0.0; 8], [0.0; 8]);
            _mm256_storeu_ps(lv.as_mut_ptr(), ol);
            _mm256_storeu_ps(av.as_mut_ptr(), oa);
            _mm256_storeu_ps(bv.as_mut_ptr(), ob);
            for k in 0..8 {
                let ref_o = Color::rgb(rs[k], gs[k], bs[k]).to_oklab();
                assert!(
                    (lv[k] - ref_o.l).abs() < 1e-4 && (av[k] - ref_o.a).abs() < 1e-4 && (bv[k] - ref_o.b).abs() < 1e-4
                );
            }

            // Check exp_neg8, log2_8, exp2_8.
            let ex = [0.0f32, 0.1, 0.5, 1.0, 2.5, 5.0, 15.0, 90.0];
            let mut eout = [0.0f32; 8];
            _mm256_storeu_ps(eout.as_mut_ptr(), avx2::exp_neg8(_mm256_loadu_ps(ex.as_ptr())));
            for k in 0..8 {
                let want = if ex[k] > 80.0 { 0.0 } else { (-ex[k]).exp() };
                assert!((eout[k] - want).abs() <= 2e-5 * want + 1e-30);
            }
            let lx = [0.01f32, 0.18, 0.5, 1.0, 1.5, 2.7, 8.0, 100.0];
            let mut lout = [0.0f32; 8];
            let mut pout = [0.0f32; 8];
            let lv8 = avx2::log2_8(_mm256_loadu_ps(lx.as_ptr()));
            _mm256_storeu_ps(lout.as_mut_ptr(), lv8);
            _mm256_storeu_ps(pout.as_mut_ptr(), avx2::exp2_8(lv8));
            for k in 0..8 {
                assert!((lout[k] - lx[k].log2()).abs() < 2e-5);
                assert!((pout[k] - lx[k]).abs() < 2e-5 * lx[k]);
            }
        }
    }
}
