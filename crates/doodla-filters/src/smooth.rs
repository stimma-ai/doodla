//! Edge-preserving smoothing: surface blur, median, denoise and dust removal.
//!
//! These clean or simplify an image rather than model light, so they run on the
//! encoded values, where "a visible step" means the same thing in shadows and
//! highlights.

use crate::sep::{self, GuidedScratch};
use crate::util::{luma, smoothstep};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::par;

/// Adds the smoothing ops.
pub fn register(reg: &mut Registry) {
    for op in [SURFACE_BLUR, MEDIAN, DENOISE, REMOVE_DUST] {
        reg.add(op);
    }
}

const F: &str = "filters";

/// Self-guided filter on every channel of a 4-channel buffer: smooths where the
/// local variance is below `eps` and keeps edges where it is above.
pub(crate) fn guided4(src: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    let mut sc = GuidedScratch::new(src.len());
    sep::guided_into::<4>(src, &mut dst, w, h, r, eps, &mut sc);
    dst
}

/// Self-guided filter of one channel.
pub(crate) fn guided1(src: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let mut dst = vec![0.0f32; src.len()];
    let mut sc = GuidedScratch::new(src.len());
    sep::guided_into::<1>(src, &mut dst, w, h, r, eps, &mut sc);
    dst
}

/// Keeps premultiplied color within alpha after per-channel smoothing.
fn clamp_premul(data: &mut [f32]) {
    par::chunks_mut(data, 4 * 4096, |_, c| {
        for p in c.chunks_exact_mut(4) {
            p[3] = p[3].clamp(0.0, 1.0);
            if p[3] <= 0.0 {
                p[..3].fill(0.0);
            }
        }
    });
}

/// Surface blur.
pub const SURFACE_BLUR: OpSpec = OpSpec {
    name: "surface_blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Edge-preserving blur: smooths flat areas and gentle texture while keeping edges and outlines crisp, for a smooth, painted or retouched-skin look.",
    params: &[
        ParamSpec::length("radius", 6.0)
            .range(0.0, 1.0e4)
            .sweep(1.0, 20.0)
            .doc("How far smoothing reaches, in document units."),
        ParamSpec::float("threshold", 0.1)
            .range(0.001, 1.0)
            .sweep(0.02, 0.3)
            .doc("Tone difference (0..1) treated as an edge; larger smooths more."),
    ],
    run: surface_blur,
};

fn surface_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let r = p.len("radius").round() as usize;
    let t = p.f("threshold") as f32;
    let layer = ctx.layer()?;
    if r == 0 || layer.width == 0 || layer.height == 0 {
        return Ok(Value::None);
    }
    let (w, h) = (layer.width, layer.height);
    let len = layer.data.len();
    // Two lighter passes leave fewer halos at edges than one strong pass.
    // Reuse scratch buffers across both passes.
    let eps = t * t;
    let mut sc = GuidedScratch::new(len);
    let mut once = vec![0.0f32; len];
    // On artwork with transparency, smooth straight color (empty pixels take the color
    // spread from their neighbors) and alpha each on their own, then premultiply, so
    // a shape painted in one color keeps exactly that color.
    let straight = layer.data.chunks_exact(4).any(|p| p[3] < 1.0);
    if straight {
        let filled = crate::alpha::pull_push(&layer.data, w, h);
        par::chunks_mut(&mut layer.data, 4 * 4096, |ci, ch| {
            let base = ci * 4 * 4096;
            for (k, px) in ch.chunks_exact_mut(4).enumerate() {
                let a = px[3];
                if a > 0.0 {
                    px[0] /= a;
                    px[1] /= a;
                    px[2] /= a;
                } else {
                    let f = &filled[base + k * 4..base + k * 4 + 4];
                    let fa = if f[3] > 0.0 { 1.0 / f[3] } else { 0.0 };
                    px[0] = f[0] * fa;
                    px[1] = f[1] * fa;
                    px[2] = f[2] * fa;
                    px[3] = 0.0;
                }
            }
        });
    }
    sep::guided_into::<4>(&layer.data, &mut once, w, h, r, eps, &mut sc);
    sep::guided_into::<4>(&once, &mut layer.data, w, h, (r / 2).max(1), eps * 0.5, &mut sc);
    if straight {
        par::chunks_mut(&mut layer.data, 4 * 4096, |_, ch| {
            for px in ch.chunks_exact_mut(4) {
                let a = px[3].clamp(0.0, 1.0);
                px[0] *= a;
                px[1] *= a;
                px[2] *= a;
                px[3] = a;
            }
        });
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Median

/// Histogram bins per channel. Values between bin edges are interpolated from the
/// position of the middle sample inside its bin, so the output is not quantized.
const NB: usize = 1024;
const COARSE_SHIFT: usize = 5;
const COARSE_NB: usize = NB >> COARSE_SHIFT; // 32

#[inline]
fn fill_row_pad4(src_row: &[f32], pad: &mut [f32], w: usize, r: usize) {
    let first = &src_row[..4];
    let last = &src_row[(w - 1) * 4..w * 4];
    for i in 0..r {
        pad[i * 4..i * 4 + 4].copy_from_slice(first);
        let ro = (r + w + i) * 4;
        pad[ro..ro + 4].copy_from_slice(last);
    }
    pad[r * 4..(r + w) * 4].copy_from_slice(src_row);
}

/// Exact per-channel 3x3 median (`ri == 1`) with AVX2/NEON sorting network.
fn median4_r1(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let stride = w * 4;
    let mut out = vec![0.0f32; src.len()];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = crate::simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = crate::simd::has_neon();
    par::bands_mut(&mut out, stride, 16, |y0, band| {
        let mut p0 = vec![0.0f32; (w + 2) * 4];
        let mut p1 = vec![0.0f32; (w + 2) * 4];
        let mut p2 = vec![0.0f32; (w + 2) * 4];
        let hi = h as isize - 1;
        for (dy, drow) in band.chunks_exact_mut(stride).enumerate() {
            let y = (y0 + dy) as isize;
            let r0 = (y - 1).clamp(0, hi) as usize * stride;
            let r1 = y as usize * stride;
            let r2 = (y + 1).clamp(0, hi) as usize * stride;
            fill_row_pad4(&src[r0..r0 + stride], &mut p0, w, 1);
            fill_row_pad4(&src[r1..r1 + stride], &mut p1, w, 1);
            fill_row_pad4(&src[r2..r2 + stride], &mut p2, w, 1);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { avx2_smooth::median9_row(&p0, &p1, &p2, drow) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe { neon_smooth::median9_row(&p0, &p1, &p2, drow) };
                continue;
            }
            median9_row_scalar(&p0, &p1, &p2, drow);
        }
    });
    out
}

#[inline]
fn sort3_f32(a: &mut f32, b: &mut f32, c: &mut f32) {
    if *a > *b {
        std::mem::swap(a, b);
    }
    if *b > *c {
        std::mem::swap(b, c);
    }
    if *a > *b {
        std::mem::swap(a, b);
    }
}

fn median9_row_scalar(p0: &[f32], p1: &[f32], p2: &[f32], dst: &mut [f32]) {
    let n = dst.len();
    for j in 0..n {
        let (mut v0, mut v1, mut v2) = (p0[j], p0[j + 4], p0[j + 8]);
        let (mut v3, mut v4, mut v5) = (p1[j], p1[j + 4], p1[j + 8]);
        let (mut v6, mut v7, mut v8) = (p2[j], p2[j + 4], p2[j + 8]);
        sort3_f32(&mut v0, &mut v1, &mut v2);
        sort3_f32(&mut v3, &mut v4, &mut v5);
        sort3_f32(&mut v6, &mut v7, &mut v8);
        let mut a = v0.max(v3).max(v6);
        let mut b = v2.min(v5).min(v8);
        sort3_f32(&mut v1, &mut v4, &mut v7);
        let mut m = v4;
        sort3_f32(&mut a, &mut m, &mut b);
        dst[j] = m;
    }
}

/// Exact per-channel 21-pixel disc median (`ri == 2`, half = [1, 2, 2, 2, 1]) with
/// AVX2/NEON forgetful selection.
fn median4_r2(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    let stride = w * 4;
    let mut out = vec![0.0f32; src.len()];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = crate::simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = crate::simd::has_neon();
    par::bands_mut(&mut out, stride, 16, |y0, band| {
        let plen = (w + 4) * 4;
        let mut pads =
            [vec![0.0f32; plen], vec![0.0f32; plen], vec![0.0f32; plen], vec![0.0f32; plen], vec![0.0f32; plen]];
        let hi = h as isize - 1;
        for (dy, drow) in band.chunks_exact_mut(stride).enumerate() {
            let y = (y0 + dy) as isize;
            for k in 0..5 {
                let sy = (y + k as isize - 2).clamp(0, hi) as usize * stride;
                fill_row_pad4(&src[sy..sy + stride], &mut pads[k], w, 2);
            }
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { avx2_smooth::median21_row(&pads, drow) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe { neon_smooth::median21_row(&pads, drow) };
                continue;
            }
            median21_row_scalar(&pads, drow);
        }
    });
    out
}

fn median21_row_scalar(pads: &[Vec<f32>; 5], dst: &mut [f32]) {
    let n = dst.len();
    let mut v = [0.0f32; 21];
    for j in 0..n {
        v[0] = pads[0][j + 4];
        v[1] = pads[0][j + 8];
        v[2] = pads[0][j + 12];
        v[3] = pads[1][j];
        v[4] = pads[1][j + 4];
        v[5] = pads[1][j + 8];
        v[6] = pads[1][j + 12];
        v[7] = pads[1][j + 16];
        v[8] = pads[2][j];
        v[9] = pads[2][j + 4];
        v[10] = pads[2][j + 8];
        v[11] = pads[2][j + 12];
        v[12] = pads[2][j + 16];
        v[13] = pads[3][j];
        v[14] = pads[3][j + 4];
        v[15] = pads[3][j + 8];
        v[16] = pads[3][j + 12];
        v[17] = pads[3][j + 16];
        v[18] = pads[4][j + 4];
        v[19] = pads[4][j + 8];
        v[20] = pads[4][j + 12];
        v.select_nth_unstable_by(10, f32::total_cmp);
        dst[j] = v[10];
    }
}

/// Per-channel median over a disc of radius `r` pixels.
pub(crate) fn median4(src: &[f32], w: usize, h: usize, r: f32) -> Vec<f32> {
    let ri = r.round().max(0.0) as isize;
    if ri == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    if ri == 1 {
        return median4_r1(src, w, h);
    }
    if ri == 2 {
        return median4_r2(src, w, h);
    }
    // Disc half widths per row offset.
    let rr = (ri as f32 + 0.5).powi(2);
    let half: Vec<isize> = (-ri..=ri).map(|dy| ((rr - (dy * dy) as f32).max(0.0)).sqrt().floor() as isize).collect();
    let count: usize = half.iter().map(|&hw| (2 * hw + 1) as usize).sum();
    // Parallel channel ranges.
    let n_px = w * h;
    let block = 16384usize;
    let n_blocks = n_px.div_ceil(block);
    let ranges = par::map(n_blocks, |bi| {
        let s = bi * block * 4;
        let e = ((bi + 1) * block * 4).min(src.len());
        let mut lo = [f32::INFINITY; 4];
        let mut hi = [f32::NEG_INFINITY; 4];
        for p in src[s..e].chunks_exact(4) {
            for c in 0..4 {
                lo[c] = lo[c].min(p[c]);
                hi[c] = hi[c].max(p[c]);
            }
        }
        (lo, hi)
    });
    let mut lo = [f32::INFINITY; 4];
    let mut hi = [f32::NEG_INFINITY; 4];
    for (blo, bhi) in ranges {
        for c in 0..4 {
            lo[c] = lo[c].min(blo[c]);
            hi[c] = hi[c].max(bhi[c]);
        }
    }
    let scale: [f32; 4] = std::array::from_fn(|c| if hi[c] > lo[c] { NB as f32 / (hi[c] - lo[c]) } else { 0.0 });
    let inv_scale: [f32; 4] = std::array::from_fn(|c| if scale[c] > 0.0 { 1.0 / scale[c] } else { 0.0 });
    // Planar u16 bin indices so each channel stays contiguous in L1.
    let mut b0 = vec![0u16; n_px];
    let mut b1 = vec![0u16; n_px];
    let mut b2 = vec![0u16; n_px];
    let mut b3 = vec![0u16; n_px];
    {
        let p0 = b0.as_mut_ptr() as usize;
        let p1 = b1.as_mut_ptr() as usize;
        let p2 = b2.as_mut_ptr() as usize;
        let p3 = b3.as_mut_ptr() as usize;
        let mut bands: Vec<usize> = (0..h).step_by(16).collect();
        par::chunks_mut(&mut bands, 1, |_, bi| {
            let y0 = bi[0];
            let y1 = (y0 + 16).min(h);
            let start = y0 * w;
            let len = (y1 - y0) * w;
            let s0 = unsafe { std::slice::from_raw_parts_mut((p0 as *mut u16).add(start), len) };
            let s1 = unsafe { std::slice::from_raw_parts_mut((p1 as *mut u16).add(start), len) };
            let s2 = unsafe { std::slice::from_raw_parts_mut((p2 as *mut u16).add(start), len) };
            let s3 = unsafe { std::slice::from_raw_parts_mut((p3 as *mut u16).add(start), len) };
            let ssrc = &src[start * 4..(start + len) * 4];
            for i in 0..len {
                let k = i * 4;
                s0[i] = (((ssrc[k] - lo[0]) * scale[0]) as usize).min(NB - 1) as u16;
                s1[i] = (((ssrc[k + 1] - lo[1]) * scale[1]) as usize).min(NB - 1) as u16;
                s2[i] = (((ssrc[k + 2] - lo[2]) * scale[2]) as usize).min(NB - 1) as u16;
                s3[i] = (((ssrc[k + 3] - lo[3]) * scale[3]) as usize).min(NB - 1) as u16;
            }
        });
    }
    let target = count / 2;
    let mut out = vec![0.0f32; src.len()];
    let planes = [&b0[..], &b1[..], &b2[..], &b3[..]];
    let half_u: Vec<usize> = half.iter().map(|&hw| hw as usize).collect();
    let max_hw = half_u.iter().copied().max().unwrap_or(0);
    let hi_y = h as isize - 1;
    let wi = w as isize;
    // Vertical reach of the disc in each column offset `dx` (index `dx + ri`).
    let vext: Vec<isize> =
        (-ri..=ri).map(|dx| (-ri..=ri).filter(|&dy| half[(dy + ri) as usize] >= dx.abs()).max().unwrap_or(0)).collect();
    // The histogram of the disc at x = 0 for the band's current row, per channel. The
    // first row of a band seeds it in full; each later row moves it down one row by
    // trading the disc's top boundary for its new bottom one.
    let seed_bands = |y: usize, prev: Option<usize>, c: usize, sf: &mut [u32], sc: &mut [u32]| {
        let bp = planes[c];
        let at = |sy: isize, dx: isize| -> usize {
            let sy = sy.clamp(0, hi_y) as usize;
            let sx = dx.clamp(0, wi - 1) as usize;
            unsafe { *bp.get_unchecked(sy * w + sx) as usize }
        };
        let yi = y as isize;
        match prev {
            Some(py) if py + 1 == y => {
                for dx in -ri..=ri {
                    let v = vext[(dx + ri) as usize];
                    let bo = at(yi - 1 - v, dx);
                    let bn = at(yi + v, dx);
                    sf[bo] -= 1;
                    sc[bo >> COARSE_SHIFT] -= 1;
                    sf[bn] += 1;
                    sc[bn >> COARSE_SHIFT] += 1;
                }
            }
            _ => {
                sf.fill(0);
                sc.fill(0);
                for (k, &hw) in half.iter().enumerate() {
                    for dx in -hw..=hw {
                        let b = at(yi + k as isize - ri, dx);
                        sf[b] += 1;
                        sc[b >> COARSE_SHIFT] += 1;
                    }
                }
            }
        }
    };
    let stride = w * 4;
    par::bands_mut(&mut out, stride, 16, |y0, band| {
        let mut fine = vec![0u32; NB];
        let mut coarse = [0u32; COARSE_NB];
        let mut row_offs = vec![0usize; half_u.len()];
        let mut seed_f = vec![vec![0u32; NB]; 4];
        let mut seed_c = vec![vec![0u32; COARSE_NB]; 4];
        let mut prev: Option<usize> = None;
        for (dy_band, row) in band.chunks_exact_mut(stride).enumerate() {
            let y = y0 + dy_band;
            let yi = y as isize;
            for (k, ro) in row_offs.iter_mut().enumerate() {
                *ro = (yi + k as isize - ri).clamp(0, hi_y) as usize * w;
            }
            for c in 0..4 {
                if scale[c] == 0.0 {
                    let v = lo[c];
                    for x in 0..w {
                        row[x * 4 + c] = v;
                    }
                    continue;
                }
                let bp = planes[c];
                seed_bands(y, prev, c, &mut seed_f[c], &mut seed_c[c]);
                fine.copy_from_slice(&seed_f[c]);
                coarse.copy_from_slice(&seed_c[c]);
                let (fine, coarse, row_offs) = (&mut fine[..], &mut coarse[..], &row_offs[..]);
                let query = |fine: &[u32], coarse: &[u32]| -> f32 {
                    let mut acc = 0usize;
                    let mut cb = 0usize;
                    while cb < COARSE_NB {
                        let cnt = coarse[cb] as usize;
                        if acc + cnt > target {
                            break;
                        }
                        acc += cnt;
                        cb += 1;
                    }
                    let mut b = cb << COARSE_SHIFT;
                    let end = (b + (1 << COARSE_SHIFT)).min(NB);
                    while b < end {
                        let cnt = fine[b] as usize;
                        if acc + cnt > target {
                            let inside = (target - acc) as f32 + 0.5;
                            let frac = inside / cnt.max(1) as f32;
                            return lo[c] + (b as f32 + frac) * inv_scale[c];
                        }
                        acc += cnt;
                        b += 1;
                    }
                    lo[c]
                };
                row[c] = query(fine, coarse);
                let left_end = (max_hw + 1).min(w);
                for x in 1..left_end {
                    let xi = x as isize;
                    for (k, &hw) in half.iter().enumerate() {
                        let ro = row_offs[k];
                        let ox = (xi - 1 - hw).clamp(0, wi - 1) as usize;
                        let nx = (xi + hw).clamp(0, wi - 1) as usize;
                        let bo = unsafe { *bp.get_unchecked(ro + ox) as usize };
                        let bn = unsafe { *bp.get_unchecked(ro + nx) as usize };
                        unsafe {
                            *fine.get_unchecked_mut(bo) -= 1;
                            *coarse.get_unchecked_mut(bo >> COARSE_SHIFT) -= 1;
                            *fine.get_unchecked_mut(bn) += 1;
                            *coarse.get_unchecked_mut(bn >> COARSE_SHIFT) += 1;
                        }
                    }
                    row[x * 4 + c] = query(fine, coarse);
                }
                let right_start = w.saturating_sub(max_hw).max(left_end);
                // Interior: zero clamping!
                for x in left_end..right_start {
                    for (k, &hw) in half_u.iter().enumerate() {
                        let ro = unsafe { *row_offs.get_unchecked(k) };
                        let bo = unsafe { *bp.get_unchecked(ro + x - 1 - hw) as usize };
                        let bn = unsafe { *bp.get_unchecked(ro + x + hw) as usize };
                        unsafe {
                            *fine.get_unchecked_mut(bo) -= 1;
                            *coarse.get_unchecked_mut(bo >> COARSE_SHIFT) -= 1;
                            *fine.get_unchecked_mut(bn) += 1;
                            *coarse.get_unchecked_mut(bn >> COARSE_SHIFT) += 1;
                        }
                    }
                    row[x * 4 + c] = query(fine, coarse);
                }
                for x in right_start..w {
                    let xi = x as isize;
                    for (k, &hw) in half.iter().enumerate() {
                        let ro = row_offs[k];
                        let ox = (xi - 1 - hw).clamp(0, wi - 1) as usize;
                        let nx = (xi + hw).clamp(0, wi - 1) as usize;
                        let bo = unsafe { *bp.get_unchecked(ro + ox) as usize };
                        let bn = unsafe { *bp.get_unchecked(ro + nx) as usize };
                        unsafe {
                            *fine.get_unchecked_mut(bo) -= 1;
                            *coarse.get_unchecked_mut(bo >> COARSE_SHIFT) -= 1;
                            *fine.get_unchecked_mut(bn) += 1;
                            *coarse.get_unchecked_mut(bn >> COARSE_SHIFT) += 1;
                        }
                    }
                    row[x * 4 + c] = query(fine, coarse);
                }
            }
            prev = Some(y);
        }
    });
    out
}

/// Median filter.
pub const MEDIAN: OpSpec = OpSpec {
    name: "median",
    family: F,
    kind: OpKind::Filter,
    doc: "Median filter: replaces each pixel with the middle value of its round neighborhood. Removes specks and noise while keeping edges; large radii give a flat, painted look.",
    params: &[ParamSpec::length("radius", 2.0)
        .range(0.0, 200.0)
        .sweep(1.0, 10.0)
        .doc("Neighborhood radius in document units.")],
    run: median,
};

fn median(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let layer = ctx.layer()?;
    layer.data = median4(&layer.data, layer.width, layer.height, r);
    clamp_premul(&mut layer.data);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Denoise

/// Estimated standard deviation of pixel noise, from the response to a kernel that
/// cancels smooth image structure (robust to edges via the mean absolute value).
pub(crate) fn noise_sigma(src: &[f32], w: usize, h: usize) -> f32 {
    if w < 3 || h < 3 {
        return 0.0;
    }
    let band_h = 32usize;
    let n_bands = (h - 2).div_ceil(band_h);
    let sums = par::map(n_bands, |bi| {
        let y0 = 1 + bi * band_h;
        let y1 = (y0 + band_h).min(h - 1);
        let mut r0 = vec![0.0f32; w];
        let mut r1 = vec![0.0f32; w];
        let mut r2 = vec![0.0f32; w];
        let fill_luma = |y: usize, dst: &mut [f32]| {
            let srow = &src[y * w * 4..(y + 1) * w * 4];
            for (x, d) in dst.iter_mut().enumerate() {
                let i = x * 4;
                *d = luma([srow[i], srow[i + 1], srow[i + 2]]);
            }
        };
        fill_luma(y0 - 1, &mut r0);
        fill_luma(y0, &mut r1);
        let mut s = 0.0f64;
        for y in y0..y1 {
            fill_luma(y + 1, &mut r2);
            for x in 1..w - 1 {
                let v = r0[x - 1] - 2.0 * r0[x] + r0[x + 1] - 2.0 * r1[x - 1] + 4.0 * r1[x] - 2.0 * r1[x + 1]
                    + r2[x - 1]
                    - 2.0 * r2[x]
                    + r2[x + 1];
                s += v.abs() as f64;
            }
            std::mem::swap(&mut r0, &mut r1);
            std::mem::swap(&mut r1, &mut r2);
        }
        s
    });
    let total: f64 = sums.iter().sum();
    let n = ((w - 2) * (h - 2)) as f64;
    ((std::f64::consts::FRAC_PI_2).sqrt() * total / (6.0 * n)) as f32
}

/// Denoise.
pub const DENOISE: OpSpec = OpSpec {
    name: "denoise",
    family: F,
    kind: OpKind::Filter,
    doc: "Removes noise and grain while keeping edges and texture: each pixel is averaged with others nearby whose surroundings look alike. The noise level is measured from the image.",
    params: &[
        ParamSpec::float("strength", 0.5).range(0.0, 1.0).sweep(0.1, 1.0).doc("0 to 1: how aggressively to smooth."),
        ParamSpec::float("color", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Extra smoothing of color noise (blotches), 0 to 1."),
    ],
    run: denoise,
};

/// `exp(-x)` for `x >= 0`, accurate to about 1e-5 relative, much cheaper than `exp`.
#[inline]
pub(crate) fn exp_neg(x: f32) -> f32 {
    if x > 80.0 {
        return 0.0;
    }
    let t = -x * std::f32::consts::LOG2_E;
    let i = t.round();
    let f = t - i;
    // 2^f on [-0.5, 0.5].
    let p = 1.0
        + f * (std::f32::consts::LN_2
            + f * (0.240_226_5 + f * (0.055_504_11 + f * (0.009_618_129 + f * 0.001_333_355))));
    p * f32::from_bits((((i as i32) + 127).max(0) as u32) << 23)
}

/// Non-local means over a 7 x 7 search window with 5 x 5 patches. Patches whose mean
/// squared difference per channel is within `expect` (what noise alone gives) count
/// fully; beyond it weights fall off with scale `h2`. Processes L1/L2-resident SoA
/// tiles with AVX2 vectorization and zero interior boundary clamping.
pub(crate) fn nl_means(src: &[f32], w: usize, h: usize, h2: f32, expect: f32) -> Vec<f32> {
    const S: isize = 3;
    const P: usize = 2;
    const PAD: usize = S as usize + P; // 5
    const BAND: usize = 16;
    const TX: usize = 64;
    let inv_h2 = 1.0 / h2.max(1e-12);
    let norm = 1.0 / (4 * (2 * P + 1) * (2 * P + 1)) as f32;
    let (wi, hi) = (w as isize, h as isize);
    let mut out = vec![0.0f32; w * h * 4];
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = crate::simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = crate::simd::has_neon();

    par::bands_mut(&mut out, w * 4, BAND, |y0, band| {
        let rows = band.len() / (w * 4);
        let ext = rows + 2 * P;
        let ph = rows + 2 * PAD;
        let max_tw_vec = TX;
        let max_pw = max_tw_vec + 2 * PAD;
        let mut tr = vec![0.0f32; ph * max_pw];
        let mut tg = vec![0.0f32; ph * max_pw];
        let mut tb = vec![0.0f32; ph * max_pw];
        let mut ta = vec![0.0f32; ph * max_pw];
        let mut acc_r = vec![0.0f32; rows * max_tw_vec];
        let mut acc_g = vec![0.0f32; rows * max_tw_vec];
        let mut acc_b = vec![0.0f32; rows * max_tw_vec];
        let mut acc_a = vec![0.0f32; rows * max_tw_vec];
        let mut wsum = vec![0.0f32; rows * max_tw_vec];
        let mut wmax = vec![0.0f32; rows * max_tw_vec];
        let mut diff_row = vec![0.0f32; max_tw_vec + 2 * P + 8];
        let mut hs = vec![0.0f32; ext * max_tw_vec];

        for x0 in (0..w).step_by(TX) {
            let tw = TX.min(w - x0);
            let tw_vec = tw.next_multiple_of(8);
            let pw = tw_vec + 2 * PAD;
            // Preload padded SoA tile once for all 48 search offsets.
            for ty in 0..ph {
                let sy = (y0 as isize + ty as isize - PAD as isize).clamp(0, hi - 1) as usize;
                let srow = &src[sy * w * 4..(sy + 1) * w * 4];
                let row_off = ty * pw;
                for tx in 0..pw {
                    let sx = (x0 as isize + tx as isize - PAD as isize).clamp(0, wi - 1) as usize;
                    let k = sx * 4;
                    tr[row_off + tx] = srow[k];
                    tg[row_off + tx] = srow[k + 1];
                    tb[row_off + tx] = srow[k + 2];
                    ta[row_off + tx] = srow[k + 3];
                }
            }

            let acc_len = rows * tw_vec;
            acc_r[..acc_len].fill(0.0);
            acc_g[..acc_len].fill(0.0);
            acc_b[..acc_len].fill(0.0);
            acc_a[..acc_len].fill(0.0);
            wsum[..acc_len].fill(0.0);
            wmax[..acc_len].fill(0.0);

            let diff_len = tw + 2 * P;
            let valid_lo = P.saturating_sub(x0);
            let valid_hi = (w - x0 + P).min(diff_len);

            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe {
                    avx2_smooth::nl_means_tile(
                        &tr,
                        &tg,
                        &tb,
                        &ta,
                        &mut acc_r[..acc_len],
                        &mut acc_g[..acc_len],
                        &mut acc_b[..acc_len],
                        &mut acc_a[..acc_len],
                        &mut wsum[..acc_len],
                        &mut wmax[..acc_len],
                        &mut diff_row,
                        &mut hs[..ext * tw_vec],
                        rows,
                        tw,
                        tw_vec,
                        pw,
                        valid_lo,
                        valid_hi,
                        norm,
                        expect,
                        inv_h2,
                    );
                }
            } else {
                nl_means_tile_scalar(
                    &tr,
                    &tg,
                    &tb,
                    &ta,
                    &mut acc_r[..acc_len],
                    &mut acc_g[..acc_len],
                    &mut acc_b[..acc_len],
                    &mut acc_a[..acc_len],
                    &mut wsum[..acc_len],
                    &mut wmax[..acc_len],
                    &mut diff_row,
                    &mut hs[..ext * tw_vec],
                    rows,
                    tw,
                    tw_vec,
                    pw,
                    valid_lo,
                    valid_hi,
                    norm,
                    expect,
                    inv_h2,
                );
            }
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe {
                    neon_smooth::nl_means_tile(
                        &tr,
                        &tg,
                        &tb,
                        &ta,
                        &mut acc_r[..acc_len],
                        &mut acc_g[..acc_len],
                        &mut acc_b[..acc_len],
                        &mut acc_a[..acc_len],
                        &mut wsum[..acc_len],
                        &mut wmax[..acc_len],
                        &mut diff_row,
                        &mut hs[..ext * tw_vec],
                        rows,
                        tw,
                        tw_vec,
                        pw,
                        valid_lo,
                        valid_hi,
                        norm,
                        expect,
                        inv_h2,
                    );
                }
            } else {
                nl_means_tile_scalar(
                    &tr,
                    &tg,
                    &tb,
                    &ta,
                    &mut acc_r[..acc_len],
                    &mut acc_g[..acc_len],
                    &mut acc_b[..acc_len],
                    &mut acc_a[..acc_len],
                    &mut wsum[..acc_len],
                    &mut wmax[..acc_len],
                    &mut diff_row,
                    &mut hs[..ext * tw_vec],
                    rows,
                    tw,
                    tw_vec,
                    pw,
                    valid_lo,
                    valid_hi,
                    norm,
                    expect,
                    inv_h2,
                );
            }
            #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
            nl_means_tile_scalar(
                &tr,
                &tg,
                &tb,
                &ta,
                &mut acc_r[..acc_len],
                &mut acc_g[..acc_len],
                &mut acc_b[..acc_len],
                &mut acc_a[..acc_len],
                &mut wsum[..acc_len],
                &mut wmax[..acc_len],
                &mut diff_row,
                &mut hs[..ext * tw_vec],
                rows,
                tw,
                tw_vec,
                pw,
                valid_lo,
                valid_hi,
                norm,
                expect,
                inv_h2,
            );

            for r in 0..rows {
                let dbase = r * w * 4 + x0 * 4;
                let abase = r * tw_vec;
                let tbase = (r + PAD) * pw + PAD;
                for x in 0..tw {
                    let i = abase + x;
                    let ti = tbase + x;
                    let wc = wmax[i].max(1e-3);
                    let inv = 1.0 / (wsum[i] + wc);
                    let d = dbase + x * 4;
                    band[d] = (acc_r[i] + wc * tr[ti]) * inv;
                    band[d + 1] = (acc_g[i] + wc * tg[ti]) * inv;
                    band[d + 2] = (acc_b[i] + wc * tb[ti]) * inv;
                    band[d + 3] = (acc_a[i] + wc * ta[ti]) * inv;
                }
            }
        }
    });
    out
}

#[allow(clippy::too_many_arguments)]
fn nl_means_tile_scalar(
    tr: &[f32],
    tg: &[f32],
    tb: &[f32],
    ta: &[f32],
    acc_r: &mut [f32],
    acc_g: &mut [f32],
    acc_b: &mut [f32],
    acc_a: &mut [f32],
    wsum: &mut [f32],
    wmax: &mut [f32],
    diff_row: &mut [f32],
    hs: &mut [f32],
    rows: usize,
    tw: usize,
    tw_vec: usize,
    pw: usize,
    valid_lo: usize,
    valid_hi: usize,
    norm: f32,
    expect: f32,
    inv_h2: f32,
) {
    const S: isize = 3;
    const P: usize = 2;
    const PAD: usize = 5;
    let ext = rows + 2 * P;
    let diff_len = tw + 2 * P;
    for dy in -S..=S {
        for dx in -S..=S {
            if dx == 0 && dy == 0 {
                continue;
            }
            for r in 0..ext {
                let ay = r + S as usize;
                let by = (ay as isize + dy) as usize;
                let a0 = ay * pw + S as usize;
                let b0 = by * pw + (S + dx) as usize;
                for k in valid_lo..valid_hi {
                    let dr = tr[a0 + k] - tr[b0 + k];
                    let dg = tg[a0 + k] - tg[b0 + k];
                    let db = tb[a0 + k] - tb[b0 + k];
                    let da = ta[a0 + k] - ta[b0 + k];
                    diff_row[k] = dr * dr + dg * dg + db * db + da * da;
                }
                if valid_lo > 0 {
                    let v = diff_row[valid_lo];
                    diff_row[..valid_lo].fill(v);
                }
                if valid_hi < diff_len {
                    let v = diff_row[valid_hi - 1];
                    diff_row[valid_hi..diff_len].fill(v);
                }
                let hrow = &mut hs[r * tw_vec..r * tw_vec + tw];
                for x in 0..tw {
                    hrow[x] = diff_row[x] + diff_row[x + 1] + diff_row[x + 2] + diff_row[x + 3] + diff_row[x + 4];
                }
            }
            for r in 0..rows {
                let qbase = (r as isize + PAD as isize + dy) as usize * pw + (PAD as isize + dx) as usize;
                let abase = r * tw_vec;
                let h0 = r * tw_vec;
                let h1 = (r + 1) * tw_vec;
                let h2i = (r + 2) * tw_vec;
                let h3 = (r + 3) * tw_vec;
                let h4 = (r + 4) * tw_vec;
                for x in 0..tw {
                    let d = hs[h0 + x] + hs[h1 + x] + hs[h2i + x] + hs[h3 + x] + hs[h4 + x];
                    let wt = exp_neg((d * norm - expect).max(0.0) * inv_h2);
                    let qi = qbase + x;
                    let i = abase + x;
                    acc_r[i] += wt * tr[qi];
                    acc_g[i] += wt * tg[qi];
                    acc_b[i] += wt * tb[qi];
                    acc_a[i] += wt * ta[qi];
                    wsum[i] += wt;
                    if wt > wmax[i] {
                        wmax[i] = wt;
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_smooth {
    use crate::simd::avx2::exp_neg8;
    use std::arch::x86_64::*;

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sort2(a: &mut __m256, b: &mut __m256) {
        let lo = _mm256_min_ps(*a, *b);
        let hi = _mm256_max_ps(*a, *b);
        *a = lo;
        *b = hi;
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn sort3(a: &mut __m256, b: &mut __m256, c: &mut __m256) {
        unsafe {
            sort2(a, b);
            sort2(b, c);
            sort2(a, b);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn median9_row(p0: &[f32], p1: &[f32], p2: &[f32], dst: &mut [f32]) {
        unsafe {
            let n = dst.len();
            let a0 = p0.as_ptr();
            let a1 = p1.as_ptr();
            let a2 = p2.as_ptr();
            let dp = dst.as_mut_ptr();
            let mut j = 0usize;
            while j + 8 <= n {
                let mut v0 = _mm256_loadu_ps(a0.add(j));
                let mut v1 = _mm256_loadu_ps(a0.add(j + 4));
                let mut v2 = _mm256_loadu_ps(a0.add(j + 8));
                let mut v3 = _mm256_loadu_ps(a1.add(j));
                let mut v4 = _mm256_loadu_ps(a1.add(j + 4));
                let mut v5 = _mm256_loadu_ps(a1.add(j + 8));
                let mut v6 = _mm256_loadu_ps(a2.add(j));
                let mut v7 = _mm256_loadu_ps(a2.add(j + 4));
                let mut v8 = _mm256_loadu_ps(a2.add(j + 8));
                sort3(&mut v0, &mut v1, &mut v2);
                sort3(&mut v3, &mut v4, &mut v5);
                sort3(&mut v6, &mut v7, &mut v8);
                let mut lo = _mm256_max_ps(_mm256_max_ps(v0, v3), v6);
                let mut hi = _mm256_min_ps(_mm256_min_ps(v2, v5), v8);
                sort3(&mut v1, &mut v4, &mut v7);
                let mut mid = v4;
                sort3(&mut lo, &mut mid, &mut hi);
                _mm256_storeu_ps(dp.add(j), mid);
                j += 8;
            }
            if j < n {
                super::median9_row_scalar(&p0[j..], &p1[j..], &p2[j..], &mut dst[j..]);
            }
        }
    }

    #[inline]
    #[target_feature(enable = "avx2")]
    unsafe fn peel_min_max(buf: &mut [__m256], m: usize) {
        unsafe {
            // Bubble max to buf[m - 1]
            for i in 0..m - 1 {
                let lo = _mm256_min_ps(*buf.get_unchecked(i), *buf.get_unchecked(i + 1));
                let hi = _mm256_max_ps(*buf.get_unchecked(i), *buf.get_unchecked(i + 1));
                *buf.get_unchecked_mut(i) = lo;
                *buf.get_unchecked_mut(i + 1) = hi;
            }
            // Bubble min to buf[0] over 0..m-1, leaving remaining m-2 elements in 1..m-1.
            for i in (0..m - 2).rev() {
                let lo = _mm256_min_ps(*buf.get_unchecked(i), *buf.get_unchecked(i + 1));
                let hi = _mm256_max_ps(*buf.get_unchecked(i), *buf.get_unchecked(i + 1));
                *buf.get_unchecked_mut(i) = lo;
                *buf.get_unchecked_mut(i + 1) = hi;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn median21_row(pads: &[Vec<f32>; 5], dst: &mut [f32]) {
        unsafe {
            let n = dst.len();
            let p0 = pads[0].as_ptr();
            let p1 = pads[1].as_ptr();
            let p2 = pads[2].as_ptr();
            let p3 = pads[3].as_ptr();
            let p4 = pads[4].as_ptr();
            let dp = dst.as_mut_ptr();
            let mut j = 0usize;
            while j + 8 <= n {
                let mut buf = [
                    _mm256_loadu_ps(p0.add(j + 4)),
                    _mm256_loadu_ps(p0.add(j + 8)),
                    _mm256_loadu_ps(p0.add(j + 12)),
                    _mm256_loadu_ps(p1.add(j)),
                    _mm256_loadu_ps(p1.add(j + 4)),
                    _mm256_loadu_ps(p1.add(j + 8)),
                    _mm256_loadu_ps(p1.add(j + 12)),
                    _mm256_loadu_ps(p1.add(j + 16)),
                    _mm256_loadu_ps(p2.add(j)),
                    _mm256_loadu_ps(p2.add(j + 4)),
                    _mm256_loadu_ps(p2.add(j + 8)),
                    _mm256_loadu_ps(p2.add(j + 12)),
                ];
                let rest = [
                    _mm256_loadu_ps(p2.add(j + 16)),
                    _mm256_loadu_ps(p3.add(j)),
                    _mm256_loadu_ps(p3.add(j + 4)),
                    _mm256_loadu_ps(p3.add(j + 8)),
                    _mm256_loadu_ps(p3.add(j + 12)),
                    _mm256_loadu_ps(p3.add(j + 16)),
                    _mm256_loadu_ps(p4.add(j + 4)),
                    _mm256_loadu_ps(p4.add(j + 8)),
                    _mm256_loadu_ps(p4.add(j + 12)),
                ];
                let mut m = 12usize;
                for &nv in &rest {
                    peel_min_max(&mut buf, m);
                    // Remaining m - 2 elements are in buf[1..m-1]; place nv at buf[0], so active slice is buf[0..m-1].
                    buf[0] = nv;
                    m -= 1;
                }
                // m == 3: median of buf[0], buf[1], buf[2]
                let mut a = buf[0];
                let mut b = buf[1];
                let mut c = buf[2];
                sort3(&mut a, &mut b, &mut c);
                _mm256_storeu_ps(dp.add(j), b);
                j += 8;
            }
            if j < n {
                // Scalar tail (only occurs if w is odd, 4 floats).
                let mut v = [0.0f32; 21];
                while j < n {
                    v[0] = pads[0][j + 4];
                    v[1] = pads[0][j + 8];
                    v[2] = pads[0][j + 12];
                    v[3] = pads[1][j];
                    v[4] = pads[1][j + 4];
                    v[5] = pads[1][j + 8];
                    v[6] = pads[1][j + 12];
                    v[7] = pads[1][j + 16];
                    v[8] = pads[2][j];
                    v[9] = pads[2][j + 4];
                    v[10] = pads[2][j + 8];
                    v[11] = pads[2][j + 12];
                    v[12] = pads[2][j + 16];
                    v[13] = pads[3][j];
                    v[14] = pads[3][j + 4];
                    v[15] = pads[3][j + 8];
                    v[16] = pads[3][j + 12];
                    v[17] = pads[3][j + 16];
                    v[18] = pads[4][j + 4];
                    v[19] = pads[4][j + 8];
                    v[20] = pads[4][j + 12];
                    v.select_nth_unstable_by(10, f32::total_cmp);
                    dst[j] = v[10];
                    j += 1;
                }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn nl_means_tile(
        tr: &[f32],
        tg: &[f32],
        tb: &[f32],
        ta: &[f32],
        acc_r: &mut [f32],
        acc_g: &mut [f32],
        acc_b: &mut [f32],
        acc_a: &mut [f32],
        wsum: &mut [f32],
        wmax: &mut [f32],
        diff_row: &mut [f32],
        hs: &mut [f32],
        rows: usize,
        tw: usize,
        tw_vec: usize,
        pw: usize,
        valid_lo: usize,
        valid_hi: usize,
        norm: f32,
        expect: f32,
        inv_h2: f32,
    ) {
        unsafe {
            const S: isize = 3;
            const P: usize = 2;
            const PAD: usize = 5;
            let ext = rows + 2 * P;
            let diff_len = tw + 2 * P;
            let vnorm = _mm256_set1_ps(norm);
            let vexpect = _mm256_set1_ps(expect);
            let vinv_h2 = _mm256_set1_ps(inv_h2);
            let zero = _mm256_setzero_ps();
            let trp = tr.as_ptr();
            let tgp = tg.as_ptr();
            let tbp = tb.as_ptr();
            let tap = ta.as_ptr();
            let drp = diff_row.as_mut_ptr();
            let hsp = hs.as_mut_ptr();
            let arp = acc_r.as_mut_ptr();
            let agp = acc_g.as_mut_ptr();
            let abp = acc_b.as_mut_ptr();
            let aap = acc_a.as_mut_ptr();
            let wsp = wsum.as_mut_ptr();
            let wmp = wmax.as_mut_ptr();

            for dy in -S..=S {
                for dx in -S..=S {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    for r in 0..ext {
                        let ay = r + S as usize;
                        let by = (ay as isize + dy) as usize;
                        let a0 = ay * pw + S as usize;
                        let b0 = by * pw + (S + dx) as usize;
                        let mut k = valid_lo;
                        while k + 8 <= valid_hi {
                            let dr = _mm256_sub_ps(_mm256_loadu_ps(trp.add(a0 + k)), _mm256_loadu_ps(trp.add(b0 + k)));
                            let dg = _mm256_sub_ps(_mm256_loadu_ps(tgp.add(a0 + k)), _mm256_loadu_ps(tgp.add(b0 + k)));
                            let db = _mm256_sub_ps(_mm256_loadu_ps(tbp.add(a0 + k)), _mm256_loadu_ps(tbp.add(b0 + k)));
                            let da = _mm256_sub_ps(_mm256_loadu_ps(tap.add(a0 + k)), _mm256_loadu_ps(tap.add(b0 + k)));
                            let s = _mm256_fmadd_ps(
                                dr,
                                dr,
                                _mm256_fmadd_ps(dg, dg, _mm256_fmadd_ps(db, db, _mm256_mul_ps(da, da))),
                            );
                            _mm256_storeu_ps(drp.add(k), s);
                            k += 8;
                        }
                        while k < valid_hi {
                            let dr = *trp.add(a0 + k) - *trp.add(b0 + k);
                            let dg = *tgp.add(a0 + k) - *tgp.add(b0 + k);
                            let db = *tbp.add(a0 + k) - *tbp.add(b0 + k);
                            let da = *tap.add(a0 + k) - *tap.add(b0 + k);
                            *drp.add(k) = dr * dr + dg * dg + db * db + da * da;
                            k += 1;
                        }
                        if valid_lo > 0 {
                            let v = *drp.add(valid_lo);
                            for i in 0..valid_lo {
                                *drp.add(i) = v;
                            }
                        }
                        if valid_hi < diff_len {
                            let v = *drp.add(valid_hi - 1);
                            for i in valid_hi..diff_len {
                                *drp.add(i) = v;
                            }
                        }
                        // 5-tap horizontal sum into hs[r * tw_vec .. +tw_vec]
                        let hdst = hsp.add(r * tw_vec);
                        let mut x = 0usize;
                        while x < tw_vec {
                            let s01 = _mm256_add_ps(_mm256_loadu_ps(drp.add(x)), _mm256_loadu_ps(drp.add(x + 1)));
                            let s23 = _mm256_add_ps(_mm256_loadu_ps(drp.add(x + 2)), _mm256_loadu_ps(drp.add(x + 3)));
                            let sum = _mm256_add_ps(_mm256_add_ps(s01, s23), _mm256_loadu_ps(drp.add(x + 4)));
                            _mm256_storeu_ps(hdst.add(x), sum);
                            x += 8;
                        }
                    }

                    for r in 0..rows {
                        let qbase = (r as isize + PAD as isize + dy) as usize * pw + (PAD as isize + dx) as usize;
                        let abase = r * tw_vec;
                        let hr0 = hsp.add(r * tw_vec);
                        let hr1 = hsp.add((r + 1) * tw_vec);
                        let hr2 = hsp.add((r + 2) * tw_vec);
                        let hr3 = hsp.add((r + 3) * tw_vec);
                        let hr4 = hsp.add((r + 4) * tw_vec);
                        let mut x = 0usize;
                        while x < tw_vec {
                            let d01 = _mm256_add_ps(_mm256_loadu_ps(hr0.add(x)), _mm256_loadu_ps(hr1.add(x)));
                            let d23 = _mm256_add_ps(_mm256_loadu_ps(hr2.add(x)), _mm256_loadu_ps(hr3.add(x)));
                            let d = _mm256_add_ps(_mm256_add_ps(d01, d23), _mm256_loadu_ps(hr4.add(x)));
                            let arg = _mm256_mul_ps(_mm256_max_ps(zero, _mm256_fmsub_ps(d, vnorm, vexpect)), vinv_h2);
                            let wt = exp_neg8(arg);
                            let qi = qbase + x;
                            let ai = abase + x;
                            _mm256_storeu_ps(
                                arp.add(ai),
                                _mm256_fmadd_ps(wt, _mm256_loadu_ps(trp.add(qi)), _mm256_loadu_ps(arp.add(ai))),
                            );
                            _mm256_storeu_ps(
                                agp.add(ai),
                                _mm256_fmadd_ps(wt, _mm256_loadu_ps(tgp.add(qi)), _mm256_loadu_ps(agp.add(ai))),
                            );
                            _mm256_storeu_ps(
                                abp.add(ai),
                                _mm256_fmadd_ps(wt, _mm256_loadu_ps(tbp.add(qi)), _mm256_loadu_ps(abp.add(ai))),
                            );
                            _mm256_storeu_ps(
                                aap.add(ai),
                                _mm256_fmadd_ps(wt, _mm256_loadu_ps(tap.add(qi)), _mm256_loadu_ps(aap.add(ai))),
                            );
                            _mm256_storeu_ps(wsp.add(ai), _mm256_add_ps(_mm256_loadu_ps(wsp.add(ai)), wt));
                            _mm256_storeu_ps(wmp.add(ai), _mm256_max_ps(_mm256_loadu_ps(wmp.add(ai)), wt));
                            x += 8;
                        }
                    }
                }
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_smooth {
    use crate::simd::neon::exp_neg4;
    use std::arch::aarch64::*;

    #[inline]
    #[target_feature(enable = "neon")]
    fn sort2(a: &mut float32x4_t, b: &mut float32x4_t) {
        let lo = vminnmq_f32(*a, *b);
        let hi = vmaxnmq_f32(*a, *b);
        *a = lo;
        *b = hi;
    }

    #[inline]
    #[target_feature(enable = "neon")]
    fn sort3(a: &mut float32x4_t, b: &mut float32x4_t, c: &mut float32x4_t) {
        sort2(a, b);
        sort2(b, c);
        sort2(a, b);
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn median9_row(p0: &[f32], p1: &[f32], p2: &[f32], dst: &mut [f32]) {
        let n = dst.len();
        let a0 = p0.as_ptr();
        let a1 = p1.as_ptr();
        let a2 = p2.as_ptr();
        let dp = dst.as_mut_ptr();
        let mut j = 0usize;
        while j + 4 <= n {
            let (mut v0, mut v1, mut v2, mut v3, mut v4, mut v5, mut v6, mut v7, mut v8) = unsafe {
                (
                    vld1q_f32(a0.add(j)),
                    vld1q_f32(a0.add(j + 4)),
                    vld1q_f32(a0.add(j + 8)),
                    vld1q_f32(a1.add(j)),
                    vld1q_f32(a1.add(j + 4)),
                    vld1q_f32(a1.add(j + 8)),
                    vld1q_f32(a2.add(j)),
                    vld1q_f32(a2.add(j + 4)),
                    vld1q_f32(a2.add(j + 8)),
                )
            };
            sort3(&mut v0, &mut v1, &mut v2);
            sort3(&mut v3, &mut v4, &mut v5);
            sort3(&mut v6, &mut v7, &mut v8);
            let mut lo = vmaxnmq_f32(vmaxnmq_f32(v0, v3), v6);
            let mut hi = vminnmq_f32(vminnmq_f32(v2, v5), v8);
            sort3(&mut v1, &mut v4, &mut v7);
            let mut mid = v4;
            sort3(&mut lo, &mut mid, &mut hi);
            unsafe { vst1q_f32(dp.add(j), mid) };
            j += 4;
        }
        if j < n {
            super::median9_row_scalar(&p0[j..], &p1[j..], &p2[j..], &mut dst[j..]);
        }
    }

    #[inline]
    #[target_feature(enable = "neon")]
    unsafe fn peel_min_max(buf: &mut [float32x4_t], m: usize) {
        // Bubble max to buf[m - 1]
        for i in 0..m - 1 {
            let (a, b) = unsafe { (*buf.get_unchecked(i), *buf.get_unchecked(i + 1)) };
            let lo = vminnmq_f32(a, b);
            let hi = vmaxnmq_f32(a, b);
            unsafe {
                *buf.get_unchecked_mut(i) = lo;
                *buf.get_unchecked_mut(i + 1) = hi;
            }
        }
        // Bubble min to buf[0] over 0..m-1, leaving remaining m-2 elements in 1..m-1.
        for i in (0..m - 2).rev() {
            let (a, b) = unsafe { (*buf.get_unchecked(i), *buf.get_unchecked(i + 1)) };
            let lo = vminnmq_f32(a, b);
            let hi = vmaxnmq_f32(a, b);
            unsafe {
                *buf.get_unchecked_mut(i) = lo;
                *buf.get_unchecked_mut(i + 1) = hi;
            }
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn median21_row(pads: &[Vec<f32>; 5], dst: &mut [f32]) {
        let n = dst.len();
        let p0 = pads[0].as_ptr();
        let p1 = pads[1].as_ptr();
        let p2 = pads[2].as_ptr();
        let p3 = pads[3].as_ptr();
        let p4 = pads[4].as_ptr();
        let dp = dst.as_mut_ptr();
        let mut j = 0usize;
        while j + 4 <= n {
            let mut buf = unsafe {
                [
                    vld1q_f32(p0.add(j + 4)),
                    vld1q_f32(p0.add(j + 8)),
                    vld1q_f32(p0.add(j + 12)),
                    vld1q_f32(p1.add(j)),
                    vld1q_f32(p1.add(j + 4)),
                    vld1q_f32(p1.add(j + 8)),
                    vld1q_f32(p1.add(j + 12)),
                    vld1q_f32(p1.add(j + 16)),
                    vld1q_f32(p2.add(j)),
                    vld1q_f32(p2.add(j + 4)),
                    vld1q_f32(p2.add(j + 8)),
                    vld1q_f32(p2.add(j + 12)),
                ]
            };
            let rest = unsafe {
                [
                    vld1q_f32(p2.add(j + 16)),
                    vld1q_f32(p3.add(j)),
                    vld1q_f32(p3.add(j + 4)),
                    vld1q_f32(p3.add(j + 8)),
                    vld1q_f32(p3.add(j + 12)),
                    vld1q_f32(p3.add(j + 16)),
                    vld1q_f32(p4.add(j + 4)),
                    vld1q_f32(p4.add(j + 8)),
                    vld1q_f32(p4.add(j + 12)),
                ]
            };
            let mut m = 12usize;
            for &nv in &rest {
                unsafe { peel_min_max(&mut buf, m) };
                buf[0] = nv;
                m -= 1;
            }
            let mut a = buf[0];
            let mut b = buf[1];
            let mut c = buf[2];
            sort3(&mut a, &mut b, &mut c);
            unsafe { vst1q_f32(dp.add(j), b) };
            j += 4;
        }
        if j < n {
            let mut v = [0.0f32; 21];
            while j < n {
                v[0] = pads[0][j + 4];
                v[1] = pads[0][j + 8];
                v[2] = pads[0][j + 12];
                v[3] = pads[1][j];
                v[4] = pads[1][j + 4];
                v[5] = pads[1][j + 8];
                v[6] = pads[1][j + 12];
                v[7] = pads[1][j + 16];
                v[8] = pads[2][j];
                v[9] = pads[2][j + 4];
                v[10] = pads[2][j + 8];
                v[11] = pads[2][j + 12];
                v[12] = pads[2][j + 16];
                v[13] = pads[3][j];
                v[14] = pads[3][j + 4];
                v[15] = pads[3][j + 8];
                v[16] = pads[3][j + 12];
                v[17] = pads[3][j + 16];
                v[18] = pads[4][j + 4];
                v[19] = pads[4][j + 8];
                v[20] = pads[4][j + 12];
                v.select_nth_unstable_by(10, f32::total_cmp);
                dst[j] = v[10];
                j += 1;
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub unsafe fn nl_means_tile(
        tr: &[f32],
        tg: &[f32],
        tb: &[f32],
        ta: &[f32],
        acc_r: &mut [f32],
        acc_g: &mut [f32],
        acc_b: &mut [f32],
        acc_a: &mut [f32],
        wsum: &mut [f32],
        wmax: &mut [f32],
        diff_row: &mut [f32],
        hs: &mut [f32],
        rows: usize,
        tw: usize,
        tw_vec: usize,
        pw: usize,
        valid_lo: usize,
        valid_hi: usize,
        norm: f32,
        expect: f32,
        inv_h2: f32,
    ) {
        const S: isize = 3;
        const P: usize = 2;
        const PAD: usize = 5;
        let ext = rows + 2 * P;
        let diff_len = tw + 2 * P;
        let vnorm = vdupq_n_f32(norm);
        let vneg_expect = vdupq_n_f32(-expect);
        let vinv_h2 = vdupq_n_f32(inv_h2);
        let zero = vdupq_n_f32(0.0);
        let trp = tr.as_ptr();
        let tgp = tg.as_ptr();
        let tbp = tb.as_ptr();
        let tap = ta.as_ptr();
        let drp = diff_row.as_mut_ptr();
        let hsp = hs.as_mut_ptr();
        let arp = acc_r.as_mut_ptr();
        let agp = acc_g.as_mut_ptr();
        let abp = acc_b.as_mut_ptr();
        let aap = acc_a.as_mut_ptr();
        let wsp = wsum.as_mut_ptr();
        let wmp = wmax.as_mut_ptr();

        for dy in -S..=S {
            for dx in -S..=S {
                if dx == 0 && dy == 0 {
                    continue;
                }
                for r in 0..ext {
                    let ay = r + S as usize;
                    let by = (ay as isize + dy) as usize;
                    let a0 = ay * pw + S as usize;
                    let b0 = by * pw + (S + dx) as usize;
                    let mut k = valid_lo;
                    while k + 4 <= valid_hi {
                        let (ar, br, ag, bg, ab, bb, aa, ba) = unsafe {
                            (
                                vld1q_f32(trp.add(a0 + k)),
                                vld1q_f32(trp.add(b0 + k)),
                                vld1q_f32(tgp.add(a0 + k)),
                                vld1q_f32(tgp.add(b0 + k)),
                                vld1q_f32(tbp.add(a0 + k)),
                                vld1q_f32(tbp.add(b0 + k)),
                                vld1q_f32(tap.add(a0 + k)),
                                vld1q_f32(tap.add(b0 + k)),
                            )
                        };
                        let dr = vsubq_f32(ar, br);
                        let dg = vsubq_f32(ag, bg);
                        let db = vsubq_f32(ab, bb);
                        let da = vsubq_f32(aa, ba);
                        let s = vfmaq_f32(vfmaq_f32(vfmaq_f32(vmulq_f32(da, da), db, db), dg, dg), dr, dr);
                        unsafe { vst1q_f32(drp.add(k), s) };
                        k += 4;
                    }
                    while k < valid_hi {
                        unsafe {
                            let dr = *trp.add(a0 + k) - *trp.add(b0 + k);
                            let dg = *tgp.add(a0 + k) - *tgp.add(b0 + k);
                            let db = *tbp.add(a0 + k) - *tbp.add(b0 + k);
                            let da = *tap.add(a0 + k) - *tap.add(b0 + k);
                            *drp.add(k) = dr * dr + dg * dg + db * db + da * da;
                        }
                        k += 1;
                    }
                    if valid_lo > 0 {
                        unsafe {
                            let v = *drp.add(valid_lo);
                            for i in 0..valid_lo {
                                *drp.add(i) = v;
                            }
                        }
                    }
                    if valid_hi < diff_len {
                        unsafe {
                            let v = *drp.add(valid_hi - 1);
                            for i in valid_hi..diff_len {
                                *drp.add(i) = v;
                            }
                        }
                    }
                    // 5-tap horizontal sum into hs[r * tw_vec .. +tw_vec]
                    let hdst = unsafe { hsp.add(r * tw_vec) };
                    let mut x = 0usize;
                    while x < tw_vec {
                        let (d0, d1, d2, d3, d4) = unsafe {
                            (
                                vld1q_f32(drp.add(x)),
                                vld1q_f32(drp.add(x + 1)),
                                vld1q_f32(drp.add(x + 2)),
                                vld1q_f32(drp.add(x + 3)),
                                vld1q_f32(drp.add(x + 4)),
                            )
                        };
                        let sum = vaddq_f32(vaddq_f32(vaddq_f32(d0, d1), vaddq_f32(d2, d3)), d4);
                        unsafe { vst1q_f32(hdst.add(x), sum) };
                        x += 4;
                    }
                }

                for r in 0..rows {
                    let qbase = (r as isize + PAD as isize + dy) as usize * pw + (PAD as isize + dx) as usize;
                    let abase = r * tw_vec;
                    let (hr0, hr1, hr2, hr3, hr4) = unsafe {
                        (
                            hsp.add(r * tw_vec),
                            hsp.add((r + 1) * tw_vec),
                            hsp.add((r + 2) * tw_vec),
                            hsp.add((r + 3) * tw_vec),
                            hsp.add((r + 4) * tw_vec),
                        )
                    };
                    let mut x = 0usize;
                    while x < tw_vec {
                        let (h0, h1, h2, h3, h4) = unsafe {
                            (
                                vld1q_f32(hr0.add(x)),
                                vld1q_f32(hr1.add(x)),
                                vld1q_f32(hr2.add(x)),
                                vld1q_f32(hr3.add(x)),
                                vld1q_f32(hr4.add(x)),
                            )
                        };
                        let d = vaddq_f32(vaddq_f32(vaddq_f32(h0, h1), vaddq_f32(h2, h3)), h4);
                        let arg = vmulq_f32(vmaxnmq_f32(zero, vfmaq_f32(vneg_expect, d, vnorm)), vinv_h2);
                        let wt = unsafe { exp_neg4(arg) };
                        let qi = qbase + x;
                        let ai = abase + x;
                        let (vr, vg, vb, va, ar, ag, ab, aa, ws, wm) = unsafe {
                            (
                                vld1q_f32(trp.add(qi)),
                                vld1q_f32(tgp.add(qi)),
                                vld1q_f32(tbp.add(qi)),
                                vld1q_f32(tap.add(qi)),
                                vld1q_f32(arp.add(ai)),
                                vld1q_f32(agp.add(ai)),
                                vld1q_f32(abp.add(ai)),
                                vld1q_f32(aap.add(ai)),
                                vld1q_f32(wsp.add(ai)),
                                vld1q_f32(wmp.add(ai)),
                            )
                        };
                        unsafe {
                            vst1q_f32(arp.add(ai), vfmaq_f32(ar, wt, vr));
                            vst1q_f32(agp.add(ai), vfmaq_f32(ag, wt, vg));
                            vst1q_f32(abp.add(ai), vfmaq_f32(ab, wt, vb));
                            vst1q_f32(aap.add(ai), vfmaq_f32(aa, wt, va));
                            vst1q_f32(wsp.add(ai), vaddq_f32(ws, wt));
                            vst1q_f32(wmp.add(ai), vmaxnmq_f32(wm, wt));
                        }
                        x += 4;
                    }
                }
            }
        }
    }
}

fn denoise(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let s = p.f("strength") as f32;
    let color = p.f("color") as f32;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if s <= 0.0 || w < 3 || h < 3 {
        return Ok(Value::None);
    }
    let sigma = noise_sigma(&layer.data, w, h).max(1e-3);
    // Per-channel noise is somewhat larger than the luma estimate; three of the four
    // channels carry it.
    let var = (1.2 * sigma).powi(2);
    let expect = 2.0 * var * 0.75 * s;
    let k = 0.3 + 2.2 * s;
    let h2 = k * k * var;
    let mut out = nl_means(&layer.data, w, h, h2, expect);
    if color > 0.0 {
        // Color noise lives at a coarser scale than luminance noise: smooth the
        // chroma (color minus its luma) with an edge-aware filter, keep the luma.
        let r = (1.0 + 4.0 * color).round() as usize;
        let mut chroma = vec![0.0f32; w * h * 4];
        par::bands_mut(&mut chroma, w * 4, 16, |y0, band| {
            let base = y0 * w * 4;
            for (k, ch) in band.chunks_exact_mut(4).enumerate() {
                let o = base + k * 4;
                let l = luma([out[o], out[o + 1], out[o + 2]]);
                ch[0] = out[o] - l;
                ch[1] = out[o + 1] - l;
                ch[2] = out[o + 2] - l;
                ch[3] = l;
            }
        });
        let eps = (sigma * (2.0 + 6.0 * color)).powi(2);
        let sm = guided4(&chroma, w, h, r, eps);
        par::bands_mut(&mut out, w * 4, 16, |y0, band| {
            let base = y0 * w * 4;
            for (k, px) in band.chunks_exact_mut(4).enumerate() {
                let o = base + k * 4;
                let l = chroma[o + 3];
                // Smoothed chroma lands in proportion to the pixel's coverage, so no
                // color spreads into empty pixels.
                let a = px[3].clamp(0.0, 1.0);
                px[0] = chroma[o] + (sm[o] - chroma[o]) * a + l;
                px[1] = chroma[o + 1] + (sm[o + 1] - chroma[o + 1]) * a + l;
                px[2] = chroma[o + 2] + (sm[o + 2] - chroma[o + 2]) * a + l;
            }
        });
    }
    // Keep a little of the removed fine noise: fully cleaned skin and sky read as
    // waxy, and a trace of fine texture hides the faint blotches no denoiser removes.
    let keep = 0.14 * (1.0 - 0.4 * s.min(1.0));
    let src = &layer.data;
    par::chunks_mut(&mut out, 4 * 4096, |ci, ch| {
        let base = ci * 4 * 4096;
        for (k, px) in ch.chunks_exact_mut(4).enumerate() {
            for c in 0..3 {
                let o = base + k * 4 + c;
                px[c] += (src[o] - px[c]) * keep;
            }
        }
    });
    layer.data = out;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Remove dust

/// Dust and scratch removal.
pub const REMOVE_DUST: OpSpec = OpSpec {
    name: "remove_dust",
    family: F,
    kind: OpKind::Filter,
    doc: "Removes dust, specks and thin scratches: pixels that stand out from the median of their neighborhood by more than the threshold are replaced; everything else is left untouched.",
    params: &[
        ParamSpec::length("radius", 3.0)
            .range(0.0, 100.0)
            .sweep(1.0, 8.0)
            .doc("Largest speck size to remove, in document units."),
        ParamSpec::float("threshold", 0.08)
            .range(0.0, 1.0)
            .sweep(0.0, 0.3)
            .doc("How far (0..1) a pixel must stand out to count as dust."),
    ],
    run: remove_dust,
};

fn remove_dust(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let t = p.f("threshold") as f32;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    // No speck is smaller than nothing.
    if !(r > 0.0) || w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let med = median4(&layer.data, w, h, r.max(1.0));
    // A pixel is dust where it differs from the median; grow that decision by one
    // pixel so speck edges go too.
    let n = w * h;
    let mut hit = vec![0.0f32; n];
    par::rows_mut(&mut hit, w, |y, row| {
        for x in 0..w {
            let i = (y * w + x) * 4;
            let mut d = 0.0f32;
            for c in 0..4 {
                d = d.max((layer.data[i + c] - med[i + c]).abs());
            }
            row[x] = smoothstep(t, t * 1.5 + 0.01, d);
        }
    });
    let grown = crate::morph::max_filter1(&hit, w, h, 1);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let k = grown[y * w + x];
            if k > 0.0 {
                let i = (y * w + x) * 4;
                for c in 0..4 {
                    row[x * 4 + c] += (med[i + c] - row[x * 4 + c]) * k;
                }
            }
        }
    });
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute_median(src: &[f32], w: usize, h: usize, ri: isize) -> Vec<f32> {
        let rr = (ri as f32 + 0.5).powi(2);
        let mut out = vec![0.0f32; src.len()];
        for y in 0..h as isize {
            for x in 0..w as isize {
                for c in 0..4 {
                    let mut v = Vec::new();
                    for dy in -ri..=ri {
                        let hw = ((rr - (dy * dy) as f32).max(0.0)).sqrt().floor() as isize;
                        for dx in -hw..=hw {
                            let sx = (x + dx).clamp(0, w as isize - 1) as usize;
                            let sy = (y + dy).clamp(0, h as isize - 1) as usize;
                            v.push(src[(sy * w + sx) * 4 + c]);
                        }
                    }
                    v.sort_by(|a, b| a.partial_cmp(b).unwrap());
                    out[((y as usize) * w + x as usize) * 4 + c] = v[v.len() / 2];
                }
            }
        }
        out
    }

    #[test]
    fn median_matches_brute_force_at_every_radius_and_width() {
        for &(w, h) in &[(37usize, 23usize), (1, 9), (9, 1), (17, 40)] {
            let mut r = doodla_core::rng::rng(3, 0);
            let src: Vec<f32> = (0..w * h * 4).map(|_| r.f32()).collect();
            for ri in 1..=6isize {
                let got = median4(&src, w, h, ri as f32);
                let want = brute_median(&src, w, h, ri);
                // The histogram resolves values to a 1024th of the range.
                let err = got.iter().zip(&want).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 2.5 / 1024.0, "{w}x{h} r={ri} err={err}");
            }
        }
    }

    #[test]
    fn median_removes_a_speck_and_keeps_an_edge() {
        let (w, h) = (32, 32);
        let mut d = vec![0.0f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let v = if x >= 16 { 1.0 } else { 0.2 };
                d[(y * w + x) * 4..(y * w + x) * 4 + 4].copy_from_slice(&[v, v, v, 1.0]);
            }
        }
        let s = (8 * w + 6) * 4;
        d[s] = 1.0;
        let m = median4(&d, w, h, 2.0);
        assert!((m[s] - 0.2).abs() < 0.01, "{}", m[s]);
        let e = (8 * w + 15) * 4;
        assert!((m[e] - 0.2).abs() < 0.01 && (m[e + 4] - 1.0).abs() < 0.01);
    }

    #[test]
    fn guided_keeps_flat_and_edges() {
        let (w, h) = (40, 10);
        let mut d = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                d[y * w + x] = if x >= 20 { 1.0 } else { 0.0 };
            }
        }
        let o = guided1(&d, w, h, 4, 0.01);
        assert!(o[5 * w + 18] < 0.05 && o[5 * w + 21] > 0.95);
    }

    #[test]
    fn exp_neg_is_accurate() {
        for i in 0..2000 {
            let x = i as f32 * 0.01;
            let (a, b) = (exp_neg(x), (-x).exp());
            assert!((a - b).abs() <= 2e-5 * b + 1e-30, "{x}: {a} {b}");
        }
    }

    #[test]
    fn noise_estimate_is_close() {
        let (w, h) = (128, 128);
        let mut r = doodla_core::rng::rng(3, 0);
        let d: Vec<f32> = (0..w * h)
            .flat_map(|_| {
                let v = 0.5 + 0.05 * r.normal() as f32;
                [v, v, v, 1.0]
            })
            .collect();
        let s = noise_sigma(&d, w, h);
        assert!((s - 0.05).abs() < 0.006, "{s}");
    }

    #[test]
    fn median4_r1_and_r2_match_exact_sort() {
        let (w, h) = (37, 29);
        let mut r = doodla_core::rng::rng(41, 0);
        let src: Vec<f32> = (0..w * h * 4).map(|_| r.f32()).collect();
        for &rad in &[1.0f32, 2.0] {
            let ri = rad as isize;
            let rr = (ri as f32 + 0.5).powi(2);
            let half: Vec<isize> =
                (-ri..=ri).map(|dy| ((rr - (dy * dy) as f32).max(0.0)).sqrt().floor() as isize).collect();
            let got = median4(&src, w, h, rad);
            for y in 0..h {
                for x in 0..w {
                    for c in 0..4 {
                        let mut vals = Vec::new();
                        for (k, &hw) in half.iter().enumerate() {
                            let yy = (y as isize + k as isize - ri).clamp(0, h as isize - 1) as usize;
                            for dx in -hw..=hw {
                                let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                                vals.push(src[(yy * w + xx) * 4 + c]);
                            }
                        }
                        vals.sort_by(f32::total_cmp);
                        let want = vals[vals.len() / 2];
                        let g = got[(y * w + x) * 4 + c];
                        assert!((g - want).abs() < 1e-6, "rad={rad} ({x},{y}) c={c}: got={g} want={want}");
                    }
                }
            }
        }
    }

    #[test]
    fn nl_means_matches_reference() {
        let (w, h) = (73, 41);
        let mut r = doodla_core::rng::rng(53, 0);
        let src: Vec<f32> = (0..w * h * 4).map(|_| r.f32()).collect();
        let h2 = 0.04;
        let expect = 0.005;
        let got = nl_means(&src, w, h, h2, expect);
        // Reference scalar calculation on selected interior and border pixels.
        let inv_h2 = 1.0 / h2;
        let norm = 1.0 / 100.0;
        let pix = |x: isize, y: isize| {
            let xx = x.clamp(0, w as isize - 1) as usize;
            let yy = y.clamp(0, h as isize - 1) as usize;
            (yy * w + xx) * 4
        };
        for &(x, y) in &[(0usize, 0usize), (1, 1), (2, 2), (35, 20), (63, 15), (64, 16), (w - 1, h - 1)] {
            let mut acc = [0.0f32; 4];
            let mut wsum = 0.0f32;
            let mut wmax = 0.0f32;
            for dy in -3..=3isize {
                for dx in -3..=3isize {
                    if dx == 0 && dy == 0 {
                        continue;
                    }
                    let mut d = 0.0f32;
                    for py in -2..=2isize {
                        for px in -2..=2isize {
                            let sx = (x as isize + px).clamp(0, w as isize - 1);
                            let sy = y as isize + py;
                            let a = pix(sx, sy);
                            let b = pix(sx + dx, sy + dy);
                            for c in 0..4 {
                                let e = src[a + c] - src[b + c];
                                d += e * e;
                            }
                        }
                    }
                    let wt = exp_neg((d * norm - expect).max(0.0) * inv_h2);
                    let q = pix(x as isize + dx, y as isize + dy);
                    for c in 0..4 {
                        acc[c] += wt * src[q + c];
                    }
                    wsum += wt;
                    wmax = wmax.max(wt);
                }
            }
            let wc = wmax.max(1e-3);
            let s = (y * w + x) * 4;
            for c in 0..4 {
                let want = (acc[c] + wc * src[s + c]) / (wsum + wc);
                let g = got[s + c];
                assert!((g - want).abs() < 2e-5, "({x},{y}) c={c}: got={g} want={want}");
            }
        }
    }
}
