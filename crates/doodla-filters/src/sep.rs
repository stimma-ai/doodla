//! Transpose-free AVX2-accelerated separable Gaussian, box, and fused guided filters.
//!
//! All filters process row bands in parallel (`doodla_core::par::bands_mut`) and tile
//! vertical passes across columns so working strips stay in L1 cache. Output is
//! deterministic across thread counts and matches `doodla_core::blur` edge modes.

use crate::simd;
use doodla_core::blur::{self as core_blur, Edge};
use doodla_core::par;

const REDUCE_ABOVE: f32 = 8.0;

#[inline]
fn edge_index(i: isize, n: usize, edge: Edge) -> Option<usize> {
    match edge {
        Edge::Transparent => (i >= 0 && (i as usize) < n).then_some(i as usize),
        Edge::Extend => Some(i.clamp(0, n as isize - 1) as usize),
        Edge::Wrap => Some(i.rem_euclid(n as isize) as usize),
    }
}

/// Half-kernel for a unit Gaussian integrated over each pixel (center at index 0,
/// symmetric tails at `1..=rad`), normalized so `w[0] + 2 * sum(w[1..]) == 1`.
pub fn gauss_half_kernel(sigma: f64) -> Vec<f32> {
    let rad = (sigma * 3.5).ceil().max(1.0) as i64;
    let cdf = |x: f64| 0.5 * (1.0 + core_blur::erf(x / (sigma * std::f64::consts::SQRT_2)));
    let k: Vec<f64> = (0..=rad).map(|i| cdf(i as f64 + 0.5) - cdf(i as f64 - 0.5)).collect();
    let sum = k[0] + 2.0 * k[1..].iter().sum::<f64>();
    let inv = 1.0 / sum;
    k.into_iter().map(|v| (v * inv) as f32).collect()
}

/// Largest reduction factor worth using on a `w x h` image: past the point where the
/// whole image fits in one cell, coarser grids only scan more virtual edge pixels.
fn factor_cap(w: usize, h: usize) -> usize {
    w.max(h).max(1).next_power_of_two()
}

fn reduce_factor(sigma: f32, w: usize, h: usize) -> usize {
    let cap = factor_cap(w, h);
    let mut f = 1;
    while sigma / f as f32 >= REDUCE_ABOVE && f < cap {
        f *= 2;
    }
    f
}

/// A box-reduced copy of an image: `w x h` cells of `f x f` source pixels. The grid is
/// centered on the source, so a mirrored image reduces to a mirrored grid: `ox`, `oy`
/// say how far the first cell starts before the first source pixel (a multiple of half
/// a pixel), and `vx`, `vy` how much variance the box averaging adds, in source pixels
/// squared.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    pub w: usize,
    pub h: usize,
    pub f: usize,
    pub ox: f32,
    pub oy: f32,
    pub vx: f32,
    pub vy: f32,
}

impl Grid {
    /// The grid of an image that was not reduced.
    pub fn identity(w: usize, h: usize) -> Self {
        Grid { w, h, f: 1, ox: 0.0, oy: 0.0, vx: 0.0, vy: 0.0 }
    }
}

/// Taps of a centered box reduction along one axis of `n` pixels: for every cell, `k`
/// (source index, weight) pairs. Returns the cell count, the offset, the variance and
/// the taps.
/// Cells, offset, variance, taps per cell and the taps of one reduced axis.
type AxisTaps = (usize, f32, f32, usize, Vec<(Option<usize>, f32)>);

fn axis_taps(n: usize, f: usize, edge: Edge) -> AxisTaps {
    // One extra cell on each side lies wholly outside the image. With extended edges it
    // holds only edge pixels, so extending the reduced grid repeats the edge pixel
    // rather than an average of the pixels next to it; with either edge rule it gives
    // the expansion a blurred value to interpolate toward just past the edge.
    let cells = n.div_ceil(f) + if edge == Edge::Wrap { 0 } else { 2 };
    let pad = cells * f - n;
    let inv = 1.0 / f as f32;
    let box_var = ((f * f) as f32 - 1.0) / 12.0;
    let mut taps = Vec::new();
    if pad.is_multiple_of(2) {
        let o = (pad / 2) as isize;
        for j in 0..cells {
            let s = (j * f) as isize - o;
            for a in 0..f as isize {
                taps.push((edge_index(s + a, n, edge), inv));
            }
        }
        (cells, o as f32, box_var, f, taps)
    } else {
        // The grid starts half a pixel into a source pixel: the cells share their
        // boundary pixels at half weight (the box convolved with a 2-tap average).
        let o = pad.div_ceil(2) as isize;
        for j in 0..cells {
            let s = (j * f) as isize - o;
            taps.push((edge_index(s, n, edge), 0.5 * inv));
            for a in 1..f as isize {
                taps.push((edge_index(s + a, n, edge), inv));
            }
            taps.push((edge_index(s + f as isize, n, edge), 0.5 * inv));
        }
        (cells, pad as f32 * 0.5, box_var + 0.25, f + 1, taps)
    }
}

/// Box-reduces a `C`-channel image by `f` on a centered grid (see [`Grid`]).
pub fn reduce_centered<const C: usize>(src: &[f32], w: usize, h: usize, f: usize, edge: Edge) -> (Vec<f32>, Grid) {
    if f <= 1 {
        return (src[..w * h * C].to_vec(), Grid::identity(w, h));
    }
    let (rw, ox, vx, kx, tx) = axis_taps(w, f, edge);
    let (rh, oy, vy, ky, ty) = axis_taps(h, f, edge);
    let mut out = vec![0.0f32; rw * rh * C];
    let stride = w * C;
    par::bands_mut(&mut out, rw * C, 16, |j0, band| {
        for (dj, row) in band.chunks_exact_mut(rw * C).enumerate() {
            let j = j0 + dj;
            row.fill(0.0);
            for &(y, wy) in &ty[j * ky..(j + 1) * ky] {
                let Some(y) = y else { continue };
                let srow = &src[y * stride..(y + 1) * stride];
                for i in 0..rw {
                    let mut acc = [0.0f32; C];
                    for &(x, wx) in &tx[i * kx..(i + 1) * kx] {
                        if let Some(x) = x {
                            let p = &srow[x * C..x * C + C];
                            for c in 0..C {
                                acc[c] += wx * p[c];
                            }
                        }
                    }
                    let d = &mut row[i * C..i * C + C];
                    for c in 0..C {
                        d[c] += wy * acc[c];
                    }
                }
            }
        }
    });
    (out, Grid { w: rw, h: rh, f, ox, oy, vx, vy })
}

/// Fast 2x2 box downsampling of a `C`-channel buffer.
pub fn reduce2<const C: usize>(src: &[f32], w: usize, h: usize, edge: Edge) -> (Vec<f32>, usize, usize) {
    let (rw, rh) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = vec![0.0f32; rw * rh * C];
    let inner_w = w / 2;
    let inner_h = h / 2;
    par::bands_mut(&mut out, rw * C, 16, |j0, band| {
        for (dj, row) in band.chunks_exact_mut(rw * C).enumerate() {
            let j = j0 + dj;
            if j < inner_h {
                let r0 = &src[(2 * j) * w * C..(2 * j + 1) * w * C];
                let r1 = &src[(2 * j + 1) * w * C..(2 * j + 2) * w * C];
                for i in 0..inner_w {
                    let a = 2 * i * C;
                    let b = a + C;
                    let d = i * C;
                    for c in 0..C {
                        row[d + c] = 0.25 * (r0[a + c] + r0[b + c] + r1[a + c] + r1[b + c]);
                    }
                }
                for i in inner_w..rw {
                    let mut acc = [0.0f32; C];
                    for dx in 0..2 {
                        if let Some(x) = edge_index((2 * i + dx) as isize, w, edge) {
                            for c in 0..C {
                                acc[c] += r0[x * C + c] + r1[x * C + c];
                            }
                        }
                    }
                    for c in 0..C {
                        row[i * C + c] = acc[c] * 0.25;
                    }
                }
            } else {
                for i in 0..rw {
                    let mut acc = [0.0f32; C];
                    for dy in 0..2 {
                        let Some(y) = edge_index((2 * j + dy) as isize, h, edge) else { continue };
                        let srow = &src[y * w * C..(y + 1) * w * C];
                        for dx in 0..2 {
                            if let Some(x) = edge_index((2 * i + dx) as isize, w, edge) {
                                for c in 0..C {
                                    acc[c] += srow[x * C + c];
                                }
                            }
                        }
                    }
                    for c in 0..C {
                        row[i * C + c] = acc[c] * 0.25;
                    }
                }
            }
        }
    });
    (out, rw, rh)
}

fn reduce_f<const C: usize>(src: &[f32], w: usize, h: usize, f: usize, edge: Edge) -> (Vec<f32>, usize, usize) {
    if f == 2 {
        return reduce2::<C>(src, w, h, edge);
    }
    let (rw, rh) = (w.div_ceil(f), h.div_ceil(f));
    let mut out = vec![0.0f32; rw * rh * C];
    let norm = 1.0 / (f * f) as f32;
    par::bands_mut(&mut out, rw * C, 16, |j0, band| {
        for (dj, row) in band.chunks_exact_mut(rw * C).enumerate() {
            let j = j0 + dj;
            row.fill(0.0);
            for b in 0..f {
                let Some(y) = edge_index((j * f + b) as isize, h, edge) else { continue };
                let srow = &src[y * w * C..(y + 1) * w * C];
                for i in 0..rw {
                    let mut acc = [0.0f32; C];
                    let x0 = i * f;
                    if x0 + f <= w {
                        for a in 0..f {
                            let k = (x0 + a) * C;
                            for c in 0..C {
                                acc[c] += srow[k + c];
                            }
                        }
                    } else {
                        for a in 0..f {
                            if let Some(x) = edge_index((x0 + a) as isize, w, edge) {
                                let k = x * C;
                                for c in 0..C {
                                    acc[c] += srow[k + c];
                                }
                            }
                        }
                    }
                    for c in 0..C {
                        row[i * C + c] += acc[c] * norm;
                    }
                }
            }
        }
    });
    (out, rw, rh)
}

/// Bilinear expansion of a grid reduced by `f` from its first pixel (no centering).
pub fn expand_f<const C: usize>(
    small: &[f32],
    rw: usize,
    rh: usize,
    f: usize,
    dst: &mut [f32],
    w: usize,
    h: usize,
    edge: Edge,
) {
    let g = Grid { w: rw, h: rh, f, ox: 0.0, oy: 0.0, vx: 0.0, vy: 0.0 };
    expand_grid::<C>(small, g, dst, w, h, edge);
}

/// Bilinear expansion of a reduced grid back onto the `w x h` source grid.
pub fn expand_grid<const C: usize>(small: &[f32], g: Grid, dst: &mut [f32], w: usize, h: usize, edge: Edge) {
    let (rw, rh, f) = (g.w, g.h, g.f);
    let taps = |n: usize, rn: usize, o: f32| -> Vec<(Option<usize>, Option<usize>, f32)> {
        (0..n)
            .map(|x| {
                let u = (x as f32 + 0.5 + o) / f as f32 - 0.5;
                let i0 = u.floor();
                (edge_index(i0 as isize, rn, edge), edge_index(i0 as isize + 1, rn, edge), u - i0)
            })
            .collect()
    };
    let tx = taps(w, rw, g.ox);
    let ty = taps(h, rh, g.oy);
    let zero = [0.0f32; C];
    par::bands_mut(dst, w * C, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w * C).enumerate() {
            let (r0, r1, t) = ty[y0 + dy];
            let a = r0.map(|r| &small[r * rw * C..(r + 1) * rw * C]);
            let b = r1.map(|r| &small[r * rw * C..(r + 1) * rw * C]);
            if let (Some(ra), Some(rb)) = (a, b) {
                let omt = 1.0 - t;
                for (x, &(c0, c1, s)) in tx.iter().enumerate() {
                    if let (Some(i0), Some(i1)) = (c0, c1) {
                        let oms = 1.0 - s;
                        let (w00, w01, w10, w11) = (oms * omt, s * omt, oms * t, s * t);
                        let (k0, k1, d) = (i0 * C, i1 * C, x * C);
                        for c in 0..C {
                            row[d + c] = w00 * ra[k0 + c] + w01 * ra[k1 + c] + w10 * rb[k0 + c] + w11 * rb[k1 + c];
                        }
                    } else {
                        let px = |r: &[f32], c: Option<usize>| -> [f32; C] {
                            c.map_or(zero, |c| r[c * C..c * C + C].try_into().unwrap())
                        };
                        let (p00, p01, p10, p11) = (px(ra, c0), px(ra, c1), px(rb, c0), px(rb, c1));
                        for c in 0..C {
                            let top = p00[c] + (p01[c] - p00[c]) * s;
                            let bot = p10[c] + (p11[c] - p10[c]) * s;
                            row[x * C + c] = top + (bot - top) * t;
                        }
                    }
                }
            } else {
                for (x, &(c0, c1, s)) in tx.iter().enumerate() {
                    let px = |rowo: Option<&[f32]>, c: Option<usize>| -> [f32; C] {
                        match (rowo, c) {
                            (Some(r), Some(c)) => r[c * C..c * C + C].try_into().unwrap(),
                            _ => zero,
                        }
                    };
                    let (p00, p01, p10, p11) = (px(a, c0), px(a, c1), px(b, c0), px(b, c1));
                    for c in 0..C {
                        let top = p00[c] + (p01[c] - p00[c]) * s;
                        let bot = p10[c] + (p11[c] - p10[c]) * s;
                        row[x * C + c] = top + (bot - top) * t;
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Direct separable Gaussian (transpose-free, AVX2-accelerated)

/// Gaussian blur from `src` into `dst`, using `tmp` (len >= `w * h * C`) as scratch.
/// `src` and `dst` may NOT alias; use [`gauss_planes_in_place`] when blurring in place.
pub fn gauss_planes_into<const C: usize>(
    src: &[f32],
    dst: &mut [f32],
    tmp: &mut [f32],
    w: usize,
    h: usize,
    sigma: f32,
    edge: Edge,
) {
    if w == 0 || h == 0 || !(sigma > 0.0) {
        dst[..w * h * C].copy_from_slice(&src[..w * h * C]);
        return;
    }
    // The centered reduction grid does not tile; the core kernel wraps at any size.
    if edge == Edge::Wrap {
        dst[..w * h * C].copy_from_slice(&src[..w * h * C]);
        return core_blur::gaussian_planes::<C>(&mut dst[..w * h * C], w, h, sigma, sigma, edge);
    }
    let f = reduce_factor(sigma, w, h);
    if f == 1 {
        dst[..w * h * C].copy_from_slice(&src[..w * h * C]);
        core_blur::gaussian_planes::<C>(&mut dst[..w * h * C], w, h, sigma, sigma, edge);
        let _ = tmp;
        return;
    }
    let (mut small, g) = reduce_centered::<C>(src, w, h, f, edge);
    blur_reduced::<C>(&mut small, g, sigma, edge);
    expand_grid::<C>(&small, g, dst, w, h, edge);
}

/// Blurs a reduced grid so that, once bilinearly expanded, the whole chain has
/// deviation `sigma` (source pixels) along both axes.
fn blur_reduced<const C: usize>(small: &mut [f32], g: Grid, sigma: f32, edge: Edge) {
    let f2 = (g.f * g.f) as f32;
    let rest = |v: f32| ((sigma * sigma - v - f2 / 6.0).max(0.0)).sqrt() / g.f as f32;
    let (rx, ry) = (rest(g.vx), rest(g.vy));
    let mut stmp = vec![0.0f32; g.w * g.h * C];
    if rx > 1e-3 {
        gauss_h::<C>(small, &mut stmp, g.w, g.h, &gauss_half_kernel(rx as f64), edge);
    } else {
        stmp.copy_from_slice(small);
    }
    if ry > 1e-3 {
        gauss_v::<C>(&stmp, small, g.w, g.h, &gauss_half_kernel(ry as f64), edge);
    } else {
        small.copy_from_slice(&stmp);
    }
}

/// Direct Gaussian blur in place, reusing `tmp` (`len >= w * h * C`).
pub fn gauss_planes_in_place<const C: usize>(
    data: &mut [f32],
    tmp: &mut [f32],
    w: usize,
    h: usize,
    sigma: f32,
    edge: Edge,
) {
    if w == 0 || h == 0 || !(sigma > 0.0) {
        return;
    }
    // The centered reduction grid does not tile; the core kernel wraps at any size.
    // TODO(consolidate): move the centered reduction into the core kernel.
    if edge == Edge::Wrap {
        return core_blur::gaussian_planes::<C>(data, w, h, sigma, sigma, edge);
    }
    let f = reduce_factor(sigma, w, h);
    if f == 1 {
        core_blur::gaussian_planes::<C>(&mut data[..w * h * C], w, h, sigma, sigma, edge);
        let _ = tmp;
        return;
    }
    let (mut small, g) = reduce_centered::<C>(data, w, h, f, edge);
    blur_reduced::<C>(&mut small, g, sigma, edge);
    expand_grid::<C>(&small, g, data, w, h, edge);
}

/// Direct (unreduced) Gaussian from `src` into `dst` using `tmp` (`len >= w * h * C`).
/// Used by `blur_varying` where the caller manages pyramid reduction directly.
pub fn gauss_direct_into<const C: usize>(
    src: &[f32],
    dst: &mut [f32],
    tmp: &mut [f32],
    w: usize,
    h: usize,
    half_k: &[f32],
    edge: Edge,
) {
    gauss_h::<C>(src, tmp, w, h, half_k, edge);
    gauss_v::<C>(tmp, dst, w, h, half_k, edge);
}

/// Separable Gaussian from `src` into `dst` with its own kernel per axis (`None`
/// leaves that axis unblurred), using `tmp` (`len >= w * h * C`).
pub fn gauss_direct_xy_into<const C: usize>(
    src: &[f32],
    dst: &mut [f32],
    tmp: &mut [f32],
    w: usize,
    h: usize,
    hx: Option<&[f32]>,
    hy: Option<&[f32]>,
    edge: Edge,
) {
    let n = w * h * C;
    match hx {
        Some(k) => gauss_h::<C>(src, tmp, w, h, k, edge),
        None => tmp[..n].copy_from_slice(&src[..n]),
    }
    match hy {
        Some(k) => gauss_v::<C>(tmp, dst, w, h, k, edge),
        None => dst[..n].copy_from_slice(&tmp[..n]),
    }
}

fn fill_pad<const C: usize>(src_row: &[f32], pad: &mut [f32], w: usize, rad: usize, edge: Edge) {
    let stride = w * C;
    pad[rad * C..rad * C + stride].copy_from_slice(src_row);
    match edge {
        Edge::Transparent => {
            pad[..rad * C].fill(0.0);
            pad[rad * C + stride..].fill(0.0);
        }
        Edge::Extend => {
            let first = &src_row[..C];
            let last = &src_row[(w - 1) * C..w * C];
            for i in 0..rad {
                pad[i * C..i * C + C].copy_from_slice(first);
                let r = (rad + w + i) * C;
                pad[r..r + C].copy_from_slice(last);
            }
        }
        Edge::Wrap => {
            let wi = w as isize;
            for i in 0..rad {
                let lx = (i as isize - rad as isize).rem_euclid(wi) as usize;
                pad[i * C..i * C + C].copy_from_slice(&src_row[lx * C..lx * C + C]);
                let rx = (w + i) % w;
                let r = (rad + w + i) * C;
                pad[r..r + C].copy_from_slice(&src_row[rx * C..rx * C + C]);
            }
        }
    }
}

fn gauss_h<const C: usize>(src: &[f32], dst: &mut [f32], w: usize, h: usize, half_k: &[f32], edge: Edge) {
    let rad = half_k.len() - 1;
    let stride = w * C;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = simd::has_neon();
    par::bands_mut(&mut dst[..h * stride], stride, 16, |y0, band| {
        let mut pad = vec![0.0f32; (w + 2 * rad) * C];
        for (dy, drow) in band.chunks_exact_mut(stride).enumerate() {
            let y = y0 + dy;
            fill_pad::<C>(&src[y * stride..(y + 1) * stride], &mut pad, w, rad, edge);
            #[cfg(target_arch = "x86_64")]
            if use_avx2 {
                unsafe { avx2_sep::convolve_h_sym::<C>(&pad, drow, stride, rad, half_k) };
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if use_neon {
                unsafe { neon_sep::convolve_h_sym::<C>(&pad, drow, stride, rad, half_k) };
                continue;
            }
            convolve_h_sym_scalar::<C>(&pad, drow, stride, rad, half_k);
        }
    });
}

fn convolve_h_sym_scalar<const C: usize>(pad: &[f32], dst: &mut [f32], stride: usize, rad: usize, half_k: &[f32]) {
    let base = rad * C;
    let w0 = half_k[0];
    for j in 0..stride {
        let mut acc = w0 * pad[base + j];
        for d in 1..=rad {
            let off = d * C;
            acc += half_k[d] * (pad[base - off + j] + pad[base + off + j]);
        }
        dst[j] = acc;
    }
}

fn gauss_v<const C: usize>(src: &[f32], dst: &mut [f32], w: usize, h: usize, half_k: &[f32], edge: Edge) {
    let rad = half_k.len() - 1;
    let stride = w * C;
    const TILE: usize = 128;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = simd::has_neon();
    par::bands_mut(&mut dst[..h * stride], stride, 16, |y0, band| {
        let rows = band.len() / stride;
        let mut pairs: Vec<(Option<usize>, Option<usize>)> = Vec::with_capacity(rad);
        for j0 in (0..stride).step_by(TILE) {
            let len = TILE.min(stride - j0);
            for dy in 0..rows {
                let y = y0 + dy;
                let yi = y as isize;
                pairs.clear();
                for d in 1..=rad {
                    pairs.push((edge_index(yi - d as isize, h, edge), edge_index(yi + d as isize, h, edge)));
                }
                let center_row = &src[y * stride + j0..y * stride + j0 + len];
                let dslice = &mut band[dy * stride + j0..dy * stride + j0 + len];
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe { avx2_sep::convolve_v_tile(src, center_row, dslice, stride, j0, half_k, &pairs) };
                    continue;
                }
                #[cfg(target_arch = "aarch64")]
                if use_neon {
                    unsafe { neon_sep::convolve_v_tile(src, center_row, dslice, stride, j0, half_k, &pairs) };
                    continue;
                }
                let w0 = half_k[0];
                for k in 0..len {
                    dslice[k] = w0 * center_row[k];
                }
                for (d, &(r_neg, r_pos)) in pairs.iter().enumerate() {
                    let wd = half_k[d + 1];
                    match (r_neg, r_pos) {
                        (Some(a), Some(b)) => {
                            let ra = &src[a * stride + j0..a * stride + j0 + len];
                            let rb = &src[b * stride + j0..b * stride + j0 + len];
                            for k in 0..len {
                                dslice[k] += wd * (ra[k] + rb[k]);
                            }
                        }
                        (Some(a), None) | (None, Some(a)) => {
                            let ra = &src[a * stride + j0..a * stride + j0 + len];
                            for k in 0..len {
                                dslice[k] += wd * ra[k];
                            }
                        }
                        (None, None) => {}
                    }
                }
            }
        }
    });
}

// ---------------------------------------------------------------------------
// Transpose-free box filter (f64 running sums, exact for any radius)

/// Horizontal integer box mean of `src` (`w x h x C`) into `dst`, window `2r + 1`,
/// with optional fractional outer taps `alpha` in `[0, 1)`.
pub fn box_h<const C: usize>(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize, alpha: f64, edge: Edge) {
    let stride = w * C;
    let inv = 1.0 / ((2 * r + 1) as f64 + 2.0 * alpha);
    let frac = alpha > 1e-9;
    par::bands_mut(&mut dst[..h * stride], stride, 16, |y0, band| {
        for (dy, drow) in band.chunks_exact_mut(stride).enumerate() {
            let srow = &src[(y0 + dy) * stride..(y0 + dy + 1) * stride];
            if !frac && edge == Edge::Extend && w > 2 * r + 2 {
                box_h_row_extend_int::<C>(srow, drow, w, r, inv);
            } else {
                box_h_row_general::<C>(srow, drow, w, r, alpha, inv, edge);
            }
        }
    });
}

#[inline]
fn box_h_row_extend_int<const C: usize>(srow: &[f32], drow: &mut [f32], w: usize, r: usize, inv: f64) {
    let mut acc = [0.0f64; C];
    // Initial window around x = 0: (r + 1) copies of pixel 0 plus pixels 1..=r.
    let first_w = (r + 1) as f64;
    for c in 0..C {
        acc[c] = srow[c] as f64 * first_w;
    }
    for x in 1..=r {
        let k = x * C;
        for c in 0..C {
            acc[c] += srow[k + c] as f64;
        }
    }
    // Left border: x in 0..r (leaving pixel is always 0, entering is x + r + 1).
    let left_k = 0;
    for x in 0..r {
        let d = x * C;
        let add = (x + r + 1) * C;
        for c in 0..C {
            drow[d + c] = (acc[c] * inv) as f32;
            acc[c] += srow[add + c] as f64 - srow[left_k + c] as f64;
        }
    }
    // Interior: x in r..(w - r - 1) — zero clamping!
    let mid_end = w - r - 1;
    #[cfg(target_arch = "x86_64")]
    if C == 4 && simd::has_avx2_fma() {
        unsafe { avx2_sep::box_h_interior4(srow, drow, r, mid_end, inv, &mut acc) };
    } else {
        for x in r..mid_end {
            let d = x * C;
            let add = (x + r + 1) * C;
            let sub = (x - r) * C;
            for c in 0..C {
                drow[d + c] = (acc[c] * inv) as f32;
                acc[c] += srow[add + c] as f64 - srow[sub + c] as f64;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if C == 4 && simd::has_neon() {
        unsafe { neon_sep::box_h_interior4(srow, drow, r, mid_end, inv, &mut acc) };
    } else {
        for x in r..mid_end {
            let d = x * C;
            let add = (x + r + 1) * C;
            let sub = (x - r) * C;
            for c in 0..C {
                drow[d + c] = (acc[c] * inv) as f32;
                acc[c] += srow[add + c] as f64 - srow[sub + c] as f64;
            }
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for x in r..mid_end {
        let d = x * C;
        let add = (x + r + 1) * C;
        let sub = (x - r) * C;
        for c in 0..C {
            drow[d + c] = (acc[c] * inv) as f32;
            acc[c] += srow[add + c] as f64 - srow[sub + c] as f64;
        }
    }
    // Right border: x in mid_end..w (entering pixel is always w - 1, leaving is x - r).
    let last_k = (w - 1) * C;
    for x in mid_end..w {
        let d = x * C;
        let sub = (x - r) * C;
        for c in 0..C {
            drow[d + c] = (acc[c] * inv) as f32;
            if x + 1 < w {
                acc[c] += srow[last_k + c] as f64 - srow[sub + c] as f64;
            }
        }
    }
}

fn box_h_row_general<const C: usize>(
    srow: &[f32],
    drow: &mut [f32],
    w: usize,
    r: usize,
    alpha: f64,
    inv: f64,
    edge: Edge,
) {
    let ri = r as isize;
    let frac = alpha > 1e-9;
    let mut acc = [0.0f64; C];
    for dx in -ri..=ri {
        if let Some(x) = edge_index(dx, w, edge) {
            for c in 0..C {
                acc[c] += srow[x * C + c] as f64;
            }
        }
    }
    for x in 0..w {
        let xi = x as isize;
        let d = x * C;
        if frac {
            let mut v = acc;
            if let Some(lx) = edge_index(xi - ri - 1, w, edge) {
                for c in 0..C {
                    v[c] += alpha * srow[lx * C + c] as f64;
                }
            }
            if let Some(rx) = edge_index(xi + ri + 1, w, edge) {
                for c in 0..C {
                    v[c] += alpha * srow[rx * C + c] as f64;
                }
            }
            for c in 0..C {
                drow[d + c] = (v[c] * inv) as f32;
            }
        } else {
            for c in 0..C {
                drow[d + c] = (acc[c] * inv) as f32;
            }
        }
        if x + 1 < w {
            if let Some(ax) = edge_index(xi + ri + 1, w, edge) {
                for c in 0..C {
                    acc[c] += srow[ax * C + c] as f64;
                }
            }
            if let Some(sx) = edge_index(xi - ri, w, edge) {
                for c in 0..C {
                    acc[c] -= srow[sx * C + c] as f64;
                }
            }
        }
    }
}

/// Vertical transpose-free box mean of `src` (`w x h x C`) into `dst`, tiling columns
/// in 1 KB L1-resident strips with exact `f64` running sums.
pub fn box_v<const C: usize>(src: &[f32], dst: &mut [f32], w: usize, h: usize, r: usize, alpha: f64, edge: Edge) {
    let stride = w * C;
    let ri = r as isize;
    let inv = 1.0 / ((2 * r + 1) as f64 + 2.0 * alpha);
    let frac = alpha > 1e-9;
    let band_h = (2 * r).clamp(16, 64);
    const TILE: usize = 128;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = simd::has_neon();
    par::bands_mut(&mut dst[..h * stride], stride, band_h, |y0, band| {
        let rows = band.len() / stride;
        let mut acc = [0.0f64; TILE];
        for j0 in (0..stride).step_by(TILE) {
            let len = TILE.min(stride - j0);
            acc[..len].fill(0.0);
            for dy in -ri..=ri {
                if let Some(sy) = edge_index(y0 as isize + dy, h, edge) {
                    let srow = &src[sy * stride + j0..sy * stride + j0 + len];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { avx2_sep::acc_add_f32(&mut acc[..len], srow) };
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        unsafe { neon_sep::acc_add_f32(&mut acc[..len], srow) };
                        continue;
                    }
                    for k in 0..len {
                        acc[k] += srow[k] as f64;
                    }
                }
            }
            for dy in 0..rows {
                let y = (y0 + dy) as isize;
                let dslice = &mut band[dy * stride + j0..dy * stride + j0 + len];
                if !frac {
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { avx2_sep::store_scaled_f64(&acc[..len], inv, dslice) };
                    } else {
                        for k in 0..len {
                            dslice[k] = (acc[k] * inv) as f32;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        unsafe { neon_sep::store_scaled_f64(&acc[..len], inv, dslice) };
                    } else {
                        for k in 0..len {
                            dslice[k] = (acc[k] * inv) as f32;
                        }
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    for k in 0..len {
                        dslice[k] = (acc[k] * inv) as f32;
                    }
                } else {
                    let lo_r = edge_index(y - ri - 1, h, edge).map(|sy| &src[sy * stride + j0..sy * stride + j0 + len]);
                    let hi_r = edge_index(y + ri + 1, h, edge).map(|sy| &src[sy * stride + j0..sy * stride + j0 + len]);
                    for k in 0..len {
                        let mut v = acc[k];
                        if let Some(lr) = lo_r {
                            v += alpha * lr[k] as f64;
                        }
                        if let Some(hr) = hi_r {
                            v += alpha * hr[k] as f64;
                        }
                        dslice[k] = (v * inv) as f32;
                    }
                }
                if dy + 1 < rows {
                    let add_y = edge_index(y + ri + 1, h, edge);
                    let sub_y = edge_index(y - ri, h, edge);
                    match (add_y, sub_y) {
                        (Some(ay), Some(sy)) if ay != sy => {
                            let arow = &src[ay * stride + j0..ay * stride + j0 + len];
                            let srow = &src[sy * stride + j0..sy * stride + j0 + len];
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                unsafe { avx2_sep::acc_add_sub_f32(&mut acc[..len], arow, srow) };
                                continue;
                            }
                            #[cfg(target_arch = "aarch64")]
                            if use_neon {
                                unsafe { neon_sep::acc_add_sub_f32(&mut acc[..len], arow, srow) };
                                continue;
                            }
                            for k in 0..len {
                                acc[k] += arow[k] as f64 - srow[k] as f64;
                            }
                        }
                        (Some(ay), None) => {
                            let arow = &src[ay * stride + j0..ay * stride + j0 + len];
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                unsafe { avx2_sep::acc_add_f32(&mut acc[..len], arow) };
                                continue;
                            }
                            #[cfg(target_arch = "aarch64")]
                            if use_neon {
                                unsafe { neon_sep::acc_add_f32(&mut acc[..len], arow) };
                                continue;
                            }
                            for k in 0..len {
                                acc[k] += arow[k] as f64;
                            }
                        }
                        (None, Some(sy)) => {
                            let srow = &src[sy * stride + j0..sy * stride + j0 + len];
                            for k in 0..len {
                                acc[k] -= srow[k] as f64;
                            }
                        }
                        _ => {}
                    }
                }
            }
        }
    });
}

/// Multi-pass box blur in place, reusing a single scratch buffer.
pub fn box_planes_in_place<const C: usize>(
    data: &mut [f32],
    w: usize,
    h: usize,
    radius: f32,
    passes: usize,
    edge: Edge,
) {
    if w == 0 || h == 0 || !(radius > 0.0) || passes == 0 {
        return;
    }
    let r = radius.floor() as usize;
    let alpha = (radius - r as f32) as f64;
    let mut tmp = vec![0.0f32; w * h * C];
    for _ in 0..passes {
        box_h::<C>(data, &mut tmp, w, h, r, alpha, edge);
        box_v::<C>(&tmp, data, w, h, r, alpha, edge);
    }
}

// ---------------------------------------------------------------------------
// Fused transpose-free self-guided filter

/// Scratch buffers for [`guided_into`], reusable across multiple guided passes.
#[derive(Default)]
pub struct GuidedScratch {
    buf_a: Vec<f32>,
    buf_b: Vec<f32>,
    tmp_a: Vec<f32>,
    tmp_b: Vec<f32>,
}

impl GuidedScratch {
    /// Creates an empty scratch holder; buffers are sized lazily on first use.
    pub fn new(_len: usize) -> Self {
        Self::default()
    }

    fn ensure(&mut self, len: usize) {
        if self.buf_a.len() < len {
            self.buf_a.resize(len, 0.0);
            self.buf_b.resize(len, 0.0);
            self.tmp_a.resize(len, 0.0);
            self.tmp_b.resize(len, 0.0);
        }
    }
}

/// Self-guided filter on `src` (`w x h x C`), writing to `dst` using reusable `sc`.
/// Uses He & Sun's Fast Guided Filter (subsampled linear coefficients applied at
/// full resolution so edges stay sharp) for larger radii, and exact full-resolution
/// fused box passes for small radii or small images.
pub fn guided_into<const C: usize>(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    r: usize,
    eps: f32,
    sc: &mut GuidedScratch,
) {
    let stride = w * C;
    let n = h * stride;
    if w == 0 || h == 0 || r == 0 {
        dst[..n].copy_from_slice(&src[..n]);
        return;
    }
    let s = if r >= 12 && w >= 256 && h >= 256 {
        4
    } else if r >= 3 && w >= 128 && h >= 128 {
        2
    } else {
        1
    };
    if s > 1 {
        guided_fast_into::<C>(src, dst, w, h, r, eps, s, sc);
        return;
    }
    guided_exact_into::<C>(src, dst, w, h, r, eps, sc);
}

fn guided_fast_into<const C: usize>(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    r: usize,
    eps: f32,
    s: usize,
    sc: &mut GuidedScratch,
) {
    let (small, rw, rh) = reduce_f::<C>(src, w, h, s, Edge::Extend);
    let r_sub = (r / s).max(1);
    guided_coeffs_into::<C>(&small, rw, rh, r_sub, eps, sc);
    // sc.buf_a holds ma, sc.buf_b holds mb on (rw, rh).
    expand_apply_guided::<C>(src, &sc.buf_a[..rw * rh * C], &sc.buf_b[..rw * rh * C], rw, rh, s, dst, w, h);
}

fn guided_coeffs_into<const C: usize>(src: &[f32], w: usize, h: usize, r: usize, eps: f32, sc: &mut GuidedScratch) {
    let stride = w * C;
    let n = h * stride;
    sc.ensure(n);
    let inv = 1.0 / (2 * r + 1) as f64;
    let ri = r as isize;
    let band_h = (2 * r).clamp(16, 64);
    const TILE: usize = 64;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = simd::has_neon();

    // Pass 1 (H): h_mean (tmp_a) and h_sq (tmp_b)
    {
        let ta_ptr = sc.tmp_a.as_mut_ptr() as usize;
        let tb_ptr = sc.tmp_b.as_mut_ptr() as usize;
        let mut band_indices: Vec<usize> = (0..h).step_by(16).collect();
        par::chunks_mut(&mut band_indices, 1, |_, bi| {
            let y0 = bi[0];
            let y1 = (y0 + 16).min(h);
            for y in y0..y1 {
                let off = y * stride;
                let srow = &src[off..off + stride];
                let (da, db) = unsafe {
                    (
                        std::slice::from_raw_parts_mut((ta_ptr as *mut f32).add(off), stride),
                        std::slice::from_raw_parts_mut((tb_ptr as *mut f32).add(off), stride),
                    )
                };
                box_h_row_pair_sq::<C>(srow, da, db, w, r, inv);
            }
        });
    }

    // Pass 2 (V + a, b): -> buf_a, buf_b
    {
        let ta = &sc.tmp_a[..n];
        let tb = &sc.tmp_b[..n];
        let ba_ptr = sc.buf_a.as_mut_ptr() as usize;
        let bb_ptr = sc.buf_b.as_mut_ptr() as usize;
        let mut band_indices: Vec<usize> = (0..h).step_by(band_h).collect();
        par::chunks_mut(&mut band_indices, 1, |_, bi| {
            let y0 = bi[0];
            let y1 = (y0 + band_h).min(h);
            let rows = y1 - y0;
            let mut acc_m = [0.0f64; TILE];
            let mut acc_s = [0.0f64; TILE];
            for j0 in (0..stride).step_by(TILE) {
                let len = TILE.min(stride - j0);
                acc_m[..len].fill(0.0);
                acc_s[..len].fill(0.0);
                for dy in -ri..=ri {
                    let sy = (y0 as isize + dy).clamp(0, h as isize - 1) as usize;
                    let off = sy * stride + j0;
                    let ra = &ta[off..off + len];
                    let rb = &tb[off..off + len];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            avx2_sep::acc_add_f32(&mut acc_m[..len], ra);
                            avx2_sep::acc_add_f32(&mut acc_s[..len], rb);
                        }
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        unsafe {
                            neon_sep::acc_add_f32(&mut acc_m[..len], ra);
                            neon_sep::acc_add_f32(&mut acc_s[..len], rb);
                        }
                        continue;
                    }
                    for k in 0..len {
                        acc_m[k] += ra[k] as f64;
                        acc_s[k] += rb[k] as f64;
                    }
                }
                for dy in 0..rows {
                    let y = (y0 + dy) as isize;
                    let doff = (y0 + dy) * stride + j0;
                    let (oa, ob) = unsafe {
                        (
                            std::slice::from_raw_parts_mut((ba_ptr as *mut f32).add(doff), len),
                            std::slice::from_raw_parts_mut((bb_ptr as *mut f32).add(doff), len),
                        )
                    };
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { avx2_sep::store_guided_ab(&acc_m[..len], &acc_s[..len], inv, eps, oa, ob) };
                    } else {
                        for k in 0..len {
                            let m = (acc_m[k] * inv) as f32;
                            let ms = (acc_s[k] * inv) as f32;
                            let var = (ms - m * m).max(0.0);
                            let a = var / (var + eps);
                            oa[k] = a;
                            ob[k] = m - a * m;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        unsafe { neon_sep::store_guided_ab(&acc_m[..len], &acc_s[..len], inv, eps, oa, ob) };
                    } else {
                        for k in 0..len {
                            let m = (acc_m[k] * inv) as f32;
                            let ms = (acc_s[k] * inv) as f32;
                            let var = (ms - m * m).max(0.0);
                            let a = var / (var + eps);
                            oa[k] = a;
                            ob[k] = m - a * m;
                        }
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    for k in 0..len {
                        let m = (acc_m[k] * inv) as f32;
                        let ms = (acc_s[k] * inv) as f32;
                        let var = (ms - m * m).max(0.0);
                        let a = var / (var + eps);
                        oa[k] = a;
                        ob[k] = m - a * m;
                    }
                    if dy + 1 < rows {
                        let ay = (y + ri + 1).clamp(0, h as isize - 1) as usize;
                        let sy = (y - ri).clamp(0, h as isize - 1) as usize;
                        if ay != sy {
                            let aoff = ay * stride + j0;
                            let soff = sy * stride + j0;
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                unsafe {
                                    avx2_sep::acc_add_sub_f32(
                                        &mut acc_m[..len],
                                        &ta[aoff..aoff + len],
                                        &ta[soff..soff + len],
                                    );
                                    avx2_sep::acc_add_sub_f32(
                                        &mut acc_s[..len],
                                        &tb[aoff..aoff + len],
                                        &tb[soff..soff + len],
                                    );
                                }
                                continue;
                            }
                            #[cfg(target_arch = "aarch64")]
                            if use_neon {
                                unsafe {
                                    neon_sep::acc_add_sub_f32(
                                        &mut acc_m[..len],
                                        &ta[aoff..aoff + len],
                                        &ta[soff..soff + len],
                                    );
                                    neon_sep::acc_add_sub_f32(
                                        &mut acc_s[..len],
                                        &tb[aoff..aoff + len],
                                        &tb[soff..soff + len],
                                    );
                                }
                                continue;
                            }
                            for k in 0..len {
                                acc_m[k] += ta[aoff + k] as f64 - ta[soff + k] as f64;
                                acc_s[k] += tb[aoff + k] as f64 - tb[soff + k] as f64;
                            }
                        }
                    }
                }
            }
        });
    }

    // Pass 3 (H): h_ma (tmp_a) and h_mb (tmp_b)
    {
        let ba = &sc.buf_a[..n];
        let bb = &sc.buf_b[..n];
        let ta_ptr = sc.tmp_a.as_mut_ptr() as usize;
        let tb_ptr = sc.tmp_b.as_mut_ptr() as usize;
        let mut band_indices: Vec<usize> = (0..h).step_by(16).collect();
        par::chunks_mut(&mut band_indices, 1, |_, bi| {
            let y0 = bi[0];
            let y1 = (y0 + 16).min(h);
            for y in y0..y1 {
                let off = y * stride;
                let (da, db) = unsafe {
                    (
                        std::slice::from_raw_parts_mut((ta_ptr as *mut f32).add(off), stride),
                        std::slice::from_raw_parts_mut((tb_ptr as *mut f32).add(off), stride),
                    )
                };
                if w > 2 * r + 2 {
                    box_h_row_extend_int::<C>(&ba[off..off + stride], da, w, r, inv);
                    box_h_row_extend_int::<C>(&bb[off..off + stride], db, w, r, inv);
                } else {
                    box_h_row_general::<C>(&ba[off..off + stride], da, w, r, 0.0, inv, Edge::Extend);
                    box_h_row_general::<C>(&bb[off..off + stride], db, w, r, 0.0, inv, Edge::Extend);
                }
            }
        });
    }

    // Pass 4 (V): ma -> buf_a, mb -> buf_b
    {
        let ta = &sc.tmp_a[..n];
        let tb = &sc.tmp_b[..n];
        let ba_ptr = sc.buf_a.as_mut_ptr() as usize;
        let bb_ptr = sc.buf_b.as_mut_ptr() as usize;
        let mut band_indices: Vec<usize> = (0..h).step_by(band_h).collect();
        par::chunks_mut(&mut band_indices, 1, |_, bi| {
            let y0 = bi[0];
            let y1 = (y0 + band_h).min(h);
            let rows = y1 - y0;
            let mut acc_a = [0.0f64; TILE];
            let mut acc_b = [0.0f64; TILE];
            for j0 in (0..stride).step_by(TILE) {
                let len = TILE.min(stride - j0);
                acc_a[..len].fill(0.0);
                acc_b[..len].fill(0.0);
                for dy in -ri..=ri {
                    let sy = (y0 as isize + dy).clamp(0, h as isize - 1) as usize;
                    let off = sy * stride + j0;
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            avx2_sep::acc_add_f32(&mut acc_a[..len], &ta[off..off + len]);
                            avx2_sep::acc_add_f32(&mut acc_b[..len], &tb[off..off + len]);
                        }
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        unsafe {
                            neon_sep::acc_add_f32(&mut acc_a[..len], &ta[off..off + len]);
                            neon_sep::acc_add_f32(&mut acc_b[..len], &tb[off..off + len]);
                        }
                        continue;
                    }
                    for k in 0..len {
                        acc_a[k] += ta[off + k] as f64;
                        acc_b[k] += tb[off + k] as f64;
                    }
                }
                for dy in 0..rows {
                    let y = (y0 + dy) as isize;
                    let doff = (y0 + dy) * stride + j0;
                    let (oa, ob) = unsafe {
                        (
                            std::slice::from_raw_parts_mut((ba_ptr as *mut f32).add(doff), len),
                            std::slice::from_raw_parts_mut((bb_ptr as *mut f32).add(doff), len),
                        )
                    };
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            avx2_sep::store_scaled_f64(&acc_a[..len], inv, oa);
                            avx2_sep::store_scaled_f64(&acc_b[..len], inv, ob);
                        }
                    } else {
                        for k in 0..len {
                            oa[k] = (acc_a[k] * inv) as f32;
                            ob[k] = (acc_b[k] * inv) as f32;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        unsafe {
                            neon_sep::store_scaled_f64(&acc_a[..len], inv, oa);
                            neon_sep::store_scaled_f64(&acc_b[..len], inv, ob);
                        }
                    } else {
                        for k in 0..len {
                            oa[k] = (acc_a[k] * inv) as f32;
                            ob[k] = (acc_b[k] * inv) as f32;
                        }
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    for k in 0..len {
                        oa[k] = (acc_a[k] * inv) as f32;
                        ob[k] = (acc_b[k] * inv) as f32;
                    }
                    if dy + 1 < rows {
                        let ay = (y + ri + 1).clamp(0, h as isize - 1) as usize;
                        let sy = (y - ri).clamp(0, h as isize - 1) as usize;
                        if ay != sy {
                            let aoff = ay * stride + j0;
                            let soff = sy * stride + j0;
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                unsafe {
                                    avx2_sep::acc_add_sub_f32(
                                        &mut acc_a[..len],
                                        &ta[aoff..aoff + len],
                                        &ta[soff..soff + len],
                                    );
                                    avx2_sep::acc_add_sub_f32(
                                        &mut acc_b[..len],
                                        &tb[aoff..aoff + len],
                                        &tb[soff..soff + len],
                                    );
                                }
                                continue;
                            }
                            #[cfg(target_arch = "aarch64")]
                            if use_neon {
                                unsafe {
                                    neon_sep::acc_add_sub_f32(
                                        &mut acc_a[..len],
                                        &ta[aoff..aoff + len],
                                        &ta[soff..soff + len],
                                    );
                                    neon_sep::acc_add_sub_f32(
                                        &mut acc_b[..len],
                                        &tb[aoff..aoff + len],
                                        &tb[soff..soff + len],
                                    );
                                }
                                continue;
                            }
                            for k in 0..len {
                                acc_a[k] += ta[aoff + k] as f64 - ta[soff + k] as f64;
                                acc_b[k] += tb[aoff + k] as f64 - tb[soff + k] as f64;
                            }
                        }
                    }
                }
            }
        });
    }
}

/// Fused bilinear upsampling of `(ma, mb)` from `(rw, rh)` and application
/// `dst = ma * src + mb` at full resolution `(w, h)`.
fn expand_apply_guided<const C: usize>(
    src: &[f32],
    ma: &[f32],
    mb: &[f32],
    rw: usize,
    rh: usize,
    f: usize,
    dst: &mut [f32],
    w: usize,
    h: usize,
) {
    let taps = |n: usize, rn: usize| -> Vec<(usize, usize, f32)> {
        let max_i = (rn - 1) as isize;
        (0..n)
            .map(|x| {
                let u = (x as f32 + 0.5) / f as f32 - 0.5;
                let i0 = u.floor();
                let a = (i0 as isize).clamp(0, max_i) as usize;
                let b = (i0 as isize + 1).clamp(0, max_i) as usize;
                (a, b, u - i0)
            })
            .collect()
    };
    let tx = taps(w, rw);
    let ty = taps(h, rh);
    let stride = w * C;
    let rstride = rw * C;
    par::bands_mut(&mut dst[..h * stride], stride, 16, |y0, band| {
        for (dy, drow) in band.chunks_exact_mut(stride).enumerate() {
            let y = y0 + dy;
            let (r0, r1, t) = ty[y];
            let omt = 1.0 - t;
            let srow = &src[y * stride..(y + 1) * stride];
            let ma0 = &ma[r0 * rstride..(r0 + 1) * rstride];
            let ma1 = &ma[r1 * rstride..(r1 + 1) * rstride];
            let mb0 = &mb[r0 * rstride..(r0 + 1) * rstride];
            let mb1 = &mb[r1 * rstride..(r1 + 1) * rstride];
            for (x, &(i0, i1, s)) in tx.iter().enumerate() {
                let oms = 1.0 - s;
                let (w00, w01, w10, w11) = (oms * omt, s * omt, oms * t, s * t);
                let (k0, k1, d) = (i0 * C, i1 * C, x * C);
                for c in 0..C {
                    let a = w00 * ma0[k0 + c] + w01 * ma0[k1 + c] + w10 * ma1[k0 + c] + w11 * ma1[k1 + c];
                    let b = w00 * mb0[k0 + c] + w01 * mb0[k1 + c] + w10 * mb1[k0 + c] + w11 * mb1[k1 + c];
                    drow[d + c] = a * srow[d + c] + b;
                }
            }
        }
    });
}

fn guided_exact_into<const C: usize>(
    src: &[f32],
    dst: &mut [f32],
    w: usize,
    h: usize,
    r: usize,
    eps: f32,
    sc: &mut GuidedScratch,
) {
    let stride = w * C;
    let n = h * stride;
    sc.ensure(n);
    let inv = 1.0 / (2 * r + 1) as f64;
    let ri = r as isize;
    let band_h = (2 * r).clamp(16, 64);
    const TILE: usize = 64;
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = simd::has_neon();

    // Pass 1 (H): simultaneously compute h_mean (tmp_a) and h_sq (tmp_b) from src.
    {
        let ta_ptr = sc.tmp_a.as_mut_ptr() as usize;
        let tb_ptr = sc.tmp_b.as_mut_ptr() as usize;
        let mut band_indices: Vec<usize> = (0..h).step_by(16).collect();
        par::chunks_mut(&mut band_indices, 1, |_, bi| {
            let y0 = bi[0];
            let y1 = (y0 + 16).min(h);
            for y in y0..y1 {
                let off = y * stride;
                let srow = &src[off..off + stride];
                let (da, db) = unsafe {
                    (
                        std::slice::from_raw_parts_mut((ta_ptr as *mut f32).add(off), stride),
                        std::slice::from_raw_parts_mut((tb_ptr as *mut f32).add(off), stride),
                    )
                };
                box_h_row_pair_sq::<C>(srow, da, db, w, r, inv);
            }
        });
    }

    // Pass 2 (V + a, b): compute vertical box means of tmp_a & tmp_b, then a and b into buf_a, buf_b.
    {
        let ta = &sc.tmp_a;
        let tb = &sc.tmp_b;
        let ba_ptr = sc.buf_a.as_mut_ptr() as usize;
        let bb_ptr = sc.buf_b.as_mut_ptr() as usize;
        let mut band_indices: Vec<usize> = (0..h).step_by(band_h).collect();
        par::chunks_mut(&mut band_indices, 1, |_, bi| {
            let y0 = bi[0];
            let y1 = (y0 + band_h).min(h);
            let rows = y1 - y0;
            let mut acc_m = [0.0f64; TILE];
            let mut acc_s = [0.0f64; TILE];
            for j0 in (0..stride).step_by(TILE) {
                let len = TILE.min(stride - j0);
                acc_m[..len].fill(0.0);
                acc_s[..len].fill(0.0);
                for dy in -ri..=ri {
                    let sy = (y0 as isize + dy).clamp(0, h as isize - 1) as usize;
                    let off = sy * stride + j0;
                    let ra = &ta[off..off + len];
                    let rb = &tb[off..off + len];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            avx2_sep::acc_add_f32(&mut acc_m[..len], ra);
                            avx2_sep::acc_add_f32(&mut acc_s[..len], rb);
                        }
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        unsafe {
                            neon_sep::acc_add_f32(&mut acc_m[..len], ra);
                            neon_sep::acc_add_f32(&mut acc_s[..len], rb);
                        }
                        continue;
                    }
                    for k in 0..len {
                        acc_m[k] += ra[k] as f64;
                        acc_s[k] += rb[k] as f64;
                    }
                }
                for dy in 0..rows {
                    let y = (y0 + dy) as isize;
                    let doff = (y0 + dy) * stride + j0;
                    let (oa, ob) = unsafe {
                        (
                            std::slice::from_raw_parts_mut((ba_ptr as *mut f32).add(doff), len),
                            std::slice::from_raw_parts_mut((bb_ptr as *mut f32).add(doff), len),
                        )
                    };
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { avx2_sep::store_guided_ab(&acc_m[..len], &acc_s[..len], inv, eps, oa, ob) };
                    } else {
                        for k in 0..len {
                            let m = (acc_m[k] * inv) as f32;
                            let ms = (acc_s[k] * inv) as f32;
                            let var = (ms - m * m).max(0.0);
                            let a = var / (var + eps);
                            oa[k] = a;
                            ob[k] = m - a * m;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        unsafe { neon_sep::store_guided_ab(&acc_m[..len], &acc_s[..len], inv, eps, oa, ob) };
                    } else {
                        for k in 0..len {
                            let m = (acc_m[k] * inv) as f32;
                            let ms = (acc_s[k] * inv) as f32;
                            let var = (ms - m * m).max(0.0);
                            let a = var / (var + eps);
                            oa[k] = a;
                            ob[k] = m - a * m;
                        }
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    for k in 0..len {
                        let m = (acc_m[k] * inv) as f32;
                        let ms = (acc_s[k] * inv) as f32;
                        let var = (ms - m * m).max(0.0);
                        let a = var / (var + eps);
                        oa[k] = a;
                        ob[k] = m - a * m;
                    }
                    if dy + 1 < rows {
                        let ay = (y + ri + 1).clamp(0, h as isize - 1) as usize;
                        let sy = (y - ri).clamp(0, h as isize - 1) as usize;
                        if ay != sy {
                            let aoff = ay * stride + j0;
                            let soff = sy * stride + j0;
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                unsafe {
                                    avx2_sep::acc_add_sub_f32(
                                        &mut acc_m[..len],
                                        &ta[aoff..aoff + len],
                                        &ta[soff..soff + len],
                                    );
                                    avx2_sep::acc_add_sub_f32(
                                        &mut acc_s[..len],
                                        &tb[aoff..aoff + len],
                                        &tb[soff..soff + len],
                                    );
                                }
                                continue;
                            }
                            #[cfg(target_arch = "aarch64")]
                            if use_neon {
                                unsafe {
                                    neon_sep::acc_add_sub_f32(
                                        &mut acc_m[..len],
                                        &ta[aoff..aoff + len],
                                        &ta[soff..soff + len],
                                    );
                                    neon_sep::acc_add_sub_f32(
                                        &mut acc_s[..len],
                                        &tb[aoff..aoff + len],
                                        &tb[soff..soff + len],
                                    );
                                }
                                continue;
                            }
                            for k in 0..len {
                                acc_m[k] += ta[aoff + k] as f64 - ta[soff + k] as f64;
                                acc_s[k] += tb[aoff + k] as f64 - tb[soff + k] as f64;
                            }
                        }
                    }
                }
            }
        });
    }

    // Pass 3 (H): simultaneously compute h_ma (tmp_a) and h_mb (tmp_b) from buf_a and buf_b.
    {
        let ba = &sc.buf_a;
        let bb = &sc.buf_b;
        let ta_ptr = sc.tmp_a.as_mut_ptr() as usize;
        let tb_ptr = sc.tmp_b.as_mut_ptr() as usize;
        let mut band_indices: Vec<usize> = (0..h).step_by(16).collect();
        par::chunks_mut(&mut band_indices, 1, |_, bi| {
            let y0 = bi[0];
            let y1 = (y0 + 16).min(h);
            for y in y0..y1 {
                let off = y * stride;
                let (da, db) = unsafe {
                    (
                        std::slice::from_raw_parts_mut((ta_ptr as *mut f32).add(off), stride),
                        std::slice::from_raw_parts_mut((tb_ptr as *mut f32).add(off), stride),
                    )
                };
                if w > 2 * r + 2 {
                    box_h_row_extend_int::<C>(&ba[off..off + stride], da, w, r, inv);
                    box_h_row_extend_int::<C>(&bb[off..off + stride], db, w, r, inv);
                } else {
                    box_h_row_general::<C>(&ba[off..off + stride], da, w, r, 0.0, inv, Edge::Extend);
                    box_h_row_general::<C>(&bb[off..off + stride], db, w, r, 0.0, inv, Edge::Extend);
                }
            }
        });
    }

    // Pass 4 (V + apply): compute ma & mb from tmp_a & tmp_b, write dst = ma * src + mb.
    {
        let ta = &sc.tmp_a;
        let tb = &sc.tmp_b;
        par::bands_mut(&mut dst[..n], stride, band_h, |y0, band| {
            let rows = band.len() / stride;
            let mut acc_a = [0.0f64; TILE];
            let mut acc_b = [0.0f64; TILE];
            for j0 in (0..stride).step_by(TILE) {
                let len = TILE.min(stride - j0);
                acc_a[..len].fill(0.0);
                acc_b[..len].fill(0.0);
                for dy in -ri..=ri {
                    let sy = (y0 as isize + dy).clamp(0, h as isize - 1) as usize;
                    let off = sy * stride + j0;
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe {
                            avx2_sep::acc_add_f32(&mut acc_a[..len], &ta[off..off + len]);
                            avx2_sep::acc_add_f32(&mut acc_b[..len], &tb[off..off + len]);
                        }
                        continue;
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        unsafe {
                            neon_sep::acc_add_f32(&mut acc_a[..len], &ta[off..off + len]);
                            neon_sep::acc_add_f32(&mut acc_b[..len], &tb[off..off + len]);
                        }
                        continue;
                    }
                    for k in 0..len {
                        acc_a[k] += ta[off + k] as f64;
                        acc_b[k] += tb[off + k] as f64;
                    }
                }
                for dy in 0..rows {
                    let y = (y0 + dy) as isize;
                    let soff_src = (y0 + dy) * stride + j0;
                    let sslice = &src[soff_src..soff_src + len];
                    let dslice = &mut band[dy * stride + j0..dy * stride + j0 + len];
                    #[cfg(target_arch = "x86_64")]
                    if use_avx2 {
                        unsafe { avx2_sep::store_guided_apply(&acc_a[..len], &acc_b[..len], inv, sslice, dslice) };
                    } else {
                        for k in 0..len {
                            let ma = (acc_a[k] * inv) as f32;
                            let mb = (acc_b[k] * inv) as f32;
                            dslice[k] = ma * sslice[k] + mb;
                        }
                    }
                    #[cfg(target_arch = "aarch64")]
                    if use_neon {
                        unsafe { neon_sep::store_guided_apply(&acc_a[..len], &acc_b[..len], inv, sslice, dslice) };
                    } else {
                        for k in 0..len {
                            let ma = (acc_a[k] * inv) as f32;
                            let mb = (acc_b[k] * inv) as f32;
                            dslice[k] = ma * sslice[k] + mb;
                        }
                    }
                    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                    for k in 0..len {
                        let ma = (acc_a[k] * inv) as f32;
                        let mb = (acc_b[k] * inv) as f32;
                        dslice[k] = ma * sslice[k] + mb;
                    }
                    if dy + 1 < rows {
                        let ay = (y + ri + 1).clamp(0, h as isize - 1) as usize;
                        let sy = (y - ri).clamp(0, h as isize - 1) as usize;
                        if ay != sy {
                            let aoff = ay * stride + j0;
                            let soff = sy * stride + j0;
                            #[cfg(target_arch = "x86_64")]
                            if use_avx2 {
                                unsafe {
                                    avx2_sep::acc_add_sub_f32(
                                        &mut acc_a[..len],
                                        &ta[aoff..aoff + len],
                                        &ta[soff..soff + len],
                                    );
                                    avx2_sep::acc_add_sub_f32(
                                        &mut acc_b[..len],
                                        &tb[aoff..aoff + len],
                                        &tb[soff..soff + len],
                                    );
                                }
                                continue;
                            }
                            #[cfg(target_arch = "aarch64")]
                            if use_neon {
                                unsafe {
                                    neon_sep::acc_add_sub_f32(
                                        &mut acc_a[..len],
                                        &ta[aoff..aoff + len],
                                        &ta[soff..soff + len],
                                    );
                                    neon_sep::acc_add_sub_f32(
                                        &mut acc_b[..len],
                                        &tb[aoff..aoff + len],
                                        &tb[soff..soff + len],
                                    );
                                }
                                continue;
                            }
                            for k in 0..len {
                                acc_a[k] += ta[aoff + k] as f64 - ta[soff + k] as f64;
                                acc_b[k] += tb[aoff + k] as f64 - tb[soff + k] as f64;
                            }
                        }
                    }
                }
            }
        });
    }
}

/// Fused horizontal pass computing both box mean of `srow` and box mean of `srow^2`
/// (edges extended).
fn box_h_row_pair_sq<const C: usize>(srow: &[f32], da: &mut [f32], db: &mut [f32], w: usize, r: usize, inv: f64) {
    if w <= 2 * r + 2 {
        let ri = r as isize;
        let mut am = [0.0f64; C];
        let mut asq = [0.0f64; C];
        for dx in -ri..=ri {
            let x = dx.clamp(0, w as isize - 1) as usize * C;
            for c in 0..C {
                let v = srow[x + c] as f64;
                am[c] += v;
                asq[c] += v * v;
            }
        }
        for x in 0..w {
            let xi = x as isize;
            let d = x * C;
            for c in 0..C {
                da[d + c] = (am[c] * inv) as f32;
                db[d + c] = (asq[c] * inv) as f32;
            }
            if x + 1 < w {
                let ax = (xi + ri + 1).clamp(0, w as isize - 1) as usize * C;
                let sx = (xi - ri).clamp(0, w as isize - 1) as usize * C;
                for c in 0..C {
                    let av = srow[ax + c] as f64;
                    let sv = srow[sx + c] as f64;
                    am[c] += av - sv;
                    asq[c] += av * av - sv * sv;
                }
            }
        }
        return;
    }
    let mut am = [0.0f64; C];
    let mut asq = [0.0f64; C];
    let first_w = (r + 1) as f64;
    for c in 0..C {
        let v = srow[c] as f64;
        am[c] = v * first_w;
        asq[c] = v * v * first_w;
    }
    for x in 1..=r {
        let k = x * C;
        for c in 0..C {
            let v = srow[k + c] as f64;
            am[c] += v;
            asq[c] += v * v;
        }
    }
    for x in 0..r {
        let d = x * C;
        let add = (x + r + 1) * C;
        for c in 0..C {
            da[d + c] = (am[c] * inv) as f32;
            db[d + c] = (asq[c] * inv) as f32;
            let av = srow[add + c] as f64;
            let sv = srow[c] as f64;
            am[c] += av - sv;
            asq[c] += av * av - sv * sv;
        }
    }
    let mid_end = w - r - 1;
    #[cfg(target_arch = "x86_64")]
    if C == 4 && simd::has_avx2_fma() {
        unsafe { avx2_sep::box_h_pair_sq_interior4(srow, da, db, r, mid_end, inv, &mut am, &mut asq) };
    } else {
        for x in r..mid_end {
            let d = x * C;
            let add = (x + r + 1) * C;
            let sub = (x - r) * C;
            for c in 0..C {
                da[d + c] = (am[c] * inv) as f32;
                db[d + c] = (asq[c] * inv) as f32;
                let av = srow[add + c] as f64;
                let sv = srow[sub + c] as f64;
                am[c] += av - sv;
                asq[c] += av * av - sv * sv;
            }
        }
    }
    #[cfg(target_arch = "aarch64")]
    if C == 4 && simd::has_neon() {
        unsafe { neon_sep::box_h_pair_sq_interior4(srow, da, db, r, mid_end, inv, &mut am, &mut asq) };
    } else {
        for x in r..mid_end {
            let d = x * C;
            let add = (x + r + 1) * C;
            let sub = (x - r) * C;
            for c in 0..C {
                da[d + c] = (am[c] * inv) as f32;
                db[d + c] = (asq[c] * inv) as f32;
                let av = srow[add + c] as f64;
                let sv = srow[sub + c] as f64;
                am[c] += av - sv;
                asq[c] += av * av - sv * sv;
            }
        }
    }
    #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
    for x in r..mid_end {
        let d = x * C;
        let add = (x + r + 1) * C;
        let sub = (x - r) * C;
        for c in 0..C {
            da[d + c] = (am[c] * inv) as f32;
            db[d + c] = (asq[c] * inv) as f32;
            let av = srow[add + c] as f64;
            let sv = srow[sub + c] as f64;
            am[c] += av - sv;
            asq[c] += av * av - sv * sv;
        }
    }
    let last_k = (w - 1) * C;
    for x in mid_end..w {
        let d = x * C;
        let sub = (x - r) * C;
        for c in 0..C {
            da[d + c] = (am[c] * inv) as f32;
            db[d + c] = (asq[c] * inv) as f32;
            if x + 1 < w {
                let av = srow[last_k + c] as f64;
                let sv = srow[sub + c] as f64;
                am[c] += av - sv;
                asq[c] += av * av - sv * sv;
            }
        }
    }
}

#[cfg(target_arch = "x86_64")]
mod avx2_sep {
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn convolve_h_sym<const C: usize>(
        pad: &[f32],
        dst: &mut [f32],
        stride: usize,
        rad: usize,
        half_k: &[f32],
    ) {
        unsafe {
            let p = pad.as_ptr().add(rad * C);
            let dptr = dst.as_mut_ptr();
            let w0 = _mm256_set1_ps(half_k[0]);
            let mut j = 0usize;
            while j + 16 <= stride {
                let mut a0 = _mm256_mul_ps(w0, _mm256_loadu_ps(p.add(j)));
                let mut a1 = _mm256_mul_ps(w0, _mm256_loadu_ps(p.add(j + 8)));
                for d in 1..=rad {
                    let wd = _mm256_set1_ps(*half_k.get_unchecked(d));
                    let off = d * C;
                    let s0 = _mm256_add_ps(_mm256_loadu_ps(p.add(j).sub(off)), _mm256_loadu_ps(p.add(j + off)));
                    let s1 = _mm256_add_ps(_mm256_loadu_ps(p.add(j + 8).sub(off)), _mm256_loadu_ps(p.add(j + 8 + off)));
                    a0 = _mm256_fmadd_ps(wd, s0, a0);
                    a1 = _mm256_fmadd_ps(wd, s1, a1);
                }
                _mm256_storeu_ps(dptr.add(j), a0);
                _mm256_storeu_ps(dptr.add(j + 8), a1);
                j += 16;
            }
            while j + 8 <= stride {
                let mut a0 = _mm256_mul_ps(w0, _mm256_loadu_ps(p.add(j)));
                for d in 1..=rad {
                    let wd = _mm256_set1_ps(*half_k.get_unchecked(d));
                    let off = d * C;
                    let s0 = _mm256_add_ps(_mm256_loadu_ps(p.add(j).sub(off)), _mm256_loadu_ps(p.add(j + off)));
                    a0 = _mm256_fmadd_ps(wd, s0, a0);
                }
                _mm256_storeu_ps(dptr.add(j), a0);
                j += 8;
            }
            let base = rad * C;
            while j < stride {
                let mut acc = half_k[0] * pad[base + j];
                for d in 1..=rad {
                    let off = d * C;
                    acc += half_k[d] * (pad[base - off + j] + pad[base + off + j]);
                }
                dst[j] = acc;
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn convolve_v_tile(
        src: &[f32],
        center: &[f32],
        dst: &mut [f32],
        stride: usize,
        j0: usize,
        half_k: &[f32],
        pairs: &[(Option<usize>, Option<usize>)],
    ) {
        unsafe {
            let len = dst.len();
            let cptr = center.as_ptr();
            let dptr = dst.as_mut_ptr();
            let sptr = src.as_ptr();
            let w0 = _mm256_set1_ps(half_k[0]);
            let mut k = 0usize;
            while k + 16 <= len {
                let mut a0 = _mm256_mul_ps(w0, _mm256_loadu_ps(cptr.add(k)));
                let mut a1 = _mm256_mul_ps(w0, _mm256_loadu_ps(cptr.add(k + 8)));
                for (d, &(r_neg, r_pos)) in pairs.iter().enumerate() {
                    let wd = _mm256_set1_ps(*half_k.get_unchecked(d + 1));
                    match (r_neg, r_pos) {
                        (Some(a), Some(b)) => {
                            let pa = sptr.add(a * stride + j0 + k);
                            let pb = sptr.add(b * stride + j0 + k);
                            a0 = _mm256_fmadd_ps(wd, _mm256_add_ps(_mm256_loadu_ps(pa), _mm256_loadu_ps(pb)), a0);
                            a1 = _mm256_fmadd_ps(
                                wd,
                                _mm256_add_ps(_mm256_loadu_ps(pa.add(8)), _mm256_loadu_ps(pb.add(8))),
                                a1,
                            );
                        }
                        (Some(a), None) | (None, Some(a)) => {
                            let pa = sptr.add(a * stride + j0 + k);
                            a0 = _mm256_fmadd_ps(wd, _mm256_loadu_ps(pa), a0);
                            a1 = _mm256_fmadd_ps(wd, _mm256_loadu_ps(pa.add(8)), a1);
                        }
                        (None, None) => {}
                    }
                }
                _mm256_storeu_ps(dptr.add(k), a0);
                _mm256_storeu_ps(dptr.add(k + 8), a1);
                k += 16;
            }
            while k + 8 <= len {
                let mut a0 = _mm256_mul_ps(w0, _mm256_loadu_ps(cptr.add(k)));
                for (d, &(r_neg, r_pos)) in pairs.iter().enumerate() {
                    let wd = _mm256_set1_ps(*half_k.get_unchecked(d + 1));
                    match (r_neg, r_pos) {
                        (Some(a), Some(b)) => {
                            let pa = sptr.add(a * stride + j0 + k);
                            let pb = sptr.add(b * stride + j0 + k);
                            a0 = _mm256_fmadd_ps(wd, _mm256_add_ps(_mm256_loadu_ps(pa), _mm256_loadu_ps(pb)), a0);
                        }
                        (Some(a), None) | (None, Some(a)) => {
                            let pa = sptr.add(a * stride + j0 + k);
                            a0 = _mm256_fmadd_ps(wd, _mm256_loadu_ps(pa), a0);
                        }
                        (None, None) => {}
                    }
                }
                _mm256_storeu_ps(dptr.add(k), a0);
                k += 8;
            }
            while k < len {
                let mut acc = half_k[0] * center[k];
                for (d, &(r_neg, r_pos)) in pairs.iter().enumerate() {
                    let wd = half_k[d + 1];
                    match (r_neg, r_pos) {
                        (Some(a), Some(b)) => acc += wd * (src[a * stride + j0 + k] + src[b * stride + j0 + k]),
                        (Some(a), None) | (None, Some(a)) => acc += wd * src[a * stride + j0 + k],
                        (None, None) => {}
                    }
                }
                dst[k] = acc;
                k += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn box_h_interior4(
        srow: &[f32],
        drow: &mut [f32],
        r: usize,
        mid_end: usize,
        inv: f64,
        acc_arr: &mut [f64],
    ) {
        unsafe {
            let mut acc = _mm256_loadu_pd(acc_arr.as_ptr());
            let vinv = _mm256_set1_pd(inv);
            let sptr = srow.as_ptr();
            let dptr = drow.as_mut_ptr();
            for x in r..mid_end {
                let out = _mm256_cvtpd_ps(_mm256_mul_pd(acc, vinv));
                _mm_storeu_ps(dptr.add(x * 4), out);
                let add = _mm256_cvtps_pd(_mm_loadu_ps(sptr.add((x + r + 1) * 4)));
                let sub = _mm256_cvtps_pd(_mm_loadu_ps(sptr.add((x - r) * 4)));
                acc = _mm256_add_pd(acc, _mm256_sub_pd(add, sub));
            }
            _mm256_storeu_pd(acc_arr.as_mut_ptr(), acc);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn box_h_pair_sq_interior4(
        srow: &[f32],
        da: &mut [f32],
        db: &mut [f32],
        r: usize,
        mid_end: usize,
        inv: f64,
        am_arr: &mut [f64],
        asq_arr: &mut [f64],
    ) {
        unsafe {
            let mut am = _mm256_loadu_pd(am_arr.as_ptr());
            let mut asq = _mm256_loadu_pd(asq_arr.as_ptr());
            let vinv = _mm256_set1_pd(inv);
            let sptr = srow.as_ptr();
            let dap = da.as_mut_ptr();
            let dbp = db.as_mut_ptr();
            for x in r..mid_end {
                _mm_storeu_ps(dap.add(x * 4), _mm256_cvtpd_ps(_mm256_mul_pd(am, vinv)));
                _mm_storeu_ps(dbp.add(x * 4), _mm256_cvtpd_ps(_mm256_mul_pd(asq, vinv)));
                let av = _mm256_cvtps_pd(_mm_loadu_ps(sptr.add((x + r + 1) * 4)));
                let sv = _mm256_cvtps_pd(_mm_loadu_ps(sptr.add((x - r) * 4)));
                am = _mm256_add_pd(am, _mm256_sub_pd(av, sv));
                asq = _mm256_fmadd_pd(av, av, _mm256_fnmadd_pd(sv, sv, asq));
            }
            _mm256_storeu_pd(am_arr.as_mut_ptr(), am);
            _mm256_storeu_pd(asq_arr.as_mut_ptr(), asq);
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn acc_add_f32(acc: &mut [f64], src: &[f32]) {
        unsafe {
            let len = acc.len();
            let ap = acc.as_mut_ptr();
            let sp = src.as_ptr();
            let mut k = 0usize;
            while k + 8 <= len {
                let a0 = _mm256_loadu_pd(ap.add(k));
                let a1 = _mm256_loadu_pd(ap.add(k + 4));
                let s0 = _mm256_cvtps_pd(_mm_loadu_ps(sp.add(k)));
                let s1 = _mm256_cvtps_pd(_mm_loadu_ps(sp.add(k + 4)));
                _mm256_storeu_pd(ap.add(k), _mm256_add_pd(a0, s0));
                _mm256_storeu_pd(ap.add(k + 4), _mm256_add_pd(a1, s1));
                k += 8;
            }
            while k + 4 <= len {
                let a0 = _mm256_loadu_pd(ap.add(k));
                let s0 = _mm256_cvtps_pd(_mm_loadu_ps(sp.add(k)));
                _mm256_storeu_pd(ap.add(k), _mm256_add_pd(a0, s0));
                k += 4;
            }
            while k < len {
                *acc.get_unchecked_mut(k) += *src.get_unchecked(k) as f64;
                k += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn acc_add_sub_f32(acc: &mut [f64], add: &[f32], sub: &[f32]) {
        unsafe {
            let len = acc.len();
            let ap = acc.as_mut_ptr();
            let addp = add.as_ptr();
            let subp = sub.as_ptr();
            let mut k = 0usize;
            while k + 8 <= len {
                let a0 = _mm256_loadu_pd(ap.add(k));
                let a1 = _mm256_loadu_pd(ap.add(k + 4));
                let d0 = _mm256_sub_pd(
                    _mm256_cvtps_pd(_mm_loadu_ps(addp.add(k))),
                    _mm256_cvtps_pd(_mm_loadu_ps(subp.add(k))),
                );
                let d1 = _mm256_sub_pd(
                    _mm256_cvtps_pd(_mm_loadu_ps(addp.add(k + 4))),
                    _mm256_cvtps_pd(_mm_loadu_ps(subp.add(k + 4))),
                );
                _mm256_storeu_pd(ap.add(k), _mm256_add_pd(a0, d0));
                _mm256_storeu_pd(ap.add(k + 4), _mm256_add_pd(a1, d1));
                k += 8;
            }
            while k + 4 <= len {
                let a0 = _mm256_loadu_pd(ap.add(k));
                let d0 = _mm256_sub_pd(
                    _mm256_cvtps_pd(_mm_loadu_ps(addp.add(k))),
                    _mm256_cvtps_pd(_mm_loadu_ps(subp.add(k))),
                );
                _mm256_storeu_pd(ap.add(k), _mm256_add_pd(a0, d0));
                k += 4;
            }
            while k < len {
                *acc.get_unchecked_mut(k) += *add.get_unchecked(k) as f64 - *sub.get_unchecked(k) as f64;
                k += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn store_scaled_f64(acc: &[f64], inv: f64, dst: &mut [f32]) {
        unsafe {
            let len = acc.len();
            let ap = acc.as_ptr();
            let dp = dst.as_mut_ptr();
            let vinv = _mm256_set1_pd(inv);
            let mut k = 0usize;
            while k + 8 <= len {
                let lo = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(ap.add(k)), vinv));
                let hi = _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(ap.add(k + 4)), vinv));
                _mm256_storeu_ps(dp.add(k), _mm256_set_m128(hi, lo));
                k += 8;
            }
            while k + 4 <= len {
                _mm_storeu_ps(dp.add(k), _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(ap.add(k)), vinv)));
                k += 4;
            }
            while k < len {
                *dst.get_unchecked_mut(k) = (*acc.get_unchecked(k) * inv) as f32;
                k += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn store_guided_ab(acc_m: &[f64], acc_s: &[f64], inv: f64, eps: f32, oa: &mut [f32], ob: &mut [f32]) {
        unsafe {
            let len = acc_m.len();
            let mp = acc_m.as_ptr();
            let sp = acc_s.as_ptr();
            let oap = oa.as_mut_ptr();
            let obp = ob.as_mut_ptr();
            let vinv = _mm256_set1_pd(inv);
            let zero = _mm256_setzero_ps();
            let veps = _mm256_set1_ps(eps);
            let mut k = 0usize;
            while k + 8 <= len {
                let m = _mm256_set_m128(
                    _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(mp.add(k + 4)), vinv)),
                    _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(mp.add(k)), vinv)),
                );
                let ms = _mm256_set_m128(
                    _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(sp.add(k + 4)), vinv)),
                    _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(sp.add(k)), vinv)),
                );
                let var = _mm256_max_ps(zero, _mm256_fnmadd_ps(m, m, ms));
                let a = _mm256_div_ps(var, _mm256_add_ps(var, veps));
                let b = _mm256_fnmadd_ps(a, m, m);
                _mm256_storeu_ps(oap.add(k), a);
                _mm256_storeu_ps(obp.add(k), b);
                k += 8;
            }
            while k < len {
                let m = (acc_m[k] * inv) as f32;
                let ms = (acc_s[k] * inv) as f32;
                let var = (ms - m * m).max(0.0);
                let a = var / (var + eps);
                oa[k] = a;
                ob[k] = m - a * m;
                k += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn store_guided_apply(acc_a: &[f64], acc_b: &[f64], inv: f64, src: &[f32], dst: &mut [f32]) {
        unsafe {
            let len = acc_a.len();
            let ap = acc_a.as_ptr();
            let bp = acc_b.as_ptr();
            let sp = src.as_ptr();
            let dp = dst.as_mut_ptr();
            let vinv = _mm256_set1_pd(inv);
            let mut k = 0usize;
            while k + 8 <= len {
                let ma = _mm256_set_m128(
                    _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(ap.add(k + 4)), vinv)),
                    _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(ap.add(k)), vinv)),
                );
                let mb = _mm256_set_m128(
                    _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(bp.add(k + 4)), vinv)),
                    _mm256_cvtpd_ps(_mm256_mul_pd(_mm256_loadu_pd(bp.add(k)), vinv)),
                );
                let sv = _mm256_loadu_ps(sp.add(k));
                _mm256_storeu_ps(dp.add(k), _mm256_fmadd_ps(ma, sv, mb));
                k += 8;
            }
            while k < len {
                let ma = (acc_a[k] * inv) as f32;
                let mb = (acc_b[k] * inv) as f32;
                dst[k] = ma * src[k] + mb;
                k += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_sep {
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    pub unsafe fn convolve_h_sym<const C: usize>(
        pad: &[f32],
        dst: &mut [f32],
        stride: usize,
        rad: usize,
        half_k: &[f32],
    ) {
        let p = unsafe { pad.as_ptr().add(rad * C) };
        let dptr = dst.as_mut_ptr();
        let w0 = vdupq_n_f32(half_k[0]);
        let mut j = 0usize;
        while j + 16 <= stride {
            let mut a0 = vmulq_f32(w0, unsafe { vld1q_f32(p.add(j)) });
            let mut a1 = vmulq_f32(w0, unsafe { vld1q_f32(p.add(j + 4)) });
            let mut a2 = vmulq_f32(w0, unsafe { vld1q_f32(p.add(j + 8)) });
            let mut a3 = vmulq_f32(w0, unsafe { vld1q_f32(p.add(j + 12)) });
            for d in 1..=rad {
                let wd = vdupq_n_f32(unsafe { *half_k.get_unchecked(d) });
                let off = d * C;
                let (l0, r0, l1, r1, l2, r2, l3, r3) = unsafe {
                    let pj = p.add(j);
                    let pn = pj.sub(off);
                    let pp = pj.add(off);
                    (
                        vld1q_f32(pn),
                        vld1q_f32(pp),
                        vld1q_f32(pn.add(4)),
                        vld1q_f32(pp.add(4)),
                        vld1q_f32(pn.add(8)),
                        vld1q_f32(pp.add(8)),
                        vld1q_f32(pn.add(12)),
                        vld1q_f32(pp.add(12)),
                    )
                };
                a0 = vfmaq_f32(a0, wd, vaddq_f32(l0, r0));
                a1 = vfmaq_f32(a1, wd, vaddq_f32(l1, r1));
                a2 = vfmaq_f32(a2, wd, vaddq_f32(l2, r2));
                a3 = vfmaq_f32(a3, wd, vaddq_f32(l3, r3));
            }
            unsafe {
                vst1q_f32(dptr.add(j), a0);
                vst1q_f32(dptr.add(j + 4), a1);
                vst1q_f32(dptr.add(j + 8), a2);
                vst1q_f32(dptr.add(j + 12), a3);
            }
            j += 16;
        }
        while j + 8 <= stride {
            let mut a0 = vmulq_f32(w0, unsafe { vld1q_f32(p.add(j)) });
            let mut a1 = vmulq_f32(w0, unsafe { vld1q_f32(p.add(j + 4)) });
            for d in 1..=rad {
                let wd = vdupq_n_f32(unsafe { *half_k.get_unchecked(d) });
                let off = d * C;
                let (l0, r0, l1, r1) = unsafe {
                    let pj = p.add(j);
                    let pn = pj.sub(off);
                    let pp = pj.add(off);
                    (vld1q_f32(pn), vld1q_f32(pp), vld1q_f32(pn.add(4)), vld1q_f32(pp.add(4)))
                };
                a0 = vfmaq_f32(a0, wd, vaddq_f32(l0, r0));
                a1 = vfmaq_f32(a1, wd, vaddq_f32(l1, r1));
            }
            unsafe {
                vst1q_f32(dptr.add(j), a0);
                vst1q_f32(dptr.add(j + 4), a1);
            }
            j += 8;
        }
        while j + 4 <= stride {
            let mut a0 = vmulq_f32(w0, unsafe { vld1q_f32(p.add(j)) });
            for d in 1..=rad {
                let wd = vdupq_n_f32(unsafe { *half_k.get_unchecked(d) });
                let off = d * C;
                let (l0, r0) = unsafe {
                    let pj = p.add(j);
                    (vld1q_f32(pj.sub(off)), vld1q_f32(pj.add(off)))
                };
                a0 = vfmaq_f32(a0, wd, vaddq_f32(l0, r0));
            }
            unsafe { vst1q_f32(dptr.add(j), a0) };
            j += 4;
        }
        let base = rad * C;
        while j < stride {
            let mut acc = half_k[0] * pad[base + j];
            for d in 1..=rad {
                let off = d * C;
                acc += half_k[d] * (pad[base - off + j] + pad[base + off + j]);
            }
            dst[j] = acc;
            j += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn convolve_v_tile(
        src: &[f32],
        center: &[f32],
        dst: &mut [f32],
        stride: usize,
        j0: usize,
        half_k: &[f32],
        pairs: &[(Option<usize>, Option<usize>)],
    ) {
        let len = dst.len();
        let cptr = center.as_ptr();
        let dptr = dst.as_mut_ptr();
        let sptr = src.as_ptr();
        let w0 = vdupq_n_f32(half_k[0]);
        let mut k = 0usize;
        while k + 16 <= len {
            let mut a0 = vmulq_f32(w0, unsafe { vld1q_f32(cptr.add(k)) });
            let mut a1 = vmulq_f32(w0, unsafe { vld1q_f32(cptr.add(k + 4)) });
            let mut a2 = vmulq_f32(w0, unsafe { vld1q_f32(cptr.add(k + 8)) });
            let mut a3 = vmulq_f32(w0, unsafe { vld1q_f32(cptr.add(k + 12)) });
            for (d, &(r_neg, r_pos)) in pairs.iter().enumerate() {
                let wd = vdupq_n_f32(unsafe { *half_k.get_unchecked(d + 1) });
                match (r_neg, r_pos) {
                    (Some(a), Some(b)) => {
                        let (va0, vb0, va1, vb1, va2, vb2, va3, vb3) = unsafe {
                            let pa = sptr.add(a * stride + j0 + k);
                            let pb = sptr.add(b * stride + j0 + k);
                            (
                                vld1q_f32(pa),
                                vld1q_f32(pb),
                                vld1q_f32(pa.add(4)),
                                vld1q_f32(pb.add(4)),
                                vld1q_f32(pa.add(8)),
                                vld1q_f32(pb.add(8)),
                                vld1q_f32(pa.add(12)),
                                vld1q_f32(pb.add(12)),
                            )
                        };
                        a0 = vfmaq_f32(a0, wd, vaddq_f32(va0, vb0));
                        a1 = vfmaq_f32(a1, wd, vaddq_f32(va1, vb1));
                        a2 = vfmaq_f32(a2, wd, vaddq_f32(va2, vb2));
                        a3 = vfmaq_f32(a3, wd, vaddq_f32(va3, vb3));
                    }
                    (Some(a), None) | (None, Some(a)) => {
                        let (va0, va1, va2, va3) = unsafe {
                            let pa = sptr.add(a * stride + j0 + k);
                            (vld1q_f32(pa), vld1q_f32(pa.add(4)), vld1q_f32(pa.add(8)), vld1q_f32(pa.add(12)))
                        };
                        a0 = vfmaq_f32(a0, wd, va0);
                        a1 = vfmaq_f32(a1, wd, va1);
                        a2 = vfmaq_f32(a2, wd, va2);
                        a3 = vfmaq_f32(a3, wd, va3);
                    }
                    (None, None) => {}
                }
            }
            unsafe {
                vst1q_f32(dptr.add(k), a0);
                vst1q_f32(dptr.add(k + 4), a1);
                vst1q_f32(dptr.add(k + 8), a2);
                vst1q_f32(dptr.add(k + 12), a3);
            }
            k += 16;
        }
        while k + 8 <= len {
            let mut a0 = vmulq_f32(w0, unsafe { vld1q_f32(cptr.add(k)) });
            let mut a1 = vmulq_f32(w0, unsafe { vld1q_f32(cptr.add(k + 4)) });
            for (d, &(r_neg, r_pos)) in pairs.iter().enumerate() {
                let wd = vdupq_n_f32(unsafe { *half_k.get_unchecked(d + 1) });
                match (r_neg, r_pos) {
                    (Some(a), Some(b)) => {
                        let (va0, vb0, va1, vb1) = unsafe {
                            let pa = sptr.add(a * stride + j0 + k);
                            let pb = sptr.add(b * stride + j0 + k);
                            (vld1q_f32(pa), vld1q_f32(pb), vld1q_f32(pa.add(4)), vld1q_f32(pb.add(4)))
                        };
                        a0 = vfmaq_f32(a0, wd, vaddq_f32(va0, vb0));
                        a1 = vfmaq_f32(a1, wd, vaddq_f32(va1, vb1));
                    }
                    (Some(a), None) | (None, Some(a)) => {
                        let (va0, va1) = unsafe {
                            let pa = sptr.add(a * stride + j0 + k);
                            (vld1q_f32(pa), vld1q_f32(pa.add(4)))
                        };
                        a0 = vfmaq_f32(a0, wd, va0);
                        a1 = vfmaq_f32(a1, wd, va1);
                    }
                    (None, None) => {}
                }
            }
            unsafe {
                vst1q_f32(dptr.add(k), a0);
                vst1q_f32(dptr.add(k + 4), a1);
            }
            k += 8;
        }
        while k + 4 <= len {
            let mut a0 = vmulq_f32(w0, unsafe { vld1q_f32(cptr.add(k)) });
            for (d, &(r_neg, r_pos)) in pairs.iter().enumerate() {
                let wd = vdupq_n_f32(unsafe { *half_k.get_unchecked(d + 1) });
                match (r_neg, r_pos) {
                    (Some(a), Some(b)) => {
                        let (va0, vb0) = unsafe {
                            let pa = sptr.add(a * stride + j0 + k);
                            let pb = sptr.add(b * stride + j0 + k);
                            (vld1q_f32(pa), vld1q_f32(pb))
                        };
                        a0 = vfmaq_f32(a0, wd, vaddq_f32(va0, vb0));
                    }
                    (Some(a), None) | (None, Some(a)) => {
                        let va0 = unsafe { vld1q_f32(sptr.add(a * stride + j0 + k)) };
                        a0 = vfmaq_f32(a0, wd, va0);
                    }
                    (None, None) => {}
                }
            }
            unsafe { vst1q_f32(dptr.add(k), a0) };
            k += 4;
        }
        while k < len {
            let mut acc = half_k[0] * center[k];
            for (d, &(r_neg, r_pos)) in pairs.iter().enumerate() {
                let wd = half_k[d + 1];
                match (r_neg, r_pos) {
                    (Some(a), Some(b)) => acc += wd * (src[a * stride + j0 + k] + src[b * stride + j0 + k]),
                    (Some(a), None) | (None, Some(a)) => acc += wd * src[a * stride + j0 + k],
                    (None, None) => {}
                }
            }
            dst[k] = acc;
            k += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn box_h_interior4(
        srow: &[f32],
        drow: &mut [f32],
        r: usize,
        mid_end: usize,
        inv: f64,
        acc_arr: &mut [f64],
    ) {
        let ap = acc_arr.as_mut_ptr();
        let (mut acc0, mut acc1) = unsafe { (vld1q_f64(ap), vld1q_f64(ap.add(2))) };
        let vinv = vdupq_n_f64(inv);
        let sptr = srow.as_ptr();
        let dptr = drow.as_mut_ptr();
        for x in r..mid_end {
            let out = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(acc0, vinv)), vmulq_f64(acc1, vinv));
            let (addv, subv) = unsafe {
                vst1q_f32(dptr.add(x * 4), out);
                (vld1q_f32(sptr.add((x + r + 1) * 4)), vld1q_f32(sptr.add((x - r) * 4)))
            };
            let add0 = vcvt_f64_f32(vget_low_f32(addv));
            let add1 = vcvt_high_f64_f32(addv);
            let sub0 = vcvt_f64_f32(vget_low_f32(subv));
            let sub1 = vcvt_high_f64_f32(subv);
            acc0 = vaddq_f64(acc0, vsubq_f64(add0, sub0));
            acc1 = vaddq_f64(acc1, vsubq_f64(add1, sub1));
        }
        unsafe {
            vst1q_f64(ap, acc0);
            vst1q_f64(ap.add(2), acc1);
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn box_h_pair_sq_interior4(
        srow: &[f32],
        da: &mut [f32],
        db: &mut [f32],
        r: usize,
        mid_end: usize,
        inv: f64,
        am_arr: &mut [f64],
        asq_arr: &mut [f64],
    ) {
        let amp = am_arr.as_mut_ptr();
        let asqp = asq_arr.as_mut_ptr();
        let (mut am0, mut am1, mut asq0, mut asq1) =
            unsafe { (vld1q_f64(amp), vld1q_f64(amp.add(2)), vld1q_f64(asqp), vld1q_f64(asqp.add(2))) };
        let vinv = vdupq_n_f64(inv);
        let sptr = srow.as_ptr();
        let dap = da.as_mut_ptr();
        let dbp = db.as_mut_ptr();
        for x in r..mid_end {
            let out_a = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(am0, vinv)), vmulq_f64(am1, vinv));
            let out_b = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(asq0, vinv)), vmulq_f64(asq1, vinv));
            let (av, sv) = unsafe {
                vst1q_f32(dap.add(x * 4), out_a);
                vst1q_f32(dbp.add(x * 4), out_b);
                (vld1q_f32(sptr.add((x + r + 1) * 4)), vld1q_f32(sptr.add((x - r) * 4)))
            };
            let av0 = vcvt_f64_f32(vget_low_f32(av));
            let av1 = vcvt_high_f64_f32(av);
            let sv0 = vcvt_f64_f32(vget_low_f32(sv));
            let sv1 = vcvt_high_f64_f32(sv);
            am0 = vaddq_f64(am0, vsubq_f64(av0, sv0));
            am1 = vaddq_f64(am1, vsubq_f64(av1, sv1));
            asq0 = vfmaq_f64(vfmsq_f64(asq0, sv0, sv0), av0, av0);
            asq1 = vfmaq_f64(vfmsq_f64(asq1, sv1, sv1), av1, av1);
        }
        unsafe {
            vst1q_f64(amp, am0);
            vst1q_f64(amp.add(2), am1);
            vst1q_f64(asqp, asq0);
            vst1q_f64(asqp.add(2), asq1);
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn acc_add_f32(acc: &mut [f64], src: &[f32]) {
        let len = acc.len();
        let ap = acc.as_mut_ptr();
        let sp = src.as_ptr();
        let mut k = 0usize;
        while k + 8 <= len {
            let (a0, a1, a2, a3, s0, s1) = unsafe {
                (
                    vld1q_f64(ap.add(k)),
                    vld1q_f64(ap.add(k + 2)),
                    vld1q_f64(ap.add(k + 4)),
                    vld1q_f64(ap.add(k + 6)),
                    vld1q_f32(sp.add(k)),
                    vld1q_f32(sp.add(k + 4)),
                )
            };
            let r0 = vaddq_f64(a0, vcvt_f64_f32(vget_low_f32(s0)));
            let r1 = vaddq_f64(a1, vcvt_high_f64_f32(s0));
            let r2 = vaddq_f64(a2, vcvt_f64_f32(vget_low_f32(s1)));
            let r3 = vaddq_f64(a3, vcvt_high_f64_f32(s1));
            unsafe {
                vst1q_f64(ap.add(k), r0);
                vst1q_f64(ap.add(k + 2), r1);
                vst1q_f64(ap.add(k + 4), r2);
                vst1q_f64(ap.add(k + 6), r3);
            }
            k += 8;
        }
        while k + 4 <= len {
            let (a0, a1, s0) = unsafe { (vld1q_f64(ap.add(k)), vld1q_f64(ap.add(k + 2)), vld1q_f32(sp.add(k))) };
            let r0 = vaddq_f64(a0, vcvt_f64_f32(vget_low_f32(s0)));
            let r1 = vaddq_f64(a1, vcvt_high_f64_f32(s0));
            unsafe {
                vst1q_f64(ap.add(k), r0);
                vst1q_f64(ap.add(k + 2), r1);
            }
            k += 4;
        }
        while k < len {
            unsafe { *acc.get_unchecked_mut(k) += *src.get_unchecked(k) as f64 };
            k += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn acc_add_sub_f32(acc: &mut [f64], add: &[f32], sub: &[f32]) {
        let len = acc.len();
        let ap = acc.as_mut_ptr();
        let addp = add.as_ptr();
        let subp = sub.as_ptr();
        let mut k = 0usize;
        while k + 8 <= len {
            let (a0, a1, a2, a3, p0, q0, p1, q1) = unsafe {
                (
                    vld1q_f64(ap.add(k)),
                    vld1q_f64(ap.add(k + 2)),
                    vld1q_f64(ap.add(k + 4)),
                    vld1q_f64(ap.add(k + 6)),
                    vld1q_f32(addp.add(k)),
                    vld1q_f32(subp.add(k)),
                    vld1q_f32(addp.add(k + 4)),
                    vld1q_f32(subp.add(k + 4)),
                )
            };
            let d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(p0)), vcvt_f64_f32(vget_low_f32(q0)));
            let d1 = vsubq_f64(vcvt_high_f64_f32(p0), vcvt_high_f64_f32(q0));
            let d2 = vsubq_f64(vcvt_f64_f32(vget_low_f32(p1)), vcvt_f64_f32(vget_low_f32(q1)));
            let d3 = vsubq_f64(vcvt_high_f64_f32(p1), vcvt_high_f64_f32(q1));
            unsafe {
                vst1q_f64(ap.add(k), vaddq_f64(a0, d0));
                vst1q_f64(ap.add(k + 2), vaddq_f64(a1, d1));
                vst1q_f64(ap.add(k + 4), vaddq_f64(a2, d2));
                vst1q_f64(ap.add(k + 6), vaddq_f64(a3, d3));
            }
            k += 8;
        }
        while k + 4 <= len {
            let (a0, a1, p0, q0) = unsafe {
                (vld1q_f64(ap.add(k)), vld1q_f64(ap.add(k + 2)), vld1q_f32(addp.add(k)), vld1q_f32(subp.add(k)))
            };
            let d0 = vsubq_f64(vcvt_f64_f32(vget_low_f32(p0)), vcvt_f64_f32(vget_low_f32(q0)));
            let d1 = vsubq_f64(vcvt_high_f64_f32(p0), vcvt_high_f64_f32(q0));
            unsafe {
                vst1q_f64(ap.add(k), vaddq_f64(a0, d0));
                vst1q_f64(ap.add(k + 2), vaddq_f64(a1, d1));
            }
            k += 4;
        }
        while k < len {
            unsafe {
                *acc.get_unchecked_mut(k) += *add.get_unchecked(k) as f64 - *sub.get_unchecked(k) as f64;
            }
            k += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn store_scaled_f64(acc: &[f64], inv: f64, dst: &mut [f32]) {
        let len = acc.len();
        let ap = acc.as_ptr();
        let dp = dst.as_mut_ptr();
        let vinv = vdupq_n_f64(inv);
        let mut k = 0usize;
        while k + 8 <= len {
            let (a0, a1, a2, a3) = unsafe {
                (vld1q_f64(ap.add(k)), vld1q_f64(ap.add(k + 2)), vld1q_f64(ap.add(k + 4)), vld1q_f64(ap.add(k + 6)))
            };
            let o0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a0, vinv)), vmulq_f64(a1, vinv));
            let o1 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a2, vinv)), vmulq_f64(a3, vinv));
            unsafe {
                vst1q_f32(dp.add(k), o0);
                vst1q_f32(dp.add(k + 4), o1);
            }
            k += 8;
        }
        while k + 4 <= len {
            let (a0, a1) = unsafe { (vld1q_f64(ap.add(k)), vld1q_f64(ap.add(k + 2))) };
            let o0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a0, vinv)), vmulq_f64(a1, vinv));
            unsafe { vst1q_f32(dp.add(k), o0) };
            k += 4;
        }
        while k < len {
            unsafe { *dst.get_unchecked_mut(k) = (*acc.get_unchecked(k) * inv) as f32 };
            k += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn store_guided_ab(acc_m: &[f64], acc_s: &[f64], inv: f64, eps: f32, oa: &mut [f32], ob: &mut [f32]) {
        let len = acc_m.len();
        let mp = acc_m.as_ptr();
        let sp = acc_s.as_ptr();
        let oap = oa.as_mut_ptr();
        let obp = ob.as_mut_ptr();
        let vinv = vdupq_n_f64(inv);
        let zero = vdupq_n_f32(0.0);
        let veps = vdupq_n_f32(eps);
        let mut k = 0usize;
        while k + 8 <= len {
            let (m0, m1, m2, m3, s0, s1, s2, s3) = unsafe {
                (
                    vld1q_f64(mp.add(k)),
                    vld1q_f64(mp.add(k + 2)),
                    vld1q_f64(mp.add(k + 4)),
                    vld1q_f64(mp.add(k + 6)),
                    vld1q_f64(sp.add(k)),
                    vld1q_f64(sp.add(k + 2)),
                    vld1q_f64(sp.add(k + 4)),
                    vld1q_f64(sp.add(k + 6)),
                )
            };
            let mv0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(m0, vinv)), vmulq_f64(m1, vinv));
            let mv1 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(m2, vinv)), vmulq_f64(m3, vinv));
            let ms0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(s0, vinv)), vmulq_f64(s1, vinv));
            let ms1 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(s2, vinv)), vmulq_f64(s3, vinv));
            let var0 = vmaxnmq_f32(zero, vfmsq_f32(ms0, mv0, mv0));
            let var1 = vmaxnmq_f32(zero, vfmsq_f32(ms1, mv1, mv1));
            let a0 = vdivq_f32(var0, vaddq_f32(var0, veps));
            let a1 = vdivq_f32(var1, vaddq_f32(var1, veps));
            let b0 = vfmsq_f32(mv0, a0, mv0);
            let b1 = vfmsq_f32(mv1, a1, mv1);
            unsafe {
                vst1q_f32(oap.add(k), a0);
                vst1q_f32(oap.add(k + 4), a1);
                vst1q_f32(obp.add(k), b0);
                vst1q_f32(obp.add(k + 4), b1);
            }
            k += 8;
        }
        while k + 4 <= len {
            let (m0, m1, s0, s1) = unsafe {
                (vld1q_f64(mp.add(k)), vld1q_f64(mp.add(k + 2)), vld1q_f64(sp.add(k)), vld1q_f64(sp.add(k + 2)))
            };
            let mv0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(m0, vinv)), vmulq_f64(m1, vinv));
            let ms0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(s0, vinv)), vmulq_f64(s1, vinv));
            let var0 = vmaxnmq_f32(zero, vfmsq_f32(ms0, mv0, mv0));
            let a0 = vdivq_f32(var0, vaddq_f32(var0, veps));
            let b0 = vfmsq_f32(mv0, a0, mv0);
            unsafe {
                vst1q_f32(oap.add(k), a0);
                vst1q_f32(obp.add(k), b0);
            }
            k += 4;
        }
        while k < len {
            let m = (acc_m[k] * inv) as f32;
            let ms = (acc_s[k] * inv) as f32;
            let var = (ms - m * m).max(0.0);
            let a = var / (var + eps);
            oa[k] = a;
            ob[k] = m - a * m;
            k += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn store_guided_apply(acc_a: &[f64], acc_b: &[f64], inv: f64, src: &[f32], dst: &mut [f32]) {
        let len = acc_a.len();
        let ap = acc_a.as_ptr();
        let bp = acc_b.as_ptr();
        let sp = src.as_ptr();
        let dp = dst.as_mut_ptr();
        let vinv = vdupq_n_f64(inv);
        let mut k = 0usize;
        while k + 8 <= len {
            let (a0, a1, a2, a3, b0, b1, b2, b3, sv0, sv1) = unsafe {
                (
                    vld1q_f64(ap.add(k)),
                    vld1q_f64(ap.add(k + 2)),
                    vld1q_f64(ap.add(k + 4)),
                    vld1q_f64(ap.add(k + 6)),
                    vld1q_f64(bp.add(k)),
                    vld1q_f64(bp.add(k + 2)),
                    vld1q_f64(bp.add(k + 4)),
                    vld1q_f64(bp.add(k + 6)),
                    vld1q_f32(sp.add(k)),
                    vld1q_f32(sp.add(k + 4)),
                )
            };
            let ma0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a0, vinv)), vmulq_f64(a1, vinv));
            let ma1 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a2, vinv)), vmulq_f64(a3, vinv));
            let mb0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(b0, vinv)), vmulq_f64(b1, vinv));
            let mb1 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(b2, vinv)), vmulq_f64(b3, vinv));
            unsafe {
                vst1q_f32(dp.add(k), vfmaq_f32(mb0, ma0, sv0));
                vst1q_f32(dp.add(k + 4), vfmaq_f32(mb1, ma1, sv1));
            }
            k += 8;
        }
        while k + 4 <= len {
            let (a0, a1, b0, b1, sv0) = unsafe {
                (
                    vld1q_f64(ap.add(k)),
                    vld1q_f64(ap.add(k + 2)),
                    vld1q_f64(bp.add(k)),
                    vld1q_f64(bp.add(k + 2)),
                    vld1q_f32(sp.add(k)),
                )
            };
            let ma0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(a0, vinv)), vmulq_f64(a1, vinv));
            let mb0 = vcvt_high_f32_f64(vcvt_f32_f64(vmulq_f64(b0, vinv)), vmulq_f64(b1, vinv));
            unsafe { vst1q_f32(dp.add(k), vfmaq_f32(mb0, ma0, sv0)) };
            k += 4;
        }
        while k < len {
            let ma = (acc_a[k] * inv) as f32;
            let mb = (acc_b[k] * inv) as f32;
            dst[k] = ma * src[k] + mb;
            k += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Layer;

    fn random(w: usize, h: usize, seed: u64) -> Vec<f32> {
        let mut r = doodla_core::rng::rng(seed, 0);
        (0..w * h * 4).map(|_| r.f32()).collect()
    }

    /// The exact separable Gaussian with no reduction, for reference.
    fn exact_gauss(data: &[f32], w: usize, h: usize, sigma: f32, edge: Edge) -> Vec<f32> {
        let hk = gauss_half_kernel(sigma as f64);
        let mut out = vec![0.0f32; data.len()];
        let mut tmp = vec![0.0f32; data.len()];
        gauss_direct_into::<4>(data, &mut out, &mut tmp, w, h, &hk, edge);
        out
    }

    #[test]
    fn fast_gauss_matches_core_blur_below_reduction() {
        let (w, h) = (97, 83);
        let data = random(w, h, 11);
        for &sigma in &[1.5f32, 4.0, 7.5] {
            for &edge in &[Edge::Extend, Edge::Transparent, Edge::Wrap] {
                let mut ref_l = Layer::from_data(w, h, 1.0, data.clone());
                core_blur::gaussian_layer(&mut ref_l, sigma, sigma, edge, false);
                let mut fast = data.clone();
                let mut tmp = vec![0.0f32; fast.len()];
                gauss_planes_in_place::<4>(&mut fast, &mut tmp, w, h, sigma, edge);
                let err = fast.iter().zip(&ref_l.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-4, "sigma={sigma} edge={edge:?} err={err}");
            }
        }
    }

    #[test]
    fn reduced_gauss_is_close_to_the_exact_kernel() {
        for &(w, h) in &[(97usize, 83usize), (128, 64), (61, 1)] {
            let data = random(w, h, 5);
            for &sigma in &[8.0f32, 12.0, 21.0] {
                for &edge in &[Edge::Extend, Edge::Transparent] {
                    let want = exact_gauss(&data, w, h, sigma, edge);
                    let mut fast = data.clone();
                    let mut tmp = vec![0.0f32; fast.len()];
                    gauss_planes_in_place::<4>(&mut fast, &mut tmp, w, h, sigma, edge);
                    let (mut err, mut at) = (0.0f32, 0usize);
                    for (i, (a, b)) in fast.iter().zip(&want).enumerate() {
                        if (a - b).abs() > err {
                            err = (a - b).abs();
                            at = i;
                        }
                    }
                    let (px, py) = ((at / 4) % w, at / 4 / w);
                    assert!(
                        err < 8e-3,
                        "{w}x{h} sigma={sigma} edge={edge:?} err={err} at ({px},{py}) {} {}",
                        fast[at],
                        want[at]
                    );
                }
            }
        }
    }

    #[test]
    fn gauss_is_mirror_symmetric_at_every_radius() {
        for &(w, h) in &[(17usize, 1usize), (16, 3), (33, 9), (1, 1), (8, 5)] {
            let data = random(w, h, 9);
            let mirror = |d: &[f32]| -> Vec<f32> {
                let mut m = vec![0.0f32; d.len()];
                for y in 0..h {
                    for x in 0..w {
                        let (a, b) = ((y * w + x) * 4, (y * w + (w - 1 - x)) * 4);
                        m[b..b + 4].copy_from_slice(&d[a..a + 4]);
                    }
                }
                m
            };
            for &sigma in &[0.7f32, 7.99, 8.0, 13.0, 40.0, 300.0] {
                for &edge in &[Edge::Extend, Edge::Transparent] {
                    let mut a = data.clone();
                    let mut b = mirror(&data);
                    let mut tmp = vec![0.0f32; a.len()];
                    gauss_planes_in_place::<4>(&mut a, &mut tmp, w, h, sigma, edge);
                    gauss_planes_in_place::<4>(&mut b, &mut tmp, w, h, sigma, edge);
                    let err = mirror(&a).iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0.0f32, f32::max);
                    assert!(err < 1e-5, "{w}x{h} sigma={sigma} edge={edge:?} err={err}");
                }
            }
        }
    }

    #[test]
    fn huge_gauss_on_a_tiny_layer_is_quick_and_finite() {
        let data = vec![0.25f32, 0.5, 0.75, 1.0];
        for &edge in &[Edge::Extend, Edge::Transparent, Edge::Wrap] {
            let mut a = data.clone();
            let mut tmp = vec![0.0f32; 4];
            let t = std::time::Instant::now();
            gauss_planes_in_place::<4>(&mut a, &mut tmp, 1, 1, 65536.0, edge);
            assert!(t.elapsed().as_secs_f32() < 0.05, "{:?}", t.elapsed());
            assert!(a.iter().all(|v| v.is_finite()));
            if edge != Edge::Transparent {
                assert!(a.iter().zip(&data).all(|(p, q)| (p - q).abs() < 1e-4), "{a:?}");
            }
        }
    }

    #[test]
    fn fast_box_matches_core_blur() {
        let (w, h) = (97, 83);
        let mut r = doodla_core::rng::rng(17, 0);
        let data: Vec<f32> = (0..w * h * 4).map(|_| r.f32()).collect();
        for &rad in &[2.0f32, 3.5, 9.0] {
            for &edge in &[Edge::Extend, Edge::Transparent, Edge::Wrap] {
                let mut ref_l = Layer::from_data(w, h, 1.0, data.clone());
                core_blur::box_layer(&mut ref_l, rad, rad, 1, edge, false);
                let mut fast = data.clone();
                box_planes_in_place::<4>(&mut fast, w, h, rad, 1, edge);
                let err = fast.iter().zip(&ref_l.data).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
                assert!(err < 1e-4, "1-pass rad={rad} edge={edge:?} err={err}");
            }
        }
    }

    #[test]
    fn fast_guided_matches_exact_on_edges_and_smooth() {
        let (w, h) = (256, 256);
        let mut r = doodla_core::rng::rng(23, 0);
        let mut data = vec![0.0f32; w * h * 4];
        for y in 0..h {
            for x in 0..w {
                let base = if x >= 128 { 0.85 } else { 0.15 };
                let noise = (r.f32() - 0.5) * 0.04;
                let v = (base + noise).clamp(0.0, 1.0);
                let i = (y * w + x) * 4;
                data[i..i + 4].copy_from_slice(&[v, v * 0.8, 1.0 - v * 0.5, 1.0]);
            }
        }
        for &rad in &[6usize, 12] {
            let mut exact = vec![0.0f32; data.len()];
            let mut fast = vec![0.0f32; data.len()];
            let mut sc = GuidedScratch::default();
            guided_exact_into::<4>(&data, &mut exact, w, h, rad, 0.01, &mut sc);
            guided_into::<4>(&data, &mut fast, w, h, rad, 0.01, &mut sc);
            let mut sq_sum = 0.0f64;
            for (&a, &b) in exact.iter().zip(&fast) {
                sq_sum += ((a - b) as f64).powi(2);
            }
            let rms = (sq_sum / data.len() as f64).sqrt();
            assert!(rms < 0.012, "rad={rad} rms={rms}");
            // Sharp edge preserved on both sides.
            let left = fast[(128 * w + 126) * 4];
            let right = fast[(128 * w + 129) * 4];
            assert!(left < 0.25 && right > 0.75, "rad={rad} left={left} right={right}");
        }
    }
}
