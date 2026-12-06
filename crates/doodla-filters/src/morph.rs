//! Custom convolution and morphology (dilate, erode, opening, closing) on color.

use crate::blur::{EDGES, EDGES_DOC, edge_for};
use crate::util::{self, idx, unpremul};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Registry, Value};
use doodla_core::{Error, par};

/// Adds the convolution and morphology ops.
pub fn register(reg: &mut Registry) {
    for op in [CONVOLVE, DILATE, ERODE, OPENING, CLOSING] {
        reg.add(op);
    }
}

const F: &str = "filters";

// ---------------------------------------------------------------------------
// Convolution

/// Custom convolution kernel.
pub const CONVOLVE: OpSpec = OpSpec {
    name: "convolve",
    family: F,
    kind: OpKind::Filter,
    doc: "Convolves with a custom kernel, a 2D list of weights such as [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] (sharpen) or [[-1, -1, 0], [-1, 0, 1], [0, 1, 1]] (emboss, with bias=0.5). A true convolution: the kernel is turned half a turn before it is applied, so [[1, 0, 0]] moves the image left. The sum is divided by divisor and bias is added.",
    params: &[
        ParamSpec::new("kernel", ParamKind::Any, DefaultValue::Required)
            .doc("Odd-sized 2D list or array of weights, rows top to bottom (up to 63 x 63)."),
        ParamSpec::float("divisor", 0.0)
            .range(-1.0e6, 1.0e6)
            .sweep(0.0, 4.0)
            .doc("Divides the weighted sum; 0 means the kernel's own sum (or 1 when that is 0)."),
        ParamSpec::float("bias", 0.0)
            .range(-1.0, 1.0)
            .sweep(0.0, 0.5)
            .doc("Added after dividing (0.5 centers zero-sum kernels on gray)."),
        ParamSpec::bool("alpha", false)
            .doc("Convolve alpha too (right for blurring shapes); False changes color only and keeps alpha."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: convolve,
};

/// A kernel's weights, width and height from a nested list or a 2D array.
pub(crate) fn parse_kernel(v: &Value) -> doodla_core::Result<(Vec<f32>, usize, usize)> {
    let op = "convolve";
    let (k, kw, kh) = match v {
        Value::Array(a) if a.shape.len() == 2 => (a.data.clone(), a.shape[1], a.shape[0]),
        Value::List(rows) if rows.iter().all(|r| matches!(r, Value::List(_) | Value::Array(_))) => {
            let parsed: Vec<Vec<f64>> =
                rows.iter().map(|r| util::numbers(op, "kernel", r)).collect::<doodla_core::Result<_>>()?;
            let kw = parsed.first().map_or(0, |r| r.len());
            if parsed.iter().any(|r| r.len() != kw) {
                return Err(Error::value("convolve: every kernel row must have the same length"));
            }
            (parsed.into_iter().flatten().map(|x| x as f32).collect(), kw, rows.len())
        }
        v => {
            let flat = util::numbers(op, "kernel", v)?;
            let n = (flat.len() as f64).sqrt().round() as usize;
            if n * n != flat.len() {
                return Err(Error::value(
                    "convolve: kernel must be a 2D list such as [[0, 1, 0], [1, 1, 1], [0, 1, 0]]",
                ));
            }
            (flat.into_iter().map(|x| x as f32).collect(), n, n)
        }
    };
    if kw % 2 == 0 || kh % 2 == 0 || kw == 0 || kh == 0 {
        return Err(Error::value(format!("convolve: kernel size must be odd in both directions, got {kw} x {kh}")));
    }
    if kw > 63 || kh > 63 {
        return Err(Error::value(format!(
            "convolve: kernel is {kw} x {kh}; the limit is 63 x 63 (use blur for big kernels)"
        )));
    }
    Ok((k, kw, kh))
}

fn convolve(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let (k, kw, kh) = parse_kernel(p.get("kernel"))?;
    let sum: f32 = k.iter().sum();
    let div = p.f("divisor") as f32;
    let div = if div != 0.0 {
        div
    } else if sum.abs() > 1e-6 {
        sum
    } else {
        1.0
    };
    let bias = p.f("bias") as f32;
    let with_alpha = p.b("alpha");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    // Work on straight color unless alpha is convolved too.
    let src: Vec<f32> = if with_alpha {
        layer.data.clone()
    } else {
        let mut s = vec![0.0f32; layer.data.len()];
        par::bands_mut(&mut s, w * 4, 16, |y0, band| {
            let base = y0 * w * 4;
            for (k, dst) in band.chunks_exact_mut(4).enumerate() {
                let (c, a) = unpremul(&layer.data[base + k * 4..base + k * 4 + 4]);
                dst[0] = c[0];
                dst[1] = c[1];
                dst[2] = c[2];
                dst[3] = a;
            }
        });
        s
    };
    let rx = kw / 2;
    let ry = kh / 2;
    let taps: Vec<(isize, isize, f32)> = (0..kh)
        .flat_map(|j| (0..kw).map(move |i| (i, j)))
        .filter_map(|(i, j)| {
            let wgt = k[j * kw + i] / div;
            // A true convolution: the kernel is turned half a turn, so the top-left
            // weight reads the pixel below and to the right.
            (wgt != 0.0).then_some((rx as isize - i as isize, ry as isize - j as isize, wgt))
        })
        .collect();
    #[cfg(target_arch = "x86_64")]
    let use_avx2 = crate::simd::has_avx2_fma();
    #[cfg(target_arch = "aarch64")]
    let use_neon = crate::simd::has_neon();
    let stride = w * 4;
    let left_end = rx.min(w);
    let right_start = w.saturating_sub(rx).max(left_end);
    par::bands_mut(&mut layer.data, stride, 16, |y0, band| {
        let mut row_taps: Vec<(usize, isize, f32)> = Vec::with_capacity(taps.len());
        for (dy_band, row) in band.chunks_exact_mut(stride).enumerate() {
            let y = y0 + dy_band;
            row_taps.clear();
            for &(dx, dy, wgt) in &taps {
                if let Some(sy) = idx(y as isize + dy, h, edge) {
                    row_taps.push((sy * stride, dx, wgt));
                }
            }
            // Left border
            for x in 0..left_end {
                convolve_px(&src, &row_taps, w, y, x, edge, bias, with_alpha, &mut row[x * 4..x * 4 + 4]);
            }
            // Interior: zero x-clamping
            if right_start > left_end {
                #[cfg(target_arch = "x86_64")]
                if use_avx2 {
                    unsafe {
                        avx2_morph::convolve_interior(
                            &src,
                            &row_taps,
                            y * stride,
                            left_end,
                            right_start,
                            bias,
                            with_alpha,
                            row,
                        );
                    }
                } else {
                    convolve_interior_scalar(&src, &row_taps, y * stride, left_end, right_start, bias, with_alpha, row);
                }
                #[cfg(target_arch = "aarch64")]
                if use_neon {
                    unsafe {
                        neon_morph::convolve_interior(
                            &src,
                            &row_taps,
                            y * stride,
                            left_end,
                            right_start,
                            bias,
                            with_alpha,
                            row,
                        );
                    }
                } else {
                    convolve_interior_scalar(&src, &row_taps, y * stride, left_end, right_start, bias, with_alpha, row);
                }
                #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
                convolve_interior_scalar(&src, &row_taps, y * stride, left_end, right_start, bias, with_alpha, row);
            }
            // Right border
            for x in right_start..w {
                convolve_px(&src, &row_taps, w, y, x, edge, bias, with_alpha, &mut row[x * 4..x * 4 + 4]);
            }
        }
    });
    Ok(Value::None)
}

#[allow(clippy::too_many_arguments)]
#[inline]
fn convolve_px(
    src: &[f32],
    row_taps: &[(usize, isize, f32)],
    w: usize,
    y: usize,
    x: usize,
    edge: doodla_core::blur::Edge,
    bias: f32,
    with_alpha: bool,
    px: &mut [f32],
) {
    let mut acc = [0.0f32; 4];
    for &(sy_off, dx, wgt) in row_taps {
        if let Some(sx) = idx(x as isize + dx, w, edge) {
            let i = sy_off + sx * 4;
            acc[0] += wgt * src[i];
            acc[1] += wgt * src[i + 1];
            acc[2] += wgt * src[i + 2];
            acc[3] += wgt * src[i + 3];
        }
    }
    if with_alpha {
        store_with_alpha(acc, bias, px);
    } else {
        let a = src[(y * w + x) * 4 + 3];
        px[0] = (acc[0] + bias) * a;
        px[1] = (acc[1] + bias) * a;
        px[2] = (acc[2] + bias) * a;
    }
}

/// Writes a convolved premultiplied pixel whose alpha was convolved too: alpha is
/// clamped to [0, 1], and a pixel left with no coverage carries no color (signed
/// kernels must not leave color that would add to the layers beneath).
#[inline]
fn store_with_alpha(acc: [f32; 4], bias: f32, px: &mut [f32]) {
    let a = acc[3].clamp(0.0, 1.0);
    if a > 0.0 {
        px[0] = acc[0] + bias * a;
        px[1] = acc[1] + bias * a;
        px[2] = acc[2] + bias * a;
        px[3] = a;
    } else {
        px[..4].fill(0.0);
    }
}

#[allow(clippy::too_many_arguments)]
fn convolve_interior_scalar(
    src: &[f32],
    row_taps: &[(usize, isize, f32)],
    row_off: usize,
    x0: usize,
    x1: usize,
    bias: f32,
    with_alpha: bool,
    row: &mut [f32],
) {
    for x in x0..x1 {
        let mut acc = [0.0f32; 4];
        for &(sy_off, dx, wgt) in row_taps {
            let i = sy_off + (x as isize + dx) as usize * 4;
            acc[0] += wgt * src[i];
            acc[1] += wgt * src[i + 1];
            acc[2] += wgt * src[i + 2];
            acc[3] += wgt * src[i + 3];
        }
        let px = &mut row[x * 4..x * 4 + 4];
        if with_alpha {
            store_with_alpha(acc, bias, px);
        } else {
            let a = src[row_off + x * 4 + 3];
            px[0] = (acc[0] + bias) * a;
            px[1] = (acc[1] + bias) * a;
            px[2] = (acc[2] + bias) * a;
        }
    }
}

// ---------------------------------------------------------------------------
// Morphology

const SHAPES: [&str; 2] = ["disc", "square"];

/// Half widths of each row of a structuring element of radius `r` pixels.
fn element(r: usize, shape: &str) -> Vec<usize> {
    let rr = (r as f32 + 0.5).powi(2);
    (-(r as isize)..=r as isize)
        .map(|dy| if shape == "square" { r } else { (rr - (dy * dy) as f32).max(0.0).sqrt().floor() as usize })
        .collect()
}

#[inline]
fn minmax_f32<const MIN: bool>(a: f32, b: f32) -> f32 {
    if MIN { a.min(b) } else { a.max(b) }
}

/// Running min/max over windows `2 * half + 1` wide of a padded row of `C`-value
/// pixels (van Herk / Gil-Werman: three comparisons per value whatever the width).
fn window_minmax<const C: usize, const MIN: bool>(
    src: &[f32],
    half: usize,
    out: &mut [f32],
    g: &mut Vec<f32>,
    hbuf: &mut Vec<f32>,
) {
    let n = src.len() / C;
    let k = 2 * half + 1;
    let m = out.len() / C;
    if half == 0 {
        out.copy_from_slice(&src[..m * C]);
        return;
    }
    #[cfg(target_arch = "x86_64")]
    if half <= 4 && crate::simd::has_avx2_fma() {
        unsafe { avx2_morph::window_minmax_small::<C, MIN>(src, half, out) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if half <= 4 && crate::simd::has_neon() {
        unsafe { neon_morph::window_minmax_small::<C, MIN>(src, half, out) };
        return;
    }
    g.resize(n * C, 0.0);
    hbuf.resize(n * C, 0.0);
    for b in (0..n).step_by(k) {
        let e = (b + k).min(n);
        g[b * C..b * C + C].copy_from_slice(&src[b * C..b * C + C]);
        for i in b + 1..e {
            for c in 0..C {
                g[i * C + c] = minmax_f32::<MIN>(g[(i - 1) * C + c], src[i * C + c]);
            }
        }
        hbuf[(e - 1) * C..e * C].copy_from_slice(&src[(e - 1) * C..e * C]);
        for i in (b..e - 1).rev() {
            for c in 0..C {
                hbuf[i * C + c] = minmax_f32::<MIN>(hbuf[(i + 1) * C + c], src[i * C + c]);
            }
        }
    }
    for x in 0..m {
        for c in 0..C {
            out[x * C + c] = minmax_f32::<MIN>(hbuf[x * C + c], g[(x + k - 1) * C + c]);
        }
    }
}

#[inline]
fn pad_row_extend<const C: usize>(srow: &[f32], padded: &mut [f32], w: usize, half: usize) {
    let first = &srow[..C];
    let last = &srow[(w - 1) * C..w * C];
    for i in 0..half {
        padded[i * C..i * C + C].copy_from_slice(first);
        let ro = (half + w + i) * C;
        padded[ro..ro + C].copy_from_slice(last);
    }
    padded[half * C..(half + w) * C].copy_from_slice(srow);
}

#[inline]
fn combine_minmax<const MIN: bool>(dst: &mut [f32], src: &[f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2_fma() {
        unsafe { avx2_morph::combine_minmax::<MIN>(dst, src) };
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::has_neon() {
        unsafe { neon_morph::combine_minmax::<MIN>(dst, src) };
        return;
    }
    for (o, &v) in dst.iter_mut().zip(src.iter()) {
        *o = minmax_f32::<MIN>(*o, v);
    }
}

/// Separable square dilation/erosion: one horizontal pass per row + transpose-free
/// tiled vertical pass.
fn morph_square<const C: usize, const MIN: bool>(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    let stride = w * C;
    let mut tmp = vec![0.0f32; src.len()];
    // Pass 1: Horizontal
    par::bands_mut(&mut tmp, stride, 16, |y0, band| {
        let mut padded = vec![0.0f32; (w + 2 * r) * C];
        let mut g = Vec::new();
        let mut hb = Vec::new();
        for (dy, drow) in band.chunks_exact_mut(stride).enumerate() {
            let y = y0 + dy;
            pad_row_extend::<C>(&src[y * stride..(y + 1) * stride], &mut padded, w, r);
            window_minmax::<C, MIN>(&padded, r, drow, &mut g, &mut hb);
        }
    });
    // Pass 2: Vertical (transpose-free column tiling)
    let mut out = vec![0.0f32; src.len()];
    let band_h = (2 * r).clamp(16, 64);
    let hi = h as isize - 1;
    let ri = r as isize;
    if r <= 4 {
        par::bands_mut(&mut out, stride, band_h, |y0, band| {
            let rows = band.len() / stride;
            for dy in 0..rows {
                let y = (y0 + dy) as isize;
                let drow = &mut band[dy * stride..(dy + 1) * stride];
                let r0 = (y - ri).clamp(0, hi) as usize * stride;
                drow.copy_from_slice(&tmp[r0..r0 + stride]);
                for d in (-ri + 1)..=ri {
                    let sy = (y + d).clamp(0, hi) as usize * stride;
                    combine_minmax::<MIN>(drow, &tmp[sy..sy + stride]);
                }
            }
        });
    } else {
        // Van Herk vertical over L1-resident column tiles (128 floats = 512 bytes/row).
        const TILE: usize = 128;
        let k = 2 * r + 1;
        par::bands_mut(&mut out, stride, band_h, |y0, band| {
            let rows = band.len() / stride;
            let n = rows + 2 * r;
            let mut g = vec![0.0f32; n * TILE];
            let mut hb = vec![0.0f32; n * TILE];
            for j0 in (0..stride).step_by(TILE) {
                let len = TILE.min(stride - j0);
                // Block-wise prefix (g) and suffix (hb) over the n padded rows.
                for b in (0..n).step_by(k) {
                    let e = (b + k).min(n);
                    let sy_b = (y0 as isize + b as isize - ri).clamp(0, hi) as usize;
                    g[b * TILE..b * TILE + len].copy_from_slice(&tmp[sy_b * stride + j0..sy_b * stride + j0 + len]);
                    for i in b + 1..e {
                        let sy = (y0 as isize + i as isize - ri).clamp(0, hi) as usize;
                        let srow = &tmp[sy * stride + j0..sy * stride + j0 + len];
                        let (prev_slice, cur_slice) = g.split_at_mut(i * TILE);
                        let prev = &prev_slice[(i - 1) * TILE..(i - 1) * TILE + len];
                        let cur = &mut cur_slice[..len];
                        cur.copy_from_slice(prev);
                        combine_minmax::<MIN>(cur, srow);
                    }
                    let sy_e = (y0 as isize + (e - 1) as isize - ri).clamp(0, hi) as usize;
                    hb[(e - 1) * TILE..(e - 1) * TILE + len]
                        .copy_from_slice(&tmp[sy_e * stride + j0..sy_e * stride + j0 + len]);
                    for i in (b..e - 1).rev() {
                        let sy = (y0 as isize + i as isize - ri).clamp(0, hi) as usize;
                        let srow = &tmp[sy * stride + j0..sy * stride + j0 + len];
                        let (left_slice, right_slice) = hb.split_at_mut((i + 1) * TILE);
                        let next = &right_slice[..len];
                        let cur = &mut left_slice[i * TILE..i * TILE + len];
                        cur.copy_from_slice(next);
                        combine_minmax::<MIN>(cur, srow);
                    }
                }
                for dy in 0..rows {
                    let dslice = &mut band[dy * stride + j0..dy * stride + j0 + len];
                    dslice.copy_from_slice(&hb[dy * TILE..dy * TILE + len]);
                    combine_minmax::<MIN>(dslice, &g[(dy + k - 1) * TILE..(dy + k - 1) * TILE + len]);
                }
            }
        });
    }
    out
}

/// Grayscale dilation (`MIN == false`) or erosion (`MIN == true`) over a structuring
/// element of radius `r`. Uses separable passes for squares (and `r == 1`), and groups
/// rows by unique half-width inside L1-resident row bands for discs.
fn morph_buf<const C: usize, const MIN: bool>(src: &[f32], w: usize, h: usize, r: usize, shape: &str) -> Vec<f32> {
    if r == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    if shape == "square" || r == 1 {
        return morph_square::<C, MIN>(src, w, h, r);
    }
    let el = element(r, shape);
    // Group row offsets `dy` by unique horizontal half-width `hw`.
    let mut groups: Vec<(usize, Vec<isize>)> = Vec::new();
    for (k, &hw) in el.iter().enumerate() {
        let dy = k as isize - r as isize;
        if let Some((_, dys)) = groups.iter_mut().find(|(h0, _)| *h0 == hw) {
            dys.push(dy);
        } else {
            groups.push((hw, vec![dy]));
        }
    }
    let stride = w * C;
    let init = if MIN { f32::INFINITY } else { f32::NEG_INFINITY };
    let mut out = vec![0.0f32; src.len()];
    let hi = h as isize - 1;
    const BAND: usize = 32;
    par::bands_mut(&mut out, stride, BAND, |y0, band| {
        let rows = band.len() / stride;
        band.fill(init);
        let mut padded = vec![0.0f32; (w + 2 * r) * C];
        let mut line = vec![0.0f32; stride];
        let mut g = Vec::new();
        let mut hb = Vec::new();
        let mut pairs: Vec<(usize, usize)> = Vec::new();
        for (hw, dys) in &groups {
            pairs.clear();
            for dy_out in 0..rows {
                let y = (y0 + dy_out) as isize;
                for &dy in dys {
                    let sy = (y + dy).clamp(0, hi) as usize;
                    pairs.push((sy, dy_out));
                }
            }
            pairs.sort_unstable();
            pairs.dedup();
            let mut idx_p = 0;
            while idx_p < pairs.len() {
                let sy = pairs[idx_p].0;
                let srow = &src[sy * stride..(sy + 1) * stride];
                let hline: &[f32] = if *hw == 0 {
                    srow
                } else {
                    let pr = &mut padded[..(w + 2 * *hw) * C];
                    pad_row_extend::<C>(srow, pr, w, *hw);
                    window_minmax::<C, MIN>(pr, *hw, &mut line, &mut g, &mut hb);
                    &line
                };
                while idx_p < pairs.len() && pairs[idx_p].0 == sy {
                    let dy_out = pairs[idx_p].1;
                    combine_minmax::<MIN>(&mut band[dy_out * stride..(dy_out + 1) * stride], hline);
                    idx_p += 1;
                }
            }
        }
    });
    out
}

/// Disc maximum of a single-channel buffer (used to grow masks).
pub(crate) fn max_filter1(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    morph_buf::<1, false>(src, w, h, r, "disc")
}

/// Runs a chain of dilations (`true`) and erosions (`false`) at a whole radius.
fn morph_chain(src: &[f32], w: usize, h: usize, r: usize, shape: &str, steps: &[bool]) -> Vec<f32> {
    let mut d: Option<Vec<f32>> = None;
    for &dil in steps {
        let s = d.as_deref().unwrap_or(src);
        d = Some(if dil { morph_buf::<4, false>(s, w, h, r, shape) } else { morph_buf::<4, true>(s, w, h, r, shape) });
    }
    d.unwrap_or_else(|| src.to_vec())
}

/// A chain of dilations and erosions with a fractional radius: the whole chain at the
/// two whole radii around it, blended, so results change smoothly with the radius and
/// an opening never brightens (nor a closing darkens) any pixel.
fn morph_frac(src: &[f32], w: usize, h: usize, r: f32, shape: &str, steps: &[bool]) -> Vec<f32> {
    // Within a tenth of a pixel of a whole radius the blend is invisible; skip it.
    let rr = if (r - r.round()).abs() < 0.1 { r.round() } else { r };
    let r0 = rr.floor().max(0.0) as usize;
    let t = rr - r0 as f32;
    let mut a = morph_chain(src, w, h, r0, shape, steps);
    if t < 1e-3 {
        return a;
    }
    let b = morph_chain(src, w, h, r0 + 1, shape, steps);
    par::chunks_mut(&mut a, 4 * 4096, |ci, ch| {
        let base = ci * 4 * 4096;
        for (i, x) in ch.iter_mut().enumerate() {
            *x += (b[base + i] - *x) * t;
        }
    });
    a
}

#[cfg(target_arch = "x86_64")]
mod avx2_morph {
    use std::arch::x86_64::*;

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn convolve_interior(
        src: &[f32],
        row_taps: &[(usize, isize, f32)],
        row_off: usize,
        x0: usize,
        x1: usize,
        bias: f32,
        with_alpha: bool,
        row: &mut [f32],
    ) {
        unsafe {
            let sptr = src.as_ptr();
            let dptr = row.as_mut_ptr();
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let vbias = _mm256_set1_ps(bias);
            let mut x = x0;
            while x + 2 <= x1 {
                let mut acc = zero;
                for &(sy_off, dx, wgt) in row_taps {
                    let vw = _mm256_set1_ps(wgt);
                    let idx = sy_off + (x as isize + dx) as usize * 4;
                    acc = _mm256_fmadd_ps(vw, _mm256_loadu_ps(sptr.add(idx)), acc);
                }
                if with_alpha {
                    // Broadcast each pixel's alpha across its 4 lanes, clamp to [0, 1],
                    // add bias * a to rgb, keep a in lane 3/7.
                    let a = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_shuffle_ps(acc, acc, 0xff)));
                    let rgb = _mm256_fmadd_ps(vbias, a, acc);
                    let covered = _mm256_cmp_ps::<_CMP_GT_OQ>(a, zero);
                    let res = _mm256_and_ps(_mm256_blend_ps(rgb, a, 0x88), covered);
                    _mm256_storeu_ps(dptr.add(x * 4), res);
                } else {
                    let orig = _mm256_loadu_ps(sptr.add(row_off + x * 4));
                    let a = _mm256_shuffle_ps(orig, orig, 0xff);
                    let rgb = _mm256_mul_ps(_mm256_add_ps(acc, vbias), a);
                    let res = _mm256_blend_ps(rgb, a, 0x88);
                    _mm256_storeu_ps(dptr.add(x * 4), res);
                }
                x += 2;
            }
            if x < x1 {
                super::convolve_interior_scalar(src, row_taps, row_off, x, x1, bias, with_alpha, row);
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn window_minmax_small<const C: usize, const MIN: bool>(padded: &[f32], half: usize, out: &mut [f32]) {
        unsafe {
            let n = out.len();
            let p = padded.as_ptr();
            let dp = out.as_mut_ptr();
            let k = 2 * half + 1;
            let mut j = 0usize;
            while j + 16 <= n {
                let mut a0 = _mm256_loadu_ps(p.add(j));
                let mut a1 = _mm256_loadu_ps(p.add(j + 8));
                for d in 1..k {
                    let off = d * C;
                    let b0 = _mm256_loadu_ps(p.add(j + off));
                    let b1 = _mm256_loadu_ps(p.add(j + 8 + off));
                    if MIN {
                        a0 = _mm256_min_ps(a0, b0);
                        a1 = _mm256_min_ps(a1, b1);
                    } else {
                        a0 = _mm256_max_ps(a0, b0);
                        a1 = _mm256_max_ps(a1, b1);
                    }
                }
                _mm256_storeu_ps(dp.add(j), a0);
                _mm256_storeu_ps(dp.add(j + 8), a1);
                j += 16;
            }
            while j + 8 <= n {
                let mut a0 = _mm256_loadu_ps(p.add(j));
                for d in 1..k {
                    let b0 = _mm256_loadu_ps(p.add(j + d * C));
                    a0 = if MIN { _mm256_min_ps(a0, b0) } else { _mm256_max_ps(a0, b0) };
                }
                _mm256_storeu_ps(dp.add(j), a0);
                j += 8;
            }
            while j < n {
                let mut a = *p.add(j);
                for d in 1..k {
                    let b = *p.add(j + d * C);
                    a = if MIN { a.min(b) } else { a.max(b) };
                }
                *dp.add(j) = a;
                j += 1;
            }
        }
    }

    #[target_feature(enable = "avx2")]
    pub unsafe fn combine_minmax<const MIN: bool>(dst: &mut [f32], src: &[f32]) {
        unsafe {
            let n = dst.len();
            let dp = dst.as_mut_ptr();
            let sp = src.as_ptr();
            let mut j = 0usize;
            while j + 16 <= n {
                let a0 = _mm256_loadu_ps(dp.add(j));
                let a1 = _mm256_loadu_ps(dp.add(j + 8));
                let b0 = _mm256_loadu_ps(sp.add(j));
                let b1 = _mm256_loadu_ps(sp.add(j + 8));
                if MIN {
                    _mm256_storeu_ps(dp.add(j), _mm256_min_ps(a0, b0));
                    _mm256_storeu_ps(dp.add(j + 8), _mm256_min_ps(a1, b1));
                } else {
                    _mm256_storeu_ps(dp.add(j), _mm256_max_ps(a0, b0));
                    _mm256_storeu_ps(dp.add(j + 8), _mm256_max_ps(a1, b1));
                }
                j += 16;
            }
            while j + 8 <= n {
                let a0 = _mm256_loadu_ps(dp.add(j));
                let b0 = _mm256_loadu_ps(sp.add(j));
                _mm256_storeu_ps(dp.add(j), if MIN { _mm256_min_ps(a0, b0) } else { _mm256_max_ps(a0, b0) });
                j += 8;
            }
            while j < n {
                let a = *dp.add(j);
                let b = *sp.add(j);
                *dp.add(j) = if MIN { a.min(b) } else { a.max(b) };
                j += 1;
            }
        }
    }
}

#[cfg(target_arch = "aarch64")]
mod neon_morph {
    use std::arch::aarch64::*;

    #[allow(clippy::too_many_arguments)]
    #[target_feature(enable = "neon")]
    pub unsafe fn convolve_interior(
        src: &[f32],
        row_taps: &[(usize, isize, f32)],
        row_off: usize,
        x0: usize,
        x1: usize,
        bias: f32,
        with_alpha: bool,
        row: &mut [f32],
    ) {
        let sptr = src.as_ptr();
        let dptr = row.as_mut_ptr();
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let vbias = vdupq_n_f32(bias);
        let alpha_mask_arr = [0u32, 0, 0, u32::MAX];
        let alpha_mask = unsafe { vld1q_u32(alpha_mask_arr.as_ptr()) };
        let mut x = x0;
        while x + 2 <= x1 {
            let mut acc0 = zero;
            let mut acc1 = zero;
            for &(sy_off, dx, wgt) in row_taps {
                let vw = vdupq_n_f32(wgt);
                let idx = sy_off + (x as isize + dx) as usize * 4;
                let (s0, s1) = unsafe { (vld1q_f32(sptr.add(idx)), vld1q_f32(sptr.add(idx + 4))) };
                acc0 = vfmaq_f32(acc0, vw, s0);
                acc1 = vfmaq_f32(acc1, vw, s1);
            }
            if with_alpha {
                let a0 = vminnmq_f32(one, vmaxnmq_f32(zero, vdupq_laneq_f32::<3>(acc0)));
                let a1 = vminnmq_f32(one, vmaxnmq_f32(zero, vdupq_laneq_f32::<3>(acc1)));
                let rgb0 = vfmaq_f32(acc0, vbias, a0);
                let rgb1 = vfmaq_f32(acc1, vbias, a1);
                let res0 = vbslq_f32(vcgtq_f32(a0, zero), vbslq_f32(alpha_mask, a0, rgb0), zero);
                let res1 = vbslq_f32(vcgtq_f32(a1, zero), vbslq_f32(alpha_mask, a1, rgb1), zero);
                unsafe {
                    vst1q_f32(dptr.add(x * 4), res0);
                    vst1q_f32(dptr.add(x * 4 + 4), res1);
                }
            } else {
                let (orig0, orig1) =
                    unsafe { (vld1q_f32(sptr.add(row_off + x * 4)), vld1q_f32(sptr.add(row_off + x * 4 + 4))) };
                let a0 = vdupq_laneq_f32::<3>(orig0);
                let a1 = vdupq_laneq_f32::<3>(orig1);
                let rgb0 = vmulq_f32(vaddq_f32(acc0, vbias), a0);
                let rgb1 = vmulq_f32(vaddq_f32(acc1, vbias), a1);
                let res0 = vbslq_f32(alpha_mask, a0, rgb0);
                let res1 = vbslq_f32(alpha_mask, a1, rgb1);
                unsafe {
                    vst1q_f32(dptr.add(x * 4), res0);
                    vst1q_f32(dptr.add(x * 4 + 4), res1);
                }
            }
            x += 2;
        }
        if x < x1 {
            super::convolve_interior_scalar(src, row_taps, row_off, x, x1, bias, with_alpha, row);
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn window_minmax_small<const C: usize, const MIN: bool>(padded: &[f32], half: usize, out: &mut [f32]) {
        let n = out.len();
        let p = padded.as_ptr();
        let dp = out.as_mut_ptr();
        let k = 2 * half + 1;
        let mut j = 0usize;
        while j + 8 <= n {
            let (mut a0, mut a1) = unsafe { (vld1q_f32(p.add(j)), vld1q_f32(p.add(j + 4))) };
            for d in 1..k {
                let off = d * C;
                let (b0, b1) = unsafe { (vld1q_f32(p.add(j + off)), vld1q_f32(p.add(j + 4 + off))) };
                if MIN {
                    a0 = vminnmq_f32(a0, b0);
                    a1 = vminnmq_f32(a1, b1);
                } else {
                    a0 = vmaxnmq_f32(a0, b0);
                    a1 = vmaxnmq_f32(a1, b1);
                }
            }
            unsafe {
                vst1q_f32(dp.add(j), a0);
                vst1q_f32(dp.add(j + 4), a1);
            }
            j += 8;
        }
        while j + 4 <= n {
            let mut a0 = unsafe { vld1q_f32(p.add(j)) };
            for d in 1..k {
                let b0 = unsafe { vld1q_f32(p.add(j + d * C)) };
                a0 = if MIN { vminnmq_f32(a0, b0) } else { vmaxnmq_f32(a0, b0) };
            }
            unsafe { vst1q_f32(dp.add(j), a0) };
            j += 4;
        }
        while j < n {
            unsafe {
                let mut a = *p.add(j);
                for d in 1..k {
                    let b = *p.add(j + d * C);
                    a = if MIN { a.min(b) } else { a.max(b) };
                }
                *dp.add(j) = a;
            }
            j += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn combine_minmax<const MIN: bool>(dst: &mut [f32], src: &[f32]) {
        let n = dst.len();
        let dp = dst.as_mut_ptr();
        let sp = src.as_ptr();
        let mut j = 0usize;
        while j + 16 <= n {
            let (a0, a1, a2, a3, b0, b1, b2, b3) = unsafe {
                (
                    vld1q_f32(dp.add(j)),
                    vld1q_f32(dp.add(j + 4)),
                    vld1q_f32(dp.add(j + 8)),
                    vld1q_f32(dp.add(j + 12)),
                    vld1q_f32(sp.add(j)),
                    vld1q_f32(sp.add(j + 4)),
                    vld1q_f32(sp.add(j + 8)),
                    vld1q_f32(sp.add(j + 12)),
                )
            };
            let (r0, r1, r2, r3) = if MIN {
                (vminnmq_f32(a0, b0), vminnmq_f32(a1, b1), vminnmq_f32(a2, b2), vminnmq_f32(a3, b3))
            } else {
                (vmaxnmq_f32(a0, b0), vmaxnmq_f32(a1, b1), vmaxnmq_f32(a2, b2), vmaxnmq_f32(a3, b3))
            };
            unsafe {
                vst1q_f32(dp.add(j), r0);
                vst1q_f32(dp.add(j + 4), r1);
                vst1q_f32(dp.add(j + 8), r2);
                vst1q_f32(dp.add(j + 12), r3);
            }
            j += 16;
        }
        while j + 4 <= n {
            let (a0, b0) = unsafe { (vld1q_f32(dp.add(j)), vld1q_f32(sp.add(j))) };
            let r0 = if MIN { vminnmq_f32(a0, b0) } else { vmaxnmq_f32(a0, b0) };
            unsafe { vst1q_f32(dp.add(j), r0) };
            j += 4;
        }
        while j < n {
            unsafe {
                let a = *dp.add(j);
                let b = *sp.add(j);
                *dp.add(j) = if MIN { a.min(b) } else { a.max(b) };
            }
            j += 1;
        }
    }
}

const MORPH_PARAMS: [ParamSpec; 2] = [
    ParamSpec::length("radius", 2.0)
        .range(0.0, 500.0)
        .sweep(0.0, 8.0)
        .doc("Radius of the neighborhood in document units."),
    ParamSpec::choice("shape", &SHAPES, "disc").doc("Neighborhood shape: disc (round corners) or square."),
];

/// Dilate.
pub const DILATE: OpSpec = OpSpec {
    name: "dilate",
    family: F,
    kind: OpKind::Filter,
    doc: "Dilation: each pixel takes the brightest value (per channel, alpha included) in its neighborhood, so light areas and shapes on transparency grow.",
    params: &MORPH_PARAMS,
    run: dilate,
};

/// Erode.
pub const ERODE: OpSpec = OpSpec {
    name: "erode",
    family: F,
    kind: OpKind::Filter,
    doc: "Erosion: each pixel takes the darkest value (per channel, alpha included) in its neighborhood, so dark areas grow and shapes on transparency shrink.",
    params: &MORPH_PARAMS,
    run: erode,
};

/// Opening.
pub const OPENING: OpSpec = OpSpec {
    name: "opening",
    family: F,
    kind: OpKind::Filter,
    doc: "Opening (erode, then dilate): removes bright specks and thin bright lines smaller than the radius, keeping larger shapes as they were. A fractional radius blends the openings at the whole radii around it.",
    params: &MORPH_PARAMS,
    run: opening,
};

/// Closing.
pub const CLOSING: OpSpec = OpSpec {
    name: "closing",
    family: F,
    kind: OpKind::Filter,
    doc: "Closing (dilate, then erode): fills dark specks, small holes and thin gaps narrower than the radius, keeping larger shapes as they were. A fractional radius blends the closings at the whole radii around it.",
    params: &MORPH_PARAMS,
    run: closing,
};

fn morph(ctx: &mut OpCtx, p: &Params, steps: &[bool]) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let shape = p.s("shape").to_string();
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    layer.data = morph_frac(&layer.data, w, h, r, &shape, steps);
    Ok(Value::None)
}

fn dilate(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    morph(ctx, p, &[true])
}
fn erode(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    morph(ctx, p, &[false])
}
fn opening(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    morph(ctx, p, &[false, true])
}
fn closing(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    morph(ctx, p, &[true, false])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn window_max_matches_brute_force() {
        let src: Vec<f32> = (0..50).map(|i| ((i * 37) % 23) as f32).collect();
        for half in 0..8 {
            let m = src.len() - 2 * half;
            let mut out = vec![0.0; m];
            window_minmax::<1, false>(&src, half, &mut out, &mut Vec::new(), &mut Vec::new());
            for x in 0..m {
                let want = src[x..x + 2 * half + 1].iter().cloned().fold(f32::MIN, f32::max);
                assert_eq!(out[x], want, "max half {half} x {x}");
            }
            window_minmax::<1, true>(&src, half, &mut out, &mut Vec::new(), &mut Vec::new());
            for x in 0..m {
                let want = src[x..x + 2 * half + 1].iter().cloned().fold(f32::MAX, f32::min);
                assert_eq!(out[x], want, "min half {half} x {x}");
            }
        }
    }

    #[test]
    fn dilate_grows_a_dot_into_a_disc() {
        let (w, h) = (21, 21);
        let mut d = vec![0.0f32; w * h];
        d[10 * w + 10] = 1.0;
        let o = morph_buf::<1, false>(&d, w, h, 3, "disc");
        assert_eq!(o[10 * w + 13], 1.0);
        assert_eq!(o[7 * w + 10], 1.0);
        assert_eq!(o[7 * w + 7], 0.0);
    }

    #[test]
    fn morph_matches_brute_force_disc_and_square() {
        let (w, h) = (45, 37);
        let mut rng = doodla_core::rng::rng(67, 0);
        let src: Vec<f32> = (0..w * h * 4).map(|_| rng.f32()).collect();
        for shape in ["disc", "square"] {
            for r in [1usize, 2, 6] {
                let el = element(r, shape);
                let d_got = morph_buf::<4, false>(&src, w, h, r, shape);
                let e_got = morph_buf::<4, true>(&src, w, h, r, shape);
                for y in 0..h {
                    for x in 0..w {
                        let mut mx = [f32::NEG_INFINITY; 4];
                        let mut mn = [f32::INFINITY; 4];
                        for (k, &hw) in el.iter().enumerate() {
                            let yy = (y as isize + k as isize - r as isize).clamp(0, h as isize - 1) as usize;
                            for dx in -(hw as isize)..=(hw as isize) {
                                let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                                let o = (yy * w + xx) * 4;
                                for c in 0..4 {
                                    mx[c] = mx[c].max(src[o + c]);
                                    mn[c] = mn[c].min(src[o + c]);
                                }
                            }
                        }
                        let o = (y * w + x) * 4;
                        for c in 0..4 {
                            assert_eq!(d_got[o + c], mx[c], "dilate {shape} r={r} ({x},{y}) c={c}");
                            assert_eq!(e_got[o + c], mn[c], "erode {shape} r={r} ({x},{y}) c={c}");
                        }
                    }
                }
            }
        }
    }
}
