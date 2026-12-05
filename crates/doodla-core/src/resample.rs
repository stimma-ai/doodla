//! High-quality resampling (Mitchell-Netravali cubic, B=1/3, C=1/3), premultiplied-correct.
//!
//! Layers are premultiplied, so filtering them directly is correct for alpha. Using
//! Mitchell-Netravali avoids Lanczos-3's secondary ghost lobes and ringing halos on
//! sharp alpha edges, and alpha is sanitized after filtering so negative or >1 alpha
//! ringing never leaks into compositing. When shrinking, the kernel widens with the
//! scale so detail is band-limited, not aliased.

use crate::field::Field;
use crate::layer::Layer;
use crate::simd;
use crate::simd::MulAdd;

/// One output sample's taps: first source index and weights.
struct Taps {
    start: Vec<usize>,
    count: usize,
    weights: Vec<f32>,
}

/// Mitchell-Netravali cubic kernel (`B = 1/3`, `C = 1/3`), support `[-2, 2]`.
#[inline]
fn mitchell(x: f64) -> f64 {
    let x = x.abs();
    if x < 1.0 {
        ((7.0 * x - 12.0) * x * x + (16.0 / 3.0)) / 6.0
    } else if x < 2.0 {
        ((((-7.0 / 3.0) * x + 12.0) * x - 20.0) * x + (32.0 / 3.0)) / 6.0
    } else {
        0.0
    }
}

fn taps(src: usize, dst: usize) -> Taps {
    let ratio = src as f64 / dst as f64;
    let scale = ratio.max(1.0);
    let support = 2.0 * scale;
    let stride = ((2.0 * support).ceil() as usize + 1).min(src).max(1);
    let mut start = Vec::with_capacity(dst);
    let mut weights = vec![0.0f32; dst * stride];
    let mut ws = Vec::new();
    for o in 0..dst {
        let center = (o as f64 + 0.5) * ratio - 0.5;
        let first = (center - support).ceil() as isize;
        let last = (center + support).floor() as isize;
        let lo = first.clamp(0, src as isize - 1) as usize;
        let s0 = lo.min(src - stride);
        ws.clear();
        ws.resize(stride, 0.0f64);
        let mut sum = 0.0;
        // Taps outside the source fold onto the edge samples.
        for i in first..=last {
            let wgt = mitchell((i as f64 - center) / scale);
            let ci = i.clamp(0, src as isize - 1) as usize;
            ws[(ci - s0).min(stride - 1)] += wgt;
            sum += wgt;
        }
        let inv = if sum != 0.0 { 1.0 / sum } else { 1.0 };
        for k in 0..stride {
            weights[o * stride + k] = (ws[k] * inv) as f32;
        }
        start.push(s0);
    }
    Taps { start, count: stride, weights }
}

/// Removes cubic alpha ringing while keeping premultiplied color ratios exact and
/// preserving legitimate HDR (`rgb > a`) and zero-alpha additive light (`a == 0`).
#[inline]
fn sanitize_premul_alpha(row: &mut [f32]) {
    for px in row.chunks_exact_mut(4) {
        let a = px[3];
        if a < 0.0 {
            px[0] = 0.0;
            px[1] = 0.0;
            px[2] = 0.0;
            px[3] = 0.0;
        } else if a > 1.0 {
            let inv = 1.0 / a;
            px[0] *= inv;
            px[1] *= inv;
            px[2] *= inv;
            px[3] = 1.0;
        }
    }
}

fn resample_h_field(src: &[f32], w: usize, h: usize, nw: usize) -> Vec<f32> {
    let t = taps(w, nw);
    let mut out = vec![0.0f32; nw * h];
    crate::par::rows_mut(&mut out, nw, |y, row| {
        let srow = &src[y * w..(y + 1) * w];
        for o in 0..nw {
            let s = t.start[o];
            let ws = &t.weights[o * t.count..(o + 1) * t.count];
            let mut acc = 0.0f32;
            for (k, &wgt) in ws.iter().enumerate() {
                acc = srow[s + k].madd(wgt, acc);
            }
            row[o] = acc;
        }
    });
    out
}

fn resample_v_generic<const C: usize>(src: &[f32], w: usize, h: usize, nh: usize) -> Vec<f32> {
    let t = taps(h, nh);
    let row_len = w * C;
    let mut out = vec![0.0f32; row_len * nh];
    crate::par::rows_mut(&mut out, row_len, |y, row| {
        let ws = &t.weights[y * t.count..(y + 1) * t.count];
        simd::resample_v_row(src, row_len, t.start[y], ws, row);
    });
    out
}

/// Resamples a layer to `nw x nh` pixels covering the same document extent (density
/// scales with the width). With `linear`, filtering runs in linear light.
pub fn resample_layer(src: &Layer, nw: usize, nh: usize, linear: bool) -> Layer {
    let nw = nw.max(1);
    let nh = nh.max(1);
    let (w, h) = (src.width, src.height);
    if w == 0 || h == 0 {
        let mut l = Layer::new(nw, nh, src.density);
        l.origin = src.origin;
        return l;
    }

    let out = if nw == w && nh == h {
        src.data.clone()
    } else if nw == w {
        // Vertical-only resample.
        let t = taps(h, nh);
        let row_len = w * 4;
        if linear {
            let mut lin = vec![0.0f32; src.data.len()];
            crate::par::rows_zip_mut(&mut lin, row_len, &src.data, row_len, |_, d, s| {
                simd::copy_to_linear_premul_slice(s, d);
            });
            let mut out = vec![0.0f32; row_len * nh];
            crate::par::rows_mut(&mut out, row_len, |y, row| {
                let ws = &t.weights[y * t.count..(y + 1) * t.count];
                simd::resample_v_row(&lin, row_len, t.start[y], ws, row);
                sanitize_premul_alpha(row);
                simd::to_srgb_premul_slice(row);
            });
            out
        } else {
            let mut out = vec![0.0f32; row_len * nh];
            crate::par::rows_mut(&mut out, row_len, |y, row| {
                let ws = &t.weights[y * t.count..(y + 1) * t.count];
                simd::resample_v_row(&src.data, row_len, t.start[y], ws, row);
                sanitize_premul_alpha(row);
            });
            out
        }
    } else if nh == h {
        // Horizontal-only resample: fused linear decode + H resample + sRGB encode per row.
        let t = taps(w, nw);
        let mut out = vec![0.0f32; nw * h * 4];
        if linear {
            crate::par::rows_mut_init(
                &mut out,
                nw * 4,
                || vec![0.0f32; w * 4],
                |lin, y, row| {
                    simd::copy_to_linear_premul_slice(src.row(y), lin);
                    simd::resample_h4_row(lin, row, &t.start, &t.weights, t.count);
                    sanitize_premul_alpha(row);
                    simd::to_srgb_premul_slice(row);
                },
            );
        } else {
            crate::par::rows_mut(&mut out, nw * 4, |y, row| {
                simd::resample_h4_row(src.row(y), row, &t.start, &t.weights, t.count);
                sanitize_premul_alpha(row);
            });
        }
        out
    } else {
        // Two-pass H then V (zero transposes, fused linear decode in H and sRGB encode in V).
        let th = taps(w, nw);
        let tv = taps(h, nh);
        let mut mid = vec![0.0f32; nw * h * 4];
        if linear {
            crate::par::rows_mut_init(
                &mut mid,
                nw * 4,
                || vec![0.0f32; w * 4],
                |lin, y, row| {
                    simd::copy_to_linear_premul_slice(src.row(y), lin);
                    simd::resample_h4_row(lin, row, &th.start, &th.weights, th.count);
                    sanitize_premul_alpha(row);
                },
            );
        } else {
            crate::par::rows_mut(&mut mid, nw * 4, |y, row| {
                simd::resample_h4_row(src.row(y), row, &th.start, &th.weights, th.count);
                sanitize_premul_alpha(row);
            });
        }
        let row_len = nw * 4;
        let mut out = vec![0.0f32; row_len * nh];
        crate::par::rows_mut(&mut out, row_len, |y, row| {
            let ws = &tv.weights[y * tv.count..(y + 1) * tv.count];
            simd::resample_v_row(&mid, row_len, tv.start[y], ws, row);
            sanitize_premul_alpha(row);
            if linear {
                simd::to_srgb_premul_slice(row);
            }
        });
        out
    };

    let mut l = Layer::from_data(nw, nh, src.density * nw as f64 / w as f64, out);
    l.origin = src.origin;
    l
}

/// Resamples a field to `nw x nh` samples over the same extent.
pub fn resample_field(src: &Field, nw: usize, nh: usize) -> Field {
    let nw = nw.max(1);
    let nh = nh.max(1);
    let (w, h) = (src.width, src.height);
    if w == 0 || h == 0 {
        return Field::new(nw, nh, src.extent);
    }
    let data = if nw == w && nh == h {
        src.data.clone()
    } else if nw == w {
        resample_v_generic::<1>(&src.data, w, h, nh)
    } else if nh == h {
        resample_h_field(&src.data, w, h, nw)
    } else {
        let mid = resample_h_field(&src.data, w, h, nw);
        resample_v_generic::<1>(&mid, nw, h, nh)
    };
    Field::from_data(nw, nh, src.extent, data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Color;

    #[test]
    fn flat_stays_flat_and_size_is_right() {
        let l = Layer::filled(37, 23, 1.0, Color::rgba(0.2, 0.4, 0.6, 0.5));
        for (w, h) in [(80, 50), (10, 7), (37, 11)] {
            let r = resample_layer(&l, w, h, true);
            assert_eq!((r.width, r.height), (w, h));
            for p in r.data.chunks_exact(4) {
                assert!((p[3] - 0.5).abs() < 1e-4 && (p[0] - 0.1).abs() < 1e-4, "{p:?}");
            }
        }
    }

    #[test]
    fn alpha_edge_has_no_ringing_or_ghost_halo() {
        let mut l = Layer::new(64, 64, 1.0);
        let red = Color::rgba(0.95, 0.15, 0.1, 1.0).premultiplied();
        for y in 0..64 {
            for x in 0..64 {
                let dx = x as f32 - 32.0;
                let dy = y as f32 - 32.0;
                if dx * dx + dy * dy < 20.0 * 20.0 {
                    l.set_pixel(x, y, red);
                }
            }
        }
        let up = resample_layer(&l, 192, 192, true);
        for px in up.data.chunks_exact(4) {
            assert!(px[3] >= 0.0 && px[3] <= 1.0, "alpha out of bounds: {px:?}");
            if px[3] > 1e-3 {
                // Straight color must stay red everywhere on the edge.
                let r = px[0] / px[3];
                let g = px[1] / px[3];
                let b = px[2] / px[3];
                assert!((r - 0.95).abs() < 2e-2 && (g - 0.15).abs() < 2e-2 && (b - 0.1).abs() < 2e-2, "halo: {px:?}");
            }
        }
        // Outside the 2-pixel transition zone, alpha must be strictly zero (no ghost ring).
        for y in 0..192 {
            for x in 0..192 {
                let dist = ((x as f32 - 96.0).powi(2) + (y as f32 - 96.0).powi(2)).sqrt();
                if dist > 67.0 {
                    assert_eq!(up.pixel(x, y)[3], 0.0, "ghost halo at ({x}, {y}): {:?}", up.pixel(x, y));
                }
            }
        }
    }
}
