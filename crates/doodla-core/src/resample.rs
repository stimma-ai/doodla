//! High-quality resampling (Lanczos-3), premultiplied-correct.
//!
//! Layers are premultiplied, so filtering them directly is correct for alpha. When
//! shrinking, the kernel widens with the scale so detail is band-limited, not aliased.

use crate::field::Field;
use crate::layer::Layer;

/// One output sample's taps: first source index and weights.
struct Taps {
    start: Vec<usize>,
    count: usize,
    weights: Vec<f32>,
}

fn lanczos3(x: f64) -> f64 {
    let x = x.abs();
    if x < 1e-9 {
        1.0
    } else if x >= 3.0 {
        0.0
    } else {
        let px = std::f64::consts::PI * x;
        3.0 * px.sin() * (px / 3.0).sin() / (px * px)
    }
}

fn taps(src: usize, dst: usize) -> Taps {
    let ratio = src as f64 / dst as f64;
    let scale = ratio.max(1.0);
    let support = 3.0 * scale;
    let stride = ((2.0 * support).ceil() as usize + 1).min(src);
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
            let wgt = lanczos3((i as f64 - center) / scale);
            let ci = i.clamp(0, src as isize - 1) as usize;
            ws[(ci - s0).min(stride - 1)] += wgt;
            sum += wgt;
        }
        for k in 0..stride {
            weights[o * stride + k] = (ws[k] / sum) as f32;
        }
        start.push(s0);
    }
    Taps { start, count: stride, weights }
}

fn resample_rows<const C: usize>(src: &[f32], w: usize, h: usize, nw: usize) -> Vec<f32> {
    let t = taps(w, nw);
    let mut out = vec![0.0f32; nw * h * C];
    crate::par::rows_mut(&mut out, nw * C, |y, row| {
        let srow = &src[y * w * C..(y + 1) * w * C];
        for o in 0..nw {
            let s = t.start[o];
            let mut acc = [0.0f32; C];
            for k in 0..t.count {
                let wgt = t.weights[o * t.count + k];
                for c in 0..C {
                    acc[c] += wgt * srow[(s + k) * C + c];
                }
            }
            row[o * C..o * C + C].copy_from_slice(&acc);
        }
    });
    out
}

fn resample_planes<const C: usize>(src: &[f32], w: usize, h: usize, nw: usize, nh: usize) -> Vec<f32> {
    let a = if nw == w { src.to_vec() } else { resample_rows::<C>(src, w, h, nw) };
    if nh == h {
        return a;
    }
    let mut t = vec![0.0; a.len()];
    crate::blur::transpose::<C>(&a, nw, h, &mut t);
    let b = resample_rows::<C>(&t, h, nw, nh);
    let mut out = vec![0.0; b.len()];
    crate::blur::transpose::<C>(&b, nh, nw, &mut out);
    out
}

/// Resamples a layer to `nw x nh` pixels covering the same document extent (density
/// scales with the width). With `linear`, filtering runs in linear light.
pub fn resample_layer(src: &Layer, nw: usize, nh: usize, linear: bool) -> Layer {
    let mut data = src.data.clone();
    if linear {
        crate::color::to_linear_premul(&mut data);
    }
    let mut out = resample_planes::<4>(&data, src.width, src.height, nw.max(1), nh.max(1));
    if linear {
        crate::color::to_srgb_premul(&mut out);
    }
    let mut l = Layer::from_data(nw.max(1), nh.max(1), src.density * nw as f64 / src.width as f64, out);
    l.origin = src.origin;
    l
}

/// Resamples a field to `nw x nh` samples over the same extent.
pub fn resample_field(src: &Field, nw: usize, nh: usize) -> Field {
    let data = resample_planes::<1>(&src.data, src.width, src.height, nw.max(1), nh.max(1));
    Field::from_data(nw.max(1), nh.max(1), src.extent, data)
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
}
