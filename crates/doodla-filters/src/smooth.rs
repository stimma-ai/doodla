//! Edge-preserving smoothing: surface blur, median, denoise and dust removal.
//!
//! These clean or simplify an image rather than model light, so they run on the
//! encoded values, where "a visible step" means the same thing in shadows and
//! highlights.

use crate::util::{luma, smoothstep};
use doodla_core::blur::{self as core_blur, Edge};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::{Field, Layer, Rect, par};

/// Adds the smoothing ops.
pub fn register(reg: &mut Registry) {
    for op in [SURFACE_BLUR, MEDIAN, DENOISE, REMOVE_DUST] {
        reg.add(op);
    }
}

const F: &str = "filters";

/// Box mean of a 4-channel buffer, window `2r + 1`, edges extended.
pub(crate) fn box_mean4(data: Vec<f32>, w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut l = Layer::from_data(w, h, 1.0, data);
    core_blur::box_layer(&mut l, r as f32, r as f32, 1, Edge::Extend, false);
    l.data
}

/// Box mean of a 1-channel buffer, window `2r + 1`, edges extended.
pub(crate) fn box_mean1(data: Vec<f32>, w: usize, h: usize, r: usize) -> Vec<f32> {
    let mut f = Field::from_data(w, h, Rect::new(0.0, 0.0, w as f64, h as f64), data);
    core_blur::box_field(&mut f, r as f32, r as f32, 1, Edge::Extend);
    f.data
}

/// Self-guided filter on every channel of a 4-channel buffer: smooths where the
/// local variance is below `eps` and keeps edges where it is above.
pub(crate) fn guided4(src: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let mean = box_mean4(src.to_vec(), w, h, r);
    let sq: Vec<f32> = src.iter().map(|v| v * v).collect();
    let mean_sq = box_mean4(sq, w, h, r);
    let mut a = vec![0.0f32; src.len()];
    let mut b = vec![0.0f32; src.len()];
    par::chunks_mut(&mut a, 4 * 4096, |ci, chunk| {
        let base = ci * 4 * 4096;
        for (k, v) in chunk.iter_mut().enumerate() {
            let i = base + k;
            let var = (mean_sq[i] - mean[i] * mean[i]).max(0.0);
            *v = var / (var + eps);
        }
    });
    par::chunks_mut(&mut b, 4 * 4096, |ci, chunk| {
        let base = ci * 4 * 4096;
        for (k, v) in chunk.iter_mut().enumerate() {
            let i = base + k;
            *v = mean[i] - a[i] * mean[i];
        }
    });
    let ma = box_mean4(a, w, h, r);
    let mb = box_mean4(b, w, h, r);
    let mut out = vec![0.0f32; src.len()];
    par::chunks_mut(&mut out, 4 * 4096, |ci, chunk| {
        let base = ci * 4 * 4096;
        for (k, v) in chunk.iter_mut().enumerate() {
            let i = base + k;
            *v = ma[i] * src[i] + mb[i];
        }
    });
    out
}

/// Self-guided filter of one channel.
pub(crate) fn guided1(src: &[f32], w: usize, h: usize, r: usize, eps: f32) -> Vec<f32> {
    let mean = box_mean1(src.to_vec(), w, h, r);
    let mean_sq = box_mean1(src.iter().map(|v| v * v).collect(), w, h, r);
    let a: Vec<f32> = mean.iter().zip(&mean_sq).map(|(m, s)| (s - m * m).max(0.0)).map(|v| v / (v + eps)).collect();
    let b: Vec<f32> = mean.iter().zip(&a).map(|(m, a)| m - a * m).collect();
    let ma = box_mean1(a, w, h, r);
    let mb = box_mean1(b, w, h, r);
    src.iter().zip(ma.iter().zip(&mb)).map(|(s, (a, b))| a * s + b).collect()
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
    if r == 0 {
        return Ok(Value::None);
    }
    let (w, h) = (layer.width, layer.height);
    // Two lighter passes leave fewer halos at edges than one strong pass.
    let eps = t * t;
    let once = guided4(&layer.data, w, h, r, eps);
    layer.data = guided4(&once, w, h, (r / 2).max(1), eps * 0.5);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Median

/// Histogram bins per channel. Values between bin edges are interpolated from the
/// position of the middle sample inside its bin, so the output is not quantized.
const NB: usize = 1024;

/// Per-channel median over a disc of radius `r` pixels.
pub(crate) fn median4(src: &[f32], w: usize, h: usize, r: f32) -> Vec<f32> {
    let ri = r.round().max(0.0) as isize;
    if ri == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    // Disc half widths per row offset.
    let rr = (ri as f32 + 0.5).powi(2);
    let half: Vec<isize> = (-ri..=ri).map(|dy| ((rr - (dy * dy) as f32).max(0.0)).sqrt().floor() as isize).collect();
    let count: usize = half.iter().map(|&hw| (2 * hw + 1) as usize).sum();
    // Channel ranges and bin indices.
    let mut lo = [f32::INFINITY; 4];
    let mut hi = [f32::NEG_INFINITY; 4];
    for p in src.chunks_exact(4) {
        for c in 0..4 {
            lo[c] = lo[c].min(p[c]);
            hi[c] = hi[c].max(p[c]);
        }
    }
    let scale: [f32; 4] = std::array::from_fn(|c| if hi[c] > lo[c] { NB as f32 / (hi[c] - lo[c]) } else { 0.0 });
    let mut bins = vec![0u16; src.len()];
    par::chunks_mut(&mut bins, 4 * 4096, |ci, chunk| {
        let base = ci * 4 * 4096;
        for (k, b) in chunk.iter_mut().enumerate() {
            let c = k % 4;
            *b = (((src[base + k] - lo[c]) * scale[c]) as usize).min(NB - 1) as u16;
        }
    });
    let target = count / 2;
    let mut out = vec![0.0f32; src.len()];
    let bins = &bins;
    par::rows_mut_init(
        &mut out,
        w * 4,
        || vec![0u32; NB * 4],
        |hist, y, row| {
            hist.iter_mut().for_each(|v| *v = 0);
            let at = |x: isize, yy: isize| -> usize {
                let x = x.clamp(0, w as isize - 1) as usize;
                let yy = yy.clamp(0, h as isize - 1) as usize;
                (yy * w + x) * 4
            };
            let y = y as isize;
            for (k, &hw) in half.iter().enumerate() {
                let yy = y + k as isize - ri;
                for dx in -hw..=hw {
                    let i = at(dx, yy);
                    for c in 0..4 {
                        hist[c * NB + bins[i + c] as usize] += 1;
                    }
                }
            }
            // Running median pointer per channel: bin m and the count below it.
            let mut m = [0usize; 4];
            let mut below = [0usize; 4];
            for x in 0..w as isize {
                if x > 0 {
                    for (k, &hw) in half.iter().enumerate() {
                        let yy = y + k as isize - ri;
                        let (o, n) = (at(x - 1 - hw, yy), at(x + hw, yy));
                        for c in 0..4 {
                            let (bo, bn) = (bins[o + c] as usize, bins[n + c] as usize);
                            hist[c * NB + bo] -= 1;
                            hist[c * NB + bn] += 1;
                            if bo < m[c] {
                                below[c] -= 1;
                            }
                            if bn < m[c] {
                                below[c] += 1;
                            }
                        }
                    }
                }
                for c in 0..4 {
                    let hc = &hist[c * NB..(c + 1) * NB];
                    while below[c] > target {
                        m[c] -= 1;
                        below[c] -= hc[m[c]] as usize;
                    }
                    while below[c] + hc[m[c]] as usize <= target {
                        below[c] += hc[m[c]] as usize;
                        m[c] += 1;
                    }
                    let inside = (target - below[c]) as f32 + 0.5;
                    let frac = inside / hc[m[c]].max(1) as f32;
                    row[x as usize * 4 + c] =
                        if scale[c] > 0.0 { lo[c] + (m[c] as f32 + frac) / scale[c] } else { lo[c] };
                }
            }
        },
    );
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
    let l = |x: usize, y: usize| {
        let i = (y * w + x) * 4;
        luma([src[i], src[i + 1], src[i + 2]])
    };
    let rows = par::map(h - 2, |j| {
        let y = j + 1;
        let mut s = 0.0f64;
        for x in 1..w - 1 {
            let v = l(x - 1, y - 1) - 2.0 * l(x, y - 1) + l(x + 1, y - 1) - 2.0 * l(x - 1, y) + 4.0 * l(x, y)
                - 2.0 * l(x + 1, y)
                + l(x - 1, y + 1)
                - 2.0 * l(x, y + 1)
                + l(x + 1, y + 1);
            s += v.abs() as f64;
        }
        s
    });
    let total: f64 = rows.iter().sum();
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

/// One row of the accumulators: weighted color sums, weight sums, largest weight.
type RowRefs<'a> = (&'a mut [f32], (&'a mut [f32], &'a mut [f32]));

/// Non-local means over a 9 x 9 search window with 5 x 5 patches. Patches whose mean
/// squared difference per channel is within `expect` (what noise alone gives) count
/// fully; beyond it weights fall off with scale `h2`.
pub(crate) fn nl_means(src: &[f32], w: usize, h: usize, h2: f32, expect: f32) -> Vec<f32> {
    const S: isize = 4;
    const P: usize = 2;
    let n = w * h;
    let mut acc = vec![0.0f32; n * 4];
    let mut wsum = vec![0.0f32; n];
    let mut wmax = vec![0.0f32; n];
    let inv_h2 = 1.0 / h2.max(1e-12);
    let idx = |x: isize, y: isize| -> usize {
        (y.clamp(0, h as isize - 1) as usize) * w + x.clamp(0, w as isize - 1) as usize
    };
    for dy in 0..=S {
        for dx in -S..=S {
            if dy == 0 && dx <= 0 {
                continue;
            }
            // Squared difference between each pixel and its neighbor at (dx, dy).
            let mut d = vec![0.0f32; n];
            par::rows_mut(&mut d, w, |y, row| {
                for x in 0..w {
                    let a = (y * w + x) * 4;
                    let b = idx(x as isize + dx, y as isize + dy) * 4;
                    let mut s = 0.0;
                    for c in 0..4 {
                        let e = src[a + c] - src[b + c];
                        s += e * e;
                    }
                    row[x] = s;
                }
            });
            let dist = box_mean1(d, w, h, P);
            // Patch distance -> weight, used for p (neighbor p + o) and for p + o
            // (neighbor p), which see the same patch pair.
            let wt = |v: f32| (-((v * 0.25 - expect).max(0.0)) * inv_h2).exp();
            let (dist, accp, ws, wm) = (&dist, &mut acc, &mut wsum, &mut wmax);
            // Rows are written in parallel with their own weight sums.
            let mut packed: Vec<RowRefs> = accp.chunks_mut(w * 4).zip(ws.chunks_mut(w).zip(wm.chunks_mut(w))).collect();
            par::chunks_mut(&mut packed, 1, |y, item| {
                let (arow, (wrow, mrow)) = &mut item[0];
                let y = y as isize;
                for x in 0..w as isize {
                    let xi = x as usize;
                    // Forward: this pixel's patch against (x + dx, y + dy).
                    let wf = wt(dist[y as usize * w + xi]);
                    let q = idx(x + dx, y + dy) * 4;
                    // Backward: the pixel at (x - dx, y - dy) compared with this one.
                    let (bx, by) = (x - dx, y - dy);
                    let wb = if bx >= 0 && by >= 0 && (bx as usize) < w {
                        wt(dist[by as usize * w + bx as usize])
                    } else {
                        0.0
                    };
                    let qb = idx(bx, by) * 4;
                    for c in 0..4 {
                        arow[xi * 4 + c] += wf * src[q + c] + wb * src[qb + c];
                    }
                    wrow[xi] += wf + wb;
                    mrow[xi] = mrow[xi].max(wf).max(wb);
                }
            });
        }
    }
    let mut out = vec![0.0f32; n * 4];
    par::rows_mut(&mut out, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let wc = wmax[i].max(1e-3);
            let t = wsum[i] + wc;
            for c in 0..4 {
                row[x * 4 + c] = (acc[i * 4 + c] + wc * src[i * 4 + c]) / t;
            }
        }
    });
    out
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
        let n = w * h;
        let mut chroma = vec![0.0f32; n * 4];
        for i in 0..n {
            let px = &out[i * 4..i * 4 + 4];
            let l = luma([px[0], px[1], px[2]]);
            chroma[i * 4] = px[0] - l;
            chroma[i * 4 + 1] = px[1] - l;
            chroma[i * 4 + 2] = px[2] - l;
            chroma[i * 4 + 3] = l;
        }
        let eps = (sigma * (2.0 + 6.0 * color)).powi(2);
        let sm = guided4(&chroma, w, h, r, eps);
        for i in 0..n {
            let l = chroma[i * 4 + 3];
            for c in 0..3 {
                out[i * 4 + c] = sm[i * 4 + c] + l;
            }
        }
    }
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
}
