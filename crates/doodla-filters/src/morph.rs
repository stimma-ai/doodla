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
    doc: "Convolves with a custom kernel, a 2D list of weights such as [[0, -1, 0], [-1, 5, -1], [0, -1, 0]] (sharpen) or [[-1, -1, 0], [-1, 0, 1], [0, 1, 1]] (emboss, with bias=0.5). The sum is divided by divisor and bias is added.",
    params: &[
        ParamSpec::new("kernel", ParamKind::Any, DefaultValue::Required)
            .doc("Odd-sized 2D list or array of weights, rows top to bottom (up to 63 x 63)."),
        ParamSpec::float("divisor", 0.0)
            .range(-1.0e6, 1.0e6)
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
    // Work on straight color unless alpha is convolved too.
    let src: Vec<f32> = if with_alpha {
        layer.data.clone()
    } else {
        layer
            .data
            .chunks_exact(4)
            .flat_map(|px| {
                let (c, a) = unpremul(px);
                [c[0], c[1], c[2], a]
            })
            .collect()
    };
    let taps: Vec<(isize, isize, f32)> = (0..kh)
        .flat_map(|j| (0..kw).map(move |i| (i, j)))
        .filter_map(|(i, j)| {
            let wgt = k[j * kw + i] / div;
            (wgt != 0.0).then_some((i as isize - (kw / 2) as isize, j as isize - (kh / 2) as isize, wgt))
        })
        .collect();
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let mut acc = [0.0f32; 4];
            for &(dx, dy, wgt) in &taps {
                if let (Some(sx), Some(sy)) = (idx(x as isize + dx, w, edge), idx(y as isize + dy, h, edge)) {
                    let i = (sy * w + sx) * 4;
                    for c in 0..4 {
                        acc[c] += wgt * src[i + c];
                    }
                }
            }
            let px = &mut row[x * 4..x * 4 + 4];
            if with_alpha {
                for c in 0..3 {
                    px[c] = acc[c] + bias * acc[3].clamp(0.0, 1.0);
                }
                px[3] = acc[3].clamp(0.0, 1.0);
            } else {
                let a = src[(y * w + x) * 4 + 3];
                for c in 0..3 {
                    px[c] = (acc[c] + bias) * a;
                }
            }
        }
    });
    Ok(Value::None)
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

/// Running maximum over windows `2 * half + 1` wide of a padded row of `C`-value
/// pixels (van Herk / Gil-Werman: three comparisons per value whatever the width).
fn window_max<const C: usize>(src: &[f32], half: usize, out: &mut [f32], g: &mut Vec<f32>, hbuf: &mut Vec<f32>) {
    let n = src.len() / C;
    let k = 2 * half + 1;
    let m = out.len() / C;
    if half == 0 {
        out.copy_from_slice(&src[..m * C]);
        return;
    }
    g.resize(n * C, 0.0);
    hbuf.resize(n * C, 0.0);
    for b in (0..n).step_by(k) {
        let e = (b + k).min(n);
        g[b * C..b * C + C].copy_from_slice(&src[b * C..b * C + C]);
        for i in b + 1..e {
            for c in 0..C {
                g[i * C + c] = g[(i - 1) * C + c].max(src[i * C + c]);
            }
        }
        hbuf[(e - 1) * C..e * C].copy_from_slice(&src[(e - 1) * C..e * C]);
        for i in (b..e - 1).rev() {
            for c in 0..C {
                hbuf[i * C + c] = hbuf[(i + 1) * C + c].max(src[i * C + c]);
            }
        }
    }
    // Output pixel x covers padded samples x .. x + k - 1.
    for x in 0..m {
        for c in 0..C {
            out[x * C + c] = hbuf[x * C + c].max(g[(x + k - 1) * C + c]);
        }
    }
}

/// Grayscale dilation (per-channel max) over a structuring element of radius `r`.
fn dilate_buf<const C: usize>(src: &[f32], w: usize, h: usize, r: usize, shape: &str) -> Vec<f32> {
    if r == 0 {
        return src.to_vec();
    }
    let el = element(r, shape);
    let mut out = vec![0.0f32; src.len()];
    let pad = r;
    par::rows_mut_init(
        &mut out,
        w * C,
        || (vec![0.0f32; (w + 2 * pad) * C], vec![0.0f32; w * C], Vec::new(), Vec::new()),
        |(padded, line, g, hb), y, row| {
            row.fill(f32::NEG_INFINITY);
            for (k, &half) in el.iter().enumerate() {
                let yy = (y as isize + k as isize - r as isize).clamp(0, h as isize - 1) as usize;
                let srow = &src[yy * w * C..(yy + 1) * w * C];
                // Pad by the element's own half width, edges extended.
                let n = w + 2 * half;
                let pr = &mut padded[..n * C];
                for i in 0..n {
                    let sx = (i as isize - half as isize).clamp(0, w as isize - 1) as usize;
                    pr[i * C..i * C + C].copy_from_slice(&srow[sx * C..sx * C + C]);
                }
                window_max::<C>(pr, half, line, g, hb);
                for (o, v) in row.iter_mut().zip(line.iter()) {
                    *o = o.max(*v);
                }
            }
        },
    );
    out
}

/// Disc maximum of a single-channel buffer (used to grow masks).
pub(crate) fn max_filter1(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    dilate_buf::<1>(src, w, h, r, "disc")
}

/// Dilation with a fractional radius: a blend of the two whole radii around it, so
/// results change smoothly with the radius.
fn dilate_frac(src: &[f32], w: usize, h: usize, r: f32, shape: &str) -> Vec<f32> {
    // Within a tenth of a pixel of a whole radius the blend is invisible; skip it.
    let rr = if (r - r.round()).abs() < 0.1 { r.round() } else { r };
    let r0 = rr.floor().max(0.0) as usize;
    let t = rr - r0 as f32;
    let a = dilate_buf::<4>(src, w, h, r0, shape);
    if t < 1e-3 {
        return a;
    }
    let b = dilate_buf::<4>(src, w, h, r0 + 1, shape);
    a.iter().zip(&b).map(|(x, y)| x + (y - x) * t).collect()
}

fn erode_frac(src: &[f32], w: usize, h: usize, r: f32, shape: &str) -> Vec<f32> {
    let neg: Vec<f32> = src.iter().map(|v| -v).collect();
    dilate_frac(&neg, w, h, r, shape).into_iter().map(|v| -v).collect()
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
    doc: "Opening (erode, then dilate): removes bright specks and thin bright lines smaller than the radius, keeping larger shapes as they were.",
    params: &MORPH_PARAMS,
    run: opening,
};

/// Closing.
pub const CLOSING: OpSpec = OpSpec {
    name: "closing",
    family: F,
    kind: OpKind::Filter,
    doc: "Closing (dilate, then erode): fills dark specks, small holes and thin gaps narrower than the radius, keeping larger shapes as they were.",
    params: &MORPH_PARAMS,
    run: closing,
};

fn morph(ctx: &mut OpCtx, p: &Params, steps: &[bool]) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let shape = p.s("shape").to_string();
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let mut d = std::mem::take(&mut layer.data);
    for &dil in steps {
        d = if dil { dilate_frac(&d, w, h, r, &shape) } else { erode_frac(&d, w, h, r, &shape) };
    }
    layer.data = d;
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
        for half in 0..6 {
            let m = src.len() - 2 * half;
            let mut out = vec![0.0; m];
            window_max::<1>(&src, half, &mut out, &mut Vec::new(), &mut Vec::new());
            for x in 0..m {
                let want = src[x..x + 2 * half + 1].iter().cloned().fold(f32::MIN, f32::max);
                assert_eq!(out[x], want, "half {half} x {x}");
            }
        }
    }

    #[test]
    fn dilate_grows_a_dot_into_a_disc() {
        let (w, h) = (21, 21);
        let mut d = vec![0.0f32; w * h];
        d[10 * w + 10] = 1.0;
        let o = dilate_buf::<1>(&d, w, h, 3, "disc");
        assert_eq!(o[10 * w + 13], 1.0);
        assert_eq!(o[7 * w + 10], 1.0);
        assert_eq!(o[7 * w + 7], 0.0);
    }
}
