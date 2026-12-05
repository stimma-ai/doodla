//! Measurement: what was drawn, where, in which colors, and how readable it is.
//!
//! "Ink" is what a layer adds. On a layer with transparency it is the alpha. On an
//! opaque layer (a whole canvas) it is every pixel that differs from the background,
//! which is the most common color along the canvas border unless given.

use crate::util::{dict, hex, parse_rect, rect_value};
use doodla_core::color::{Oklab, linear_to_oklab, oklab_to_linear, srgb_to_linear};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::{Color, Error, Field, Layer, Rect, Result};
use std::sync::OnceLock;

const SRGB_LUT_N: usize = 1024;

fn srgb_to_linear_lut() -> &'static [f32; SRGB_LUT_N + 2] {
    static LUT: OnceLock<[f32; SRGB_LUT_N + 2]> = OnceLock::new();
    LUT.get_or_init(|| {
        let mut t = [0.0f32; SRGB_LUT_N + 2];
        for (i, slot) in t.iter_mut().enumerate() {
            *slot = srgb_to_linear((i as f32 / SRGB_LUT_N as f32).min(1.0));
        }
        t
    })
}

/// Fast table-driven sRGB decode on `[0, 1]` (max error < 4e-7).
#[inline(always)]
pub(crate) fn srgb_to_linear_unit_fast(v: f32) -> f32 {
    let lut = srgb_to_linear_lut();
    let f = v.clamp(0.0, 1.0) * SRGB_LUT_N as f32;
    let i = f as usize;
    let fr = f - i as f32;
    lut[i] + (lut[i + 1] - lut[i]) * fr
}

/// Facts about a layer.
pub const FACTS: OpSpec = OpSpec {
    name: "facts",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Measures a layer: ink box, coverage, mean and dominant colors, which canvas edges the ink touches, margins, and the largest clear rectangle. Lengths are in document units, colors are hex strings.",
    params: &[
        ParamSpec::layer("layer").doc("The layer to measure (or call it as layer.facts())."),
        ParamSpec::color("background", "transparent").doc(
            "For an opaque layer, the paper color ink is measured against; by default the most common border color.",
        ),
        ParamSpec::float("threshold", 0.04)
            .range(0.0, 1.0)
            .doc("How opaque, or how different from the background, a pixel must be to count as ink."),
        ParamSpec::int("colors", 5).range(1.0, 12.0).doc("Most dominant colors to report."),
        ParamSpec::bool("tile", false).doc("Also report seam_error, for layers meant to repeat."),
    ],
    run: facts_op,
};

/// WCAG contrast.
pub const CONTRAST: OpSpec = OpSpec {
    name: "contrast",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "WCAG contrast ratio (1 to 21; 4.5 is readable body text, 3 large text). Either a layer's ink against the layer behind it, or one region of a layer against another.",
    params: &[
        ParamSpec::layer("layer")
            .doc("The layer whose ink is measured, e.g. a text layer (or the canvas for regions)."),
        ParamSpec::layer("behind").doc("What lies behind the layer, e.g. the canvas without the text."),
        ParamSpec::new("region", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::None)
            .doc("(x, y, w, h): only measure here; with against=, the first region."),
        ParamSpec::new("against", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::None)
            .doc("(x, y, w, h): a second region of the same layer to compare with region."),
    ],
    run: contrast_op,
};

/// Seam error.
pub const SEAM_ERROR: OpSpec = OpSpec {
    name: "seam_error",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "How visible the seams are when a layer or field repeats edge to edge: the jump across the wrap divided by the typical step between neighbors. About 1 is seamless; above 2 is a visible seam.",
    params: &[ParamSpec::new("source", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::None)
        .doc("A Layer or a Field (or call it as layer.seam_error()).")],
    run: seam_error_op,
};

fn layer_arg<'a>(ctx: &'a mut OpCtx, p: &'a Params, name: &str) -> Result<&'a Layer> {
    if let Some(l) = p.layer(name) {
        return Ok(l);
    }
    match ctx.target.as_deref() {
        Some(l) => Ok(l),
        None => Err(Error::type_(format!("pass {name}=<Layer>"))),
    }
}

/// Straight color of a premultiplied pixel.
#[inline]
fn straight(px: &[f32]) -> [f32; 3] {
    let a = px[3];
    if a > 1e-6 { [px[0] / a, px[1] / a, px[2] / a] } else { [0.0; 3] }
}

/// Returns whether every pixel in `layer` is opaque (`alpha >= 0.999`).
fn is_opaque(layer: &Layer) -> bool {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return true;
    }
    // Quick exit for transparent layers (almost always hit in the first few pixels).
    for px in layer.data.chunks_exact(4).take(w.min(64)) {
        if px[3] < 0.999 {
            return false;
        }
    }
    let band_rows = (h / 32).max(16);
    let n_bands = h.div_ceil(band_rows);
    let flags = doodla_core::par::map(n_bands, |b| {
        let y0 = b * band_rows;
        let y1 = (y0 + band_rows).min(h);
        layer.data[y0 * w * 4..y1 * w * 4].chunks_exact(4).all(|px| px[3] >= 0.999)
    });
    flags.into_iter().all(|v| v)
}

/// The most common color along the border, by 5-bit bins.
fn border_color(layer: &Layer) -> Color {
    let (w, h) = (layer.width, layer.height);
    let mut bins = std::collections::HashMap::<u32, (u32, [f64; 3])>::new();
    let mut add = |x: usize, y: usize| {
        let p = layer.pixel(x, y);
        let s = straight(&p);
        let q = |v: f32| ((v.clamp(0.0, 1.0) * 31.0).round() as u32) & 31;
        let e = bins.entry(q(s[0]) << 10 | q(s[1]) << 5 | q(s[2])).or_insert((0, [0.0; 3]));
        e.0 += 1;
        for c in 0..3 {
            e.1[c] += s[c] as f64;
        }
    };
    for x in 0..w {
        add(x, 0);
        add(x, h - 1);
    }
    for y in 0..h {
        add(0, y);
        add(w - 1, y);
    }
    let (_, (n, sum)) = bins.into_iter().max_by_key(|(k, (n, _))| (*n, *k)).unwrap_or((0, (1, [1.0; 3])));
    let n = n.max(1) as f64;
    Color::rgb((sum[0] / n) as f32, (sum[1] / n) as f32, (sum[2] / n) as f32)
}

/// Largest axis-aligned rectangle of clear cells from a reduced occupancy grid.
fn largest_clear_from_blocked(blocked: &[Vec<bool>], w: usize, h: usize, f: usize) -> (usize, usize, usize, usize) {
    let gw = w.div_ceil(f);
    let gh = blocked.len();
    let mut heights = vec![0usize; gw];
    let mut best = (0usize, 0usize, 0usize, 0usize, 0usize); // area, x, y, w, h (pixels)
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(gw + 1); // (start, height)
    for (gy, row) in blocked.iter().enumerate() {
        for x in 0..gw {
            heights[x] = if row[x] { 0 } else { heights[x] + 1 };
        }
        stack.clear();
        for x in 0..=gw {
            let hcur = if x < gw { heights[x] } else { 0 };
            let mut start = x;
            while let Some(&(s, hs)) = stack.last() {
                if hs < hcur {
                    break;
                }
                stack.pop();
                // Clip the last cells to the real image size for an honest area.
                let x1 = (x * f).min(w);
                let rw = x1 - s * f;
                let y1 = ((gy + 1) * f).min(h);
                let rh = y1 - (gy + 1 - hs) * f;
                if rw * rh > best.0 {
                    best = (rw * rh, s * f, (gy + 1 - hs) * f, rw, rh);
                }
                start = s;
            }
            if hcur > 0 {
                stack.push((start, hcur));
            }
        }
    }
    let _ = gh;
    (best.1, best.2, best.3, best.4)
}

/// Clusters colors in OKLab: returns `(color, share)` sorted by share.
pub fn dominant_colors(samples: &[(Oklab, f32)], k: usize) -> Vec<(Oklab, f32)> {
    if samples.is_empty() {
        return Vec::new();
    }
    let k = k.min(samples.len()).max(1);
    let dist = |a: &Oklab, b: &Oklab| (a.l - b.l).powi(2) + (a.a - b.a).powi(2) + (a.b - b.b).powi(2);
    // Deterministic farthest-point initialization, weighted by sample weight.
    let mut centers: Vec<Oklab> = Vec::with_capacity(k);
    let heaviest = samples.iter().max_by(|a, b| a.1.total_cmp(&b.1)).map(|s| s.0).unwrap_or(samples[0].0);
    centers.push(heaviest);
    let mut dmin: Vec<f32> = samples.iter().map(|s| dist(&s.0, &centers[0])).collect();
    while centers.len() < k {
        let (i, d) = dmin
            .iter()
            .zip(samples)
            .map(|(d, s)| d * s.1.sqrt())
            .enumerate()
            .max_by(|a, b| a.1.total_cmp(&b.1))
            .unwrap_or((0, 0.0));
        if d <= 1e-6 {
            break;
        }
        centers.push(samples[i].0);
        for (dm, s) in dmin.iter_mut().zip(samples) {
            *dm = dm.min(dist(&s.0, &samples[i].0));
        }
    }
    let mut weights = vec![0f32; centers.len()];
    for _ in 0..10 {
        let mut sums = vec![[0f64; 4]; centers.len()];
        for s in samples {
            let mut c = 0;
            let mut best = dist(&s.0, &centers[0]);
            for j in 1..centers.len() {
                let d = dist(&s.0, &centers[j]);
                if d < best {
                    best = d;
                    c = j;
                }
            }
            let wt = s.1 as f64;
            sums[c][0] += s.0.l as f64 * wt;
            sums[c][1] += s.0.a as f64 * wt;
            sums[c][2] += s.0.b as f64 * wt;
            sums[c][3] += wt;
        }
        for (c, s) in centers.iter_mut().zip(&sums) {
            if s[3] > 0.0 {
                *c = Oklab { l: (s[0] / s[3]) as f32, a: (s[1] / s[3]) as f32, b: (s[2] / s[3]) as f32 };
            }
        }
        weights = sums.iter().map(|s| s[3] as f32).collect();
    }
    // Merge clusters that are visually the same color.
    let mut out: Vec<(Oklab, f32)> = Vec::new();
    let mut order: Vec<usize> = (0..centers.len()).collect();
    order.sort_by(|&a, &b| weights[b].total_cmp(&weights[a]));
    for i in order {
        if weights[i] <= 0.0 {
            continue;
        }
        if let Some(o) = out.iter_mut().find(|o| dist(&o.0, &centers[i]) < 0.03f32.powi(2)) {
            let t = weights[i] / (o.1 + weights[i]);
            o.0 = Oklab {
                l: o.0.l + (centers[i].l - o.0.l) * t,
                a: o.0.a + (centers[i].a - o.0.a) * t,
                b: o.0.b + (centers[i].b - o.0.b) * t,
            };
            o.1 += weights[i];
        } else {
            out.push((centers[i], weights[i]));
        }
    }
    let total: f32 = out.iter().map(|o| o.1).sum::<f32>().max(1e-12);
    out.iter_mut().for_each(|o| o.1 /= total);
    out.sort_by(|a, b| b.1.total_cmp(&a.1));
    out
}

#[inline]
fn to_oklab(s: [f32; 3]) -> Oklab {
    linear_to_oklab(srgb_to_linear_unit_fast(s[0]), srgb_to_linear_unit_fast(s[1]), srgb_to_linear_unit_fast(s[2]))
}

fn from_oklab(c: Oklab) -> Color {
    let [r, g, b] = oklab_to_linear(c);
    let e = |v: f32| doodla_core::color::linear_to_srgb(v.clamp(0.0, 1.0));
    Color::rgb(e(r), e(g), e(b))
}

struct BandFacts {
    sum_wt: f64,
    bbox: Option<(usize, usize, usize, usize)>,
    mean: [f64; 4],
    blocked: Vec<bool>,
    samples: Vec<(Oklab, f32)>,
}

/// Measures a layer. Exposed for the render layer.
pub fn measure(layer: &Layer, background: Color, threshold: f32, ncolors: usize, tile: bool) -> Value {
    let (w, h) = (layer.width, layer.height);
    let d = layer.density;
    let ext = layer.extent();
    let opaque = is_opaque(layer);
    let bg = if opaque { Some(if background.a > 0.0 { background } else { border_color(layer) }) } else { None };
    let denom = (3.0 * threshold).max(0.02);
    let f = w.max(h).div_ceil(512).max(1);
    let (gw, gh) = (w.div_ceil(f), h.div_ceil(f));
    let step = (((w * h) as f64 / 16384.0).sqrt().floor() as usize).max(1);
    let half_step = step / 2;

    // Single fused parallel pass over the layer: coverage, ink_box, mean_color,
    // reduced occupancy grid for clear_rect, and OKLab lattice samples.
    let bands: Vec<BandFacts> = doodla_core::par::map(gh, |gy| {
        let y0 = gy * f;
        let y1 = (y0 + f).min(h);
        let mut sum_wt = 0.0f64;
        let mut bbox: Option<(usize, usize, usize, usize)> = None;
        let mut mean = [0.0f64; 4];
        let mut blocked = vec![false; gw];
        let mut samples = Vec::new();
        for y in y0..y1 {
            let row = &layer.data[y * w * 4..(y + 1) * w * 4];
            let sample_row = y >= half_step && (y - half_step).is_multiple_of(step);
            let mut row_first = usize::MAX;
            let mut row_last = 0usize;
            if let Some(bg) = bg {
                for (x, px) in row.chunks_exact(4).enumerate() {
                    let diff = (px[0] - bg.r).abs().max((px[1] - bg.g).abs()).max((px[2] - bg.b).abs());
                    if diff > threshold {
                        let wt = ((diff - threshold) / denom + 0.25).min(1.0);
                        let wt64 = wt as f64;
                        sum_wt += wt64;
                        if row_first == usize::MAX {
                            row_first = x;
                        }
                        row_last = x;
                        blocked[x / f] = true;
                        let s = straight(px);
                        mean[0] += s[0] as f64 * wt64;
                        mean[1] += s[1] as f64 * wt64;
                        mean[2] += s[2] as f64 * wt64;
                        mean[3] += wt64;
                        if sample_row && x >= half_step && (x - half_step).is_multiple_of(step) {
                            samples.push((to_oklab(s), wt));
                        }
                    }
                }
            } else {
                for (x, px) in row.chunks_exact(4).enumerate() {
                    let a = px[3];
                    if a > threshold {
                        let wt = a.min(1.0);
                        let wt64 = wt as f64;
                        sum_wt += wt64;
                        if row_first == usize::MAX {
                            row_first = x;
                        }
                        row_last = x;
                        blocked[x / f] = true;
                        let s = straight(px);
                        mean[0] += s[0] as f64 * wt64;
                        mean[1] += s[1] as f64 * wt64;
                        mean[2] += s[2] as f64 * wt64;
                        mean[3] += wt64;
                        if sample_row && x >= half_step && (x - half_step).is_multiple_of(step) {
                            samples.push((to_oklab(s), wt));
                        }
                    }
                }
            }
            if row_first != usize::MAX {
                bbox = Some(match bbox {
                    None => (row_first, y, row_last + 1, y + 1),
                    Some((x0, by0, x1, _)) => (x0.min(row_first), by0, x1.max(row_last + 1), y + 1),
                });
            }
        }
        BandFacts { sum_wt, bbox, mean, blocked, samples }
    });

    let mut sum_wt = 0.0f64;
    let mut bbox: Option<(usize, usize, usize, usize)> = None;
    let mut acc = [0.0f64; 4];
    let mut blocked_rows: Vec<Vec<bool>> = Vec::with_capacity(gh);
    let mut samples: Vec<(Oklab, f32)> = Vec::new();
    for b in bands {
        sum_wt += b.sum_wt;
        if let Some((bx0, by0, bx1, by1)) = b.bbox {
            bbox = Some(match bbox {
                None => (bx0, by0, bx1, by1),
                Some((x0, y0, x1, _)) => (x0.min(bx0), y0, x1.max(bx1), by1),
            });
        }
        for c in 0..4 {
            acc[c] += b.mean[c];
        }
        blocked_rows.push(b.blocked);
        samples.extend(b.samples);
    }

    let n = (w * h).max(1);
    let coverage = sum_wt / n as f64;

    let dom = dominant_colors(&samples, ncolors.max(1) + 1);
    let dominant: Vec<Value> = dom
        .iter()
        .filter(|(_, s)| *s >= 0.02)
        .take(ncolors)
        .map(|(c, s)| {
            dict(vec![("color", Value::Str(hex(from_oklab(*c)))), ("share", Value::Float(round3(*s as f64)))])
        })
        .collect();

    let mut items: Vec<(&str, Value)> = Vec::new();
    items.push(("size", Value::List(vec![Value::Float(ext.w), Value::Float(ext.h)])));
    items.push(("coverage", Value::Float(round3(coverage))));
    match bbox {
        Some((x0, y0, x1, y1)) => {
            let r = Rect::new(ext.x + x0 as f64 / d, ext.y + y0 as f64 / d, (x1 - x0) as f64 / d, (y1 - y0) as f64 / d);
            items.push(("ink_box", rect_value(round_rect(r))));
            let mut touches = Vec::new();
            if x0 == 0 {
                touches.push(Value::Str("left".into()));
            }
            if y0 == 0 {
                touches.push(Value::Str("top".into()));
            }
            if x1 == w {
                touches.push(Value::Str("right".into()));
            }
            if y1 == h {
                touches.push(Value::Str("bottom".into()));
            }
            items.push(("leaves_canvas", Value::Bool(!touches.is_empty())));
            items.push(("touches", Value::List(touches)));
            items.push((
                "margins",
                dict(vec![
                    ("left", Value::Float(round3(x0 as f64 / d))),
                    ("top", Value::Float(round3(y0 as f64 / d))),
                    ("right", Value::Float(round3((w - x1) as f64 / d))),
                    ("bottom", Value::Float(round3((h - y1) as f64 / d))),
                ]),
            ));
        }
        None => {
            items.push(("ink_box", Value::None));
            items.push(("leaves_canvas", Value::Bool(false)));
            items.push(("touches", Value::List(Vec::new())));
            items.push(("margins", Value::None));
        }
    }
    let mean = if acc[3] > 0.0 {
        Value::Str(hex(Color::rgb((acc[0] / acc[3]) as f32, (acc[1] / acc[3]) as f32, (acc[2] / acc[3]) as f32)))
    } else {
        Value::None
    };
    items.push(("mean_color", mean));
    items.push(("dominant_colors", Value::List(dominant)));
    let (cx, cy, cw, ch) = largest_clear_from_blocked(&blocked_rows, w, h, f);
    let clear = Rect::new(ext.x + cx as f64 / d, ext.y + cy as f64 / d, cw as f64 / d, ch as f64 / d);
    items.push(("clear_rect", if cw * ch > 0 { rect_value(round_rect(clear)) } else { Value::None }));
    items.push(("background", bg.map_or(Value::None, |c| Value::Str(hex(c)))));
    if tile {
        items.push(("seam_error", Value::Float(round3(seam_error_layer(layer)))));
    }
    dict(items)
}

fn round3(v: f64) -> f64 {
    (v * 1000.0).round() / 1000.0
}

fn round_rect(r: Rect) -> Rect {
    Rect::new(round3(r.x), round3(r.y), round3(r.w), round3(r.h))
}

fn facts_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let background = p.color("background");
    let threshold = p.f("threshold") as f32;
    let ncolors = p.i("colors") as usize;
    let tile = p.b("tile");
    let layer = layer_arg(ctx, p, "layer")?;
    if layer.width == 0 || layer.height == 0 {
        return Err(Error::value("facts: the layer is empty"));
    }
    Ok(measure(layer, background, threshold, ncolors, tile))
}

/// WCAG relative luminance of a straight sRGB color.
pub fn relative_luminance(s: [f32; 3]) -> f64 {
    let l = |v: f32| srgb_to_linear(v.clamp(0.0, 1.0)) as f64;
    0.2126 * l(s[0]) + 0.7152 * l(s[1]) + 0.0722 * l(s[2])
}

/// Fast table-driven WCAG relative luminance (exact to <16-bit precision).
#[inline(always)]
pub(crate) fn relative_luminance_fast(s: [f32; 3]) -> f64 {
    let l = |v: f32| srgb_to_linear_unit_fast(v) as f64;
    0.2126 * l(s[0]) + 0.7152 * l(s[1]) + 0.0722 * l(s[2])
}

/// WCAG contrast ratio of two relative luminances.
pub fn contrast_ratio(a: f64, b: f64) -> f64 {
    let (hi, lo) = if a > b { (a, b) } else { (b, a) };
    (hi + 0.05) / (lo + 0.05)
}

fn pixel_rect(layer: &Layer, r: Option<Rect>) -> (usize, usize, usize, usize) {
    let Some(r) = r else { return (0, 0, layer.width, layer.height) };
    let d = layer.density;
    let cl = |v: f64, n: usize| (v.round().max(0.0) as usize).min(n);
    let x0 = cl((r.x - layer.origin.0) * d, layer.width);
    let y0 = cl((r.y - layer.origin.1) * d, layer.height);
    let x1 = cl((r.x + r.w - layer.origin.0) * d, layer.width);
    let y1 = cl((r.y + r.h - layer.origin.1) * d, layer.height);
    (x0, y0, x1.max(x0), y1.max(y0))
}

/// Mean straight color of a region of a layer (composited on white where transparent),
/// and its relative luminance.
fn region_luminance(layer: &Layer, r: (usize, usize, usize, usize)) -> Option<([f32; 3], f64)> {
    let (x0, y0, x1, y1) = r;
    if x0 >= x1 || y0 >= y1 {
        return None;
    }
    let w = layer.width;
    let rh = y1 - y0;
    let band_rows = (rh / 32).max(16);
    let n_bands = rh.div_ceil(band_rows);
    let parts: Vec<([f64; 3], f64)> = doodla_core::par::map(n_bands, |b| {
        let by0 = y0 + b * band_rows;
        let by1 = (by0 + band_rows).min(y1);
        let mut sum = 0.0f64;
        let mut col = [0.0f64; 3];
        for y in by0..by1 {
            let slice = &layer.data[(y * w + x0) * 4..(y * w + x1) * 4];
            for px in slice.chunks_exact(4) {
                // Over white, as a reader would see an unbacked layer.
                let inv_a = 1.0 - px[3];
                let s = [px[0] + inv_a, px[1] + inv_a, px[2] + inv_a];
                sum += relative_luminance_fast(s);
                col[0] += s[0] as f64;
                col[1] += s[1] as f64;
                col[2] += s[2] as f64;
            }
        }
        (col, sum)
    });
    let mut sum = 0.0f64;
    let mut col = [0.0f64; 3];
    for (c, s) in parts {
        col[0] += c[0];
        col[1] += c[1];
        col[2] += c[2];
        sum += s;
    }
    let n = ((x1 - x0) * rh) as f64;
    Some(([(col[0] / n) as f32, (col[1] / n) as f32, (col[2] / n) as f32], sum / n))
}

fn contrast_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let region = parse_rect(p.get("region"), "contrast: region")?;
    let against = parse_rect(p.get("against"), "contrast: against")?;
    let behind = p.layer("behind").cloned();
    let layer = layer_arg(ctx, p, "layer")?;
    if let Some(other) = against {
        let a = region_luminance(layer, pixel_rect(layer, region))
            .ok_or_else(|| Error::value("contrast: region is empty"))?;
        let b = region_luminance(layer, pixel_rect(layer, Some(other)))
            .ok_or_else(|| Error::value("contrast: against is empty"))?;
        let ratio = contrast_ratio(a.1, b.1);
        return Ok(dict(vec![
            ("ratio", Value::Float(round2(ratio))),
            ("worst", Value::Float(round2(ratio))),
            ("color", Value::Str(hex(Color::rgb(a.0[0], a.0[1], a.0[2])))),
            ("behind", Value::Str(hex(Color::rgb(b.0[0], b.0[1], b.0[2])))),
            ("passes", passes(ratio)),
        ]));
    }
    let behind = behind.ok_or_else(|| {
        Error::type_("contrast needs behind=<Layer> (what lies behind this layer), or region= and against= to compare two regions")
    })?;
    let (x0, y0, x1, y1) = pixel_rect(layer, region);
    let rw = x1.saturating_sub(x0);
    let rh = y1.saturating_sub(y0);
    let same_grid = behind.width == layer.width
        && behind.height == layer.height
        && behind.origin == layer.origin
        && behind.density == layer.density;
    let lw = layer.width;

    // Small regions use an exact sort; large regions use a 4096-bin histogram over [1, 21]
    // (bin width 0.0049, finer than the 0.01 reporting precision) in parallel bands.
    const BINS: usize = 4096;
    const SCALE: f64 = (BINS - 1) as f64 / 20.0;
    let use_hist = rw * rh > 32_768;

    let (ink_col, bg_col, worst) = if !use_hist {
        let mut ratios: Vec<(f64, f64)> = Vec::new();
        let mut ink_col = [0.0f64; 4];
        let mut bg_col = [0.0f64; 4];
        for y in y0..y1 {
            let lrow = &layer.data[(y * lw + x0) * 4..(y * lw + x1) * 4];
            if same_grid {
                let brow = &behind.data[(y * lw + x0) * 4..(y * lw + x1) * 4];
                for (px, bpx) in lrow.chunks_exact(4).zip(brow.chunks_exact(4)) {
                    let a = px[3];
                    if a < 0.5 {
                        continue;
                    }
                    let inv_ba = 1.0 - bpx[3];
                    let bs = [bpx[0] + inv_ba, bpx[1] + inv_ba, bpx[2] + inv_ba];
                    let inv_a = 1.0 - a;
                    let over = [px[0] + bs[0] * inv_a, px[1] + bs[1] * inv_a, px[2] + bs[2] * inv_a];
                    let r = contrast_ratio(relative_luminance_fast(over), relative_luminance_fast(bs));
                    let wt = a as f64;
                    ratios.push((r, wt));
                    for c in 0..3 {
                        ink_col[c] += over[c] as f64 * wt;
                        bg_col[c] += bs[c] as f64 * wt;
                    }
                    ink_col[3] += wt;
                    bg_col[3] += wt;
                }
            } else {
                let by = layer.origin.1 + (y as f64 + 0.5) / layer.density;
                for (dx, px) in lrow.chunks_exact(4).enumerate() {
                    let a = px[3];
                    if a < 0.5 {
                        continue;
                    }
                    let bx = layer.origin.0 + ((x0 + dx) as f64 + 0.5) / layer.density;
                    let bpx = sample_layer(&behind, bx, by);
                    let inv_ba = 1.0 - bpx[3];
                    let bs = [bpx[0] + inv_ba, bpx[1] + inv_ba, bpx[2] + inv_ba];
                    let inv_a = 1.0 - a;
                    let over = [px[0] + bs[0] * inv_a, px[1] + bs[1] * inv_a, px[2] + bs[2] * inv_a];
                    let r = contrast_ratio(relative_luminance_fast(over), relative_luminance_fast(bs));
                    let wt = a as f64;
                    ratios.push((r, wt));
                    for c in 0..3 {
                        ink_col[c] += over[c] as f64 * wt;
                        bg_col[c] += bs[c] as f64 * wt;
                    }
                    ink_col[3] += wt;
                    bg_col[3] += wt;
                }
            }
        }
        if ratios.is_empty() {
            return Err(Error::value("contrast: the layer has no ink here"));
        }
        ratios.sort_by(|a, b| a.0.total_cmp(&b.0));
        let total = ink_col[3];
        let mut accw = 0.0;
        let mut worst = ratios[0].0;
        for (r, wt) in &ratios {
            accw += wt;
            worst = *r;
            if accw >= total * 0.05 {
                break;
            }
        }
        (ink_col, bg_col, worst)
    } else {
        let band_rows = (rh / 32).max(16);
        let n_bands = rh.div_ceil(band_rows);
        type ContrastBand = ([f64; 4], [f64; 4], Vec<(f64, f64)>);
        let parts: Vec<ContrastBand> = doodla_core::par::map(n_bands, |b| {
            let by0 = y0 + b * band_rows;
            let by1 = (by0 + band_rows).min(y1);
            let mut ink_col = [0.0f64; 4];
            let mut bg_col = [0.0f64; 4];
            let mut hist = vec![(0.0f64, 0.0f64); BINS];
            for y in by0..by1 {
                let lrow = &layer.data[(y * lw + x0) * 4..(y * lw + x1) * 4];
                if same_grid {
                    let brow = &behind.data[(y * lw + x0) * 4..(y * lw + x1) * 4];
                    for (px, bpx) in lrow.chunks_exact(4).zip(brow.chunks_exact(4)) {
                        let a = px[3];
                        if a < 0.5 {
                            continue;
                        }
                        let inv_ba = 1.0 - bpx[3];
                        let bs = [bpx[0] + inv_ba, bpx[1] + inv_ba, bpx[2] + inv_ba];
                        let inv_a = 1.0 - a;
                        let over = [px[0] + bs[0] * inv_a, px[1] + bs[1] * inv_a, px[2] + bs[2] * inv_a];
                        let r = contrast_ratio(relative_luminance_fast(over), relative_luminance_fast(bs));
                        let wt = a as f64;
                        let bin = ((r - 1.0) * SCALE).clamp(0.0, (BINS - 1) as f64) as usize;
                        hist[bin].0 += wt;
                        hist[bin].1 += r * wt;
                        ink_col[0] += over[0] as f64 * wt;
                        ink_col[1] += over[1] as f64 * wt;
                        ink_col[2] += over[2] as f64 * wt;
                        ink_col[3] += wt;
                        bg_col[0] += bs[0] as f64 * wt;
                        bg_col[1] += bs[1] as f64 * wt;
                        bg_col[2] += bs[2] as f64 * wt;
                        bg_col[3] += wt;
                    }
                } else {
                    let by = layer.origin.1 + (y as f64 + 0.5) / layer.density;
                    for (dx, px) in lrow.chunks_exact(4).enumerate() {
                        let a = px[3];
                        if a < 0.5 {
                            continue;
                        }
                        let bx = layer.origin.0 + ((x0 + dx) as f64 + 0.5) / layer.density;
                        let bpx = sample_layer(&behind, bx, by);
                        let inv_ba = 1.0 - bpx[3];
                        let bs = [bpx[0] + inv_ba, bpx[1] + inv_ba, bpx[2] + inv_ba];
                        let inv_a = 1.0 - a;
                        let over = [px[0] + bs[0] * inv_a, px[1] + bs[1] * inv_a, px[2] + bs[2] * inv_a];
                        let r = contrast_ratio(relative_luminance_fast(over), relative_luminance_fast(bs));
                        let wt = a as f64;
                        let bin = ((r - 1.0) * SCALE).clamp(0.0, (BINS - 1) as f64) as usize;
                        hist[bin].0 += wt;
                        hist[bin].1 += r * wt;
                        ink_col[0] += over[0] as f64 * wt;
                        ink_col[1] += over[1] as f64 * wt;
                        ink_col[2] += over[2] as f64 * wt;
                        ink_col[3] += wt;
                        bg_col[0] += bs[0] as f64 * wt;
                        bg_col[1] += bs[1] as f64 * wt;
                        bg_col[2] += bs[2] as f64 * wt;
                        bg_col[3] += wt;
                    }
                }
            }
            (ink_col, bg_col, hist)
        });
        let mut ink_col = [0.0f64; 4];
        let mut bg_col = [0.0f64; 4];
        let mut hist = vec![(0.0f64, 0.0f64); BINS];
        for (ic, bc, h) in parts {
            for c in 0..4 {
                ink_col[c] += ic[c];
                bg_col[c] += bc[c];
            }
            for (dst, (w, rw)) in hist.iter_mut().zip(h) {
                dst.0 += w;
                dst.1 += rw;
            }
        }
        if ink_col[3] <= 0.0 {
            return Err(Error::value("contrast: the layer has no ink here"));
        }
        let target = ink_col[3] * 0.05;
        let mut accw = 0.0;
        let mut worst = 1.0;
        for &(w, rw) in &hist {
            if w > 0.0 {
                accw += w;
                worst = rw / w;
                if accw >= target {
                    break;
                }
            }
        }
        (ink_col, bg_col, worst)
    };

    let ink = [(ink_col[0] / ink_col[3]) as f32, (ink_col[1] / ink_col[3]) as f32, (ink_col[2] / ink_col[3]) as f32];
    let bg = [(bg_col[0] / bg_col[3]) as f32, (bg_col[1] / bg_col[3]) as f32, (bg_col[2] / bg_col[3]) as f32];
    let ratio = contrast_ratio(relative_luminance(ink), relative_luminance(bg));
    Ok(dict(vec![
        ("ratio", Value::Float(round2(ratio))),
        ("worst", Value::Float(round2(worst))),
        ("color", Value::Str(hex(Color::rgb(ink[0], ink[1], ink[2])))),
        ("behind", Value::Str(hex(Color::rgb(bg[0], bg[1], bg[2])))),
        ("passes", passes(worst.min(ratio))),
    ]))
}

fn passes(r: f64) -> Value {
    Value::Str(
        if r >= 7.0 {
            "AAA"
        } else if r >= 4.5 {
            "AA"
        } else if r >= 3.0 {
            "AA large text"
        } else {
            "fails"
        }
        .into(),
    )
}

fn round2(v: f64) -> f64 {
    (v * 100.0).round() / 100.0
}

/// Nearest pixel of a layer at a document position (transparent outside).
fn sample_layer(l: &Layer, x: f64, y: f64) -> [f32; 4] {
    let px = ((x - l.origin.0) * l.density).floor();
    let py = ((y - l.origin.1) * l.density).floor();
    if px < 0.0 || py < 0.0 || px >= l.width as f64 || py >= l.height as f64 {
        return [0.0; 4];
    }
    l.pixel(px as usize, py as usize)
}

/// Seam error of an RGBA layer (all four channels).
pub fn seam_error_layer(l: &Layer) -> f64 {
    seam_error_planes(&l.data, l.width, l.height, 4)
}

/// Seam error of a field.
pub fn seam_error_field(f: &Field) -> f64 {
    seam_error_planes(&f.data, f.width, f.height, 1)
}

/// Mean absolute jump across the wrap (last column to first, last row to first),
/// divided by the mean absolute step between neighbors one and two samples in from the
/// edge. Using the steps next to the seam keeps the measure local to the edges.
fn seam_error_planes(data: &[f32], w: usize, h: usize, c: usize) -> f64 {
    if w < 4 || h < 4 {
        return 0.0;
    }
    let at = |x: usize, y: usize, k: usize| data[(y * w + x) * c + k] as f64;
    let (mut seam, mut step) = (0.0, 0.0);
    for y in 0..h {
        for k in 0..c {
            seam += (at(w - 1, y, k) - at(0, y, k)).abs();
            step += (at(0, y, k) - at(1, y, k)).abs() + (at(w - 2, y, k) - at(w - 1, y, k)).abs();
        }
    }
    for x in 0..w {
        for k in 0..c {
            seam += (at(x, h - 1, k) - at(x, 0, k)).abs();
            step += (at(x, 0, k) - at(x, 1, k)).abs() + (at(x, h - 2, k) - at(x, h - 1, k)).abs();
        }
    }
    let step = step / 2.0;
    if step < 1e-9 {
        return if seam < 1e-9 { 1.0 } else { 1e3 };
    }
    seam / step
}

fn seam_error_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let v = match p.get("source") {
        Value::Field(f) => seam_error_field(f),
        Value::Layer(l) => seam_error_layer(l),
        Value::None => {
            seam_error_layer(ctx.target.as_deref().ok_or_else(|| Error::type_("seam_error needs a Layer or a Field"))?)
        }
        v => return Err(Error::type_(format!("seam_error expects a Layer or a Field, got {}", v.type_name()))),
    };
    Ok(Value::Float(round3(v)))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn paint(l: &mut Layer, x0: usize, y0: usize, x1: usize, y1: usize, c: [f32; 4]) {
        for y in y0..y1 {
            for x in x0..x1 {
                l.set_pixel(x, y, c);
            }
        }
    }

    fn get<'a>(v: &'a Value, k: &str) -> &'a Value {
        match v {
            Value::Dict(items) => &items.iter().find(|(n, _)| n == k).unwrap().1,
            _ => panic!(),
        }
    }

    fn nums(v: &Value) -> Vec<f64> {
        match v {
            Value::List(i) => i.iter().map(|x| x.as_f64().unwrap()).collect(),
            _ => panic!("{v:?}"),
        }
    }

    #[test]
    fn transparent_layer_facts() {
        let mut l = Layer::new(100, 50, 2.0);
        paint(&mut l, 10, 20, 30, 50, [1.0, 0.0, 0.0, 1.0]);
        let f = measure(&l, Color::TRANSPARENT, 0.04, 5, false);
        assert_eq!(nums(get(&f, "ink_box")), vec![5.0, 10.0, 10.0, 15.0]);
        assert!((get(&f, "coverage").as_f64().unwrap() - 600.0 / 5000.0).abs() < 1e-3);
        assert!(matches!(get(&f, "mean_color"), Value::Str(s) if s == "#ff0000"));
        assert!(matches!(get(&f, "leaves_canvas"), Value::Bool(true)));
        let clear = nums(get(&f, "clear_rect"));
        // Right of the red block: x 15..50, full height.
        assert_eq!(clear, vec![15.0, 0.0, 35.0, 25.0]);
    }

    #[test]
    fn opaque_canvas_uses_border_background() {
        let mut l = Layer::filled(64, 64, 1.0, Color::rgb(0.95, 0.94, 0.9));
        paint(&mut l, 20, 20, 40, 30, [0.1, 0.1, 0.3, 1.0]);
        paint(&mut l, 20, 30, 40, 36, [0.8, 0.2, 0.1, 1.0]);
        let f = measure(&l, Color::TRANSPARENT, 0.04, 5, false);
        assert_eq!(nums(get(&f, "ink_box")), vec![20.0, 20.0, 20.0, 16.0]);
        assert!(matches!(get(&f, "background"), Value::Str(s) if s == "#f2f0e6"));
        let Value::List(dom) = get(&f, "dominant_colors") else { panic!() };
        assert_eq!(dom.len(), 2);
        let Value::Str(c) = get(&dom[0], "color") else { panic!() };
        let c = Color::parse(c).unwrap();
        assert!((c.r - 0.1).abs() < 0.01 && (c.b - 0.3).abs() < 0.01, "{dom:?}");
        assert!(matches!(get(&f, "touches"), Value::List(t) if t.is_empty()));
    }

    #[test]
    fn contrast_black_on_white_is_21() {
        let mut text = Layer::new(10, 10, 1.0);
        paint(&mut text, 2, 2, 8, 8, [0.0, 0.0, 0.0, 1.0]);
        let back = Layer::filled(10, 10, 1.0, Color::WHITE);
        assert!((contrast_ratio(relative_luminance([0.0; 3]), relative_luminance([1.0; 3])) - 21.0).abs() < 1e-9);
        let mut reg = doodla_core::op::Registry::new();
        crate::register(&mut reg);
        let out = reg
            .call(
                "contrast",
                doodla_core::op::Target::None,
                vec![
                    ("layer".into(), Value::Layer(std::sync::Arc::new(text))),
                    ("behind".into(), Value::Layer(std::sync::Arc::new(back))),
                ],
                Default::default(),
            )
            .unwrap();
        assert_eq!(get(&out, "ratio").as_f64().unwrap(), 21.0);
    }

    #[test]
    fn seam_error_tells_tiles_apart() {
        let w = 64;
        let smooth: Vec<f32> = (0..w * w).map(|i| ((i % w) as f32 / w as f32 * std::f32::consts::TAU).sin()).collect();
        let ramp: Vec<f32> = (0..w * w).map(|i| (i % w) as f32 / w as f32).collect();
        let r = Rect::new(0.0, 0.0, w as f64, w as f64);
        let a = seam_error_field(&Field::from_data(w, w, r, smooth));
        let b = seam_error_field(&Field::from_data(w, w, r, ramp));
        assert!(a < 1.5, "{a}");
        assert!(b > 10.0, "{b}");
    }

    #[test]
    fn target_layer_without_layer_param_works() {
        let mut l = Layer::new(32, 32, 1.0);
        paint(&mut l, 4, 4, 20, 20, [0.0, 0.0, 0.0, 1.0]);
        let back = Layer::filled(32, 32, 1.0, Color::WHITE);
        let mut reg = doodla_core::op::Registry::new();
        crate::register(&mut reg);
        let f = reg.call("facts", doodla_core::op::Target::Layer(&mut l), vec![], Default::default()).unwrap();
        assert_eq!(nums(get(&f, "ink_box")), vec![4.0, 4.0, 16.0, 16.0]);
        let c = reg
            .call(
                "contrast",
                doodla_core::op::Target::Layer(&mut l),
                vec![("behind".into(), Value::Layer(std::sync::Arc::new(back)))],
                Default::default(),
            )
            .unwrap();
        assert_eq!(get(&c, "ratio").as_f64().unwrap(), 21.0);
        let s = reg.call("seam_error", doodla_core::op::Target::Layer(&mut l), vec![], Default::default()).unwrap();
        assert!(s.as_f64().unwrap().is_finite());
    }
}
