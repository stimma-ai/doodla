//! Measurement: what was drawn, where, in which colors, and how readable it is.
//!
//! "Ink" is what a layer adds. On a layer with transparency it is the alpha. On an
//! opaque layer (a whole canvas) it is every pixel that differs from the background,
//! which is the most common color along the canvas border unless given.

use crate::util::{dict, hex, parse_rect, rect_value};
use doodla_core::color::{Oklab, linear_to_oklab, oklab_to_linear, srgb_to_linear};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::{Color, Error, Field, Layer, Rect, Result};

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

/// The ink weight of every pixel, 0..1.
struct Ink {
    weight: Vec<f32>,
    /// The background used for opaque layers.
    background: Option<Color>,
}

fn ink_of(layer: &Layer, background: Color, threshold: f32) -> Ink {
    let n = layer.width * layer.height;
    let opaque = layer.data.chunks_exact(4).all(|px| px[3] >= 0.999);
    if !opaque {
        let weight =
            layer.data.chunks_exact(4).map(|px| if px[3] > threshold { px[3].min(1.0) } else { 0.0 }).collect();
        return Ink { weight, background: None };
    }
    let bg = if background.a > 0.0 { background } else { border_color(layer) };
    let mut weight = vec![0.0f32; n];
    let w = layer.width;
    doodla_core::par::rows_zip_mut(&mut weight, w, &layer.data, w * 4, |_, out, row| {
        for (o, px) in out.iter_mut().zip(row.chunks_exact(4)) {
            let d = (px[0] - bg.r).abs().max((px[1] - bg.g).abs()).max((px[2] - bg.b).abs());
            // Fully ink once the difference is a few thresholds; partial below.
            *o = if d > threshold { ((d - threshold) / (3.0 * threshold).max(0.02) + 0.25).min(1.0) } else { 0.0 };
        }
    });
    Ink { weight, background: Some(bg) }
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

/// Pixel bounding box of ink, as `(x0, y0, x1, y1)` exclusive.
fn ink_box(weight: &[f32], w: usize, h: usize) -> Option<(usize, usize, usize, usize)> {
    let rows: Vec<Option<(usize, usize)>> = doodla_core::par::map(h, |y| {
        let row = &weight[y * w..(y + 1) * w];
        let first = row.iter().position(|&v| v > 0.0)?;
        let last = row.iter().rposition(|&v| v > 0.0)?;
        Some((first, last))
    });
    let mut b: Option<(usize, usize, usize, usize)> = None;
    for (y, r) in rows.into_iter().enumerate() {
        if let Some((a, z)) = r {
            b = Some(match b {
                None => (a, y, z + 1, y + 1),
                Some((x0, y0, x1, _)) => (x0.min(a), y0, x1.max(z + 1), y + 1),
            });
        }
    }
    b
}

/// Largest axis-aligned rectangle of pixels with no ink, as `(x, y, w, h)` in pixels.
/// Works on a grid reduced so the long side is at most 512 cells (a cell is clear when
/// none of its pixels has ink), which keeps it fast and is far finer than layout needs.
fn largest_clear(weight: &[f32], w: usize, h: usize) -> (usize, usize, usize, usize) {
    let f = w.max(h).div_ceil(512).max(1);
    let (gw, gh) = (w.div_ceil(f), h.div_ceil(f));
    let blocked: Vec<bool> = doodla_core::par::map(gh, |gy| {
        let mut row = vec![false; gw];
        for y in gy * f..((gy + 1) * f).min(h) {
            for (x, &v) in weight[y * w..(y + 1) * w].iter().enumerate() {
                if v > 0.0 {
                    row[x / f] = true;
                }
            }
        }
        row
    })
    .concat();
    let mut heights = vec![0usize; gw];
    let mut best = (0usize, 0usize, 0usize, 0usize, 0usize); // area, x, y, w, h (cells)
    let mut stack: Vec<(usize, usize)> = Vec::with_capacity(gw + 1); // (start, height)
    for gy in 0..gh {
        for x in 0..gw {
            heights[x] = if blocked[gy * gw + x] { 0 } else { heights[x] + 1 };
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
    let mut assign = vec![0usize; samples.len()];
    let mut weights = vec![0f32; centers.len()];
    for _ in 0..10 {
        let mut sums = vec![[0f64; 4]; centers.len()];
        for (j, s) in samples.iter().enumerate() {
            let c = (0..centers.len())
                .min_by(|&a, &b| dist(&s.0, &centers[a]).total_cmp(&dist(&s.0, &centers[b])))
                .unwrap();
            assign[j] = c;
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

fn to_oklab(s: [f32; 3]) -> Oklab {
    linear_to_oklab(
        srgb_to_linear(s[0].clamp(0.0, 1.0)),
        srgb_to_linear(s[1].clamp(0.0, 1.0)),
        srgb_to_linear(s[2].clamp(0.0, 1.0)),
    )
}

fn from_oklab(c: Oklab) -> Color {
    let [r, g, b] = oklab_to_linear(c);
    let e = |v: f32| doodla_core::color::linear_to_srgb(v.clamp(0.0, 1.0));
    Color::rgb(e(r), e(g), e(b))
}

/// Measures a layer. Exposed for the render layer.
pub fn measure(layer: &Layer, background: Color, threshold: f32, ncolors: usize, tile: bool) -> Value {
    let (w, h) = (layer.width, layer.height);
    let d = layer.density;
    let ext = layer.extent();
    let ink = ink_of(layer, background, threshold);
    let n = (w * h).max(1);
    let coverage = doodla_core::par::sum_f64(w * h, |i| ink.weight[i] as f64) / n as f64;
    let bbox = ink_box(&ink.weight, w, h);

    // Mean ink color, straight, weighted by ink.
    let rows: Vec<[f64; 4]> = doodla_core::par::map(h, |y| {
        let mut acc = [0f64; 4];
        for x in 0..w {
            let wt = ink.weight[y * w + x] as f64;
            if wt > 0.0 {
                let s = straight(&layer.data[(y * w + x) * 4..(y * w + x) * 4 + 4]);
                acc[0] += s[0] as f64 * wt;
                acc[1] += s[1] as f64 * wt;
                acc[2] += s[2] as f64 * wt;
                acc[3] += wt;
            }
        }
        acc
    });
    let mut acc = [0f64; 4];
    for r in &rows {
        for c in 0..4 {
            acc[c] += r[c];
        }
    }

    // Dominant colors from a fixed lattice of samples (about 16k), in OKLab.
    let step = (((w * h) as f64 / 16384.0).sqrt().floor() as usize).max(1);
    let mut samples = Vec::new();
    for y in (step / 2..h).step_by(step) {
        for x in (step / 2..w).step_by(step) {
            let wt = ink.weight[y * w + x];
            if wt > 0.0 {
                samples.push((to_oklab(straight(&layer.data[(y * w + x) * 4..(y * w + x) * 4 + 4])), wt));
            }
        }
    }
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
    let (cx, cy, cw, ch) = largest_clear(&ink.weight, w, h);
    let clear = Rect::new(ext.x + cx as f64 / d, ext.y + cy as f64 / d, cw as f64 / d, ch as f64 / d);
    items.push(("clear_rect", if cw * ch > 0 { rect_value(round_rect(clear)) } else { Value::None }));
    items.push(("background", ink.background.map_or(Value::None, |c| Value::Str(hex(c)))));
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
    let mut sum = 0f64;
    let mut col = [0f64; 3];
    let mut n = 0usize;
    for y in y0..y1 {
        for x in x0..x1 {
            let px = layer.pixel(x, y);
            // Over white, as a reader would see an unbacked layer.
            let s = [px[0] + 1.0 - px[3], px[1] + 1.0 - px[3], px[2] + 1.0 - px[3]];
            sum += relative_luminance(s);
            for c in 0..3 {
                col[c] += s[c] as f64;
            }
            n += 1;
        }
    }
    (n > 0)
        .then(|| ([(col[0] / n as f64) as f32, (col[1] / n as f64) as f32, (col[2] / n as f64) as f32], sum / n as f64))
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
    // Per ink pixel: the ink color over what is behind it, against what is behind it.
    let mut ratios: Vec<(f64, f64)> = Vec::new(); // (ratio, weight)
    let mut ink_col = [0f64; 4];
    let mut bg_col = [0f64; 4];
    for y in y0..y1 {
        for x in x0..x1 {
            let px = layer.pixel(x, y);
            if px[3] < 0.5 {
                continue;
            }
            let (bx, by) = layer.pixel_center(x, y);
            let bpx = sample_layer(&behind, bx, by);
            let bs = [bpx[0] + 1.0 - bpx[3], bpx[1] + 1.0 - bpx[3], bpx[2] + 1.0 - bpx[3]];
            let over = [px[0] + bs[0] * (1.0 - px[3]), px[1] + bs[1] * (1.0 - px[3]), px[2] + bs[2] * (1.0 - px[3])];
            let r = contrast_ratio(relative_luminance(over), relative_luminance(bs));
            let wt = px[3] as f64;
            ratios.push((r, wt));
            for c in 0..3 {
                ink_col[c] += over[c] as f64 * wt;
                bg_col[c] += bs[c] as f64 * wt;
            }
            ink_col[3] += wt;
            bg_col[3] += wt;
        }
    }
    if ratios.is_empty() {
        return Err(Error::value("contrast: the layer has no ink here"));
    }
    let ink = [(ink_col[0] / ink_col[3]) as f32, (ink_col[1] / ink_col[3]) as f32, (ink_col[2] / ink_col[3]) as f32];
    let bg = [(bg_col[0] / bg_col[3]) as f32, (bg_col[1] / bg_col[3]) as f32, (bg_col[2] / bg_col[3]) as f32];
    let ratio = contrast_ratio(relative_luminance(ink), relative_luminance(bg));
    // The worst 5% of ink pixels, so a busy background is not hidden by the mean.
    ratios.sort_by(|a, b| a.0.total_cmp(&b.0));
    let total: f64 = ratios.iter().map(|r| r.1).sum();
    let mut accw = 0.0;
    let mut worst = ratios[0].0;
    for (r, wt) in &ratios {
        accw += wt;
        worst = *r;
        if accw >= total * 0.05 {
            break;
        }
    }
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
}
