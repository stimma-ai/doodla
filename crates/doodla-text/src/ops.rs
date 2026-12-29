//! The registered `text` ops.

use crate::field::signed_distance_from_contours;
use crate::fonts::{Face, book};
use crate::layout::{Fit, HAlign, Hyphenate, Layout, LayoutOpts, VAlign, Wrap, layout_fit_in};
use crate::merge::{Loop, merge_contours, merge_glyphs};
use crate::onpath::{CirclePath, OnPathOpts, PathAlign, Polyline, text_on_circle, text_on_path};
use crate::outline::{OutlineCache, Path, cached_flat_em, cached_merged_em, layout_ink_bounds, text_path};
use crate::shape::{BaseDirection, ShapeStyle, Shaped, shape_cached};
use doodla_core::op::{
    Array, DefaultValue, Env, Object, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value,
};
use doodla_core::{Error, Field, Layer, Result};
use doodla_vector::{FillRule, Join, Paint, StrokeStyle};
use std::collections::HashMap;
use std::f64::consts::PI;
use std::sync::Arc;

/// Adds the text ops to the registry.
pub fn register(reg: &mut Registry) {
    reg.add(TEXT);
    reg.add(TEXT_ON_PATH);
    reg.add(TEXT_ON_CIRCLE);
    reg.add(TEXT_LAYOUT);
    reg.add(TEXT_PATHS);
    reg.add(TEXT_FIELD);
    reg.add(FONT);
    reg.add(FONT_INFO);
    reg.add(REGISTER_FONT);
    reg.add(FONTS);
    // Glyphs are outlines in document units: each pixel's coverage, stroke and exact
    // distance come from the geometry at its own position, and the constructors read
    // no pixels at all.
    for name in [
        "text",
        "text_on_path",
        "text_on_circle",
        "text_layout",
        "text_paths",
        "text_field",
        "font",
        "font.info",
        "register_font",
        "fonts",
    ] {
        reg.set_reach(name, Reach::Local);
    }
}

// ---------------------------------------------------------------------------
// Shared parameters

/// Parameters choosing the font and how it is shaped.
const STYLE: [ParamSpec; 9] = [
    ParamSpec::new("font", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::Str("sans")).doc(
        "Font family name ('Inter', 'EB Garamond', 'Playfair Display', 'Great Vibes', 'JetBrains Mono'), a \
             generic name ('sans', 'serif', 'display', 'script', 'mono'), or a Font from font() or load_font().",
    ),
    ParamSpec::length("font_size", 12.0).range(0.0, 1e6).sweep(6.0, 120.0).doc("Font size (the em) in document units."),
    ParamSpec::float("weight", 400.0)
        .optional()
        .range(1.0, 1000.0)
        .sweep(100.0, 900.0)
        .doc("Weight from 100 (thin) to 900 (black); 400 is regular, 700 bold. Variable fonts take any value."),
    ParamSpec::choice("style", &["normal", "italic"], "normal")
        .optional()
        .doc("'italic' uses the family's italic, or slants the letters if it has none."),
    ParamSpec::str("features", "").doc(
        "OpenType features: tags like 'smcp onum swsh ss01 -liga' or names like 'small_caps', \
             'oldstyle_figures', 'swash', 'tabular_figures', 'no_ligatures', 'stylistic_set_2'.",
    ),
    ParamSpec::new("axes", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::None)
        .doc("Variable font axis values, e.g. {'wght': 650, 'opsz': 32, 'wdth': 90}."),
    ParamSpec::float("tracking", 0.0)
        .range(-500.0, 5000.0)
        .sweep(-50.0, 300.0)
        .doc("Extra space between letters in thousandths of an em (100 = 0.1 em)."),
    ParamSpec::str("lang", "").doc(
        "Language tag such as 'en', 'tr', 'ar', 'ja', 'ko', 'zh-Hans', 'zh-Hant'; picks language-specific forms, and \
         the regional forms of Chinese characters (default: Japanese with kana, Korean with Hangul, else Simplified \
         Chinese).",
    ),
    ParamSpec::choice("direction", &["auto", "ltr", "rtl"], "auto")
        .doc("Paragraph direction; 'auto' follows the first strong letter."),
];

/// Parameters placing a block of text.
const LAYOUT: [ParamSpec; 11] = [
    ParamSpec::length("x", 0.0).doc(
        "Anchor x, or the box's left edge when width is given (whatever align says: right-aligned text in a box \
         ends at x + width).",
    ),
    ParamSpec::length("y", 0.0)
        .doc("Anchor y, placed as valign says; with a box (width and height) the box's top edge."),
    ParamSpec::length("width", 0.0).optional().range(0.0, 1e9).doc("Box width: lines wrap to it."),
    ParamSpec::length("height", 0.0).optional().range(0.0, 1e9).doc("Box height: lines that do not fit are dropped."),
    ParamSpec::choice("align", &["left", "center", "right", "justify"], "left").doc("Horizontal alignment."),
    ParamSpec::choice("valign", &["baseline", "top", "center", "bottom"], "baseline")
        .doc("Vertical alignment: what y (or the box) lines up with."),
    ParamSpec::new("leading", ParamKind::Any, DefaultValue::None).doc(
        "Distance between baselines: a length in document units (or '4mm'), or relative to the size, '1.1em' or \
         '110%', which keeps its proportion when fit= picks the size (default 1.25 x size).",
    ),
    ParamSpec::choice("wrap", &["word", "char", "none"], "word").doc("Where lines may break in a box."),
    ParamSpec::choice("fit", &["none", "width", "box", "shrink"], "none").doc(
        "Size the text to the box: 'width' makes the longest line exactly the box width, 'box' the largest \
             size that fits, 'shrink' like 'box' but never larger than size.",
    ),
    ParamSpec::choice("hyphenate", &["auto", "on", "off"], "auto")
        .doc("Word hyphenation in wrapped boxes: 'auto' hyphenates justified text, 'on' always, 'off' never."),
    ParamSpec::new("inside", doodla_core::op::ParamKind::Points, doodla_core::op::DefaultValue::None).doc(
        "A closed outline (points (x, y)) the lines flow inside, such as a circle or a polygon: each line \
             takes the widest span of the shape across its height. Replaces the box; valign 'center' centers \
             the text in the shape, fit 'box' sizes it to fill the shape.",
    ),
];

/// Parameters painting glyphs.
const PAINT: [ParamSpec; 7] = [
    ParamSpec::color("fill", "black")
        .doc("Letter color; None for outlines only. On a canvas (p.text) the default is the canvas fill()."),
    ParamSpec::color("stroke", "black").optional().doc(
        "Outline color; None for no outline. On a plain layer the default is no outline. On a canvas (p.text) \
         the default is the canvas stroke, but only once the program has called stroke(): unlike p5, the \
         untouched default stroke does not outline text.",
    ),
    ParamSpec::length("stroke_weight", 1.0).range(0.0, 1e6).sweep(0.0, 8.0).doc("Outline width in document units."),
    ParamSpec::choice("stroke_join", &["round", "miter", "bevel"], "round").doc("How outline corners are drawn."),
    ParamSpec::bool("stroke_behind", false)
        .doc("Draw the outline under the letters, so only its outer half shows (poster style)."),
    ParamSpec::new("transform", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::None)
        .doc("Affine transform [a, b, c, d, e, f] applied to the text (x' = a x + c y + e, y' = b x + d y + f)."),
    ParamSpec::bool("svg", false).doc(
        "Return the letters as SVG path data instead of drawing: {'fill': the outlines (nonzero), 'stroke': the \
             merged outline without the overlaps inside letters, for stroking} in document units.",
    ),
];

/// Joins parameter lists into one array at compile time.
const fn join<const N: usize>(parts: &[&[ParamSpec]]) -> [ParamSpec; N] {
    let mut out = [ParamSpec::bool("_", false); N];
    let mut k = 0;
    let mut i = 0;
    while i < parts.len() {
        let mut j = 0;
        while j < parts[i].len() {
            out[k] = parts[i][j];
            k += 1;
            j += 1;
        }
        i += 1;
    }
    assert!(k == N, "parameter count");
    out
}

const TEXT_ARG: [ParamSpec; 1] = [ParamSpec::str("text", "").required().doc("The text; line feeds start new lines.")];
const TEXT_PARAMS: [ParamSpec; 28] = join(&[&TEXT_ARG, &LAYOUT, &STYLE, &PAINT]);

// ---------------------------------------------------------------------------
// Reading parameters

/// A number, or `default` when the argument is None (an explicit None means "the
/// default" for every text parameter).
fn num(p: &Params, name: &str, default: f64) -> f64 {
    p.get(name).as_f64().unwrap_or(default)
}

/// A choice or text, or `default` when None.
fn text_arg<'a>(p: &'a Params, name: &str, default: &'a str) -> &'a str {
    match p.get(name) {
        Value::Str(v) => v,
        _ => default,
    }
}

/// A flag, or `default` when None.
fn flag(p: &Params, name: &str, default: bool) -> bool {
    match p.get(name) {
        Value::Bool(v) => *v,
        _ => default,
    }
}

/// A font chosen by name or object, with its weight and style.
#[derive(Clone)]
pub struct FontRef {
    /// The face.
    pub face: Arc<Face>,
    /// Weight.
    pub weight: f32,
    /// Italic asked for.
    pub italic: bool,
    /// Axis values.
    pub axes: Vec<(String, f32)>,
}

fn read_axes(v: &Value) -> Result<Vec<(String, f32)>> {
    match v {
        Value::None => Ok(Vec::new()),
        Value::Dict(items) => items
            .iter()
            .map(|(k, v)| {
                let x = v.as_f64().ok_or_else(|| Error::type_(format!("axes: '{k}' needs a number")))?;
                if k.len() > 4 || k.is_empty() {
                    return Err(Error::value(format!(
                        "axes: '{k}' is not a four-letter axis tag like 'wght' or 'opsz'"
                    )));
                }
                Ok((k.clone(), x as f32))
            })
            .collect(),
        Value::Str(s) => s
            .split([',', ' '])
            .filter(|t| !t.is_empty())
            .map(|t| {
                let (k, v) =
                    t.split_once('=').ok_or_else(|| Error::value(format!("axes: write '{t}' as tag=value")))?;
                let x: f32 = v.parse().map_err(|_| Error::value(format!("axes: '{v}' is not a number")))?;
                Ok((k.to_string(), x))
            })
            .collect(),
        v => Err(Error::type_(format!("axes expects a dict like {{'wght': 650}}, got {}", v.type_name()))),
    }
}

fn font_ref_of(obj: &Object) -> Result<FontRef> {
    if obj.type_name != "font" {
        return Err(Error::type_(format!("font expects a family name or a Font, got a {}", obj.type_name)));
    }
    obj.with::<FontRef, _>(|f| f.clone())
}

/// The font a call asks for.
fn read_font(p: &Params) -> Result<FontRef> {
    let weight = p.get("weight").as_f64().map(|w| w as f32);
    let italic = match p.get("style") {
        Value::Str(s) => Some(s == "italic"),
        _ => None,
    };
    let mut axes = read_axes(p.get("axes"))?;
    match p.get("font") {
        Value::Object(o) => {
            let mut f = font_ref_of(o)?;
            if let Some(w) = weight {
                f.weight = w;
            }
            if let Some(i) = italic {
                if i != f.italic {
                    let face = book().find(&f.face.family, f.weight, i)?;
                    f.face = face;
                    f.italic = i;
                }
            }
            let mut all = f.axes.clone();
            all.retain(|(t, _)| !axes.iter().any(|(u, _)| u == t));
            all.append(&mut axes);
            f.axes = all;
            Ok(f)
        }
        Value::Str(name) => {
            let w = weight.unwrap_or(400.0);
            let i = italic.unwrap_or(false);
            Ok(FontRef { face: book().find(name, w, i)?, weight: w, italic: i, axes })
        }
        Value::None => {
            let w = weight.unwrap_or(400.0);
            let i = italic.unwrap_or(false);
            Ok(FontRef { face: book().find("sans", w, i)?, weight: w, italic: i, axes })
        }
        v => Err(Error::type_(format!("font expects a family name or a Font, got {}", v.type_name()))),
    }
}

fn should_suppress_ligatures(tracking: f64, features: &str) -> bool {
    if tracking.abs() < 50.0 {
        return false;
    }
    let low = features.to_ascii_lowercase();
    !["liga", "clig", "dlig", "hlig", "ligature"].iter().any(|k| low.contains(k))
}

fn read_style(p: &Params, ctx: &OpCtx, size: f64) -> Result<ShapeStyle> {
    let f = read_font(p)?;
    let mut st = ShapeStyle::new(f.face.clone());
    st.weight = f.weight;
    st.italic = f.italic;
    st.axes = f.axes;
    st.features = text_arg(p, "features", "").to_string();
    st.language = text_arg(p, "lang", "").to_string();
    st.direction = match text_arg(p, "direction", "auto") {
        "ltr" => BaseDirection::Ltr,
        "rtl" => BaseDirection::Rtl,
        _ => BaseDirection::Auto,
    };
    st.suppress_ligatures = should_suppress_ligatures(num(p, "tracking", 0.0), &st.features);
    // Optical size follows the printed size in points.
    let inch = if ctx.inch > 0.0 { ctx.inch } else { 96.0 };
    st.optical_size = Some((size * 72.0 / inch) as f32);
    Ok(st)
}

fn opt_len(p: &Params, name: &str) -> Option<f64> {
    p.get(name).as_f64().filter(|v| *v > 0.0)
}

/// The `leading` argument in document units for text of `size`: a length (a number or
/// a string with units) or a proportion of the size (`"1.1em"`, `"110%"`). None when
/// not given (the layout default).
fn read_leading(p: &Params, size: f64) -> Result<Option<f64>> {
    let bad = |what: String| Error::value(format!("leading: {what}"));
    let v = match p.get("leading") {
        Value::None => return Ok(None),
        Value::Str(s) => {
            let t = s.trim();
            let rel = |num: &str, k: f64| -> Result<f64> {
                num.trim().parse::<f64>().map(|x| x * k * size).map_err(|_| {
                    bad(format!("'{s}' is not a leading; use a length such as 14 or '5mm', or '1.2em' / '120%'"))
                })
            };
            if let Some(num) = t.strip_suffix("em") {
                rel(num, 1.0)?
            } else if let Some(num) = t.strip_suffix('%') {
                rel(num, 0.01)?
            } else {
                let env = Env { inch: p.inch(), density: p.density(), ..Env::default() };
                doodla_core::op::parse_length(t, &env).map_err(bad)?
            }
        }
        v => v
            .as_f64()
            .ok_or_else(|| Error::type_(format!("leading expects a length or '1.2em', got {}", v.type_name())))?,
    };
    if !v.is_finite() || !(0.0..=1e6).contains(&v) {
        return Err(bad(format!("must be between 0 and 1000000, got {v}")));
    }
    Ok((v > 0.0).then_some(v))
}

fn read_layout(p: &Params) -> Result<(LayoutOpts, Fit)> {
    let size = num(p, "font_size", 12.0);
    let opts = LayoutOpts {
        size,
        x: num(p, "x", 0.0),
        y: num(p, "y", 0.0),
        width: opt_len(p, "width"),
        height: opt_len(p, "height"),
        align: match text_arg(p, "align", "left") {
            "center" => HAlign::Center,
            "right" => HAlign::Right,
            "justify" => HAlign::Justify,
            _ => HAlign::Left,
        },
        valign: match text_arg(p, "valign", "baseline") {
            "top" => VAlign::Top,
            "center" => VAlign::Center,
            "bottom" => VAlign::Bottom,
            _ => VAlign::Baseline,
        },
        leading: read_leading(p, size)?,
        tracking: num(p, "tracking", 0.0),
        wrap: match text_arg(p, "wrap", "word") {
            "char" => Wrap::Char,
            "none" => Wrap::None,
            _ => Wrap::Word,
        },
        hyphenate: match text_arg(p, "hyphenate", "auto") {
            "on" => Hyphenate::On,
            "off" => Hyphenate::Off,
            _ => Hyphenate::Auto,
        },
    };
    let fit = match text_arg(p, "fit", "none") {
        "width" => Fit::Width,
        "box" => Fit::Box,
        "shrink" => Fit::Shrink,
        _ => Fit::None,
    };
    Ok((opts, fit))
}

fn read_transform(p: &Params) -> Result<doodla_vector::Affine> {
    let d = match p.get("transform") {
        Value::None => return Ok(doodla_vector::Affine::IDENTITY),
        Value::Array(a) if a.data.len() == 6 => {
            let mut d = [0.0; 6];
            for (o, v) in d.iter_mut().zip(&a.data) {
                *o = *v as f64;
            }
            d
        }
        Value::List(items) if items.len() == 6 => {
            let mut d = [0.0; 6];
            for (o, v) in d.iter_mut().zip(items) {
                *o = v.as_f64().ok_or_else(|| Error::type_("transform needs six numbers"))?;
            }
            d
        }
        v => {
            return Err(Error::type_(format!(
                "transform expects six numbers [a, b, c, d, e, f], got {}",
                v.type_name()
            )));
        }
    };
    if d.iter().any(|v| !v.is_finite()) {
        return Err(Error::value("transform needs six finite numbers"));
    }
    Ok(doodla_vector::Affine::new(d))
}

/// The closed outline text flows inside, if given.
fn read_inside(p: &Params) -> Result<Option<Vec<[f64; 2]>>> {
    match p.get("inside") {
        Value::None => Ok(None),
        Value::Points(v) if v.len() >= 3 => Ok(Some(v.clone())),
        Value::Points(_) => Err(Error::value("inside needs at least three points (x, y) of a closed outline")),
        v => Err(Error::type_(format!("inside expects a list of (x, y) points, got {}", v.type_name()))),
    }
}

/// Shapes and lays out the text a call describes.
fn read_text(ctx: &OpCtx, p: &Params) -> Result<(Arc<Shaped>, Layout)> {
    let (opts, fit) = read_layout(p)?;
    let inside = read_inside(p)?;
    let text = text_arg(p, "text", "");
    let mut style = read_style(p, ctx, opts.size)?;
    let mut shaped = shape_cached(text, &style)?;
    let mut lay = layout_fit_in(&shaped, &opts, fit, inside.as_deref());
    if fit != Fit::None && !style.axes.iter().any(|(t, _)| t == "opsz") {
        if let Some(opsz) = style.face.axis("opsz") {
            // The optical size follows the fitted size; fitting again with the new
            // shapes moves the size a little, so repeat until the two agree.
            let inch = if ctx.inch > 0.0 { ctx.inch } else { 96.0 };
            for _ in 0..4 {
                let old_pt = style.optical_size.unwrap_or(opsz.default).clamp(opsz.min, opsz.max);
                let new_pt = ((lay.size * 72.0 / inch) as f32).clamp(opsz.min, opsz.max);
                if (new_pt - old_pt).abs() <= 0.05 {
                    break;
                }
                style.optical_size = Some(new_pt);
                shaped = shape_cached(text, &style)?;
                lay = layout_fit_in(&shaped, &opts, fit, inside.as_deref());
            }
        }
    }
    Ok((shaped, lay))
}

/// Our path as a kurbo path for the vector crate.
pub fn to_bez(path: &Path) -> doodla_vector::BezPath {
    use crate::outline::Cmd;
    use doodla_vector::Point;
    let mut b = doodla_vector::BezPath::new();
    let pt = |p: [f64; 2]| Point::new(p[0], p[1]);
    for c in &path.cmds {
        match *c {
            Cmd::Move(p) => b.move_to(pt(p)),
            Cmd::Line(p) => b.line_to(pt(p)),
            Cmd::Quad(a, p) => b.quad_to(pt(a), pt(p)),
            Cmd::Cubic(a, c2, p) => b.curve_to(pt(a), pt(c2), pt(p)),
            Cmd::Close => b.close_path(),
        }
    }
    b
}

/// A contour: closed polygon points.
type Contour = Vec<[f64; 2]>;

/// A glyph's outline cache key `(inst, gid)` and its placement `[x, y, size, slant]`.
type GlyphKey = ((u16, u32), [f64; 4]);

/// Placed glyphs ready to paint: each glyph's contours in document units, and for
/// each glyph the cache key and placement of its outline in ems, so its merged
/// outline can come from a per-glyph cache.
struct GlyphShapes<'a> {
    glyphs: Vec<Vec<Contour>>,
    /// `(inst, gid)` and `[x, y, size, slant]` per glyph, when placed by a plain
    /// translation and scale (not on a path).
    keys: Vec<Option<GlyphKey>>,
    /// Flattened outlines in ems.
    flat: HashMap<(u16, u32), Arc<Vec<Contour>>>,
    /// Font instances and flattening tolerance for process-wide merged-loop caching.
    insts: &'a [crate::shape::FontInst],
    tol_em: f64,
}

impl<'a> GlyphShapes<'a> {
    /// Glyphs of a block layout, flattened to `tol_em`.
    fn of_layout(shaped: &'a Shaped, lay: &Layout, cache: &mut OutlineCache, tol_em: f64) -> Self {
        let s = lay.size;
        let mut flat: HashMap<(u16, u32), Arc<Vec<Contour>>> = HashMap::new();
        let mut glyphs = Vec::with_capacity(lay.glyphs.len());
        let mut keys = Vec::with_capacity(lay.glyphs.len());
        for g in &lay.glyphs {
            let key = (g.inst, g.gid);
            let contours =
                flat.entry(key).or_insert_with(|| cached_flat_em(&shaped.insts, g.inst, g.gid, tol_em, cache)).clone();
            let k = if shaped.insts[g.inst as usize].synth_italic { crate::outline::SYNTH_SLANT } else { 0.0 };
            let place = [g.x, g.y, s, k];
            glyphs.push(contours.iter().map(|c| c.iter().map(|&q| map_em(q, place)).collect()).collect());
            keys.push(Some((key, place)));
        }
        Self { glyphs, keys, flat, insts: &shaped.insts, tol_em }
    }

    /// Glyphs already placed (on a path).
    fn placed(glyphs: Vec<Vec<Contour>>) -> Self {
        let keys = vec![None; glyphs.len()];
        Self { glyphs, keys, flat: HashMap::new(), insts: &[], tol_em: 0.0 }
    }

    /// Every contour, for filling.
    fn fill_contours(&self) -> impl Iterator<Item = &Contour> {
        self.glyphs.iter().flatten()
    }

    /// The merged outlines of all glyphs, for stroking.
    fn stroke_loops(&self) -> Vec<Loop> {
        let mut merged: HashMap<(u16, u32), Arc<Vec<Loop>>> = HashMap::new();
        let mut alone = |i: usize| -> Vec<Loop> {
            match self.keys[i] {
                Some((key, place)) => {
                    let em = merged
                        .entry(key)
                        .or_insert_with(|| {
                            let c = self.flat.get(&key).map(|v| v.as_slice()).unwrap_or(&[]);
                            if let Some(fi) = self.insts.get(key.0 as usize) {
                                cached_merged_em(fi, key.1, self.tol_em, c)
                            } else {
                                Arc::new(merge_contours(c))
                            }
                        })
                        .clone();
                    em.iter().map(|(pts, closed)| (pts.iter().map(|&q| map_em(q, place)).collect(), *closed)).collect()
                }
                None => merge_contours(&self.glyphs[i]),
            }
        };
        merge_glyphs(&self.glyphs, &mut alone)
    }
}

/// A point of an outline in ems (y up) placed at `[x, y, size, slant]`.
#[inline]
fn map_em(q: [f64; 2], place: [f64; 4]) -> [f64; 2] {
    let [x, y, s, k] = place;
    [x + s * (q[0] + k * q[1]), y - s * q[1]]
}

fn to_polylines<'a>(contours: impl Iterator<Item = &'a Contour>) -> Vec<doodla_vector::Polyline> {
    use doodla_vector::Point;
    contours
        .filter(|c| c.len() >= 2)
        .map(|c| doodla_vector::Polyline::from_points(c.iter().map(|q| Point::new(q[0], q[1])).collect(), true))
        .collect()
}

/// Paints glyphs as the paint parameters say: fill, and a stroke along the merged
/// outline (so the overlapping contours of variable and script fonts never show).
fn paint_glyphs(layer: &mut Layer, shapes: &GlyphShapes, p: &Params) -> Result<()> {
    use doodla_vector::Point;
    let xf = read_transform(p)?;
    let weight = num(p, "stroke_weight", 1.0);
    let stroke = p.is_set("stroke").then(|| p.color("stroke")).filter(|_| weight > 0.0);
    let style = StrokeStyle {
        width: weight,
        join: Join::parse(text_arg(p, "stroke_join", "round")).unwrap_or(Join::Round),
        ..StrokeStyle::default()
    };
    let behind = flag(p, "stroke_behind", false);
    let stroke_lines = || -> Vec<doodla_vector::Polyline> {
        shapes
            .stroke_loops()
            .into_iter()
            .filter(|(pts, _)| pts.len() >= 2)
            .map(|(pts, closed)| {
                crate::raster_cache::polyline_with_corners(pts.iter().map(|q| Point::new(q[0], q[1])).collect(), closed)
            })
            .collect()
    };
    let lines = stroke.map(|_| stroke_lines());
    if let (Some(c), true, Some(lines)) = (stroke, behind, lines.as_ref()) {
        doodla_vector::stroke_polylines(layer, lines, &Paint::solid(c), &style, xf);
    }
    if p.is_set("fill") {
        let polys = to_polylines(shapes.fill_contours());
        doodla_vector::fill_polylines(layer, &polys, &Paint::solid(p.color("fill")), xf, FillRule::NonZero);
    }
    if let (Some(c), false, Some(lines)) = (stroke, behind, lines.as_ref()) {
        doodla_vector::stroke_polylines(layer, lines, &Paint::solid(c), &style, xf);
    }
    Ok(())
}

/// Appends `v` with three decimals (enough for any print density) without the
/// cost of float formatting.
fn push_num(out: &mut String, v: f64) {
    use std::fmt::Write;
    let k = (v * 1000.0).round();
    if !k.is_finite() || k.abs() > 9.0e15 {
        let _ = write!(out, "{v}");
        return;
    }
    let k = k as i64;
    if k < 0 {
        out.push('-');
    }
    let a = k.unsigned_abs();
    let _ = write!(out, "{}", a / 1000);
    let frac = a % 1000;
    if frac != 0 {
        let _ = write!(out, ".{:03}", frac);
        while out.ends_with('0') {
            out.pop();
        }
    }
}

/// SVG path data for polylines (`closed` adds `Z`), with `xf` applied.
fn svg_of<'a>(lines: impl Iterator<Item = (&'a Contour, bool)>, xf: doodla_vector::Affine) -> String {
    let mut out = String::new();
    let [a, b, c, d, e, f] = xf.as_coeffs();
    let identity = xf == doodla_vector::Affine::IDENTITY;
    for (pts, closed) in lines {
        if pts.len() < 2 {
            continue;
        }
        for (i, q) in pts.iter().enumerate() {
            let (x, y) = if identity { (q[0], q[1]) } else { (a * q[0] + c * q[1] + e, b * q[0] + d * q[1] + f) };
            out.push(if i == 0 { 'M' } else { 'L' });
            push_num(&mut out, x);
            out.push(' ');
            push_num(&mut out, y);
        }
        if closed {
            out.push('Z');
        }
    }
    out
}

/// The `svg=True` answer: fill outlines, and the merged stroke outline when a
/// stroke is set.
fn svg_dict(shapes: &GlyphShapes, p: &Params) -> Result<Value> {
    let xf = read_transform(p)?;
    let fill = svg_of(shapes.fill_contours().map(|c| (c, true)), xf);
    let stroke = if p.is_set("stroke") {
        let loops = shapes.stroke_loops();
        Value::Str(svg_of(loops.iter().map(|(pts, closed)| (pts, *closed)), xf))
    } else {
        Value::None
    };
    Ok(Value::Dict(vec![("fill".into(), Value::Str(fill)), ("stroke".into(), stroke)]))
}

// ---------------------------------------------------------------------------
// text

/// Draws text.
pub const TEXT: OpSpec = OpSpec {
    name: "text",
    family: "text",
    kind: OpKind::Filter,
    doc: "Draws text with real shaping (kerning, ligatures, any script, right to left). With width (and height) \
          the text wraps in a box, with inside= it flows inside a shape; align, valign, leading, tracking and fit \
          control the block.",
    params: &TEXT_PARAMS,
    run: run_text,
};

/// Flattening tolerance in ems for drawing `lay` into `layer` through `xf`: a small
/// fraction of a pixel.
fn tol_em_for(layer: &Layer, xf: doodla_vector::Affine, size: f64, px: f64) -> f64 {
    let scale = doodla_vector::max_scale(doodla_vector::doc_to_pixels(layer) * xf) * size;
    px / scale.max(1e-9)
}

fn run_text(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (shaped, lay) = read_text(ctx, p)?;
    let layer = ctx.layer()?;
    let xf = read_transform(p)?;
    let svg = flag(p, "svg", false);
    if !svg {
        let weight = num(p, "stroke_weight", 1.0);
        let fill = p.is_set("fill").then(|| p.color("fill"));
        let join = Join::parse(text_arg(p, "stroke_join", "round")).unwrap_or(Join::Round);
        let stroke = p.is_set("stroke").then(|| p.color("stroke")).filter(|_| weight > 0.0).map(|c| (c, weight, join));
        let behind = flag(p, "stroke_behind", false);
        if crate::raster_cache::try_paint_cached(layer, &shaped, &lay, xf, fill, stroke, behind) {
            return Ok(Value::None);
        }
    }
    let mut cache = OutlineCache::default();
    let tol_em = tol_em_for(layer, xf, lay.size, if svg { 0.02 } else { 0.05 });
    let shapes = GlyphShapes::of_layout(&shaped, &lay, &mut cache, tol_em);
    if svg {
        return svg_dict(&shapes, p);
    }
    paint_glyphs(layer, &shapes, p)?;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// text_on_path and text_on_circle

const ON_PATH_HEAD: [ParamSpec; 3] = [
    ParamSpec::str("text", "").required().doc("The text; line feeds start further lines below the path."),
    ParamSpec::new("path", doodla_core::op::ParamKind::Points, doodla_core::op::DefaultValue::Required)
        .doc("Points (x, y) the baseline follows, in order; dense points give smooth curves."),
    ParamSpec::bool("closed", false).doc("Join the last point back to the first (a loop)."),
];
const ON_PATH_ALL: [ParamSpec; 24] = join(&[&ON_PATH_HEAD, &ON_PATH_PARAMS, &STYLE, &PAINT]);
const ON_PATH_PARAMS: [ParamSpec; 5] = [
    ParamSpec::choice("align", &["start", "center", "end", "stretch"], "start")
        .doc("Where each line sits along the path; 'stretch' spaces the letters to fill it."),
    ParamSpec::length("offset", 0.0).doc("Shift along the path in document units."),
    ParamSpec::length("shift", 0.0)
        .doc("Lift the baseline off the path toward the letter tops (negative moves it below)."),
    ParamSpec::bool("warp", false).doc("Bend each letter along the curve instead of turning it as a rigid piece."),
    ParamSpec::new("leading", ParamKind::Any, DefaultValue::None).doc(
        "Distance between the parallel curves of further lines: a length, or '1.1em' / '110%' of the size \
         (default 1.25 x size).",
    ),
];

/// Draws text along a path.
pub const TEXT_ON_PATH: OpSpec = OpSpec {
    name: "text_on_path",
    family: "text",
    kind: OpKind::Filter,
    doc: "Draws text along a path given as points. Letters stand on the path, upright toward the left of the \
          direction of travel; each further line (after a line feed) follows the parallel curve one leading below.",
    params: &ON_PATH_ALL,
    run: run_text_on_path,
};

const CIRCLE_HEAD: [ParamSpec; 17] = [
    ParamSpec::str("text", "").required().doc("The text; line feeds start further rings below the first."),
    ParamSpec::point("center").geo(doodla_core::op::Geo::None).doc("Circle center (x, y); default (0, 0)."),
    ParamSpec::length("radius", 100.0).range(0.0, 1e9).sweep(20.0, 400.0).doc("Radius of the baseline."),
    ParamSpec::angle("angle", -PI / 2.0)
        .doc("Where the text is centered: radians or '90deg', 0 at the right, -90deg at the top, 90deg at the bottom."),
    ParamSpec::choice("direction", &["clockwise", "counterclockwise"], "clockwise")
        .doc("Which way the text runs around the circle."),
    ParamSpec::bool("stretch", false).doc("Space the letters to go all the way around."),
    ParamSpec::length("shift", 0.0).doc("Lift the baseline off the circle toward the letter tops."),
    ParamSpec::bool("warp", false).doc("Bend each letter along the circle instead of turning it rigidly."),
    ParamSpec::new("leading", ParamKind::Any, DefaultValue::None).doc(
        "Distance between the rings of further lines: a length, or '1.1em' / '110%' of the size (default 1.25 x size).",
    ),
    // Shaping parameters (direction here is the circle's, so text direction is fixed to auto).
    ParamSpec::new("font", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::Str("sans"))
        .doc("Font family name, generic name, or a Font."),
    ParamSpec::length("font_size", 12.0).range(0.0, 1e6).sweep(6.0, 120.0).doc("Font size in document units."),
    ParamSpec::float("weight", 400.0).optional().range(1.0, 1000.0).doc("Weight 100..900."),
    ParamSpec::choice("style", &["normal", "italic"], "normal").optional().doc("'italic' for the italic."),
    ParamSpec::str("features", "").doc("OpenType features, as for text()."),
    ParamSpec::new("axes", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::None)
        .doc("Variable font axis values."),
    ParamSpec::float("tracking", 0.0).range(-500.0, 5000.0).sweep(0.0, 400.0).doc("Letter spacing in 1/1000 em."),
    ParamSpec::str("lang", "").doc("Language tag such as 'en', 'ja', 'zh-Hant' (see text)."),
];
const CIRCLE_ALL: [ParamSpec; 24] = join(&[&CIRCLE_HEAD, &PAINT]);

/// Draws text around a circle.
pub const TEXT_ON_CIRCLE: OpSpec = OpSpec {
    name: "text_on_circle",
    family: "text",
    kind: OpKind::Filter,
    doc: "Draws text around a circle, centered at an angle. Clockwise text reads over the top with letters \
          pointing out; counterclockwise reads along the bottom with letters pointing in. Further lines (after a \
          line feed) sit on rings one leading below.",
    params: &CIRCLE_ALL,
    run: run_text_on_circle,
};

/// Shapes the text of an on-path op and lays it out unwrapped, one line per line feed.
fn path_lines(ctx: &OpCtx, p: &Params, text_dir: &str) -> Result<(Arc<Shaped>, Layout)> {
    let size = num(p, "font_size", 12.0);
    let mut style = read_style_partial(p, ctx, size)?;
    style.direction = match text_dir {
        "rtl" => BaseDirection::Rtl,
        "ltr" => BaseDirection::Ltr,
        _ => BaseDirection::Auto,
    };
    let shaped = shape_cached(text_arg(p, "text", ""), &style)?;
    let opts = LayoutOpts {
        size,
        tracking: num(p, "tracking", 0.0),
        leading: read_leading(p, size)?,
        wrap: Wrap::None,
        ..LayoutOpts::default()
    };
    let lay = crate::layout::layout(&shaped, &opts);
    Ok((shaped, lay))
}

/// Like `read_style` for ops without `direction` among their shaping params.
fn read_style_partial(p: &Params, ctx: &OpCtx, size: f64) -> Result<ShapeStyle> {
    let f = read_font(p)?;
    let mut st = ShapeStyle::new(f.face.clone());
    st.weight = f.weight;
    st.italic = f.italic;
    st.axes = f.axes;
    st.features = text_arg(p, "features", "").to_string();
    st.language = text_arg(p, "lang", "").to_string();
    st.suppress_ligatures = should_suppress_ligatures(num(p, "tracking", 0.0), &st.features);
    let inch = if ctx.inch > 0.0 { ctx.inch } else { 96.0 };
    st.optical_size = Some((size * 72.0 / inch) as f32);
    Ok(st)
}

/// Draws (or, with `svg=True`, returns) glyphs placed on a path.
fn finish_on_path(ctx: &mut OpCtx, p: &Params, placed: Vec<Vec<Contour>>) -> Result<Value> {
    let shapes = GlyphShapes::placed(placed);
    if flag(p, "svg", false) {
        return svg_dict(&shapes, p);
    }
    paint_glyphs(ctx.layer()?, &shapes, p)?;
    Ok(Value::None)
}

fn on_path_tolerance(ctx: &mut OpCtx, p: &Params) -> Result<f64> {
    let xf = read_transform(p)?;
    let layer = ctx.layer()?;
    let scale = doodla_vector::max_scale(doodla_vector::doc_to_pixels(layer) * xf);
    let px = if flag(p, "svg", false) { 0.02 } else { 0.05 };
    Ok(px / scale.max(1e-9))
}

fn run_text_on_path(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (shaped, lay) = path_lines(ctx, p, text_arg(p, "direction", "auto"))?;
    let pts = match p.get("path") {
        Value::Points(v) => v.clone(),
        _ => return Err(Error::type_("text_on_path: path needs a list of (x, y) points")),
    };
    if pts.len() < 2 {
        return Err(Error::value("text_on_path: path needs at least two points"));
    }
    let line = Polyline::new(&pts, flag(p, "closed", false));
    let opts = OnPathOpts {
        align: match text_arg(p, "align", "start") {
            "center" => PathAlign::Center,
            "end" => PathAlign::End,
            "stretch" => PathAlign::Stretch,
            _ => PathAlign::Start,
        },
        offset: num(p, "offset", 0.0),
        baseline_shift: num(p, "shift", 0.0),
        warp: flag(p, "warp", false),
        tolerance: on_path_tolerance(ctx, p)?,
    };
    let mut cache = OutlineCache::default();
    let (placed, _) = text_on_path(&shaped, &lay, &line, &opts, &mut cache);
    finish_on_path(ctx, p, placed)
}

fn run_text_on_circle(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (shaped, lay) = path_lines(ctx, p, "auto")?;
    let [cx, cy] = p.point_doc("center").unwrap_or([0.0, 0.0]);
    let (r, a) = (num(p, "radius", 100.0), num(p, "angle", -PI / 2.0));
    let cw = text_arg(p, "direction", "clockwise") != "counterclockwise";
    // Start opposite the center angle so the middle of the loop is at `angle`.
    let start = if cw { a - PI } else { a + PI };
    let circle = CirclePath { cx, cy, r, start, clockwise: cw };
    let opts = OnPathOpts {
        align: if flag(p, "stretch", false) { PathAlign::Stretch } else { PathAlign::Center },
        offset: 0.0,
        baseline_shift: num(p, "shift", 0.0),
        warp: flag(p, "warp", false),
        tolerance: on_path_tolerance(ctx, p)?,
    };
    let mut cache = OutlineCache::default();
    let (placed, _) = text_on_circle(&shaped, &lay, circle, &opts, &mut cache);
    finish_on_path(ctx, p, placed)
}

// ---------------------------------------------------------------------------
// text_layout and text_paths

const LAYOUT_TAIL: [ParamSpec; 1] = [ParamSpec::bool("glyphs", true).doc("Include per-glyph positions.")];
const LAYOUT_ALL: [ParamSpec; 22] = join(&[&TEXT_ARG, &LAYOUT, &STYLE, &LAYOUT_TAIL]);

/// Measures text without drawing.
pub const TEXT_LAYOUT: OpSpec = OpSpec {
    name: "text_layout",
    family: "text",
    kind: OpKind::Constructor,
    doc: "Lays out text without drawing and returns its measurements as a dict: 'bounds' [x, y, w, h] of the \
          block (line widths by ascent to descent), 'ink' [x, y, w, h] of the letters' actual ink (None for \
          blank text), 'font_size' (the size used, after fit=), 'leading', 'ascent', 'descent', 'overflow' (True \
          when text did not fit the box), 'lines' (each a dict: text, x, baseline, width, top, bottom, \
          hyphenated) and, unless glyphs=False, 'glyphs' (each: text, index, x, y, advance, line, font, and \
          missing, True when no loaded font has the character). Example: \
          `r = dd.text_layout('Hello', 10, 40, font_size=24); r['ink']`.",
    params: &LAYOUT_ALL,
    run: run_text_layout,
};

fn rect(r: (f64, f64, f64, f64)) -> Value {
    Value::List(vec![Value::Float(r.0), Value::Float(r.1), Value::Float(r.2), Value::Float(r.3)])
}

/// The text each glyph shows: from its cluster to the next cluster boundary.
fn cluster_texts(shaped: &Shaped, lay: &Layout) -> Vec<(usize, usize)> {
    let mut starts: Vec<u32> = shaped.glyphs.iter().map(|g| g.cluster).collect();
    for para in &shaped.paragraphs {
        starts.push(para.text.end as u32);
    }
    starts.sort_unstable();
    starts.dedup();
    lay.glyphs
        .iter()
        .map(|g| {
            let a = g.cluster as usize;
            let i = starts.partition_point(|&s| s as usize <= a);
            let b = starts.get(i).map(|&s| s as usize).unwrap_or(shaped.text.len()).min(shaped.text.len());
            (a, b.max(a))
        })
        .collect()
}

fn layout_dict(shaped: &Shaped, lay: &Layout, glyphs: bool, ink: Option<(f64, f64, f64, f64)>) -> Value {
    // Character index of a byte offset (`char_starts` is sorted).
    let char_index = |byte: usize| shaped.char_starts.partition_point(|&b| b < byte) as i64;
    let lines: Vec<Value> = lay
        .lines
        .iter()
        .map(|l| {
            Value::Dict(vec![
                ("text".into(), Value::Str(shaped.text[l.text.clone()].to_string())),
                ("x".into(), Value::Float(l.x)),
                ("baseline".into(), Value::Float(l.baseline)),
                ("width".into(), Value::Float(l.width)),
                ("top".into(), Value::Float(l.baseline - lay.ascent)),
                ("bottom".into(), Value::Float(l.baseline + lay.descent)),
                ("hyphenated".into(), Value::Bool(l.hyphenated)),
            ])
        })
        .collect();
    let mut d = vec![
        ("font_size".into(), Value::Float(lay.size)),
        ("leading".into(), Value::Float(lay.leading)),
        ("ascent".into(), Value::Float(lay.ascent)),
        ("descent".into(), Value::Float(lay.descent)),
        ("bounds".into(), rect(lay.bounds)),
        ("ink".into(), ink.map(rect).unwrap_or(Value::None)),
        ("overflow".into(), Value::Bool(lay.overflow)),
        ("lines".into(), Value::List(lines)),
    ];
    if glyphs {
        let texts = cluster_texts(shaped, lay);
        let gl: Vec<Value> = lay
            .glyphs
            .iter()
            .zip(&texts)
            .map(|(g, &(a, b))| {
                let fi = &shaped.insts[g.inst as usize];
                Value::Dict(vec![
                    ("text".into(), Value::Str(shaped.text[a..b].to_string())),
                    ("index".into(), Value::Int(char_index(a))),
                    ("x".into(), Value::Float(g.x)),
                    ("y".into(), Value::Float(g.y)),
                    ("advance".into(), Value::Float(g.advance)),
                    ("line".into(), Value::Int(g.line as i64)),
                    ("font".into(), Value::Str(fi.face.family.clone())),
                    // Glyph 0 is the font's "no glyph" box: no loaded font draws this character.
                    ("missing".into(), Value::Bool(g.gid == 0)),
                ])
            })
            .collect();
        d.push(("glyphs".into(), Value::List(gl)));
    }
    Value::Dict(d)
}

fn run_text_layout(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (shaped, lay) = read_text(ctx, p)?;
    let ink = layout_ink_bounds(&shaped, &lay);
    Ok(layout_dict(&shaped, &lay, flag(p, "glyphs", true), ink))
}

const PATHS_TAIL: [ParamSpec; 2] = [
    ParamSpec::length("tolerance", 0.05).range(1e-6, 1e6).doc("Largest distance from the true curve."),
    ParamSpec::length("spacing", 0.0).optional().range(0.0, 1e6).doc("Distance between evenly spaced points."),
];
const PATHS_ALL: [ParamSpec; 23] = join(&[&TEXT_ARG, &LAYOUT, &STYLE, &PATHS_TAIL]);

/// Text as outlines.
pub const TEXT_PATHS: OpSpec = OpSpec {
    name: "text_paths",
    family: "text",
    kind: OpKind::Constructor,
    doc: "Returns the letter outlines as a dict: 'outlines' (every contour, each an (n, 2) array), 'glyphs' (the \
          same contours grouped by letter: {'text', 'x', 'y', 'contours'}), 'bounds' [x, y, w, h] of the block \
          and 'font_size'. \
          Pass the whole dict to wash(), hatch(), emboss and the stroke ops; loop over r['glyphs'] for single \
          letters. These are hollow outlines: for handwriting or brush lettering use single-stroke \
          vector_text() instead. With spacing, points are evenly spaced along the outlines (for dots, \
          particles and stitching). Example: `r = dd.text_paths('Hi', 10, 40, font_size=30); \
          len(r['glyphs'][0]['contours'])`.",
    params: &PATHS_ALL,
    run: run_text_paths,
};

/// The most points `text_paths(spacing=...)` returns.
const MAX_POINTS: usize = 4_000_000;

fn resample(contour: &[[f64; 2]], spacing: f64) -> Vec<[f64; 2]> {
    let mut out = Vec::new();
    if contour.len() < 2 || spacing <= 0.0 {
        return contour.to_vec();
    }
    let mut carry = 0.0;
    out.push(contour[0]);
    for w in contour.windows(2) {
        let (a, b) = (w[0], w[1]);
        let seg = (b[0] - a[0]).hypot(b[1] - a[1]);
        let mut t = spacing - carry;
        while t <= seg {
            let k = t / seg;
            out.push([a[0] + (b[0] - a[0]) * k, a[1] + (b[1] - a[1]) * k]);
            t += spacing;
        }
        carry = seg - (t - spacing);
    }
    // Drop a last point that nearly repeats the first of a closed contour.
    if out.len() > 2 {
        let (f, l) = (out[0], out[out.len() - 1]);
        if (f[0] - l[0]).hypot(f[1] - l[1]) < spacing * 0.5 {
            out.pop();
        }
    }
    out
}

fn run_text_paths(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (shaped, lay) = read_text(ctx, p)?;
    let mut cache = OutlineCache::default();
    let paths = crate::outline::glyph_paths(&shaped, &lay, &crate::outline::Affine::IDENTITY, &mut cache);
    let tol = num(p, "tolerance", 0.05).max(1e-6);
    let spacing = opt_len(p, "spacing");
    let flat: Vec<Vec<Contour>> = paths.iter().map(|path| path.flatten(tol)).collect();
    if let Some(sp) = spacing {
        let perimeter: f64 = flat
            .iter()
            .flatten()
            .map(|c| c.windows(2).map(|w| (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1])).sum::<f64>())
            .sum();
        ctx.check_count_f64("points at this spacing (use a larger spacing)", (perimeter / sp).ceil(), MAX_POINTS)?;
    }
    let texts = cluster_texts(&shaped, &lay);
    let glyphs: Vec<Value> = flat
        .into_iter()
        .zip(&lay.glyphs)
        .zip(&texts)
        .map(|((flat, g), &(a, b))| {
            let contours: Vec<Value> = flat
                .into_iter()
                .map(|c| {
                    let c = match spacing {
                        Some(s) => resample(&c, s),
                        None => {
                            let mut c = c;
                            if c.len() > 2 && c.first() == c.last() {
                                c.pop();
                            }
                            c
                        }
                    };
                    Value::Array(Array {
                        shape: vec![c.len(), 2],
                        data: c.iter().flat_map(|q| [q[0] as f32, q[1] as f32]).collect(),
                    })
                })
                .collect();
            Value::Dict(vec![
                ("text".into(), Value::Str(shaped.text[a..b].to_string())),
                ("x".into(), Value::Float(g.x)),
                ("y".into(), Value::Float(g.y)),
                ("contours".into(), Value::List(contours)),
            ])
        })
        .collect();
    // Every contour in one list (the outlines to draw or follow), with the same contours
    // grouped by letter under 'glyphs'.
    let outlines: Vec<Value> = glyphs
        .iter()
        .filter_map(|g| match g {
            Value::Dict(items) => items.iter().find(|(k, _)| k == "contours").map(|(_, v)| v.clone()),
            _ => None,
        })
        .flat_map(|v| match v {
            Value::List(cs) => cs,
            _ => Vec::new(),
        })
        .collect();
    Ok(Value::Dict(vec![
        ("outlines".into(), Value::List(outlines)),
        ("glyphs".into(), Value::List(glyphs)),
        ("bounds".into(), rect(lay.bounds)),
        ("font_size".into(), Value::Float(lay.size)),
    ]))
}

// ---------------------------------------------------------------------------
// text_field

const FIELD_TAIL: [ParamSpec; 3] = [
    ParamSpec::choice("kind", &["coverage", "distance", "bevel", "halo"], "coverage").doc("What the field holds."),
    ParamSpec::length("spread", 4.0).range(0.0, 1e6).sweep(0.5, 20.0).doc("Width of the bevel or halo ramp."),
    ParamSpec::new("transform", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::None)
        .doc("Affine transform [a, b, c, d, e, f] applied to the text."),
];
const FIELD_ALL: [ParamSpec; 24] = join(&[&TEXT_ARG, &LAYOUT, &STYLE, &FIELD_TAIL]);

/// Text as a field.
pub const TEXT_FIELD: OpSpec = OpSpec {
    name: "text_field",
    family: "text",
    kind: OpKind::Field,
    doc: "Text as a Field on the canvas grid, to emboss, foil, print, ink or mask with: 'coverage' (0..1 ink), \
          'distance' (signed distance in document units, negative inside the letters), 'bevel' (0 at the \
          edge rising to 1 at spread inside) or 'halo' (1 at the edge falling to 0 at spread outside). Called \
          without y, the text starts at the top of the grid (valign='top'); with y it sits on that baseline.",
    params: &FIELD_ALL,
    run: run_text_field,
};

fn run_text_field(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (shaped, lay) = read_text(ctx, p)?;
    let mut cache = OutlineCache::default();
    let xf = read_transform(p)?;
    let (w, h) = ctx.grid();
    let kind = text_arg(p, "kind", "coverage");
    if kind == "coverage" {
        let path = text_path(&shaped, &lay, &crate::outline::Affine::IDENTITY, &mut cache);
        let f: Field = doodla_vector::coverage_on(&to_bez(&path), xf, FillRule::NonZero, w, h, ctx.extent);
        return Ok(Value::Field(Arc::new(f)));
    }
    let to_px = doodla_vector::Affine::scale_non_uniform(
        w as f64 / ctx.extent.w.max(1e-12),
        h as f64 / ctx.extent.h.max(1e-12),
    ) * doodla_vector::Affine::translate((-ctx.extent.x, -ctx.extent.y))
        * xf;
    let px_scale = doodla_vector::max_scale(to_px) * lay.size;
    let tol_em = 0.015 / px_scale.max(1e-9);
    let [a, b, c, d, e, f_t] = to_px.as_coeffs();
    let px_contours = glyph_px_contours(&shaped, &lay, &mut cache, tol_em, [a, b, c, d, e, f_t]);
    let px_per_unit = w as f64 / ctx.extent.w.max(1e-12);
    let to_doc = (1.0 / px_per_unit) as f32;
    let spread = (num(p, "spread", 4.0) as f32).max(1e-6);
    let max_dist = match kind {
        "distance" => None,
        _ => Some(spread * (px_per_unit as f32) + 1.0),
    };
    let sd = signed_distance_from_contours(&px_contours, w, h, max_dist);
    let mut field = Field::new(w, h, ctx.extent);
    field.data = match kind {
        "distance" => sd.iter().map(|d| d * to_doc).collect(),
        "bevel" => sd.iter().map(|d| (-d * to_doc / spread).clamp(0.0, 1.0)).collect(),
        _ => sd.iter().map(|d| (1.0 - d * to_doc / spread).clamp(0.0, 1.0)).collect(),
    };
    Ok(Value::Field(Arc::new(field)))
}

/// Flattens each distinct glyph once (to `tol_em` in ems) and maps every contour directly
/// into pixel coordinates through `to_px` `[a, b, c, d, e, f]`.
fn glyph_px_contours(
    shaped: &Shaped,
    lay: &Layout,
    cache: &mut OutlineCache,
    tol_em: f64,
    to_px: [f64; 6],
) -> Vec<Vec<[f64; 2]>> {
    let mut flat: std::collections::HashMap<(u16, u32), Vec<Vec<[f64; 2]>>> = std::collections::HashMap::new();
    let s = lay.size;
    let [a, b, c, d, e, f] = to_px;
    let mut out = Vec::new();
    for g in &lay.glyphs {
        let contours = flat.entry((g.inst, g.gid)).or_insert_with(|| {
            let cmds = cache.get(&shaped.insts, g.inst, g.gid);
            Path { cmds: (*cmds).clone() }.flatten(tol_em)
        });
        let k = if shaped.insts[g.inst as usize].synth_italic { crate::outline::SYNTH_SLANT } else { 0.0 };
        for contour in contours {
            let pts: Vec<[f64; 2]> = contour
                .iter()
                .map(|q| {
                    let dx = g.x + s * (q[0] + k * q[1]);
                    let dy = g.y - s * q[1];
                    [a * dx + c * dy + e, b * dx + d * dy + f]
                })
                .collect();
            out.push(pts);
        }
    }
    out
}

// ---------------------------------------------------------------------------
// Fonts

/// Picks a font.
pub const FONT: OpSpec = OpSpec {
    name: "font",
    family: "text",
    kind: OpKind::Constructor,
    doc: "Picks a font by family, weight and style, to pass as font= or keep for info(). Bundled: Inter (sans), \
          EB Garamond (serif), Playfair Display (display), Great Vibes (script), JetBrains Mono (mono).",
    params: &[
        ParamSpec::str("family", "sans")
            .doc("Family name or generic name ('sans', 'serif', 'display', 'script', 'mono')."),
        ParamSpec::float("weight", 400.0).range(1.0, 1000.0).doc("Weight 100..900."),
        ParamSpec::choice("style", &["normal", "italic"], "normal").doc("'normal' or 'italic'."),
        ParamSpec::new("axes", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::None)
            .doc("Variable font axis values, e.g. {'opsz': 32}."),
    ],
    run: run_font,
};

fn font_object(f: FontRef) -> Value {
    Value::Object(Object::new("font", f))
}

fn run_font(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let weight = num(p, "weight", 400.0) as f32;
    let italic = text_arg(p, "style", "normal") == "italic";
    let face = book().find(text_arg(p, "family", "sans"), weight, italic)?;
    Ok(font_object(FontRef { face, weight, italic, axes: read_axes(p.get("axes"))? }))
}

/// Describes a font.
pub const FONT_INFO: OpSpec = OpSpec {
    name: "font.info",
    family: "text",
    kind: OpKind::Method,
    doc: "The font as a dict: 'family', 'style', 'italic', 'weight', 'weight_range', 'axes', 'features' (OpenType), 'bundled', 'serif' and 'metrics' (per em).",
    params: &[],
    run: run_font_info,
};

fn face_dict(f: &Face) -> Vec<(String, Value)> {
    let (lo, hi) = f.weight_range();
    let m = f.metrics;
    vec![
        ("family".into(), Value::Str(f.family.clone())),
        ("style".into(), Value::Str(f.style_name.clone())),
        ("italic".into(), Value::Bool(f.italic)),
        ("weight_range".into(), Value::List(vec![Value::Float(lo as f64), Value::Float(hi as f64)])),
        (
            "axes".into(),
            Value::Dict(
                f.axes
                    .iter()
                    .map(|a| {
                        (
                            a.tag.clone(),
                            Value::List(vec![
                                Value::Float(a.min as f64),
                                Value::Float(a.default as f64),
                                Value::Float(a.max as f64),
                            ]),
                        )
                    })
                    .collect(),
            ),
        ),
        ("bundled".into(), Value::Bool(f.bundled)),
        ("serif".into(), Value::Bool(f.is_serif())),
    ]
    .into_iter()
    .chain([(
        "metrics".into(),
        Value::Dict(vec![
            ("ascent".into(), Value::Float(m.ascent as f64)),
            ("descent".into(), Value::Float(m.descent as f64)),
            ("line_gap".into(), Value::Float(m.line_gap as f64)),
            ("cap_height".into(), Value::Float(m.cap_height as f64)),
            ("x_height".into(), Value::Float(m.x_height as f64)),
        ]),
    )])
    .collect()
}

fn run_font_info(ctx: &mut OpCtx, _p: &Params) -> Result<Value> {
    let f = font_ref_of(ctx.object()?)?;
    let mut d = face_dict(&f.face);
    d.push(("weight".into(), Value::Float(f.weight as f64)));
    d.push(("features".into(), Value::List(f.face.feature_tags().into_iter().map(Value::Str).collect())));
    Ok(Value::Dict(d))
}

/// Registers font data.
pub const REGISTER_FONT: OpSpec = OpSpec {
    name: "register_font",
    family: "text",
    kind: OpKind::Constructor,
    doc: "Adds a font (TrueType, OpenType or a collection) from its bytes as a uint8 array, and returns a Font \
          per face. load_font(path) is the usual way in.",
    params: &[ParamSpec::new("data", doodla_core::op::ParamKind::Array, doodla_core::op::DefaultValue::Required)
        .doc("The file's bytes as a uint8 array.")],
    run: run_register_font,
};

fn run_register_font(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let Value::Array(a) = p.get("data") else { return Err(Error::type_("register_font: data must be an array")) };
    let bytes: Vec<u8> = a.data.iter().map(|&v| v as u8).collect();
    let faces = book().register(bytes)?;
    Ok(Value::List(
        faces
            .into_iter()
            .map(|f| {
                let w = f.weight;
                let i = f.italic;
                font_object(FontRef { face: f, weight: w, italic: i, axes: Vec::new() })
            })
            .collect(),
    ))
}

/// Lists fonts.
pub const FONTS: OpSpec = OpSpec {
    name: "fonts",
    family: "text",
    kind: OpKind::Constructor,
    doc: "Every font face available, bundled first, as a list of dicts: 'family', 'style', 'italic', 'weight_range', 'axes', 'bundled', 'serif' and 'metrics'.",
    params: &[],
    run: run_fonts,
};

fn run_fonts(_ctx: &mut OpCtx, _p: &Params) -> Result<Value> {
    Ok(Value::List(book().faces().iter().map(|f| Value::Dict(face_dict(f))).collect()))
}
