//! The `engrave` family: pictures and fields rendered as line work, the way an
//! engraver, etcher, pen-and-ink illustrator or block cutter would.
//!
//! Every op here is a material: called on a layer, it reads a `source` (a picture as
//! a Layer, or a Field of ink coverage) and lays ink lines onto the layer. Without a
//! `source` the layer's own picture is the source and the lines replace it on a
//! `background` (the paper). With `paths=True` an op returns its lines instead of
//! drawing them: a list of `(n, 3)` arrays of `x, y, width` in document units, ready
//! to redraw with `ink_lines`, the stroke ops or a plotter.
//!
//! - `engrave`: swelling lines, parallel, concentric or following the form, crossing
//!   layers as tone deepens, dot-and-lozenge, wavy lines.
//! - `pen_ink`: hand-drawn hatching, cross-hatching, contour hatching and scribble,
//!   with clean outlines.
//! - `stipple`: blue-noise dots weighted by tone.
//! - `carve`: woodcut and linocut cutting: bold shapes and tapered gouges.
//! - `line_screen`: one family of lines (rows, rings or a single spiral) modulated in
//!   width, in a wave, or displaced by the picture.
//! - `guilloche`: interlaced rosettes, bands and frames.
//! - `ink_lines`: draws line work given as paths.
//!
//! The common jobs are one call each (`photo` is a Layer holding the picture):
//!
//! ```python
//! layer.engrave(photo, style="banknote")      # a portrait engraved like a banknote
//! layer.stipple(photo)                        # a stippled photo
//! layer.carve(photo)                          # a woodcut (style="linocut" for linocut)
//! layer.line_screen(photo, layout="spiral")   # a single-line spiral portrait
//! layer.guilloche(shape="certificate")        # a certificate border with corner rosettes
//! layer.guilloche(center=(x, y), radius="1in")  # one rosette
//! ```
//!
//! All lengths are document units; line pitch never depends on the render density,
//! and work finer than about two pixels is band-limited to its mean tone.

pub mod engrave;
pub mod geom;
pub mod layout;
pub mod ornament;
pub mod pen;
pub mod render;
pub mod screen;
pub mod stipple;
pub mod tone;

use doodla_core::op::{
    Array, DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value,
};
use doodla_core::{Color, Error, Layer, Rect, Result};
use geom::{Pt, Stroke};
use std::f64::consts::{FRAC_PI_4, FRAC_PI_6};
use std::sync::Arc;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [ENGRAVE, PEN_INK, STIPPLE, CARVE, LINE_SCREEN, GUILLOCHE, INK_LINES] {
        reg.add(op);
    }
    // Line work laid out in document coordinates from an explicit source draws the
    // same lines in a region as in the full render, so a region needs only a margin
    // for antialiasing and band limiting. Work traced across the whole picture
    // (form lines, contour hatching, scribble, block cutting), or that reads the
    // layer's own picture, depends on everything.
    reg.set_reach("engrave", Reach::Fn(engrave_reach));
    reg.set_reach("pen_ink", Reach::Fn(pen_reach));
    reg.set_reach("stipple", Reach::Fn(source_reach));
    reg.set_reach("carve", Reach::Fn(|_| f64::INFINITY));
    reg.set_reach("line_screen", Reach::Fn(source_reach));
    reg.set_reach("guilloche", Reach::Lengths(&[], MARGIN_PX));
    reg.set_reach("ink_lines", Reach::Lengths(&[], MARGIN_PX));
}

/// Pixels a region needs around it for antialiasing and band limiting.
const MARGIN_PX: f64 = 8.0;

/// Local work from an explicit source; the layer's own picture is read everywhere.
fn source_reach(p: &Params) -> f64 {
    if matches!(p.get("source"), Value::None) { f64::INFINITY } else { MARGIN_PX }
}

fn engrave_reach(p: &Params) -> f64 {
    let style = engrave::Style::of(p);
    let lines = style.lines;
    let global_lines = p.is_set("flow") || lines == "form" || lines == "across";
    // Dots between curved or single-set lines are placed along the lines' whole length.
    let sets = engrave::distinct_offsets(&engrave::set_offsets(style.cross, p.i("layers"))).len();
    let global_dots = style.dots > 0.0 && !(lines == "parallel" && sets >= 2);
    if global_lines || global_dots { f64::INFINITY } else { source_reach(p) }
}

fn pen_reach(p: &Params) -> f64 {
    if matches!(p.s("style"), "contour" | "scribble") { f64::INFINITY } else { source_reach(p) }
}

const FAMILY: &str = "engrave";

const fn source() -> ParamSpec {
    ParamSpec::new("source", ParamKind::Any, DefaultValue::None).doc(
        "What to draw: a Layer (a picture, read by its tone) or a Field of ink coverage 0..1. Default: the layer's own picture, which the line work replaces.",
    )
}
const fn color() -> ParamSpec {
    ParamSpec::color("color", "#14110e").doc("Ink color.")
}
const fn gamma() -> ParamSpec {
    ParamSpec::float("gamma", 1.0)
        .range(0.1, 5.0)
        .sweep(0.5, 2.5)
        .doc("Tone curve: above 1 leaves more white, below 1 more ink.")
}
const fn contrast(default: f64) -> ParamSpec {
    ParamSpec::float("contrast", default)
        .range(-0.3, 3.0)
        .sweep(0.0, 1.5)
        .doc("Steepens the midtones toward solid ink and bare paper (0 leaves the tone as it is).")
}
const fn background() -> ParamSpec {
    ParamSpec::color("background", "white")
        .doc("Paper color the layer is filled with first, when there is no source (the picture is replaced).")
}
const fn paths() -> ParamSpec {
    ParamSpec::bool("paths", false).doc(
        "Return the lines instead of drawing them: a list of (n, 3) arrays of x, y and ink width in document units (a single row is a dot).",
    )
}
const fn spacing(doc: &'static str) -> ParamSpec {
    ParamSpec::length("spacing", 0.0).optional().range(1e-3, 1e7).sweep(4.0, 16.0).doc(doc)
}
const fn center() -> ParamSpec {
    ParamSpec::new("center", ParamKind::Any, DefaultValue::None)
        .placed()
        .doc("(x, y) the rings or spiral turn around, in document units; default the middle of the layer.")
}
const fn flow() -> ParamSpec {
    ParamSpec::new("flow", ParamKind::Any, DefaultValue::None).doc(
        "A Flow (curl_flow, direction_flow, ...) or a Field of angles for the lines to follow instead of the picture's own form.",
    )
}
const fn smooth(doc: &'static str) -> ParamSpec {
    ParamSpec::length("smooth", 0.0).optional().range(0.0, 1e7).doc(doc)
}
const SMOOTH8: &str =
    "For form lines: how broadly they follow the picture's shapes, in document units (default 8 times the spacing).";
const SMOOTH3: &str =
    "For form lines: how broadly they follow the picture's shapes, in document units (default 3 times the spacing).";

/// `engrave`.
pub const ENGRAVE: OpSpec = OpSpec {
    name: "engrave",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Line engraving: lines that swell with darkness, parallel, in rings or following the form of the picture (banknote and certificate portraiture), with crossing layers in the shadows, dot-and-lozenge, and wavy lines. Flat backgrounds get one calm, even system of lines. Examples: `layer.engrave(photo, style=\"banknote\")` engraves a portrait like a banknote; `layer.engrave(photo, lines=\"parallel\", dots=1)` is dot-and-lozenge. A small portrait (a 1 to 2 inch vignette) needs fine lines, spacing about 1/64 inch, and a dark photo lifted first (photo.levels(gamma=1.5)); at a 1024 px preview such lines are finer than a pixel and read as a soft gray, so judge them with a full-density crop (dd.render(..., dpi=300, region=...)).",
    params: &[
        source(),
        color(),
        ParamSpec::choice("style", &["line", "banknote"], "line").doc(
            "line: lines following the form; banknote: banknote portraiture (fine lines, 1/48 inch apart, curving calmly across the broad form with a separate even background, crossed at 55 degrees in the shadows, fine dashes and dots in the light skin tones, and crisp contrast). Arguments you give override the style's.",
        ),
        spacing("Distance between lines, in document units (default 1/24 inch; 1/48 for style=\"banknote\")."),
        ParamSpec::choice("lines", &["form", "across", "parallel", "concentric"], "form").optional().doc(
            "form (the default; across for style=\"banknote\"): lines run along the picture's light and dark contours, wrapping around shapes; across: lines wrap across the form like latitude lines on a globe (reads well on faces); parallel: straight rules at angle; concentric: rings around center.",
        ),
        ParamSpec::angle("angle", -FRAC_PI_6).optional().doc(
            "Direction of parallel lines, and of form/background lines, radians clockwise from the x axis (default -30 degrees; 0 degrees for style=\"banknote\").",
        ),
        ParamSpec::int("layers", 2)
            .range(1.0, 4.0)
            .sweep(1.0, 4.0)
            .doc("Sets of lines: each extra set crosses the first and comes in as the tone deepens (cross-hatching)."),
        ParamSpec::angle("cross", FRAC_PI_4).optional().doc("Angle between the first set of lines and the crossing sets (default 45 degrees; 55 for style=\"banknote\")."),
        ParamSpec::float("weight", 1.0)
            .range(0.05, 2.0)
            .sweep(0.3, 1.3)
            .doc("Widest a line gets, as a fraction of the spacing; at 1 the darkest lines merge into solid ink."),
        ParamSpec::float("dots", 0.0)
            .optional()
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Dots (or fine light-tone dashes/dots in style=\"banknote\") carrying tone, 0 none to 1 full (default 0; 0.35 for style=\"banknote\")."),
        ParamSpec::float("wave", 0.0)
            .range(0.0, 4.0)
            .sweep(0.0, 1.5)
            .doc("Wavy lines: amplitude of the wave as a fraction of the spacing."),
        ParamSpec::length("wavelength", 0.0)
            .optional()
            .range(1e-3, 1e7)
            .doc("Length of one wave along the line (default 8 times the spacing)."),
        center(),
        flow(),
        smooth(SMOOTH8),
        gamma().optional(),
        contrast(0.0).optional(),
        background(),
        paths(),
        ParamSpec::seed("seed").doc("Random seed for where form lines start."),
    ],
    run: engrave::engrave_op,
};

/// `pen_ink`.
pub const PEN_INK: OpSpec = OpSpec {
    name: "pen_ink",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Pen-and-ink drawing of a picture: hand-drawn hatching that builds tone in crossing layers, contour hatching that follows the form, or scribble, with clean outlines around the main shapes. Examples: `layer.pen_ink(photo)` cross-hatches a photo; `layer.pen_ink(photo, style=\"scribble\")` scribbles it in one looping line.",
    params: &[
        source(),
        color(),
        ParamSpec::choice("style", &["crosshatch", "hatch", "contour", "scribble"], "crosshatch").doc(
            "crosshatch: layers of strokes at new angles as tone deepens; hatch: one direction, closer strokes in the dark; contour: strokes along the form; scribble: one continuous looping line whose loops tighten and pile up as the tone deepens.",
        ),
        spacing("Distance between strokes, in document units (default 1/20 inch)."),
        ParamSpec::angle("angle", -FRAC_PI_4).doc("Direction of the first strokes, radians clockwise from the x axis."),
        ParamSpec::float("weight", 0.3)
            .range(0.02, 1.0)
            .sweep(0.1, 0.6)
            .doc("Pen width as a fraction of the spacing."),
        ParamSpec::float("jitter", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("How loose the hand is: 0 ruled, 1 sketchy."),
        ParamSpec::float("outline", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Strength of the outlines drawn around the main shapes (0 none)."),
        flow(),
        smooth(SMOOTH8),
        gamma(),
        contrast(0.0),
        background(),
        paths(),
        ParamSpec::seed("seed").doc("Random seed for the hand's wobble."),
    ],
    run: pen::pen_op,
};

/// `stipple`.
pub const STIPPLE: OpSpec = OpSpec {
    name: "stipple",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Stippling: dots placed with even, random (blue-noise) spacing, crowding together in the dark and thinning out in the light, larger where the tone is deeper. Example: `layer.stipple(photo)` stipples a photo; `spacing=\"0.02in\"` for finer dots.",
    params: &[
        source(),
        color(),
        spacing("Distance between neighboring dots where the tone is darkest, in document units (default 1/32 inch)."),
        ParamSpec::float("diameter_fraction", 0.8)
            .range(0.05, 2.0)
            .sweep(0.3, 1.2)
            .doc("Dot diameter in the darkest tone, as a fraction of the spacing."),
        ParamSpec::float("variation", 0.6)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much dots shrink in light tones: 0 all one size, 1 size follows tone fully."),
        gamma(),
        contrast(0.0),
        background(),
        paths(),
        ParamSpec::seed("seed").doc("Random seed for dot placement."),
    ],
    run: stipple::stipple_op,
};

/// `carve`.
pub const CARVE: OpSpec = OpSpec {
    name: "carve",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Woodcut or linocut cutting: bold black shapes and tapered white gouges that follow the form, solid in the shadows and bare in the lights, with rough knife edges and outlines. Print the result with woodblock or linocut for the ink and paper. Examples: `layer.carve(photo)` is a woodcut of the photo; `layer.carve(photo, style=\"linocut\")` a linocut.",
    params: &[
        source(),
        color(),
        ParamSpec::choice("style", &["woodcut", "linocut"], "woodcut")
            .doc("woodcut: fine, crisp gouges with sharp points; linocut: broader, rounder, wobblier cuts."),
        spacing("Distance between gouges, in document units (default 1/10 inch, wider for linocut)."),
        ParamSpec::choice("lines", &["form", "across", "parallel", "concentric"], "form").doc(
            "form: cuts run along the picture's light and dark contours; across: cuts cross them, like rings around a cylinder; parallel: straight; concentric: rings around center.",
        ),
        ParamSpec::angle("angle", 0.35).doc("Direction of the cuts where the picture is flat (and of parallel cuts)."),
        ParamSpec::float("roughness", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How unevenly the edges are cut: 0 clean, 1 ragged."),
        ParamSpec::float("outline", 0.6)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Strength of the black outlines left around the main shapes (0 none)."),
        center(),
        flow(),
        smooth(SMOOTH3),
        gamma(),
        contrast(0.8),
        background(),
        paths(),
        ParamSpec::seed("seed").doc("Random seed for the knife's irregularity."),
    ],
    run: engrave::carve_op,
};

/// `line_screen`.
pub const LINE_SCREEN: OpSpec = OpSpec {
    name: "line_screen",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "A line screen: one family of lines (straight rows, rings, or a single spiral, as in one-line spiral portraits) that renders the picture by changing width, by waving, or by being pushed aside. Example: `layer.line_screen(photo, layout=\"spiral\")` is a single-line spiral portrait; add `paths=True` to get the one line for a plotter.",
    params: &[
        source(),
        color(),
        ParamSpec::choice("layout", &["lines", "spiral", "circles"], "lines")
            .doc("lines: straight rows at angle; spiral: one continuous spiral from center; circles: rings around center."),
        ParamSpec::choice("modulate", &["width", "wave", "displace"], "width").doc(
            "width: lines swell with darkness; wave: lines wiggle harder in the dark; displace: lines are pushed sideways by the tone, like a relief.",
        ),
        spacing("Distance between lines (or spiral turns), in document units (default 1/24 inch)."),
        ParamSpec::angle("angle", 0.0).doc("Direction of straight rows, radians clockwise from the x axis."),
        center(),
        ParamSpec::float("weight", 1.0).range(0.02, 2.0).sweep(0.1, 1.2).doc(
            "Line width as a fraction of the spacing: the widest for width, the constant width for wave (times 0.25) and displace (times 0.25).",
        ),
        ParamSpec::float("amplitude", 1.0)
            .range(0.0, 8.0)
            .sweep(0.0, 3.0)
            .doc("For wave and displace: how far the darkest tone moves the line, in spacings."),
        ParamSpec::length("wavelength", 0.0)
            .optional()
            .range(1e-3, 1e7)
            .doc("For wave: length of one wiggle (default half the spacing)."),
        gamma(),
        contrast(0.0),
        background(),
        paths(),
    ],
    run: screen::line_screen_op,
};

/// `guilloche`.
pub const GUILLOCHE: OpSpec = OpSpec {
    name: "guilloche",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Guilloche ornament, the interlaced line patterns of banknotes and certificates: a rosette, a straight band, a frame running around a rectangle, or a certificate border (a frame with corner rosettes). A certificate returns where its rosettes are, so medallions or numerals can go in them: a dict {'rosettes': [{'x', 'y', 'radius', 'inner'}, ...] (top left, top right, bottom left, bottom right), 'rect': [x, y, w, h] of the outer edge, 'strip': its width} (other shapes return the layer). Examples: `layer.guilloche(shape=\"certificate\")` borders the whole layer; `layer.guilloche(center=(300, 200), radius=\"1in\")` is one rosette.",
    params: &[
        ParamSpec::choice("shape", &["rosette", "band", "frame", "certificate"], "rosette").doc(
            "rosette: a ring of woven waves around center; band: a straight strip across rect; frame: a strip running around rect's border; certificate: a frame with a rosette over each corner, for a certificate or bond border.",
        ),
        center(),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(1e-3, 1e7)
            .sweep(50.0, 400.0)
            .doc("Rosette outer radius, in document units (default 1.5 inches)."),
        ParamSpec::float("inner", 0.45)
            .range(0.0, 0.98)
            .sweep(0.0, 0.9)
            .doc("Rosette inner radius as a fraction of the outer radius."),
        ParamSpec::new("rect", ParamKind::Any, DefaultValue::None).doc(
            "(x, y, w, h) of the band or of the frame's outer edge, in document units; default the layer inset by one strip width.",
        ),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(1e-3, 1e7)
            .sweep(10.0, 100.0)
            .doc("Width of a band or frame strip, in document units (default 0.4 inch)."),
        ParamSpec::int("count", 24).range(1.0, 400.0).sweep(4.0, 60.0).doc("Number of interlaced lines."),
        ParamSpec::int("waves", 16)
            .range(1.0, 500.0)
            .sweep(4.0, 40.0)
            .doc("Waves each line makes around a rosette, or per strip length of a band or frame side."),
        ParamSpec::float("twist", 0.35)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("A second, slower wave folded into the lines: 0 plain, 1 strongly braided."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(1e-4, 1e6)
            .sweep(0.2, 2.0)
            .doc("Line width, in document units (default 1/200 inch)."),
        color(),
        paths(),
    ],
    run: ornament::guilloche_op,
};

/// `ink_lines`.
pub const INK_LINES: OpSpec = OpSpec {
    name: "ink_lines",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Draws line work given as paths: (n, 3) arrays of x, y and width (as the engrave ops return with paths=True) or (n, 2) arrays with one width, antialiased, in one ink. Example: `layer.ink_lines(photo.engrave(spacing=4, paths=True), spacing=4)`.",
    params: &[
        ParamSpec::new("paths", ParamKind::Any, DefaultValue::Required).placed().doc(
            "One path, a list of paths, or a list of groups (lists of paths): (n, 3) arrays of x, y, width, or (n, 2) arrays of x, y (drawn at width). Paths in one group keep the darker ink where they overlap; separate groups (crossing sets of lines) layer like films of ink.",
        ),
        color(),
        ParamSpec::length("width", 1.0).range(0.0, 1e7).doc("Width of paths that give no width of their own."),
        ParamSpec::length("spacing", 0.0).optional().range(1e-4, 1e7).doc(
            "The pitch of the line work (the spacing it was made with), so work finer than a couple of pixels settles to its true tone; default three times the finest width.",
        ),
    ],
    run: ink_lines_op,
};

// ---------------------------------------------------------------------------
// Shared plumbing.

/// What every op reads about its target.
pub struct Work {
    /// The target layer's extent.
    pub ext: Rect,
    /// Pixels per document unit.
    pub density: f64,
    /// Document units per inch.
    pub inch: f64,
}

/// A length argument in document units, or `default` when it was not given.
pub fn doc_len(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

/// The source to read and the target prepared for drawing: without a source the
/// layer's picture is taken (`is_self = true`) and the layer is filled with the background.
pub fn take_source(layer: &mut Layer, p: &Params) -> (Value, bool) {
    match p.get("source") {
        Value::None => {
            let pic = Value::Layer(Arc::new(layer.clone()));
            if !p.b("paths") {
                layer.fill(p.color("background"));
            }
            (pic, true)
        }
        v => (v.clone(), false),
    }
}

/// Reads `(x, y)` or returns `default`.
pub fn point_arg(v: &Value, default: Pt, who: &str) -> Result<Pt> {
    match v {
        Value::None => Ok(default),
        Value::List(xy) if xy.len() == 2 => match (xy[0].as_f64(), xy[1].as_f64()) {
            (Some(x), Some(y)) => Ok([x, y]),
            _ => Err(Error::type_(format!("{who} expects (x, y) numbers"))),
        },
        Value::Array(a) if a.data.len() == 2 => Ok([a.data[0] as f64, a.data[1] as f64]),
        other => Err(Error::type_(format!("{who} expects (x, y), got {}", other.type_name()))),
    }
}

/// The middle of a rectangle.
pub fn middle(r: Rect) -> Pt {
    [r.x + r.w / 2.0, r.y + r.h / 2.0]
}

/// Line work as the `paths=True` result. Fails if a coordinate does not fit the
/// returned float32 arrays (an ornament centered at 1e40, say).
pub fn paths_value(strokes: &[Stroke]) -> Result<Value> {
    let mut out = Vec::with_capacity(strokes.len());
    for s in strokes.iter().filter(|s| !s.pts.is_empty()) {
        let mut data = Vec::with_capacity(s.pts.len() * 3);
        for (p, w) in s.pts.iter().zip(&s.w) {
            data.extend_from_slice(&[p[0] as f32, p[1] as f32, *w as f32]);
        }
        if !data.iter().all(|v| v.is_finite()) {
            return Err(Error::value("paths: a point lies too far away to return as float32 coordinates"));
        }
        out.push(Value::Array(Array { shape: vec![s.pts.len(), 3], data }));
    }
    Ok(Value::List(out))
}

/// Draws the strokes, or returns them when `paths=True`.
pub fn finish(layer: &mut Layer, p: &Params, strokes: &[Stroke], ink: Color, pitch: f64) -> Result<Value> {
    finish_groups(layer, p, &[strokes], ink, pitch)
}

/// Draws groups of strokes that overlap like separate films of ink (crossing sets,
/// dots, outlines), or returns all of them when `paths=True`.
pub fn finish_groups(layer: &mut Layer, p: &Params, groups: &[&[Stroke]], ink: Color, pitch: f64) -> Result<Value> {
    if p.b("paths") {
        let all: Vec<Stroke> = groups.iter().flat_map(|g| g.iter().cloned()).collect();
        return paths_value(&all);
    }
    render::draw_groups(layer, groups, ink, pitch)?;
    Ok(Value::None)
}

fn parse_path(v: &Value, width: f64, who: &str) -> Result<Stroke> {
    match v {
        Value::Array(a) if a.shape.len() == 2 && (a.shape[1] == 2 || a.shape[1] == 3) => {
            let k = a.shape[1];
            let mut s = Stroke::default();
            for c in a.data.chunks_exact(k) {
                s.pts.push([c[0] as f64, c[1] as f64]);
                s.w.push(if k == 3 { c[2] as f64 } else { width });
            }
            Ok(s)
        }
        Value::Points(pts) => Ok(Stroke::even(pts.clone(), width)),
        Value::List(items) => {
            let mut s = Stroke::default();
            for it in items {
                let row: Vec<f64> = match it {
                    Value::List(xs) => xs.iter().filter_map(Value::as_f64).collect(),
                    Value::Array(a) => a.data.iter().map(|&x| x as f64).collect(),
                    _ => Vec::new(),
                };
                match row.as_slice() {
                    [x, y] => {
                        s.pts.push([*x, *y]);
                        s.w.push(width);
                    }
                    [x, y, w] => {
                        s.pts.push([*x, *y]);
                        s.w.push(*w);
                    }
                    _ => return Err(Error::type_(format!("{who}: each point is (x, y) or (x, y, width)"))),
                }
            }
            Ok(s)
        }
        other => Err(Error::type_(format!("{who}: a path is an (n, 3) or (n, 2) array, not {}", other.type_name()))),
    }
}

/// Whether `v` is one path (an array, a list of point rows, or points) rather than
/// a list of paths.
fn is_one_path(v: &Value) -> bool {
    match v {
        Value::Array(a) => a.shape.len() == 2,
        Value::List(items) => items.first().is_some_and(|it| match it {
            Value::List(xs) => xs.iter().all(|x| x.as_f64().is_some()),
            Value::Array(a) => a.shape.len() <= 1,
            _ => false,
        }),
        Value::Points(_) => true,
        _ => false,
    }
}

/// Whether `v` is a list of groups (each a list of paths).
fn is_groups(v: &Value) -> bool {
    matches!(v, Value::List(items) if !items.is_empty()
        && items.iter().all(|g| matches!(g, Value::List(_)) && !is_one_path(g)))
}

/// The most points `ink_lines` reads.
const MAX_INK_POINTS: usize = 4 * layout::MAX_POINTS;

fn ink_lines_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let width = p.f("width");
    let v = p.get("paths");
    let who = "ink_lines";
    // Paths can be large: count the points before copying them.
    fn count(v: &Value) -> usize {
        match v {
            Value::Array(a) => a.shape.first().copied().unwrap_or(0),
            Value::Points(p) => p.len(),
            Value::List(items) if is_one_path(v) => items.len(),
            Value::List(items) => items.iter().map(count).sum(),
            _ => 0,
        }
    }
    ctx.check_count("points", count(v), MAX_INK_POINTS)?;
    let parse_list = |v: &Value| -> Result<Vec<Stroke>> {
        if is_one_path(v) {
            Ok(vec![parse_path(v, width, who)?])
        } else if let Value::List(items) = v {
            items.iter().map(|it| parse_path(it, width, who)).collect()
        } else {
            Err(Error::type_(format!("{who}: paths must be a path or a list of paths, not {}", v.type_name())))
        }
    };
    // A list of groups: each group is drawn as its own film of ink.
    let groups: Vec<Vec<Stroke>> = match v {
        Value::List(items) if is_groups(v) => items.iter().map(parse_list).collect::<Result<_>>()?,
        _ => vec![parse_list(v)?],
    };
    let layer = ctx.layer()?;
    let pitch = if p.is_set("spacing") {
        p.f("spacing")
    } else {
        // No pitch given: treat three times the finest width as the pitch, but never
        // smooth work that is not known to be a fine screen.
        let thinnest = groups
            .iter()
            .flatten()
            .flat_map(|s| s.w.iter().copied())
            .filter(|w| *w > 0.0)
            .fold(f64::INFINITY, f64::min);
        (if thinnest.is_finite() { thinnest * 3.0 } else { 1.0 }).max(render::BAND_FROM / layer.density)
    };
    let refs: Vec<&[Stroke]> = groups.iter().map(|g| g.as_slice()).collect();
    render::draw_groups(layer, &refs, p.color("color"), pitch)?;
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target};

    fn registry() -> Registry {
        let mut reg = Registry::new();
        register(&mut reg);
        reg
    }

    fn ramp(n: usize) -> Layer {
        let mut l = Layer::new(n, n, 1.0);
        for y in 0..n {
            for x in 0..n {
                let v = x as f32 / (n - 1) as f32;
                l.set_pixel(x, y, [v, v, v, 1.0]);
            }
        }
        l
    }

    fn mean_dark(l: &Layer, x0: usize, x1: usize) -> f32 {
        let mut s = 0.0;
        let mut n = 0;
        for y in 0..l.height {
            for x in x0..x1 {
                s += 1.0 - l.pixel(x, y)[0];
                n += 1;
            }
        }
        s / n as f32
    }

    #[test]
    fn every_op_draws_something_on_a_ramp() {
        let reg = registry();
        for op in ["engrave", "pen_ink", "stipple", "carve", "line_screen", "guilloche"] {
            let mut l = ramp(128);
            reg.call(
                op,
                Target::Layer(&mut l),
                vec![("spacing".into(), Value::Float(4.0))].into_iter().filter(|_| op != "guilloche").collect(),
                Env::default(),
            )
            .unwrap_or_else(|e| panic!("{op}: {e}"));
            let left = mean_dark(&l, 0, 32);
            let right = mean_dark(&l, 96, 128);
            assert!(left > right + 0.1 || op == "guilloche", "{op}: dark side {left}, light side {right}");
            assert!(l.data.iter().all(|v| v.is_finite()), "{op}");
        }
    }

    #[test]
    fn paths_come_back_as_rows() {
        let reg = registry();
        let mut l = ramp(64);
        let before = l.clone();
        let v = reg
            .call(
                "engrave",
                Target::Layer(&mut l),
                vec![("paths".into(), Value::Bool(true)), ("lines".into(), Value::Str("parallel".into()))],
                Env::default(),
            )
            .unwrap();
        let Value::List(items) = v else { panic!("expected a list") };
        assert!(!items.is_empty());
        assert!(items.iter().all(|it| matches!(it, Value::Array(a) if a.shape[1] == 3)));
        assert_eq!(l, before, "paths=True leaves the layer alone");
    }

    #[test]
    fn engraving_is_deterministic() {
        let reg = registry();
        let run = || {
            let mut l = ramp(96);
            reg.call("engrave", Target::Layer(&mut l), vec![], Env::default()).unwrap();
            l
        };
        let a = run();
        let b = doodla_core::par::with_threads(1, run);
        assert_eq!(a.data, b.data);
    }
}
