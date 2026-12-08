//! The `strokes` family: ink, dry media and wash strokes that look hand-made.
//!
//! A stroke op takes a path (points in document units, optionally with pressure, tilt
//! and speed per point) and a medium described by how the real tool deposits pigment:
//! ink load and nib flex, bristle count and water, graphite softness, the paper's
//! tooth. The engine turns the path into stroke coordinates (distance to the edge, arc
//! length, across-position), shades each pixel with the medium, and composites the
//! result as a transparent dye or an opaque body color.
//!
//! Ops: `pen`, `brush`, `pencil`, `charcoal`, `pastel`, `crayon`, `marker`,
//! `highlighter`, `airbrush`, `watercolor` (strokes); `wash`, `hatch` (fills);
//! `hatch_lines` (fill paths as arrays); `smudge`, `erase`.

pub mod composite;
pub mod engine;
pub mod fill;
pub mod input;
pub mod media;
pub mod paper;
pub mod path;
pub mod raster;
pub mod smudge;

use doodla_core::op::{DefaultValue, Geo, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value};
use doodla_core::{Color, Result};
use engine::{Hand, Wet};
use fill::Style;
use input::PerPoint;
use media::{Dry, Kind, Medium, Nib};
use paper::Paper;
use path::Profile;
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4};
use std::sync::Arc;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [
        PEN,
        BRUSH,
        PENCIL,
        CHARCOAL,
        PASTEL,
        CRAYON,
        MARKER,
        HIGHLIGHTER,
        AIRBRUSH,
        WATERCOLOR,
        WASH,
        HATCH,
        HATCH_LINES,
        SMUDGE,
        ERASE,
    ] {
        reg.add(op);
    }
    // A stroke's deposit is computed from its path and the paper at each pixel, and
    // composited onto that pixel alone. Paths are trimmed to the document, not to a
    // region, so a region samples them exactly as the whole document does. What reaches
    // further is the blur of wet media (and the region's clipped edge it would see).
    for name in ["pencil", "charcoal", "pastel", "crayon", "airbrush", "erase", "hatch_lines"] {
        reg.set_reach(name, Reach::Local);
    }
    // Ink spreads as far as the most absorbent spot of a paper Field allows, so with a
    // Field the stroke depends on the whole sheet.
    reg.set_reach("pen", Reach::Fn(|p| if absorbency(p, None).is_some() { 0.0 } else { f64::INFINITY }));
    reg.set_reach("marker", Reach::Fn(|p| if absorbency(p, None).is_some() { 0.0 } else { f64::INFINITY }));
    reg.set_reach("highlighter", Reach::Fn(|p| if absorbency(p, Some(0.1)).is_some() { 0.0 } else { f64::INFINITY }));
    reg.set_reach("brush", Reach::Fn(brush_reach));
    reg.set_reach("hatch", Reach::Fn(hatch_reach));
    reg.set_reach("watercolor", Reach::Fn(watercolor_reach));
    reg.set_reach("wash", Reach::Fn(wash_reach));
    // The finger carries pigment along its whole path.
    reg.set_reach("smudge", Reach::Fn(smudge_reach));
}

// ---- Reach ---------------------------------------------------------------------------

/// Pixels a Gaussian of deviation `sigma` reads (the shared kernel's 3.5 deviations).
fn gauss_reach(sigma: f64) -> f64 {
    if sigma > 0.0 { (3.5 * sigma).ceil() + 1.0 } else { 0.0 }
}

/// The paper's absorbency when it is one number for the whole sheet, `None` when it
/// comes from a Field. `fallback` is the op's own absorbency when it has no parameter.
fn absorbency(p: &Params, fallback: Option<f64>) -> Option<f64> {
    if let Value::Dict(items) = p.get("paper") {
        if items.iter().any(|(k, v)| k == "absorbency" && matches!(v, Value::Field(_))) {
            return None;
        }
    }
    match fallback {
        Some(a) => Some(a),
        None => match p.get("absorbency") {
            Value::Field(_) => None,
            v => Some(v.as_f64().unwrap_or(0.3)),
        },
    }
}

/// A size parameter in pixels, or its default in inches.
fn size_reach_px(p: &Params, default_in: f64) -> f64 {
    if p.is_set("tip_width") { p.len("tip_width") } else { default_in * p.inch() * p.density() }
}

/// The ink brush's bleed into absorbent paper (see `engine::draw`).
fn bleed_reach(size_px: f64, water: f64, absorb: f64, ppi: f64) -> f64 {
    let bleed = water * water * size_px * 0.10 + absorb * (0.010 * ppi + 1.0) * (0.50 + 0.50 * water);
    if bleed > 0.35 && (absorb > 0.04 || water > 0.15) { gauss_reach(bleed) } else { 0.0 }
}

fn brush_reach(p: &Params) -> f64 {
    let Some(ab) = absorbency(p, None) else { return f64::INFINITY };
    if p.s("paint") == "gouache" {
        return 0.0;
    }
    bleed_reach(size_reach_px(p, 0.32), p.f("water"), ab, p.inch() * p.density())
}

fn hatch_reach(p: &Params) -> f64 {
    let ppi = p.inch() * p.density();
    match p.s("medium") {
        "pen" | "fineliner" | "marker" => {
            if absorbency(p, Some(0.2)).is_some() {
                0.0
            } else {
                f64::INFINITY
            }
        }
        "brush" => match absorbency(p, Some(0.2)) {
            Some(ab) => bleed_reach(size_reach_px(p, 0.08), 0.3, ab, ppi),
            None => f64::INFINITY,
        },
        _ => 0.0,
    }
}

/// The wet pipeline's blurs (see `engine::wet_layer`): wet paper spreads by `r_px` and
/// displaces its samples; dry paper softens by the water.
fn wet_reach(water: f64, wet: bool, r_px: f64, ppi: f64) -> f64 {
    if wet {
        let s = (0.35 + 0.65 * water) * r_px * 0.85 + 0.01 * ppi;
        gauss_reach(s) + (0.78 * s).ceil()
    } else {
        let s = 0.5 + water * water * 0.005 * ppi;
        if s > 0.9 { gauss_reach(s) } else { 0.0 }
    }
}

fn watercolor_reach(p: &Params) -> f64 {
    let ppi = p.inch() * p.density();
    wet_reach(p.f("water"), wet_paper(p), size_reach_px(p, 0.36) * 0.5, ppi) + 1.0
}

fn wash_reach(p: &Params) -> f64 {
    let ppi = p.inch() * p.density();
    let water = p.f("water");
    let edge = gauss_reach(0.8 + 0.004 * ppi);
    let rim = gauss_reach((0.007 + 0.018 * water) * ppi + 0.8);
    edge + wet_reach(water, wet_paper(p), 0.12 * ppi, ppi) + rim + 1.0
}

/// Everything the finger passes over can end up anywhere else along its path: the
/// extent of all its points, plus the finger's width on either side.
fn smudge_reach(p: &Params) -> f64 {
    let d = p.density();
    let tol = (0.2 / d.max(1e-3)).clamp(0.01, 0.25);
    let Ok(strokes) = input::strokes_with_tol(p.get("points"), tol, "points") else { return f64::INFINITY };
    let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for q in strokes.iter().flat_map(|s| s.pts.iter()) {
        x0 = x0.min(q[0]);
        y0 = y0.min(q[1]);
        x1 = x1.max(q[0]);
        y1 = y1.max(q[1]);
    }
    if x0 > x1 {
        return 0.0;
    }
    ((x1 - x0).hypot(y1 - y0) * d + 2.0 * size_reach_px(p, 0.32)).ceil() + 2.0
}

// ---- Shared parameters -------------------------------------------------------------

const POINTS: ParamSpec = ParamSpec::new("points", ParamKind::Any, DefaultValue::Required).placed().doc(
    "The path in document units: an (N, 2) array of x, y (extra columns add pressure 0..1, tilt 0..1, speed 0..1), \
     a Path object, an SVG path string, or a list of any of those. For handwriting and brush lettering pass \
     single-stroke letters from vector_text(text, style='script'), or call p.handwrite('Dear Ada,', 40, 120); text_paths() gives \
     hollow letter outlines (they suit wash and hatch fills).",
);
const PRESSURE: ParamSpec = ParamSpec::new("pressure", ParamKind::Any, DefaultValue::Float(0.7)).doc(
    "How hard the tool is pressed, 0..1: a number, 'direction' (heavy on downstrokes, hairline on upstrokes), \
     or one value per point. A pressure column in points takes precedence.",
);
const PROFILE: ParamSpec = ParamSpec::choice("profile", &Profile::NAMES, "natural").doc(
    "How pressure varies along each stroke: natural (touch-down, slight swell and tremor, lift-off), even, \
     taper (thin at both ends), taper_in, taper_out, or script / direction (heavy downstrokes, hairline upstrokes).",
);
const SPEED: ParamSpec = ParamSpec::float("speed", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc(
    "How fast the hand moves, 0 slow to 1 fast. Slow strokes deposit more and pool; fast ones thin out and \
     break up.",
);
const SMOOTH: ParamSpec = ParamSpec::float("smooth", 0.0).range(0.0, 1.0).sweep(0.0, 1.0).doc(
    "Rounds corners and irons out jitter: 0 draws straight segments between the points, 1 a soft curve \
     through them.",
);
const WOBBLE: ParamSpec = ParamSpec::float("wobble", 0.0)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("Hand tremor: a small sideways wander of the line.");
const TOOTH: ParamSpec = ParamSpec::scalar("tooth", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc(
    "The paper surface. A number sets how rough the built-in paper grain is (0 smooth, 1 coarse); a Field \
     gives the paper's surface height (0 in the valleys, 1 on the peaks).",
);
const PAPER_SHEET: ParamSpec = ParamSpec::new("paper", ParamKind::Any, DefaultValue::None).doc(
    "The sheet to draw on: a stock name such as 'cotton_rag', or the dict paper_sheet() returns. Its tooth, \
     relative_height and absorbency fields drive every pixel in place of tooth and absorbency.",
);
const ABSORBENCY: ParamSpec = ParamSpec::scalar("absorbency", 0.3).range(0.0, 1.0).sweep(0.0, 1.0).doc(
    "How readily the paper drinks liquid: higher feathers and spreads wet edges. A number, or a Field that varies \
     it across the sheet.",
);
const SEED: ParamSpec = ParamSpec::seed("seed").doc("Random seed; defaults to the program seed.");

const fn size(doc: &'static str) -> ParamSpec {
    ParamSpec::new("tip_width", ParamKind::Length, DefaultValue::None).range(0.0, 1e7).doc(doc)
}

const fn load(default: f64, doc: &'static str) -> ParamSpec {
    ParamSpec::float("load", default).range(0.0, 1.0).sweep(0.0, 1.0).doc(doc)
}

const fn softness(default: f64) -> ParamSpec {
    ParamSpec::float("softness", default).range(0.0, 1.0).sweep(0.0, 1.0).doc("0 hard and light to 1 soft and dark.")
}

const SIDE: ParamSpec = ParamSpec::float("side", 0.0).range(0.0, 1.0).sweep(0.0, 1.0).doc(
    "0 draws with the point; 1 lays the stick on its side for broad, grainy shading. A tilt column in points \
     overrides it.",
);
const DUST: ParamSpec =
    ParamSpec::float("dust", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("Loose particles scattered around the stroke.");

// ---- Reading shared parameters -------------------------------------------------------

fn ppi(ctx: &OpCtx) -> f32 {
    (ctx.inch * ctx.density) as f32
}

fn flatten_tol(ctx: &OpCtx) -> f64 {
    (0.2 / ctx.density.max(1e-3)).clamp(0.01, 0.25)
}

fn size_px(p: &Params, ctx: &OpCtx, default_inches: f32) -> f32 {
    if p.is_set("tip_width") { p.len("tip_width") as f32 } else { default_inches * ppi(ctx) }
}

fn hand(p: &Params, tilt: f32) -> Result<Hand> {
    let (pressure, profile) = match p.get("pressure") {
        Value::Str(s) if s == "direction" || s == "script" => (PerPoint::Const(1.0), Profile::Script),
        other => (input::per_point(other, "pressure", 0.7)?, Profile::from_name(p.s("profile"))),
    };
    Ok(Hand {
        pressure,
        profile,
        speed: p.f("speed") as f32,
        smooth: p.f("smooth") as f32,
        wobble: p.f("wobble") as f32,
        tilt,
        seed: p.seed("seed"),
        doc: None,
    })
}

/// A Field from the dict `paper()` returns.
fn sheet_field(p: &Params, key: &str) -> Result<Option<Arc<doodla_core::Field>>> {
    match p.get("paper") {
        Value::None => Ok(None),
        Value::Dict(items) => Ok(items.iter().find(|(k, _)| k == key).and_then(|(_, v)| match v {
            Value::Field(f) => Some(Arc::clone(f)),
            _ => None,
        })),
        v => Err(doodla_core::Error::type_(format!(
            "paper expects a stock name or the dict paper_sheet() returns, got {}",
            v.type_name()
        ))),
    }
}

/// Builds the per-pixel [`Paper`] surface from `paper`, `tooth` and `absorbency`.
fn paper(p: &Params, ctx: &mut OpCtx, absorb_fallback: Option<f32>) -> Result<Paper> {
    let sheet_tooth = sheet_field(p, "tooth")?;
    let sheet_height = sheet_field(p, "relative_height")?;
    let sheet_absorb = sheet_field(p, "absorbency")?;
    // An absorbency Field given directly varies it per pixel like the sheet's.
    let (sheet_absorb, absorb_const) = match absorb_fallback {
        Some(a) => (sheet_absorb, a),
        None => match p.get("absorbency") {
            Value::Field(f) => (sheet_absorb.or_else(|| Some(Arc::clone(f))), 0.3),
            v => (sheet_absorb, v.as_f64().unwrap_or(0.3) as f32),
        },
    };
    let layer = ctx.layer()?;
    let (origin, density) = (layer.origin, layer.density);
    let ppi = ctx.inch * ctx.density;
    if sheet_tooth.is_some() || sheet_height.is_some() || sheet_absorb.is_some() {
        let tooth_f = sheet_tooth.clone().or_else(|| sheet_height.clone());
        let height_f = sheet_height.or(sheet_tooth);
        return Ok(Paper::from_fields(tooth_f, height_f, sheet_absorb, 0.35, absorb_const, ppi, origin, density));
    }
    Ok(match p.get("tooth") {
        Value::Field(f) => {
            let f = Arc::clone(f);
            Paper::from_fields(Some(Arc::clone(&f)), Some(f), None, 0.5, absorb_const, ppi, origin, density)
        }
        v => Paper::from_fields(None, None, None, v.as_f64().unwrap_or(0.5) as f32, absorb_const, ppi, origin, density),
    })
}

fn draw(ctx: &mut OpCtx, p: &Params, mut m: Medium, tilt: f32, absorb_fallback: Option<f32>) -> Result<Value> {
    let tol = flatten_tol(ctx);
    let strokes = input::strokes_with_tol(p.get("points"), tol, "points")?;
    let mut hand = hand(p, tilt)?;
    hand.doc = Some(ctx.canvas);
    let paper = paper(p, ctx, absorb_fallback)?;
    m.absorb = paper.max_absorbency();
    let layer = ctx.layer()?;
    engine::draw(layer, &m, &strokes, &hand, &paper)?;
    Ok(Value::None)
}

fn medium(ctx: &OpCtx, kind: Kind, color: Color, size_px: f32, absorb: f32) -> Medium {
    // A width of exactly zero draws nothing; any other is kept above a trace.
    let size_px = if size_px > 0.0 { size_px.max(1e-4) } else { 0.0 };
    Medium { kind, color, size_px, absorb, ppi: ppi(ctx) }
}

// ---- Stroke ops ----------------------------------------------------------------------

/// Ink pen.
pub const PEN: OpSpec = OpSpec {
    name: "pen",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Draws an ink line with a pen: a flexible pointed nib that swells with pressure, a broad calligraphy \
          edge, a brush pen, or an even technical pen. Ink pools where the pen slows and skips when the nib runs dry.",
    params: &[
        POINTS,
        ParamSpec::color("color", "#16161d").doc("Ink color."),
        size(
            "Width at full pressure (for a broad nib, the edge width), in document units. Default about 1 mm; \
              4 mm for broad, 0.5 mm for fine, 2.5 mm for brush.",
        ),
        ParamSpec::choice("nib", &Nib::NAMES, "pointed").doc(
            "pointed (flexible dip pen), broad (calligraphy edge at a fixed angle), brush (brush pen), or fine \
             (technical pen, one width).",
        ),
        ParamSpec::float("flex", 0.8).range(0.0, 1.0).sweep(0.0, 1.0).doc(
            "How far a pointed nib's tines spread under pressure: 0 a stiff nib with even width, 1 hairlines to \
             full swells.",
        ),
        ParamSpec::angle("angle", -0.7).geo(Geo::Angle).doc(
            "Angle of a broad nib's edge, radians clockwise from the x axis (y points down); -0.7 is the usual \
             40-degree hand.",
        ),
        load(0.85, "Ink on the nib: 1 full and wet, lower runs dry and skips over the paper's tooth."),
        ParamSpec::float("pool", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much ink pools where the pen slows, at the ends and along the edges of wide marks."),
        ABSORBENCY,
        PRESSURE,
        PROFILE,
        SPEED,
        SMOOTH,
        WOBBLE,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: pen_op,
};

fn pen_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let nib = Nib::from_name(p.s("nib"));
    let default = match nib {
        Nib::Pointed => 0.045,
        Nib::Broad => 0.16,
        Nib::Brush => 0.1,
        Nib::Fine => 0.02,
    };
    let kind = Kind::Pen {
        nib,
        flex: p.f("flex") as f32,
        load: p.f("load") as f32,
        pool: p.f("pool") as f32,
        angle: p.angle("angle") as f32,
    };
    let m = medium(ctx, kind, p.color("color"), size_px(p, ctx, default), 0.3);
    draw(ctx, p, m, 0.0, None)
}

/// Bristle brush.
pub const BRUSH: OpSpec = OpSpec {
    name: "brush",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Paints with a loaded bristle brush: sumi ink (transparent, streaked by bristles, breaking into dry brush \
          as the paint runs out or the hand speeds up) or gouache (opaque, slightly streaked).",
    params: &[
        POINTS,
        ParamSpec::color("color", "#121214").doc("Paint color."),
        size("Width at full pressure, in document units. Default about 8 mm."),
        ParamSpec::choice("paint", &["ink", "gouache"], "ink").doc("ink (transparent sumi ink) or gouache (opaque)."),
        ParamSpec::int("bristles", 48)
            .range(4.0, 400.0)
            .sweep(8.0, 160.0)
            .doc("Bristles across the brush: fewer gives coarse streaks, more a smoother mark."),
        load(0.75, "Paint in the brush: 1 fully loaded, lower runs dry sooner into broken dry-brush texture."),
        ParamSpec::float("water", 0.3)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Water in the paint: ink grows paler and bleeds softly into the paper; gouache flows smoother."),
        ABSORBENCY,
        PRESSURE,
        PROFILE,
        SPEED,
        SMOOTH,
        WOBBLE,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: brush_op,
};

fn brush_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let kind = Kind::Brush {
        gouache: p.s("paint") == "gouache",
        bristles: p.i("bristles") as f32,
        load: p.f("load") as f32,
        water: p.f("water") as f32,
    };
    let m = medium(ctx, kind, p.color("color"), size_px(p, ctx, 0.32), 0.3);
    draw(ctx, p, m, 0.0, None)
}

fn dry_op(ctx: &mut OpCtx, p: &Params, kind: Dry, default_in: f32) -> Result<Value> {
    let dust = if matches!(kind, Dry::Charcoal | Dry::Pastel) { p.f("dust") as f32 } else { 0.0 };
    let k = Kind::Dry { kind, softness: p.f("softness") as f32, dust };
    let m = medium(ctx, k, p.color("color"), size_px(p, ctx, default_in), 0.0);
    let side = p.f("side") as f32;
    draw(ctx, p, m, side, Some(0.0))
}

/// Graphite pencil.
pub const PENCIL: OpSpec = OpSpec {
    name: "pencil",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Draws with a graphite pencil: graphite catches on the peaks of the paper's tooth, darker and deeper \
          with pressure and softer leads; on its side it shades in broad grainy bands.",
    params: &[
        POINTS,
        ParamSpec::color("color", "#2b2b30").doc("Graphite color."),
        size("Width of the point, in document units. Default about 0.7 mm; laid on its side the mark widens."),
        softness(0.5),
        SIDE,
        PRESSURE,
        PROFILE,
        SPEED,
        SMOOTH,
        WOBBLE,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: |c, p| dry_op(c, p, Dry::Pencil, 0.028),
};

/// Charcoal.
pub const CHARCOAL: OpSpec = OpSpec {
    name: "charcoal",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Draws with charcoal: broad, deep black, crumbly at the edges, skipping over the paper's tooth at light \
          pressure, and shedding dust around the stroke.",
    params: &[
        POINTS,
        ParamSpec::color("color", "#141414").doc("Charcoal color."),
        size("Width of the stick's end, in document units. Default about 3 mm."),
        softness(0.6),
        SIDE,
        DUST,
        PRESSURE,
        PROFILE,
        SPEED,
        SMOOTH,
        WOBBLE,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: |c, p| dry_op(c, p, Dry::Charcoal, 0.12),
};

/// Chalk or soft pastel.
pub const PASTEL: OpSpec = OpSpec {
    name: "pastel",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Draws with chalk or soft pastel: opaque color that sits on the peaks of the paper's tooth and skips the \
          valleys, with crumbly edges and dust. Shows light on dark paper.",
    params: &[
        POINTS,
        ParamSpec::color("color", "#f3efe4").doc("Pastel color."),
        size("Width of the stick's end, in document units. Default about 4 mm."),
        softness(0.5),
        SIDE,
        DUST,
        PRESSURE,
        PROFILE,
        SPEED,
        SMOOTH,
        WOBBLE,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: |c, p| dry_op(c, p, Dry::Pastel, 0.16),
};

/// Wax crayon.
pub const CRAYON: OpSpec = OpSpec {
    name: "crayon",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Draws with a wax crayon: waxy, nearly opaque color that skips the paper's valleys, streaked along the \
          direction of travel; fills in as pressure builds.",
    params: &[
        POINTS,
        ParamSpec::color("color", "#2c5fb4").doc("Crayon color."),
        size("Width of the crayon tip, in document units. Default about 2.5 mm."),
        softness(0.4),
        SIDE,
        PRESSURE,
        PROFILE,
        SPEED,
        SMOOTH,
        WOBBLE,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: |c, p| dry_op(c, p, Dry::Crayon, 0.1),
};

/// Felt marker.
pub const MARKER: OpSpec = OpSpec {
    name: "marker",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Draws with a felt-tip marker: flat translucent dye that darkens where strokes overlap, with ink blots \
          where the tip rests and streaks as the marker runs dry. Bullet or chisel tip.",
    params: &[
        POINTS,
        ParamSpec::color("color", "#2a6fdb").doc("Ink color."),
        size("Tip width (a chisel's broad edge), in document units. Default 2 mm bullet, 5 mm chisel."),
        ParamSpec::choice("tip", &["bullet", "chisel"], "bullet").doc("bullet (round) or chisel (flat edge)."),
        ParamSpec::angle("angle", -0.7)
            .geo(Geo::Angle)
            .doc("Angle of a chisel's edge, radians clockwise from the x axis."),
        load(0.9, "Ink in the marker: 1 fresh, lower streaks and fades like a marker running dry."),
        ABSORBENCY,
        PRESSURE,
        PROFILE,
        SPEED,
        SMOOTH,
        WOBBLE,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: marker_op,
};

fn marker_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let chisel = p.s("tip") == "chisel";
    let kind = Kind::Marker { chisel, angle: p.angle("angle") as f32, load: p.f("load") as f32, highlighter: false };
    let m = medium(ctx, kind, p.color("color"), size_px(p, ctx, if chisel { 0.2 } else { 0.08 }), 0.3);
    draw(ctx, p, m, 0.0, None)
}

/// Highlighter.
pub const HIGHLIGHTER: OpSpec = OpSpec {
    name: "highlighter",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Draws with a highlighter: a wide chisel of bright translucent ink that tints what is beneath, darker \
          where passes overlap and where the tip rests.",
    params: &[
        POINTS,
        ParamSpec::color("color", "#fff13a").doc("Ink color."),
        size("Width of the chisel edge, in document units. Default about 5 mm."),
        ParamSpec::angle("angle", -1.35)
            .geo(Geo::Angle)
            .doc("Angle of the chisel's edge, radians clockwise from the x axis."),
        load(1.0, "Ink in the highlighter: lower streaks like one running dry."),
        PRESSURE,
        PROFILE,
        SPEED,
        SMOOTH,
        WOBBLE,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: highlighter_op,
};

fn highlighter_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let kind =
        Kind::Marker { chisel: true, angle: p.angle("angle") as f32, load: p.f("load") as f32, highlighter: true };
    let m = medium(ctx, kind, p.color("color"), size_px(p, ctx, 0.2), 0.1);
    draw(ctx, p, m, 0.0, Some(0.1))
}

/// Airbrush and spray.
pub const AIRBRUSH: OpSpec = OpSpec {
    name: "airbrush",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Sprays paint: a soft-edged band that builds up where the hand lingers, from a smooth airbrush to a \
          speckled spray can.",
    params: &[
        POINTS,
        ParamSpec::color("color", "#1c1c22").doc("Paint color."),
        size("Width of the spray cone at full pressure, in document units. Default about 12 mm."),
        ParamSpec::float("flow", 0.5).range(0.0, 1.0).sweep(0.1, 1.0).doc("Paint per pass."),
        ParamSpec::float("spray", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("0 a smooth airbrush; toward 1 coarser droplets, like a spray can."),
        PRESSURE,
        PROFILE,
        SPEED,
        SMOOTH,
        WOBBLE,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: airbrush_op,
};

fn airbrush_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let kind = Kind::Airbrush { flow: p.f("flow") as f32, spray: p.f("spray") as f32 };
    let m = medium(ctx, kind, p.color("color"), size_px(p, ctx, 0.48), 0.0);
    draw(ctx, p, m, 0.0, Some(0.0))
}

const PIGMENT: ParamSpec = ParamSpec::float("pigment", 0.6)
    .range(0.0, 2.0)
    .sweep(0.1, 1.2)
    .doc("Pigment strength: low for a pale tint, 1 for the full color, higher for a dense, dark wash.");
const WATER: ParamSpec = ParamSpec::float("water", 0.5)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("Water in the brush: wetter washes are paler, spread further and dry with wider edges.");
const GRANULATION: ParamSpec = ParamSpec::float("granulation", 0.4)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("How much pigment settles into the paper's valleys.");
const EDGE: ParamSpec =
    ParamSpec::float("edge", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("Darkening along the edge where the wash dried.");
const WET: ParamSpec = ParamSpec::float("paper_wetness", 0.0).range(0.0, 1.0).doc(
    "How wet the paper is, 0 (dry) to 1 (soaked); from 0.5 the paint goes on wet-in-wet: edges bloom outward \
         and soften instead of drying crisp. The bloom runs about 3 to 4 mm (0.15 inch) past the shape whatever \
         its size, so a petal under 1 cm is mostly bloom and shapes closer than about 8 mm run together. For crisp \
         small shapes over a soft ground, lay a wet underpainting first and the shapes dry on top: \
         p.wash(dd.Path.circle(500, 500, 180), paper_wetness=1); p.wash(dd.Path.circle(500, 500, 40)).",
);

/// Whether the paper is wet enough to paint wet-in-wet.
fn wet_paper(p: &Params) -> bool {
    p.f("paper_wetness") >= 0.5
}

/// Watercolor strokes.
pub const WATERCOLOR: OpSpec = OpSpec {
    name: "watercolor",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Paints transparent watercolor strokes that dry with a darker edge and granulate into the paper. Strokes \
          given together are wet together and merge; a later call glazes over dry paint.",
    params: &[
        POINTS,
        ParamSpec::color("color", "#2f6aa3").doc("Pigment color (its full strength on white)."),
        size("Brush width at full pressure, in document units. Default about 9 mm."),
        PIGMENT,
        WATER,
        GRANULATION,
        EDGE,
        WET,
        PRESSURE,
        PROFILE,
        SPEED,
        SMOOTH,
        WOBBLE,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: watercolor_op,
};

fn watercolor_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let kind = Kind::Watercolor {
        pigment: p.f("pigment") as f32,
        water: p.f("water") as f32,
        granulation: p.f("granulation") as f32,
        edge: p.f("edge") as f32,
        wet: wet_paper(p),
    };
    let m = medium(ctx, kind, p.color("color"), size_px(p, ctx, 0.36), 0.3);
    draw(ctx, p, m, 0.0, Some(0.3))
}

const SHAPE: ParamSpec = ParamSpec::new("shape", ParamKind::Any, DefaultValue::Required).placed().doc(
    "The area to fill: an (N, 2) array of polygon points in document units, a Path object, an SVG path string, \
     a list of polygons (holes by the even-odd rule), or letter outlines from text_paths().",
);

/// Flat or graded wash.
pub const WASH: OpSpec = OpSpec {
    name: "wash",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Fills a shape with a watercolor wash, flat or graded, with a darker dried edge and granulation; on wet \
          paper the edges bloom softly.",
    params: &[
        SHAPE,
        ParamSpec::color("color", "#2f6aa3").doc("Pigment color."),
        PIGMENT,
        ParamSpec::float("grade", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("0 a flat wash; toward 1 the wash fades out across the shape."),
        ParamSpec::angle("angle", FRAC_PI_2)
            .geo(Geo::Angle)
            .doc("Direction a graded wash fades toward, radians clockwise from the x axis (pi/2 fades downward)."),
        WATER,
        GRANULATION,
        EDGE,
        WET,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: wash_op,
};

fn wash_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let tol = flatten_tol(ctx);
    let shapes = input::shapes_with_tol(p.get("shape"), tol, "shape")?;
    let paper = paper(p, ctx, Some(0.3))?;
    let ppi = ppi(ctx);
    let seed = p.seed("seed");
    let (water, granulation, edge, wet) =
        (p.f("water") as f32, p.f("granulation") as f32, p.f("edge") as f32, wet_paper(p));
    let m = medium(
        ctx,
        Kind::Watercolor { pigment: p.f("pigment") as f32, water, granulation, edge, wet },
        p.color("color"),
        0.3 * ppi,
        paper.max_absorbency(),
    );
    let (pigment, grade, angle) = (p.f("pigment") as f32, p.f("grade") as f32, p.angle("angle"));
    let layer = ctx.layer()?;
    let (ox, oy, d) = (layer.origin.0, layer.origin.1, layer.density);
    let px: Vec<Vec<[f64; 2]>> =
        shapes.iter().map(|s| s.iter().map(|q| [(q[0] - ox) * d, (q[1] - oy) * d]).collect()).collect();
    let r_px = 0.12 * ppi;
    let pad = (if wet { ((0.35 + 0.65 * water) * r_px * 0.9 + 0.01 * ppi) * 3.0 } else { 0.0 }) + 0.03 * ppi + 2.0;
    let Some(cov) = fill::coverage(&px, pad as f64, layer.width, layer.height) else { return Ok(Value::None) };
    // Grade along the direction over the shape's extent.
    let (dx, dy) = (angle.cos() as f32, angle.sin() as f32);
    let proj = |x: f64, y: f64| x as f32 * dx + y as f32 * dy;
    let (lo, hi) = px.iter().flatten().fold((f32::MAX, f32::MIN), |(lo, hi), q| {
        let v = proj(q[0], q[1]);
        (lo.min(v), hi.max(v))
    });
    let n = doodla_core::noise::Noise::new(seed ^ 0x3a51);
    let (gx0, gy0) = ((ox * d) as f32, (oy * d) as f32);
    let mut water_buf = vec![0.0f32; cov.w * cov.h];
    let mut pig = vec![0.0f32; cov.w * cov.h];
    // A slightly irregular edge where the brush followed the outline.
    let mut soft_edge = cov.data.clone();
    doodla_core::blur::gaussian_planes::<1>(
        &mut soft_edge,
        cov.w,
        cov.h,
        0.8 + 0.004 * ppi,
        0.8 + 0.004 * ppi,
        doodla_core::blur::Edge::Extend,
    );
    let w = cov.w;
    doodla_core::par::rows_mut(&mut water_buf, w, |ry, row| {
        let y = (cov.y0 + ry) as f32 + 0.5;
        for (k, out) in row.iter_mut().enumerate() {
            let x = (cov.x0 + k) as f32 + 0.5;
            let (ix, iy) = ((x + gx0) / ppi, (y + gy0) / ppi);
            let e = soft_edge[ry * w + k]
                + 0.20 * n.gradient2((ix / 0.06) as f64, (iy / 0.06) as f64)
                + 0.07 * n.gradient2((ix / 0.015) as f64, (iy / 0.015) as f64);
            *out = ((e - 0.5) * 3.0 + 0.5).clamp(0.0, 1.0);
        }
    });
    doodla_core::par::rows_mut(&mut pig, w, |ry, row| {
        let y = (cov.y0 + ry) as f32 + 0.5;
        for (k, out) in row.iter_mut().enumerate() {
            let x = (cov.x0 + k) as f32 + 0.5;
            let wc = water_buf[ry * w + k];
            if wc <= 0.0 {
                continue;
            }
            let t = if hi > lo { ((proj(x as f64, y as f64) - lo) / (hi - lo)).clamp(0.0, 1.0) } else { 0.0 };
            let g = 1.0 - grade * t.powf(0.8);
            let (ix, iy) = ((x + gx0) / ppi, (y + gy0) / ppi);
            // Smooth, gentle large-scale tonal drift across the wash.
            let wx = ix + 0.20 * n.gradient2((ix / 0.70) as f64 + 3.1, (iy / 0.70) as f64 - 1.7);
            let wy = iy + 0.20 * n.gradient2((ix / 0.70) as f64 - 4.4, (iy / 0.70) as f64 + 6.2);
            let drift = 0.5
                + 0.5
                    * (0.70 * n.gradient2((wx / 0.85) as f64 + 5.0, (wy / 0.85) as f64)
                        + 0.30 * n.gradient2((wx / 0.36) as f64 - 2.0, (wy / 0.36) as f64 + 4.0));
            *out = wc * pigment * g * (0.88 + 0.24 * drift);
        }
    });
    let wet_p = Wet { water, granulation, edge, wet, r_px };
    engine::wet_layer(layer, &m, &wet_p, cov.x0, cov.y0, cov.w, cov.h, water_buf, pig, None, &paper, seed);
    Ok(Value::None)
}

// ---- Fills with strokes ----------------------------------------------------------------

const MEDIA: [&str; 8] = ["pencil", "pen", "fineliner", "charcoal", "pastel", "crayon", "marker", "brush"];

/// A medium with its everyday defaults, for fills.
fn default_medium(ctx: &OpCtx, name: &str, color: Option<Color>, size: Option<f32>) -> (Medium, f32) {
    let ppi = ppi(ctx);
    let (kind, col, size_in, side) = match name {
        "pen" => (Kind::Pen { nib: Nib::Pointed, flex: 0.5, load: 0.85, pool: 0.3, angle: -0.7 }, "#16161d", 0.02, 0.0),
        "fineliner" => {
            (Kind::Pen { nib: Nib::Fine, flex: 0.0, load: 0.95, pool: 0.2, angle: 0.0 }, "#16161d", 0.012, 0.0)
        }
        "charcoal" => (Kind::Dry { kind: Dry::Charcoal, softness: 0.6, dust: 0.3 }, "#141414", 0.06, 0.0),
        "pastel" => (Kind::Dry { kind: Dry::Pastel, softness: 0.5, dust: 0.3 }, "#f3efe4", 0.07, 0.0),
        "crayon" => (Kind::Dry { kind: Dry::Crayon, softness: 0.4, dust: 0.0 }, "#2c5fb4", 0.06, 0.0),
        "marker" => (Kind::Marker { chisel: false, angle: -0.7, load: 0.9, highlighter: false }, "#2a6fdb", 0.07, 0.0),
        "brush" => (Kind::Brush { gouache: false, bristles: 24.0, load: 0.8, water: 0.3 }, "#121214", 0.08, 0.0),
        _ => (Kind::Dry { kind: Dry::Pencil, softness: 0.5, dust: 0.0 }, "#2b2b30", 0.022, 0.0),
    };
    let color = color.unwrap_or_else(|| Color::parse(col).unwrap_or(Color::BLACK));
    let size_px = size.unwrap_or(size_in * ppi);
    let absorb = if matches!(kind, Kind::Pen { .. } | Kind::Marker { .. } | Kind::Brush { .. }) { 0.2 } else { 0.0 };
    let size_px = if size_px > 0.0 { size_px.max(1e-4) } else { 0.0 };
    (Medium { kind, color, size_px, absorb, ppi }, side)
}

/// Fill a shape with strokes.
pub const HATCH: OpSpec = OpSpec {
    name: "hatch",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Fills a shape by hand with a medium: parallel hatching, cross-hatching, a back-and-forth scribble, or \
          stipple dots. Lines are slightly irregular, overshoot or stop short, and taper like real strokes.",
    params: &[
        SHAPE,
        ParamSpec::choice("medium", &MEDIA, "pencil")
            .doc("The tool: pencil, pen, fineliner, charcoal, pastel, crayon, marker or brush."),
        ParamSpec::choice("style", &Style::NAMES, "hatch").doc("hatch, crosshatch, scribble or stipple."),
        ParamSpec::new("spacing", ParamKind::Length, DefaultValue::None).range(1e-3, 1e7).sweep(4.0, 40.0).doc(
            "Distance between strokes (or dots), in document units. Default a little over twice the stroke width.",
        ),
        ParamSpec::angle("angle", -FRAC_PI_4)
            .geo(Geo::Angle)
            .doc("Stroke direction, radians clockwise from the x axis (y points down); -pi/4 rises to the right."),
        ParamSpec::float("jitter", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How loose the hand is: 0 ruled and even, 1 sketchy."),
        ParamSpec::new("color", ParamKind::Color, DefaultValue::None)
            .doc("Color; defaults to the medium's usual color."),
        size("Stroke width, in document units. Defaults to the medium's usual fine width."),
        ParamSpec::float("pressure", 0.7).range(0.0, 1.0).sweep(0.2, 1.0).doc("How hard each stroke is pressed."),
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: hatch_op,
};

fn hatch_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let tol = flatten_tol(ctx);
    let shapes = input::shapes_with_tol(p.get("shape"), tol, "shape")?;
    let color = p.is_set("color").then(|| p.color("color"));
    let size = p.is_set("tip_width").then(|| p.len("tip_width") as f32);
    let medium_name = p.s("medium").to_string();
    let (mut m, side) = default_medium(ctx, &medium_name, color, size);
    let style = Style::from_name(p.s("style"));
    let density = ctx.density;
    let spacing = if p.is_set("spacing") {
        p.f("spacing")
    } else {
        let base = (m.size_px as f64 / density) * 2.3 + 0.012 * ctx.inch;
        if style == Style::Stipple { base * 0.8 } else { base }
    };
    let seed = p.seed("seed");
    let level = p.f("pressure") as f32;
    let lines = fill::lines(&shapes, style, spacing, p.angle("angle"), p.f("jitter"), seed)?;
    let strokes: Vec<input::StrokeIn> = lines
        .into_iter()
        .map(|l| input::StrokeIn {
            pts: l.iter().map(|q| [q[0], q[1]]).collect(),
            pressure: Some(l.iter().map(|q| (q[2] as f32 * level).clamp(0.0, 1.0)).collect()),
            ..Default::default()
        })
        .collect();
    let hand = Hand {
        pressure: PerPoint::Const(level),
        profile: Profile::Natural,
        speed: if style == Style::Scribble { 0.65 } else { 0.55 },
        smooth: if style == Style::Scribble { 0.7 } else { 0.0 },
        wobble: 0.0,
        tilt: side,
        seed,
        doc: Some(ctx.canvas),
    };
    let paper = paper(p, ctx, Some(m.absorb))?;
    m.absorb = paper.max_absorbency();
    let layer = ctx.layer()?;
    engine::draw(layer, &m, &strokes, &hand, &paper)?;
    Ok(Value::None)
}

/// Fill paths as arrays.
pub const HATCH_LINES: OpSpec = OpSpec {
    name: "hatch_lines",
    family: "strokes",
    kind: OpKind::Constructor,
    doc: "Returns hand-drawn fill paths for a shape as a list of (N, 3) arrays of x, y, pressure, ready to pass \
          as points to any stroke op (use smooth=0.7 for scribbles).",
    params: &[
        SHAPE,
        ParamSpec::choice("style", &Style::NAMES, "hatch").doc("hatch, crosshatch, scribble or stipple."),
        ParamSpec::new("spacing", ParamKind::Length, DefaultValue::None)
            .range(1e-3, 1e7)
            .sweep(4.0, 40.0)
            .doc("Distance between strokes, in document units. Default about 1.5 mm."),
        ParamSpec::angle("angle", -FRAC_PI_4).doc("Stroke direction, radians clockwise from the x axis."),
        ParamSpec::float("jitter", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("How loose the hand is."),
        SEED,
    ],
    run: hatch_lines_op,
};

fn hatch_lines_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let tol = flatten_tol(ctx);
    let shapes = input::shapes_with_tol(p.get("shape"), tol, "shape")?;
    let spacing = if p.is_set("spacing") { p.f("spacing") } else { 0.06 * ctx.inch };
    let lines =
        fill::lines(&shapes, Style::from_name(p.s("style")), spacing, p.angle("angle"), p.f("jitter"), p.seed("seed"))?;
    Ok(Value::List(lines.iter().map(|l| input::to_array(l)).collect()))
}

// ---- Smudge and erase ------------------------------------------------------------------------

/// Smudge.
pub const SMUDGE: OpSpec = OpSpec {
    name: "smudge",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Smudges what is already drawn along a path, like a finger or blending stump: picks up pigment and drags \
          it, softening and blending.",
    params: &[
        POINTS,
        size("Width of the finger or stump, in document units. Default about 8 mm."),
        ParamSpec::float("strength", 0.6).range(0.0, 1.0).sweep(0.1, 1.0).doc("How much pigment is dragged along."),
        PRESSURE,
        PROFILE,
        SMOOTH,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: smudge_op,
};

fn smudge_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let tol = flatten_tol(ctx);
    let strokes = input::strokes_with_tol(p.get("points"), tol, "points")?;
    let size = size_px(p, ctx, 0.32);
    let (pressure, profile) = match p.get("pressure") {
        Value::Str(s) if s == "direction" || s == "script" => (PerPoint::Const(1.0), Profile::Script),
        other => (input::per_point(other, "smudge: pressure", 0.7)?, Profile::from_name(p.s("profile"))),
    };
    pressure.check(&strokes, "smudge: pressure")?;
    if size <= 0.0 {
        return Ok(Value::None);
    }
    let paper = paper(p, ctx, Some(0.0))?;
    let strength = p.f("strength") as f32;
    let ppi = ppi(ctx);
    let (smooth, seed) = (p.f("smooth") as f32, p.seed("seed"));
    let doc = ctx.canvas;
    let layer = ctx.layer()?;
    let margin = size as f64 * 0.6 + 2.5 * smooth as f64 * (1.5 * size as f64 + 0.03 * ppi as f64) + 4.0;
    for (i, s) in strokes.iter().enumerate() {
        let o = path::TrackOpts {
            origin: layer.origin,
            density: layer.density,
            px_per_inch: ppi,
            size_px: size,
            smooth,
            wobble: 0.0,
            profile,
            pressure: pressure.level(),
            speed: 0.5,
            tilt: 0.0,
            seed: seed ^ i as u64,
            clip: Some(engine::trim_box(layer, Some(doc), margin)),
        };
        if let Some(t) = path::build(s, pressure.list(i), &o, |q| size * 0.5 * (0.8 + 0.2 * q.p))? {
            smudge::smudge(layer, &t, strength, &paper);
        }
    }
    Ok(Value::None)
}

/// Erase.
pub const ERASE: OpSpec = OpSpec {
    name: "erase",
    family: "strokes",
    kind: OpKind::Material,
    doc: "Erases along a path like a rubber eraser: lifts pigment, leaving a little in the paper's valleys on \
          light passes. Erases to transparency, or to a ground color for drawings made directly on the paper.",
    params: &[
        POINTS,
        size("Width of the eraser, in document units. Default about 5 mm."),
        ParamSpec::float("strength", 0.9).range(0.0, 1.0).sweep(0.2, 1.0).doc("How much one pass lifts."),
        ParamSpec::new("ground", ParamKind::Color, DefaultValue::None)
            .doc("Color erasing reveals (the paper); by default erased areas become transparent."),
        PRESSURE,
        PROFILE,
        SMOOTH,
        TOOTH,
        PAPER_SHEET,
        SEED,
    ],
    run: erase_op,
};

fn erase_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let ground = p.is_set("ground").then(|| p.color("ground"));
    let kind = Kind::Erase { strength: p.f("strength") as f32, ground };
    let m = medium(ctx, kind, Color::BLACK, size_px(p, ctx, 0.2), 0.0);
    let tol = flatten_tol(ctx);
    let strokes = input::strokes_with_tol(p.get("points"), tol, "points")?;
    let (pressure, profile) = match p.get("pressure") {
        Value::Str(s) if s == "direction" || s == "script" => (PerPoint::Const(1.0), Profile::Script),
        other => (input::per_point(other, "erase: pressure", 0.7)?, Profile::from_name(p.s("profile"))),
    };
    let hand = Hand {
        pressure,
        profile,
        speed: 0.5,
        smooth: p.f("smooth") as f32,
        wobble: 0.0,
        tilt: 0.0,
        seed: p.seed("seed"),
        doc: Some(ctx.canvas),
    };
    let paper = paper(p, ctx, Some(0.0))?;
    let layer = ctx.layer()?;
    engine::draw(layer, &m, &strokes, &hand, &paper)?;
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Layer;
    use doodla_core::op::{Array, Env, Target};

    fn line(x0: f32, y0: f32, x1: f32, y1: f32, n: usize) -> Value {
        let mut data = Vec::new();
        for i in 0..n {
            let t = i as f32 / (n - 1) as f32;
            data.extend([x0 + (x1 - x0) * t, y0 + (y1 - y0) * t]);
        }
        Value::Array(Array { shape: vec![n, 2], data })
    }

    fn call(op: &str, layer: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call(op, Target::Layer(layer), args, Env::default()).unwrap();
    }

    fn ink(layer: &Layer) -> f32 {
        layer.data.chunks_exact(4).map(|p| 3.0 - p[0] - p[1] - p[2]).sum()
    }

    #[test]
    fn every_stroke_op_marks_white_paper() {
        for op in ["pen", "brush", "pencil", "charcoal", "crayon", "marker", "highlighter", "airbrush", "watercolor"] {
            let mut l = Layer::filled(200, 80, 1.0, Color::WHITE);
            call(op, &mut l, vec![("points", line(20.0, 40.0, 180.0, 40.0, 8)), ("tip_width", Value::Float(10.0))]);
            assert!(ink(&l) > 50.0, "{op} left no mark: {}", ink(&l));
            assert!(l.data.iter().all(|v| v.is_finite()), "{op} wrote a non-finite value");
        }
        let mut l = Layer::filled(200, 80, 1.0, Color::BLACK);
        call("pastel", &mut l, vec![("points", line(20.0, 40.0, 180.0, 40.0, 8)), ("tip_width", Value::Float(10.0))]);
        assert!(l.data.chunks_exact(4).map(|p| p[0]).sum::<f32>() > 50.0);
    }

    #[test]
    fn strokes_are_deterministic_and_seeded() {
        let draw = |seed: i64| {
            let mut l = Layer::filled(160, 60, 1.0, Color::WHITE);
            call(
                "brush",
                &mut l,
                vec![
                    ("points", line(10.0, 30.0, 150.0, 30.0, 4)),
                    ("seed", Value::Int(seed)),
                    ("load", Value::Float(0.3)),
                ],
            );
            l
        };
        let (a, b, c) = (draw(1), draw(1), draw(2));
        assert_eq!(a.data, b.data);
        assert_ne!(a.data, c.data);
        let one = doodla_core::par::with_threads(1, || draw(1));
        assert_eq!(a.data, one.data);
    }

    #[test]
    fn fills_and_erase() {
        let square =
            Value::Array(Array { shape: vec![4, 2], data: vec![20.0, 20.0, 120.0, 20.0, 120.0, 100.0, 20.0, 100.0] });
        for style in ["hatch", "crosshatch", "scribble", "stipple"] {
            let mut l = Layer::filled(140, 120, 1.0, Color::WHITE);
            call(
                "hatch",
                &mut l,
                vec![
                    ("shape", square.clone()),
                    ("style", Value::Str(style.into())),
                    ("medium", Value::Str("pen".into())),
                ],
            );
            assert!(ink(&l) > 100.0, "{style}");
        }
        let mut l = Layer::filled(140, 120, 1.0, Color::WHITE);
        call("wash", &mut l, vec![("shape", square.clone()), ("grade", Value::Float(0.8))]);
        let top = 1.0 - l.pixel(70, 30)[0];
        let bottom = 1.0 - l.pixel(70, 92)[0];
        assert!(top > bottom * 1.5, "{top} {bottom}");
        let before = ink(&l);
        call(
            "erase",
            &mut l,
            vec![
                ("points", line(10.0, 60.0, 130.0, 60.0, 4)),
                ("ground", Value::Str("white".into())),
                ("tip_width", Value::Float(20.0)),
            ],
        );
        assert!(ink(&l) < before * 0.9);
    }
}
