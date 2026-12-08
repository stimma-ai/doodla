//! The `marble` family: both traditional Ebru paper marbling and geological stone marble.
//!
//! Paper marbling (inks floated on a bath, combed, stirred and blown with exact
//! closed-form deformations, then lifted onto paper):
//! - `marble_bath(...)` makes a [`bath::Bath`] object; its methods (`drop`,
//!   `sprinkle`, `rings`, `tine`, `comb`, `stir`, `vortex`, `stylus`, `spiral`,
//!   `blow`, `rock`, `pattern`) add operations and return the bath for chaining.
//! - `marble(...)` is a material: it renders a bath, or a named traditional
//!   pattern, onto a layer.
//!
//! Geological stone marble (architectural countertops and metamorphic slabs):
//! - `marble_stone(...)` is a material: it renders realistic stone marble
//!   (`carrara`, `calacatta`, `calacatta_gold`, `nero_marquina`, `verde_alpi`,
//!   `emperador`) with mineral strata, smoky dolomite halos, tectonic fissures,
//!   crystalline grain, and a `polished` or `honed` surface finish.
//!
//! See `bath` and `render` for paper marbling, and `stone` for geological stone marble.

pub mod bath;
pub mod patterns;
pub mod render;
pub mod stone;

use bath::Bath;
use doodla_core::op::{
    DefaultValue, Object, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value, to_color,
};
use doodla_core::{Color, Error, Rect, Result};
use patterns::{Order, PATTERNS};
use std::f32::consts::TAU;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [
        MARBLE_BATH,
        MARBLE,
        stone::MARBLE_STONE,
        DROP,
        SPRINKLE,
        RINGS,
        TINE,
        COMB,
        BOUQUET_COMB,
        STIR,
        VORTEX,
        STYLUS,
        SPIRAL,
        BLOW,
        ROCK,
        PATTERN,
        INFO,
    ] {
        reg.add(op);
        // Rendering traces each pixel back on its own (and stone marble computes
        // its own 1-pixel document-space height border), and every bath, pattern,
        // and tiled slab is laid out on the whole document (`ctx.canvas`), so each
        // output pixel depends only on its own document point. Methods and the
        // constructor draw nothing.
        reg.set_reach(op.name, Reach::Local);
    }
}

/// The whole document, or the target when there is none.
fn document(ctx: &OpCtx) -> Option<Rect> {
    [ctx.canvas, ctx.extent].into_iter().find(|r| r.w > 0.0 && r.h > 0.0)
}

const FAMILY: &str = "marble";

/// Largest coordinate, in document units, a bath accepts: far beyond any document,
/// and small enough that positions keep sub-unit precision in single floats.
const COORD: f64 = 1e7;

/// Largest angle in radians (about 1600 turns).
const ANGLE: f64 = 1e4;
const OBJ: &str = "bath";

/// The palette used when none is given: indigo, verdigris, madder, ochre and cream,
/// in the order they are sprinkled.
const DEFAULT_PALETTE: [(&str, f32); 5] =
    [("#1c2a4a", 0.6), ("#2f5a52", 0.7), ("#a5402d", 1.0), ("#d2a04a", 1.0), ("#ece2c8", 1.3)];

const COLORS_DOC: &str = "Palette: a list of colors, each optionally paired with a weight, e.g. \
     ['#1c2a4a', ('#d2a04a', 2)]. Weights set each color's share of the area. 'clear' is bare water.";

// ---------------------------------------------------------------------------
// Argument helpers

fn parse_color(v: &Value, op: &str) -> Result<Color> {
    if let Value::Str(s) = v {
        let l = s.trim().to_ascii_lowercase();
        if l == "clear" || l == "none" || l == "water" {
            return Ok(Color::TRANSPARENT);
        }
    }
    to_color(v).map_err(|e| Error::new(e.kind, format!("{op}: {}", e.message)))
}

/// A list of colors with optional weights, from `colors=` and `weights=`.
fn parse_palette(colors: &Value, weights: &Value, op: &str) -> Result<Option<Vec<(Color, f32)>>> {
    let items = match colors {
        Value::None => return Ok(None),
        Value::List(items) => items.clone(),
        v @ (Value::Str(_) | Value::Color(_)) => vec![v.clone()],
        v => return Err(Error::type_(format!("{op}: colors expects a list of colors, got {}", v.type_name()))),
    };
    if items.is_empty() {
        return Err(Error::value(format!("{op}: colors is empty")));
    }
    doodla_core::op::check_count(op, "the number of colors", items.len(), bath::MAX_INKS / 2)?;
    let mut out = Vec::with_capacity(items.len());
    for it in &items {
        match it {
            Value::List(pair) if pair.len() == 2 && pair[0].as_f64().is_none() => {
                let w = pair[1].as_f64().ok_or_else(|| {
                    Error::type_(format!("{op}: a (color, weight) pair needs a number for the weight"))
                })?;
                out.push((parse_color(&pair[0], op)?, w));
            }
            v => out.push((parse_color(v, op)?, 1.0)),
        }
    }
    let mut out: Vec<(Color, f64)> = out;
    match weights {
        Value::None => {}
        Value::List(ws) => {
            if ws.len() != out.len() {
                return Err(Error::value(format!(
                    "{op}: weights has {} numbers but colors has {} entries",
                    ws.len(),
                    out.len()
                )));
            }
            for (o, w) in out.iter_mut().zip(ws) {
                o.1 = w.as_f64().ok_or_else(|| Error::type_(format!("{op}: weights must be numbers")))?;
            }
        }
        Value::Array(a) if a.data.len() == out.len() => {
            for (o, w) in out.iter_mut().zip(&a.data) {
                o.1 = *w as f64;
            }
        }
        v => return Err(Error::type_(format!("{op}: weights expects a list of numbers, got {}", v.type_name()))),
    }
    if out.iter().any(|o| !o.1.is_finite()) {
        return Err(Error::value(format!("{op}: weights must be finite numbers")));
    }
    // Only the proportions matter: scale them so the largest is 1, which keeps any
    // finite weights, however large or small, exact enough in single floats.
    let max = out.iter().map(|o| o.1).fold(0.0f64, f64::max);
    if max <= 0.0 {
        return Err(Error::value(format!("{op}: every weight is zero")));
    }
    Ok(Some(out.into_iter().map(|(c, w)| (c, (w.max(0.0) / max) as f32)).collect()))
}

fn default_palette() -> Vec<(Color, f32)> {
    DEFAULT_PALETTE.iter().map(|(c, w)| (Color::parse(c).expect("palette color"), *w)).collect()
}

fn opt_f(p: &Params, name: &str) -> Option<f32> {
    p.is_set(name).then(|| p.f(name) as f32)
}

fn opt_seed(p: &Params, name: &str) -> Option<u64> {
    match p.get(name) {
        Value::Int(v) => Some(*v as u64),
        _ => None,
    }
}

/// Runs `f` on the bath the method was called on and returns the bath.
fn with_bath(ctx: &OpCtx, f: impl FnOnce(&mut Bath) -> Result<()>) -> Result<Value> {
    let obj = ctx.object()?.clone();
    obj.with::<Bath, _>(f)??;
    Ok(Value::Object(obj))
}

fn region(p: &Params, b: &Bath, op: &str) -> Result<Rect> {
    if p.is_set("width") && p.is_set("height") {
        let x = opt_f(p, "x").unwrap_or(0.0) as f64;
        let y = opt_f(p, "y").unwrap_or(0.0) as f64;
        return Ok(Rect::new(x, y, p.f("width"), p.f("height")));
    }
    b.extent.ok_or_else(|| no_size(op))
}

fn no_size(op: &str) -> Error {
    Error::value(format!(
        "{op}: the bath has no size; make it inside a program, or pass width= and height= to marble_bath()"
    ))
}

fn inch_len(b: &Bath, p: &Params, name: &str, inches: f32) -> f32 {
    opt_f(p, name).unwrap_or(inches * b.inch as f32)
}

/// One ink from a `color=` argument: None picks from the palette by weight, a whole
/// number is a palette index, anything else is a color.
fn ink_arg(b: &mut Bath, v: &Value, op: &str) -> Result<u16> {
    match v {
        Value::None => {
            let u = b.next_rng(None).f32();
            Ok(b.pick(u))
        }
        Value::Int(i) => {
            let n = b.palette.len() as i64;
            if n == 0 {
                return Err(Error::value(format!("{op}: the bath has no palette")));
            }
            Ok(b.palette[i.rem_euclid(n) as usize].0)
        }
        v => {
            let c = parse_color(v, op)?;
            b.ink(c).map_err(|m| Error::value(format!("{op}: {m}")))
        }
    }
}

fn inks_arg(b: &mut Bath, colors: &Value, weights: &Value, op: &str) -> Result<Vec<(u16, f32)>> {
    match parse_palette(colors, weights, op)? {
        Some(list) => list.into_iter().map(|(c, w)| Ok((b.ink(c).map_err(|m| fail(op, m))?, w))).collect(),
        None => Ok(b.palette.clone()),
    }
}

/// An error from the bath's own checks, named for the op.
fn fail(op: &str, m: String) -> Error {
    Error::value(format!("{op}: {m}"))
}

/// Checks that one more step fits in the bath.
fn room(b: &Bath, op: &str) -> Result<()> {
    b.room(1).map_err(|m| fail(op, m))
}

// ---------------------------------------------------------------------------
// Constructor

/// `marble_bath`: a new bath.
pub const MARBLE_BATH: OpSpec = OpSpec {
    name: "marble_bath",
    family: FAMILY,
    kind: OpKind::Constructor,
    doc: "A marbling bath: a palette of floating inks you drop, comb, stir and blow, then lift onto a layer with \
          layer.marble(bath). Its methods return the bath, so calls chain: \
          `bath = dd.marble_bath(); p.marble(bath.sprinkle().comb(angle='90deg').comb())`. Lengths are document units; inside a program the bath \
          covers the canvas.",
    params: &[
        ParamSpec::new("colors", ParamKind::Any, DefaultValue::None).doc(
            "Palette: colors, each optionally paired with a weight; default indigo, verdigris, madder, ochre, cream.",
        ),
        ParamSpec::new("weights", ParamKind::Any, DefaultValue::None).doc("Weights for the colors, one per color."),
        ParamSpec::new("ground", ParamKind::Color, DefaultValue::None)
            .doc("Color of the bath where no ink lands; default none (the paper shows)."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e7).doc("Width of the bath when not in a program."),
        ParamSpec::length("height", 0.0).optional().range(0.0, 1e7).doc("Height of the bath when not in a program."),
        ParamSpec::seed("seed").doc("Seed for every random choice the bath makes."),
    ],
    run: marble_bath,
};

fn marble_bath(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let pal = parse_palette(p.get("colors"), p.get("weights"), "marble_bath")?.unwrap_or_else(default_palette);
    let ground = p.is_set("ground").then(|| p.color("ground"));
    let mut b = Bath::new(pal, ground, p.seed("seed"), ctx.inch);
    if p.is_set("width") && p.is_set("height") {
        b.extent = Some(Rect::new(0.0, 0.0, p.f("width"), p.f("height")));
    } else {
        b.extent = document(ctx);
    }
    Ok(Value::Object(Object::new(OBJ, b)))
}

// ---------------------------------------------------------------------------
// Methods

/// `bath.drop`.
pub const DROP: OpSpec = OpSpec {
    name: "bath.drop",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Drops one disc of ink. Everything already on the bath is pushed outward around it, keeping its area.",
    params: &[
        ParamSpec::length("x", 0.0).required().range(-COORD, COORD).doc("Center x."),
        ParamSpec::length("y", 0.0).required().range(-COORD, COORD).doc("Center y."),
        ParamSpec::length("radius", 0.0).required().range(0.0, 1e7).doc("Radius of the spread drop."),
        ParamSpec::new("color", ParamKind::Any, DefaultValue::None)
            .doc("A color, a palette index, or None to pick from the palette by weight. 'clear' is bare water."),
        ParamSpec::float("veins", 0.0).range(0.0, 1.5).sweep(0.0, 1.2).doc("Darker rim where pigment gathers."),
    ],
    run: drop_op,
};

fn drop_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        room(b, "drop")?;
        let ink = ink_arg(b, p.get("color"), "drop")?;
        b.drop(p.f("x") as f32, p.f("y") as f32, p.f("radius") as f32, ink, p.f("veins") as f32);
        Ok(())
    })
}

/// `bath.sprinkle`.
pub const SPRINKLE: OpSpec = OpSpec {
    name: "bath.sprinkle",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Sprinkles many drops at random over the bath (or a region) until their area is `coverage` times the \
          region's. In 'sequence' order each color is thrown in turn, so earlier colors are squeezed into veins \
          between later ones: the stone pattern.",
    params: &[
        ParamSpec::length("radius", 0.0).optional().range(0.0, 1e7).doc("Typical drop radius; default 0.25 inch."),
        ParamSpec::float("coverage", 1.3)
            .range(0.0, 20.0)
            .sweep(0.1, 2.0)
            .doc("Total drop area over the region's area; above 1 fills it."),
        ParamSpec::float("variation", 0.35).range(0.0, 0.95).sweep(0.0, 0.9).doc("Spread of drop sizes."),
        ParamSpec::new("colors", ParamKind::Any, DefaultValue::None).doc(COLORS_DOC),
        ParamSpec::new("weights", ParamKind::Any, DefaultValue::None).doc("Weights for the colors."),
        ParamSpec::choice("order", &["sequence", "mixed"], "sequence")
            .doc("'sequence' throws each color in turn; 'mixed' interleaves them."),
        ParamSpec::float("veins", 0.0).range(0.0, 1.5).sweep(0.0, 1.2).doc("Darker rims on these drops."),
        ParamSpec::length("x", 0.0)
            .optional()
            .range(-COORD, COORD)
            .doc("Region left; default the whole bath plus a margin."),
        ParamSpec::length("y", 0.0).optional().range(-COORD, COORD).doc("Region top."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e7).doc("Region width."),
        ParamSpec::length("height", 0.0).optional().range(0.0, 1e7).doc("Region height."),
        ParamSpec::seed("seed").doc("Seed; default the bath's next random stream."),
    ],
    run: sprinkle_op,
};

fn sprinkle_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        let r = inch_len(b, p, "radius", 0.25);
        let mut reg = region(p, b, "sprinkle")?;
        if !(p.is_set("width") && p.is_set("height")) {
            let m = 2.0 * r as f64;
            reg = Rect::new(reg.x - m, reg.y - m, reg.w + 2.0 * m, reg.h + 2.0 * m);
        }
        let inks = inks_arg(b, p.get("colors"), p.get("weights"), "sprinkle")?;
        let order = if p.s("order") == "mixed" { Order::Mixed } else { Order::Sequence };
        let mut rng = b.next_rng(opt_seed(p, "seed"));
        patterns::sprinkle(
            b,
            reg,
            r,
            p.f("variation") as f32,
            p.f("coverage") as f32,
            &inks,
            order,
            p.f("veins") as f32,
            &mut rng,
        )
        .map_err(|m| fail("sprinkle", m))
    })
}

/// `bath.rings`.
pub const RINGS: OpSpec = OpSpec {
    name: "bath.rings",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Drops ink again and again on one spot, cycling through colors, so earlier drops spread into \
          concentric rings: the start of suminagashi. Include 'clear' for bare rings.",
    params: &[
        ParamSpec::length("x", 0.0).required().range(-COORD, COORD).doc("Center x."),
        ParamSpec::length("y", 0.0).required().range(-COORD, COORD).doc("Center y."),
        ParamSpec::int("count", 16).range(1.0, 2000.0).sweep(2.0, 40.0).doc("Number of drops."),
        ParamSpec::length("radius", 0.0).optional().range(0.0, 1e7).doc("Typical drop radius; default 0.09 inch."),
        ParamSpec::float("variation", 0.4).range(0.0, 0.95).sweep(0.0, 0.9).doc("Spread of drop sizes."),
        ParamSpec::new("colors", ParamKind::Any, DefaultValue::None)
            .doc("Colors to cycle through; default each palette color followed by 'clear'."),
        ParamSpec::seed("seed").doc("Seed; default the bath's next random stream."),
    ],
    run: rings_op,
};

fn rings_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        let r = inch_len(b, p, "radius", 0.09);
        let inks: Vec<u16> = match parse_palette(p.get("colors"), &Value::None, "rings")? {
            Some(list) => list.into_iter().map(|(c, _)| b.ink(c)).collect::<std::result::Result<_, _>>(),
            None => {
                let clear = b.ink(Color::TRANSPARENT).map_err(|m| fail("rings", m))?;
                Ok(b.palette.clone().into_iter().flat_map(|(i, _)| [i, clear]).collect())
            }
        }
        .map_err(|m| fail("rings", m))?;
        room(b, "rings")?;
        let mut rng = b.next_rng(opt_seed(p, "seed"));
        patterns::rings(
            b,
            p.f("x") as f32,
            p.f("y") as f32,
            p.i("count") as usize,
            r,
            p.f("variation") as f32,
            &inks,
            &mut rng,
        );
        Ok(())
    })
}

/// `bath.tine`.
pub const TINE: OpSpec = OpSpec {
    name: "bath.tine",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Draws one straight tine through the whole bath along a line through (x, y). Ink at the line moves \
          `shift` along it; the pull fades with distance over about `width`.",
    params: &[
        ParamSpec::length("x", 0.0).required().range(-COORD, COORD).doc("A point on the line, x."),
        ParamSpec::length("y", 0.0).required().range(-COORD, COORD).doc("A point on the line, y."),
        ParamSpec::angle("angle", 0.0)
            .range(-ANGLE, ANGLE)
            .doc("Direction the tine moves (0 = right, '90deg' = down)."),
        ParamSpec::length("shift", 0.0)
            .optional()
            .range(-1e7, 1e7)
            .doc("How far ink at the tine moves; default 1 inch."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e7).doc("Falloff distance; default 0.15 inch."),
    ],
    run: tine_op,
};

fn tine_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        room(b, "tine")?;
        let shift = inch_len(b, p, "shift", 1.0);
        let width = inch_len(b, p, "width", 0.15);
        b.comb(p.angle("angle") as f32, 0.0, [p.f("x") as f32, p.f("y") as f32], shift, width, 0.0, 0.0, 0.0);
        Ok(())
    })
}

/// `bath.comb`.
pub const COMB: OpSpec = OpSpec {
    name: "bath.comb",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Draws a comb of parallel tines `spacing` apart across the whole bath. With `wave` the tines follow a \
          sine path (a wavy comb). Pass a negative shift to draw it back the other way.",
    params: &[
        ParamSpec::angle("angle", 0.0)
            .range(-ANGLE, ANGLE)
            .doc("Direction the comb moves (0 = right, '90deg' = down)."),
        ParamSpec::length("spacing", 0.0).optional().range(0.0, 1e7).doc("Distance between tines; default 0.5 inch."),
        ParamSpec::length("shift", 0.0)
            .optional()
            .range(-1e7, 1e7)
            .doc("How far ink at a tine moves; default the spacing."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1e7)
            .doc("Falloff distance from each tine; default a third of the spacing. Small is pointed, large is smooth."),
        ParamSpec::length("offset", 0.0).range(-COORD, COORD).doc("Moves the tines sideways (across the stroke)."),
        ParamSpec::length("wave", 0.0).range(0.0, 1e7).doc("Amplitude of a sine path for the tines; 0 is straight."),
        ParamSpec::length("wavelength", 0.0)
            .optional()
            .range(0.0, 1e7)
            .doc("Wavelength of the sine path; default 1 inch."),
        ParamSpec::angle("phase", 0.0).range(-ANGLE, ANGLE).doc("Phase of the sine path."),
    ],
    run: comb_op,
};

fn comb_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        room(b, "comb")?;
        let spacing = inch_len(b, p, "spacing", 0.5);
        let shift = opt_f(p, "shift").unwrap_or(spacing);
        let width = opt_f(p, "width").unwrap_or(spacing / 3.0);
        let wl = inch_len(b, p, "wavelength", 1.0);
        let a = p.angle("angle") as f32;
        let off = p.f("offset") as f32;
        let n = [-a.sin(), a.cos()];
        b.comb(a, spacing, [n[0] * off, n[1] * off], shift, width, p.f("wave") as f32, wl, p.angle("phase") as f32);
        Ok(())
    })
}

/// `bath.bouquet_comb`.
pub const BOUQUET_COMB: OpSpec = OpSpec {
    name: "bath.bouquet_comb",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Draws a traditional two-row staggered bouquet comb across the bath, sweeping paired curls along each \
          row of tines to form closed peacock eyes or fanned bouquets.",
    params: &[
        ParamSpec::angle("angle", 0.0)
            .range(-ANGLE, ANGLE)
            .doc("Direction the bouquet comb moves (0 = right, '90deg' = down)."),
        ParamSpec::length("spacing", 0.0).optional().range(0.0, 1e7).doc("Distance between tines; default 0.75 inch."),
        ParamSpec::length("wavelength", 0.0)
            .optional()
            .range(0.0, 1e7)
            .doc("Distance between staggered curl rows along the stroke; default the spacing."),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(0.0, 1e7)
            .doc("Core radius of each curl; default a quarter of the spacing."),
        ParamSpec::length("separation", 0.0)
            .optional()
            .range(0.0, 1e7)
            .doc("Half-distance between each opposing curl pair; default 0.22 of the spacing."),
        ParamSpec::float("turns", 0.75)
            .range(-4.0, 4.0)
            .sweep(0.2, 1.2)
            .doc("Curl strength: higher closes tight peacock eyes, lower opens fanned bouquets."),
        ParamSpec::length("offset", 0.0).range(-COORD, COORD).doc("Moves the tines sideways (across the stroke)."),
    ],
    run: bouquet_comb_op,
};

fn bouquet_comb_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        room(b, "bouquet_comb")?;
        let spacing = inch_len(b, p, "spacing", 0.75).max(1e-3);
        let wl = opt_f(p, "wavelength").unwrap_or(spacing).max(1e-3);
        let radius = opt_f(p, "radius").unwrap_or(0.25 * spacing).max(1e-4);
        let sep = opt_f(p, "separation").unwrap_or(0.22 * spacing);
        let a = p.angle("angle") as f32;
        let off = p.f("offset") as f32;
        let n = [-a.sin(), a.cos()];
        let (cx, cy) = match b.extent {
            Some(e) => ((e.x + e.w / 2.0) as f32, (e.y + e.h / 2.0) as f32),
            None => (0.0, 0.0),
        };
        b.bouquet_comb(a, [cx + n[0] * off, cy + n[1] * off], spacing, wl, radius, sep, p.f("turns") as f32);
        Ok(())
    })
}

/// `bath.stir`.
pub const STIR: OpSpec = OpSpec {
    name: "bath.stir",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Stirs with a stylus around a circle of `radius` about (x, y): ink on the circle moves `shift` along it. \
          With `spacing`, concentric circles that far apart stir together (a circular comb).",
    params: &[
        ParamSpec::length("x", 0.0).required().range(-COORD, COORD).doc("Center x."),
        ParamSpec::length("y", 0.0).required().range(-COORD, COORD).doc("Center y."),
        ParamSpec::length("radius", 0.0).required().range(0.0, 1e7).doc("Radius of the circle."),
        ParamSpec::length("shift", 0.0)
            .optional()
            .range(-1e7, 1e7)
            .doc("Arc length ink on the circle travels; negative stirs the other way. Default one radian."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e7).doc("Falloff distance; default 0.15 inch."),
        ParamSpec::length("spacing", 0.0).range(0.0, 1e7).doc("Distance between concentric circles; 0 for one."),
    ],
    run: stir_op,
};

fn stir_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        room(b, "stir")?;
        let radius = p.f("radius") as f32;
        let shift = opt_f(p, "shift").unwrap_or(radius);
        let width = inch_len(b, p, "width", 0.15);
        b.stir(p.f("x") as f32, p.f("y") as f32, radius, shift, width, p.f("spacing") as f32);
        Ok(())
    })
}

/// `bath.vortex`.
pub const VORTEX: OpSpec = OpSpec {
    name: "bath.vortex",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "A vortex at (x, y): ink turns `turns` times at the center, less with distance, fading out by about \
          twice the radius. Makes curls and spirals.",
    params: &[
        ParamSpec::length("x", 0.0).required().range(-COORD, COORD).doc("Center x."),
        ParamSpec::length("y", 0.0).required().range(-COORD, COORD).doc("Center y."),
        ParamSpec::length("radius", 0.0).required().range(0.0, 1e7).doc("Size of the vortex core."),
        ParamSpec::float("turns", 1.0)
            .range(-50.0, 50.0)
            .sweep(-2.0, 2.0)
            .doc("Turns at the center; positive turns clockwise on screen (y down), negative counterclockwise."),
    ],
    run: vortex_op,
};

fn vortex_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        room(b, "vortex")?;
        b.vortex(p.f("x") as f32, p.f("y") as f32, p.f("radius") as f32, p.f("turns") as f32);
        Ok(())
    })
}

/// `bath.stylus`.
pub const STYLUS: OpSpec = OpSpec {
    name: "bath.stylus",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Drags a stylus along a polyline. Ink near the path is pulled forward along it in short steps and trails \
          behind; `carry` sets how far ink on the path moves at each step, so higher carries it further.",
    params: &[
        ParamSpec::new("points", ParamKind::Points, DefaultValue::Required).doc("The path, a list of (x, y)."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e7).doc("Falloff distance; default 0.1 inch."),
        ParamSpec::float("carry", 0.8)
            .range(0.0, 1.0)
            .sweep(0.1, 1.0)
            .doc("How strongly ink on the path is carried along: 1 most, 0 not at all."),
    ],
    run: stylus_op,
};

fn points_f32(p: &Params, name: &str, op: &str) -> Result<Vec<[f32; 2]>> {
    match p.get(name) {
        Value::Points(v) => v
            .iter()
            .map(|q| {
                if q.iter().all(|c| c.abs() <= COORD) {
                    Ok([q[0] as f32, q[1] as f32])
                } else {
                    Err(Error::value(format!("{op}: {name} must be finite and within {COORD:e} of the origin")))
                }
            })
            .collect(),
        _ => Ok(Vec::new()),
    }
}

fn stylus_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        let pts = points_f32(p, "points", "stylus")?;
        if pts.len() < 2 {
            return Err(Error::value("stylus: points needs at least two points"));
        }
        let width = inch_len(b, p, "width", 0.1);
        b.stylus(&pts, width, p.f("carry") as f32).map_err(|m| fail("stylus", m))
    })
}

/// `bath.spiral`.
pub const SPIRAL: OpSpec = OpSpec {
    name: "bath.spiral",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Drags a stylus in a spiral from (x, y) out to `radius`, winding the ink into a spiral.",
    params: &[
        ParamSpec::length("x", 0.0).required().range(-COORD, COORD).doc("Center x."),
        ParamSpec::length("y", 0.0).required().range(-COORD, COORD).doc("Center y."),
        ParamSpec::length("radius", 0.0).required().range(0.0, 1e7).doc("Outer radius."),
        ParamSpec::float("turns", 3.0).range(0.1, 100.0).sweep(1.0, 6.0).doc("Number of turns."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e7).doc("Falloff distance; default 0.1 inch."),
        ParamSpec::float("carry", 0.6)
            .range(0.0, 1.0)
            .sweep(0.1, 1.0)
            .doc("How strongly ink on the path is carried along: 1 most, 0 not at all."),
        ParamSpec::bool("clockwise", false).doc("Wind clockwise on screen instead of counterclockwise."),
    ],
    run: spiral_op,
};

fn spiral_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        let (cx, cy, r) = (p.f("x") as f32, p.f("y") as f32, p.f("radius") as f32);
        let turns = p.f("turns") as f32;
        let width = inch_len(b, p, "width", 0.1);
        let dir = if p.b("clockwise") { 1.0 } else { -1.0 };
        let n = ((turns * 48.0).ceil() as usize).max(8);
        let pts: Vec<[f32; 2]> = (0..=n)
            .map(|i| {
                let t = i as f32 / n as f32;
                let a = dir * t * turns * TAU;
                let rr = r * t;
                [cx + rr * a.cos(), cy + rr * a.sin()]
            })
            .collect();
        b.stylus(&pts, width, p.f("carry") as f32).map_err(|m| fail("spiral", m))
    })
}

/// `bath.blow`.
pub const BLOW: OpSpec = OpSpec {
    name: "bath.blow",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Blows gently across the surface: rings and lines drift into soft, irregular waves.",
    params: &[
        ParamSpec::float("strength", 0.6).range(0.0, 5.0).sweep(0.0, 1.5).doc("How far the surface drifts."),
        ParamSpec::length("scale", 0.0).optional().range(0.0, 1e7).doc("Size of the drifts; default 2.5 inches."),
        ParamSpec::seed("seed").doc("Seed; default the bath's next random stream."),
    ],
    run: blow_op,
};

fn blow_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        b.room(5).map_err(|m| fail("blow", m))?;
        let scale = inch_len(b, p, "scale", 2.5);
        let mut rng = b.next_rng(opt_seed(p, "seed"));
        patterns::blow(b, p.f("strength") as f32, scale, &mut rng);
        Ok(())
    })
}

/// `bath.rock`.
pub const ROCK: OpSpec = OpSpec {
    name: "bath.rock",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Rocks the paper as it is laid on the bath, leaving soft undulating bands of darker and lighter ink that \
          slip a little: the Spanish wave. Applies to the whole pattern, whenever it is called.",
    params: &[
        ParamSpec::angle("angle", std::f64::consts::FRAC_PI_4).range(-ANGLE, ANGLE).doc("Direction across the bands."),
        ParamSpec::length("spacing", 0.0).optional().range(0.0, 1e7).doc("Distance between bands; default 0.48 inch."),
        ParamSpec::float("strength", 0.78).range(0.0, 1.0).sweep(0.0, 1.0).doc("How strong the bands are."),
        ParamSpec::length("undulate", 0.0)
            .optional()
            .range(0.0, 1e7)
            .doc("Wavelength of the soft undulation along the bands; default 4.5 times spacing."),
    ],
    run: rock_op,
};

fn rock_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        let spacing = inch_len(b, p, "spacing", 0.48).max(1e-3);
        let undulate = opt_f(p, "undulate").unwrap_or(spacing * 4.5).max(1e-3);
        let a = p.angle("angle") as f32;
        b.rocks.push(bath::Rock { n: [a.cos(), a.sin()], spacing, strength: p.f("strength") as f32, undulate });
        Ok(())
    })
}

/// `bath.pattern`.
pub const PATTERN: OpSpec = OpSpec {
    name: "bath.pattern",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Adds every step of a traditional pattern, at true physical size, using the bath's palette.",
    params: &[
        ParamSpec::choice("style", PATTERNS, "stone").doc(
            "stone, getgel (back-and-forth), nonpareil, chevron, bouquet, peacock, feather, french_curl, \
             spanish_wave, tiger_eye or suminagashi.",
        ),
        ParamSpec::float("scale", 1.0).range(0.05, 50.0).sweep(0.5, 2.0).doc("Size relative to a real sheet."),
        ParamSpec::angle("angle", 0.0).range(-ANGLE, ANGLE).doc("Turns the combing direction."),
        ParamSpec::seed("seed").doc("Seed; default the bath's next random stream."),
    ],
    run: pattern_op,
};

fn pattern_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_bath(ctx, |b| {
        let ext = b.extent.ok_or_else(|| no_size("pattern"))?;
        let mut rng = b.next_rng(opt_seed(p, "seed"));
        patterns::apply(b, p.s("style"), ext, p.f("scale") as f32, p.angle("angle") as f32, &mut rng)
            .map_err(|m| Error::value(format!("pattern: {m}")))
    })
}

/// `bath.info`.
pub const INFO: OpSpec = OpSpec {
    name: "bath.info",
    family: FAMILY,
    kind: OpKind::Method,
    doc: "Facts about the bath, as a dict: 'steps' and 'drops' (how many), 'inks' (its colors) and 'size' [w, h].",
    params: &[],
    run: info_op,
};

fn info_op(ctx: &mut OpCtx, _p: &Params) -> Result<Value> {
    let obj = ctx.object()?.clone();
    obj.with::<Bath, _>(|b| {
        let inks = b.inks.iter().map(|c| Value::Color(*c)).collect();
        let size = match b.extent {
            Some(e) => Value::List(vec![Value::Float(e.w), Value::Float(e.h)]),
            None => Value::None,
        };
        Value::Dict(vec![
            ("steps".into(), Value::Int(b.steps.len() as i64)),
            ("drops".into(), Value::Int(b.drop_count() as i64)),
            ("inks".into(), Value::List(inks)),
            ("size".into(), size),
        ])
    })
}

// ---------------------------------------------------------------------------
// Material

/// `marble`: renders a bath or a named pattern onto a layer.
pub const MARBLE: OpSpec = OpSpec {
    name: "marble",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Lays traditional Ebru marbled paper ink onto the layer, as when a sheet is lowered onto a bath and lifted. \
          Renders `bath` (from marble_bath) or, without one, a traditional bookbinding `pattern` in `colors`. Sharp \
          at any size. Lay it on a paper layer and pass the paper's tooth and absorbency fields for the ink to sit \
          in the paper. For realistic geological stone marble slabs and countertops, use `marble_stone()`.",
    params: &[
        ParamSpec::new("bath", ParamKind::Object, DefaultValue::None).doc("A bath from marble_bath()."),
        ParamSpec::choice("pattern", PATTERNS, "stone").doc(
            "Without a bath: stone, getgel, nonpareil, chevron, bouquet, peacock, feather, french_curl, \
             spanish_wave, tiger_eye or suminagashi.",
        ),
        ParamSpec::new("colors", ParamKind::Any, DefaultValue::None).doc(COLORS_DOC),
        ParamSpec::new("weights", ParamKind::Any, DefaultValue::None).doc("Weights for the colors."),
        ParamSpec::new("ground", ParamKind::Color, DefaultValue::None).doc("Bath color where no ink lands."),
        ParamSpec::new("paper_color", ParamKind::Any, DefaultValue::None).doc(
            "Paper color beneath un-inked areas (such as suminagashi); defaults to the layer beneath or warm paper \
             for suminagashi. Pass 'transparent' or 'clear' to leave un-inked areas transparent.",
        ),
        ParamSpec::bool("transparent", false)
            .doc("Leave un-inked areas transparent instead of laying them on a default paper color."),
        ParamSpec::float("scale", 1.0).range(0.05, 50.0).sweep(0.5, 2.0).doc("Pattern size relative to a real sheet."),
        ParamSpec::angle("angle", 0.0).range(-ANGLE, ANGLE).doc("Turns the pattern's combing direction."),
        ParamSpec::float("veins", 0.0)
            .range(0.0, 1.5)
            .sweep(0.0, 1.2)
            .doc("Darker rims added to every drop, where pigment gathers at its edge."),
        ParamSpec::float("variation", 0.25)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Ink density variation: fine granular pigment speckle and slight radial edge pooling."),
        ParamSpec::float("opacity", 0.93)
            .range(0.0, 1.0)
            .sweep(0.5, 1.0)
            .doc("How fully the ink film hides the paper."),
        ParamSpec::scalar("tooth", 1.0)
            .range(0.0, 1.0)
            .doc("Paper contact, a number or the paper's 'tooth' Field: less ink lands where it is low."),
        ParamSpec::scalar("absorbency", 0.5)
            .range(0.0, 1.0)
            .doc("A number or the paper's 'absorbency' Field: absorbent paper takes the ink deeper."),
        ParamSpec::seed("seed").doc("Seed for the pattern and the ink mottle."),
    ],
    run: marble,
};

fn marble(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let explicit_transparent_ground = p.is_set("ground") && p.color("ground").a <= 0.0;
    let bath = match p.get("bath") {
        Value::Object(o) => o.with::<Bath, _>(|b| b.clone())?,
        _ => {
            let pal = parse_palette(p.get("colors"), p.get("weights"), "marble")?.unwrap_or_else(default_palette);
            let ground = p.is_set("ground").then(|| p.color("ground"));
            let mut b = Bath::new(pal, ground, p.seed("seed"), ctx.inch);
            let ext = match document(ctx) {
                Some(r) => r,
                None => ctx.layer()?.extent(),
            };
            b.extent = Some(ext);
            let mut rng = b.next_rng(None);
            patterns::apply(&mut b, p.s("pattern"), ext, p.f("scale") as f32, p.angle("angle") as f32, &mut rng)
                .map_err(|m| Error::value(format!("marble: {m}")))?;
            b
        }
    };
    let paper = if p.b("transparent") || explicit_transparent_ground {
        None
    } else if p.is_set("paper_color") {
        let c = parse_color(p.get("paper_color"), "marble")?;
        (c.a > 0.0).then_some([c.r, c.g, c.b, c.a])
    } else {
        bath.paper.map(|c| [c.r, c.g, c.b, c.a])
    };
    for name in ["tooth", "absorbency"] {
        if let doodla_core::op::Scalar::Field { field, .. } = p.scalar(name) {
            let ok = field.width > 0
                && field.height > 0
                && field.data.len() == field.width * field.height
                && field.data.iter().all(|v| v.is_finite());
            if !ok {
                return Err(Error::value(format!(
                    "marble: {name} must be a Field with at least one sample and only finite values"
                )));
            }
        }
    }
    let look = render::Look {
        veins: p.f("veins") as f32,
        variation: p.f("variation") as f32,
        opacity: p.f("opacity") as f32,
        tooth: p.scalar("tooth"),
        absorbency: p.scalar("absorbency"),
        paper,
    };
    let layer = ctx.layer()?;
    render::render(layer, &bath, &look);
    Ok(Value::None)
}

#[cfg(test)]
mod tests;
