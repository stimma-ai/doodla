//! Op specs for the shaded materials in [`crate::materials`].

use crate::height::Profile;
use crate::light::ReliefShading;
use crate::materials::{
    Clay, Drop, Enamel, Film, FilmKind, FilmPattern, Gel, Inflate, POLISHED, POLISHED_NAMES, Plastic, Polished, Puffy,
    WaxSeal, field_bounds,
};
use crate::ops::{
    P_ANGLE, P_ELEV, P_LCOLOR, P_POS, P_SHAPE, P_SOURCE, check_field, check_shape, coverage_on, is_distance, len_or,
    lin, mm, read_light,
};
use crate::surface::{self, Environment, FINISH_NAMES, FINISHES, Foil, Surface};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Registry, Value};
use doodla_core::{Error, Field, Layer, Rect, Result};
use std::f64::consts::PI;

pub(crate) fn register(reg: &mut Registry) {
    reg.add(CHROME);
    reg.add(PLASTIC);
    reg.add(ENAMEL);
    reg.add(INFLATE);
    reg.add(GEL);
    reg.add(HOLO_FOIL);
    reg.add(WAX_SEAL);
    reg.add(CLAY);
}

macro_rules! lit {
    ($($p:expr),* $(,)?) => { &[$($p,)* P_ANGLE, P_ELEV, P_POS, P_LCOLOR] };
}

const ENV_DOC: &str = "Surroundings seen in reflections: studio, softbox, window, dark or sky.";
const P_ENV: ParamSpec = ParamSpec::choice("environment", &Environment::NAMES, "studio").doc(ENV_DOC);
const P_SHEEN: ParamSpec =
    ParamSpec::angle("sheen_angle", 0.0).sweep(-PI, PI).doc("Turns the surroundings, moving the reflections.");
const fn p_shadow(default: f64) -> ParamSpec {
    ParamSpec::float("shadow", default)
        .range(0.0, 1.0)
        .sweep(0.0, 1.0)
        .doc("Darkness of the shadow the raised shape casts on the ground.")
}
const P_PROFILE: ParamSpec = ParamSpec::choice("profile", &Profile::NAMES, "round")
    .doc("Edge cross-section: round, flat, chisel, pillow, ridge or cove (see relief_height).");

/// The shape as coverage on `layer`'s grid, checked.
fn shape_cov(p: &Params, layer: &Layer, op: &str, name: &str) -> Result<Vec<f32>> {
    let v = p.get(name);
    check_shape(v, op)?;
    let src = if name == "shape" { p.s("source") } else { "auto" };
    Ok(coverage_on(v, layer, src)?.data.iter().map(|c| c.clamp(0.0, 1.0)).collect())
}

/// Bounds of a shape value in document units.
fn shape_bounds(v: &Value, source: &str) -> Option<Rect> {
    match v {
        Value::Layer(l) => field_bounds(&Field::from_alpha(l)),
        Value::Field(f) if is_distance(f, source) => {
            let inside: Vec<f32> = f.data.iter().map(|&d| if d < 0.0 { 1.0 } else { 0.0 }).collect();
            field_bounds(&Field::from_data(f.width, f.height, f.extent, inside))
        }
        Value::Field(f) => field_bounds(f),
        _ => None,
    }
}

fn env_of(p: &Params) -> Environment {
    Environment::named(p.s("environment")).unwrap_or(surface::STUDIO)
}

// ---------------------------------------------------------------------------
// chrome

/// Polished metal.
pub const CHROME: OpSpec = OpSpec {
    name: "chrome",
    family: "relief",
    kind: OpKind::Material,
    doc: "Raises the shape in mirror-polished metal (chrome, gold, brass, gunmetal): beveled badges and lettering reflecting a sky, a crisp horizon and the ground, with a soft shadow beneath.",
    params: lit![
        P_SHAPE,
        ParamSpec::choice("metal", &POLISHED_NAMES, "chrome")
            .doc("The metal: chrome, gold, brass, gunmetal, silver or copper."),
        P_PROFILE,
        ParamSpec::length("bevel", 0.0).optional().range(0.0, 1.0e5).doc("Width of the bevel; default about 0.9 mm."),
        ParamSpec::length("depth", 0.0).optional().range(0.0, 1.0e5).doc("Height of the metal; default the bevel."),
        ParamSpec::float("roughness", 0.02)
            .range(0.0, 1.0)
            .sweep(0.0, 0.3)
            .doc("0 a perfect mirror, higher brushed or worn."),
        ParamSpec::choice("environment", &Environment::WITH_HORIZON, "horizon").doc(
            "What the metal reflects: horizon (sky, a crisp horizon and ground), studio, softbox, window, dark or sky."
        ),
        ParamSpec::length("horizon", 0.0)
            .optional()
            .doc("Document y where the horizon crosses flat faces; default the middle of the shape."),
        P_SHEEN,
        p_shadow(0.45),
        P_SOURCE,
    ],
    run: chrome_op,
};

fn chrome_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let light = read_light(p, ctx)?;
    let bevel = len_or(p, "bevel", 0.9 * mm);
    let depth = len_or(p, "depth", bevel);
    let f0 = POLISHED.iter().find(|m| m.0 == p.s("metal")).map_or(POLISHED[0].1, |m| m.1);
    let canvas = ctx.canvas;
    let bounds = shape_bounds(p.get("shape"), p.s("source"));
    let layer = ctx.layer()?;
    let cov = shape_cov(p, layer, "chrome", "shape")?;
    let b = bounds.unwrap_or(if canvas.w > 0.0 { canvas } else { layer.extent() });
    let horizon = if p.is_set("horizon") { p.f("horizon") } else { b.y + 0.5 * b.h };
    let m = Polished {
        f0,
        profile: Profile::from_name(p.s("profile")).unwrap_or(Profile::Round),
        bevel,
        depth,
        roughness: p.f("roughness") as f32,
        env: Environment::named(p.s("environment")).unwrap_or(surface::HORIZON),
        horizon,
        center_x: b.x + 0.5 * b.w,
        distance: 1.1 * b.h.max(0.35 * b.w).max(4.0 * bevel),
        sheen_angle: p.angle("sheen_angle") as f32,
        drop: Drop { opacity: 0.5 * p.f("shadow") as f32, height: depth * 1.5, tint: [0.0; 3] },
        mm,
    };
    m.apply(layer, &cov, &light);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// plastic

/// Glossy plastic.
pub const PLASTIC: OpSpec = OpSpec {
    name: "plastic",
    family: "relief",
    kind: OpKind::Material,
    doc: "Raises the shape in glossy molded plastic: a saturated body color with a soft clear-coat highlight and a shadow beneath.",
    params: lit![
        P_SHAPE,
        ParamSpec::color("color", "#d8262e").doc("Body color."),
        P_PROFILE,
        ParamSpec::length("bevel", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Width of the rounded edge; default about 1.2 mm."),
        ParamSpec::length("depth", 0.0).optional().range(0.0, 1.0e5).doc("Height; default most of the bevel."),
        ParamSpec::float("gloss", 0.85).range(0.0, 1.0).sweep(0.0, 1.0).doc("0 satin to 1 high gloss."),
        P_ENV,
        P_SHEEN,
        p_shadow(0.5),
        P_SOURCE,
    ],
    run: plastic_op,
};

fn plastic_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let light = read_light(p, ctx)?;
    let bevel = len_or(p, "bevel", 1.2 * mm);
    let depth = len_or(p, "depth", 0.8 * bevel);
    let canvas = ctx.canvas;
    let m = Plastic {
        color: lin(p.color("color")),
        profile: Profile::from_name(p.s("profile")).unwrap_or(Profile::Round),
        bevel,
        depth,
        gloss: p.f("gloss") as f32,
        env: env_of(p),
        sheen_angle: p.angle("sheen_angle") as f32,
        drop: Drop { opacity: 0.5 * p.f("shadow") as f32, height: depth * 1.5, tint: [0.0; 3] },
        mm,
        canvas,
    };
    let layer = ctx.layer()?;
    let cov = shape_cov(p, layer, "plastic", "shape")?;
    m.apply(layer, &cov, &light);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// enamel

const PIN_METALS: [(&str, [f32; 3]); 5] = [
    ("gold", [1.0, 0.76, 0.36]),
    ("silver", [0.95, 0.94, 0.91]),
    ("black_nickel", [0.17, 0.17, 0.18]),
    ("copper", [0.95, 0.58, 0.40]),
    ("rose_gold", [0.98, 0.66, 0.56]),
];

/// An enamel pin.
pub const ENAMEL: OpSpec = OpSpec {
    name: "enamel",
    family: "relief",
    kind: OpKind::Material,
    doc: "Turns the artwork under the shape into an enamel pin: a raised metal rim and metal lines between the colors, with glossy enamel filling each cell. Draw the flat-colored design first, then call enamel with its outline.",
    params: lit![
        P_SHAPE,
        ParamSpec::choice("metal", &["gold", "silver", "black_nickel", "copper", "rose_gold"], "gold")
            .doc("Metal of the rim and lines."),
        ParamSpec::new("lines", ParamKind::Any, DefaultValue::None).placed().doc(
            "Where the metal lines run, a Layer (alpha) or coverage Field; default along every edge between colors in the artwork.",
        ),
        ParamSpec::length("line_width", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Width of the metal lines; default about 0.35 mm."),
        ParamSpec::length("rim", 0.0).optional().range(0.0, 1.0e5).doc("Width of the outer metal rim; default about 0.6 mm."),
        ParamSpec::length("depth", 0.0).optional().range(0.0, 1.0e5).doc("Height of the metal; default about 0.5 mm."),
        ParamSpec::choice("style", &["soft", "hard"], "soft")
            .doc("soft: enamel sits below the metal in a curved meniscus; hard: polished flush with it."),
        ParamSpec::float("gloss", 0.9).range(0.0, 1.0).sweep(0.0, 1.0).doc("Gloss of the enamel."),
        P_ENV,
        p_shadow(0.5),
        P_SOURCE,
    ],
    run: enamel_op,
};

fn enamel_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let light = read_light(p, ctx)?;
    let depth = len_or(p, "depth", 0.5 * mm);
    let canvas = ctx.canvas;
    let m = Enamel {
        metal: PIN_METALS.iter().find(|m| m.0 == p.s("metal")).map_or(PIN_METALS[0].1, |m| m.1),
        rim: len_or(p, "rim", 0.6 * mm),
        line_width: len_or(p, "line_width", 0.35 * mm),
        depth,
        hard: p.s("style") == "hard",
        gloss: p.f("gloss") as f32,
        env: env_of(p),
        drop: Drop { opacity: 0.5 * p.f("shadow") as f32, height: depth * 1.5, tint: [0.0; 3] },
        mm,
        canvas,
    };
    let layer = ctx.layer()?;
    let cov = shape_cov(p, layer, "enamel", "shape")?;
    let lines = if p.is_set("lines") { Some(shape_cov(p, layer, "enamel", "lines")?) } else { None };
    m.apply(layer, &cov, lines.as_deref(), &light);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// inflate

/// Inflated letterforms.
pub const INFLATE: OpSpec = OpSpec {
    name: "inflate",
    family: "relief",
    kind: OpKind::Material,
    doc: "Inflates the shape like a balloon: puffy, rounded 3D type with soft shading, a broad highlight and a contact shadow, in matte, glossy or metallic.",
    params: lit![
        P_SHAPE,
        ParamSpec::color("color", "#ff4f9a").doc("Body color."),
        ParamSpec::choice("finish", &["glossy", "matte", "metallic"], "glossy")
            .doc("glossy plastic, matte rubber or a metallic foil balloon."),
        ParamSpec::float("puff", 1.0)
            .range(0.05, 4.0)
            .sweep(0.3, 1.6)
            .doc("How far it swells: 1 makes every stroke a round tube."),
        P_ENV,
        P_SHEEN,
        p_shadow(0.6),
        P_SOURCE,
    ],
    run: inflate_op,
};

fn inflate_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let light = read_light(p, ctx)?;
    let m = Inflate {
        color: lin(p.color("color")),
        finish: match p.s("finish") {
            "matte" => Puffy::Matte,
            "metallic" => Puffy::Metallic,
            _ => Puffy::Glossy,
        },
        puff: p.f("puff") as f32,
        env: env_of(p),
        sheen_angle: p.angle("sheen_angle") as f32,
        shadow: p.f("shadow") as f32,
        mm: mm(ctx),
        canvas: ctx.canvas,
    };
    let layer = ctx.layer()?;
    let cov = shape_cov(p, layer, "inflate", "shape")?;
    m.apply(layer, &cov, &light);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// gel

/// Clear raised gel or glass.
pub const GEL: OpSpec = OpSpec {
    name: "gel",
    family: "relief",
    kind: OpKind::Material,
    doc: "Lays a clear raised shape of gel, resin or glass on the layer: what is beneath shows through, bent at the edges and colored by the tint, with an inner shadow, bright rim highlights and a tinted shadow.",
    params: lit![
        P_SHAPE,
        ParamSpec::color("tint", "#ffffff").doc("Color of the material; white is clear."),
        ParamSpec::float("saturation", 1.0)
            .range(0.0, 8.0)
            .sweep(0.0, 3.0)
            .doc("How deeply the tint colors what shows through where the material is thick."),
        ParamSpec::float("refraction", 1.0)
            .range(0.0, 4.0)
            .sweep(0.0, 2.0)
            .doc("How far the edges bend what is beneath."),
        ParamSpec::choice("profile", &["dome", "round", "flat", "chisel", "pillow"], "dome")
            .doc("dome: swollen right across like a drop of gel; or a bevel profile with a flat top."),
        ParamSpec::length("bevel", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Bevel width for the bevel profiles; default about 0.8 mm."),
        ParamSpec::float("puff", 0.7)
            .range(0.05, 4.0)
            .sweep(0.2, 1.4)
            .doc("Height relative to the shape's half-width (or bevel)."),
        ParamSpec::float("frost", 0.0).range(0.0, 1.0).sweep(0.0, 1.0).doc("Blur of the scene seen through it."),
        P_ENV,
        P_SHEEN,
        p_shadow(0.5),
        P_SOURCE,
    ],
    run: gel_op,
};

fn gel_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let light = read_light(p, ctx)?;
    let profile = match p.s("profile") {
        "dome" => None,
        name => Some((Profile::from_name(name).unwrap_or(Profile::Round), len_or(p, "bevel", 0.8 * mm))),
    };
    let m = Gel {
        tint: lin(p.color("tint")),
        saturation: p.f("saturation") as f32,
        refraction: p.f("refraction") as f32,
        puff: p.f("puff") as f32,
        profile,
        frost: p.f("frost") as f32,
        env: env_of(p),
        sheen_angle: p.angle("sheen_angle") as f32,
        shadow: p.f("shadow") as f32,
        mm,
        canvas: ctx.canvas,
    };
    let layer = ctx.layer()?;
    let cov = shape_cov(p, layer, "gel", "shape")?;
    m.apply(layer, &cov, &light);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// holo_foil

/// Holographic and iridescent foil.
pub const HOLO_FOIL: OpSpec = OpSpec {
    name: "holo_foil",
    family: "relief",
    kind: OpKind::Material,
    doc: "Holographic or iridescent foil stamping: colors that sweep with angle and position, from a diffraction rainbow, a pearly thin film or an oil-slick film, optionally broken into a fine diffraction pattern.",
    params: lit![
        P_SHAPE,
        ParamSpec::choice("style", &["rainbow", "pearl", "oil"], "rainbow")
            .doc("rainbow: diffraction bands; pearl: soft pastel thin film; oil: deep oil-slick colors."),
        ParamSpec::choice("pattern", &["smooth", "lines", "mosaic", "sparkle"], "smooth")
            .doc("A fine pattern in the film: smooth, lines (rainbow stripes), mosaic (cells at different angles) or sparkle (glitter)."),
        ParamSpec::length("cell", 0.0).optional().range(0.0, 1.0e5).doc("Size of the pattern; default about 0.8 mm."),
        ParamSpec::float("strength", 1.0).range(0.0, 1.0).sweep(0.0, 1.0).doc("Strength of the color over plain silver."),
        ParamSpec::choice("finish", &FINISH_NAMES, "bright").doc("Surface finish: mirror, bright, satin or matte."),
        ParamSpec::float("texture", 0.5).range(0.0, 4.0).sweep(0.0, 2.0).doc("Fine surface texture."),
        ParamSpec::new("paper", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::None)
            .doc("The sheet under the foil: a stock name such as 'cotton_rag', or the dict paper_sheet() returns; the foil then follows its tooth."),
        ParamSpec::field("height").doc("The surface height under the foil, 0..1, in place of the sheet's."),
        ParamSpec::length("deboss", 0.0).optional().range(0.0, 1.0e5).doc("How far the die presses in; default about 0.05 mm."),
        ParamSpec::float("wear", 0.0).range(0.0, 1.0).sweep(0.0, 1.0).doc("Imperfect adhesion at the edges and in pinholes."),
        ParamSpec::float("edge", 0.6).range(0.0, 4.0).sweep(0.0, 2.0).doc("Light catching the stamped edges."),
        P_ENV,
        P_SHEEN,
        ParamSpec::seed("seed").doc("Seed for texture, pattern and wear."),
        P_SOURCE,
    ],
    run: holo_op,
};

fn holo_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let light = read_light(p, ctx)?;
    let finish_name = p.s("finish");
    let (_, rough, diffuse, tex_gain) = FINISHES.iter().copied().find(|f| f.0 == finish_name).unwrap_or(FINISHES[1]);
    let silver = [0.94f32, 0.94, 0.95];
    let kind = match p.s("style") {
        "pearl" => FilmKind::Pearl,
        "oil" => FilmKind::Oil,
        _ => FilmKind::Rainbow,
    };
    let f0 = if kind == FilmKind::Oil { [0.45, 0.45, 0.48] } else { silver };
    let seed = p.seed("seed");
    let film = Film {
        kind,
        pattern: match p.s("pattern") {
            "lines" => FilmPattern::Lines,
            "mosaic" => FilmPattern::Mosaic,
            "sparkle" => FilmPattern::Sparkle,
            _ => FilmPattern::Smooth,
        },
        cell: len_or(p, "cell", 0.8 * mm),
        strength: p.f("strength") as f32,
        seed,
    };
    let foil = Foil {
        surface: Surface {
            f0,
            base: Some(f0.map(|c| c * 0.45)),
            diffuse,
            roughness: rough,
            env: env_of(p),
            env_strength: 1.0,
            specular: 0.3,
            clearcoat: 0.0,
            coat_roughness: 0.05,
            edge: p.f("edge") as f32,
            iridescence: 0.0,
            sheen_angle: p.angle("sheen_angle") as f32,
        },
        texture: p.f("texture") as f32 * tex_gain,
        deboss: len_or(p, "deboss", 0.05 * mm),
        wear: p.f("wear") as f32,
        mm,
        seed,
        paper: ReliefShading {
            ambient: 0.4,
            specular: 0.04,
            gloss: 0.25,
            shadow: 0.4,
            shadow_softness: 0.12 * mm,
            occlusion: 0.3,
            occlusion_radius: 0.3 * mm,
            ..Default::default()
        },
        canvas: ctx.canvas,
        film: Some(film),
    };
    let paper = crate::ops::sheet_height(p, "holo_foil")?;
    if let Some(f) = &paper {
        check_field(f, "holo_foil", "height")?;
    }
    let shape = p.get("shape").clone();
    check_shape(&shape, "holo_foil")?;
    let source = p.s("source").to_string();
    let layer = ctx.layer()?;
    let cov = coverage_on(&shape, layer, &source)?;
    let (brush, tooth) = match finish_name {
        "satin" => (1.0, 1.15),
        "matte" => (0.0, 3.2),
        _ => (0.0, 1.0),
    };
    surface::stamp_foil_with(layer, &cov, &foil, &light, paper.as_deref(), brush, tooth);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// wax_seal

/// A wax seal.
pub const WAX_SEAL: OpSpec = OpSpec {
    name: "wax_seal",
    family: "relief",
    kind: OpKind::Material,
    doc: "Pours and presses a sealing-wax seal: a pool of wax with a soft irregular edge, a ring squeezed up around the die, and the die's design standing up in the pressed face.",
    params: lit![
        ParamSpec::new("design", ParamKind::Any, DefaultValue::None)
            .placed()
            .doc("The stamp's design, a Layer (alpha) or coverage Field placed where it should appear, e.g. a letter from text_field()."),
        ParamSpec::length("x", 0.0).optional().geo(doodla_core::op::Geo::X).doc("Center x; default the middle of the design (or of the canvas)."),
        ParamSpec::length("y", 0.0).optional().geo(doodla_core::op::Geo::Y).doc("Center y; default the middle of the design (or of the canvas)."),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .sweep(120.0, 360.0)
            .doc("Radius of the pool of wax; default just larger than the design."),
        ParamSpec::color("color", "#8c1c22").doc("Wax color."),
        ParamSpec::float("irregular", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("How unevenly the wax ran out."),
        ParamSpec::float("gloss", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("0 dull to 1 glossy wax."),
        ParamSpec::seed("seed").doc("Seed for the shape of the pool."),
        P_ENV,
        p_shadow(0.55),
    ],
    run: wax_op,
};

fn wax_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let light = read_light(p, ctx)?;
    let canvas = ctx.canvas;
    let design_v = p.is_set("design").then(|| p.get("design").clone());
    if let Some(v) = &design_v {
        check_shape(v, "wax_seal")?;
        if !matches!(v, Value::Layer(_) | Value::Field(_)) {
            return Err(Error::type_(format!("wax_seal: design expects a Layer or a Field, got {}", v.type_name())));
        }
    }
    let bounds = design_v.as_ref().and_then(|v| shape_bounds(v, "auto"));
    let layer = ctx.layer()?;
    let c = if canvas.w > 0.0 { canvas } else { layer.extent() };
    let (cx, cy, r0) = match bounds {
        Some(b) => (b.x + 0.5 * b.w, b.y + 0.5 * b.h, 0.92 * b.w.max(b.h)),
        None => (c.x + 0.5 * c.w, c.y + 0.5 * c.h, 0.3 * c.w.min(c.h)),
    };
    let seal = WaxSeal {
        center: (len_or(p, "x", cx), len_or(p, "y", cy)),
        radius: len_or(p, "radius", r0).max(1e-6),
        color: lin(p.color("color")),
        irregular: p.f("irregular") as f32,
        gloss: p.f("gloss") as f32,
        seed: p.seed("seed"),
        shadow: p.f("shadow") as f32,
        env: env_of(p),
        mm,
        canvas,
    };
    let design = match &design_v {
        Some(v) => Some(coverage_on(v, layer, "auto")?.data.iter().map(|c| c.clamp(0.0, 1.0)).collect::<Vec<_>>()),
        None => None,
    };
    seal.apply(layer, design.as_deref(), &light);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// clay

/// Modeling clay.
pub const CLAY: OpSpec = OpSpec {
    name: "clay",
    family: "relief",
    kind: OpKind::Material,
    doc: "Models the shape in matte clay or plasticine: a soft rounded body with lumps, thumb dents and fingerprints, and a contact shadow.",
    params: lit![
        P_SHAPE,
        ParamSpec::color("color", "#e2603a").doc("Clay color."),
        ParamSpec::float("puff", 0.8).range(0.05, 4.0).sweep(0.3, 1.4).doc("How rounded and thick the body is."),
        ParamSpec::float("fingerprints", 0.6).range(0.0, 1.0).sweep(0.0, 1.0).doc("Strength of fingerprints."),
        ParamSpec::float("texture", 1.0).range(0.0, 3.0).sweep(0.0, 2.0).doc("Lumps, dents and tool marks."),
        ParamSpec::length("ridge", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Spacing of fingerprint ridges; default about 0.45 mm."),
        ParamSpec::seed("seed").doc("Seed for fingerprints and lumps."),
        P_ENV,
        p_shadow(0.6),
        P_SOURCE,
    ],
    run: clay_op,
};

fn clay_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let light = read_light(p, ctx)?;
    let m = Clay {
        color: lin(p.color("color")),
        puff: p.f("puff") as f32,
        fingerprints: p.f("fingerprints") as f32,
        texture: p.f("texture") as f32,
        ridge: len_or(p, "ridge", 0.45 * mm),
        seed: p.seed("seed"),
        shadow: p.f("shadow") as f32,
        env: env_of(p),
        mm,
        canvas: ctx.canvas,
    };
    let layer = ctx.layer()?;
    let cov = shape_cov(p, layer, "clay", "shape")?;
    m.apply(layer, &cov, &light);
    Ok(Value::None)
}
