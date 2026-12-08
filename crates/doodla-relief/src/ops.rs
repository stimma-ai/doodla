//! Op specs and their functions. Every op reads its parameters, builds the
//! matching Rust structs and calls the public API.

use crate::height::{self, HeightSpec, Profile};
use crate::light::{Light, ReliefShading, shade_relief};
use crate::surface::{self, Environment, FINISH_NAMES, FINISHES, Foil, Gloss, METAL_NAMES, METALS, Surface};
use doodla_core::color::srgb_to_linear;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Registry, Value};
use doodla_core::{Color, Error, Field, Layer, Result};
use std::borrow::Cow;
use std::f64::consts::{FRAC_PI_2, PI};
use std::sync::Arc;

pub(crate) fn register(reg: &mut Registry) {
    crate::ops_materials::register(reg);
    reg.add(RELIEF);
    reg.add(RELIEF_HEIGHT);
    reg.add(EMBOSS);
    reg.add(DEBOSS);
    reg.add(FOIL);
    reg.add(SPOT_GLOSS);
    crate::reach::register(reg);
}

// ---------------------------------------------------------------------------
// Shared parameters

pub(crate) const P_SHAPE: ParamSpec = ParamSpec::new("shape", ParamKind::Any, DefaultValue::Required)
    .placed()
    .doc("The shape: a Layer (its alpha is used) or a Field of coverage 0..1 or signed distance.");
pub(crate) const P_ANGLE: ParamSpec = ParamSpec::angle("light_angle", -0.75 * PI)
    .sweep(-PI, PI)
    .doc("Where the light comes from in the page plane: 0 from the right, '-90deg' from the top, '-135deg' (default) from the top left.");
pub(crate) const P_ELEV: ParamSpec = ParamSpec::angle("light_elevation", 35.0 * PI / 180.0)
    .range(0.0, FRAC_PI_2)
    .sweep(0.15, 1.4)
    .doc("Height of the light above the page: small values graze, '90deg' is straight overhead.");
pub(crate) const P_POS: ParamSpec = ParamSpec::new("light_position", ParamKind::Any, DefaultValue::None)
    .doc("A positioned light, (x, y) or (x, y, z) in document units with z above the page; replaces light_angle and light_elevation.");
pub(crate) const P_LCOLOR: ParamSpec = ParamSpec::color("light_color", "white").doc("Color of the key light.");
pub(crate) const P_SOURCE: ParamSpec = ParamSpec::choice("source", &["auto", "coverage", "distance", "darkness"], "auto").doc(
    "How to read the shape. A Field: coverage 0..1, or signed distance in document units (negative inside, as text_field(kind='distance') and distance(signed=True) give it); auto decides from the values. A Layer: its alpha (auto, coverage), or darkness for dark ink on an opaque sheet, so a black-on-white drawing raises only its lines.",
);

macro_rules! with_light {
    ($($p:expr),* $(,)?) => { &[$($p,)* P_ANGLE, P_ELEV, P_POS, P_LCOLOR] };
}

pub(crate) fn lin(c: Color) -> [f32; 3] {
    [srgb_to_linear(c.r), srgb_to_linear(c.g), srgb_to_linear(c.b)]
}

/// Document units per millimeter.
pub(crate) fn mm(ctx: &OpCtx) -> f64 {
    ctx.inch / 25.4
}

/// A length in document units, or `default` when the optional parameter is unset.
pub(crate) fn len_or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

pub(crate) fn read_light(p: &Params, ctx: &OpCtx) -> Result<Light> {
    let mut light = Light::directional(p.angle("light_angle"), p.angle("light_elevation"));
    light.color = lin(p.color("light_color"));
    if p.is_set("light_position") {
        let nums: Option<Vec<f64>> = match p.get("light_position") {
            Value::List(items) => items.iter().map(Value::as_f64).collect(),
            Value::Points(pts) if pts.len() == 1 => Some(vec![pts[0][0], pts[0][1]]),
            Value::Array(a) => Some(a.data.iter().map(|&v| v as f64).collect()),
            _ => None,
        };
        // The default height belongs to the document, so a region render lights the same.
        let e = ctx.canvas;
        match nums.as_deref() {
            Some([x, y]) => light.position = Some([*x, *y, 0.35 * e.w.max(e.h).max(1.0)]),
            Some([x, y, z]) => light.position = Some([*x, *y, *z]),
            _ => return Err(Error::type_("light_position expects (x, y) or (x, y, z) in document units")),
        }
    }
    Ok(light)
}

/// Refuses a Field with no samples or with NaN samples, naming the parameter.
pub(crate) fn check_field(f: &Field, op: &str, what: &str) -> Result<()> {
    if f.width == 0 || f.height == 0 || f.data.is_empty() {
        return Err(Error::value(format!("{op}: the {what} Field is empty ({} x {})", f.width, f.height)));
    }
    if f.data.iter().any(|v| v.is_nan()) {
        return Err(Error::value(format!("{op}: the {what} Field contains NaN")));
    }
    Ok(())
}

/// Refuses a shape with no samples or with NaN samples.
pub(crate) fn check_shape(v: &Value, op: &str) -> Result<()> {
    match v {
        Value::Field(f) => check_field(f, op, "shape"),
        Value::Layer(l) => {
            if l.width == 0 || l.height == 0 {
                Err(Error::value(format!("{op}: the shape Layer is empty")))
            } else if l.data.iter().skip(3).step_by(4).any(|a| a.is_nan()) {
                Err(Error::value(format!("{op}: the shape Layer's alpha contains NaN")))
            } else {
                Ok(())
            }
        }
        _ => Ok(()),
    }
}

/// The shape as coverage 0..1 on `layer`'s grid.
pub(crate) fn coverage_on<'a>(v: &'a Value, layer: &Layer, source: &str) -> Result<Cow<'a, Field>> {
    match v {
        Value::Layer(l) => {
            let f = if source == "darkness" { darkness(l) } else { Field::from_alpha(l) };
            if f.width == layer.width && f.height == layer.height && f.extent == layer.extent() {
                Ok(Cow::Owned(f))
            } else {
                Ok(Cow::Owned(f.on_grid_of(layer)))
            }
        }
        Value::Field(f) => {
            let g = crate::light::on_grid_cow(f, layer);
            if is_distance(f, source) {
                let d = layer.density as f32;
                let data = g.data.iter().map(|s| (0.5 - s * d).clamp(0.0, 1.0)).collect();
                Ok(Cow::Owned(Field::from_data(g.width, g.height, g.extent, data)))
            } else {
                Ok(g)
            }
        }
        v => Err(Error::type_(format!(
            "shape expects a Layer, a Field, or paths (a list of (x, y) points, a Path, or text_paths()), got {}",
            v.type_name()
        ))),
    }
}

/// How much dark ink covers each pixel of `l`: alpha less the light the pixel
/// reflects (premultiplied luminance), 0..1.
pub(crate) fn darkness(l: &Layer) -> Field {
    let data = l
        .data
        .chunks_exact(4)
        .map(|c| (c[3] - (0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2])).clamp(0.0, 1.0))
        .collect();
    Field::from_data(l.width, l.height, l.extent(), data)
}

pub(crate) fn is_distance(f: &Field, source: &str) -> bool {
    match source {
        "distance" => true,
        "coverage" => false,
        _ => {
            let (lo, hi) = f.min_max();
            lo < -0.01 || hi > 1.01
        }
    }
}

// ---------------------------------------------------------------------------
// relief

/// Lights a layer by a height field.
pub const RELIEF: OpSpec = OpSpec {
    name: "relief",
    family: "relief",
    kind: OpKind::Filter,
    doc: "Lights the layer as if its surface had the given heights: diffuse light, highlights, soft cast shadows and shading in the valleys. Flat areas keep their color unless keep_flat=False.",
    params: with_light![
        ParamSpec::field("height").required().doc("Heights in document units, e.g. from relief_height()."),
        ParamSpec::float("strength", 1.0).range(0.0, 100.0).sweep(0.25, 4.0).doc("Multiplies the heights."),
        ParamSpec::float("ambient", 0.35)
            .range(0.0, 1.0)
            .sweep(0.0, 0.9)
            .doc("Share of light from everywhere; the rest comes from the key light."),
        ParamSpec::color("ambient_color", "white").doc("Color of the ambient light."),
        ParamSpec::float("light_strength", 1.0).range(0.0, 10.0).sweep(0.5, 2.0).doc("Brightness of the key light."),
        ParamSpec::float("specular", 0.15).range(0.0, 4.0).sweep(0.0, 1.0).doc("Highlight strength."),
        ParamSpec::float("gloss", 0.35)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Highlight tightness: 0 broad and dull, 1 small and glassy."),
        ParamSpec::float("shadow", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("Darkness of shadows cast by the relief."),
        ParamSpec::length("shadow_softness", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Penumbra width; default about 0.3 mm."),
        ParamSpec::float("occlusion", 0.3)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Darkening of valleys and inside corners."),
        ParamSpec::length("occlusion_radius", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Size of the valleys that darken; default about 1 mm."),
        ParamSpec::bool("keep_flat", true)
            .doc("Keep flat areas exactly their own color (True), or light everything absolutely (False)."),
        ParamSpec::bool("linear", true).doc("Light in linear light, like the real thing."),
    ],
    run: relief_op,
};

fn relief_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let linear = p.b("linear");
    // Light colors are in the same encoding the lighting runs in.
    let enc = |c: Color| if linear { lin(c) } else { [c.r, c.g, c.b] };
    let light = {
        let mut l = read_light(p, ctx)?;
        l.intensity = p.f("light_strength") as f32;
        l.color = enc(p.color("light_color"));
        l
    };
    let s = ReliefShading {
        strength: p.f("strength") as f32,
        ambient: p.f("ambient") as f32,
        ambient_color: enc(p.color("ambient_color")),
        specular: p.f("specular") as f32,
        gloss: p.f("gloss") as f32,
        shadow: p.f("shadow") as f32,
        shadow_softness: len_or(p, "shadow_softness", 0.3 * mm),
        occlusion: p.f("occlusion") as f32,
        occlusion_radius: len_or(p, "occlusion_radius", 1.0 * mm),
        keep_flat: p.b("keep_flat"),
        linear,
    };
    let height = p.field("height").cloned().ok_or_else(|| Error::type_("relief: height is required"))?;
    check_field(&height, "relief", "height")?;
    let layer = ctx.layer()?;
    shade_relief(layer, &height, &light, &s);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// relief_height

/// Raises a shape into a height field.
pub const RELIEF_HEIGHT: OpSpec = OpSpec {
    name: "relief_height",
    family: "relief",
    kind: OpKind::Constructor,
    doc: "Makes a height Field from a shape: a profile laid across its edge, rising over `width` to `depth`. Pass the result to relief(), or use emboss()/deboss() directly.",
    params: &[
        P_SHAPE,
        ParamSpec::choice("profile", &Profile::NAMES, "flat").doc(
            "Edge cross-section: flat (soft shoulders, flat top), round (quarter round), chisel (straight bevel, sharp ridge), pillow (inflated dome over the width), ridge (raised line along the outline), cove (concave).",
        ),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1.0e5).doc("How far in from the edge the full height is reached; default about 1.2 mm."),
        ParamSpec::length("depth", 0.0).optional().range(-1.0e5, 1.0e5).doc("Full height; negative pushes down. Default about 0.4 mm."),
        ParamSpec::length("soften", 0.0).range(0.0, 1.0e5).sweep(0.0, 4.0).doc("Extra Gaussian softening of the heights."),
        ParamSpec::length("offset", 0.0)
            .range(-1.0e5, 1.0e5)
            .sweep(-6.0, 6.0)
            .doc("Grow (positive) or shrink (negative) the shape before raising it."),
        P_SOURCE,
    ],
    run: relief_height_op,
};

fn relief_height_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let spec = HeightSpec {
        profile: Profile::from_name(p.s("profile")).unwrap_or_default(),
        width: len_or(p, "width", 1.2 * mm),
        depth: len_or(p, "depth", 0.4 * mm),
        soften: p.f("soften"),
        offset: p.f("offset"),
    };
    check_shape(p.get("shape"), "relief_height")?;
    let out = match p.get("shape") {
        Value::Layer(l) if p.s("source") == "darkness" => height::height_from_coverage(&darkness(l), &spec),
        Value::Layer(l) => height::height_from_alpha(l, &spec),
        Value::Field(f) => {
            if is_distance(f, p.s("source")) {
                height::height_from_distance(f, &spec)
            } else {
                height::height_from_coverage(f, &spec)
            }
        }
        v => {
            return Err(Error::type_(format!(
                "relief_height: shape expects a Layer or a Field, got {}",
                v.type_name()
            )));
        }
    };
    Ok(Value::Field(Arc::new(out)))
}

// ---------------------------------------------------------------------------
// emboss / deboss

macro_rules! press_params {
    ($depth_doc:expr, $burnish_default:expr) => {
        with_light![
            P_SHAPE,
            ParamSpec::length("depth", 0.0).optional().range(0.0, 1.0e5).doc($depth_doc),
            ParamSpec::length("width", 0.0)
                .optional()
                .range(0.0, 1.0e5)
                .doc("Width of the sloped paper shoulder; default about 0.68 mm."),
            ParamSpec::choice("profile", &Profile::NAMES, "flat").doc("Shoulder cross-section (see relief_height)."),
            ParamSpec::length("soften", 0.0)
                .optional()
                .range(0.0, 1.0e5)
                .doc("Softening of the die edge; default about 0.13 mm."),
            ParamSpec::float("shadow", 0.46).range(0.0, 1.0).sweep(0.0, 1.0).doc("Darkness of the soft cast shadow."),
            ParamSpec::float("occlusion", 0.42)
                .range(0.0, 1.0)
                .sweep(0.0, 1.0)
                .doc("Soft contact shading in the pressed creases."),
            ParamSpec::float("sheen", 0.0)
                .range(0.0, 2.0)
                .sweep(0.0, 0.5)
                .doc("Optional satin sheen where pressed paper is heavily calendered; 0 (default) keeps matte paper."),
            ParamSpec::float("burnish", $burnish_default)
                .range(0.0, 1.0)
                .sweep(0.0, 1.0)
                .doc("How much the die compresses fine paper tooth inside the pressed area."),
            ParamSpec::float("strength", 1.0).range(0.0, 20.0).sweep(0.25, 3.0).doc("Exaggerates the relief."),
            P_SOURCE,
            ParamSpec::bool("linear", true).doc("Light in linear light, like the real thing."),
        ]
    };
}

/// Blind emboss: the sheet pushed up.
pub const EMBOSS: OpSpec = OpSpec {
    name: "emboss",
    family: "relief",
    kind: OpKind::Material,
    doc: "Blind emboss: pushes the sheet up in the shape, with no ink, as a brass die would; soft rolled shoulders, continuous paper grain, and matte raking light.",
    params: press_params!("How far the sheet is raised; default about 0.36 mm.", 0.34),
    run: emboss_op,
};

/// Blind deboss: the sheet pushed down.
pub const DEBOSS: OpSpec = OpSpec {
    name: "deboss",
    family: "relief",
    kind: OpKind::Material,
    doc: "Blind deboss: presses the shape down into the sheet, with no ink, as a letterpress die would; subtle fiber pillowing around the rim, soft contact crease shading, and compressed paper tooth inside.",
    params: press_params!("How far the sheet is pressed in; default about 0.36 mm.", 0.44),
    run: deboss_op,
};

fn emboss_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    press(ctx, p, 1.0)
}

fn deboss_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    press(ctx, p, -1.0)
}

fn press(ctx: &mut OpCtx, p: &Params, sign: f64) -> Result<Value> {
    let mm = mm(ctx);
    let mut light = read_light(p, ctx)?;
    let spec = HeightSpec {
        profile: Profile::from_name(p.s("profile")).unwrap_or_default(),
        width: len_or(p, "width", 0.68 * mm),
        depth: sign * len_or(p, "depth", 0.36 * mm),
        soften: len_or(p, "soften", 0.13 * mm),
        offset: 0.0,
    };
    let s = ReliefShading {
        strength: p.f("strength") as f32,
        ambient: 0.40,
        specular: p.f("sheen") as f32,
        gloss: 0.12,
        shadow: p.f("shadow") as f32,
        shadow_softness: 0.36 * mm,
        occlusion: p.f("occlusion") as f32,
        occlusion_radius: 0.50 * mm,
        linear: p.b("linear"),
        ..Default::default()
    };
    if !s.linear {
        let c = p.color("light_color");
        light.color = [c.r, c.g, c.b];
    }
    let burnish = p.f("burnish") as f32;
    let burnish_radius_mm = 0.32 * mm;
    let shape = p.get("shape").clone();
    check_shape(&shape, if sign > 0.0 { "emboss" } else { "deboss" })?;
    let source = p.s("source").to_string();
    let layer = ctx.layer()?;
    if let Value::Field(f) = &shape
        && is_distance(f, &source)
    {
        // Signed distance carries the edge even where it lies outside the layer.
        let g = crate::light::on_grid_cow(f, layer);
        let d = layer.density as f32;
        let sd: Vec<f32> = g.data.iter().map(|v| -v * d).collect();
        let (hf, thin) = height::heights_from_px_adaptive(&sd, &g, d, &spec);
        if burnish > 0.0 {
            crate::light::burnish(layer, &hf, spec.depth as f32, burnish, (burnish_radius_mm * layer.density) as f32);
        }
        crate::light::shade_press(layer, &hf, &thin, &light, &s);
        return Ok(Value::None);
    }
    let cov = coverage_on(&shape, layer, &source)?;
    let density = layer.density as f32;
    let ext = layer.extent();
    let ldir = light.dir_at(ext.x + ext.w * 0.5, ext.y + ext.h * 0.5, 0.0);
    let horiz = (ldir[0] * ldir[0] + ldir[1] * ldir[1]).sqrt();
    let tan_e = if horiz > 1e-4 { (ldir[2] / horiz).max(0.05) } else { 1.0 };
    let depth_px = (spec.depth.abs() as f32) * density * s.strength * 1.15;
    let shadow_pad = if s.shadow > 0.0 {
        (depth_px / tan_e).min(layer.width.max(layer.height) as f32) + (s.shadow_softness as f32 * density * 2.5)
    } else {
        0.0
    };
    let ao_pad = if s.occlusion > 0.0 { s.occlusion_radius as f32 * density * 9.0 } else { 0.0 };
    let margin = height::press_margin_px(&spec, density) + shadow_pad.max(ao_pad) + 2.0;
    let bd = crate::distance::signed_distance_bounded_px(&cov.data, layer.width, layer.height, margin);
    if bd.empty && !bd.exterior_inside {
        return Ok(Value::None);
    }
    if !bd.exterior_inside && light.position.is_none() && (bd.bw < layer.width || bd.bh < layer.height) {
        let (hf, thin) = height::heights_adaptive_on_bounded(&bd, layer, &spec);
        if burnish > 0.0 {
            crate::light::burnish_sub(
                layer,
                &hf,
                bd.x0,
                bd.y0,
                spec.depth as f32,
                burnish,
                (burnish_radius_mm * layer.density) as f32,
            );
        }
        crate::light::shade_press_sub(layer, bd.x0, bd.y0, &hf, &thin, &light, &s);
    } else {
        let (hf, thin) = if bd.empty {
            let ext_val = if bd.exterior_inside && spec.profile != Profile::Ridge { spec.depth as f32 } else { 0.0 };
            (
                Field::from_data(layer.width, layer.height, ext, vec![ext_val; layer.width * layer.height]),
                vec![0.0; layer.width * layer.height],
            )
        } else if bd.bw == layer.width && bd.bh == layer.height {
            height::heights_from_px_adaptive(&bd.data, &cov, density, &spec)
        } else {
            let sd = crate::distance::signed_distance_px(&cov.data, layer.width, layer.height);
            height::heights_from_px_adaptive(&sd, &cov, density, &spec)
        };
        if burnish > 0.0 {
            crate::light::burnish(layer, &hf, spec.depth as f32, burnish, (burnish_radius_mm * layer.density) as f32);
        }
        crate::light::shade_press(layer, &hf, &thin, &light, &s);
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// foil

const ENV_DOC: &str = "Surroundings seen in the reflection: studio, softbox, window, dark or sky.";

/// Foil stamping.
pub const FOIL: OpSpec = OpSpec {
    name: "foil",
    family: "relief",
    kind: OpKind::Material,
    doc: "Foil stamping: metal foil pressed into the sheet in the shape, reflecting a studio, with fine surface texture, a slight deboss, bright edges and optional wear.",
    params: with_light![
        P_SHAPE,
        ParamSpec::choice("metal", &METAL_NAMES, "gold")
            .doc("The metal: gold, silver, rose_gold, copper, bronze or pewter."),
        ParamSpec::color("color", "black").optional().doc("A colored metallic foil of this color instead of a metal."),
        ParamSpec::choice("finish", &FINISH_NAMES, "bright").doc("Surface finish: mirror, bright, satin or matte."),
        ParamSpec::float("texture", 1.0)
            .range(0.0, 4.0)
            .sweep(0.0, 2.0)
            .doc("Fine surface texture from the paper under the foil."),
        ParamSpec::new("paper", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::None)
            .doc("The sheet under the foil: a stock name such as 'cotton_rag', or the dict paper_sheet() returns; the foil then follows its tooth."),
        ParamSpec::field("height").doc("The surface height under the foil, 0..1, in place of the sheet's."),
        ParamSpec::length("deboss", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("How far the die presses the foil in; default about 0.05 mm."),
        ParamSpec::float("wear", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Imperfect adhesion: foil missing at the edges and in pinholes."),
        ParamSpec::float("edge", 0.6).range(0.0, 4.0).sweep(0.0, 2.0).doc("Light catching the stamped edges."),
        ParamSpec::choice("environment", &Environment::NAMES, "studio").doc(ENV_DOC),
        ParamSpec::angle("sheen_angle", 0.0).sweep(-PI, PI).doc("Turns the studio, moving the sheen across the foil."),
        ParamSpec::seed("seed").doc("Seed for texture and wear."),
        P_SOURCE,
    ],
    run: foil_op,
};

fn foil_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let light = read_light(p, ctx)?;
    let finish_name = p.s("finish");
    let (_, rough, mut diffuse, tex_gain) =
        FINISHES.iter().copied().find(|f| f.0 == finish_name).unwrap_or(FINISHES[1]);
    let metal = METALS.iter().find(|m| m.0 == p.s("metal")).map(|m| m.1).unwrap_or(METALS[0].1);

    let (brush, tooth_boost, mut env_strength, mut specular, base_gain) = match finish_name {
        "satin" => (1.0f32, 1.15f32, 0.96f32, 0.36f32, 0.50f32),
        "matte" => (0.0, 3.2, 0.62, 0.20, 0.46),
        _ => (0.0, 1.0, 1.0, 0.25, 0.50),
    };

    let (f0, base, clearcoat) = if p.is_set("color") {
        let c = lin(p.color("color"));
        let lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
        let cmax = c[0].max(c[1]).max(c[2]);
        let cmin = c[0].min(c[1]).min(c[2]);
        let sat = (cmax - cmin) / cmax.max(1e-4);
        if sat < 0.15 && lum > 0.45 {
            // Opaque light pigment foil (e.g. white foil): solid satin/glossy pigment with a clear sheen.
            diffuse = diffuse.max(0.72);
            specular = specular.max(0.35);
            ([c[0] * 0.22, c[1] * 0.22, c[2] * 0.22], Some(c), 0.65)
        } else if cmax < 0.04 {
            // Glossy black pigment foil: deep dark lacquer with crisp studio reflection.
            diffuse = diffuse.max(0.16);
            specular = specular.max(0.40);
            ([0.035, 0.035, 0.04], Some(c), 0.85)
        } else {
            // Dyed lacquer over aluminum: luminous tinted reflection with rich color even off the strip.
            let f0 = [c[0].powf(0.65) * 0.94 + 0.025, c[1].powf(0.65) * 0.94 + 0.025, c[2].powf(0.65) * 0.94 + 0.025];
            diffuse = 0.15 + diffuse * 0.75;
            env_strength *= 1.22;
            (f0, Some([c[0] * 0.50, c[1] * 0.50, c[2] * 0.50]), 0.30)
        }
    } else {
        (metal, Some(metal.map(|c| c * base_gain)), 0.0)
    };
    let surface = Surface {
        f0,
        base,
        diffuse,
        roughness: rough,
        env: Environment::named(p.s("environment")).unwrap_or(surface::STUDIO),
        env_strength,
        specular,
        clearcoat,
        coat_roughness: 0.03 + rough * 0.5,
        edge: p.f("edge") as f32,
        iridescence: 0.0,
        sheen_angle: p.angle("sheen_angle") as f32,
    };
    let foil = Foil {
        surface,
        texture: p.f("texture") as f32 * tex_gain,
        deboss: len_or(p, "deboss", 0.05 * mm),
        wear: p.f("wear") as f32,
        mm,
        seed: p.seed("seed"),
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
        film: None,
    };
    let shape = p.get("shape").clone();
    let source = p.s("source").to_string();
    let paper = sheet_height(p, "foil")?;
    check_shape(&shape, "foil")?;
    if let Some(f) = &paper {
        check_field(f, "foil", "height")?;
    }
    let layer = ctx.layer()?;
    let cov = coverage_on(&shape, layer, &source)?;
    surface::stamp_foil_with(layer, &cov, &foil, &light, paper.as_deref(), brush, tooth_boost);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// spot gloss

/// Spot gloss varnish.
pub const SPOT_GLOSS: OpSpec = OpSpec {
    name: "spot_gloss",
    family: "relief",
    kind: OpKind::Material,
    doc: "Spot gloss: a clear, raised, glossy varnish over the print in the shape; deepens the colors under it and reflects the studio.",
    params: with_light![
        P_SHAPE,
        ParamSpec::length("thickness", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Height of the raised coat; default about 0.05 mm."),
        ParamSpec::length("edge_width", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Width of the coat's rounded edge; default about 0.3 mm."),
        ParamSpec::float("shine", 1.0).range(0.0, 4.0).sweep(0.0, 2.0).doc("Strength of the reflection."),
        ParamSpec::float("roughness", 0.04)
            .range(0.0, 1.0)
            .sweep(0.0, 0.5)
            .doc("0 a mirror gloss, higher a softer satin varnish."),
        ParamSpec::float("deepen", 0.8)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much the coat deepens the colors under it."),
        ParamSpec::choice("environment", &Environment::NAMES, "studio").doc(ENV_DOC),
        ParamSpec::angle("sheen_angle", 0.0).sweep(-PI, PI).doc("Turns the studio, moving the sheen."),
        P_SOURCE,
    ],
    run: spot_gloss_op,
};

fn spot_gloss_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let light = read_light(p, ctx)?;
    let surface = Surface {
        f0: [0.0; 3],
        base: None,
        diffuse: 1.0,
        roughness: p.f("roughness") as f32,
        env: Environment::named(p.s("environment")).unwrap_or(surface::STUDIO),
        env_strength: p.f("shine") as f32,
        specular: 0.8,
        clearcoat: 1.0,
        coat_roughness: p.f("roughness") as f32,
        edge: 0.0,
        iridescence: 0.0,
        sheen_angle: p.angle("sheen_angle") as f32,
    };
    let gloss = Gloss {
        surface,
        thickness: len_or(p, "thickness", 0.05 * mm),
        edge_width: len_or(p, "edge_width", 0.3 * mm),
        deepen: p.f("deepen") as f32,
        shading: ReliefShading {
            ambient: 0.45,
            specular: 0.0,
            shadow: 0.25,
            shadow_softness: 0.1 * mm,
            occlusion: 0.0,
            ..Default::default()
        },
        canvas: ctx.canvas,
    };
    let shape = p.get("shape").clone();
    let source = p.s("source").to_string();
    check_shape(&shape, "spot_gloss")?;
    let layer = ctx.layer()?;
    let cov = coverage_on(&shape, layer, &source)?;
    surface::spot_gloss(layer, &cov, &gloss, &light);
    Ok(Value::None)
}

/// The surface height a foil follows: `height=`, or the `relative_height` Field of the
/// `paper=` sheet (the dict `paper_sheet()` returns).
pub(crate) fn sheet_height(p: &Params, op: &str) -> Result<Option<std::sync::Arc<doodla_core::Field>>> {
    if let Some(f) = p.field("height") {
        return Ok(Some(f.clone()));
    }
    match p.get("paper") {
        Value::None => Ok(None),
        Value::Dict(items) => Ok(items.iter().find(|(k, _)| k == "relative_height").and_then(|(_, v)| match v {
            Value::Field(f) => Some(f.clone()),
            _ => None,
        })),
        v => Err(Error::type_(format!(
            "{op}: paper expects a stock name or the dict paper_sheet() returns, got {} (a height Field goes in \
             height=)",
            v.type_name()
        ))),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target};

    fn reg() -> Registry {
        let mut r = Registry::new();
        register(&mut r);
        r
    }

    fn disc_layer(n: usize) -> Layer {
        let mut l = Layer::new(n, n, 1.0);
        let c = n as f32 / 2.0;
        for y in 0..n {
            for x in 0..n {
                let d = ((x as f32 + 0.5 - c).powi(2) + (y as f32 + 0.5 - c).powi(2)).sqrt();
                let a = (n as f32 * 0.3 - d + 0.5).clamp(0.0, 1.0);
                l.set_pixel(x, y, [a, a, a, a]);
            }
        }
        l
    }

    fn args(a: Vec<(&str, Value)>) -> Vec<(String, Value)> {
        a.into_iter().map(|(k, v)| (k.to_string(), v)).collect()
    }

    #[test]
    fn every_op_runs() {
        let r = reg();
        let n = 64;
        let shape = Arc::new(disc_layer(n));
        let env = Env { inch: 254.0, ..Default::default() };
        let h = r.call("relief_height", Target::None, args(vec![("shape", Value::Layer(shape.clone()))]), env).unwrap();
        let Value::Field(hf) = h else { panic!("relief_height must return a Field") };
        assert!(hf.min_max().1 > 3.5, "{:?}", hf.min_max());
        for (name, extra) in [
            ("relief", vec![("height", Value::Field(hf.clone()))]),
            ("emboss", vec![("shape", Value::Layer(shape.clone()))]),
            ("deboss", vec![("shape", Value::Layer(shape.clone()))]),
            ("foil", vec![("shape", Value::Layer(shape.clone())), ("wear", Value::Float(0.5))]),
            ("spot_gloss", vec![("shape", Value::Layer(shape.clone()))]),
        ] {
            let mut l = Layer::filled(n, n, 1.0, Color::rgb(0.9, 0.88, 0.82));
            r.call(name, Target::Layer(&mut l), args(extra), env).unwrap();
            assert!(l.data.iter().all(|v| v.is_finite()), "{name}");
            let corner = l.pixel(1, 1);
            assert!((corner[0] - 0.9).abs() < 0.01, "{name} changed a flat corner: {corner:?}");
            let mid = l.pixel(n / 2, n / 2);
            if name == "foil" {
                assert!(mid[0] > mid[2] + 0.1, "gold foil should be warm: {mid:?}");
            }
        }
    }

    #[test]
    fn positioned_light_and_bad_position() {
        let r = reg();
        let shape = Arc::new(disc_layer(32));
        let mut l = Layer::filled(32, 32, 1.0, Color::rgb(0.5, 0.5, 0.5));
        let pos = Value::List(vec![Value::Float(0.0), Value::Float(0.0)]);
        r.call(
            "emboss",
            Target::Layer(&mut l),
            args(vec![("shape", Value::Layer(shape.clone())), ("light_position", pos)]),
            Env::default(),
        )
        .unwrap();
        let bad = Value::List(vec![Value::Float(0.0)]);
        let e = r
            .call(
                "emboss",
                Target::Layer(&mut l),
                args(vec![("shape", Value::Layer(shape)), ("light_position", bad)]),
                Env::default(),
            )
            .unwrap_err();
        assert!(e.message.contains("light_position"), "{}", e.message);
    }
}
