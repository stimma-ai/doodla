//! Op specs and their functions: read parameters, build heights, run the optics.

use crate::drops::{WetSpec, wet_window_in};
use crate::optics::{Frame, Optics, Pane, render, smoothstep};
use crate::surfaces::{Kind, SurfaceSpec, surface_height};
use crate::waves::{HazeSpec, WaterSpec, haze_height, water_height, water_max_slope};
use doodla_core::blur::{self, Edge};
use doodla_core::color::srgb_to_linear;
use doodla_core::op::{
    DefaultValue, Env, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Scalar, Target, Value,
    check_count,
};
use doodla_core::{Color, Error, Field, Layer, Result, color, par};
use doodla_relief::surface::Environment;
use doodla_relief::{HeightSpec, Profile, height_from_coverage, height_from_distance, signed_distance};
use std::f64::consts::PI;
use std::sync::{Arc, OnceLock};

pub(crate) fn register(reg: &mut Registry) {
    reg.add(GLASS);
    reg.add(GLASS_SURFACE);
    reg.add(GLASS_PANEL);
    reg.add(GLASS_SHAPE);
    reg.add(MAGNIFIER);
    reg.add(WET_GLASS);
    reg.add(WATER);
    reg.add(HEAT_HAZE);
    reg.set_reach("glass", Reach::Fn(glass_reach));
    reg.set_reach("glass_surface", Reach::Local);
    reg.set_reach("glass_panel", Reach::Fn(panel_reach));
    reg.set_reach("glass_shape", Reach::Fn(shape_reach));
    reg.set_reach("magnifier", Reach::Fn(magnifier_reach));
    reg.set_reach("wet_glass", Reach::Fn(wet_reach));
    reg.set_reach("water", Reach::Fn(water_reach));
    reg.set_reach("heat_haze", Reach::Fn(haze_reach));
}

// ---------------------------------------------------------------------------
// Reach: how far from a pixel each op reads, in pixels.

/// Pixels of slack for the height softening, gradients and curvature (3 x 3 each).
const REACH_PAD: f64 = 6.0;
/// Mip pyramid taps for high-minification antialiasing read up to this far from a landing point.
const REACH_SMEAR: f64 = 16.0;

/// How far a ray can land from where it entered glass `thick` pixels deep. The
/// sideways shift per unit thickness grows with the slope but never past
/// `sqrt(ior^2 - 1)`, reached at grazing slopes; dispersion scales it per color.
fn bend_reach(thick: f64, ior: f64, dispersion: f64) -> f64 {
    let d = 0.25 * dispersion;
    let g = ior.max(1.0001);
    let k = |n: f64| 1.0 - 1.0 / n.max(1.0001);
    let spread = (k(ior + 0.5 * d) / k(g)).max(1.0);
    thick.abs() * (g * g - 1.0).sqrt() * spread
}

/// The same for a surface whose slope never exceeds `slope`.
fn bend_reach_slope(thick: f64, ior: f64, dispersion: f64, slope: f64) -> f64 {
    let eta = 1.0 / ior.max(1.0001);
    let s = slope.max(0.0);
    let nz = 1.0 / (1.0 + s * s).sqrt();
    let sin2 = 1.0 - nz * nz;
    let cos_t = (1.0 - eta * eta * sin2).max(0.0).sqrt();
    let f = (cos_t - eta * nz) * nz * s / (eta * sin2 + nz * cos_t).max(0.02);
    let full = bend_reach(thick, ior, dispersion);
    let flat = bend_reach(thick, ior, 0.0).max(1e-9);
    (thick.abs() * f * full / flat).min(full)
}

/// A Gaussian blur of `sigma` pixels reads 3.5 sigma; reduced-resolution copies add a few.
fn blur_reach(sigma: f64) -> f64 {
    if sigma > 0.3 { 3.5 * sigma + 6.0 } else { 0.0 }
}

/// The frost parameter's largest blur in pixels, or `default_px` when unset.
fn frost_reach_px(p: &Params, default_px: f64) -> f64 {
    if !p.is_set("frost") {
        return default_px;
    }
    let (lo, hi) = p.len_scalar("frost").bounds();
    lo.abs().max(hi.abs())
}

/// How far light refracted by a surface no steeper than `slope` lands from where it
/// would without the glass, `dist` pixels below the surface (`None`: any slope).
fn caustic_reach(p: &Params, dist: f64, ior: f64, slope: Option<f64>) -> f64 {
    let e = p.f("light_elevation").clamp(0.05, std::f64::consts::FRAC_PI_2);
    let eta = 1.0 / ior.max(1.0001);
    let d = [-e.cos(), 0.0, -e.sin()];
    let refr = |n: [f64; 3]| {
        let cosi = -(d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
        let k = (1.0 - eta * eta * (1.0 - cosi * cosi)).max(0.0);
        let s = eta * cosi - k.sqrt();
        let t = [eta * d[0] + s * n[0], eta * d[1] + s * n[1], eta * d[2] + s * n[2]];
        let tz = (-t[2]).max(0.05);
        [t[0] / tz, t[1] / tz]
    };
    let flat = refr([0.0, 0.0, 1.0]);
    let Some(slope) = slope else {
        return dist * (20.0 + flat[0].abs() + flat[1].abs()) + 4.0;
    };
    let tilt_max = slope.max(0.0).atan();
    let mut m = 0.0f64;
    for i in 1..=12 {
        let tilt = tilt_max * i as f64 / 12.0;
        for j in 0..48 {
            let az = j as f64 * std::f64::consts::TAU / 48.0;
            let n = [tilt.sin() * az.cos(), tilt.sin() * az.sin(), tilt.cos()];
            let o = refr(n);
            m = m.max((o[0] - flat[0]).hypot(o[1] - flat[1]));
        }
    }
    // Sampling the tilts and directions misses a little between samples.
    dist * m * 1.15 + 4.0
}

/// Pixels per millimeter for this call.
fn px_per_mm(p: &Params) -> f64 {
    p.inch() / 25.4 * p.density()
}

/// A length parameter in pixels, or `default_px` when unset.
fn len_px_or(p: &Params, name: &str, default_px: f64) -> f64 {
    if p.is_set(name) { p.len(name) } else { default_px }
}

fn glass_reach(p: &Params) -> f64 {
    if p.f("caustics") > 0.0 {
        return f64::INFINITY;
    }
    let g = GlassGeom::of(p, p.inch() / 25.4);
    let d = p.density();
    let thick = len_px_or(p, "thickness", g.default_thick * d);
    let frost = frost_reach_px(p, g.kind.default_frost_mm() * px_per_mm(p));
    bend_reach(thick, p.f("ior"), p.f("dispersion")) + blur_reach(frost) + REACH_SMEAR + REACH_PAD
}

/// Reach of a thick glass object: the bend, the frost, and the cast shadow.
fn slab_reach(p: &Params, thick: f64, lift: f64, frost_default: f64) -> f64 {
    if p.f("caustics") > 0.0 {
        return f64::INFINITY;
    }
    let shadow = if p.f("shadow") > 0.0 {
        let e = p.f("light_elevation").max(0.1);
        lift / e.tan() + 3.5 * (lift.max(2.0) * 0.6 + 1.0) + 2.0
    } else {
        0.0
    };
    bend_reach(thick, p.f("ior"), p.f("dispersion"))
        + blur_reach(frost_reach_px(p, frost_default))
        + shadow
        + REACH_SMEAR
        + REACH_PAD
}

fn panel_reach(p: &Params) -> f64 {
    // The rim's width defaults to a share of the panel, which defaults to the document.
    let bezel = if p.is_set("bezel") {
        p.len("bezel")
    } else if p.is_set("w") && p.is_set("h") {
        p.len("w").min(p.len("h")) / 6.0
    } else if p.is_set("thickness") {
        0.0
    } else {
        return f64::INFINITY;
    }
    .max(1.0);
    let (face, _, face_thick) = panel_face(p, p.inch() / 25.4);
    let thick = len_px_or(p, "thickness", (bezel * 1.2).max(face_thick * p.density()));
    slab_reach(p, thick, bezel * 0.6, face.default_frost_mm() * px_per_mm(p))
}

fn shape_reach(p: &Params) -> f64 {
    // The bevel defaults to the half-width of the thickest stroke: a property of the shape.
    if !p.is_set("bevel") {
        return f64::INFINITY;
    }
    let bevel = p.len("bevel");
    let thick = len_px_or(p, "thickness", bevel * 3.0);
    slab_reach(p, thick, bevel, 0.0)
}

fn magnifier_reach(p: &Params) -> f64 {
    if !p.is_set("radius") {
        return f64::INFINITY;
    }
    let a = p.len("radius").max(2.0);
    let thick = len_px_or(p, "thickness", a * 0.8);
    slab_reach(p, thick, a * 0.25, 0.0)
}

fn wet_reach(p: &Params) -> f64 {
    let size = len_px_or(p, "size", 4.0 * px_per_mm(p)).max(0.5);
    let thick = len_px_or(p, "thickness", size * 20.0);
    let blur = len_px_or(p, "blur", size * 0.5);
    let sigma = blur.max(size * 0.9 * p.f("fog"));
    bend_reach(thick, p.f("ior"), p.f("dispersion")) + blur_reach(sigma) + REACH_SMEAR + REACH_PAD
}

fn water_reach(p: &Params) -> f64 {
    let mm = px_per_mm(p);
    let Ok(spec) = water_spec(p, Vec::new(), Frame::default()) else { return f64::INFINITY };
    let n = match p.get("points") {
        Value::Points(v) => v.len(),
        Value::Array(a) => a.data.len() / 2,
        _ => 0,
    };
    let slope = water_max_slope(&spec, n) as f64;
    let depth = len_px_or(p, "depth", 140.0 * mm);
    let ior = p.f("ior");
    let bend = bend_reach_slope(depth, ior, p.f("dispersion"), slope);
    let caustics = if p.f("caustics") > 0.0 { caustic_reach(p, depth, ior, Some(slope)) } else { 0.0 };
    bend + caustics + REACH_SMEAR + REACH_PAD
}

fn haze_reach(p: &Params) -> f64 {
    let strength = len_px_or(p, "strength", 2.0 * px_per_mm(p));
    bend_reach(strength * 3.0, 1.5, p.f("dispersion"))
        + blur_reach(strength * 0.6 * p.f("blur"))
        + REACH_SMEAR
        + REACH_PAD
}

// ---------------------------------------------------------------------------
// Shared parameters

const P_THICKNESS: ParamSpec =
    ParamSpec::length("thickness", 0.0).optional().range(0.0, 1.0e6).sweep(5.0, 120.0).doc(
        "How far what lies beneath is from the glass surface: more bends the view further. Default suits each op.",
    );
const P_IOR: ParamSpec = ParamSpec::float("ior", 1.5)
    .range(1.0, 2.5)
    .sweep(1.1, 2.0)
    .doc("Index of refraction: 1.33 water, 1.5 window glass, 1.9 heavy crystal. Higher bends more.");
const P_DISPERSION: ParamSpec = ParamSpec::float("dispersion", 0.3)
    .range(0.0, 2.0)
    .sweep(0.0, 1.0)
    .doc("Color fringes where the surface is steep (red and blue bend differently), 0 none.");
const P_FROST: ParamSpec =
    ParamSpec::length("frost", 0.0).varying().optional().range(0.0, FROST_MAX).doc(
        "Scattering blur of a frosted face; a Field frosts some places more than others. Default suits the surface or the op.",
    );
const P_TINT: ParamSpec = ParamSpec::color("tint", "white")
    .doc("Color of the glass: white is clear; thick edges show the color more deeply.");
const P_REFLECTION: ParamSpec = ParamSpec::float("reflection", 1.0)
    .range(0.0, 5.0)
    .sweep(0.0, 2.0)
    .doc("Strength of reflections and highlights; 1 is true to glass.");
const P_ENV: ParamSpec = ParamSpec::choice("environment", &Environment::NAMES, "softbox")
    .doc("What the glass reflects: 'studio', 'softbox', 'window', 'dark' or 'sky'.");
const P_EDGES: ParamSpec = ParamSpec::float("edges", 0.35)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("How dark steep places get, where light bends sharply at the glass rim.");
const P_LANGLE: ParamSpec = ParamSpec::angle("light_angle", -0.75 * PI)
    .sweep(-PI, PI)
    .doc("Where the light comes from in the page plane: 0 from the right, '-90deg' from the top.");
const P_LELEV: ParamSpec = ParamSpec::angle("light_elevation", 55.0 * PI / 180.0)
    .range(0.05, PI / 2.0)
    .sweep(0.3, 1.5)
    .doc("Height of the light above the page; lower stretches caustics and shadows.");
const P_SEED: ParamSpec = ParamSpec::seed("seed").doc("Seed for the random parts.");
const P_T: ParamSpec = ParamSpec::float("t", 0.0)
    .optional()
    .range(-1.0e6, 1.0e6)
    .sweep(0.0, 2.0)
    .doc("Time in seconds: moves the animated parts.");
const P_LINEAR: ParamSpec = ParamSpec::bool("linear", true).doc("Work in linear light, as real light does.");
const P_SHADOW: ParamSpec = ParamSpec::float("shadow", 0.3)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("Soft shadow the glass casts on what is beneath, 0 none.");

fn lin(c: Color) -> [f32; 3] {
    [srgb_to_linear(c.r), srgb_to_linear(c.g), srgb_to_linear(c.b)]
}

/// Document units per millimeter.
fn mm(ctx: &OpCtx) -> f64 {
    ctx.inch / 25.4
}

/// Where the target layer sits in the document, in pixels.
fn frame(ctx: &OpCtx) -> Frame {
    let d = ctx.density;
    Frame {
        ox: (ctx.extent.x - ctx.canvas.x) * d,
        oy: (ctx.extent.y - ctx.canvas.y) * d,
        cw: ctx.canvas.w * d,
        ch: ctx.canvas.h * d,
    }
}

/// An angle parameter folded into one turn before narrowing, so any finite angle
/// stays finite in `f32`.
fn ang(p: &Params, name: &str) -> f32 {
    p.angle(name).rem_euclid(std::f64::consts::TAU) as f32
}

/// A length in document units, or `default` when the optional parameter is unset.
fn len_or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

fn env(p: &Params) -> Environment {
    Environment::named(p.s("environment")).unwrap_or(doodla_relief::surface::WINDOW)
}

/// The optics parameters every op shares; `thickness_px` is already resolved.
fn optics(ctx: &OpCtx, p: &Params, thickness_px: f64) -> Optics {
    Optics {
        op: ctx.op,
        frame: frame(ctx),
        linear: p.b("linear"),
        thickness: thickness_px as f32,
        ior: p.f("ior") as f32,
        dispersion: 0.25 * p.f("dispersion") as f32,
        tint: lin(p.color("tint")),
        reflection: p.f("reflection") as f32,
        env: env(p),
        edges: p.f("edges") as f32,
        light_angle: ang(p, "light_angle"),
        light_elevation: p.angle("light_elevation") as f32,
        caustic_distance: thickness_px as f32,
        ..Default::default()
    }
}

/// Frost from the `frost` parameter (pixels): the largest blur and the per-pixel
/// share of it, or the default when unset.
fn frost(op: &str, p: &Params, layer: &Layer, default_px: f64) -> Result<(f32, Option<Vec<f32>>)> {
    if !p.is_set("frost") {
        return Ok((default_px as f32, None));
    }
    Ok(match p.len_scalar("frost") {
        Scalar::Const(v) => (v as f32, None),
        s => {
            let g = s.on_grid_of(layer);
            let hi = g.iter().fold(0.0f32, |a, &b| a.max(b));
            // A Field may hold any value: hold it to the range a number may take.
            let limit = FROST_MAX * p.density();
            if !(hi as f64 <= limit) {
                return Err(Error::value(format!(
                    "{op}: frost reaches {:.3e} document units somewhere; it must stay within 0..{FROST_MAX:e}",
                    hi as f64 / p.density()
                )));
            }
            if hi <= 0.0 {
                return Ok((0.0, None));
            }
            let inv_hi = 1.0 / hi;
            let mut m = vec![0.0f32; g.len()];
            par::rows_zip_mut(&mut m, layer.width, &g, layer.width, |_, dst, src| {
                for (o, &v) in dst.iter_mut().zip(src) {
                    *o = (v * inv_hi).clamp(0.0, 1.0);
                }
            });
            (hi, Some(m))
        }
    })
}

/// Largest frost, document units (the parameter's range).
const FROST_MAX: f64 = 1.0e5;

/// The text family's ops, for laying out letters.
fn text_ops() -> &'static Registry {
    static TEXT: OnceLock<Registry> = OnceLock::new();
    TEXT.get_or_init(|| {
        let mut reg = Registry::new();
        doodla_text::register(&mut reg);
        reg
    })
}

/// How to set a line of text in a box (document units).
struct TextBox<'a> {
    text: &'a str,
    font: Value,
    weight: f64,
    /// Left, top, width, height.
    rect: [f64; 4],
    /// The letter size; `None` fills the box.
    size: Option<f64>,
}

/// Coverage of `t`'s letters on `layer`'s grid, centered in its box.
fn text_coverage(env: Env, layer: &mut Layer, t: &TextBox) -> Result<Field> {
    let [x, y, w, h] = t.rect;
    let mut args = vec![
        ("text".to_string(), Value::Str(t.text.to_string())),
        ("x".to_string(), Value::Float(x)),
        ("y".to_string(), Value::Float(y)),
        ("width".to_string(), Value::Float(w.max(1e-6))),
        ("height".to_string(), Value::Float(h.max(1e-6))),
        ("align".to_string(), Value::Str("center".into())),
        ("valign".to_string(), Value::Str("center".into())),
        ("wrap".to_string(), Value::Str("word".into())),
        ("weight".to_string(), Value::Float(t.weight)),
        ("font".to_string(), t.font.clone()),
    ];
    match t.size {
        Some(sz) => {
            args.push(("size".to_string(), Value::Float(sz)));
            args.push(("fit".to_string(), Value::Str("shrink".into())));
        }
        None => {
            args.push(("size".to_string(), Value::Float(h.max(1e-6))));
            args.push(("fit".to_string(), Value::Str("box".into())));
        }
    }
    match text_ops().call("text_field", Target::Layer(layer), args, env)? {
        Value::Field(f) => Ok(Arc::unwrap_or_clone(f)),
        v => Err(Error::type_(format!("text_field returned {}", v.type_name()))),
    }
}

/// A font argument, or `default` when unset.
fn font_of(p: &Params, name: &str, default: &str) -> Value {
    match p.get(name) {
        Value::None => Value::Str(default.to_string()),
        v => v.clone(),
    }
}

/// The call's surroundings, to pass on to another op.
fn env_of(ctx: &OpCtx) -> Env {
    Env { density: ctx.density, inch: ctx.inch, extent: ctx.extent, canvas: ctx.canvas, seed: ctx.seed }
}

/// Softens a pixel height field just enough that steep steps antialias.
fn soften(height: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma <= 0.75 {
        crate::optics::soften3(height, w, h);
    } else {
        blur::gaussian_planes::<1>(height, w, h, sigma, sigma, Edge::Extend);
    }
}

/// Computes a per-pixel shadow multiplier (0..1, 1 = unshadowed) for `cover`
/// offset away from the light and blurred by `soft`. Applied in linear light
/// inside `optics::render` to avoid an extra sRGB round-trip.
fn shadow_map(cover: &[f32], w: usize, h: usize, strength: f32, offset: (f32, f32), soft: f32) -> Option<Vec<f32>> {
    if strength <= 0.0 {
        return None;
    }
    let mut sh = cover.to_vec();
    blur::gaussian_planes::<1>(&mut sh, w, h, soft, soft, Edge::Transparent);
    let (ox, oy) = offset;
    let mut mul = vec![1.0f32; w * h];
    let k = strength * 0.65;
    par::rows_mut(&mut mul, w, |y, row| {
        let sy = (y as f32 - oy).round() as isize;
        if sy < 0 || (sy as usize) >= h {
            return;
        }
        let srow = &sh[sy as usize * w..(sy as usize + 1) * w];
        for (x, o) in row.iter_mut().enumerate() {
            let sx = (x as f32 - ox).round() as isize;
            if sx >= 0 && (sx as usize) < w {
                let s = srow[sx as usize].clamp(0.0, 1.0);
                *o = 1.0 - k * s;
            }
        }
    });
    Some(mul)
}

/// Offset of a cast shadow, away from the light, for an object `lift` pixels up.
fn shadow_offset(p: &Params, lift: f32) -> (f32, f32) {
    let a = ang(p, "light_angle");
    let e = (p.angle("light_elevation") as f32).max(0.1);
    let d = lift / e.tan();
    (-a.cos() * d, -a.sin() * d)
}

/// A shape argument as coverage 0..1 on the layer's grid. Fields may hold coverage
/// or a signed distance in document units (negative inside).
fn coverage_on(v: &Value, layer: &Layer) -> Result<Field> {
    let empty = match v {
        Value::Layer(l) => l.width == 0 || l.height == 0,
        Value::Field(f) => f.width == 0 || f.height == 0,
        _ => false,
    };
    if empty {
        return Err(Error::value("glass_shape: the shape is empty (no pixels)"));
    }
    match v {
        Value::Layer(l) => Ok(Field::from_alpha(l).on_grid_of(layer)),
        Value::Field(f) => {
            let g = f.on_grid_of(layer);
            let (lo, hi) = f.min_max();
            if lo < -0.01 || hi > 1.01 {
                let d = layer.density as f32;
                Ok(Field { data: g.data.iter().map(|s| (0.5 - s * d).clamp(0.0, 1.0)).collect(), ..g })
            } else {
                Ok(g)
            }
        }
        v => Err(Error::type_(format!("shape expects a Layer or a Field, got {}", v.type_name()))),
    }
}

// ---------------------------------------------------------------------------
// glass

/// Looks at the layer through patterned glass.
pub const GLASS: OpSpec = OpSpec {
    name: "glass",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Shows the layer as seen through a sheet of glass: frosted, reeded, dimpled, hammered, pebbled, seeded (bubbles), glass blocks or prisms, or any height Field. The glass bends the view by its slopes, splits color at steep places, frosts, tints, and reflects highlights. Examples: `layer.glass(surface=\"frosted\")` puts the picture behind frosted glass; `layer.glass()` is reeded glass over it; `layer.glass(surface=\"clear\", frost=dd.text_field(\"Cafe\", x=500, y=500, size=200, align=\"center\", like=layer) * 12)` etches letters into a clear pane.",
    params: &[
        ParamSpec::choice("surface", &Kind::NAMES, "reeded").doc(
            "The glass: 'clear', 'frosted', 'reeded', 'dimpled', 'hammered', 'pebbled', 'seeded', 'blocks' or 'prism'.",
        ),
        ParamSpec::field("height")
            .optional()
            .doc("Any Field as the glass surface, heights in document units (times depth); replaces surface."),
        ParamSpec::length("scale", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .sweep(12.0, 120.0)
            .doc("Size of the pattern: reed pitch, dimple spacing, block size. Default suits the surface (reeds about 9 mm)."),
        ParamSpec::angle("angle", 0.0).sweep(0.0, PI).doc("Rotation of the pattern; reeds run vertically at 0."),
        ParamSpec::float("depth", 0.0)
            .optional()
            .range(-4.0, 4.0)
            .sweep(0.1, 1.0)
            .doc("How pronounced the relief is (negative inverts it: reeds become flutes). Default suits the surface or the op."),
        ParamSpec::float("irregularity", 0.15)
            .range(0.0, 2.0)
            .sweep(0.0, 1.0)
            .doc("How far the pattern wanders from perfectly regular, as in hand-rolled glass."),
        ParamSpec::length("thickness", 0.0).optional().range(0.0, 1.0e6).sweep(5.0, 120.0).doc(
            "How far behind the glass the picture lies, in document units (or '12mm'). Each rib or dimple \
             bends the view by its slope times this distance, so the look depends on it compared with the \
             pattern size: about one reed pitch keeps type readable with soft ribbing; three or more pitches \
             and each reed shows its own squeezed, mirrored sliver. Default: about one pattern size.",
        ),
        P_IOR,
        P_DISPERSION,
        P_FROST,
        P_TINT,
        P_REFLECTION,
        P_ENV,
        P_EDGES,
        ParamSpec::float("caustics", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Light focused by the glass onto what is beneath it, 0 none."),
        P_LANGLE,
        P_LELEV,
        P_LINEAR,
        ParamSpec::color("grout", "#cfcac0").doc("Color of the mortar between glass blocks."),
        P_SEED,
    ],
    run: glass,
};

/// How far beneath patterned glass the picture lies by default, in pattern sizes.
/// Reeds sit about one pitch above it, so type behind them stays readable with soft
/// ribbing; a larger `thickness` takes them past their focal length, where each rib
/// shows its own squeezed, mirrored sliver.
fn thick_factor(kind: Kind) -> f64 {
    match kind {
        Kind::Reeded => 1.1,
        Kind::Dimpled => 1.5,
        Kind::Hammered => 1.3,
        Kind::Pebbled => 1.1,
        Kind::Seeded => 1.4,
        Kind::Blocks => 0.7,
        Kind::Prism => 2.0,
        Kind::Frosted => 4.0,
        Kind::Clear => 0.0,
    }
}

/// The pattern on a panel's face: kind, size (document units) and default thickness.
fn panel_face(p: &Params, mm: f64) -> (Kind, f64, f64) {
    let kind = Kind::from_name(p.s("surface")).unwrap_or(Kind::Clear);
    let scale = len_or(p, "scale", kind.default_scale_mm() * mm).max(1e-6);
    (kind, scale, thick_factor(kind) * scale)
}

/// What `glass` builds from its parameters, in document units.
struct GlassGeom {
    kind: Kind,
    scale: f64,
    depth: f64,
    /// Thickness when the parameter is unset.
    default_thick: f64,
}

impl GlassGeom {
    fn of(p: &Params, mm: f64) -> Self {
        let kind = Kind::from_name(p.s("surface")).unwrap_or(Kind::Reeded);
        let custom = p.field("height").is_some();
        let scale = len_or(p, "scale", kind.default_scale_mm() * mm).max(1e-6);
        let depth = if p.is_set("depth") {
            p.f("depth")
        } else if custom {
            1.0
        } else {
            kind.default_depth()
        };
        let default_thick = if custom { 6.0 * mm } else { thick_factor(kind) * scale };
        Self { kind, scale, depth, default_thick }
    }
}

fn glass(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let seed = p.seed("seed");
    let fr_frame = frame(ctx);
    let geom = GlassGeom::of(p, mm);
    let mut o = optics(ctx, p, 0.0);
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let density = layer.density;
    let GlassGeom { kind, scale, depth, .. } = geom;
    let custom = p.field("height").cloned();
    let (mut hpx, mortar) = match &custom {
        Some(f) => {
            let g = f.on_grid_of(layer);
            let k = (depth * density) as f32;
            let mut out = vec![0.0f32; g.data.len()];
            par::rows_zip_mut(&mut out, w, &g.data, w, |_, dst, src| {
                for (o, &v) in dst.iter_mut().zip(src) {
                    *o = v * k;
                }
            });
            (out, None)
        }
        None => {
            let spec =
                SurfaceSpec { kind, scale, angle: p.angle("angle"), depth, irregularity: p.f("irregularity"), seed };
            let out = surface_height(&spec, w, h, layer.extent());
            let k = density as f32;
            let mut hdata = out.height.data;
            if (k - 1.0).abs() > 1e-6 {
                par::chunks_mut(&mut hdata, 8192, |_, c| {
                    for v in c {
                        *v *= k;
                    }
                });
            }
            (hdata, out.mortar)
        }
    };
    if custom.is_some() || matches!(kind, Kind::Prism | Kind::Blocks) {
        soften(&mut hpx, w, h, 0.6);
    }
    let thick = len_or(p, "thickness", geom.default_thick) * density;
    o.thickness = thick as f32;
    // The light reeds focus is drawn where its lines are sharpest, about one and a half
    // pitches down, unless the distance to the picture is given.
    o.caustic_distance = if kind == Kind::Reeded && custom.is_none() && !p.is_set("thickness") {
        (1.6 * scale * density) as f32
    } else {
        thick as f32
    };
    let (fr, fmap) = frost(o.op, p, layer, kind.default_frost_mm() * mm * density)?;
    o.frost = fr;
    o.caustics = p.f("caustics") as f32;
    o.edge_max = 0.16;
    o.roughness = 0.045;
    // Patterned glasses catch thin, bright directional highlights on their ribs/dimples
    // instead of broad gray environment contours; flat clear glass keeps a clean window sheen.
    if custom.is_some() {
        o.env_light_gain = 0.85;
        o.key_spec = 0.28;
        o.key_power = 420.0;
    } else {
        match kind {
            Kind::Clear => {
                o.env_light_gain = 2.0;
                o.key_spec = 0.0;
                o.roughness = 0.05;
            }
            Kind::Frosted => {
                o.env_light_gain = 1.0;
                o.key_spec = 0.16;
                o.key_power = 260.0;
            }
            Kind::Blocks => {
                o.edge_max = 0.22;
                o.env_light_gain = 1.15;
                o.key_spec = 0.42;
                o.key_power = 280.0;
                o.roughness = 0.05;
            }
            Kind::Reeded | Kind::Prism => {
                o.edge_max = 0.12;
                o.env_light_gain = 0.42;
                o.key_spec = 0.26;
                o.key_power = 640.0;
                o.roughness = 0.035;
            }
            Kind::Dimpled => {
                o.edge_max = 0.12;
                o.env_light_gain = 0.34;
                o.key_spec = 0.15;
                o.key_power = 540.0;
                o.roughness = 0.04;
            }
            Kind::Hammered => {
                o.edge_max = 0.12;
                o.env_light_gain = 0.32;
                o.key_spec = 0.18;
                o.key_power = 480.0;
                o.roughness = 0.045;
            }
            Kind::Pebbled => {
                o.edge_max = 0.10;
                o.env_light_gain = 0.28;
                o.key_spec = 0.14;
                o.key_power = 500.0;
                o.roughness = 0.055;
            }
            Kind::Seeded => {
                o.edge_max = 0.18;
                o.env_light_gain = 0.45;
                o.key_spec = 0.30;
                o.key_power = 520.0;
                o.roughness = 0.04;
            }
        }
    }
    // Only genuinely frosted glass (above ~0.45 mm) scatters a milky veil and turns
    // reflections matte; lightly pebbled or glass-block surfaces stay clear and glossy.
    // The veil follows the frost in millimeters, so it is the same at every density.
    let fr_mm = fr / (mm * density).max(1e-6) as f32;
    let frost_veil = smoothstep(0.42, 0.9, fr_mm);
    if frost_veil > 0.0 {
        o.haze = frost_veil * (0.1 * fr_mm.sqrt()).min(0.3);
        o.haze_scene = Some([0.5, 0.4]);
        o.roughness = 0.05 + 0.30 * frost_veil;
    }
    if kind == Kind::Frosted {
        if let Some(m) = &fmap {
            par::rows_zip_mut(&mut hpx, w, m, w, |_, hrow, mrow| {
                for (v, &f) in hrow.iter_mut().zip(mrow) {
                    *v *= f;
                }
            });
        }
    }
    let pane = Pane { height: &hpx, cover: None, frost: fmap.as_deref(), haze: fmap.as_deref(), shadow: None };
    render(layer, &pane, &o)?;
    if let Some(m) = mortar {
        lay_mortar(layer, &m, p.color("grout"), seed, fr_frame.offset_px());
    }
    Ok(Value::None)
}

/// Paints mortar between glass blocks: the grout color with a little sandy texture,
/// its grain hashed from document pixels.
fn lay_mortar(layer: &mut Layer, mortar: &[f32], grout: Color, seed: u64, (ox, oy): (i64, i64)) {
    let w = layer.width;
    let g = grout.premultiplied();
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let m = mortar[y * w + x];
            if m <= 0.0 {
                continue;
            }
            let n = doodla_core::rng::unit_f32(doodla_core::rng::hash2(seed ^ 0x6a0, x as i64 + ox, y as i64 + oy));
            let k = 0.92 + 0.12 * n;
            let px = &mut row[x * 4..x * 4 + 4];
            for c in 0..3 {
                px[c] += (g[c] * k - px[c]) * m;
            }
            px[3] += (g[3] - px[3]) * m;
        }
    });
}

// ---------------------------------------------------------------------------
// glass_surface

/// A patterned glass surface as a height field.
pub const GLASS_SURFACE: OpSpec = OpSpec {
    name: "glass_surface",
    family: "glass",
    kind: OpKind::Field,
    doc: "Heights (document units) of a patterned glass surface, for glass(height=...), relief() or field math.",
    params: &[
        ParamSpec::choice("surface", &Kind::NAMES, "reeded").doc(
            "The pattern: 'clear', 'frosted', 'reeded', 'dimpled', 'hammered', 'pebbled', 'seeded', 'blocks' or 'prism'.",
        ),
        ParamSpec::length("scale", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Size of the pattern. Default suits the surface or the op."),
        ParamSpec::angle("angle", 0.0).sweep(0.0, PI).doc("Rotation of the pattern; reeds run vertically at 0."),
        ParamSpec::float("depth", 0.0)
            .optional()
            .range(-4.0, 4.0)
            .sweep(0.1, 1.0)
            .doc("How pronounced the relief is. Default suits the surface or the op."),
        ParamSpec::float("irregularity", 0.15).range(0.0, 2.0).sweep(0.0, 1.0).doc("How far the pattern wanders."),
        P_SEED,
    ],
    run: glass_surface,
};

fn glass_surface(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let grid = ctx.new_field();
    let kind = Kind::from_name(p.s("surface")).unwrap_or(Kind::Reeded);
    let spec = SurfaceSpec {
        kind,
        scale: len_or(p, "scale", kind.default_scale_mm() * mm(ctx)).max(1e-6),
        angle: p.angle("angle"),
        depth: if p.is_set("depth") { p.f("depth") } else { kind.default_depth() },
        irregularity: p.f("irregularity"),
        seed: p.seed("seed"),
    };
    let out = surface_height(&spec, grid.width, grid.height, grid.extent);
    Ok(Value::Field(Arc::new(out.height)))
}

// ---------------------------------------------------------------------------
// Thick glass objects: panels, shapes and the magnifier

/// Renders a slab of glass whose top is `height` (pixels) and whose outline is
/// `cover`, lying `lift` pixels above the layer.
#[allow(clippy::too_many_arguments)]
fn slab(
    layer: &mut Layer,
    p: &Params,
    mut o: Optics,
    mut hpx: Vec<f32>,
    cover: &[f32],
    thick: f64,
    lift: f32,
    frost_default: f64,
    rim_glow: f32,
    env_gain: f32,
) -> Result<()> {
    let (w, h) = (layer.width, layer.height);
    soften(&mut hpx, w, h, 0.6);
    let sh = shadow_map(cover, w, h, p.f("shadow") as f32, shadow_offset(p, lift), lift.max(2.0) * 0.6 + 1.0);
    o.thickness = thick as f32;
    let (fr, fmap) = frost(o.op, p, layer, frost_default)?;
    o.frost = fr;
    o.caustics = p.f("caustics") as f32;
    o.caustic_distance = lift.max(1.0) + thick as f32 * 0.5;
    o.roughness = 0.07;
    o.edge_max = 0.36;
    o.env_light_gain = env_gain;
    let refl = p.f("reflection") as f32;
    // A crisp sheen where the rounded glass faces the light, plus a grazing Fresnel rim
    // highlight so thick clear glass always reads cleanly even over dark pictures.
    o.key_spec = 0.75;
    o.key_power = 200.0;
    o.glints = 0.35 * refl;
    o.glint_power = 160.0;
    o.rim_glow = rim_glow * refl;
    // A frosted face scatters a faint veil of the light around it.
    let fr_mm = fr as f64 / px_per_mm(p).max(1e-9);
    o.haze = 0.08 * smoothstep(0.05, 0.25, fr_mm as f32);
    o.haze_scene = Some([0.45, 0.5]);
    let pane =
        Pane { height: &hpx, cover: Some(cover), frost: fmap.as_deref(), haze: fmap.as_deref(), shadow: sh.as_deref() };
    render(layer, &pane, &o)
}

/// A rounded rectangle of thick glass.
pub const GLASS_PANEL: OpSpec = OpSpec {
    name: "glass_panel",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Lays a rounded rectangle of thick clear glass over the layer, the interface-style glass panel: the rounded rim bends and magnifies what is beneath, the face can be frosted and tinted, the rim catches soft highlights, and the panel casts a faint shadow. Examples: `layer.glass_panel(x=100, y=300, w=800, h=400, frost=\"2mm\", text=\"Hello\")` is a frosted card with text on it; `layer.glass_panel(x=100, y=100, w=800, h=800, surface=\"reeded\")` a reeded glass panel.",
    params: &[
        ParamSpec::length("x", 0.0).sweep(0.0, 300.0).geo(doodla_core::op::Geo::X).doc("Left edge."),
        ParamSpec::length("y", 0.0).sweep(0.0, 600.0).geo(doodla_core::op::Geo::Y).doc("Top edge."),
        ParamSpec::length("w", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Width; default the canvas width less the margins."),
        ParamSpec::length("h", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Height; default the canvas height less the margins."),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Corner radius; default a quarter of the shorter side."),
        ParamSpec::length("bezel", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Width of the curved rim, where the view bends; default about a sixth of the shorter side."),
        ParamSpec::choice("surface", &Kind::NAMES, "clear").doc(
            "Pattern of the face: 'clear', or the patterned glasses of glass(): 'reeded', 'dimpled', 'hammered' and so on.",
        ),
        ParamSpec::length("scale", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Size of the face's pattern (reed pitch, dimple spacing); default suits the surface."),
        P_THICKNESS,
        P_IOR,
        ParamSpec::float("dispersion", 0.4).range(0.0, 2.0).sweep(0.0, 1.0).doc("Color fringes in the rim."),
        P_FROST,
        P_TINT,
        P_REFLECTION,
        ParamSpec::choice("environment", &Environment::NAMES, "softbox")
            .doc("What the glass reflects: 'studio', 'softbox', 'window', 'dark' or 'sky'."),
        ParamSpec::float("edges", 0.25).range(0.0, 1.0).sweep(0.0, 1.0).doc("How dark the steepest rim gets."),
        ParamSpec::float("caustics", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Light focused by the rim onto what is beneath."),
        ParamSpec::str("text", "").optional().doc("Text printed on the panel, centered and sized to fit inside the rim."),
        ParamSpec::color("text_color", "white").doc("Color of the text (its alpha makes it translucent)."),
        ParamSpec::new("font", ParamKind::Any, DefaultValue::Str("Inter")).doc("Font of the text."),
        ParamSpec::float("weight", 700.0).range(1.0, 1000.0).sweep(300.0, 900.0).doc("Weight of the text."),
        ParamSpec::length("text_size", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Size of the text; default as large as fits inside the rim."),
        P_SHADOW,
        P_LANGLE,
        P_LELEV,
        P_LINEAR,
    ],
    run: glass_panel,
};

/// Signed distance to a rounded rectangle (pixels, positive inside).
#[inline]
fn rounded_rect_inside(px: f32, py: f32, cx: f32, cy: f32, hx_r: f32, hy_r: f32, r: f32) -> f32 {
    let qx = (px - cx).abs() - hx_r;
    let qy = (py - cy).abs() - hy_r;
    let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - r;
    -outside
}

fn glass_panel(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let env = env_of(ctx);
    let ctx_seed = ctx.seed;
    let canvas = ctx.canvas;
    let o = optics(ctx, p, 0.0);
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let d = layer.density;
    let ext = layer.extent();
    // Sizes default to the document, the position is placed on this layer's grid.
    let x0 = (p.f("x") - ext.x) * d;
    let y0 = (p.f("y") - ext.y) * d;
    let pw = len_or(p, "w", canvas.w - 2.0 * (p.f("x") - canvas.x)) * d;
    let ph = len_or(p, "h", canvas.h - 2.0 * (p.f("y") - canvas.y)) * d;
    if pw <= 0.0 || ph <= 0.0 {
        return Err(Error::value("glass_panel: w and h must be positive"));
    }
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let short = pw.min(ph);
    let radius = (len_or(p, "radius", short / d * 0.25) * d) as f32;
    let bezel = (len_or(p, "bezel", short / d / 6.0) * d).max(1.0) as f32;
    let (x0, y0, x1, y1) = (x0 as f32, y0 as f32, (x0 + pw) as f32, (y0 + ph) as f32);
    let cx = (x0 + x1) * 0.5;
    let cy = (y0 + y1) * 0.5;
    let hx = (x1 - x0) * 0.5;
    let hy = (y1 - y0) * 0.5;
    let r = radius.min(hx).min(hy).max(0.0);
    let hx_r = hx - r;
    let hy_r = hy - r;
    let inv_bezel = 1.0 / bezel;
    let mut cover = vec![0.0f32; w * h];
    let mut hpx = vec![0.0f32; w * h];
    par::rows_mut(&mut cover, w, |y, row| {
        let py = y as f32 + 0.5;
        for (x, c) in row.iter_mut().enumerate() {
            let s = rounded_rect_inside(x as f32 + 0.5, py, cx, cy, hx_r, hy_r, r);
            *c = (s + 0.5).clamp(0.0, 1.0);
        }
    });
    par::rows_mut(&mut hpx, w, |y, row| {
        let py = y as f32 + 0.5;
        for (x, o) in row.iter_mut().enumerate() {
            let s = rounded_rect_inside(x as f32 + 0.5, py, cx, cy, hx_r, hy_r, r);
            if s > 0.0 {
                let t = (s * inv_bezel).min(1.0);
                let u = 1.0 - t;
                *o = bezel * 0.85 * (1.0 - u * u).max(0.0).powf(0.75);
            }
        }
    });
    let (face, face_scale, face_thick) = panel_face(p, mm);
    let mut frost_default = 0.0;
    if face != Kind::Clear {
        let spec = SurfaceSpec {
            kind: face,
            scale: face_scale,
            angle: 0.0,
            depth: face.default_depth(),
            irregularity: 0.1,
            seed: ctx_seed,
        };
        let pat = surface_height(&spec, w, h, ext);
        let k = d as f32;
        // The pattern rides on the face and fades out over the rim.
        par::rows_zip_mut(&mut hpx, w, &pat.height.data, w, |y, hrow, prow| {
            let py = y as f32 + 0.5;
            for (x, (o, &v)) in hrow.iter_mut().zip(prow).enumerate() {
                let s = rounded_rect_inside(x as f32 + 0.5, py, cx, cy, hx_r, hy_r, r);
                if s > 0.0 {
                    *o += v * k * smoothstep(0.3, 1.0, s * inv_bezel);
                }
            }
        });
        frost_default = face.default_frost_mm() * mm * d;
    }
    let thick = len_or(p, "thickness", (bezel as f64 / d * 1.2).max(face_thick)) * d;
    slab(layer, p, o, hpx, &cover, thick, bezel * 0.6, frost_default, 0.42, 1.9)?;
    if let Value::Str(text) = p.get("text") {
        if !text.trim().is_empty() {
            // Inside the rim, in document units.
            let b = bezel as f64 / d;
            let (px, py) = (p.f("x"), p.f("y"));
            let t = TextBox {
                text,
                font: font_of(p, "font", "Inter"),
                weight: p.f("weight"),
                rect: [px + b, py + b, pw / d - 2.0 * b, ph / d - 2.0 * b],
                size: p.is_set("text_size").then(|| p.f("text_size")),
            };
            let cov = text_coverage(env, layer, &t)?;
            let col = p.color("text_color").premultiplied();
            par::rows_mut(&mut layer.data, w * 4, |y, row| {
                let crow = &cov.data[y * w..(y + 1) * w];
                for (px, &c) in row.chunks_exact_mut(4).zip(crow) {
                    if c > 0.0 {
                        for k in 0..4 {
                            px[k] = px[k] * (1.0 - c * col[3]) + col[k] * c;
                        }
                    }
                }
            });
        }
    }
    Ok(Value::None)
}

/// Any shape as thick glass.
pub const GLASS_SHAPE: OpSpec = OpSpec {
    name: "glass_shape",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Turns a shape into a piece of thick glass lying on the layer: glass letters, a glass badge. The rounded edges bend and split what is beneath, catch bright rim highlights and focus light beside the shape. Examples: `layer.glass_shape(\"Glass\")` makes the word glass letters in the middle of the page; `layer.glass_shape(dd.text_field(\"A\", x=500, y=700, size=600, align=\"center\", like=layer))` places the letter yourself.",
    params: &[
        ParamSpec::new("shape", ParamKind::Any, DefaultValue::Required).placed().doc(
            "The shape: text (its letters fill the middle of the document), a Layer (its alpha), or a Field of coverage 0..1 or signed distance (text_field gives either).",
        ),
        ParamSpec::new("font", ParamKind::Any, DefaultValue::Str("Inter"))
            .doc("Font of text shapes: a family name or a generic one ('sans', 'serif', 'display')."),
        ParamSpec::float("weight", 900.0).range(1.0, 1000.0).sweep(300.0, 900.0).doc("Weight of text shapes; heavy letters hold the most glass."),
        ParamSpec::choice("profile", &["pillow", "round", "flat", "chisel"], "pillow")
            .doc("Cross-section of the edge: 'pillow' a full dome, 'round' a rounded edge with a flat top, 'flat' soft shoulders, 'chisel' a straight bevel."),
        ParamSpec::length("bevel", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("How far in from the edge the glass reaches full height; default the half-width of the thickest stroke, so the glass is domed right across."),
        P_THICKNESS,
        P_IOR,
        ParamSpec::float("dispersion", 0.5).range(0.0, 2.0).sweep(0.0, 1.0).doc("Color fringes at the edges."),
        P_FROST,
        P_TINT,
        P_REFLECTION,
        ParamSpec::choice("environment", &Environment::NAMES, "studio")
            .doc("What the glass reflects: 'studio', 'softbox', 'window', 'dark' or 'sky'."),
        ParamSpec::float("edges", 0.35).range(0.0, 1.0).sweep(0.0, 1.0).doc("How dark the steepest edges get."),
        ParamSpec::float("caustics", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Light focused by the glass onto the page beside it, 0 none."),
        ParamSpec::float("shadow", 0.45)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Soft shadow the glass casts on what is beneath, 0 none."),
        P_LANGLE,
        P_LELEV,
        P_LINEAR,
    ],
    run: glass_shape,
};

fn glass_shape(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let o = optics(ctx, p, 0.0);
    let env = env_of(ctx);
    let c = ctx.canvas;
    let layer = ctx.layer()?;
    let d = layer.density;
    let cov = match p.get("shape") {
        Value::Str(text) => {
            // Letters filling the middle of the document.
            let (mx, my) = (c.w * 0.08, c.h * 0.12);
            let t = TextBox {
                text,
                font: font_of(p, "font", "Inter"),
                weight: p.f("weight"),
                rect: [c.x + mx, c.y + my, c.w - 2.0 * mx, c.h - 2.0 * my],
                size: None,
            };
            text_coverage(env, layer, &t)?
        }
        v => coverage_on(v, layer)?,
    };
    if layer.width == 0 || layer.height == 0 {
        return Ok(Value::None);
    }
    let profile = Profile::from_name(p.s("profile")).unwrap_or(Profile::Pillow);
    // Reuse the signed distance field when computing the default bevel width so we
    // never run the distance transform twice.
    let (bevel, hf) = if p.is_set("bevel") {
        let bevel = p.f("bevel");
        let spec = HeightSpec { profile, width: bevel, depth: bevel, ..Default::default() };
        (bevel, height_from_coverage(&cov, &spec))
    } else {
        let sd = signed_distance(&cov);
        let deepest = sd.data.iter().fold(0.0f32, |a, &b| a.min(b));
        let bevel = (-deepest as f64).max(0.5 * mm);
        let spec = HeightSpec { profile, width: bevel, depth: bevel, ..Default::default() };
        (bevel, height_from_distance(&sd, &spec))
    };
    let d32 = d as f32;
    let mut hpx = hf.data;
    if (d32 - 1.0).abs() > 1e-6 {
        par::chunks_mut(&mut hpx, 8192, |_, c| {
            for v in c {
                *v *= d32;
            }
        });
    }
    let thick = len_or(p, "thickness", bevel * 3.0) * d;
    let lift = (bevel * d) as f32;
    slab(layer, p, o, hpx, &cov.data, thick, lift, 0.0, 0.68, 1.9)?;
    Ok(Value::None)
}

/// A round magnifying lens.
pub const MAGNIFIER: OpSpec = OpSpec {
    name: "magnifier",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Holds a round lens over the layer: what is beneath is magnified in the middle and bends away toward the rim, with color fringes and highlights. power below 1 makes a reducing lens. Example: `layer.magnifier(x=600, y=400, radius=150, rim=8)`.",
    params: &[
        ParamSpec::length("x", 0.0)
            .optional()
            .sweep(0.0, 1000.0)
            .geo(doodla_core::op::Geo::X)
            .doc("Center; default the middle of the canvas."),
        ParamSpec::length("y", 0.0)
            .optional()
            .sweep(0.0, 1000.0)
            .geo(doodla_core::op::Geo::Y)
            .doc("Center; default the middle of the canvas."),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Radius of the lens; default a quarter of the shorter canvas side."),
        ParamSpec::float("power", 2.0)
            .range(0.2, 8.0)
            .sweep(0.5, 3.5)
            .doc("Magnification in the middle: 2 doubles, 0.5 halves."),
        ParamSpec::length("rim", 0.0).optional().range(0.0, 1.0e5).doc("Width of a frame around the lens; 0 for none."),
        ParamSpec::color("rim_color", "#2a2a2c").doc("Color of the frame."),
        P_THICKNESS,
        P_IOR,
        ParamSpec::float("dispersion", 0.4).range(0.0, 2.0).sweep(0.0, 1.0).doc("Color fringes toward the rim."),
        P_TINT,
        P_REFLECTION,
        ParamSpec::choice("environment", &Environment::NAMES, "softbox")
            .doc("What the glass reflects: 'studio', 'softbox', 'window', 'dark' or 'sky'."),
        ParamSpec::float("edges", 0.3).range(0.0, 1.0).sweep(0.0, 1.0).doc("How dark the rim of the glass gets."),
        P_FROST,
        ParamSpec::float("caustics", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Sunlight focused by the lens onto the page (a burning spot), 0 none."),
        P_SHADOW,
        P_LANGLE,
        P_LELEV,
        P_LINEAR,
    ],
    run: magnifier,
};

fn magnifier(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let canvas = ctx.canvas;
    let o = optics(ctx, p, 0.0);
    let linear = o.linear;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let d = layer.density;
    let ext = layer.extent();
    // The lens defaults to the middle of the document, placed on this layer's grid.
    let cx = ((len_or(p, "x", canvas.x + canvas.w * 0.5) - ext.x) * d) as f32;
    let cy = ((len_or(p, "y", canvas.y + canvas.h * 0.5) - ext.y) * d) as f32;
    let a = (len_or(p, "radius", canvas.w.min(canvas.h) * 0.25) * d).max(2.0) as f32;
    let m = p.f("power") as f32;
    let ior = p.f("ior") as f32;
    let thick = (len_or(p, "thickness", a as f64 / d * 0.8) * d) as f32;
    let k = 1.0 - 1.0 / ior.max(1.01);
    let amp = a * a * (1.0 - 1.0 / m.max(0.05)) / (2.0 * thick.max(1.0) * k);
    let inv_a2 = 1.0 / (a * a);
    let mut cover = vec![0.0f32; w * h];
    let mut hpx = vec![0.0f32; w * h];
    par::rows_mut(&mut cover, w, |y, row| {
        let dy = y as f32 + 0.5 - cy;
        let dy2 = dy * dy;
        for (x, c) in row.iter_mut().enumerate() {
            let dx = x as f32 + 0.5 - cx;
            let r = (dx * dx + dy2).sqrt();
            *c = (a - r + 0.5).clamp(0.0, 1.0);
        }
    });
    par::rows_mut(&mut hpx, w, |y, row| {
        let dy = y as f32 + 0.5 - cy;
        let dy2 = dy * dy;
        for (x, o) in row.iter_mut().enumerate() {
            let dx = x as f32 + 0.5 - cx;
            let rho2 = ((dx * dx + dy2) * inv_a2).min(1.0);
            *o = amp * (1.0 - rho2);
        }
    });
    // A clear lens shows the picture unveiled: no broad glow over its steep dome and only
    // a faint reflection of the room; its rim highlight is a thin line drawn below.
    slab(layer, p, o, hpx, &cover, thick as f64, a * 0.25, 0.0, 0.0, 0.5)?;
    rim_highlight(layer, cx, cy, a, ang(p, "light_angle"), p.f("reflection") as f32, linear);
    let rim = len_or(p, "rim", 0.0) * d;
    if rim > 0.0 {
        let rim = rim as f32;
        let col = p.color("rim_color");
        let base = lin(col);
        let wpx = layer.width;
        if linear {
            color::to_linear_premul(&mut layer.data);
        }
        const RIM_SUB: [(f32, f32); 4] = [(-0.375, -0.125), (0.125, -0.375), (-0.125, 0.375), (0.375, 0.125)];
        par::rows_mut(&mut layer.data, wpx * 4, |y, row| {
            let dy_c = y as f32 + 0.5 - cy;
            if dy_c.abs() > a + rim + 1.5 {
                return;
            }
            let dy2 = dy_c * dy_c;
            for x in 0..wpx {
                let dx_c = x as f32 + 0.5 - cx;
                let r_c = (dx_c * dx_c + dy2).sqrt();
                if r_c < a - 1.5 || r_c > a + rim + 1.5 {
                    continue;
                }
                let mut acc = [0.0f32; 3];
                let mut cov_sum = 0.0f32;
                for &(ox, oy) in &RIM_SUB {
                    let dx = dx_c + ox;
                    let dy = dy_c + oy;
                    let r = (dx * dx + dy * dy).sqrt();
                    let sc = (((r - a) * 2.0 + 0.5).clamp(0.0, 1.0)) * (((a + rim - r) * 2.0 + 0.5).clamp(0.0, 1.0));
                    if sc <= 0.0 {
                        continue;
                    }
                    let u = ((r - a) / rim).clamp(0.0, 1.0) * 2.0 - 1.0;
                    let face = -(dx + dy) * std::f32::consts::FRAC_1_SQRT_2 / r.max(1.0);
                    let crest = (1.0 - u * u).max(0.0);
                    let lit = 0.55 + 0.45 * face * u.signum() * (1.0 - crest) + 0.6 * crest.powi(6);
                    let spec = 0.08 * crest.powi(12);
                    for k in 0..3 {
                        acc[k] += (base[k] * lit + spec) * sc;
                    }
                    cov_sum += sc;
                }
                let cov = cov_sum * 0.25;
                if cov <= 0.0 {
                    continue;
                }
                let px = &mut row[x * 4..x * 4 + 4];
                for k in 0..3 {
                    px[k] = px[k] * (1.0 - cov) + acc[k] * 0.25;
                }
                px[3] += (1.0 - px[3]) * cov;
            }
        });
        if linear {
            color::to_srgb_premul(&mut layer.data);
        }
    }
    Ok(Value::None)
}

/// The thin bright line where a lens's edge catches the light: brightest facing the
/// light, fainter opposite (light that crossed the glass), about a fiftieth of the
/// radius wide and never under a pixel and a half.
fn rim_highlight(layer: &mut Layer, cx: f32, cy: f32, a: f32, light: f32, strength: f32, linear: bool) {
    if strength <= 0.0 {
        return;
    }
    let bw = (a * 0.02).max(1.5);
    let (ly, lx) = light.sin_cos();
    let w = layer.width;
    if linear {
        color::to_linear_premul(&mut layer.data);
    }
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let dy = y as f32 + 0.5 - cy;
        if dy.abs() > a + 1.0 {
            return;
        }
        for x in 0..w {
            let dx = x as f32 + 0.5 - cx;
            let r = (dx * dx + dy * dy).sqrt();
            let inside = a - r;
            if !(-0.5..=bw * 2.0).contains(&inside) {
                continue;
            }
            // A soft line peaking half a width inside the edge, antialiased at the edge.
            let u = (inside - bw * 0.5) / bw;
            let band = (-u * u * 2.5).exp() * (inside + 0.5).clamp(0.0, 1.0);
            let face = (dx * lx + dy * ly) / r.max(1e-3);
            let lit = 0.12 + 0.55 * face.max(0.0).powf(1.5) + 0.18 * (-face).max(0.0).powi(2);
            let k = (strength * band * lit).min(1.0);
            let px = &mut row[x * 4..x * 4 + 4];
            for c in 0..3 {
                px[c] += (px[3] - px[c]) * k;
            }
        }
    });
    if linear {
        color::to_srgb_premul(&mut layer.data);
    }
}

// ---------------------------------------------------------------------------
// wet_glass

/// Rain and condensation on a window.
pub const WET_GLASS: OpSpec = OpSpec {
    name: "wet_glass",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Shows the layer through a wet window: drops of many sizes, each a tiny upside-down view of the scene, misted condensation between them, and drops that have run down leaving clear trails. The scene beyond is softly out of focus. t makes the running drops move. Examples: `photo.wet_glass()` is rain on a window over the photo; `photo.wet_glass(fog=1, drops=0.3, trails=0.8)` a misted pane with drips; render frames with `t=frame / 30` to animate.",
    params: &[
        ParamSpec::length("size", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Radius of a typical large drop; default 4 mm."),
        ParamSpec::float("drops", 0.6).range(0.0, 1.0).sweep(0.1, 1.0).doc("How many drops, 0..1."),
        ParamSpec::float("fog", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Condensation misting the glass between drops."),
        ParamSpec::float("trails", 0.4)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How many drops have run down, leaving clear trails."),
        ParamSpec::length("blur", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("How out of focus the scene beyond is; default about half a drop."),
        P_THICKNESS,
        ParamSpec::float("ior", 1.33).range(1.0, 2.5).sweep(1.1, 1.8).doc("Index of refraction; 1.33 is water."),
        ParamSpec::float("dispersion", 0.2).range(0.0, 2.0).sweep(0.0, 1.0).doc("Color fringes in the drops."),
        P_TINT,
        ParamSpec::float("reflection", 1.4)
            .range(0.0, 5.0)
            .sweep(0.0, 3.0)
            .doc("Strength of the highlights on the drops."),
        ParamSpec::choice("environment", &Environment::NAMES, "window")
            .doc("What the drops reflect: 'studio', 'softbox', 'window', 'dark' or 'sky'."),
        ParamSpec::float("edges", 0.25).range(0.0, 1.0).sweep(0.0, 1.0).doc("How dark the rims of the drops are."),
        P_LANGLE,
        P_LELEV,
        P_LINEAR,
        P_T,
        P_SEED,
    ],
    run: wet_glass,
};

fn wet_glass(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let base = optics(ctx, p, 0.0);
    let fr = base.frame;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let d = layer.density;
    let size = (len_or(p, "size", 4.0 * mm) * d).max(0.5) as f32;
    let spec = WetSpec {
        size,
        drops: p.f("drops") as f32,
        fog: p.f("fog") as f32,
        trails: p.f("trails") as f32,
        seed: p.seed("seed"),
        t: p.f_or("t", 0.0) as f32,
    };
    let wet = wet_window_in(&spec, w, h, fr)?;
    let hpx = wet.height;
    let blur_px = (len_or(p, "blur", size as f64 / d * 0.5) * d) as f32;
    let fog_px = size * 0.9;
    let sigma = blur_px.max(fog_px * spec.fog.min(1.0)).max(0.0);
    let frost_map: Option<Vec<f32>> = (sigma > 0.3).then(|| {
        let base = blur_px / sigma;
        let inv_base = 1.0 - base;
        let mut fm = vec![0.0f32; w * h];
        par::rows_mut(&mut fm, w, |y, row| {
            let off = y * w;
            let wrow = &wet.wet[off..off + w];
            let frow = &wet.fog[off..off + w];
            for x in 0..w {
                row[x] = (1.0 - wrow[x]) * (base + inv_base * frow[x].min(1.0));
            }
        });
        fm
    });
    let haze_map: Option<Vec<f32>> = (spec.fog > 0.0).then_some(wet.fog);
    let thick = len_or(p, "thickness", size as f64 / d * 20.0) * d;
    let mut o = base;
    o.thickness = thick as f32;
    o.caustic_distance = thick as f32;
    o.frost = sigma;
    o.haze = if spec.fog > 0.0 { 0.11 } else { 0.0 };
    o.haze_scene = Some([0.72, 0.04]);
    o.roughness = 0.04;
    o.edge_max = 0.22;
    o.env_light_gain = 1.6;
    o.key_spec = 0.55;
    o.key_power = 520.0;
    o.drop_caustic = 0.34 * (p.f("reflection") as f32).min(2.0);
    let pane = Pane { height: &hpx, cover: None, frost: frost_map.as_deref(), haze: haze_map.as_deref(), shadow: None };
    render(layer, &pane, &o)?;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// water

/// Looking down into water.
pub const WATER: OpSpec = OpSpec {
    name: "water",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Puts the layer under a sheet of moving water seen from above: wind waves and rings spreading from points bend the view, focus sunlight into bright caustic networks on the bottom, tint it with depth, and glint. t moves the water. Examples: `layer.water()` is a sunlit pool over the picture; `layer.water(waves=0.1, points=[(500, 500)], t=0.6)` a ring spreading from a drop.",
    params: &[
        ParamSpec::length("depth", 0.0).optional().range(0.0, 1.0e6).doc(
            "Depth of the water over the layer: deeper bends the view more and spreads the caustics. Default 140 mm.",
        ),
        ParamSpec::length("scale", 0.0).optional().range(0.0, 1.0e6).doc("Typical length of the waves; default 60 mm."),
        ParamSpec::float("waves", 0.55).range(0.0, 3.0).sweep(0.0, 1.5).doc("How rough the water is, 0 still."),
        ParamSpec::angle("angle", 0.4).sweep(0.0, PI).doc("Direction the wind blows the waves."),
        ParamSpec::new("points", ParamKind::Points, DefaultValue::None)
            .doc("Centers of ring ripples, [(x, y), ...] in document units."),
        ParamSpec::length("ripple", 0.0).optional().range(0.0, 1.0e6).doc("Wavelength of the rings; default 6 mm."),
        ParamSpec::float("ripple_height", 1.0).range(0.0, 4.0).sweep(0.0, 2.0).doc("Height of the rings."),
        ParamSpec::float("caustics", 0.85)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Strength of the sunlight focused on the bottom, 0 none."),
        ParamSpec::color("tint", "#cbe9e4")
            .doc("Color the water gives the bottom at the full depth; white is perfectly clear."),
        ParamSpec::float("murk", 0.08)
            .range(0.0, 1.0)
            .sweep(0.0, 0.8)
            .doc("Light scattered in the water, veiling the bottom."),
        ParamSpec::float("ior", 1.33).range(1.0, 2.5).sweep(1.1, 1.8).doc("Index of refraction; 1.33 is water."),
        ParamSpec::float("dispersion", 0.1)
            .range(0.0, 2.0)
            .sweep(0.0, 1.0)
            .doc("Color fringes in the caustics and slopes."),
        P_REFLECTION,
        ParamSpec::choice("environment", &Environment::NAMES, "sky")
            .doc("What the surface reflects: 'studio', 'softbox', 'window', 'dark' or 'sky'."),
        ParamSpec::float("glints", 0.5).range(0.0, 4.0).sweep(0.0, 1.5).doc("Sparkle of the sun on the wave crests."),
        P_LANGLE,
        P_LELEV,
        P_LINEAR,
        P_T,
        P_SEED,
    ],
    run: water,
};

/// Most ring centers `water` takes.
const MAX_RING_POINTS: usize = 10_000;
/// Most ring-pixel visits (points times the pixels each ring covers) one call does.
const MAX_RING_WORK: usize = 2_000_000_000;

/// Ring centers in document units.
fn ring_points(p: &Params) -> Result<Vec<[f64; 2]>> {
    let pts: Vec<[f64; 2]> = match p.get("points") {
        Value::Points(v) => {
            check_count("water", "points", v.len(), MAX_RING_POINTS)?;
            v.iter().map(|q| [q[0], q[1]]).collect()
        }
        Value::Array(a) => {
            check_count("water", "points", a.data.len() / 2, MAX_RING_POINTS)?;
            a.data.chunks_exact(2).map(|q| [q[0] as f64, q[1] as f64]).collect()
        }
        _ => Vec::new(),
    };
    Ok(pts)
}

/// The water surface for these parameters; ring centers in pixels on the target grid.
fn water_spec(p: &Params, points: Vec<[f32; 2]>, frame: Frame) -> Result<WaterSpec> {
    let mm = px_per_mm(p);
    Ok(WaterSpec {
        scale: len_px_or(p, "scale", 60.0 * mm).max(1.0) as f32,
        waves: p.f("waves") as f32,
        angle: ang(p, "angle"),
        points,
        ripple: len_px_or(p, "ripple", 6.0 * mm).max(1.0) as f32,
        ripple_height: p.f("ripple_height") as f32,
        t: p.f_or("t", 0.0) as f32,
        seed: p.seed("seed"),
        origin: [frame.ox as f32, frame.oy as f32],
    })
}

fn water(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let fr = frame(ctx);
    let op = ctx.op;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let pts_doc = ring_points(p)?;
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let d = layer.density;
    let ext = layer.extent();
    let pts: Vec<[f32; 2]> =
        pts_doc.iter().map(|q| [((q[0] - ext.x) * d) as f32, ((q[1] - ext.y) * d) as f32]).collect();
    let spec = water_spec(p, pts, fr)?;
    // Every ring may cover the whole layer once it has spread far enough.
    let ring_px = {
        let front = spec.ripple as f64 * (5.0 + 1.6 * (spec.t.max(0.0) as f64));
        let area = (std::f64::consts::PI * front * front).min((w * h) as f64);
        area * spec.points.len() as f64
    };
    doodla_core::op::check_count_f64("water", "ring work", ring_px, MAX_RING_WORK)?;
    let has_tight_rings = !spec.points.is_empty() && spec.ripple < 10.0;
    let mut hpx = water_height(&spec, w, h);
    if has_tight_rings {
        soften(&mut hpx, w, h, 0.5);
    }
    let depth = len_px_or(p, "depth", 140.0 * px_per_mm(p));
    let tint = lin(p.color("tint"));
    let o = Optics {
        thickness: depth as f32,
        ior: p.f("ior") as f32,
        dispersion: 0.25 * p.f("dispersion") as f32,
        tint,
        reflection: p.f("reflection") as f32,
        env: env(p),
        light_angle: ang(p, "light_angle"),
        light_elevation: p.angle("light_elevation") as f32,
        frame: fr,
        linear: p.b("linear"),
        op,
        roughness: 0.12,
        edges: 0.0,
        caustics: p.f("caustics") as f32,
        caustic_distance: depth as f32,
        glints: p.f("glints") as f32,
        glint_power: 3200.0,
        haze: p.f("murk") as f32,
        haze_color: tint.map(|c| c * 0.35),
        env_light_gain: 1.8,
        key_spec: 0.0,
        ..Default::default()
    };
    let pane = Pane { height: &hpx, ..Default::default() };
    render(layer, &pane, &o)?;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// heat_haze

/// Shimmering hot air.
pub const HEAT_HAZE: OpSpec = OpSpec {
    name: "heat_haze",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Makes the layer shimmer as if seen through rising hot air (over a road, a fire, an engine): wavering distortion that is strongest near the heat and climbs with t. Example: `layer.heat_haze(strength=\"3mm\", t=frame / 30)`.",
    params: &[
        ParamSpec::length("strength", 0.0).optional().range(0.0, 1.0e5).doc("How far the view wavers; default 2 mm."),
        ParamSpec::length("scale", 0.0).optional().range(0.0, 1.0e6).doc("Size of the eddies; default 10 mm."),
        ParamSpec::angle("rise", -PI / 2.0)
            .sweep(-PI, PI)
            .doc("Direction the hot air rises: '-90deg' (default) up the canvas, the heat at the bottom."),
        ParamSpec::float("falloff", 0.6)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much the shimmer fades away from the heat, 0 even everywhere."),
        ParamSpec::float("dispersion", 0.0).range(0.0, 2.0).sweep(0.0, 1.0).doc("Color fringes."),
        ParamSpec::float("blur", 0.0).range(0.0, 1.0).sweep(0.0, 1.0).doc("Softening from the turbulent air, 0..1."),
        P_LINEAR,
        P_T,
        P_SEED,
    ],
    run: heat_haze,
};

fn heat_haze(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let fr = frame(ctx);
    let op = ctx.op;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let d = layer.density;
    let strength = (len_or(p, "strength", 2.0 * mm) * d) as f32;
    let (cw, ch) = fr.size(w, h);
    let spec = HazeSpec {
        scale: (len_or(p, "scale", 10.0 * mm) * d).max(1.0) as f32,
        rise: ang(p, "rise"),
        falloff: p.f("falloff") as f32,
        t: p.f_or("t", 0.0) as f32,
        seed: p.seed("seed"),
        origin: [fr.ox as f32, fr.oy as f32],
        canvas: [cw as f32, ch as f32],
    };
    let hpx = haze_height(&spec, w, h);
    let o = Optics {
        thickness: strength * 3.0,
        ior: 1.5,
        dispersion: 0.25 * p.f("dispersion") as f32,
        reflection: 0.0,
        edges: 0.0,
        // Air has no surface to reflect from or lose light at.
        fresnel: false,
        key_spec: 0.0,
        frost: strength * 0.6 * p.f("blur") as f32,
        frame: fr,
        linear: p.b("linear"),
        op,
        ..Default::default()
    };
    render(layer, &Pane { height: &hpx, ..Default::default() }, &o)?;
    Ok(Value::None)
}
