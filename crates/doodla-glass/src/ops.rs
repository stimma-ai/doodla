//! Op specs and their functions: read parameters, build heights, run the optics.

use crate::drops::{WetSpec, wet_window};
use crate::optics::{Optics, Pane, render, smoothstep};
use crate::surfaces::{Kind, SurfaceSpec, surface_height};
use crate::waves::{HazeSpec, WaterSpec, haze_height, water_height};
use doodla_core::blur::{self, Edge};
use doodla_core::color::srgb_to_linear;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Registry, Scalar, Value};
use doodla_core::{Color, Error, Field, Layer, Result, color, par};
use doodla_relief::surface::Environment;
use doodla_relief::{HeightSpec, Profile, height_from_coverage, height_from_distance, signed_distance};
use std::f64::consts::PI;
use std::sync::Arc;

pub(crate) fn register(reg: &mut Registry) {
    reg.add(GLASS);
    reg.add(GLASS_SURFACE);
    reg.add(GLASS_PANEL);
    reg.add(GLASS_SHAPE);
    reg.add(MAGNIFIER);
    reg.add(WET_GLASS);
    reg.add(WATER);
    reg.add(HEAT_HAZE);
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
    ParamSpec::length("frost", 0.0).varying().optional().range(0.0, 1.0e5).doc(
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
const P_T: ParamSpec =
    ParamSpec::float("t", 0.0).range(-1.0e6, 1.0e6).sweep(0.0, 2.0).doc("Time in seconds: moves the animated parts.");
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

/// A length in document units, or `default` when the optional parameter is unset.
fn len_or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

fn env(p: &Params) -> Environment {
    Environment::named(p.s("environment")).unwrap_or(doodla_relief::surface::WINDOW)
}

/// The optics parameters every op shares; `thickness_px` is already resolved.
fn optics(p: &Params, thickness_px: f64) -> Optics {
    Optics {
        thickness: thickness_px as f32,
        ior: p.f("ior") as f32,
        dispersion: 0.25 * p.f("dispersion") as f32,
        tint: lin(p.color("tint")),
        reflection: p.f("reflection") as f32,
        env: env(p),
        edges: p.f("edges") as f32,
        light_angle: p.angle("light_angle") as f32,
        light_elevation: p.angle("light_elevation") as f32,
        caustic_distance: thickness_px as f32,
        ..Default::default()
    }
}

/// Frost from the `frost` parameter (pixels): the largest blur and the per-pixel
/// share of it, or the default when unset.
fn frost(p: &Params, layer: &Layer, default_px: f64) -> (f32, Option<Vec<f32>>) {
    if !p.is_set("frost") {
        return (default_px as f32, None);
    }
    match p.len_scalar("frost") {
        Scalar::Const(v) => (v as f32, None),
        s => {
            let g = s.on_grid_of(layer);
            let hi = g.iter().fold(0.0f32, |a, &b| a.max(b));
            if hi <= 0.0 {
                return (0.0, None);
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
    }
}

/// Softens a pixel height field just enough that steep steps antialias.
fn soften(height: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma <= 0.75 {
        crate::optics::soften3(height, w, h);
    } else {
        blur::gaussian_planes::<1>(height, w, h, sigma, sigma, Edge::Extend);
    }
}

/// The scene's mean color (linear), for scattered light that should match it.
fn mean_linear(layer: &Layer) -> [f32; 3] {
    let n = (layer.width * layer.height).max(1);
    let step = (n / 4096).max(1);
    let mut acc = [0.0f64; 3];
    let mut cnt = 0.0;
    for i in (0..n).step_by(step) {
        let px = &layer.data[i * 4..i * 4 + 4];
        let a = px[3].max(1e-4);
        for k in 0..3 {
            acc[k] += srgb_to_linear((px[k] / a).clamp(0.0, 1.0)) as f64;
        }
        cnt += 1.0;
    }
    acc.map(|v| (v / cnt) as f32)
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
    let a = p.angle("light_angle") as f32;
    let e = (p.angle("light_elevation") as f32).max(0.1);
    let d = lift / e.tan();
    (-a.cos() * d, -a.sin() * d)
}

/// A shape argument as coverage 0..1 on the layer's grid. Fields may hold coverage
/// or a signed distance in document units (negative inside).
fn coverage_on(v: &Value, layer: &Layer) -> Result<Field> {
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
    doc: "Shows the layer as seen through a sheet of glass: frosted, reeded, dimpled, hammered, pebbled, seeded (bubbles), glass blocks or prisms, or any height Field. The glass bends the view by its slopes, splits color at steep places, frosts, tints, and reflects highlights.",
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
        P_THICKNESS,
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
        ParamSpec::color("grout", "#cfcac0").doc("Color of the mortar between glass blocks."),
        P_SEED,
    ],
    run: glass,
};

fn glass(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let density = layer.density;
    let kind = Kind::from_name(p.s("surface")).unwrap_or(Kind::Reeded);
    let custom = p.field("height").cloned();
    let scale = len_or(p, "scale", kind.default_scale_mm() * mm).max(1e-6);
    let depth = if p.is_set("depth") {
        p.f("depth")
    } else if custom.is_some() {
        1.0
    } else {
        kind.default_depth()
    };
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
    let thick_factor = match kind {
        _ if custom.is_some() => 0.0,
        Kind::Reeded => 1.6,
        Kind::Dimpled => 1.5,
        Kind::Hammered => 1.3,
        Kind::Pebbled => 1.1,
        Kind::Seeded => 1.4,
        Kind::Blocks => 0.7,
        Kind::Prism => 2.0,
        Kind::Frosted => 4.0,
        Kind::Clear => 0.0,
    };
    let default_thick = if custom.is_some() { 6.0 * mm } else { thick_factor * scale };
    let thick = len_or(p, "thickness", default_thick) * density;
    let mut o = optics(p, thick);
    let (fr, fmap) = frost(p, layer, kind.default_frost_mm() * mm * density);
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
    let fr_mm = fr / (mm * density).max(1e-6) as f32;
    if fr > 0.3 {
        // Only genuinely frosted glass (above ~0.45 mm) scatters a milky veil and
        // turns reflections matte; lightly pebbled or glass-block surfaces stay clear and glossy.
        let frost_veil = smoothstep(0.42, 0.9, fr_mm);
        if frost_veil > 0.0 {
            o.haze = frost_veil * (0.1 * fr_mm.sqrt()).min(0.3);
            let m = mean_linear(layer);
            o.haze_color = m.map(|c| 0.5 * c + 0.4);
            o.roughness = 0.05 + 0.30 * frost_veil;
        }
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
    render(layer, &pane, &o);
    if let Some(m) = mortar {
        lay_mortar(layer, &m, p.color("grout"), seed);
    }
    Ok(Value::None)
}

/// Paints mortar between glass blocks: the grout color with a little sandy texture.
fn lay_mortar(layer: &mut Layer, mortar: &[f32], grout: Color, seed: u64) {
    let w = layer.width;
    let g = grout.premultiplied();
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let m = mortar[y * w + x];
            if m <= 0.0 {
                continue;
            }
            let n = doodla_core::rng::unit_f32(doodla_core::rng::hash2(seed ^ 0x6a0, x as i64, y as i64));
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
    mut hpx: Vec<f32>,
    cover: &[f32],
    thick: f64,
    lift: f32,
    frost_default: f64,
    rim_glow: f32,
) {
    let (w, h) = (layer.width, layer.height);
    soften(&mut hpx, w, h, 0.6);
    let sh = shadow_map(cover, w, h, p.f("shadow") as f32, shadow_offset(p, lift), lift.max(2.0) * 0.6 + 1.0);
    let mut o = optics(p, thick);
    let (fr, fmap) = frost(p, layer, frost_default);
    o.frost = fr;
    o.caustics = p.f("caustics") as f32;
    o.caustic_distance = lift.max(1.0) + thick as f32 * 0.5;
    o.roughness = 0.07;
    o.edge_max = 0.36;
    o.env_light_gain = 1.9;
    let refl = p.f("reflection") as f32;
    // A crisp sheen where the rounded glass faces the light, plus a grazing Fresnel rim
    // highlight so thick clear glass always reads cleanly even over dark pictures.
    o.key_spec = 0.75;
    o.key_power = 200.0;
    o.glints = 0.35 * refl;
    o.glint_power = 160.0;
    o.rim_glow = rim_glow * refl;
    if fr > 0.3 {
        o.haze = 0.08;
        let m = mean_linear(layer);
        o.haze_color = m.map(|c| 0.45 * c + 0.5);
    }
    let pane =
        Pane { height: &hpx, cover: Some(cover), frost: fmap.as_deref(), haze: fmap.as_deref(), shadow: sh.as_deref() };
    render(layer, &pane, &o);
}

/// A rounded rectangle of thick glass.
pub const GLASS_PANEL: OpSpec = OpSpec {
    name: "glass_panel",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Lays a rounded rectangle of thick clear glass over the layer, the interface-style glass panel: the rounded rim bends and magnifies what is beneath, the face can be frosted and tinted, the rim catches soft highlights, and the panel casts a faint shadow.",
    params: &[
        ParamSpec::length("x", 0.0).doc("Left edge."),
        ParamSpec::length("y", 0.0).doc("Top edge."),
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
        P_SHADOW,
        P_LANGLE,
        P_LELEV,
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
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let d = layer.density;
    let ext = layer.extent();
    let x0 = (p.f("x") - ext.x) * d;
    let y0 = (p.f("y") - ext.y) * d;
    let pw = len_or(p, "w", ext.w - 2.0 * (p.f("x") - ext.x)) * d;
    let ph = len_or(p, "h", ext.h - 2.0 * (p.f("y") - ext.y)) * d;
    if pw <= 0.0 || ph <= 0.0 {
        return Err(Error::value("glass_panel: w and h must be positive"));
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
    let thick = len_or(p, "thickness", bezel as f64 / d * 1.2) * d;
    slab(layer, p, hpx, &cover, thick, bezel * 0.6, 0.0 * mm, 0.42);
    Ok(Value::None)
}

/// Any shape as thick glass.
pub const GLASS_SHAPE: OpSpec = OpSpec {
    name: "glass_shape",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Turns a shape into a piece of thick glass lying on the layer: glass letters, a glass badge. The rounded edges bend and split what is beneath, catch bright rim highlights and focus light beside the shape.",
    params: &[
        ParamSpec::new("shape", ParamKind::Any, DefaultValue::Required)
            .doc("The shape: a Layer (its alpha) or a Field of coverage 0..1 or signed distance (text_field gives either)."),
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
    ],
    run: glass_shape,
};

fn glass_shape(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let layer = ctx.layer()?;
    let d = layer.density;
    let cov = coverage_on(p.get("shape"), layer)?;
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
    slab(layer, p, hpx, &cov.data, thick, lift, 0.0, 0.68);
    Ok(Value::None)
}

/// A round magnifying lens.
pub const MAGNIFIER: OpSpec = OpSpec {
    name: "magnifier",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Holds a round lens over the layer: what is beneath is magnified in the middle and bends away toward the rim, with color fringes and highlights. power below 1 makes a reducing lens.",
    params: &[
        ParamSpec::length("x", 0.0).optional().doc("Center; default the middle of the canvas."),
        ParamSpec::length("y", 0.0).optional().doc("Center; default the middle of the canvas."),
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
    ],
    run: magnifier,
};

fn magnifier(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let d = layer.density;
    let ext = layer.extent();
    let cx = ((len_or(p, "x", ext.x + ext.w * 0.5) - ext.x) * d) as f32;
    let cy = ((len_or(p, "y", ext.y + ext.h * 0.5) - ext.y) * d) as f32;
    let a = (len_or(p, "radius", ext.w.min(ext.h) * 0.25) * d).max(2.0) as f32;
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
    slab(layer, p, hpx, &cover, thick as f64, a * 0.25, 0.0, 0.28);
    let rim = len_or(p, "rim", 0.0) * d;
    if rim > 0.0 {
        let rim = rim as f32;
        let col = p.color("rim_color");
        let base = lin(col);
        let wpx = layer.width;
        color::to_linear_premul(&mut layer.data);
        par::rows_mut(&mut layer.data, wpx * 4, |y, row| {
            let dy = y as f32 + 0.5 - cy;
            let dy2 = dy * dy;
            for x in 0..wpx {
                let dx = x as f32 + 0.5 - cx;
                let r = (dx * dx + dy2).sqrt();
                let cov = ((r - a + 0.5).clamp(0.0, 1.0)) * ((a + rim - r + 0.5).clamp(0.0, 1.0));
                if cov <= 0.0 {
                    continue;
                }
                let u = ((r - a) / rim).clamp(0.0, 1.0) * 2.0 - 1.0;
                let face = -(dx + dy) * std::f32::consts::FRAC_1_SQRT_2 / r.max(1.0);
                let crest = (1.0 - u * u).max(0.0);
                let lit = 0.55 + 0.45 * face * u.signum() * (1.0 - crest) + 0.6 * crest.powi(6);
                let px = &mut row[x * 4..x * 4 + 4];
                for k in 0..3 {
                    let c = base[k] * lit + 0.08 * crest.powi(12);
                    px[k] += (c - px[k]) * cov;
                }
                px[3] += (1.0 - px[3]) * cov;
            }
        });
        color::to_srgb_premul(&mut layer.data);
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// wet_glass

/// Rain and condensation on a window.
pub const WET_GLASS: OpSpec = OpSpec {
    name: "wet_glass",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Shows the layer through a wet window: drops of many sizes, each a tiny upside-down view of the scene, misted condensation between them, and drops that have run down leaving clear trails. The scene beyond is softly out of focus. t makes the running drops move.",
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
        P_T,
        P_SEED,
    ],
    run: wet_glass,
};

fn wet_glass(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let d = layer.density;
    let size = (len_or(p, "size", 4.0 * mm) * d).max(0.5) as f32;
    let spec = WetSpec {
        size,
        drops: p.f("drops") as f32,
        fog: p.f("fog") as f32,
        trails: p.f("trails") as f32,
        seed: p.seed("seed"),
        t: p.f("t") as f32,
    };
    let wet = wet_window(&spec, w, h);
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
    let mut o = optics(p, thick);
    o.frost = sigma;
    o.haze = if spec.fog > 0.0 { 0.11 } else { 0.0 };
    if o.haze > 0.0 {
        let m = mean_linear(layer);
        o.haze_color = m.map(|c| 0.72 * c + 0.04);
    }
    o.roughness = 0.04;
    o.edge_max = 0.22;
    o.env_light_gain = 1.6;
    o.key_spec = 0.55;
    o.key_power = 520.0;
    o.drop_caustic = 0.34 * (p.f("reflection") as f32).min(2.0);
    let pane = Pane { height: &hpx, cover: None, frost: frost_map.as_deref(), haze: haze_map.as_deref(), shadow: None };
    render(layer, &pane, &o);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// water

/// Looking down into water.
pub const WATER: OpSpec = OpSpec {
    name: "water",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Puts the layer under a sheet of moving water seen from above: wind waves and rings spreading from points bend the view, focus sunlight into bright caustic networks on the bottom, tint it with depth, and glint. t moves the water.",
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
        P_T,
        P_SEED,
    ],
    run: water,
};

fn points(p: &Params, name: &str, layer: &Layer) -> Vec<[f32; 2]> {
    let ext = layer.extent();
    let d = layer.density;
    let conv = |x: f64, y: f64| [((x - ext.x) * d) as f32, ((y - ext.y) * d) as f32];
    match p.get(name) {
        Value::Points(v) => v.iter().map(|q| conv(q[0], q[1])).collect(),
        Value::Array(a) => a.data.chunks_exact(2).map(|q| conv(q[0] as f64, q[1] as f64)).collect(),
        _ => Vec::new(),
    }
}

fn water(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let d = layer.density;
    let pts = points(p, "points", layer);
    let ripple_px = (len_or(p, "ripple", 6.0 * mm) * d).max(1.0) as f32;
    let has_tight_rings = !pts.is_empty() && ripple_px < 10.0;
    let spec = WaterSpec {
        scale: (len_or(p, "scale", 60.0 * mm) * d).max(1.0) as f32,
        waves: p.f("waves") as f32,
        angle: p.angle("angle") as f32,
        points: pts,
        ripple: ripple_px,
        ripple_height: p.f("ripple_height") as f32,
        t: p.f("t") as f32,
        seed: p.seed("seed"),
    };
    let mut hpx = water_height(&spec, w, h);
    if has_tight_rings {
        soften(&mut hpx, w, h, 0.5);
    }
    let depth = len_or(p, "depth", 140.0 * mm) * d;
    let tint = lin(p.color("tint"));
    let o = Optics {
        thickness: depth as f32,
        ior: p.f("ior") as f32,
        dispersion: 0.25 * p.f("dispersion") as f32,
        tint,
        reflection: p.f("reflection") as f32,
        env: env(p),
        roughness: 0.12,
        edges: 0.0,
        caustics: p.f("caustics") as f32,
        caustic_distance: depth as f32,
        light_angle: p.angle("light_angle") as f32,
        light_elevation: p.angle("light_elevation") as f32,
        glints: p.f("glints") as f32,
        glint_power: 3200.0,
        haze: p.f("murk") as f32,
        haze_color: tint.map(|c| c * 0.35),
        env_light_gain: 1.8,
        key_spec: 0.0,
        smear: false,
        ..Default::default()
    };
    let pane = Pane { height: &hpx, ..Default::default() };
    render(layer, &pane, &o);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// heat_haze

/// Shimmering hot air.
pub const HEAT_HAZE: OpSpec = OpSpec {
    name: "heat_haze",
    family: "glass",
    kind: OpKind::Filter,
    doc: "Makes the layer shimmer as if seen through rising hot air (over a road, a fire, an engine): wavering distortion that is strongest near the heat and climbs with t.",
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
        P_T,
        P_SEED,
    ],
    run: heat_haze,
};

fn heat_haze(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mm = mm(ctx);
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let d = layer.density;
    let strength = (len_or(p, "strength", 2.0 * mm) * d) as f32;
    let spec = HazeSpec {
        scale: (len_or(p, "scale", 10.0 * mm) * d).max(1.0) as f32,
        rise: p.angle("rise") as f32,
        falloff: p.f("falloff") as f32,
        t: p.f("t") as f32,
        seed: p.seed("seed"),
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
        ..Default::default()
    };
    render(layer, &Pane { height: &hpx, ..Default::default() }, &o);
    Ok(Value::None)
}
