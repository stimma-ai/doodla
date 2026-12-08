//! The `smoke` family: smoke, steam, fog, mist, clouds and dust in light, as soft
//! transparent layers.
//!
//! - [`SMOKE`] traces air backward through time-varying curl-noise wind to find the
//!   smoke at any time `t` directly (see [`plume`]), then lights it ([`shade`]).
//! - Sources are made with [`SMOKE_POINT`], [`SMOKE_LINE`], [`SMOKE_RING`],
//!   [`SMOKE_PATH`] and [`SMOKE_AREA`], or given as `(x, y)` pairs and Fields.
//! - [`FOG`] lays ground fog, mist or haze with light shafts and dust motes;
//!   [`CLOUDS`] paints a sky of clouds.

pub mod atmosphere;
pub(crate) mod fast_noise;
pub mod flow;
pub mod plume;
pub mod ring;
pub mod shade;
pub mod source;

use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value};
use doodla_core::{Color, Error, Field, Result};
use std::sync::Arc;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    reg.add(SMOKE);
    reg.add(SMOKE_POINT);
    reg.add(SMOKE_LINE);
    reg.add(SMOKE_RING);
    reg.add(SMOKE_PATH);
    reg.add(SMOKE_AREA);
    reg.add(atmosphere::FOG);
    reg.add(atmosphere::CLOUDS);
    // Smoke at a pixel depends on sources and wind anywhere upstream, and its
    // self-shadowing and lighting grid read the density far around it: global, so a
    // region render draws the whole document and crops it.
    reg.set_reach("smoke", Reach::Fn(global));
    // Clouds light themselves with long shadow rays: global for the same reason.
    reg.set_reach("clouds", Reach::Fn(global));
    // Fog alone is computed from document coordinates on a document-anchored grid;
    // with a light, its shafts look along rays across the whole layer.
    reg.set_reach("fog", Reach::Fn(fog_reach));
    for name in ["smoke_point", "smoke_line", "smoke_ring", "smoke_path", "smoke_area"] {
        reg.set_reach(name, Reach::Local);
    }
}

fn global(_: &Params) -> f64 {
    f64::INFINITY
}

fn fog_reach(p: &Params) -> f64 {
    if p.is_set("light_x") || p.is_set("light_y") { f64::INFINITY } else { 0.0 }
}

const fn opt_float(name: &'static str) -> ParamSpec {
    ParamSpec::new(name, ParamKind::Float, DefaultValue::None)
}

const fn opt_len(name: &'static str) -> ParamSpec {
    ParamSpec::new(name, ParamKind::Length, DefaultValue::None)
}

const fn opt_color(name: &'static str) -> ParamSpec {
    ParamSpec::new(name, ParamKind::Color, DefaultValue::None)
}

/// The characters smoke can have.
pub const KINDS: [&str; 3] = ["wisps", "billows", "steam"];

/// Defaults for one kind, relative to the canvas: speeds in canvas heights per
/// second, lengths in canvas long edges.
struct Preset {
    rise: f64,
    turbulence: f64,
    scale: f64,
    detail: f64,
    laminar: f64,
    spread: f64,
    life: f64,
    size: f64,
    puff: f64,
    texture: f64,
    color: &'static str,
    opacity: f64,
    shadow: f64,
    filament: f64,
}

fn preset(kind: &str) -> Preset {
    match kind {
        "billows" => Preset {
            rise: 0.15,
            turbulence: 0.34,
            scale: 0.30,
            detail: 0.32,
            laminar: 0.0,
            spread: 0.18,
            life: 7.0,
            size: 0.060,
            puff: 0.68,
            texture: 0.62,
            color: "#dcd8d2",
            opacity: 2.75,
            shadow: 1.25,
            filament: 0.0,
        },
        "steam" => Preset {
            rise: 0.28,
            turbulence: 0.44,
            scale: 0.34,
            detail: 0.24,
            laminar: 0.10,
            spread: 0.28,
            life: 0.85,
            size: 0.040,
            puff: 0.20,
            texture: 0.18,
            color: "#ffffff",
            opacity: 1.0,
            shadow: 0.18,
            filament: 0.2,
        },
        _ => Preset {
            rise: 0.20,
            turbulence: 0.46,
            scale: 0.26,
            detail: 0.42,
            laminar: 0.21,
            spread: 0.036,
            life: 6.0,
            size: 0.0068,
            puff: 0.0,
            texture: 0.0,
            color: "#eef2f7",
            opacity: 2.08,
            shadow: 0.16,
            filament: 1.0,
        },
    }
}

fn or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

fn color_or(p: &Params, name: &str, default: &str) -> Color {
    if p.is_set(name) { p.color(name) } else { Color::parse(default).unwrap_or(Color::WHITE) }
}

/// The whole document in document units: relative defaults and the wind grid come
/// from it, so a region render matches the same part of a full render.
pub(crate) fn canvas_of(ctx: &mut OpCtx) -> Result<doodla_core::Rect> {
    for r in [ctx.canvas, ctx.extent] {
        if r.w > 0.0 && r.h > 0.0 {
            return Ok(r);
        }
    }
    Ok(ctx.layer()?.extent())
}

/// A field from a Field or a Layer's alpha.
pub(crate) fn field_arg(p: &Params, name: &str) -> Result<Option<Arc<Field>>> {
    Ok(match p.get(name) {
        Value::None => None,
        Value::Field(f) => Some(source::checked_field(f, name)?),
        Value::Layer(l) => Some(source::alpha_field(l, name)?),
        v => return Err(Error::type_(format!("{name}= takes a Field or a Layer, not a {}", v.type_name()))),
    })
}

// ---------------------------------------------------------------------------
// smoke

/// Smoke from sources at time `t`.
pub const SMOKE: OpSpec = OpSpec {
    name: "smoke",
    family: "smoke",
    kind: OpKind::Material,
    doc: "Draws smoke or steam rising from sources at time t: thin curling wisps, soft rolling billows, or \
          quick-fading steam, lit with self-shadowing and optional backlight. Any t can be rendered directly, so \
          frames for motion are independent. Draw it on its own layer to put it over or behind anything. \
          A source with roll= (a smoke ring or rolling puff) gets calm air and a thick rim unless told \
          otherwise; letter outlines from text_paths() get a light amount and a soft spread.\n\n\
          Examples:\n\
          p.smoke(sources=(500, 900), t=t)  # an incense wisp rising from a point\n\
          p.smoke(sources=dd.smoke_ring(500, 640, 120, radius_y=20), kind=\"steam\", t=t)  # steam off a cup rim\n\
          p.smoke(sources=p.text_paths(\"FIRE\", 500, 700), t=t)  # smoke rising off letters\n\
          p.smoke(sources=dd.smoke_ring(500, 800, 60, radius_y=18, roll=1, start=0), t=t)  # a smoke ring\n\
          p.smoke(sources=[(430, 760)], kind=\"billows\", t=t, backlight=2)  # chimney smoke, lit from behind\n\
          To animate a sequence, render the program in a loop with advancing t= (e.g. t=i / 24 for 24 fps).",
    params: &[
        ParamSpec::new("sources", ParamKind::Any, DefaultValue::Required).doc(
            "Where smoke comes from: an (x, y) point, a Field or Layer (emits where it is filled), a source made \
             with smoke_point, smoke_line, smoke_ring, smoke_path or smoke_area, or a list of these.",
        ),
        ParamSpec::choice("kind", &KINDS, "wisps").doc(
            "Character: wisps (thin laminar threads that break into curls, like incense), billows (thick rolling \
             smoke with body and shadow), or steam (white, fast rising, gone quickly). Sets every default below.",
        ),
        ParamSpec::float("t", 0.0).optional().range(-1e6, 1e6).sweep(0.0, 8.0).doc(
            "Time in seconds. Sources without a start have always been on, so any t shows a developed plume; \
             changing t moves the smoke smoothly.",
        ),
        opt_len("rise").range(-1e6, 1e6).doc(
            "Buoyant rise speed in document units per second (negative sinks). Default: a fifth of the canvas \
             height per second, faster for steam.",
        ),
        ParamSpec::length("wind", 0.0)
            .range(-1e6, 1e6)
            .doc("Sideways wind in document units per second; positive blows to the right."),
        opt_float("turbulence")
            .range(0.0, 4.0)
            .sweep(0.0, 1.6)
            .doc("Strength of the eddies relative to the rise speed: 0 a straight laminar column, 1 vigorous curls."),
        opt_len("scale").range(1e-3, 1e7).doc("Size of the largest eddies in document units."),
        opt_float("detail")
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much small eddies add to the large ones: 0 smooth sweeping curves, 1 broken-up turbulence."),
        opt_len("laminar")
            .range(0.0, 1e7)
            .doc("Distance from a source over which the flow stays smooth before breaking into curls."),
        opt_float("spread")
            .range(0.0, 3.0)
            .sweep(0.0, 0.5)
            .doc("How fast the plume widens and thins as it travels: 0 stays a thread, 0.3 opens into a broad cloud."),
        opt_float("life").range(0.01, 1e6).doc("Seconds for the smoke to fade to about a third as it dissipates."),
        opt_len("size").range(0.0, 1e7).doc("Width of each source, document units (sources may set their own)."),
        opt_float("puff")
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much the sources pulse, making separate puffs and billows: 0 steady."),
        opt_float("texture")
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Lumpy cauliflower texture carried along with the smoke: 0 smooth."),
        opt_color("color")
            .doc("Color of the smoke itself (its albedo): pale gray for smoke, white for steam, dark for soot."),
        opt_float("opacity")
            .range(0.0, 50.0)
            .sweep(0.2, 4.0)
            .doc("How opaque a full plume is; thin regions stay soft."),
        ParamSpec::angle("light", -2.3).doc(
            "Direction the key light comes from, radians clockwise from the x axis (y down): -2.3 is the upper left.",
        ),
        ParamSpec::color("light_color", "#fff4e4").doc("Key light color."),
        ParamSpec::color("ambient", "#7a828f").doc("Ambient light from the surroundings (fills the shadows)."),
        opt_float("shadow")
            .range(0.0, 8.0)
            .sweep(0.0, 2.0)
            .doc("Self-shadowing: how much thick smoke shades itself away from the light."),
        ParamSpec::float("backlight", 0.0)
            .range(0.0, 50.0)
            .sweep(0.0, 4.0)
            .doc("Strength of a light behind the smoke: thin edges glow, thick cores stay dark."),
        opt_len("backlight_x")
            .range(-1e9, 1e9)
            .doc("Backlight position x in document units; default the canvas center."),
        opt_len("backlight_y")
            .range(-1e9, 1e9)
            .doc("Backlight position y in document units; default a third of the way down."),
        ParamSpec::color("backlight_color", "#ffd59a").doc("Backlight color."),
        ParamSpec::new("obstacle", ParamKind::Any, DefaultValue::None)
            .doc("A Field (or a Layer's alpha) the smoke flows around instead of through; 1 is solid."),
        ParamSpec::seed("seed").doc("Random seed for the turbulence; defaults to the program seed."),
        LINEAR,
    ],
    run: smoke_op,
};

/// The light-math switch shared by the smoke, fog and clouds ops.
pub(crate) const LINEAR: ParamSpec = ParamSpec::bool("linear", true)
    .doc("Light the vapor in linear light (true, physical) or directly on sRGB-encoded colors (false).");

fn smoke_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut sources = source::parse(p.get("sources"))?;
    let canvas = canvas_of(ctx)?;
    let pre = preset(p.s("kind"));
    let (ch, long) = (canvas.h, canvas.w.max(canvas.h));
    // A rolling puff or smoke ring holds together in calm air and has a thick rim:
    // unless told otherwise, quiet the eddies and size the rim from the ring.
    let rolling = sources.iter().any(|s| s.roll > 0.0);
    let has_toroidal = sources.iter().any(ring::is_toroidal_ring);
    for s in sources.iter_mut().filter(|s| s.roll > 0.0 && s.size.is_none() && !p.is_set("size")) {
        s.size = Some(match s.ring_radii {
            Some([rx, ry]) => 0.3 * rx.max(ry),
            None => (pre.size * long * 4.0).max(0.02 * long),
        });
    }
    let calm = if rolling { 0.2 } else { 1.0 };
    let detail = or(p, "detail", pre.detail);
    let scale = or(p, "scale", pre.scale * long).max(1e-6);
    let motion = plume::Motion {
        air: flow::Air {
            wind: p.f("wind"),
            rise: or(p, "rise", pre.rise * ch),
            turbulence: or(p, "turbulence", pre.turbulence * calm),
            scale,
            detail: 0.22 + 0.32 * detail,
            octaves: 2.0 + 3.0 * detail,
            laminar: or(p, "laminar", pre.laminar * ch),
            seed: p.seed("seed"),
        },
        spread: or(p, "spread", pre.spread),
        life: or(p, "life", pre.life),
        size: or(p, "size", pre.size * long),
        puff: or(p, "puff", pre.puff),
        texture: or(p, "texture", pre.texture),
        texture_scale: scale * 0.5,
        edge: 0.35 / or(p, "opacity", pre.opacity).max(1e-6),
        filament: if rolling { 0.0 } else { pre.filament },
    };
    let obstacle = field_arg(p, "obstacle")?;
    let lin = p.b("linear");
    let albedo = shade::working(color_or(p, "color", pre.color), lin);
    let opacity = or(p, "opacity", pre.opacity) as f32;
    let ang = p.angle("light").rem_euclid(std::f64::consts::TAU);
    let key = shade::working(p.color("light_color"), lin);
    let back = p.f("backlight") as f32;
    let default_shadow = if has_toroidal { pre.shadow.max(0.65) } else { pre.shadow };
    let lit = shade::Lighting {
        albedo,
        opacity,
        light_dir: [ang.cos() as f32, ang.sin() as f32],
        light_front: 0.45,
        key,
        ambient: shade::working(p.color("ambient"), lin),
        shadow: or(p, "shadow", default_shadow) as f32,
        depth: (motion.size.max(scale * 0.25)) as f32,
        shadow_len: (scale * 0.8) as f32,
        back: (back > 0.0).then(|| {
            let c = shade::working(p.color("backlight_color"), lin);
            shade::BackLight {
                x: if p.is_set("backlight_x") { p.f("backlight_x") } else { canvas.x + canvas.w * 0.5 } as f32,
                y: if p.is_set("backlight_y") { p.f("backlight_y") } else { canvas.y + canvas.h / 3.0 } as f32,
                color: [c[0] * back, c[1] * back, c[2] * back],
                distance: (long * 0.35) as f32,
            }
        }),
        linear: lin,
    };
    let t = p.f_or("t", 0.0);
    let layer = ctx.layer()?;
    let scene = plume::Scene { sources: &sources, motion: &motion, obstacle, t, canvas };
    let dens = plume::density(&scene, layer.width, layer.height, layer.origin, layer.density)?;
    shade::shade_over(layer, &dens, &lit);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// sources

const AMOUNT: ParamSpec = ParamSpec::float("amount", 1.0)
    .range(0.0, 1e6)
    .doc("How much smoke per second, as the density right at the source (1 is the kind's normal plume).");
const TEMPERATURE: ParamSpec = ParamSpec::float("temperature", 1.0)
    .range(-10.0, 10.0)
    .doc("Heat: hot smoke (>1) rises fast and stays tight; cool smoke (<=0) spreads and sinks.");
const SIZE: ParamSpec = opt_len("size").range(0.0, 1e7).doc("Width of the source; default the smoke op's size.");
const START: ParamSpec = opt_float("start").range(-1e7, 1e7).doc("Time emission starts, seconds; default always on.");
const STOP: ParamSpec =
    opt_float("stop").range(-1e7, 1e7).doc("Time emission stops, seconds (a short window makes one puff).");
const ROLL: ParamSpec = ParamSpec::float("roll", 0.0)
    .range(0.0, 4.0)
    .doc("Vortex-ring rolling and radial widening (0 steady emitter, 1 rolling puff or traveling smoke ring).");

fn source_dict(p: &Params, kind: &str, geo: Vec<(&str, Value)>) -> Value {
    let mut d: Vec<(String, Value)> = vec![("type".into(), Value::Str(kind.into()))];
    d.extend(geo.into_iter().map(|(k, v)| (k.to_string(), v)));
    for k in ["amount", "temperature", "size", "start", "stop"] {
        if p.is_set(k) {
            d.push((k.into(), Value::Float(p.f(k))));
        }
    }
    Value::Dict(d)
}

/// A point source.
pub const SMOKE_POINT: OpSpec = OpSpec {
    name: "smoke_point",
    family: "smoke",
    kind: OpKind::Constructor,
    doc: "A smoke source at a point (a cigarette, incense stick, chimney top), for smoke(sources=...).",
    params: &[
        ParamSpec::length("x", 0.0).required().range(-1e9, 1e9).doc("x in document units."),
        ParamSpec::length("y", 0.0).required().range(-1e9, 1e9).doc("y in document units."),
        AMOUNT,
        TEMPERATURE,
        SIZE,
        START,
        STOP,
        ROLL,
    ],
    run: |_, p| {
        let mut g = vec![("x", Value::Float(p.f("x"))), ("y", Value::Float(p.f("y")))];
        if p.is_set("roll") {
            g.push(("roll", Value::Float(p.f("roll"))));
        }
        Ok(source_dict(p, "point", g))
    },
};

/// A straight line source.
pub const SMOKE_LINE: OpSpec = OpSpec {
    name: "smoke_line",
    family: "smoke",
    kind: OpKind::Constructor,
    doc: "A smoke source along a straight line (a smoldering edge, a vent, a hot rim), for smoke(sources=...).",
    params: &[
        ParamSpec::length("x1", 0.0).required().range(-1e9, 1e9).doc("Start x."),
        ParamSpec::length("y1", 0.0).required().range(-1e9, 1e9).doc("Start y."),
        ParamSpec::length("x2", 0.0).required().range(-1e9, 1e9).doc("End x."),
        ParamSpec::length("y2", 0.0).required().range(-1e9, 1e9).doc("End y."),
        AMOUNT,
        TEMPERATURE,
        SIZE,
        START,
        STOP,
    ],
    run: |_, p| {
        let g = ["x1", "y1", "x2", "y2"].map(|k| (k, Value::Float(p.f(k))));
        Ok(source_dict(p, "line", g.to_vec()))
    },
};

/// A ring source.
pub const SMOKE_RING: OpSpec = OpSpec {
    name: "smoke_ring",
    family: "smoke",
    kind: OpKind::Constructor,
    doc: "A smoke source around a circle or ellipse (the rim of a cup, a ring of embers, or a rolling smoke ring), \
          for smoke(sources=...).",
    params: &[
        ParamSpec::length("x", 0.0).required().range(-1e9, 1e9).doc("Center x."),
        ParamSpec::length("y", 0.0).required().range(-1e9, 1e9).doc("Center y."),
        ParamSpec::length("radius", 50.0).range(0.0, 1e7).doc("Radius in document units."),
        opt_len("radius_y").range(0.0, 1e7).doc("Vertical radius for an ellipse (a cup rim seen at an angle)."),
        AMOUNT,
        TEMPERATURE,
        SIZE,
        START,
        STOP,
        ROLL,
    ],
    run: |_, p| {
        let mut g =
            vec![("x", Value::Float(p.f("x"))), ("y", Value::Float(p.f("y"))), ("radius", Value::Float(p.f("radius")))];
        if p.is_set("radius_y") {
            g.push(("radius_y", Value::Float(p.f("radius_y"))));
        }
        if p.is_set("roll") {
            g.push(("roll", Value::Float(p.f("roll"))));
        }
        Ok(source_dict(p, "ring", g))
    },
};

/// A polyline source.
pub const SMOKE_PATH: OpSpec = OpSpec {
    name: "smoke_path",
    family: "smoke",
    kind: OpKind::Constructor,
    doc: "A smoke source along a polyline or a Path's outline (smoke rising off letters or a shape's edge), for \
          smoke(sources=...).",
    params: &[
        ParamSpec::new("points", ParamKind::Any, DefaultValue::Required)
            .doc("A list of (x, y) points, an (n, 2) array, or a Path."),
        ParamSpec::bool("closed", false).doc("Join the last point back to the first."),
        AMOUNT,
        TEMPERATURE,
        SIZE,
        START,
        STOP,
    ],
    run: |_, p| {
        let pts = source::polyline(p.get("points"), "smoke_path")?;
        let pts =
            Value::List(pts.into_iter().map(|[x, y]| Value::List(vec![Value::Float(x), Value::Float(y)])).collect());
        Ok(source_dict(p, "path", vec![("points", pts), ("closed", Value::Bool(p.b("closed")))]))
    },
};

/// An area source.
pub const SMOKE_AREA: OpSpec = OpSpec {
    name: "smoke_area",
    family: "smoke",
    kind: OpKind::Constructor,
    doc: "A smoke source spread over a Field or a Layer's alpha (text from text_field, a shape, embers), \
          emitting in proportion to its value, for smoke(sources=...).",
    params: &[
        ParamSpec::new("field", ParamKind::Any, DefaultValue::Required).doc("A Field (0..1) or a Layer."),
        AMOUNT,
        TEMPERATURE,
        SIZE,
        START,
        STOP,
    ],
    run: |_, p| {
        let f = match p.get("field") {
            Value::Field(f) => Value::Field(source::checked_field(f, "smoke_area")?),
            Value::Layer(l) => Value::Field(source::alpha_field(l, "smoke_area")?),
            v => {
                return Err(Error::type_(format!(
                    "smoke_area: field= takes a Field or a Layer, not a {}",
                    v.type_name()
                )));
            }
        };
        Ok(source_dict(p, "area", vec![("field", f)]))
    },
};

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Layer;
    use doodla_core::op::{Env, Target};

    fn reg() -> Registry {
        let mut r = Registry::new();
        register(&mut r);
        r
    }

    fn env(w: f64, h: f64) -> Env {
        Env { density: 1.0, inch: 100.0, extent: doodla_core::Rect::new(0.0, 0.0, w, h), seed: 3, ..Env::default() }
    }

    fn point(x: f64, y: f64) -> Value {
        Value::List(vec![Value::Float(x), Value::Float(y)])
    }

    #[test]
    fn wisp_rises_above_its_source() {
        let r = reg();
        let mut l = Layer::new(128, 128, 1.0);
        r.call("smoke", Target::Layer(&mut l), vec![("sources".into(), point(64.0, 120.0))], env(128.0, 128.0))
            .unwrap();
        let a = |x: usize, y: usize| l.data[(y * 128 + x) * 4 + 3];
        let above: f32 = (60..68).map(|x| a(x, 100)).sum();
        let below: f32 = (0..128).map(|x| a(x, 127)).sum::<f32>() + (0..128).map(|x| a(x, 2)).sum::<f32>() * 0.0;
        assert!(above > 0.2, "smoke above the source: {above}");
        assert!(below < above, "{below} vs {above}");
        assert!(l.data.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn same_inputs_same_pixels_and_t_moves_it() {
        let r = reg();
        let render = |t: f64| {
            let mut l = Layer::new(96, 96, 1.0);
            r.call(
                "smoke",
                Target::Layer(&mut l),
                vec![
                    ("sources".into(), point(48.0, 90.0)),
                    ("t".into(), Value::Float(t)),
                    ("kind".into(), Value::Str("billows".into())),
                ],
                env(96.0, 96.0),
            )
            .unwrap();
            l.data
        };
        let a = render(1.0);
        assert_eq!(a, render(1.0));
        let b = render(1.05);
        let c = render(3.0);
        let diff = |x: &[f32], y: &[f32]| x.iter().zip(y).map(|(p, q)| (p - q).abs()).sum::<f32>();
        assert!(diff(&a, &b) > 0.0);
        assert!(diff(&a, &b) < diff(&a, &c), "nearby times look alike");
    }

    #[test]
    fn source_constructors_make_dicts() {
        let r = reg();
        let v = r
            .call(
                "smoke_ring",
                Target::None,
                vec![
                    ("x".into(), Value::Float(10.0)),
                    ("y".into(), Value::Float(10.0)),
                    ("radius".into(), Value::Float(4.0)),
                ],
                env(64.0, 64.0),
            )
            .unwrap();
        assert!(matches!(v, Value::Dict(_)));
        let s = source::parse(&v).unwrap();
        assert!(matches!(&s[0].shape, source::Shape::Polyline { closed: true, .. }));
    }
}
#[cfg(test)]
mod density_tests {
    use super::*;
    #[test]
    fn wisp_density_is_finite() {
        let sources = source::parse(&Value::List(vec![Value::Float(64.0), Value::Float(120.0)])).unwrap();
        let pre = preset("wisps");
        let motion = plume::Motion {
            air: flow::Air {
                wind: 0.0,
                rise: pre.rise * 128.0,
                turbulence: pre.turbulence,
                scale: pre.scale * 128.0,
                detail: 0.3 + 0.4 * pre.detail,
                octaves: 2.0 + 3.0 * pre.detail,
                laminar: pre.laminar * 128.0,
                seed: 3,
            },
            spread: pre.spread,
            life: pre.life,
            size: pre.size * 128.0,
            puff: 0.0,
            texture: 0.0,
            texture_scale: 10.0,
            edge: 0.3,
            filament: pre.filament,
        };
        let scene = plume::Scene {
            sources: &sources,
            motion: &motion,
            obstacle: None,
            t: 0.0,
            canvas: doodla_core::Rect::new(0.0, 0.0, 128.0, 128.0),
        };
        let d = plume::density(&scene, 128, 128, (0.0, 0.0), 1.0).unwrap();
        assert!(d.iter().all(|v| v.is_finite() && *v >= 0.0));
        assert!(d.iter().any(|v| *v > 0.1));
    }
}
