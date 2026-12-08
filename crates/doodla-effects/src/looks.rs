//! Finished looks in one call: stacks of layer styles that make type and icons look
//! designed, tuned to work together.
//!
//! ```python
//! title.layer_style("sticker")                       # white die-cut border, soft shadow
//! badge.layer_style("badge", color="#5a3a00")         # bevel, dark outline, shadow
//! sign.layer_style("neon_sign", color="#2fe6ff")      # glass tube and glow (on dark)
//! icon.layer_style("long_shadow", shadow_angle="45deg")      # flat icon with a long shadow
//! seal.layer_style("embossed", color="#f3efe6")       # raised paper (see emboss)
//! name.layer_style("glow_title", color="#ffcf5a")     # warm glow (on dark)
//! ```
//!
//! `size` scales the whole stack (outline widths, bevel, shadow distance and blur);
//! `angle` is the direction shadows fall (light comes from the opposite side).

use crate::styles;
use doodla_core::op::{Env, OpCtx, OpKind, OpSpec, ParamSpec, Params, Reach, Registry, Target, Value};
use doodla_core::{Color, Layer, Result};
use std::f64::consts::PI;

/// Adds the `layer_style` op.
pub fn register(reg: &mut Registry) {
    reg.add(LAYER_STYLE);
    reg.set_reach("layer_style", Reach::Fn(reach));
}

/// The looks, in the order the docs list them.
pub const LOOKS: [&str; 6] = ["sticker", "badge", "neon_sign", "long_shadow", "embossed", "glow_title"];

/// One-call layer-style stacks.
pub const LAYER_STYLE: OpSpec = OpSpec {
    name: "layer_style",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Finishes type or an icon in one call with a tuned stack of layer styles: sticker (white die-cut border and soft shadow), badge (bevel, outline and shadow), neon_sign (glowing tube, best on dark), long_shadow (flat icon), embossed (raised paper; emboss in the relief family is the full material), glow_title (glow on dark). Example: title.layer_style('badge', color='#5a3a00', size=4).",
    params: &[
        ParamSpec::choice("look", &LOOKS, "sticker").doc(
            "sticker: layer_style('sticker'); badge: layer_style('badge', color='#5a3a00'); neon_sign: layer_style('neon_sign', color='#2fe6ff'); long_shadow: layer_style('long_shadow', shadow_angle='45deg'); embossed: layer_style('embossed', color='#f3efe6'); glow_title: layer_style('glow_title', color='#ffcf5a').",
        ),
        ParamSpec::color("color", "")
            .optional()
            .doc("The look's accent: sticker border, badge outline, neon gas, shadow, paper, or glow color."),
        ParamSpec::length("size", 6.0)
            .range(0.0, 1e5)
            .sweep(2.0, 14.0)
            .doc("Scale of the whole stack (outline width, bevel, shadow distance), in document units."),
        ParamSpec::angle("shadow_angle", std::f64::consts::FRAC_PI_4)
            .sweep(0.0, std::f64::consts::TAU)
            .doc("Direction shadows fall, in radians (default: down and to the right); light comes from the other side."),
    ],
    run: layer_style,
};

/// A length in pixels as an argument.
fn px(name: &str, v: f64) -> (String, Value) {
    (name.to_string(), Value::Str(format!("{v}px")))
}

/// An offset `(dx, dy)` in pixels as an argument.
fn offset(name: &str, dx: f64, dy: f64) -> (String, Value) {
    (name.to_string(), Value::List(vec![Value::Str(format!("{dx}px")), Value::Str(format!("{dy}px"))]))
}

fn num(name: &str, v: f64) -> (String, Value) {
    (name.to_string(), Value::Float(v))
}

fn col(name: &str, c: Color) -> (String, Value) {
    (name.to_string(), Value::Color(c))
}

fn text(name: &str, v: &str) -> (String, Value) {
    (name.to_string(), Value::Str(v.to_string()))
}

/// The accent color, or `fallback` (a CSS color) when none is given.
fn accent(p: &Params, fallback: &str) -> Color {
    if p.is_set("color") { p.color("color") } else { Color::parse(fallback).unwrap_or(Color::BLACK) }
}

fn layer_style(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let s = p.len("size");
    let ang = p.angle("shadow_angle");
    let look = p.s("look").to_string();
    let env = Env { density: ctx.density, inch: ctx.inch, extent: ctx.extent, canvas: ctx.canvas, seed: ctx.seed };
    let mut reg = Registry::new();
    styles::register(&mut reg);
    let layer = ctx.layer()?;
    let call = |op: &str, args: Vec<(String, Value)>, l: &mut Layer| -> Result<()> {
        let env = Env { extent: l.extent(), ..env };
        reg.call(op, Target::Layer(l), args, env).map(|_| ())
    };
    let (sx, sy) = (ang.cos(), ang.sin());
    let light = ang + PI;
    match look.as_str() {
        "badge" => {
            let line = accent(p, "#3a2a14");
            call(
                "bevel",
                vec![px("size", 2.0 * s), num("gloss", 0.45), num("light_angle", light), num("highlight_opacity", 0.8)],
                layer,
            )?;
            call("outline", vec![px("width", s), col("color", line)], layer)?;
            call(
                "drop_shadow",
                vec![offset("shadow_offset", 1.2 * s * sx, 1.2 * s * sy), px("blur", 1.3 * s), num("opacity", 0.5)],
                layer,
            )?;
        }
        "neon_sign" => {
            let gas = accent(p, "#ff2fd0");
            call("neon", vec![col("color", gas), px("width", 0.8 * s), px("glow", 5.0 * s)], layer)?;
        }
        "long_shadow" => {
            let shade = accent(p, "#00000047");
            call(
                "long_shadow",
                vec![num("shadow_angle", ang), px("length", 40.0 * s), col("color", shade), num("fade", 0.35)],
                layer,
            )?;
        }
        "embossed" => {
            // The shape in the paper's own color, lifted by soft light and shade.
            let paper = accent(p, "#f3efe6");
            call("color_overlay", vec![col("color", paper)], layer)?;
            call(
                "bevel",
                vec![
                    px("size", 1.2 * s),
                    num("depth", 0.7),
                    px("soften", 0.35 * s),
                    num("light_angle", light),
                    num("light_elevation", 0.75),
                    num("highlight_opacity", 0.9),
                    num("shadow_opacity", 0.45),
                    text("side", "both"),
                ],
                layer,
            )?;
            call(
                "drop_shadow",
                vec![offset("shadow_offset", 0.25 * s * sx, 0.25 * s * sy), px("blur", 0.5 * s), num("opacity", 0.18)],
                layer,
            )?;
        }
        "glow_title" => {
            let glow = accent(p, "#ffcf5a");
            call(
                "inner_glow",
                vec![px("radius", 1.5 * s), col("color", Color::WHITE), num("opacity", 0.45), text("source", "center")],
                layer,
            )?;
            call("outer_glow", vec![px("radius", 4.0 * s), col("color", glow), num("opacity", 0.85)], layer)?;
        }
        _ => {
            // sticker: a die-cut white border with a thin keyline and a soft lifted shadow.
            let border = accent(p, "white");
            call("outline", vec![px("width", 2.2 * s), col("color", border)], layer)?;
            call(
                "outline",
                vec![px("width", (0.12 * s).max(0.5)), col("color", Color::rgba(0.0, 0.0, 0.0, 0.18))],
                layer,
            )?;
            call(
                "drop_shadow",
                vec![offset("shadow_offset", 0.6 * s * sx, 0.6 * s * sy), px("blur", 1.4 * s), num("opacity", 0.35)],
                layer,
            )?;
        }
    }
    Ok(Value::None)
}

/// How far each look reads, from the styles it stacks.
fn reach(p: &Params) -> f64 {
    let s = p.len("size").abs();
    let t = 3.6;
    let r = match p.s("look") {
        "badge" => 2.0 * s + 2.0 * t * 0.16 * s + s + 1.2 * s + t * 1.3 * s,
        "neon_sign" => 0.4 * s + t * 5.0 * s,
        "long_shadow" => 40.0 * s,
        "embossed" => 1.2 * s + t * 0.45 * s + 0.25 * s + t * 0.5 * s,
        "glow_title" => t * 0.85 * 1.5 * s + t * 0.6 * 4.0 * s,
        _ => 2.4 * s + 0.6 * s + t * 1.4 * s,
    };
    r + 16.0
}

#[cfg(test)]
mod tests {
    use super::*;

    fn glyph() -> Layer {
        let mut l = Layer::new(96, 96, 1.0);
        for y in 30..66 {
            for x in 30..66 {
                if !(42..54).contains(&x) || y < 42 {
                    l.set_pixel(x, y, [0.2, 0.4, 0.9, 1.0]);
                }
            }
        }
        l
    }

    #[test]
    fn every_look_runs_and_changes_the_layer() {
        let mut reg = Registry::new();
        register(&mut reg);
        for look in LOOKS {
            let mut l = glyph();
            let before = l.data.iter().sum::<f32>();
            let args = vec![("look".to_string(), Value::Str(look.into())), ("size".to_string(), Value::Float(3.0))];
            reg.call("layer_style", Target::Layer(&mut l), args, Env::default()).unwrap();
            assert!(l.data.iter().all(|v| v.is_finite()), "{look}");
            assert!((l.data.iter().sum::<f32>() - before).abs() > 1.0, "{look} changed nothing");
        }
    }
}
