//! The `mosaic` family: pictures set in tiles and in leaded glass.
//!
//! - `tesserae`: a picture made of small tiles in grout, the rows following the
//!   shapes (andamento), straight, in rings or as crazy paving; stone, glass smalti,
//!   gold leaf, glazed ceramic or pebbles.
//! - `stained_glass`: a picture (or a diamond quarry lattice, a rose window or
//!   random cells) in pieces of colored glass held by lead, lit from behind, with
//!   painted detail.
//!
//! Both are materials: called on a layer they read a `source` picture (a Layer)
//! and replace the layer with the work. Without a source they read the layer's own
//! picture.
//!
//! ```python
//! p.tesserae(photo)                                # a stone mosaic of a photo
//! p.tesserae(photo, material="smalti", gold=0.6)   # glass and gold leaf
//! p.stained_glass(photo)                           # a leaded window of it
//! p.stained_glass(pattern="rose")                  # a rose window
//! ```

pub mod common;
pub mod glass;
pub mod tess;

use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value};
use doodla_core::{Color, Error, Layer, Rect, Result};
use std::f64::consts::PI;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [TESSERAE, STAINED_GLASS] {
        reg.add(op);
    }
    // Tiles are laid over the whole picture at once.
    reg.set_reach("tesserae", Reach::Fn(|_| f64::INFINITY));
    reg.set_reach("stained_glass", Reach::Fn(|_| f64::INFINITY));
}

const FAMILY: &str = "mosaic";

const fn source() -> ParamSpec {
    ParamSpec::new("source", ParamKind::Layer, DefaultValue::None)
        .doc("The picture to set (a Layer); default the layer's own picture, which the work replaces.")
}

fn canvas(ctx: &OpCtx) -> Rect {
    if ctx.canvas.w > 0.0 { ctx.canvas } else { ctx.extent }
}

fn len_or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

fn rgb(c: Color) -> [f32; 3] {
    [c.r, c.g, c.b]
}

/// `tesserae`.
pub const TESSERAE: OpSpec = OpSpec {
    name: "tesserae",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "A mosaic: the picture set in small square tiles in grout. With layout=\"outline\" the first rows run along every strong edge, outlining the shapes as mosaicists do, and the rest is filled in straight rows; or rows run straight, in rings, or tiles are laid as irregular crazy paving. Tiles are cut to the edges they meet, take the color beneath (or the nearest of a limited palette), and are set slightly askew so they catch the light: matte stone, glossy glass (smalti), gold leaf, glazed ceramic or rounded pebbles. Example: `p.tesserae(photo)`; `p.tesserae(photo, material=\"smalti\", gold=0.6)`.",
    params: &[
        source(),
        ParamSpec::length("size", 0.0).optional().range(1e-6, 1e9).sweep(6.0, 30.0).doc("Tile size, document units (default 1/8 inch)."),
        ParamSpec::choice("layout", &tess::LAYOUTS, "outline").doc("outline (rows following the shapes, the rest in straight rows), rows, rings or crazy (irregular paving)."),
        ParamSpec::choice("material", &tess::MATERIALS, "stone").doc("stone (matte, mottled), smalti (glossy glass), gold (gold leaf), ceramic (glazed) or pebble (rounded)."),
        ParamSpec::int("colors", 0).optional().range(0.0, 256.0).sweep(4.0, 24.0).doc("Limit the tiles to this many colors, as a mosaicist's stock (default 18 for stone and pebble, every tile its own color otherwise; 0 for none)."),
        ParamSpec::float("gold", 0.0).range(0.0, 1.0).sweep(0.0, 1.0).doc("Share of gold-colored tiles set in gold leaf (for smalti and stone)."),
        ParamSpec::length("grout", 0.0).optional().range(0.0, 1e9).sweep(0.0, 4.0).doc("Width of the grout lines, document units (default 12% of size)."),
        ParamSpec::color("grout_color", "#b8b0a2").optional().doc("Grout color (default pale mortar; near black for gold)."),
        ParamSpec::float("jitter", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("How irregularly tiles are cut and set."),
        ParamSpec::int("outline_rows", 3).range(1.0, 50.0).sweep(1.0, 8.0).doc("For outline: rows of tiles that follow each shape before the straight fill."),
        ParamSpec::angle("angle", 0.0).doc("Direction of straight rows."),
        ParamSpec::point("center").doc("(x, y) the rings go around; default the middle of the canvas."),
        ParamSpec::angle("light_angle", -0.75 * PI).doc("Where the light comes from in the page plane (default the top left)."),
        ParamSpec::seed("seed").doc("Random seed for how tiles are cut and set."),
    ],
    run: tesserae_op,
};

fn source_of(ctx: &mut OpCtx, p: &Params) -> Result<Layer> {
    if let Some(l) = p.layer("source") {
        return Ok((**l).clone());
    }
    Ok(ctx.layer()?.clone())
}

fn tesserae_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let c = canvas(ctx);
    let size = len_or(p, "size", ctx.inch / 8.0);
    ctx.check_count_f64("tiles (use a larger size)", (c.w / size) * (c.h / size), 4_000_000)?;
    let material = p.s("material").to_string();
    let colors = if p.is_set("colors") {
        p.i("colors").max(0) as usize
    } else if matches!(material.as_str(), "stone" | "pebble") {
        18
    } else {
        0
    };
    let grout_color = if p.is_set("grout_color") {
        rgb(p.color("grout_color"))
    } else if material == "gold" {
        [0.16, 0.14, 0.12]
    } else {
        [0.72, 0.69, 0.635]
    };
    let t = tess::Tess {
        size,
        layout: p.s("layout").to_string(),
        angle: p.angle("angle"),
        center: p.point_doc("center").unwrap_or([c.x + c.w * 0.5, c.y + c.h * 0.5]),
        outline_rows: p.i("outline_rows").max(1) as usize,
        grout: len_or(p, "grout", size * if material == "pebble" { 0.2 } else { 0.12 }),
        grout_color,
        jitter: p.f("jitter"),
        colors,
        gold: p.f("gold") as f32,
        light_angle: p.angle("light_angle"),
        seed: p.seed("seed"),
        material,
    };
    let src = source_of(ctx, p)?;
    let layer = ctx.layer()?;
    tess::tesserae(layer, &src, &t, c);
    Ok(Value::None)
}

/// `stained_glass`.
pub const STAINED_GLASS: OpSpec = OpSpec {
    name: "stained_glass",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Stained glass lit from behind: the picture made of pieces of colored glass held in dark lead, the lead following its color areas and straight cuts dividing large areas, each piece its own sheet of slightly different glass (hammered cathedral glass, streaky antique glass with seeds, milky opalescent glass, or flat), glowing over the edges of the lead, soldered at the joints, with dark painted detail. Without a picture: a quarry lattice of diamonds, a rose window or random cells. Example: `p.stained_glass(photo)`; `p.stained_glass(pattern=\"rose\")`.",
    params: &[
        source(),
        ParamSpec::choice("pattern", &glass::PATTERNS, "picture").doc("picture (pieces follow the picture), diamonds (a quarry lattice), rose (a rose window) or cells (random pieces)."),
        ParamSpec::length("size", 0.0).optional().range(1e-6, 1e9).sweep(20.0, 120.0).doc("Typical piece size, document units (default 0.6 inch)."),
        ParamSpec::length("lead", 0.0).optional().range(0.0, 1e9).sweep(1.0, 10.0).doc("Width of the lead lines, document units (default 1/18 inch)."),
        ParamSpec::choice("glass", &glass::KINDS, "cathedral").doc("cathedral (hammered, rippled), antique (streaks and air bubbles), opalescent (milky swirls) or flat."),
        ParamSpec::int("colors", 10).range(2.0, 64.0).sweep(4.0, 16.0).doc("For a picture: how many glass colors."),
        ParamSpec::new("palette", ParamKind::Any, DefaultValue::None).doc("Glass colors for the patterns, a list of colors (default ruby, cobalt, emerald, amber, violet, pale, gold, turquoise, orange)."),
        ParamSpec::scalar("backlight", 1.0).range(0.0, 3.0).sweep(0.2, 1.5).doc("How bright the light behind the glass is."),
        ParamSpec::float("paint", 0.6).range(0.0, 1.0).sweep(0.0, 1.0).doc("For a picture: how strongly its fine edges are painted on in dark glass paint."),
        ParamSpec::point("center").doc("(x, y) of a rose window; default the middle of the canvas."),
        ParamSpec::seed("seed").doc("Random seed for cuts and glass."),
    ],
    run: glass_op,
};

fn glass_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let c = canvas(ctx);
    let size = len_or(p, "size", ctx.inch * 0.6);
    ctx.check_count_f64("pieces (use a larger size)", (c.w / size) * (c.h / size), 1_000_000)?;
    let palette = match p.get("palette") {
        Value::None => None,
        Value::List(items) => {
            Some(items.iter().map(|v| doodla_core::op::to_color(v).map(rgb)).collect::<Result<Vec<_>>>()?)
        }
        v => return Err(Error::type_(format!("palette expects a list of colors, got {}", v.type_name()))),
    };
    if palette.as_ref().is_some_and(|v| v.is_empty()) {
        return Err(Error::value("palette needs at least one color"));
    }
    let g = glass::Glass {
        pattern: p.s("pattern").to_string(),
        size,
        lead: len_or(p, "lead", ctx.inch / 18.0),
        kind: p.s("glass").to_string(),
        backlight: p.scalar("backlight").constant().unwrap_or(1.0) as f32,
        paint: p.f("paint") as f32,
        colors: p.i("colors").max(2) as usize,
        palette,
        center: p.point_doc("center").unwrap_or([c.x + c.w * 0.5, c.y + c.h * 0.5]),
        has_source: p.layer("source").is_some(),
        seed: p.seed("seed"),
    };
    let src = source_of(ctx, p)?;
    let layer = ctx.layer()?;
    glass::stained_glass(layer, &src, &g, c);
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target};

    fn run(op: &str, layer: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let r = layer.extent();
        let env = Env { density: layer.density, inch: 100.0, extent: r, canvas: r, seed: 3 };
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call(op, Target::Layer(layer), args, env).unwrap();
    }

    fn split(n: usize) -> Layer {
        let mut l = Layer::filled(n, n, 1.0, Color::rgb(0.8, 0.2, 0.1));
        for y in 0..n {
            for x in n / 2..n {
                l.set_pixel(x, y, [0.1, 0.2, 0.8, 1.0]);
            }
        }
        l
    }

    #[test]
    fn tesserae_keep_the_two_halves_apart() {
        let mut l = split(120);
        run("tesserae", &mut l, vec![("size", Value::Float(12.0)), ("colors", Value::Int(0))]);
        let a = l.pixel(20, 60);
        let b = l.pixel(100, 60);
        assert!(a[0] > a[2] && b[2] > b[0], "{a:?} {b:?}");
    }

    #[test]
    fn every_pattern_of_glass_runs() {
        for pat in ["picture", "diamonds", "rose", "cells"] {
            let mut l = split(96);
            run("stained_glass", &mut l, vec![("pattern", Value::Str(pat.into())), ("size", Value::Float(24.0))]);
            assert!(l.data.iter().all(|v| v.is_finite()));
        }
    }
}
