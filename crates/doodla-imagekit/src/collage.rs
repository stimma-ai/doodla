//! Putting pictures on a page: `place` drops one picture onto a layer, rotated and
//! scaled, with a shadow; `collage` lays several out as a scatter, a stack, a jittered
//! grid or a fan.

use crate::shadow::{Shadow, Style};
use crate::util::{alpha_bounds, alpha_of, put_under, sample};
use doodla_core::blend::{Composite, composite};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::resample::resample_layer;
use doodla_core::{Color, Error, Layer, Result, par, rng};
use std::borrow::Cow;
use std::f64::consts::PI;

/// Shadow choices for placed pictures.
pub const SHADOWS: [&str; 4] = ["none", "drop", "contact", "lifted"];

/// Collage layouts.
pub const LAYOUTS: [&str; 4] = ["scatter", "stack", "grid", "fan"];

/// Where and how to put one picture, in the destination's document units.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    /// Center of the picture.
    pub cx: f64,
    /// Center of the picture.
    pub cy: f64,
    /// Document units on the page per document unit of the picture.
    pub scale: f64,
    /// Rotation, radians clockwise.
    pub angle: f64,
}

/// Half the width and height of a `w x h` box rotated by `angle`.
fn rotated_half(w: f64, h: f64, angle: f64) -> (f64, f64) {
    let (s, c) = angle.sin_cos();
    (0.5 * (c.abs() * w + s.abs() * h), 0.5 * (s.abs() * w + c.abs() * h))
}

/// Draws `img` onto `dst` at `pl`, with an optional shadow underneath. The picture is
/// resampled once (area-averaged first when it shrinks a lot), so edges stay smooth.
pub fn place(dst: &mut Layer, img: &Layer, pl: &Placement, shadow: Option<(Style, Color)>) {
    let d = dst.density;
    let k = pl.scale * d / img.density;
    if !(k > 0.0) || img.width == 0 || img.height == 0 {
        return;
    }
    let src: Cow<Layer> = if k < 0.8 {
        let nw = ((img.width as f64 * k).round() as usize).max(1);
        let nh = ((img.height as f64 * k).round() as usize).max(1);
        Cow::Owned(resample_layer(img, nw, nh, true))
    } else {
        Cow::Borrowed(img)
    };
    // Remaining scale from `src` pixels to destination pixels, per axis.
    let ex = img.width as f64 * k;
    let ey = img.height as f64 * k;
    let kx = (ex / src.width as f64) as f32;
    let ky = (ey / src.height as f64) as f32;
    let (hx, hy) = rotated_half(ex, ey, pl.angle);
    let sh = shadow.map(|(st, c)| (Shadow::defaults(st, ex.min(ey) as f32), c));
    let m = sh.map(|(s, _)| s.margins()).unwrap_or([0.0; 4]);
    let tx = (pl.cx - dst.origin.0) * d;
    let ty = (pl.cy - dst.origin.1) * d;
    let x0 = (tx - hx - m[0] as f64 - 2.0).floor();
    let y0 = (ty - hy - m[1] as f64 - 2.0).floor();
    let x1 = (tx + hx + m[2] as f64 + 2.0).ceil();
    let y1 = (ty + hy + m[3] as f64 + 2.0).ceil();
    // Skip pictures entirely off the page.
    if x1 <= 0.0 || y1 <= 0.0 || x0 >= dst.width as f64 || y0 >= dst.height as f64 {
        return;
    }
    let (tw, th) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let mut tile = Layer::new(tw, th, d);
    let (cxt, cyt) = ((tx - x0) as f32, (ty - y0) as f32);
    let (s, c) = (pl.angle.sin() as f32, pl.angle.cos() as f32);
    let (scx, scy) = (src.width as f32 * 0.5, src.height as f32 * 0.5);
    let src_ref: &Layer = &src;
    par::rows_mut(&mut tile.data, tw * 4, |y, row| {
        let vy = y as f32 + 0.5 - cyt;
        for x in 0..tw {
            let vx = x as f32 + 0.5 - cxt;
            let ux = c * vx + s * vy;
            let uy = -s * vx + c * vy;
            let px = sample(src_ref, ux / kx + scx, uy / ky + scy);
            row[x * 4..x * 4 + 4].copy_from_slice(&px);
        }
    });
    if let Some((s, color)) = sh {
        if let Some(b) = alpha_bounds(&tile, 0.02) {
            let mask = s.mask(&alpha_of(&tile), tw, th, b);
            put_under(&mut tile, &mask, color);
        }
    }
    composite(dst, &tile, &Composite { offset: (x0 as i64, y0 as i64), ..Composite::default() });
}

fn shadow_choice(p: &Params, name: &str, color: Color) -> Option<(Style, Color)> {
    Style::from_name(p.s(name)).map(|s| (s, color))
}

/// Drops one picture onto a layer.
pub const PASTE: OpSpec = OpSpec {
    name: "paste",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Draws another picture onto this layer, centered at (x, y) or where it already sits in the document, \
          rotated and scaled, with an optional shadow. The layer keeps its size.",
    params: &[
        ParamSpec::layer("image").required().doc("The picture to place."),
        ParamSpec::length("x", 0.0)
            .optional()
            .doc("Center of the picture, in document units. Default: where the picture already sits in the document."),
        ParamSpec::length("y", 0.0)
            .optional()
            .doc("Center of the picture, in document units. Default: where the picture already sits in the document."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Width on the page in document units. Default: the picture's own width times scale."),
        ParamSpec::float("scale", 1.0)
            .range(0.0, 100.0)
            .sweep(0.1, 2.0)
            .doc("Size relative to the picture's own size."),
        ParamSpec::angle("angle", 0.0).sweep(-0.5, 0.5).doc("Rotation, clockwise."),
        ParamSpec::choice("shadow", &SHADOWS, "none").doc("none, drop, contact or lifted."),
        ParamSpec::color("shadow_color", "black").doc("Shadow color."),
    ],
    run: paste_op,
};

fn paste_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let img = p.layer("image").cloned().ok_or_else(|| Error::type_("paste: image must be a Layer"))?;
    let own_w = img.width as f64 / img.density;
    let scale = if p.is_set("width") { p.f("width") / own_w } else { p.f("scale") };
    let e = img.extent();
    let cx = if p.is_set("x") { p.f("x") } else { e.x + 0.5 * e.w };
    let cy = if p.is_set("y") { p.f("y") } else { e.y + 0.5 * e.h };
    let pl = Placement { cx, cy, scale, angle: p.angle("angle") };
    let sh = shadow_choice(p, "shadow", p.color("shadow_color"));
    place(ctx.layer()?, &img, &pl, sh);
    Ok(Value::None)
}

/// Lays several pictures out on one page.
pub const COLLAGE: OpSpec = OpSpec {
    name: "collage",
    family: "imagekit",
    kind: OpKind::Constructor,
    doc: "Lays pictures out on a new layer: scatter (loose overlapping pile), stack (squared-up pile), grid \
          (jittered contact sheet) or fan (spread like a hand of cards). Seeded rotation, offsets and sizes; the \
          page is sized to fit unless size= or like= gives one.",
    params: &[
        ParamSpec::new("images", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::Required)
            .doc("A list of Layers, drawn in order (the last on top)."),
        ParamSpec::choice("layout", &LAYOUTS, "scatter").doc("scatter, stack, grid or fan."),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Longer side of each picture in document units. Default: the first picture's longer side."),
        ParamSpec::length("gap", 0.0).optional().range(0.0, 1.0e6).doc("Space between grid cells. Default: size / 8."),
        ParamSpec::int("columns", 0).range(0.0, 1000.0).doc("Grid columns; 0 picks a near-square grid."),
        ParamSpec::angle("rotation", 0.0)
            .optional()
            .range(0.0, PI)
            .doc("Largest tilt (for fan: the step between pictures). Default depends on the layout."),
        ParamSpec::float("jitter", 0.3).range(0.0, 1.0).sweep(0.0, 1.0).doc("How loose the layout is, 0..1."),
        ParamSpec::float("overlap", 0.25).range(0.0, 0.9).sweep(0.0, 0.6).doc("How much scattered pictures overlap."),
        ParamSpec::choice("shadow", &SHADOWS, "drop").doc("Shadow under each picture: none, drop, contact or lifted."),
        ParamSpec::color("background", "transparent").doc("Page color."),
        ParamSpec::seed("seed"),
    ],
    run: collage_op,
};

fn images_of(v: &Value) -> Result<Vec<std::sync::Arc<Layer>>> {
    let Value::List(items) = v else {
        return Err(Error::type_(format!("collage: images expects a list of Layers, got {}", v.type_name())));
    };
    if items.is_empty() {
        return Err(Error::value("collage: images is empty"));
    }
    items
        .iter()
        .enumerate()
        .map(|(i, it)| match it {
            Value::Layer(l) if l.width > 0 && l.height > 0 => Ok(l.clone()),
            Value::Layer(_) => Err(Error::value(format!("collage: images[{i}] is empty"))),
            v => Err(Error::type_(format!("collage: images[{i}] is {}, not a Layer", v.type_name()))),
        })
        .collect()
}

/// The layout knobs, resolved.
struct Knobs {
    layout: usize,
    size: f64,
    gap: f64,
    columns: usize,
    rotation: f64,
    jitter: f64,
    overlap: f64,
    seed: u64,
}

/// Picture placements for `dims` (document width and height of each picture),
/// relative to an arbitrary origin.
fn arrange(dims: &[(f64, f64)], k: &Knobs) -> Vec<Placement> {
    let n = dims.len();
    let mut r = rng::rng(k.seed, 0xc011a6e);
    let sym = |r: &mut rng::Rng, a: f64| a * (2.0 * r.f64() - 1.0);
    let fit = |i: usize, f: f64| k.size * f / dims_long(dims, i);
    let (j, rot) = (k.jitter, k.rotation);
    match LAYOUTS[k.layout] {
        "grid" => {
            let cols = if k.columns > 0 { k.columns } else { (n as f64).sqrt().ceil() as usize };
            let pitch = k.size + k.gap;
            let nudge = j * 0.12 * k.size;
            (0..n)
                .map(|i| Placement {
                    cx: (i % cols) as f64 * pitch + sym(&mut r, nudge),
                    cy: (i / cols) as f64 * pitch + sym(&mut r, nudge),
                    scale: fit(i, 1.0 - 0.08 * j * r.f64()),
                    angle: sym(&mut r, rot),
                })
                .collect()
        }
        "stack" => {
            let nudge = j * 0.1 * k.size;
            (0..n)
                .map(|i| Placement {
                    cx: sym(&mut r, nudge),
                    cy: sym(&mut r, nudge),
                    scale: fit(i, 1.0),
                    // The top picture sits nearly square.
                    angle: sym(&mut r, rot) * if i + 1 == n { 0.35 } else { 1.0 },
                })
                .collect()
        }
        "fan" => {
            let step = rot.min(2.6 / (n.max(2) - 1) as f64);
            // Cards pivot about a point below the hand, a little under a card's length away.
            let radius = 0.85 * k.size;
            (0..n)
                .map(|i| {
                    let t = (i as f64 - 0.5 * (n - 1) as f64) * step + sym(&mut r, 0.25 * j * step);
                    Placement { cx: radius * t.sin(), cy: radius * (1.0 - t.cos()), scale: fit(i, 1.0), angle: t }
                })
                .collect()
        }
        _ => {
            // Scatter: one spot per cell of a staggered grid whose pitch shrinks with
            // overlap; the spots are nudged and shuffled so the pile has no visible order.
            let cols = (n as f64 * 1.3).sqrt().ceil().max(1.0) as usize;
            let pitch = k.size * (1.0 - k.overlap) * 1.05;
            let nudge = j * 0.45 * pitch;
            let mut spots: Vec<(f64, f64)> = (0..n)
                .map(|i| {
                    let row = i / cols;
                    let stagger = if row % 2 == 1 { 0.5 * pitch } else { 0.0 };
                    (
                        (i % cols) as f64 * pitch + stagger + sym(&mut r, nudge),
                        row as f64 * pitch * 0.9 + sym(&mut r, nudge),
                    )
                })
                .collect();
            for i in (1..n).rev() {
                let s = r.below(i as u64 + 1) as usize;
                spots.swap(i, s);
            }
            spots
                .into_iter()
                .enumerate()
                .map(|(i, (cx, cy))| Placement {
                    cx,
                    cy,
                    scale: fit(i, 1.0 + sym(&mut r, 0.18 * j)),
                    angle: sym(&mut r, rot),
                })
                .collect()
        }
    }
}

fn dims_long(dims: &[(f64, f64)], i: usize) -> f64 {
    dims[i].0.max(dims[i].1)
}

fn collage_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let imgs = images_of(p.get("images"))?;
    let dims: Vec<(f64, f64)> =
        imgs.iter().map(|l| (l.width as f64 / l.density, l.height as f64 / l.density)).collect();
    let layout = LAYOUTS.iter().position(|l| *l == p.s("layout")).unwrap_or(0);
    let size = if p.is_set("size") { p.f("size") } else { dims_long(&dims, 0) };
    if !(size > 0.0) {
        return Err(Error::value("collage: size must be positive"));
    }
    let default_rot = [14.0f64, 9.0, 2.5, 13.0][layout].to_radians();
    let knobs = Knobs {
        layout,
        size,
        gap: if p.is_set("gap") { p.f("gap") } else { size / 8.0 },
        columns: p.i("columns").max(0) as usize,
        rotation: if p.is_set("rotation") { p.angle("rotation") } else { default_rot },
        jitter: p.f("jitter"),
        overlap: p.f("overlap"),
        seed: p.seed("seed"),
    };
    let places = arrange(&dims, &knobs);
    // Bounds of every rotated picture.
    let (mut bx0, mut by0, mut bx1, mut by1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (pl, &(w, h)) in places.iter().zip(&dims) {
        let (hx, hy) = rotated_half(w * pl.scale, h * pl.scale, pl.angle);
        bx0 = bx0.min(pl.cx - hx);
        by0 = by0.min(pl.cy - hy);
        bx1 = bx1.max(pl.cx + hx);
        by1 = by1.max(pl.cy + hy);
    }
    let given = ctx.extent.w > 0.0 && ctx.extent.h > 0.0;
    let density = if given { ctx.density } else { imgs[0].density };
    let margin = 0.12 * size;
    let (pw, ph) =
        if given { (ctx.extent.w, ctx.extent.h) } else { (bx1 - bx0 + 2.0 * margin, by1 - by0 + 2.0 * margin) };
    // Center the arrangement on the page.
    let (ox, oy) = (0.5 * pw - 0.5 * (bx0 + bx1), 0.5 * ph - 0.5 * (by0 + by1));
    let w = ((pw * density).round() as usize).max(1);
    let h = ((ph * density).round() as usize).max(1);
    if w.saturating_mul(h) > 400_000_000 {
        return Err(Error::value(format!("collage: the page would be {w} x {h} pixels; pass a smaller size")));
    }
    let mut page = Layer::filled(w, h, density, p.color("background"));
    if given {
        page.origin = (ctx.extent.x, ctx.extent.y);
    }
    let sh = shadow_choice(p, "shadow", Color::parse("black")?);
    for (pl, img) in places.iter().zip(&imgs) {
        let at = Placement { cx: pl.cx + ox + page.origin.0, cy: pl.cy + oy + page.origin.1, ..*pl };
        place(&mut page, img, &at, sh);
    }
    Ok(Value::Layer(std::sync::Arc::new(page)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn place_centers_the_picture() {
        let mut dst = Layer::new(100, 100, 1.0);
        let img = Layer::filled(20, 10, 1.0, Color::parse("red").unwrap());
        place(&mut dst, &img, &Placement { cx: 50.0, cy: 50.0, scale: 1.0, angle: 0.0 }, None);
        let b = alpha_bounds(&dst, 0.5).unwrap();
        assert_eq!((b.x0, b.y0, b.x1, b.y1), (40, 45, 60, 55));
    }
}
