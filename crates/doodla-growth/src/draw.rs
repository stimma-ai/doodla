//! Drawing grown lines: tapered strokes, with leaves and blossoms at the tips.

use crate::colonize::leaf_outline;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, unit_f64};
use doodla_core::{Color, Error, Result};
use doodla_vector::{Affine, Cap, FillRule, Join, Paint, Point, Polyline, StrokeStyle};
use std::f64::consts::TAU;

/// Reads polylines with an optional width column: a list of `(n, 2)` or `(n, 3)`
/// arrays, or one array. Missing widths are `width`.
pub fn parse_wlines(v: &Value, width: f64, what: &str) -> Result<Vec<Vec<[f64; 3]>>> {
    let one = |v: &Value| -> Result<Vec<[f64; 3]>> {
        match v {
            Value::Array(a) if a.shape.len() == 2 && a.shape[1] >= 2 => {
                let k = a.shape[1];
                Ok(a.data
                    .chunks_exact(k)
                    .map(|c| [c[0] as f64, c[1] as f64, if k >= 3 { c[2] as f64 } else { width }])
                    .collect())
            }
            Value::Points(p) => Ok(p.iter().map(|q| [q[0], q[1], width]).collect()),
            Value::List(items) => items
                .iter()
                .map(|it| {
                    let n = doodla_fields::util::parse_numbers(it, what)?;
                    match n.as_slice() {
                        [x, y] => Ok([*x, *y, width]),
                        [x, y, w, ..] => Ok([*x, *y, *w]),
                        _ => Err(Error::type_(format!("{what} expects points (x, y) or (x, y, width)"))),
                    }
                })
                .collect(),
            v => Err(Error::type_(format!("{what} expects a list of (n, 3) arrays, got {}", v.type_name()))),
        }
    };
    let is_line = |v: &Value| match v {
        Value::Array(a) => a.shape.len() == 2,
        Value::Points(_) => true,
        Value::List(x) => x.first().is_some_and(|y| matches!(y, Value::List(_) | Value::Array(_))),
        _ => false,
    };
    match v {
        Value::List(items) if items.first().is_some_and(is_line) => items.iter().map(one).collect(),
        Value::List(items) if items.is_empty() => Ok(Vec::new()),
        v => Ok(vec![one(v)?]),
    }
}

/// The draw op.
pub const DRAW_BRANCHES: OpSpec = OpSpec {
    name: "draw_branches",
    family: "growth",
    kind: OpKind::Material,
    doc: "Draws grown lines (from tree, roots, vine, veins, rivers, lightning, frost, cracks, aggregate, lsystem \
          or colonize) as tapered strokes with round joins, optionally with leaves and blossoms at the tips.",
    params: &[
        ParamSpec::new("lines", ParamKind::Any, DefaultValue::Required)
            .doc("A list of (n, 3) arrays of x, y and width, or (n, 2) arrays drawn at width."),
        ParamSpec::color("color", "#2b2118").doc("Branch color."),
        ParamSpec::float("thickness", 1.0).range(0.0, 100.0).sweep(0.3, 3.0).doc("Multiplies every width."),
        ParamSpec::length("width", 2.0).range(0.0, 1e6).doc("Width for lines without a width column."),
        ParamSpec::float("leaves", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Share of the tips that carry a leaf (or a small cluster of leaves), 0..1. Tips that end in a point (width 0, such as tendrils) carry none."),
        ParamSpec::length("leaf_size", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Leaf length. Default: about 12 times a typical tip width."),
        ParamSpec::color("leaf_color", "#4f7a3a").doc("Leaf color; each leaf varies a little around it."),
        ParamSpec::choice("leaf_shape", &["pointed", "round", "narrow", "heart"], "pointed").doc("Leaf outline."),
        ParamSpec::float("blossoms", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Share of the tips that carry a five-petal blossom, 0..1."),
        ParamSpec::length("blossom_size", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Blossom diameter. Default: 0.8 times the leaf size."),
        ParamSpec::color("blossom_color", "#f2b8c6").doc("Petal color."),
        ParamSpec::color("blossom_center", "#e9b949").doc("Center color."),
        ParamSpec::float("variety", 0.35)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much leaf and blossom size, angle and color vary."),
        ParamSpec::seed("seed"),
    ],
    run: draw_op,
};

fn poly(pts: &[[f64; 2]]) -> Polyline {
    Polyline::from_points(pts.iter().map(|p| Point::new(p[0], p[1])).collect(), true)
}

/// Shifts a color's lightness and warmth a little.
fn vary(c: Color, a: f64, b: f64, amount: f64) -> Color {
    let l = 1.0 + (a - 0.5) * 0.45 * amount;
    let warm = (b - 0.5) * 0.12 * amount;
    Color {
        r: ((c.r as f64 * l) + warm).clamp(0.0, 1.0) as f32,
        g: (c.g as f64 * l).clamp(0.0, 1.0) as f32,
        b: ((c.b as f64 * l) - warm).clamp(0.0, 1.0) as f32,
        a: c.a,
    }
}

/// A leaf outline of the given shape from `base` along `dir` (unit), `len` long.
pub fn leaf(base: [f64; 2], dir: [f64; 2], len: f64, shape: &str) -> Vec<[f64; 2]> {
    let tip = [base[0] + dir[0] * len, base[1] + dir[1] * len];
    match shape {
        "round" => leaf_outline(base, tip, len * 0.72, 18),
        "narrow" => leaf_outline(base, tip, len * 0.24, 14),
        "heart" => {
            let (nx, ny) = (-dir[1], dir[0]);
            let n = 40;
            (0..n)
                .map(|k| {
                    let a = TAU * k as f64 / n as f64;
                    // Two lobes at the stem, a point at the far end.
                    let x = 16.0 * a.sin().powi(3);
                    let y = 13.0 * a.cos() - 5.0 * (2.0 * a).cos() - 2.0 * (3.0 * a).cos() - (4.0 * a).cos();
                    let (u, v) = ((12.0 - y) / 29.0 * len, x / 34.0 * len);
                    [base[0] + dir[0] * u + nx * v, base[1] + dir[1] * u + ny * v]
                })
                .collect()
        }
        _ => leaf_outline(base, tip, len * 0.42, 16),
    }
}

fn blossom(c: [f64; 2], r: f64, turn: f64) -> Vec<Vec<[f64; 2]>> {
    (0..5)
        .map(|k| {
            let a = turn + TAU * k as f64 / 5.0;
            let (dx, dy) = (a.cos(), a.sin());
            let base = [c[0] + dx * r * 0.08, c[1] + dy * r * 0.08];
            leaf_outline(base, [c[0] + dx * r, c[1] + dy * r], r * 0.78, 12)
        })
        .collect()
}

fn draw_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let scale = p.f("thickness");
    let lines = parse_wlines(p.get("lines"), p.f("width"), "draw_branches: lines")?;
    let seed = p.seed("seed");
    let variety = p.f("variety");
    let layer = ctx.layer()?;
    let style = StrokeStyle { cap: Cap::Round, join: Join::Round, ..Default::default() };
    let mut strokes: Vec<(Polyline, Vec<f64>)> = Vec::with_capacity(lines.len());
    let mut tip_widths: Vec<f64> = Vec::new();
    for l in &lines {
        if l.len() < 2 {
            continue;
        }
        let pts: Vec<Point> = l.iter().map(|q| Point::new(q[0], q[1])).collect();
        let radii: Vec<f64> = l.iter().map(|q| (q[2] * scale * 0.5).max(0.0)).collect();
        let tip = l.last().map(|q| q[2] * scale).unwrap_or(0.0);
        if tip > 0.0 {
            tip_widths.push(tip);
        }
        strokes.push((Polyline::from_points(pts, false), radii));
    }
    doodla_vector::stroke_with_radii(layer, &strokes, &Paint::solid(p.color("color")), &style, Affine::IDENTITY);

    let leaves = p.f("leaves");
    let blossoms = p.f("blossoms");
    if leaves <= 0.0 && blossoms <= 0.0 {
        return Ok(Value::None);
    }
    let base_size = if p.is_set("leaf_size") {
        p.f("leaf_size")
    } else if !tip_widths.is_empty() {
        tip_widths.sort_by(f64::total_cmp);
        (tip_widths[tip_widths.len() / 2] * 12.0).max(6.0 / layer.density)
    } else {
        10.0
    };
    let bsize = if p.is_set("blossom_size") { p.f("blossom_size") } else { base_size * 0.8 };
    let shape = p.s("leaf_shape").to_string();
    let leaf_color = p.color("leaf_color");
    let (bc, cc) = (p.color("blossom_color"), p.color("blossom_center"));
    // Each tip decides by its own hash, so adding lines does not reshuffle the rest.
    let mut leaf_fills: Vec<(Vec<Polyline>, Color)> = Vec::new();
    let mut ribs: Vec<(Polyline, Vec<f64>)> = Vec::new();
    let mut flowers: Vec<(Vec<Polyline>, [f64; 2], f64, Color)> = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        if l.len() < 2 {
            continue;
        }
        let e = l[l.len() - 1];
        if e[2] <= 0.0 {
            // Lines that end in a point (tendrils, sparks) carry nothing.
            continue;
        }
        let q = l[l.len() - 2];
        let (dx, dy) = (e[0] - q[0], e[1] - q[1]);
        let m = (dx * dx + dy * dy).sqrt().max(1e-12);
        let dir = [dx / m, dy / m];
        let h = hash2(seed, i as i64, 7);
        let roll = |k: u32| unit_f64(h.rotate_left(k * 11));
        if roll(0) < leaves {
            // One to three leaves fanning out from the tip.
            let count = 1 + (roll(1) * 2.99 * variety.max(0.34)) as usize;
            let mut fills = Vec::new();
            for k in 0..count {
                let spread = if count == 1 { 0.0 } else { (k as f64 / (count - 1) as f64 - 0.5) * 1.6 };
                let turn = spread + (roll(2 + k as u32) - 0.5) * 0.9 * variety;
                let (s, c) = turn.sin_cos();
                let d = [dir[0] * c - dir[1] * s, dir[0] * s + dir[1] * c];
                let len = base_size * (1.0 + (roll(5 + k as u32) - 0.5) * 0.6 * variety);
                let base = [e[0], e[1]];
                fills.push(poly(&leaf(base, d, len, &shape)));
                let tip = [base[0] + d[0] * len * 0.85, base[1] + d[1] * len * 0.85];
                ribs.push((
                    Polyline::from_points(vec![Point::new(base[0], base[1]), Point::new(tip[0], tip[1])], false),
                    vec![len * 0.035, len * 0.008],
                ));
            }
            leaf_fills.push((fills, vary(leaf_color, roll(8), roll(9), variety)));
        }
        if roll(10) < blossoms {
            let r = bsize * 0.5 * (1.0 + (roll(11) - 0.5) * 0.5 * variety);
            let c = [e[0] + dir[0] * r * 0.3, e[1] + dir[1] * r * 0.3];
            let petals = blossom(c, r, roll(12) * TAU / 5.0).iter().map(|p| poly(p)).collect();
            flowers.push((petals, c, r, vary(bc, roll(13), 0.5, variety * 0.6)));
        }
    }
    for (fills, col) in &leaf_fills {
        doodla_vector::fill_polylines(layer, fills, &Paint::solid(*col), Affine::IDENTITY, FillRule::NonZero);
    }
    if !ribs.is_empty() {
        let mut paint = Paint::solid(vary(leaf_color, 0.1, 0.5, 1.0));
        paint.opacity = 0.55;
        doodla_vector::stroke_with_radii(layer, &ribs, &paint, &style, Affine::IDENTITY);
    }
    for (petals, c, r, col) in &flowers {
        doodla_vector::fill_polylines(layer, petals, &Paint::solid(*col), Affine::IDENTITY, FillRule::NonZero);
        let n = 16;
        let dot: Vec<[f64; 2]> = (0..n)
            .map(|k| {
                let a = TAU * k as f64 / n as f64;
                [c[0] + a.cos() * r * 0.22, c[1] + a.sin() * r * 0.22]
            })
            .collect();
        doodla_vector::fill_polylines(layer, &[poly(&dot)], &Paint::solid(cc), Affine::IDENTITY, FillRule::NonZero);
    }
    Ok(Value::None)
}

/// The outline of one leaf, for drawing leaves of your own.
pub const LEAF_OUTLINE: OpSpec = OpSpec {
    name: "leaf_outline",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "The outline of a leaf from its stem end to its tip, as an (n, 2) polygon: the same shapes \
          draw_branches puts at the tips, and the blade veins() fills.",
    params: &[
        ParamSpec::new("base", ParamKind::Any, DefaultValue::Required).doc("(x, y) where the stem meets the leaf."),
        ParamSpec::new("tip", ParamKind::Any, DefaultValue::Required).doc("(x, y) of the leaf's tip."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Blade width. Default: by shape."),
        ParamSpec::choice("shape", &["pointed", "round", "narrow", "heart"], "pointed").doc("Leaf outline."),
    ],
    run: leaf_outline_op,
};

fn leaf_outline_op(_: &mut OpCtx, p: &Params) -> Result<Value> {
    let base = crate::region::point(p.get("base"), "leaf_outline: base")?;
    let tip = crate::region::point(p.get("tip"), "leaf_outline: tip")?;
    let (dx, dy) = (tip[0] - base[0], tip[1] - base[1]);
    let len = (dx * dx + dy * dy).sqrt();
    if len <= 0.0 {
        return Err(Error::value("leaf_outline: base and tip must differ"));
    }
    let dir = [dx / len, dy / len];
    let pts =
        if p.is_set("width") { leaf_outline(base, tip, p.f("width"), 24) } else { leaf(base, dir, len, p.s("shape")) };
    Ok(doodla_fields::util::line_value(&pts))
}
