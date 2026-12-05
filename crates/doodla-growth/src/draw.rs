//! Drawing grown lines: tapered strokes (with optional intensity falloff),
//! botanical leaves with two-tone shading and veins, and varied blossoms.

use crate::colonize::leaf_outline;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, unit_f64};
use doodla_core::{Color, Error, Layer, Result};
use doodla_vector::{Affine, Cap, FillRule, Join, Paint, Point, Polyline, StrokeStyle};
use std::f64::consts::{PI, TAU};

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

/// Supported leaf shapes for `draw_branches` and `leaf_outline`.
pub const LEAF_SHAPES: &[&str] = &["pointed", "round", "narrow", "heart", "ivy", "olive", "eucalyptus", "fern"];

/// Supported blossom shapes for `draw_branches`.
pub const BLOSSOM_SHAPES: &[&str] = &["wild", "rose", "daisy", "berry"];

/// The draw op.
pub const DRAW_BRANCHES: OpSpec = OpSpec {
    name: "draw_branches",
    family: "growth",
    kind: OpKind::Material,
    doc: "Draws grown lines (from tree, roots, vine, wreath, garland, veins, rivers, lightning, frost, cracks, \
          aggregate, lsystem or colonize) as tapered strokes with round joins, optionally with shaded veined \
          leaves and varied blossoms at the tips.",
    params: &[
        ParamSpec::new("lines", ParamKind::Any, DefaultValue::Required)
            .placed()
            .doc("A list of (n, 3) arrays of x, y and width, or (n, 2) arrays drawn at width."),
        ParamSpec::color("color", "#2b2118").doc("Branch color."),
        ParamSpec::color("tip_color", "#2b2118")
            .optional()
            .doc("Optional color at the thinnest tips; when set, branches blend smoothly in OKLab from color (thickest) to tip_color (thinnest)."),
        ParamSpec::float("thickness", 1.0).range(0.0, 100.0).sweep(0.3, 3.0).doc("Multiplies every width."),
        ParamSpec::length("width", 2.0).range(0.0, 1e6).doc("Width for lines without a width column."),
        ParamSpec::float("fade", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much thinner branches fade toward transparent (0 even opacity, 1 strong falloff for lightning and frost)."),
        ParamSpec::float("leaves", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Share of the tips that carry a leaf (or a small cluster of leaves), 0..1. Tips that end in a point (width 0, such as tendrils) carry none."),
        ParamSpec::length("leaf_size", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Leaf length. Default: about 12 times a typical tip width."),
        ParamSpec::color("leaf_color", "#4f7a3a").doc("Leaf color; each leaf varies a little around it."),
        ParamSpec::choice("leaf_shape", LEAF_SHAPES, "pointed")
            .doc("Leaf outline: pointed, round, narrow, heart, ivy, olive, eucalyptus or fern."),
        ParamSpec::float("blossoms", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Share of the tips that carry a blossom or berry cluster, 0..1."),
        ParamSpec::length("blossom_size", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Blossom diameter. Default: 0.8 times the leaf size."),
        ParamSpec::color("blossom_color", "#f2b8c6").doc("Petal or berry color."),
        ParamSpec::color("blossom_center", "#e9b949").doc("Blossom center or stamen color."),
        ParamSpec::choice("blossom_shape", BLOSSOM_SHAPES, "wild")
            .doc("Blossom style: wild (five petals), rose (layered whorls), daisy (slender rays) or berry (cluster)."),
        ParamSpec::float("variety", 0.35)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much leaf and blossom size, angle and color vary."),
        ParamSpec::seed("seed"),
        ParamSpec::length("tip_width", 0.0).optional().range(0.0, 1e6).doc(
            "Typical tip width of the whole structure, which sets the default leaf size. Lines from the growth \
             generators carry the fully grown structure's, so leaves keep one size as t grows. Default: the \
             median width where the lines end.",
        ),
    ],
    run: draw_op,
};

fn poly(pts: &[[f64; 2]]) -> Polyline {
    Polyline::from_points(pts.iter().map(|p| Point::new(p[0], p[1])).collect(), true)
}

/// Shifts a color's lightness and warmth a little.
fn vary(c: Color, a: f64, b: f64, amount: f64) -> Color {
    let l = 1.0 + (a - 0.5) * 0.45 * amount;
    let warm = (b - 0.5) * 0.14 * amount;
    Color {
        r: ((c.r as f64 * l) + warm).clamp(0.0, 1.0) as f32,
        g: ((c.g as f64 * l) + warm * 0.35).clamp(0.0, 1.0) as f32,
        b: ((c.b as f64 * l) - warm * 0.8).clamp(0.0, 1.0) as f32,
        a: c.a,
    }
}

/// Shifts lightness (`dl`) and coolness/warmth (`dw`, positive warmer, negative cooler).
fn shift_tone(c: Color, dl: f64, dw: f64) -> Color {
    let scale = (1.0 + dl).max(0.0);
    let lift = if dl > 0.0 { dl * 0.28 } else { 0.0 };
    Color {
        r: (c.r as f64 * scale + lift + dw).clamp(0.0, 1.0) as f32,
        g: (c.g as f64 * scale + lift + dw * 0.3).clamp(0.0, 1.0) as f32,
        b: (c.b as f64 * scale + lift - dw * 0.9).clamp(0.0, 1.0) as f32,
        a: c.a,
    }
}

/// Blends two colors (`t = 0` -> `a`, `t = 1` -> `b`).
fn mix_color(a: Color, b: Color, t: f64) -> Color {
    let t = t.clamp(0.0, 1.0);
    let s = 1.0 - t;
    Color {
        r: (a.r as f64 * s + b.r as f64 * t) as f32,
        g: (a.g as f64 * s + b.g as f64 * t) as f32,
        b: (a.b as f64 * s + b.b as f64 * t) as f32,
        a: (a.a as f64 * s + b.a as f64 * t) as f32,
    }
}

/// Perceived luminance of a color in 0..1.
fn luma(c: Color) -> f64 {
    0.299 * c.r as f64 + 0.587 * c.g as f64 + 0.114 * c.b as f64
}

/// Maps local `(u, v)` leaf coordinates (normalized to `len`) onto a gently curving blade.
#[inline]
fn map_leaf_pt(base: [f64; 2], dir: [f64; 2], len: f64, bend: f64, u: f64, v: f64) -> [f64; 2] {
    let nx = -dir[1];
    let ny = dir[0];
    let curve = bend * u * u.abs();
    let along = u * len;
    let across = (v + curve) * len;
    [base[0] + dir[0] * along + nx * across, base[1] + dir[1] * along + ny * across]
}

/// Half-blade profile `(u, v)` from base (`0`) to tip (`1`) for one side (`v >= 0`).
fn half_profile(shape: &str) -> Vec<[f64; 2]> {
    match shape {
        "round" => {
            let n = 18;
            (0..=n)
                .map(|k| {
                    let s = k as f64 / n as f64;
                    let v = 0.36 * (PI * s.powf(0.8)).sin().powf(0.85) * (1.0 - 0.15 * s);
                    [s, v]
                })
                .collect()
        }
        "narrow" => {
            let n = 14;
            (0..=n)
                .map(|k| {
                    let s = k as f64 / n as f64;
                    let v = 0.12 * (PI * s.powf(0.8)).sin().powf(0.85) * (1.0 - 0.15 * s);
                    [s, v]
                })
                .collect()
        }
        "olive" => {
            // Slender lanceolate olive leaf: tapered petiole base, widest just past center.
            let n = 16;
            (0..=n)
                .map(|k| {
                    let s = k as f64 / n as f64;
                    let v = 0.145 * (PI * s.powf(0.92)).sin().powf(0.88) * (0.90 + 0.18 * s);
                    [s, v]
                })
                .collect()
        }
        "eucalyptus" => {
            // Silver-dollar eucalyptus: broad rounded disc with a subtle cordate notch at base.
            let n = 22;
            (0..=n)
                .map(|k| {
                    let t = k as f64 / n as f64;
                    let a = PI * t;
                    let notch = -0.075 * (1.0 - t).powi(3) * a.sin();
                    let u = 0.50 * (1.0 - a.cos()) + notch;
                    let v = 0.45 * a.sin().powf(0.82) * (0.90 + 0.20 * t - 0.12 * t * t);
                    [u, v]
                })
                .collect()
        }
        "heart" => {
            let n = 20;
            (0..=n)
                .map(|k| {
                    let a = PI * k as f64 / n as f64;
                    let x = 16.0 * a.sin().powi(3);
                    let y = 13.0 * a.cos() - 5.0 * (2.0 * a).cos() - 2.0 * (3.0 * a).cos() - (4.0 * a).cos();
                    [(12.0 - y) / 29.0, x / 34.0]
                })
                .collect()
        }
        "ivy" => {
            // Classic 5-lobed English ivy: cordate base, basal lobes, prominent lateral lobes, pointed apex.
            let pts: &[([f64; 2], bool)] = &[
                ([0.00, 0.00], false),
                ([-0.12, 0.21], false),
                ([0.04, 0.40], true),  // basal lobe tip
                ([0.18, 0.26], false), // lower sinus
                ([0.39, 0.62], true),  // main lateral lobe tip
                ([0.55, 0.26], false), // upper sinus
                ([0.75, 0.25], false), // terminal shoulder
                ([1.00, 0.00], true),  // pointed apex
            ];
            let mut out = Vec::with_capacity(32);
            out.push(pts[0].0);
            for i in 0..pts.len() - 1 {
                let p0 = pts[i.saturating_sub(1)].0;
                let p1 = pts[i].0;
                let p2 = pts[i + 1].0;
                let p3 = pts[(i + 2).min(pts.len() - 1)].0;
                // Keep lobe tips crisp by tightening tangent tension at sharp vertices.
                let t1 = if pts[i].1 { 0.12 } else { 0.36 };
                let t2 = if pts[i + 1].1 { 0.12 } else { 0.36 };
                let m1 = [(p2[0] - p0[0]) * t1, (p2[1] - p0[1]) * t1];
                let m2 = [(p3[0] - p1[0]) * t2, (p3[1] - p1[1]) * t2];
                let steps = 4;
                for s in 1..=steps {
                    let t = s as f64 / steps as f64;
                    let t2q = t * t;
                    let t3q = t2q * t;
                    let h00 = 2.0 * t3q - 3.0 * t2q + 1.0;
                    let h10 = t3q - 2.0 * t2q + t;
                    let h01 = -2.0 * t3q + 3.0 * t2q;
                    let h11 = t3q - t2q;
                    out.push([
                        h00 * p1[0] + h10 * m1[0] + h01 * p2[0] + h11 * m2[0],
                        (h00 * p1[1] + h10 * m1[1] + h01 * p2[1] + h11 * m2[1]).max(0.0),
                    ]);
                }
            }
            out
        }
        "fern" => {
            // Scalloped pinnate silhouette for single-polygon `leaf_outline(shape="fern")`.
            let lobes = 7;
            let mut out = Vec::with_capacity(lobes * 4 + 2);
            out.push([0.0, 0.0]);
            for k in 0..lobes {
                let s0 = (k as f64 + 0.05) / (lobes as f64 + 0.4);
                let s_mid = (k as f64 + 0.52) / (lobes as f64 + 0.4);
                let s1 = (k as f64 + 0.92) / (lobes as f64 + 0.4);
                let env = (PI * s_mid.powf(0.75)).sin().powf(0.75);
                let w_lobe = 0.34 * env;
                let w_sinus = 0.06 * env;
                out.push([s0, w_sinus]);
                out.push([s_mid - 0.02, w_lobe * 0.72]);
                out.push([s_mid + 0.04, w_lobe]);
                out.push([s1, w_sinus]);
            }
            out.push([1.0, 0.0]);
            out
        }
        _ => {
            // Classic pointed ovate-lanceolate leaf.
            let n = 16;
            (0..=n)
                .map(|k| {
                    let s = k as f64 / n as f64;
                    let v = 0.21 * (PI * s.powf(0.8)).sin().powf(0.85) * (1.0 - 0.15 * s);
                    [s, v]
                })
                .collect()
        }
    }
}

/// Builds the full curved polygon and the shaded half-blade polygon for a simple leaf.
fn leaf_polygons(
    base: [f64; 2],
    dir: [f64; 2],
    len: f64,
    bend: f64,
    shape: &str,
    shade_side: f64,
) -> (Vec<[f64; 2]>, Vec<[f64; 2]>) {
    let hp = half_profile(shape);
    let mut full = Vec::with_capacity(hp.len() * 2);
    for &[u, v] in &hp {
        full.push(map_leaf_pt(base, dir, len, bend, u, v));
    }
    for &[u, v] in hp.iter().rev().skip(1) {
        if v > 1e-6 || u > 1e-6 {
            full.push(map_leaf_pt(base, dir, len, bend, u, -v));
        }
    }

    // Shaded half: curved spine from base to tip, then back along the shaded edge.
    let spine_n = 8;
    let mut shaded = Vec::with_capacity(spine_n + hp.len() + 1);
    for k in 0..=spine_n {
        let s = k as f64 / spine_n as f64;
        shaded.push(map_leaf_pt(base, dir, len, bend, s, 0.0));
    }
    for &[u, v] in hp.iter().rev().skip(1) {
        shaded.push(map_leaf_pt(base, dir, len, bend, u, shade_side * v));
    }
    (full, shaded)
}

/// A leaf outline of the given shape from `base` along `dir` (unit), `len` long.
pub fn leaf(base: [f64; 2], dir: [f64; 2], len: f64, shape: &str) -> Vec<[f64; 2]> {
    let (full, _) = leaf_polygons(base, dir, len, 0.0, shape, 1.0);
    full
}

/// Builds curved central midrib and delicate lateral/palmate vein strokes for one leaf.
fn leaf_veins(base: [f64; 2], dir: [f64; 2], len: f64, bend: f64, shape: &str) -> Vec<(Polyline, Vec<f64>)> {
    let mut out = Vec::with_capacity(9);
    // Curved midrib tapering cleanly from stem base to ~88% of blade length.
    let m_steps = 6;
    let max_u = match shape {
        "eucalyptus" => 0.80,
        "ivy" => 0.90,
        _ => 0.88,
    };
    let mut m_pts = Vec::with_capacity(m_steps + 1);
    let mut m_rad = Vec::with_capacity(m_steps + 1);
    for k in 0..=m_steps {
        let f = k as f64 / m_steps as f64;
        let q = map_leaf_pt(base, dir, len, bend, f * max_u, 0.0);
        m_pts.push(Point::new(q[0], q[1]));
        m_rad.push(len * (0.028 * (1.0 - 0.78 * f)));
    }
    out.push((Polyline::from_points(m_pts, false), m_rad));

    let add_vein = |out: &mut Vec<(Polyline, Vec<f64>)>, pts_uv: &[[f64; 2]], r0: f64, r1: f64| {
        let n = pts_uv.len();
        let pts: Vec<Point> = pts_uv
            .iter()
            .map(|&[u, v]| {
                let q = map_leaf_pt(base, dir, len, bend, u, v);
                Point::new(q[0], q[1])
            })
            .collect();
        let rad: Vec<f64> = (0..n)
            .map(|k| {
                let f = k as f64 / (n - 1).max(1) as f64;
                r0 * (1.0 - f) + r1 * f
            })
            .collect();
        out.push((Polyline::from_points(pts, false), rad));
    };

    match shape {
        "ivy" => {
            // Palmate venation radiating from the base into the lateral and basal lobes.
            for side in [1.0, -1.0] {
                add_vein(&mut out, &[[0.04, 0.0], [0.22, 0.24 * side], [0.39, 0.48 * side]], len * 0.020, len * 0.005);
                add_vein(&mut out, &[[0.03, 0.0], [0.05, 0.26 * side]], len * 0.014, len * 0.004);
            }
        }
        "olive" | "narrow" => {
            // Slender leaves show a clean prominent midrib without cluttered lateral veins.
        }
        "eucalyptus" => {
            for &(u0, u1, v1) in &[(0.22, 0.42, 0.31), (0.46, 0.66, 0.30)] {
                for side in [1.0, -1.0] {
                    add_vein(
                        &mut out,
                        &[[u0, 0.0], [(u0 + u1) * 0.5, v1 * 0.58 * side], [u1, v1 * side]],
                        len * 0.012,
                        len * 0.004,
                    );
                }
            }
        }
        "heart" => {
            for &(u0, u1, v1) in &[(0.18, 0.36, 0.30), (0.42, 0.62, 0.23), (0.64, 0.78, 0.12)] {
                for side in [1.0, -1.0] {
                    add_vein(
                        &mut out,
                        &[[u0, 0.0], [(u0 + u1) * 0.5, v1 * 0.55 * side], [u1, v1 * side]],
                        len * 0.013,
                        len * 0.004,
                    );
                }
            }
        }
        "round" => {
            for &(u0, u1, v1) in &[(0.20, 0.42, 0.24), (0.44, 0.66, 0.23), (0.66, 0.82, 0.13)] {
                for side in [1.0, -1.0] {
                    add_vein(
                        &mut out,
                        &[[u0, 0.0], [(u0 + u1) * 0.5, v1 * 0.55 * side], [u1, v1 * side]],
                        len * 0.013,
                        len * 0.004,
                    );
                }
            }
        }
        _ => {
            // Pointed leaf: three delicate pairs of forward-arching lateral veins.
            for &(u0, u1, v1) in &[(0.20, 0.44, 0.145), (0.44, 0.66, 0.135), (0.66, 0.82, 0.075)] {
                for side in [1.0, -1.0] {
                    add_vein(
                        &mut out,
                        &[[u0, 0.0], [(u0 + u1) * 0.5, v1 * 0.55 * side], [u1, v1 * side]],
                        len * 0.012,
                        len * 0.004,
                    );
                }
            }
        }
    }
    out
}

/// Renders one compound pinnate fern frondlet (curved rachis + paired tapering two-tone pinnae).
fn draw_fern_leaf(
    layer: &mut Layer,
    base: [f64; 2],
    dir: [f64; 2],
    len: f64,
    bend: f64,
    col: Color,
    style: &StrokeStyle,
) {
    let light = [-0.58, -0.81];
    let nx = -dir[1];
    let ny = dir[0];
    let shade_side = if nx * light[0] + ny * light[1] >= 0.0 { -1.0 } else { 1.0 };
    let lit_col = shift_tone(col, 0.07, 0.02);
    let shade_col = shift_tone(col, -0.14, -0.02);

    let pairs = 7usize;
    let mut lit_polys = Vec::with_capacity(pairs + 1);
    let mut shade_polys = Vec::with_capacity(pairs);
    for k in 0..pairs {
        let s = (k as f64 + 0.65) / (pairs as f64 + 0.85);
        let attach = map_leaf_pt(base, dir, len, bend, s, 0.0);
        // Local spine tangent for forward-swept pinnae.
        let tx = dir[0] + nx * (2.0 * bend * s);
        let ty = dir[1] + ny * (2.0 * bend * s);
        let tm = (tx * tx + ty * ty).sqrt().max(1e-12);
        let t = [tx / tm, ty / tm];
        let env = (PI * s.powf(0.72)).sin().powf(0.70);
        let p_len = len * 0.36 * env.max(0.18);
        for side in [1.0, -1.0] {
            let a = side * (0.98 - 0.25 * s);
            let (sa, ca) = a.sin_cos();
            let pd = [t[0] * ca - t[1] * sa, t[0] * sa + t[1] * ca];
            let p_tip = [attach[0] + pd[0] * p_len, attach[1] + pd[1] * p_len];
            let blade = poly(&leaf_outline(attach, p_tip, p_len * 0.34, 8));
            if (side * shade_side) > 0.0 {
                shade_polys.push(blade);
            } else {
                lit_polys.push(blade);
            }
        }
    }
    // Terminal tip leaflet.
    let tip_base = map_leaf_pt(base, dir, len, bend, 0.86, 0.0);
    let tip_end = map_leaf_pt(base, dir, len, bend, 1.04, 0.0);
    lit_polys.push(poly(&leaf_outline(tip_base, tip_end, len * 0.09, 8)));

    doodla_vector::fill_polylines(layer, &shade_polys, &Paint::solid(shade_col), Affine::IDENTITY, FillRule::NonZero);
    doodla_vector::fill_polylines(layer, &lit_polys, &Paint::solid(lit_col), Affine::IDENTITY, FillRule::NonZero);

    // Graceful tapering rachis along the frond center.
    let steps = 7;
    let mut r_pts = Vec::with_capacity(steps + 1);
    let mut r_rad = Vec::with_capacity(steps + 1);
    for k in 0..=steps {
        let f = k as f64 / steps as f64;
        let q = map_leaf_pt(base, dir, len, bend, f * 0.94, 0.0);
        r_pts.push(Point::new(q[0], q[1]));
        r_rad.push(len * (0.022 * (1.0 - 0.8 * f)));
    }
    let stem_col = shift_tone(col, -0.22, 0.02);
    let mut paint = Paint::solid(stem_col);
    paint.opacity = 0.85;
    doodla_vector::stroke_with_radii(
        layer,
        &[(Polyline::from_points(r_pts, false), r_rad)],
        &paint,
        style,
        Affine::IDENTITY,
    );
}

/// Renders one simple leaf atomically: sunlit blade -> shaded half -> midrib & veins.
fn draw_simple_leaf(
    layer: &mut Layer,
    base: [f64; 2],
    dir: [f64; 2],
    len: f64,
    bend: f64,
    shape: &str,
    col: Color,
    style: &StrokeStyle,
) {
    // Consistent soft top-left studio lighting.
    let light = [-0.58, -0.81];
    let nx = -dir[1];
    let ny = dir[0];
    let shade_side = if nx * light[0] + ny * light[1] >= 0.0 { -1.0 } else { 1.0 };

    let (full, shaded) = leaf_polygons(base, dir, len, bend, shape, shade_side);
    let (lit_col, shade_col) = match shape {
        "olive" | "eucalyptus" => (shift_tone(col, 0.09, -0.02), shift_tone(col, -0.15, -0.03)),
        _ => (shift_tone(col, 0.06, 0.025), shift_tone(col, -0.14, -0.025)),
    };

    doodla_vector::fill_polylines(layer, &[poly(&full)], &Paint::solid(lit_col), Affine::IDENTITY, FillRule::NonZero);
    doodla_vector::fill_polylines(
        layer,
        &[poly(&shaded)],
        &Paint::solid(shade_col),
        Affine::IDENTITY,
        FillRule::NonZero,
    );

    let veins = leaf_veins(base, dir, len, bend, shape);
    if !veins.is_empty() {
        let dark_blade = luma(col) < 0.44;
        let vein_col = match shape {
            "olive" | "eucalyptus" => shift_tone(col, 0.24, -0.01),
            _ if dark_blade => shift_tone(col, 0.20, 0.02),
            _ => shift_tone(col, -0.24, -0.01),
        };
        let mut mid_paint = Paint::solid(vein_col);
        mid_paint.opacity = 0.56;
        doodla_vector::stroke_with_radii(layer, &veins[..1], &mid_paint, style, Affine::IDENTITY);
        if veins.len() > 1 {
            let mut lat_paint = Paint::solid(vein_col);
            lat_paint.opacity = 0.32;
            doodla_vector::stroke_with_radii(layer, &veins[1..], &lat_paint, style, Affine::IDENTITY);
        }
    }
}

/// A circle polygon helper for blossom centers, berries, and stamens.
fn circle_poly(c: [f64; 2], r: f64, n: usize) -> Polyline {
    let pts: Vec<[f64; 2]> = (0..n)
        .map(|k| {
            let a = TAU * k as f64 / n as f64;
            [c[0] + a.cos() * r, c[1] + a.sin() * r]
        })
        .collect();
    poly(&pts)
}

/// Cupped petal outline (broader near apex, rounded tip, narrow base).
fn cupped_petal(base: [f64; 2], dir: [f64; 2], len: f64, width: f64, n: usize) -> Polyline {
    let nx = -dir[1];
    let ny = dir[0];
    let mut pts = Vec::with_capacity(2 * n);
    for side in [1.0, -1.0] {
        for k in 0..n {
            let s = if side > 0.0 { k as f64 / n as f64 } else { 1.0 - k as f64 / n as f64 };
            // Broad obovate shape: swells toward 65% along the petal, softly rounded tip.
            let half = 0.5 * width * (PI * s.powf(0.62)).sin().powf(0.72) * (0.75 + 0.35 * s);
            pts.push([base[0] + dir[0] * len * s + nx * half * side, base[1] + dir[1] * len * s + ny * half * side]);
        }
    }
    poly(&pts)
}

/// Rounded garden-rose petal (broad softly domed outer rim, cupped base).
fn rose_petal(base: [f64; 2], dir: [f64; 2], len: f64, width: f64, n: usize) -> Polyline {
    let nx = -dir[1];
    let ny = dir[0];
    let mut pts = Vec::with_capacity(2 * n);
    for side in [1.0, -1.0] {
        for k in 0..n {
            let s = if side > 0.0 { k as f64 / n as f64 } else { 1.0 - k as f64 / n as f64 };
            // Full rounded fan petal: wide domed outer edge, softly pinched base.
            let half = 0.5 * width * (PI * s.powf(0.48)).sin().powf(0.55) * (0.65 + 0.48 * s);
            pts.push([base[0] + dir[0] * len * s + nx * half * side, base[1] + dir[1] * len * s + ny * half * side]);
        }
    }
    poly(&pts)
}

/// Renders one blossom of the chosen botanical style (`wild`, `rose`, `daisy`, `berry`).
fn draw_blossom(
    layer: &mut Layer,
    anchor: [f64; 2],
    dir: [f64; 2],
    r: f64,
    bc: Color,
    cc: Color,
    shape: &str,
    variety: f64,
    h: u64,
    stem_col: Color,
    style: &StrokeStyle,
) {
    let roll = |k: u32| unit_f64(h.rotate_left(k * 13 + 5));
    let turn = roll(0) * TAU;

    match shape {
        "rose" => {
            let c = [anchor[0] + dir[0] * r * 0.25, anchor[1] + dir[1] * r * 0.25];
            // Soft outer backing cup so no harsh gaps appear between overlapping petals.
            doodla_vector::fill_polylines(
                layer,
                &[circle_poly(c, r * 0.84, 18)],
                &Paint::solid(shift_tone(bc, -0.18, 0.02)),
                Affine::IDENTITY,
                FillRule::NonZero,
            );
            // Three lush concentric whorls of broad rounded garden-rose petals.
            let whorls: &[(usize, f64, f64, f64, f64)] = &[
                (6, 1.02, 1.24, -0.04, 0.00), // outer broad petals
                (5, 0.74, 1.18, 0.07, 0.55),  // middle sunlit whorl
                (4, 0.48, 1.08, -0.12, 0.25), // cupped inner heart petals
            ];
            for (wi, &(count, rad_scale, w_scale, dl, a_off)) in whorls.iter().enumerate() {
                let whorl_base = shift_tone(bc, dl, if wi == 2 { 0.04 } else { 0.0 });
                for k in 0..count {
                    let a = turn + a_off + TAU * k as f64 / count as f64 + (roll((wi * 7 + k + 1) as u32) - 0.5) * 0.18;
                    let (ca, sa) = (a.cos(), a.sin());
                    let p_len = r * rad_scale * (0.92 + 0.16 * roll((wi * 11 + k + 3) as u32));
                    let offset = r * 0.06 * (2 - wi) as f64;
                    let pb = [c[0] + ca * offset, c[1] + sa * offset];
                    let pcol = vary(whorl_base, roll((wi * 5 + k + 9) as u32), roll((k + 17) as u32), variety * 0.55);
                    let petal = rose_petal(pb, [ca, sa], p_len, p_len * w_scale, 10);
                    doodla_vector::fill_polylines(
                        layer,
                        &[petal],
                        &Paint::solid(pcol),
                        Affine::IDENTITY,
                        FillRule::NonZero,
                    );
                    // Delicate outer rim highlight on middle/inner petals for sculpted depth.
                    let inner_shadow = rose_petal(pb, [ca, sa], p_len * 0.52, p_len * w_scale * 0.78, 8);
                    let mut sp = Paint::solid(shift_tone(whorl_base, -0.24, 0.03));
                    sp.opacity = 0.26;
                    doodla_vector::fill_polylines(layer, &[inner_shadow], &sp, Affine::IDENTITY, FillRule::NonZero);
                }
            }
            // Swirled deep rosebud heart with warm golden stamen glint.
            let heart_col = shift_tone(bc, -0.32, 0.06);
            doodla_vector::fill_polylines(
                layer,
                &[circle_poly(c, r * 0.22, 14)],
                &Paint::solid(heart_col),
                Affine::IDENTITY,
                FillRule::NonZero,
            );
            // Tiny tight spiral ribbon inside the heart.
            let mut sp_pts = Vec::with_capacity(14);
            let mut sp_rad = Vec::with_capacity(14);
            for k in 0..14 {
                let f = k as f64 / 13.0;
                let a = turn + f * TAU * 1.35;
                let sr = r * (0.04 + 0.19 * f);
                sp_pts.push(Point::new(c[0] + a.cos() * sr, c[1] + a.sin() * sr));
                sp_rad.push(r * (0.035 * (1.0 - 0.55 * f)));
            }
            let mut rp = Paint::solid(shift_tone(bc, 0.18, 0.02));
            rp.opacity = 0.75;
            doodla_vector::stroke_with_radii(
                layer,
                &[(Polyline::from_points(sp_pts, false), sp_rad)],
                &rp,
                style,
                Affine::IDENTITY,
            );
            let mut gp = Paint::solid(cc);
            gp.opacity = 0.65;
            doodla_vector::fill_polylines(
                layer,
                &[circle_poly(c, r * 0.07, 8)],
                &gp,
                Affine::IDENTITY,
                FillRule::NonZero,
            );
        }
        "daisy" => {
            let c = [anchor[0] + dir[0] * r * 0.25, anchor[1] + dir[1] * r * 0.25];
            let rays = 11 + (roll(1) * 4.0) as usize;
            let shade_ray = shift_tone(bc, -0.10, -0.02);
            for k in 0..rays {
                let a = turn + TAU * k as f64 / rays as f64 + (roll(k as u32 + 2) - 0.5) * 0.14 * variety.max(0.3);
                let (ca, sa) = (a.cos(), a.sin());
                let p_len = r * (0.88 + 0.24 * roll(k as u32 + 19));
                let pb = [c[0] + ca * r * 0.18, c[1] + sa * r * 0.18];
                let p_tip = [c[0] + ca * p_len, c[1] + sa * p_len];
                let ray_col = if k % 2 == 0 {
                    vary(bc, roll(k as u32 + 7), 0.5, variety * 0.35)
                } else {
                    vary(shade_ray, roll(k as u32 + 7), 0.5, variety * 0.35)
                };
                let petal = poly(&leaf_outline(pb, p_tip, r * 0.28, 9));
                doodla_vector::fill_polylines(
                    layer,
                    &[petal],
                    &Paint::solid(ray_col),
                    Affine::IDENTITY,
                    FillRule::NonZero,
                );
            }
            // Domed golden disc with darker rim and sunlit stipple.
            let disc_r = r * 0.34;
            doodla_vector::fill_polylines(
                layer,
                &[circle_poly(c, disc_r, 16)],
                &Paint::solid(shift_tone(cc, -0.14, 0.03)),
                Affine::IDENTITY,
                FillRule::NonZero,
            );
            doodla_vector::fill_polylines(
                layer,
                &[circle_poly([c[0] - disc_r * 0.12, c[1] - disc_r * 0.12], disc_r * 0.78, 14)],
                &Paint::solid(shift_tone(cc, 0.08, 0.02)),
                Affine::IDENTITY,
                FillRule::NonZero,
            );
            let mut dots = Vec::with_capacity(6);
            for k in 0..6 {
                let a = turn + TAU * k as f64 / 6.0;
                dots.push(circle_poly(
                    [c[0] + a.cos() * disc_r * 0.52, c[1] + a.sin() * disc_r * 0.52],
                    disc_r * 0.14,
                    6,
                ));
            }
            let mut dp = Paint::solid(shift_tone(cc, -0.32, 0.04));
            dp.opacity = 0.65;
            doodla_vector::fill_polylines(layer, &dots, &dp, Affine::IDENTITY, FillRule::NonZero);
        }
        "berry" => {
            // Cluster of 3..6 glossy berries on delicate radiating pedicel stalks.
            let count = 3 + (roll(1) * 3.99) as usize;
            let mut pedicels = Vec::with_capacity(count);
            let mut berries: Vec<([f64; 2], f64, Color)> = Vec::with_capacity(count);
            for k in 0..count {
                let spread = if count == 1 {
                    0.0
                } else {
                    (k as f64 / (count - 1) as f64 - 0.5) * 1.9 + (roll(k as u32 + 2) - 0.5) * 0.35
                };
                let (sa, ca) = spread.sin_cos();
                let d = [dir[0] * ca - dir[1] * sa, dir[0] * sa + dir[1] * ca];
                let reach = r * (0.45 + 0.55 * roll(k as u32 + 9));
                let pos = [anchor[0] + d[0] * reach, anchor[1] + d[1] * reach];
                let br = r * (0.28 + 0.14 * roll(k as u32 + 17));
                let mid = [anchor[0] + d[0] * reach * 0.55, anchor[1] + d[1] * reach * 0.55];
                pedicels.push((
                    Polyline::from_points(
                        vec![Point::new(anchor[0], anchor[1]), Point::new(mid[0], mid[1]), Point::new(pos[0], pos[1])],
                        false,
                    ),
                    vec![r * 0.06, r * 0.045, r * 0.035],
                ));
                let col = vary(bc, roll(k as u32 + 23), roll(k as u32 + 29), variety * 0.55);
                berries.push((pos, br, col));
            }
            doodla_vector::stroke_with_radii(layer, &pedicels, &Paint::solid(stem_col), style, Affine::IDENTITY);
            // Draw back berries before front berries by deterministic y/hash order.
            berries.sort_by(|a, b| a.0[1].total_cmp(&b.0[1]));
            for (pos, br, col) in berries {
                // Shaded body.
                doodla_vector::fill_polylines(
                    layer,
                    &[circle_poly(pos, br, 14)],
                    &Paint::solid(shift_tone(col, -0.18, -0.02)),
                    Affine::IDENTITY,
                    FillRule::NonZero,
                );
                // Sunlit upper-left dome.
                let lit_c = [pos[0] - br * 0.14, pos[1] - br * 0.14];
                doodla_vector::fill_polylines(
                    layer,
                    &[circle_poly(lit_c, br * 0.80, 12)],
                    &Paint::solid(shift_tone(col, 0.06, 0.02)),
                    Affine::IDENTITY,
                    FillRule::NonZero,
                );
                // Crisp specular gleam.
                let spec_c = [pos[0] - br * 0.34, pos[1] - br * 0.34];
                let mut sp = Paint::solid(Color::rgba(1.0, 0.99, 0.97, 1.0));
                sp.opacity = 0.68;
                doodla_vector::fill_polylines(
                    layer,
                    &[circle_poly(spec_c, br * 0.24, 8)],
                    &sp,
                    Affine::IDENTITY,
                    FillRule::NonZero,
                );
                // Tiny dark calyx crown at bottom-right.
                let calyx_c = [pos[0] + br * 0.38, pos[1] + br * 0.36];
                let calyx_col = shift_tone(col, -0.55, 0.0);
                doodla_vector::fill_polylines(
                    layer,
                    &[circle_poly(calyx_c, br * 0.13, 6)],
                    &Paint::solid(calyx_col),
                    Affine::IDENTITY,
                    FillRule::NonZero,
                );
            }
        }
        _ => {
            // Wild five-petal blossom with varied cupped petals, throat tint, and stamen ring.
            let c = [anchor[0] + dir[0] * r * 0.28, anchor[1] + dir[1] * r * 0.28];
            let petals_n = 5usize;
            for k in 0..petals_n {
                let a = turn + TAU * k as f64 / petals_n as f64 + (roll(k as u32 + 1) - 0.5) * 0.22 * variety.max(0.25);
                let (ca, sa) = (a.cos(), a.sin());
                let p_len = r * (0.88 + 0.24 * roll(k as u32 + 7) * variety.max(0.35));
                let p_w = p_len * (0.72 + 0.16 * roll(k as u32 + 13));
                let pb = [c[0] + ca * r * 0.07, c[1] + sa * r * 0.07];
                let pcol = vary(bc, roll(k as u32 + 19), roll(k as u32 + 23), variety * 0.65);
                let petal = cupped_petal(pb, [ca, sa], p_len, p_w, 10);
                doodla_vector::fill_polylines(
                    layer,
                    &[petal],
                    &Paint::solid(pcol),
                    Affine::IDENTITY,
                    FillRule::NonZero,
                );
                // Subtle warm throat flush near the blossom center.
                let throat = cupped_petal(pb, [ca, sa], p_len * 0.42, p_w * 0.55, 8);
                let mut tp = Paint::solid(mix_color(shift_tone(pcol, -0.18, 0.04), cc, 0.3));
                tp.opacity = 0.32;
                doodla_vector::fill_polylines(layer, &[throat], &tp, Affine::IDENTITY, FillRule::NonZero);
            }
            // Center receptacle + ring of delicate stamens.
            let cr = r * 0.23;
            doodla_vector::fill_polylines(
                layer,
                &[circle_poly(c, cr, 14)],
                &Paint::solid(shift_tone(cc, -0.12, 0.02)),
                Affine::IDENTITY,
                FillRule::NonZero,
            );
            doodla_vector::fill_polylines(
                layer,
                &[circle_poly([c[0] - cr * 0.14, c[1] - cr * 0.14], cr * 0.72, 12)],
                &Paint::solid(shift_tone(cc, 0.14, 0.02)),
                Affine::IDENTITY,
                FillRule::NonZero,
            );
            let stamens = 7usize;
            let mut dots = Vec::with_capacity(stamens);
            for k in 0..stamens {
                let a = turn + 0.3 + TAU * k as f64 / stamens as f64;
                let sr = cr * (1.15 + 0.25 * roll(k as u32 + 31));
                dots.push(circle_poly([c[0] + a.cos() * sr, c[1] + a.sin() * sr], cr * 0.20, 6));
            }
            doodla_vector::fill_polylines(
                layer,
                &dots,
                &Paint::solid(shift_tone(cc, -0.35, 0.05)),
                Affine::IDENTITY,
                FillRule::NonZero,
            );
        }
    }
}

/// Draws tapered strokes with optional width-based opacity fade and OKLab tip color gradient.
fn stroke_branches(
    layer: &mut Layer,
    strokes: &[(Polyline, Vec<f64>)],
    color: Color,
    tip_color: Option<Color>,
    fade: f64,
    style: &StrokeStyle,
) {
    if strokes.is_empty() {
        return;
    }
    if fade <= 1e-4 && tip_color.is_none() {
        doodla_vector::stroke_with_radii(layer, strokes, &Paint::solid(color), style, Affine::IDENTITY);
        return;
    }
    let max_r = strokes.iter().flat_map(|(_, rs)| rs.iter().copied()).fold(0.0f64, f64::max).max(1e-9);
    const BUCKETS: usize = 10;
    let mut bins: Vec<Vec<(Polyline, Vec<f64>)>> = (0..BUCKETS).map(|_| Vec::new()).collect();
    for (pl, rs) in strokes {
        let pts = &pl.pts;
        if pts.len() < 2 {
            continue;
        }
        // Group consecutive segments of the same width bucket into contiguous runs.
        let mut run_pts: Vec<Point> = vec![pts[0]];
        let mut run_rs: Vec<f64> = vec![rs[0]];
        let mut cur_bin = {
            let avg = 0.5 * (rs[0] + rs[1]) / max_r;
            ((avg.clamp(0.0, 1.0) * (BUCKETS - 1) as f64).round() as usize).min(BUCKETS - 1)
        };
        for k in 0..pts.len() - 1 {
            let avg = 0.5 * (rs[k] + rs[k + 1]) / max_r;
            let b = ((avg.clamp(0.0, 1.0) * (BUCKETS - 1) as f64).round() as usize).min(BUCKETS - 1);
            if b != cur_bin {
                if run_pts.len() >= 2 {
                    bins[cur_bin].push((Polyline::from_points(run_pts, false), run_rs));
                }
                cur_bin = b;
                run_pts = vec![pts[k], pts[k + 1]];
                run_rs = vec![rs[k], rs[k + 1]];
            } else {
                run_pts.push(pts[k + 1]);
                run_rs.push(rs[k + 1]);
            }
        }
        if run_pts.len() >= 2 {
            bins[cur_bin].push((Polyline::from_points(run_pts, false), run_rs));
        }
    }
    // Paint thinnest/dimmest forks first, thickest/brightest main channel last.
    for (b, bin) in bins.iter().enumerate() {
        if bin.is_empty() {
            continue;
        }
        let f = (b as f64 + 0.5) / BUCKETS as f64;
        let c = match tip_color {
            Some(tc) => crate::fern::lerp_oklab(tc, color, f),
            None => color,
        };
        let mut paint = Paint::solid(c);
        if fade > 1e-4 {
            paint.opacity = ((1.0 - fade) + fade * f.powf(0.85)).clamp(0.05, 1.0) as f32;
        }
        doodla_vector::stroke_with_radii(layer, bin, &paint, style, Affine::IDENTITY);
    }
}

struct LeafItem {
    depth: f64,
    base: [f64; 2],
    dir: [f64; 2],
    len: f64,
    bend: f64,
    col: Color,
}

struct BlossomItem {
    depth: f64,
    anchor: [f64; 2],
    dir: [f64; 2],
    r: f64,
    col: Color,
    h: u64,
}

fn draw_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let scale = p.f("thickness");
    let lines = parse_wlines(p.get("lines"), p.f("width"), "draw_branches: lines")?;
    let seed = p.seed("seed");
    let variety = p.f("variety");
    let fade = p.f("fade");
    let branch_color = p.color("color");
    let tip_color = p.is_set("tip_color").then(|| p.color("tip_color"));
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
    stroke_branches(layer, &strokes, branch_color, tip_color, fade, &style);

    let leaves = p.f("leaves");
    let blossoms = p.f("blossoms");
    if leaves <= 0.0 && blossoms <= 0.0 {
        return Ok(Value::None);
    }
    let known_tip = p.is_set("tip_width") && p.f("tip_width") > 0.0;
    let median_tip = if known_tip {
        (p.f("tip_width") * scale).max(1e-6)
    } else if !tip_widths.is_empty() {
        tip_widths.sort_by(f64::total_cmp);
        tip_widths[tip_widths.len() / 2].max(1e-6)
    } else {
        1.0
    };
    let base_size = if p.is_set("leaf_size") {
        p.f("leaf_size")
    } else if known_tip || !tip_widths.is_empty() {
        median_tip * 13.5
    } else {
        10.0
    };
    let bsize = if p.is_set("blossom_size") { p.f("blossom_size") } else { base_size * 0.8 };
    let shape = p.s("leaf_shape").to_string();
    let bshape = p.s("blossom_shape").to_string();
    let leaf_color = p.color("leaf_color");
    let (bc, cc) = (p.color("blossom_color"), p.color("blossom_center"));

    // Each tip decides by its own hash, so adding lines does not reshuffle the rest.
    let mut leaf_items: Vec<LeafItem> = Vec::new();
    let mut blossom_items: Vec<BlossomItem> = Vec::new();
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
        // Natural size & youth modulation from local tip thickness relative to median.
        let tip_ratio = ((e[2] * scale) / median_tip).clamp(0.55, 1.45);
        let stem_size = 0.78 + 0.22 * tip_ratio;
        let youth_lift = (1.0 - tip_ratio).clamp(-0.25, 0.35) * 0.16 * variety.max(0.25);

        if roll(0) < leaves {
            // Compound fern fronds stand singly or in pairs; simple leaves fan 1..3 per node.
            let max_count = if shape == "fern" { 1.65 } else { 2.99 };
            let count = 1 + (roll(1) * max_count * variety.max(0.34)) as usize;
            let cluster_col = vary(leaf_color, roll(8), roll(9), variety);
            let cluster_col = shift_tone(cluster_col, youth_lift, youth_lift * 0.3);
            for k in 0..count {
                let spread = if count == 1 { 0.0 } else { (k as f64 / (count - 1) as f64 - 0.5) * 1.55 };
                let turn = spread + (roll(2 + k as u32) - 0.5) * 0.9 * variety;
                let (s, c) = turn.sin_cos();
                let d = [dir[0] * c - dir[1] * s, dir[0] * s + dir[1] * c];
                // Outer leaves in a fan are slightly smaller and varied in shade & bend.
                let fan_scale = if count == 3 && k != 1 { 0.86 } else { 1.0 };
                let size_var = 1.0 + (roll(5 + k as u32) - 0.5) * 0.58 * variety;
                let shape_scale = match shape.as_str() {
                    "fern" => 1.35,
                    "olive" => 1.15,
                    "eucalyptus" => 0.92,
                    _ => 1.0,
                };
                let len = base_size * stem_size * fan_scale * size_var * shape_scale;
                let bend = (roll(14 + k as u32) - 0.5) * 0.26 * (0.45 + 0.55 * variety);
                let col = vary(cluster_col, roll(18 + k as u32), roll(22 + k as u32), variety * 0.45);
                // Grown overlap order: larger/older background leaves behind, younger/smaller leaves interleaved in front.
                // Later lines (grown later) lean to the front; the order does not depend on
                // how many lines there are, so growing more does not restack the leaves.
                let later = i as f64 / (i as f64 + 64.0);
                let depth =
                    later * 0.25 - len / base_size.max(1e-6) * 0.35 + roll(26 + k as u32) * 0.75 + k as f64 * 0.12;
                leaf_items.push(LeafItem { depth, base: [e[0], e[1]], dir: d, len, bend, col });
            }
        }
        if roll(10) < blossoms {
            let r = bsize * 0.5 * stem_size * (1.0 + (roll(11) - 0.5) * 0.5 * variety);
            let col = vary(bc, roll(13), roll(29), variety * 0.6);
            let depth = i as f64 / (i as f64 + 64.0) * 0.3 + roll(30) * 0.7;
            blossom_items.push(BlossomItem { depth, anchor: [e[0], e[1]], dir, r, col, h });
        }
    }

    // Draw each leaf atomically in grown back-to-front order so overlapping blades hide lower midribs.
    leaf_items.sort_by(|a, b| a.depth.total_cmp(&b.depth));
    for item in &leaf_items {
        if shape == "fern" {
            draw_fern_leaf(layer, item.base, item.dir, item.len, item.bend, item.col, &style);
        } else {
            draw_simple_leaf(layer, item.base, item.dir, item.len, item.bend, &shape, item.col, &style);
        }
    }

    blossom_items.sort_by(|a, b| a.depth.total_cmp(&b.depth));
    for item in &blossom_items {
        draw_blossom(
            layer,
            item.anchor,
            item.dir,
            item.r,
            item.col,
            cc,
            &bshape,
            variety,
            item.h,
            branch_color,
            &style,
        );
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
        ParamSpec::choice("shape", LEAF_SHAPES, "pointed")
            .doc("Leaf outline: pointed, round, narrow, heart, ivy, olive, eucalyptus or fern."),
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
