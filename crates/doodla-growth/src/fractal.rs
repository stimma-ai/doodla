//! Geometric fractal curves and recursive fractal canopies: Koch snowflake,
//! Heighway dragon, Hilbert curve, Gosper flowsnake, Sierpinski arrowhead,
//! Levy C curve, Minkowski fractal island and binary fractal canopy.

use crate::colonize::{T, canvas};
use crate::region::poly_bounds;
use crate::tree::{Line, ROOT, TimedLine, Tree, Widths, lines_value, reveal};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Result};
use std::f64::consts::{FRAC_PI_3, PI, TAU};

/// Maximum segment count across any curve so absurd depths are refused cleanly.
const MAX_SEGMENTS: usize = 250_000;

/// Supported geometric fractal curve kinds.
pub const FRACTAL_KINDS: &[&str] =
    &["koch", "dragon", "hilbert", "gosper", "sierpinski", "levy", "minkowski", "pythagoras"];

/// Geometric fractal curve constructor op.
pub const FRACTAL_CURVE: OpSpec = OpSpec {
    name: "fractal_curve",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "Generates a classic self-similar geometric fractal as tapered lines for draw_branches, pen or \
          brush: koch (snowflake), dragon (Heighway dragon), hilbert (space-filling labyrinth), gosper \
          (hexagonal flowsnake), sierpinski (arrowhead triangle), levy (C-curve lace), minkowski \
          (quadratic Koch island medallion), or pythagoras (symmetric recursive fractal canopy). \
          Returns a list of (n, 3) arrays of x, y and width.",
    params: &[
        ParamSpec::choice("kind", FRACTAL_KINDS, "koch")
            .doc("Fractal curve family: koch, dragon, hilbert, gosper, sierpinski, levy, minkowski or pythagoras."),
        ParamSpec::int("depth", 0)
            .optional()
            .range(0.0, 16.0)
            .sweep(1.0, 6.0)
            .doc("Recursion order. Default: each curve's visual sweet spot."),
        ParamSpec::new("center", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) center to place the fractal at. Default: canvas center."),
        ParamSpec::length("span", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Bounding size of the fractal in document units. Default: 84% of the canvas's shorter side."),
        ParamSpec::angle("rotation", 0.0).doc("Rotation in radians."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Base stroke width in document units. Default: scaled to span and curve density."),
        ParamSpec::float("taper", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 0.9)
            .doc("Width tapering along the curve (or branch depth for pythagoras), 0..1."),
        ParamSpec::float("round", 0.16)
            .range(0.0, 0.48)
            .sweep(0.0, 0.4)
            .doc("Corner rounding fraction at vertices (0 sharp, 0.15-0.3 separates touching dragon/Hilbert folds)."),
        T,
    ],
    run: fractal_curve_op,
};

fn default_and_max_depth(kind: &str) -> (u32, u32) {
    match kind {
        "koch" => (4, 6),
        "dragon" => (12, 16),
        "hilbert" => (5, 8),
        "gosper" => (4, 5),
        "sierpinski" => (6, 9),
        "levy" => (12, 16),
        "minkowski" => (3, 4),
        "pythagoras" => (9, 12),
        _ => (4, 6),
    }
}

/// Koch snowflake (closed polygon, returned with closing vertex equal to first).
fn build_koch(depth: u32) -> Vec<[f64; 2]> {
    // Equilateral triangle pointing upward; vertices ordered clockwise in y-down screen space
    // so rotating edge vectors by -60 deg pushes peaks outward.
    let mut pts: Vec<[f64; 2]> = (0..3)
        .map(|k| {
            let a = -PI / 2.0 + TAU * k as f64 / 3.0;
            [a.cos(), a.sin()]
        })
        .collect();
    for _ in 0..depth {
        let n = pts.len();
        let mut next = Vec::with_capacity(n * 4);
        let (s60, c60) = (-FRAC_PI_3).sin_cos();
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let dx = (b[0] - a[0]) / 3.0;
            let dy = (b[1] - a[1]) / 3.0;
            let p1 = [a[0] + dx, a[1] + dy];
            let p2 = [a[0] + 2.0 * dx, a[1] + 2.0 * dy];
            let peak = [p1[0] + dx * c60 - dy * s60, p1[1] + dx * s60 + dy * c60];
            next.push(a);
            next.push(p1);
            next.push(peak);
            next.push(p2);
        }
        pts = next;
    }
    if let Some(&first) = pts.first() {
        pts.push(first);
    }
    pts
}

/// Quadratic Koch / Minkowski fractal island (closed 4-fold medallion).
fn build_minkowski(depth: u32) -> Vec<[f64; 2]> {
    // Clockwise square in y-down screen coords; outward normal of edge (dx, dy) is (dy, -dx).
    let mut pts = vec![[-1.0, -1.0], [1.0, -1.0], [1.0, 1.0], [-1.0, 1.0]];
    const PATTERN: &[(f64, f64)] =
        &[(0.0, 0.0), (0.25, 0.0), (0.25, 0.25), (0.50, 0.25), (0.50, 0.0), (0.50, -0.25), (0.75, -0.25), (0.75, 0.0)];
    for _ in 0..depth {
        let n = pts.len();
        let mut next = Vec::with_capacity(n * 8);
        for i in 0..n {
            let a = pts[i];
            let b = pts[(i + 1) % n];
            let ux = b[0] - a[0];
            let uy = b[1] - a[1];
            // Outward normal for clockwise polygon in y-down coordinates.
            let nx = uy;
            let ny = -ux;
            for &(u, v) in PATTERN {
                next.push([a[0] + ux * u + nx * v, a[1] + uy * u + ny * v]);
            }
        }
        pts = next;
    }
    if let Some(&first) = pts.first() {
        pts.push(first);
    }
    pts
}

/// Heighway dragon (`alternate = true`) or Levy C curve (`alternate = false`).
fn build_fold_curve(depth: u32, alternate: bool) -> Vec<[f64; 2]> {
    let mut pts = vec![[0.0, 0.0], [1.0, 0.0]];
    for _ in 0..depth {
        let n = pts.len() - 1;
        let mut next = Vec::with_capacity(n * 2 + 1);
        for k in 0..n {
            let a = pts[k];
            let b = pts[k + 1];
            let mx = 0.5 * (a[0] + b[0]);
            let my = 0.5 * (a[1] + b[1]);
            let dx = 0.5 * (b[0] - a[0]);
            let dy = 0.5 * (b[1] - a[1]);
            let sign = if !alternate || k % 2 == 0 { -1.0 } else { 1.0 };
            let mid = [mx - sign * dy, my + sign * dx];
            next.push(a);
            next.push(mid);
        }
        next.push(*pts.last().unwrap());
        pts = next;
    }
    pts
}

/// Hilbert space-filling curve of order `depth` (order 0 gives a single segment).
fn build_hilbert(depth: u32) -> Vec<[f64; 2]> {
    if depth == 0 {
        return vec![[0.0, 0.0], [1.0, 0.0]];
    }
    let n = 1usize << depth;
    let total = n * n;
    let mut pts = Vec::with_capacity(total);
    for d in 0..total {
        let (mut x, mut y) = (0usize, 0usize);
        let mut t = d;
        let mut s = 1usize;
        while s < n {
            let rx = 1 & (t / 2);
            let ry = 1 & (t ^ rx);
            if ry == 0 {
                if rx == 1 {
                    x = s - 1 - x;
                    y = s - 1 - y;
                }
                std::mem::swap(&mut x, &mut y);
            }
            x += s * rx;
            y += s * ry;
            t /= 4;
            s *= 2;
        }
        pts.push([x as f64, y as f64]);
    }
    pts
}

/// Rewrites a 2-symbol L-system and traces it with a 60-degree turtle.
fn build_hex_lsystem(axiom: &str, rule_a: &str, rule_b: &str, depth: u32) -> Vec<[f64; 2]> {
    let mut s: Vec<u8> = axiom.bytes().collect();
    for _ in 0..depth {
        let mut next = Vec::with_capacity((s.len() * 4).min(MAX_SEGMENTS * 3));
        for &c in &s {
            match c {
                b'A' => next.extend_from_slice(rule_a.as_bytes()),
                b'B' => next.extend_from_slice(rule_b.as_bytes()),
                _ => next.push(c),
            }
        }
        s = next;
    }
    let mut pts = Vec::with_capacity(s.len() / 2 + 2);
    let mut pos = [0.0f64, 0.0];
    let mut heading = 0.0f64;
    pts.push(pos);
    for &c in &s {
        match c {
            b'A' | b'B' => {
                pos = [pos[0] + heading.cos(), pos[1] + heading.sin()];
                pts.push(pos);
            }
            b'+' => heading += FRAC_PI_3,
            b'-' => heading -= FRAC_PI_3,
            _ => {}
        }
    }
    pts
}

/// Applies smooth corner rounding (quadratic corner cut) to an open or closed polyline.
fn round_corners(pts: &[[f64; 2]], closed: bool, amount: f64) -> Vec<[f64; 2]> {
    let n = pts.len();
    if amount <= 1e-4 || n < 3 {
        return pts.to_vec();
    }
    let r = amount.clamp(0.0, 0.48);
    if closed {
        // Drop duplicate closing point while rounding around the loop.
        let m = if n >= 2 && (pts[0][0] - pts[n - 1][0]).hypot(pts[0][1] - pts[n - 1][1]) < 1e-9 { n - 1 } else { n };
        if m < 3 {
            return pts.to_vec();
        }
        let mut out = Vec::with_capacity(m * 3 + 1);
        for i in 0..m {
            let prev = pts[(i + m - 1) % m];
            let cur = pts[i];
            let next = pts[(i + 1) % m];
            let q0 = [cur[0] + (prev[0] - cur[0]) * r, cur[1] + (prev[1] - cur[1]) * r];
            let q1 = [cur[0] + (next[0] - cur[0]) * r, cur[1] + (next[1] - cur[1]) * r];
            let mid = [0.25 * q0[0] + 0.5 * cur[0] + 0.25 * q1[0], 0.25 * q0[1] + 0.5 * cur[1] + 0.25 * q1[1]];
            out.push(q0);
            out.push(mid);
            out.push(q1);
        }
        if let Some(&f) = out.first() {
            out.push(f);
        }
        out
    } else {
        let mut out = Vec::with_capacity(n * 3);
        out.push(pts[0]);
        for i in 1..n - 1 {
            let prev = pts[i - 1];
            let cur = pts[i];
            let next = pts[i + 1];
            let q0 = [cur[0] + (prev[0] - cur[0]) * r, cur[1] + (prev[1] - cur[1]) * r];
            let q1 = [cur[0] + (next[0] - cur[0]) * r, cur[1] + (next[1] - cur[1]) * r];
            let mid = [0.25 * q0[0] + 0.5 * cur[0] + 0.25 * q1[0], 0.25 * q0[1] + 0.5 * cur[1] + 0.25 * q1[1]];
            out.push(q0);
            out.push(mid);
            out.push(q1);
        }
        out.push(pts[n - 1]);
        out
    }
}

/// Builds a symmetric recursive binary fractal canopy tree.
fn build_pythagoras(
    depth: u32,
    center: [f64; 2],
    span: f64,
    rot: f64,
    width: f64,
    taper: f64,
    t: f64,
) -> Result<Vec<Line>> {
    let mut tree = Tree::default();
    let root = tree.push([0.0, 0.0], ROOT, 0.0);
    let trunk_top = tree.push([0.0, -1.0], root, 1.0);

    // Breadth-first expansion so birth times increase smoothly by level from trunk to tips.
    let mut frontier: Vec<(u32, [f64; 2], f64, f64)> = vec![(trunk_top, [0.0, -1.0], -PI / 2.0, 1.0)];
    let split = 0.54; // ~31 degrees
    let shrink = 0.725;
    for lvl in 1..=depth {
        let mut next = Vec::with_capacity(frontier.len() * 2);
        let birth = (lvl + 1) as f32;
        for (parent, p, heading, len) in frontier {
            let child_len = len * shrink;
            for side in [-1.0f64, 1.0] {
                let a = heading + side * split;
                let q = [p[0] + a.cos() * child_len, p[1] + a.sin() * child_len];
                let id = tree.push(q, parent, birth);
                next.push((id, q, a, child_len));
            }
        }
        frontier = next;
    }

    // Rotate, scale and center the canopy cleanly inside `span` around `center`.
    let (sr, cr) = rot.sin_cos();
    let raw: Vec<[f64; 2]> =
        tree.nodes.iter().map(|n| [n.p[0] * cr - n.p[1] * sr, n.p[0] * sr + n.p[1] * cr]).collect();
    let bb = poly_bounds(&raw);
    let scale = span / bb.w.max(bb.h).max(1e-9);
    let bx = bb.x + bb.w * 0.5;
    let by = bb.y + bb.h * 0.5;
    for (n, q) in tree.nodes.iter_mut().zip(raw) {
        n.p = [center[0] + (q[0] - bx) * scale, center[1] + (q[1] - by) * scale];
    }
    tree.normalize_births();
    let tip_frac = (0.12 * (1.0 - 0.65 * taper)).max(0.03);
    let w = Widths { root: width, tip: width * tip_frac, exponent: 1.85 + taper * 1.4 };
    tree.lines(t, w, 1, 0)
}

fn fractal_curve_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "fractal_curve")?;
    let kind = p.s("kind").to_string();
    let (def_d, max_d) = default_and_max_depth(&kind);
    let depth = if p.is_set("depth") { p.i("depth") as u32 } else { def_d };
    if depth > max_d {
        return Err(Error::value(format!("fractal_curve: depth {depth} exceeds limit {max_d} for '{kind}'")));
    }
    let center = if p.is_set("center") {
        crate::region::point(p.get("center"), "fractal_curve: center")?
    } else {
        [e.x + e.w * 0.5, e.y + e.h * 0.5]
    };
    let span = if p.is_set("span") { p.f("span") } else { e.w.min(e.h) * 0.84 };
    if span <= 0.0 {
        return Err(Error::value("fractal_curve: span must be positive"));
    }
    let rot = p.angle("rotation");
    let taper = p.f("taper").clamp(0.0, 1.0);
    let round = p.f("round").clamp(0.0, 0.48);
    let t = p.f("progress").clamp(0.0, 1.0);

    if kind == "pythagoras" {
        let width = if p.is_set("width") { p.f("width") } else { span * 0.032 };
        let lines = build_pythagoras(depth, center, span, rot, width, taper, t)?;
        return lines_value(&lines, "fractal_curve");
    }

    let (raw_pts, closed) = match kind.as_str() {
        "koch" => (build_koch(depth), true),
        "minkowski" => (build_minkowski(depth), true),
        "dragon" => (build_fold_curve(depth, true), false),
        "levy" => (build_fold_curve(depth, false), false),
        "hilbert" => (build_hilbert(depth), false),
        "gosper" => (build_hex_lsystem("A", "A-B--B+A++AA+B-", "+A-BB--B-A++A+B", depth), false),
        "sierpinski" => (build_hex_lsystem("A", "B-A-B", "A+B+A", depth), false),
        _ => (build_koch(depth), true),
    };
    ctx.check_count("fractal segments", raw_pts.len(), MAX_SEGMENTS)?;

    let pts = round_corners(&raw_pts, closed, round);

    // Rotate, scale and center into `span` around `center`.
    let (sr, cr) = rot.sin_cos();
    let rotated: Vec<[f64; 2]> = pts.iter().map(|q| [q[0] * cr - q[1] * sr, q[0] * sr + q[1] * cr]).collect();
    let bb = poly_bounds(&rotated);
    let scale = span / bb.w.max(bb.h).max(1e-9);
    let bx = bb.x + bb.w * 0.5;
    let by = bb.y + bb.h * 0.5;
    let fitted: Vec<[f64; 2]> =
        rotated.into_iter().map(|q| [center[0] + (q[0] - bx) * scale, center[1] + (q[1] - by) * scale]).collect();

    // Default stroke width adapts gently to curve segment density so dense space-filling curves stay crisp.
    let base_w = if p.is_set("width") {
        p.f("width")
    } else {
        let seg_count = raw_pts.len().max(2) as f64;
        (span / (seg_count.sqrt() * 4.2)).clamp(span * 0.0025, span * 0.016)
    };

    // Cumulative arc length gives smooth monotonic births for `t` reveal and optional tapering.
    let n = fitted.len();
    let mut dist = vec![0.0f64; n];
    for i in 1..n {
        let dx = fitted[i][0] - fitted[i - 1][0];
        let dy = fitted[i][1] - fitted[i - 1][1];
        dist[i] = dist[i - 1] + dx.hypot(dy);
    }
    let total_len = dist.last().copied().unwrap_or(1.0).max(1e-9);

    let mut timed = TimedLine { pts: Vec::with_capacity(n), births: Vec::with_capacity(n) };
    for i in 0..n {
        let u = dist[i] / total_len;
        // Width tapers smoothly along curve progress when taper > 0 (thickest at start, finest at end).
        let w = if taper <= 1e-6 {
            base_w
        } else {
            let factor = 1.0 - taper * 0.82 * u;
            (base_w * factor).max(base_w * 0.12)
        };
        timed.pts.push([fitted[i][0], fitted[i][1], w]);
        timed.births.push(u as f32);
    }

    let lines = reveal(&[timed], t, 1.0);
    lines_value(&lines, "fractal_curve")
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Registry, Target};

    #[test]
    fn all_fractal_curves_generate_finite_lines() {
        let mut reg = Registry::new();
        reg.add(FRACTAL_CURVE);
        for kind in FRACTAL_KINDS {
            let args = vec![("kind".to_string(), Value::Str((*kind).to_string()))];
            let env = Env { canvas: doodla_core::Rect::new(0.0, 0.0, 400.0, 400.0), ..Default::default() };
            let val = reg.call("fractal_curve", Target::None, args, env).unwrap();
            let Value::List(lines) = val else { panic!("expected list for {kind}") };
            assert!(!lines.is_empty(), "{kind} produced no lines");
        }
    }
}
