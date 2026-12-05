//! Differential growth: a line that keeps lengthening while its parts push each other
//! away, so it buckles and folds into coral-like or brain-like ruffles.

use crate::colonize::canvas;
use crate::region::{Grid, Region};
use crate::tree::{Line, lines_value};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, unit_f64};
use doodla_core::{Error, Result};
use std::f64::consts::TAU;

/// One curve.
#[derive(Clone)]
struct Curve {
    pts: Vec<[f64; 2]>,
    closed: bool,
}

/// The op.
pub const DIFFERENTIAL_GROWTH: OpSpec = OpSpec {
    name: "differential_growth",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A line that grows longer while its parts push each other away, buckling and folding into coral or \
          brain-like ruffles. Starts from a shape or path (default a small circle in the middle) and can be kept \
          inside a region. Returns the grown lines, a list of (n, 3) arrays of x, y and width (closed shapes \
          repeat their first point).",
    params: &[
        ParamSpec::new("shape", ParamKind::Any, DefaultValue::None)
            .doc("Starting line: (n, 2) points, a Path, or a list of them. Default: a small circle in the middle."),
        ParamSpec::bool("closed", true).doc("Whether the starting line is a closed loop."),
        ParamSpec::new("inside", ParamKind::Any, DefaultValue::None)
            .doc("Keeps the growth inside a region (a Layer, a Field or a polygon). Default: the canvas."),
        ParamSpec::length("spacing", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Distance between folds. Default: 1/120 of the canvas's shorter side."),
        ParamSpec::int("steps", 600)
            .range(1.0, 20000.0)
            .sweep(50.0, 800.0)
            .doc("Growth steps at t = 1; more fills more space."),
        ParamSpec::float("irregular", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How unevenly different parts grow: 0 an even ruffle, 1 lobes and fingers."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Line width. Default: spacing / 3."),
        ParamSpec::float("t", 1.0)
            .range(0.0, 1.0)
            .sweep(0.1, 1.0)
            .doc("Growth progress: 0 the starting line, 1 fully grown."),
        ParamSpec::int("max_points", 20000).range(100.0, 500000.0).doc("Stops adding points beyond this many."),
        ParamSpec::seed("seed"),
    ],
    run: dg_op,
};

fn dg_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "differential_growth")?;
    let region = Region::from_value(p.get("inside"), "differential_growth: inside")?.unwrap_or(Region::Rect(e));
    let b = region.bounds();
    let spacing = if p.is_set("spacing") { p.f("spacing") } else { b.w.min(b.h) / 120.0 };
    if spacing <= 0.0 {
        return Err(Error::value("differential_growth: spacing must be positive"));
    }
    let closed = p.b("closed");
    let mut curves: Vec<Curve> = if p.is_set("shape") {
        let lines = crate::draw::parse_wlines(p.get("shape"), 0.0, "differential_growth: shape")?;
        lines
            .into_iter()
            .map(|l| Curve { pts: l.iter().map(|q| [q[0], q[1]]).collect(), closed })
            .filter(|c| c.pts.len() >= 2)
            .collect()
    } else {
        let c = [b.x + b.w * 0.5, b.y + b.h * 0.5];
        let r = b.w.min(b.h) * 0.06;
        let n = 24;
        vec![Curve {
            pts: (0..n)
                .map(|k| [c[0] + r * (TAU * k as f64 / n as f64).cos(), c[1] + r * (TAU * k as f64 / n as f64).sin()])
                .collect(),
            closed: true,
        }]
    };
    for c in curves.iter_mut() {
        resample_curve(c, spacing);
    }
    let steps = ((p.i("steps") as f64) * p.f("t").clamp(0.0, 1.0)).round() as usize;
    let seed = p.seed("seed");
    let irregular = p.f("irregular");
    let max_points = p.i("max_points").max(10) as usize;
    let repel = spacing * 2.2;
    let noise = doodla_core::noise::Noise::new(seed ^ 0xd1ff);
    for it in 0..steps {
        let crowd = step(&mut curves, &region, spacing, repel, it);
        // Growth: split the longest edges, faster where a slow noise says so.
        let total: usize = curves.iter().map(|c| c.pts.len()).sum();
        if total >= max_points {
            continue;
        }
        let mut base = 0;
        for (ci, c) in curves.iter_mut().enumerate() {
            let n = c.pts.len();
            let crowd = &crowd[base..base + n];
            base += n;
            let m = if c.closed { n } else { n - 1 };
            let mut out = Vec::with_capacity(n + n / 8);
            for i in 0..n {
                out.push(c.pts[i]);
                if i >= m {
                    continue;
                }
                let (a, z) = (c.pts[i], c.pts[(i + 1) % n]);
                let len = ((z[0] - a[0]).powi(2) + (z[1] - a[1]).powi(2)).sqrt();
                let rate =
                    1.0 + irregular * 1.5 * noise.value2(a[0] / (spacing * 25.0), a[1] / (spacing * 25.0)) as f64;
                let roll = unit_f64(hash2(seed, (it * 131 + ci) as i64, i as i64));
                // Grow only where there is room: packed parts stop lengthening.
                let room = crowd[i] < 11;
                if len > spacing * 1.4 || (room && roll < 0.011 * rate.max(0.0)) {
                    out.push([(a[0] + z[0]) * 0.5, (a[1] + z[1]) * 0.5]);
                }
            }
            c.pts = out;
        }
    }
    let width = if p.is_set("width") { p.f("width") } else { spacing / 3.0 };
    let lines: Vec<Line> = curves
        .iter()
        .map(|c| {
            let mut l: Line = c.pts.iter().map(|q| [q[0], q[1], width]).collect();
            if c.closed && !l.is_empty() {
                l.push(l[0]);
            }
            l
        })
        .collect();
    Ok(lines_value(&lines))
}

/// Moves every point once: pulled toward its neighbors' middle, pushed away from
/// every other nearby point, and kept inside the region.
/// Returns how many other points crowd each point.
fn step(curves: &mut [Curve], region: &Region, spacing: f64, repel: f64, it: usize) -> Vec<u32> {
    let mut flat: Vec<[f64; 2]> = Vec::new();
    for c in curves.iter() {
        flat.extend_from_slice(&c.pts);
    }
    let b = crate::region::poly_bounds(&flat);
    let mut grid = Grid::new(b, repel * 2.0, repel);
    let mut owner: Vec<(u32, u32)> = Vec::with_capacity(flat.len());
    for (ci, c) in curves.iter().enumerate() {
        for (i, q) in c.pts.iter().enumerate() {
            grid.insert(*q, owner.len() as u32);
            owner.push((ci as u32, i as u32));
        }
    }
    let starts: Vec<usize> = curves
        .iter()
        .scan(0, |s, c| {
            let v = *s;
            *s += c.pts.len();
            Some(v)
        })
        .collect();
    let curves_ref = &*curves;
    let moved: Vec<([f64; 2], u32)> = doodla_core::par::map(flat.len(), |k| {
        let (ci, i) = owner[k];
        let c = &curves_ref[ci as usize];
        let n = c.pts.len();
        let i = i as usize;
        let q = c.pts[i];
        let prev = if i > 0 {
            Some(c.pts[i - 1])
        } else if c.closed {
            Some(c.pts[n - 1])
        } else {
            None
        };
        let next = if i + 1 < n {
            Some(c.pts[i + 1])
        } else if c.closed {
            Some(c.pts[0])
        } else {
            None
        };
        let mut f = [0.0, 0.0];
        let mut crowd = 0u32;
        // Smoothing toward the neighbors' midpoint.
        if let (Some(a), Some(z)) = (prev, next) {
            f[0] += ((a[0] + z[0]) * 0.5 - q[0]) * 0.35;
            f[1] += ((a[1] + z[1]) * 0.5 - q[1]) * 0.35;
        }
        // Springs to the neighbors at the rest length.
        for nb in [prev, next].into_iter().flatten() {
            let (dx, dy) = (nb[0] - q[0], nb[1] - q[1]);
            let d = (dx * dx + dy * dy).sqrt().max(1e-9);
            let pull = (d - spacing) / d * 0.1;
            f[0] += dx * pull;
            f[1] += dy * pull;
        }
        // Pushed away from everything else nearby.
        let r2 = repel * repel;
        grid.near(q, repel, |id| {
            let (oc, oi) = owner[id as usize];
            if oc == ci {
                let oi = oi as usize;
                let adjacent = oi.abs_diff(i) <= 1 || (c.closed && (oi.abs_diff(i) == n - 1));
                if adjacent {
                    return;
                }
            }
            let o = curves_ref[oc as usize].pts[oi as usize];
            let (dx, dy) = (q[0] - o[0], q[1] - o[1]);
            let d2 = dx * dx + dy * dy;
            if d2 < r2 && d2 > 1e-18 {
                crowd += 1;
                let d = d2.sqrt();
                let s = (repel - d) / repel;
                f[0] += dx / d * s * spacing * 0.5;
                f[1] += dy / d * s * spacing * 0.5;
            }
        });
        let m = (f[0] * f[0] + f[1] * f[1]).sqrt();
        let cap = spacing * 0.5;
        if m > cap {
            f = [f[0] / m * cap, f[1] / m * cap];
        }
        let to = [q[0] + f[0], q[1] + f[1]];
        (if region.contains(to[0], to[1]) { to } else { q }, crowd)
    });
    let _ = it;
    for (ci, c) in curves.iter_mut().enumerate() {
        let s = starts[ci];
        for (k, q) in c.pts.iter_mut().enumerate() {
            *q = moved[s + k].0;
        }
    }
    moved.into_iter().map(|m| m.1).collect()
}

/// Resamples a curve so points are about `spacing` apart.
fn resample_curve(c: &mut Curve, spacing: f64) {
    let pts = crate::vine::resample(&c.pts, spacing, c.closed);
    let mut out: Vec<[f64; 2]> = pts.into_iter().map(|(q, _)| q).collect();
    if c.closed && out.len() > 2 {
        let (a, z) = (out[0], out[out.len() - 1]);
        if (a[0] - z[0]).powi(2) + (a[1] - z[1]).powi(2) < (spacing * 0.5).powi(2) {
            out.pop();
        }
    }
    if out.len() >= 2 {
        c.pts = out;
    }
}
