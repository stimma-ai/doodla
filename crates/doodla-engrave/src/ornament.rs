//! Guilloche: families of phase-shifted waves woven into rosettes, bands and frames,
//! the security ornament of banknotes and certificates.
//!
//! Every line is one wave running between the two edges of a strip (or ring), the
//! `count` lines shifted evenly in phase, so where they cross they form the familiar
//! net of lozenges and the edges close into scallops. `twist` folds a slower phase
//! wave into each line, which braids the net.

use crate::geom::{Pt, Stroke, normals, resample};
use crate::{doc_len, finish, middle, point_arg};
use doodla_core::op::{OpCtx, Params, Value};
use doodla_core::{Error, Rect, Result};
use std::f64::consts::{FRAC_PI_2, PI, TAU};

fn rect_arg(v: &Value, who: &str) -> Result<Option<Rect>> {
    doodla_fields::util::parse_rect(v, who)
}

/// The phase of line `i` of `n` at parameter `x` (radians along the wave).
#[inline]
fn phase(x: f64, i: usize, n: usize, twist: f64, slow: f64) -> f64 {
    let phi = TAU * i as f64 / n as f64;
    x + phi + twist * 1.6 * (x / slow + phi * 0.5).sin()
}

/// Rosette lines around `c` between radii `r0` and `r1`.
pub fn rosette(c: Pt, r0: f64, r1: f64, n: usize, waves: usize, twist: f64, step: f64) -> Vec<Vec<Pt>> {
    let k = waves.max(1) as f64;
    // A whole number of slow waves per turn, so every line closes on itself.
    let slow = k / (k / 3.0).round().max(1.0);
    let samples = ((TAU * r1 / step).ceil() as usize).max(waves * 24);
    (0..n)
        .map(|i| {
            (0..=samples)
                .map(|j| {
                    let th = TAU * j as f64 / samples as f64;
                    let u = 0.5 + 0.5 * phase(k * th, i, n, twist, slow).sin();
                    let r = r0 + (r1 - r0) * u;
                    [c[0] + r * th.cos(), c[1] + r * th.sin()]
                })
                .collect()
        })
        .collect()
}

/// Lines woven along a centerline (`closed` or not) across a strip `size` wide,
/// with `waves` waves per `per` length.
fn along(center: &[Pt], closed: bool, size: f64, n: usize, per: f64, waves: usize, twist: f64) -> Vec<Vec<Pt>> {
    let ns = normals(center);
    let arc = crate::geom::arc_lengths(center);
    let total = *arc.last().unwrap_or(&0.0);
    // Whole waves around a closed path so the lines meet themselves.
    let mut count = total / per * waves as f64;
    if closed {
        count = count.round().max(1.0);
    }
    let lambda = total / count.max(1e-9);
    let slow = if closed { count / (count / 3.0).round().max(1.0) } else { 3.0 };
    (0..n)
        .map(|i| {
            center
                .iter()
                .zip(&ns)
                .zip(&arc)
                .map(|((q, nv), s)| {
                    let x = TAU * s / lambda;
                    let o = 0.5 * size * phase(x, i, n, twist, slow).sin();
                    [q[0] + nv[0] * o, q[1] + nv[1] * o]
                })
                .collect()
        })
        .collect()
}

/// A rounded rectangle's outline, corner radius `r`, about `step` between points.
fn rounded_rect(r: Rect, rad: f64, step: f64) -> Vec<Pt> {
    let rad = rad.min(r.w / 2.0).min(r.h / 2.0).max(0.0);
    let corners = [
        ([r.x + r.w - rad, r.y + rad], -FRAC_PI_2),
        ([r.x + r.w - rad, r.y + r.h - rad], 0.0),
        ([r.x + rad, r.y + r.h - rad], FRAC_PI_2),
        ([r.x + rad, r.y + rad], PI),
    ];
    let mut pts = Vec::new();
    for (c, a0) in corners {
        let m = ((FRAC_PI_2 * rad / step).ceil() as usize).max(2);
        for j in 0..=m {
            let a = a0 + FRAC_PI_2 * j as f64 / m as f64;
            pts.push([c[0] + rad * a.cos(), c[1] + rad * a.sin()]);
        }
    }
    pts.push(pts[0]);
    resample(&pts, step)
}

/// `guilloche`.
pub fn guilloche_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (inch, canvas) = (ctx.inch, ctx.canvas);
    let layer = ctx.layer()?;
    let width = doc_len(p, "width", inch / 200.0);
    let n = p.i("count").max(1) as usize;
    let waves = p.i("waves").max(1) as usize;
    let twist = p.f("twist");
    let size = doc_len(p, "size", inch * 0.4);
    let step = (width * 2.0).max(0.6 / layer.density).min(size.max(width) * 0.25);
    let lines: Vec<Vec<Pt>>;
    let mut edges: Vec<Vec<Pt>> = Vec::new();
    match p.s("shape") {
        "rosette" => {
            let c = point_arg(p.get("center"), middle(canvas), "guilloche: center")?;
            let r1 = doc_len(p, "radius", inch * 1.5);
            let r0 = r1 * p.f("inner");
            lines = rosette(c, r0, r1, n, waves, twist, step.min((r1 - r0).max(width) * 0.05));
        }
        "band" => {
            let r = rect_arg(p.get("rect"), "guilloche: rect")?.unwrap_or(Rect::new(
                canvas.x + size,
                canvas.y + canvas.h / 2.0 - size / 2.0,
                (canvas.w - 2.0 * size).max(size),
                size,
            ));
            if r.w <= 0.0 || r.h <= 0.0 {
                return Err(Error::value("guilloche: rect is empty"));
            }
            let (a, b, h) = if r.w >= r.h {
                ([r.x, r.y + r.h / 2.0], [r.x + r.w, r.y + r.h / 2.0], r.h)
            } else {
                ([r.x + r.w / 2.0, r.y], [r.x + r.w / 2.0, r.y + r.h], r.w)
            };
            let center = resample(&[a, b], step);
            lines = along(&center, false, h, n, h * 3.0, waves.div_ceil(4).max(1), twist);
            let nv = normals(&center)[0];
            for sgn in [-0.5, 0.5] {
                edges.push(center.iter().map(|q| [q[0] + nv[0] * h * sgn, q[1] + nv[1] * h * sgn]).collect());
            }
        }
        _ => {
            let outer = rect_arg(p.get("rect"), "guilloche: rect")?.unwrap_or(Rect::new(
                canvas.x + size * 0.5,
                canvas.y + size * 0.5,
                canvas.w - size,
                canvas.h - size,
            ));
            let mid = Rect::new(outer.x + size / 2.0, outer.y + size / 2.0, outer.w - size, outer.h - size);
            if mid.w <= 0.0 || mid.h <= 0.0 {
                return Err(Error::value("guilloche: the frame's rect is smaller than its strip"));
            }
            let center = rounded_rect(mid, size * 0.9, step);
            let side = (mid.w + mid.h) / 2.0;
            lines = along(&center, true, size, n, side, waves, twist);
            for k in [-0.5, 0.5] {
                let r = Rect::new(mid.x - k * size, mid.y - k * size, mid.w + 2.0 * k * size, mid.h + 2.0 * k * size);
                edges.push(rounded_rect(r, (size * 0.9 + k * size).max(0.0), step));
            }
        }
    }
    let mut strokes: Vec<Stroke> = lines.into_iter().map(|l| Stroke::even(l, width)).collect();
    strokes.extend(edges.into_iter().map(|l| Stroke::even(l, width * 1.6)));
    let ink = p.color("color");
    Ok(finish(layer, p, &strokes, ink, width * 4.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rosette_stays_between_its_radii() {
        let lines = rosette([0.0, 0.0], 40.0, 100.0, 12, 10, 0.5, 1.0);
        assert_eq!(lines.len(), 12);
        for l in &lines {
            for q in l {
                let r = q[0].hypot(q[1]);
                assert!((40.0 - 1e-6..=100.0 + 1e-6).contains(&r));
            }
            // Closed: the last point meets the first.
            assert!(crate::geom::dist(l[0], l[l.len() - 1]) < 1e-6);
        }
    }
}
