//! Guilloche: families of phase-shifted waves woven into rosettes, bands and frames,
//! the security ornament of banknotes and certificates.
//!
//! Every line is one wave running between the two edges of a strip (or ring), the
//! `count` lines shifted evenly in phase, so where they cross they form the familiar
//! net of lozenges and the edges close into scallops. `twist` folds a slower phase
//! wave into each line, which braids the net.

use crate::geom::{Pt, Stroke, dist, normals, resample};
use crate::layout::MAX_POINTS;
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

/// Samples per wave so a sine of amplitude `amp` stays within `tol` of its chords.
fn per_wave(amp: f64, tol: f64) -> f64 {
    (TAU * (amp.max(0.0) / (8.0 * tol)).sqrt()).clamp(16.0, 1e9)
}

/// Samples around a whole rosette: enough for the waves to stay within `tol` of
/// their chords, and for the circle itself, all in document units (never pixels),
/// so the curve is the same at every render density.
fn rosette_samples(r0: f64, r1: f64, waves: usize, twist: f64, tol: f64) -> f64 {
    let amp = 0.5 * (r1 - r0) * (1.0 + 1.6 * twist);
    let circle = TAU * (r1 / (8.0 * tol)).sqrt();
    (waves.max(1) as f64 * per_wave(amp, tol)).max(circle).max(waves as f64 * 24.0)
}

/// Rosette lines around `c` between radii `r0` and `r1`, `samples` points per turn.
pub fn rosette(c: Pt, r0: f64, r1: f64, n: usize, waves: usize, twist: f64, samples: usize) -> Vec<Vec<Pt>> {
    let k = waves.max(1) as f64;
    // A whole number of slow waves per turn, so every line closes on itself.
    let slow = k / (k / 3.0).round().max(1.0);
    let samples = samples.max(waves * 24).max(12);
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

/// Length of one wave along a strip: `waves` per `per` (rounded to whole waves
/// around a closed path of length `total`).
fn wave_length(total: f64, per: f64, waves: usize, closed: bool) -> f64 {
    let mut count = total / per * waves as f64;
    if closed {
        count = count.round().max(1.0);
    }
    total / count.max(1e-9)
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

/// A circle of radius `r` around `c`, about `step` between points, closed.
fn circle(c: Pt, r: f64, step: f64) -> Vec<Pt> {
    let n = ((TAU * r / step).ceil() as usize).max(24);
    (0..=n)
        .map(|j| {
            let a = TAU * j as f64 / n as f64;
            [c[0] + r * a.cos(), c[1] + r * a.sin()]
        })
        .collect()
}

/// Splits lines into the runs that stay outside every `(center, radius)` hole.
fn cut_holes(lines: Vec<Vec<Pt>>, holes: &[(Pt, f64)]) -> Vec<Vec<Pt>> {
    let mut out = Vec::new();
    for l in lines {
        let mut cur: Vec<Pt> = Vec::new();
        for q in l {
            if holes.iter().any(|&(c, r)| dist(c, q) < r) {
                if cur.len() >= 2 {
                    out.push(std::mem::take(&mut cur));
                }
                cur.clear();
            } else {
                cur.push(q);
            }
        }
        if cur.len() >= 2 {
            out.push(cur);
        }
    }
    out
}

/// Refuses ornament that would need more points than any picture is worth.
fn check_points(what: &str, n: f64) -> Result<()> {
    doodla_core::op::check_count_f64("guilloche", what, n, MAX_POINTS)?;
    Ok(())
}

/// The frame's outer rectangle: `rect`, or the canvas inset by half a strip.
fn frame_rect(p: &Params, canvas: Rect, size: f64) -> Result<Rect> {
    Ok(rect_arg(p.get("rect"), "guilloche: rect")?.unwrap_or(Rect::new(
        canvas.x + size * 0.5,
        canvas.y + size * 0.5,
        canvas.w - size,
        canvas.h - size,
    )))
}

/// A rosette drawn over a certificate's corner: center, outer and inner radius.
type Rosette = (Pt, f64, f64);

/// `guilloche`.
pub fn guilloche_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (inch, canvas) = (ctx.inch, ctx.canvas);
    let layer = ctx.layer()?;
    let width = doc_len(p, "width", inch / 200.0);
    let n = p.i("count").max(1) as usize;
    let waves = p.i("waves").max(1) as usize;
    let twist = p.f("twist");
    let size = doc_len(p, "size", inch * 0.4);
    // How far the drawn polyline may stray from the true curve: a quarter of the
    // line width, in document units, so the shape is the same at every density.
    let tol_for = |extent: f64| (width * 0.25).max(extent * 1e-6);
    let mut lines: Vec<Vec<Pt>>;
    let mut edges: Vec<Vec<Pt>> = Vec::new();
    let shape = p.s("shape");
    // Width of the strip the lines weave across (their pitch is this over the count).
    let mut strip = size;
    // Where a certificate's corner rosettes landed: center, outer and inner radius.
    let mut placed: Option<(Rect, Vec<Rosette>)> = None;
    match shape {
        "rosette" => {
            let c = point_arg(p.get("center"), middle(canvas), "guilloche: center")?;
            let r1 = doc_len(p, "radius", inch * 1.5);
            let r0 = r1 * p.f("inner");
            strip = r1 - r0;
            let samples = rosette_samples(r0, r1, waves, twist, tol_for(r1));
            check_points("points", samples * n as f64)?;
            lines = rosette(c, r0, r1, n, waves, twist, samples as usize);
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
            let (len, bw) = (dist(a, b), waves.div_ceil(4).max(1));
            strip = h;
            let lambda = wave_length(len, h * 3.0, bw, false);
            let step = lambda / per_wave(0.5 * h * (1.0 + 1.6 * twist), tol_for(len));
            check_points("points", (len / step + 2.0) * (n + 2) as f64)?;
            let center = resample(&[a, b], step);
            lines = along(&center, false, h, n, h * 3.0, bw, twist);
            let nv = normals(&center)[0];
            for sgn in [-0.5, 0.5] {
                edges.push(center.iter().map(|q| [q[0] + nv[0] * h * sgn, q[1] + nv[1] * h * sgn]).collect());
            }
        }
        _ => {
            let outer = frame_rect(p, canvas, size)?;
            let mid = Rect::new(outer.x + size / 2.0, outer.y + size / 2.0, outer.w - size, outer.h - size);
            if mid.w <= 0.0 || mid.h <= 0.0 {
                return Err(Error::value("guilloche: the frame's rect is smaller than its strip"));
            }
            let cert = shape == "certificate";
            // Certificate corners turn wider, so the rosettes over them hide the turn.
            let corner = if cert { size * 1.4 } else { size * 0.9 };
            let side = (mid.w + mid.h) / 2.0;
            let perimeter = 2.0 * (mid.w + mid.h);
            let lambda = wave_length(perimeter, side, waves, true);
            let step = lambda / per_wave(0.5 * size * (1.0 + 1.6 * twist), tol_for(perimeter));
            check_points("points", (perimeter / step + 8.0) * (n + 2) as f64)?;
            let center = rounded_rect(mid, corner, step);
            lines = along(&center, true, size, n, side, waves, twist);
            for k in [-0.5, 0.5] {
                let r = Rect::new(mid.x - k * size, mid.y - k * size, mid.w + 2.0 * k * size, mid.h + 2.0 * k * size);
                edges.push(rounded_rect(r, (corner + k * size).max(0.0), step));
            }
            if cert {
                // A rosette over each corner; the strip stops cleanly at its rim.
                // Each rosette sits inside the outer corner and covers the strip's turn.
                let r1 = (size * 1.3).min(outer.w.min(outer.h) * 0.3);
                let r0 = r1 * p.f("inner").min(0.6);
                let k = r1 + width * 3.0;
                let cs = [
                    [outer.x + k, outer.y + k],
                    [outer.x + outer.w - k, outer.y + k],
                    [outer.x + k, outer.y + outer.h - k],
                    [outer.x + outer.w - k, outer.y + outer.h - k],
                ];
                let holes: Vec<(Pt, f64)> = cs.iter().map(|&c| (c, r1 + width * 2.5)).collect();
                lines = cut_holes(lines, &holes);
                edges = cut_holes(edges, &holes);
                let rw = (waves / 3).clamp(6, 24);
                let samples = rosette_samples(r0, r1, rw, twist, tol_for(r1));
                check_points("points", samples * (n * 4) as f64)?;
                placed = Some((outer, cs.iter().map(|&c| (c, r1, r0)).collect()));
                for c in cs {
                    lines.extend(rosette(c, r0, r1, n, rw, twist, samples as usize));
                    edges.push(circle(c, r1 + width * 2.5, step.min(r1 * 0.05)));
                    if r0 > width * 4.0 {
                        edges.push(circle(c, r0 - width * 1.5, step.min(r0 * 0.05)));
                    }
                }
            }
        }
    }
    let mut strokes: Vec<Stroke> = lines.into_iter().map(|l| Stroke::even(l, width)).collect();
    strokes.extend(edges.into_iter().map(|l| Stroke::even(l, width * 1.6)));
    let ink = p.color("color");
    // Lines finer than a pixel or two band-limit to their tone only where the weave
    // itself is that fine.
    let out = finish(layer, p, &strokes, ink, (width * 4.0).max(strip / n as f64))?;
    match (out, placed) {
        (Value::None, Some((outer, rosettes))) => {
            let f = |v: f64| Value::Float((v * 1e4).round() / 1e4);
            let list = rosettes
                .into_iter()
                .map(|(c, r1, r0)| {
                    Value::Dict(vec![
                        ("x".into(), f(c[0])),
                        ("y".into(), f(c[1])),
                        ("radius".into(), f(r1)),
                        ("inner".into(), f(r0)),
                    ])
                })
                .collect();
            Ok(Value::Dict(vec![
                ("rosettes".into(), Value::List(list)),
                ("rect".into(), Value::List(vec![f(outer.x), f(outer.y), f(outer.w), f(outer.h)])),
                ("strip".into(), f(size)),
            ]))
        }
        (out, _) => Ok(out),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn rosette_stays_between_its_radii() {
        let lines = rosette([0.0, 0.0], 40.0, 100.0, 12, 10, 0.5, 600);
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
