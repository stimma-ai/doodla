//! Builders for the p5 shapes as flattened polylines, plus curve conversions.
//!
//! `tol` is the flattening tolerance in the shape's own units (see
//! [`crate::tolerance_for`]).

use crate::stroke::Polyline;
use kurbo::{BezPath, Point, Vec2};
use std::f64::consts::{PI, TAU};

/// Number of vertices for a full turn of radius `r` within `tol`, with a relative
/// floor so tiny circles stay round.
pub fn circle_steps(r: f64, tol: f64) -> usize {
    let r = r.abs();
    if r <= 0.0 {
        return 4;
    }
    let tol = tol.min(r * 0.012).max(r * 1e-6);
    let step = 2.0 * (1.0 - tol / r).clamp(-1.0, 1.0).acos();
    ((TAU / step.max(1e-4)).ceil() as usize).clamp(8, 20000)
}

/// An axis-aligned ellipse centered at `(cx, cy)` with radii `rx`, `ry`. The polygon
/// is scaled so its area equals the ellipse's, so small dots keep their weight.
pub fn ellipse(cx: f64, cy: f64, rx: f64, ry: f64, tol: f64) -> Polyline {
    let n = circle_steps(rx.abs().max(ry.abs()), tol);
    let k = (TAU / (n as f64 * (TAU / n as f64).sin())).sqrt();
    let (rx, ry) = (rx.abs() * k, ry.abs() * k);
    let pts = (0..n)
        .map(|i| {
            let a = TAU * i as f64 / n as f64;
            Point::new(cx + rx * a.cos(), cy + ry * a.sin())
        })
        .collect();
    Polyline::smooth(pts, true)
}

/// Points on the elliptical arc from angle `start` to `stop` (radians, clockwise on
/// screen), both ends included.
pub fn arc_points(cx: f64, cy: f64, rx: f64, ry: f64, start: f64, stop: f64, tol: f64) -> Vec<Point> {
    let sweep = stop - start;
    let n = ((circle_steps(rx.abs().max(ry.abs()), tol) as f64 * sweep.abs() / TAU).ceil() as usize).max(2);
    (0..=n)
        .map(|i| {
            let a = start + sweep * i as f64 / n as f64;
            Point::new(cx + rx.abs() * a.cos(), cy + ry.abs() * a.sin())
        })
        .collect()
}

/// A rectangle from its corner and size, with corner radii `[top_left, top_right,
/// bottom_right, bottom_left]`. Negative sizes flip the rectangle.
pub fn rect(x: f64, y: f64, w: f64, h: f64, radii: [f64; 4], tol: f64) -> Polyline {
    let (x0, x1) = if w < 0.0 { (x + w, x) } else { (x, x + w) };
    let (y0, y1) = if h < 0.0 { (y + h, y) } else { (y, y + h) };
    let lim = 0.5 * (x1 - x0).min(y1 - y0);
    let r = radii.map(|r| r.max(0.0).min(lim));
    if r.iter().all(|&v| v <= 0.0) {
        return Polyline::from_points(
            vec![Point::new(x0, y0), Point::new(x1, y0), Point::new(x1, y1), Point::new(x0, y1)],
            true,
        );
    }
    let mut pl = Polyline { closed: true, ..Default::default() };
    // Each corner: center and the angle its quarter arc starts at.
    let corners = [
        (Point::new(x0 + r[0], y0 + r[0]), r[0], PI),
        (Point::new(x1 - r[1], y0 + r[1]), r[1], 1.5 * PI),
        (Point::new(x1 - r[2], y1 - r[2]), r[2], 0.0),
        (Point::new(x0 + r[3], y1 - r[3]), r[3], 0.5 * PI),
    ];
    let sharp = [Point::new(x0, y0), Point::new(x1, y0), Point::new(x1, y1), Point::new(x0, y1)];
    for (i, &(c, rr, a0)) in corners.iter().enumerate() {
        if rr <= 0.0 {
            pl.pts.push(sharp[i]);
            pl.corner.push(true);
            continue;
        }
        let n = (circle_steps(rr, tol) / 4).max(2);
        for k in 0..=n {
            let a = a0 + 0.5 * PI * k as f64 / n as f64;
            pl.pts.push(c + Vec2::new(a.cos(), a.sin()) * rr);
            pl.corner.push(false);
        }
    }
    dedupe(pl)
}

/// Removes repeated vertices (a rounded side of zero length leaves duplicates).
pub fn dedupe(mut pl: Polyline) -> Polyline {
    let mut out = Polyline { closed: pl.closed, ..Default::default() };
    for (p, c) in pl.pts.drain(..).zip(pl.corner.drain(..)) {
        if out.pts.last().is_some_and(|q| (*q - p).hypot2() < 1e-18) {
            continue;
        }
        out.pts.push(p);
        out.corner.push(c);
    }
    if out.closed && out.pts.len() > 1 && (out.pts[0] - out.pts[out.pts.len() - 1]).hypot2() < 1e-18 {
        out.pts.pop();
        out.corner.pop();
    }
    out
}

/// The cubic control points of the p5 curve (Catmull-Rom) segment from `p1` to `p2`,
/// with neighbors `p0` and `p3` and `tightness` (0 is Catmull-Rom, 1 straight lines).
pub fn curve_controls(p0: Point, p1: Point, p2: Point, p3: Point, tightness: f64) -> (Point, Point) {
    let k = (1.0 - tightness) / 6.0;
    (p1 + (p2 - p0) * k, p2 - (p3 - p1) * k)
}

/// A path through `pts` as a p5 curve: the first and last points only steer the ends.
pub fn curve_path(pts: &[Point], tightness: f64, path: &mut BezPath, move_first: bool) {
    if pts.len() < 4 {
        return;
    }
    if move_first {
        path.move_to(pts[1]);
    } else {
        path.line_to(pts[1]);
    }
    for i in 1..pts.len() - 2 {
        let (c1, c2) = curve_controls(pts[i - 1], pts[i], pts[i + 1], pts[i + 2], tightness);
        path.curve_to(c1, c2, pts[i + 1]);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ellipse_area_is_true() {
        let pl = ellipse(0.0, 0.0, 3.0, 2.0, 0.05);
        let mut a = 0.0;
        for i in 0..pl.pts.len() {
            let (p, q) = (pl.pts[i], pl.pts[(i + 1) % pl.pts.len()]);
            a += p.x * q.y - q.x * p.y;
        }
        assert!((0.5 * a - PI * 6.0).abs() < 1e-9);
    }

    #[test]
    fn rounded_rect_is_closed_and_bounded() {
        let pl = rect(10.0, 10.0, 40.0, 20.0, [5.0, 0.0, 15.0, 3.0], 0.01);
        assert!(pl.closed);
        for p in &pl.pts {
            assert!(p.x >= 10.0 - 1e-9 && p.x <= 50.0 + 1e-9 && p.y >= 10.0 - 1e-9 && p.y <= 30.0 + 1e-9);
        }
        // The bottom-right radius is limited to half the height.
        assert!(pl.pts.iter().any(|p| (p.x - 50.0).abs() < 1e-9 && (p.y - 20.0).abs() < 1e-9));
    }
}
