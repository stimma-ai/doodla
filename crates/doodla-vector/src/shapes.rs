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

/// A superellipse (Lamé curve) `|x/rx|^n + |y/ry|^n = 1` centered at `(cx, cy)`.
/// `n = 2` is an ellipse, `n > 2` approaches a rectangle (`n = 4` is a classic
/// squircle), `n = 1` is a diamond, and `0 < n < 1` pinches into a four-point star.
pub fn superellipse(cx: f64, cy: f64, rx: f64, ry: f64, n: f64, tol: f64) -> Polyline {
    let n = n.max(0.05);
    let rx = rx.abs();
    let ry = ry.abs();
    let exp = 2.0 / n;
    let base = circle_steps(rx.max(ry), tol);
    // Boost sampling for sharp corners (high n or low n).
    let factor = if n > 2.0 { (n * 0.5).clamp(1.0, 4.0) } else { (2.0 / n).clamp(1.0, 4.0) };
    let steps = ((base as f64 * factor).ceil() as usize).clamp(16, 20000);
    // Align to multiple of 4 so the four cardinal points are exact.
    let steps = (steps + 3) & !3;
    let mut pts = Vec::with_capacity(steps);
    let sharp_axes = n <= 1.05;
    let mut corner = Vec::with_capacity(steps);
    let quarter = steps / 4;
    for i in 0..steps {
        let a = TAU * i as f64 / steps as f64;
        let (sa, ca) = a.sin_cos();
        let x = cx + rx * ca.signum() * ca.abs().powf(exp);
        let y = cy + ry * sa.signum() * sa.abs().powf(exp);
        pts.push(Point::new(x, y));
        corner.push(sharp_axes && i % quarter == 0);
    }
    Polyline { pts, corner, closed: true }
}

/// A superellipse as a closed [`BezPath`].
pub fn superellipse_path(cx: f64, cy: f64, rx: f64, ry: f64, n: f64, tol: f64) -> BezPath {
    let pl = superellipse(cx, cy, rx, ry, n, tol);
    polyline_to_path(&pl)
}

/// A smooth closed organic blob through the given radii spaced evenly around `(cx, cy)`.
pub fn blob_radii(cx: f64, cy: f64, rx_scale: f64, ry_scale: f64, radii: &[f64], angle_offset: f64) -> BezPath {
    let n = radii.len();
    let mut path = BezPath::new();
    if n < 3 {
        return path;
    }
    let anchors: Vec<Point> = (0..n)
        .map(|i| {
            let a = angle_offset + TAU * i as f64 / n as f64;
            let r = radii[i].max(0.0);
            Point::new(cx + rx_scale * r * a.cos(), cy + ry_scale * r * a.sin())
        })
        .collect();
    path.move_to(anchors[0]);
    for i in 0..n {
        let p0 = anchors[(i + n - 1) % n];
        let p1 = anchors[i];
        let p2 = anchors[(i + 1) % n];
        let p3 = anchors[(i + 2) % n];
        let (c1, c2) = curve_controls(p0, p1, p2, p3, 0.0);
        path.curve_to(c1, c2, p2);
    }
    path.close_path();
    path
}

/// Deterministic smooth organic blob centered at `(cx, cy)` with radii `(rx, ry)`,
/// `points` angular anchors (>= 3), `wobble` perturbation strength (0 is an ellipse),
/// and `seed`.
pub fn blob(cx: f64, cy: f64, rx: f64, ry: f64, points: usize, wobble: f64, seed: u64) -> BezPath {
    let n = points.max(3);
    let mut state = seed.wrapping_add(0x9e37_79b9_7f4a_7c15);
    let mut next_f64 = || -> f64 {
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^= z >> 31;
        ((z >> 11) as f64) * (1.0 / (1u64 << 53) as f64)
    };
    let p2 = next_f64() * TAU;
    let p3 = next_f64() * TAU;
    let p4 = next_f64() * TAU;
    let a2 = 0.45 + 0.25 * next_f64();
    let a3 = 0.25 + 0.25 * next_f64();
    let a4 = 0.15 + 0.20 * next_f64();
    let w = wobble.max(0.0);
    let radii: Vec<f64> = (0..n)
        .map(|i| {
            let a = TAU * i as f64 / n as f64;
            let harmonic = a2 * (2.0 * a + p2).sin() + a3 * (3.0 * a + p3).sin() + a4 * (4.0 * a + p4).sin();
            let jitter = (next_f64() * 2.0 - 1.0) * 0.25;
            (1.0 + w * (harmonic + jitter)).max(0.12)
        })
        .collect();
    blob_radii(cx, cy, rx.abs(), ry.abs(), &radii, 0.0)
}

struct CornerFillet {
    b: Point,
    t1: Point,
    center: Point,
    radius: f64,
    a1: f64,
    sweep: f64,
    rounded: bool,
}

fn compute_fillets(pts: &[Point], radii: &[f64], closed: bool) -> Vec<CornerFillet> {
    let n = pts.len();
    if n == 0 {
        return Vec::new();
    }
    let req_r = |i: usize| -> f64 { if radii.is_empty() { 0.0 } else { radii[i % radii.len()].max(0.0) } };
    let mut desired_d = vec![0.0f64; n];
    let mut half_tan = vec![0.0f64; n];
    let mut half_sin = vec![0.0f64; n];
    let mut ua_v = vec![Vec2::ZERO; n];
    let mut vc_v = vec![Vec2::ZERO; n];
    let mut valid = vec![false; n];

    for i in 0..n {
        if !closed && (i == 0 || i + 1 == n) {
            continue;
        }
        let r = req_r(i);
        if r <= 0.0 || n < 3 {
            continue;
        }
        let a = pts[(i + n - 1) % n];
        let b = pts[i];
        let c = pts[(i + 1) % n];
        let u = a - b;
        let v = c - b;
        let lu = u.hypot();
        let lv = v.hypot();
        if lu < 1e-9 || lv < 1e-9 {
            continue;
        }
        let ua = u / lu;
        let vc = v / lv;
        let cos_t = ua.dot(vc).clamp(-1.0, 1.0);
        let theta = cos_t.acos();
        let ht = (theta * 0.5).tan();
        let hs = (theta * 0.5).sin();
        if ht < 1e-6 || hs > 0.999999 {
            continue;
        }
        desired_d[i] = r / ht;
        half_tan[i] = ht;
        half_sin[i] = hs;
        ua_v[i] = ua;
        vc_v[i] = vc;
        valid[i] = true;
    }

    // Clamp setbacks along every edge so neighboring fillets never overlap.
    let mut eff_d = desired_d.clone();
    let edge_count = if closed { n } else { n.saturating_sub(1) };
    for i in 0..edge_count {
        let j = (i + 1) % n;
        let len = (pts[j] - pts[i]).hypot();
        let sum = desired_d[i] + desired_d[j];
        if sum > len && sum > 0.0 {
            let s = len / sum;
            eff_d[i] = eff_d[i].min(desired_d[i] * s);
            eff_d[j] = eff_d[j].min(desired_d[j] * s);
        }
    }

    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let b = pts[i];
        if !valid[i] || eff_d[i] <= 1e-9 {
            out.push(CornerFillet { b, t1: b, center: b, radius: 0.0, a1: 0.0, sweep: 0.0, rounded: false });
            continue;
        }
        let d = eff_d[i];
        let r = d * half_tan[i];
        let t1 = b + ua_v[i] * d;
        let t2 = b + vc_v[i] * d;
        let bis = ua_v[i] + vc_v[i];
        let bl = bis.hypot();
        if bl < 1e-12 || r <= 1e-9 {
            out.push(CornerFillet { b, t1: b, center: b, radius: 0.0, a1: 0.0, sweep: 0.0, rounded: false });
            continue;
        }
        let center = b + (bis / bl) * (r / half_sin[i]);
        let a1 = (t1.y - center.y).atan2(t1.x - center.x);
        let a2 = (t2.y - center.y).atan2(t2.x - center.x);
        let mut sweep = a2 - a1;
        while sweep > PI {
            sweep -= TAU;
        }
        while sweep < -PI {
            sweep += TAU;
        }
        out.push(CornerFillet { b, t1, center, radius: r, a1, sweep, rounded: true });
    }
    out
}

/// A polygon (or open polyline) with circularly rounded corners. `radii` may be a
/// single radius for every corner or one per vertex; radii are automatically clamped
/// so adjacent corners never overlap.
pub fn rounded_polygon(pts: &[Point], radii: &[f64], closed: bool, tol: f64) -> Polyline {
    let fillets = compute_fillets(pts, radii, closed);
    if fillets.is_empty() {
        return Polyline { closed, ..Default::default() };
    }
    let mut pl = Polyline { closed, ..Default::default() };
    for f in &fillets {
        if !f.rounded {
            pl.pts.push(f.b);
            pl.corner.push(true);
            continue;
        }
        let n = ((circle_steps(f.radius, tol) as f64 * f.sweep.abs() / TAU).ceil() as usize).max(2);
        for k in 0..=n {
            let a = f.a1 + f.sweep * k as f64 / n as f64;
            pl.pts.push(f.center + Vec2::new(a.cos(), a.sin()) * f.radius);
            pl.corner.push(false);
        }
    }
    dedupe(pl)
}

/// A polygon (or open polyline) with circularly rounded corners as a [`BezPath`].
pub fn rounded_polygon_path(pts: &[Point], radii: &[f64], closed: bool) -> BezPath {
    let fillets = compute_fillets(pts, radii, closed);
    let mut path = BezPath::new();
    if fillets.is_empty() {
        return path;
    }
    let start = if fillets[0].rounded { fillets[0].t1 } else { fillets[0].b };
    path.move_to(start);
    for (idx, f) in fillets.iter().enumerate() {
        if !f.rounded {
            if idx > 0 {
                path.line_to(f.b);
            }
            continue;
        }
        if idx > 0 {
            path.line_to(f.t1);
        }
        // Split arcs > 90 deg into 2 cubics for high circular accuracy.
        let segs = if f.sweep.abs() > 0.5 * PI { 2 } else { 1 };
        let ds = f.sweep / segs as f64;
        let kappa = (4.0 / 3.0) * (ds * 0.25).tan();
        for s in 0..segs {
            let a0 = f.a1 + ds * s as f64;
            let a1 = a0 + ds;
            let (s0, c0) = a0.sin_cos();
            let (s1, c1) = a1.sin_cos();
            let p0 = f.center + Vec2::new(c0, s0) * f.radius;
            let p1 = f.center + Vec2::new(c1, s1) * f.radius;
            let c1_pt = p0 + Vec2::new(-s0, c0) * (f.radius * kappa);
            let c2_pt = p1 - Vec2::new(-s1, c1) * (f.radius * kappa);
            path.curve_to(c1_pt, c2_pt, p1);
        }
    }
    if closed {
        path.close_path();
    }
    path
}

fn polyline_to_path(pl: &Polyline) -> BezPath {
    let mut path = BezPath::new();
    if let Some((&first, rest)) = pl.pts.split_first() {
        path.move_to(first);
        for &p in rest {
            path.line_to(p);
        }
        if pl.closed {
            path.close_path();
        }
    }
    path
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

    #[test]
    fn superellipse_matches_circle_and_squircle() {
        let c = superellipse(0.0, 0.0, 10.0, 10.0, 2.0, 0.02);
        let s = superellipse(0.0, 0.0, 10.0, 10.0, 4.0, 0.02);
        let area = |pl: &Polyline| -> f64 {
            let mut a = 0.0;
            for i in 0..pl.pts.len() {
                let (p, q) = (pl.pts[i], pl.pts[(i + 1) % pl.pts.len()]);
                a += p.x * q.y - q.x * p.y;
            }
            0.5 * a.abs()
        };
        assert!((area(&c) - PI * 100.0).abs() < 1.0);
        // Squircle (n=4) fills more area than a circle and less than a square.
        assert!(area(&s) > PI * 100.0 + 30.0 && area(&s) < 400.0);
    }

    #[test]
    fn blob_is_closed_and_deterministic() {
        let a = blob(50.0, 50.0, 20.0, 20.0, 8, 0.25, 42);
        let b = blob(50.0, 50.0, 20.0, 20.0, 8, 0.25, 42);
        assert_eq!(a.elements(), b.elements());
        assert!(a.elements().len() >= 10);
    }

    #[test]
    fn rounded_polygon_clamps_radii_safely() {
        let tri = [Point::new(0.0, 0.0), Point::new(100.0, 0.0), Point::new(50.0, 80.0)];
        let pl = rounded_polygon(&tri, &[200.0], true, 0.05);
        assert!(pl.closed);
        assert!(pl.pts.len() >= 6);
        for p in &pl.pts {
            assert!(p.x >= -1e-6 && p.x <= 100.0 + 1e-6 && p.y >= -1e-6 && p.y <= 80.0 + 1e-6);
        }
        let bp = rounded_polygon_path(&tri, &[12.0, 0.0, 8.0], true);
        assert!(!bp.elements().is_empty());
    }
}
