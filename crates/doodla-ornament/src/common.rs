//! Shared geometry: random numbers, clipping to a rectangle, polygons, and laying a
//! straight motif along a curved path.

use doodla_core::rng::{mix64, unit_f64};
use doodla_core::{Color, Layer, Rect};
use doodla_vector::{Affine, Cap, FillRule, Join, Paint, Point, Polyline, StrokeStyle};

/// A uniform random number in 0..1 for `(seed, i, k)`.
#[inline]
pub fn rand(seed: u64, i: u64, k: u64) -> f64 {
    unit_f64(mix64(seed ^ mix64(i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ k.wrapping_mul(0xc2b2_ae3d_27d4_eb4f))))
}

/// A point.
pub type P = [f64; 2];

/// Clips a polyline to a rectangle, returning the pieces inside.
pub fn clip_line(pts: &[P], closed: bool, r: Rect) -> Vec<Vec<P>> {
    let n = pts.len();
    if n < 2 {
        return Vec::new();
    }
    let inside = |p: P| p[0] >= r.x && p[0] <= r.x + r.w && p[1] >= r.y && p[1] <= r.y + r.h;
    if pts.iter().all(|&p| inside(p)) {
        let mut v = pts.to_vec();
        if closed {
            v.push(pts[0]);
        }
        return vec![v];
    }
    let segs = if closed { n } else { n - 1 };
    let mut out: Vec<Vec<P>> = Vec::new();
    let mut cur: Vec<P> = Vec::new();
    for i in 0..segs {
        let (a, b) = (pts[i], pts[(i + 1) % n]);
        // Liang-Barsky.
        let d = [b[0] - a[0], b[1] - a[1]];
        let (mut t0, mut t1) = (0.0f64, 1.0f64);
        let mut ok = true;
        for (p, q) in [(-d[0], a[0] - r.x), (d[0], r.x + r.w - a[0]), (-d[1], a[1] - r.y), (d[1], r.y + r.h - a[1])] {
            if p.abs() < 1e-15 {
                if q < 0.0 {
                    ok = false;
                }
            } else {
                let t = q / p;
                if p < 0.0 {
                    t0 = t0.max(t);
                } else {
                    t1 = t1.min(t);
                }
            }
        }
        if !ok || t0 > t1 {
            if cur.len() >= 2 {
                out.push(std::mem::take(&mut cur));
            }
            cur.clear();
            continue;
        }
        let p0 = [a[0] + d[0] * t0, a[1] + d[1] * t0];
        let p1 = [a[0] + d[0] * t1, a[1] + d[1] * t1];
        if cur.is_empty() || t0 > 0.0 {
            if cur.len() >= 2 {
                out.push(std::mem::take(&mut cur));
            }
            cur = vec![p0];
        }
        cur.push(p1);
        if t1 < 1.0 {
            out.push(std::mem::take(&mut cur));
        }
    }
    if cur.len() >= 2 {
        out.push(cur);
    }
    // A closed line clipped once wraps around its start: join the first and last.
    if closed && out.len() >= 2 {
        let first = out[0][0];
        let last = *out[out.len() - 1].last().unwrap();
        if (first[0] - last[0]).abs() < 1e-9 && (first[1] - last[1]).abs() < 1e-9 && inside(pts[0]) {
            let head = out.remove(0);
            out.last_mut().unwrap().extend(head.into_iter().skip(1));
        }
    }
    out
}

/// Clips a polygon to a rectangle (Sutherland-Hodgman).
pub fn clip_polygon(poly: &[P], r: Rect) -> Vec<P> {
    let mut out = poly.to_vec();
    let edges: [(usize, f64, bool); 4] = [(0, r.x, true), (0, r.x + r.w, false), (1, r.y, true), (1, r.y + r.h, false)];
    for (axis, v, keep_above) in edges {
        if out.is_empty() {
            break;
        }
        let input = std::mem::take(&mut out);
        let ins = |p: &P| if keep_above { p[axis] >= v } else { p[axis] <= v };
        for i in 0..input.len() {
            let (a, b) = (input[i], input[(i + 1) % input.len()]);
            let (ia, ib) = (ins(&a), ins(&b));
            if ia {
                out.push(a);
            }
            if ia != ib {
                let t = (v - a[axis]) / (b[axis] - a[axis]);
                out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            }
        }
    }
    out
}

/// Fills polygons with a color.
pub fn fill(layer: &mut Layer, polys: &[Vec<P>], color: Color) {
    let pls: Vec<Polyline> = polys
        .iter()
        .filter(|p| p.len() >= 3)
        .map(|p| Polyline::from_points(p.iter().map(|q| Point::new(q[0], q[1])).collect(), true))
        .collect();
    if pls.is_empty() || color.a <= 0.0 {
        return;
    }
    doodla_vector::fill_polylines(layer, &pls, &Paint::solid(color), Affine::IDENTITY, FillRule::NonZero);
}

/// Strokes polylines with a color.
pub fn stroke(layer: &mut Layer, lines: &[(Vec<P>, bool)], width: f64, color: Color, cap: Cap, join: Join) {
    let pls: Vec<Polyline> = lines
        .iter()
        .filter(|(p, _)| p.len() >= 2)
        .map(|(p, c)| Polyline::from_points(p.iter().map(|q| Point::new(q[0], q[1])).collect(), *c))
        .collect();
    if pls.is_empty() || width <= 0.0 || color.a <= 0.0 {
        return;
    }
    let style = StrokeStyle { width, cap, join, ..Default::default() };
    doodla_vector::stroke_polylines(layer, &pls, &Paint::solid(color), &style, Affine::IDENTITY);
}

/// A circle as a polygon.
pub fn circle(c: P, r: f64, n: usize) -> Vec<P> {
    (0..n)
        .map(|i| {
            let a = std::f64::consts::TAU * i as f64 / n as f64;
            [c[0] + r * a.cos(), c[1] + r * a.sin()]
        })
        .collect()
}

/// Lighter (`k` > 0) or darker (`k` < 0) by mixing with white or black.
pub fn shade(c: Color, k: f32) -> Color {
    let t = if k > 0.0 { 1.0 } else { 0.0 };
    let k = k.abs();
    Color::rgba(c.r + (t - c.r) * k, c.g + (t - c.g) * k, c.b + (t - c.b) * k, c.a)
}

/// A path to lay motifs along: arc length, points and normals.
pub struct Track {
    pts: Vec<P>,
    cum: Vec<f64>,
    closed: bool,
}

impl Track {
    /// A track along `pts`.
    pub fn new(pts: Vec<P>, closed: bool) -> Self {
        let mut pts = pts;
        if closed {
            pts.push(pts[0]);
        }
        let mut cum = vec![0.0];
        for w in pts.windows(2) {
            let d = (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
            cum.push(cum.last().unwrap() + d);
        }
        Track { pts, cum, closed }
    }

    /// Total length.
    pub fn len(&self) -> f64 {
        *self.cum.last().unwrap()
    }

    /// Whether the track has no length.
    pub fn is_empty(&self) -> bool {
        self.len() <= 0.0
    }

    /// The point `v` off the track at arc length `u`, measured along the normal that
    /// points left of the direction of travel (outward on a clockwise rectangle in
    /// y-down coordinates).
    pub fn at(&self, u: f64, v: f64) -> P {
        let total = self.len();
        let u = if self.closed { u.rem_euclid(total.max(1e-12)) } else { u.clamp(0.0, total) };
        let i = self.cum.partition_point(|&c| c <= u).clamp(1, self.cum.len() - 1) - 1;
        let (a, b) = (self.pts[i], self.pts[i + 1]);
        let len = (self.cum[i + 1] - self.cum[i]).max(1e-12);
        let t = ((u - self.cum[i]) / len).clamp(0.0, 1.0);
        let d = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
        let n = [d[1], -d[0]];
        [a[0] + (b[0] - a[0]) * t + n[0] * v, a[1] + (b[1] - a[1]) * t + n[1] * v]
    }
}

/// The centerline of a rectangle inset by `inset`, clockwise from the top-left
/// corner, with corners rounded by `round`.
pub fn rect_track(r: Rect, inset: f64, round: f64, per_corner: usize) -> Vec<P> {
    let (x0, y0, x1, y1) = (r.x + inset, r.y + inset, r.x + r.w - inset, r.y + r.h - inset);
    let rr = round.min((x1 - x0) * 0.5).min((y1 - y0) * 0.5).max(0.0);
    let corners = [
        ([x1 - rr, y0 + rr], -90.0f64),
        ([x1 - rr, y1 - rr], 0.0),
        ([x0 + rr, y1 - rr], 90.0),
        ([x0 + rr, y0 + rr], 180.0),
    ];
    let mut out = Vec::new();
    for (c, a0) in corners {
        if rr <= 0.0 {
            out.push(c);
            continue;
        }
        for k in 0..=per_corner {
            let a = (a0 + 90.0 * k as f64 / per_corner as f64).to_radians();
            out.push([c[0] + rr * a.cos(), c[1] + rr * a.sin()]);
        }
    }
    out
}
