//! Line work as data: polylines in document units with an ink width at every point,
//! and the small polyline helpers the generators share.

use doodla_core::Rect;

/// A point in document units.
pub type Pt = [f64; 2];

/// One line of ink: points in document units and the full ink width at each point.
/// A single point is a round dot of that diameter.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Stroke {
    /// Points along the line.
    pub pts: Vec<Pt>,
    /// Full width of the ink at each point, in document units.
    pub w: Vec<f64>,
}

impl Stroke {
    /// A round dot of diameter `d`.
    pub fn dot(x: f64, y: f64, d: f64) -> Stroke {
        Stroke { pts: vec![[x, y]], w: vec![d] }
    }

    /// A line of constant width through `pts`.
    pub fn even(pts: Vec<Pt>, width: f64) -> Stroke {
        let w = vec![width; pts.len()];
        Stroke { pts, w }
    }

    /// Length along the points.
    pub fn length(&self) -> f64 {
        length(&self.pts)
    }
}

/// Distance between two points.
#[inline]
pub fn dist(a: Pt, b: Pt) -> f64 {
    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
}

/// Length of a polyline.
pub fn length(pts: &[Pt]) -> f64 {
    pts.windows(2).map(|w| dist(w[0], w[1])).sum()
}

/// Unit normals (the tangent turned a quarter turn counterclockwise in a y-down
/// frame) at every point, from central differences.
pub fn normals(pts: &[Pt]) -> Vec<Pt> {
    let n = pts.len();
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        let a = pts[i.saturating_sub(1)];
        let b = pts[(i + 1).min(n - 1)];
        let (tx, ty) = (b[0] - a[0], b[1] - a[1]);
        let l = (tx * tx + ty * ty).sqrt();
        out.push(if l > 1e-12 { [-ty / l, tx / l] } else { [0.0, 0.0] });
    }
    out
}

/// Arc length at every point.
pub fn arc_lengths(pts: &[Pt]) -> Vec<f64> {
    let mut s = Vec::with_capacity(pts.len());
    let mut acc = 0.0;
    for i in 0..pts.len() {
        if i > 0 {
            acc += dist(pts[i - 1], pts[i]);
        }
        s.push(acc);
    }
    s
}

/// Points evenly spaced (about `step` apart) along a polyline, ends included.
pub fn resample(pts: &[Pt], step: f64) -> Vec<Pt> {
    if pts.len() < 2 || step <= 0.0 {
        return pts.to_vec();
    }
    let total = length(pts);
    let n = ((total / step).ceil() as usize).max(1);
    let h = total / n as f64;
    let mut out = Vec::with_capacity(n + 1);
    out.push(pts[0]);
    let mut seg = 0usize;
    let mut seg_start = 0.0;
    for k in 1..n {
        let target = k as f64 * h;
        while seg + 1 < pts.len() - 1 && seg_start + dist(pts[seg], pts[seg + 1]) < target {
            seg_start += dist(pts[seg], pts[seg + 1]);
            seg += 1;
        }
        let l = dist(pts[seg], pts[seg + 1]).max(1e-12);
        let t = ((target - seg_start) / l).clamp(0.0, 1.0);
        let (a, b) = (pts[seg], pts[seg + 1]);
        out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
    }
    out.push(pts[pts.len() - 1]);
    out
}

/// Chaikin corner cutting, `iters` times; open lines keep their ends.
pub fn chaikin(pts: &[Pt], closed: bool, iters: usize) -> Vec<Pt> {
    let mut cur = pts.to_vec();
    for _ in 0..iters {
        let n = cur.len();
        if n < 3 {
            break;
        }
        let mut next = Vec::with_capacity(n * 2);
        if !closed {
            next.push(cur[0]);
        }
        let segs = if closed { n } else { n - 1 };
        for i in 0..segs {
            let a = cur[i];
            let b = cur[(i + 1) % n];
            next.push([a[0] * 0.75 + b[0] * 0.25, a[1] * 0.75 + b[1] * 0.25]);
            next.push([a[0] * 0.25 + b[0] * 0.75, a[1] * 0.25 + b[1] * 0.75]);
        }
        if !closed {
            next.push(cur[n - 1]);
        } else if let Some(&f) = next.first() {
            next.push(f);
        }
        cur = next;
    }
    cur
}

/// The parameter interval `[t0, t1]` of the line `o + t * u` that lies inside `r`,
/// if any (Liang-Barsky clipping).
pub fn clip_line(o: Pt, u: Pt, r: Rect) -> Option<(f64, f64)> {
    let mut t0 = f64::NEG_INFINITY;
    let mut t1 = f64::INFINITY;
    for (p, q0, lo, hi) in [(u[0], o[0], r.x, r.x + r.w), (u[1], o[1], r.y, r.y + r.h)] {
        if p.abs() < 1e-15 {
            if q0 < lo || q0 > hi {
                return None;
            }
        } else {
            let (a, b) = ((lo - q0) / p, (hi - q0) / p);
            t0 = t0.max(a.min(b));
            t1 = t1.min(a.max(b));
        }
    }
    (t1 > t0).then_some((t0, t1))
}

/// Grows a rectangle by `m` on every side.
pub fn grow(r: Rect, m: f64) -> Rect {
    Rect::new(r.x - m, r.y - m, r.w + 2.0 * m, r.h + 2.0 * m)
}

/// Whether `p` lies inside `r`.
#[inline]
pub fn inside(r: Rect, p: Pt) -> bool {
    p[0] >= r.x && p[1] >= r.y && p[0] <= r.x + r.w && p[1] <= r.y + r.h
}

/// Splits a sampled line into the runs where the width is at least `min`, so a line
/// breaks cleanly where its tone fades to white. One-point runs are kept as dots.
pub fn split_runs(pts: &[Pt], w: &[f64], min: f64, out: &mut Vec<Stroke>) {
    let mut cur = Stroke::default();
    for (p, &wi) in pts.iter().zip(w) {
        if wi >= min {
            cur.pts.push(*p);
            cur.w.push(wi);
        } else if !cur.pts.is_empty() {
            out.push(std::mem::take(&mut cur));
        }
    }
    if !cur.pts.is_empty() {
        out.push(cur);
    }
}

/// Smooth step from 0 at `e0` to 1 at `e1`.
#[inline]
pub fn smoothstep(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Smooth 1-D value noise in -1..1 with unit feature size, from a seed and a
/// stream (one independent curve per stream).
pub fn noise1(seed: u64, stream: u64, x: f64) -> f64 {
    use doodla_core::rng::{hash, unit_f64};
    let i = x.floor();
    let t = x - i;
    let v = |k: f64| unit_f64(hash(seed, &[stream as i64, k as i64])) * 2.0 - 1.0;
    let s = t * t * (3.0 - 2.0 * t);
    v(i) + (v(i + 1.0) - v(i)) * s
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn resample_keeps_ends_and_spacing() {
        let pts = vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]];
        let r = resample(&pts, 1.0);
        assert_eq!(r.first(), Some(&[0.0, 0.0]));
        assert_eq!(r.last(), Some(&[10.0, 10.0]));
        assert_eq!(r.len(), 21);
        for w in r.windows(2) {
            assert!(dist(w[0], w[1]) <= 1.0 + 1e-9);
        }
    }

    #[test]
    fn clip_finds_the_chord() {
        let r = Rect::new(0.0, 0.0, 10.0, 10.0);
        let (a, b) = clip_line([5.0, 5.0], [1.0, 0.0], r).unwrap();
        assert!((a + 5.0).abs() < 1e-9 && (b - 5.0).abs() < 1e-9);
        assert!(clip_line([5.0, 20.0], [1.0, 0.0], r).is_none());
    }

    #[test]
    fn runs_split_where_thin() {
        let pts: Vec<Pt> = (0..6).map(|i| [i as f64, 0.0]).collect();
        let w = [1.0, 1.0, 0.0, 1.0, 0.0, 0.0];
        let mut out = Vec::new();
        split_runs(&pts, &w, 0.5, &mut out);
        assert_eq!(out.len(), 2);
        assert_eq!(out[0].pts.len(), 2);
        assert_eq!(out[1].pts.len(), 1);
    }
}
