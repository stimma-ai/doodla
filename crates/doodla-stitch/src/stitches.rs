//! Stitch layouts: where each stitch of an embroidery stitch goes.

use crate::thread::Stitch;
use doodla_core::rng::{mix64, unit_f64};
use std::f64::consts::TAU;

/// A point.
pub type P = [f64; 2];

/// A uniform random number in 0..1 for `(seed, i, k)`.
#[inline]
pub fn rand(seed: u64, i: u64, k: u64) -> f64 {
    unit_f64(mix64(seed ^ mix64(i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ k.wrapping_mul(0xc2b2_ae3d_27d4_eb4f))))
}

/// A path with arc length.
pub struct Path {
    pts: Vec<P>,
    cum: Vec<f64>,
}

impl Path {
    /// A path through `pts` (closed paths repeat their first point at the end).
    pub fn new(pts: &[P], closed: bool) -> Self {
        let mut pts = pts.to_vec();
        if closed && pts.len() > 2 {
            pts.push(pts[0]);
        }
        let mut cum = vec![0.0];
        for w in pts.windows(2) {
            cum.push(cum.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
        }
        Path { pts, cum }
    }

    /// Length.
    pub fn len(&self) -> f64 {
        *self.cum.last().unwrap_or(&0.0)
    }

    /// Whether it has no length.
    pub fn is_empty(&self) -> bool {
        self.len() <= 0.0
    }

    /// The point at arc length `s`, offset `off` to the left of travel.
    pub fn at(&self, s: f64, off: f64) -> P {
        let s = s.clamp(0.0, self.len());
        let i = self.cum.partition_point(|&c| c <= s).clamp(1, self.cum.len().max(2) - 1) - 1;
        let (a, b) = (self.pts[i], self.pts[(i + 1).min(self.pts.len() - 1)]);
        let l = (self.cum[(i + 1).min(self.cum.len() - 1)] - self.cum[i]).max(1e-12);
        let t = ((s - self.cum[i]) / l).clamp(0.0, 1.0);
        let d = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
        [a[0] + (b[0] - a[0]) * t + d[1] * off, a[1] + (b[1] - a[1]) * t - d[0] * off]
    }
}

/// Small differences in color from stitch to stitch.
pub fn vary(c: [f32; 3], seed: u64, i: u64, amount: f32) -> [f32; 3] {
    let k = 1.0 + amount * (rand(seed, i, 91) as f32 - 0.5) * 2.0;
    c.map(|v| (v * k).clamp(0.0, 1.0))
}

/// Running stitch: stitches `len` long with gaps of `gap` between.
pub fn running(p: &Path, len: f64, gap: f64, w: f64, c: [f32; 3], seed: u64) -> Vec<Stitch> {
    let mut out = Vec::new();
    let mut s = gap * 0.5;
    let mut i = 0u64;
    while s < p.len() {
        let e = (s + len * (0.92 + 0.16 * rand(seed, i, 1))).min(p.len());
        if e - s > w * 0.5 {
            out.push(Stitch::new(p.at(s, 0.0), p.at(e, 0.0), w, vary(c, seed, i, 0.04), rand(seed, i, 2) as f32));
        }
        s = e + gap;
        i += 1;
    }
    out
}

/// Backstitch: stitches end to end, each sharing its hole with the next.
pub fn back(p: &Path, len: f64, w: f64, c: [f32; 3], seed: u64) -> Vec<Stitch> {
    let n = ((p.len() / len).round() as usize).max(1);
    let l = p.len() / n as f64;
    (0..n)
        .map(|i| {
            let s0 = i as f64 * l + w * 0.1;
            let s1 = (i + 1) as f64 * l - w * 0.1;
            Stitch::new(p.at(s0, 0.0), p.at(s1, 0.0), w, vary(c, seed, i as u64, 0.04), rand(seed, i as u64, 2) as f32)
        })
        .collect()
}

/// Stem stitch: overlapping slanted stitches, each starting halfway along the last,
/// which reads as a twisted rope.
pub fn stem(p: &Path, len: f64, w: f64, c: [f32; 3], seed: u64) -> Vec<Stitch> {
    let step = len * 0.5;
    let n = ((p.len() - len) / step).ceil().max(1.0) as usize;
    (0..n)
        .map(|i| {
            let s0 = i as f64 * step;
            let s1 = (s0 + len).min(p.len());
            Stitch::new(
                p.at(s0, -w * 0.45),
                p.at(s1, w * 0.45),
                w,
                vary(c, seed, i as u64, 0.04),
                rand(seed, i as u64, 2) as f32,
            )
        })
        .collect()
}

/// Chain stitch: a chain of teardrop loops, each anchored inside the last.
pub fn chain(p: &Path, len: f64, w: f64, c: [f32; 3], seed: u64) -> Vec<Stitch> {
    let n = ((p.len() / len).round() as usize).max(1);
    let l = p.len() / n as f64;
    let mut out = Vec::new();
    for i in 0..n {
        let s0 = i as f64 * l;
        let half = l * 0.36;
        // A loop as a ring of short pieces, open at its start.
        let m = 12;
        let mut prev: Option<P> = None;
        for k in 0..=m {
            let t = k as f64 / m as f64;
            let a = TAU * t;
            // Teardrop: narrow at the anchor, round at the far end.
            let along = l * 0.5 * (1.0 - a.cos()) * 1.05;
            let across = half * a.sin() * (0.5 * (1.0 - a.cos())).sqrt();
            let q = p.at(s0 + along.min(l * 1.05), across);
            if let Some(pq) = prev {
                let mut st =
                    Stitch::new(pq, q, w, vary(c, seed, i as u64, 0.04), rand(seed, (i * 64 + k) as u64, 2) as f32);
                st.dive_a = k == 1;
                st.dive_b = k == m;
                out.push(st);
            }
            prev = Some(q);
        }
    }
    out
}

/// A French knot: a tight bump of wrapped thread.
pub fn knot(c0: P, r: f64, w: f64, c: [f32; 3], seed: u64, id: u64) -> Vec<Stitch> {
    let mut out = Vec::new();
    let a0 = TAU * rand(seed, id, 5);
    // Wraps: short arcs around the center, then one across the top.
    for k in 0..7 {
        let a = a0 + TAU * k as f64 / 7.0;
        let rr = r * 0.55;
        let p0 = [c0[0] + rr * a.cos(), c0[1] + rr * a.sin()];
        let a1 = a + TAU / 5.0;
        let p1 = [c0[0] + rr * a1.cos(), c0[1] + rr * a1.sin()];
        let mut st = Stitch::new(p0, p1, w, vary(c, seed, id * 16 + k, 0.06), rand(seed, id * 16 + k, 2) as f32);
        st.dive_a = false;
        st.dive_b = false;
        out.push(st);
    }
    let a = a0 + 0.7;
    out.push(Stitch::new(
        [c0[0] - r * 0.35 * a.cos(), c0[1] - r * 0.35 * a.sin()],
        [c0[0] + r * 0.35 * a.cos(), c0[1] + r * 0.35 * a.sin()],
        w,
        vary(c, seed, id * 16 + 9, 0.06),
        0.3,
    ));
    out
}

/// Satin stitch: the shape filled with parallel stitches at `angle`, each from edge
/// to edge, `w * 0.9` apart; spans longer than `max_len` are split in a brick
/// pattern (as long satin would snag).
pub fn satin(poly: &[Vec<P>], angle: f64, w: f64, max_len: f64, c: [f32; 3], seed: u64) -> Vec<Stitch> {
    let (sa, ca) = angle.sin_cos();
    // Rotate so stitches run along +x.
    let rot = |p: P| -> P { [p[0] * ca + p[1] * sa, -p[0] * sa + p[1] * ca] };
    let back = |p: P| -> P { [p[0] * ca - p[1] * sa, p[0] * sa + p[1] * ca] };
    let rings: Vec<Vec<P>> = poly.iter().map(|r| r.iter().map(|&p| rot(p)).collect()).collect();
    let (mut y0, mut y1) = (f64::INFINITY, f64::NEG_INFINITY);
    for r in &rings {
        for p in r {
            y0 = y0.min(p[1]);
            y1 = y1.max(p[1]);
        }
    }
    let gap = w * 0.88;
    let mut out = Vec::new();
    let mut row = 0u64;
    let mut y = y0 + gap * 0.5;
    while y < y1 {
        // Crossings of this scanline with the outline, even-odd.
        let mut xs: Vec<f64> = Vec::new();
        for r in &rings {
            let n = r.len();
            for i in 0..n {
                let (a, b) = (r[i], r[(i + 1) % n]);
                if (a[1] <= y) != (b[1] <= y) {
                    xs.push(a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
                }
            }
        }
        xs.sort_by(|a, b| a.partial_cmp(b).unwrap());
        for pair in xs.chunks_exact(2) {
            let (xa, xb) = (pair[0], pair[1]);
            let span = xb - xa;
            if span < w * 0.4 {
                continue;
            }
            let pieces = (span / max_len).ceil().max(1.0) as usize;
            let shift = if pieces > 1 && row % 2 == 1 { 0.5 } else { 0.0 };
            let mut cuts: Vec<f64> = vec![xa];
            for k in 1..pieces {
                let f = ((k as f64 - shift) / pieces as f64).clamp(0.05, 0.95);
                cuts.push(xa + span * f);
            }
            cuts.push(xb);
            for (k, seg) in cuts.windows(2).enumerate() {
                let j = row * 64 + k as u64;
                // Edges of satin are a touch irregular.
                let ea = seg[0] + w * 0.15 * (rand(seed, j, 3) - 0.5);
                let eb = seg[1] + w * 0.15 * (rand(seed, j, 4) - 0.5);
                let yy = y + w * 0.08 * (rand(seed, j, 6) - 0.5);
                out.push(Stitch::new(
                    back([ea, yy]),
                    back([eb, yy]),
                    w,
                    vary(c, seed, j, 0.03),
                    rand(seed, j, 2) as f32,
                ));
            }
        }
        row += 1;
        y += gap;
    }
    out
}

/// Blanket stitch along a path: a thread along the edge with legs every `step`
/// reaching `depth` inward (to the right of travel).
pub fn blanket(p: &Path, step: f64, depth: f64, w: f64, c: [f32; 3], seed: u64) -> Vec<Stitch> {
    let n = ((p.len() / step).round() as usize).max(1);
    let l = p.len() / n as f64;
    let mut out = Vec::new();
    for i in 0..n {
        let s = i as f64 * l;
        let mut edge = Stitch::new(
            p.at(s, 0.0),
            p.at(s + l, 0.0),
            w,
            vary(c, seed, i as u64, 0.04),
            rand(seed, i as u64, 2) as f32,
        );
        edge.dive_a = false;
        edge.dive_b = false;
        out.push(edge);
        out.push(Stitch::new(
            p.at(s + l, -depth),
            p.at(s + l, 0.0),
            w,
            vary(c, seed, i as u64 + 7777, 0.04),
            rand(seed, i as u64, 3) as f32,
        ));
    }
    out
}

/// Zigzag (or dense satin when `step` is about the thread width) along a path,
/// `width` across, centered on it.
pub fn zigzag(p: &Path, step: f64, width: f64, w: f64, c: [f32; 3], seed: u64) -> Vec<Stitch> {
    let n = ((p.len() / step).round() as usize).max(1);
    let l = p.len() / n as f64;
    (0..n)
        .map(|i| {
            let s = i as f64 * l;
            let side = if i % 2 == 0 { 1.0 } else { -1.0 };
            Stitch::new(
                p.at(s, side * width * 0.5),
                p.at(s + l, -side * width * 0.5),
                w,
                vary(c, seed, i as u64, 0.03),
                rand(seed, i as u64, 2) as f32,
            )
        })
        .collect()
}

/// A cross: the lower stitch from bottom-left to top-right, then the upper one from
/// top-left to bottom-right, corner hole to corner hole of a cell `s` wide at `o`.
pub fn cross(o: P, s: f64, w: f64, c: [f32; 3], seed: u64, id: u64) -> [Stitch; 2] {
    let inset = s * 0.08;
    let (x0, y0, x1, y1) = (o[0] + inset, o[1] + inset, o[0] + s - inset, o[1] + s - inset);
    [
        Stitch::new([x0, y1], [x1, y0], w, vary(c, seed, id * 2, 0.035), rand(seed, id, 1) as f32),
        Stitch::new([x0, y0], [x1, y1], w, vary(c, seed, id * 2 + 1, 0.035), rand(seed, id, 2) as f32),
    ]
}
