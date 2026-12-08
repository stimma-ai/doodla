//! Borders: motifs repeated along a band, around a rectangle or along any path.
//!
//! Every motif is drawn in band coordinates (u along the band, v across it, v = 0
//! on the centerline) and mapped onto the track, so the same motif follows a
//! straight side, a rounded corner or a curve.

use crate::common::{P, Track};

/// Border styles.
pub const STYLES: [&str; 8] = ["meander", "rope", "braid", "knot", "beads", "dentil", "chevron", "scallop"];

/// The Greek key: one continuous line, one period `p` long and `h` tall across the
/// band, as points in band coordinates starting at `u0`. The line runs along the
/// bottom, turns up the left, across the top, down, back left and down into the
/// bottom again: each period hooks once.
pub fn meander(u0: f64, periods: usize, p: f64, h: f64) -> Vec<P> {
    // A 6 x 4 grid per period: equal line and gap widths when the line is 1 unit.
    let ux = p / 6.0;
    let uy = h / 4.0;
    let y = |g: f64| (g - 2.0) * uy;
    let mut out = vec![[u0, y(0.0)]];
    for k in 0..periods {
        let x = |g: f64| u0 + k as f64 * p + g * ux;
        out.extend([
            [x(0.0), y(4.0)],
            [x(4.0), y(4.0)],
            [x(4.0), y(2.0)],
            [x(2.0), y(2.0)],
            [x(2.0), y(0.0)],
            [x(6.0), y(0.0)],
        ]);
    }
    out
}

/// A zigzag: one peak per period.
pub fn chevron(u0: f64, periods: usize, p: f64, h: f64) -> Vec<P> {
    let mut out = vec![[u0, -h * 0.5]];
    for k in 0..periods {
        let x = u0 + k as f64 * p;
        out.push([x + p * 0.5, h * 0.5]);
        out.push([x + p, -h * 0.5]);
    }
    out
}

/// Scallops: a row of half circles opening inward (polygons).
pub fn scallops(u0: f64, periods: usize, p: f64, h: f64) -> Vec<Vec<P>> {
    (0..periods)
        .map(|k| {
            let cx = u0 + (k as f64 + 0.5) * p;
            let r = p * 0.5;
            let mut poly = Vec::new();
            for i in 0..=24 {
                let a = std::f64::consts::PI * i as f64 / 24.0;
                poly.push([cx - r * a.cos(), -h * 0.5 + (r.min(h)) * a.sin()]);
            }
            poly
        })
        .collect()
}

/// Strands twisting along the band: `n` strands with phases spread evenly, `turns`
/// full twists over the band's length `len`, swinging `amp` either side.
pub fn twist(n: usize, len: f64, turns: usize, amp: f64, samples_per_turn: usize) -> Vec<Vec<P>> {
    let m = (turns * samples_per_turn).max(8);
    (0..n)
        .map(|s| {
            let ph = std::f64::consts::TAU * s as f64 / n as f64;
            (0..m)
                .map(|i| {
                    let t = i as f64 / m as f64;
                    let u = t * len;
                    [u, amp * (std::f64::consts::TAU * turns as f64 * t + ph).sin()]
                })
                .collect()
        })
        .collect()
}

/// Maps band points onto a track.
pub fn map(track: &Track, pts: &[P]) -> Vec<P> {
    pts.iter().map(|p| track.at(p[0], p[1])).collect()
}

/// Maps a band polyline onto a track, adding points along long straight runs so
/// they bend with the track.
pub fn map_dense(track: &Track, pts: &[P], step: f64) -> Vec<P> {
    let mut out = Vec::new();
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let d = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let k = (d / step).ceil().max(1.0) as usize;
        for i in 0..k {
            let t = i as f64 / k as f64;
            out.push(track.at(a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t));
        }
    }
    if let Some(l) = pts.last() {
        out.push(track.at(l[0], l[1]));
    }
    out
}
