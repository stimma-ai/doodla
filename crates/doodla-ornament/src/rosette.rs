//! Rosettes: round ornaments built about a center.

use crate::common::{P, circle};
use std::f64::consts::{PI, TAU};

/// Interlaced lines of a star rosette: the star polygon {n/k} (one or several
/// closed polygons), an inner ring through the star's crossings and an outer ring
/// through its tips.
pub fn star_lines(c: P, r: f64, n: usize, k: usize, a0: f64) -> Vec<Vec<P>> {
    let k = k.clamp(1, (n.saturating_sub(1)) / 2).max(1);
    let g = gcd(n, k);
    let tip = r * 0.86;
    let mut out = Vec::new();
    for s in 0..g {
        let mut poly = Vec::new();
        let mut i = s;
        for _ in 0..n / g {
            let a = a0 + TAU * i as f64 / n as f64 - PI / 2.0;
            poly.push([c[0] + tip * a.cos(), c[1] + tip * a.sin()]);
            i = (i + k) % n;
        }
        out.push(poly);
    }
    out.push(circle(c, r, 180));
    // A ring through the middle of the star crosses each line twice.
    let inner = tip * (PI * k as f64 / n as f64).cos() * 0.9;
    if inner > r * 0.15 {
        out.push(circle(c, inner, 120));
    }
    out
}

/// Interlaced circles of a petal rosette: `n` circles around the center overlapping
/// into petals, with an outer ring.
pub fn petal_lines(c: P, r: f64, n: usize, a0: f64) -> Vec<Vec<P>> {
    let ring = r * 0.4;
    let rad = r * 0.56;
    let mut out: Vec<Vec<P>> = (0..n)
        .map(|i| {
            let a = a0 + TAU * i as f64 / n as f64 - PI / 2.0;
            circle([c[0] + ring * a.cos(), c[1] + ring * a.sin()], rad, 96)
        })
        .collect();
    out.push(circle(c, r, 180));
    out
}

/// A pointed petal from radius `r0` to `r1` along angle `a`, `half` radians wide at
/// its widest.
pub fn petal(c: P, a: f64, r0: f64, r1: f64, half: f64, bulge: f64) -> Vec<P> {
    let m = 24;
    let mut out = Vec::with_capacity(2 * m + 2);
    let (sa, ca) = a.sin_cos();
    let len = r1 - r0;
    // Width along the petal: rounded near the base, pointed at the tip.
    let width = |t: f64| (t.powf(0.6) * (1.0 - t).powf(0.9 * bulge)) * 1.9;
    for side in [1.0, -1.0] {
        for i in 0..=m {
            let t = if side > 0.0 { i as f64 / m as f64 } else { 1.0 - i as f64 / m as f64 };
            let along = r0 + len * t;
            let across = side * width(t) * half * (r0 + len * 0.5);
            out.push([c[0] + ca * along - sa * across, c[1] + sa * along + ca * across]);
        }
    }
    out
}

/// A kite-shaped ray of a compass rose, split down its middle: the left and right
/// halves (for light and shade).
pub fn ray(c: P, a: f64, r0: f64, r1: f64, half: f64) -> (Vec<P>, Vec<P>) {
    let (sa, ca) = a.sin_cos();
    let at = |along: f64, across: f64| -> P { [c[0] + ca * along - sa * across, c[1] + sa * along + ca * across] };
    let w = r0 * half.tan();
    let tip = at(r1, 0.0);
    let base = at(0.0, 0.0);
    (vec![base, at(r0, w), tip], vec![base, tip, at(r0, -w)])
}

fn gcd(a: usize, b: usize) -> usize {
    if b == 0 { a } else { gcd(b, a % b) }
}
