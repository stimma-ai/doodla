//! Creases: lines where the sheet was folded or crumpled and the ink has cracked
//! off along the ridge, with a fine dark line in the fold and the two sides
//! catching the light a little differently.

use crate::common::{Fbm, Grid, rand, smoothstep};

use doodla_core::{Rect, par};

/// One crease.
#[derive(Clone, Debug)]
pub struct Crease {
    /// Start.
    pub p0: (f64, f64),
    /// End.
    pub p1: (f64, f64),
    /// How far the middle bows off the straight line (signed).
    pub bow: f64,
    /// Whether it fades out toward its ends (a crumple) or runs edge to edge (a fold).
    pub taper: bool,
    /// Strength 0..1.
    pub k: f32,
}

/// Fold lines: the sheet folded in half, thirds or quarters (and opened again).
pub fn folds(pattern: &str, r: Rect) -> Vec<Crease> {
    let (x0, y0, x1, y1) = (r.x, r.y, r.x + r.w, r.y + r.h);
    let pad = r.w.max(r.h) * 0.02;
    let h = |y: f64| Crease { p0: (x0 - pad, y), p1: (x1 + pad, y), bow: 0.0, taper: false, k: 1.0 };
    let v = |x: f64| Crease { p0: (x, y0 - pad), p1: (x, y1 + pad), bow: 0.0, taper: false, k: 1.0 };
    let tall = r.h >= r.w;
    match pattern {
        "half" => vec![if tall { h(y0 + r.h * 0.5) } else { v(x0 + r.w * 0.5) }],
        "thirds" => {
            if tall {
                vec![h(y0 + r.h / 3.0), h(y0 + r.h * 2.0 / 3.0)]
            } else {
                vec![v(x0 + r.w / 3.0), v(x0 + r.w * 2.0 / 3.0)]
            }
        }
        "quarters" => vec![h(y0 + r.h * 0.5), v(x0 + r.w * 0.5)],
        "eighths" => vec![h(y0 + r.h * 0.5), v(x0 + r.w * 0.25), v(x0 + r.w * 0.5), v(x0 + r.w * 0.75)],
        _ => Vec::new(),
    }
}

/// `n` random crumple creases across `r`: long, a little bowed, tapering out.
pub fn random(n: usize, r: Rect, seed: u64) -> Vec<Crease> {
    let diag = (r.w * r.w + r.h * r.h).sqrt();
    (0..n)
        .map(|i| {
            let i = i as u64;
            let cx = r.x + r.w * (0.1 + 0.8 * rand(seed, i, 1));
            let cy = r.y + r.h * (0.1 + 0.8 * rand(seed, i, 2));
            let ang = std::f64::consts::PI * rand(seed, i, 3);
            let len = diag * (0.25 + 0.45 * rand(seed, i, 4));
            let (s, c) = ang.sin_cos();
            Crease {
                p0: (cx - c * len * 0.5, cy - s * len * 0.5),
                p1: (cx + c * len * 0.5, cy + s * len * 0.5),
                bow: len * 0.06 * (rand(seed, i, 5) - 0.5),
                taper: true,
                k: (0.55 + 0.45 * rand(seed, i, 6)) as f32,
            }
        })
        .collect()
}

/// Coverage of lost chips at `(x, y)`: the plane is cut into cells around jittered
/// points `cell` apart, and the cell holding the point is lost when its random draw
/// falls under `odds(center)`. The edge between a lost and a kept cell is
/// antialiased over a pixel `px` wide.
fn chip(x0: f64, y0: f64, cell: f64, px: f64, seed: u64, warp: &Fbm, odds: impl Fn(f64, f64) -> f32) -> f32 {
    // A little warp makes the chips' edges ragged rather than straight.
    let (x, y) = (
        x0 + (warp.at(x0, y0) as f64 - 0.5) * cell * 0.9,
        y0 + (warp.at(y0 + 31.7, x0 - 11.3) as f64 - 0.5) * cell * 0.9,
    );
    let (gx, gy) = ((x / cell).floor() as i64, (y / cell).floor() as i64);
    let mut best = [(f64::INFINITY, 0i64, 0i64, 0.0f64, 0.0f64); 2];
    for j in gy - 1..=gy + 1 {
        for i in gx - 1..=gx + 1 {
            let cx = (i as f64 + rand(seed ^ 0xc41b, (i as u64) << 32 ^ j as u64 & 0xffff_ffff, 1)) * cell;
            let cy = (j as f64 + rand(seed ^ 0xc41b, (i as u64) << 32 ^ j as u64 & 0xffff_ffff, 2)) * cell;
            let d = (cx - x).powi(2) + (cy - y).powi(2);
            if d < best[0].0 {
                best[1] = best[0];
                best[0] = (d, i, j, cx, cy);
            } else if d < best[1].0 {
                best[1] = (d, i, j, cx, cy);
            }
        }
    }
    let lost = |b: &(f64, i64, i64, f64, f64)| -> f32 {
        let r = rand(seed ^ 0x5eed, (b.1 as u64) << 32 ^ b.2 as u64 & 0xffff_ffff, 3) as f32;
        if r < odds(b.3, b.4) { 1.0 } else { 0.0 }
    };
    let (a, b) = (lost(&best[0]), lost(&best[1]));
    if a == b {
        return a;
    }
    // Distance to the shared edge (the bisector of the two points).
    let (p, q) = ((best[0].3, best[0].4), (best[1].3, best[1].4));
    let l = ((q.0 - p.0).powi(2) + (q.1 - p.1).powi(2)).sqrt().max(1e-12);
    let e = ((q.0 - p.0) * (q.0 + p.0 - 2.0 * x) + (q.1 - p.1) * (q.1 + p.1 - 2.0 * y)) / (2.0 * l);
    let t = (0.5 + e / px).clamp(0.0, 1.0) as f32;
    b + (a - b) * t
}

/// Per-pixel effects of the creases: ink lifted along the crack, darkening in the
/// fold line, and a light factor (1 flat, above 1 lit side, below 1 shaded side).
pub struct Effects {
    /// Ink lifted 0..1.
    pub lift: Vec<f32>,
    /// Darkening 0..1.
    pub dark: Vec<f32>,
    /// Light factor.
    pub light: Vec<f32>,
}

/// Works out the creases' effects on the grid. `width` is the width of the cracked
/// band, `strength` scales everything (per pixel), `light` is the page direction
/// the light comes from.
pub fn effects(g: &Grid, creases: &[Crease], width: f64, strength: &[f32], light: f64, seed: u64) -> Effects {
    let n = g.w * g.h;
    let mut lift = vec![0.0f32; n];
    let mut dark = vec![0.0f32; n];
    let mut lit = vec![1.0f32; n];
    let crack = Fbm::new(seed ^ 0x51ab, width * 2.5, 3.0, 0.45, g);
    let fleck = Fbm::new(seed ^ 0x77f1, width * 0.45, 3.0, 0.5, g);
    let ragged = Fbm::new(seed ^ 0x4a99, width * 0.25, 3.0, 0.6, g);
    let (ls, lc) = light.sin_cos();
    let reach = width * 10.0;
    let prepared: Vec<(f64, f64, f64, f64, f64, f64, f64)> = creases
        .iter()
        .map(|c| {
            let (dx, dy) = (c.p1.0 - c.p0.0, c.p1.1 - c.p0.1);
            let len = (dx * dx + dy * dy).sqrt().max(1e-9);
            (c.p0.0, c.p0.1, dx / len, dy / len, len, c.bow, c.k as f64)
        })
        .collect();
    let mut fx = vec![[0.0f32, 0.0, 1.0]; n];
    par::rows_mut(&mut fx, g.w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (px, py) = g.at(x, y);
            let k0 = strength[y * g.w + x];
            if k0 <= 0.0 {
                continue;
            }
            for (ci, &(ax, ay, ux, uy, len, bow, ck)) in prepared.iter().enumerate() {
                let (rx, ry) = (px - ax, py - ay);
                let t = (rx * ux + ry * uy) / len;
                if !(-0.02..=1.02).contains(&t) {
                    continue;
                }
                let s = -rx * uy + ry * ux - bow * 4.0 * t * (1.0 - t);
                if s.abs() > reach {
                    continue;
                }
                let taper = if creases[ci].taper {
                    let e = (4.0 * t * (1.0 - t)).clamp(0.0, 1.0);
                    (e * e) as f32
                } else {
                    1.0
                };
                let k = k0 * ck as f32 * taper;
                // The cracked band wanders in width along the line.
                let along = (ax + ux * t * len, ay + uy * t * len);
                let hw = width * 0.5 * (0.3 + 1.2 * crack.at(along.0, along.1)) as f64;
                let a = (s.abs() / hw.max(1e-9)) as f32;
                // Ink flakes off in angular chips: a thin bare line along the ridge,
                // then whole chips (cells of a jittered grid) lost with odds that
                // fall away from the ridge, their edges straight and sharp.
                let fl = fleck.at(px, py);
                let bare = smoothstep(0.32, 0.12, a);
                let chips = chip(px, py, width * 0.3, g.d, seed, &ragged, |cx, cy| {
                    let (rx, ry) = (cx - ax, cy - ay);
                    let tc = (rx * ux + ry * uy) / len;
                    let sc = (-rx * uy + ry * ux - bow * 4.0 * tc * (1.0 - tc)).abs();
                    ((1.0 - sc / (hw * 1.5)).clamp(0.0, 1.0) as f32).powf(1.2) * 0.8
                });
                let cracked = bare.max(chips);
                o[0] = 1.0 - (1.0 - o[0]) * (1.0 - (k * cracked).min(1.0));
                // The fine shadow in the fold itself, and dirt worked into it.
                let core = (-(s / (width * 0.1)).powi(2)).exp() as f32;
                let dirt = (-(s / (width * 0.6)).powi(2)).exp() as f32 * 0.25;
                o[1] = o[1].max(k * (core * 0.45 + dirt * fl));
                // The two sides tilt opposite ways to the light.
                let face = (-uy * lc + ux * ls) as f32 * (s.signum() as f32);
                let fall = (-(s.abs() / (width * 4.0))).exp() as f32;
                o[2] *= 1.0 + 0.12 * k * face * fall;
            }
        }
    });
    for (i, v) in fx.iter().enumerate() {
        lift[i] = v[0];
        dark[i] = v[1];
        lit[i] = v[2];
    }
    Effects { lift, dark, light: lit }
}
