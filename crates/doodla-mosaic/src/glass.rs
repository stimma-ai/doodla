//! Stained glass: colored glass pieces held in lead came, lit from behind.
//!
//! From a picture, the glass follows its color areas: the picture is softened and
//! reduced to a small set of glass colors, and lead runs wherever the color
//! changes (found as the place where the two nearest glass colors are equally near,
//! so the lead runs as smooth curves rather than pixel steps). Large areas are cut
//! into pieces of about `size` by straight cuts, as glaziers cut sheet glass. Without
//! a picture the pieces are a quarry lattice of diamonds, a rose window or random
//! cells. Each piece gets its own sheet of glass (slightly different in color), with
//! the texture of the kind of glass, and is lit by light shining through it, which
//! also glows over the edges of the lead. Lead is dark, rounded, and soldered where
//! three pieces meet; details can be painted on in dark glass paint.

use crate::common::{Buckets, Fbm, P, Work, bilinear3, kmeans, lab, lab_grid, nearest, rand, rgb, smoothstep};
use doodla_core::color::{linear_to_srgb, srgb_to_linear};
use doodla_core::{Layer, Rect, par};
use std::f64::consts::{PI, TAU};

/// How much lightness counts against hue when a picture is cut into pieces.
const LIGHTNESS_WEIGHT: f32 = 0.45;

/// A weighted OKLab color back to plain OKLab.
fn unweigh(c: [f32; 3]) -> [f32; 3] {
    [c[0] / LIGHTNESS_WEIGHT, c[1], c[2]]
}

/// Glass kinds.
pub const KINDS: [&str; 4] = ["cathedral", "antique", "opalescent", "flat"];
/// Layouts without a picture, and from a picture.
pub const PATTERNS: [&str; 4] = ["picture", "diamonds", "rose", "cells"];

/// Settings for [`stained_glass`].
pub struct Glass {
    /// How pieces are laid out.
    pub pattern: String,
    /// Typical piece size, document units.
    pub size: f64,
    /// Lead width, document units.
    pub lead: f64,
    /// Glass kind.
    pub kind: String,
    /// Strength of the light behind, 0 dark to 1 bright day.
    pub backlight: f32,
    /// Paint detail from the picture's edges, 0..1.
    pub paint: f32,
    /// Number of glass colors for a picture.
    pub colors: usize,
    /// Glass palette for patterns (sRGB), or None for the default.
    pub palette: Option<Vec<[f32; 3]>>,
    /// Center of a rose window.
    pub center: P,
    /// Whether a picture was given (cells take their colors from it).
    pub has_source: bool,
    /// Seed.
    pub seed: u64,
}

/// What a pixel is part of: a piece id and the distance to the nearest lead line
/// (the middle of the lead), and whether it is close to a joint of three pieces.
struct Hit {
    piece: u64,
    color: [f32; 3],
    dist: f64,
    joint: f64,
}

fn default_palette() -> Vec<[f32; 3]> {
    ["#b3162f", "#1d4fa8", "#1f7a4a", "#e2a21f", "#6b2c8f", "#dde8dc", "#f0c94c", "#1f98a5", "#c4561d"]
        .iter()
        .map(|h| {
            let v = u32::from_str_radix(&h[1..], 16).unwrap();
            [((v >> 16) & 255) as f32 / 255.0, ((v >> 8) & 255) as f32 / 255.0, (v & 255) as f32 / 255.0]
        })
        .collect()
}

/// Cut lines: a jittered grid of cut centers about `size` apart.
fn cut_seeds(r: Rect, size: f64, seed: u64) -> Vec<P> {
    let n = (r.w / size).ceil() as i64 + 2;
    let m = (r.h / size).ceil() as i64 + 2;
    let mut out = Vec::new();
    for j in -1..m {
        for i in -1..n {
            let k = (j * 100_003 + i) as u64;
            out.push([
                r.x + (i as f64 + 0.5 + 0.7 * (rand(seed, k, 1) - 0.5)) * size,
                r.y + (j as f64 + 0.5 + 0.7 * (rand(seed, k, 2) - 0.5)) * size,
            ]);
        }
    }
    out
}

/// The nearest cut center and the distance to the nearest straight cut (the
/// Voronoi edge), with the distance to the next edge for joints.
#[inline]
fn voronoi(pts: &[P], b: &Buckets, x: f64, y: f64) -> (usize, f64, f64) {
    let mut best = [(f64::INFINITY, usize::MAX); 3];
    b.near(x, y, 2, |k| {
        let d = (pts[k][0] - x).powi(2) + (pts[k][1] - y).powi(2);
        if d < best[0].0 {
            best[2] = best[1];
            best[1] = best[0];
            best[0] = (d, k);
        } else if d < best[1].0 {
            best[2] = best[1];
            best[1] = (d, k);
        } else if d < best[2].0 {
            best[2] = (d, k);
        }
    });
    let edge = |a: usize, c: usize| -> f64 {
        if a == usize::MAX || c == usize::MAX {
            return f64::INFINITY;
        }
        let (p, q) = (pts[a], pts[c]);
        let l = (q[0] - p[0]).hypot(q[1] - p[1]).max(1e-12);
        ((q[0] - p[0]) * (q[0] + p[0] - 2.0 * x) + (q[1] - p[1]) * (q[1] + p[1] - 2.0 * y)) / (2.0 * l)
    };
    let a = best[0].1;
    (a, edge(a, best[1].1).abs(), edge(a, best[2].1).abs())
}

/// Renders the window onto `layer`.
pub fn stained_glass(layer: &mut Layer, src: &Layer, g: &Glass, canvas: Rect) {
    let size = g.size;
    let pal = g.palette.clone().unwrap_or_else(default_palette);
    let cuts = cut_seeds(canvas, size, g.seed);
    let cb = Buckets::new(&cuts, canvas, size);
    // The picture, softened, and its glass colors.
    let picture = g.pattern == "picture";
    let wk = Work::new(canvas, size / 8.0, 900);
    let (grid, centers) = if picture {
        let mut grid = lab_grid(src, &wk, [0.5, 0.5, 0.5]);
        crate::common::blur3(&mut grid, wk.w, wk.h, 0.8);
        // Pieces are chosen by hue more than by lightness: a glazier cuts a face
        // from one or two sheets and paints its shading on, rather than cutting a
        // band for every step of light and shade.
        for c in grid.iter_mut() {
            c[0] *= LIGHTNESS_WEIGHT;
        }
        let w = vec![1.0f32; grid.len()];
        let centers = kmeans(&grid, &w, g.colors.max(2), 10);
        // Glaziers do not cut slivers: each cell takes the color most of its
        // neighbors have (twice over), so specks and thin bands merge into the
        // pieces around them; the result is softened just enough for the lead to
        // run in smooth curves.
        let mut label: Vec<u16> = grid.iter().map(|c| nearest(&centers, c) as u16).collect();
        for _ in 0..2 {
            let prev = label.clone();
            par::rows_mut(&mut label, wk.w, |j, row| {
                let mut votes = vec![0u8; centers.len()];
                for (i, o) in row.iter_mut().enumerate() {
                    votes.iter_mut().for_each(|v| *v = 0);
                    for jj in j.saturating_sub(1)..=(j + 1).min(wk.h - 1) {
                        for ii in i.saturating_sub(1)..=(i + 1).min(wk.w - 1) {
                            votes[prev[jj * wk.w + ii] as usize] += 1;
                        }
                    }
                    let own = prev[j * wk.w + i] as usize;
                    let (best, n) =
                        votes.iter().enumerate().fold((own, 0u8), |a, (k, &v)| if v > a.1 { (k, v) } else { a });
                    *o = if n > votes[own] { best as u16 } else { own as u16 };
                }
            });
        }
        let mut grid: Vec<[f32; 3]> = label.iter().map(|&k| centers[k as usize]).collect();
        crate::common::blur3(&mut grid, wk.w, wk.h, 0.9);
        (grid, centers)
    } else {
        (Vec::new(), Vec::new())
    };
    // Fine edges for painted detail.
    let paint_grid = if picture && g.paint > 0.0 {
        let wk2 = Work::new(canvas, size / 14.0, 1400);
        let mut fine = lab_grid(src, &wk2, [0.5, 0.5, 0.5]);
        crate::common::blur3(&mut fine, wk2.w, wk2.h, 0.7);
        let mut e = vec![[0.0f32; 3]; fine.len()];
        for j in 0..wk2.h {
            for i in 0..wk2.w {
                let xm = i.saturating_sub(1);
                let xp = (i + 1).min(wk2.w - 1);
                let ym = j.saturating_sub(1);
                let yp = (j + 1).min(wk2.h - 1);
                let dx = fine[j * wk2.w + xp][0] - fine[j * wk2.w + xm][0];
                let dy = fine[yp * wk2.w + i][0] - fine[ym * wk2.w + i][0];
                e[j * wk2.w + i] = [(dx * dx + dy * dy).sqrt(), fine[j * wk2.w + i][0], 0.0];
            }
        }
        Some((e, wk2))
    } else {
        None
    };
    let rose_r = canvas.w.min(canvas.h) * 0.48;
    let hit = |x: f64, y: f64| -> Hit {
        match g.pattern.as_str() {
            "diamonds" => {
                let s2 = std::f64::consts::SQRT_2;
                let u = (x - canvas.x + y - canvas.y) / s2 / size;
                let v = (x - canvas.x - (y - canvas.y)) / s2 / size;
                let (fu, fv) = (u - u.floor(), v - v.floor());
                let du = fu.min(1.0 - fu) * size;
                let dv = fv.min(1.0 - fv) * size;
                let (iu, iv) = (u.floor() as i64, v.floor() as i64);
                let id = (iu * 7919 + iv) as u64;
                // Mostly pale greenish quarries, a few colored.
                let c = if rand(g.seed, id, 5) < 0.12 {
                    pal[(rand(g.seed, id, 6) * pal.len() as f64) as usize % pal.len()]
                } else {
                    [0.86, 0.9, 0.84]
                };
                Hit { piece: id, color: c, dist: du.min(dv), joint: du.max(dv) }
            }
            "rose" => {
                let (dx, dy) = (x - g.center[0], y - g.center[1]);
                let r = (dx * dx + dy * dy).sqrt();
                let a = dy.atan2(dx).rem_euclid(TAU);
                if r > rose_r {
                    return Hit { piece: u64::MAX, color: [0.0; 3], dist: (r - rose_r), joint: f64::INFINITY };
                }
                // Rings, each split into more sectors than the one inside.
                let rings = [0.0, 0.16, 0.36, 0.58, 0.8, 1.0];
                let t = r / rose_r;
                let k = rings.iter().rposition(|&q| q <= t).unwrap_or(0).min(rings.len() - 2);
                let n = [1usize, 8, 16, 16, 32][k];
                let sector = TAU / n as f64;
                let si = (a / sector).floor();
                let fa = a / sector - si;
                let ds = if n > 1 { fa.min(1.0 - fa) * sector * r } else { f64::INFINITY };
                let dr = (t - rings[k]).min(rings[k + 1] - t) * rose_r;
                // Round petals in the third ring: circles inside each sector.
                let ci = (k * 1000 + si as usize) as u64;
                let col_i = match k {
                    0 => 6,
                    1 => (si as usize) % 2,
                    2 => 3 + (si as usize % 2),
                    3 => (si as usize % 4) % 3,
                    _ => 1 + (si as usize % 2) * 6,
                };
                Hit { piece: ci, color: pal[col_i % pal.len()], dist: ds.min(dr), joint: ds.max(dr) }
            }
            "cells" => {
                let (k, de, dj) = voronoi(&cuts, &cb, x, y);
                let c = if g.has_source {
                    crate::common::sample(src, cuts[k][0], cuts[k][1], [0.5, 0.5, 0.5])
                } else {
                    pal[(rand(g.seed, k as u64, 9) * pal.len() as f64) as usize % pal.len()]
                };
                Hit { piece: k as u64, color: c, dist: de, joint: dj }
            }
            _ => {
                // Color areas: lead where the two nearest glass colors are equally near.
                let h = wk.cell * 0.75;
                let f = |px: f64, py: f64| -> (usize, f32) {
                    let c = bilinear3(&grid, &wk, [px, py]);
                    let mut d = [(f32::INFINITY, 0usize); 2];
                    for (j, m) in centers.iter().enumerate() {
                        let e = ((m[0] - c[0]).powi(2) + (m[1] - c[1]).powi(2) + (m[2] - c[2]).powi(2)).sqrt();
                        if e < d[0].0 {
                            d[1] = d[0];
                            d[0] = (e, j);
                        } else if e < d[1].0 {
                            d[1] = (e, j);
                        }
                    }
                    (d[0].1, d[1].0 - d[0].0)
                };
                let (lab_i, m0) = f(x, y);
                let (_, mx) = f(x + h, y);
                let (_, my) = f(x, y + h);
                let (lx, _) = f(x + h, y);
                let (ly, _) = f(x, y + h);
                // Where a neighbor changes label the margin flips sign across the line.
                let sx = if lx == lab_i { mx - m0 } else { -mx - m0 };
                let sy = if ly == lab_i { my - m0 } else { -my - m0 };
                let grad = ((sx * sx + sy * sy).sqrt() as f64 / h).max(1e-6);
                let dc = m0 as f64 / grad;
                let (k, de, dj) = voronoi(&cuts, &cb, x, y);
                let piece = (lab_i as u64) << 32 | k as u64;
                let dist = dc.min(de);
                Hit {
                    piece,
                    color: rgb(unweigh(centers[lab_i])),
                    dist,
                    joint: if dc < de { de.min(dj) } else { dc.min(dj) },
                }
            }
        }
    };
    let (w, ext) = (layer.width, layer.extent());
    let d = 1.0 / layer.density;
    let density = layer.density;
    let lw = g.lead.max(d);
    let px = d;
    let streak = Fbm::new(g.seed ^ 0x57ea, size * 0.08, 3.0, 0.5, density);
    let ripple = Fbm::new(g.seed ^ 0x2199, size * 0.07, 4.0, 0.6, density);
    let swirl = Fbm::new(g.seed ^ 0x0b41, size * 0.35, 5.0, 0.6, density);
    let bubbles = Fbm::new(g.seed ^ 0xb0bb, size * 0.03, 1.0, 0.5, density);
    let sky = Fbm::new(g.seed ^ 0x5c1e, canvas.w.max(canvas.h) * 0.4, 3.0, 0.5, density);
    let kind = g.kind.as_str();
    // Pass 1: glass light (linear) and lead coverage per pixel.
    let n = w * layer.height;
    let mut glass = vec![[0.0f32; 5]; n];
    par::rows_mut(&mut glass, w, |y, row| {
        let py = ext.y + (y as f64 + 0.5) * d;
        for (x, o) in row.iter_mut().enumerate() {
            let pxd = ext.x + (x as f64 + 0.5) * d;
            let ht = hit(pxd, py);
            if ht.piece == u64::MAX {
                *o = [0.0, 0.0, 0.0, 2.0, 1.0];
                continue;
            }
            // Each piece its own sheet: a little lighter or darker, warmer or cooler.
            let mut l = lab(ht.color);
            let piece_l = l[0];
            let j = ht.piece;
            // Glass is luminous: a picture's darks become deep but clear colors.
            if picture {
                l[0] = 0.38 + 0.64 * l[0];
            }
            l[0] += 0.06 * (rand(g.seed, j, 41) as f32 - 0.5);
            l[1] = l[1] * 1.5 + 0.02 * (rand(g.seed, j, 42) as f32 - 0.5);
            l[2] = l[2] * 1.5 + 0.02 * (rand(g.seed, j, 43) as f32 - 0.5);
            let c = rgb(l);
            // Thickness and texture by kind of glass.
            let ang = PI * rand(g.seed, j, 44);
            let (sa, ca) = ang.sin_cos();
            let (thick, milk) = match kind {
                "antique" => {
                    let u = (pxd * ca + py * sa) / 18.0;
                    let v = -pxd * sa + py * ca;
                    (0.75 + 0.6 * streak.at(u, v), 0.0)
                }
                "opalescent" => (1.0, 0.1 + 0.4 * smoothstep(0.35, 0.8, swirl.at(pxd, py))),
                "cathedral" => (0.85 + 0.35 * ripple.at(pxd, py), 0.0),
                _ => (1.0, 0.0),
            };
            let mut lin = [0.0f32; 3];
            for ch in 0..3 {
                let t = srgb_to_linear(c[ch].clamp(0.002, 1.0));
                lin[ch] = t.powf(thick);
                lin[ch] += (0.85 - lin[ch]) * milk;
            }
            if kind == "cathedral" {
                // Hammered surface: dimples focus and spread the light.
                let r = (ripple.at(pxd * 1.7, py * 1.7) - 0.5) * 0.5;
                for v in lin.iter_mut() {
                    *v *= 1.0 + r;
                }
            }
            if kind == "antique" {
                // Seeds: small air bubbles, bright rims.
                let b = bubbles.at(pxd, py);
                let rim = smoothstep(0.80, 0.84, b) * (1.0 - smoothstep(0.86, 0.9, b));
                for v in lin.iter_mut() {
                    *v += rim * 0.6;
                }
            }
            // Painted detail: dark trace lines where the picture has edges.
            let mut paint = 0.0f32;
            let mut matte = 0.0f32;
            if let Some((e, wk2)) = &paint_grid {
                let f = bilinear3(e, wk2, [pxd, py]);
                paint = g.paint * smoothstep(0.1, 0.24, f[0]);
                // Matting: shading painted on where the picture is darker than the
                // piece's own glass, which gives the cut shapes their form.
                matte = (g.paint / 0.45).min(1.4) * 0.7 * smoothstep(0.02, 0.32, piece_l - f[1]);
            }
            let back =
                g.backlight * (0.85 + 0.3 * sky.at(pxd, py)) * (1.0 - 0.15 * ((py - canvas.y) / canvas.h) as f32);
            for v in lin.iter_mut() {
                *v *= back * (1.0 - 0.9 * paint) * (1.0 - matte.min(0.85)) * 1.25;
            }
            let lead = smoothstep((lw * 0.5 + px * 0.5) as f32, (lw * 0.5 - px * 0.5) as f32, ht.dist as f32);
            // Solder where pieces meet: the lead swells into a blob.
            let joint = smoothstep((lw * 1.1) as f32, (lw * 0.6) as f32, ht.joint as f32)
                * smoothstep((lw * 1.05 + px) as f32, (lw * 0.6) as f32, ht.dist as f32);
            let cov = lead.max(joint);
            let t = (ht.dist / (lw * 0.5)).min(1.0) as f32;
            *o = [lin[0], lin[1], lin[2], cov, t];
        }
    });
    // Halation: light from the glass glows over the lead's edges.
    let mut glow: Vec<f32> = glass
        .iter()
        .flat_map(|v| {
            let k = 1.0 - v[3].min(1.0);
            [v[0] * k, v[1] * k, v[2] * k, 0.0]
        })
        .collect();
    let sigma = (lw * 0.9 / d) as f32;
    doodla_core::blur::gaussian_planes::<4>(&mut glow, w, layer.height, sigma, sigma, doodla_core::blur::Edge::Extend);
    let lead_c = [0.10f32, 0.10, 0.11];
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let v = glass[i];
            let out = if v[3] >= 2.0 {
                // Outside a rose window: dark stone.
                [0.11, 0.1, 0.1]
            } else {
                let cov = v[3].min(1.0);
                let t = v[4];
                // Came: rounded face, a soft highlight along its crown.
                let crown = (1.0 - t * t).max(0.0);
                let shine = 0.55 + 0.6 * crown + 0.25 * smoothstep(0.6, 0.0, (t - 0.25).abs());
                let lead = lead_c.map(|c| c * shine);
                let gl = [glow[i * 4], glow[i * 4 + 1], glow[i * 4 + 2]];
                let mut c = [0.0f32; 3];
                for ch in 0..3 {
                    // Lead in front; the glass glow spills over its edges.
                    let lin = v[ch] * (1.0 - cov) + srgb_to_linear(lead[ch]) * cov + gl[ch] * cov * 0.35 * t * t;
                    c[ch] = linear_to_srgb(lin.max(0.0)).min(1.0);
                }
                c
            };
            row[x * 4] = out[0];
            row[x * 4 + 1] = out[1];
            row[x * 4 + 2] = out[2];
            row[x * 4 + 3] = 1.0;
        }
    });
    let _ = nearest;
}
