//! Tesserae: a picture set in small tiles.
//!
//! Tile centers are laid out first, along rows. Following the picture (`andamento`),
//! the first rows run parallel to the strong edges, outlining every shape the way a
//! mosaicist sets the outline before the fill, and the background is filled in
//! straight rows; rows can also run straight, in rings about a center, or be
//! dropped for irregular crazy paving. Each pixel then belongs to the center nearest
//! by a square-shaped distance in that tile's own frame (so the cells are squares
//! turned along their row), made farther when its color differs from the tile's
//! (so tiles are cut to the edges they meet). The gap between neighboring cells is
//! the grout. Tiles take the mean color beneath them, optionally from a limited
//! palette, and are shaded as set slightly askew: matte stone, glossy glass
//! (smalti), gold leaf, glazed ceramic or rounded pebbles.

use crate::common::{Buckets, Fbm, P, Work, kmeans, lab_grid, nearest, rand, rgb, smoothstep};
use doodla_core::{Layer, Rect, par};

/// Materials.
pub const MATERIALS: [&str; 5] = ["stone", "smalti", "gold", "ceramic", "pebble"];
/// Row layouts.
pub const LAYOUTS: [&str; 4] = ["outline", "rows", "rings", "crazy"];

/// Settings for [`tesserae`].
pub struct Tess {
    /// Tile size, document units.
    pub size: f64,
    /// How rows are laid.
    pub layout: String,
    /// Row direction for straight rows, radians.
    pub angle: f64,
    /// Center for rings.
    pub center: P,
    /// Outline rows around each shape (for `outline`).
    pub outline_rows: usize,
    /// Material.
    pub material: String,
    /// Grout width, document units.
    pub grout: f64,
    /// Grout color.
    pub grout_color: [f32; 3],
    /// Irregularity 0..1.
    pub jitter: f64,
    /// Palette size (0 for the tile's own mean color).
    pub colors: usize,
    /// Share of gold-colored tiles set as gold leaf, 0..1.
    pub gold: f32,
    /// Light direction in the page plane, radians.
    pub light_angle: f64,
    /// Seed.
    pub seed: u64,
}

struct Seed {
    p: P,
    /// Frame: unit vector along the row.
    c: f64,
    s: f64,
    /// Half size along and across.
    ha: f64,
    hb: f64,
    /// Color the tile is cut to (OKLab), sampled at its center.
    lab: [f32; 3],
}

/// The tile centers and their frames.
fn seeds(src: &Layer, wk: &Work, grid: &[[f32; 3]], t: &Tess, canvas: Rect) -> Vec<(P, f64)> {
    let s = t.size;
    let mut out: Vec<(P, f64)> = Vec::new();
    let jit = t.jitter * 0.18;
    let along = |line: &[P], out: &mut Vec<(P, f64)>, k: u64| {
        // Points every `s` along a polyline, each turned along the line.
        let mut acc = s * 0.5 * (0.6 + 0.8 * rand(t.seed, k, 7));
        let mut idx = 0u64;
        for w in line.windows(2) {
            let (a, b) = (w[0], w[1]);
            let d = (b[0] - a[0]).hypot(b[1] - a[1]);
            if d <= 1e-12 {
                continue;
            }
            let ang = (b[1] - a[1]).atan2(b[0] - a[0]);
            let mut u = acc;
            while u <= d {
                let f = u / d;
                let q = [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f];
                out.push((q, ang));
                idx += 1;
                u += s * (1.0 + jit * (rand(t.seed, k * 7919 + idx, 3) - 0.5) * 2.0);
            }
            acc = u - d;
        }
    };
    let straight = |out: &mut Vec<(P, f64)>, keep: &dyn Fn(P) -> bool| {
        let (sa, ca) = t.angle.sin_cos();
        let cx = canvas.x + canvas.w * 0.5;
        let cy = canvas.y + canvas.h * 0.5;
        let reach = (canvas.w.hypot(canvas.h)) * 0.5 + s * 2.0;
        let n = (reach / s).ceil() as i64;
        for j in -n..=n {
            // Each row shifted a little along itself, as rows are in real work.
            let shift = s * rand(t.seed, j as u64, 11);
            for i in -n..=n {
                let u = i as f64 * s + shift;
                let v = j as f64 * s;
                let q = [cx + u * ca - v * sa, cy + u * sa + v * ca];
                if q[0] < canvas.x - s
                    || q[1] < canvas.y - s
                    || q[0] > canvas.x + canvas.w + s
                    || q[1] > canvas.y + canvas.h + s
                {
                    continue;
                }
                if keep(q) {
                    out.push((q, t.angle));
                }
            }
        }
    };
    match t.layout.as_str() {
        "rows" => straight(&mut out, &|_| true),
        "rings" => {
            let reach = canvas.w.hypot(canvas.h);
            let n = (reach / s).ceil() as usize;
            for k in 0..n {
                let r = (k as f64 + 0.5) * s;
                let m = ((std::f64::consts::TAU * r / s).round() as usize).max(1);
                let line: Vec<P> = (0..=m * 4)
                    .map(|i| {
                        let a = std::f64::consts::TAU * i as f64 / (m * 4) as f64;
                        [t.center[0] + r * a.cos(), t.center[1] + r * a.sin()]
                    })
                    .filter(|q| {
                        q[0] > canvas.x - s
                            && q[1] > canvas.y - s
                            && q[0] < canvas.x + canvas.w + s
                            && q[1] < canvas.y + canvas.h + s
                    })
                    .collect();
                if line.len() >= 2 {
                    along(&line, &mut out, k as u64);
                }
            }
        }
        "crazy" => {
            // Irregular paving: centers on a jittered grid, each tile turned at random.
            let n = (canvas.w / s).ceil() as i64 + 2;
            let m = (canvas.h / s).ceil() as i64 + 2;
            for j in -1..m {
                for i in -1..n {
                    let k = (j * 100_003 + i) as u64;
                    let q = [
                        canvas.x + (i as f64 + 0.5 + 0.8 * (rand(t.seed, k, 1) - 0.5)) * s,
                        canvas.y + (j as f64 + 0.5 + 0.8 * (rand(t.seed, k, 2) - 0.5)) * s,
                    ];
                    out.push((q, std::f64::consts::PI * rand(t.seed, k, 3)));
                }
            }
        }
        _ => {
            // Outline rows: contours of the distance from strong edges.
            let n = wk.w * wk.h;
            let mut gm = vec![0.0f32; n];
            par::rows_mut(&mut gm, wk.w, |j, row| {
                for (i, o) in row.iter_mut().enumerate() {
                    let xm = i.saturating_sub(1);
                    let xp = (i + 1).min(wk.w - 1);
                    let ym = j.saturating_sub(1);
                    let yp = (j + 1).min(wk.h - 1);
                    let mut g = 0.0f32;
                    for k in 0..3 {
                        let wgt = if k == 0 { 1.0 } else { 0.6 };
                        let dx = grid[j * wk.w + xp][k] - grid[j * wk.w + xm][k];
                        let dy = grid[yp * wk.w + i][k] - grid[ym * wk.w + i][k];
                        g += wgt * (dx * dx + dy * dy);
                    }
                    *o = g.sqrt();
                }
            });
            // Edges: the strongest tenth of the gradient, but never faint noise.
            let mut sorted = gm.clone();
            sorted.sort_by(|a, b| a.partial_cmp(b).unwrap());
            let thr = sorted[(n as f64 * 0.88) as usize].max(0.06);
            // Thin edges to their crest (the gradient's local maximum across the edge),
            // so outline rows on both sides meet exactly at the edge.
            let edge = |i: usize, j: usize| {
                let g0 = gm[j * wk.w + i];
                if g0 <= thr {
                    return false;
                }
                let xm = i.saturating_sub(1);
                let xp = (i + 1).min(wk.w - 1);
                let ym = j.saturating_sub(1);
                let yp = (j + 1).min(wk.h - 1);
                let dx = grid[j * wk.w + xp][0] - grid[j * wk.w + xm][0];
                let dy = grid[yp * wk.w + i][0] - grid[ym * wk.w + i][0];
                let (a, b) = if dx.abs() >= dy.abs() {
                    (gm[j * wk.w + xm], gm[j * wk.w + xp])
                } else {
                    (gm[ym * wk.w + i], gm[yp * wk.w + i])
                };
                g0 >= a && g0 >= b
            };
            let d2 = doodla_core::distance::edt_sq(wk.w, wk.h, edge);
            let dist: Vec<f32> = (0..n)
                .map(|k| {
                    let (i, j) = (k % wk.w, k / wk.w);
                    let p = wk.at(i, j);
                    let e = if d2[k].is_finite() { d2[k].sqrt() as f64 * wk.cell } else { f64::INFINITY };
                    // The canvas border is an edge too: rows run along the frame.
                    let b = (p[0] - canvas.x)
                        .min(canvas.x + canvas.w - p[0])
                        .min(p[1] - canvas.y)
                        .min(canvas.y + canvas.h - p[1]);
                    e.min(b.max(0.0)) as f32
                })
                .collect();
            let field = wk.field(dist.clone());
            let rows = t.outline_rows.max(1);
            for k in 0..rows {
                let level = (k as f64 + 0.5) * s;
                for (li, line) in doodla_fields::contour::contour(&field, level as f32).into_iter().enumerate() {
                    along(&line, &mut out, (k * 100_000 + li) as u64);
                }
            }
            let limit = rows as f64 * s + s * 0.35;
            straight(&mut out, &|q| field.sample(q[0], q[1]) as f64 > limit);
        }
    }
    let _ = src;
    out
}

/// Fills gaps: adds a center wherever none lies within `s * 0.8`.
fn fill_gaps(mut pts: Vec<(P, f64)>, canvas: Rect, s: f64, angle: f64) -> Vec<(P, f64)> {
    let only: Vec<P> = pts.iter().map(|p| p.0).collect();
    let b = Buckets::new(&only, canvas, s);
    let n = (canvas.w / (s * 0.5)).ceil() as usize + 1;
    let m = (canvas.h / (s * 0.5)).ceil() as usize + 1;
    let mut extra: Vec<(P, f64)> = Vec::new();
    for j in 0..m {
        for i in 0..n {
            let q = [canvas.x + i as f64 * s * 0.5, canvas.y + j as f64 * s * 0.5];
            let mut best = f64::INFINITY;
            b.near(q[0], q[1], 1, |k| {
                let d = (only[k][0] - q[0]).hypot(only[k][1] - q[1]);
                best = best.min(d);
            });
            for e in &extra {
                best = best.min((e.0[0] - q[0]).hypot(e.0[1] - q[1]));
            }
            if best > s * 0.8 {
                extra.push((q, angle));
            }
        }
    }
    pts.extend(extra);
    pts
}

/// Renders the mosaic onto `layer` from the picture `src`.
pub fn tesserae(layer: &mut Layer, src: &Layer, t: &Tess, canvas: Rect) {
    let s = t.size;
    let bg = [0.5f32, 0.5, 0.5];
    // Picture colors on a grid of quarter tiles, softened a little.
    let wk = Work::new(canvas, s * 0.25, 1024);
    let grid = lab_grid(src, &wk, bg);
    let mut soft = grid.clone();
    crate::common::blur3(&mut soft, wk.w, wk.h, 0.8);
    let centers = fill_gaps(seeds(src, &wk, &soft, t, canvas), canvas, s, t.angle);
    let field_lab = |p: P| -> [f32; 3] { crate::common::bilinear3(&grid, &wk, p) };
    let crazy = t.layout == "crazy";
    let seeds: Vec<Seed> = centers
        .iter()
        .enumerate()
        .map(|(k, &(p, a))| {
            let k = k as u64;
            let a = a + t.jitter * 0.22 * (rand(t.seed, k, 21) - 0.5);
            let sz = 1.0 + t.jitter * 0.25 * (rand(t.seed, k, 22) - 0.5);
            let aspect = if crazy {
                0.7 + 0.6 * rand(t.seed, k, 23)
            } else {
                1.0 + t.jitter * 0.2 * (rand(t.seed, k, 23) - 0.5)
            };
            Seed { p, c: a.cos(), s: a.sin(), ha: 0.5 * s * sz * aspect, hb: 0.5 * s * sz / aspect, lab: field_lab(p) }
        })
        .collect();
    let pts: Vec<P> = seeds.iter().map(|q| q.p).collect();
    let b = Buckets::new(&pts, canvas, s);
    // How strongly color differences push the cut (only when following a picture).
    let cut = if t.layout == "outline" { 6.0f64 } else { 2.5 };
    let (w, h) = (layer.width, layer.height);
    let ext = layer.extent();
    let d = 1.0 / layer.density;
    // Pass 1: each pixel's tile and its distance to the tile's edge.
    let mut own = vec![u32::MAX; w * h];
    let mut edge = vec![0.0f32; w * h];
    {
        let mut rows: Vec<(u32, f32)> = vec![(u32::MAX, 0.0); w * h];
        par::rows_mut(&mut rows, w, |y, row| {
            let py = ext.y + (y as f64 + 0.5) * d;
            for (x, o) in row.iter_mut().enumerate() {
                let px = ext.x + (x as f64 + 0.5) * d;
                let c = field_lab([px, py]);
                let (mut d1, mut d2, mut best) = (f64::INFINITY, f64::INFINITY, u32::MAX);
                b.near(px, py, 2, |k| {
                    let q = &seeds[k];
                    let (dx, dy) = (px - q.p[0], py - q.p[1]);
                    let u = (dx * q.c + dy * q.s).abs() / q.ha;
                    let v = (-dx * q.s + dy * q.c).abs() / q.hb;
                    let base = if crazy { (u * u + v * v).sqrt() } else { u.max(v) + 0.08 * (u * u + v * v).sqrt() };
                    let dc = ((c[0] - q.lab[0]).powi(2) + (c[1] - q.lab[1]).powi(2) + (c[2] - q.lab[2]).powi(2)).sqrt()
                        as f64;
                    let dist = base * (1.0 + cut * dc) * s * 0.5;
                    if dist < d1 {
                        d2 = d1;
                        d1 = dist;
                        best = k as u32;
                    } else if dist < d2 {
                        d2 = dist;
                    }
                });
                *o = (best, ((d2 - d1) * 0.5) as f32);
            }
        });
        for (i, r) in rows.into_iter().enumerate() {
            own[i] = r.0;
            edge[i] = r.1;
        }
    }
    // Tile colors: the mean of the picture under each tile.
    let ns = seeds.len();
    let mut sum = vec![[0.0f32; 4]; ns];
    for y in 0..h {
        let py = ext.y + (y as f64 + 0.5) * d;
        for x in 0..w {
            let k = own[y * w + x];
            if k == u32::MAX || edge[y * w + x] < (t.grout * 0.5) as f32 {
                continue;
            }
            let px = ext.x + (x as f64 + 0.5) * d;
            let c = field_lab([px, py]);
            let e = &mut sum[k as usize];
            e[0] += c[0];
            e[1] += c[1];
            e[2] += c[2];
            e[3] += 1.0;
        }
    }
    let mut tile: Vec<[f32; 3]> = sum
        .iter()
        .zip(&seeds)
        .map(|(e, q)| if e[3] > 0.0 { [e[0] / e[3], e[1] / e[3], e[2] / e[3]] } else { q.lab })
        .collect();
    let weights: Vec<f32> = sum.iter().map(|e| e[3].max(0.0)).collect();
    if t.colors > 0 {
        let pal = kmeans(&tile, &weights, t.colors, 8);
        for c in tile.iter_mut() {
            *c = pal[nearest(&pal, c)];
        }
    }
    // Each tile a little different, as stones and glass are.
    let var = match t.material.as_str() {
        "stone" | "pebble" => 0.035,
        "smalti" => 0.025,
        _ => 0.015,
    };
    let looks: Vec<TileLook> = tile
        .iter()
        .enumerate()
        .map(|(k, c)| {
            let k = k as u64;
            let mut c = *c;
            c[0] += var * 1.4 * (rand(t.seed, k, 31) as f32 - 0.5) * 2.0;
            c[1] += var * 0.5 * (rand(t.seed, k, 32) as f32 - 0.5) * 2.0;
            c[2] += var * 0.5 * (rand(t.seed, k, 33) as f32 - 0.5) * 2.0;
            let tilt = match t.material.as_str() {
                "gold" | "smalti" => 0.35,
                "stone" => 0.12,
                "pebble" => 0.0,
                _ => 0.06,
            };
            let a = std::f64::consts::TAU * rand(t.seed, k, 34);
            let m = tilt * rand(t.seed, k, 35).sqrt();
            // Gold leaf where the picture is gold-colored, if asked.
            let golden = t.gold > 0.0
                && (0.45..0.9).contains(&c[0])
                && c[2] > 0.06
                && c[2] > c[1] * 2.5
                && c[1] > -0.03
                && (rand(t.seed, k, 36) as f32) < t.gold;
            TileLook {
                rgb: rgb(c),
                nx: (a.cos() * m) as f32,
                ny: (a.sin() * m) as f32,
                gold: golden || t.material == "gold",
                lum: c[0],
            }
        })
        .collect();
    shade(layer, &own, &edge, &seeds, &looks, t, d);
}

struct TileLook {
    rgb: [f32; 3],
    nx: f32,
    ny: f32,
    gold: bool,
    lum: f32,
}

fn shade(layer: &mut Layer, own: &[u32], edge: &[f32], seeds: &[Seed], looks: &[TileLook], t: &Tess, d: f64) {
    let (w, ext) = (layer.width, layer.extent());
    let density = layer.density;
    let g = t.grout as f32;
    let px = d as f32;
    let (la, lc) = t.light_angle.sin_cos();
    let light = [lc as f32 * 0.6, la as f32 * 0.6];
    let mottle = Fbm::new(t.seed ^ 0x5701, t.size * 0.45, 4.0, 0.6, density);
    let fine = Fbm::new(t.seed ^ 0xf1e0, t.size * 0.08, 3.0, 0.6, density);
    let sand = Fbm::new(t.seed ^ 0x5a4d, t.size * 0.05, 3.0, 0.7, density);
    let leaf = Fbm::new(t.seed ^ 0x601d, t.size * 0.3, 4.0, 0.6, density);
    let mat = t.material.as_str();
    let pebble = mat == "pebble";
    let bevel = match mat {
        "stone" => t.size * 0.06,
        "ceramic" => t.size * 0.08,
        "pebble" => t.size * 0.5,
        _ => t.size * 0.04,
    } as f32;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let py = ext.y + (y as f64 + 0.5) * d;
        for x in 0..w {
            let i = y * w + x;
            let k = own[i];
            let pxd = ext.x + (x as f64 + 0.5) * d;
            let e = edge[i];
            // Grout: sand-colored mortar, darker in the crack beside each tile.
            // Darker beside the tiles, lightest in the middle of the joint.
            let gsh = 1.0 - smoothstep(g * 0.1, g * 0.5 + px, e);
            let sandv = 0.92 + 0.16 * sand.at(pxd, py);
            let mut grout = t.grout_color.map(|c| c * sandv * (0.72 + 0.28 * gsh));
            if g <= 0.0 {
                grout = [0.0; 3];
            }
            let cover = if g <= 0.0 { 1.0 } else { smoothstep(-px * 0.5, px * 0.5, e - g * 0.5) };
            let mut col = grout;
            if k != u32::MAX && cover > 0.0 {
                let lk = &looks[k as usize];
                let q = &seeds[k as usize];
                // Distance in from the tile's edge, for the rounded rim.
                let inset = (e - g * 0.5).max(0.0);
                let rim = smoothstep(0.0, bevel.max(px), inset);
                let (mut nx, mut ny) = (lk.nx, lk.ny);
                if pebble {
                    // A dome: the normal leans out toward the rim.
                    let (dx, dy) = ((pxd - q.p[0]) as f32, (py - q.p[1]) as f32);
                    let r = (q.ha.max(q.hb)) as f32;
                    nx += dx / r * 0.9;
                    ny += dy / r * 0.9;
                } else {
                    // The bevel tips the surface away near the edge.
                    let fall = (1.0 - rim) * 0.6;
                    let (dx, dy) = ((pxd - q.p[0]) as f32, (py - q.p[1]) as f32);
                    let l = (dx * dx + dy * dy).sqrt().max(1e-6);
                    nx += dx / l * fall;
                    ny += dy / l * fall;
                }
                let lit = 1.0 + 0.9 * (nx * light[0] + ny * light[1]) - 0.25 * (nx * nx + ny * ny);
                let mut c = lk.rgb;
                if lk.gold {
                    // Gold leaf under glass: warm metal that flashes bright where its
                    // tilt faces the light and goes deep amber where it turns away.
                    let face = (nx * light[0] + ny * light[1]) * 3.0 + (leaf.at(pxd, py) - 0.5) * 0.7;
                    let glint = smoothstep(-0.4, 0.9, face);
                    let base = 0.75 + 0.25 * lk.lum.clamp(0.0, 1.0);
                    c = [
                        (0.62 + 0.38 * glint) * base,
                        (0.42 + 0.42 * glint) * base,
                        (0.10 + 0.30 * glint * glint) * base,
                    ];
                } else {
                    let tex = match mat {
                        "stone" => 0.9 + 0.2 * mottle.at(pxd, py) + 0.08 * (fine.at(pxd, py) - 0.5),
                        "pebble" => 0.92 + 0.16 * mottle.at(pxd, py),
                        "smalti" => {
                            let pit = smoothstep(0.78, 0.86, fine.at(pxd, py));
                            1.0 - 0.25 * pit + 0.05 * (mottle.at(pxd, py) - 0.5)
                        }
                        _ => 1.0,
                    };
                    for ch in c.iter_mut() {
                        *ch *= tex * lit;
                    }
                    // Glossy surfaces catch a highlight.
                    if matches!(mat, "smalti" | "ceramic") {
                        let spec = smoothstep(0.18, 0.32, nx * light[0] + ny * light[1])
                            * if mat == "ceramic" { 0.5 } else { 0.35 };
                        for ch in c.iter_mut() {
                            *ch += (1.0 - *ch) * spec;
                        }
                    }
                }
                if !lk.gold {
                    // The rounded rim reads darker.
                    let dark = 0.78 + 0.22 * rim;
                    for ch in c.iter_mut() {
                        *ch *= dark;
                    }
                }
                for ch in 0..3 {
                    col[ch] = grout[ch] + (c[ch].clamp(0.0, 1.0) - grout[ch]) * cover;
                }
            }
            row[x * 4] = col[0];
            row[x * 4 + 1] = col[1];
            row[x * 4 + 2] = col[2];
            row[x * 4 + 3] = 1.0;
        }
    });
    let _ = rand;
}
