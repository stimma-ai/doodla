//! Stippling: tone as dots.
//!
//! Dots are placed with parallel 4-phase variable-radius Poisson-disk (blue noise:
//! random but never clumped), crowding in the dark and thinning out in the light.
//! Each dot's size follows the tone by `variation`; where even touching dots cannot
//! carry the tone they grow until they merge, so the darkest areas still go solid.
//!
//! Placement runs over `ctx.canvas` in 2x2 phase-colored macro-tiles whose width
//! exceeds the maximum interaction distance, so tiles within a phase never interact
//! while later phases check exact distances against earlier neighbors. The result is
//! seamless, region-consistent, and bit-for-bit identical for any thread count.

use crate::geom::{Stroke, grow, inside};
use crate::render;
use crate::tone::Tone;
use crate::{doc_len, paths_value, take_source};
use doodla_core::op::{OpCtx, Params, Value};
use doodla_core::rng::rng;
use doodla_core::{Error, Field, Rect, Result, par};
use std::f64::consts::{SQRT_2, TAU};

/// Coverage of Poisson-disk dots by diameter in spacings, measured: below one
/// spacing dots do not touch (about 0.63 dots per spacing squared, so coverage is
/// `0.494 x^2`); above it they overlap until they close up near two spacings.
const COVER: [(f64, f64); 11] = [
    (0.0, 0.0),
    (1.0, 0.494),
    (1.1, 0.584),
    (1.2, 0.675),
    (1.3, 0.758),
    (1.4, 0.829),
    (1.5, 0.885),
    (1.6, 0.930),
    (1.8, 0.981),
    (2.0, 0.997),
    (2.2, 1.0),
];

/// Blue-noise dots per spacing squared at full density (see [`COVER`]).
const DOTS_PER_SPACING2: f64 = 0.63;

/// Coverage of dots `x` spacings across.
pub fn cover(x: f64) -> f64 {
    if x <= 1.0 {
        return 0.494 * x * x;
    }
    for w in COVER.windows(2) {
        let ((x0, c0), (x1, c1)) = (w[0], w[1]);
        if x <= x1 {
            return c0 + (c1 - c0) * (x - x0) / (x1 - x0);
        }
    }
    1.0
}

/// The dot size (in spacings) whose dots, touching or not, cover `t`.
pub fn cover_inv(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.494 {
        return (t / 0.494).sqrt();
    }
    for w in COVER.windows(2) {
        let ((x0, c0), (x1, c1)) = (w[0], w[1]);
        if t <= c1 {
            return x0 + (x1 - x0) * (t - c0) / (c1 - c0).max(1e-12);
        }
    }
    2.2
}

/// Dot diameter (in spacings) and placement density (0..1) at darkness `t`.
#[inline]
pub fn dot_at(t: f64, size: f64, variation: f64) -> (f64, f64) {
    let base = size * (1.0 - variation + variation * t.sqrt());
    // Dots of `base` at density `k` cover like dots of `base * sqrt(k)` at full density.
    let x = cover_inv(t);
    if x <= base { (base, (x / base).powi(2)) } else { (x, 1.0) }
}

/// Minimum density floor for spacing lookup (`max_sp = d / sqrt(FLOOR) ~ 8.165 d`).
const DENS_FLOOR: f64 = 0.015;
/// Number of multi-scale grid levels per tile (`[1..2, 2..4, 4..8, 8..)` * `smin`).
const LEVELS: usize = 4;

/// One scale level inside a tile.
#[derive(Clone, Default)]
struct LevelGrid {
    inv_cell: f32,
    nx: usize,
    ny: usize,
    cells: Vec<u32>,
    widest: f32,
}

impl LevelGrid {
    fn new(w: f32, h: f32, cell: f32) -> Self {
        let nx = ((w / cell).ceil() as usize).max(1);
        let ny = ((h / cell).ceil() as usize).max(1);
        Self { inv_cell: 1.0 / cell, nx, ny, cells: vec![u32::MAX; nx * ny], widest: 0.0 }
    }
}

/// One completed macro-tile with its points `[x, y, half_sp]` and compact local grids.
#[derive(Clone, Default)]
struct TileData {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    max_sp: f32,
    pts: Vec<[f32; 3]>,
    levels: [LevelGrid; LEVELS],
}

impl TileData {
    fn new(x0: f32, y0: f32, x1: f32, y1: f32, smin: f32) -> Self {
        let w = (x1 - x0).max(1e-6);
        let h = (y1 - y0).max(1e-6);
        let c0 = smin / SQRT_2 as f32;
        Self {
            x0,
            y0,
            x1,
            y1,
            max_sp: 0.0,
            pts: Vec::new(),
            levels: [
                LevelGrid::new(w, h, c0),
                LevelGrid::new(w, h, c0 * 2.0),
                LevelGrid::new(w, h, c0 * 4.0),
                LevelGrid::new(w, h, c0 * 8.0),
            ],
        }
    }

    /// Checks whether `(x, y)` with spacing `sp` conflicts with any point in this tile.
    #[inline]
    fn conflicts(&self, x: f32, y: f32, sp: f32) -> bool {
        if self.max_sp == 0.0 {
            return false;
        }
        let max_reach = (sp + self.max_sp) * 0.5;
        if x < self.x0 - max_reach || x > self.x1 + max_reach || y < self.y0 - max_reach || y > self.y1 + max_reach {
            return false;
        }
        let rx = x - self.x0;
        let ry = y - self.y0;
        let half_sp = sp * 0.5;
        for lv in &self.levels {
            if lv.widest == 0.0 {
                continue;
            }
            let reach_doc = half_sp + lv.widest * 0.5;
            let ci = (rx * lv.inv_cell).floor() as isize;
            let cj = (ry * lv.inv_cell).floor() as isize;
            let reach = (reach_doc * lv.inv_cell).ceil() as isize;
            let j0 = (cj - reach).max(0);
            let j1 = (cj + reach).min(lv.ny as isize - 1);
            let i0 = (ci - reach).max(0);
            let i1 = (ci + reach).min(lv.nx as isize - 1);
            if j0 > j1 || i0 > i1 {
                continue;
            }
            for j in j0 as usize..=j1 as usize {
                let row = j * lv.nx;
                for i in i0 as usize..=i1 as usize {
                    let id = lv.cells[row + i];
                    if id != u32::MAX {
                        let q = self.pts[id as usize];
                        let dx = q[0] - x;
                        let dy = q[1] - y;
                        let need = half_sp + q[2];
                        if dx * dx + dy * dy < need * need {
                            return true;
                        }
                    }
                }
            }
        }
        false
    }

    #[inline]
    fn insert(&mut self, x: f32, y: f32, sp: f32, inv_smin: f32) -> usize {
        let ratio = (sp * inv_smin).max(1.0);
        let lv_idx = if ratio < 2.0 {
            0
        } else if ratio < 4.0 {
            1
        } else if ratio < 8.0 {
            2
        } else {
            3
        };
        let pid = self.pts.len();
        let lv = &mut self.levels[lv_idx];
        let ci = (((x - self.x0) * lv.inv_cell) as usize).min(lv.nx - 1);
        let cj = (((y - self.y0) * lv.inv_cell) as usize).min(lv.ny - 1);
        lv.cells[cj * lv.nx + ci] = pid as u32;
        if sp > lv.widest {
            lv.widest = sp;
        }
        if sp > self.max_sp {
            self.max_sp = sp;
        }
        self.pts.push([x, y, sp * 0.5]);
        pid
    }
}

/// Fast nearest lookup into a precomputed spacing grid (`0.0` means skip/white).
struct SpGrid {
    data: Vec<f32>,
    w: usize,
    max_x: isize,
    max_y: isize,
    ex: f32,
    ey: f32,
    kx: f32,
    ky: f32,
}

impl SpGrid {
    fn from_field(f: &Field, mut map: impl FnMut(f32) -> f32) -> Self {
        let data: Vec<f32> = f.data.iter().map(|&v| map(v)).collect();
        Self {
            data,
            w: f.width,
            max_x: (f.width as isize - 1).max(0),
            max_y: (f.height as isize - 1).max(0),
            ex: f.extent.x as f32,
            ey: f.extent.y as f32,
            kx: (f.width as f64 / f.extent.w) as f32,
            ky: (f.height as f64 / f.extent.h) as f32,
        }
    }

    #[inline]
    fn at(&self, x: f32, y: f32) -> f32 {
        let i = (((x - self.ex) * self.kx) as isize).clamp(0, self.max_x) as usize;
        let j = (((y - self.ey) * self.ky) as isize).clamp(0, self.max_y) as usize;
        self.data[j * self.w + i]
    }
}

/// Parallel 4-phase variable-radius blue-noise point placement over `canvas`.
/// `sp_grid` gives the desired local spacing at each point (`0.0` = no dots),
/// bounded below by `smin`. Returns `[x, y, half_spacing]` points in deterministic order.
pub(crate) fn blue_noise_tiles(
    canvas: Rect,
    smin: f64,
    sp_field: &Field,
    map_sp: impl FnMut(f32) -> f32,
    seed: u64,
) -> Vec<[f32; 3]> {
    let sp_grid = SpGrid::from_field(sp_field, map_sp);
    let smin_f = smin.max(1e-6) as f32;
    let inv_smin = 1.0 / smin_f;
    // Tile size strictly exceeds 2 * max_spacing (~16.3 * smin), so tiles of the
    // same 2x2 phase never interact and can be solved in parallel with zero seams.
    let tile_sz = (18.0 * smin).max(1e-5);
    let ntx = ((canvas.w / tile_sz).ceil() as usize).max(1);
    let nty = ((canvas.h / tile_sz).ceil() as usize).max(1);
    let mut tiles: Vec<Option<TileData>> = vec![None; ntx * nty];

    let cx0 = canvas.x;
    let cy0 = canvas.y;
    let cx1 = canvas.x + canvas.w;
    let cy1 = canvas.y + canvas.h;

    for phase in 0..4usize {
        let px = phase & 1;
        let py = (phase >> 1) & 1;
        let mut jobs: Vec<(usize, usize)> = Vec::new();
        for ty in (py..nty).step_by(2) {
            for tx in (px..ntx).step_by(2) {
                jobs.push((tx, ty));
            }
        }
        if jobs.is_empty() {
            continue;
        }
        let tiles_ref = &tiles;
        let results: Vec<TileData> = par::map(jobs.len(), |ji| {
            let (tx, ty) = jobs[ji];
            let x0 = (cx0 + tx as f64 * tile_sz) as f32;
            let y0 = (cy0 + ty as f64 * tile_sz) as f32;
            let x1 = (cx0 + (tx + 1) as f64 * tile_sz).min(cx1) as f32;
            let y1 = (cy0 + (ty + 1) as f64 * tile_sz).min(cy1) as f32;

            // Gather immutable references to already-completed neighbor tiles.
            let mut neighbors: Vec<&TileData> = Vec::with_capacity(8);
            let ny0 = ty.saturating_sub(1);
            let ny1 = (ty + 1).min(nty - 1);
            let nx0 = tx.saturating_sub(1);
            let nx1 = (tx + 1).min(ntx - 1);
            for ny in ny0..=ny1 {
                for nx in nx0..=nx1 {
                    if nx == tx && ny == ty {
                        continue;
                    }
                    if let Some(ref td) = tiles_ref[ny * ntx + nx] {
                        if td.max_sp > 0.0 {
                            neighbors.push(td);
                        }
                    }
                }
            }

            let mut tile = TileData::new(x0, y0, x1, y1, smin_f);
            let nx0_b = tile.levels[0].nx;
            let ny0_b = tile.levels[0].ny;
            let cell0 = smin_f / SQRT_2 as f32;
            let mut base_occ = vec![false; nx0_b * ny0_b];
            let mut order: Vec<u16> = (0..(nx0_b * ny0_b) as u16).collect();
            let stream = ((ty as u64) << 32) ^ (tx as u64) ^ 0x5719_91e0_u64;
            let mut r = rng(seed, stream);
            for i in (1..order.len()).rev() {
                let k = r.below(i as u64 + 1) as usize;
                order.swap(i, k);
            }

            let mut active: Vec<u32> = Vec::with_capacity(64);
            let mut cursor = 0usize;
            const K: usize = 14;
            let step_ang = TAU / K as f64;

            let try_place =
                |x: f32, y: f32, sp: f32, tile: &mut TileData, base_occ: &mut [bool], active: &mut Vec<u32>| -> bool {
                    let bi = (((x - x0) * tile.levels[0].inv_cell) as usize).min(nx0_b - 1);
                    let bj = (((y - y0) * tile.levels[0].inv_cell) as usize).min(ny0_b - 1);
                    let bc = bj * nx0_b + bi;
                    if base_occ[bc] {
                        return false;
                    }
                    if tile.conflicts(x, y, sp) {
                        return false;
                    }
                    for nb in &neighbors {
                        if nb.conflicts(x, y, sp) {
                            return false;
                        }
                    }
                    let pid = tile.insert(x, y, sp, inv_smin);
                    base_occ[bc] = true;
                    active.push(pid as u32);
                    true
                };

            loop {
                while !active.is_empty() {
                    let k = r.below(active.len() as u64) as usize;
                    let a = tile.pts[active[k] as usize];
                    let sa = a[2] * 2.0;
                    let ang0 = r.f64() * TAU;
                    let mut placed = false;
                    for ci in 0..K {
                        let ang = ang0 + (ci as f64 + r.f64()) * step_ang;
                        let rad = sa * (1.02 + 0.88 * r.f64() as f32);
                        let (sn, cs) = ang.sin_cos();
                        let x = a[0] + rad * cs as f32;
                        let y = a[1] + rad * sn as f32;
                        if x < x0 || x >= x1 || y < y0 || y >= y1 {
                            continue;
                        }
                        let sp = sp_grid.at(x, y);
                        if sp <= 0.0 {
                            continue;
                        }
                        if try_place(x, y, sp, &mut tile, &mut base_occ, &mut active) {
                            placed = true;
                            break;
                        }
                    }
                    if !placed {
                        active.swap_remove(k);
                    }
                }
                let mut restarted = false;
                while cursor < order.len() {
                    let c = order[cursor] as usize;
                    cursor += 1;
                    if base_occ[c] {
                        continue;
                    }
                    let bx = c % nx0_b;
                    let by = c / nx0_b;
                    let x = x0 + (bx as f32 + r.f64() as f32) * cell0;
                    let y = y0 + (by as f32 + r.f64() as f32) * cell0;
                    if x >= x1 || y >= y1 {
                        continue;
                    }
                    let sp = sp_grid.at(x, y);
                    if sp <= 0.0 {
                        continue;
                    }
                    if try_place(x, y, sp, &mut tile, &mut base_occ, &mut active) {
                        restarted = true;
                        break;
                    }
                }
                if !restarted {
                    break;
                }
            }
            tile
        });
        for ((tx, ty), td) in jobs.into_iter().zip(results) {
            tiles[ty * ntx + tx] = Some(td);
        }
    }

    let total: usize = tiles.iter().map(|t| t.as_ref().map_or(0, |td| td.pts.len())).sum();
    let mut out = Vec::with_capacity(total);
    for td in tiles.into_iter().flatten() {
        out.extend_from_slice(&td.pts);
    }
    out
}

/// `stipple`.
pub fn stipple_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (inch, seed, canvas) = (ctx.inch, p.seed("seed"), ctx.canvas);
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let d = doc_len(p, "spacing", inch / 32.0);
    if canvas.w * canvas.h / (d * d) > 4.0e6 {
        return Err(Error::value(format!(
            "stipple: a spacing of {d:.3} units is too fine for this area; use a larger spacing"
        )));
    }
    let (src, is_self) = take_source(layer, p);
    let mut tone = Tone::from_value(&src, canvas, canvas, is_self, d / 2.0, "stipple")?;
    tone.blur(0.5 * d);
    tone.shape(p.f("gamma"), p.f("contrast"));
    let (size, var) = (p.f("diameter_fraction"), p.f("variation"));

    let pts = blue_noise_tiles(
        canvas,
        d,
        &tone.f,
        |v| {
            let t = v as f64;
            if t < 0.004 {
                0.0
            } else {
                let dens = dot_at(t, size, var).1;
                if dens < DENS_FLOOR { 0.0 } else { (d / dens.sqrt()) as f32 }
            }
        },
        seed,
    );

    let clip = grow(ext, d * 2.5);
    if p.b("paths") {
        let mut strokes = Vec::with_capacity(pts.len());
        for pt in &pts {
            let (x, y) = (pt[0] as f64, pt[1] as f64);
            if !inside(clip, [x, y]) {
                continue;
            }
            let t = tone.at(x, y);
            if t >= 0.004 {
                let (dia, _) = dot_at(t, size, var);
                strokes.push(Stroke::dot(x, y, dia * d));
            }
        }
        return paths_value(&strokes);
    }

    let mut dots: Vec<[f32; 4]> = Vec::with_capacity(pts.len());
    for pt in &pts {
        let (x, y) = (pt[0] as f64, pt[1] as f64);
        if !inside(clip, [x, y]) {
            continue;
        }
        let t = tone.at(x, y);
        if t >= 0.004 {
            let (dia, _) = dot_at(t, size, var);
            // Each dot stands for the tone over its share of the paper (dots sit
            // about DOTS_PER_SPACING2 per local spacing squared).
            let sp = 2.0 * pt[2] as f64;
            dots.push([pt[0], pt[1], (dia * d) as f32, (t * sp * sp / DOTS_PER_SPACING2) as f32]);
        }
    }
    let ink = p.color("color");
    render::draw_dots(layer, &dots, ink, d);
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dots_carry_the_tone() {
        for &t in &[0.05, 0.3, 0.6, 0.95] {
            for &v in &[0.0, 0.6, 1.0] {
                let (dia, dens) = dot_at(t, 0.8, v);
                let c = cover(dia * dens.sqrt());
                assert!((c - t).abs() < 1e-6, "{t} {v}: {c}");
            }
        }
    }
}
