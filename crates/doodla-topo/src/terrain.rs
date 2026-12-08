//! Terrain: an elevation field that reads like real land.
//!
//! The broad shape is fractal noise whose finer octaves are damped where the coarser
//! ones are already steep, so slopes come out smooth and crests sharp, blended with a
//! ridged octave stack for mountain chains. That surface is then carved by running
//! water on a coarse grid fixed in document units: every cell drains to its steepest
//! downhill neighbor (pits are flooded first so all water reaches the edge), the
//! drainage area is summed downstream, and each cell is lowered toward its receiver
//! in proportion to a power of that area (an implicit stream-power step, stable at
//! any step size), while the original surface keeps rising underneath. Valleys branch
//! and deepen into dendritic river networks, which is what makes contour lines bend
//! into the familiar upstream-pointing V's. Finer detail than the grid is added per
//! pixel, band-limited to the render density.

use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::rng::mix64;
use doodla_core::{Field, Rect, par};

/// Settings for [`terrain`].
#[derive(Clone, Copy, Debug)]
pub struct Terrain {
    /// Size of the largest landforms, document units.
    pub scale: f64,
    /// Elevation of the highest point.
    pub peak: f64,
    /// Fraction of the canvas under water (below 0).
    pub sea: f64,
    /// 0 rolling hills, 1 sharp mountain chains.
    pub ridges: f32,
    /// 0 raw noise, 1 fully carved by water.
    pub erosion: f32,
    /// How much each finer octave keeps.
    pub roughness: f32,
    /// Domain warp, in units of scale.
    pub warp: f32,
    /// Random seed.
    pub seed: u64,
}

/// The carved surface on its coarse grid, normalized: 0 at sea level (or the lowest
/// point), 1 at the highest point inside the canvas, negative under water down to -1.
pub struct Coarse {
    /// Normalized elevation on the grid.
    pub field: Field,
    /// Size of one grid cell, document units.
    pub cell: f64,
}

#[inline]
fn grad_noise(n: &Noise, x: f64, y: f64) -> (f32, f32, f32) {
    const E: f64 = 0.01;
    let v = n.simplex2(x, y);
    let dx = (n.simplex2(x + E, y) - n.simplex2(x - E, y)) / (2.0 * E as f32);
    let dy = (n.simplex2(x, y + E) - n.simplex2(x, y - E)) / (2.0 * E as f32);
    (v, dx, dy)
}

/// The uncarved surface at `(u, v)` in units of scale, roughly 0..1.
fn base(t: &Terrain, noises: &[Noise; 4], u: f64, v: f64) -> f32 {
    // Domain warp: push the sample point around with slow noise.
    let (mut u, mut v) = (u, v);
    if t.warp > 0.0 {
        let w = t.warp as f64;
        let wx = noises[2].fbm2(NoiseKind::Simplex, u * 0.8, v * 0.8, 3.0, 0.5) as f64;
        let wy = noises[2].fbm2(NoiseKind::Simplex, u * 0.8 + 31.7, v * 0.8 - 17.3, 3.0, 0.5) as f64;
        u += w * wx;
        v += w * wy;
    }
    // Slope-damped fBm: an octave counts for less where the coarser ones are steep.
    let (mut sum, mut norm, mut amp, mut f) = (0.0f32, 0.0f32, 1.0f32, 1.0f64);
    let (mut gx, mut gy) = (0.0f32, 0.0f32);
    for o in 0..7 {
        let (n, dx, dy) = grad_noise(&noises[0], u * f + o as f64 * 17.13, v * f - o as f64 * 9.71);
        gx += dx * amp * f as f32 * 0.3;
        gy += dy * amp * f as f32 * 0.3;
        sum += amp * n / (1.0 + gx * gx + gy * gy);
        norm += amp;
        amp *= t.roughness;
        f *= 2.0;
    }
    let damped = 0.5 + 0.62 * sum / norm;
    // Ridged stack: sharp crests where the noise crosses zero, each octave weighted
    // by the crest strength of the one before.
    let (mut rsum, mut rnorm, mut ramp, mut weight, mut f) = (0.0f32, 0.0f32, 1.0f32, 1.0f32, 0.9f64);
    for o in 0..6 {
        let n = noises[1].simplex2(u * f + o as f64 * 5.3, v * f + o as f64 * 3.1);
        let r = (1.0 - n.abs()).powi(2);
        let r = r * weight;
        weight = (r * 1.6).clamp(0.0, 1.0);
        rsum += r * ramp;
        rnorm += ramp;
        ramp *= t.roughness;
        f *= 2.0;
    }
    let ridged = rsum / rnorm;
    // Broad uplands and lowlands, so not every part of the map is equally rugged.
    let broad = 0.5 + 0.5 * noises[3].fbm2(NoiseKind::Simplex, u * 0.35, v * 0.35, 2.0, 0.5);
    let hill = damped * (1.0 - t.ridges) + ridged * t.ridges * 1.1;
    hill * (0.45 + 0.75 * broad) + 0.25 * broad
}

/// Height buckets of the pit flood.
const NBUCKETS: usize = 4096;

const NB: [(i32, i32, f32); 8] = [
    (-1, 0, 1.0),
    (1, 0, 1.0),
    (0, -1, 1.0),
    (0, 1, 1.0),
    (-1, -1, std::f32::consts::SQRT_2),
    (1, -1, std::f32::consts::SQRT_2),
    (-1, 1, std::f32::consts::SQRT_2),
    (1, 1, std::f32::consts::SQRT_2),
];

/// Carves `h` (a `w x hh` grid) with `iters` stream-power steps; `uplift` keeps the
/// original relief rising underneath.
fn carve(h: &mut [f32], w: usize, hh: usize, uplift: &[f32], iters: usize, k: f32, salt: u64) {
    let n = w * hh;
    let mut order: Vec<u32> = Vec::with_capacity(n);
    let mut recv: Vec<u32> = vec![0; n];
    let mut area: Vec<f32> = vec![0.0; n];
    let mut seen: Vec<bool> = vec![false; n];
    let mut rank: Vec<u32> = vec![0; n];
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); NBUCKETS];
    let eps = 1e-6f32;
    for it in 0..iters {
        // Flood pits from the edge inward so every cell drains out of the grid. The
        // land changes slowly, so the flood (the costly part) is redone every third
        // step; in between, flow only goes to neighbors earlier in the flood order,
        // which keeps the order downstream-first.
        let flood = it % 3 == 0;
        if flood {
            // A bucketed flood (linear time): cells are taken lowest bucket first,
            // and a cell found below the current level is raised to it (filling the
            // pit). Within a bucket the order is approximate; receivers are only taken
            // from cells earlier in the order, so the order stays downstream-first.
            order.clear();
            seen.iter_mut().for_each(|s| *s = false);
            let (lo, hi) = min_max(h);
            let scale = (NBUCKETS - 1) as f32 / (hi - lo).max(1e-12);
            let key = |z: f32| (((z - lo) * scale) as usize).min(NBUCKETS - 1);
            buckets.iter_mut().for_each(|b| b.clear());
            for i in 0..n {
                let (x, y) = (i % w, i / w);
                if x == 0 || y == 0 || x == w - 1 || y == hh - 1 {
                    buckets[key(h[i])].push(i as u32);
                    seen[i] = true;
                    recv[i] = i as u32;
                }
            }
            for b in 0..NBUCKETS {
                let mut q = std::mem::take(&mut buckets[b]);
                let mut k = 0;
                while k < q.len() {
                    let i = q[k] as usize;
                    k += 1;
                    order.push(i as u32);
                    let z = h[i];
                    let (x, y) = ((i % w) as i32, (i / w) as i32);
                    for &(dx, dy, _) in &NB {
                        let (nx, ny) = (x + dx, y + dy);
                        if nx < 0 || ny < 0 || nx >= w as i32 || ny >= hh as i32 {
                            continue;
                        }
                        let j = ny as usize * w + nx as usize;
                        if !seen[j] {
                            seen[j] = true;
                            if h[j] <= z + eps {
                                h[j] = z + eps;
                            }
                            let kb = key(h[j]).max(b);
                            if kb == b {
                                q.push(j as u32);
                            } else {
                                buckets[kb].push(j as u32);
                            }
                        }
                    }
                }
                q.clear();
                buckets[b] = q;
            }
            for (r, &i) in order.iter().enumerate() {
                rank[i as usize] = r as u32;
            }
        }
        // Receivers on the flooded surface: a random downhill neighbor, chosen with
        // odds in proportion to its slope, so flow does not lock onto the grid's eight
        // directions and carve parallel streaks. Lower neighbors were flooded first, so
        // the flood order is also a downstream-first order.
        for &i in &order {
            let i = i as usize;
            let (x, y) = ((i % w) as i32, (i / w) as i32);
            if x == 0 || y == 0 || x == w as i32 - 1 || y == hh as i32 - 1 {
                recv[i] = i as u32;
                continue;
            }
            let mut cand = [(0usize, 0.0f32); 8];
            let mut nc = 0;
            let mut total = 0.0f32;
            for &(dx, dy, d) in &NB {
                let j = (y + dy) as usize * w + (x + dx) as usize;
                let s = (h[i] - h[j]) / d;
                if s > 0.0 && rank[j] < rank[i] {
                    let wgt = s * s;
                    cand[nc] = (j, wgt);
                    nc += 1;
                    total += wgt;
                }
            }
            if nc == 0 {
                recv[i] = i as u32;
                continue;
            }
            let mut r =
                doodla_core::rng::unit_f32(mix64(salt ^ (i as u64).wrapping_mul(0x9e37_79b9) ^ it as u64)) * total;
            let mut pick = cand[nc - 1].0;
            for &(j, wgt) in &cand[..nc] {
                if r < wgt {
                    pick = j;
                    break;
                }
                r -= wgt;
            }
            recv[i] = pick as u32;
        }
        // Drainage area, summed from the ridges down.
        area.iter_mut().for_each(|a| *a = 1.0);
        for &i in order.iter().rev() {
            let r = recv[i as usize] as usize;
            if r != i as usize {
                area[r] += area[i as usize];
            }
        }
        // Implicit stream-power step from the outlets up, plus uplift.
        for &i in &order {
            let i = i as usize;
            let r = recv[i] as usize;
            if r == i {
                continue;
            }
            let (dx, dy) = ((i % w) as i32 - (r % w) as i32, (i / w) as i32 - (r / w) as i32);
            let d = if dx != 0 && dy != 0 { std::f32::consts::SQRT_2 } else { 1.0 };
            let f = k * area[i].sqrt() / d;
            h[i] = (h[i] + uplift[i] + f * h[r]) / (1.0 + f);
        }
        // A little hillslope creep rounds the crests between valleys.
        let prev = h.to_vec();
        par::rows_mut(h, w, |y, row| {
            if y == 0 || y == hh - 1 {
                return;
            }
            for x in 1..w - 1 {
                let i = y * w + x;
                let lap = prev[i - 1] + prev[i + 1] + prev[i - w] + prev[i + w] - 4.0 * prev[i];
                row[x] = prev[i] + 0.15 * lap;
            }
        });
    }
}

/// The carved surface for `t` over `canvas`, on a grid fixed in document units (so
/// every render density sees the same land).
pub fn coarse(t: &Terrain, canvas: Rect) -> Coarse {
    let long = canvas.w.max(canvas.h).max(1e-9);
    let margin = 0.12 * long;
    let (ew, eh) = (canvas.w + 2.0 * margin, canvas.h + 2.0 * margin);
    // About 56 cells per landform, at most 320 across the long side.
    let mut cell = t.scale / 64.0;
    cell = cell.max(ew.max(eh) / 384.0);
    let (w, h) = (((ew / cell).ceil() as usize).max(8), ((eh / cell).ceil() as usize).max(8));
    let ext = Rect::new(canvas.x - margin, canvas.y - margin, w as f64 * cell, h as f64 * cell);
    let s = t.seed;
    let noises = [
        Noise::new(mix64(s ^ 0x7e11)),
        Noise::new(mix64(s ^ 0x41d9)),
        Noise::new(mix64(s ^ 0x9a03)),
        Noise::new(mix64(s ^ 0x55c1)),
    ];
    let mut data = vec![0.0f32; w * h];
    par::rows_mut(&mut data, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let px = ext.x + (x as f64 + 0.5) * cell;
            let py = ext.y + (y as f64 + 0.5) * cell;
            *o = base(t, &noises, px / t.scale, py / t.scale);
        }
    });
    if t.erosion > 0.0 {
        let raw = data.clone();
        let (rlo, rhi) = min_max(&raw);
        let span = (rhi - rlo).max(1e-9);
        // The land grows from a nearly flat plain, lifted in the pattern of the raw
        // surface (mountains rise fastest where it is high), while rivers cut it down;
        // after enough steps the two balance and every slope drains through a
        // branching valley network.
        let uplift: Vec<f32> = raw.iter().map(|&z| 0.02 * (0.08 + ((z - rlo) / span).powf(1.6))).collect();
        let mut carved: Vec<f32> = raw
            .iter()
            .enumerate()
            .map(|(i, &z)| 0.05 * (z - rlo) / span + 1e-4 * doodla_core::rng::unit_f32(mix64(s ^ i as u64)))
            .collect();
        carve(&mut carved, w, h, &uplift, 36, 0.35, mix64(s ^ 0xca7e));
        // Soften what is left of the grid.
        let mut cf = Field::from_data(w, h, ext, carved);
        doodla_core::blur::gaussian_field(&mut cf, 0.8, 0.8, doodla_core::blur::Edge::Extend);
        let carved = cf.data;
        // Rescale the carved surface to the raw range, then blend.
        let (clo, chi) = min_max(&carved);
        let sc = span / (chi - clo).max(1e-9);
        let e = t.erosion;
        for (d, (&r, &c)) in data.iter_mut().zip(raw.iter().zip(&carved)) {
            let c = rlo + (c - clo) * sc;
            *d = r * (1.0 - e) + c * e;
        }
    }
    // Normalize over the cells inside the canvas.
    let mut inside: Vec<f32> = Vec::new();
    for y in 0..h {
        for x in 0..w {
            let px = ext.x + (x as f64 + 0.5) * cell;
            let py = ext.y + (y as f64 + 0.5) * cell;
            if px >= canvas.x && py >= canvas.y && px <= canvas.x + canvas.w && py <= canvas.y + canvas.h {
                inside.push(data[y * w + x]);
            }
        }
    }
    if inside.is_empty() {
        inside = data.clone();
    }
    inside.sort_by(|a, b| a.total_cmp(b));
    let lo = inside[0];
    let hi = inside[inside.len() - 1];
    let sea = t.sea.clamp(0.0, 0.98);
    let level = inside[((inside.len() - 1) as f64 * sea).round() as usize];
    let up = (hi - level).max(1e-9);
    let down = (level - lo).max(1e-9);
    for d in data.iter_mut() {
        let z = *d - level;
        // Land rises with a gentle bias toward lowlands, as real hypsometry does.
        *d = if z >= 0.0 { (z / up).powf(1.15) } else { -(-z / down).min(1.5).powf(0.8) };
    }
    Coarse { field: Field::from_data(w, h, ext, data), cell }
}

fn min_max(v: &[f32]) -> (f32, f32) {
    v.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(a, b), &x| (a.min(x), b.max(x)))
}

/// Fills `out` (a field on its own grid) with elevation: the carved surface
/// upsampled, plus band-limited fine detail. Land runs 0..peak; water goes down to
/// about 0.35 peak below sea level.
pub fn render(t: &Terrain, coarse: &Coarse, out: &mut Field) {
    let ext = out.extent;
    let (w, h) = (out.width, out.height);
    let (dw, dh) = (ext.w / w as f64, ext.h / h as f64);
    let detail = Noise::new(mix64(t.seed ^ 0xde7a));
    // The finest feature the coarse grid carries; detail starts a little above it.
    let cell = coarse.cell * 2.5;
    let cell_px = cell / dw.max(1e-12);
    let peak = t.peak as f32;
    let rough = t.roughness;
    // Without a sea no ground may dip below 0 (bicubic overshoot would make puddles).
    let floor = if t.sea <= 0.0 { 0.0 } else { f32::NEG_INFINITY };
    par::rows_mut(&mut out.data, w, |y, row| {
        let py = ext.y + (y as f64 + 0.5) * dh;
        for (x, o) in row.iter_mut().enumerate() {
            let px = ext.x + (x as f64 + 0.5) * dw;
            let z = coarse.field.sample_bicubic(px, py).max(floor);
            let d = detail.fbm2_px(NoiseKind::Simplex, px / cell, py / cell, 3.0, cell_px, rough.max(0.35));
            // Rough uplands, smooth valley floors and sea beds; detail never crosses
            // the shoreline.
            let z = if z >= 0.0 { (z + d * 0.018 * z.min(1.0).powf(0.7)).max(0.0) } else { z };
            *o = if z >= 0.0 { z * peak } else { z * 0.35 * peak };
        }
    });
}
