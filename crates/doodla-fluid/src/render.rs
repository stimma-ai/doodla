//! Drawing the liquid onto a layer, wet or dried.
//!
//! The simulation grid is coarse and fixed in document units; the picture is made
//! at the layer's own density so a preview and a final agree:
//!
//! - **Edges** come from a smooth presence field sampled bicubically and cut at its
//!   midpoint with an antialiasing ramp about a pixel wide, displaced by fine noise
//!   (in document units, octaves band-limited to the pixel size) for the ragged
//!   contact line of a real spill.
//! - **Color** is Kubelka-Munk: each liquid carries absorption and scattering per
//!   millimeter, so a thin film is a pale glaze, a pool is dark and rich, and body
//!   paints hide what is under them. Pigment that soaked into the paper is added as
//!   stain.
//! - **Drying** carries part of a watery liquid's pigment to the edge of each spot
//!   (the coffee ring): the edge band gets `A / w` times the pigment, where `A` is
//!   half the spot's inner radius and `w` the band width, which conserves pigment
//!   for a round spot. Granulating pigment settles into the paper's valleys.
//! - **Relief**: the dried film (thickness times solids) is returned as a height
//!   field and lit with the relief family's lighting; glossy liquids get a clear
//!   coat that reflects a studio.

use crate::liquid::{NP, P_GLOSS, P_GRAN, P_K, P_LC, P_MOB, P_RING, P_S, P_SLOT, P_SNAP, P_SOLID, SLOTS, km_reflect};
use crate::sim::{I_H, I_M, I_W, SS, ST, Sim};
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::{Field, Layer, Rect, color, par};
use doodla_relief::light::apply_terms_linear;
use doodla_relief::surface::{Environment, Surface, View, shade_surface};
use doodla_relief::{Light, ReliefShading, relief_terms, signed_distance};

/// Channels per cell in the prepared concentration buffer: the carried quantities
/// plus the ring catchment `A` (mm).
const CC: usize = NP + 1;
/// Width of the dried edge band, mm.
const RING_MM: f32 = 0.3;
/// Optical depth at which dye saturates: paper holds only so much dye, so pools
/// deepen toward the ink's own masstone instead of going black.
const DYE_SAT: f32 = 3.5;
/// Thickness (mm) at which a cell reads as fully covered.
const H_VIS: f32 = 0.006;
/// Stain amount (absorption plus scattering optical depth) that reads as stained.
const S_VIS: f32 = 0.012;
/// Slope of a film's rounded edge (about 30 degrees).
const EDGE_SLOPE: f32 = 0.6;

/// How to draw.
#[derive(Clone, Copy, Debug)]
pub struct DrawOpts {
    /// Draw the dried result (true) or the liquid as it is now.
    pub dry: bool,
    /// Multiplies the dried edge rings.
    pub ring: f32,
    /// Relief exaggeration for lighting; 0 draws flat.
    pub relief: f32,
    /// Overrides every liquid's gloss.
    pub gloss: Option<f32>,
    /// The light.
    pub light: Light,
    /// The surroundings seen in glossy reflections.
    pub env: Environment,
}

/// What drawing returns besides the pixels.
pub struct Drawn {
    /// Thickness of the dried (or wet) film in document units, on the layer grid.
    pub height: Field,
    /// Where liquid or stain is, 0..1, on the layer grid.
    pub coverage: Field,
}

/// One row of pixels with its height, gloss and coverage rows.
type RowSet<'a> = (&'a mut [f32], (&'a mut [f32], (&'a mut [f32], &'a mut [f32])));

/// The grid quantities prepared for sampling.
struct Prep {
    nx: usize,
    ny: usize,
    /// Thickness (mm), shaped by surface tension and softened.
    h: Vec<f32>,
    /// Presence of liquid, 0..1.
    pres: Vec<f32>,
    /// Carried quantities per mm, extended past each spot, plus the catchment.
    conc: Vec<f32>,
    /// Paper water, 0..1 of saturation.
    water: Vec<f32>,
    /// Presence of stain, 0..1.
    spres: Vec<f32>,
    /// How sharp the stain's edge is, 0 soft to 1 crisp.
    ssharp: Vec<f32>,
    /// Stain amounts, extended past each stained spot.
    stain: Vec<f32>,
    /// Ring catchment (mm) for stains.
    catchment: Vec<f32>,
    /// Pigment (liquid and stain) relative to the most within about 2 mm, 0..1:
    /// low at the fading fringe of a spot.
    fringe: Vec<f32>,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bilinear sample of channel `ch` of a `stride`-interleaved grid.
#[inline]
fn bilinear(d: &[f32], nx: usize, ny: usize, stride: usize, ch: usize, gx: f64, gy: f64) -> f32 {
    let x0 = gx.floor();
    let y0 = gy.floor();
    let (tx, ty) = ((gx - x0) as f32, (gy - y0) as f32);
    let cl = |v: f64, n: usize| (v as isize).clamp(0, n as isize - 1) as usize;
    let (i0, i1) = (cl(x0, nx), cl(x0 + 1.0, nx));
    let (j0, j1) = (cl(y0, ny), cl(y0 + 1.0, ny));
    let at = |i: usize, j: usize| d[(j * nx + i) * stride + ch];
    let a = at(i0, j0) + (at(i1, j0) - at(i0, j0)) * tx;
    let b = at(i0, j1) + (at(i1, j1) - at(i0, j1)) * tx;
    a + (b - a) * ty
}

/// Bilinear weights and indices, for sampling many channels at one point.
#[derive(Clone, Copy)]
struct Taps {
    k: [usize; 4],
    w: [f32; 4],
}

impl Taps {
    #[inline]
    fn new(nx: usize, ny: usize, gx: f64, gy: f64) -> Self {
        let x0 = gx.floor();
        let y0 = gy.floor();
        let (tx, ty) = ((gx - x0) as f32, (gy - y0) as f32);
        let cl = |v: f64, n: usize| (v as isize).clamp(0, n as isize - 1) as usize;
        let (i0, i1) = (cl(x0, nx), cl(x0 + 1.0, nx));
        let (j0, j1) = (cl(y0, ny), cl(y0 + 1.0, ny));
        Self {
            k: [j0 * nx + i0, j0 * nx + i1, j1 * nx + i0, j1 * nx + i1],
            w: [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty],
        }
    }

    #[inline]
    fn get(&self, d: &[f32], stride: usize, ch: usize) -> f32 {
        let mut v = 0.0;
        for t in 0..4 {
            v += self.w[t] * d[self.k[t] * stride + ch];
        }
        v
    }
}

/// Catmull-Rom sample of a single-channel grid.
#[inline]
fn bicubic(d: &[f32], nx: usize, ny: usize, gx: f64, gy: f64) -> f32 {
    let x0 = gx.floor();
    let y0 = gy.floor();
    let cr = |t: f32| {
        let t2 = t * t;
        let t3 = t2 * t;
        [
            0.5 * (-t3 + 2.0 * t2 - t),
            0.5 * (3.0 * t3 - 5.0 * t2 + 2.0),
            0.5 * (-3.0 * t3 + 4.0 * t2 + t),
            0.5 * (t3 - t2),
        ]
    };
    let wx = cr((gx - x0) as f32);
    let wy = cr((gy - y0) as f32);
    let (i, j) = (x0 as isize, y0 as isize);
    let mut acc = 0.0;
    for (dj, wj) in wy.iter().enumerate() {
        let jj = (j + dj as isize - 1).clamp(0, ny as isize - 1) as usize;
        let row = &d[jj * nx..(jj + 1) * nx];
        let mut r = 0.0;
        for (di, wi) in wx.iter().enumerate() {
            let ii = (i + di as isize - 1).clamp(0, nx as isize - 1) as usize;
            r += wi * row[ii];
        }
        acc += wj * r;
    }
    acc
}

/// The resting shape surface tension gives each spot: inside its footprint the
/// surface solves `lap(u) - u / lc^2 = -1` (zero at the contact line), a spherical
/// cap for a drop smaller than the capillary length `lc` and a flat plateau with a
/// rounded meniscus for a puddle, scaled to the spot's volume. Watery and medium
/// liquids take this shape; very thick paint keeps the shape it was left in.
fn shape_by_tension(sim: &Sim, h: &[f32]) -> Vec<f32> {
    let (nx, ny) = (sim.nx, sim.ny);
    let n = nx * ny;
    let inside: Vec<bool> = h.iter().map(|&v| v > H_VIS).collect();
    let Some((x0, y0, x1, y1)) = sim.wet_bounds(1) else { return h.to_vec() };
    let dx = sim.dx() as f32;
    // Per-cell screening 1/lc^2 in cells and the blend weight.
    let mut screen = vec![0.0f32; n];
    let mut weight = vec![0.0f32; n];
    for k in 0..n {
        if inside[k] {
            let c = &sim.state[k * ST..(k + 1) * ST];
            let inv = 1.0 / c[I_H];
            let lc = (c[I_M + P_LC] * inv).max(0.3) / dx;
            screen[k] = 1.0 / (lc * lc);
            // Viscosity from the mobility rho / (3 mu) with rho about 1.2 g/cm^3.
            let mu = 1.2e-3 / (3.0 * (c[I_M + P_MOB] * inv).exp());
            weight[k] = (1.0 - mu.log10() / 1.5).clamp(0.15, 1.0);
            // On wet paper there is no contact line to shape a drop.
            let wet = (c[I_W] / sim.cap.max(1e-6)).clamp(0.0, 1.0);
            weight[k] *= 1.0 - smoothstep(0.2, 0.6, wet);
        }
    }
    // Jacobi iterations restricted to the wet box; ping-pong buffers by rows.
    let mut u = vec![0.0f32; n];
    let mut next = vec![0.0f32; n];
    for _ in 0..70 {
        par::rows_mut(&mut next, nx, |y, row| {
            if y < y0 || y >= y1 {
                return;
            }
            for x in x0..x1 {
                let k = y * nx + x;
                if !inside[k] {
                    row[x] = 0.0;
                    continue;
                }
                let at = |q: usize| if inside[q] { u[q] } else { 0.0 };
                let mut s = 1.0;
                if x > 0 {
                    s += at(k - 1);
                }
                if x + 1 < nx {
                    s += at(k + 1);
                }
                if y > 0 {
                    s += at(k - nx);
                }
                if y + 1 < ny {
                    s += at(k + nx);
                }
                row[x] = s / (4.0 + screen[k]);
            }
        });
        std::mem::swap(&mut u, &mut next);
    }
    let (lab, nl) = label(nx, ny, &inside);
    let mut vol = vec![0.0f64; nl + 1];
    let mut uv = vec![0.0f64; nl + 1];
    for k in 0..n {
        let l = lab[k] as usize;
        if l > 0 {
            vol[l] += h[k] as f64;
            uv[l] += u[k] as f64;
        }
    }
    (0..n)
        .map(|k| {
            let l = lab[k] as usize;
            if l == 0 || uv[l] <= 0.0 {
                return h[k];
            }
            let dome = (u[k] as f64 * vol[l] / uv[l]) as f32;
            h[k] + (dome - h[k]) * weight[k]
        })
        .collect()
}

/// Labels 4-connected cells where `inside` is true; returns labels (0 = outside)
/// and the count.
fn label(nx: usize, ny: usize, inside: &[bool]) -> (Vec<u32>, usize) {
    let mut lab = vec![0u32; nx * ny];
    let mut n = 0u32;
    let mut stack = Vec::new();
    for start in 0..nx * ny {
        if !inside[start] || lab[start] != 0 {
            continue;
        }
        n += 1;
        lab[start] = n;
        stack.push(start);
        while let Some(k) = stack.pop() {
            let (x, y) = (k % nx, k / nx);
            let mut visit = |q: usize| {
                if inside[q] && lab[q] == 0 {
                    lab[q] = n;
                    stack.push(q);
                }
            };
            if x > 0 {
                visit(k - 1);
            }
            if x + 1 < nx {
                visit(k + 1);
            }
            if y > 0 {
                visit(k - nx);
            }
            if y + 1 < ny {
                visit(k + nx);
            }
        }
    }
    (lab, n as usize)
}

/// Fills cells not yet `known` from known 4-neighbors, `iters` times, so bilinear
/// sampling just outside a spot reads the spot's own values instead of zero.
fn extend(data: &mut [f32], known: &mut [bool], nx: usize, ny: usize, ch: usize, iters: usize) {
    for _ in 0..iters {
        let prev = data.to_vec();
        let prev_known = known.to_vec();
        for y in 0..ny {
            for x in 0..nx {
                let k = y * nx + x;
                if prev_known[k] {
                    continue;
                }
                let mut cnt = 0.0;
                let mut first = true;
                for q in [
                    (x > 0).then(|| k - 1),
                    (x + 1 < nx).then(|| k + 1),
                    (y > 0).then(|| k - nx),
                    (y + 1 < ny).then(|| k + nx),
                ]
                .into_iter()
                .flatten()
                {
                    if prev_known[q] {
                        if first {
                            data[k * ch..(k + 1) * ch].fill(0.0);
                            first = false;
                        }
                        for c in 0..ch {
                            data[k * ch + c] += prev[q * ch + c];
                        }
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    for c in 0..ch {
                        data[k * ch + c] /= cnt;
                    }
                    known[k] = true;
                }
            }
        }
    }
}

/// Largest value within `r` cells (a square window), separably.
fn max_filter(v: &[f32], nx: usize, ny: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; nx * ny];
    par::rows_mut(&mut tmp, nx, |y, row| {
        let src = &v[y * nx..(y + 1) * nx];
        for (x, o) in row.iter_mut().enumerate() {
            *o = src[x.saturating_sub(r)..(x + r + 1).min(nx)].iter().cloned().fold(0.0, f32::max);
        }
    });
    let mut out = vec![0.0f32; nx * ny];
    par::rows_mut(&mut out, nx, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut m = 0.0f32;
            for j in y.saturating_sub(r)..(y + r + 1).min(ny) {
                m = m.max(tmp[j * nx + x]);
            }
            *o = m;
        }
    });
    out
}

/// A presence field softened over about a cell, so its midline is a smooth
/// contour rather than the outline of square cells.
fn soften(sim: &Sim, v: Vec<f32>) -> Vec<f32> {
    let mut f = Field::from_data(sim.nx, sim.ny, sim.grid_extent(), v);
    doodla_core::blur::gaussian_field(&mut f, 0.75, 0.75, doodla_core::blur::Edge::Transparent);
    f.data
}

fn prepare(sim: &Sim) -> Prep {
    let (nx, ny) = (sim.nx, sim.ny);
    let n = nx * ny;
    let h: Vec<f32> = sim.state.chunks_exact(ST).map(|c| c[I_H]).collect();
    let shaped = shape_by_tension(sim, &h);
    // Thickness softened a little for drawing: surface tension smooths what the
    // grid cannot resolve.
    let mut hs = Field::from_data(nx, ny, sim.grid_extent(), shaped);
    doodla_core::blur::gaussian_field(&mut hs, 0.6, 0.6, doodla_core::blur::Edge::Transparent);
    let hs = hs.data;
    // Presence relative to the thickest neighbor, so a dome's thin rim cells count
    // partly and small drops come out round.
    let pres_raw: Vec<f32> = (0..n)
        .map(|k| {
            let (x, y) = (k % nx, k / nx);
            let mut m = 0.0f32;
            let mut rim = false;
            for j in y.saturating_sub(1)..(y + 2).min(ny) {
                for i in x.saturating_sub(1)..(x + 2).min(nx) {
                    m = m.max(h[j * nx + i]);
                    rim |= h[j * nx + i] <= 0.0;
                }
            }
            // Only cells on the rim of a spot are judged against their thickest
            // neighbor; inside a spot any liquid counts.
            let vis = if rim { H_VIS.max(0.35 * m) } else { H_VIS };
            smoothstep(0.0, vis, h[k])
        })
        .collect();
    let pres = soften(sim, pres_raw);
    let water: Vec<f32> = sim.state.chunks_exact(ST).map(|c| (c[I_W] / sim.cap.max(1e-6)).clamp(0.0, 1.0)).collect();
    let mut conc = vec![0.0f32; n * CC];
    let mut known = vec![false; n];
    for k in 0..n {
        let c = &sim.state[k * ST..(k + 1) * ST];
        if c[I_H] > 1e-6 {
            let inv = 1.0 / c[I_H];
            for p in 0..NP {
                conc[k * CC + p] = c[I_M + p] * inv;
            }
            known[k] = true;
        }
    }
    // Pigment in the paper: its presence, and how sharp its edge is (a drop that
    // soaked into dry paper has a crisp edge; dye that spread through wet paper
    // fades out softly).
    let stain_total: Vec<f32> = sim.stain.chunks_exact(SS).map(|c| c.iter().sum()).collect();
    let spres = soften(sim, stain_total.iter().map(|&t| smoothstep(0.0, S_VIS, t)).collect());
    let ssharp: Vec<f32> = (0..n)
        .map(|k| {
            let (x, y) = (k % nx, k / nx);
            let at = |i: usize, j: usize| spres[j * nx + i];
            let gx = at((x + 1).min(nx - 1), y) - at(x.saturating_sub(1), y);
            let gy = at(x, (y + 1).min(ny - 1)) - at(x, y.saturating_sub(1));
            (1.6 * (gx * gx + gy * gy).sqrt()).clamp(0.0, 1.0)
        })
        .collect();
    let mut stain_dil = sim.stain.clone();
    let mut sknown: Vec<bool> = stain_total.iter().map(|&t| t > 0.25 * S_VIS).collect();
    extend(&mut stain_dil, &mut sknown, nx, ny, SS, 3);
    // Ring catchment: half the inner radius of each spot of liquid or stain, up to
    // 1.5 mm.
    let inside: Vec<bool> = (0..n).map(|k| pres[k] > 0.5 || spres[k] > 0.5).collect();
    let mut catchment = vec![0.0f32; n];
    if inside.iter().any(|&b| b) {
        let mask = Field::from_data(nx, ny, sim.grid_extent(), inside.iter().map(|&b| b as u8 as f32).collect());
        let sd = signed_distance(&mask);
        let (lab, nl) = label(nx, ny, &inside);
        let mut deepest = vec![0.0f32; nl + 1];
        for k in 0..n {
            let l = lab[k] as usize;
            if l > 0 {
                deepest[l] = deepest[l].max(-sd.data[k] * sim.mm as f32);
            }
        }
        let mut cknown = vec![false; n];
        for k in 0..n {
            let l = lab[k] as usize;
            if l > 0 {
                catchment[k] = (0.5 * deepest[l]).clamp(0.15, 1.5);
                cknown[k] = true;
            }
        }
        extend(&mut catchment, &mut cknown, nx, ny, 1, 3);
    }
    for k in 0..n {
        conc[k * CC + NP] = catchment[k];
    }
    extend(&mut conc, &mut known, nx, ny, CC, 3);
    let pig: Vec<f32> = (0..n)
        .map(|k| {
            let c = &sim.state[k * ST..(k + 1) * ST];
            (0..6).map(|i| c[I_M + P_K + i]).sum::<f32>() + stain_total[k]
        })
        .collect();
    let r = ((2.0 / sim.dx()).round() as usize).clamp(1, 12);
    let near = max_filter(&pig, nx, ny, r);
    let fringe: Vec<f32> =
        (0..n).map(|k| if near[k] > 1e-6 { (pig[k] / near[k]).clamp(0.0, 1.0) } else { 1.0 }).collect();
    Prep { nx, ny, h: hs, pres, conc, water, spres, ssharp, stain: stain_dil, catchment, fringe }
}

/// Dots bucketed by tiles of the layer.
struct DotTiles {
    tile: usize,
    tw: usize,
    lists: Vec<Vec<u32>>,
}

impl DotTiles {
    fn new(sim: &Sim, layer: &Layer) -> Self {
        let tile = 32;
        let tw = layer.width.div_ceil(tile);
        let th = layer.height.div_ceil(tile);
        let mut lists = vec![Vec::new(); tw * th];
        let d = layer.density;
        for (i, dot) in sim.dots.iter().enumerate() {
            let r = dot.r * 1.3 + 2.0 / d;
            let x0 = ((dot.x - r - layer.origin.0) * d).floor().max(0.0) as usize / tile;
            let y0 = ((dot.y - r - layer.origin.1) * d).floor().max(0.0) as usize / tile;
            let x1 = (((dot.x + r - layer.origin.0) * d).ceil().max(0.0) as usize / tile).min(tw.saturating_sub(1));
            let y1 = (((dot.y + r - layer.origin.1) * d).ceil().max(0.0) as usize / tile).min(th.saturating_sub(1));
            if x0 > x1 || y0 > y1 || dot.x + r < layer.origin.0 || dot.y + r < layer.origin.1 {
                continue;
            }
            for ty in y0..=y1 {
                for tx in x0..=x1 {
                    lists[ty * tw + tx].push(i as u32);
                }
            }
        }
        Self { tile, tw, lists }
    }

    #[inline]
    fn at(&self, px: usize, py: usize) -> &[u32] {
        &self.lists[(py / self.tile) * self.tw + px / self.tile]
    }
}

/// Edge noise and widths for one draw.
struct Edge {
    noise: Noise,
    feature: f64,
    octaves: f32,
    amp: f32,
    half: f32,
}

impl Edge {
    /// Grid coordinates to sample at for the point `(x, y)`: on wet paper, pigment
    /// creeps along the fibers, so the picture of the liquid is warped by fibrous
    /// noise (two levels of warping give feathered tendrils); on dry surfaces it is
    /// the point itself.
    #[inline]
    fn feather(&self, sim: &Sim, prep: &Prep, x: f64, y: f64) -> (f64, f64) {
        let (gx, gy) = sim.to_grid(x, y);
        let wet = bilinear(&prep.water, prep.nx, prep.ny, 1, 0, gx, gy);
        if wet <= 0.02 {
            return (gx, gy);
        }
        let f = 0.9 * self.feature / 0.45;
        let n = &self.noise;
        let k = NoiseKind::Gradient;
        let o = self.octaves + 0.5;
        let (qx, qy) =
            (n.fbm2(k, x / f + 3.1, y / f - 1.7, o, 0.55) as f64, n.fbm2(k, x / f - 8.3, y / f + 4.9, o, 0.55) as f64);
        let (ux, uy) = (x + 1.2 * f * qx, y + 1.2 * f * qy);
        let (rx, ry) =
            (n.fbm2(k, ux / f + 11.0, uy / f, o, 0.6) as f64, n.fbm2(k, ux / f, uy / f - 13.0, o, 0.6) as f64);
        // A slow warp too, so spreading on wet paper is never a perfect circle.
        let g = 5.5 * f;
        let (sx, sy) = (n.fbm2(k, x / g + 5.0, y / g, 2.0, 0.5) as f64, n.fbm2(k, x / g, y / g + 6.0, 2.0, 0.5) as f64);
        let amp = 1.4 * f * wet as f64;
        let slow = 1.6 * f * wet as f64;
        sim.to_grid(x + amp * rx + slow * sx, y + amp * ry + slow * sy)
    }

    /// Fibrous streaks, -1..1: fine lines whose direction turns slowly across the
    /// sheet, as paper fibers lie.
    #[inline]
    fn fibers(&self, x: f64, y: f64) -> f32 {
        let n = &self.noise;
        let k = NoiseKind::Gradient;
        let turn = 6.0 * self.feature;
        let a = std::f64::consts::PI * n.fbm2(k, x / turn + 21.0, y / turn - 4.0, 2.0, 0.5) as f64;
        let (sa, ca) = a.sin_cos();
        let (u, v) = (x * ca + y * sa, -x * sa + y * ca);
        let w = 0.45 * self.feature;
        n.fbm2(k, u / w + 2.0, v / (5.0 * w), self.octaves, 0.6)
    }

    #[inline]
    fn displace(&self, x: f64, y: f64) -> f32 {
        if self.amp <= 0.0 {
            return 0.0;
        }
        self.amp * self.noise.fbm2(NoiseKind::Gradient, x / self.feature, y / self.feature, self.octaves, 0.55)
    }
}

/// The crisp edge of stain at a point: its softened presence cut at the midline.
#[inline]
fn stain_mask(prep: &Prep, gx: f64, gy: f64, wob: f32, soft: f32) -> f32 {
    let p = bicubic(&prep.spres, prep.nx, prep.ny, gx, gy);
    if p <= 0.02 {
        return 0.0;
    }
    smoothstep(0.5 - soft, 0.5 + soft, p + 0.6 * wob)
}

/// Where a pixel falls inside a dot: `(mask, normalized radius squared)`.
#[inline]
fn dot_hit(dot: &crate::sim::Dot, x: f64, y: f64, px_doc: f64, wobble: f32) -> Option<(f32, f32)> {
    let (s, c) = dot.angle.sin_cos();
    let (dx, dy) = (x - dot.x, y - dot.y);
    let minor = dot.r / dot.elong;
    let u = (dx * c + dy * s) / dot.r;
    let v = (-dx * s + dy * c) / minor;
    let q2 = u * u + v * v;
    let q = q2.sqrt() as f32 + wobble;
    // Edge ramp about a pixel wide, measured across the minor axis.
    let e = (0.75 * px_doc / minor).clamp(0.02, 0.6) as f32;
    if q > 1.0 + e {
        return None;
    }
    Some((smoothstep(1.0 + e, 1.0 - e, q), q2 as f32))
}

/// Where paints that resist mixing meet, draws the dominant one on each side of a
/// crisp boundary instead of their blend (a smeared boundary in the simulation is
/// cut at its midline at the pixel scale). Watery liquids blend as they are.
fn snap(cv: &mut [f32; CC], slot_q: &[Option<[f32; NP]>; SLOTS], half: f32) {
    let strength = cv[P_SNAP].clamp(0.0, 1.0);
    if strength <= 0.01 {
        return;
    }
    let (mut a, mut b) = (0usize, usize::MAX);
    for s in 1..SLOTS {
        if cv[P_SLOT + s] > cv[P_SLOT + a] {
            b = a;
            a = s;
        } else if b == usize::MAX || cv[P_SLOT + s] > cv[P_SLOT + b] {
            b = s;
        }
    }
    let (Some(qa), wa) = (slot_q[a], cv[P_SLOT + a]) else { return };
    let wb = if b < SLOTS { cv[P_SLOT + b] } else { 0.0 };
    let t = if wa + wb > 1e-6 { wa / (wa + wb) } else { 1.0 };
    let t = smoothstep(0.5 - half, 0.5 + half, t);
    let qb = if b < SLOTS { slot_q[b].unwrap_or(qa) } else { qa };
    for ch in (P_K..P_K + 3).chain(P_S..P_S + 3) {
        let pure = qa[ch] * t + qb[ch] * (1.0 - t);
        cv[ch] += (pure - cv[ch]) * strength;
    }
}

/// Draws `sim` onto `layer` and returns the film height and coverage.
pub fn draw(layer: &mut Layer, sim: &Sim, o: &DrawOpts) -> Drawn {
    let (w, h) = (layer.width, layer.height);
    let ext = layer.extent();
    let d = layer.density;
    let mm = sim.mm as f32;
    let prep = prepare(sim);
    let (nx, ny) = (prep.nx, prep.ny);
    let px_doc = 1.0 / d;
    let px_mm = (px_doc * sim.mm) as f32;
    let cell_px = sim.cell * d;
    let feature = 0.45 / sim.mm;
    let edge = Edge {
        noise: Noise::new(sim.seed ^ 0xed6e),
        feature,
        octaves: octaves_for(feature * d, 4.0),
        // The contact line wanders by about 0.05 to 0.25 mm; presence changes by
        // about 0.4 per cell across an edge.
        amp: (0.4 * (0.05 + 0.2 * sim.roughness as f64) / sim.dx()) as f32,
        half: (0.45 / cell_px as f32).clamp(0.02, 0.5),
    };
    let tiles = DotTiles::new(sim, layer);
    // The latest liquid in each slot, for drawing paints that do not mix.
    let mut slot_q: [Option<[f32; NP]>; SLOTS] = [None; SLOTS];
    for (i, e) in sim.palette.iter().enumerate() {
        slot_q[i % SLOTS] = Some(e.q);
    }
    let snap_half = (0.12 / cell_px as f32).clamp(0.01, 0.5);
    let dots = &sim.dots;
    let palette = &sim.palette;

    // Pixel rows and columns that can change: the grid's wet, stained or damp
    // cells, and the dots.
    let mut any = (usize::MAX, usize::MAX, 0usize, 0usize);
    for j in 0..ny {
        for i in 0..nx {
            let k = j * nx + i;
            let st = &sim.stain[k * SS..(k + 1) * SS];
            if prep.h[k] > 0.0 || st.iter().any(|&v| v > 0.0) || prep.water[k] > 0.0 {
                any = (any.0.min(i), any.1.min(j), any.2.max(i), any.3.max(j));
            }
        }
    }
    let to_px = |x: f64, y: f64| ((x - ext.x) * d, (y - ext.y) * d);
    let mut bx = (w, h, 0usize, 0usize);
    if any.0 != usize::MAX {
        let (x0, y0) = sim.cell_center(any.0, any.1);
        let (x1, y1) = sim.cell_center(any.2, any.3);
        let m = 3.0 * sim.cell;
        let (a, b) = to_px(x0 - m, y0 - m);
        let (c, e) = to_px(x1 + m, y1 + m);
        bx = (
            a.floor().max(0.0) as usize,
            b.floor().max(0.0) as usize,
            c.ceil().max(0.0) as usize,
            e.ceil().max(0.0) as usize,
        );
    }
    for dot in dots {
        let r = dot.r * 1.3 + 2.0 * px_doc;
        let (a, b) = to_px(dot.x - r, dot.y - r);
        let (c, e) = to_px(dot.x + r, dot.y + r);
        bx = (
            bx.0.min(a.floor().max(0.0) as usize),
            bx.1.min(b.floor().max(0.0) as usize),
            bx.2.max(c.ceil().max(0.0) as usize),
            bx.3.max(e.ceil().max(0.0) as usize),
        );
    }
    let (bx0, by0, bx1, by1) = (bx.0, bx.1, bx.2.min(w), bx.3.min(h));
    let empty = Drawn { height: Field::like_layer(layer), coverage: Field::like_layer(layer) };
    if bx1 <= bx0 || by1 <= by0 {
        return empty;
    }
    let (bw, bh) = (bx1 - bx0, by1 - by0);
    let center = |px: usize, py: usize| (ext.x + (px as f64 + 0.5) * px_doc, ext.y + (py as f64 + 0.5) * px_doc);

    // Pass 1: the covered area (grid liquid and dots), for distances to the edge.
    let mut mask = vec![0.0f32; bw * bh];
    par::rows_mut(&mut mask, bw, |ry, row| {
        let py = by0 + ry;
        for (rx, out) in row.iter_mut().enumerate() {
            let px = bx0 + rx;
            let (x, y) = center(px, py);
            let (gx, gy) = edge.feather(sim, &prep, x, y);
            let wob = edge.displace(x, y);
            let p = bicubic(&prep.pres, nx, ny, gx, gy);
            let soft = edge.half + 0.12 * bilinear(&prep.water, nx, ny, 1, 0, gx, gy);
            let mut m = if p > 0.02 { smoothstep(0.5 - soft, 0.5 + soft, p + wob) } else { 0.0 };
            // Crisp stains count as spots too (their rings need the distance).
            let ms = stain_mask(&prep, gx, gy, wob, soft);
            if ms > 0.0 {
                m = m.max(ms * bilinear(&prep.ssharp, nx, ny, 1, 0, gx, gy));
            }
            for &i in tiles.at(px, py) {
                if let Some((dm, _)) = dot_hit(&dots[i as usize], x, y, px_doc, wob * 0.15) {
                    m = m.max(dm);
                }
            }
            *out = m;
        }
    });
    let depth: Option<Vec<f32>> = ((o.dry && o.ring > 0.0) || o.relief > 0.0).then(|| {
        let f = Field::from_data(
            bw,
            bh,
            Rect::new(ext.x + bx0 as f64 * px_doc, ext.y + by0 as f64 * px_doc, bw as f64 * px_doc, bh as f64 * px_doc),
            mask.clone(),
        );
        signed_distance(&f).data.into_iter().map(|v| -v * mm).collect()
    });

    // Pass 2: color.
    let ring_w = RING_MM.max(0.8 * px_mm);
    let gloss_override = o.gloss;
    let mut height = vec![0.0f32; w * h];
    let mut gloss_cov = vec![0.0f32; w * h];
    let mut coverage = vec![0.0f32; w * h];
    let stain = &sim.stain;
    let paper_h = sim.paper_height.as_deref();
    let stride = w * 4;
    {
        // Rows of pixels with their height, gloss and coverage rows alongside.
        let mut rows: Vec<RowSet<'_>> = layer
            .data
            .chunks_mut(stride)
            .zip(height.chunks_mut(w).zip(gloss_cov.chunks_mut(w).zip(coverage.chunks_mut(w))))
            .skip(by0)
            .take(bh)
            .collect();
        par::rows_mut(&mut rows, 1, |ry, slot| {
            let (pix, (hrow, (grow, crow))) = &mut slot[0];
            let py = by0 + ry;
            for px in bx0..bx1 {
                let (x, y) = center(px, py);
                let (gx, gy) = edge.feather(sim, &prep, x, y);
                let wob = edge.displace(x, y);
                let p = bicubic(&prep.pres, nx, ny, gx, gy);
                let water = bilinear(&prep.water, nx, ny, 1, 0, gx, gy);
                let soft = edge.half + 0.12 * water;
                let mg = if p > 0.02 { smoothstep(0.5 - soft, 0.5 + soft, p + wob) } else { 0.0 };
                let taps = Taps::new(nx, ny, gx, gy);
                let mut kx = [0.0f32; 3];
                let mut sx = [0.0f32; 3];
                let mut film = 0.0f32; // mm of liquid (or dried film when dry)
                let mut gloss_w = 0.0f32;
                let mut liquid_h = 0.0f32;
                let ring_d = depth.as_ref().map(|dd| dd[ry * bw + px - bx0]);
                // Where pigment settles: the surface's relief at the scale of the
                // simulation (fine paper texture would read as speckle).
                let mottle = bicubic(&sim.grain, nx, ny, gx, gy).clamp(0.0, 1.0);
                let paper = Some(match paper_h {
                    // Fine texture from the paper, eased toward the mottle so it reads
                    // as settled pigment rather than speckle.
                    Some(f) => 0.7 * f.sample(x, y).clamp(0.0, 1.0) + 0.3 * mottle,
                    None => mottle,
                });
                let mut add = |c: &dyn Fn(usize) -> f32, hh: f32, a_mm: f32| {
                    if hh <= 0.0 {
                        return;
                    }
                    let mut amt = hh;
                    if o.dry && o.ring > 0.0 {
                        if let Some(dm) = ring_d {
                            let r = (c(P_RING) * o.ring).clamp(0.0, 0.95);
                            if r > 0.0 {
                                let band = (a_mm / ring_w) * (-(dm.max(0.0)) / ring_w).exp();
                                amt *= (1.0 - r) + r * band;
                            }
                        }
                    }
                    if o.dry {
                        if let Some(ph) = paper {
                            amt *= (1.0 + 0.9 * c(P_GRAN) * (0.5 - ph)).max(0.3);
                        }
                    }
                    for ch in 0..3 {
                        kx[ch] += c(P_K + ch) * amt;
                        sx[ch] += c(P_S + ch) * amt;
                    }
                    let g = gloss_override.unwrap_or_else(|| c(P_GLOSS));
                    let f = if o.dry { hh * c(P_SOLID) } else { hh };
                    film += f;
                    gloss_w += g * f;
                    liquid_h += hh;
                };
                // Where pigment fades out through wet paper it does so along the
                // fibers: streaks of more and less in the fringe of a bloom.
                let feather = if water > 0.05 {
                    let r = taps.get(&prep.fringe, 1, 0);
                    let f = 4.0 * r * (1.0 - r) * water;
                    if f > 0.01 { (1.0 + 1.6 * edge.fibers(x, y) * f).max(0.0) } else { 1.0 }
                } else {
                    1.0
                };
                if mg > 0.0 {
                    let hh = bicubic(&prep.h, nx, ny, gx, gy).max(0.0) * mg * feather;
                    let mut cv = [0.0f32; CC];
                    for (ch, v) in cv.iter_mut().enumerate() {
                        *v = taps.get(&prep.conc, CC, ch);
                    }
                    snap(&mut cv, &slot_q, snap_half);
                    add(&|ch| cv[ch], hh, cv[NP]);
                }
                let mut md = 0.0f32;
                for &i in tiles.at(px, py) {
                    let dot = &dots[i as usize];
                    if let Some((dm, q2)) = dot_hit(dot, x, y, px_doc, wob * 0.15) {
                        md = md.max(dm);
                        let q = &palette[dot.liquid as usize].q;
                        let hh = dot.h0 * (1.0 - q2.min(1.0)).max(0.15) * dm;
                        let a_mm = (0.5 * dot.r / dot.elong) as f32 * mm;
                        add(&|ch| q[ch], hh, a_mm);
                    }
                }
                // Pigment held in the paper: a crisp edge where it soaked into dry
                // paper, a soft fade where it spread through wet paper, and a darker
                // rim where the spot dried.
                let mut stained = 0.0f32;
                let ms = stain_mask(&prep, gx, gy, wob, soft);
                let sharp = taps.get(&prep.ssharp, 1, 0);
                let mut sf = paper.map_or(1.0, |ph| 1.0 + 0.25 * (0.5 - ph));
                if o.dry && o.ring > 0.0 {
                    if let Some(dm) = ring_d {
                        let r = (0.35 * o.ring * sharp).clamp(0.0, 0.9);
                        let a_mm = taps.get(&prep.catchment, 1, 0);
                        sf *= (1.0 - r) + r * (a_mm / ring_w) * (-(dm.max(0.0)) / ring_w).exp();
                    }
                }
                for ch in 0..6 {
                    let soft_v = taps.get(stain, SS, ch);
                    let crisp = taps.get(&prep.stain, SS, ch) * ms;
                    let v = (soft_v + (crisp - soft_v) * sharp) * sf * feather;
                    if ch < 3 {
                        kx[ch] += v;
                    } else {
                        sx[ch - 3] += v;
                    }
                    stained += v;
                }
                // Dye saturates (hue kept): scale absorption down where it is deep.
                let kmax = kx[0].max(kx[1]).max(kx[2]);
                let smax = sx[0].max(sx[1]).max(sx[2]);
                if kmax > 0.3 {
                    // Only non-scattering films behave as dye; the weight fades
                    // smoothly with scattering so nothing switches at a threshold.
                    let dye = 1.0 / (1.0 + (smax / 0.3) * (smax / 0.3));
                    let f = 1.0 / (1.0 + dye * kmax / DYE_SAT);
                    for v in &mut kx {
                        *v *= f;
                    }
                }
                let m = mg.max(md);
                let wet = if o.dry { 0.0 } else { m.max(water) };
                if kx.iter().chain(sx.iter()).all(|&v| v <= 1e-6) && wet <= 0.0 {
                    continue;
                }
                let pp = &mut pix[px * 4..px * 4 + 4];
                let a = pp[3];
                let inv = if a > 1e-6 { 1.0 / a } else { 0.0 };
                let mut rg = [0.0f32; 3];
                for ch in 0..3 {
                    let v = srgb_to_linear_fast((pp[ch] * inv).clamp(0.0, 1.0));
                    rg[ch] = v * (1.0 - 0.22 * wet);
                }
                let mut over = [0.0f32; 3];
                let mut on_white = [0.0f32; 3];
                let mut on_black = [0.0f32; 3];
                for ch in 0..3 {
                    over[ch] = km_reflect(kx[ch], sx[ch], rg[ch]);
                    if a < 0.999 {
                        on_white[ch] = km_reflect(kx[ch], sx[ch], 1.0);
                        on_black[ch] = km_reflect(kx[ch], sx[ch], 0.0);
                    }
                }
                let (out_rgb, out_a) = if a >= 0.999 {
                    (over, a)
                } else {
                    // On a transparent layer: the paint alone as color and alpha that
                    // reproduce its look over white.
                    let lift = (0..3).map(|ch| on_white[ch] - on_black[ch]).fold(1.0f32, f32::min).clamp(0.0, 1.0);
                    let ap = (1.0 - lift).clamp(0.0, 1.0);
                    let mut c = [0.0f32; 3];
                    for ch in 0..3 {
                        let paint = if ap > 1e-6 { ((on_white[ch] - (1.0 - ap)) / ap).clamp(0.0, 1.0) } else { 0.0 };
                        c[ch] = a * over[ch] + (1.0 - a) * ap * paint;
                    }
                    let na = a + (1.0 - a) * ap;
                    let inv = if na > 1e-6 { 1.0 / na } else { 0.0 };
                    ([c[0] * inv, c[1] * inv, c[2] * inv], na)
                };
                for ch in 0..3 {
                    pp[ch] = linear_to_srgb_fast(out_rgb[ch]) * out_a;
                }
                pp[3] = out_a;
                // Surface tension rounds the film's edge: it rises from the contact
                // line at about the contact angle instead of standing as a wall.
                let film = match ring_d {
                    Some(dm) if film > 0.0 => {
                        let w = (film / EDGE_SLOPE).clamp(0.05, 0.4);
                        let t = ((dm.max(0.0) + 0.5 * px_mm) / w).min(1.0);
                        film * (1.0 - (1.0 - t) * (1.0 - t)).sqrt()
                    }
                    _ => film,
                };
                hrow[px] = film / mm;
                let gl = if o.dry { gloss_w / film.max(1e-6) } else { 0.85 };
                // Only a real film shines: a dried stain of ink is matte even if the
                // ink had a little sheen.
                let thick = if o.dry { smoothstep(0.01, 0.12, film) } else { smoothstep(0.002, 0.03, liquid_h) };
                grow[px] = (gl * gl.sqrt() * m * thick).clamp(0.0, 1.0);
                crow[px] = m.max(smoothstep(0.0, 0.05, stained));
            }
        });
    }
    let height = Field::from_data(w, h, ext, height);
    let coverage = Field::from_data(w, h, ext, coverage);
    let max_h = height.data.iter().cloned().fold(0.0f32, f32::max);
    if o.relief > 0.0 && max_h * mm > 1e-3 {
        light_film(layer, &height, &gloss_cov, sim, o);
    }
    Drawn { height, coverage }
}

/// Lights the film's relief and lays a clear coat where it is glossy.
fn light_film(layer: &mut Layer, height: &Field, gloss: &[f32], sim: &Sim, o: &DrawOpts) {
    let mm = sim.mm;
    let shading = ReliefShading {
        strength: o.relief,
        ambient: 0.45,
        ambient_color: [1.0; 3],
        specular: 0.0,
        gloss: 0.5,
        shadow: 0.3,
        shadow_softness: 0.25 / mm,
        occlusion: 0.15,
        occlusion_radius: 0.8 / mm,
        keep_flat: true,
        linear: true,
    };
    let terms = relief_terms(layer, height, &o.light, &shading);
    color::to_linear_premul(&mut layer.data);
    apply_terms_linear(layer, height, &terms, &o.light, &shading);
    if gloss.iter().any(|&g| g > 0.0) {
        let surface = Surface {
            f0: [0.0; 3],
            base: None,
            diffuse: 1.0,
            roughness: 0.06,
            env: o.env,
            env_strength: 0.9,
            specular: 0.9,
            clearcoat: 1.0,
            coat_roughness: 0.05,
            edge: 0.0,
            iridescence: 0.0,
            sheen_angle: 0.0,
        };
        let view = View::framing(gloss, layer.width, layer.height);
        shade_surface(layer, gloss, &terms, &o.light, &surface, &view);
    }
    color::to_srgb_premul(&mut layer.data);
}
