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
    h: Vec<f32>,
    pres: Vec<f32>,
    conc: Vec<f32>,
    water: Vec<f32>,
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
    // Presence, softened over about a cell so its midline is a smooth contour rather
    // than the outline of square cells.
    let mut pres = Field::from_data(nx, ny, sim.grid_extent(), h.iter().map(|&v| smoothstep(0.0, H_VIS, v)).collect());
    doodla_core::blur::gaussian_field(&mut pres, 0.75, 0.75, doodla_core::blur::Edge::Transparent);
    let pres = pres.data;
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
    // Ring catchment: half the inner radius of each spot, up to 3 mm.
    let inside: Vec<bool> = pres.iter().map(|&p| p > 0.5).collect();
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
        for k in 0..n {
            let l = lab[k] as usize;
            if l > 0 {
                conc[k * CC + NP] = (0.5 * deepest[l]).clamp(0.15, 1.5);
            }
        }
    }
    // Extend concentrations a few cells past each spot so sampling near an edge
    // reads the spot's own color.
    for _ in 0..3 {
        let prev = conc.clone();
        let prev_known = known.clone();
        for y in 0..ny {
            for x in 0..nx {
                let k = y * nx + x;
                if prev_known[k] {
                    continue;
                }
                let mut acc = [0.0f32; CC];
                let mut cnt = 0.0;
                let mut take = |q: usize| {
                    if prev_known[q] {
                        for c in 0..CC {
                            acc[c] += prev[q * CC + c];
                        }
                        cnt += 1.0;
                    }
                };
                if x > 0 {
                    take(k - 1);
                }
                if x + 1 < nx {
                    take(k + 1);
                }
                if y > 0 {
                    take(k - nx);
                }
                if y + 1 < ny {
                    take(k + nx);
                }
                if cnt > 0.0 {
                    for c in 0..CC {
                        conc[k * CC + c] = acc[c] / cnt;
                    }
                    known[k] = true;
                }
            }
        }
    }
    Prep { nx, ny, h: hs, pres, conc, water }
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
    #[inline]
    fn displace(&self, x: f64, y: f64) -> f32 {
        if self.amp <= 0.0 {
            return 0.0;
        }
        self.amp * self.noise.fbm2(NoiseKind::Gradient, x / self.feature, y / self.feature, self.octaves, 0.55)
    }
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
    let snap_half = (0.35 / cell_px as f32).clamp(0.02, 0.5);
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
            let (gx, gy) = sim.to_grid(x, y);
            let wob = edge.displace(x, y);
            let p = bicubic(&prep.pres, nx, ny, gx, gy);
            let soft = edge.half + 0.25 * bilinear(&prep.water, nx, ny, 1, 0, gx, gy);
            let mut m = if p > 0.02 { smoothstep(0.5 - soft, 0.5 + soft, p + wob) } else { 0.0 };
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
    let paper_h = sim.paper_height.as_deref();
    let stain = &sim.stain;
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
                let (gx, gy) = sim.to_grid(x, y);
                let wob = edge.displace(x, y);
                let p = bicubic(&prep.pres, nx, ny, gx, gy);
                let water = bilinear(&prep.water, nx, ny, 1, 0, gx, gy);
                let soft = edge.half + 0.25 * water;
                let mg = if p > 0.02 { smoothstep(0.5 - soft, 0.5 + soft, p + wob) } else { 0.0 };
                let taps = Taps::new(nx, ny, gx, gy);
                let mut kx = [0.0f32; 3];
                let mut sx = [0.0f32; 3];
                let mut film = 0.0f32; // mm of liquid (or dried film when dry)
                let mut gloss_w = 0.0f32;
                let mut liquid_h = 0.0f32;
                let ring_d = depth.as_ref().map(|dd| dd[ry * bw + px - bx0]);
                let paper = paper_h.map(|f| f.sample(x, y));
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
                            amt *= (1.0 + 2.4 * c(P_GRAN) * (0.5 - ph)).max(0.15);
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
                if mg > 0.0 {
                    let hh = bicubic(&prep.h, nx, ny, gx, gy).max(0.0) * mg;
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
                // Pigment held in the paper.
                let mut stained = 0.0f32;
                for ch in 0..3 {
                    let sk = taps.get(stain, SS, ch);
                    let ss = taps.get(stain, SS, 3 + ch);
                    let g = paper.map_or(1.0, |ph| (1.0 + 0.8 * (0.5 - ph)).max(0.3));
                    kx[ch] += sk * g;
                    sx[ch] += ss * g;
                    stained += sk + ss;
                }
                // Dye saturates (hue kept): scale absorption down where it is deep.
                let kmax = kx[0].max(kx[1]).max(kx[2]);
                let smax = sx[0].max(sx[1]).max(sx[2]);
                if kmax > 0.3 && smax < 0.3 {
                    let f = 1.0 / (1.0 + kmax / DYE_SAT);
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
                    Some(dm) => film.min(dm.max(0.0) * EDGE_SLOPE + 0.25 * px_mm * EDGE_SLOPE),
                    None => film,
                };
                hrow[px] = film / mm;
                let gl = if o.dry { gloss_w / film.max(1e-6) } else { 0.85 };
                let thick = if o.dry { smoothstep(0.004, 0.05, film) } else { smoothstep(0.002, 0.03, liquid_h) };
                grow[px] = (gl * m * thick).clamp(0.0, 1.0);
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
