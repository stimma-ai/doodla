//! The thin-film simulation: a layer of liquid with a thickness and carried
//! properties, on a grid fixed in document units.
//!
//! # Model
//!
//! Liquid on a sheet is thin compared with how far it spreads, so it moves as a
//! lubrication film: the volume flux is `mobility * h^3 * a`, where `h` is the local
//! thickness, `mobility = rho / (3 mu)`, and `a` is the driving acceleration:
//!
//! - gravity normal to the sheet (and surface tension acting like extra gravity
//!   over about a millimeter) pushing the free surface level, `-(g_n + g_cap) grad(h + z)`
//!   with `z` the sheet's own relief;
//! - gravity along a tilted sheet, `g sin(tilt)` toward the downhill direction.
//!
//! Where the film meets dry surface its edge is pinned: the edge only advances where
//! it is thicker than the liquid's puddle thickness (its contact angle and capillary
//! length), times a per-cell factor from the surface's roughness. A draining film
//! cannot thin below its residual film. Absorbent surfaces drink the liquid at a rate
//! that falls as the paper fills, holding back pigment as stain; water also slowly
//! evaporates. Where the paper is already wet, edges are not pinned.
//!
//! # Numerics
//!
//! Each step is split into a pass along rows and a pass along columns (locally
//! one-dimensional splitting, alternating the order every step). Each pass solves
//! the film equation for that direction implicitly, with mobilities frozen from the
//! upstream cell, as one tridiagonal system per run of wet cells. The matrix is an
//! M-matrix, so the step is stable and keeps thickness non-negative at any time
//! step. Carried properties (pigment, viscosity, ...) then move with the resulting
//! face fluxes by implicit upwind transport, solved exactly in three sweeps along the
//! line, so mass is conserved. Rows are independent; columns are gathered in chunks,
//! solved and scattered back, so results never depend on the thread count.

use crate::liquid::{G_MM, Liquid, NP, P_ADV, P_CAP, P_K, P_MOB, P_RES, P_S, P_SLOT, P_SNAP, SLOTS};
use doodla_core::{Field, Rect, par};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Floats per cell in the liquid state: thickness, paper water, then the carried
/// quantities (each stored as thickness times concentration).
pub const ST: usize = 2 + NP;
/// Offset of the thickness (mm).
pub const I_H: usize = 0;
/// Offset of the water held in the paper (mm).
pub const I_W: usize = 1;
/// Offset of the first carried quantity.
pub const I_M: usize = 2;
/// Floats per cell of stain held in the paper: absorption then scattering amounts.
pub const SS: usize = 6;

/// A cell with less liquid than this (mm) counts as dry for pinning.
pub const H_WET: f32 = 0.002;
/// Liquid thinner than this (mm) dries in place.
pub const H_FIX: f32 = 2e-4;
/// Water lost to evaporation, mm per second.
const EVAPORATION: f32 = 0.0006;
/// Fastest absorption into fully absorbent dry paper, mm per second.
const ABSORB_RATE: f32 = 0.35;
/// Largest number of steps one `run` or pour takes.
pub const MAX_STEPS: usize = 400;

/// A droplet too small for the grid, kept as an exact shape.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Dot {
    /// Center, document units.
    pub x: f64,
    /// Center, document units.
    pub y: f64,
    /// Radius across the long axis, document units.
    pub r: f64,
    /// Length over width, 1 for round.
    pub elong: f64,
    /// Direction of the long axis, radians.
    pub angle: f64,
    /// Thickness at the center, mm.
    pub h0: f32,
    /// Which liquid (index into the palette).
    pub liquid: u16,
}

/// A liquid that has been added, for rendering.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// The liquid.
    pub liquid: Liquid,
    /// Its carried quantities per mm.
    pub q: [f32; NP],
}

/// The simulation state. Lives inside the `fluid` object.
#[derive(Clone, Debug)]
pub struct Sim {
    /// Cells across.
    pub nx: usize,
    /// Cells down.
    pub ny: usize,
    /// Top-left of the grid, document units.
    pub origin: (f64, f64),
    /// Cell size, document units.
    pub cell: f64,
    /// Millimeters per document unit.
    pub mm: f64,
    /// Liquid state, `ST` floats per cell, row-major.
    pub state: Vec<f32>,
    /// Pigment held in the paper, `SS` floats per cell.
    pub stain: Vec<f32>,
    /// Relief of the surface, mm.
    pub ground: Vec<f32>,
    /// Pinning factor per cell (multiplies the advancing thickness).
    pub pin: Vec<f32>,
    /// Absorbency per cell, 0..1.
    pub absorb: Vec<f32>,
    /// How easily liquids mix through each cell (the paper's fibers), about 0.1..10.
    pub fiber: Vec<f32>,
    /// Paper relief 0..1 for granulation, when drawn on a paper.
    pub paper_height: Option<Arc<Field>>,
    /// The surface's relief per cell, 0 valleys to 1 peaks (where pigment settles).
    pub grain: Vec<f32>,
    /// Water the paper holds when saturated, mm.
    pub cap: f32,
    /// Roughness 0..1 (edge irregularity when drawn).
    pub roughness: f32,
    /// Tilt of the sheet, radians (0 flat, pi/2 vertical).
    pub tilt: f64,
    /// Downhill direction in the canvas, radians (pi/2 is down the page).
    pub direction: f64,
    /// Simulated time, seconds.
    pub time: f64,
    /// Current time step, seconds.
    pub dt: f64,
    /// Steps taken.
    pub steps: u64,
    /// Seed.
    pub seed: u64,
    /// Number of things added so far (a random stream per addition).
    pub adds: u64,
    /// Every liquid added, in order.
    pub palette: Vec<Entry>,
    /// Droplets kept as shapes.
    pub dots: Vec<Dot>,
}

impl Sim {
    /// A dry sheet covering `extent` (document units) with cells `cell` units wide.
    pub fn new(extent: Rect, cell: f64, mm: f64, seed: u64) -> Self {
        let nx = ((extent.w / cell).ceil() as usize).max(2);
        let ny = ((extent.h / cell).ceil() as usize).max(2);
        let n = nx * ny;
        Self {
            nx,
            ny,
            origin: (extent.x, extent.y),
            cell,
            mm,
            state: vec![0.0; n * ST],
            stain: vec![0.0; n * SS],
            ground: vec![0.0; n],
            pin: vec![1.0; n],
            absorb: vec![0.0; n],
            fiber: vec![1.0; n],
            grain: vec![0.5; n],
            paper_height: None,
            cap: 0.1,
            roughness: 0.3,
            tilt: 0.0,
            direction: std::f64::consts::FRAC_PI_2,
            time: 0.0,
            dt: 0.02,
            steps: 0,
            seed,
            adds: 0,
            palette: Vec::new(),
            dots: Vec::new(),
        }
    }

    /// Cell size in mm.
    pub fn dx(&self) -> f64 {
        self.cell * self.mm
    }

    /// The grid rectangle in document units (it may reach a little past the canvas).
    pub fn grid_extent(&self) -> Rect {
        Rect::new(self.origin.0, self.origin.1, self.nx as f64 * self.cell, self.ny as f64 * self.cell)
    }

    /// Continuous grid coordinates of a document point (cell centers at integers).
    pub fn to_grid(&self, x: f64, y: f64) -> (f64, f64) {
        ((x - self.origin.0) / self.cell - 0.5, (y - self.origin.1) / self.cell - 0.5)
    }

    /// Document position of a cell center.
    pub fn cell_center(&self, i: usize, j: usize) -> (f64, f64) {
        (self.origin.0 + (i as f64 + 0.5) * self.cell, self.origin.1 + (j as f64 + 0.5) * self.cell)
    }

    /// Registers a liquid (reusing an identical earlier one) and returns its index.
    pub fn liquid(&mut self, l: &Liquid) -> u16 {
        if let Some(i) = self.palette.iter().position(|e| e.liquid == *l) {
            return i as u16;
        }
        let mut q = l.carried();
        q[crate::liquid::P_SLOT + self.palette.len() % crate::liquid::SLOTS] = 1.0;
        self.palette.push(Entry { liquid: *l, q });
        (self.palette.len() - 1) as u16
    }

    /// Adds `dh` mm of liquid `q` to cell `k`.
    #[inline]
    pub fn add_cell(&mut self, k: usize, dh: f32, q: &[f32; NP]) {
        if dh <= 0.0 {
            return;
        }
        let s = &mut self.state[k * ST..(k + 1) * ST];
        s[I_H] += dh;
        for p in 0..NP {
            s[I_M + p] += dh * q[p];
        }
    }

    /// Moves the concentration of cell `k` toward liquid `q` by `t` (0..1), keeping
    /// its thickness.
    pub fn recolor(&mut self, k: usize, q: &[f32; NP], t: f32) {
        let s = &mut self.state[k * ST..(k + 1) * ST];
        let h = s[I_H];
        for p in 0..NP {
            s[I_M + p] += (h * q[p] - s[I_M + p]) * t;
        }
    }

    /// Thickness of every cell as a vector (mm).
    pub fn thickness(&self) -> Vec<f32> {
        self.state.chunks_exact(ST).map(|c| c[I_H]).collect()
    }

    /// Total liquid volume on the surface, mm^3.
    pub fn volume(&self) -> f64 {
        let a = self.dx() * self.dx();
        self.state.chunks_exact(ST).map(|c| c[I_H] as f64).sum::<f64>() * a
    }

    /// Bounding box of cells holding liquid, as `(x0, y0, x1, y1)` (exclusive), with
    /// a margin, or `None` when dry.
    pub fn wet_bounds(&self, margin: usize) -> Option<(usize, usize, usize, usize)> {
        let nx = self.nx;
        let rows: Vec<Option<(usize, usize)>> = par::map(self.ny, |y| {
            let row = &self.state[y * nx * ST..(y + 1) * nx * ST];
            let a = (0..nx).find(|&x| row[x * ST] > 0.0)?;
            let b = (0..nx).rev().find(|&x| row[x * ST] > 0.0)?;
            Some((a, b))
        });
        let mut b: Option<(usize, usize, usize, usize)> = None;
        for (y, r) in rows.iter().enumerate() {
            if let Some((a, c)) = *r {
                b = Some(match b {
                    None => (a, y, c, y),
                    Some((x0, y0, x1, _)) => (x0.min(a), y0, x1.max(c), y),
                });
            }
        }
        b.map(|(x0, y0, x1, y1)| {
            (
                x0.saturating_sub(margin),
                y0.saturating_sub(margin),
                (x1 + 1 + margin).min(nx),
                (y1 + 1 + margin).min(self.ny),
            )
        })
    }

    /// Advances the simulation by `time` seconds under the current tilt, with
    /// `before_step(sim, t0, dt)` called before each step (used by pours).
    pub fn advance(&mut self, time: f64, mut before_step: impl FnMut(&mut Sim, f64, f64)) {
        if time <= 0.0 {
            return;
        }
        let floor = time / MAX_STEPS as f64;
        let mut done = 0.0;
        while done < time - 1e-9 {
            let dt = self.dt.clamp(floor, 0.25).min(time - done);
            before_step(self, done, dt);
            let courant = self.step(dt);
            done += dt;
            // The solve is implicit, so the step only needs to keep the flow
            // accurate: aim for liquid crossing about two cells per step.
            let k = if courant > 1e-6 { (2.0 / courant).clamp(0.5, 1.3) } else { 1.3 };
            self.dt = (dt * k as f64).clamp(1e-4, 0.25);
        }
    }

    /// One step of `dt` seconds. Returns the largest Courant number seen (cells
    /// crossed per step by the fastest liquid).
    pub fn step(&mut self, dt: f64) -> f32 {
        self.soak(dt as f32);
        let courant = AtomicU32::new(0);
        if let Some(b) = self.wet_bounds(1) {
            let (ga, gt) = (G_MM * self.tilt.cos(), G_MM * self.tilt.sin());
            let (gx, gy) = (gt * self.direction.cos(), gt * self.direction.sin());
            let base = LineParams {
                dt: dt as f32,
                dx: self.dx() as f32,
                gn: ga as f32,
                gt: 0.0,
                wet_paper: 0.3 * self.cap,
                // On a tilt, gravity along the sheet helps a front run downhill and
                // the liquid prefers that to spreading sideways.
                adv_level: 1.0 + 0.6 * self.tilt.sin() as f32,
                adv_down: 1.0 - 0.4 * self.tilt.sin() as f32,
            };
            if self.steps.is_multiple_of(2) {
                self.pass_x(b, LineParams { gt: gx as f32, ..base }, &courant);
                if let Some(b) = self.wet_bounds(1) {
                    self.pass_y(b, LineParams { gt: gy as f32, ..base }, &courant);
                }
            } else {
                self.pass_y(b, LineParams { gt: gy as f32, ..base }, &courant);
                if let Some(b) = self.wet_bounds(1) {
                    self.pass_x(b, LineParams { gt: gx as f32, ..base }, &courant);
                }
            }
        }
        self.mix(dt as f32);
        self.time += dt;
        self.steps += 1;
        f32::from_bits(courant.load(Ordering::Relaxed))
    }

    /// Miscible liquids mix where they touch: pigment and liquid shares diffuse
    /// through the film, fastest in thin liquids (diffusion goes as one over
    /// viscosity) and unevenly along the paper's fibers, which gives blooms their
    /// soft, irregular edges. Paints that resist mixing do not diffuse.
    fn mix(&mut self, dt: f32) {
        if !self.palette.iter().any(|e| e.q[P_SNAP] < 0.9) {
            return;
        }
        let Some((x0, y0, x1, y1)) = self.wet_bounds(0) else { return };
        let nx = self.nx;
        let dx2 = (self.dx() * self.dx()) as f32;
        // Effective mixing diffusivity, mm^2/s, at the viscosity of water.
        const D0: f32 = 0.6;
        // Channels that mix: pigment and liquid shares.
        const CH: [usize; 6 + SLOTS] = {
            let mut c = [0usize; 6 + SLOTS];
            let mut i = 0;
            while i < 6 {
                c[i] = P_K + i;
                i += 1;
            }
            while i < 6 + SLOTS {
                c[i] = P_SLOT + i - 6;
                i += 1;
            }
            c
        };
        let coef = |s: &[f32]| -> f32 {
            let h = s[I_H];
            if h <= 1e-6 {
                return 0.0;
            }
            let inv = 1.0 / h;
            let free = 1.0 - (s[I_M + P_SNAP] * inv).clamp(0.0, 1.0);
            // rho / (3 mu) is about 0.34 for water.
            let mob = (s[I_M + P_MOB] * inv).exp();
            D0 * free * (mob / 0.34).sqrt().min(1.5)
        };
        // Largest coefficient decides the number of sub-steps (explicit, stable
        // below 0.2 per sub-step).
        let mut dmax = 0.0f32;
        for y in y0..y1 {
            for x in x0..x1 {
                let k = y * nx + x;
                dmax = dmax.max(coef(&self.state[k * ST..(k + 1) * ST]) * self.fiber[k]);
            }
        }
        let alpha = dmax * dt / dx2;
        if alpha <= 0.0 {
            return;
        }
        let subs = ((alpha / 0.2).ceil() as usize).clamp(1, 8);
        let a = (dt / subs as f32 / dx2).min(0.2 / dmax.max(1e-6));
        for _ in 0..subs {
            let state = &self.state;
            let fiber = &self.fiber;
            let rows: Vec<Vec<f32>> = par::map(y1 - y0, |r| {
                let y = y0 + r;
                let mut out = vec![0.0f32; (x1 - x0) * CH.len()];
                for x in x0..x1 {
                    let k = y * nx + x;
                    let sa = &state[k * ST..(k + 1) * ST];
                    let ha = sa[I_H];
                    if ha <= 1e-6 {
                        continue;
                    }
                    let da = coef(sa) * fiber[k];
                    let o = &mut out[(x - x0) * CH.len()..(x - x0 + 1) * CH.len()];
                    for q in [
                        (x > 0).then(|| k - 1),
                        (x + 1 < nx).then(|| k + 1),
                        (y > 0).then(|| k - nx),
                        (y + 1 < self.ny).then(|| k + nx),
                    ]
                    .into_iter()
                    .flatten()
                    {
                        let sb = &state[q * ST..(q + 1) * ST];
                        let hb = sb[I_H];
                        if hb <= 1e-6 {
                            continue;
                        }
                        let db = coef(sb) * fiber[q];
                        let d = 2.0 * da * db / (da + db + 1e-9);
                        let w = a * d * ha.min(hb);
                        for (c, &ch) in CH.iter().enumerate() {
                            o[c] += w * (sb[I_M + ch] / hb - sa[I_M + ch] / ha);
                        }
                    }
                }
                out
            });
            par::rows_mut(&mut self.state, nx * ST, |y, row| {
                if y < y0 || y >= y1 {
                    return;
                }
                let d = &rows[y - y0];
                for x in x0..x1 {
                    let o = &d[(x - x0) * CH.len()..(x - x0 + 1) * CH.len()];
                    let s = &mut row[x * ST..(x + 1) * ST];
                    for (c, &ch) in CH.iter().enumerate() {
                        s[I_M + ch] = (s[I_M + ch] + o[c]).max(0.0);
                    }
                }
            });
        }
    }

    /// Flow along rows.
    fn pass_x(&mut self, b: (usize, usize, usize, usize), p: LineParams, courant: &AtomicU32) {
        let (x0, y0, x1, y1) = b;
        let nx = self.nx;
        let (ground, pin, fiber) = (&self.ground, &self.pin, &self.fiber);
        par::rows_mut(&mut self.state, nx * ST, |y, row| {
            if y < y0 || y >= y1 {
                return;
            }
            let mut scratch = Scratch::default();
            let z = &ground[y * nx..(y + 1) * nx];
            let pn = &pin[y * nx..(y + 1) * nx];
            let fb = &fiber[y * nx..(y + 1) * nx];
            let line = &mut row[x0 * ST..x1 * ST];
            let c = solve_runs(line, &z[x0..x1], &pn[x0..x1], &fb[x0..x1], &p, &mut scratch);
            courant.fetch_max(c.to_bits(), Ordering::Relaxed);
        });
    }

    /// Flow along columns: gather each chunk of columns' wet runs, solve, scatter.
    fn pass_y(&mut self, b: (usize, usize, usize, usize), p: LineParams, courant: &AtomicU32) {
        let (x0, y0, x1, y1) = b;
        let nx = self.nx;
        const CW: usize = 16;
        let nchunks = (x1 - x0).div_ceil(CW);
        let state = &self.state;
        let (ground, pin, fiber) = (&self.ground, &self.pin, &self.fiber);
        let outs: Vec<ChunkOut> = par::map(nchunks, |c| {
            let mut out = ChunkOut::default();
            let mut scratch = Scratch::default();
            let (mut line, mut z, mut pn, mut fb) = (Vec::new(), Vec::new(), Vec::new(), Vec::new());
            let mut runs = Vec::new();
            for col in x0 + c * CW..(x0 + (c + 1) * CW).min(x1) {
                find_runs(y1 - y0, |k| state[((y0 + k) * nx + col) * ST] > 0.0, &mut runs);
                for &(a, e) in &runs {
                    let (ya, yb) = (y0 + a, y0 + e);
                    line.clear();
                    z.clear();
                    pn.clear();
                    fb.clear();
                    for y in ya..yb {
                        let k = y * nx + col;
                        line.extend_from_slice(&state[k * ST..(k + 1) * ST]);
                        z.push(ground[k]);
                        pn.push(pin[k]);
                        fb.push(fiber[k]);
                    }
                    let cr = solve_line(&mut line, &z, &pn, &fb, &p, &mut scratch);
                    courant.fetch_max(cr.to_bits(), Ordering::Relaxed);
                    out.runs.push((col as u32, ya as u32, (yb - ya) as u32, (out.data.len() / ST) as u32));
                    out.data.extend_from_slice(&line);
                }
            }
            out
        });
        // Index runs by row, then copy back row by row.
        let mut by_row: Vec<Vec<(u32, u32)>> = vec![Vec::new(); self.ny];
        for (ci, o) in outs.iter().enumerate() {
            for (ri, r) in o.runs.iter().enumerate() {
                for y in r.1..r.1 + r.2 {
                    by_row[y as usize].push((ci as u32, ri as u32));
                }
            }
        }
        par::rows_mut(&mut self.state, nx * ST, |y, row| {
            for &(ci, ri) in &by_row[y] {
                let o = &outs[ci as usize];
                let (col, ya, _, off) = o.runs[ri as usize];
                let src = (off as usize + y - ya as usize) * ST;
                let col = col as usize;
                row[col * ST..(col + 1) * ST].copy_from_slice(&o.data[src..src + ST]);
            }
        });
    }

    /// Absorption into the paper, evaporation, and drying of the thinnest films.
    fn soak(&mut self, dt: f32) {
        let nx = self.nx;
        let cap = self.cap;
        let (absorb, state) = (&self.absorb, &self.state);
        // Stain first (reads the state), then the same amounts leave the liquid.
        par::rows_mut(&mut self.stain, nx * SS, |y, row| {
            for x in 0..nx {
                let k = y * nx + x;
                let s = &state[k * ST..(k + 1) * ST];
                if s[I_H] <= 0.0 {
                    continue;
                }
                let t = soak_terms(s, absorb[k], cap, dt);
                let st = &mut row[x * SS..(x + 1) * SS];
                for c in 0..SS {
                    st[c] += s[I_M + P_K + c] * t.stain;
                }
            }
        });
        let mut slot_q: [Option<[f32; NP]>; SLOTS] = [None; SLOTS];
        for (i, e) in self.palette.iter().enumerate() {
            slot_q[i % SLOTS] = Some(e.q);
        }
        par::rows_mut(&mut self.state, nx * ST, |y, row| {
            for x in 0..nx {
                let k = y * nx + x;
                let s = &mut row[x * ST..(x + 1) * ST];
                let h = s[I_H];
                if h > 0.0 {
                    separate(s, &slot_q);
                }
                if h <= 0.0 {
                    // Damp paper dries slowly.
                    if s[I_W] > 0.0 {
                        s[I_W] = (s[I_W] - 0.5 * EVAPORATION * dt).max(0.0);
                    }
                    continue;
                }
                let t = soak_terms(s, absorb[k], cap, dt);
                for c in 0..SS {
                    s[I_M + P_K + c] *= 1.0 - t.stain;
                }
                for p in 6..NP {
                    s[I_M + p] *= t.keep;
                }
                s[I_H] = t.h;
                s[I_W] = (s[I_W] + t.absorbed).min(cap);
            }
        });
        // Films that have all but gone dry leave their pigment where they are.
        let state = &mut self.state;
        let nx = self.nx;
        let fixed: Vec<(usize, [f32; SS])> = {
            let st: &Vec<f32> = state;
            par::map(self.ny, |y| {
                let mut v = Vec::new();
                for x in 0..nx {
                    let k = y * nx + x;
                    let s = &st[k * ST..(k + 1) * ST];
                    if s[I_H] > 0.0 && s[I_H] < H_FIX {
                        let mut a = [0.0; SS];
                        a.copy_from_slice(&s[I_M + P_K..I_M + P_K + SS]);
                        v.push((k, a));
                    }
                }
                v
            })
            .into_iter()
            .flatten()
            .collect()
        };
        for (k, a) in fixed {
            for c in 0..SS {
                self.stain[k * SS + c] += a[c];
            }
            let s = &mut state[k * ST..(k + 1) * ST];
            s[I_H] = 0.0;
            for v in &mut s[I_M..] {
                *v = 0.0;
            }
        }
    }

    /// The thickness as a [`Field`] in mm on the simulation grid.
    pub fn thickness_field(&self) -> Field {
        Field::from_data(self.nx, self.ny, self.grid_extent(), self.thickness())
    }
}

/// Paints that resist mixing un-mix a little every step (like oil and water), which
/// keeps the boundaries between poured colors crisp against the blurring of the
/// grid: the shares of the liquids in a cell are pushed toward the dominant one, and
/// the pigment follows.
fn separate(s: &mut [f32], slot_q: &[Option<[f32; NP]>; SLOTS]) {
    let h = s[I_H];
    let snap = (s[I_M + P_SNAP] / h).clamp(0.0, 1.0);
    if snap <= 0.05 {
        return;
    }
    let mut w = [0.0f32; SLOTS];
    let mut n = 0;
    for (i, v) in w.iter_mut().enumerate() {
        *v = (s[I_M + P_SLOT + i] / h).max(0.0);
        if *v > 0.02 {
            n += 1;
        }
    }
    if n < 2 {
        return;
    }
    let g = 1.0 + 0.035 * snap;
    let tot: f32 = w.iter().map(|v| v.powf(g)).sum();
    if tot <= 0.0 {
        return;
    }
    let before: f32 = w.iter().sum();
    let mut mix = [0.0f32; 6];
    for i in 0..SLOTS {
        let nw = w[i].powf(g) / tot * before;
        s[I_M + P_SLOT + i] = nw * h;
        if let Some(q) = &slot_q[i] {
            for c in 0..6 {
                mix[c] += nw * q[P_K + c];
            }
        }
    }
    // Pigment toward the un-mixed shares (only the change, so stain losses stay).
    for c in 0..6 {
        let cur = s[I_M + P_K + c] / h;
        let mut old = 0.0;
        for i in 0..SLOTS {
            if let Some(q) = &slot_q[i] {
                old += w[i] * q[P_K + c];
            }
        }
        s[I_M + P_K + c] = ((cur + (mix[c] - old) * snap) * h).max(0.0);
    }
}

/// What soaking does to one cell in one step.
struct Soak {
    /// New thickness.
    h: f32,
    /// Liquid absorbed into the paper, mm.
    absorbed: f32,
    /// Share of the pigment that moves into the paper.
    stain: f32,
    /// Factor on the other carried quantities (concentration is kept).
    keep: f32,
}

#[inline]
fn soak_terms(s: &[f32], absorb: f32, cap: f32, dt: f32) -> Soak {
    let h = s[I_H];
    let w = (s[I_W] / cap.max(1e-6)).clamp(0.0, 1.0);
    let room = (cap - s[I_W]).max(0.0);
    let a = (ABSORB_RATE * absorb * (1.0 - w) * (1.0 - w) * dt).min(room).min(h);
    let e = (EVAPORATION * dt).min(h - a);
    let f = if h > 0.0 { a / h } else { 0.0 };
    // Dyes go into the fibers with the water; scattering body pigment mostly stays
    // on top.
    let ksum = s[I_M + P_K] + s[I_M + P_K + 1] + s[I_M + P_K + 2];
    let ssum = s[I_M + P_S] + s[I_M + P_S + 1] + s[I_M + P_S + 2];
    let body = ssum / (ksum + ssum + 1e-9);
    let catch = 1.0 - 0.8 * body;
    let nh = h - a - e;
    Soak { h: nh, absorbed: a, stain: (f * catch).clamp(0.0, 1.0), keep: if h > 0.0 { nh / h } else { 0.0 } }
}

/// Inputs of a one-dimensional solve.
#[derive(Clone, Copy, Debug)]
pub struct LineParams {
    /// Step, seconds.
    pub dt: f32,
    /// Cell size, mm.
    pub dx: f32,
    /// Gravity normal to the sheet, mm/s^2.
    pub gn: f32,
    /// Gravity along this line (positive toward higher indices), mm/s^2.
    pub gt: f32,
    /// Paper water (mm) above which the surface counts as wet.
    pub wet_paper: f32,
    /// Factor on the advancing thickness for leveling flow (sideways on a tilt).
    pub adv_level: f32,
    /// Factor on the advancing thickness for flow straight downhill.
    pub adv_down: f32,
}

#[derive(Default)]
struct ChunkOut {
    /// Column, first row, length, offset into `data` in cells.
    runs: Vec<(u32, u32, u32, u32)>,
    data: Vec<f32>,
}

#[derive(Default)]
struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    d: Vec<f32>,
    /// Pressure coefficient per face.
    fa: Vec<f32>,
    /// Advection toward + per face.
    vp: Vec<f32>,
    /// Advection toward - per face.
    vm: Vec<f32>,
    /// Face fluxes (mm per step, positive toward +).
    flux: Vec<f32>,
    /// New thickness.
    hn: Vec<f32>,
    /// Concentrations.
    conc: Vec<f32>,
    done: Vec<bool>,
    runs: Vec<(usize, usize)>,
}

/// Runs of cells to solve on a line of `n`: every wet cell plus one cell on each
/// side it may spread into, merged where they touch.
fn find_runs(n: usize, wet: impl Fn(usize) -> bool, runs: &mut Vec<(usize, usize)>) {
    runs.clear();
    let mut i = 0;
    while i < n {
        if !wet(i) {
            i += 1;
            continue;
        }
        let a = i.saturating_sub(1);
        let mut e = i + 1;
        while e < n && wet(e) {
            e += 1;
        }
        let e = (e + 1).min(n);
        match runs.last_mut() {
            Some(last) if last.1 >= a => last.1 = e,
            _ => runs.push((a, e)),
        }
        i = e;
    }
}

/// Solves every wet run of a line of cells in place. Returns the Courant number.
fn solve_runs(line: &mut [f32], z: &[f32], pin: &[f32], fib: &[f32], p: &LineParams, s: &mut Scratch) -> f32 {
    let n = z.len();
    let mut runs = std::mem::take(&mut s.runs);
    find_runs(n, |k| line[k * ST] > 0.0, &mut runs);
    let mut c = 0.0f32;
    for &(a, e) in &runs {
        c = c.max(solve_line(&mut line[a * ST..e * ST], &z[a..e], &pin[a..e], &fib[a..e], p, s));
    }
    s.runs = runs;
    c
}

/// How much a face between an upstream cell with `hu` mm (and carried quantities
/// `m`) and a downstream cell can carry: 0 when pinned, 1 when free.
#[inline]
fn openness(hu: f32, m: &[f32], down: &[f32], pin_down: f32, wet_paper: f32) -> f32 {
    // `pin_down` already includes the direction factor.
    let inv = 1.0 / hu;
    let res = m[P_RES] * inv;
    let f_res = ((hu - res) / (0.5 * res + 1e-4)).clamp(0.0, 1.0);
    if f_res <= 0.0 {
        return 0.0;
    }
    if down[I_H] < H_WET && down[I_W] < wet_paper {
        let adv = m[P_ADV] * inv * pin_down;
        let f_adv = ((hu - adv) / (0.3 * adv + 1e-4)).clamp(0.0, 1.0);
        return f_res * f_adv;
    }
    f_res
}

/// Solves one line of `n` cells (`ST` floats each) for one step. Returns the
/// Courant number (largest fraction of a cell crossed by liquid).
fn solve_line(line: &mut [f32], z: &[f32], pin: &[f32], fib: &[f32], p: &LineParams, s: &mut Scratch) -> f32 {
    let n = z.len();
    if n < 2 {
        return 0.0;
    }
    let nf = n - 1;
    for v in [&mut s.fa, &mut s.vp, &mut s.vm, &mut s.flux] {
        v.clear();
        v.resize(nf, 0.0);
    }
    let (dt, dx) = (p.dt, p.dx);
    let k_press = dt / (dx * dx);
    let k_adv = dt / dx;
    // Face coefficients from the state at the start of the step.
    for f in 0..nf {
        let (ci, cj) = (&line[f * ST..(f + 1) * ST], &line[(f + 1) * ST..(f + 2) * ST]);
        let (hi, hj) = (ci[I_H], cj[I_H]);
        if hi <= 0.0 && hj <= 0.0 {
            continue;
        }
        let psi = (hi + z[f]) - (hj + z[f + 1]);
        let (u, d, pd) = if psi > 0.0 { (ci, cj, pin[f + 1]) } else { (cj, ci, pin[f]) };
        let hu = u[I_H];
        if hu > 1e-6 {
            let m = &u[I_M..];
            let open = openness(hu, m, d, pd * p.adv_level, p.wet_paper);
            if open > 0.0 {
                let inv = 1.0 / hu;
                let mob = (m[P_MOB] * inv).exp();
                let g = p.gn + m[P_CAP] * inv;
                // On wet paper liquid runs along the fibers: some paths carry it
                // far faster than others, which fingers a spreading bloom.
                let wet = ci[I_W].min(cj[I_W]) > p.wet_paper;
                let along = if wet { (fib[f] * fib[f + 1]).sqrt() } else { 1.0 };
                s.fa[f] = (k_press * mob * hu * hu * hu * g * open * along).min(1e7);
            }
        }
        if p.gt != 0.0 {
            let (u, d, pd) = if p.gt > 0.0 { (ci, cj, pin[f + 1]) } else { (cj, ci, pin[f]) };
            let hu = u[I_H];
            if hu > 1e-6 {
                let m = &u[I_M..];
                let open = openness(hu, m, d, pd * p.adv_down, p.wet_paper);
                if open > 0.0 {
                    let mob = (m[P_MOB] / hu).exp();
                    let v = (k_adv * mob * hu * hu * p.gt.abs() * open).min(1e7);
                    if p.gt > 0.0 {
                        s.vp[f] = v;
                    } else {
                        s.vm[f] = v;
                    }
                }
            }
        }
    }
    // Tridiagonal system for the new thickness.
    for v in [&mut s.a, &mut s.b, &mut s.c, &mut s.d] {
        v.clear();
        v.resize(n, 0.0);
    }
    for i in 0..n {
        let h = line[i * ST];
        let mut diag = 1.0;
        let mut rhs = h;
        if i < nf {
            diag += s.fa[i] + s.vp[i];
            s.c[i] = -s.fa[i] - s.vm[i];
            rhs += s.fa[i] * (z[i + 1] - z[i]);
        }
        if i > 0 {
            diag += s.fa[i - 1] + s.vm[i - 1];
            s.a[i] = -s.fa[i - 1] - s.vp[i - 1];
            rhs -= s.fa[i - 1] * (z[i] - z[i - 1]);
        }
        s.b[i] = diag;
        s.d[i] = rhs;
    }
    // Thomas algorithm (diagonally dominant, no pivoting needed).
    for i in 1..n {
        let w = s.a[i] / s.b[i - 1];
        s.b[i] -= w * s.c[i - 1];
        s.d[i] -= w * s.d[i - 1];
    }
    s.hn.clear();
    s.hn.resize(n, 0.0);
    s.hn[n - 1] = s.d[n - 1] / s.b[n - 1];
    for i in (0..n - 1).rev() {
        s.hn[i] = (s.d[i] - s.c[i] * s.hn[i + 1]) / s.b[i];
    }
    for v in &mut s.hn {
        *v = v.max(0.0);
    }
    // Face fluxes from the new thickness, limited so no cell gives more than it has.
    let mut courant = 0.0f32;
    for f in 0..nf {
        let (hi, hj) = (s.hn[f], s.hn[f + 1]);
        s.flux[f] = s.fa[f] * ((hi + z[f]) - (hj + z[f + 1])) + s.vp[f] * hi - s.vm[f] * hj;
    }
    for i in 0..n {
        let h0 = line[i * ST];
        let mut out = 0.0;
        let mut inflow = 0.0;
        if i < nf {
            let f = s.flux[i];
            if f > 0.0 { out += f } else { inflow -= f }
        }
        if i > 0 {
            let f = s.flux[i - 1];
            if f < 0.0 { out -= f } else { inflow += f }
        }
        // A draining cell keeps its residual film.
        let keep = if h0 > 0.0 { (line[i * ST + I_M + P_RES] / h0).min(h0) } else { 0.0 };
        let avail = (h0 + inflow - keep).max(0.0);
        if out > avail && out > 0.0 {
            let k = avail / out;
            if i < nf && s.flux[i] > 0.0 {
                s.flux[i] *= k;
            }
            if i > 0 && s.flux[i - 1] < 0.0 {
                s.flux[i - 1] *= k;
            }
        }
    }
    for f in 0..nf {
        let fl = s.flux[f];
        let hu = if fl > 0.0 { line[f * ST] } else { line[(f + 1) * ST] };
        if fl != 0.0 {
            courant = courant.max(fl.abs() / (hu + 0.02));
        }
    }
    transport(line, s, n);
    courant
}

/// Implicit upwind transport of the carried quantities with the face fluxes in
/// `s.flux`, and the thickness update. Cells only depend on their upstream
/// neighbors, so three sweeps solve it exactly: left to right for cells with no
/// inflow from the right, right to left for cells fed only from the right, then the
/// cells fed from both sides.
fn transport(line: &mut [f32], s: &mut Scratch, n: usize) {
    let nf = n - 1;
    s.conc.clear();
    s.conc.resize(n * NP, 0.0);
    s.done.clear();
    s.done.resize(n, false);
    let from_left = |f: &[f32], i: usize| i > 0 && f[i - 1] > 0.0;
    let from_right = |f: &[f32], i: usize| i < nf && f[i] < 0.0;
    let solve = |line: &[f32], conc: &mut [f32], flux: &[f32], i: usize| {
        let base = &line[i * ST..(i + 1) * ST];
        let mut vol = base[I_H];
        let mut acc = [0.0f32; NP];
        acc.copy_from_slice(&base[I_M..I_M + NP]);
        if i > 0 && flux[i - 1] > 0.0 {
            let f = flux[i - 1];
            vol += f;
            for p in 0..NP {
                acc[p] += f * conc[(i - 1) * NP + p];
            }
        }
        if i < nf && flux[i] < 0.0 {
            let f = -flux[i];
            vol += f;
            for p in 0..NP {
                acc[p] += f * conc[(i + 1) * NP + p];
            }
        }
        let inv = if vol > 1e-9 { 1.0 / vol } else { 0.0 };
        for p in 0..NP {
            conc[i * NP + p] = acc[p] * inv;
        }
    };
    for i in 0..n {
        if !from_right(&s.flux, i) {
            solve(line, &mut s.conc, &s.flux, i);
            s.done[i] = true;
        }
    }
    for i in (0..n).rev() {
        if !s.done[i] && !from_left(&s.flux, i) {
            solve(line, &mut s.conc, &s.flux, i);
            s.done[i] = true;
        }
    }
    for i in 0..n {
        if !s.done[i] {
            solve(line, &mut s.conc, &s.flux, i);
        }
    }
    for i in 0..n {
        let mut h = line[i * ST];
        if i < nf {
            h -= s.flux[i];
        }
        if i > 0 {
            h += s.flux[i - 1];
        }
        let h = if h > 1e-7 { h } else { 0.0 };
        let cell = &mut line[i * ST..(i + 1) * ST];
        cell[I_H] = h;
        for p in 0..NP {
            cell[I_M + p] = s.conc[i * NP + p] * h;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::liquid::Liquid;

    fn sim(n: usize) -> Sim {
        Sim::new(Rect::new(0.0, 0.0, n as f64, n as f64), 1.0, 0.5, 1)
    }

    fn puddle(s: &mut Sim, l: &Liquid, cx: usize, cy: usize, r: usize, h: f32) {
        let q = l.carried();
        for y in cy - r..=cy + r {
            for x in cx - r..=cx + r {
                if (x as isize - cx as isize).pow(2) + (y as isize - cy as isize).pow(2) <= (r * r) as isize {
                    let k = y * s.nx + x;
                    s.add_cell(k, h, &q);
                }
            }
        }
    }

    #[test]
    fn puddle_spreads_conserving_volume_and_stops() {
        let mut s = sim(96);
        let l = Liquid::preset("acrylic");
        puddle(&mut s, &l, 48, 48, 6, 4.0);
        let v0 = s.volume();
        s.advance(5.0, |_, _, _| {});
        let v1 = s.volume();
        assert!((v1 - v0).abs() / v0 < 0.02, "{v0} {v1}");
        let wet = s.thickness().iter().filter(|&&h| h > H_WET).count();
        assert!(wet > 200, "spread to {wet} cells");
        let h = s.thickness();
        let max = h.iter().cloned().fold(0.0, f32::max);
        assert!(max < 4.0 && max > 0.3, "{max}");
        // Thickness never goes negative.
        assert!(h.iter().all(|&v| v >= 0.0));
    }

    #[test]
    fn tilt_moves_liquid_downhill() {
        let mut s = sim(96);
        s.tilt = 1.2;
        let l = Liquid::preset("enamel");
        puddle(&mut s, &l, 48, 20, 5, 3.0);
        s.advance(20.0, |_, _, _| {});
        let h = s.thickness();
        let (mut cy, mut m) = (0.0, 0.0);
        for (k, v) in h.iter().enumerate() {
            cy += (k / s.nx) as f64 * *v as f64;
            m += *v as f64;
        }
        assert!(cy / m > 26.0, "center moved to {}", cy / m);
    }

    #[test]
    fn same_result_with_any_thread_count() {
        let run = |t| {
            par::with_threads(t, || {
                let mut s = sim(64);
                s.tilt = 0.6;
                puddle(&mut s, &Liquid::preset("acrylic"), 30, 20, 6, 3.0);
                puddle(&mut s, &Liquid::preset("ink"), 36, 24, 4, 1.0);
                s.advance(3.0, |_, _, _| {});
                s.state
            })
        };
        assert_eq!(run(1), run(5));
    }
}
