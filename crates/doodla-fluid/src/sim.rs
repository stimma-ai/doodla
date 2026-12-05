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
//! length), modulated by local 2D contact-line curvature (suppressing skinny spikes,
//! rounding drip heads, and merging nearby drips) and gentle surface pinning. A
//! draining film cannot thin below its residual film. Absorbent surfaces drink the
//! liquid at a rate that falls as the paper fills, holding back pigment as stain;
//! water also slowly evaporates. Where the paper is already wet, edges are not pinned,
//! flow follows the paper's fiber permeability, and invading drops sweep wash pigment
//! ahead of them into backrun tide lines.
//!
//! # Layout & Numerics
//!
//! State is stored in Structure-of-Arrays (SoA) layout: `h`, `w`, and `tide` are
//! contiguous `nx * ny` buffers (4 bytes per cell) and carried quantities `m` are
//! row-interleaved SoA (`ny` rows of `NP * nx` floats). Only channels that actually
//! vary across the palette are transported; single-liquid scenes transport thickness
//! alone.
//!
//! Each step is split into a pass along rows and a pass along columns (alternating
//! order every step). The column pass uses a cache-blocked parallel transpose of the
//! wet bounding box so both passes share the same contiguous tridiagonal solver with
//! zero per-step heap allocations. Fast fronts use multi-cell lookahead so liquid can
//! advance several cells per implicit step while strictly conserving mass and keeping
//! thickness non-negative. Results are bit-identical for any thread count.

use crate::liquid::{
    G_MM, Liquid, NP, P_ADV, P_CAP, P_FX, P_FY, P_K, P_MOB, P_RES, P_S, P_SLOT, P_SNAP, P_TRAVEL, SLOTS,
};
use doodla_core::{Field, Rect, par};
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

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
/// Clock ticks per second. Frame times at 24, 25, 30, 48, 50, 60 and 120 frames per
/// second and whole milliseconds are exact numbers of ticks, so `run(1/24)` repeated
/// 24 times reaches exactly the same clock as `run(1)`.
pub const TICKS: f64 = 1_200_000.0;
/// Shortest step, seconds.
pub const DT_MIN: f64 = 0.004;
/// Longest step, seconds.
pub const DT_MAX: f64 = 0.5;
/// Thinnest liquid (mm) that pushes wash pigment aside where it flows into a wet wash:
/// twice the sheen of water that stands on fully wet paper.
const PUSH_MIN: f32 = 0.06;
/// Maximum dry cells a fast front can look ahead in a single implicit step.
const MAX_LOOKAHEAD: usize = 6;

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
    /// Share of the droplet still liquid, 1 fresh to 0 soaked in or dried.
    pub wet: f32,
}

impl Dot {
    /// Liquid volume of the droplet (a paraboloid cap), mm^3, for `mm` millimeters per
    /// document unit.
    pub fn volume(&self, mm: f64) -> f64 {
        let minor = self.r / self.elong.max(1.0);
        0.5 * std::f64::consts::PI * self.r * minor * mm * mm * self.h0 as f64 * self.wet as f64
    }
}

/// A liquid that has been added, for rendering.
#[derive(Clone, Copy, Debug)]
pub struct Entry {
    /// The liquid.
    pub liquid: Liquid,
    /// Its carried quantities per mm.
    pub q: [f32; NP],
    /// The slot that keeps it apart from liquids it does not mix with. The first
    /// [`SLOTS`] liquids get a slot each; later ones share the slot of the most similar
    /// earlier liquid, so adding a liquid never changes how existing paint is drawn.
    pub slot: usize,
}

/// Most distinct liquids one sheet can hold.
pub const MAX_LIQUIDS: usize = 4096;

/// Which carried channels actually vary across the palette, so constant physical
/// properties skip transport and `.exp()` calls.
#[derive(Clone, Copy, Debug)]
struct ChannelPlan {
    /// Indices into `0..NP` that vary across cells and must be transported.
    active: [usize; NP],
    /// Number of valid entries in `active`.
    n_active: usize,
    /// Reference carried quantities (from `palette[0]`, valid for all constant channels).
    base_q: [f32; NP],
    /// Whether `P_MOB` is constant across the palette (precomputed `exp(mob)`).
    const_mob: Option<f32>,
    /// Whether `P_ADV` is constant across the palette.
    const_adv: Option<f32>,
    /// Whether `P_RES` is constant across the palette.
    const_res: Option<f32>,
    /// Whether `P_CAP` is constant across the palette.
    const_cap: Option<f32>,
    /// Whether `P_SNAP` is constant across the palette.
    const_snap: Option<f32>,
    /// Whether any liquid has `P_SNAP > 0.05` and there are at least 2 liquids.
    do_separate: bool,
    /// Number of active liquid slots (up to `SLOTS`).
    n_slots: usize,
    /// Whether pigment channels (`0..6`) are in `active`.
    pigment_active: bool,
    /// Position of `P_K + c` inside `0..n_active`, or `usize::MAX` if constant.
    pos_of: [usize; NP],
}

impl ChannelPlan {
    fn build(palette: &[Entry], has_absorb: bool) -> Self {
        let mut base_q = [0.0f32; NP];
        if let Some(first) = palette.first() {
            base_q = first.q;
        }
        let mut varies = [false; NP];
        if palette.len() > 1 {
            for e in &palette[1..] {
                for p in 0..NP {
                    if (e.q[p] - base_q[p]).abs() > 1e-6 {
                        varies[p] = true;
                    }
                }
            }
        }
        // On absorbent paper, pigment soaks out at a rate that can differ slightly
        // from total volume (scattering body paints retain more pigment on top).
        if has_absorb && !palette.is_empty() {
            for v in &mut varies[P_K..P_K + 6] {
                *v = true;
            }
        }
        let do_separate = palette.len() >= 2 && palette.iter().any(|e| e.q[P_SNAP] > 0.05);
        // Track advected flow displacement and travel distance for multi-color thick paints
        // so pours reconstruct swirling ribbons, folded bands, and lacing along streamlines.
        if do_separate {
            varies[P_FX] = true;
            varies[P_FY] = true;
            varies[P_TRAVEL] = true;
        }
        let mut active = [0usize; NP];
        let mut pos_of = [usize::MAX; NP];
        let mut n_active = 0;
        for (p, &v) in varies.iter().enumerate() {
            if v {
                pos_of[p] = n_active;
                active[n_active] = p;
                n_active += 1;
            }
        }
        let const_mob = (!varies[P_MOB]).then(|| base_q[P_MOB].exp());
        let const_adv = (!varies[P_ADV]).then_some(base_q[P_ADV]);
        let const_res = (!varies[P_RES]).then_some(base_q[P_RES]);
        let const_cap = (!varies[P_CAP]).then_some(base_q[P_CAP]);
        let const_snap = (!varies[P_SNAP]).then_some(base_q[P_SNAP]);
        let n_slots = palette.len().min(SLOTS);
        let pigment_active = (P_K..P_K + 6).any(|p| varies[p]);
        Self {
            active,
            n_active,
            base_q,
            const_mob,
            const_adv,
            const_res,
            const_cap,
            const_snap,
            do_separate,
            n_slots,
            pigment_active,
            pos_of,
        }
    }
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
    /// Liquid thickness per cell, mm (`nx * ny`).
    pub h: Vec<f32>,
    /// Water held in the paper per cell, mm (`nx * ny`).
    pub w: Vec<f32>,
    /// Carried quantities in row-interleaved SoA: row `y` holds `NP` contiguous
    /// channels of length `nx`, so cell `(x, y)` channel `p` is at
    /// `m[(y * NP + p) * nx + x]`.
    pub m: Vec<f32>,
    /// Accumulated wet-paper backrun / front-stopping intensity per cell (`nx * ny`).
    pub tide: Vec<f32>,
    /// Pigment held in the paper, `SS` floats per cell (`nx * ny * SS`).
    pub stain: Vec<f32>,
    /// Relief of the surface, mm.
    pub ground: Vec<f32>,
    /// Pinning factor per cell (multiplies the advancing thickness).
    pub pin: Vec<f32>,
    /// Absorbency per cell, 0..1.
    pub absorb: Vec<f32>,
    /// True if any cell has `absorb > 0`.
    pub has_absorb: bool,
    /// True if any cell has paper water `w > 0`.
    pub has_water: bool,
    /// True if any cell has nonzero `stain`.
    pub has_stain: bool,
    /// How easily liquids flow and mix through each cell (driven by paper fibers,
    /// absorbency and valleys), about 0.05..12.
    pub fiber: Vec<f32>,
    /// Paper relief 0..1 for granulation and feathering, when drawn on a paper.
    pub paper_height: Option<Arc<Field>>,
    /// Paper absorbency 0..1 for feathering and blooms, when drawn on a paper.
    pub paper_absorb: Option<Arc<Field>>,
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
    /// Simulated time, seconds: where the last `run` or addition left the sheet.
    pub time: f64,
    /// Committed simulation clock, in [`TICKS`]. Whole steps are taken on this clock,
    /// sized from the state alone; the part of `target` not yet covered by a whole step
    /// is simulated on a copy when the state is looked at ([`Sim::view`]) and made real
    /// only when liquid is added ([`Sim::settle`]). So the state after a given time does
    /// not depend on how that time was split into calls.
    pub clock: u64,
    /// Requested time, in [`TICKS`] (`time` in ticks).
    pub target: u64,
    /// Next step size, seconds (from how fast the liquid moved in the last step).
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
    /// Pours in progress: liquid added at a steady rate while the sheet runs.
    pub streams: Vec<crate::add::Stream>,
    /// Channels whose stored `m` values may be stale because they were constant
    /// during the last `advance()`.
    stale_const: bool,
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
            h: vec![0.0; n],
            w: vec![0.0; n],
            m: vec![0.0; n * NP],
            tide: vec![0.0; n],
            stain: vec![0.0; n * SS],
            ground: vec![0.0; n],
            pin: vec![1.0; n],
            absorb: vec![0.0; n],
            has_absorb: false,
            has_water: false,
            has_stain: false,
            fiber: vec![1.0; n],
            grain: vec![0.5; n],
            paper_height: None,
            paper_absorb: None,
            cap: 0.1,
            roughness: 0.3,
            tilt: 0.0,
            direction: std::f64::consts::FRAC_PI_2,
            time: 0.0,
            clock: 0,
            target: 0,
            dt: 0.03,
            steps: 0,
            seed,
            adds: 0,
            palette: Vec::new(),
            dots: Vec::new(),
            streams: Vec::new(),
            stale_const: false,
        }
    }

    /// Bytes of state and per-step scratch per simulation cell, for budgeting a grid
    /// (the state, a copy for [`Sim::view`], and the column solver's transposed rows).
    pub const BYTES_PER_CELL: usize = 4 * (2 * (8 + NP + SS) + 8 + NP);

    /// Grid size for `extent` with cells `cell` units wide, refusing grids that are
    /// absurdly large for the memory they need.
    pub fn grid_size(extent: Rect, cell: f64, op: &str) -> doodla_core::Result<(usize, usize)> {
        use doodla_core::op::{MAX_BYTES, check_alloc, check_count_f64, check_grid};
        let nx = check_count_f64(op, "simulation cells across", (extent.w / cell).ceil(), 1 << 20)?.max(2);
        let ny = check_count_f64(op, "simulation cells down", (extent.h / cell).ceil(), 1 << 20)?.max(2);
        let n = check_grid(op, "simulation grid", nx, ny, doodla_core::op::MAX_PIXELS)?;
        check_alloc(op, "simulation grid", n, Self::BYTES_PER_CELL, MAX_BYTES)?;
        Ok((nx, ny))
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

    /// Index into `self.m` for cell `(x, y)` and carried channel `p`.
    #[inline]
    pub fn m_idx(&self, x: usize, y: usize, p: usize) -> usize {
        (y * NP + p) * self.nx + x
    }

    /// Index into `self.m` for flat cell index `k = y * nx + x` and channel `p`.
    #[inline]
    pub fn m_idx_k(&self, k: usize, p: usize) -> usize {
        let y = k / self.nx;
        let x = k - y * self.nx;
        (y * NP + p) * self.nx + x
    }

    /// Materializes any constant channels into `self.m` so every channel of `self.m`
    /// is up to date (needed before adding a new distinct liquid or reading all channels).
    pub fn sync_const_channels(&mut self) {
        if !self.stale_const || self.palette.is_empty() {
            self.stale_const = false;
            return;
        }
        let plan = ChannelPlan::build(&self.palette, self.has_absorb);
        let nx = self.nx;
        let h = &self.h;
        par::rows_mut(&mut self.m, nx * NP, |y, mrow| {
            let hrow = &h[y * nx..(y + 1) * nx];
            for p in 0..NP {
                if plan.pos_of[p] == usize::MAX {
                    let q = plan.base_q[p];
                    let ch = &mut mrow[p * nx..(p + 1) * nx];
                    for (dst, &hv) in ch.iter_mut().zip(hrow) {
                        *dst = hv * q;
                    }
                }
            }
        });
        self.stale_const = false;
    }

    /// Registers a liquid (reusing an identical earlier one) and returns its index.
    pub fn liquid(&mut self, l: &Liquid) -> doodla_core::Result<u16> {
        if let Some(i) = self.palette.iter().position(|e| e.liquid == *l) {
            return Ok(i as u16);
        }
        if self.palette.len() >= MAX_LIQUIDS {
            return Err(doodla_core::Error::value(format!(
                "fluid: a sheet holds at most {MAX_LIQUIDS} different liquids"
            )));
        }
        // Before adding a new liquid that might turn a previously constant channel
        // into a varying one, ensure existing cells carry their constant values.
        self.sync_const_channels();
        let mut q = l.carried();
        let slot = if self.palette.len() < SLOTS {
            self.palette.len()
        } else {
            // Share the slot of the most similar liquid already on the sheet.
            let dist = |e: &Entry| -> f32 {
                (0..P_SLOT).map(|p| (e.q[p] - q[p]).abs() / (e.q[p].abs() + q[p].abs() + 1e-3)).sum()
            };
            let first = |s: usize| self.palette.iter().find(|e| e.slot == s).expect("every slot is used");
            (0..SLOTS).min_by(|&a, &b| dist(first(a)).total_cmp(&dist(first(b)))).unwrap_or(0)
        };
        q[P_SLOT + slot] = 1.0;
        self.palette.push(Entry { liquid: *l, q, slot });
        Ok((self.palette.len() - 1) as u16)
    }

    /// The carried quantities that stand for each slot: those of the first liquid given
    /// the slot, so adding liquids never changes how existing paint is drawn.
    pub fn slot_q(&self) -> [Option<[f32; NP]>; SLOTS] {
        let mut out = [None; SLOTS];
        for e in &self.palette {
            if out[e.slot].is_none() {
                out[e.slot] = Some(e.q);
            }
        }
        out
    }

    /// Adds `dh` mm of liquid `q` to cell `k = y * nx + x`.
    #[inline]
    pub fn add_cell(&mut self, k: usize, dh: f32, q: &[f32; NP]) {
        if dh <= 0.0 {
            return;
        }
        let nx = self.nx;
        let y = k / nx;
        let x = k - y * nx;
        self.h[k] += dh;
        let row_base = y * NP * nx + x;
        for p in 0..NP {
            self.m[row_base + p * nx] += dh * q[p];
        }
    }

    /// Thickness of every cell as a vector (mm).
    pub fn thickness(&self) -> Vec<f32> {
        self.h.clone()
    }

    /// Total liquid volume on the surface (the grid and the droplets kept as shapes),
    /// mm^3.
    pub fn volume(&self) -> f64 {
        let a = self.dx() * self.dx();
        self.h.iter().map(|&v| v as f64).sum::<f64>() * a + self.dots.iter().map(|d| d.volume(self.mm)).sum::<f64>()
    }

    /// Bounding box of cells holding liquid, as `(x0, y0, x1, y1)` (exclusive), with
    /// a margin, or `None` when dry.
    pub fn wet_bounds(&self, margin: usize) -> Option<(usize, usize, usize, usize)> {
        let (nx, ny) = (self.nx, self.ny);
        let h = &self.h;
        let mut x0 = nx;
        let mut y0 = ny;
        let mut x1 = 0usize;
        let mut y1 = 0usize;
        // Fast sequential scan over contiguous `h` (160k floats = 640 KB, ~0.04 ms).
        for y in 0..ny {
            let row = &h[y * nx..(y + 1) * nx];
            if let Some(a) = row.iter().position(|&v| v > 0.0) {
                let b = row.iter().rposition(|&v| v > 0.0).unwrap();
                x0 = x0.min(a);
                x1 = x1.max(b);
                if y0 == ny {
                    y0 = y;
                }
                y1 = y;
            }
        }
        if x0 == nx {
            return None;
        }
        Some((
            x0.saturating_sub(margin),
            y0.saturating_sub(margin),
            (x1 + 1 + margin).min(nx),
            (y1 + 1 + margin).min(ny),
        ))
    }

    /// Advances the simulation by `time` seconds under the current tilt.
    ///
    /// Whole steps are taken on the committed clock, each sized from the state alone
    /// (how fast the liquid moved in the last step, and the pours in progress). What is
    /// left before the requested time is not committed: [`Sim::view`] simulates it on a
    /// copy, and [`Sim::settle`] makes it real before liquid is added. So `advance(a + b)`
    /// gives exactly the state of `advance(a)` followed by `advance(b)`.
    pub fn advance(&mut self, time: f64) {
        if time > 0.0 {
            self.target += (time * TICKS).round() as u64;
        }
        self.time = self.target as f64 / TICKS;
        self.catch_up();
    }

    /// Ticks in the next whole step.
    fn next_step_ticks(&self) -> u64 {
        let mut cap = DT_MAX;
        for st in &self.streams {
            if st.active_at(self.clock) {
                cap = cap.min(st.dt_cap);
            }
        }
        let dt = self.dt.clamp(DT_MIN, cap.max(DT_MIN));
        let mut ticks = ((dt * TICKS).round() as u64).max(1);
        // A pour ends on a step boundary, so all of it lands.
        for st in &self.streams {
            if st.active_at(self.clock) {
                ticks = ticks.min(st.end() - self.clock);
            }
        }
        ticks
    }

    /// Takes every whole step that ends at or before the requested time.
    fn catch_up(&mut self) {
        if self.clock >= self.target {
            return;
        }
        let plan = ChannelPlan::build(&self.palette, self.has_absorb);
        let mut work = WorkBufs::default();
        loop {
            let ticks = self.next_step_ticks();
            if self.clock + ticks > self.target {
                break;
            }
            let courant = self.step_ticks(ticks, &plan, &mut work);
            // The solve is implicit with multi-cell front lookahead, so liquid can
            // safely cross ~4 cells per step while staying accurate.
            let target_cfl = if self.has_water { 3.5 } else { 4.5 };
            let k = if courant > 1e-6 { (target_cfl / courant).clamp(0.5, 1.45) } else { 1.45 };
            self.dt = (ticks as f64 / TICKS * k as f64).clamp(DT_MIN, DT_MAX);
        }
        if plan.n_active < NP {
            self.stale_const = true;
        }
    }

    /// Brings the state to the requested time. Called before liquid is added, so the
    /// addition lands on the state at that time (see [`Sim::view`]).
    pub fn settle(&mut self) {
        if let Some(b) = self.between() {
            *self = b;
        }
    }

    /// The state at the requested time, with every carried channel up to date: this
    /// sheet itself when the clock has reached it, or the state between the last whole
    /// step and the next one.
    pub fn view(&mut self) -> std::borrow::Cow<'_, Sim> {
        self.sync_const_channels();
        match self.between() {
            None => std::borrow::Cow::Borrowed(self),
            Some(b) => std::borrow::Cow::Owned(b),
        }
    }

    /// Between two whole steps, the state is the blend of the two, by how far the
    /// requested time has come: it moves smoothly from one frame to the next, keeps
    /// every volume and pigment total (both ends do), and depends only on the
    /// committed state and the requested time.
    fn between(&mut self) -> Option<Sim> {
        if self.clock >= self.target {
            return None;
        }
        self.sync_const_channels();
        let ticks = self.next_step_ticks().max(self.target - self.clock);
        let mut next = self.clone();
        let plan = ChannelPlan::build(&next.palette, next.has_absorb);
        let mut work = WorkBufs::default();
        next.step_ticks(ticks, &plan, &mut work);
        if plan.n_active < NP {
            next.stale_const = true;
        }
        next.sync_const_channels();
        let a = ((self.target - self.clock) as f64 / ticks as f64) as f32;
        let mut out = self.clone();
        let lerp = |dst: &mut [f32], to: &[f32]| {
            for (d, &t) in dst.iter_mut().zip(to) {
                *d += (t - *d) * a;
            }
        };
        lerp(&mut out.h, &next.h);
        lerp(&mut out.w, &next.w);
        lerp(&mut out.m, &next.m);
        lerp(&mut out.tide, &next.tide);
        lerp(&mut out.stain, &next.stain);
        for (d, n) in out.dots.iter_mut().zip(&next.dots) {
            d.wet += (n.wet - d.wet) * a;
        }
        // Liquid a pour has landed so far, in the same share.
        if !out.streams.is_empty() {
            out.streams.retain(|st| st.end() > self.target);
        }
        out.has_stain |= next.has_stain;
        out.clock = self.target;
        Some(out)
    }

    /// One step of `ticks`, with pours in progress adding their liquid first. Returns
    /// the largest Courant number seen.
    fn step_ticks(&mut self, ticks: u64, plan: &ChannelPlan, work: &mut WorkBufs) -> f32 {
        let (t0, t1) = (self.clock, self.clock + ticks);
        if !self.streams.is_empty() {
            let streams = std::mem::take(&mut self.streams);
            for st in &streams {
                st.inject(self, t0, t1);
            }
            self.streams = streams;
            self.streams.retain(|st| st.end() > t1);
        }
        let c = self.step_with(ticks as f64 / TICKS, plan, work);
        self.clock = t1;
        c
    }

    /// One step of `dt` seconds outside the clock (for tests). Returns the largest
    /// Courant number seen (cells crossed per step by the fastest liquid).
    pub fn step(&mut self, dt: f64) -> f32 {
        let plan = ChannelPlan::build(&self.palette, self.has_absorb);
        let mut work = WorkBufs::default();
        let c = self.step_with(dt, &plan, &mut work);
        if plan.n_active < NP {
            self.stale_const = true;
        }
        c
    }

    fn step_with(&mut self, dt: f64, plan: &ChannelPlan, work: &mut WorkBufs) -> f32 {
        let bbox = self.wet_bounds(MAX_LOOKAHEAD);
        self.soak(dt as f32, bbox, plan);
        let courant = AtomicU32::new(0);
        if let Some(b) = bbox {
            let (ga, gt) = (G_MM * self.tilt.cos(), G_MM * self.tilt.sin());
            let (gx, gy) = (gt * self.direction.cos(), gt * self.direction.sin());
            let sin_t = self.tilt.sin() as f32;
            let base = LineParams {
                dt: dt as f32,
                dx: self.dx() as f32,
                gn: ga as f32,
                gt: 0.0,
                wet_paper: 0.3 * self.cap,
                // On steep tilts, high sideways pinning keeps each drip concentrated
                // into a thick, fast, bulbous head with a slender trail instead of
                // smearing sideways into a shallow curtain; flat beads stay at 1.0.
                adv_level: 1.0 + 0.40 * sin_t,
                adv_down: 1.0,
                // On steep tilts, gravity drains trails thinner (Nusselt drainage),
                // feeding more liquid into the accelerating bulbous drip head.
                res_scale: 1.0 - 0.46 * sin_t,
                has_water: self.has_water,
                axis: 0,
            };
            let px_params = LineParams {
                gt: gx as f32,
                adv_down: (1.0 - 0.62 * (gx.abs() / G_MM) as f32).max(0.36),
                axis: 0,
                ..base
            };
            let py_params = LineParams {
                gt: gy as f32,
                adv_down: (1.0 - 0.62 * (gy.abs() / G_MM) as f32).max(0.36),
                axis: 1,
                ..base
            };
            if self.steps.is_multiple_of(2) {
                self.pass_x(b, px_params, plan, work, &courant);
                let b2 = self.grow_bbox(b, MAX_LOOKAHEAD);
                self.pass_y(b2, py_params, plan, work, &courant);
            } else {
                self.pass_y(b, py_params, plan, work, &courant);
                let b2 = self.grow_bbox(b, MAX_LOOKAHEAD);
                self.pass_x(b2, px_params, plan, work, &courant);
            }
        }
        self.mix(dt as f32, plan, work);
        self.dry_dots(dt as f32);
        self.steps += 1;
        f32::from_bits(courant.load(Ordering::Relaxed))
    }

    #[inline]
    fn grow_bbox(&self, (x0, y0, x1, y1): (usize, usize, usize, usize), pad: usize) -> (usize, usize, usize, usize) {
        (x0.saturating_sub(pad), y0.saturating_sub(pad), (x1 + pad).min(self.nx), (y1 + pad).min(self.ny))
    }

    /// Miscible liquids mix gently along paper fibers where they touch. Keeping
    /// isotropic diffusion low prevents wet-paper drops and blooms from turning into
    /// soft airbrush blurs while letting pigment creep along fiber paths.
    fn mix(&mut self, dt: f32, plan: &ChannelPlan, work: &mut WorkBufs) {
        if !plan.pigment_active || !self.palette.iter().any(|e| e.q[P_SNAP] < 0.9) {
            return;
        }
        let Some((x0, y0, x1, y1)) = self.wet_bounds(0) else { return };
        let (nx, _ny) = (self.nx, self.ny);
        let (bw, bh) = (x1 - x0, y1 - y0);
        let dx2 = (self.dx() * self.dx()) as f32;
        // Tight diffusivity along paper fibers so blooms keep sharp fibrous structure
        // and backrun tide lines stay crisp instead of blurring into Gaussian fog.
        const D0: f32 = 0.030;
        // Mix active pigment + active slot channels.
        let mut mix_ch = [0usize; 6 + SLOTS];
        let mut n_mix = 0;
        for p in (P_K..P_K + 6).chain(P_SLOT..P_SLOT + plan.n_slots) {
            if plan.pos_of[p] != usize::MAX {
                mix_ch[n_mix] = p;
                n_mix += 1;
            }
        }
        if n_mix == 0 {
            return;
        }
        // Precompute per-cell diffusion coefficient over bbox.
        work.diff.clear();
        work.diff.resize(bw * bh, 0.0);
        let mut dmax = 0.0f32;
        for ry in 0..bh {
            let y = y0 + ry;
            let hrow = &self.h[y * nx..];
            let frow = &self.fiber[y * nx..];
            let mrow = &self.m[y * NP * nx..];
            let drow = &mut work.diff[ry * bw..(ry + 1) * bw];
            for rx in 0..bw {
                let x = x0 + rx;
                let hv = hrow[x];
                if hv <= 1e-6 {
                    continue;
                }
                let inv = 1.0 / hv;
                let snap = match plan.const_snap {
                    Some(s) => s,
                    None => (mrow[P_SNAP * nx + x] * inv).clamp(0.0, 1.0),
                };
                let free = 1.0 - snap;
                if free <= 0.02 {
                    continue;
                }
                let mob = match plan.const_mob {
                    Some(m) => m,
                    None => (mrow[P_MOB * nx + x] * inv).exp(),
                };
                let d = D0 * free * (mob / 0.34).sqrt().min(1.5) * frow[x];
                drow[rx] = d;
                if d > dmax {
                    dmax = d;
                }
            }
        }
        let alpha = dmax * dt / dx2;
        if alpha <= 0.0 {
            return;
        }
        let subs = ((alpha / 0.2).ceil() as usize).clamp(1, 6);
        let a = (dt / subs as f32 / dx2).min(0.2 / dmax.max(1e-6));
        work.mix_delta.clear();
        work.mix_delta.resize(bh * n_mix * bw, 0.0);
        for _ in 0..subs {
            let h = &self.h;
            let m = &self.m;
            let diff = &work.diff;
            let mch = &mix_ch[..n_mix];
            par::rows_mut(&mut work.mix_delta, n_mix * bw, |ry, drow| {
                drow.fill(0.0);
                let y = y0 + ry;
                let hrow = &h[y * nx..];
                let d_cur = &diff[ry * bw..];
                for rx in 0..bw {
                    let x = x0 + rx;
                    let ha = hrow[x];
                    let da = d_cur[rx];
                    if ha <= 1e-6 || da <= 0.0 {
                        continue;
                    }
                    let inv_a = 1.0 / ha;
                    let ma_base = y * NP * nx + x;
                    // 4 neighbors within bbox
                    let nbrs = [
                        (rx > 0).then(|| (x - 1, y, ry * bw + rx - 1)),
                        (rx + 1 < bw).then(|| (x + 1, y, ry * bw + rx + 1)),
                        (ry > 0).then(|| (x, y - 1, (ry - 1) * bw + rx)),
                        (ry + 1 < bh).then(|| (x, y + 1, (ry + 1) * bw + rx)),
                    ];
                    for (nxp, nyp, di) in nbrs.into_iter().flatten() {
                        let hb = h[nyp * nx + nxp];
                        let db = diff[di];
                        if hb <= 1e-6 || db <= 0.0 {
                            continue;
                        }
                        let inv_b = 1.0 / hb;
                        let d = 2.0 * da * db / (da + db + 1e-9);
                        let wt = a * d * ha.min(hb);
                        let mb_base = nyp * NP * nx + nxp;
                        for (ci, &ch) in mch.iter().enumerate() {
                            let ca = m[ma_base + ch * nx] * inv_a;
                            let cb = m[mb_base + ch * nx] * inv_b;
                            drow[ci * bw + rx] += wt * (cb - ca);
                        }
                    }
                }
            });
            let delta = &work.mix_delta;
            par::rows_mut(&mut self.m, nx * NP, |y, mrow| {
                if y < y0 || y >= y1 {
                    return;
                }
                let ry = y - y0;
                let drow = &delta[ry * n_mix * bw..(ry + 1) * n_mix * bw];
                for (ci, &ch) in mch.iter().enumerate() {
                    let dst = &mut mrow[ch * nx + x0..ch * nx + x1];
                    let src = &drow[ci * bw..(ci + 1) * bw];
                    for (v, &dv) in dst.iter_mut().zip(src) {
                        *v = (*v + dv).max(0.0);
                    }
                }
            });
        }
    }

    /// Flow along rows.
    fn pass_x(
        &mut self,
        b: (usize, usize, usize, usize),
        p: LineParams,
        plan: &ChannelPlan,
        work: &mut WorkBufs,
        courant: &AtomicU32,
    ) {
        let (x0, y0, x1, y1) = b;
        let (nx, ny) = (self.nx, self.ny);
        let (bw, bh) = (x1 - x0, y1 - y0);
        // Compute pre-pass lateral wetness support (neighbors at y-1 and y+1) so row
        // solves stay 100% independent and thread-count deterministic.
        work.lat.clear();
        work.lat.resize(bw * bh, 0.0);
        {
            let h = &self.h;
            par::rows_mut(&mut work.lat, bw, |ry, lrow| {
                let y = y0 + ry;
                for rx in 0..bw {
                    let x = x0 + rx;
                    let up = if y > 0 { wet_ind(h[(y - 1) * nx + x]) } else { 0.0 };
                    let dn = if y + 1 < ny { wet_ind(h[(y + 1) * nx + x]) } else { 0.0 };
                    lrow[rx] = 0.5 * (up + dn);
                }
            });
        }
        let (ground, pin, fiber, w, lat) = (&self.ground, &self.pin, &self.fiber, &self.w, &work.lat);
        type FlowRow<'a> = (&'a mut [f32], (&'a mut [f32], &'a mut [f32]));
        let mut rows: Vec<FlowRow<'_>> = self
            .h
            .chunks_mut(nx)
            .zip(self.tide.chunks_mut(nx).zip(self.m.chunks_mut(nx * NP)))
            .skip(y0)
            .take(bh)
            .collect();
        par::rows_mut_init(&mut rows, 1, Scratch::default, |scratch, ry, slot| {
            let y = y0 + ry;
            let (hrow, (trow, mrow)) = &mut slot[0];
            let z = &ground[y * nx + x0..y * nx + x1];
            let pn = &pin[y * nx + x0..y * nx + x1];
            let fb = &fiber[y * nx + x0..y * nx + x1];
            let wr = &w[y * nx + x0..y * nx + x1];
            let lr = &lat[ry * bw..(ry + 1) * bw];
            let c = solve_runs_soa(
                &mut hrow[x0..x1],
                &mut trow[x0..x1],
                mrow,
                nx,
                x0,
                wr,
                z,
                pn,
                fb,
                lr,
                &p,
                plan,
                scratch,
            );
            courant.fetch_max(c.to_bits(), Ordering::Relaxed);
        });
    }

    /// Flow along columns: cache-blocked parallel transpose of the wet bbox into
    /// contiguous column buffers, solve with the exact same `solve_runs_soa`, and
    /// transpose back. Zero per-step heap allocations.
    fn pass_y(
        &mut self,
        b: (usize, usize, usize, usize),
        p: LineParams,
        plan: &ChannelPlan,
        work: &mut WorkBufs,
        courant: &AtomicU32,
    ) {
        let (x0, y0, x1, y1) = b;
        let nx = self.nx;
        let (bw, bh) = (x1 - x0, y1 - y0);
        let na = plan.n_active;
        // Prepare transposed scratch buffers (sized once, reused across all steps).
        work.th.resize(bw * bh, 0.0);
        work.tw.resize(bw * bh, 0.0);
        work.ttide.resize(bw * bh, 0.0);
        work.tz.resize(bw * bh, 0.0);
        work.tpin.resize(bw * bh, 0.0);
        work.tfib.resize(bw * bh, 0.0);
        work.tlat.resize(bw * bh, 0.0);
        work.tm.resize(bw * na.max(1) * bh, 0.0);

        // Precompute lateral wetness support along X (neighbors at x-1 and x+1) while
        // transposing `h` and static arrays in 16x16 cache-friendly tiles.
        {
            let (h, w, tide, ground, pin, fiber) = (&self.h, &self.w, &self.tide, &self.ground, &self.pin, &self.fiber);
            let m = &self.m;
            let active = &plan.active[..na];
            // Transpose `h`, `w`, `tide`, `z`, `pin`, `fib`, `lat`, and active `m` by column bands.
            type ColBand<'a> = (
                &'a mut [f32],
                &'a mut [f32],
                &'a mut [f32],
                &'a mut [f32],
                &'a mut [f32],
                &'a mut [f32],
                &'a mut [f32],
                &'a mut [f32],
            );
            let mut cols: Vec<ColBand<'_>> = work.th[..bw * bh]
                .chunks_mut(bh)
                .zip(work.tw[..bw * bh].chunks_mut(bh))
                .zip(work.ttide[..bw * bh].chunks_mut(bh))
                .zip(work.tz[..bw * bh].chunks_mut(bh))
                .zip(work.tpin[..bw * bh].chunks_mut(bh))
                .zip(work.tfib[..bw * bh].chunks_mut(bh))
                .zip(work.tlat[..bw * bh].chunks_mut(bh))
                .zip(work.tm[..bw * na.max(1) * bh].chunks_mut(na.max(1) * bh))
                .map(|(((((((a, b), c), d), e), f), g), h)| (a, b, c, d, e, f, g, h))
                .collect();
            const B: usize = 16;
            par::bands_mut(&mut cols, 1, B, |c0, band| {
                let n = band.len();
                for r in 0..bh {
                    let y = y0 + r;
                    let row_off = y * nx + x0 + c0;
                    for i in 0..n {
                        let x = x0 + c0 + i;
                        let k = row_off + i;
                        band[i].0[r] = h[k];
                        band[i].1[r] = w[k];
                        band[i].2[r] = tide[k];
                        band[i].3[r] = ground[k];
                        band[i].4[r] = pin[k];
                        band[i].5[r] = fiber[k];
                        let left = if x > 0 { wet_ind(h[k - 1]) } else { 0.0 };
                        let right = if x + 1 < nx { wet_ind(h[k + 1]) } else { 0.0 };
                        band[i].6[r] = 0.5 * (left + right);
                    }
                    if na > 0 {
                        let mbase = y * NP * nx + x0 + c0;
                        for (ai, &ch) in active.iter().enumerate() {
                            let src = &m[mbase + ch * nx..mbase + ch * nx + n];
                            for (i, &v) in src.iter().enumerate() {
                                band[i].7[ai * bh + r] = v;
                            }
                        }
                    }
                }
            });
            // Solve each column using the exact same row-major SoA solver!
            par::rows_mut_init(&mut cols, 1, Scratch::default, |scratch, _, slot| {
                let (hc, wc, tc, zc, pc, fc, lc, mc) = &mut slot[0];
                let cr = solve_runs_compact(hc, tc, mc, bh, wc, zc, pc, fc, lc, &p, plan, scratch);
                courant.fetch_max(cr.to_bits(), Ordering::Relaxed);
            });
        }

        // Transpose `th`, `ttide`, and active `tm` back into row-major state.
        let th = &work.th[..bw * bh];
        let ttide = &work.ttide[..bw * bh];
        let tm = &work.tm[..bw * na.max(1) * bh];
        let active = &plan.active[..na];
        type FlowRow<'a> = (&'a mut [f32], (&'a mut [f32], &'a mut [f32]));
        let mut rows: Vec<FlowRow<'_>> = self
            .h
            .chunks_mut(nx)
            .zip(self.tide.chunks_mut(nx).zip(self.m.chunks_mut(nx * NP)))
            .skip(y0)
            .take(bh)
            .collect();
        par::bands_mut(&mut rows, 1, 16, |r0, band| {
            for (dr, (hrow, (trow, mrow))) in band.iter_mut().enumerate() {
                let r = r0 + dr;
                for c in 0..bw {
                    hrow[x0 + c] = th[c * bh + r];
                    trow[x0 + c] = ttide[c * bh + r];
                }
                if na > 0 {
                    for (ai, &ch) in active.iter().enumerate() {
                        let dst = &mut mrow[ch * nx + x0..ch * nx + x1];
                        for (c, d) in dst.iter_mut().enumerate() {
                            *d = tm[(c * na + ai) * bh + r];
                        }
                    }
                }
            }
        });
    }

    /// Absorption into the paper, evaporation, immiscible separation, and drying of
    /// the thinnest films — fused into a single parallel pass over the active bbox.
    fn soak(&mut self, dt: f32, bbox: Option<(usize, usize, usize, usize)>, plan: &ChannelPlan) {
        let nx = self.nx;
        let cap = self.cap;
        let has_absorb = self.has_absorb;
        let has_water = self.has_water;
        let do_sep = plan.do_separate;
        let (x0, y0, x1, y1) = match (bbox, has_water) {
            (_, true) => (0, 0, nx, self.ny),
            (Some(b), false) => b,
            (None, false) => return,
        };
        // Un-mixing is a rate, so a step's share of it follows the step's length.
        // Keep it gentle so stretched multi-color ribbons stay intact instead of
        // coarsening into coarse Voronoi polygons.
        let sep_rate = 1.0 - (-0.45 * dt).exp();
        let absorb = &self.absorb;
        let active = &plan.active[..plan.n_active];
        let any_stain = AtomicU32::new(self.has_stain as u32);
        type SoakRow<'a> = (&'a mut [f32], &'a mut [f32], &'a mut [f32], &'a mut [f32]);
        let mut rows: Vec<SoakRow<'_>> = self
            .h
            .chunks_mut(nx)
            .zip(self.w.chunks_mut(nx))
            .zip(self.m.chunks_mut(nx * NP))
            .zip(self.stain.chunks_mut(nx * SS))
            .skip(y0)
            .take(y1 - y0)
            .map(|(((a, b), c), d)| (a, b, c, d))
            .collect();
        par::rows_mut(&mut rows, 1, |ry, slot| {
            let y = y0 + ry;
            let (hrow, wrow, mrow, srow) = &mut slot[0];
            let arow = &absorb[y * nx..];
            let mut row_stained = false;
            for x in x0..x1 {
                let hv = hrow[x];
                if hv <= 0.0 {
                    if has_water && wrow[x] > 0.0 {
                        wrow[x] = (wrow[x] - 0.5 * EVAPORATION * dt).max(0.0);
                    }
                    continue;
                }
                if do_sep {
                    separate_soa(hv, mrow, nx, x, plan, sep_rate);
                }
                let ab = if has_absorb { arow[x] } else { 0.0 };
                if ab > 0.0 {
                    let wv = wrow[x];
                    let wf = (wv / cap.max(1e-6)).clamp(0.0, 1.0);
                    let room = (cap - wv).max(0.0);
                    let a = (ABSORB_RATE * ab * (1.0 - wf) * (1.0 - wf) * dt).min(room).min(hv);
                    let e = (EVAPORATION * dt).min(hv - a);
                    let f = a / hv;
                    let ksum = mrow[P_K * nx + x] + mrow[(P_K + 1) * nx + x] + mrow[(P_K + 2) * nx + x];
                    let ssum = mrow[P_S * nx + x] + mrow[(P_S + 1) * nx + x] + mrow[(P_S + 2) * nx + x];
                    let body = ssum / (ksum + ssum + 1e-9);
                    let st_frac = (f * (1.0 - 0.8 * body)).clamp(0.0, 1.0);
                    let nh = hv - a - e;
                    let keep = nh / hv;
                    if st_frac > 0.0 {
                        let st = &mut srow[x * SS..(x + 1) * SS];
                        for c in 0..SS {
                            let mv = mrow[(P_K + c) * nx + x];
                            st[c] += mv * st_frac;
                            mrow[(P_K + c) * nx + x] = mv * (1.0 - st_frac);
                        }
                        row_stained = true;
                    }
                    for &p in active {
                        if p >= 6 {
                            mrow[p * nx + x] *= keep;
                        }
                    }
                    wrow[x] = (wv + a).min(cap);
                    if nh < H_FIX {
                        let st = &mut srow[x * SS..(x + 1) * SS];
                        for c in 0..SS {
                            let mv = if plan.pos_of[P_K + c] != usize::MAX {
                                mrow[(P_K + c) * nx + x]
                            } else {
                                nh * plan.base_q[P_K + c]
                            };
                            st[c] += mv;
                            if mv > 0.0 {
                                row_stained = true;
                            }
                        }
                        hrow[x] = 0.0;
                        for &p in active {
                            mrow[p * nx + x] = 0.0;
                        }
                    } else {
                        hrow[x] = nh;
                    }
                } else {
                    // Non-absorbent surface: evaporation only.
                    let e = (EVAPORATION * dt).min(hv);
                    let nh = hv - e;
                    if nh < H_FIX {
                        if hv > 0.0 {
                            let st = &mut srow[x * SS..(x + 1) * SS];
                            for c in 0..SS {
                                let mv = if plan.pos_of[P_K + c] != usize::MAX {
                                    mrow[(P_K + c) * nx + x]
                                } else {
                                    hv * plan.base_q[P_K + c]
                                };
                                st[c] += mv;
                            }
                            row_stained = true;
                        }
                        hrow[x] = 0.0;
                        for &p in active {
                            mrow[p * nx + x] = 0.0;
                        }
                    } else {
                        // Water leaves; pigment stays in what is left.
                        let keep = nh / hv;
                        for &p in active {
                            if p >= 6 {
                                mrow[p * nx + x] *= keep;
                            }
                        }
                        hrow[x] = nh;
                    }
                }
            }
            if row_stained {
                any_stain.store(1, Ordering::Relaxed);
            }
        });
        self.has_stain = any_stain.load(Ordering::Relaxed) != 0;
    }

    /// Droplets kept as shapes soak into the paper under them and evaporate at the same
    /// rates as liquid on the grid; their pigment stays where they landed.
    fn dry_dots(&mut self, dt: f32) {
        if self.dots.is_empty() {
            return;
        }
        let (nx, ny) = (self.nx, self.ny);
        let cell_area = (self.dx() * self.dx()) as f32;
        let cap = self.cap;
        let mm = self.mm;
        for k in 0..self.dots.len() {
            let d = self.dots[k];
            if d.wet <= 0.0 || d.h0 <= 0.0 {
                continue;
            }
            let (gx, gy) = self.to_grid(d.x, d.y);
            let inside = gx > -0.5 && gy > -0.5 && gx < nx as f64 - 0.5 && gy < ny as f64 - 0.5;
            let cidx = inside.then(|| {
                let i = (gx.round() as usize).min(nx - 1);
                let j = (gy.round() as usize).min(ny - 1);
                j * nx + i
            });
            let left = d.h0 * d.wet;
            let mut soak = 0.0f32;
            if let Some(c) = cidx
                && self.has_absorb
            {
                let wv = self.w[c];
                let wf = (wv / cap.max(1e-6)).clamp(0.0, 1.0);
                soak = (ABSORB_RATE * self.absorb[c] * (1.0 - wf) * (1.0 - wf) * dt).min(left);
                // The soaked volume joins the paper water of its cell, up to what it holds.
                let want = (d.volume(mm) * (soak / left) as f64 / cell_area as f64) as f32;
                let dw = want.min((cap - wv).max(0.0));
                if want > 0.0 && dw < want {
                    soak *= dw / want;
                }
                self.w[c] = wv + dw;
            }
            let evap = (EVAPORATION * dt).min(left - soak);
            let now = left - soak - evap;
            self.dots[k].wet = if now < H_FIX { 0.0 } else { now / d.h0 };
        }
    }

    /// The thickness as a [`Field`] in mm on the simulation grid.
    pub fn thickness_field(&self) -> Field {
        Field::from_data(self.nx, self.ny, self.grid_extent(), self.thickness())
    }
}

/// Smooth wetness indicator 0..1 for 2D contact-line curvature support.
#[inline]
fn wet_ind(h: f32) -> f32 {
    if h <= H_WET {
        return 0.0;
    }
    let t = ((h - H_WET) / 0.08).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Un-mixing for paints that resist mixing: sharpens which liquid each cell holds
/// (the slot shares, whose sum it keeps) with a polynomial contrast stretch
/// `w_i <- w_i * (1 + beta * (w_i - mean_w))`. It changes no volume or pigment; the
/// renderer draws each side of a boundary in its dominant liquid's color.
#[inline]
fn separate_soa(h: f32, mrow: &mut [f32], nx: usize, x: usize, plan: &ChannelPlan, rate: f32) {
    let inv = 1.0 / h;
    let snap = match plan.const_snap {
        Some(s) => s,
        None => (mrow[P_SNAP * nx + x] * inv).clamp(0.0, 1.0),
    };
    if snap <= 0.05 {
        return;
    }
    let ns = plan.n_slots;
    let mut w = [0.0f32; SLOTS];
    let mut n = 0;
    let mut sum = 0.0f32;
    let mut sum2 = 0.0f32;
    for i in 0..ns {
        let v = (mrow[(P_SLOT + i) * nx + x] * inv).max(0.0);
        w[i] = v;
        sum += v;
        sum2 += v * v;
        if v > 0.02 {
            n += 1;
        }
    }
    if n < 2 || sum <= 1e-6 {
        return;
    }
    let mean = sum2 / sum;
    let beta = rate * snap;
    for i in 0..ns {
        if plan.pos_of[P_SLOT + i] != usize::MAX {
            let nw = (w[i] * (1.0 + beta * (w[i] - mean))).max(0.0);
            mrow[(P_SLOT + i) * nx + x] = nw * h;
        }
    }
}

/// Reusable scratch buffers across all steps of an `advance()`.
#[derive(Default)]
struct WorkBufs {
    lat: Vec<f32>,
    th: Vec<f32>,
    tw: Vec<f32>,
    ttide: Vec<f32>,
    tz: Vec<f32>,
    tpin: Vec<f32>,
    tfib: Vec<f32>,
    tlat: Vec<f32>,
    tm: Vec<f32>,
    diff: Vec<f32>,
    mix_delta: Vec<f32>,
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
    /// Factor on the advancing thickness for leveling flow.
    pub adv_level: f32,
    /// Factor on the advancing thickness for flow straight downhill.
    pub adv_down: f32,
    /// Factor on the residual draining film thickness (smaller on steep tilts).
    pub res_scale: f32,
    /// Whether the sheet has any wet paper.
    pub has_water: bool,
    /// Pass axis: 0 for rows (X), 1 for columns (Y).
    pub axis: u8,
}

#[derive(Default)]
struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    c: Vec<f32>,
    d: Vec<f32>,
    fa: Vec<f32>,
    vp: Vec<f32>,
    vm: Vec<f32>,
    flux: Vec<f32>,
    hn: Vec<f32>,
    conc: Vec<f32>,
    done: Vec<bool>,
    runs: Vec<(usize, usize)>,
    push_k: Vec<f32>,
    push_tot: Vec<f32>,
    pushes: Vec<(u32, u32, f32)>,
}

/// Runs of cells to solve on a line of `n`: every wet cell plus `pad` cells on each
/// side it may spread into, merged where they touch.
fn find_runs(h: &[f32], pad: usize, runs: &mut Vec<(usize, usize)>) {
    runs.clear();
    let n = h.len();
    let mut i = 0;
    while i < n {
        if h[i] <= 0.0 {
            i += 1;
            continue;
        }
        let a = i.saturating_sub(pad);
        let mut e = i + 1;
        while e < n && h[e] > 0.0 {
            e += 1;
        }
        let e = (e + pad).min(n);
        match runs.last_mut() {
            Some(last) if last.1 >= a => last.1 = e,
            _ => runs.push((a, e)),
        }
        i = e;
    }
}

/// How much a face between an upstream cell (`hu`) and a downstream cell (`hd`, `wd`)
/// can carry: 0 when pinned, 1 when free. Includes smooth rim pinning and 2D
/// contact-line curvature resistance (suppresses 1-cell spikes, rounds drip heads,
/// merges nearby drips).
#[inline]
#[allow(clippy::too_many_arguments)]
fn openness(
    hu: f32,
    adv_base: f32,
    res: f32,
    hd: f32,
    wd: f32,
    pin_dir: f32,
    lat_u: f32,
    lat_d: f32,
    wet_paper: f32,
    is_grav: bool,
) -> f32 {
    let f_res = ((hu - res) / (0.5 * res + 1e-4)).clamp(0.0, 1.0);
    if f_res <= 0.0 {
        return 0.0;
    }
    let dry_paper = 1.0 - smoothstep(0.3 * wet_paper, wet_paper, wd);
    if dry_paper > 0.0 {
        // For flat leveling flow, keep partially-covered sub-cell bead rims pinned
        // until the neighbor holds a real film so small circular beads stay round.
        // For downhill gravity flow, unpin newly-wetted cells rapidly so drips run
        // long, gather fluid into plump bulbous heads, and leave slender smooth trails.
        let (h_lo, h_hi) = if is_grav {
            (H_WET, (0.08 * adv_base).clamp(H_WET * 2.0, 0.14))
        } else {
            let lo = (0.06 * adv_base).clamp(H_WET * 2.0, 0.14);
            (lo, (0.32 * adv_base).clamp(lo + 0.04, 0.52))
        };
        let dry_cell = 1.0 - smoothstep(h_lo, h_hi, hd);
        let pin_w = dry_paper * dry_cell;
        if pin_w > 0.0 {
            let curv = if is_grav {
                // Surface-tension tip curvature: narrow 1-cell spikes (low lat_u)
                // face a high capillary barrier and are suppressed, while broad,
                // rounded drip heads (high lat_u) and concave merge saddles (high
                // lat_d) break out and run cleanly downhill.
                let tip_curv = 1.38 - 0.38 * lat_u;
                (tip_curv * (1.0 - 0.36 * lat_d)).clamp(0.60, 1.40)
            } else {
                // Only pull genuine concave pockets where both lateral neighbors are wet
                // (lat_d > 0.55); pulling at lat_d = 0.5 accelerates diagonal steps faster
                // than cardinal walls and squares off rounded drops/splatters into rectangles.
                let concave = ((lat_d - 0.55) / 0.45).clamp(0.0, 1.0);
                (1.0 - 0.40 * concave).clamp(0.60, 1.0)
            };
            let adv = adv_base * pin_dir * curv;
            let f_adv = ((hu - adv) / (0.26 * adv + 1e-4)).clamp(0.0, 1.0);
            return f_res * (1.0 - pin_w + pin_w * f_adv);
        }
    }
    f_res
}

/// Solves every wet run of a row in row-interleaved SoA layout (`mrow` has `NP`
/// channels of stride `nx`, and `h` covers `x0..x0+len`).
#[allow(clippy::too_many_arguments)]
fn solve_runs_soa(
    h: &mut [f32],
    tide: &mut [f32],
    mrow: &mut [f32],
    nx: usize,
    x0: usize,
    w: &[f32],
    z: &[f32],
    pin: &[f32],
    fib: &[f32],
    lat: &[f32],
    p: &LineParams,
    plan: &ChannelPlan,
    s: &mut Scratch,
) -> f32 {
    let mut runs = std::mem::take(&mut s.runs);
    find_runs(h, MAX_LOOKAHEAD, &mut runs);
    let mut c = 0.0f32;
    for &(a, e) in &runs {
        c = c.max(solve_line_impl(
            &mut h[a..e],
            &mut tide[a..e],
            &w[a..e],
            &z[a..e],
            &pin[a..e],
            &fib[a..e],
            &lat[a..e],
            p,
            plan,
            s,
            &mut RowM { mrow, nx, off: x0 + a },
        ));
    }
    s.runs = runs;
    c
}

/// Solves every wet run of a transposed column in compact active-channel layout
/// (`mc` has `plan.n_active` contiguous channels of stride `bh`).
#[allow(clippy::too_many_arguments)]
fn solve_runs_compact(
    h: &mut [f32],
    tide: &mut [f32],
    mc: &mut [f32],
    bh: usize,
    w: &[f32],
    z: &[f32],
    pin: &[f32],
    fib: &[f32],
    lat: &[f32],
    p: &LineParams,
    plan: &ChannelPlan,
    s: &mut Scratch,
) -> f32 {
    let mut runs = std::mem::take(&mut s.runs);
    find_runs(h, MAX_LOOKAHEAD, &mut runs);
    let mut c = 0.0f32;
    for &(a, e) in &runs {
        c = c.max(solve_line_impl(
            &mut h[a..e],
            &mut tide[a..e],
            &w[a..e],
            &z[a..e],
            &pin[a..e],
            &fib[a..e],
            &lat[a..e],
            p,
            plan,
            s,
            &mut CompactM { mc, bh, off: a },
        ));
    }
    s.runs = runs;
    c
}

/// Abstraction over row-major `m` (stride `nx`, full `NP` channels) and transposed
/// compact `m` (stride `bh`, only `plan.n_active` channels) so both passes compile
/// to tight contiguous loops with zero duplication.
trait MView {
    fn get_ch(&self, plan: &ChannelPlan, ch: usize, i: usize) -> f32;
    fn get_active(&self, plan: &ChannelPlan, ai: usize, i: usize) -> f32;
    fn set_active(&mut self, plan: &ChannelPlan, ai: usize, i: usize, v: f32);
}

struct RowM<'a> {
    mrow: &'a mut [f32],
    nx: usize,
    off: usize,
}

impl MView for RowM<'_> {
    #[inline(always)]
    fn get_ch(&self, _plan: &ChannelPlan, ch: usize, i: usize) -> f32 {
        self.mrow[ch * self.nx + self.off + i]
    }
    #[inline(always)]
    fn get_active(&self, plan: &ChannelPlan, ai: usize, i: usize) -> f32 {
        self.mrow[plan.active[ai] * self.nx + self.off + i]
    }
    #[inline(always)]
    fn set_active(&mut self, plan: &ChannelPlan, ai: usize, i: usize, v: f32) {
        self.mrow[plan.active[ai] * self.nx + self.off + i] = v;
    }
}

struct CompactM<'a> {
    mc: &'a mut [f32],
    bh: usize,
    off: usize,
}

impl MView for CompactM<'_> {
    #[inline(always)]
    fn get_ch(&self, plan: &ChannelPlan, ch: usize, i: usize) -> f32 {
        let ai = plan.pos_of[ch];
        self.mc[ai * self.bh + self.off + i]
    }
    #[inline(always)]
    fn get_active(&self, _plan: &ChannelPlan, ai: usize, i: usize) -> f32 {
        self.mc[ai * self.bh + self.off + i]
    }
    #[inline(always)]
    fn set_active(&mut self, _plan: &ChannelPlan, ai: usize, i: usize, v: f32) {
        self.mc[ai * self.bh + self.off + i] = v;
    }
}

#[inline(always)]
fn props_at(h: f32, i: usize, m: &impl MView, plan: &ChannelPlan, res_scale: f32) -> (f32, f32, f32, f32) {
    let inv = 1.0 / h;
    let mob = match plan.const_mob {
        Some(v) => v,
        None => (m.get_ch(plan, P_MOB, i) * inv).exp(),
    };
    let adv = match plan.const_adv {
        Some(v) => v,
        None => m.get_ch(plan, P_ADV, i) * inv,
    };
    let res = match plan.const_res {
        Some(v) => v,
        None => m.get_ch(plan, P_RES, i) * inv,
    } * res_scale;
    let cap = match plan.const_cap {
        Some(v) => v,
        None => m.get_ch(plan, P_CAP, i) * inv,
    };
    (mob, adv, res, cap)
}

/// Solves one wet run of `n` cells for one step, including multi-cell front
/// lookahead, implicit tridiagonal thickness solve, conservative flux limiting,
/// active-channel upwind transport, and wet-paper backrun pigment sweeping.
#[allow(clippy::too_many_arguments)]
fn solve_line_impl(
    h: &mut [f32],
    tide: &mut [f32],
    w: &[f32],
    z: &[f32],
    pin: &[f32],
    fib: &[f32],
    lat: &[f32],
    p: &LineParams,
    plan: &ChannelPlan,
    s: &mut Scratch,
    m: &mut impl MView,
) -> f32 {
    let n = h.len();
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

    // 1. Face coefficients from the state at the start of the step.
    for f in 0..nf {
        let (hi, hj) = (h[f], h[f + 1]);
        if hi <= 0.0 && hj <= 0.0 {
            continue;
        }
        let psi = (hi + z[f]) - (hj + z[f + 1]);
        let (ui, hu, hd, wd, pd, lu, ld) = if psi > 0.0 {
            (f, hi, hj, w[f + 1], pin[f + 1], lat[f], lat[f + 1])
        } else {
            (f + 1, hj, hi, w[f], pin[f], lat[f + 1], lat[f])
        };
        if hu > 1e-6 {
            let (mob, adv, res, cap) = props_at(hu, ui, m, plan, p.res_scale);
            let open = openness(hu, adv, res, hd, wd, pd * p.adv_level, lu, ld, p.wet_paper, false);
            if open > 0.0 {
                let g = p.gn + cap;
                let wet = p.has_water && w[f].min(w[f + 1]) > p.wet_paper;
                let along = if wet { (fib[f] * fib[f + 1]).sqrt() } else { 1.0 };
                s.fa[f] = (k_press * mob * hu * hu * hu * g * open * along).min(1e7);
            }
        }
        if p.gt != 0.0 {
            let (ui, hu, hd, wd, pd, lu, ld) = if p.gt > 0.0 {
                (f, hi, hj, w[f + 1], pin[f + 1], lat[f], lat[f + 1])
            } else {
                (f + 1, hj, hi, w[f], pin[f], lat[f + 1], lat[f])
            };
            if hu > 1e-6 {
                let (mob, adv, res, _) = props_at(hu, ui, m, plan, p.res_scale);
                let open = openness(hu, adv, res, hd, wd, pd * p.adv_down, lu, ld, p.wet_paper, true);
                if open > 0.0 {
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

    // 2. Multi-cell front lookahead: when a wet cell pushes strongly into a dry cell
    // (CFL > 1), open up to MAX_LOOKAHEAD-1 downstream faces in the same implicit
    // step (respecting pinning and residual loss at each cell) so fronts are not
    // artificially capped to 1 cell per step.
    for f in 0..nf {
        // Forward front: cell f wet -> cell f+1 dry.
        if h[f] > H_WET && h[f + 1] <= H_WET {
            let cfl = s.vp[f] + s.fa[f];
            if cfl > 1.0 {
                let (mob, adv, res, cap) = props_at(h[f], f, m, plan, p.res_scale);
                let g = p.gn + cap;
                let mut hp = h[f];
                for step_k in 1..MAX_LOOKAHEAD {
                    let fk = f + step_k;
                    if fk >= nf || h[fk] > H_WET {
                        break;
                    }
                    hp = (hp * 0.82 - res).max(0.0);
                    if hp <= res {
                        break;
                    }
                    let reach = (cfl - step_k as f32).clamp(0.0, 1.0);
                    if reach <= 0.0 {
                        break;
                    }
                    let wet = p.has_water && w[fk].min(w[fk + 1]) > p.wet_paper;
                    let along = if wet { (fib[fk] * fib[fk + 1]).sqrt() } else { 1.0 };
                    let ol = openness(
                        hp,
                        adv,
                        res,
                        h[fk + 1],
                        w[fk + 1],
                        pin[fk + 1] * p.adv_level,
                        lat[fk],
                        lat[fk + 1],
                        p.wet_paper,
                        false,
                    );
                    if ol > 0.0 {
                        let fa_k = (k_press * mob * hp * hp * hp * g * ol * along * reach).min(1e7);
                        s.fa[fk] = s.fa[fk].max(fa_k);
                    }
                    if p.gt > 0.0 {
                        let od = openness(
                            hp,
                            adv,
                            res,
                            h[fk + 1],
                            w[fk + 1],
                            pin[fk + 1] * p.adv_down,
                            lat[fk],
                            lat[fk + 1],
                            p.wet_paper,
                            true,
                        );
                        if od > 0.0 {
                            let vp_k = (k_adv * mob * hp * hp * p.gt * od * reach).min(1e7);
                            s.vp[fk] = s.vp[fk].max(vp_k);
                        }
                    }
                }
            }
        }
        // Backward front: cell f+1 wet -> cell f dry.
        if h[f + 1] > H_WET && h[f] <= H_WET {
            let cfl = s.vm[f] + s.fa[f];
            if cfl > 1.0 {
                let (mob, adv, res, cap) = props_at(h[f + 1], f + 1, m, plan, p.res_scale);
                let g = p.gn + cap;
                let mut hp = h[f + 1];
                for step_k in 1..MAX_LOOKAHEAD {
                    if f < step_k {
                        break;
                    }
                    let fk = f - step_k;
                    if h[fk + 1] > H_WET {
                        break;
                    }
                    hp = (hp * 0.82 - res).max(0.0);
                    if hp <= res {
                        break;
                    }
                    let reach = (cfl - step_k as f32).clamp(0.0, 1.0);
                    if reach <= 0.0 {
                        break;
                    }
                    let wet = p.has_water && w[fk].min(w[fk + 1]) > p.wet_paper;
                    let along = if wet { (fib[fk] * fib[fk + 1]).sqrt() } else { 1.0 };
                    let ol = openness(
                        hp,
                        adv,
                        res,
                        h[fk],
                        w[fk],
                        pin[fk] * p.adv_level,
                        lat[fk + 1],
                        lat[fk],
                        p.wet_paper,
                        false,
                    );
                    if ol > 0.0 {
                        let fa_k = (k_press * mob * hp * hp * hp * g * ol * along * reach).min(1e7);
                        s.fa[fk] = s.fa[fk].max(fa_k);
                    }
                    if p.gt < 0.0 {
                        let od = openness(
                            hp,
                            adv,
                            res,
                            h[fk],
                            w[fk],
                            pin[fk] * p.adv_down,
                            lat[fk + 1],
                            lat[fk],
                            p.wet_paper,
                            true,
                        );
                        if od > 0.0 {
                            let vm_k = (k_adv * mob * hp * hp * (-p.gt) * od * reach).min(1e7);
                            s.vm[fk] = s.vm[fk].max(vm_k);
                        }
                    }
                }
            }
        }
    }

    // 3. Tridiagonal M-matrix system for the new thickness.
    for v in [&mut s.a, &mut s.b, &mut s.c, &mut s.d] {
        v.clear();
        v.resize(n, 0.0);
    }
    for i in 0..n {
        let mut diag = 1.0;
        let mut rhs = h[i];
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
    // Thomas algorithm (strictly diagonally dominant, no pivoting needed).
    for i in 1..n {
        let wt = s.a[i] / s.b[i - 1];
        s.b[i] -= wt * s.c[i - 1];
        s.d[i] -= wt * s.d[i - 1];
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

    // 4. Face fluxes from the new thickness, limited so no cell gives more than it has.
    for f in 0..nf {
        let (hi, hj) = (s.hn[f], s.hn[f + 1]);
        s.flux[f] = s.fa[f] * ((hi + z[f]) - (hj + z[f + 1])) + s.vp[f] * hi - s.vm[f] * hj;
    }
    // A cell can give at most what it holds plus what flows into it this step, less
    // the residual film it keeps. Each cell is limited after the cells that feed it,
    // so every inflow it counts on is final and no cell ends below zero: cells that
    // give both ways (no inflow) first, then cells giving rightward from left to
    // right, then cells giving leftward from right to left.
    let gives_right = |fl: &[f32], i: usize| i < nf && fl[i] > 0.0;
    let gives_left = |fl: &[f32], i: usize| i > 0 && fl[i - 1] < 0.0;
    for i in 0..n {
        if gives_right(&s.flux, i) && gives_left(&s.flux, i) {
            limit_cell(i, h, p, plan, s, m);
        }
    }
    for i in 0..n {
        if gives_right(&s.flux, i) && !gives_left(&s.flux, i) {
            limit_cell(i, h, p, plan, s, m);
        }
    }
    for i in (0..n).rev() {
        if gives_left(&s.flux, i) && !gives_right(&s.flux, i) {
            limit_cell(i, h, p, plan, s, m);
        }
    }
    let mut front_c = 0.0f32;
    let mut inner_c = 0.0f32;
    for f in 0..nf {
        let fl = s.flux[f];
        if fl != 0.0 {
            let u_idx = if fl > 0.0 { f } else { f + 1 };
            let h_ref = h[u_idx].max(s.hn[u_idx]) + 0.08;
            let c = fl.abs() / h_ref;
            if h[f] <= H_WET || h[f + 1] <= H_WET {
                front_c = front_c.max(c);
            } else {
                inner_c = inner_c.max(c);
            }
        }
    }
    let courant = front_c.max(0.35 * inner_c);

    // 5. Implicit upwind transport of active carried quantities + thickness update.
    transport_active(h, tide, w, p, plan, s, m, n);
    courant
}

/// Scales the outflows of cell `i` so that it gives no more than it holds plus its
/// (final) inflows, less the residual film it keeps.
#[inline]
fn limit_cell(i: usize, h: &[f32], p: &LineParams, plan: &ChannelPlan, s: &mut Scratch, m: &impl MView) {
    let n = h.len();
    let nf = n - 1;
    let h0 = h[i];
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
    if out <= 0.0 {
        return;
    }
    // A draining cell (including a newly-wetted lookahead transit cell) keeps
    // its residual wetting film so fast drip heads leave continuous trails.
    let keep = if h0 > 0.0 {
        let res = match plan.const_res {
            Some(r) => r,
            None => m.get_ch(plan, P_RES, i) / h0,
        } * p.res_scale;
        res.min(h0)
    } else if inflow > 0.0 {
        let res = match plan.const_res {
            Some(r) => r,
            None => {
                let mut found = 0.0f32;
                let dir_pos = i > 0 && s.flux[i - 1] > 0.0;
                for d in 1..=MAX_LOOKAHEAD {
                    let u = if dir_pos {
                        if i >= d { Some(i - d) } else { None }
                    } else if i + d < n {
                        Some(i + d)
                    } else {
                        None
                    };
                    if let Some(u) = u
                        && h[u] > 0.0
                    {
                        found = m.get_ch(plan, P_RES, u) / h[u];
                        break;
                    }
                }
                found
            }
        } * p.res_scale;
        res.min(inflow)
    } else {
        0.0
    };
    let avail = (h0 + inflow - keep).max(0.0);
    if out > avail {
        let k = avail / out;
        if i < nf && s.flux[i] > 0.0 {
            s.flux[i] *= k;
        }
        if i > 0 && s.flux[i - 1] < 0.0 {
            s.flux[i - 1] *= k;
        }
    }
}

/// Implicit upwind transport of ONLY the active carried quantities, plus exact
/// thickness update and conservative wet-paper backrun pigment sweeping.
#[allow(clippy::too_many_arguments)]
fn transport_active<M: MView>(
    h: &mut [f32],
    tide: &mut [f32],
    w: &[f32],
    p: &LineParams,
    plan: &ChannelPlan,
    s: &mut Scratch,
    m: &mut M,
    n: usize,
) {
    let nf = n - 1;
    let na = plan.n_active;
    if na == 0 {
        // Single uniform liquid: thickness update alone!
        for i in 0..n {
            let mut nh = h[i];
            if i < nf {
                nh -= s.flux[i];
            }
            if i > 0 {
                nh += s.flux[i - 1];
            }
            h[i] = if nh > 1e-7 { nh } else { 0.0 };
        }
        return;
    }

    s.conc.clear();
    s.conc.resize(n * na, 0.0);
    s.done.clear();
    s.done.resize(n, false);
    let from_left = |f: &[f32], i: usize| i > 0 && f[i - 1] > 0.0;
    let from_right = |f: &[f32], i: usize| i < nf && f[i] < 0.0;

    let solve = |h: &[f32], m: &M, conc: &mut [f32], flux: &[f32], i: usize| {
        let mut vol = h[i];
        let mut fl = 0.0f32;
        let mut fr = 0.0f32;
        if i > 0 && flux[i - 1] > 0.0 {
            fl = flux[i - 1];
            vol += fl;
        }
        if i < nf && flux[i] < 0.0 {
            fr = -flux[i];
            vol += fr;
        }
        let inv = if vol > 1e-9 { 1.0 / vol } else { 0.0 };
        let dst = i * na;
        for ai in 0..na {
            let mut acc = m.get_active(plan, ai, i);
            if fl > 0.0 {
                acc += fl * conc[(i - 1) * na + ai];
            }
            if fr > 0.0 {
                acc += fr * conc[(i + 1) * na + ai];
            }
            conc[dst + ai] = acc * inv;
        }
    };

    for i in 0..n {
        if !from_right(&s.flux, i) {
            solve(h, m, &mut s.conc, &s.flux, i);
            s.done[i] = true;
        }
    }
    for i in (0..n).rev() {
        if !s.done[i] && !from_left(&s.flux, i) {
            solve(h, m, &mut s.conc, &s.flux, i);
            s.done[i] = true;
        }
    }
    for i in 0..n {
        if !s.done[i] {
            solve(h, m, &mut s.conc, &s.flux, i);
        }
    }

    // Update h and active carried channels.
    let ai_f = if plan.do_separate { plan.pos_of[if p.axis == 0 { P_FX } else { P_FY }] } else { usize::MAX };
    let ai_tr = if plan.do_separate { plan.pos_of[P_TRAVEL] } else { usize::MAX };
    for i in 0..n {
        let f_in = if i > 0 { s.flux[i - 1] } else { 0.0 };
        let f_out = if i < nf { s.flux[i] } else { 0.0 };
        let nh = h[i] + f_in - f_out;
        let nh = if nh > 1e-7 { nh } else { 0.0 };
        h[i] = nh;
        let src = i * na;
        for ai in 0..na {
            m.set_active(plan, ai, i, s.conc[src + ai] * nh);
        }
        if nh > 0.0 && ai_f != usize::MAX && ai_tr != usize::MAX {
            let max_d = 4.0 * p.dx;
            let disp = (0.5 * (f_in + f_out) * p.dx / nh).clamp(-max_d, max_d);
            let step_tr = (0.5 * (f_in.abs() + f_out.abs()) * p.dx / nh).min(max_d);
            let cf = (s.conc[src + ai_f] + disp).clamp(-250.0, 250.0);
            let ct = (s.conc[src + ai_tr] + step_tr).clamp(0.0, 400.0);
            m.set_active(plan, ai_f, i, cf * nh);
            m.set_active(plan, ai_tr, i, ct * nh);
        }
    }

    // Wet-paper backrun / piston pigment sweeping: when an expanding drop (clear
    // water or fresh contrasting ink) pushes into an existing wet wash, it sweeps
    // wash pigment ahead of the advancing front and accumulates a crisp crinkled
    // tide line where the wave decelerates. Does NOT fire on an isolated wash
    // spreading into blank clear wet paper. Strictly mass-conserving!
    if p.has_water && plan.pigment_active {
        let mut pig_ch = [usize::MAX; 6];
        let mut n_pig = 0;
        for c in 0..6 {
            let ai = plan.pos_of[P_K + c];
            if ai != usize::MAX {
                pig_ch[n_pig] = ai;
                n_pig += 1;
            }
        }
        if n_pig > 0 {
            s.push_k.clear();
            s.push_k.resize(n * n_pig, 0.0);
            s.push_tot.clear();
            s.push_tot.resize(n, 0.0);
            s.pushes.clear();
            let pig_sum = |i: usize, m: &M| -> f32 {
                let mut tot = 0.0f32;
                for &ai in &pig_ch[..n_pig] {
                    tot += m.get_active(plan, ai, i);
                }
                tot
            };
            for f in 0..nf {
                let fl = s.flux[f];
                if fl.abs() <= 1e-6 {
                    continue;
                }
                if w[f].min(w[f + 1]) <= p.wet_paper {
                    continue;
                }
                let (up, dn, next) =
                    if fl > 0.0 { (f, f + 1, (f + 2 < n).then_some(f + 2)) } else { (f + 1, f, f.checked_sub(1)) };
                let (hu, hd) = (h[up], h[dn]);
                if hu <= 1e-5 || hd <= 1e-5 {
                    continue;
                }
                // Only a liquid that pushes (stands thicker than what it flows into)
                // sweeps pigment ahead of it; the paper's own water film seeping back
                // into a wash leaves the wash smooth.
                if hu <= hd.max(PUSH_MIN) {
                    continue;
                }
                let snap = match plan.const_snap {
                    Some(v) => v,
                    None => (m.get_ch(plan, P_SNAP, up) / hu).clamp(0.0, 1.0),
                };
                if snap > 0.35 {
                    continue;
                }
                let cu = pig_sum(up, m) / hu;
                let cd = pig_sum(dn, m) / hd;
                // Only backrun when the downstream cell ALREADY holds wash pigment
                // (never on a wash border expanding into empty clear water).
                if cd <= 0.12 {
                    continue;
                }
                let f_frac = (fl.abs() / (hd + fl.abs())).clamp(0.0, 0.85);
                if cd > cu + 0.04 {
                    // Case A: clear water or dilute drop invading a pigmented wash ->
                    // sweep wash pigment strongly outward into a pale bloom with a
                    // dark crinkled backrun tide line.
                    let contrast = ((cd - cu) / (cd + 0.08)).clamp(0.0, 1.0);
                    let push = (0.92 * f_frac * contrast).clamp(0.0, 0.78);
                    // Only clearly more dilute liquid leaves a hard tide line; small
                    // ripples in a wash move a little pigment and leave it smooth.
                    let line = smoothstep(0.15, 0.4, contrast);
                    if let Some(nx_i) = next {
                        if h[nx_i] > 1e-5 && w[nx_i] > p.wet_paper {
                            s.pushes.push((dn as u32, nx_i as u32, push));
                            s.push_tot[dn] += push;
                            tide[nx_i] = (tide[nx_i] + line * push * contrast * cd * hd * 8.0).min(4.0);
                        }
                    } else {
                        tide[dn] = (tide[dn] + line * push * contrast * cd * hd * 8.0).min(4.0);
                    }
                } else if cu > 0.12 {
                    // Case B: contrasting ink invading a wet wash (different pigment
                    // composition!) -> push the wash ahead & build a cauliflower tide line.
                    // Uses spectral pigment difference only so same-ink drops and wash
                    // borders never trigger artificial rings.
                    let mut diff = 0.0f32;
                    for &ai in &pig_ch[..n_pig] {
                        let a = m.get_active(plan, ai, up) / (hu * cu + 1e-6);
                        let b = m.get_active(plan, ai, dn) / (hd * cd + 1e-6);
                        diff += (a - b).abs();
                    }
                    let col_contrast = (diff * 0.5).clamp(0.0, 1.0);
                    if col_contrast > 0.22 {
                        let push = (0.72 * f_frac * col_contrast).clamp(0.0, 0.58);
                        if let Some(nx_i) = next {
                            if h[nx_i] > 1e-5 && w[nx_i] > p.wet_paper {
                                s.pushes.push((dn as u32, nx_i as u32, push));
                                s.push_tot[dn] += push;
                                tide[nx_i] = (tide[nx_i] + f_frac * col_contrast * (cu + cd) * hd * 4.5).min(4.0);
                            }
                        } else {
                            tide[dn] = (tide[dn] + f_frac * col_contrast * (cu + cd) * hd * 4.5).min(4.0);
                        }
                    }
                }
            }
            // A cell pushed from both sides gives at most 90% of its pigment, so pushes
            // only move pigment and never create it.
            for &(dn, nx_i, push) in &s.pushes {
                let (dn, nx_i) = (dn as usize, nx_i as usize);
                let scale = (0.9 / s.push_tot[dn].max(0.9)).min(1.0);
                for (pi, &ai) in pig_ch[..n_pig].iter().enumerate() {
                    let amt = m.get_active(plan, ai, dn) * push * scale;
                    s.push_k[dn * n_pig + pi] -= amt;
                    s.push_k[nx_i * n_pig + pi] += amt;
                }
            }
            for i in 0..n {
                for (pi, &ai) in pig_ch[..n_pig].iter().enumerate() {
                    let dv = s.push_k[i * n_pig + pi];
                    if dv != 0.0 {
                        let nv = (m.get_active(plan, ai, i) + dv).max(0.0);
                        m.set_active(plan, ai, i, nv);
                    }
                }
            }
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
        let li = s.liquid(l).unwrap();
        let q = s.palette[li as usize].q;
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
        s.advance(5.0);
        let v1 = s.volume();
        assert!((v1 - v0).abs() / v0 < 0.02, "{v0} {v1}");
        let wet = s.thickness().iter().filter(|&&h| h > H_WET).count();
        assert!(wet > 200, "spread to {wet} cells");
        let h = s.thickness();
        let max = h.iter().cloned().fold(0.0, f32::max);
        assert!(max < 4.0 && max > 0.3, "{max}");
        assert!(h.iter().all(|&v| v >= 0.0));
        // Larger stable steps and lookahead keep the step count modest.
        assert!(s.steps < 400, "too many steps: {}", s.steps);
    }

    #[test]
    fn tilt_moves_liquid_downhill() {
        let mut s = sim(96);
        s.tilt = 1.2;
        let l = Liquid::preset("enamel");
        puddle(&mut s, &l, 48, 20, 5, 3.0);
        s.advance(20.0);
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
                s.advance(3.0);
                s.sync_const_channels();
                (s.h, s.w, s.m, s.tide)
            })
        };
        assert_eq!(run(1), run(5));
    }

    #[test]
    fn watery_and_tilted_runs_do_not_hit_step_cap() {
        let mut wet = sim(96);
        wet.cap = 0.25;
        wet.w.fill(0.25);
        wet.has_water = true;
        puddle(&mut wet, &Liquid::preset("ink"), 48, 48, 5, 1.5);
        wet.advance(5.0);
        assert!((wet.time - 5.0).abs() < 1e-4, "time={}", wet.time);
        assert!(wet.steps < 400, "wet ink took {} steps", wet.steps);

        let mut steep = sim(96);
        steep.tilt = 75.0_f64.to_radians();
        puddle(&mut steep, &Liquid::preset("enamel"), 48, 16, 6, 3.0);
        steep.advance(25.0);
        assert!((steep.time - 25.0).abs() < 1e-4, "time={}", steep.time);
        assert!(steep.steps < 400, "steep enamel took {} steps", steep.steps);
    }

    #[test]
    fn wet_paper_backrun_builds_tide_line() {
        let mut s = sim(80);
        s.cap = 0.25;
        s.w.fill(0.25);
        s.has_water = true;
        let wash = Liquid::preset("watercolor");
        let wli = s.liquid(&wash).unwrap();
        let wq = s.palette[wli as usize].q;
        for y in 16..64 {
            for x in 16..64 {
                s.add_cell(y * s.nx + x, 0.25, &wq);
            }
        }
        puddle(&mut s, &Liquid::preset("water"), 40, 40, 5, 1.2);
        s.advance(3.0);
        let max_tide = s.tide.iter().cloned().fold(0.0f32, f32::max);
        assert!(max_tide > 0.1, "expected backrun tide line, got max_tide={max_tide}");
    }

    #[test]
    fn emergent_drip_gathers_thicker_head_than_trail() {
        let mut s = sim(96);
        s.tilt = std::f64::consts::FRAC_PI_2;
        let l = Liquid::preset("enamel");
        let li = s.liquid(&l).unwrap();
        let q = s.palette[li as usize].q;
        // Deposit a smooth band with a thicker central bulge (no surface-noise pinning).
        for y in 10..20 {
            for x in 20..76 {
                let bulge = 1.0 + 0.6 * (-((x as f32 - 48.0) / 10.0).powi(2)).exp();
                s.add_cell(y * s.nx + x, 1.4 * bulge, &q);
            }
        }
        s.advance(20.0);
        // Inspect the central drip column below the band.
        let col: Vec<(usize, f32)> = (24..s.ny).map(|y| (y, s.h[y * s.nx + 48])).filter(|&(_, h)| h > H_WET).collect();
        assert!(col.len() >= 10, "expected a long drip from the thick bulge, len={}", col.len());
        let tip_y = col.last().unwrap().0;
        let head_h = col.iter().filter(|&&(y, _)| y + 4 >= tip_y).map(|&(_, h)| h).fold(0.0f32, f32::max);
        let mid_y = 24 + (tip_y - 24) / 2;
        let trail_h = s.h[mid_y * s.nx + 48];
        assert!(head_h > trail_h * 1.15, "drip head ({head_h}) should be thicker than trail ({trail_h})");
    }

    /// Total thickness and total pigment (liquid plus stain), in grid units.
    fn totals(s: &mut Sim) -> (f64, f64) {
        s.sync_const_channels();
        let h: f64 = s.h.iter().map(|&v| v as f64).sum();
        let mut pig = s.stain.iter().map(|&v| v as f64).sum::<f64>();
        for y in 0..s.ny {
            for c in 0..6 {
                for x in 0..s.nx {
                    pig += s.m[s.m_idx(x, y, P_K + c)] as f64;
                }
            }
        }
        (h, pig)
    }

    #[test]
    fn flux_limiter_never_creates_liquid() {
        // A fast column next to slow ones on a vertical sheet flowing sideways: the
        // limiter must spend each inflow only after its donor was limited.
        let mut s = Sim::new(Rect::new(0.0, 0.0, 3.0, 2.0), 0.1, 25.4, 1);
        s.roughness = 0.0;
        s.tilt = std::f64::consts::FRAC_PI_2;
        s.direction = std::f64::consts::PI;
        let fast = Liquid { viscosity: 0.0005, wetting: 1.0, ..Liquid::preset("water") };
        let slow = Liquid { viscosity: 0.01, wetting: 0.1, ..Liquid::preset("water") };
        let (a, b) = (s.liquid(&fast).unwrap(), s.liquid(&slow).unwrap());
        let (qa, qb) = (s.palette[a as usize].q, s.palette[b as usize].q);
        for y in 0..s.ny {
            s.add_cell(y * s.nx, 10.0, &qa);
            s.add_cell(y * s.nx + 1, 10.0, &qb);
            s.add_cell(y * s.nx + 2, 10.0, &qb);
        }
        let (h0, _) = totals(&mut s);
        for _ in 0..6 {
            s.step(0.02);
            let (h1, _) = totals(&mut s);
            assert!(h1 <= h0 * (1.0 + 1e-5), "liquid created: {h0} -> {h1}");
            assert!(s.h.iter().all(|&v| v >= 0.0));
        }
    }

    #[test]
    fn steep_relief_does_not_create_liquid() {
        let mut s = Sim::new(Rect::new(0.0, 0.0, 20.0, 20.0), 2.0, 0.254, 1);
        for j in 0..s.ny {
            for i in 0..s.nx {
                s.ground[j * s.nx + i] = 80.0 * i as f32 / s.nx as f32;
            }
        }
        let li = s.liquid(&Liquid::preset("water")).unwrap();
        let q = s.palette[li as usize].q;
        for k in 0..s.nx * s.ny {
            s.add_cell(k, 1.0, &q);
        }
        let (h0, _) = totals(&mut s);
        s.step(0.02);
        let (h1, _) = totals(&mut s);
        assert!(h1 <= h0 * (1.0 + 1e-5), "{h0} -> {h1}");
    }

    #[test]
    fn volume_and_pigment_are_conserved_through_runs_tilts_and_mixing() {
        let mut s = sim(96);
        s.roughness = 0.2;
        let red = Liquid { color: doodla_core::Color::rgb(0.8, 0.1, 0.1), ..Liquid::preset("acrylic") };
        let blue = Liquid { color: doodla_core::Color::rgb(0.1, 0.2, 0.8), ..Liquid::preset("ink") };
        puddle(&mut s, &red, 40, 30, 8, 2.5);
        puddle(&mut s, &blue, 52, 34, 7, 1.5);
        let (h0, p0) = totals(&mut s);
        let cells = (s.nx * s.ny) as f64;
        let evap_bound = |t: f64| EVAPORATION as f64 * t * cells;
        let mut t = 0.0;
        for (tilt, dir, dt) in [(0.0, 0.0, 1.0), (1.2, 1.0, 3.0), (0.6, 3.0, 2.0), (1.5, 1.57, 4.0)] {
            s.tilt = tilt;
            s.direction = dir;
            s.advance(dt);
            t += dt;
            let (h1, p1) = totals(&mut s);
            assert!(h1 <= h0 * (1.0 + 1e-4) && h1 >= h0 - evap_bound(t) - 1e-3 * h0, "volume {h0} -> {h1}");
            assert!((p1 - p0).abs() <= 2e-3 * p0, "pigment {p0} -> {p1}");
        }
    }

    #[test]
    fn absorbed_and_evaporated_liquid_is_all_that_leaves() {
        let mut s = sim(64);
        s.absorb.fill(0.8);
        s.has_absorb = true;
        s.cap = 0.25;
        let ink = Liquid::preset("ink");
        puddle(&mut s, &ink, 32, 32, 9, 0.8);
        let (h0, p0) = totals(&mut s);
        s.advance(6.0);
        let (h1, p1) = totals(&mut s);
        let w1: f64 = s.w.iter().map(|&v| v as f64).sum();
        let lost = h0 - h1 - w1;
        assert!(lost >= -1e-3 * h0 && lost <= EVAPORATION as f64 * 6.0 * (s.nx * s.ny) as f64, "{h0} {h1} {w1}");
        assert!((p1 - p0).abs() <= 2e-3 * p0, "pigment {p0} -> {p1}");
    }

    fn split_state(splits: &[f64]) -> Sim {
        let mut s = sim(80);
        s.tilt = 0.56;
        puddle(&mut s, &Liquid::preset("ink"), 40, 30, 8, 1.5);
        puddle(&mut s, &Liquid::preset("acrylic"), 30, 40, 6, 2.0);
        for &t in splits {
            s.advance(t);
        }
        s.view().into_owned()
    }

    #[test]
    fn the_state_after_a_time_does_not_depend_on_how_it_was_split() {
        let whole = split_state(&[2.0]);
        for splits in [vec![1.0, 1.0], vec![0.5, 1.5], vec![0.3, 0.7, 0.25, 0.75], vec![1.0 / 24.0; 48]] {
            let parts = split_state(&splits);
            assert_eq!(whole.h, parts.h, "split {splits:?}");
            assert_eq!(whole.m, parts.m, "split {splits:?}");
        }
    }

    #[test]
    fn a_pour_in_progress_composes_like_a_run() {
        let make = |splits: &[f64]| {
            let mut s = sim(80);
            let a = s.liquid(&Liquid::preset("acrylic")).unwrap();
            let b = s
                .liquid(&Liquid { color: doodla_core::Color::rgb(0.9, 0.8, 0.2), ..Liquid::preset("acrylic") })
                .unwrap();
            let mut rng = doodla_core::rng::Rng::new(3, 1);
            s.pour(&[[30.0, 30.0], [50.0, 45.0]], 6.0, 0.3, 2.0, &[a, b], 3, &mut rng);
            for &t in splits {
                s.advance(t);
            }
            s.view().into_owned()
        };
        let whole = make(&[3.0]);
        let parts = make(&[0.125; 24]);
        assert_eq!(whole.h, parts.h);
        // Everything poured lands.
        let poured = 0.3 * 1000.0;
        let v = whole.volume();
        assert!((v - poured).abs() < 0.01 * poured, "{v} of {poured}");
    }

    #[test]
    fn a_clear_pour_pushes_paint_aside_instead_of_erasing_it() {
        let mut s = sim(80);
        let red = Liquid { color: doodla_core::Color::rgb(0.9, 0.1, 0.1), ..Liquid::preset("acrylic") };
        let li = s.liquid(&red).unwrap();
        let q = s.palette[li as usize].q;
        for y in 30..50 {
            for x in 30..50 {
                s.add_cell(y * s.nx + x, 1.0, &q);
            }
        }
        let (_, p0) = totals(&mut s);
        let water = s.liquid(&Liquid::preset("water")).unwrap();
        let mut rng = doodla_core::rng::Rng::new(1, 1);
        s.pour(&[[40.0, 40.0]], 12.0, 0.1, 0.02, &[water], 1, &mut rng);
        s.advance(0.02);
        let (_, p1) = totals(&mut s);
        assert!((p1 - p0).abs() < 1e-3 * p0, "pigment {p0} -> {p1}");
    }

    #[test]
    fn long_runs_and_pours_are_fine() {
        let mut s = sim(40);
        puddle(&mut s, &Liquid::preset("ink"), 20, 20, 5, 1.0);
        s.advance(101.0);
        let li = s.liquid(&Liquid::preset("acrylic")).unwrap();
        let mut rng = doodla_core::rng::Rng::new(1, 1);
        s.pour(&[[20.0, 20.0]], 6.0, 1.0, 101.0, &[li], 1, &mut rng);
        s.advance(101.0);
        assert!((s.time - 202.0).abs() < 1e-9);
        assert!(s.h.iter().all(|v| v.is_finite()));
    }

    #[test]
    fn new_liquids_never_change_the_slot_of_existing_ones() {
        let mut s = sim(20);
        let mut slots = Vec::new();
        for i in 0..12 {
            let l = Liquid { color: doodla_core::Color::rgb(i as f32 / 12.0, 0.3, 0.5), ..Liquid::preset("acrylic") };
            let li = s.liquid(&l).unwrap();
            slots.push(s.palette[li as usize].slot);
            let first = s.slot_q();
            for (k, e) in s.palette.iter().enumerate().take(SLOTS) {
                assert_eq!(first[e.slot].unwrap(), s.palette[k].q, "slot {k} changed");
            }
        }
        assert_eq!(&slots[..SLOTS], &(0..SLOTS).collect::<Vec<_>>()[..]);
    }

    #[test]
    fn elongated_deposits_lie_along_their_angle_on_the_grid_and_as_dots() {
        for r in [4.9, 5.1, 12.0] {
            let mut s = Sim::new(Rect::new(0.0, 0.0, 80.0, 80.0), 2.0, 0.5, 1);
            let li = s.liquid(&Liquid::preset("ink")).unwrap();
            s.deposit(40.0, 40.0, r, 2.0, 0.0, 1.0, li);
            if let Some(d) = s.dots.first() {
                assert_eq!(d.angle, 0.0);
                continue;
            }
            let (mut sx, mut sy, mut sw) = (0.0, 0.0, 0.0);
            for j in 0..s.ny {
                for i in 0..s.nx {
                    let v = s.h[j * s.nx + i] as f64;
                    let (x, y) = s.cell_center(i, j);
                    sx += v * (x - 40.0).powi(2);
                    sy += v * (y - 40.0).powi(2);
                    sw += v;
                }
            }
            assert!(sx / sw > 2.0 * sy / sw, "r={r}: long axis should be horizontal");
        }
    }
}
