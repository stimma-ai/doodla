//! Ways to put liquid on the sheet: drops, flung splatter, pours along a path,
//! brush strokes, and filled regions.
//!
//! Every addition works in document units and millimeters, never pixels, so a
//! preview and a final render get the same liquid. Droplets smaller than about a
//! grid cell are kept as exact shapes ([`Dot`]) and drawn at full resolution.

use crate::liquid::NP;
use crate::sim::{Dot, Sim, TICKS};
use doodla_core::Field;
use doodla_core::noise::Noise;
use doodla_core::rng::Rng;
use std::f64::consts::TAU;

/// Droplets narrower than this many cells are kept as shapes.
const DOT_CELLS: f64 = 2.5;

/// A path with arc length, in document units.
#[derive(Clone, Debug)]
pub struct Polyline {
    pts: Vec<[f64; 2]>,
    acc: Vec<f64>,
}

impl Polyline {
    /// Builds a polyline (duplicate points removed).
    pub fn new(points: &[[f64; 2]]) -> Self {
        let mut pts: Vec<[f64; 2]> = Vec::with_capacity(points.len());
        for p in points {
            if pts.last().is_none_or(|q| (q[0] - p[0]).hypot(q[1] - p[1]) > 1e-9) {
                pts.push(*p);
            }
        }
        let mut acc = vec![0.0];
        for w in pts.windows(2) {
            acc.push(acc.last().unwrap() + (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]));
        }
        Self { pts, acc }
    }

    /// Total length.
    pub fn length(&self) -> f64 {
        *self.acc.last().unwrap_or(&0.0)
    }

    /// Point and unit direction at arc length `s`.
    pub fn at(&self, s: f64) -> ([f64; 2], [f64; 2]) {
        if self.pts.len() < 2 {
            return (self.pts.first().copied().unwrap_or([0.0, 0.0]), [1.0, 0.0]);
        }
        let s = s.clamp(0.0, self.length());
        let i = self.acc.partition_point(|&a| a <= s).clamp(1, self.pts.len() - 1);
        let (a, b) = (self.pts[i - 1], self.pts[i]);
        let seg = self.acc[i] - self.acc[i - 1];
        let t = if seg > 0.0 { (s - self.acc[i - 1]) / seg } else { 0.0 };
        let d = [(b[0] - a[0]) / seg.max(1e-12), (b[1] - a[1]) / seg.max(1e-12)];
        ([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], d)
    }

    /// Distance from `(x, y)` to the path, the arc length of the closest point and
    /// the side (positive to the left of travel).
    pub fn closest(&self, x: f64, y: f64) -> (f64, f64, f64) {
        if self.pts.len() < 2 {
            let p = self.pts.first().copied().unwrap_or([0.0, 0.0]);
            return ((x - p[0]).hypot(y - p[1]), 0.0, 0.0);
        }
        let mut best = (f64::MAX, 0.0, 0.0);
        for i in 1..self.pts.len() {
            let (a, b) = (self.pts[i - 1], self.pts[i]);
            let (vx, vy) = (b[0] - a[0], b[1] - a[1]);
            let l2 = vx * vx + vy * vy;
            let t = (((x - a[0]) * vx + (y - a[1]) * vy) / l2.max(1e-12)).clamp(0.0, 1.0);
            let (px, py) = (a[0] + vx * t, a[1] + vy * t);
            let d = (x - px).hypot(y - py);
            if d < best.0 {
                let side = vx * (y - a[1]) - vy * (x - a[0]);
                best = (d, self.acc[i - 1] + t * l2.sqrt(), side.signum());
            }
        }
        best
    }

    /// Bounding box `(x0, y0, x1, y1)`.
    pub fn bounds(&self) -> (f64, f64, f64, f64) {
        self.pts.iter().fold((f64::MAX, f64::MAX, f64::MIN, f64::MIN), |b, p| {
            (b.0.min(p[0]), b.1.min(p[1]), b.2.max(p[0]), b.3.max(p[1]))
        })
    }
}

impl Sim {
    /// A fresh random stream for the next addition.
    pub fn next_rng(&mut self, seed: Option<u64>) -> Rng {
        self.adds += 1;
        Rng::new(seed.unwrap_or(self.seed) ^ 0x51ab_c3d7, self.adds)
    }

    /// Deposits a dome of liquid: an ellipse `r` document units across its long
    /// axis (`elong` times longer than wide, along `angle`), `h0` mm thick at the
    /// center. Small ones become [`Dot`]s.
    pub fn deposit(&mut self, x: f64, y: f64, r: f64, elong: f64, angle: f64, h0: f32, liquid: u16) {
        if r <= 0.0 || h0 <= 0.0 {
            return;
        }
        let elong = elong.max(1.0);
        let minor = r / elong;
        if minor < DOT_CELLS * 0.5 * self.cell {
            self.dots.push(Dot { x, y, r, elong, angle, h0, liquid, wet: 1.0 });
            return;
        }
        let q = self.palette[liquid as usize].q;
        let (sa, ca) = angle.sin_cos();
        let (gx, gy) = self.to_grid(x, y);
        let rc = r / self.cell + 1.5;
        let (i0, i1) = ((gx - rc).floor().max(0.0) as usize, ((gx + rc).ceil() as usize + 1).min(self.nx));
        let (j0, j1) = ((gy - rc).floor().max(0.0) as usize, ((gy + rc).ceil() as usize + 1).min(self.ny));
        let cell = self.cell;
        // 4x4 sub-cell quadrature near the rim gives exact sub-cell circularity even
        // for small beads only a few grid cells across.
        const SUB: [f64; 4] = [-0.375, -0.125, 0.125, 0.375];
        let rim_margin = 1.6 * cell / minor;
        for j in j0..j1 {
            for i in i0..i1 {
                let (cx, cy) = self.cell_center(i, j);
                let (dx, dy) = (cx - x, cy - y);
                let u = (dx * ca + dy * sa) / r;
                let v = (-dx * sa + dy * ca) / minor;
                let q2 = u * u + v * v;
                let rq = q2.sqrt();
                if rq > 1.0 + rim_margin {
                    continue;
                }
                if rq < (1.0 - rim_margin).max(0.0) {
                    self.add_cell(j * self.nx + i, h0 * (1.0 - q2) as f32, &q);
                } else {
                    let mut acc = 0.0f64;
                    for &sy in &SUB {
                        for &sx in &SUB {
                            let sdx = dx + sx * cell;
                            let sdy = dy + sy * cell;
                            let su = (sdx * ca + sdy * sa) / r;
                            let sv = (-sdx * sa + sdy * ca) / minor;
                            let sq2 = su * su + sv * sv;
                            if sq2 < 1.0 {
                                acc += 1.0 - sq2;
                            }
                        }
                    }
                    if acc > 0.0 {
                        self.add_cell(j * self.nx + i, h0 * (acc / 16.0) as f32, &q);
                    }
                }
            }
        }
    }

    /// One drop `size` document units across where it lands.
    pub fn drop_at(&mut self, x: f64, y: f64, size: f64, liquid: u16) {
        let r = 0.5 * size;
        let h0 = self.palette[liquid as usize].liquid.cap_height(r * self.mm) as f32;
        self.deposit(x, y, r, 1.0, 0.0, h0, liquid);
    }

    /// Flung paint: a body where it hits, rim fingers ending in beads, satellite
    /// droplets that elongate into streaks further out. `size` is the reach
    /// (diameter) in document units, `energy` 0..1, `angle` the direction of throw
    /// (`None`: straight down onto the sheet), `spread` the fan half-angle.
    #[allow(clippy::too_many_arguments)]
    pub fn splatter(
        &mut self,
        x: f64,
        y: f64,
        size: f64,
        energy: f64,
        angle: Option<f64>,
        spread: f64,
        amount: f64,
        liquid: u16,
        rng: &mut Rng,
    ) {
        if size <= 0.0 || amount <= 0.0 {
            return;
        }
        let e = energy.clamp(0.0, 1.0);
        let reach = 0.5 * size;
        let core = reach * (0.13 + 0.12 * (1.0 - e)) * amount.sqrt().clamp(0.3, 2.0);
        let l = self.palette[liquid as usize].liquid;
        let mm = self.mm;
        let cap = |r: f64| l.cap_height(r * mm) as f32;
        let (dirx, diry) = angle.map_or((0.0, 0.0), |a| (a.cos(), a.sin()));
        let pick_angle = |rng: &mut Rng, wide: f64| match angle {
            Some(a) => a + rng.normal() * spread * wide,
            None => rng.range(0.0, TAU),
        };
        // The body: a few overlapping domes, pushed along the throw.
        let n_core = 3 + (4.0 * e) as usize;
        for _ in 0..n_core {
            let a = rng.range(0.0, TAU);
            let d = core * 0.35 * rng.f64().sqrt();
            let push = core * 0.5 * rng.f64();
            let (cx, cy) = (x + d * a.cos() + push * dirx, y + d * a.sin() + push * diry);
            let r = core * rng.range(0.45, 0.8);
            let el = if angle.is_some() { 1.0 + 0.6 * e * rng.f64() } else { 1.0 + 0.15 * rng.f64() };
            let ang = angle.unwrap_or(a);
            self.deposit(cx, cy, r * el.sqrt(), el, ang, cap(r) * 0.9, liquid);
        }
        // Fingers from the rim, ending in a bead.
        let n_f = (5.0 + 22.0 * e * amount.sqrt().min(1.5)) as usize;
        for _ in 0..n_f {
            let phi = pick_angle(rng, 0.7);
            let (c, s) = (phi.cos(), phi.sin());
            let len = core * (0.25 + 2.0 * e * rng.f64().powf(1.4));
            let w0 = core * rng.range(0.08, 0.2);
            let start = core * rng.range(0.55, 0.8);
            let steps = ((len / (0.6 * w0)).ceil() as usize).clamp(2, 60);
            // The finger wanders a little and swells and pinches along its way.
            let (mut px, mut py) = (x + start * c, y + start * s);
            let mut dir = phi;
            let bend = rng.normal() * 0.25;
            let ds = len / steps as f64;
            for k in 0..=steps {
                let t = k as f64 / steps as f64;
                let pinch = 1.0 + 0.25 * (t * 9.0 + bend * 7.0).sin();
                let rr = w0 * (1.0 - 0.6 * t) * pinch;
                self.deposit(px, py, rr * 1.3, 1.6, dir, cap(rr) * 0.8, liquid);
                dir += bend * ds / len.max(1e-9) + rng.normal() * 0.06;
                px += ds * dir.cos();
                py += ds * dir.sin();
            }
            if rng.f64() < 0.75 {
                let gap = if rng.f64() < 0.4 { w0 * rng.range(1.0, 3.0) } else { 0.0 };
                let d = gap + w0 * 0.6;
                let rb = w0 * rng.range(0.8, 1.5);
                self.deposit(px + d * dir.cos(), py + d * dir.sin(), rb, 1.0 + 0.3 * e, dir, cap(rb), liquid);
            }
        }
        // Satellites: many small droplets, elongated into streaks the further and
        // faster they fly, with a thin tail pointing back at the impact.
        let n_s = ((20.0 + 280.0 * e) * amount.clamp(0.2, 3.0)) as usize;
        for _ in 0..n_s {
            let phi = pick_angle(rng, 1.0);
            let u = rng.f64();
            let dist = core * 1.05 + (reach - core).max(0.0) * u.powf(1.7 - 0.9 * e);
            let rel = (dist / reach).min(1.0);
            let r0 = core * 0.16 * rng.f64().powf(2.6) * (1.0 - 0.55 * rel) + (0.06 / mm).min(0.02 * reach);
            let el = 1.0 + 4.0 * e * rel * rel * rng.f64();
            let (c, s) = (phi.cos(), phi.sin());
            let (cx, cy) = (x + dist * c, y + dist * s);
            self.deposit(cx, cy, r0 * el.sqrt(), el, phi, cap(r0) * rng.range(0.6, 1.0) as f32, liquid);
            if el > 2.2 {
                let n_t = 2 + (el as usize).min(4);
                for k in 1..=n_t {
                    let back = r0 * el.sqrt() * (0.9 + 0.9 * k as f64);
                    let rt = r0 * 0.35 * (1.0 - k as f64 / (n_t + 1) as f64);
                    self.deposit(cx - back * c, cy - back * s, rt * 1.5, 2.5, phi, cap(rt), liquid);
                }
            }
        }
    }

    /// A stroke of a loaded brush: ridged by the bristles, thinning as the brush
    /// unloads, breaking up where it runs dry.
    pub fn brush(&mut self, points: &[[f64; 2]], size: f64, load: f64, liquid: u16, rng: &mut Rng) {
        let path = Polyline::new(points);
        let len = path.length();
        if len <= 0.0 || size <= 0.0 {
            return;
        }
        let q = self.palette[liquid as usize].q;
        let l = self.palette[liquid as usize].liquid;
        let half = 0.5 * size;
        let mm = self.mm;
        // A loaded brush lays about a third of a millimeter of paint and runs out
        // over a distance proportional to its load.
        let h_full = (0.12 + 0.45 * load) * (0.6 + 0.4 * (l.viscosity / 0.5).clamp(0.0, 1.5));
        let reach = (12.0 + 110.0 * load * load) / mm;
        let n = Noise::new(rng.next_u64());
        let (bx0, by0, bx1, by1) = path.bounds();
        let (gx0, gy0) = self.to_grid(bx0 - half, by0 - half);
        let (gx1, gy1) = self.to_grid(bx1 + half, by1 + half);
        let (i0, i1) = (gx0.floor().max(0.0) as usize, (gx1.ceil() as usize + 1).min(self.nx));
        let (j0, j1) = (gy0.floor().max(0.0) as usize, (gy1.ceil() as usize + 1).min(self.ny));
        let bristle = 1.2 / mm;
        for j in j0..j1 {
            for i in i0..i1 {
                let (x, y) = self.cell_center(i, j);
                let (d, s, side) = path.closest(x, y);
                if d >= half {
                    continue;
                }
                let u = side * d / half; // -1..1 across
                let across = (1.0 - u.powi(6)).max(0.0);
                let ridges = 0.45 + 1.1 * (0.5 + 0.5 * n.gradient2(u * half / bristle, s / (10.0 * bristle)) as f64);
                let deplete = (-s / reach).exp();
                // Dry brush: the bristles skip once the load runs low.
                let skip = n.gradient2(u * half / bristle + 31.0, s / (3.0 * bristle)) as f64 * 0.5 + 0.5;
                let dry = ((deplete - 0.35 * skip) / 0.15).clamp(0.0, 1.0);
                // Touch-down and lift-off.
                let ends = ((s / (0.6 * half)).min((len - s) / (0.3 * half))).clamp(0.0, 1.0);
                let h = h_full * across * ridges * deplete * dry * (0.5 + 0.5 * ends);
                if h > 0.0 {
                    self.add_cell(j * self.nx + i, h as f32, &q);
                }
            }
        }
    }

    /// Wets the paper within `r` document units of `(x, y)` to `wet` (0..1 of what it
    /// holds, fading over the outer third), with a sheen of `film` mm of `water`
    /// standing on it, as a brush of clean water would.
    pub fn wet_patch(&mut self, x: f64, y: f64, r: f64, wet: f32, film: f32, water: u16) {
        if r <= 0.0 || wet <= 0.0 {
            return;
        }
        let q = self.palette[water as usize].q;
        let (gx, gy) = self.to_grid(x, y);
        let rc = r / self.cell + 1.0;
        let span = |c: f64, n: usize| {
            ((c - rc).floor().clamp(0.0, n as f64) as usize, ((c + rc).ceil() + 1.0).clamp(0.0, n as f64) as usize)
        };
        let ((i0, i1), (j0, j1)) = (span(gx, self.nx), span(gy, self.ny));
        for j in j0..j1 {
            for i in i0..i1 {
                let (cx, cy) = self.cell_center(i, j);
                let d = (cx - x).hypot(cy - y) / r;
                if d >= 1.0 {
                    continue;
                }
                let t = ((1.0 - d) / 0.33).clamp(0.0, 1.0) as f32;
                let wv = wet * t * t * (3.0 - 2.0 * t);
                let k = j * self.nx + i;
                let target = wv * self.cap;
                if target > self.w[k] {
                    self.w[k] = target;
                    self.has_water = true;
                }
                let stand = film * wv - self.h[k];
                if stand > 0.0 {
                    self.add_cell(k, stand, &q);
                }
            }
        }
    }

    /// Fills cells by a coverage function `cov(i, j)` (0..1) with `depth` mm.
    pub fn fill_with(&mut self, depth: f64, liquid: u16, cov: impl Fn(usize, usize) -> f32) {
        let q = self.palette[liquid as usize].q;
        for j in 0..self.ny {
            for i in 0..self.nx {
                let c = cov(i, j).clamp(0.0, 1.0);
                if c > 0.0 {
                    self.add_cell(j * self.nx + i, c * depth as f32, &q);
                }
            }
        }
    }

    /// Fills by a field (0..1) with `depth` mm.
    pub fn fill_field(&mut self, field: &Field, depth: f64, liquid: u16) {
        let (nx, cell, ox, oy) = (self.nx, self.cell, self.origin.0, self.origin.1);
        let vals: Vec<f32> = (0..self.ny * nx)
            .map(|k| field.sample(ox + ((k % nx) as f64 + 0.5) * cell, oy + ((k / nx) as f64 + 0.5) * cell))
            .collect();
        self.fill_with(depth, liquid, |i, j| vals[j * nx + i]);
    }

    /// Starts pouring `ml` milliliters along `points` (or at one point) over
    /// `duration` seconds from the current time, in a stream `width` document units
    /// wide. The liquid lands while the sheet runs ([`Sim::advance`]). `liquids` cycle
    /// `cycles` times through the pour, like a cup filled with layers of color.
    #[allow(clippy::too_many_arguments)]
    pub fn pour(
        &mut self,
        points: &[[f64; 2]],
        width: f64,
        ml: f64,
        duration: f64,
        liquids: &[u16],
        cycles: usize,
        rng: &mut Rng,
    ) {
        if liquids.is_empty() || ml <= 0.0 || points.is_empty() {
            return;
        }
        self.settle();
        let path = Polyline::new(points);
        let len = ((duration.max(1e-3) * TICKS).round() as u64).max(1);
        let duration = len as f64 / TICKS;
        // The cup's layers: each color pours for a jittered share of each cycle.
        let cycles = cycles.max(1);
        let mut schedule: Vec<(f64, u16)> = Vec::with_capacity(cycles * liquids.len());
        let mut t = 0.0;
        let per = duration / cycles as f64;
        for _ in 0..cycles {
            let w: Vec<f64> = liquids.iter().map(|_| rng.range(0.55, 1.45)).collect();
            let tot: f64 = w.iter().sum();
            for (k, &l) in liquids.iter().enumerate() {
                t += per * w[k] / tot;
                schedule.push((t, l));
            }
        }
        if let Some(last) = schedule.last_mut() {
            last.0 = duration;
        }
        // Keep steps fine enough to resolve each color layer cleanly without ripples.
        let n_layers = schedule.len() as f64;
        self.streams.push(Stream {
            path,
            sigma: (0.5 * width).max(self.cell),
            vol: ml * 1000.0,
            start: self.clock,
            len,
            schedule,
            wobble: Noise::new(rng.next_u64()),
            dt_cap: (0.45 * duration / n_layers).clamp(0.02, 0.08),
        });
    }
}

/// A pour in progress: liquid landing along a path at a steady rate.
#[derive(Clone, Debug)]
pub struct Stream {
    path: Polyline,
    /// Half-width of the stream where it lands, document units.
    sigma: f64,
    /// Volume poured over the whole stream, mm^3.
    vol: f64,
    /// Clock tick the pour starts at.
    start: u64,
    /// Ticks it lasts.
    len: u64,
    /// Seconds from the start at which each layer of the cup ends, and its liquid.
    schedule: Vec<(f64, u16)>,
    wobble: Noise,
    /// Longest step while it pours, seconds.
    pub dt_cap: f64,
}

/// Longest piece of a pour landed at one point, seconds.
const LAND_PIECE: f64 = 0.01;
/// How long the stream takes to push aside what is under it, seconds.
const PUSH_TIME: f64 = 0.03;

impl Stream {
    /// Clock tick the pour ends at.
    pub fn end(&self) -> u64 {
        self.start + self.len
    }

    /// Whether liquid is landing at clock tick `t`.
    pub fn active_at(&self, t: u64) -> bool {
        t >= self.start && t < self.end()
    }

    /// Lands the liquid poured between clock ticks `t0` and `t1`: each layer of the cup
    /// in its own share, at the point the stream reached halfway through that share.
    pub fn inject(&self, sim: &mut Sim, t0: u64, t1: u64) {
        let (a, b) = (t0.max(self.start), t1.min(self.end()));
        if a >= b {
            return;
        }
        let (sa, sb) = ((a - self.start) as f64 / TICKS, (b - self.start) as f64 / TICKS);
        let mut lo_seg = 0.0;
        for &(hi_seg, liquid) in &self.schedule {
            let (lo, hi) = (sa.max(lo_seg), sb.min(hi_seg));
            if hi > lo {
                // Land in short pieces so the stream sweeps smoothly along its path
                // instead of jumping once per step.
                let pieces = ((hi - lo) / LAND_PIECE).ceil().clamp(1.0, 64.0) as usize;
                for k in 0..pieces {
                    let a = lo + (hi - lo) * k as f64 / pieces as f64;
                    let b = lo + (hi - lo) * (k + 1) as f64 / pieces as f64;
                    self.land(sim, a, b, liquid);
                }
            }
            lo_seg = hi_seg;
            if lo_seg >= sb {
                break;
            }
        }
    }

    /// Lands liquid `liquid` poured from `lo` to `hi` seconds into the pour.
    fn land(&self, sim: &mut Sim, lo: f64, hi: f64, liquid: u16) {
        let duration = self.len as f64 / TICKS;
        let tm = 0.5 * (lo + hi);
        let q = sim.palette[liquid as usize].q;
        let (p, _) = self.path.at(self.path.length() * tm / duration);
        let sigma = self.sigma;
        let wob = 0.35 * sigma;
        let (x, y) = (
            p[0] + wob * self.wobble.gradient2(tm * 0.9, 0.0) as f64,
            p[1] + wob * self.wobble.gradient2(0.0, tm * 0.9) as f64,
        );
        let v = self.vol * (hi - lo) / duration;
        let dx2 = sim.dx() * sim.dx();
        let (gx, gy) = sim.to_grid(x, y);
        let rc = 2.0 * sigma / sim.cell + 1.0;
        let clip = |lo: f64, hi: f64, n: usize| -> (usize, usize) {
            let a = lo.floor().clamp(0.0, n as f64) as usize;
            let b = (hi.ceil() + 1.0).clamp(0.0, n as f64) as usize;
            (a, b.max(a))
        };
        let (i0, i1) = clip(gx - rc, gx + rc, sim.nx);
        let (j0, j1) = clip(gy - rc, gy + rc, sim.ny);
        if i0 >= i1 || j0 >= j1 {
            // The stream lands off the sheet.
            return;
        }
        let (ox, oy, cell) = (sim.origin.0, sim.origin.1, sim.cell);
        let weight = |i: usize, j: usize| {
            let (cx, cy) = (ox + (i as f64 + 0.5) * cell, oy + (j as f64 + 0.5) * cell);
            let r2 = ((cx - x).powi(2) + (cy - y).powi(2)) / (sigma * sigma);
            if r2 < 4.0 { (1.0 - r2 / 4.0).powi(2) } else { 0.0 }
        };
        let (mut sum, mut rim) = (0.0, 0.0);
        for j in j0..j1 {
            for i in i0..i1 {
                let w = weight(i, j);
                sum += w;
                if w > 0.0 && w <= 0.4 {
                    rim += w;
                }
            }
        }
        if sum <= 0.0 {
            return;
        }
        // The stream pushes what is under it aside: liquid in the core of the impact
        // moves out to the rim, which keeps the cup's layers apart as rings.
        if rim > 0.0 {
            let push = 1.0 - (-(hi - lo) / PUSH_TIME).exp();
            let nx = sim.nx;
            let mut moved_h = 0.0f64;
            let mut moved_m = [0.0f64; NP];
            for j in j0..j1 {
                for i in i0..i1 {
                    let w = weight(i, j);
                    if w <= 0.4 {
                        continue;
                    }
                    let f = (((w - 0.4) / 0.4).min(1.0) * push) as f32;
                    let k = j * nx + i;
                    if sim.h[k] <= 0.0 || f <= 0.0 {
                        continue;
                    }
                    let dh = sim.h[k] * f;
                    sim.h[k] -= dh;
                    moved_h += dh as f64;
                    for (c, mm) in moved_m.iter_mut().enumerate() {
                        let idx = sim.m_idx(i, j, c);
                        let dm = sim.m[idx] * f;
                        sim.m[idx] -= dm;
                        *mm += dm as f64;
                    }
                }
            }
            if moved_h > 0.0 {
                for j in j0..j1 {
                    for i in i0..i1 {
                        let w = weight(i, j);
                        if w <= 0.0 || w > 0.4 {
                            continue;
                        }
                        let share = w / rim;
                        sim.h[j * nx + i] += (moved_h * share) as f32;
                        for (c, mm) in moved_m.iter().enumerate() {
                            let idx = sim.m_idx(i, j, c);
                            sim.m[idx] += (mm * share) as f32;
                        }
                    }
                }
            }
        }
        for j in j0..j1 {
            for i in i0..i1 {
                let w = weight(i, j);
                if w > 0.0 {
                    sim.add_cell(j * sim.nx + i, (v * w / sum / dx2) as f32, &q);
                }
            }
        }
    }
}

/// Points of a single drop or a list of drops: `x` and `y` numbers or equal-length
/// lists.
pub fn spots(x: &[f64], y: &[f64]) -> Vec<[f64; 2]> {
    x.iter().zip(y).map(|(a, b)| [*a, *b]).collect()
}
