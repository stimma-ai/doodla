//! Water on a window: drops of many sizes, condensation, and drops that have run
//! down and left trails.
//!
//! Each drop is a spherical cap sitting on the glass at a contact angle of about
//! 70 degrees, so it is a strong little lens: through it the scene beyond shows
//! small and upside down, with a crisp highlight and delicate rim. Large drops
//! sag a little at the bottom and have uneven outlines. Drops that touch merge
//! into one body (a smooth union of their caps).
//!
//! Condensation is a mist of drops too small to see one by one: it scatters light
//! (a blur and a milky veil). Around every drop the glass is dry, because the drop
//! has gathered the mist around it, and a running drop wipes a clear path, leaving
//! a thin film and a string of small beads behind it.
//!
//! All lengths are in pixels.

use crate::optics::{Frame, smoothstep};
use doodla_core::Result;
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::op::{MAX_BYTES, MAX_PIXELS, check_alloc, check_count_f64, check_grid};
use doodla_core::par;
use doodla_core::rng::{hash2, rng, unit_f32};

/// How a window is wet. Lengths are in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WetSpec {
    /// Radius of a typical large drop.
    pub size: f32,
    /// How much of the glass drops cover, 0..1.
    pub drops: f32,
    /// Condensation (fine mist) between the drops, 0..1.
    pub fog: f32,
    /// Share of large drops that have run down, leaving trails, 0..1.
    pub trails: f32,
    /// Seed.
    pub seed: u64,
    /// Time in seconds: running drops move down.
    pub t: f32,
}

/// One drop, with precomputed trig terms so the rasterizer needs no `atan2`/`sin`.
#[derive(Clone, Copy, Debug)]
struct Drop {
    x: f32,
    y: f32,
    r: f32,
    /// Reciprocal of lower-half sag (1 round, less is longer).
    inv_sag: f32,
    sag: f32,
    wobble: f32,
    sin_p: f32,
    cos_p: f32,
    sin_p2: f32,
    cos_p2: f32,
    /// How present the drop is, 0..1: drops fade as a runner absorbs them and beads
    /// fade in behind it, so nothing pops between frames.
    fade: f32,
}

impl Drop {
    fn new(x: f32, y: f32, r: f32, sag: f32, phase: f32, wobble: f32) -> Self {
        let (sin_p, cos_p) = phase.sin_cos();
        let (sin_p2, cos_p2) = (-1.7 * phase).sin_cos();
        Self { x, y, r, inv_sag: 1.0 / sag, sag, wobble, sin_p, cos_p, sin_p2, cos_p2, fade: 1.0 }
    }

    #[inline]
    fn reach(&self) -> f32 {
        self.r * self.sag * (1.0 + self.wobble) + 1.5
    }
}

/// A drop that has run down the glass. Positions are document pixels, except the
/// per-row tables, which are on the target grid.
#[derive(Clone, Debug)]
struct Runner {
    x: f32,
    /// Where it started and where its head is now.
    y0: f32,
    y1: f32,
    r: f32,
    seed: u64,
    /// Center x (target grid) and half-width of the trail per target row `0..h`.
    row_cx: Vec<f32>,
    row_half: Vec<f32>,
}

impl Runner {
    /// Center of the trail at height `y`: the path wanders a little.
    fn x_at(&self, y: f32, noise: &Noise) -> f32 {
        self.x
            + self.r
                * 0.9
                * noise.fbm2(
                    NoiseKind::Simplex,
                    (self.seed % 997) as f64 * 7.31,
                    y as f64 / (self.r as f64 * 9.0),
                    2.0,
                    0.5,
                )
    }

    /// Center of the trail in the document row holding `y`.
    #[inline]
    fn cx_for_y(&self, y: f32, noise: &Noise) -> f32 {
        self.x_at(y.floor() + 0.5, noise)
    }

    /// Farthest the trail's center wanders from `x`.
    #[inline]
    fn wander(&self) -> f32 {
        self.r * 0.9 * 1.3
    }
}

/// The wet window rendered onto a grid.
pub struct Wet {
    /// Drop heights in pixels.
    pub height: Vec<f32>,
    /// Where there is a drop, 0..1.
    pub wet: Vec<f32>,
    /// Condensation density, 0..1.
    pub fog: Vec<f32>,
}

/// Lays out the drops and renders heights, drop coverage and condensation on a
/// `w x h` grid that is the whole window.
pub fn wet_window(spec: &WetSpec, w: usize, h: usize) -> Result<Wet> {
    wet_window_in(spec, w, h, Frame::whole(w, h))
}

/// The same, for a `w x h` grid placed at `frame` in a larger window: the drops are
/// laid out over the whole window, so every part of it shows the same drops.
pub fn wet_window_in(spec: &WetSpec, w: usize, h: usize, frame: Frame) -> Result<Wet> {
    const OP: &str = "wet_glass";
    let size = spec.size.max(0.5);
    let amount = spec.drops.clamp(0.0, 1.0);
    let noise = Noise::new(spec.seed ^ 0x7a11);
    let mut drops: Vec<Drop> = Vec::new();
    let mut runners: Vec<Runner> = Vec::new();
    let (wf, hf) = (w as f32, h as f32);
    let (ox, oy) = frame.offset_px();
    let (oxf, oyf) = (ox as f32, oy as f32);
    let (cw, ch) = frame.size(w, h);
    let (cwf, chf) = (cw as f32, ch as f32);
    // Drops below this document row never reach the grid.
    let bottom = chf.max(oyf + hf);

    // Tiers of drops from large to small, each on a jittered grid; finer tiers are
    // denser. A drop is kept with a probability set by `drops`.
    let tiers: [(f32, f32, f32, f32); 4] = [
        // cell, radius lo, radius hi, keep probability scale
        (4.2, 0.65, 1.35, 0.9),
        (2.0, 0.3, 0.6, 1.0),
        (0.95, 0.13, 0.28, 1.0),
        (0.5, 0.06, 0.13, 0.85),
    ];
    let mut candidates = 0usize;
    for &(cell, rlo, _, _) in &tiers {
        if rlo * size >= 0.6 {
            let cell_px = (cell * size) as f64;
            let nx = check_count_f64(OP, "drop columns", (cw / cell_px).ceil() + 2.0, MAX_PIXELS)?;
            let ny = check_count_f64(OP, "drop rows", (ch / cell_px).ceil() + 2.0, MAX_PIXELS)?;
            candidates = candidates.saturating_add(check_grid(OP, "drop grid", nx, ny, MAX_PIXELS)?);
        }
    }
    check_alloc(OP, "drops", candidates, std::mem::size_of::<Drop>(), MAX_BYTES)?;
    for (ti, &(cell, rlo, rhi, pk)) in tiers.iter().enumerate() {
        let cell_px = cell * size;
        if rlo * size < 0.6 {
            continue;
        }
        let nx = (cwf / cell_px).ceil() as i64 + 1;
        let ny = (chf / cell_px).ceil() as i64 + 1;
        let tseed = spec.seed.wrapping_add(ti as u64 * 0x9e37);
        for j in -1..ny {
            for i in -1..nx {
                let hsh = hash2(tseed, i, j);
                if unit_f32(hsh.rotate_left(5)) > amount * pk {
                    continue;
                }
                let x = (i as f32 + unit_f32(hsh)) * cell_px;
                let y = (j as f32 + unit_f32(hsh.rotate_left(17))) * cell_px;
                let u = unit_f32(hsh.rotate_left(29));
                let r = size * (rlo + (rhi - rlo) * u * u);
                let big = smoothstep(0.4 * size, 1.2 * size, r);
                drops.push(Drop::new(
                    x,
                    y,
                    r,
                    1.0 + 0.22 * big * unit_f32(hsh.rotate_left(41)),
                    unit_f32(hsh.rotate_left(53)) * std::f32::consts::TAU,
                    0.02 + 0.07 * big,
                ));
            }
        }
    }

    // Runners: some large drops have run down from higher up.
    if spec.trails > 0.0 {
        let film_noise = Noise::new(spec.seed ^ 0xf11);
        let mut g = rng(spec.seed ^ 0x5eed_7a11, 1);
        let count = ((cwf / (size * 7.0)) * spec.trails.clamp(0.0, 1.0) * (0.4 + amount)).round();
        let n = check_count_f64(OP, "running drops", count as f64, 1_000_000)?;
        for k in 0..n {
            let x = (k as f32 + 0.2 + 0.6 * g.f32()) * cwf / n.max(1) as f32;
            let len = chf * (0.25 + 0.7 * g.f32());
            let start = -0.15 * chf + g.f32() * (chf - len * 0.6);
            let speed = size * (10.0 + 14.0 * g.f32());
            let end = start + len + speed * spec.t.max(0.0);
            let r = size * (0.8 + 0.5 * g.f32());
            let seed = g.next_u64();
            let mut rn = Runner { x, y0: start, y1: end, r, seed, row_cx: Vec::new(), row_half: Vec::new() };
            let mut row_cx = vec![x - oxf; h];
            let mut row_half = vec![0.0f32; h];
            for y in 0..h {
                let yf = (y as i64 + oy) as f32 + 0.5;
                if yf >= start - r && yf <= end + r {
                    row_cx[y] = rn.x_at(yf, &noise) - oxf;
                    if yf >= start && yf <= end {
                        let st = smoothstep(0.0, r * 6.0, yf - start).sqrt();
                        row_half[y] = st
                            * r
                            * (0.55
                                + 0.25
                                    * film_noise.gradient2((seed % 991) as f64 * 5.17, yf as f64 / (r as f64 * 4.0)));
                    }
                }
            }
            rn.row_cx = row_cx;
            rn.row_half = row_half;
            runners.push(rn);
        }
    }
    // Beads a runner leaves: one per 1.2 radii at least, down to the bottom of the grid.
    let beads: f64 = runners.iter().map(|rn| ((bottom - rn.y0.max(-rn.r)).max(0.0) / (1.2 * rn.r)) as f64 + 2.0).sum();
    check_count_f64(OP, "beads", beads, MAX_PIXELS)?;

    // Big drops gather the drops around them (a layout that does not depend on time);
    // then runners sweep their paths clean.
    drops.sort_unstable_by(|a, b| {
        b.r.total_cmp(&a.r).then_with(|| a.y.total_cmp(&b.y)).then_with(|| a.x.total_cmp(&b.x))
    });
    let mut kept: Vec<Drop> = Vec::with_capacity(drops.len());
    {
        // Max kept radius is <= 1.35 * size, so max overlap test distance (o.r + 1.6 * d.r)
        // is <= 2.0 * size; a cell of 2.0 * size guarantees a 3x3 neighborhood is exact.
        let cell = (size * 2.0).max(4.0);
        let inv_cell = 1.0 / cell;
        let gw = (cwf * inv_cell).ceil() as i64 + 4;
        let gh = (chf * inv_cell).ceil() as i64 + 4;
        check_grid(OP, "drop lookup grid", gw as usize, gh as usize, MAX_PIXELS)?;
        let mut grid: Vec<Vec<[f32; 3]>> = vec![Vec::new(); (gw * gh) as usize];
        let key = |x: f32, y: f32| -> (i64, i64) {
            (((x * inv_cell).floor() as i64 + 2).clamp(0, gw - 1), ((y * inv_cell).floor() as i64 + 2).clamp(0, gh - 1))
        };
        'next: for d in drops {
            let (gx, gy) = key(d.x, d.y);
            let y_lo = (gy - 1).max(0);
            let y_hi = (gy + 1).min(gh - 1);
            let x_lo = (gx - 1).max(0);
            let x_hi = (gx + 1).min(gw - 1);
            let dr_02 = d.r * 0.2;
            let dr_16 = d.r * 1.6;
            let dr_inv03 = d.r * (1.0 / 0.3);
            for yy in y_lo..=y_hi {
                let row = (yy * gw) as usize;
                for xx in x_lo..=x_hi {
                    for &[ox, oy, or] in &grid[row + xx as usize] {
                        let dx = d.x - ox;
                        let dy = d.y - oy;
                        let dd2 = dx * dx + dy * dy;
                        let t1 = or * 0.95 + dr_02;
                        if dd2 < t1 * t1 {
                            continue 'next;
                        }
                        if dr_inv03 < or {
                            let t2 = or + dr_16;
                            if dd2 < t2 * t2 {
                                continue 'next;
                            }
                        }
                    }
                }
            }
            grid[(gy * gw + gx) as usize].push([d.x, d.y, d.r]);
            kept.push(d);
        }
    }
    // A runner takes up the drops in its path: they are gone above its head and fade as
    // the head comes within a few radii of them.
    if !runners.is_empty() {
        kept.retain_mut(|d| {
            for rn in &runners {
                if d.y <= rn.y0 - rn.r {
                    continue;
                }
                let near = rn.r * 1.3 + d.r;
                if (d.x - rn.x).abs() >= near + rn.wander() {
                    continue;
                }
                let gap = d.y - rn.y1;
                if gap >= rn.r * 2.5 {
                    continue;
                }
                if (d.x - rn.cx_for_y(d.y, &noise)).abs() < near {
                    d.fade = d.fade.min(smoothstep(rn.r * 0.4, rn.r * 2.5, gap));
                }
            }
            d.fade > 0.0
        });
    }

    // Beads left along each trail, and the runner itself at the bottom. Beads past the
    // bottom of the grid are never seen, so the string stops there (late frames have
    // runners far below the window).
    for rn in &runners {
        let mut g = rng(rn.seed, 2);
        let mut y = rn.y0.max(-rn.r);
        let stop = (rn.y1 - rn.r * 1.5).min(bottom + rn.r * 4.0);
        while y < rn.y1 - rn.r * 2.0 {
            y += rn.r * (1.2 + 2.6 * g.f32());
            if y >= stop {
                break;
            }
            let rr = rn.r * (0.12 + 0.28 * g.f32() * g.f32());
            let mut bead = Drop::new(
                rn.cx_for_y(y, &noise) + (g.f32() - 0.5) * rn.r * 0.4,
                y,
                rr,
                1.05,
                g.f32() * std::f32::consts::TAU,
                0.04,
            );
            // A bead is left behind gradually as the head moves on.
            bead.fade = smoothstep(rn.r * 1.5, rn.r * 3.0, rn.y1 - y);
            kept.push(bead);
        }
        if rn.y1 < bottom + rn.r * 4.0 {
            kept.push(Drop::new(rn.cx_for_y(rn.y1, &noise), rn.y1, rn.r, 1.45, g.f32() * std::f32::consts::TAU, 0.1));
        }
    }
    // From document pixels to the grid.
    for d in &mut kept {
        d.x -= oxf;
        d.y -= oyf;
    }
    for rn in &mut runners {
        rn.y0 -= oyf;
        rn.y1 -= oyf;
    }

    // Coarse-grid condensation mist (wavelength is 6 * size, smooth over many pixels).
    let fog_amt = spec.fog.clamp(0.0, 1.0);
    const MIST_STEP: usize = 4;
    const INV_MIST_STEP: f32 = 1.0 / MIST_STEP as f32;
    // The mist grid sits on document pixels: `(mx, my)` is the grid's offset in it.
    let (mi0, mj0) = (ox.div_euclid(MIST_STEP as i64), oy.div_euclid(MIST_STEP as i64));
    let (mx, my) = ((ox - mi0 * MIST_STEP as i64) as usize, (oy - mj0 * MIST_STEP as i64) as usize);
    let (mgw, mgh) = ((mx + w) / MIST_STEP + 2, (my + h) / MIST_STEP + 2);
    let mist_grid: Vec<f32> = if fog_amt > 0.0 {
        let inv_scale = 1.0 / (size as f64 * 6.0);
        par::map(mgw * mgh, |k| {
            let gx = (mi0 + (k % mgw) as i64) * MIST_STEP as i64;
            let gy = (mj0 + (k / mgw) as i64) * MIST_STEP as i64;
            0.8 + 0.2 * noise.fbm2(NoiseKind::Simplex, gx as f64 * inv_scale, gy as f64 * inv_scale, 3.0, 0.5)
        })
    } else {
        Vec::new()
    };

    // Bucket drops by bands of rows so every band renders its drops in a fixed order.
    const BAND: usize = 64;
    let nb = h.div_ceil(BAND);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for (k, d) in kept.iter().enumerate() {
        let halo = d.r * 1.9 + 2.0;
        let reach = d.reach().max(halo);
        if d.y + reach < 0.0 || d.y - reach > hf || d.x + reach < 0.0 || d.x - reach > wf {
            continue;
        }
        let b0 = ((d.y - reach).max(0.0) as usize / BAND).min(nb.saturating_sub(1));
        let b1 = ((d.y + reach).max(0.0) as usize / BAND).min(nb.saturating_sub(1));
        for b in buckets.iter_mut().take(b1 + 1).skip(b0) {
            b.push(k as u32);
        }
    }

    // Contact angle of the caps.
    let (sin_c, cos_c) = (70f32.to_radians()).sin_cos();
    let inv_sin_c = 1.0 / sin_c;
    let has_fog = fog_amt > 0.0;
    let has_runners = !runners.is_empty();

    // Rasterize drops, trails and condensation together per band so dry/trail scratch
    // buffers stay tiny and L2-cache resident.
    let parts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = par::map(nb, |b| {
        let y0 = b * BAND;
        let y1 = ((b + 1) * BAND).min(h);
        let rows = y1 - y0;
        let n = rows * w;
        let mut hh = vec![0.0f32; n];
        let mut ww = vec![0.0f32; n];
        let mut dd = if has_fog { vec![0.0f32; n] } else { Vec::new() };

        for &k in &buckets[b] {
            let d = &kept[k as usize];
            let reach = d.reach();
            let halo = d.r * 1.9 + 2.0;
            let bound = if has_fog { halo.max(reach) } else { reach };
            let xa = ((d.x - bound).floor().max(0.0)) as usize;
            let xb = ((d.x + bound).ceil().min(wf - 1.0)).max(0.0) as usize;
            let ya = ((d.y - bound).floor().max(y0 as f32)) as usize;
            let yb = ((d.y + bound).ceil().min(y1 as f32 - 1.0)).max(0.0) as usize;
            if xa > xb || ya > yb || ya >= y1 {
                continue;
            }
            let sphere = d.r * inv_sin_c;
            let sphere2 = sphere * sphere;
            let base = sphere * cos_c;
            let top = sphere - base;
            let k_smooth = (0.35 * top).max(1e-3);
            let inv_k_smooth = 1.0 / k_smooth;
            let halo2 = halo * halo;
            let reach2 = reach * reach;
            let dry_lo = d.r * 1.05;
            let inv_dry_span = 1.0 / (halo - dry_lo).max(1e-4);
            let round_fast = d.wobble <= 0.025 && (d.sag - 1.0).abs() < 1e-4;
            let bound2 = if has_fog { halo2 } else { reach2 };
            let r_max = d.r * 0.999;

            for y in ya..=yb {
                let mut py = y as f32 + 0.5 - d.y;
                if !round_fast && py > 0.0 {
                    py *= d.inv_sag;
                }
                let py2 = py * py;
                let row_off = (y - y0) * w;
                for x in xa..=xb {
                    let px = x as f32 + 0.5 - d.x;
                    let d2 = px * px + py2;
                    if d2 >= bound2 {
                        continue;
                    }
                    let dist = d2.sqrt();
                    let i = row_off + x;
                    if has_fog {
                        let t = ((dist - dry_lo) * inv_dry_span).clamp(0.0, 1.0);
                        let dr = (1.0 - t * t * (3.0 - 2.0 * t)) * d.fade;
                        if dr > dd[i] {
                            dd[i] = dr;
                        }
                    }
                    if d2 > reach2 {
                        continue;
                    }
                    let edge = if round_fast || dist <= 1e-4 {
                        d.r
                    } else {
                        let inv_d = 1.0 / dist;
                        let cx = px * inv_d;
                        let sy = py * inv_d;
                        let c2 = cx * cx - sy * sy;
                        let s2 = 2.0 * cx * sy;
                        let c3 = cx * (4.0 * cx * cx - 3.0);
                        let s3 = sy * (3.0 - 4.0 * sy * sy);
                        let wob = (s2 * d.cos_p + c2 * d.sin_p) * 0.65 + (s3 * d.cos_p2 + c3 * d.sin_p2) * 0.35;
                        d.r * (1.0 + d.wobble * wob)
                    };
                    let cov = (edge - dist + 0.55).clamp(0.0, 1.0) * d.fade;
                    if cov <= 0.0 {
                        continue;
                    }
                    // Smoothly roll the contact rim into the glass over ~1.2 px so there is
                    // no C0 cliff on the pixel grid that would cause rim highlight speckle.
                    let foot_in = (edge - 1.25).max(edge * 0.42);
                    let foot = smoothstep(edge + 0.55, foot_in, dist);
                    let rho = if round_fast { dist.min(r_max) } else { (dist / edge * d.r).min(r_max) };
                    let cap = ((sphere2 - rho * rho).max(0.0).sqrt() - base).max(0.0) * foot * d.fade;
                    // Smooth union with what is there, so touching drops merge.
                    let a = hh[i];
                    if a == 0.0 {
                        hh[i] = cap;
                    } else {
                        let m = (k_smooth - (a - cap).abs()).max(0.0) * inv_k_smooth;
                        hh[i] = a.max(cap) + m * m * k_smooth * 0.25 * cov;
                    }
                    if cov > ww[i] {
                        ww[i] = cov;
                    }
                }
            }
        }

        // Trails and condensation fog for this band.
        let mut ff = if has_fog { vec![0.0f32; n] } else { Vec::new() };
        if has_runners {
            let mut tr = vec![0.0f32; n];
            for ly in 0..rows {
                let y = y0 + ly;
                let yf = y as f32 + 0.5;
                let trow = &mut tr[ly * w..(ly + 1) * w];
                for rn in &runners {
                    if yf < rn.y0 || yf > rn.y1 {
                        continue;
                    }
                    let cx = rn.row_cx[y];
                    let half = rn.row_half[y];
                    let st = smoothstep(0.0, rn.r * 6.0, yf - rn.y0).sqrt();
                    let clear = rn.r * (0.35 + 0.9 * st);
                    let wipe_start = smoothstep(0.0, rn.r * 3.0, yf - rn.y0);
                    let xa = (cx - clear - 2.0).max(0.0) as usize;
                    let xb = ((cx + clear + 2.0).min(wf - 1.0)).max(0.0) as usize;
                    for (x, o) in trow.iter_mut().enumerate().take(xb + 1).skip(xa) {
                        let d = (x as f32 + 0.5 - cx).abs();
                        let film = 1.0 - smoothstep(half * 0.2, half, d);
                        let wiped = (1.0 - smoothstep(clear * 0.6, clear, d)) * wipe_start;
                        let val = wiped + film * 2.0;
                        if val > *o {
                            *o = val;
                        }
                    }
                }
            }
            for ly in 0..rows {
                let y = y0 + ly;
                let base_i = ly * w;
                if has_fog {
                    let gy = (y + my) / MIST_STEP;
                    let ty = ((y + my) % MIST_STEP) as f32 * INV_MIST_STEP;
                    let mr0 = &mist_grid[gy * mgw..(gy + 1) * mgw];
                    let mr1 = &mist_grid[(gy + 1) * mgw..(gy + 2) * mgw];
                    for x in 0..w {
                        let i = base_i + x;
                        let t = tr[i];
                        let wiped = t.min(1.0);
                        let gx = (x + mx) / MIST_STEP;
                        let tx = ((x + mx) % MIST_STEP) as f32 * INV_MIST_STEP;
                        let mist = (mr0[gx] + (mr0[gx + 1] - mr0[gx]) * tx) * (1.0 - ty)
                            + (mr1[gx] + (mr1[gx + 1] - mr1[gx]) * tx) * ty;
                        ff[i] = fog_amt * mist * (1.0 - dd[i]) * (1.0 - wiped) * (1.0 - ww[i]);
                        let film = (t - 1.0).clamp(0.0, 1.0);
                        if film > 0.0 {
                            hh[i] = hh[i].max(film * size * 0.05);
                            ww[i] = ww[i].max(film * 0.6);
                        }
                    }
                } else {
                    for x in 0..w {
                        let i = base_i + x;
                        let film = (tr[i] - 1.0).clamp(0.0, 1.0);
                        if film > 0.0 {
                            hh[i] = hh[i].max(film * size * 0.05);
                            ww[i] = ww[i].max(film * 0.6);
                        }
                    }
                }
            }
        } else if has_fog {
            for ly in 0..rows {
                let y = y0 + ly;
                let base_i = ly * w;
                let gy = (y + my) / MIST_STEP;
                let ty = ((y + my) % MIST_STEP) as f32 * INV_MIST_STEP;
                let mr0 = &mist_grid[gy * mgw..(gy + 1) * mgw];
                let mr1 = &mist_grid[(gy + 1) * mgw..(gy + 2) * mgw];
                for x in 0..w {
                    let i = base_i + x;
                    let gx = (x + mx) / MIST_STEP;
                    let tx = ((x + mx) % MIST_STEP) as f32 * INV_MIST_STEP;
                    let mist = (mr0[gx] + (mr0[gx + 1] - mr0[gx]) * tx) * (1.0 - ty)
                        + (mr1[gx] + (mr1[gx + 1] - mr1[gx]) * tx) * ty;
                    ff[i] = fog_amt * mist * (1.0 - dd[i]) * (1.0 - ww[i]);
                }
            }
        }

        (hh, ww, ff)
    });

    let mut height = vec![0.0f32; w * h];
    let mut wet = vec![0.0f32; w * h];
    let mut fog = vec![0.0f32; w * h];
    par::join(
        || {
            par::bands_mut(&mut height, w, BAND, |y0, band| {
                band.copy_from_slice(&parts[y0 / BAND].0);
            });
        },
        || {
            par::join(
                || {
                    par::bands_mut(&mut wet, w, BAND, |y0, band| {
                        band.copy_from_slice(&parts[y0 / BAND].1);
                    });
                },
                || {
                    if has_fog {
                        par::bands_mut(&mut fog, w, BAND, |y0, band| {
                            band.copy_from_slice(&parts[y0 / BAND].2);
                        });
                    }
                },
            );
        },
    );
    Ok(Wet { height, wet, fog })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_cover_some_of_the_glass_and_are_deterministic() {
        let spec = WetSpec { size: 6.0, drops: 0.7, fog: 0.6, trails: 0.6, seed: 3, t: 0.0 };
        let a = wet_window(&spec, 96, 80).unwrap();
        let b = doodla_core::par::with_threads(1, || wet_window(&spec, 96, 80)).unwrap();
        assert_eq!(a.height, b.height);
        assert_eq!(a.fog, b.fog);
        let wet = a.wet.iter().sum::<f32>() / a.wet.len() as f32;
        assert!(wet > 0.1 && wet < 0.9, "{wet}");
        assert!(a.height.iter().all(|v| v.is_finite() && *v >= 0.0));
        let later = wet_window(&WetSpec { t: 2.0, ..spec }, 96, 80).unwrap();
        assert_ne!(a.height, later.height, "running drops move with t");
    }
}
