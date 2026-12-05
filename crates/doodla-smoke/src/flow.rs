//! The air the smoke moves in: wind, buoyant rise, curl-noise turbulence at several
//! scales, traveling vortex rings, per-source temperature effects, and deflection
//! around obstacles, sampled on a coarse grid at a fixed set of times so the tracer
//! can read velocity with bilinear lookups.

use crate::fast_noise::ZPlane;
use doodla_core::{Field, par};
use std::sync::Arc;

/// The physical description of the air.
#[derive(Clone, Debug)]
pub struct Air {
    /// Horizontal wind, document units per second (positive to the right).
    pub wind: f64,
    /// Buoyant rise speed at temperature 1, document units per second (positive up).
    pub rise: f64,
    /// Eddy speed relative to the local plume speed.
    pub turbulence: f64,
    /// Size of the largest eddies, document units.
    pub scale: f64,
    /// Weight of each smaller octave of eddies relative to the one above (0..1).
    pub detail: f64,
    /// Number of octaves (fractional: the last fades in).
    pub octaves: f64,
    /// Distance from the sources over which turbulence ramps up from zero.
    pub laminar: f64,
    /// Seed.
    pub seed: u64,
}

/// Per-source information the air needs: where it is and how hot.
#[derive(Clone, Copy, Debug)]
pub struct Heat {
    /// Representative point.
    pub x: f64,
    /// Representative point.
    pub y: f64,
    /// Temperature multiplier of the rise (hot > 1 rises fast and stays tight;
    /// cool <= 0 spreads and sinks).
    pub temperature: f64,
}

/// A traveling, widening rolling vortex ring injected into the velocity field.
#[derive(Clone, Copy, Debug)]
pub struct VortexRing {
    /// Launch center, document units.
    pub x0: f32,
    /// Launch center, document units.
    pub y0: f32,
    /// Unit travel direction (y down).
    pub dir: [f32; 2],
    /// Mean ambient flow speed along `dir`.
    pub v_mean: f32,
    /// Initial self-propulsion boost along `dir`.
    pub v_boost: f32,
    /// Deceleration timescale for the self-propulsion boost, seconds.
    pub tau_dec: f32,
    /// Initial horizontal radius of the ring, document units.
    pub r0: f32,
    /// Initial vertical semi-axis (0 for side-on puff/dipole, > 0 for oblique ring).
    pub ry0: f32,
    /// Rolling and radial expansion strength.
    pub roll: f32,
    /// Emission center time, seconds relative to the image time (for periodic rings,
    /// any one of them).
    pub t_emit: f32,
    /// Repeat period for continuous periodic rings (0 for a single puff/ring).
    pub period: f32,
    /// Maximum active age of a ring, seconds.
    pub max_age: f32,
}

/// Seconds over which a ring's flow builds up after it is launched.
const RING_RAMP: f32 = 0.15;

impl VortexRing {
    /// Adds this vortex ring's velocity at `(x, y)` at time `tau` (relative to the
    /// image time) onto `(vx, vy)`.
    #[inline]
    fn add_at(&self, tau: f32, x: f32, y: f32, cell_h: f32, vx: &mut f32, vy: &mut f32) {
        if self.period > 0.0 {
            // Every periodic ring still younger than `max_age`.
            let n_latest = ((tau - self.t_emit) / self.period).floor();
            for k in 0..64 {
                let te = self.t_emit + (n_latest - k as f32) * self.period;
                let age = tau - te;
                if age > self.max_age {
                    break;
                }
                if age >= 0.0 {
                    self.add_instance(age, x, y, cell_h, vx, vy);
                }
            }
        } else {
            let age = tau - self.t_emit;
            if age >= 0.0 && age <= self.max_age {
                self.add_instance(age, x, y, cell_h, vx, vy);
            }
        }
    }

    /// How much of a ring's flow is present at `age`: it builds up over
    /// [`RING_RAMP`] after launch and fades out before `max_age`, so the wind (and
    /// the smoke it carries) changes smoothly from frame to frame.
    #[inline]
    fn presence(&self, age: f32) -> f32 {
        let a = (age / RING_RAMP).clamp(0.0, 1.0);
        let b = ((self.max_age - age) / (0.25 * self.max_age).max(1e-3)).clamp(0.0, 1.0);
        a * a * (3.0 - 2.0 * a) * b * b * (3.0 - 2.0 * b)
    }

    #[inline]
    fn add_instance(&self, age: f32, x: f32, y: f32, cell_h: f32, vx: &mut f32, vy: &mut f32) {
        let fade = self.presence(age);
        if fade <= 0.0 {
            return;
        }
        let dec = 1.0 + age / self.tau_dec.max(1e-3);
        let s_boost = self.v_boost * self.tau_dec * dec.ln();
        let s_total = self.v_mean * age + s_boost;
        let v_boost_now = self.v_boost / dec;
        let v_inst = self.v_mean + v_boost_now;
        let expand_rate = 0.16 * self.roll.min(2.5);
        let r = self.r0 + expand_rate * s_total;
        let dr_dt = expand_rate * v_inst;
        let ry = if self.ry0 > 1e-3 { self.ry0 * (r / self.r0.max(1e-4)) } else { 0.0 };

        let cx = self.x0 + self.dir[0] * s_total;
        let cy = self.y0 + self.dir[1] * s_total;
        let rx = x - cx;
        let ry_off = y - cy;
        let a = (0.28 * self.r0 + 0.18 * r).max(cell_h * 1.5);
        let reach = 3.2 * r + 2.5 * a;
        let dist2 = rx * rx + ry_off * ry_off;
        if dist2 > reach * reach {
            return;
        }

        // Local frame: `u` perpendicular to travel, `w` along travel direction.
        let tx = -self.dir[1];
        let ty = self.dir[0];
        let u = rx * tx + ry_off * ty;
        let w = rx * self.dir[0] + ry_off * self.dir[1];

        // Smooth radial expansion so the ring widens naturally as it travels.
        let env_w = (1.35 * r.max(ry).max(a)).max(1e-4);
        let env_u = (1.75 * r.max(a)).max(1e-4);
        let env_exp = (-0.5 * ((u / env_u).powi(2) + (w / env_w).powi(2))).exp();
        let inv_r = 1.0 / r.max(1e-4);
        let mut vu = dr_dt * inv_r * u * env_exp;
        let mut vw = v_boost_now * (-0.5 * dist2 / (env_w * env_w)).exp();
        if self.ry0 > 1e-3 {
            vw += dr_dt * inv_r * w * env_exp;
        }

        // Counter-rotating Lamb-Oseen vortex cores at the left and right rims:
        // center moves forward (+w), top rolls outward (±u), outer rim rolls back (-w).
        let aspect_k = if self.ry0 > 1e-3 { 1.0 / (1.0 + 0.55 * (self.ry0 / self.r0.max(1e-4))) } else { 1.0 };
        let circ = self.roll * aspect_k * (0.95 * v_inst * a) / (1.0 + 0.16 * age);
        let inv_a2 = 1.0 / (a * a);
        let inv_win2 = 1.0 / (2.0 * (2.2 * r.max(a)).powi(2));

        // Right core at (+r, 0), clockwise in (u, w).
        let du_r = u - r;
        let d2_r = du_r * du_r + w * w;
        let x_r = d2_r * inv_a2;
        let k_r = if x_r < 1e-3 { circ * inv_a2 * (1.0 - 0.5 * x_r) } else { circ * (1.0 - (-x_r).exp()) / d2_r }
            * (-d2_r * inv_win2).exp();
        vu += w * k_r;
        vw -= du_r * k_r;

        // Left core at (-r, 0), counter-clockwise in (u, w).
        let du_l = u + r;
        let d2_l = du_l * du_l + w * w;
        let x_l = d2_l * inv_a2;
        let k_l = if x_l < 1e-3 { circ * inv_a2 * (1.0 - 0.5 * x_l) } else { circ * (1.0 - (-x_l).exp()) / d2_l }
            * (-d2_l * inv_win2).exp();
        vu -= w * k_l;
        vw += du_l * k_l;

        *vx += fade * (vu * tx + vw * self.dir[0]);
        *vy += fade * (vu * ty + vw * self.dir[1]);
    }
}

/// Lateral spread multiplier as a function of source temperature.
/// Hot smoke (`T > 1`) stays tight; cool smoke (`T <= 0`) spreads broadly.
#[inline]
pub fn temp_spread_factor(temp: f64) -> f64 {
    if temp >= 1.0 {
        temp.powf(-0.45).max(0.40)
    } else if temp >= 0.0 {
        1.0 + 0.55 * (1.0 - temp)
    } else {
        1.55 + 0.35 * (-temp).min(2.0)
    }
}

/// Turbulence strength multiplier as a function of source temperature.
#[inline]
fn temp_turb_factor(temp: f64) -> f64 {
    if temp >= 1.0 {
        temp.powf(-0.35).max(0.45)
    } else if temp >= 0.0 {
        0.55 + 0.45 * temp
    } else {
        0.45 + 0.30 * (-temp).min(1.5)
    }
}

/// Laminar coherence distance multiplier as a function of source temperature.
#[inline]
fn temp_laminar_factor(temp: f64) -> f64 {
    if temp >= 1.0 { temp.min(2.5) } else { temp.clamp(0.25, 1.0) }
}

/// Velocity on a grid at a list of times.
pub struct Wind {
    x0: f32,
    y0: f32,
    inv_h: f32,
    nx: usize,
    ny: usize,
    /// One slice per time: for each of the `nx * ny` nodes, the velocity `(vx, vy)`
    /// and its gradient `[dvx/dx, dvx/dy, dvy/dx, dvy/dy]` from central differences.
    /// Interpolating node gradients (rather than differentiating the bilinear
    /// velocity, whose slope jumps at cell edges) keeps a parcel's stretching a
    /// continuous function of where it goes, so neighboring pixels and neighboring
    /// times trace neighboring footprints.
    slices: Vec<Vec<f32>>,
    /// Blurred obstacle solidity on the same grid (empty when there are none).
    solid: Vec<f32>,
    /// Unblurred obstacle solidity on the same grid, for anti-tunneling checks.
    raw_solid: Vec<f32>,
    /// Local lateral spread multiplier from source temperatures (empty when uniform 1.0).
    spread_scale: Vec<f32>,
    /// Uniform spread multiplier when `spread_scale` is empty.
    uniform_spread: f32,
}

/// Rise multiplier at `(x, y)` from the sources' temperatures: each source's heat
/// fills the column above/below and around it, blended smoothly by distance.
fn temperature_at(heat: &[Heat], x: f64, y: f64, reach: f64) -> f64 {
    if heat.is_empty() {
        return 1.0;
    }
    if heat.len() == 1 {
        return heat[0].temperature;
    }
    let mut num = 0.0;
    let mut den = 0.0;
    for h in heat {
        let dx = (x - h.x) / reach;
        // Favor vertical alignment with the source's column; mild y weight separates
        // vertically stacked sources with different temperatures.
        let dy = (y - h.y) / (reach * 3.0);
        let d2 = dx * dx + dy * dy;
        let w = 1.0 / (1.0 + d2 * d2);
        num += w * h.temperature;
        den += w;
    }
    num / den.max(1e-12)
}

/// Nearest source representative point `(hx, hy)` weighted by horizontal proximity,
/// used to locate the stagnation splitting axis underneath flat shelves/ceilings.
fn stagnation_origin(heat: &[Heat], x: f64, y: f64, reach: f64) -> (f64, f64) {
    if heat.is_empty() {
        return (x, y);
    }
    if heat.len() == 1 {
        return (heat[0].x, heat[0].y);
    }
    let mut sx = 0.0;
    let mut sy = 0.0;
    let mut den = 0.0;
    for h in heat {
        let dx = (x - h.x) / reach;
        let dy = (y - h.y) / (reach * 2.5);
        let w = 1.0 / (1.0 + dx * dx + dy * dy);
        sx += w * h.x;
        sy += w * h.y;
        den += w;
    }
    (sx / den.max(1e-12), sy / den.max(1e-12))
}

impl Air {
    /// The mean (non-turbulent) velocity at a point, in document units per second,
    /// y down.
    pub fn mean_at(&self, heat: &[Heat], x: f64, y: f64) -> (f64, f64) {
        let t = temperature_at(heat, x, y, (self.scale * 0.65).max(1e-6));
        (self.wind, -self.rise * t)
    }
}

/// What the tracer needs to know to lay out the grid.
pub struct WindSpec<'a> {
    /// The air.
    pub air: &'a Air,
    /// Sources' heat.
    pub heat: &'a [Heat],
    /// Distance-to-source function for the laminar ramp, sampled on the grid.
    pub source_distance: &'a (dyn Fn(f64, f64) -> f64 + Sync),
    /// Obstacle field (0 clear, 1 solid).
    pub obstacle: Option<Arc<Field>>,
    /// Active traveling vortex rings.
    pub rings: &'a [VortexRing],
    /// Region the grid covers, document units (x, y, w, h).
    pub region: [f64; 4],
    /// Grid cell size, document units.
    pub cell: f64,
    /// Time of the image.
    pub t: f64,
    /// Absolute time of each slice, from `t` backward.
    pub times: &'a [f64],
}

const NOISE_RMS_SLOPE: f64 = 1.25;

/// Floats stored per grid node in a wind slice: velocity and its gradient.
const NODE: usize = 6;

impl Wind {
    /// Builds every slice.
    pub fn build(spec: &WindSpec) -> Wind {
        let air = spec.air;
        let [rx, ry, rw, rh] = spec.region;
        let h = spec.cell.max(1e-9);
        let nx = ((rw / h).ceil() as usize + 3).max(4);
        let ny = ((rh / h).ceil() as usize + 3).max(4);
        let x0 = rx - h;
        let y0 = ry - h;
        let n = nx * ny;
        let reach = (air.scale * 0.65).max(1e-6);

        // Determine if all sources share the same temperature.
        let uniform_temp = if spec.heat.is_empty() {
            Some(1.0)
        } else {
            let t0 = spec.heat[0].temperature;
            spec.heat.iter().all(|h| (h.temperature - t0).abs() < 1e-6).then_some(t0)
        };
        let uniform_spread = uniform_temp.map_or(1.0, temp_spread_factor) as f32;

        // Static per-cell quantities: mean flow, turbulence factor, laminar ratio, and spread scale.
        let mut mean = vec![0f32; n * 2];
        let mut turb_fac = vec![0f32; n];
        let use_cascade = air.laminar > 1e-6;
        let mut lam_ratio = if use_cascade { vec![0f32; n] } else { Vec::new() };
        let mut spread_scale = if uniform_temp.is_some() { Vec::new() } else { vec![1f32; n] };
        par::rows_mut(&mut mean, nx * 2, |j, row| {
            let y = y0 + j as f64 * h;
            for i in 0..nx {
                let x = x0 + i as f64 * h;
                let (vx, vy) = air.mean_at(spec.heat, x, y);
                row[i * 2] = vx as f32;
                row[i * 2 + 1] = vy as f32;
            }
        });
        if !spread_scale.is_empty() {
            par::rows_mut(&mut spread_scale, nx, |j, row| {
                let y = y0 + j as f64 * h;
                for (i, o) in row.iter_mut().enumerate() {
                    let temp = temperature_at(spec.heat, x0 + i as f64 * h, y, reach);
                    *o = temp_spread_factor(temp) as f32;
                }
            });
        }
        par::rows_mut(&mut turb_fac, nx, |j, row| {
            let y = y0 + j as f64 * h;
            for (i, o) in row.iter_mut().enumerate() {
                let x = x0 + i as f64 * h;
                let temp = uniform_temp.unwrap_or_else(|| temperature_at(spec.heat, x, y, reach));
                *o = temp_turb_factor(temp) as f32;
            }
        });
        if use_cascade {
            par::rows_mut(&mut lam_ratio, nx, |j, row| {
                let y = y0 + j as f64 * h;
                for (i, o) in row.iter_mut().enumerate() {
                    let x = x0 + i as f64 * h;
                    let temp = uniform_temp.unwrap_or_else(|| temperature_at(spec.heat, x, y, reach));
                    let lam_eff = (air.laminar * temp_laminar_factor(temp)).max(1e-6);
                    *o = ((spec.source_distance)(x, y) / lam_eff) as f32;
                }
            });
        }

        // Obstacles: raw solidity (for anti-tunneling), narrow skin blur, and wide
        // deflection/pooling boundary layer with its outward normal gradient.
        let raw_solid = match &spec.obstacle {
            Some(f) => {
                // Each node keeps the most solid sample in its cell, so a wall thinner
                // than a cell still blocks the flow instead of falling between nodes.
                let mut s = vec![0f32; n];
                let e = f.extent;
                let (cw, chh) = (e.w / f.width as f64, e.h / f.height as f64);
                let idx =
                    |v: f64, lo: f64, c: f64, n: usize| ((v - lo) / c).floor().clamp(0.0, n as f64 - 1.0) as usize;
                par::rows_mut(&mut s, nx, |j, row| {
                    let y = y0 + j as f64 * h;
                    let in_y = y + 0.5 * h > e.y && y - 0.5 * h < e.y + e.h;
                    let (sj0, sj1) = (idx(y - 0.5 * h, e.y, chh, f.height), idx(y + 0.5 * h, e.y, chh, f.height));
                    for (i, o) in row.iter_mut().enumerate() {
                        let x = x0 + i as f64 * h;
                        let mut v = f.sample(x, y);
                        if in_y && x + 0.5 * h > e.x && x - 0.5 * h < e.x + e.w {
                            let (si0, si1) = (idx(x - 0.5 * h, e.x, cw, f.width), idx(x + 0.5 * h, e.x, cw, f.width));
                            for sj in sj0..=sj1 {
                                for &q in &f.data[sj * f.width + si0..=sj * f.width + si1] {
                                    v = v.max(q);
                                }
                            }
                        }
                        *o = v.clamp(0.0, 1.0);
                    }
                });
                s
            }
            None => Vec::new(),
        };
        let (bl_near, bl_far, gx, gy, stag_dir) = if raw_solid.is_empty() {
            (Vec::new(), Vec::new(), Vec::new(), Vec::new(), Vec::new())
        } else {
            let near_px = (air.scale * 0.045 / h).clamp(1.0, 4.5) as f32;
            let far_px = (air.scale * 0.28 / h).clamp(2.5, 22.0) as f32;
            let mut bn =
                Field::from_data(nx, ny, doodla_core::Rect::new(0.0, 0.0, nx as f64, ny as f64), raw_solid.clone());
            doodla_core::blur::gaussian_field(&mut bn, near_px, near_px, doodla_core::blur::Edge::Extend);
            let mut bf =
                Field::from_data(nx, ny, doodla_core::Rect::new(0.0, 0.0, nx as f64, ny as f64), raw_solid.clone());
            doodla_core::blur::gaussian_field(&mut bf, far_px, far_px, doodla_core::blur::Edge::Extend);
            let bn = bn.data;
            let bf = bf.data;
            let mut gx = vec![0f32; n];
            let mut gy = vec![0f32; n];
            let mut stag_dir = vec![[0f32; 2]; n];
            let stag_reach = (air.scale * 1.2).max(1e-6);
            for j in 0..ny {
                let y = y0 + j as f64 * h;
                let (ja, jb) = (j.saturating_sub(1), (j + 1).min(ny - 1));
                for i in 0..nx {
                    let (ia, ib) = (i.saturating_sub(1), (i + 1).min(nx - 1));
                    let c = j * nx + i;
                    gx[c] = (bf[j * nx + ib] - bf[j * nx + ia]) * 0.5;
                    gy[c] = (bf[jb * nx + i] - bf[ja * nx + i]) * 0.5;
                    if bf[c] > 1e-3 {
                        let x = x0 + i as f64 * h;
                        let (sx, sy) = stagnation_origin(spec.heat, x, y, stag_reach);
                        stag_dir[c] = [(x - sx) as f32, (y - sy) as f32];
                    }
                }
            }
            // Damp turbulence inside the solid so eddies don't punch through while keeping
            // the pooling boundary layer natural and active.
            for c in 0..n {
                turb_fac[c] *= (1.0 - raw_solid[c]).max(0.0);
            }
            (bn, bf, gx, gy, stag_dir)
        };

        // Turbulence: a stream function made of octaves of 3D gradient noise that
        // ride with the mean flow and evolve at their own turnover rate.
        let octs = air.octaves.max(1.0);
        let full = octs.floor() as usize;
        let frac = octs - full as f64;
        let mut octaves: Vec<(f64, f64, f64, u64)> = Vec::new(); // (length, weight, rate, seed)
        // Reference advection speed: use mean speed when sources share a direction,
        // or the horizontal wind with mean rise when hot and cool sources coexist.
        let (mvx, mvy) = air.mean_at(spec.heat, rx + rw * 0.5, ry + rh * 0.5);
        let vref_base = (air.wind * air.wind + air.rise * air.rise).sqrt();
        let vref = (mvx * mvx + mvy * mvy).sqrt().max(vref_base * 0.5).max(1e-6);
        let eddy_speed = air.turbulence * vref;
        let mut wsum = 0.0;
        for o in 0..=full {
            let w = if o < full { 1.0 } else { frac };
            if w <= 1e-6 {
                break;
            }
            let len = air.scale / 2f64.powi(o as i32);
            let weight = w * air.detail.powi(o as i32);
            // Smaller eddies turn over faster (Kolmogorov: τ ∝ ℓ^(2/3)).
            let tau = 0.9 * air.scale / eddy_speed.max(1e-6) * (len / air.scale).powf(2.0 / 3.0);
            octaves.push((
                len,
                weight,
                1.0 / tau.max(1e-6),
                doodla_core::rng::mix64(air.seed ^ ((o as u64 + 1) * 0x51ed_270b)),
            ));
            wsum += weight * weight;
        }
        // Stream function ψ = Σ w ℓ N(...): its curl has slope-of-noise magnitude per octave.
        let amp = eddy_speed / (NOISE_RMS_SLOPE * wsum.sqrt().max(1e-6));
        let (advx, advy) = (mvx, mvy);
        let rings = spec.rings;
        let has_turb = air.turbulence > 1e-6;
        let hf = h as f32;

        // Precompute per-octave progressive laminar ramps: large sweeping sinuous waves
        // develop first past `laminar`, followed smoothly by smaller rolling curls.
        let oct_envs: Vec<Vec<f32>> = if has_turb && use_cascade {
            (0..octaves.len())
                .map(|o| {
                    let lo = 0.25 + 0.55 * o as f32;
                    let hi = 1.55 + 0.85 * o as f32;
                    let inv_span = 1.0 / (hi - lo);
                    let mut e = vec![0f32; n];
                    for c in 0..n {
                        let u = ((lam_ratio[c] - lo) * inv_span).clamp(0.0, 1.0);
                        // Quintic smootherstep keeps both curl velocity and its shear gradient smooth.
                        let s = u * u * u * (u * (u * 6.0 - 15.0) + 10.0);
                        e[c] = s * turb_fac[c];
                    }
                    e
                })
                .collect()
        } else {
            Vec::new()
        };

        let slices: Vec<Vec<f32>> = par::map(spec.times.len(), |k| {
            let tau = spec.times[k];
            let mut v = mean.clone();
            if has_turb {
                let mut psi = vec![0f32; n];
                if use_cascade {
                    let mut oct_psi = vec![0f32; n];
                    for (o, &(len, w, rate, oct_seed)) in octaves.iter().enumerate() {
                        oct_psi.fill(0.0);
                        let inv_len = 1.0 / len;
                        let plane = ZPlane::new(oct_seed, tau * rate);
                        plane.add_grid(
                            (x0 - advx * tau) * inv_len,
                            h * inv_len,
                            nx,
                            (y0 - advy * tau) * inv_len,
                            h * inv_len,
                            ny,
                            (w * len) as f32,
                            &mut oct_psi,
                        );
                        let oe = &oct_envs[o];
                        for c in 0..n {
                            psi[c] += oct_psi[c] * oe[c];
                        }
                    }
                } else {
                    for &(len, w, rate, oct_seed) in &octaves {
                        let inv_len = 1.0 / len;
                        let plane = ZPlane::new(oct_seed, tau * rate);
                        plane.add_grid(
                            (x0 - advx * tau) * inv_len,
                            h * inv_len,
                            nx,
                            (y0 - advy * tau) * inv_len,
                            h * inv_len,
                            ny,
                            (w * len) as f32,
                            &mut psi,
                        );
                    }
                    for c in 0..n {
                        psi[c] *= turb_fac[c];
                    }
                }
                let k2 = (amp / (2.0 * h)) as f32;
                for j in 0..ny {
                    let (ja, jb) = (j.saturating_sub(1), (j + 1).min(ny - 1));
                    let r_a = &psi[ja * nx..];
                    let r_m = &psi[j * nx..];
                    let r_b = &psi[jb * nx..];
                    let v_row = &mut v[j * nx * 2..(j + 1) * nx * 2];
                    for i in 0..nx {
                        let (ia, ib) = (i.saturating_sub(1), (i + 1).min(nx - 1));
                        let dpy = r_b[i] - r_a[i];
                        let dpx = r_m[ib] - r_m[ia];
                        // Curl of ψ: (∂ψ/∂y, −∂ψ/∂x) — strictly divergence-free.
                        v_row[i * 2] += k2 * dpy;
                        v_row[i * 2 + 1] -= k2 * dpx;
                    }
                }
            }

            if !rings.is_empty() {
                let tauf = (tau - spec.t) as f32;
                for j in 0..ny {
                    let y = (y0 + j as f64 * h) as f32;
                    let v_row = &mut v[j * nx * 2..(j + 1) * nx * 2];
                    for i in 0..nx {
                        let x = (x0 + i as f64 * h) as f32;
                        let (mut vx, mut vy) = (v_row[i * 2], v_row[i * 2 + 1]);
                        for ring in rings {
                            ring.add_at(tauf, x, y, hf, &mut vx, &mut vy);
                        }
                        v_row[i * 2] = vx;
                        v_row[i * 2 + 1] = vy;
                    }
                }
            }

            if !bl_far.is_empty() {
                let split_scale = (air.scale * 0.22).max(1.0) as f32;
                for c in 0..n {
                    let bf = bl_far[c];
                    let bn = bl_near[c];
                    if bf <= 1e-3 && bn <= 1e-4 {
                        continue;
                    }
                    let (vx, vy) = (v[c * 2], v[c * 2 + 1]);
                    // Deep inside solid: still air.
                    if raw_solid[c] > 0.72 {
                        let keep = (1.0 - raw_solid[c]).max(0.0) * 0.15;
                        v[c * 2] = vx * keep;
                        v[c * 2 + 1] = vy * keep;
                        continue;
                    }
                    let (nxv, nyv) = (-gx[c], -gy[c]);
                    let gl = (nxv * nxv + nyv * nyv).sqrt();
                    if gl < 1e-6 {
                        let keep = (1.0 - bn).max(0.0);
                        v[c * 2] = vx * keep;
                        v[c * 2 + 1] = vy * keep;
                        continue;
                    }
                    let (ux, uy) = (nxv / gl, nyv / gl);
                    let vn = vx * ux + vy * uy;
                    let speed = (vx * vx + vy * vy).sqrt();
                    if vn < 0.0 {
                        // Incoming flow: deflect smoothly into a tangent boundary jet.
                        // Smooth ramp across the wide deflection layer, reaching full
                        // slip well before the solid surface so smoke pools and spreads.
                        let deflect = ((bf * 2.2).max(bn * 2.6)).clamp(0.0, 1.0);
                        let deflect = deflect * deflect * (3.0 - 2.0 * deflect);
                        let (tx, ty) = (vx - vn * ux, vy - vn * uy);
                        // Surface tangent unit vector (-uy, ux), signed away from the
                        // plume's stagnation axis so flat shelves split smoke cleanly left & right.
                        let (stx, sty) = (-uy, ux);
                        let sd = stag_dir[c];
                        let proj = sd[0] * stx + sd[1] * sty;
                        let split_s = (proj / split_scale).clamp(-1.0, 1.0);
                        // Smooth S-curve so directly at the stagnation point horizontal
                        // outflow starts gently and ramps up to a strong ceiling jet.
                        let split_u = split_s * (1.5 - 0.5 * split_s * split_s);
                        // Head-on alignment: 1 when hitting flat surface perpendicularly,
                        // 0 when grazing a curved side.
                        let head_on = (-vn / speed.max(1e-6)).clamp(0.0, 1.0);
                        let jet_speed = speed * (0.62 + 0.18 * bf.min(0.5));
                        let (bx, by) =
                            (tx + stx * split_u * head_on * jet_speed, ty + sty * split_u * head_on * jet_speed);
                        let blen = (bx * bx + by * by).sqrt();
                        let (nvx, nvy) = if blen > 1e-6 {
                            // Keep full speed when deflected along the surface; gently slow
                            // right at the exact stagnation center so smoke pools smoothly.
                            let pool_speed = jet_speed * (0.35 + 0.65 * (blen / jet_speed.max(1e-6)).min(1.0));
                            (bx / blen * pool_speed, by / blen * pool_speed)
                        } else {
                            (0.0, 0.0)
                        };
                        // Tiny outward push right at the inner skin to keep smoke clear of solid.
                        let push = (bn * 1.2).clamp(0.0, 1.0) * (-vn) * 0.06;
                        v[c * 2] = vx + (nvx - vx) * deflect + ux * push;
                        v[c * 2 + 1] = vy + (nvy - vy) * deflect + uy * push;
                    } else if bn > 0.02 {
                        // Lee side immediately behind solid: slow wake so smoke wraps
                        // around edges rather than pulling through the obstacle.
                        let wake = (1.0 - bn * 0.85).max(0.15);
                        v[c * 2] = vx * wake;
                        v[c * 2 + 1] = vy * wake;
                    }
                }
            }
            let mut out = vec![0f32; n * NODE];
            let ih = (1.0 / h) as f32;
            for j in 0..ny {
                let (ja, jb) = (j.saturating_sub(1), (j + 1).min(ny - 1));
                let sy = ih / (jb - ja).max(1) as f32;
                for i in 0..nx {
                    let (ia, ib) = (i.saturating_sub(1), (i + 1).min(nx - 1));
                    let sx = ih / (ib - ia).max(1) as f32;
                    let c = j * nx + i;
                    let (l, r) = ((j * nx + ia) * 2, (j * nx + ib) * 2);
                    let (u, d) = ((ja * nx + i) * 2, (jb * nx + i) * 2);
                    out[c * NODE..(c + 1) * NODE].copy_from_slice(&[
                        v[c * 2],
                        v[c * 2 + 1],
                        (v[r] - v[l]) * sx,
                        (v[d] - v[u]) * sy,
                        (v[r + 1] - v[l + 1]) * sx,
                        (v[d + 1] - v[u + 1]) * sy,
                    ]);
                }
            }
            out
        });

        Wind {
            x0: x0 as f32,
            y0: y0 as f32,
            inv_h: (1.0 / h) as f32,
            nx,
            ny,
            slices,
            solid: bl_near,
            raw_solid,
            spread_scale,
            uniform_spread,
        }
    }

    #[inline(always)]
    fn cell(&self, x: f32, y: f32) -> (usize, usize, f32, f32) {
        let gx = ((x - self.x0) * self.inv_h).clamp(0.0, (self.nx - 1) as f32 - 1e-3);
        let gy = ((y - self.y0) * self.inv_h).clamp(0.0, (self.ny - 1) as f32 - 1e-3);
        let (i, j) = (gx as usize, gy as usize);
        (i, j, gx - i as f32, gy - j as f32)
    }

    /// Raw slice buffer for step `k`, for hoisted access in hot tracer loops.
    #[inline(always)]
    pub fn slice(&self, k: usize) -> &[f32] {
        &self.slices[k]
    }

    /// Velocity sampled from a pre-fetched slice buffer at a document position.
    #[inline(always)]
    pub fn at_slice(&self, s: &[f32], x: f32, y: f32) -> [f32; 2] {
        let (i, j, fx, fy) = self.cell(x, y);
        let a = (j * self.nx + i) * NODE;
        let b = a + self.nx * NODE;
        let r0 = &s[a..a + 2 * NODE];
        let r1 = &s[b..b + 2 * NODE];
        let vx0 = (r0[NODE] - r0[0]).mul_add(fx, r0[0]);
        let vx1 = (r1[NODE] - r1[0]).mul_add(fx, r1[0]);
        let vy0 = (r0[NODE + 1] - r0[1]).mul_add(fx, r0[1]);
        let vy1 = (r1[NODE + 1] - r1[1]).mul_add(fx, r1[1]);
        [(vx1 - vx0).mul_add(fy, vx0), (vy1 - vy0).mul_add(fy, vy0)]
    }

    /// Velocity and spatial gradient `[dvx/dx, dvx/dy, dvy/dx, dvy/dy]` from a
    /// pre-fetched slice, both interpolated bilinearly (so both are continuous).
    #[inline(always)]
    pub fn at_grad_slice(&self, s: &[f32], x: f32, y: f32) -> ([f32; 2], [f32; 4]) {
        let (i, j, fx, fy) = self.cell(x, y);
        let a = (j * self.nx + i) * NODE;
        let b = a + self.nx * NODE;
        let (n00, n10) = (&s[a..a + NODE], &s[a + NODE..a + 2 * NODE]);
        let (n01, n11) = (&s[b..b + NODE], &s[b + NODE..b + 2 * NODE]);
        let mut o = [0f32; NODE];
        for (k, v) in o.iter_mut().enumerate() {
            let p0 = (n10[k] - n00[k]).mul_add(fx, n00[k]);
            let p1 = (n11[k] - n01[k]).mul_add(fx, n01[k]);
            *v = (p1 - p0).mul_add(fy, p0);
        }
        ([o[0], o[1]], [o[2], o[3], o[4], o[5]])
    }

    /// Velocity in slice `k` at a document position.
    #[inline]
    pub fn at(&self, k: usize, x: f32, y: f32) -> [f32; 2] {
        self.at_slice(&self.slices[k], x, y)
    }

    /// Velocity in slice `k` and its spatial gradient `[dvx/dx, dvx/dy, dvy/dx, dvy/dy]`.
    #[inline]
    pub fn at_grad(&self, k: usize, x: f32, y: f32) -> ([f32; 2], [f32; 4]) {
        self.at_grad_slice(&self.slices[k], x, y)
    }

    /// Whether this wind grid has any obstacles.
    #[inline(always)]
    pub fn has_obstacle(&self) -> bool {
        !self.solid.is_empty()
    }

    /// Grid cell size in document units.
    #[inline(always)]
    pub fn cell_size(&self) -> f32 {
        1.0 / self.inv_h
    }

    /// Obstacle solidity (blurred) at a position; 0 when there are no obstacles.
    #[inline]
    pub fn solid(&self, x: f32, y: f32) -> f32 {
        if self.solid.is_empty() {
            return 0.0;
        }
        let (i, j, fx, fy) = self.cell(x, y);
        let s = &self.solid;
        let a = j * self.nx + i;
        let b = a + self.nx;
        let p0 = (s[a + 1] - s[a]).mul_add(fx, s[a]);
        let p1 = (s[b + 1] - s[b]).mul_add(fx, s[b]);
        (p1 - p0).mul_add(fy, p0)
    }

    /// Unblurred obstacle solidity at a position; 0 when there are no obstacles.
    #[inline]
    pub fn raw_solid(&self, x: f32, y: f32) -> f32 {
        if self.raw_solid.is_empty() {
            return 0.0;
        }
        let (i, j, fx, fy) = self.cell(x, y);
        let s = &self.raw_solid;
        let a = j * self.nx + i;
        let b = a + self.nx;
        let p0 = (s[a + 1] - s[a]).mul_add(fx, s[a]);
        let p1 = (s[b + 1] - s[b]).mul_add(fx, s[b]);
        (p1 - p0).mul_add(fy, p0)
    }

    /// Local lateral spread multiplier from source temperature at `(x, y)`.
    #[inline(always)]
    pub fn spread_factor(&self, x: f32, y: f32) -> f32 {
        if self.spread_scale.is_empty() {
            return self.uniform_spread;
        }
        let (i, j, fx, fy) = self.cell(x, y);
        let s = &self.spread_scale;
        let a = j * self.nx + i;
        let b = a + self.nx;
        let p0 = (s[a + 1] - s[a]).mul_add(fx, s[a]);
        let p1 = (s[b + 1] - s[b]).mul_add(fx, s[b]);
        (p1 - p0).mul_add(fy, p0)
    }

    /// Number of slices.
    pub fn len(&self) -> usize {
        self.slices.len()
    }

    /// Whether there are no slices.
    pub fn is_empty(&self) -> bool {
        self.slices.is_empty()
    }
}
