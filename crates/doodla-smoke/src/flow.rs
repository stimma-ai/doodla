//! The air the smoke moves in: wind, buoyant rise, curl-noise turbulence at several
//! scales and deflection around obstacles, sampled on a coarse grid at a fixed set of
//! times so the tracer can read velocity with two bilinear lookups.

use doodla_core::noise::Noise;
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
    /// Temperature multiplier of the rise.
    pub temperature: f64,
}

/// Velocity on a grid at times `t - k * dt` for `k = 0..=steps`.
pub struct Wind {
    x0: f32,
    y0: f32,
    inv_h: f32,
    nx: usize,
    ny: usize,
    /// One slice per time, `nx * ny` interleaved (vx, vy) pairs.
    slices: Vec<Vec<f32>>,
    /// Solidity of obstacles on the same grid (empty when there are none).
    solid: Vec<f32>,
}

/// Rise multiplier at `(x, y)` from the sources' temperatures: each source's heat
/// fills the column above and around it, blended by horizontal distance.
fn temperature_at(heat: &[Heat], x: f64, _y: f64, reach: f64) -> f64 {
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
        let w = 1.0 / (1.0 + dx * dx * dx * dx);
        num += w * h.temperature;
        den += w;
    }
    num / den.max(1e-12)
}

impl Air {
    /// The mean (non-turbulent) velocity at a point, in document units per second,
    /// y down.
    pub fn mean_at(&self, heat: &[Heat], x: f64, y: f64) -> (f64, f64) {
        let t = temperature_at(heat, x, y, self.scale.max(1e-6));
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
    /// Region the grid covers, document units (x, y, w, h).
    pub region: [f64; 4],
    /// Grid cell size, document units.
    pub cell: f64,
    /// Time of the image.
    pub t: f64,
    /// Time step between slices.
    pub dt: f64,
    /// Number of steps (slices = steps + 1).
    pub steps: usize,
}

const NOISE_RMS_SLOPE: f64 = 1.25;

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

        // Static per-cell quantities: mean flow and the turbulence envelope.
        let mut mean = vec![0f32; n * 2];
        let mut env = vec![0f32; n];
        par::rows_mut(&mut mean, nx * 2, |j, row| {
            let y = y0 + j as f64 * h;
            for i in 0..nx {
                let x = x0 + i as f64 * h;
                let (vx, vy) = air.mean_at(spec.heat, x, y);
                row[i * 2] = vx as f32;
                row[i * 2 + 1] = vy as f32;
            }
        });
        par::rows_mut(&mut env, nx, |j, row| {
            let y = y0 + j as f64 * h;
            for (i, o) in row.iter_mut().enumerate() {
                let x = x0 + i as f64 * h;
                let d = (spec.source_distance)(x, y);
                let r = if air.laminar > 0.0 { (d / air.laminar).clamp(0.0, 1.0) } else { 1.0 };
                // Smooth onset: a laminar thread first wavers, then breaks into curls.
                *o = (r * r * (3.0 - 2.0 * r)) as f32;
            }
        });

        // Obstacles: solidity blurred into a boundary layer, and its gradient.
        let solid = match &spec.obstacle {
            Some(f) => {
                let mut s = vec![0f32; n];
                par::rows_mut(&mut s, nx, |j, row| {
                    let y = y0 + j as f64 * h;
                    for (i, o) in row.iter_mut().enumerate() {
                        *o = f.sample(x0 + i as f64 * h, y).clamp(0.0, 1.0);
                    }
                });
                s
            }
            None => Vec::new(),
        };
        let layer_px = (air.scale * 0.05 / h).clamp(1.0, 6.0) as f32;
        let (bl, gx, gy) = if solid.is_empty() {
            (Vec::new(), Vec::new(), Vec::new())
        } else {
            let mut b = Field::from_data(nx, ny, doodla_core::Rect::new(0.0, 0.0, nx as f64, ny as f64), solid.clone());
            doodla_core::blur::gaussian_field(&mut b, layer_px, layer_px, doodla_core::blur::Edge::Extend);
            let b = b.data;
            let mut gx = vec![0f32; n];
            let mut gy = vec![0f32; n];
            for j in 0..ny {
                for i in 0..nx {
                    let at = |ii: usize, jj: usize| b[jj * nx + ii];
                    gx[j * nx + i] = (at((i + 1).min(nx - 1), j) - at(i.saturating_sub(1), j)) * 0.5;
                    gy[j * nx + i] = (at(i, (j + 1).min(ny - 1)) - at(i, j.saturating_sub(1))) * 0.5;
                }
            }
            (b, gx, gy)
        };

        // Turbulence: a stream function made of octaves of 3D gradient noise that
        // ride with the mean flow and evolve at their own turnover rate.
        let octs = air.octaves.max(1.0);
        let full = octs.floor() as usize;
        let frac = octs - full as f64;
        let mut octaves: Vec<(f64, f64, f64, Noise)> = Vec::new(); // (length, weight, rate, noise)
        let (mvx, mvy) = air.mean_at(spec.heat, rx + rw * 0.5, ry + rh * 0.5);
        let vref = (mvx * mvx + mvy * mvy).sqrt().max(1e-6);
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
                Noise::new(doodla_core::rng::mix64(air.seed ^ ((o as u64 + 1) * 0x51ed_270b))),
            ));
            wsum += weight * weight;
        }
        // Stream function ψ = Σ w ℓ N(...): its curl has slope-of-noise magnitude per octave.
        let amp = eddy_speed / (NOISE_RMS_SLOPE * wsum.sqrt().max(1e-6));
        let (advx, advy) = (mvx, mvy);

        let slices: Vec<Vec<f32>> = par::map(spec.steps + 1, |k| {
            let tau = spec.t - k as f64 * spec.dt;
            let mut psi = vec![0f32; n];
            for j in 0..ny {
                let y = y0 + j as f64 * h - advy * tau;
                for i in 0..nx {
                    let x = x0 + i as f64 * h - advx * tau;
                    let mut s = 0.0f32;
                    for (len, w, rate, nz) in &octaves {
                        s += (*w * *len) as f32 * nz.gradient3(x / len, y / len, tau * rate);
                    }
                    psi[j * nx + i] = s;
                }
            }
            let mut v = mean.clone();
            let k2 = (amp / (2.0 * h)) as f32;
            for j in 0..ny {
                let (ja, jb) = (j.saturating_sub(1), (j + 1).min(ny - 1));
                for i in 0..nx {
                    let (ia, ib) = (i.saturating_sub(1), (i + 1).min(nx - 1));
                    let e = env[j * nx + i] * k2;
                    let dpy = psi[jb * nx + i] - psi[ja * nx + i];
                    let dpx = psi[j * nx + ib] - psi[j * nx + ia];
                    // Curl of ψ: (∂ψ/∂y, −∂ψ/∂x).
                    v[(j * nx + i) * 2] += e * dpy;
                    v[(j * nx + i) * 2 + 1] -= e * dpx;
                }
            }
            if !bl.is_empty() {
                for c in 0..n {
                    let b = bl[c];
                    if b <= 1e-4 {
                        continue;
                    }
                    let (nxv, nyv) = (-gx[c], -gy[c]);
                    let gl = (nxv * nxv + nyv * nyv).sqrt();
                    let (vx, vy) = (v[c * 2], v[c * 2 + 1]);
                    let speed = (vx * vx + vy * vy).sqrt();
                    if gl < 1e-6 {
                        // Deep inside: still air.
                        let k = (1.0 - b).max(0.0);
                        v[c * 2] = vx * k;
                        v[c * 2 + 1] = vy * k;
                        continue;
                    }
                    let (ux, uy) = (nxv / gl, nyv / gl);
                    let vn = vx * ux + vy * uy;
                    let block = (b * 2.2).min(1.0);
                    if vn < 0.0 {
                        // Remove the part heading into the obstacle and turn it along
                        // the surface, keeping the speed.
                        let (tx, ty) = (vx - vn * ux, vy - vn * uy);
                        let tl = (tx * tx + ty * ty).sqrt();
                        let (nvx, nvy) = if tl > 1e-6 {
                            (tx / tl * speed, ty / tl * speed)
                        } else {
                            // Head-on: split by the sign of a fixed tangent.
                            (-uy * speed, ux * speed)
                        };
                        v[c * 2] = vx + (nvx - vx) * block;
                        v[c * 2 + 1] = vy + (nvy - vy) * block;
                    }
                }
            }
            v
        });

        Wind {
            x0: x0 as f32,
            y0: y0 as f32,
            inv_h: (1.0 / h) as f32,
            nx,
            ny,
            slices,
            solid: if solid.is_empty() { Vec::new() } else { bl },
        }
    }

    #[inline]
    fn cell(&self, x: f32, y: f32) -> (usize, usize, f32, f32) {
        let gx = ((x - self.x0) * self.inv_h).clamp(0.0, (self.nx - 1) as f32 - 1e-3);
        let gy = ((y - self.y0) * self.inv_h).clamp(0.0, (self.ny - 1) as f32 - 1e-3);
        let (i, j) = (gx as usize, gy as usize);
        (i, j, gx - i as f32, gy - j as f32)
    }

    /// Velocity in slice `k` at a document position.
    #[inline]
    pub fn at(&self, k: usize, x: f32, y: f32) -> [f32; 2] {
        let s = &self.slices[k];
        let (i, j, fx, fy) = self.cell(x, y);
        let a = (j * self.nx + i) * 2;
        let b = a + self.nx * 2;
        let lerp = |p: f32, q: f32, t: f32| p + (q - p) * t;
        let vx = lerp(lerp(s[a], s[a + 2], fx), lerp(s[b], s[b + 2], fx), fy);
        let vy = lerp(lerp(s[a + 1], s[a + 3], fx), lerp(s[b + 1], s[b + 3], fx), fy);
        [vx, vy]
    }

    /// Velocity in slice `k` and its spatial gradient `[dvx/dx, dvx/dy, dvy/dx, dvy/dy]`.
    #[inline]
    pub fn at_grad(&self, k: usize, x: f32, y: f32) -> ([f32; 2], [f32; 4]) {
        let s = &self.slices[k];
        let (i, j, fx, fy) = self.cell(x, y);
        let a = (j * self.nx + i) * 2;
        let b = a + self.nx * 2;
        let lerp = |p: f32, q: f32, t: f32| p + (q - p) * t;
        let (x00, x10, x01, x11) = (s[a], s[a + 2], s[b], s[b + 2]);
        let (y00, y10, y01, y11) = (s[a + 1], s[a + 3], s[b + 1], s[b + 3]);
        let vx = lerp(lerp(x00, x10, fx), lerp(x01, x11, fx), fy);
        let vy = lerp(lerp(y00, y10, fx), lerp(y01, y11, fx), fy);
        let ih = self.inv_h;
        let g = [
            lerp(x10 - x00, x11 - x01, fy) * ih,
            lerp(x01 - x00, x11 - x10, fx) * ih,
            lerp(y10 - y00, y11 - y01, fy) * ih,
            lerp(y01 - y00, y11 - y10, fx) * ih,
        ];
        ([vx, vy], g)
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
        let lerp = |p: f32, q: f32, t: f32| p + (q - p) * t;
        lerp(lerp(s[a], s[a + 1], fx), lerp(s[b], s[b + 1], fx), fy)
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
