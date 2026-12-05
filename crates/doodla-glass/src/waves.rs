//! Moving surfaces: water (wind waves and rings spreading from points) and the
//! rising, shimmering air over something hot.
//!
//! Heights are in pixels on a `w x h` grid. `t` is time in seconds.

use crate::optics::smoothstep;
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::par;
use doodla_core::rng::{hash1, unit_f32};

/// A water surface. Lengths are in pixels.
#[derive(Clone, Debug, PartialEq)]
pub struct WaterSpec {
    /// Typical wavelength of the wind waves.
    pub scale: f32,
    /// How rough the water is, 0 still to 1 choppy.
    pub waves: f32,
    /// Direction the wind blows, radians.
    pub angle: f32,
    /// Centers of ring ripples (a drop, a touch).
    pub points: Vec<[f32; 2]>,
    /// Wavelength of the rings.
    pub ripple: f32,
    /// Height of the rings, 0..1 (relative to their wavelength).
    pub ripple_height: f32,
    /// Time, seconds.
    pub t: f32,
    /// Seed.
    pub seed: u64,
    /// Offset of the grid's top-left pixel from the document's, so the waves stay
    /// put in document space when only part of it is rendered.
    pub origin: [f32; 2],
}

const N_WAVES: usize = 12;

/// The wind waves: wave vectors, phases at time `t`, amplitudes and the per-pixel
/// rotation steps along x.
struct Spectrum {
    kx: [f32; N_WAVES],
    ky: [f32; N_WAVES],
    ph_t: [f32; N_WAVES],
    amp: [f32; N_WAVES],
    dcx: [f32; N_WAVES],
    dsx: [f32; N_WAVES],
}

fn spectrum(spec: &WaterSpec) -> Spectrum {
    let scale = spec.scale.max(1.0);
    let t = spec.t;
    let waves = spec.waves.max(0.0);
    let mut kx = [0.0f32; N_WAVES];
    let mut ky = [0.0f32; N_WAVES];
    let mut ph_t = [0.0f32; N_WAVES];
    let mut amp = [0.0f32; N_WAVES];
    let mut dcx = [1.0f32; N_WAVES];
    let mut dsx = [0.0f32; N_WAVES];

    if waves > 0.0 {
        // Golden-ratio stratified angles + log-spaced wavelengths across 0.25..0.85 * scale.
        const PHI_FRAC: f32 = 0.618_034;
        let mut curv_sq_sum = 0.0f32;
        let mut raw_amp = [0.0f32; N_WAVES];
        let mut raw_kk = [0.0f32; N_WAVES];
        for k in 0..N_WAVES {
            let hh = hash1(spec.seed ^ 0x5e11_a7e2, k as i64);
            let u0 = unit_f32(hh);
            let u1 = unit_f32(hh.rotate_left(21));
            let u2 = unit_f32(hh.rotate_left(42));
            // Stratified direction around the circle so wave crests cross cleanly.
            let base_ang = (k as f32 + 0.25 + 0.5 * u0) / N_WAVES as f32 * std::f32::consts::TAU;
            // Mildly bias wave energy along the wind while keeping strong cross-waves.
            let dir = spec.angle + base_ang;
            let wind_align = 0.72 + 0.28 * base_ang.cos().abs();
            // Log-spaced wavelengths from 0.25 * scale to 0.85 * scale so `scale` matches
            // natural pool caustic cell spacing and multiple cells fit in smaller frames.
            let frac = (k as f32 * PHI_FRAC + u1 * 0.25).fract();
            let lambda = scale * 0.25 * (0.85f32 / 0.25).powf(frac);
            let nyq = smoothstep(2.5, 6.0, lambda);
            let kk = std::f32::consts::TAU / lambda;
            // Deep-water dispersion: a wave of `scale` travels its own length in ~1 s.
            let omega = std::f32::consts::TAU * (scale / lambda).sqrt();
            // Weight curvature strongest in the medium band so caustic cells are well-defined
            // and interconnected into a clean cellular web.
            let band_w = 0.65 + 0.55 * (1.0 - (frac - 0.4).abs()).max(0.0);
            let c_target = band_w * wind_align * nyq;
            let a = c_target / (scale * kk * kk);
            raw_amp[k] = a;
            raw_kk[k] = kk;
            curv_sq_sum += (a * kk * kk).powi(2);

            let (sd, cd) = dir.sin_cos();
            kx[k] = kk * cd;
            ky[k] = kk * sd;
            let (ds, dc) = kx[k].sin_cos();
            dsx[k] = ds;
            dcx[k] = dc;
            // In f64 and folded into one turn, so late frames keep their precision.
            let tau = std::f64::consts::TAU;
            ph_t[k] = ((u2 as f64) * tau - omega as f64 * t as f64).rem_euclid(tau) as f32;
        }
        // Calibrate RMS curvature so peak wave crests sit right at the fold-caustic focus
        // (alpha * D * kappa_rms ~ 0.45 at default waves=0.55, depth=140mm, scale=60mm):
        // sharp thin bright caustic lines with soft dimmer cells between, without exploding
        // into double-walled crossover loops when waves are choppy.
        let curv_rms = (0.5 * curv_sq_sum).sqrt().max(1e-9);
        let w_eff = waves / (1.0 + 1.15 * waves);
        let target_rms = 2.08 * w_eff / scale;
        let gain = target_rms / curv_rms;
        for k in 0..N_WAVES {
            amp[k] = raw_amp[k] * gain;
            let _ = raw_kk[k];
        }
    }

    Spectrum { kx, ky, ph_t, amp, dcx, dsx }
}

/// The steepest slope the surface can have with `n_points` ring centers.
pub fn water_max_slope(spec: &WaterSpec, n_points: usize) -> f32 {
    let sp = spectrum(spec);
    let mut s = 0.0f32;
    for k in 0..N_WAVES {
        s += sp.amp[k].abs() * sp.kx[k].hypot(sp.ky[k]);
    }
    let rh = spec.ripple_height.max(0.0);
    if n_points > 0 && rh > 0.0 {
        let rl = spec.ripple.max(1.0);
        let ring_amp = rh * rl * 0.075;
        s += n_points as f32 * ring_amp * (std::f32::consts::TAU / rl + 2.5 / rl);
    }
    s
}

/// Heights of a water surface.
///
/// Wind waves are a multi-directional spectrum of crossing gravity/capillary waves
/// calibrated so their curvature focuses sunlight into a sharp cellular web of
/// caustics on the bottom rather than over-focused blobs. Evaluated with row-wise
/// angle-addition stepping (zero trig calls in the inner pixel loop) and
/// band-limited for preview fidelity.
pub fn water_height(spec: &WaterSpec, w: usize, h: usize) -> Vec<f32> {
    let t = spec.t;
    let waves = spec.waves.max(0.0);

    // Build a 12-component crossing wave spectrum. Directions span all angles with a
    // mild wind bias so crests intersect at varied angles, producing natural cellular
    // caustic networks instead of parallel bars or round noise blobs.
    let Spectrum { kx, ky, ph_t, amp, dcx, dsx } = spectrum(spec);

    let rings: Vec<[f32; 2]> = spec.points.clone();
    let rl = spec.ripple.max(1.0);
    let rk = std::f32::consts::TAU / rl;
    let speed = rl * 1.6;
    let front = rl * 5.0 + speed * t.max(0.0);
    let front2 = front * front;
    let ramp = rl * 2.0;
    let inv_ramp = 1.0 / ramp;
    let inv_settle2 = 1.0 / (rl * 1.2).powi(2);
    let ring_phase = ((rk * speed) as f64 * t as f64).rem_euclid(std::f64::consts::TAU) as f32;
    let rh = spec.ripple_height.max(0.0);
    let ring_amp = rh * rl * 0.075;
    let has_rings = !rings.is_empty() && rh > 0.0;

    let mut out = vec![0.0f32; w * h];
    if waves <= 0.0 && !has_rings {
        return out;
    }

    const BLOCK: usize = 64;
    // Waves live in document pixels; blocks start on document columns.
    let (ox, oy) = (spec.origin[0].round() as i64, spec.origin[1].round() as i64);
    let phase = ox.rem_euclid(BLOCK as i64) as usize;
    par::rows_mut(&mut out, w, |y, row| {
        let fy = y as f32 + 0.5;
        if waves > 0.0 {
            let wy = (y as i64 + oy) as f32 + 0.5;
            let mut row_ph = [0.0f32; N_WAVES];
            for k in 0..N_WAVES {
                row_ph[k] = ky[k] * wy + ph_t[k];
            }
            let mut x0 = 0;
            while x0 < w {
                let x1 = if x0 == 0 && phase > 0 { BLOCK - phase } else { x0 + BLOCK }.min(w);
                let fx0 = (x0 as i64 + ox) as f32 + 0.5;
                let mut sv = [0.0f32; N_WAVES];
                let mut cv = [0.0f32; N_WAVES];
                for k in 0..N_WAVES {
                    let (s, c) = (kx[k] * fx0 + row_ph[k]).sin_cos();
                    sv[k] = s;
                    cv[k] = c;
                }
                for o in &mut row[x0..x1] {
                    let mut z = 0.0f32;
                    for k in 0..N_WAVES {
                        z += amp[k] * sv[k];
                        let ns = sv[k] * dcx[k] + cv[k] * dsx[k];
                        let nc = cv[k] * dcx[k] - sv[k] * dsx[k];
                        sv[k] = ns;
                        cv[k] = nc;
                    }
                    *o = z;
                }
                x0 = x1;
            }
        }
        if has_rings {
            for p in &rings {
                let dy = fy - p[1];
                let dy2 = dy * dy;
                if dy2 >= front2 {
                    continue;
                }
                let max_dx = (front2 - dy2).sqrt();
                let xa = ((p[0] - max_dx).floor().max(0.0)) as usize;
                let xb = ((p[0] + max_dx).ceil().min((w - 1) as f32)).max(0.0) as usize;
                for (x, o) in row.iter_mut().enumerate().take(xb + 1).skip(xa) {
                    let dx = x as f32 + 0.5 - p[0];
                    let r2 = dx * dx + dy2;
                    if r2 >= front2 {
                        continue;
                    }
                    let r = r2.sqrt();
                    let lead = ((front - r) * inv_ramp).clamp(0.0, 1.0);
                    let lead = lead * lead * (3.0 - 2.0 * lead);
                    let spread = (rl / (r + rl)).sqrt();
                    let settle = 1.0 - (-r2 * inv_settle2).exp() * 0.7;
                    *o += ring_amp * (rk * r - ring_phase).cos() * lead * spread * settle;
                }
            }
        }
    });
    out
}

/// Rising hot air. Lengths are in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HazeSpec {
    /// Size of the eddies across the rise.
    pub scale: f32,
    /// Direction the air rises, radians (`-PI/2` is up the canvas).
    pub rise: f32,
    /// How much the shimmer fades away from the heat source, 0 even to 1 only near it.
    pub falloff: f32,
    /// Time, seconds.
    pub t: f32,
    /// Seed.
    pub seed: u64,
    /// Offset of the grid's top-left pixel from the document's.
    pub origin: [f32; 2],
    /// Size of the document in pixels: the heat rises from its edge.
    pub canvas: [f32; 2],
}

/// A height field whose slopes are about one (so a refracting thickness of `d`
/// pixels displaces by about `d / 3`), strongest at the edge the air rises from.
pub fn haze_height(spec: &HazeSpec, w: usize, h: usize) -> Vec<f32> {
    let scale = spec.scale.max(1.0);
    let noise = Noise::new(spec.seed ^ 0x4ea7);
    let (s, c) = spec.rise.sin_cos();
    let t = spec.t;
    let (cw, ch) = if spec.canvas[0] > 0.0 && spec.canvas[1] > 0.0 {
        (spec.canvas[0], spec.canvas[1])
    } else {
        (w as f32, h as f32)
    };
    let corners = [(0.0f32, 0.0f32), (cw, 0.0), (0.0, ch), (cw, ch)];
    let along: Vec<f32> = corners.iter().map(|&(x, y)| x * c + y * s).collect();
    let lo = along.iter().fold(f32::MAX, |a, &b| a.min(b));
    let hi = along.iter().fold(f32::MIN, |a, &b| a.max(b));
    let inv_span = 1.0 / (hi - lo).max(1.0);
    let falloff = spec.falloff.clamp(0.0, 1.0);
    let k = scale / std::f32::consts::TAU;
    // The air is smooth at the pixel scale: evaluate on a coarse grid (step 4 when
    // scale is large, step 2 otherwise) and upsample with C1 Catmull-Rom bicubic
    // interpolation so the height gradients are continuous across coarse cell boundaries.
    let step: usize = if scale >= 16.0 { 4 } else { 2 };
    // Cells are 1.8 scale along and one scale across (a quadratic mean of 1.24 scale),
    // seen through grid nodes `step` pixels apart.
    let cell = 1.236 * scale as f64 / step as f64;
    let step_f = step as f32;
    let inv_step = 1.0 / step_f;
    // The coarse grid sits on document pixels (padded by 1 node on every side for bicubic
    // support), so any region samples the exact same nodes as the full render.
    let (ox, oy) = (spec.origin[0].round() as i64, spec.origin[1].round() as i64);
    let (i0, j0) = (ox.div_euclid(step as i64), oy.div_euclid(step as i64));
    let (sx, sy) = ((ox - i0 * step as i64) as usize, (oy - j0 * step as i64) as usize);
    let (i_base, j_base) = (i0 - 1, j0 - 1);
    let (gw, gh) = ((sx + w) / step + 4, (sy + h) / step + 4);
    let mut coarse = vec![0.0f32; gw * gh];
    par::rows_mut(&mut coarse, gw, |y, row| {
        let fy = ((j_base + y as i64) * step as i64) as f32 + 0.5;
        for (x, o) in row.iter_mut().enumerate() {
            let fx = ((i_base + x as i64) * step as i64) as f32 + 0.5;
            let a = fx * c + fy * s;
            let b = -fx * s + fy * c;
            let n = noise.fbm3_px(
                NoiseKind::Simplex,
                ((a - t * scale * 2.2) / (scale * 1.8)) as f64,
                (b / scale) as f64,
                (t * 0.9) as f64,
                3.0,
                cell,
                0.55,
            );
            let pos = ((a - lo) * inv_span).clamp(0.0, 1.0);
            let near = 1.0 - falloff * pos.powf(0.7);
            *o = n * k * 1.6 * near;
        }
    });
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let j = (y + sy) / step;
        let ty = ((y + sy) % step) as f32 * inv_step;
        let wy = catmull_rom_weights(ty);
        let r0 = &coarse[j * gw..(j + 1) * gw];
        let r1 = &coarse[(j + 1) * gw..(j + 2) * gw];
        let r2 = &coarse[(j + 2) * gw..(j + 3) * gw];
        let r3 = &coarse[(j + 3) * gw..(j + 4) * gw];
        for (x, o) in row.iter_mut().enumerate() {
            let i = (x + sx) / step;
            let tx = ((x + sx) % step) as f32 * inv_step;
            let wx = catmull_rom_weights(tx);
            let v0 = r0[i] * wx[0] + r0[i + 1] * wx[1] + r0[i + 2] * wx[2] + r0[i + 3] * wx[3];
            let v1 = r1[i] * wx[0] + r1[i + 1] * wx[1] + r1[i + 2] * wx[2] + r1[i + 3] * wx[3];
            let v2 = r2[i] * wx[0] + r2[i + 1] * wx[1] + r2[i + 2] * wx[2] + r2[i + 3] * wx[3];
            let v3 = r3[i] * wx[0] + r3[i + 1] * wx[1] + r3[i + 2] * wx[2] + r3[i + 3] * wx[3];
            *o = v0 * wy[0] + v1 * wy[1] + v2 * wy[2] + v3 * wy[3];
        }
    });
    out
}

#[inline(always)]
fn catmull_rom_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [0.5 * (-t + 2.0 * t2 - t3), 0.5 * (2.0 - 5.0 * t2 + 3.0 * t3), 0.5 * (t + 4.0 * t2 - 3.0 * t3), 0.5 * (-t2 + t3)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn water_moves_with_time_and_rings_spread() {
        let spec = WaterSpec {
            scale: 20.0,
            waves: 0.5,
            angle: 0.3,
            points: vec![[32.0, 32.0]],
            ripple: 8.0,
            ripple_height: 1.0,
            t: 0.0,
            seed: 1,
            origin: [0.0; 2],
        };
        let a = water_height(&spec, 64, 64);
        let b = water_height(&WaterSpec { t: 0.5, ..spec.clone() }, 64, 64);
        assert!(a.iter().all(|v| v.is_finite()));
        assert_ne!(a, b);
        let still = water_height(&WaterSpec { waves: 0.0, points: vec![], ..spec }, 64, 64);
        assert!(still.iter().all(|v| *v == 0.0));
    }

    #[test]
    fn haze_is_strongest_at_the_source() {
        let spec = HazeSpec {
            scale: 12.0,
            rise: -std::f32::consts::FRAC_PI_2,
            falloff: 1.0,
            t: 0.0,
            seed: 2,
            origin: [0.0; 2],
            canvas: [64.0; 2],
        };
        let hgt = haze_height(&spec, 64, 64);
        let energy = |rows: std::ops::Range<usize>| {
            rows.map(|y| (0..64).map(|x| hgt[y * 64 + x].abs()).sum::<f32>()).sum::<f32>()
        };
        assert!(energy(48..64) > 2.0 * energy(0..16));
    }
}
