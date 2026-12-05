//! Moving surfaces: water (wind waves and rings spreading from points) and the
//! rising, shimmering air over something hot.
//!
//! Heights are in pixels on a `w x h` grid. `t` is time in seconds.

use doodla_core::noise::{Noise, NoiseKind, octaves_for};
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
}

/// Heights of a water surface.
pub fn water_height(spec: &WaterSpec, w: usize, h: usize) -> Vec<f32> {
    let scale = spec.scale.max(1.0);
    let noise = Noise::new(spec.seed ^ 0x3a7e);
    let (s, c) = spec.angle.sin_cos();
    let t = spec.t;
    let oct = octaves_for(scale as f64 * 0.5, 1.4);
    // A few long swells across the wind, each moving at its own deep-water speed.
    let swells: Vec<(f32, f32, f32, f32, f32)> = (0..3)
        .map(|k| {
            let hh = hash1(spec.seed ^ 0x5e11, k);
            let dir = spec.angle + (unit_f32(hh) - 0.5) * 0.9;
            let lambda = scale * (1.3 + 1.2 * unit_f32(hh.rotate_left(20)));
            let kk = std::f32::consts::TAU / lambda;
            // Deep-water dispersion, with the speed set so a wave of `scale` takes about
            // a second to pass its own length.
            let omega = std::f32::consts::TAU * (scale / lambda).sqrt();
            let amp = lambda * 0.008;
            (dir, kk, omega, amp, unit_f32(hh.rotate_left(40)) * std::f32::consts::TAU)
        })
        .collect();
    let rings: Vec<[f32; 2]> = spec.points.clone();
    let rl = spec.ripple.max(1.0);
    let rk = std::f32::consts::TAU / rl;
    // Rings spread at a steady speed; at t = 0 they have already spread a few
    // wavelengths, so a still image shows them.
    let speed = rl * 1.6;
    let front = rl * 5.0 + speed * t.max(0.0);
    let ramp = rl * 2.0;
    let mut out = vec![0.0f32; w * h];
    let waves = spec.waves.max(0.0);
    let rh = spec.ripple_height.max(0.0);
    par::rows_mut(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (fx, fy) = (x as f32 + 0.5, y as f32 + 0.5);
            let mut z = 0.0;
            if waves > 0.0 {
                // Choppy wind waves: noise stretched across the wind and drifting with it.
                // Wavelets half the size of the swells carry most of the curvature, and
                // so the caustics: smooth, so they focus into a net of bright lines.
                let along = 2.0 * (fx * c + fy * s) / scale;
                let across = 2.0 * (-fx * s + fy * c) / scale;
                let n = noise.fbm3(
                    NoiseKind::Simplex,
                    (along - 0.8 * t) as f64,
                    (across * 0.8) as f64,
                    (t * 0.45) as f64,
                    oct,
                    0.3,
                );
                z += n * scale * 0.05;
                for &(dir, kk, omega, amp, ph) in &swells {
                    let (sd, cd) = dir.sin_cos();
                    z += amp * (kk * (fx * cd + fy * sd) - omega * t + ph).sin();
                }
                z *= waves;
            }
            for p in &rings {
                let r = ((fx - p[0]).powi(2) + (fy - p[1]).powi(2)).sqrt();
                if r > front {
                    continue;
                }
                let lead = ((front - r) / ramp).clamp(0.0, 1.0);
                let lead = lead * lead * (3.0 - 2.0 * lead);
                let spread = (rl / (r + rl)).sqrt();
                // Rings fade near the center, where the splash has settled.
                let settle = 1.0 - (-(r / (rl * 1.2)).powi(2)).exp() * 0.7;
                z += rh * rl * 0.09 * (rk * r - rk * speed * t).cos() * lead * spread * settle;
            }
            *o = z;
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
}

/// A height field whose slopes are about one (so a refracting thickness of `d`
/// pixels displaces by about `d / 3`), strongest at the edge the air rises from.
pub fn haze_height(spec: &HazeSpec, w: usize, h: usize) -> Vec<f32> {
    let scale = spec.scale.max(1.0);
    let noise = Noise::new(spec.seed ^ 0x4ea7);
    let (s, c) = spec.rise.sin_cos();
    let t = spec.t;
    // Extent along the rise direction, for the falloff.
    let corners = [(0.0f32, 0.0f32), (w as f32, 0.0), (0.0, h as f32), (w as f32, h as f32)];
    let along: Vec<f32> = corners.iter().map(|&(x, y)| x * c + y * s).collect();
    let lo = along.iter().fold(f32::MAX, |a, &b| a.min(b));
    let hi = along.iter().fold(f32::MIN, |a, &b| a.max(b));
    let falloff = spec.falloff.clamp(0.0, 1.0);
    let oct = octaves_for(scale as f64 * 0.5, 3.0);
    let k = scale / std::f32::consts::TAU;
    // The air is smooth at the pixel scale: evaluate it every other pixel and
    // interpolate.
    let (cw, ch) = (w / 2 + 2, h / 2 + 2);
    let mut coarse = vec![0.0f32; cw * ch];
    par::rows_mut(&mut coarse, cw, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (fx, fy) = (2.0 * x as f32 + 0.5, 2.0 * y as f32 + 0.5);
            let a = fx * c + fy * s;
            let b = -fx * s + fy * c;
            // Plumes are taller than they are wide and climb with time.
            let n = noise.fbm3(
                NoiseKind::Simplex,
                ((a - t * scale * 2.2) / (scale * 1.8)) as f64,
                (b / scale) as f64,
                (t * 0.9) as f64,
                oct,
                0.55,
            );
            let pos = (a - lo) / (hi - lo).max(1.0);
            let near = 1.0 - falloff * pos.clamp(0.0, 1.0).powf(0.7);
            *o = n * k * 1.6 * near;
        }
    });
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let (j, ty) = (y / 2, (y % 2) as f32 * 0.5);
        for (x, o) in row.iter_mut().enumerate() {
            let (i, tx) = (x / 2, (x % 2) as f32 * 0.5);
            let at = |ii: usize, jj: usize| coarse[jj * cw + ii];
            let top = at(i, j) + (at(i + 1, j) - at(i, j)) * tx;
            let bot = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * tx;
            *o = top + (bot - top) * ty;
        }
    });
    out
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
        let spec = HazeSpec { scale: 12.0, rise: -std::f32::consts::FRAC_PI_2, falloff: 1.0, t: 0.0, seed: 2 };
        let hgt = haze_height(&spec, 64, 64);
        let energy = |rows: std::ops::Range<usize>| {
            rows.map(|y| (0..64).map(|x| hgt[y * 64 + x].abs()).sum::<f32>()).sum::<f32>()
        };
        assert!(energy(48..64) > 2.0 * energy(0..16));
    }
}
