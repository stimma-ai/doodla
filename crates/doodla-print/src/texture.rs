//! Small texture helpers shared by the processes: band-limited fractal noise (round
//! or stretched along a direction) and sparse random specks.

use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::rng::{hash3, unit_f32};

/// Fractal gradient noise with features `scale_px` across, stretched by `stretch`
/// along the direction `angle`. Returns roughly `-1..1`.
#[derive(Clone, Copy, Debug)]
pub struct Fbm {
    noise: Noise,
    cos: f64,
    sin: f64,
    inv_u: f64,
    inv_v: f64,
    octaves: f32,
    gain: f32,
}

impl Fbm {
    /// Round noise with features `scale_px` pixels across and up to `max_octaves`.
    pub fn new(seed: u64, scale_px: f64, max_octaves: f32) -> Self {
        Self::stretched(seed, scale_px, 1.0, 0.0, max_octaves)
    }

    /// Noise `scale_px * stretch` long along `angle` and `scale_px` across it.
    pub fn stretched(seed: u64, scale_px: f64, stretch: f64, angle: f64, max_octaves: f32) -> Self {
        let s = scale_px.max(1e-3);
        Self {
            noise: Noise::new(seed),
            cos: angle.cos(),
            sin: angle.sin(),
            inv_u: 1.0 / (s * stretch.max(1e-3)),
            inv_v: 1.0 / s,
            octaves: octaves_for(s, max_octaves),
            gain: 0.5,
        }
    }

    /// Sets how much each finer octave keeps (default 0.5).
    pub fn gain(mut self, gain: f32) -> Self {
        self.gain = gain;
        self
    }

    /// The noise at pixel `(x, y)`.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f32 {
        let u = (x * self.cos + y * self.sin) * self.inv_u;
        let v = (y * self.cos - x * self.sin) * self.inv_v;
        self.noise.fbm2(NoiseKind::Gradient, u, v, self.octaves, self.gain)
    }
}

/// Sparse round specks: on a grid of `cell_px` cells, each cell holds a speck with
/// probability `chance`, radius between `r_lo` and `r_hi` pixels. Returns coverage.
#[derive(Clone, Copy, Debug)]
pub struct Specks {
    seed: u64,
    cell: f64,
    chance: f32,
    r_lo: f32,
    r_hi: f32,
}

impl Specks {
    /// A speck pattern; nothing when `chance` is 0.
    pub fn new(seed: u64, cell_px: f64, chance: f32, r_lo: f64, r_hi: f64) -> Self {
        Self { seed, cell: cell_px.max(1.0), chance, r_lo: r_lo as f32, r_hi: r_hi.max(r_lo) as f32 }
    }

    /// Speck coverage at pixel `(x, y)`, antialiased.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f32 {
        if self.chance <= 0.0 {
            return 0.0;
        }
        let (cx, cy) = ((x / self.cell).floor() as i64, (y / self.cell).floor() as i64);
        let mut best = 0.0f32;
        for j in cy - 1..=cy + 1 {
            for i in cx - 1..=cx + 1 {
                let h = hash3(self.seed, i, j, 0x5bec);
                if unit_f32(h) >= self.chance {
                    continue;
                }
                let px = (i as f64 + unit_f32(h.rotate_left(17)) as f64) * self.cell;
                let py = (j as f64 + unit_f32(h.rotate_left(34)) as f64) * self.cell;
                let r = self.r_lo + (self.r_hi - self.r_lo) * unit_f32(h.rotate_left(51));
                let d = ((x - px).powi(2) + (y - py).powi(2)).sqrt() as f32;
                best = best.max((r - d + 0.5).clamp(0.0, 1.0));
            }
        }
        best
    }
}

/// Hermite step from `a` to `b`.
#[inline]
pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}
