//! Small texture helpers shared by the processes: band-limited fractal noise (round
//! or stretched along a direction) and sparse random specks.

use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::par;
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

/// A smooth noise evaluated once on a coarse grid over the canvas and read back
/// bilinearly. Features at least a few grid steps across lose nothing visible, and
/// each pixel costs one lookup instead of several octaves.
#[derive(Clone, Debug)]
pub struct Coarse {
    origin: (f64, f64),
    inv: f64,
    gw: usize,
    gh: usize,
    data: Vec<f32>,
}

/// How far outside the canvas a coarse grid reaches, in grid steps.
const MARGIN: f64 = 2.0;

impl Coarse {
    /// Samples `noise` over a `w x h` pixel canvas whose top-left pixel sits at
    /// `origin`. The grid step is a quarter of the smallest feature size `scale_px`,
    /// at least one pixel.
    pub fn new(noise: &Fbm, scale_px: f64, w: usize, h: usize, origin: (f64, f64)) -> Self {
        let step = (scale_px * 0.25).max(1.0);
        // Snap the coarse grid to document-global multiples of `step` so a region
        // render samples the exact same lattice points as a full render.
        let g0x = (origin.0 / step).floor() * step;
        let g0y = (origin.1 / step).floor() * step;
        let gw = ((origin.0 + w as f64 - g0x) / step + 2.0 * MARGIN).ceil() as usize + 2;
        let gh = ((origin.1 + h as f64 - g0y) / step + 2.0 * MARGIN).ceil() as usize + 2;
        let mut data = vec![0.0f32; gw * gh];
        par::rows_mut(&mut data, gw, |j, row| {
            let y = g0y + (j as f64 - MARGIN) * step;
            for (i, v) in row.iter_mut().enumerate() {
                *v = noise.at(g0x + (i as f64 - MARGIN) * step, y);
            }
        });
        Self { origin: (g0x, g0y), inv: 1.0 / step, gw, gh, data }
    }

    /// [`Coarse::new`] when `needed`, else a grid that reads zero everywhere.
    pub fn new_if(needed: bool, noise: &Fbm, scale_px: f64, w: usize, h: usize, origin: (f64, f64)) -> Self {
        if needed {
            Self::new(noise, scale_px, w, h, origin)
        } else {
            Self { origin, inv: 0.0, gw: 2, gh: 2, data: vec![0.0; 4] }
        }
    }

    /// The noise at pixel `(x, y)`.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f32 {
        let u = ((x - self.origin.0) * self.inv + MARGIN).clamp(0.0, (self.gw - 2) as f64);
        let v = ((y - self.origin.1) * self.inv + MARGIN).clamp(0.0, (self.gh - 2) as f64);
        let (i, j) = (u as usize, v as usize);
        let (fu, fv) = ((u - i as f64) as f32, (v - j as f64) as f32);
        let k = j * self.gw + i;
        let (a, b) = (self.data[k], self.data[k + 1]);
        let (c, d) = (self.data[k + self.gw], self.data[k + self.gw + 1]);
        let top = a + (b - a) * fu;
        top + (c + (d - c) * fu - top) * fv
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
