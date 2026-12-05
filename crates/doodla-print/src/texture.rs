//! Small texture helpers shared by the processes: band-limited fractal noise (round
//! or stretched along a direction) and sparse random specks.

use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::par;
use doodla_core::rng::{hash3, unit_f32};
use std::sync::OnceLock;

/// Fractal gradient noise with features `scale_px` across, stretched by `stretch`
/// along the direction `angle`. Returns roughly `-1..1`.
///
/// Band limited the way a downsampled render is ([`Noise::fbm2_px`]): each octave keeps
/// the share of its swing a pixel's average keeps, so a coarse preview shows the same
/// large features at the same strength and the same mean. What averaging takes away is
/// reported by [`Fbm::missing_std`], so ops that threshold the noise can widen their
/// ramps by it and keep the same mean coverage at every density.
#[derive(Clone, Copy, Debug)]
pub struct Fbm {
    noise: Noise,
    cos: f64,
    sin: f64,
    inv_u: f64,
    inv_v: f64,
    octaves: f32,
    /// Pixels spanned by one first-octave cell (the quadratic mean of its two sides).
    cell_px: f64,
    gain: f32,
    missing: f32,
    /// No octave survives a pixel's average: the noise is its mean, zero, everywhere.
    flat: bool,
}

/// The share of one gradient octave's swing a one-pixel average keeps when its cells
/// span `px` pixels, exactly as [`Noise::fbm2_px`] weighs it.
// TODO(consolidate): the core's `noise::pixel_share` is private; use it once exported.
fn octave_share(px: f64) -> f32 {
    if px >= 256.0 {
        return 1.0;
    }
    if !(px > 0.0) {
        return 0.0;
    }
    let p = px as f32;
    let g = (-NoiseKind::Gradient.softening() / (2.0 * p * p)).exp();
    ((g - 0.02) * (1.0 / 0.98)).max(0.0)
}

/// Standard deviation of one octave of gradient noise, measured once.
fn octave_std() -> f32 {
    static S: OnceLock<f32> = OnceLock::new();
    *S.get_or_init(|| {
        let n = Noise::new(0x51d);
        let (mut s1, mut s2) = (0.0f64, 0.0f64);
        let count = 64 * 64;
        for j in 0..64 {
            for i in 0..64 {
                let v = n.fbm2(NoiseKind::Gradient, i as f64 * 0.731 + 0.17, j as f64 * 0.613 + 0.29, 1.0, 0.5) as f64;
                s1 += v;
                s2 += v * v;
            }
        }
        let m = s1 / count as f64;
        (s2 / count as f64 - m * m).max(0.0).sqrt() as f32
    })
}

impl Fbm {
    /// Round noise with features `scale_px` pixels across and up to `max_octaves`.
    pub fn new(seed: u64, scale_px: f64, max_octaves: f32) -> Self {
        Self::stretched(seed, scale_px, 1.0, 0.0, max_octaves)
    }

    /// Noise `scale_px * stretch` long along `angle` and `scale_px` across it.
    pub fn stretched(seed: u64, scale_px: f64, stretch: f64, angle: f64, max_octaves: f32) -> Self {
        let s = scale_px.max(1e-3);
        let along = s * stretch.max(1e-3);
        // A pixel average damps each axis separately, so an elongated cell loses as
        // much as a round one whose side is the quadratic mean of 1/side.
        let cell_px = (2.0 / (1.0 / (s * s) + 1.0 / (along * along))).sqrt();
        let mut f = Self {
            noise: Noise::new(seed),
            cos: angle.cos(),
            sin: angle.sin(),
            inv_u: 1.0 / along,
            inv_v: 1.0 / s,
            octaves: max_octaves.max(1.0),
            cell_px,
            gain: 0.5,
            missing: 0.0,
            flat: octave_share(cell_px) <= 0.0,
        };
        f.normalize();
        f
    }

    /// Recomputes the swing averaging takes away: each octave loses `1 - share^2` of
    /// its variance, over the normalization of all of them.
    fn normalize(&mut self) {
        let (mut norm, mut lost, mut amp, mut px) = (0.0f32, 0.0f32, 1.0f32, self.cell_px);
        let mut o = 0u32;
        while (o as f32) < self.octaves {
            let w = amp * (self.octaves - o as f32).min(1.0);
            let k = octave_share(px);
            norm += w;
            lost += w * w * (1.0 - k * k);
            amp *= self.gain;
            px *= 0.5;
            o += 1;
        }
        self.missing = if norm > 0.0 { lost.max(0.0).sqrt() / norm * octave_std() } else { 0.0 };
    }

    /// Sets how much each finer octave keeps (default 0.5).
    pub fn gain(mut self, gain: f32) -> Self {
        self.gain = gain;
        self.normalize();
        self
    }

    /// Standard deviation of the detail a pixel's average takes away (0 when every
    /// octave is resolved).
    #[inline]
    pub fn missing_std(&self) -> f32 {
        self.missing
    }

    /// The noise at pixel `(x, y)`.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f32 {
        if self.flat {
            return 0.0;
        }
        let u = (x * self.cos + y * self.sin) * self.inv_u;
        let v = (y * self.cos - x * self.sin) * self.inv_v;
        self.noise.fbm2_px(NoiseKind::Gradient, u, v, self.octaves, self.cell_px, self.gain)
    }
}

/// The mean of `smoothstep(e0, e1, x + n)` over unresolved detail `n` with standard
/// deviation `sigma`: the step widened so its spread matches (a smoothstep of
/// half-width `h` spreads like a variance of `h^2 / 5`).
#[inline]
pub fn soft_step(e0: f32, e1: f32, x: f32, sigma: f32) -> f32 {
    if sigma <= 0.0 {
        return smoothstep(e0, e1, x);
    }
    let c = 0.5 * (e0 + e1);
    let h = 0.5 * (e1 - e0);
    let w = (h * h + 5.0 * sigma * sigma).sqrt().copysign(h);
    smoothstep(c - w, c + w, x)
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
                best = best.max(disc(r, d));
            }
        }
        best
    }
}

/// Antialiased coverage of a disc of radius `r` at distance `d` from its center, in
/// pixels, whose total ink equals the disc's true area at any size: a one-pixel ramp
/// for discs larger than a pixel, and a faint pixel-sized spot carrying the area of
/// a smaller one (so specks do not grow as the density drops).
#[inline]
pub fn disc(r: f32, d: f32) -> f32 {
    let r2 = r * r;
    if r2 > 1.0 / 3.0 {
        // The ramp `r' - d + 0.5` covers `pi (r'^2 + 1/12)`.
        ((r2 - 1.0 / 12.0).sqrt() - d + 0.5).clamp(0.0, 1.0)
    } else {
        // `1 - d` covers `pi / 3`.
        3.0 * r2 * (1.0 - d).max(0.0)
    }
}

/// Hermite step from `a` to `b`.
#[inline]
pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_disc_carries_its_area_at_any_size() {
        for r in [0.05f32, 0.2, 0.45, 0.6, 1.0, 3.0] {
            let n = 64;
            let mut sum = 0.0f64;
            for j in 0..n * 8 {
                for i in 0..n * 8 {
                    // Pixel centers on a fine grid around the disc, each standing for 1/64 px.
                    let (x, y) = ((i as f32 + 0.5) / 8.0 - 32.0, (j as f32 + 0.5) / 8.0 - 32.0);
                    sum += disc(r, (x * x + y * y).sqrt()) as f64 / 64.0;
                }
            }
            let want = std::f64::consts::PI * (r * r) as f64;
            assert!((sum - want).abs() < 0.02 * want.max(0.05), "r {r}: {sum} vs {want}");
        }
    }

    #[test]
    fn noise_drops_fine_octaves_without_boosting_coarse_ones() {
        // The same noise at a quarter of the density keeps its coarse features at the
        // same strength and reports what it dropped.
        let fine = Fbm::new(7, 32.0, 4.0);
        let coarse = Fbm::new(7, 8.0, 4.0);
        assert!(coarse.missing_std() > 0.0);
        // Averaging over pixels damps even well-resolved octaves a little.
        assert!(fine.missing_std() < 0.3 * coarse.missing_std());
        let (mut a, mut b) = (0.0f64, 0.0f64);
        for j in 0..64 {
            for i in 0..64 {
                let (x, y) = (i as f64 * 4.0 + 2.0, j as f64 * 4.0 + 2.0);
                // The first octave alone, normalized over all four (1 + 1/2 + 1/4 + 1/8).
                let low = Fbm::new(7, 32.0, 1.0).at(x, y) as f64 / 1.875;
                a += (fine.at(x, y) as f64 - low).powi(2);
                b += (coarse.at(x / 4.0, y / 4.0) as f64 - low).powi(2);
            }
        }
        assert!(b <= a + 1e-9, "coarse {b} should be closer to the first octave than fine {a}");
    }
}
