//! The paper surface strokes interact with: a height in 0..1 at every point (0 in the
//! valleys of the tooth, 1 on the peaks), either from a Field or a built-in grain.
//!
//! The built-in grain is defined in physical units (fractions of an inch), so the same
//! paper sits under a preview and a final. Octaves finer than a pixel are dropped and
//! their variance is reported as `soft`, which media add to their thresholds: a pixel
//! that averages many grains gets the average tone instead of aliased speckle.

use doodla_core::Field;
use doodla_core::noise::Noise;
use std::sync::Arc;

/// Seed of the built-in paper. Fixed (not the stroke seed) so every stroke on a sheet
/// meets the same tooth, the way real paper works.
const PAPER_SEED: u64 = 0x007a_9e2b;

/// The paper under a stroke.
#[derive(Clone, Debug)]
pub struct Paper {
    field: Option<Arc<Field>>,
    noise: Noise,
    /// Octave cell sizes in pixels and their weights.
    octaves: [(f64, f32); 4],
    /// Number of octaves in use.
    n: usize,
    /// Fade of the finest octave in use.
    last_fade: f32,
    /// Extra threshold width from detail below the pixel size.
    soft: f32,
    /// Layer origin in pixels of document space and density, to map pixels to document.
    origin: (f64, f64),
    density: f64,
    /// Roughness (contrast of the grain).
    rough: f32,
}

impl Paper {
    /// Built-in grain of roughness `rough` (0 smooth, 1 coarse), or the surface `field`.
    pub fn new(field: Option<Arc<Field>>, rough: f32, px_per_inch: f64, origin: (f64, f64), density: f64) -> Self {
        let rough = rough.clamp(0.0, 1.0);
        // Physical grain: pressed bumps of the tooth, fine fiber, a coarser bed, and
        // gentle cockle. Rougher paper has larger bumps.
        let scale = 0.7 + 0.8 * rough as f64;
        let base = [(1.0 / 105.0, 0.48f32), (1.0 / 190.0, 0.26), (1.0 / 32.0, 0.18), (1.0 / 9.0, 0.08)];
        let mut octaves = [(0.0, 0.0); 4];
        let mut n = 0;
        let mut soft2 = 0.0f32;
        let mut last_fade = 1.0;
        for (cell_in, w) in base {
            let cell_px = cell_in * scale * px_per_inch;
            // Fully in above 1.6 px per cell, fading out down to 0.8.
            let fade = ((cell_px - 0.8) / 0.8).clamp(0.0, 1.0) as f32;
            if fade > 0.0 {
                octaves[n] = (cell_px, w);
                n += 1;
                last_fade = fade;
                soft2 += (w * (1.0 - fade)).powi(2);
            } else {
                soft2 += w * w;
            }
        }
        let amp = 0.25 + 0.75 * rough;
        Self {
            field,
            noise: Noise::new(PAPER_SEED),
            octaves,
            n,
            last_fade,
            soft: soft2.sqrt() * amp * 0.45,
            origin: (origin.0 * density, origin.1 * density),
            density,
            rough: amp,
        }
    }

    /// Extra threshold softness from unresolved grain (0 when every grain is resolved).
    pub fn soft(&self) -> f32 {
        if self.field.is_some() { self.soft * 0.5 } else { self.soft }
    }

    /// Height 0..1 at layer pixel `(x, y)` (pixel centers at half integers).
    #[inline]
    pub fn height(&self, x: f32, y: f32) -> f32 {
        let grain = self.grain(x, y);
        if let Some(f) = &self.field {
            // The sheet gives the relief; the fine fiber grain rides on top of it.
            let dx = (x as f64 + self.origin.0) / self.density;
            let dy = (y as f64 + self.origin.1) / self.density;
            let relief = f.sample(dx, dy).clamp(0.0, 1.0);
            return (0.45 * relief + 0.55 * grain).clamp(0.0, 1.0);
        }
        grain
    }

    /// The built-in grain alone.
    #[inline]
    fn grain(&self, x: f32, y: f32) -> f32 {
        let (gx, gy) = (x as f64 + self.origin.0, y as f64 + self.origin.1);
        let mut acc = 0.0f32;
        for k in 0..self.n {
            let (cell, w) = self.octaves[k];
            let (u, t) = (gx / cell + 17.3 * k as f64, gy / cell - 5.1 * k as f64);
            let v = if k == 0 {
                // A connected surface pocked with pits between the fibers: low near
                // each pit center, rising to a plateau.
                // Warped so pits vary in size and spacing instead of tiling evenly.
                let wu = u + 0.45 * self.noise.gradient2(u * 0.6 + 3.3, t * 0.6) as f64;
                let wt = t + 0.45 * self.noise.gradient2(u * 0.6, t * 0.6 - 8.1) as f64;
                let f = self.noise.worley2(wu, wt)[0]
                    * (0.85 + 0.3 * (0.5 + 0.5 * self.noise.gradient2(u * 0.3, t * 0.3 + 2.0)));
                (f.min(0.75) * 2.6 - 1.15).min(0.55)
            } else {
                self.noise.gradient2(u, t)
            };
            let fade = if k + 1 == self.n { self.last_fade } else { 1.0 };
            acc += v * w * fade;
        }
        (0.5 + acc * self.rough * 0.9).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn grain_is_centered_and_band_limited() {
        let fine = Paper::new(None, 0.5, 600.0, (0.0, 0.0), 6.0);
        let coarse = Paper::new(None, 0.5, 60.0, (0.0, 0.0), 0.6);
        let stats = |p: &Paper| {
            let v: Vec<f32> =
                (0..4000).map(|i| p.height((i % 64) as f32 * 3.3 + 0.5, (i / 64) as f32 * 2.7 + 0.5)).collect();
            let m = v.iter().sum::<f32>() / v.len() as f32;
            let sd = (v.iter().map(|x| (x - m).powi(2)).sum::<f32>() / v.len() as f32).sqrt();
            (m, sd)
        };
        let (m1, s1) = stats(&fine);
        let (m2, s2) = stats(&coarse);
        assert!((m1 - 0.5).abs() < 0.05 && (m2 - 0.5).abs() < 0.05);
        assert!(s1 > s2, "{s1} {s2}");
        assert!(coarse.soft() > fine.soft());
    }
}
