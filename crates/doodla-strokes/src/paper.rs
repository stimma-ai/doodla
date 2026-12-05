//! The paper surface strokes interact with:
//!
//! - `tooth(x, y)` in 0..1: how readily dry media catch (0 in valleys, 1 on peaks).
//! - `relief(x, y)` in 0..1: physical surface height (for watercolor granulation and wet
//!   settling, following the paper sheet's `height` Field when given).
//! - `absorbency(x, y)` in 0..1: how readily liquid wicks into the sheet per pixel.
//!
//! The built-in grain is an organic, multi-scale cold-press relief defined in physical
//! units (fractions of an inch), so previews and finals sit on the same paper. Octaves
//! finer than a pixel are smoothly band-limited out and their missing standard deviation
//! is reported as `soft`, so media widen thresholds symmetrically around their midpoint
//! and preserve average tone across densities.

use doodla_core::Field;
use doodla_core::noise::Noise;
use std::sync::Arc;

/// Seed of the built-in paper. Fixed (not the stroke seed) so every stroke on a sheet
/// meets the same tooth, the way real paper works.
const PAPER_SEED: u64 = 0x007a_9e2b;

/// Octaves from this index on are the fine tooth.
const FINE_FROM: usize = 2;

/// Relative weights of the fine octaves in the fine tooth: finer than in the whole
/// grain, the scale the flat of a lead or stick actually rides on.
const FINE_MIX: [f32; 4] = [0.0, 0.0, 0.7, 1.5];

/// Gain that gives the fine tooth the spread of the whole grain.
const FINE_GAIN: f32 = 1.76;

/// The paper under a stroke.
#[derive(Clone, Debug)]
pub struct Paper {
    tooth_field: Option<Arc<Field>>,
    height_field: Option<Arc<Field>>,
    absorb_field: Option<Arc<Field>>,
    absorb_const: f32,
    absorb_max: f32,
    noise: Noise,
    /// Active octaves: `(cell_px, effective_weight, index)`, where the index into the
    /// full set fixes each octave's offset and basis however many are resolved.
    octaves: [(f64, f32, usize); 4],
    /// Number of active octaves.
    n: usize,
    /// Extra symmetric threshold half-width from detail below the pixel size.
    soft: f32,
    /// The same for the fine tooth alone (see [`Paper::tooth2`]).
    soft_fine: f32,
    /// Layer origin in document-pixel coordinates and density, to map pixels to document.
    origin: (f64, f64),
    density: f64,
    /// Roughness amplitude for the built-in grain.
    amp: f32,
}

impl Paper {
    /// Builds a paper surface from optional `tooth`, `height`, and `absorbency` Fields
    /// plus fallback scalar roughness (`rough`) and absorbency (`absorb`).
    #[allow(clippy::too_many_arguments)]
    pub fn from_fields(
        tooth_field: Option<Arc<Field>>,
        height_field: Option<Arc<Field>>,
        absorb_field: Option<Arc<Field>>,
        rough: f32,
        absorb: f32,
        px_per_inch: f64,
        origin: (f64, f64),
        density: f64,
    ) -> Self {
        let rough = rough.clamp(0.0, 1.0);
        let absorb_const = absorb.clamp(0.0, 1.0);
        // An empty Field carries no surface; fall back to the built-in grain.
        let usable = |f: Option<Arc<Field>>| f.filter(|f| f.width > 0 && f.height > 0 && !f.data.is_empty());
        let (tooth_field, height_field, absorb_field) =
            (usable(tooth_field), usable(height_field), usable(absorb_field));
        let absorb_max = match &absorb_field {
            Some(f) if !f.data.is_empty() => f.data.iter().copied().fold(0.0f32, f32::max).clamp(0.0, 1.0),
            _ => absorb_const,
        };
        // Organic cold-press paper scales in inches: gentle sheet undulation, primary
        // felt-pressed hills, secondary tooth bumps, and fine fiber micro-grain.
        let scale = 0.72 + 0.76 * rough as f64;
        let base = [(1.0 / 16.0, 0.14f32), (1.0 / 52.0, 0.42f32), (1.0 / 120.0, 0.28f32), (1.0 / 250.0, 0.16f32)];
        let mut octaves = [(0.0, 0.0, 0); 4];
        let mut n = 0;
        let mut missing2 = 0.0f32;
        let mut missing_fine2 = 0.0f32;
        for (k, (cell_in, w)) in base.into_iter().enumerate() {
            let cell_px = cell_in * scale * px_per_inch;
            // Smoothly fade octaves out between 2.2 px and 0.9 px per cell.
            let fade = ((cell_px - 0.9) / 1.3).clamp(0.0, 1.0) as f32;
            if fade > 0.0 {
                octaves[n] = (cell_px, w * fade, k);
                n += 1;
            }
            let lost = w * (1.0 - fade);
            missing2 += lost * lost;
            missing_fine2 += (lost * FINE_MIX[k]).powi(2);
        }
        let amp = (0.32 + 0.68 * rough) * 1.45;
        // gradient2 RMS is ~0.28; sqrt(3) * missing_rms gives a symmetric ramp half-width
        // that preserves the mean of smoothstep across densities.
        let soft = missing2.sqrt() * 0.28 * amp * 1.7;
        let soft_fine = missing_fine2.sqrt() * 0.28 * amp * 1.7 * FINE_GAIN;
        Self {
            tooth_field,
            height_field,
            absorb_field,
            absorb_const,
            absorb_max,
            noise: Noise::new(PAPER_SEED),
            octaves,
            n,
            soft,
            soft_fine,
            origin: (origin.0 * density, origin.1 * density),
            density,
            amp,
        }
    }

    /// Convenience constructor with a single optional surface field (used in tests).
    pub fn new(field: Option<Arc<Field>>, rough: f32, px_per_inch: f64, origin: (f64, f64), density: f64) -> Self {
        Self::from_fields(field.clone(), field, None, rough, 0.3, px_per_inch, origin, density)
    }

    /// Extra symmetric threshold half-width from unresolved grain (0 when fully resolved).
    #[inline]
    pub fn soft(&self) -> f32 {
        if self.tooth_field.is_some() { self.soft * 0.35 } else { self.soft }
    }

    /// [`Paper::soft`] for the fine tooth of [`Paper::tooth2`].
    #[inline]
    pub fn soft_fine(&self) -> f32 {
        if self.tooth_field.is_some() { self.soft * 0.35 } else { self.soft_fine }
    }

    /// The tooth and the fine tooth at layer pixel `(x, y)`. The fine tooth is the
    /// small-scale bumps alone, without the broad hills of the sheet, scaled to the same
    /// spread: what the flat side of a pencil or stick touches. With a tooth Field both
    /// are the Field's tooth.
    #[inline]
    pub fn tooth2(&self, x: f32, y: f32) -> (f32, f32) {
        if self.tooth_field.is_some() {
            let t = self.tooth(x, y);
            return (t, t);
        }
        let (low, fine, fine_t) = self.grain_parts(x, y);
        ((0.5 + (low + fine) * self.amp).clamp(0.0, 1.0), (0.5 + fine_t * self.amp * FINE_GAIN).clamp(0.0, 1.0))
    }

    /// Maximum absorbency across the sheet (for bounding-box padding).
    #[inline]
    pub fn max_absorbency(&self) -> f32 {
        self.absorb_max
    }

    /// Whether a spatially varying absorbency field is present.
    #[inline]
    pub fn has_absorb_field(&self) -> bool {
        self.absorb_field.is_some()
    }

    /// Paper tooth 0..1 at layer pixel `(x, y)` (0 deep valley, 1 peak). Used by dry media
    /// and pen/brush skipping.
    #[inline]
    pub fn tooth(&self, x: f32, y: f32) -> f32 {
        if let Some(f) = &self.tooth_field {
            let dx = (x as f64 + self.origin.0) / self.density;
            let dy = (y as f64 + self.origin.1) / self.density;
            let base = f.sample(dx, dy).clamp(0.0, 1.0);
            // Zero-mean fine fiber micro-tooth riding gently on the sheet's tooth field.
            let micro = self.fine_grain(x, y);
            return (base + micro * 0.22 * (1.0 - 0.55 * base)).clamp(0.0, 1.0);
        }
        self.grain(x, y)
    }

    /// Surface height 0..1 at layer pixel `(x, y)` (0 valley, 1 peak). Follows the paper
    /// sheet's `height` Field directly for watercolor granulation and wet settling.
    #[inline]
    pub fn relief(&self, x: f32, y: f32) -> f32 {
        if let Some(f) = &self.height_field {
            let dx = (x as f64 + self.origin.0) / self.density;
            let dy = (y as f64 + self.origin.1) / self.density;
            let h = f.sample(dx, dy).clamp(0.0, 1.0);
            let micro = self.fine_grain(x, y);
            return (h + micro * 0.10).clamp(0.0, 1.0);
        }
        self.grain(x, y)
    }

    /// Alias for `tooth(x, y)`.
    #[inline]
    pub fn height(&self, x: f32, y: f32) -> f32 {
        self.tooth(x, y)
    }

    /// Per-pixel paper absorbency 0..1 at layer pixel `(x, y)`.
    #[inline]
    pub fn absorbency(&self, x: f32, y: f32) -> f32 {
        if let Some(f) = &self.absorb_field {
            let dx = (x as f64 + self.origin.0) / self.density;
            let dy = (y as f64 + self.origin.1) / self.density;
            return f.sample(dx, dy).clamp(0.0, 1.0);
        }
        self.absorb_const
    }

    /// Zero-mean fine micro-grain for riding atop a paper sheet's relief.
    #[inline]
    fn fine_grain(&self, x: f32, y: f32) -> f32 {
        if self.n < 3 {
            return 0.0;
        }
        let (gx, gy) = (x as f64 + self.origin.0, y as f64 + self.origin.1);
        let mut acc = 0.0f32;
        for &(cell, w, k) in &self.octaves[..self.n] {
            if k < FINE_FROM {
                continue;
            }
            let (u, t) = (gx / cell + 17.3 * k as f64, gy / cell - 5.1 * k as f64);
            acc += self.noise.gradient2(u, t) * w;
        }
        acc * 2.2
    }

    /// Built-in organic cold-press paper relief in 0..1, centered at 0.5.
    #[inline]
    fn grain(&self, x: f32, y: f32) -> f32 {
        let (low, fine, _) = self.grain_parts(x, y);
        (0.5 + (low + fine) * self.amp).clamp(0.0, 1.0)
    }

    /// The built-in grain's broad hills, its fine bumps, and the fine bumps weighted
    /// for the fine tooth, before scaling.
    #[inline]
    fn grain_parts(&self, x: f32, y: f32) -> (f32, f32, f32) {
        let (gx, gy) = (x as f64 + self.origin.0, y as f64 + self.origin.1);
        let (mut low, mut fine, mut fine_t) = (0.0f32, 0.0f32, 0.0f32);
        for &(cell, w, k) in &self.octaves[..self.n] {
            let (u, t) = (gx / cell + 17.3 * k as f64, gy / cell - 5.1 * k as f64);
            let v = if k == 1 {
                // Gentle organic domain warp on the main cold-press hills so they read as
                // natural felt-pressed pillows rather than a regular lattice.
                let wu = u + 0.42 * self.noise.gradient2(u * 0.55 + 3.7, t * 0.55 - 1.9) as f64;
                let wt = t + 0.42 * self.noise.gradient2(u * 0.55 - 6.2, t * 0.55 + 4.3) as f64;
                self.noise.gradient2(wu, wt)
            } else {
                self.noise.gradient2(u, t)
            };
            if k < FINE_FROM {
                low += v * w;
            } else {
                fine += v * w;
                fine_t += v * w * FINE_MIX[k];
            }
        }
        (low, fine, fine_t)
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
        assert!((m1 - 0.5).abs() < 0.05 && (m2 - 0.5).abs() < 0.05, "{m1} {m2}");
        assert!(s1 > s2, "{s1} {s2}");
        assert!(coarse.soft() > fine.soft());
    }
}
