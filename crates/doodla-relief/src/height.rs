//! Heights from shapes: a profile laid across a shape's edge.
//!
//! A shape is given as coverage (a layer's alpha, a mask) or as a signed distance
//! field. Its signed distance to the edge, divided by the profile `width`, is passed
//! through the profile curve and scaled by `depth`. Heights are in document units,
//! the same units as [`doodla_core::normals::normals_from_height`] expects, so the
//! same call gives the same relief at any density.

use crate::distance::signed_distance_px;
use doodla_core::blur::{self, Edge};
use doodla_core::{Field, Layer, par};

/// The cross-section of a relief edge, from outside the shape (0) to its full height (1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Profile {
    /// Flat top with soft shoulders: an S-curve over the width. The look of a blind emboss die.
    #[default]
    Flat,
    /// A quarter round: a steep edge that rounds over into a flat top (bullnose).
    Round,
    /// A straight bevel; wide enough, it meets itself in a sharp ridge like a chiseled letter.
    Chisel,
    /// A soft dome with sloped sides and no plateau, as if inflated.
    Pillow,
    /// A rounded ridge running along the outline, half inside and half outside; flat elsewhere.
    Ridge,
    /// A concave curve: flat at the edge, rising ever more steeply toward the top.
    Cove,
}

impl Profile {
    /// Names used by ops, in a stable order.
    pub const NAMES: [&'static str; 6] = ["flat", "round", "chisel", "pillow", "ridge", "cove"];

    /// Looks up a profile by name.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "flat" => Self::Flat,
            "round" => Self::Round,
            "chisel" => Self::Chisel,
            "pillow" => Self::Pillow,
            "ridge" => Self::Ridge,
            "cove" => Self::Cove,
            _ => return None,
        })
    }

    /// Height 0..1 at `t`, the signed distance from the edge divided by the width
    /// (positive inside).
    #[inline]
    pub fn eval(self, t: f32) -> f32 {
        let c = t.clamp(0.0, 1.0);
        match self {
            Profile::Flat => c * c * c * (c * (c * 6.0 - 15.0) + 10.0),
            Profile::Round => {
                let u = 1.0 - c;
                (1.0 - u * u).max(0.0).sqrt()
            }
            Profile::Chisel => c,
            Profile::Pillow => {
                // An inflated cross-section: elliptical, steep at the silhouette.
                let u = 1.0 - c;
                (1.0 - u * u).max(0.0).powf(0.65)
            }
            Profile::Ridge => {
                let a = t.abs();
                if a >= 1.0 {
                    0.0
                } else {
                    let s = (a * std::f32::consts::FRAC_PI_2).cos();
                    s * s
                }
            }
            Profile::Cove => 1.0 - (1.0 - c * c).max(0.0).sqrt(),
        }
    }

    /// How much the crease along the middle of a stroke is rounded over, as a
    /// fraction of the width (the pillow is domed, not ridged). Zero keeps it sharp.
    fn crest_round(self) -> f32 {
        match self {
            Profile::Pillow => 0.35,
            _ => 0.0,
        }
    }
}

/// How to raise a shape into a height field. Lengths are in document units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeightSpec {
    /// The cross-section across the edge.
    pub profile: Profile,
    /// How far in from the edge the profile reaches its full height.
    pub width: f64,
    /// Full height; negative pushes the shape down (deboss).
    pub depth: f64,
    /// Gaussian softening of the result (standard deviation). A floor of half a pixel
    /// is always applied so edges never alias.
    pub soften: f64,
    /// Moves the edge outward (positive) or inward (negative) before the profile.
    pub offset: f64,
}

impl Default for HeightSpec {
    fn default() -> Self {
        Self { profile: Profile::Flat, width: 2.0, depth: 1.0, soften: 0.0, offset: 0.0 }
    }
}

/// Signed distance to the edge of a coverage field, in document units, on the
/// field's own grid: negative inside, positive outside, the same convention as the
/// fields family's `distance` op and `text_field(kind="distance")`.
///
/// Edges are located to a fraction of a pixel from antialiased coverage, so the
/// result is smooth enough to light directly.
pub fn signed_distance(coverage: &Field) -> Field {
    let px = signed_distance_px(&coverage.data, coverage.width, coverage.height);
    let k = -1.0 / coverage.density_x() as f32;
    Field::from_data(coverage.width, coverage.height, coverage.extent, px.into_iter().map(|v| v * k).collect())
}

/// A height field from a signed distance field in document units, negative inside
/// (as [`signed_distance`], the fields `distance` op and `text_field` give it).
pub fn height_from_distance(distance: &Field, spec: &HeightSpec) -> Field {
    let density = distance.density_x() as f32;
    let px: Vec<f32> = distance.data.iter().map(|v| -v * density).collect();
    heights_from_px(&px, distance, density, spec)
}

/// A height field from coverage (0..1), on the coverage's grid.
pub fn height_from_coverage(coverage: &Field, spec: &HeightSpec) -> Field {
    let sd = signed_distance_px(&coverage.data, coverage.width, coverage.height);
    heights_from_px(&sd, coverage, coverage.density_x() as f32, spec)
}

/// A height field from a layer's alpha, on the layer's grid.
pub fn height_from_alpha(layer: &Layer, spec: &HeightSpec) -> Field {
    height_from_coverage(&Field::from_alpha(layer), spec)
}

/// Applies the profile to signed distances in pixels; `grid` gives size and extent.
pub(crate) fn heights_from_px(sd_px: &[f32], grid: &Field, density: f32, spec: &HeightSpec) -> Field {
    let (w, h) = (grid.width, grid.height);
    let width_px = (spec.width as f32 * density).max(0.5);
    let offset_px = spec.offset as f32 * density;
    let depth = spec.depth as f32;
    let profile = spec.profile;
    let inv = 1.0 / width_px;
    // Rounding the crest: inside the shape, blend toward a blurred distance, whose
    // ridges along stroke centers are rounded; at the edge keep the exact distance so
    // the silhouette stays crisp.
    let crest = profile.crest_round() * width_px;
    let smooth_sd = (crest > 0.5).then(|| {
        let mut f = Field::from_data(w, h, grid.extent, sd_px.to_vec());
        blur::gaussian_field(&mut f, crest, crest, Edge::Extend);
        f.data
    });
    let mut out = Field::new(w, h, grid.extent);
    par::rows_mut(&mut out.data, w, |y, row| {
        let src = &sd_px[y * w..(y + 1) * w];
        for (x, (o, &d)) in row.iter_mut().zip(src).enumerate() {
            let d = match &smooth_sd {
                Some(sm) => {
                    let t = (d / (2.0 * crest)).clamp(0.0, 1.0);
                    let t = t * t * (3.0 - 2.0 * t);
                    d + (sm[y * w + x].min(d) - d) * t
                }
                None => d,
            };
            *o = depth * profile.eval((d + offset_px) * inv);
        }
    });
    let soft = (spec.soften as f32 * density).max(0.5);
    blur::gaussian_field(&mut out, soft, soft, Edge::Extend);
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Rect;

    #[test]
    fn profiles_span_zero_to_one() {
        for name in Profile::NAMES {
            let p = Profile::from_name(name).unwrap();
            if p == Profile::Ridge {
                assert_eq!(p.eval(0.0), 1.0);
                assert_eq!(p.eval(1.0), 0.0);
                assert_eq!(p.eval(-1.0), 0.0);
            } else {
                assert_eq!(p.eval(-0.5), 0.0, "{name}");
                assert!((p.eval(1.0) - 1.0).abs() < 1e-6, "{name}");
                assert!((p.eval(3.0) - 1.0).abs() < 1e-6, "{name}");
                assert!(p.eval(0.5) > 0.0 && p.eval(0.5) < 1.0, "{name}");
            }
        }
    }

    #[test]
    fn square_rises_to_depth_in_document_units() {
        // A 40 x 40 unit square at density 2 in a 64 x 64 unit field.
        let d = 2.0;
        let n = 128;
        let mut cov = Field::new(n, n, Rect::new(0.0, 0.0, 64.0, 64.0));
        for y in 0..n {
            for x in 0..n {
                let (dx, dy) = (x as f64 / d, y as f64 / d);
                if (12.0..52.0).contains(&dx) && (12.0..52.0).contains(&dy) {
                    cov.data[y * n + x] = 1.0;
                }
            }
        }
        let spec = HeightSpec { profile: Profile::Round, width: 4.0, depth: 1.5, ..Default::default() };
        let hf = height_from_coverage(&cov, &spec);
        assert!((hf.sample(32.0, 32.0) - 1.5).abs() < 1e-3);
        assert!(hf.sample(4.0, 4.0).abs() < 1e-3);
        // Halfway up the shoulder: 2 units in, the quarter round is at sqrt(1 - 0.25).
        let mid = hf.sample(14.0, 32.0);
        assert!((mid - 1.5 * 0.75f32.sqrt()).abs() < 0.08, "{mid}");
        let sd = signed_distance(&cov);
        assert!((sd.sample(22.0, 32.0) + 10.0).abs() < 0.3);
    }
}
