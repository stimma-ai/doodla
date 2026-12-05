//! The `relief` family: light a layer by a height field, raise shapes into
//! heights, and press, stamp and gild paper (blind emboss and deboss, foil, spot
//! gloss).
//!
//! The Rust API is public so other crates can build on it:
//!
//! - heights: [`height_from_alpha`], [`height_from_coverage`],
//!   [`height_from_distance`] and [`signed_distance`], driven by a [`HeightSpec`]
//!   with a [`Profile`];
//! - lighting: [`shade_relief`] lights a layer by a height field with a [`Light`]
//!   and [`ReliefShading`]; [`relief_terms`] returns the normals, cast shadow and
//!   occlusion for callers that composite their own way;
//! - materials: [`surface::shade_surface`] renders reflective surfaces (foils,
//!   gloss) from a [`surface::Surface`] parameter set and a procedural environment.
//!
//! ```
//! use doodla_core::{Color, Layer};
//! use doodla_relief::{HeightSpec, Light, Profile, ReliefShading, height_from_alpha, shade_relief};
//!
//! let mut shape = Layer::new(64, 64, 1.0);
//! for y in 16..48 {
//!     for x in 16..48 {
//!         shape.set_pixel(x, y, [1.0, 1.0, 1.0, 1.0]);
//!     }
//! }
//! let spec = HeightSpec { profile: Profile::Round, width: 4.0, depth: -1.0, ..Default::default() };
//! let height = height_from_alpha(&shape, &spec);
//! let mut paper = Layer::filled(64, 64, 1.0, Color::rgb(0.95, 0.93, 0.88));
//! shade_relief(&mut paper, &height, &Light::default(), &ReliefShading::default());
//! ```

mod distance;
pub mod height;
pub mod light;
pub mod materials;
mod ops;
mod ops_materials;
mod reach;
mod shadow;
pub mod surface;

pub use height::{HeightSpec, Profile, height_from_alpha, height_from_coverage, height_from_distance, signed_distance};
pub use light::{Light, ReliefShading, ReliefTerms, relief_terms, shade_relief};

use doodla_core::op::Registry;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    ops::register(reg);
}
