//! The `glass` family: looking through something.
//!
//! Frosted, reeded, dimpled, hammered, pebbled and seeded glass, glass blocks and
//! prisms; drops and condensation on a window; water with ripples and caustics; heat
//! shimmer; a magnifier; thick glass panels and glass in any shape.
//!
//! Every one is a surface (a height field) over the layer beneath, rendered by the
//! shared [`optics`]: refraction by the surface slope with dispersion, frosting,
//! tint, Fresnel reflection of a procedural environment (from `doodla-relief`),
//! dark rims where light cannot leave the glass, and caustics.
//!
//! The Rust API is public: [`surfaces::surface_height`] gives patterned surfaces,
//! [`drops::wet_window`] a wet window, [`waves`] water and hot air, and
//! [`optics::render`] looks through any height field.

pub mod drops;
mod ops;
pub mod optics;
pub mod surfaces;
pub mod waves;

use doodla_core::op::Registry;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    ops::register(reg);
}
