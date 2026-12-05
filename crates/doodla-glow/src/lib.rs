//! The `glow` family: lines drawn in light.
//!
//! - [`beam`]: a spot traced along paths (vector displays, oscilloscopes, laser
//!   projectors) with dwell, persistence, jitter and flicker; `light_trail` for
//!   long-exposure light painting.
//!
//! Every emitter deposits linear-light energy into a [`light::LightBuf`], spreads it
//! with multi-scale glow, and exposes it onto the layer so bright cores saturate
//! toward white while halos keep their color.

pub mod beam;
pub mod font;
pub mod geom;
pub mod input;
pub mod light;
pub mod neon;

use doodla_core::op::Registry;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [beam::BEAM, beam::LIGHT_TRAIL, font::VECTOR_TEXT, neon::NEON_TUBE] {
        reg.add(op);
    }
}
