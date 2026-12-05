//! The `text` family: fonts, shaping, layout, outlines, text on a path, and text as
//! a field. See `docs/DESIGN.md` for what this crate owns.

pub mod features;
pub mod fonts;
pub mod layout;
pub mod outline;
pub mod raster;
pub mod shape;

use doodla_core::op::Registry;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    let _ = reg;
}
