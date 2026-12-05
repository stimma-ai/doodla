//! The `growth` family: patterns that grow.
//!
//! - [`rd`]: reaction-diffusion fields (spots, stripes, mazes, coral, cells).
//!
//! Every op takes `t`, growth progress from 0 to 1, so anything can be shown part-grown.

use doodla_core::op::Registry;

pub mod rd;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    reg.add(rd::REACTION_DIFFUSION);
}
