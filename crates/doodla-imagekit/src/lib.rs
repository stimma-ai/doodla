//! The `imagekit` family of doodla ops. See `docs/DESIGN.md` for what this crate owns.

use doodla_core::op::Registry;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    let _ = reg;
}
