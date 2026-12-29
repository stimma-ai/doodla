//! The `text` family: fonts, shaping, layout, outlines, text on a path, and text as
//! a field. See `docs/DESIGN.md` for what this crate owns.
//!
//! The layers, bottom up: [`fonts`] (the bundled set and registered fonts, matching),
//! [`shape`] (bidi, script and fallback runs shaped with HarfRust, in ems),
//! [`layout`] (lines, alignment, justification, fitting), [`outline`] (glyph paths),
//! [`onpath`] (text following a curve), [`field`] (signed distance), and [`ops`]
//! (the registered ops). Drawing goes through the vector crate's path fill.

pub mod features;
pub mod field;
pub mod fonts;
pub mod hyphen;
pub mod layout;
pub mod merge;
pub mod onpath;
pub mod ops;
pub mod outline;
pub mod raster_cache;
pub mod shape;

use doodla_core::op::Registry;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    ops::register(reg);
}
