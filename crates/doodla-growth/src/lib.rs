//! The `growth` family: patterns that grow.
//!
//! - [`rd`]: reaction-diffusion fields (spots, stripes, mazes, coral, cells).
//! - [`colonize`]: space colonization (trees, roots, leaf veins, river networks).
//! - [`vine`]: vines along a path and forked lightning.
//! - [`fracture`]: frost on glass and crack networks (mud, craquelure, glaze, shatter).
//! - [`diffgrowth`]: a line that buckles and folds as it grows.
//! - [`aggregate`]: diffusion-limited aggregation and L-systems.
//! - [`draw`]: tapered strokes with leaves and blossoms for any grown lines.
//!
//! Branching generators return lines as a list of `(n, 3)` arrays of `x, y, width`
//! (see [`tree::Tree`]). Every op takes `t`, growth progress from 0 to 1, so anything
//! can be shown part-grown.

use doodla_core::op::Registry;

pub mod aggregate;
pub mod colonize;
pub mod diffgrowth;
pub mod draw;
pub mod fracture;
pub mod rd;
pub mod region;
pub mod tree;
pub mod vine;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [
        rd::REACTION_DIFFUSION,
        colonize::TREE,
        colonize::ROOTS,
        colonize::VEINS,
        colonize::RIVERS,
        colonize::COLONIZE,
        vine::VINE,
        vine::WREATH,
        vine::GARLAND,
        vine::LIGHTNING,
        fracture::FROST,
        fracture::CRACKS,
        diffgrowth::DIFFERENTIAL_GROWTH,
        aggregate::AGGREGATE,
        aggregate::LSYSTEM,
        draw::DRAW_BRANCHES,
        draw::LEAF_OUTLINE,
    ] {
        reg.add(op);
    }
}
