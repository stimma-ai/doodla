//! The `growth` family: patterns that grow.
//!
//! - [`rd`]: reaction-diffusion fields (spots, stripes, mazes, coral, cells).
//! - [`colonize`]: space colonization (trees, roots, leaf veins, river networks).
//! - [`vine`]: vines along a path and forked lightning.
//! - [`fracture`]: frost on glass and crack networks (mud, craquelure, glaze, shatter).
//! - [`diffgrowth`]: a line that buckles and folds as it grows.
//! - [`aggregate`]: diffusion-limited aggregation and L-systems.
//! - [`fern`]: botanical/IFS fractals (spleenwort, maidenhair, tree fern, Romanesco).
//! - [`apollonian`]: recursive Apollonian fractal circle gaskets.
//! - [`fractal`]: geometric fractal curves and canopies (Koch, dragon, Hilbert, Gosper, Sierpinski, Levy, Minkowski, Pythagoras).
//! - [`dendrite`]: high-detail shaded dendritic DLA crystals from point, line, ring, geode or star seeds.
//! - [`fractal_field`]: escape-time Julia, Mandelbrot and Burning Ship filigree fields.
//! - [`draw`]: tapered strokes with leaves and blossoms for any grown lines.
//!
//! Branching generators return lines as a list of `(n, 3)` arrays of `x, y, width`
//! (see [`tree::Tree`]). Every op takes `t`, growth progress from 0 to 1, so anything
//! can be shown part-grown.

use doodla_core::op::{Params, Reach, Registry, Value};

pub mod aggregate;
pub mod apollonian;
pub mod colonize;
pub mod dendrite;
pub mod diffgrowth;
pub mod draw;
pub mod fern;
pub mod fractal;
pub mod fractal_field;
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
        fern::FERN,
        apollonian::APOLLONIAN,
        fractal::FRACTAL_CURVE,
        dendrite::DENDRITE,
        fractal_field::FRACTAL_FIELD,
        draw::DRAW_BRANCHES,
        draw::LEAF_OUTLINE,
    ] {
        reg.add(op);
        reg.set_reach(op.name, reach(op.name));
    }
}

/// How far each op reads around a pixel. The generators lay out their lines and
/// patterns over the whole document (`ctx.canvas`), whatever part of it is being
/// rendered, and draw_branches paints geometry given in document units, so with plain
/// numbers and points a region render can draw just the region (local). A Field,
/// Layer or Flow argument may itself have been made for just the region, while the
/// growth depends on all of it, so those calls are global.
fn reach(op: &str) -> Reach {
    fn rasters(p: &Params, names: &[&str]) -> f64 {
        let raster = |v: &Value| matches!(v, Value::Field(_) | Value::Layer(_) | Value::Object(_));
        if names.iter().any(|n| raster(p.get(n))) { f64::INFINITY } else { 0.0 }
    }
    match op {
        "reaction_diffusion" => {
            Reach::Fn(|p| rasters(p, &["grow_from", "inside", "scale", "mix", "feed", "kill", "flow"]))
        }
        "tree" => Reach::Fn(|p| rasters(p, &["crown", "avoid"])),
        "roots" | "rivers" | "colonize" => Reach::Fn(|p| rasters(p, &["inside", "avoid"])),
        "veins" => Reach::Fn(|p| rasters(p, &["shape"])),
        "wreath" => Reach::Fn(|p| rasters(p, &["around"])),
        "frost" | "cracks" | "aggregate" | "differential_growth" => Reach::Fn(|p| rasters(p, &["inside"])),
        _ => Reach::Local,
    }
}
