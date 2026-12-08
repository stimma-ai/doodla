//! The `paper` family: real paper stocks with the Fields other engines read
//! (surface height, tooth, absorbency), deckled, torn and cut edges, folds and
//! handling, rulings and watermarks, and age.
//!
//! Every physical property is written in inches (or millimeters for relief depth)
//! and scaled by the document's `inch`, so a sheet looks the same at any density:
//! detail finer than a pixel fades out instead of aliasing.

mod age;
mod common;
mod edge;
mod handling;
mod marks;
mod scatter;
mod sheet;
mod stock;

use doodla_core::op::{Params, Reach, Registry};

pub use age::AGE;
pub use edge::{PAPER_EDGE, PERFORATE, PUNCH};
pub use handling::{CRUMPLE, CURL, FOLD, WRINKLE};
pub use marks::{RULING, WATERMARK};
pub use sheet::{PAPER, PAPER_SHEET};

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [PAPER, PAPER_SHEET, PAPER_EDGE, PERFORATE, PUNCH, FOLD, CRUMPLE, WRINKLE, CURL, RULING, WATERMARK, AGE] {
        reg.add(op);
    }
    // A sheet is computed from document positions; lighting reads one pixel around.
    reg.set_reach("paper", Reach::Fn(paper_reach));
    reg.set_reach("paper_sheet", Reach::Fn(paper_reach));
    // Holes are drawn from their centers; each pixel reads only itself.
    reg.set_reach("perforate", Reach::Local);
    reg.set_reach("punch", Reach::Local);
    // Relief from document positions, lit with ambient occlusion over three times the
    // occlusion radius (a Gaussian of 3.5 deviations), plus the normals' stencil.
    reg.set_reach("crumple", Reach::Fn(|p| occlusion_reach(p, 0.07, 1.0)));
    reg.set_reach("wrinkle", Reach::Fn(|p| occlusion_reach(p, 0.08, 0.8)));
    // The mark is blurred by `softness` (3.5 deviations), then lit by its normals.
    reg.set_reach("watermark", Reach::Fn(watermark_reach));
    // Global: the sheet is the layer's own rectangle (paper_edge), or the bounding box of
    // its opaque pixels (fold, curl, ruling, age), so any pixel depends on the whole layer.
    for name in ["paper_edge", "fold", "curl", "ruling", "age"] {
        reg.set_reach(name, Reach::Fn(|_| f64::INFINITY));
    }
}

/// `paper`: two pixels for the slope stencil; a tiled sheet wraps around the layer.
fn paper_reach(p: &Params) -> f64 {
    if p.b("tile") { f64::INFINITY } else { 2.0 }
}

/// Reach of a handling op lit with occlusion radius `k * scale` inches, where `scale`
/// defaults to `default_in` inches.
fn occlusion_reach(p: &Params, k: f64, default_in: f64) -> f64 {
    let inch = p.inch();
    let scale = if p.is_set("scale") && p.f("scale") > 0.0 { p.f("scale") / inch } else { default_in };
    10.5 * k * scale * inch * p.density() + 6.0
}

/// `watermark`: its blur plus the lighting stencil.
fn watermark_reach(p: &Params) -> f64 {
    let inch = p.inch();
    let soft = if p.is_set("softness") && p.f("softness") > 0.0 {
        p.f("softness") / inch
    } else if p.s("style") == "shaded" {
        0.018
    } else {
        0.01
    };
    (3.5 * soft * inch * p.density()).ceil() + 4.0
}

#[cfg(test)]
mod tests;
