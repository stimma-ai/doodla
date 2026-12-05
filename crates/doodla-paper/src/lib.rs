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

use doodla_core::op::Registry;

pub use age::AGE;
pub use edge::{PAPER_EDGE, PERFORATE, PUNCH};
pub use handling::{CRUMPLE, CURL, FOLD, WRINKLE};
pub use marks::{RULING, WATERMARK};
pub use sheet::PAPER;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [PAPER, PAPER_EDGE, PERFORATE, PUNCH, FOLD, CRUMPLE, WRINKLE, CURL, RULING, WATERMARK, AGE] {
        reg.add(op);
    }
}

#[cfg(test)]
mod tests;
