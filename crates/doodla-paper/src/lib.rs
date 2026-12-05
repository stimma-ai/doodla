//! The `paper` family: real paper stocks with the Fields other engines read
//! (surface height, tooth, absorbency), deckled, torn and cut edges, folds and
//! handling, rulings and watermarks, and age.
//!
//! Every physical property is written in inches (or millimeters for relief depth)
//! and scaled by the document's `inch`, so a sheet looks the same at any density:
//! detail finer than a pixel fades out instead of aliasing.

mod common;
mod scatter;
mod sheet;
mod stock;

use doodla_core::op::Registry;

pub use sheet::PAPER;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    reg.add(PAPER);
}

#[cfg(test)]
mod tests;
