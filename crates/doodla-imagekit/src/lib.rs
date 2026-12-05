//! The `imagekit` family of doodla ops: treatments for photographs and cutouts.
//!
//! - [`sticker`]: die-cut sticker with a border that follows the alpha, gloss and a peeling corner.
//! - [`edges`] (`trim`): torn, scissor, deckle, pinking and rounded paper edges.
//! - [`frames`]: instant print, aged print, film strip, slide mount, stamp and mat.
//! - [`fixings`]: tape, photo corners, paper clip and push pin.
//! - [`shadow`]: drop, contact, long and lifted-corner shadows.
//! - [`color`] (`palette`): OKLab palettes with lightest, darkest and accent roles.
//! - [`collage`] (`paste`, `collage`): pasting pictures and laying several out on a page.
//!
//! Ops that add room around a picture (sticker, frame, shadow) replace the layer with
//! a bigger one whose origin moves, so the picture keeps its place in the document.

pub mod collage;
pub mod color;
pub mod dist;
pub mod edges;
pub mod fixings;
pub mod frames;
pub mod shadow;
pub mod sticker;
pub mod util;

use doodla_core::op::Registry;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [
        sticker::STICKER,
        edges::TRIM,
        frames::FRAME,
        fixings::TAPE,
        fixings::PHOTO_CORNERS,
        fixings::PAPER_CLIP,
        fixings::PUSH_PIN,
        shadow::SHADOW,
        color::PALETTE,
        collage::PASTE,
        collage::COLLAGE,
    ] {
        reg.add(op);
    }
}
