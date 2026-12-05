//! The `imagekit` family of doodla ops: treatments for photographs and cutouts.
//!
//! - [`sticker`]: die-cut sticker with a border that follows the alpha, gloss and a peeling corner.
//! - [`edges`] (`trim`): torn, scissor, deckle, pinking and rounded paper edges.
//! - [`frames`]: instant print, aged print, film strip, slide mount, stamp and mat.
//! - [`fixings`]: tape, photo corners, paper clip and push pin.
//! - [`shadow`]: drop, contact, long and lifted-corner shadows.
//! - [`color`] (`palette`): OKLab palettes with lightest, darkest and accent roles.
//! - [`collage`] (`paste`, `place_photo`, `collage`): pasting pictures, laying a photo on a desk
//!   (tilted, shadowed, held down), and laying several out on a page.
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
        collage::PLACE_PHOTO,
        collage::COLLAGE,
    ] {
        reg.add(op);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::{Color, Layer, par};

    #[test]
    fn edt_and_place_are_thread_count_deterministic() {
        let mask: Vec<bool> = (0..130 * 97).map(|i| (i * 37 + 13) % 19 == 0).collect();
        let d1 = par::with_threads(1, || dist::edt_sq(&mask, 130, 97));
        let d4 = par::with_threads(4, || dist::edt_sq(&mask, 130, 97));
        assert_eq!(d1, d4);

        let img = Layer::filled(48, 36, 1.0, Color::parse("#3a6ea5").unwrap());
        let pl = collage::Placement { cx: 64.0, cy: 64.0, scale: 0.7, angle: 0.25 };
        let sh = Some((shadow::Style::Drop, Color::parse("black").unwrap()));
        let p1 = par::with_threads(1, || {
            let mut dst = Layer::filled(128, 128, 1.0, Color::parse("#f4f1ea").unwrap());
            collage::place(&mut dst, &img, &pl, sh, true).unwrap();
            dst.data
        });
        let p4 = par::with_threads(4, || {
            let mut dst = Layer::filled(128, 128, 1.0, Color::parse("#f4f1ea").unwrap());
            collage::place(&mut dst, &img, &pl, sh, true).unwrap();
            dst.data
        });
        assert_eq!(p1, p4);
    }
}
