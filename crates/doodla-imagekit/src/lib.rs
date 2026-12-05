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

use doodla_core::op::{Params, Reach, Registry, Value};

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
    // Global: each sizes or shapes itself from the whole picture it is given (its
    // content bounds or its rectangle), or lays out or samples all of it.
    for name in ["sticker", "trim", "frame", "palette", "collage"] {
        reg.set_reach(name, Reach::Fn(|_| f64::INFINITY));
    }
    reg.set_reach("shadow", Reach::Fn(shadow_reach));
    // Fixings and placed pictures are drawn from document positions; their shadow
    // patches are cut a few deviations beyond the layer, so a region needs the blur.
    reg.set_reach("tape", Reach::Fn(tape_reach));
    reg.set_reach("photo_corners", Reach::Fn(corners_reach));
    reg.set_reach("paper_clip", Reach::Fn(clip_reach));
    reg.set_reach("push_pin", Reach::Fn(pin_reach));
    reg.set_reach("paste", Reach::Fn(|p| placed_reach(p, false)));
    reg.set_reach("place_photo", Reach::Fn(|p| placed_reach(p, true)));
}

// ---- Reach -------------------------------------------------------------------------

/// Pixels a Gaussian of deviation `sigma` reads (the shared kernel's 3.5 deviations).
fn gauss_reach(sigma: f64) -> f64 {
    if sigma > 0.0 { (3.5 * sigma).ceil() + 1.0 } else { 0.0 }
}

/// A length parameter in pixels, or `default` pixels when it is not given.
fn len_or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.len(name) } else { default }
}

/// Millimeters in pixels.
fn mm_px(p: &Params) -> f64 {
    p.inch() * p.density() / 25.4
}

/// `shadow`: the offset plus the widest blur, when both are given. The defaults scale
/// with the picture's content and the lifted shadow follows its bounds: global.
fn shadow_reach(p: &Params) -> f64 {
    if !(p.is_set("distance") && p.is_set("blur")) {
        return f64::INFINITY;
    }
    let (d, b) = (p.len("distance").abs(), p.len("blur").abs());
    match p.s("style") {
        "drop" | "long" => d + gauss_reach(b) + 2.0,
        "contact" => d + gauss_reach(1.3 * b) + 2.0,
        _ => f64::INFINITY,
    }
}

fn tape_reach(p: &Params) -> f64 {
    let default = mm_px(p) * if p.s("style") == "washi" { 15.0 } else { 24.0 };
    let width = len_or(p, "width", default).max(1.0);
    gauss_reach(0.03 * width + 0.4) + (0.1 * width).ceil() + 2.0
}

fn corners_reach(p: &Params) -> f64 {
    let size = len_or(p, "size", 0.16 * p.len("width").min(p.len("height")));
    gauss_reach(0.035 * size + 0.4) + (0.07 * size).ceil() + 2.0
}

fn clip_reach(p: &Params) -> f64 {
    let wd = len_or(p, "size", 33.0 * mm_px(p)) / 3.6;
    gauss_reach(0.055 * wd + 0.55) + (0.15 * wd).ceil() + 2.0
}

fn pin_reach(p: &Params) -> f64 {
    let rr = 0.5 * len_or(p, "size", 11.0 * mm_px(p));
    gauss_reach(0.3 * rr) + (1.2 * rr).ceil() + 2.0
}

/// `paste` and `place_photo`: the shadow tile reaches three deviations past the layer
/// and the kernel three and a half, so a region needs the difference; with fixings,
/// theirs too (their sizes follow the photo's shorter side, at most).
fn placed_reach(p: &Params, fixings: bool) -> f64 {
    let Some(img) = p.layer("image") else { return 0.0 };
    let (w, h) = (img.width as f64 / img.density, img.height as f64 / img.density);
    let scale = if p.is_set("width") {
        p.f("width") / w.max(1e-9)
    } else if !fixings {
        // Only paste has a scale.
        p.f("scale")
    } else {
        1.0
    };
    let short = w.min(h) * scale * p.density();
    let shadow = !matches!(p.get("shadow"), Value::Str(s) if s == "none");
    let mut r = if shadow { 0.5 * 1.6 * (0.04 * short + 0.5) + 2.0 } else { 0.0 };
    if fixings && p.s("fix") != "none" {
        r += 0.5 * (0.0675 * short).max(0.03 * 24.0 * mm_px(p)) + 4.0;
    }
    r.ceil()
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
