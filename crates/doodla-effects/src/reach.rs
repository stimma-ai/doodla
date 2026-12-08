//! How far each op reads around a pixel (see `Reach` in the core), so a region render
//! draws just enough margin and still matches the full render.
//!
//! - Distortions reach as far as they can move a pixel (twice that with mirrored
//!   edges, which reflect back from up to that far), plus room for the resampling
//!   filter. Wrapped edges, and maps laid out over the whole document (polar,
//!   perspective, lens, kaleidoscope, mirror, a default radius), are global.
//! - Light reaches as far as its widest blur, pyramid level included.
//! - Layer styles reach their offset plus blur plus spread.
//! - Ops that normalize over, or lay their look out across, the whole image (glitch,
//!   CRT, VHS, oil paint and cartoon's multi-scale structure, error diffusion) are
//!   global.

use doodla_core::op::{Params, Reach, Registry};

/// Gaussian support used by the blurs, in deviations.
const T: f64 = 3.6;
/// Room for resampling filters and minified footprints, in pixels.
const FILTER: f64 = 16.0;

/// A reach function: pixels read around each pixel for these arguments.
type ReachFn = fn(&Params) -> f64;

fn global(_: &Params) -> f64 {
    f64::INFINITY
}

/// How much farther than a displacement an edge mode makes the op read.
fn edge_factor(p: &Params) -> f64 {
    match p.s("edges") {
        "wrap" => f64::INFINITY,
        "mirror" => 2.0,
        _ => 1.0,
    }
}

/// The largest absolute value of a length (or a Field of lengths), in pixels.
fn len_max(p: &Params, name: &str) -> f64 {
    let (lo, hi) = p.len_scalar(name).bounds();
    lo.abs().max(hi.abs())
}

fn moved(p: &Params, by: f64) -> f64 {
    let k = edge_factor(p);
    if k.is_infinite() { k } else { by * k + FILTER }
}

fn radius_or_global(p: &Params, k: f64) -> f64 {
    if p.is_set("radius") { moved(p, k * p.len("radius").abs()) } else { f64::INFINITY }
}

fn displace(p: &Params) -> f64 {
    // Refraction is scaled by the steepest slope over the whole layer.
    if p.s("mode") == "refract" { f64::INFINITY } else { moved(p, len_max(p, "distance")) }
}

fn amplitude(p: &Params) -> f64 {
    moved(p, p.len("amplitude").abs())
}

fn twirl(p: &Params) -> f64 {
    // A point at radius r turns along a chord of at most 2r.
    radius_or_global(p, 2.0)
}

fn within_radius(p: &Params) -> f64 {
    radius_or_global(p, 1.0)
}

fn mesh_warp(p: &Params) -> f64 {
    // Given points are measured from the document's grid; random ones wander up to
    // `jitter`, and the smooth curves through them overshoot a little.
    if p.is_set("points") { f64::INFINITY } else { moved(p, 1.5 * p.len("jitter").abs()) }
}

fn offset(p: &Params) -> f64 {
    moved(p, (p.f_or("dx", 0.0) * p.density()).hypot(p.f_or("dy", 0.0) * p.density()))
}

fn turbulent(p: &Params) -> f64 {
    // Swirls are normalized by their speed over the whole layer.
    if p.s("kind") == "swirl" { f64::INFINITY } else { moved(p, 1.5 * len_max(p, "distance")) }
}

fn liquify(p: &Params) -> f64 {
    moved(p, len_max(p, "distance"))
}

fn bloom(p: &Params) -> f64 {
    T * 2.8 * p.len("radius").abs() + 2.0 * 32.0 + 8.0
}

fn glow(p: &Params) -> f64 {
    T * p.len("radius").abs() + 2.0 * 32.0 + 8.0
}

fn halation(p: &Params) -> f64 {
    T * 1.5 * p.len("radius").abs() + 8.0
}

fn aberration(p: &Params) -> f64 {
    // Radial fringes move no pixel of the document by more than half the strength
    // about the document's center; another center can be anywhere.
    if p.s("mode") == "radial" && p.is_set("center") {
        return f64::INFINITY;
    }
    0.5 * p.len("strength").abs() + 4.0
}

fn streaks(p: &Params) -> f64 {
    // Widest streak deviation: 0.9 of `length`, at half resolution.
    T * 0.9 * p.len("length").abs() + 16.0
}

fn soft_focus(p: &Params) -> f64 {
    T * p.len("radius").abs() + 4.0
}

fn drop_shadow(p: &Params) -> f64 {
    let [dx, dy] = crate::styles::shadow_offset(p, 6.0, 8.0);
    (dx as f64).hypot(dy as f64) + p.len("spread").abs() + T * p.len("blur").abs() + 4.0
}

fn inner_shadow(p: &Params) -> f64 {
    let [dx, dy] = crate::styles::shadow_offset(p, 4.0, 5.0);
    (dx as f64).hypot(dy as f64) + p.len("choke").abs() + T * p.len("blur").abs() + 4.0
}

fn outer_glow(p: &Params) -> f64 {
    p.len("spread").abs() + T * 0.6 * p.len("radius").abs() + 4.0
}

fn inner_glow(p: &Params) -> f64 {
    p.len("choke").abs() + T * 0.85 * p.len("radius").abs() + 4.0
}

fn outline(p: &Params) -> f64 {
    // Sharp corners reach out to the miter limit; corner fitting reads 8 more pixels.
    let k = if p.s("corners") == "sharp" { p.f("miter_limit") } else { 1.0 };
    p.len("width").abs() * k + 12.0
}

fn bevel(p: &Params) -> f64 {
    let size = p.len("size").abs();
    let soft = p.len("soften").abs() + if p.s("style") == "chisel" { 0.0 } else { 0.08 * size };
    size + T * soft + 4.0
}

fn gradient_overlay(p: &Params) -> f64 {
    // Fitted to the shape's bounds over the whole layer, or to the document.
    if p.s("fit") == "shape" { f64::INFINITY } else { 0.0 }
}

fn long_shadow(p: &Params) -> f64 {
    p.len("length").abs() + 2.0
}

fn neon(p: &Params) -> f64 {
    0.5 * p.len("width").abs() + T * p.len("glow").abs() + 4.0
}

fn dither(p: &Params) -> f64 {
    // Threshold tiles are laid in document pixels; error diffusion runs across the
    // whole image, and chunky dots are counted from the layer's corner.
    let tiled = matches!(p.s("method"), "ordered" | "blue_noise");
    if tiled && p.len("size") <= 1.5 { 0.0 } else { f64::INFINITY }
}

fn pixelate(p: &Params) -> f64 {
    // A pixel takes the mean of its whole cell.
    2.0 * p.len("size").abs() + 4.0
}

fn crystallize(p: &Params) -> f64 {
    3.0 * p.len("size").abs() + 4.0
}

fn mosaic(p: &Params) -> f64 {
    3.0 * p.len("size").abs() + p.len("grout").abs() + 4.0
}

fn pointillize(p: &Params) -> f64 {
    // Dots are colored from a blurred image at their centers, up to a dot away.
    3.0 * p.len("size").abs() + 4.0
}

fn find_edges(p: &Params) -> f64 {
    T * 0.5 * p.len("width").abs().max(1.0) + 3.0
}

fn gray_emboss(p: &Params) -> f64 {
    T * 0.5 * p.len("distance").abs().max(0.8) + 3.0
}

/// Declares the reach of every op in the family.
pub fn register(reg: &mut Registry) {
    let fns: [(&str, ReachFn); 42] = [
        ("displace", displace),
        ("wave", amplitude),
        ("ripple", amplitude),
        ("twirl", twirl),
        ("pinch", within_radius),
        ("bulge", within_radius),
        ("spherize", within_radius),
        ("polar", global),
        ("perspective", global),
        ("mesh_warp", mesh_warp),
        ("lens_distortion", global),
        ("kaleidoscope", global),
        ("mirror", global),
        ("offset", offset),
        ("turbulent_displace", turbulent),
        ("liquify", liquify),
        ("bloom", bloom),
        ("glow", glow),
        ("halation", halation),
        ("chromatic_aberration", aberration),
        ("light_rays", global),
        ("anamorphic_streaks", streaks),
        ("soft_focus", soft_focus),
        ("drop_shadow", drop_shadow),
        ("inner_shadow", inner_shadow),
        ("outer_glow", outer_glow),
        ("inner_glow", inner_glow),
        ("outline", outline),
        ("bevel", bevel),
        ("gradient_overlay", gradient_overlay),
        ("long_shadow", long_shadow),
        ("neon", neon),
        ("dither", dither),
        ("pixelate", pixelate),
        ("mosaic", mosaic),
        ("crystallize", crystallize),
        ("find_edges", find_edges),
        ("gray_emboss", gray_emboss),
        ("oil_paint", global),
        ("cartoon", global),
        ("pointillize", pointillize),
        ("glitch", global),
    ];
    for (name, f) in fns {
        reg.set_reach(name, Reach::Fn(f));
    }
    for name in ["crt", "vhs"] {
        reg.set_reach(name, Reach::Fn(global));
    }
    // Each pixel from the same document point only (lit and laid out over the
    // document, not the layer).
    for name in ["light_leak", "vignette", "lens_flare", "color_overlay", "pattern_overlay", "solarize"] {
        reg.set_reach(name, Reach::Local);
    }
}
