//! How far each op reads around a pixel (see `Reach` in the core), so region renders
//! draw just enough margin. Every bound is generous: cast shadows reach as far as the
//! tallest relief throws them, occlusion reads several of its radii, and the height
//! profiles reach their widths. Ops whose look depends on a whole shape (an inflated
//! dome, a horizon placed at the middle of the shape) say so with infinity.

use doodla_core::op::{Params, Reach, Registry};

/// Pixels per millimeter for this call.
fn mm_px(p: &Params) -> f64 {
    p.inch() / 25.4 * p.density()
}

/// A length parameter in pixels, or `default_mm` millimeters when unset.
fn len_px(p: &Params, name: &str, default_mm: f64) -> f64 {
    if p.is_set(name) { p.len(name).abs() } else { default_mm * mm_px(p) }
}

/// How far a relief `h_px` tall casts its shadow under this call's light, or
/// infinity for a positioned light (whose rays can come from anywhere).
fn shadow_px(p: &Params, h_px: f64) -> f64 {
    if p.is_set("light_position") {
        return f64::INFINITY;
    }
    let e = p.angle("light_elevation");
    h_px / e.tan().max(0.05)
}

/// Reach of a raised material's ground: cast shadow, contact occlusion and the soft
/// drop shadow of a relief `depth_px` tall.
fn ground_px(p: &Params, depth_px: f64) -> f64 {
    let drop = 1.5 * depth_px;
    shadow_px(p, depth_px) + 3.5 * 0.35 * mm_px(p) + (12.0 * 0.5 * mm_px(p)).max(8.0 * drop)
}

fn relief(p: &Params) -> f64 {
    let Some(f) = p.field("height") else { return 0.0 };
    let (lo, hi) = f.min_max();
    let h = (hi - lo).max(0.0) as f64 * p.f("strength") * p.density();
    let soft = len_px(p, "shadow_softness", 0.3);
    let occ = len_px(p, "occlusion_radius", 1.0);
    let shadow = if p.f("shadow") > 0.0 { shadow_px(p, h) + 3.0 * soft } else { 0.0 };
    let ao = if p.f("occlusion") > 0.0 { 12.0 * occ } else { 0.0 };
    shadow.max(ao) + 8.0
}

fn relief_height(p: &Params) -> f64 {
    let w = len_px(p, "width", 1.2);
    w * 2.25 + p.len("offset").abs() + 3.5 * p.len("soften").abs() + 8.0
}

fn press(p: &Params) -> f64 {
    let w = len_px(p, "width", 0.68);
    let d = len_px(p, "depth", 0.36) * p.f("strength") * 1.18;
    let heights = 2.8 * w + 4.0 * len_px(p, "soften", 0.13);
    let light = (shadow_px(p, d) + 3.0 * 0.36 * mm_px(p)).max(12.0 * 0.50 * mm_px(p));
    heights + light + 3.5 * 0.32 * mm_px(p) + 8.0
}

fn foil(p: &Params) -> f64 {
    if p.f("wear") > 0.0 && (p.is_set("paper") || p.is_set("height")) {
        // Wear follows the paper's grain measured over the whole stamp.
        return f64::INFINITY;
    }
    let die = 0.92 * mm_px(p);
    let d = len_px(p, "deboss", 0.05);
    let light = (shadow_px(p, d) + 3.0 * 0.12 * mm_px(p)).max(12.0 * 0.3 * mm_px(p));
    die + light + 8.0
}

fn spot_gloss(p: &Params) -> f64 {
    let edge = len_px(p, "edge_width", 0.3);
    edge + shadow_px(p, len_px(p, "thickness", 0.05)) + 3.0 * 0.1 * mm_px(p) + 8.0
}

fn chrome(p: &Params) -> f64 {
    if !p.is_set("horizon") {
        // The horizon defaults to the middle of the whole shape.
        return f64::INFINITY;
    }
    let bevel = len_px(p, "bevel", 0.9);
    bevel + ground_px(p, if p.is_set("depth") { p.len("depth").abs() } else { bevel }) + 8.0
}

fn plastic(p: &Params) -> f64 {
    let bevel = len_px(p, "bevel", 1.2);
    bevel + ground_px(p, if p.is_set("depth") { p.len("depth").abs() } else { 0.8 * bevel }) + 8.0
}

fn enamel(p: &Params) -> f64 {
    let line = len_px(p, "line_width", 0.35);
    let heights = len_px(p, "rim", 0.6) + 14.0 * line;
    heights + ground_px(p, len_px(p, "depth", 0.5)) + 8.0
}

fn wax(p: &Params) -> f64 {
    if !(p.is_set("x") && p.is_set("y") && p.is_set("radius")) {
        // The pool is placed and sized from the whole design.
        return f64::INFINITY;
    }
    let r = p.len("radius").abs();
    1.5 * r + ground_px(p, 0.14 * r) + 8.0
}

fn whole_shape(_: &Params) -> f64 {
    // The dome over a shape is solved over the whole shape at once.
    f64::INFINITY
}

/// Declares the reach of every op in the family.
pub(crate) fn register(reg: &mut Registry) {
    reg.set_reach("relief", Reach::Fn(relief));
    reg.set_reach("relief_height", Reach::Fn(relief_height));
    reg.set_reach("emboss", Reach::Fn(press));
    reg.set_reach("deboss", Reach::Fn(press));
    reg.set_reach("foil", Reach::Fn(foil));
    reg.set_reach("holo_foil", Reach::Fn(foil));
    reg.set_reach("spot_gloss", Reach::Fn(spot_gloss));
    reg.set_reach("chrome", Reach::Fn(chrome));
    reg.set_reach("plastic", Reach::Fn(plastic));
    reg.set_reach("enamel", Reach::Fn(enamel));
    reg.set_reach("wax_seal", Reach::Fn(wax));
    reg.set_reach("inflate", Reach::Fn(whole_shape));
    reg.set_reach("gel", Reach::Fn(whole_shape));
    reg.set_reach("clay", Reach::Fn(whole_shape));
}
