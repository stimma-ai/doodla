//! Small helpers shared by the effects ops.

use doodla_core::op::Params;
use doodla_core::{Color, Field, Layer, Rect};

/// Converts document coordinates to pixel coordinates of `layer`.
#[inline]
pub fn doc_to_px(layer: &Layer, x: f64, y: f64) -> (f32, f32) {
    (((x - layer.origin.0) * layer.density) as f32, ((y - layer.origin.1) * layer.density) as f32)
}

/// The point given by the optional `x` and `y` parameters, in pixels of `layer`; each
/// missing coordinate falls back to the center of `frame` (the document, `ctx.canvas`,
/// so a region render places it where the full render does).
pub fn center(p: &Params, layer: &Layer, frame: Rect) -> (f32, f32) {
    let x = if p.is_set("x") { p.f("x") } else { frame.x + frame.w / 2.0 };
    let y = if p.is_set("y") { p.f("y") } else { frame.y + frame.h / 2.0 };
    doc_to_px(layer, x, y)
}

/// `frame` (document units) in pixels of `layer`: `(x0, y0, w, h)`.
pub fn frame_px(layer: &Layer, frame: Rect) -> (f32, f32, f32, f32) {
    let (x0, y0) = doc_to_px(layer, frame.x, frame.y);
    let d = layer.density as f32;
    (x0, y0, frame.w as f32 * d, frame.h as f32 * d)
}

/// The document pixel that `layer`'s pixel `(0, 0)` falls on (its origin times its
/// density, rounded). Coarse grids, pyramids and threshold tiles are phased by it so
/// they line up between a full render and a region render of the same document.
pub fn doc_px_origin(layer: &Layer) -> (i64, i64) {
    ((layer.origin.0 * layer.density).round() as i64, (layer.origin.1 * layer.density).round() as i64)
}

/// [`doc_px_origin`] as the anchor `doodla_core::blur::gaussian_planes_at` takes.
pub fn doc_px_at(layer: &Layer) -> (f64, f64) {
    let (x, y) = doc_px_origin(layer);
    (x as f64, y as f64)
}

/// An optional length parameter in pixels, or `fallback` pixels when it is not set.
pub fn len_or(p: &Params, name: &str, fallback: f32) -> f32 {
    if p.is_set(name) { p.len(name) as f32 } else { fallback }
}

/// Half the shorter side of `frame` (document units), in pixels of `layer`.
pub fn half_min(layer: &Layer, frame: Rect) -> f32 {
    (frame.w.min(frame.h) * layer.density) as f32 / 2.0
}

/// Rec. 709 luminance of linear RGB.
#[inline]
pub fn luma(r: f32, g: f32, b: f32) -> f32 {
    0.2126 * r + 0.7152 * g + 0.0722 * b
}

/// A color in linear light, premultiplied, as `[r, g, b, a]`.
pub fn linear_premul(c: Color) -> [f32; 4] {
    use doodla_core::color::srgb_to_linear;
    [srgb_to_linear(c.r) * c.a, srgb_to_linear(c.g) * c.a, srgb_to_linear(c.b) * c.a, c.a]
}

/// A color in linear light, straight alpha, as `[r, g, b]`.
pub fn linear_rgb(c: Color) -> [f32; 3] {
    use doodla_core::color::srgb_to_linear;
    [srgb_to_linear(c.r), srgb_to_linear(c.g), srgb_to_linear(c.b)]
}

/// The alpha channel of a layer as a plain vector.
pub fn alpha_of(layer: &Layer) -> Vec<f32> {
    layer.data.chunks_exact(4).map(|p| p[3]).collect()
}

/// Wraps a pixel-grid buffer as a field over the layer.
pub fn field_like(layer: &Layer, data: Vec<f32>) -> Field {
    Field::from_data(layer.width, layer.height, layer.extent(), data)
}

/// Smooth Hermite step from 0 at `a` to 1 at `b`.
#[inline]
pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Straight-alpha copy of a premultiplied pixel's color (zero for transparent).
#[inline]
pub fn unpremul(p: &[f32]) -> [f32; 3] {
    if p[3] > 1e-6 {
        let inv = 1.0 / p[3];
        [p[0] * inv, p[1] * inv, p[2] * inv]
    } else {
        [0.0; 3]
    }
}
