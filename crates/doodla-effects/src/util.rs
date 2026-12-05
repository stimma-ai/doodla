//! Small helpers shared by the effects ops.

use doodla_core::blur::{self, Edge};
use doodla_core::op::Params;
use doodla_core::par;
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

/// The shrink factor the core Gaussian uses for deviation `sigma` (pixels): it blurs
/// wide deviations on a box-reduced copy, reduced from the buffer's pixel 0.
pub fn reduce_tile(sigma: f32) -> i64 {
    let mut f = 1i64;
    while f < (1 << 20) && sigma / f as f32 >= 8.0 {
        f *= 2;
    }
    f
}

/// [`doodla_core::blur::gaussian_planes`] of a `w x h` buffer of `C`-value pixels
/// whose pixel 0 is the document pixel `origin`, lined up with the document. The core
/// reduces wide blurs in blocks counted from pixel 0, so the buffer is first padded
/// (as `edge` would extend it) to start on a multiple of the block size; a region
/// render then blurs exactly like the full render.
// TODO(consolidate): the core blur could take the document phase itself.
pub fn gaussian_aligned<const C: usize>(
    data: &mut [f32],
    w: usize,
    h: usize,
    sx: f32,
    sy: f32,
    edge: Edge,
    origin: (i64, i64),
) {
    let (fx, fy) = (reduce_tile(sx), reduce_tile(sy));
    let (px, py) = (origin.0.rem_euclid(fx) as usize, origin.1.rem_euclid(fy) as usize);
    if (px, py) == (0, 0) || w == 0 || h == 0 || edge == Edge::Wrap {
        blur::gaussian_planes::<C>(data, w, h, sx, sy, edge);
        return;
    }
    let (pw, ph) = (w + px, h + py);
    let mut buf = vec![0.0f32; pw * ph * C];
    let extend = edge == Edge::Extend;
    par::rows_mut(&mut buf, pw * C, |y, row| {
        if y < py && !extend {
            return;
        }
        let sy_ = y.saturating_sub(py);
        let src = &data[sy_ * w * C..(sy_ + 1) * w * C];
        row[px * C..].copy_from_slice(src);
        if extend {
            for x in 0..px {
                row[x * C..(x + 1) * C].copy_from_slice(&src[..C]);
            }
        }
    });
    blur::gaussian_planes::<C>(&mut buf, pw, ph, sx, sy, edge);
    par::rows_mut(data, w * C, |y, row| {
        row.copy_from_slice(&buf[((y + py) * pw + px) * C..((y + py) * pw + px + w) * C]);
    });
}
