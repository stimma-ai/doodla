//! Helpers for program rendering: compositing named layers and cropping regions.

use crate::convert::to_pyerr;
use crate::layer::PyLayer;
use doodla_core::blend::{BlendMode, Composite, composite as composite_layers};
use doodla_core::{Layer, Rect};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use std::sync::Arc;

/// Composites `src` onto `dst` in place with a blend mode and opacity. `x` and `y`
/// offset the source in destination pixels.
#[pyfunction]
#[pyo3(signature = (dst, src, blend = "normal", opacity = 1.0, x = 0, y = 0))]
pub fn composite(
    py: Python<'_>,
    dst: &Bound<'_, PyLayer>,
    src: &Bound<'_, PyLayer>,
    blend: &str,
    opacity: f32,
    x: i64,
    y: i64,
) -> PyResult<()> {
    let mode = BlendMode::parse(blend).map_err(to_pyerr)?;
    if !(0.0..=1.0).contains(&opacity) {
        return Err(PyValueError::new_err(format!("opacity must be between 0 and 1, got {opacity}")));
    }
    let s = src.borrow().inner.clone();
    let mut d = dst.borrow_mut();
    let dl = Arc::make_mut(&mut d.inner);
    py.detach(|| composite_layers(dl, &s, &Composite { mode, opacity, offset: (x, y), mask: None }));
    Ok(())
}

/// A copy of the pixel rectangle `(x, y, w, h)` of a layer, clipped to it. The copy
/// keeps the density and its origin is moved so document positions still agree.
#[pyfunction]
pub fn crop(layer: &Bound<'_, PyLayer>, x: usize, y: usize, w: usize, h: usize) -> PyResult<PyLayer> {
    let src = layer.borrow().inner.clone();
    let x1 = (x + w).min(src.width);
    let y1 = (y + h).min(src.height);
    if x >= x1 || y >= y1 {
        return Err(PyValueError::new_err("crop rectangle is outside the layer"));
    }
    let (cw, ch) = (x1 - x, y1 - y);
    let mut data = Vec::with_capacity(cw * ch * 4);
    for row in y..y1 {
        data.extend_from_slice(&src.row(row)[x * 4..x1 * 4]);
    }
    let mut out = Layer::from_data(cw, ch, src.density, data);
    out.origin = (src.origin.0 + x as f64 / src.density, src.origin.1 + y as f64 / src.density);
    Ok(PyLayer { inner: Arc::new(out) })
}

/// Names of the blend modes `composite` accepts.
#[pyfunction]
pub fn blend_modes() -> Vec<&'static str> {
    BlendMode::NAMES.to_vec()
}

/// Moves a layer's origin (its top-left corner in document units) in place, so a
/// region of a document can be rendered on a layer the size of the region.
#[pyfunction]
pub fn set_origin(layer: &Bound<'_, PyLayer>, x: f64, y: f64) -> PyResult<()> {
    if !(x.is_finite() && y.is_finite()) {
        return Err(PyValueError::new_err("origin must be finite"));
    }
    let mut l = layer.borrow_mut();
    Arc::make_mut(&mut l.inner).origin = (x, y);
    Ok(())
}

/// Moves a layer's pixel buffer out into a plain `Layer`, leaving `layer` empty.
/// Used by the program renderer to hand finished surfaces directly to `Image`
/// without copying their pixels.
#[pyfunction]
pub fn take_layer(layer: &Bound<'_, PyLayer>) -> PyLayer {
    let mut l = layer.borrow_mut();
    let prev = std::mem::replace(&mut l.inner, Arc::new(Layer::default()));
    PyLayer { inner: prev }
}

/// Returns a plain `Layer` sharing `layer`'s pixel buffer copy-on-write (any later
/// mutation copies automatically via `Arc::make_mut`).
#[pyfunction]
pub fn share_layer(layer: &Bound<'_, PyLayer>) -> PyLayer {
    PyLayer { inner: layer.borrow().inner.clone() }
}

/// The document rectangle a canvas belongs to, when it is a region of a larger
/// document: its `_document` attribute `(x, y, w, h)`, set by the program renderer.
/// Verbs that fill "the whole canvas" with an image place it on this rectangle so a
/// region shows the same part of the image as the full render.
pub fn document_rect(obj: &Bound<'_, PyAny>) -> Option<Rect> {
    let v = obj.getattr("_document").ok()?;
    let (x, y, w, h): (f64, f64, f64, f64) = v.extract().ok()?;
    ([x, y, w, h].iter().all(|v| v.is_finite()) && w > 0.0 && h > 0.0).then(|| Rect::new(x, y, w, h))
}
