//! The `Layer` and `Field` Python classes.

use crate::convert::{as_f32_array, to_pyerr};
use doodla_core::image::{self, JpegOptions, PngOptions};
use doodla_core::op::to_color;
use doodla_core::{Field, Layer, Rect};
use numpy::{PyArray1, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyBytes;
use std::sync::Arc;

/// RGBA pixels with a density (pixels per document unit). Filters and materials are
/// methods; most change the layer in place and return it.
#[pyclass(name = "Layer", module = "doodla._native", subclass)]
pub struct PyLayer {
    pub inner: Arc<Layer>,
}

fn save_png(layer: &Layer, path: &str, bits: u8, dither: bool, dpi: Option<f64>) -> PyResult<()> {
    let lower = path.to_ascii_lowercase();
    if !lower.ends_with(".png") {
        return Err(PyValueError::new_err(format!("save() writes .png or .jpg files; '{path}' is neither")));
    }
    let bytes = image::encode_png(layer, PngOptions { bits, dither, dpi }).map_err(to_pyerr)?;
    std::fs::write(path, bytes)?;
    Ok(())
}

#[pymethods]
impl PyLayer {
    /// A transparent layer `width x height` document units in size at `density`
    /// pixels per unit, optionally filled with `background` (any color argument).
    #[new]
    #[pyo3(signature = (width, height, density = 1.0, background = None))]
    fn new(width: f64, height: f64, density: f64, background: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let mut l = Layer::try_with_doc_size(width, height, density).map_err(to_pyerr)?;
        if let Some(bg) = background {
            l.fill(to_color(&crate::convert::to_value(bg)?).map_err(to_pyerr)?);
        }
        Ok(Self { inner: Arc::new(l) })
    }

    /// A layer from an array of shape `(h, w, 4)`, `(h, w, 3)` or `(h, w)`. Floats are
    /// 0..1, `uint8` is 0..255. Colors are straight alpha unless `premultiplied`.
    #[staticmethod]
    #[pyo3(signature = (array, density = 1.0, premultiplied = false))]
    fn from_numpy(array: &Bound<'_, PyAny>, density: f64, premultiplied: bool) -> PyResult<Self> {
        let is_u8 = array
            .getattr("dtype")
            .and_then(|d| d.str())
            .map(|s| s.to_str().map(|s| s == "uint8").unwrap_or(false))
            .unwrap_or(false);
        let a = as_f32_array(array)?;
        let shape = a.shape().to_vec();
        let (h, w, ch) = match shape.as_slice() {
            [h, w] => (*h, *w, 1),
            [h, w, c] if (1..=4).contains(c) => (*h, *w, *c),
            _ => {
                return Err(PyValueError::new_err(format!(
                    "expected an array of shape (h, w), (h, w, 3) or (h, w, 4), got {shape:?}"
                )));
            }
        };
        check_density(density)?;
        if w == 0 || h == 0 {
            return Err(PyValueError::new_err(format!(
                "a Layer needs at least one pixel, got an empty array of shape {shape:?}"
            )));
        }
        if w.checked_mul(h).is_none_or(|n| n > doodla_core::layer::MAX_LAYER_PIXELS) {
            return Err(PyValueError::new_err(format!("a {w} x {h} array is over the layer size limit")));
        }
        let src = a.to_vec()?;
        let k = if is_u8 { 1.0 / 255.0 } else { 1.0 };
        let mut data = vec![0.0f32; w * h * 4];
        for (i, px) in data.chunks_exact_mut(4).enumerate() {
            let s = &src[i * ch..i * ch + ch];
            let (r, g, b, al) = match ch {
                1 => (s[0], s[0], s[0], 1.0 / k),
                2 => (s[0], s[0], s[0], s[1]),
                3 => (s[0], s[1], s[2], 1.0 / k),
                _ => (s[0], s[1], s[2], s[3]),
            };
            let al = al * k;
            let m = if premultiplied { k } else { k * al };
            px.copy_from_slice(&[r * m, g * m, b * m, al]);
        }
        Ok(Self { inner: Arc::new(Layer::from_data(w, h, density, data)) })
    }

    /// The pixels as a float32 array of shape `(h, w, 4)`, straight alpha unless
    /// `premultiplied`.
    #[pyo3(signature = (premultiplied = false))]
    fn numpy<'py>(&self, py: Python<'py>, premultiplied: bool) -> PyResult<Bound<'py, PyAny>> {
        let l = &self.inner;
        let mut data = l.data.clone();
        if !premultiplied {
            for px in data.chunks_exact_mut(4) {
                let a = px[3];
                if a > 0.0 {
                    // Divide: a reciprocal of a subnormal alpha overflows to infinity.
                    px[0] /= a;
                    px[1] /= a;
                    px[2] /= a;
                }
            }
        }
        Ok(PyArray1::from_vec(py, data).reshape([l.height, l.width, 4])?.into_any())
    }

    /// Packed 8-bit sRGB RGBA bytes (`width * height * 4`), straight alpha unless
    /// `premultiplied`. Set `dither=True` to blue-noise dither smooth gradients.
    #[pyo3(signature = (premultiplied = false, dither = false))]
    fn rgba_bytes<'py>(&self, py: Python<'py>, premultiplied: bool, dither: bool) -> PyResult<Bound<'py, PyBytes>> {
        let layer = self.inner.clone();
        let (w, h) = (layer.width, layer.height);
        if w == 0 || h == 0 {
            return Err(PyValueError::new_err("cannot encode an empty layer"));
        }
        PyBytes::new_with(py, w * h * 4, |buf| {
            py.detach(|| image::write_rgba_u8(&layer, buf, premultiplied, dither)).map_err(to_pyerr)
        })
    }

    /// Writes a PNG (`bits` 8, blue-noise dithered unless `dither` is false, or 16)
    /// or, for `.jpg`/`.jpeg`, a JPEG at `quality` flattened onto `background`.
    /// `dpi` records the physical resolution (pixels per inch) in the file.
    #[pyo3(signature = (path, bits = 8, dither = true, quality = 92, background = None, dpi = None))]
    #[allow(clippy::too_many_arguments)]
    fn save(
        &self,
        py: Python<'_>,
        path: std::path::PathBuf,
        bits: u8,
        dither: bool,
        quality: u8,
        background: Option<&Bound<'_, PyAny>>,
        dpi: Option<f64>,
    ) -> PyResult<()> {
        if let Some(d) = dpi {
            if !(d.is_finite() && d > 0.0) {
                return Err(PyValueError::new_err(format!("dpi must be a positive number, got {d}")));
            }
        }
        let layer = self.inner.clone();
        let path = path.to_string_lossy().into_owned();
        let lower = path.to_ascii_lowercase();
        if lower.ends_with(".jpg") || lower.ends_with(".jpeg") {
            let mut opts = JpegOptions { quality, dither, dpi, ..Default::default() };
            if let Some(bg) = background {
                opts.background = to_color(&crate::convert::to_value(bg)?).map_err(to_pyerr)?;
            }
            return py.detach(move || {
                let bytes = image::encode_jpeg(&layer, opts).map_err(to_pyerr)?;
                std::fs::write(&path, bytes)?;
                Ok(())
            });
        }
        py.detach(move || save_png(&layer, &path, bits, dither, dpi))
    }

    /// An independent copy.
    fn copy(&self) -> Self {
        Self { inner: Arc::new((*self.inner).clone()) }
    }

    /// Width in pixels.
    #[getter]
    fn width(&self) -> usize {
        self.inner.width
    }

    /// Height in pixels.
    #[getter]
    fn height(&self) -> usize {
        self.inner.height
    }

    /// `(width, height)` in pixels.
    #[getter]
    fn size(&self) -> (usize, usize) {
        (self.inner.width, self.inner.height)
    }

    /// Pixels per document unit.
    #[getter]
    fn density(&self) -> f64 {
        self.inner.density
    }

    /// `(x, y, width, height)` in document units.
    #[getter]
    fn extent(&self) -> (f64, f64, f64, f64) {
        let e = self.inner.extent();
        (e.x, e.y, e.w, e.h)
    }

    fn __repr__(&self) -> String {
        format!("<doodla Layer {}x{} px, density {}>", self.inner.width, self.inner.height, self.inner.density)
    }
}

fn check_density(density: f64) -> PyResult<()> {
    if !(density.is_finite() && density > 0.0) {
        return Err(PyValueError::new_err(format!("density must be a positive finite number, got {density}")));
    }
    Ok(())
}

/// Reads a PNG or JPEG file into a Layer at `density` pixels per document unit.
#[pyfunction]
#[pyo3(signature = (path, density = 1.0))]
pub fn load_image(py: Python<'_>, path: std::path::PathBuf, density: f64) -> PyResult<PyLayer> {
    check_density(density)?;
    let bytes = std::fs::read(&path)?;
    let layer = py.detach(move || image::decode(&bytes, density)).map_err(to_pyerr)?;
    Ok(PyLayer { inner: Arc::new(layer) })
}

/// One float channel over a document-space rectangle, sampled anywhere. Fields drive
/// ops: masks, radii, heights, densities.
#[pyclass(name = "Field", module = "doodla._native", subclass)]
pub struct PyField {
    pub inner: Arc<Field>,
}

#[pymethods]
impl PyField {
    /// A field from a 2D array. `extent` is `(x, y, width, height)` in document units;
    /// by default one sample per unit from the origin.
    #[new]
    #[pyo3(signature = (array, extent = None))]
    fn new(array: &Bound<'_, PyAny>, extent: Option<(f64, f64, f64, f64)>) -> PyResult<Self> {
        let a = as_f32_array(array)?;
        let shape = a.shape().to_vec();
        let [h, w] = shape.as_slice() else {
            return Err(PyValueError::new_err(format!("a Field needs a 2D array, got shape {shape:?}")));
        };
        let (h, w) = (*h, *w);
        let (x, y, ew, eh) = extent.unwrap_or((0.0, 0.0, w as f64, h as f64));
        if extent.is_some() && !([x, y, ew, eh].iter().all(|v| v.is_finite()) && ew > 0.0 && eh > 0.0) {
            return Err(PyValueError::new_err(format!(
                "a Field's extent must be finite with a positive width and height, got {:?}",
                (x, y, ew, eh)
            )));
        }
        Ok(Self { inner: Arc::new(Field::from_data(w, h, Rect::new(x, y, ew, eh), a.to_vec()?)) })
    }

    /// The samples as a float32 array of shape `(h, w)`.
    fn numpy<'py>(&self, py: Python<'py>) -> PyResult<Bound<'py, PyAny>> {
        let f = &self.inner;
        Ok(PyArray1::from_vec(py, f.data.clone()).reshape([f.height, f.width])?.into_any())
    }

    /// Bilinear sample at a document position.
    fn sample(&self, x: f64, y: f64) -> PyResult<f32> {
        if self.inner.data.is_empty() {
            return Err(PyValueError::new_err("cannot sample an empty Field"));
        }
        Ok(self.inner.sample(x, y))
    }

    /// Writes the field as a grayscale PNG (0 black, 1 white).
    #[pyo3(signature = (path, bits = 8))]
    fn save(&self, py: Python<'_>, path: std::path::PathBuf, bits: u8) -> PyResult<()> {
        let f = self.inner.clone();
        let path = path.to_string_lossy().into_owned();
        py.detach(move || {
            let mut l = Layer::new(f.width, f.height, f.density_x());
            for (px, &v) in l.data.chunks_exact_mut(4).zip(&f.data) {
                px.copy_from_slice(&[v, v, v, 1.0]);
            }
            save_png(&l, &path, bits, true, None)
        })
    }

    /// Samples across.
    #[getter]
    fn width(&self) -> usize {
        self.inner.width
    }

    /// Samples down.
    #[getter]
    fn height(&self) -> usize {
        self.inner.height
    }

    /// `(width, height)` in samples.
    #[getter]
    fn size(&self) -> (usize, usize) {
        (self.inner.width, self.inner.height)
    }

    /// `(x, y, width, height)` in document units.
    #[getter]
    fn extent(&self) -> (f64, f64, f64, f64) {
        let e = self.inner.extent;
        (e.x, e.y, e.w, e.h)
    }

    /// `(min, max)` of the samples.
    fn min_max(&self) -> (f32, f32) {
        self.inner.min_max()
    }

    fn __repr__(&self) -> String {
        format!("<doodla Field {}x{}>", self.inner.width, self.inner.height)
    }
}
