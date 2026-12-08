//! `doodla._native`: the Python extension.
//!
//! Hand-bound classes ([`layer::PyLayer`], [`layer::PyField`]) plus one generic op
//! dispatcher ([`dispatch::call_op`]). The Python package generates its methods and
//! functions from [`dispatch::ops`], so new ops need no binding code here.

use pyo3::prelude::*;

mod canvas;
mod convert;
mod dispatch;
mod layer;
mod registry;
mod render;

pub use registry::registry;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    m.add_class::<layer::PyLayer>()?;
    m.add_class::<layer::PyField>()?;
    m.add_class::<convert::PyObject_>()?;
    m.add_function(wrap_pyfunction!(dispatch::call_op, m)?)?;
    m.add_function(wrap_pyfunction!(dispatch::ops, m)?)?;
    m.add_function(wrap_pyfunction!(dispatch::renamed, m)?)?;
    m.add_function(wrap_pyfunction!(dispatch::parse_color, m)?)?;
    m.add_function(wrap_pyfunction!(dispatch::parse_length, m)?)?;
    m.add_function(wrap_pyfunction!(dispatch::parse_angle, m)?)?;
    m.add_function(wrap_pyfunction!(layer::load_image, m)?)?;
    m.add_function(wrap_pyfunction!(render::composite, m)?)?;
    m.add_function(wrap_pyfunction!(render::crop, m)?)?;
    m.add_function(wrap_pyfunction!(render::blend_modes, m)?)?;
    m.add_function(wrap_pyfunction!(render::set_origin, m)?)?;
    canvas::register(m)?;
    Ok(())
}
