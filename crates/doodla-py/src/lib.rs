//! `doodla._native`: the Python extension.

use pyo3::prelude::*;

mod registry;

pub use registry::registry;

#[pymodule]
fn _native(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add("__version__", env!("CARGO_PKG_VERSION"))?;
    let _ = registry();
    Ok(())
}
