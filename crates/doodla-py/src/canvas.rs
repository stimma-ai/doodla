//! Home of the p5 drawing verbs (`background`, `fill`, `ellipse`, `text`, ...).
//!
//! Hand-bound verbs are registered on the module here and wrapped by
//! `python/doodla/canvas.py`. Empty for now.

use pyo3::prelude::*;

/// Adds the canvas bindings to the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    let _ = m;
    Ok(())
}
