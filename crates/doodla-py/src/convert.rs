//! Conversions between Python objects and op [`Value`]s, and error mapping.

use crate::layer::{PyField, PyLayer};
use doodla_core::op::{Array, Object, Value};
use doodla_core::{Error, ErrorKind};
use numpy::{PyArrayDyn, PyArrayMethods, PyUntypedArray, PyUntypedArrayMethods};
use pyo3::exceptions::{PyOSError, PyRuntimeError, PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyBool, PyDict, PyFloat, PyInt, PyList, PyString, PyTuple};

/// An engine object (a brush, a simulation) held by Python.
#[pyclass(name = "Object", module = "doodla._native", frozen)]
pub struct PyObject_ {
    pub inner: Object,
}

#[pymethods]
impl PyObject_ {
    /// The object's type; its methods are the ops named `"<type_name>.<method>"`.
    #[getter]
    fn type_name(&self) -> &'static str {
        self.inner.type_name
    }

    fn __repr__(&self) -> String {
        format!("<doodla object {}>", self.inner.type_name)
    }
}

/// Maps a doodla error to the matching Python exception.
pub fn to_pyerr(e: Error) -> PyErr {
    match e.kind {
        ErrorKind::Type => PyTypeError::new_err(e.message),
        ErrorKind::Value | ErrorKind::Lookup => PyValueError::new_err(e.message),
        ErrorKind::Io => PyOSError::new_err(e.message),
        ErrorKind::Runtime => PyRuntimeError::new_err(e.message),
    }
}

/// A float32 view of any array-like, via numpy.
pub fn as_f32_array<'py>(obj: &Bound<'py, PyAny>) -> PyResult<Bound<'py, PyArrayDyn<f32>>> {
    let np = obj.py().import("numpy")?;
    let arr = np.call_method1("ascontiguousarray", (obj, np.getattr("float32")?))?;
    Ok(arr.cast_into::<PyArrayDyn<f32>>()?)
}

/// Python value to op value.
pub fn to_value(obj: &Bound<'_, PyAny>) -> PyResult<Value> {
    if obj.is_none() {
        return Ok(Value::None);
    }
    if let Ok(b) = obj.cast::<PyBool>() {
        return Ok(Value::Bool(b.is_true()));
    }
    if obj.is_instance_of::<PyInt>() {
        return Ok(Value::Int(obj.extract::<i64>()?));
    }
    if obj.is_instance_of::<PyFloat>() {
        return Ok(Value::Float(obj.extract::<f64>()?));
    }
    if let Ok(s) = obj.cast::<PyString>() {
        return Ok(Value::Str(s.to_str()?.to_string()));
    }
    if let Ok(l) = obj.cast::<PyLayer>() {
        return Ok(Value::Layer(l.borrow().inner.clone()));
    }
    if let Ok(f) = obj.cast::<PyField>() {
        return Ok(Value::Field(f.borrow().inner.clone()));
    }
    if let Ok(o) = obj.cast::<PyObject_>() {
        return Ok(Value::Object(o.get().inner.clone()));
    }
    if obj.is_instance_of::<PyUntypedArray>() {
        let a = as_f32_array(obj)?;
        let shape = a.shape().to_vec();
        return Ok(Value::Array(Array { shape, data: a.to_vec()? }));
    }
    if let Ok(d) = obj.cast::<PyDict>() {
        let mut out = Vec::with_capacity(d.len());
        for (k, v) in d.iter() {
            out.push((k.str()?.to_str()?.to_string(), to_value(&v)?));
        }
        return Ok(Value::Dict(out));
    }
    if obj.is_instance_of::<PyList>() || obj.is_instance_of::<PyTuple>() {
        let mut out = Vec::new();
        for item in obj.try_iter()? {
            out.push(to_value(&item?)?);
        }
        return Ok(Value::List(out));
    }
    // Number-like objects (numpy scalars) last.
    if let Ok(v) = obj.extract::<f64>() {
        return Ok(Value::Float(v));
    }
    Err(PyTypeError::new_err(format!("doodla cannot use a value of type {}", obj.get_type().name()?)))
}

/// Op value to Python value.
pub fn from_value(py: Python<'_>, v: Value) -> PyResult<Py<PyAny>> {
    Ok(match v {
        Value::None => py.None(),
        Value::Bool(b) => PyBool::new(py, b).to_owned().into_any().unbind(),
        Value::Int(i) => i.into_pyobject(py)?.into_any().unbind(),
        Value::Float(f) => f.into_pyobject(py)?.into_any().unbind(),
        Value::Str(s) => s.into_pyobject(py)?.into_any().unbind(),
        Value::Color(c) => PyTuple::new(py, [c.r * 255.0, c.g * 255.0, c.b * 255.0, c.a * 255.0])?.into_any().unbind(),
        Value::Array(a) => {
            let flat = numpy::PyArray1::from_vec(py, a.data);
            flat.reshape(a.shape)?.into_any().unbind()
        }
        Value::Field(f) => Py::new(py, PyField { inner: f })?.into_any(),
        Value::Layer(l) => Py::new(py, PyLayer { inner: l })?.into_any(),
        Value::Points(p) => PyList::new(py, p.into_iter().map(|[x, y]| (x, y)))?.into_any().unbind(),
        Value::List(items) => {
            let out = PyList::empty(py);
            for it in items {
                out.append(from_value(py, it)?)?;
            }
            out.into_any().unbind()
        }
        Value::Dict(items) => {
            let out = PyDict::new(py);
            for (k, it) in items {
                out.set_item(k, from_value(py, it)?)?;
            }
            out.into_any().unbind()
        }
        Value::Object(o) => Py::new(py, PyObject_ { inner: o })?.into_any(),
    })
}
