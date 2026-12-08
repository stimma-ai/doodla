//! The generic op dispatcher and the op catalog as plain data.

use crate::convert::{PyObject_, from_value, to_pyerr, to_value};
use crate::layer::PyLayer;
use crate::registry;
use doodla_core::Rect;
use doodla_core::op::{DefaultValue, Env, Geo, OpKind, OpSpec, ParamKind, Reach, Target, Value};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyList, PyString};

/// Calls op `name` on `target` (a Layer for filters and materials, an Object for
/// methods, None otherwise) with keyword arguments.
///
/// Reserved keywords set the surroundings: `_like` (a Layer whose grid and density a
/// field or constructor uses), `_size` (`(width, height)` or `(x, y, width, height)` in document units),
/// `_canvas` (full document rectangle `(x, y, w, h)` or `(w, h)` in document units),
/// `_density`, `_inch`, `_seed`, and `_track` (a list the call appends its reach to, in
/// document units; see `doodla_core::op::Reach`). Validation, unit conversion, `mask=` and `amount=`
/// happen in the core dispatcher, with the GIL released while the op runs.
#[pyfunction]
#[pyo3(signature = (name, target = None, **kwargs))]
pub fn call_op(
    py: Python<'_>,
    name: &str,
    target: Option<&Bound<'_, PyAny>>,
    kwargs: Option<&Bound<'_, PyDict>>,
) -> PyResult<Py<PyAny>> {
    let reg = registry();
    let spec = reg.get(name).map_err(to_pyerr)?;
    let mut env = Env::default();
    let mut size: Option<Rect> = None;
    // An explicit density wins over the one a `_like` layer brings, whatever the order.
    let mut density: Option<f64> = None;
    let mut track: Option<Bound<'_, PyList>> = None;
    let mut args = match kwargs {
        Some(kw) => Vec::with_capacity(kw.len()),
        None => Vec::new(),
    };
    if let Some(kw) = kwargs {
        for (k, v) in kw.iter() {
            let ks = k.cast::<PyString>()?;
            let key = ks.to_str()?;
            match key {
                "_like" => {
                    if !v.is_none() {
                        let l = v.cast::<PyLayer>().map_err(|_| PyTypeError::new_err("like= expects a Layer"))?;
                        let l = &l.borrow().inner;
                        env.density = l.density;
                        env.extent = l.extent();
                    }
                }
                "_size" => {
                    if !v.is_none() {
                        let (x, y, w, h): (f64, f64, f64, f64) = match v.extract::<(f64, f64)>() {
                            Ok((w, h)) => (0.0, 0.0, w, h),
                            Err(_) => v.extract().map_err(|_| {
                                PyTypeError::new_err(format!(
                                    "{}: extent expects (width, height) or (x, y, width, height)",
                                    spec.name
                                ))
                            })?,
                        };
                        if ![x, y, w, h].iter().all(|v| v.is_finite()) || w <= 0.0 || h <= 0.0 {
                            return Err(PyValueError::new_err(format!(
                                "{}: extent must be finite with a positive width and height, got ({x}, {y}, {w}, {h})",
                                spec.name
                            )));
                        }
                        size = Some(Rect::new(x, y, w, h));
                    }
                }
                "_canvas" => {
                    if !v.is_none() {
                        let r = parse_canvas(spec.name, &v)?;
                        env.canvas = r;
                    }
                }
                "_density" => {
                    if !v.is_none() {
                        density = Some(v.extract()?);
                    }
                }
                "_inch" => {
                    if !v.is_none() {
                        env.inch = v.extract()?;
                    }
                }
                "_seed" => {
                    if !v.is_none() {
                        // Negative seeds wrap, the same as an op's own `seed=` argument.
                        env.seed = match v.extract::<i64>() {
                            Ok(s) => s as u64,
                            Err(_) => v.extract::<u64>()?,
                        };
                    }
                }
                "_track" => {
                    if !v.is_none() {
                        track = Some(
                            v.cast::<PyList>().map_err(|_| PyTypeError::new_err("_track expects a list"))?.clone(),
                        );
                    }
                }
                _ => args.push((key.to_owned(), to_value(&v)?)),
            }
        }
    }
    if let Some(r) = size {
        env.extent = r;
    }
    if let Some(d) = density {
        env.density = d;
    }
    let needs_grid = matches!(spec.kind, OpKind::Field);
    if needs_grid && (env.extent.w <= 0.0 || env.extent.h <= 0.0) {
        return Err(PyTypeError::new_err(format!(
            "{}() makes a field and needs a canvas: pass like=<layer> or extent=(width, height)",
            spec.name
        )));
    }
    let mut reach = 0.0f64;
    let tracked = if track.is_some() { Some(&mut reach) } else { None };
    let out: Value = match target {
        Some(t) if !t.is_none() => {
            if let Ok(layer) = t.cast::<PyLayer>() {
                let mut guard = layer.borrow_mut();
                let l = std::sync::Arc::make_mut(&mut guard.inner);
                py.detach(|| reg.call_tracked(spec, Target::Layer(l), args, env, tracked)).map_err(to_pyerr)?
            } else if let Ok(obj) = t.cast::<PyObject_>() {
                let o = obj.get().inner.clone();
                py.detach(|| reg.call_tracked(spec, Target::Object(&o), args, env, tracked)).map_err(to_pyerr)?
            } else {
                return Err(PyTypeError::new_err(format!(
                    "{}() works on a Layer or an object, not {}",
                    spec.name,
                    t.get_type().name()?
                )));
            }
        }
        _ => py.detach(|| reg.call_tracked(spec, Target::None, args, env, tracked)).map_err(to_pyerr)?,
    };
    if let Some(list) = track {
        list.append(reach)?;
    }
    from_value(py, out)
}

fn parse_canvas(op: &str, v: &Bound<'_, PyAny>) -> PyResult<Rect> {
    let rect = if let Ok((x, y, w, h)) = v.extract::<(f64, f64, f64, f64)>() {
        Rect::new(x, y, w, h)
    } else if let Ok((w, h)) = v.extract::<(f64, f64)>() {
        Rect::new(0.0, 0.0, w, h)
    } else {
        return Err(PyTypeError::new_err(format!("{op}: _canvas expects (x, y, w, h) or (w, h)")));
    };
    if !rect.x.is_finite() || !rect.y.is_finite() || !rect.w.is_finite() || !rect.h.is_finite() {
        return Err(PyValueError::new_err(format!("{op}: _canvas must contain only finite numbers")));
    }
    if rect.w <= 0.0 || rect.h <= 0.0 {
        return Err(PyValueError::new_err(format!(
            "{op}: _canvas width and height must be positive, got ({}, {})",
            rect.w, rect.h
        )));
    }
    Ok(rect)
}

fn default_py(py: Python<'_>, d: DefaultValue) -> PyResult<Py<PyAny>> {
    Ok(match d {
        DefaultValue::Required | DefaultValue::None => py.None(),
        DefaultValue::Bool(b) => from_value(py, Value::Bool(b))?,
        DefaultValue::Int(i) => from_value(py, Value::Int(i))?,
        DefaultValue::Float(f) => from_value(py, Value::Float(f))?,
        DefaultValue::Str(s) => from_value(py, Value::Str(s.to_string()))?,
    })
}

/// Keywords renamed in doodla 0.2: a list of `(ops, old, new)`, where `new` is the
/// keyword to use now or a short sentence when there is no one-to-one replacement.
#[pyfunction]
pub fn renamed() -> Vec<(Vec<&'static str>, &'static str, &'static str)> {
    doodla_core::renamed::RENAMED.iter().map(|e| (e.ops.to_vec(), e.old, e.new)).collect()
}

/// Every registered op as plain data: a list of dicts with `name`, `family`, `kind`,
/// `doc` and `params` (each with `name`, `kind`, `default`, `required`, `range`,
/// `sweep`, `choices`, `varying`, `doc`).
#[pyfunction]
pub fn ops(py: Python<'_>) -> PyResult<Bound<'_, PyList>> {
    let out = PyList::empty(py);
    for spec in registry().ops() {
        let d = PyDict::new(py);
        d.set_item("name", spec.name)?;
        d.set_item("family", spec.family)?;
        d.set_item("kind", spec.kind.name())?;
        d.set_item("doc", spec.doc)?;
        let reach = match reg_reach(spec) {
            Reach::Unknown => "unknown",
            Reach::Local => "local",
            Reach::Lengths(..) | Reach::Fn(_) => "bounded",
        };
        d.set_item("reach", reach)?;
        let params = PyList::empty(py);
        for p in spec.params {
            let pd = PyDict::new(py);
            pd.set_item("name", p.name)?;
            pd.set_item("kind", p.kind.name())?;
            pd.set_item("default", default_py(py, p.default)?)?;
            pd.set_item("required", p.default == DefaultValue::Required)?;
            pd.set_item("range", p.range)?;
            pd.set_item("sweep", p.sweep)?;
            let choices: Option<Vec<&str>> = match p.kind {
                ParamKind::Enum(c) => Some(c.to_vec()),
                _ => None,
            };
            pd.set_item("choices", choices)?;
            pd.set_item("varying", p.varying || p.kind == ParamKind::Scalar)?;
            pd.set_item("doc", p.doc)?;
            let geo = match p.geo {
                Geo::None => None,
                Geo::Points => Some("points"),
                Geo::X => Some("x"),
                Geo::Y => Some("y"),
                Geo::Point => Some("point"),
                Geo::Rect => Some("rect"),
                Geo::Angle => Some("angle"),
                Geo::Fixed => Some("fixed"),
            };
            pd.set_item("geo", geo)?;
            params.append(pd)?;
        }
        d.set_item("params", params)?;
        out.append(d)?;
    }
    Ok(out)
}

fn reg_reach(spec: &OpSpec) -> Reach {
    registry().reach(spec)
}

/// A length argument (a number, or a string such as `"2mm"`, `"0.5in"`, `"3px"`) in
/// document units, for a document with `inch` units per inch drawn at `density`.
#[pyfunction]
#[pyo3(signature = (value, inch = 96.0, density = 1.0))]
pub fn parse_length(value: &Bound<'_, PyAny>, inch: f64, density: f64) -> PyResult<f64> {
    if let Ok(s) = value.cast::<PyString>() {
        let env = Env { inch, density, ..Env::default() };
        return doodla_core::op::parse_length(s.to_str()?, &env).map_err(PyValueError::new_err);
    }
    value.extract::<f64>()
}

/// An angle argument (radians, or a string such as `"45deg"` or `"0.25turn"`) in radians.
#[pyfunction]
pub fn parse_angle(value: &Bound<'_, PyAny>) -> PyResult<f64> {
    if let Ok(s) = value.cast::<PyString>() {
        return doodla_core::op::parse_angle(s.to_str()?).map_err(PyValueError::new_err);
    }
    value.extract::<f64>()
}

/// Parses any color argument (name, hex string, gray number, or 1 to 4 numbers in
/// 0..255) into straight-alpha `(r, g, b, a)` in 0..255.
#[pyfunction]
pub fn parse_color(v: &Bound<'_, PyAny>) -> PyResult<(f64, f64, f64, f64)> {
    let c = doodla_core::op::to_color(&to_value(v)?).map_err(to_pyerr)?;
    let k = |x: f32| (x as f64 * 255.0 * 1e4).round() / 1e4;
    Ok((k(c.r), k(c.g), k(c.b), k(c.a)))
}
