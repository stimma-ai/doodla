//! The p5 drawing verbs (`background`, `fill`, `ellipse`, ...), the `Path` and
//! `Gradient` classes, and batch drawing from numpy arrays.
//!
//! `Canvas` extends `Layer`: its pixels are the layer's, so every filter and material
//! works on it too. `python/doodla/canvas.py` subclasses it to add the pure-Python
//! parts of p5 (math, random, constants, pixel arrays) and the `camelCase` names.

use crate::convert::{as_f32_array, to_pyerr, to_value};
use crate::layer::{PyField, PyLayer};
use doodla_core::color::{ColorMode, ColorSpace};
use doodla_core::op::to_color;
use doodla_core::{Color, Field, Layer};
use doodla_vector::canvas::{ArcMode, Canvas2D, Mode, ShapeKind};
use doodla_vector::kurbo::{self, ParamCurve, ParamCurveArclen, ParamCurveDeriv, PathSeg, Shape};
use doodla_vector::paint::{Filter, Gradient, GradientShape, MeshPoint, MixSpace, Pattern, Source, Spread};
use doodla_vector::path_ops::{self, BoolOp};
use doodla_vector::stroke::{Cap, Join};
use doodla_vector::{Affine, BezPath, FillRule, Point, Vec2};
use numpy::{PyArray1, PyArrayDyn, PyArrayMethods, PyUntypedArrayMethods};
use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::prelude::*;
use pyo3::types::{PyList, PyString, PyTuple};
use std::sync::Arc;

fn verr(msg: impl Into<String>) -> PyErr {
    PyValueError::new_err(msg.into())
}

// ---------------------------------------------------------------------------
// Colors

/// A p5 color value (`p.color(...)`) is a tuple subclass named `Color` holding
/// straight-alpha sRGB 0..255; it is read as-is, whatever the color mode.
fn is_color_value(obj: &Bound<'_, PyAny>) -> bool {
    obj.is_instance_of::<PyTuple>() && obj.get_type().name().map(|n| n == "Color").unwrap_or(false)
}

/// One color argument: a name or hex string, a Color value, a gray number, or a
/// sequence of 1 to 4 numbers read in `mode`.
pub fn color_of(obj: &Bound<'_, PyAny>, mode: &ColorMode) -> PyResult<Color> {
    if let Ok(s) = obj.cast::<PyString>() {
        return Color::parse(s.to_str()?).map_err(to_pyerr);
    }
    if is_color_value(obj) {
        let t = obj.cast::<PyTuple>()?;
        let n = t.len();
        let g = |i: usize| -> PyResult<f32> {
            Ok(if i < n { t.get_item(i)?.extract::<f64>()? as f32 / 255.0 } else { 1.0 })
        };
        return Ok(Color::rgba(g(0)?, g(1)?, g(2)?, g(3)?));
    }
    if let Ok(v) = obj.extract::<f64>() {
        return Color::from_p5(&[v], mode).map_err(to_pyerr);
    }
    if let Ok(t) = obj.cast::<PyTuple>() {
        let n = t.len();
        if (1..=4).contains(&n) {
            let mut buf = [0.0; 4];
            let mut ok = true;
            for (i, slot) in buf.iter_mut().enumerate().take(n) {
                match t.get_item(i)?.extract::<f64>() {
                    Ok(v) => *slot = v,
                    Err(_) => {
                        ok = false;
                        break;
                    }
                }
            }
            if ok {
                return Color::from_p5(&buf[..n], mode).map_err(to_pyerr);
            }
        }
    }
    if let Ok(v) = obj.extract::<Vec<f64>>() {
        return Color::from_p5(&v, mode).map_err(to_pyerr);
    }
    let v = to_value(obj)?;
    to_color(&v).map_err(to_pyerr)
}

/// A color from p5-style arguments: `(gray)`, `(gray, alpha)`, `(a, b, c)`,
/// `(a, b, c, alpha)`, `(name_or_hex)`, `(name_or_hex, alpha)` or `(Color)`.
pub fn color_args(args: &Bound<'_, PyTuple>, mode: &ColorMode) -> PyResult<Color> {
    match args.len() {
        0 => Err(PyTypeError::new_err("a color needs at least one argument")),
        1 => color_of(&args.get_item(0)?, mode),
        2 => {
            let a0 = args.get_item(0)?;
            if let Ok(v0) = a0.extract::<f64>() {
                let v1: f64 =
                    args.get_item(1)?.extract().map_err(|_| PyTypeError::new_err("color arguments must be numbers"))?;
                Color::from_p5(&[v0, v1], mode).map_err(to_pyerr)
            } else {
                let c = color_of(&a0, mode)?;
                let a: f64 = args.get_item(1)?.extract()?;
                Ok(c.with_alpha((a / mode.max[3]) as f32))
            }
        }
        3 => {
            let v0: f64 =
                args.get_item(0)?.extract().map_err(|_| PyTypeError::new_err("color arguments must be numbers"))?;
            let v1: f64 =
                args.get_item(1)?.extract().map_err(|_| PyTypeError::new_err("color arguments must be numbers"))?;
            let v2: f64 =
                args.get_item(2)?.extract().map_err(|_| PyTypeError::new_err("color arguments must be numbers"))?;
            Color::from_p5(&[v0, v1, v2], mode).map_err(to_pyerr)
        }
        4 => {
            let v0: f64 =
                args.get_item(0)?.extract().map_err(|_| PyTypeError::new_err("color arguments must be numbers"))?;
            let v1: f64 =
                args.get_item(1)?.extract().map_err(|_| PyTypeError::new_err("color arguments must be numbers"))?;
            let v2: f64 =
                args.get_item(2)?.extract().map_err(|_| PyTypeError::new_err("color arguments must be numbers"))?;
            let v3: f64 =
                args.get_item(3)?.extract().map_err(|_| PyTypeError::new_err("color arguments must be numbers"))?;
            Color::from_p5(&[v0, v1, v2, v3], mode).map_err(to_pyerr)
        }
        _ => {
            let nums: Vec<f64> = args.extract().map_err(|_| PyTypeError::new_err("color arguments must be numbers"))?;
            Color::from_p5(&nums, mode).map_err(to_pyerr)
        }
    }
}

fn source_of_one(a: &Bound<'_, PyAny>, mode: &ColorMode) -> PyResult<Source> {
    if let Ok(g) = a.cast::<PyGradient>() {
        return Ok(Source::Gradient(g.get().inner.clone()));
    }
    if let Ok(pat) = a.cast::<PyPattern>() {
        return Ok(Source::Pattern(pat.get().inner.clone()));
    }
    if let Ok(l) = a.cast::<PyLayer>() {
        let img = l.borrow().inner.clone();
        let d = img.density;
        return Ok(Source::Pattern(Arc::new(Pattern {
            image: img,
            transform: Affine::scale(d),
            repeat: true,
            filter: Filter::Bilinear,
            tint: None,
        })));
    }
    Ok(Source::Solid(color_of(a, mode)?))
}

fn source_args(args: &Bound<'_, PyTuple>, mode: &ColorMode) -> PyResult<Source> {
    if args.len() == 1 {
        return source_of_one(&args.get_item(0)?, mode);
    }
    Ok(Source::Solid(color_args(args, mode)?))
}

fn color_tuple(c: Color) -> (f64, f64, f64, f64) {
    let q = |v: f32| (v.clamp(0.0, 1.0) as f64 * 255.0 * 1e4).round() / 1e4;
    (q(c.r), q(c.g), q(c.b), q(c.a))
}

// ---------------------------------------------------------------------------
// Gradient & Pattern

/// A gradient to pass to `fill()`, `stroke()` or `background()`. Make one with
/// `p.linear_gradient`, `p.radial_gradient`, `p.conic_gradient` or `p.mesh_gradient`.
#[pyclass(name = "Gradient", module = "doodla._native", frozen)]
pub struct PyGradient {
    pub inner: Arc<Gradient>,
}

#[pymethods]
impl PyGradient {
    /// The straight-alpha color (0..255) at `t` along the gradient.
    fn at(&self, t: f32) -> (f64, f64, f64, f64) {
        color_tuple(Color::from_premultiplied(self.inner.at(t)))
    }

    fn __repr__(&self) -> String {
        match &self.inner.shape {
            GradientShape::Linear { .. } => format!("<doodla Gradient linear, {} stops>", self.inner.stops.len()),
            GradientShape::Radial { .. } => format!("<doodla Gradient radial, {} stops>", self.inner.stops.len()),
            GradientShape::Conic { .. } => format!("<doodla Gradient conic, {} stops>", self.inner.stops.len()),
            GradientShape::Mesh { points, power } => {
                format!("<doodla Gradient mesh, {} points, power={power}>", points.len())
            }
        }
    }
}

/// A configurable image pattern to pass to `fill()`, `stroke()` or `background()`.
/// Make one with `p.pattern(layer, scale=..., rotation=..., offset=..., repeat=..., filter=..., tint=...)`.
#[pyclass(name = "Pattern", module = "doodla._native", frozen)]
pub struct PyPattern {
    pub inner: Arc<Pattern>,
}

#[pymethods]
impl PyPattern {
    fn __repr__(&self) -> String {
        let img = &self.inner.image;
        let rep = if self.inner.repeat { "repeat" } else { "clamp" };
        format!("<doodla Pattern {}x{}, {rep}>", img.width, img.height)
    }
}

fn parse_stops(colors: &Bound<'_, PyAny>, offsets: Option<Vec<f64>>, mode: &ColorMode) -> PyResult<Vec<(f32, Color)>> {
    let items: Vec<Bound<'_, PyAny>> = colors.try_iter()?.collect::<PyResult<_>>()?;
    if items.is_empty() {
        return Err(verr("a gradient needs at least one color"));
    }
    // (offset, color) pairs?
    let pairs = items.iter().all(|it| {
        it.is_instance_of::<PyTuple>()
            && !is_color_value(it)
            && it.len().map(|n| n == 2).unwrap_or(false)
            && it.get_item(0).map(|v| v.extract::<f64>().is_ok()).unwrap_or(false)
            && it.get_item(1).map(|v| v.extract::<f64>().is_err()).unwrap_or(false)
    });
    let mut out = Vec::with_capacity(items.len());
    let n = items.len();
    for (i, it) in items.iter().enumerate() {
        if pairs {
            let off: f64 = it.get_item(0)?.extract()?;
            out.push((off as f32, color_of(&it.get_item(1)?, mode)?));
        } else {
            let off = match &offsets {
                Some(o) => *o.get(i).ok_or_else(|| verr("offsets must have one value per color"))?,
                None if n > 1 => i as f64 / (n - 1) as f64,
                None => 0.0,
            };
            out.push((off as f32, color_of(it, mode)?));
        }
    }
    Ok(out)
}

fn parse_space(space: &str) -> PyResult<MixSpace> {
    MixSpace::parse(space).ok_or_else(|| verr(format!("space must be oklab, oklch, srgb or linear, got '{space}'")))
}

fn parse_spread(spread: &str) -> PyResult<Spread> {
    Spread::parse(spread).ok_or_else(|| verr(format!("spread must be pad, repeat or reflect, got '{spread}'")))
}

// ---------------------------------------------------------------------------
// Path

/// A vector path: lines and curves in document units. Build it with `move_to`,
/// `line_to`, `quad_to`, `curve_to`, `arc_to` and `close`, or from SVG path data
/// (`Path("M 0 0 L 10 0 ...")`). Draw it with `p.draw_path(path)`.
#[pyclass(name = "Path", module = "doodla._native", subclass)]
#[derive(Clone)]
pub struct PyPath {
    pub inner: BezPath,
}

fn seg_len(s: &PathSeg) -> f64 {
    s.arclen(1e-6)
}

impl PyPath {
    fn segments_with_len(&self) -> Vec<(PathSeg, f64)> {
        self.inner.segments().map(|s| (s, seg_len(&s))).collect()
    }

    /// The segment and parameter at arc length `d` (clamped to the path).
    fn locate(&self, d: f64) -> Option<(PathSeg, f64)> {
        let segs = self.segments_with_len();
        if segs.is_empty() {
            return None;
        }
        let mut acc = 0.0;
        for (s, l) in &segs {
            if d <= acc + l {
                let t = if *l > 0.0 { s.inv_arclen((d - acc).max(0.0), 1e-7) } else { 0.0 };
                return Some((*s, t));
            }
            acc += l;
        }
        segs.last().map(|(s, _)| (*s, 1.0))
    }

    fn first_point(&self) -> PyResult<Point> {
        self.inner.current_position().ok_or_else(|| verr("call move_to() first"))
    }
}

fn deriv(s: &PathSeg, t: f64) -> Vec2 {
    let d = match s {
        PathSeg::Line(l) => l.p1 - l.p0,
        PathSeg::Quad(q) => q.deriv().eval(t).to_vec2(),
        PathSeg::Cubic(c) => c.deriv().eval(t).to_vec2(),
    };
    if d.hypot2() > 0.0 { d } else { s.eval((t + 1e-3).min(1.0)) - s.eval((t - 1e-3).max(0.0)) }
}

#[pymethods]
impl PyPath {
    /// An empty path, or one parsed from SVG path data.
    #[new]
    #[pyo3(signature = (svg = None))]
    fn new(svg: Option<&str>) -> PyResult<Self> {
        let inner = match svg {
            Some(d) => BezPath::from_svg(d).map_err(|e| verr(format!("bad SVG path data: {e}")))?,
            None => BezPath::new(),
        };
        Ok(Self { inner })
    }

    /// Starts a new subpath at `(x, y)`. Returns the path.
    fn move_to(mut slf: PyRefMut<'_, Self>, x: f64, y: f64) -> PyRefMut<'_, Self> {
        slf.inner.move_to((x, y));
        slf
    }

    /// A straight line to `(x, y)`.
    fn line_to(mut slf: PyRefMut<'_, Self>, x: f64, y: f64) -> PyResult<PyRefMut<'_, Self>> {
        slf.first_point()?;
        slf.inner.line_to((x, y));
        Ok(slf)
    }

    /// A quadratic curve to `(x, y)` with control `(cx, cy)`.
    fn quad_to(mut slf: PyRefMut<'_, Self>, cx: f64, cy: f64, x: f64, y: f64) -> PyResult<PyRefMut<'_, Self>> {
        slf.first_point()?;
        slf.inner.quad_to((cx, cy), (x, y));
        Ok(slf)
    }

    /// A cubic Bézier to `(x, y)` with controls `(c1x, c1y)` and `(c2x, c2y)`.
    #[allow(clippy::too_many_arguments)]
    fn curve_to(
        mut slf: PyRefMut<'_, Self>,
        c1x: f64,
        c1y: f64,
        c2x: f64,
        c2y: f64,
        x: f64,
        y: f64,
    ) -> PyResult<PyRefMut<'_, Self>> {
        slf.first_point()?;
        slf.inner.curve_to((c1x, c1y), (c2x, c2y), (x, y));
        Ok(slf)
    }

    /// An elliptical arc to `(x, y)` as in SVG: radii, x-axis rotation (radians),
    /// `large` arc flag and `sweep` flag (True turns clockwise on screen).
    #[pyo3(signature = (rx, ry, rotation, large, sweep, x, y))]
    #[allow(clippy::too_many_arguments)]
    fn arc_to(
        mut slf: PyRefMut<'_, Self>,
        rx: f64,
        ry: f64,
        rotation: f64,
        large: bool,
        sweep: bool,
        x: f64,
        y: f64,
    ) -> PyResult<PyRefMut<'_, Self>> {
        let from = slf.first_point()?;
        let arc = kurbo::SvgArc {
            from,
            to: Point::new(x, y),
            radii: Vec2::new(rx, ry),
            x_rotation: rotation,
            large_arc: large,
            sweep,
        };
        match kurbo::Arc::from_svg_arc(&arc) {
            Some(a) => a.to_cubic_beziers(0.01, |c1, c2, p| slf.inner.curve_to(c1, c2, p)),
            None => slf.inner.line_to((x, y)),
        }
        Ok(slf)
    }

    /// Closes the current subpath with a straight line to its start.
    fn close(mut slf: PyRefMut<'_, Self>) -> PyRefMut<'_, Self> {
        slf.inner.close_path();
        slf
    }

    /// A circle.
    #[staticmethod]
    fn circle(x: f64, y: f64, r: f64) -> Self {
        Self { inner: kurbo::Circle::new((x, y), r).to_path(0.01) }
    }

    /// An ellipse centered at `(x, y)` with radii `rx`, `ry`.
    #[staticmethod]
    fn ellipse(x: f64, y: f64, rx: f64, ry: f64) -> Self {
        Self { inner: kurbo::Ellipse::new((x, y), (rx, ry), 0.0).to_path(0.01) }
    }

    /// A rectangle from its top-left corner, optionally with rounded corners.
    #[staticmethod]
    #[pyo3(signature = (x, y, w, h, radius = 0.0))]
    fn rect(x: f64, y: f64, w: f64, h: f64, radius: f64) -> Self {
        let r = kurbo::Rect::new(x, y, x + w, y + h);
        let inner = if radius > 0.0 { kurbo::RoundedRect::from_rect(r, radius).to_path(0.01) } else { r.to_path(0.01) };
        Self { inner }
    }

    /// A polyline through `points` (a list of `(x, y)` or an `(n, 2)` array),
    /// closed with `close=True`. Pass `radius` (a number or one radius per vertex)
    /// to round its corners.
    #[staticmethod]
    #[pyo3(signature = (points, close = false, radius = None))]
    fn polyline(points: &Bound<'_, PyAny>, close: bool, radius: Option<&Bound<'_, PyAny>>) -> PyResult<Self> {
        let pts = points_arg(points)?;
        if let Some(r_obj) = radius.filter(|o| !o.is_none()) {
            let rs = radii_list_arg(r_obj)?;
            if rs.iter().any(|&v| v > 0.0) {
                return Ok(Self { inner: doodla_vector::shapes::rounded_polygon_path(&pts, &rs, close) });
            }
        }
        let mut p = BezPath::new();
        for (i, q) in pts.iter().enumerate() {
            if i == 0 {
                p.move_to(*q);
            } else {
                p.line_to(*q);
            }
        }
        if close && !pts.is_empty() {
            p.close_path();
        }
        Ok(Self { inner: p })
    }

    /// A polygon (or open polyline) with circularly rounded corners. `radius` may be
    /// a single number or a list of per-vertex radii.
    #[staticmethod]
    #[pyo3(signature = (points, radius, close = true))]
    fn rounded_polygon(points: &Bound<'_, PyAny>, radius: &Bound<'_, PyAny>, close: bool) -> PyResult<Self> {
        let pts = points_arg(points)?;
        let rs = radii_list_arg(radius)?;
        Ok(Self { inner: doodla_vector::shapes::rounded_polygon_path(&pts, &rs, close) })
    }

    /// A superellipse (Lamé curve) centered at `(x, y)` with radii `(rx, ry)` and
    /// exponent `n` (`n=2` is an ellipse, `n=4` is a squircle, `n=1` is a diamond).
    #[staticmethod]
    #[pyo3(signature = (x, y, rx, ry = None, n = 4.0, tolerance = 0.05))]
    fn superellipse(x: f64, y: f64, rx: f64, ry: Option<f64>, n: f64, tolerance: f64) -> Self {
        let inner = doodla_vector::shapes::superellipse_path(x, y, rx, ry.unwrap_or(rx), n, tolerance.max(1e-4));
        Self { inner }
    }

    /// A smooth closed organic blob centered at `(x, y)` with radii `(rx, ry)`.
    #[staticmethod]
    #[pyo3(signature = (x, y, rx, ry = None, points = 8, wobble = 0.25, seed = 0))]
    #[allow(clippy::too_many_arguments)]
    fn blob(x: f64, y: f64, rx: f64, ry: Option<f64>, points: usize, wobble: f64, seed: u64) -> Self {
        let inner = doodla_vector::shapes::blob(x, y, rx, ry.unwrap_or(rx), points, wobble, seed);
        Self { inner }
    }

    /// A smooth curve through every point (Catmull-Rom). `close=True` makes a loop.
    #[staticmethod]
    #[pyo3(signature = (points, close = false, tightness = 0.0))]
    fn spline(points: &Bound<'_, PyAny>, close: bool, tightness: f64) -> PyResult<Self> {
        let pts = points_arg(points)?;
        let mut p = BezPath::new();
        if pts.len() < 2 {
            return Ok(Self { inner: p });
        }
        let n = pts.len();
        let get = |i: isize| -> Point {
            if close {
                pts[i.rem_euclid(n as isize) as usize]
            } else {
                // Mirror the ends so the curve leaves and arrives along its first and
                // last chords.
                if i < 0 {
                    pts[0] + (pts[0] - pts[1])
                } else if i as usize >= n {
                    pts[n - 1] + (pts[n - 1] - pts[n - 2])
                } else {
                    pts[i as usize]
                }
            }
        };
        p.move_to(pts[0]);
        let m = if close { n } else { n - 1 };
        for i in 0..m as isize {
            let (c1, c2) = doodla_vector::shapes::curve_controls(get(i - 1), get(i), get(i + 1), get(i + 2), tightness);
            p.curve_to(c1, c2, get(i + 1));
        }
        if close {
            p.close_path();
        }
        Ok(Self { inner: p })
    }

    /// Appends another path's subpaths.
    fn extend<'a>(mut slf: PyRefMut<'a, Self>, other: &Bound<'_, PyPath>) -> PyRefMut<'a, Self> {
        let o = other.borrow().inner.clone();
        for el in o.elements() {
            slf.inner.push(*el);
        }
        slf
    }

    /// Total length in document units.
    fn length(&self) -> f64 {
        self.inner.segments().map(|s| seg_len(&s)).sum()
    }

    /// The point `(x, y)` at distance `d` along the path (clamped to its ends).
    fn point_at(&self, d: f64) -> PyResult<(f64, f64)> {
        let (s, t) = self.locate(d).ok_or_else(|| verr("the path is empty"))?;
        let p = s.eval(t);
        Ok((p.x, p.y))
    }

    /// The unit direction `(dx, dy)` of travel at distance `d`.
    fn tangent_at(&self, d: f64) -> PyResult<(f64, f64)> {
        let (s, t) = self.locate(d).ok_or_else(|| verr("the path is empty"))?;
        let v = deriv(&s, t);
        let l = v.hypot().max(1e-300);
        Ok((v.x / l, v.y / l))
    }

    /// The direction of travel at distance `d`, in radians.
    fn angle_at(&self, d: f64) -> PyResult<f64> {
        let (dx, dy) = self.tangent_at(d)?;
        Ok(dy.atan2(dx))
    }

    /// `n` points evenly spaced along the path, as an `(n, 2)` array (both ends
    /// included for open paths).
    fn sample<'py>(&self, py: Python<'py>, n: usize) -> PyResult<Bound<'py, PyAny>> {
        let segs = self.segments_with_len();
        let total: f64 = segs.iter().map(|s| s.1).sum();
        let mut out = Vec::with_capacity(n * 2);
        let mut k = 0;
        let mut acc = 0.0;
        for i in 0..n {
            let d = if n > 1 { total * i as f64 / (n - 1) as f64 } else { 0.0 };
            while k + 1 < segs.len() && d > acc + segs[k].1 {
                acc += segs[k].1;
                k += 1;
            }
            let p = match segs.get(k) {
                Some((s, l)) => s.eval(if *l > 0.0 { s.inv_arclen((d - acc).clamp(0.0, *l), 1e-7) } else { 0.0 }),
                None => Point::ZERO,
            };
            out.extend([p.x as f32, p.y as f32]);
        }
        Ok(PyArray1::from_vec(py, out).reshape([n, 2])?.into_any())
    }

    /// `(x, y, width, height)` of the tight bounding box.
    fn bounds(&self) -> (f64, f64, f64, f64) {
        let r = self.inner.bounding_box();
        (r.x0, r.y0, r.width(), r.height())
    }

    /// The enclosed area (positive whichever way the path winds).
    fn area(&self) -> f64 {
        self.inner.area().abs()
    }

    /// Whether `(x, y)` is inside (nonzero winding).
    fn contains(&self, x: f64, y: f64) -> bool {
        self.inner.winding(Point::new(x, y)) != 0
    }

    /// The path as a polyline: an `(n, 2)` float array within `tolerance` of the
    /// curves. Subpaths follow one another; use `subpaths()` to keep them apart.
    #[pyo3(signature = (tolerance = 0.1))]
    fn flatten<'py>(&self, py: Python<'py>, tolerance: f64) -> PyResult<Bound<'py, PyAny>> {
        let mut out: Vec<f32> = Vec::new();
        for pl in doodla_vector::stroke::flatten(&self.inner, tolerance.max(1e-6)) {
            for p in &pl.pts {
                out.extend([p.x as f32, p.y as f32]);
            }
            if pl.closed {
                if let Some(p) = pl.pts.first() {
                    out.extend([p.x as f32, p.y as f32]);
                }
            }
        }
        let n = out.len() / 2;
        Ok(PyArray1::from_vec(py, out).reshape([n, 2])?.into_any())
    }

    /// Each subpath as its own Path.
    fn subpaths(&self) -> Vec<PyPath> {
        let mut out = Vec::new();
        let mut cur = BezPath::new();
        for el in self.inner.elements() {
            if matches!(el, kurbo::PathEl::MoveTo(_)) && !cur.elements().is_empty() {
                out.push(PyPath { inner: std::mem::take(&mut cur) });
            }
            cur.push(*el);
        }
        if !cur.elements().is_empty() {
            out.push(PyPath { inner: cur });
        }
        out
    }

    /// The outline grown outward by `d` (inward when negative), with `join`
    /// `"round"`, `"miter"` or `"bevel"`. Self-overlapping inner offsets are tidied
    /// cleanly (splitting pinched shapes and dropping collapsed loops).
    #[pyo3(signature = (d, join = "round", miter_limit = 4.0))]
    fn offset(&self, d: f64, join: &str, miter_limit: f64) -> PyResult<Self> {
        let j = Join::parse(join).ok_or_else(|| verr(format!("join must be round, miter or bevel, got '{join}'")))?;
        let out = path_ops::offset_path(&self.inner, d, j, miter_limit);
        Ok(Self { inner: out })
    }

    /// Boolean union of two closed paths (`self | other`).
    fn union(&self, other: &Bound<'_, PyPath>) -> Self {
        Self { inner: path_ops::boolean_op(&self.inner, &other.borrow().inner, BoolOp::Union) }
    }

    /// Boolean intersection of two closed paths (`self & other`).
    fn intersect(&self, other: &Bound<'_, PyPath>) -> Self {
        Self { inner: path_ops::boolean_op(&self.inner, &other.borrow().inner, BoolOp::Intersect) }
    }

    /// Boolean difference of two closed paths: the region in `self` outside `other` (`self - other`).
    fn subtract(&self, other: &Bound<'_, PyPath>) -> Self {
        Self { inner: path_ops::boolean_op(&self.inner, &other.borrow().inner, BoolOp::Subtract) }
    }

    /// Alias for `subtract`.
    fn difference(&self, other: &Bound<'_, PyPath>) -> Self {
        self.subtract(other)
    }

    /// Boolean symmetric difference (exclusive or) of two closed paths (`self ^ other`).
    fn xor(&self, other: &Bound<'_, PyPath>) -> Self {
        Self { inner: path_ops::boolean_op(&self.inner, &other.borrow().inner, BoolOp::Xor) }
    }

    fn __or__(&self, other: &Bound<'_, PyPath>) -> Self {
        self.union(other)
    }

    fn __and__(&self, other: &Bound<'_, PyPath>) -> Self {
        self.intersect(other)
    }

    fn __sub__(&self, other: &Bound<'_, PyPath>) -> Self {
        self.subtract(other)
    }

    fn __xor__(&self, other: &Bound<'_, PyPath>) -> Self {
        self.xor(other)
    }

    /// A copy moved by `(dx, dy)`.
    fn translate(&self, dx: f64, dy: f64) -> Self {
        Self { inner: Affine::translate((dx, dy)) * &self.inner }
    }

    /// A copy scaled about the origin (one factor, or `sx, sy`).
    #[pyo3(signature = (sx, sy = None))]
    fn scale(&self, sx: f64, sy: Option<f64>) -> Self {
        Self { inner: Affine::scale_non_uniform(sx, sy.unwrap_or(sx)) * &self.inner }
    }

    /// A copy rotated by `angle` radians (clockwise on screen) about `(cx, cy)`.
    #[pyo3(signature = (angle, cx = 0.0, cy = 0.0))]
    fn rotate(&self, angle: f64, cx: f64, cy: f64) -> Self {
        Self { inner: Affine::rotate_about(angle, Point::new(cx, cy)) * &self.inner }
    }

    /// A copy transformed by the matrix `[a, b, c, d, e, f]` (canvas order).
    #[pyo3(signature = (a, b, c, d, e, f))]
    #[allow(clippy::too_many_arguments)]
    fn transform(&self, a: f64, b: f64, c: f64, d: f64, e: f64, f: f64) -> Self {
        Self { inner: Affine::new([a, b, c, d, e, f]) * &self.inner }
    }

    /// A copy running the other way.
    fn reversed(&self) -> Self {
        Self { inner: self.inner.reverse_subpaths() }
    }

    /// An independent copy.
    fn copy(&self) -> Self {
        self.clone()
    }

    /// SVG path data.
    fn svg(&self) -> String {
        self.inner.to_svg()
    }

    fn __len__(&self) -> usize {
        self.inner.elements().len()
    }

    fn __repr__(&self) -> String {
        let (x, y, w, h) = self.bounds();
        format!("<doodla Path {} elements, bounds ({x:.4}, {y:.4}, {w:.4}, {h:.4})>", self.inner.elements().len())
    }
}

/// A single corner radius or a list of per-vertex corner radii.
fn radii_list_arg(obj: &Bound<'_, PyAny>) -> PyResult<Vec<f64>> {
    if let Ok(r) = obj.extract::<f64>() {
        return Ok(vec![r]);
    }
    obj.extract::<Vec<f64>>().map_err(|_| PyTypeError::new_err("radius must be a number or a sequence of numbers"))
}

/// `(n, 2)` array or list of `(x, y)` pairs to points (fast zero-copy paths for
/// contiguous float32/float64 arrays and Python lists of 2-tuples).
fn points_arg(obj: &Bound<'_, PyAny>) -> PyResult<Vec<Point>> {
    if let Ok(arr) = obj.cast::<PyArrayDyn<f32>>() {
        let ro = arr.readonly();
        let shape = ro.shape();
        if let Ok(slice) = ro.as_slice() {
            if (shape.len() == 2 && shape[1] == 2) || (shape.len() == 1 && shape[0] % 2 == 0) {
                return Ok(slice.chunks_exact(2).map(|c| Point::new(c[0] as f64, c[1] as f64)).collect());
            }
        }
    }
    if let Ok(arr) = obj.cast::<PyArrayDyn<f64>>() {
        let ro = arr.readonly();
        let shape = ro.shape();
        if let Ok(slice) = ro.as_slice() {
            if (shape.len() == 2 && shape[1] == 2) || (shape.len() == 1 && shape[0] % 2 == 0) {
                return Ok(slice.chunks_exact(2).map(|c| Point::new(c[0], c[1])).collect());
            }
        }
    }
    if let Ok(list) = obj.cast::<PyList>() {
        let mut pts = Vec::with_capacity(list.len());
        let mut ok = true;
        for item in list.iter() {
            if let Ok((x, y)) = item.extract::<(f64, f64)>() {
                pts.push(Point::new(x, y));
            } else {
                ok = false;
                break;
            }
        }
        if ok {
            return Ok(pts);
        }
    }
    let a = as_f32_array(obj)?;
    let ro = a.readonly();
    let shape = ro.shape();
    let data = ro.as_slice().map_err(|_| verr("expected contiguous array"))?;
    if shape.len() == 2 && shape[1] == 2 {
        Ok(data.chunks_exact(2).map(|c| Point::new(c[0] as f64, c[1] as f64)).collect())
    } else if shape.len() == 1 && shape[0] % 2 == 0 {
        Ok(data.chunks_exact(2).map(|c| Point::new(c[0] as f64, c[1] as f64)).collect())
    } else {
        Err(verr(format!("expected points as an (n, 2) array or a list of (x, y), got shape {shape:?}")))
    }
}

/// An `(n, k)` float array, with `k` one of `ks`.
fn rows_arg(obj: &Bound<'_, PyAny>, ks: &[usize], what: &str) -> PyResult<(usize, usize, Vec<f32>)> {
    if let Ok(arr) = obj.cast::<PyArrayDyn<f32>>() {
        let ro = arr.readonly();
        if let Ok(slice) = ro.as_slice() {
            return match ro.shape() {
                [n, k] if ks.contains(k) => Ok((*n, *k, slice.to_vec())),
                [k] if ks.contains(k) => Ok((1, *k, slice.to_vec())),
                shape => Err(verr(format!("{what} expects an (n, {}) array, got shape {shape:?}", join_ks(ks)))),
            };
        }
    }
    let a = as_f32_array(obj)?;
    let ro = a.readonly();
    let shape = ro.shape();
    let slice = ro.as_slice().map_err(|_| verr("expected contiguous array"))?;
    match shape {
        [n, k] if ks.contains(k) => Ok((*n, *k, slice.to_vec())),
        [k] if ks.contains(k) => Ok((1, *k, slice.to_vec())),
        _ => Err(verr(format!("{what} expects an (n, {}) array, got shape {shape:?}", join_ks(ks)))),
    }
}

fn join_ks(ks: &[usize]) -> String {
    ks.iter().map(|k| k.to_string()).collect::<Vec<_>>().join(" or ")
}

/// Per-item colors: an `(n, 3)` or `(n, 4)` array of RGB(A) 0..255.
fn colors_arg(obj: Option<&Bound<'_, PyAny>>, n: usize) -> PyResult<Option<Vec<Color>>> {
    let Some(obj) = obj else { return Ok(None) };
    if obj.is_none() {
        return Ok(None);
    }
    let (m, k, data) = rows_arg(obj, &[3, 4], "colors")?;
    if m != n {
        return Err(verr(format!("expected {n} colors, got {m}")));
    }
    Ok(Some(
        data.chunks_exact(k)
            .map(|c| Color::rgba(c[0] / 255.0, c[1] / 255.0, c[2] / 255.0, if k == 4 { c[3] / 255.0 } else { 1.0 }))
            .collect(),
    ))
}

// ---------------------------------------------------------------------------
// Canvas

/// A drawing surface `width x height` document units at `density` pixels per unit,
/// with the p5 drawing verbs. It is also a Layer: filters and materials are methods.
#[pyclass(name = "Canvas", module = "doodla._native", extends = PyLayer, subclass)]
pub struct PyCanvas {
    /// The p5 state (style, transform stack, shape and clip recording), boxed so
    /// `PyCanvas::with` swaps a single pointer instead of copying `Style::default()`.
    pub state: Option<Box<Canvas2D>>,
    noise_seed: u64,
    noise_octaves: u32,
    noise_falloff: f64,
}

impl PyCanvas {
    #[inline(always)]
    fn st(&self) -> &Canvas2D {
        self.state.as_deref().unwrap()
    }

    #[inline(always)]
    fn st_mut(&mut self) -> &mut Canvas2D {
        self.state.as_deref_mut().unwrap()
    }

    /// Runs `f` with the state and the layer's pixels (copying them first only if
    /// the pixels are shared with another value).
    #[inline(always)]
    pub fn with<R>(slf: &mut PyRefMut<'_, Self>, f: impl FnOnce(&mut Canvas2D, &mut Layer) -> R) -> R {
        let mut st = slf.state.take().unwrap();
        let r = {
            let sup = slf.as_super();
            let layer = Arc::make_mut(&mut sup.inner);
            f(&mut st, layer)
        };
        slf.state = Some(st);
        r
    }

    #[inline(always)]
    fn mode(&self) -> ColorMode {
        self.st().style.color_mode
    }
}

fn mode_arg(s: &str) -> PyResult<Mode> {
    Mode::parse(s).map_err(to_pyerr)
}

#[pymethods]
impl PyCanvas {
    #[new]
    #[pyo3(signature = (width, height, density = 1.0, background = None))]
    fn new(
        width: f64,
        height: f64,
        density: f64,
        background: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyClassInitializer<Self>> {
        if !(width > 0.0 && height > 0.0 && density > 0.0) {
            return Err(verr("Canvas width, height and density must be positive"));
        }
        let mut l = Layer::with_doc_size(width, height, density);
        if let Some(bg) = background {
            if !bg.is_none() {
                l.fill(color_of(bg, &ColorMode::default())?);
            }
        }
        Ok(PyClassInitializer::from(PyLayer { inner: Arc::new(l) }).add_subclass(Self {
            state: Some(Box::new(Canvas2D::new())),
            noise_seed: 0,
            noise_octaves: 4,
            noise_falloff: 0.5,
        }))
    }

    /// Replaces this canvas's pixels with a layer's (shared until either changes).
    fn _assign(mut slf: PyRefMut<'_, Self>, layer: &Bound<'_, PyLayer>) {
        let l = layer.borrow().inner.clone();
        slf.as_super().inner = l;
    }

    // -- Color and style ---------------------------------------------------------

    /// Sets the fill: a color (gray, `(r, g, b[, a])` in the color mode, a name or
    /// hex string, a `color()` value), a gradient, or an image to tile.
    #[pyo3(signature = (*args))]
    fn fill(mut slf: PyRefMut<'_, Self>, args: &Bound<'_, PyTuple>) -> PyResult<()> {
        let s = source_args(args, &slf.mode())?;
        slf.st_mut().style.fill = Some(s);
        Ok(())
    }

    /// No fill: shapes are only outlined.
    fn no_fill(mut slf: PyRefMut<'_, Self>) {
        slf.st_mut().style.fill = None;
    }

    /// Sets the stroke color (any fill argument works: colors, gradients, images).
    #[pyo3(signature = (*args))]
    fn stroke(mut slf: PyRefMut<'_, Self>, args: &Bound<'_, PyTuple>) -> PyResult<()> {
        let s = source_args(args, &slf.mode())?;
        slf.st_mut().style.stroke = Some(s);
        Ok(())
    }

    /// No stroke: shapes are only filled.
    fn no_stroke(mut slf: PyRefMut<'_, Self>) {
        slf.st_mut().style.stroke = None;
    }

    /// Stroke width in document units.
    fn stroke_weight(mut slf: PyRefMut<'_, Self>, weight: f64) -> PyResult<()> {
        if !(weight >= 0.0 && weight.is_finite()) {
            return Err(verr(format!("stroke_weight must be zero or more, got {weight}")));
        }
        slf.st_mut().style.line.width = weight;
        Ok(())
    }

    /// Line ends: ROUND (default), SQUARE (flat at the end) or PROJECT (flat, past
    /// the end by half the weight).
    fn stroke_cap(mut slf: PyRefMut<'_, Self>, cap: &str) -> PyResult<()> {
        slf.st_mut().style.line.cap =
            Cap::parse(cap).ok_or_else(|| verr(format!("stroke_cap takes ROUND, SQUARE or PROJECT, got '{cap}'")))?;
        Ok(())
    }

    /// Corners: MITER (default), BEVEL or ROUND.
    fn stroke_join(mut slf: PyRefMut<'_, Self>, join: &str) -> PyResult<()> {
        slf.st_mut().style.line.join =
            Join::parse(join).ok_or_else(|| verr(format!("stroke_join takes MITER, BEVEL or ROUND, got '{join}'")))?;
        Ok(())
    }

    /// Longest miter as a multiple of the stroke weight before it is beveled (10).
    fn miter_limit(mut slf: PyRefMut<'_, Self>, limit: f64) -> PyResult<()> {
        if !(limit >= 1.0) {
            return Err(verr("miter_limit must be at least 1"));
        }
        slf.st_mut().style.line.miter_limit = limit;
        Ok(())
    }

    /// Dashed strokes: alternating dash and gap lengths in document units, e.g.
    /// `stroke_dash(10, 5)`. `offset` shifts the pattern. No arguments: solid.
    #[pyo3(signature = (*pattern, offset = 0.0))]
    fn stroke_dash(mut slf: PyRefMut<'_, Self>, pattern: &Bound<'_, PyTuple>, offset: f64) -> PyResult<()> {
        let mut v: Vec<f64> = Vec::new();
        for it in pattern.iter() {
            if let Ok(x) = it.extract::<f64>() {
                v.push(x);
            } else {
                v.extend(it.extract::<Vec<f64>>()?);
            }
        }
        if v.iter().any(|x| *x < 0.0 || !x.is_finite()) {
            return Err(verr("dash lengths must be zero or more"));
        }
        if !v.is_empty() && v.iter().sum::<f64>() <= 0.0 {
            return Err(verr("a dash pattern needs some length"));
        }
        slf.st_mut().style.line.dash = v;
        slf.st_mut().style.line.dash_offset = offset;
        Ok(())
    }

    /// How overlapping contours fill: "nonzero" (default) or "evenodd".
    fn fill_rule(mut slf: PyRefMut<'_, Self>, rule: &str) -> PyResult<()> {
        slf.st_mut().style.fill_rule = FillRule::parse(rule)
            .ok_or_else(|| verr(format!("fill_rule takes 'nonzero' or 'evenodd', got '{rule}'")))?;
        Ok(())
    }

    /// Fills the whole canvas: a color, a gradient (in document coordinates) or an
    /// image stretched to fit. Ignores the transform, blend mode and clip.
    #[pyo3(signature = (*args))]
    fn background(mut slf: PyRefMut<'_, Self>, args: &Bound<'_, PyTuple>) -> PyResult<()> {
        if args.len() == 1 {
            if let Ok(l) = args.get_item(0)?.cast::<PyLayer>() {
                let img = l.borrow().inner.clone();
                PyCanvas::with(&mut slf, |st, layer| {
                    let saved = st.style.clone();
                    st.style.transform = Affine::IDENTITY;
                    st.style.clip = None;
                    st.style.blend = doodla_core::BlendMode::Normal;
                    st.style.compose = doodla_vector::Compose::Over;
                    st.style.tint = None;
                    let e = layer.extent();
                    st.image(layer, &img, [e.x, e.y, e.w, e.h], [0.0, 0.0, img.width as f64, img.height as f64]);
                    st.style = saved;
                });
                return Ok(());
            }
        }
        let src = source_args(args, &slf.mode())?;
        PyCanvas::with(&mut slf, |st, layer| st.background(layer, &src));
        Ok(())
    }

    /// Makes every pixel transparent.
    fn clear(mut slf: PyRefMut<'_, Self>) {
        PyCanvas::with(&mut slf, |st, layer| st.clear(layer));
    }

    /// Shapes drawn from now on erase (make transparent) instead of painting, by
    /// `fill_strength` and `stroke_strength` (0..255).
    #[pyo3(signature = (fill_strength = 255.0, stroke_strength = 255.0))]
    fn erase(mut slf: PyRefMut<'_, Self>, fill_strength: f64, stroke_strength: f64) {
        slf.st_mut().style.erase = Some(((fill_strength / 255.0) as f32, (stroke_strength / 255.0) as f32));
    }

    /// Back to painting after `erase()`.
    fn no_erase(mut slf: PyRefMut<'_, Self>) {
        slf.st_mut().style.erase = None;
    }

    /// Multiplies images drawn with `image()` by a color (and its alpha).
    #[pyo3(signature = (*args))]
    fn tint(mut slf: PyRefMut<'_, Self>, args: &Bound<'_, PyTuple>) -> PyResult<()> {
        let c = color_args(args, &slf.mode())?;
        slf.st_mut().style.tint = Some(c);
        Ok(())
    }

    /// Removes the tint.
    fn no_tint(mut slf: PyRefMut<'_, Self>) {
        slf.st_mut().style.tint = None;
    }

    /// How numeric colors are read: RGB (default, 0..255), HSB or HSL (hue 0..360,
    /// the rest 0..100, alpha 0..1). `color_mode(HSB, 1)` sets every maximum to 1;
    /// `color_mode(RGB, 1, 1, 1, 1)` sets each.
    #[pyo3(signature = (mode, max1 = None, max2 = None, max3 = None, max_a = None))]
    fn color_mode(
        mut slf: PyRefMut<'_, Self>,
        mode: &str,
        max1: Option<f64>,
        max2: Option<f64>,
        max3: Option<f64>,
        max_a: Option<f64>,
    ) -> PyResult<()> {
        let space = match mode.to_ascii_lowercase().as_str() {
            "rgb" => ColorSpace::Rgb,
            "hsb" | "hsv" => ColorSpace::Hsb,
            "hsl" => ColorSpace::Hsl,
            _ => return Err(verr(format!("color_mode takes RGB, HSB or HSL, got '{mode}'"))),
        };
        let mut m = ColorMode::new(space);
        match (max1, max2, max3, max_a) {
            (Some(a), None, None, None) => m.max = [a; 4],
            (Some(a), Some(b), Some(c), d) => {
                m.max = [a, b, c, d.unwrap_or(m.max[3])];
            }
            (None, ..) => {}
            _ => return Err(verr("color_mode takes one maximum or three (plus an optional alpha maximum)")),
        }
        if m.max.iter().any(|v| !(*v > 0.0)) {
            return Err(verr("color maxima must be positive"));
        }
        slf.st_mut().style.color_mode = m;
        Ok(())
    }

    /// A color from p5 arguments in the current color mode, as straight-alpha
    /// `(r, g, b, a)` in 0..255.
    #[pyo3(signature = (*args))]
    fn _color(slf: PyRef<'_, Self>, args: &Bound<'_, PyTuple>) -> PyResult<(f64, f64, f64, f64)> {
        Ok(color_tuple(color_args(args, &slf.st().style.color_mode)?))
    }

    /// The current color mode as `(space, max1, max2, max3, max_alpha)`.
    fn _color_mode(slf: PyRef<'_, Self>) -> (String, f64, f64, f64, f64) {
        let m = slf.st().style.color_mode;
        let s = match m.space {
            ColorSpace::Rgb => "rgb",
            ColorSpace::Hsb => "hsb",
            ColorSpace::Hsl => "hsl",
        };
        (s.to_string(), m.max[0], m.max[1], m.max[2], m.max[3])
    }

    /// How `rect` and `square` read their numbers: CORNER (default), CORNERS,
    /// CENTER or RADIUS.
    fn rect_mode(mut slf: PyRefMut<'_, Self>, mode: &str) -> PyResult<()> {
        slf.st_mut().style.rect_mode = mode_arg(mode)?;
        Ok(())
    }

    /// How `ellipse`, `circle` and `arc` read their numbers: CENTER (default),
    /// RADIUS, CORNER or CORNERS.
    fn ellipse_mode(mut slf: PyRefMut<'_, Self>, mode: &str) -> PyResult<()> {
        slf.st_mut().style.ellipse_mode = mode_arg(mode)?;
        Ok(())
    }

    /// How `image` reads its position and size: CORNER (default), CORNERS or CENTER.
    fn image_mode(mut slf: PyRefMut<'_, Self>, mode: &str) -> PyResult<()> {
        slf.st_mut().style.image_mode = mode_arg(mode)?;
        Ok(())
    }

    /// How drawing mixes with what is there: BLEND (default), ADD, MULTIPLY,
    /// SCREEN, OVERLAY, DARKEST, LIGHTEST, DIFFERENCE, EXCLUSION, HARD_LIGHT,
    /// SOFT_LIGHT, DODGE, BURN, REPLACE, REMOVE, and HUE, SATURATION, COLOR,
    /// LUMINOSITY.
    fn blend_mode(mut slf: PyRefMut<'_, Self>, mode: &str) -> PyResult<()> {
        slf.st_mut().blend_mode(mode).map_err(to_pyerr)
    }

    /// Whether angles are RADIANS (default) or DEGREES.
    fn angle_mode(mut slf: PyRefMut<'_, Self>, mode: &str) -> PyResult<()> {
        slf.st_mut().style.degrees = match mode.to_ascii_lowercase().as_str() {
            "radians" => false,
            "degrees" => true,
            _ => return Err(verr(format!("angle_mode takes RADIANS or DEGREES, got '{mode}'"))),
        };
        Ok(())
    }

    /// The angle mode: "radians" or "degrees".
    fn _angle_mode(slf: PyRef<'_, Self>) -> &'static str {
        if slf.st().style.degrees { "degrees" } else { "radians" }
    }

    /// How tightly `curve` and `curve_vertex` follow their points: 0 (default) is
    /// Catmull-Rom, 1 is straight lines.
    fn curve_tightness(mut slf: PyRefMut<'_, Self>, amount: f64) {
        slf.st_mut().style.curve_tightness = amount;
    }

    /// Smooth (bicubic, filtered) image drawing, the default.
    fn smooth(mut slf: PyRefMut<'_, Self>) {
        slf.st_mut().style.smooth = true;
    }

    /// Nearest-pixel image drawing, for crisp pixel art.
    fn no_smooth(mut slf: PyRefMut<'_, Self>) {
        slf.st_mut().style.smooth = false;
    }

    /// Opacity of everything drawn from now on, 0..1 (multiplies fill, stroke and
    /// image alpha).
    fn opacity(mut slf: PyRefMut<'_, Self>, amount: f64) -> PyResult<()> {
        if !(0.0..=1.0).contains(&amount) {
            return Err(verr(format!("opacity must be between 0 and 1, got {amount}")));
        }
        slf.st_mut().style.opacity = amount as f32;
        Ok(())
    }

    // -- Transforms ----------------------------------------------------------------

    /// Saves the style and transform; `pop()` restores them.
    fn push(mut slf: PyRefMut<'_, Self>) {
        slf.st_mut().push();
    }

    /// Restores the style and transform saved by the matching `push()`.
    fn pop(mut slf: PyRefMut<'_, Self>) -> PyResult<()> {
        slf.st_mut().pop().map_err(to_pyerr)
    }

    /// Moves the origin by `(x, y)`.
    #[pyo3(signature = (x, y = 0.0, z = None))]
    fn translate(mut slf: PyRefMut<'_, Self>, x: f64, y: f64, z: Option<f64>) {
        let _ = z;
        slf.st_mut().translate(x, y);
    }

    /// Rotates clockwise (on screen) by `angle` in the angle mode.
    fn rotate(mut slf: PyRefMut<'_, Self>, angle: f64) {
        slf.st_mut().rotate(angle);
    }

    /// Scales by `s`, or by `sx` and `sy`.
    #[pyo3(signature = (sx, sy = None, sz = None))]
    fn scale(mut slf: PyRefMut<'_, Self>, sx: &Bound<'_, PyAny>, sy: Option<f64>, sz: Option<f64>) -> PyResult<()> {
        let _ = sz;
        let (a, b) = if let Ok(v) = sx.extract::<f64>() {
            (v, sy.unwrap_or(v))
        } else {
            let v: Vec<f64> = sx.extract()?;
            (v[0], *v.get(1).unwrap_or(&v[0]))
        };
        slf.st_mut().scale(a, b);
        Ok(())
    }

    /// Shears along x by `angle`.
    fn shear_x(mut slf: PyRefMut<'_, Self>, angle: f64) {
        slf.st_mut().shear_x(angle);
    }

    /// Shears along y by `angle`.
    fn shear_y(mut slf: PyRefMut<'_, Self>, angle: f64) {
        slf.st_mut().shear_y(angle);
    }

    /// Multiplies the transform by the matrix `a, b, c, d, e, f` (or one list of
    /// six): x' = a x + c y + e, y' = b x + d y + f.
    #[pyo3(signature = (*args))]
    fn apply_matrix(mut slf: PyRefMut<'_, Self>, args: &Bound<'_, PyTuple>) -> PyResult<()> {
        let v: Vec<f64> = if args.len() == 1 { args.get_item(0)?.extract()? } else { args.extract()? };
        if v.len() != 6 {
            return Err(verr(format!("apply_matrix takes six numbers a, b, c, d, e, f, got {}", v.len())));
        }
        slf.st_mut().apply_matrix([v[0], v[1], v[2], v[3], v[4], v[5]]);
        Ok(())
    }

    /// Back to no transform.
    fn reset_matrix(mut slf: PyRefMut<'_, Self>) {
        slf.st_mut().reset_matrix();
    }

    /// The drawing state other families paint with, as op keywords: `fill` and
    /// `stroke` (straight RGBA 0..255, or None), `stroke_weight`, `stroke_join`,
    /// `transform` (a float array `[a, b, c, d, e, f]`), and `mask` (the clip as a
    /// Field) when a clip is set. Gradient and image paints report their middle color.
    fn _paint_state<'py>(slf: PyRef<'py, Self>, py: Python<'py>) -> PyResult<Bound<'py, pyo3::types::PyDict>> {
        let st = &slf.st().style;
        let d = pyo3::types::PyDict::new(py);
        let opacity = st.opacity;
        let erase = st.erase.is_some();
        let col = |src: &Option<Source>| -> Option<(f64, f64, f64, f64)> {
            let c = match src.as_ref()? {
                Source::Solid(c) => *c,
                Source::Gradient(g) => Color::from_premultiplied(g.at(0.5)),
                Source::Pattern(_) => Color::BLACK,
            };
            let (r, g, b, a) = color_tuple(c);
            Some((r, g, b, a * opacity as f64))
        };
        d.set_item("fill", if erase { None } else { col(&st.fill) })?;
        d.set_item("stroke", if erase || st.line.width <= 0.0 { None } else { col(&st.stroke) })?;
        d.set_item("stroke_weight", st.line.width)?;
        let join = match st.line.join {
            Join::Miter => "miter",
            Join::Bevel => "bevel",
            Join::Round => "round",
        };
        d.set_item("stroke_join", join)?;
        let m: Vec<f32> = st.transform.as_coeffs().iter().map(|v| *v as f32).collect();
        d.set_item("transform", PyArray1::from_vec(py, m))?;
        if let Some(clip) = &st.clip {
            let l = &slf.as_super().inner;
            let f = Field::from_data(l.width, l.height, l.extent(), (**clip).clone());
            d.set_item("mask", Py::new(py, PyField { inner: Arc::new(f) })?)?;
        }
        Ok(d)
    }

    /// Whether a fill (or erase) is active.
    fn _has_fill(slf: PyRef<'_, Self>) -> bool {
        let st = &slf.st().style;
        st.fill.is_some() || st.erase.is_some()
    }

    /// Whether a stroke (or erase) with positive weight is active.
    fn _has_stroke(slf: PyRef<'_, Self>) -> bool {
        let st = &slf.st().style;
        (st.stroke.is_some() || st.erase.is_some()) && st.line.width > 0.0
    }

    /// Whether the active fill or stroke needs full shader compositing (gradient,
    /// pattern, blend, compose, erase, clip, or opacity < 1).
    #[pyo3(signature = (stroke = false))]
    fn _has_rich_paint(slf: PyRef<'_, Self>, stroke: bool) -> bool {
        slf.st().has_rich_paint(stroke)
    }

    /// A blank transparent Layer with the exact pixel grid, density and document
    /// origin of this canvas (for shading coverage masks such as gradient text).
    fn _blank_mask_layer(slf: PyRef<'_, Self>) -> PyLayer {
        let l = &slf.as_super().inner;
        let mut out = Layer::new(l.width, l.height, l.density);
        out.origin = l.origin;
        PyLayer { inner: Arc::new(out) }
    }

    /// Paints `mask`'s alpha channel onto this canvas using the active fill or
    /// stroke paint (or an explicit `source`: Gradient, Pattern, Layer or color).
    #[pyo3(signature = (mask, stroke = false, source = None))]
    fn _paint_mask(
        mut slf: PyRefMut<'_, Self>,
        mask: &Bound<'_, PyLayer>,
        stroke: bool,
        source: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let m = mask.borrow().inner.clone();
        let mode = slf.mode();
        let override_src = match source.filter(|s| !s.is_none()) {
            Some(obj) => Some(source_of_one(obj, &mode)?),
            None => None,
        };
        PyCanvas::with(&mut slf, |st, l| st.paint_mask(l, &m, stroke, override_src.as_ref()));
        Ok(())
    }

    /// Sets every pixel's alpha to 1 (p5 `filter(OPAQUE)`), preserving straight RGB
    /// where alpha > 0 and turning fully transparent pixels opaque black.
    fn _opaque_filter(mut slf: PyRefMut<'_, Self>) {
        let sup = slf.as_super();
        let l = Arc::make_mut(&mut sup.inner);
        for px in l.data.chunks_exact_mut(4) {
            let a = px[3];
            if a > 0.0 && a < 1.0 {
                let inv = 1.0 / a;
                px[0] *= inv;
                px[1] *= inv;
                px[2] *= inv;
            } else if a <= 0.0 {
                px[0] = 0.0;
                px[1] = 0.0;
                px[2] = 0.0;
            }
            px[3] = 1.0;
        }
    }

    /// The current transform `(a, b, c, d, e, f)` from user space to document units.
    fn get_matrix(slf: PyRef<'_, Self>) -> (f64, f64, f64, f64, f64, f64) {
        let [a, b, c, d, e, f] = slf.st().style.transform.as_coeffs();
        (a, b, c, d, e, f)
    }

    /// Document position of the user-space point `(x, y)` under the transform.
    fn to_document(slf: PyRef<'_, Self>, x: f64, y: f64) -> (f64, f64) {
        let p = slf.st().style.transform * Point::new(x, y);
        (p.x, p.y)
    }

    // -- Shapes ----------------------------------------------------------------------

    /// A dot the stroke weight across at `(x, y)`, in the stroke color.
    #[pyo3(signature = (x, y, z = None))]
    fn point(mut slf: PyRefMut<'_, Self>, x: f64, y: f64, z: Option<f64>) {
        let _ = z;
        PyCanvas::with(&mut slf, |st, l| st.point(l, x, y));
    }

    /// A line from `(x1, y1)` to `(x2, y2)`.
    fn line(mut slf: PyRefMut<'_, Self>, x1: f64, y1: f64, x2: f64, y2: f64) {
        PyCanvas::with(&mut slf, |st, l| st.line(l, x1, y1, x2, y2));
    }

    /// A rectangle (read through `rect_mode`). `h` defaults to `w`. One corner
    /// radius rounds every corner; up to four give top-left, top-right,
    /// bottom-right, bottom-left.
    #[pyo3(signature = (x, y, w, h = None, tl = None, tr = None, br = None, bl = None))]
    #[allow(clippy::too_many_arguments)]
    fn rect(
        mut slf: PyRefMut<'_, Self>,
        x: f64,
        y: f64,
        w: f64,
        h: Option<f64>,
        tl: Option<f64>,
        tr: Option<f64>,
        br: Option<f64>,
        bl: Option<f64>,
    ) {
        let radii = radii(tl, tr, br, bl);
        PyCanvas::with(&mut slf, |st, l| st.rect(l, x, y, w, h.unwrap_or(w), radii));
    }

    /// A square of side `s` (read through `rect_mode`), with optional corner radii.
    #[pyo3(signature = (x, y, s, tl = None, tr = None, br = None, bl = None))]
    #[allow(clippy::too_many_arguments)]
    fn square(
        mut slf: PyRefMut<'_, Self>,
        x: f64,
        y: f64,
        s: f64,
        tl: Option<f64>,
        tr: Option<f64>,
        br: Option<f64>,
        bl: Option<f64>,
    ) {
        let radii = radii(tl, tr, br, bl);
        PyCanvas::with(&mut slf, |st, l| st.rect(l, x, y, s, s, radii));
    }

    /// An ellipse `w` wide and `h` tall (read through `ellipse_mode`: centered by
    /// default). `h` defaults to `w`.
    #[pyo3(signature = (x, y, w, h = None))]
    fn ellipse(mut slf: PyRefMut<'_, Self>, x: f64, y: f64, w: f64, h: Option<f64>) {
        PyCanvas::with(&mut slf, |st, l| st.ellipse(l, x, y, w, h.unwrap_or(w)));
    }

    /// A circle of diameter `d` centered at `(x, y)` (read through `ellipse_mode`).
    fn circle(mut slf: PyRefMut<'_, Self>, x: f64, y: f64, d: f64) {
        PyCanvas::with(&mut slf, |st, l| st.ellipse(l, x, y, d, d));
    }

    /// A superellipse (Lamé curve) `w` wide and `h` tall (read through `ellipse_mode`)
    /// with exponent `n` (`n=2` ellipse, `n=4` squircle, `n=1` diamond, `n<1` star).
    #[pyo3(signature = (x, y, w, h = None, n = 4.0))]
    fn superellipse(mut slf: PyRefMut<'_, Self>, x: f64, y: f64, w: f64, h: Option<f64>, n: f64) {
        PyCanvas::with(&mut slf, |st, l| st.superellipse(l, x, y, w, h.unwrap_or(w), n));
    }

    /// A smooth organic blob `w` wide and `h` tall (read through `ellipse_mode`).
    #[pyo3(signature = (x, y, w, h = None, points = 8, wobble = 0.25, seed = 0))]
    #[allow(clippy::too_many_arguments)]
    fn blob(
        mut slf: PyRefMut<'_, Self>,
        x: f64,
        y: f64,
        w: f64,
        h: Option<f64>,
        points: usize,
        wobble: f64,
        seed: u64,
    ) {
        PyCanvas::with(&mut slf, |st, l| st.blob(l, x, y, w, h.unwrap_or(w), points, wobble, seed));
    }

    /// An arc of the ellipse at `(x, y)` sized `w x h`, clockwise from `start` to
    /// `stop`. `mode` OPEN, CHORD or PIE; by default the fill is a pie and the
    /// stroke follows only the curve.
    #[pyo3(signature = (x, y, w, h, start, stop, mode = None, detail = None))]
    #[allow(clippy::too_many_arguments)]
    fn arc(
        mut slf: PyRefMut<'_, Self>,
        x: f64,
        y: f64,
        w: f64,
        h: f64,
        start: f64,
        stop: f64,
        mode: Option<&str>,
        detail: Option<f64>,
    ) -> PyResult<()> {
        let _ = detail;
        let m = match mode {
            Some(s) => ArcMode::parse(s).map_err(to_pyerr)?,
            None => ArcMode::Default,
        };
        PyCanvas::with(&mut slf, |st, l| st.arc(l, x, y, w, h, start, stop, m));
        Ok(())
    }

    /// A triangle through three points.
    #[allow(clippy::too_many_arguments)]
    fn triangle(mut slf: PyRefMut<'_, Self>, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64) {
        let pts = [Point::new(x1, y1), Point::new(x2, y2), Point::new(x3, y3)];
        PyCanvas::with(&mut slf, |st, l| st.polygon(l, &pts));
    }

    /// A four-sided shape through four points in order.
    #[allow(clippy::too_many_arguments)]
    fn quad(mut slf: PyRefMut<'_, Self>, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64, x4: f64, y4: f64) {
        let pts = [Point::new(x1, y1), Point::new(x2, y2), Point::new(x3, y3), Point::new(x4, y4)];
        PyCanvas::with(&mut slf, |st, l| st.polygon(l, &pts));
    }

    /// A cubic Bézier from `(x1, y1)` to `(x4, y4)` with controls `(x2, y2)` and
    /// `(x3, y3)`.
    #[allow(clippy::too_many_arguments)]
    fn bezier(mut slf: PyRefMut<'_, Self>, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64, x4: f64, y4: f64) {
        let p = [Point::new(x1, y1), Point::new(x2, y2), Point::new(x3, y3), Point::new(x4, y4)];
        PyCanvas::with(&mut slf, |st, l| st.bezier(l, p));
    }

    /// A smooth curve from `(x2, y2)` to `(x3, y3)`; the first and last points steer
    /// its ends (Catmull-Rom, see `curve_tightness`).
    #[allow(clippy::too_many_arguments)]
    fn curve(mut slf: PyRefMut<'_, Self>, x1: f64, y1: f64, x2: f64, y2: f64, x3: f64, y3: f64, x4: f64, y4: f64) {
        let p = [Point::new(x1, y1), Point::new(x2, y2), Point::new(x3, y3), Point::new(x4, y4)];
        PyCanvas::with(&mut slf, |st, l| st.curve(l, p));
    }

    // -- begin_shape -------------------------------------------------------------------

    /// Starts a shape built from vertices. `kind`: none for one outline, or POINTS,
    /// LINES, TRIANGLES, TRIANGLE_FAN, TRIANGLE_STRIP, QUADS, QUAD_STRIP.
    #[pyo3(signature = (kind = None))]
    fn begin_shape(mut slf: PyRefMut<'_, Self>, kind: Option<&str>) -> PyResult<()> {
        let k = match kind {
            Some(s) => ShapeKind::parse(s).map_err(to_pyerr)?,
            None => ShapeKind::Polygon,
        };
        slf.st_mut().begin_shape(k);
        Ok(())
    }

    /// A corner vertex of the shape.
    #[pyo3(signature = (x, y, z = None, u = None, v = None))]
    fn vertex(
        mut slf: PyRefMut<'_, Self>,
        x: f64,
        y: f64,
        z: Option<f64>,
        u: Option<f64>,
        v: Option<f64>,
    ) -> PyResult<()> {
        let _ = (z, u, v);
        slf.st_mut().vertex(x, y).map_err(to_pyerr)
    }

    /// A vertex of a smooth curve through consecutive curve vertices (the first and
    /// last steer the ends).
    #[pyo3(signature = (x, y, z = None))]
    fn curve_vertex(mut slf: PyRefMut<'_, Self>, x: f64, y: f64, z: Option<f64>) -> PyResult<()> {
        let _ = z;
        slf.st_mut().curve_vertex(x, y).map_err(to_pyerr)
    }

    /// A cubic Bézier from the last vertex to `(x4, y4)` with controls `(x2, y2)`,
    /// `(x3, y3)`.
    #[allow(clippy::too_many_arguments)]
    fn bezier_vertex(
        mut slf: PyRefMut<'_, Self>,
        x2: f64,
        y2: f64,
        x3: f64,
        y3: f64,
        x4: f64,
        y4: f64,
    ) -> PyResult<()> {
        slf.st_mut().bezier_vertex(Point::new(x2, y2), Point::new(x3, y3), Point::new(x4, y4)).map_err(to_pyerr)
    }

    /// A quadratic Bézier from the last vertex to `(x3, y3)` with control `(cx, cy)`.
    fn quadratic_vertex(mut slf: PyRefMut<'_, Self>, cx: f64, cy: f64, x3: f64, y3: f64) -> PyResult<()> {
        slf.st_mut().quadratic_vertex(Point::new(cx, cy), Point::new(x3, y3)).map_err(to_pyerr)
    }

    /// Starts a contour: a hole in the shape. Wind it opposite to the outline (or
    /// use `fill_rule("evenodd")`).
    fn begin_contour(mut slf: PyRefMut<'_, Self>) -> PyResult<()> {
        slf.st_mut().begin_contour().map_err(to_pyerr)
    }

    /// Ends the contour.
    fn end_contour(mut slf: PyRefMut<'_, Self>) -> PyResult<()> {
        slf.st_mut().end_contour().map_err(to_pyerr)
    }

    /// Draws the shape. `end_shape(CLOSE)` joins the last vertex to the first.
    #[pyo3(signature = (mode = None))]
    fn end_shape(mut slf: PyRefMut<'_, Self>, mode: Option<&str>) -> PyResult<()> {
        let close = match mode {
            None => false,
            Some(s) if s.eq_ignore_ascii_case("close") => true,
            Some(s) => return Err(verr(format!("end_shape takes CLOSE or nothing, got '{s}'"))),
        };
        PyCanvas::with(&mut slf, |st, l| st.end_shape(l, close)).map_err(to_pyerr)
    }

    // -- Paths ----------------------------------------------------------------------

    /// Draws a Path with the current fill and stroke. `width` varies the stroke along
    /// the path: a list of widths spread evenly from start to end (`[1, 8, 1]`
    /// swells and tapers), or a function of `t` (0..1) giving the width. `nib` makes
    /// it a broad-nib pen held at that angle: a flat nib `width` long swept along the
    /// path, wide moving across the nib, a hairline `thin` times the width moving
    /// along it, with sharp ends.
    #[pyo3(signature = (path, width = None, nib = None, thin = 0.15))]
    fn draw_path(
        mut slf: PyRefMut<'_, Self>,
        py: Python<'_>,
        path: &Bound<'_, PyPath>,
        width: Option<&Bound<'_, PyAny>>,
        nib: Option<f64>,
        thin: f64,
    ) -> PyResult<()> {
        let p = path.borrow().inner.clone();
        let base = slf.st_mut().style.line.width;
        let width = width.filter(|w| !w.is_none());
        if width.is_none() && nib.is_none() {
            PyCanvas::with(&mut slf, |st, l| st.draw_path(l, &p));
            return Ok(());
        }
        let profile = width_profile(py, width, base)?;
        if let Some(a) = nib {
            let a = slf.st_mut().angle(a);
            let thin = thin.clamp(0.0, 1.0);
            PyCanvas::with(&mut slf, |st, l| st.draw_path_nib(l, &p, &|t| profile.at(t), a, thin));
            return Ok(());
        }
        let f = move |t: f64, _tan: Vec2| -> f64 { profile.at(t) };
        PyCanvas::with(&mut slf, |st, l| st.draw_path_width(l, &p, &f));
        Ok(())
    }

    // -- Clipping --------------------------------------------------------------------

    /// Starts recording a clip: shapes drawn until `end_clip()` (fill outlines,
    /// whatever the fill) become the only region later drawing reaches. `invert`
    /// keeps drawing outside them instead. Clips nest by intersection and are saved
    /// by `push()`.
    #[pyo3(signature = (invert = false))]
    fn begin_clip(mut slf: PyRefMut<'_, Self>, invert: bool) {
        slf.st_mut().begin_clip(invert);
    }

    /// Ends the clip recording started by `begin_clip()`.
    fn end_clip(mut slf: PyRefMut<'_, Self>) -> PyResult<()> {
        PyCanvas::with(&mut slf, |st, l| st.end_clip(l)).map_err(to_pyerr)
    }

    /// Clips later drawing to a Path (outside it with `invert`).
    #[pyo3(signature = (path, invert = false))]
    fn clip_path(mut slf: PyRefMut<'_, Self>, path: &Bound<'_, PyPath>, invert: bool) -> PyResult<()> {
        let p = path.borrow().inner.clone();
        PyCanvas::with(&mut slf, |st, l| st.clip_path(l, &p, invert)).map_err(to_pyerr)
    }

    /// Removes the clip.
    fn no_clip(mut slf: PyRefMut<'_, Self>) {
        slf.st_mut().no_clip();
    }

    /// The current clip mask as a Field (1 inside), or None.
    fn clip_mask(slf: PyRef<'_, Self>) -> Option<PyField> {
        let clip = slf.st().style.clip.clone()?;
        let l = &slf.as_super().inner;
        Some(PyField { inner: Arc::new(Field::from_data(l.width, l.height, l.extent(), (*clip).clone())) })
    }

    // -- Images ----------------------------------------------------------------------

    /// Draws an image (a Layer, Canvas or loaded image): `image(img, x, y)` at its
    /// own size, `image(img, x, y, w, h)` scaled, or `image(img, dx, dy, dw, dh,
    /// sx, sy, sw, sh)` with a source rectangle in image pixels. Position and size
    /// follow `image_mode`. `fit="contain"` or `"cover"` keeps the aspect ratio
    /// inside the box. Shrinking is filtered; `tint` multiplies colors.
    #[pyo3(signature = (img, *args, fit = None))]
    fn _image(
        mut slf: PyRefMut<'_, Self>,
        img: &Bound<'_, PyLayer>,
        args: &Bound<'_, PyTuple>,
        fit: Option<&str>,
    ) -> PyResult<()> {
        let src_img = img.borrow().inner.clone();
        let v: Vec<f64> =
            args.extract().map_err(|_| PyTypeError::new_err("image() position and sizes must be numbers"))?;
        let (iw, ih) = (src_img.width as f64, src_img.height as f64);
        let (nat_w, nat_h) = (iw / src_img.density, ih / src_img.density);
        let (a, b, c, d) = match v.len() {
            2 => (v[0], v[1], None, None),
            3 => (v[0], v[1], Some(v[2]), Some(v[2] * nat_h / nat_w)),
            4 | 6 | 8 => (v[0], v[1], Some(v[2]), Some(v[3])),
            n => {
                return Err(PyTypeError::new_err(format!(
                    "image() takes 2, 4, 6 or 8 numbers after the image, got {n}"
                )));
            }
        };
        let mode = slf.st_mut().style.image_mode;
        let (mut dx, mut dy, mut dw, mut dh) = match (c, d) {
            (Some(c), Some(d)) => mode.resolve(a, b, c, d),
            _ => match mode {
                Mode::Center => (a - nat_w / 2.0, b - nat_h / 2.0, nat_w, nat_h),
                _ => (a, b, nat_w, nat_h),
            },
        };
        let (mut sx, mut sy, mut sw, mut sh) = (0.0, 0.0, iw, ih);
        if v.len() >= 6 {
            sx = v[4];
            sy = v[5];
            sw = if v.len() == 8 { v[6] } else { iw - sx };
            sh = if v.len() == 8 { v[7] } else { ih - sy };
        }
        match fit.map(|s| s.to_ascii_lowercase()) {
            None => {}
            Some(f) if f == "contain" => {
                let k = (dw / sw).min(dh / sh);
                let (nw, nh) = (sw * k, sh * k);
                dx += (dw - nw) / 2.0;
                dy += (dh - nh) / 2.0;
                dw = nw;
                dh = nh;
            }
            Some(f) if f == "cover" => {
                let k = (dw / sw).max(dh / sh);
                let (nw, nh) = (dw / k, dh / k);
                sx += (sw - nw) / 2.0;
                sy += (sh - nh) / 2.0;
                sw = nw;
                sh = nh;
            }
            Some(f) => return Err(verr(format!("fit must be 'contain' or 'cover', got '{f}'"))),
        }
        PyCanvas::with(&mut slf, |st, l| st.image(l, &src_img, [dx, dy, dw, dh], [sx, sy, sw, sh]));
        Ok(())
    }

    /// The straight-alpha color `(r, g, b, a)` 0..255 of the pixel under the
    /// document point `(x, y)`.
    fn _get_pixel(slf: PyRef<'_, Self>, x: f64, y: f64) -> (u8, u8, u8, u8) {
        let l = &slf.as_super().inner;
        let px = ((x - l.origin.0) * l.density).floor();
        let py = ((y - l.origin.1) * l.density).floor();
        if px < 0.0 || py < 0.0 || px >= l.width as f64 || py >= l.height as f64 {
            return (0, 0, 0, 0);
        }
        let c = Color::from_premultiplied(l.pixel(px as usize, py as usize));
        let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
        (q(c.r), q(c.g), q(c.b), q(c.a))
    }

    /// Sets the pixels covering the document unit square at `(x, y)` to a color.
    #[pyo3(signature = (x, y, *color))]
    fn _set_pixel(mut slf: PyRefMut<'_, Self>, x: f64, y: f64, color: &Bound<'_, PyTuple>) -> PyResult<()> {
        let c = color_args(color, &slf.mode())?.premultiplied();
        let sup = slf.as_super();
        let l = Arc::make_mut(&mut sup.inner);
        let d = l.density;
        let x0 = ((x.floor() - l.origin.0) * d).round().max(0.0) as usize;
        let y0 = ((y.floor() - l.origin.1) * d).round().max(0.0) as usize;
        let x1 = (((x.floor() + 1.0 - l.origin.0) * d).round().max(0.0) as usize).max(x0 + 1).min(l.width);
        let y1 = (((y.floor() + 1.0 - l.origin.1) * d).round().max(0.0) as usize).max(y0 + 1).min(l.height);
        for py in y0..y1 {
            for px in x0..x1 {
                l.set_pixel(px, py, c);
            }
        }
        Ok(())
    }

    /// Replaces the pixels from an `(h, w, 4)` array of straight-alpha values:
    /// `uint8` 0..255 or floats 0..1.
    fn _put_pixels(mut slf: PyRefMut<'_, Self>, array: &Bound<'_, PyAny>) -> PyResult<()> {
        let is_u8 = array.getattr("dtype")?.str()?.to_str()? == "uint8";
        let a = as_f32_array(array)?;
        let shape = a.shape().to_vec();
        let src = a.to_vec()?;
        let sup = slf.as_super();
        let l = Arc::make_mut(&mut sup.inner);
        if shape != [l.height, l.width, 4] {
            return Err(verr(format!("pixels must have shape ({}, {}, 4), got {shape:?}", l.height, l.width)));
        }
        let k = if is_u8 { 1.0 / 255.0 } else { 1.0 };
        for (d, s) in l.data.chunks_exact_mut(4).zip(src.chunks_exact(4)) {
            let al = s[3] * k;
            d.copy_from_slice(&[s[0] * k * al, s[1] * k * al, s[2] * k * al, al]);
        }
        Ok(())
    }

    /// Multiplies the alpha by a mask: a Field (0..1) or another layer's alpha,
    /// stretched to this canvas.
    fn mask(mut slf: PyRefMut<'_, Self>, mask: &Bound<'_, PyAny>) -> PyResult<()> {
        let sup = slf.as_super();
        let l = Arc::make_mut(&mut sup.inner);
        let f: Field = if let Ok(m) = mask.cast::<PyLayer>() {
            let ml = m.borrow().inner.clone();
            let mut f = Field::from_alpha(&ml);
            f.extent = l.extent();
            f
        } else if let Ok(m) = mask.cast::<PyField>() {
            (*m.borrow().inner).clone()
        } else {
            return Err(PyTypeError::new_err("mask() takes a Layer, Canvas or Field"));
        };
        let g = f.on_grid_of(l);
        for (px, m) in l.data.chunks_exact_mut(4).zip(&g.data) {
            let m = m.clamp(0.0, 1.0);
            px.iter_mut().for_each(|v| *v *= m);
        }
        Ok(())
    }

    /// Moves the layer's document origin.
    fn _set_origin(mut slf: PyRefMut<'_, Self>, x: f64, y: f64) {
        let sup = slf.as_super();
        if sup.inner.origin != (x, y) {
            Arc::make_mut(&mut sup.inner).origin = (x, y);
        }
    }

    /// Resamples the pixels to `w x h` pixels (Lanczos, in linear light). With
    /// `keep_density` the document size changes; otherwise the density does.
    #[pyo3(signature = (w, h, keep_density = false))]
    fn _resize_pixels(mut slf: PyRefMut<'_, Self>, w: usize, h: usize, keep_density: bool) -> PyResult<()> {
        if w == 0 || h == 0 {
            return Err(verr("resize needs a positive size"));
        }
        let sup = slf.as_super();
        let src = sup.inner.clone();
        let mut out = doodla_core::resample::resample_layer(&src, w, h, true);
        out.origin = src.origin;
        if keep_density {
            out.density = src.density;
        }
        sup.inner = Arc::new(out);
        Ok(())
    }

    // -- Gradients -------------------------------------------------------------------

    /// A linear gradient from `(x0, y0)` to `(x1, y1)` for `fill()`, `stroke()` or
    /// `background()`. `colors` are spread evenly (or at `offsets`, 0..1), or given
    /// as `(offset, color)` pairs. Mixed in OKLab by default (`space` "oklab",
    /// "oklch", "srgb", "linear"); `spread` "pad", "repeat" or "reflect".
    /// Coordinates are in the user space current when a shape is drawn.
    #[pyo3(signature = (x0, y0, x1, y1, colors, offsets = None, space = "oklab", spread = "pad"))]
    #[allow(clippy::too_many_arguments)]
    fn linear_gradient(
        slf: PyRef<'_, Self>,
        x0: f64,
        y0: f64,
        x1: f64,
        y1: f64,
        colors: &Bound<'_, PyAny>,
        offsets: Option<Vec<f64>>,
        space: &str,
        spread: &str,
    ) -> PyResult<PyGradient> {
        let stops = parse_stops(colors, offsets, &slf.mode())?;
        let shape = GradientShape::Linear { p0: Point::new(x0, y0), p1: Point::new(x1, y1) };
        Ok(PyGradient { inner: Arc::new(Gradient::new(shape, stops, parse_space(space)?, parse_spread(spread)?)) })
    }

    /// A radial gradient from the center `(x, y)` (or `focal=(fx, fy)`) out to
    /// radius `r`. `inner` is where the first color starts. See `linear_gradient`.
    #[pyo3(signature = (x, y, r, colors, offsets = None, focal = None, inner = 0.0, space = "oklab", spread = "pad"))]
    #[allow(clippy::too_many_arguments)]
    fn radial_gradient(
        slf: PyRef<'_, Self>,
        x: f64,
        y: f64,
        r: f64,
        colors: &Bound<'_, PyAny>,
        offsets: Option<Vec<f64>>,
        focal: Option<(f64, f64)>,
        inner: f64,
        space: &str,
        spread: &str,
    ) -> PyResult<PyGradient> {
        let stops = parse_stops(colors, offsets, &slf.mode())?;
        let c = Point::new(x, y);
        let f = focal.map(|(a, b)| Point::new(a, b)).unwrap_or(c);
        let shape = GradientShape::Radial { center: c, radius: r, focal: f, inner };
        Ok(PyGradient { inner: Arc::new(Gradient::new(shape, stops, parse_space(space)?, parse_spread(spread)?)) })
    }

    /// A conic (sweep) gradient around `(x, y)`, starting at angle `start` and
    /// turning clockwise once. See `linear_gradient`.
    #[pyo3(signature = (x, y, colors, offsets = None, start = 0.0, space = "oklab", spread = "repeat"))]
    #[allow(clippy::too_many_arguments)]
    fn conic_gradient(
        slf: PyRef<'_, Self>,
        x: f64,
        y: f64,
        colors: &Bound<'_, PyAny>,
        offsets: Option<Vec<f64>>,
        start: f64,
        space: &str,
        spread: &str,
    ) -> PyResult<PyGradient> {
        let stops = parse_stops(colors, offsets, &slf.mode())?;
        let shape = GradientShape::Conic { center: Point::new(x, y), start: slf.st().angle(start) };
        Ok(PyGradient { inner: Arc::new(Gradient::new(shape, stops, parse_space(space)?, parse_spread(spread)?)) })
    }

    /// A smooth multi-point color field (mesh gradient) for `fill()`, `stroke()` or
    /// `background()`. Pass either `points` as `[(x, y, color[, weight]), ...]` (or
    /// `[((x, y), color), ...]`), or `points` as `[(x, y), ...]` with `colors=[...]`.
    /// `power` controls how localized each color is (default 2.0); mixed in `space`
    /// (`"oklab"` by default, or `"srgb"`, `"linear"`).
    #[pyo3(signature = (points, colors = None, power = 2.0, space = "oklab"))]
    fn mesh_gradient(
        slf: PyRef<'_, Self>,
        points: &Bound<'_, PyAny>,
        colors: Option<&Bound<'_, PyAny>>,
        power: f64,
        space: &str,
    ) -> PyResult<PyGradient> {
        if !(power > 0.0) {
            return Err(verr("mesh_gradient power must be positive"));
        }
        let mode = slf.mode();
        let mut pts = Vec::new();
        if let Some(cols_obj) = colors {
            let coords = points_arg(points)?;
            let mut cols = Vec::with_capacity(coords.len());
            for item in cols_obj.try_iter()? {
                cols.push(color_of(&item?, &mode)?);
            }
            if coords.len() != cols.len() {
                return Err(verr(format!("mesh_gradient got {} points and {} colors", coords.len(), cols.len())));
            }
            for (pos, color) in coords.into_iter().zip(cols) {
                pts.push(MeshPoint { pos, color, weight: 1.0 });
            }
        } else {
            for item in points.try_iter()? {
                let item = item?;
                let items: Vec<Bound<'_, PyAny>> = item.try_iter()?.collect::<PyResult<_>>()?;
                match items.len() {
                    2 => {
                        let (x, y): (f64, f64) = items[0].extract().map_err(|_| {
                            PyTypeError::new_err("mesh_gradient entry must be ((x, y), color) or (x, y, color)")
                        })?;
                        let color = color_of(&items[1], &mode)?;
                        pts.push(MeshPoint { pos: Point::new(x, y), color, weight: 1.0 });
                    }
                    3 | 4 => {
                        let x: f64 = items[0].extract()?;
                        let y: f64 = items[1].extract()?;
                        let color = color_of(&items[2], &mode)?;
                        let weight = if items.len() == 4 { items[3].extract::<f32>()? } else { 1.0 };
                        if !(weight > 0.0) {
                            return Err(verr("mesh_gradient point weight must be positive"));
                        }
                        pts.push(MeshPoint { pos: Point::new(x, y), color, weight });
                    }
                    _ => {
                        return Err(PyTypeError::new_err(
                            "mesh_gradient points must be (x, y, color[, weight]) or ((x, y), color)",
                        ));
                    }
                }
            }
        }
        if pts.is_empty() {
            return Err(verr("mesh_gradient needs at least one point"));
        }
        let shape = GradientShape::Mesh { points: pts, power: power as f32 };
        Ok(PyGradient { inner: Arc::new(Gradient::new(shape, Vec::new(), parse_space(space)?, Spread::Pad)) })
    }

    /// Builds a configurable pattern fill from a Layer.
    #[pyo3(signature = (img, scale = None, rotation = 0.0, offset = (0.0, 0.0), repeat = true, filter = "bilinear", tint = None))]
    #[allow(clippy::too_many_arguments)]
    fn _pattern(
        slf: PyRef<'_, Self>,
        img: &Bound<'_, PyLayer>,
        scale: Option<&Bound<'_, PyAny>>,
        rotation: f64,
        offset: (f64, f64),
        repeat: bool,
        filter: &str,
        tint: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<PyPattern> {
        let layer = img.borrow().inner.clone();
        let (sx, sy) = match scale {
            None => (1.0, 1.0),
            Some(s) => {
                if let Ok(v) = s.extract::<f64>() {
                    (v, v)
                } else {
                    s.extract::<(f64, f64)>()
                        .map_err(|_| PyTypeError::new_err("pattern scale must be a number or (sx, sy)"))?
                }
            }
        };
        if sx == 0.0 || sy == 0.0 {
            return Err(verr("pattern scale must be non-zero"));
        }
        let rot = slf.st().angle(rotation);
        let d = layer.density;
        let transform = Affine::scale_non_uniform(d / sx, d / sy)
            * Affine::rotate(-rot)
            * Affine::translate((-offset.0, -offset.1));
        let filt = Filter::parse(filter).ok_or_else(|| {
            verr(format!("pattern filter must be 'nearest', 'bilinear' or 'bicubic', got '{filter}'"))
        })?;
        let tint_col = match tint {
            None => None,
            Some(t) if t.is_none() => None,
            Some(t) => Some(color_of(t, &slf.mode())?),
        };
        Ok(PyPattern { inner: Arc::new(Pattern { image: layer, transform, repeat, filter: filt, tint: tint_col }) })
    }

    // -- Noise -----------------------------------------------------------------------

    /// Seeds `noise` (a render seeds it from the program seed).
    fn noise_seed(mut slf: PyRefMut<'_, Self>, seed: i128) {
        slf.noise_seed = (seed as u128) as u64;
    }

    /// Octaves (`lod`, default 4) and how much each weaker octave counts
    /// (`falloff`, default 0.5).
    #[pyo3(signature = (lod, falloff = 0.5))]
    fn noise_detail(mut slf: PyRefMut<'_, Self>, lod: i64, falloff: f64) {
        slf.noise_octaves = lod.max(1) as u32;
        slf.noise_falloff = falloff;
    }

    /// Smooth noise in 0..1 at `(x, y, z)`; nearby inputs give nearby values.
    /// Coordinates may be numbers or numpy arrays (broadcast together).
    #[pyo3(signature = (x, y = None, z = None))]
    fn noise<'py>(
        slf: PyRef<'py, Self>,
        py: Python<'py>,
        x: &Bound<'py, PyAny>,
        y: Option<&Bound<'py, PyAny>>,
        z: Option<&Bound<'py, PyAny>>,
    ) -> PyResult<Py<PyAny>> {
        let seed = slf.noise_seed;
        let octaves = slf.noise_octaves;
        let falloff = slf.noise_falloff;
        if let Ok(xf) = x.extract::<f64>() {
            let yf = match y {
                None => Some(0.0),
                Some(yv) => yv.extract::<f64>().ok(),
            };
            let zf = match z {
                None => Some(0.0),
                Some(zv) => zv.extract::<f64>().ok(),
            };
            if let (Some(yf), Some(zf)) = (yf, zf) {
                let n = doodla_core::noise::Noise::new(seed);
                let v = noise_at(&n, xf, yf, zf, octaves, falloff);
                return Ok(v.into_pyobject(py)?.into_any().unbind());
            }
        }
        let np = py.import("numpy")?;
        let f32_dt = np.getattr("float32")?;
        let ax = np.call_method1("asarray", (x, &f32_dt))?;
        let ay = match y {
            Some(yv) => np.call_method1("asarray", (yv, &f32_dt))?,
            None => np.call_method1("asarray", (0.0f32, &f32_dt))?,
        };
        let az = match z {
            Some(zv) => np.call_method1("asarray", (zv, &f32_dt))?,
            None => np.call_method1("asarray", (0.0f32, &f32_dt))?,
        };
        let bc = np.call_method1("broadcast_arrays", (ax, ay, az))?;
        let xs = bc.get_item(0)?;
        let ys = bc.get_item(1)?;
        let zs = bc.get_item(2)?;
        let shape = xs.getattr("shape")?;
        let out = noise_array(
            py,
            seed,
            &xs.call_method0("ravel")?,
            &ys.call_method0("ravel")?,
            &zs.call_method0("ravel")?,
            octaves,
            falloff,
        )?;
        Ok(out.call_method1("reshape", (shape,))?.unbind())
    }

    // -- Batch -------------------------------------------------------------------------

    /// Many points at once: an `(n, 2)` array of positions. `stroke` optionally gives
    /// each its color as an `(n, 3)` or `(n, 4)` RGB(A) 0..255 array.
    #[pyo3(signature = (xy, stroke = None))]
    fn points(mut slf: PyRefMut<'_, Self>, xy: &Bound<'_, PyAny>, stroke: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let (n, _, d) = rows_arg(xy, &[2], "points")?;
        let cols = colors_arg(stroke, n)?;
        batch(&mut slf, cols, true, |st, l, i| st.point(l, d[i * 2] as f64, d[i * 2 + 1] as f64), n);
        Ok(())
    }

    /// Many lines at once: an `(n, 4)` array of `x1, y1, x2, y2`, with optional
    /// per-line `stroke` colors.
    #[pyo3(signature = (segments, stroke = None))]
    fn lines(
        mut slf: PyRefMut<'_, Self>,
        segments: &Bound<'_, PyAny>,
        stroke: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let (n, _, d) = rows_arg(segments, &[4], "lines")?;
        let cols = colors_arg(stroke, n)?;
        let f = |i: usize| d[i * 4] as f64;
        batch(
            &mut slf,
            cols,
            true,
            |st, l, i| st.line(l, f(i), d[i * 4 + 1] as f64, d[i * 4 + 2] as f64, d[i * 4 + 3] as f64),
            n,
        );
        Ok(())
    }

    /// Many circles at once: an `(n, 3)` array of `x, y, diameter`, with optional
    /// per-circle `fill` colors.
    #[pyo3(signature = (xyd, fill = None))]
    fn circles(mut slf: PyRefMut<'_, Self>, xyd: &Bound<'_, PyAny>, fill: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let (n, _, d) = rows_arg(xyd, &[3], "circles")?;
        let cols = colors_arg(fill, n)?;
        batch(
            &mut slf,
            cols,
            false,
            |st, l, i| {
                let r = d[i * 3 + 2] as f64;
                st.ellipse(l, d[i * 3] as f64, d[i * 3 + 1] as f64, r, r)
            },
            n,
        );
        Ok(())
    }

    /// Many ellipses at once: an `(n, 4)` array of `x, y, w, h` (read through
    /// `ellipse_mode`), with optional per-ellipse `fill` colors.
    #[pyo3(signature = (xywh, fill = None))]
    fn ellipses(mut slf: PyRefMut<'_, Self>, xywh: &Bound<'_, PyAny>, fill: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let (n, _, d) = rows_arg(xywh, &[4], "ellipses")?;
        let cols = colors_arg(fill, n)?;
        let g = |i: usize, k: usize| d[i * 4 + k] as f64;
        batch(&mut slf, cols, false, |st, l, i| st.ellipse(l, g(i, 0), g(i, 1), g(i, 2), g(i, 3)), n);
        Ok(())
    }

    /// Many rectangles at once: an `(n, 4)` array of `x, y, w, h` (read through
    /// `rect_mode`), with optional per-rectangle `fill` colors.
    #[pyo3(signature = (xywh, fill = None))]
    fn rects(mut slf: PyRefMut<'_, Self>, xywh: &Bound<'_, PyAny>, fill: Option<&Bound<'_, PyAny>>) -> PyResult<()> {
        let (n, _, d) = rows_arg(xywh, &[4], "rects")?;
        let cols = colors_arg(fill, n)?;
        let g = |i: usize, k: usize| d[i * 4 + k] as f64;
        batch(&mut slf, cols, false, |st, l, i| st.rect(l, g(i, 0), g(i, 1), g(i, 2), g(i, 3), [0.0; 4]), n);
        Ok(())
    }

    /// One polyline through an `(n, 2)` array of points (closed and filled with
    /// `close=True`; open polylines are stroked only). `radius` rounds corners
    /// (one number or one per vertex).
    #[pyo3(signature = (points, close = false, radius = None))]
    fn polyline(
        mut slf: PyRefMut<'_, Self>,
        points: &Bound<'_, PyAny>,
        close: bool,
        radius: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let pts = points_arg(points)?;
        let radii = match radius {
            Some(r) if !r.is_none() => Some(radii_list_arg(r)?),
            _ => None,
        };
        PyCanvas::with(&mut slf, |st, l| {
            if let Some(rs) = &radii {
                st.rounded_polygon(l, &pts, rs, close);
            } else if close {
                st.polyline(l, &pts, true);
            } else {
                st.stroke_polyline(l, &pts, false);
            }
        });
        Ok(())
    }

    /// A filled and stroked polygon through an `(n, 2)` array of points. Optional
    /// `radius` rounds every corner (one number or one per vertex).
    #[pyo3(signature = (points, radius = None))]
    fn polygon(
        mut slf: PyRefMut<'_, Self>,
        points: &Bound<'_, PyAny>,
        radius: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let pts = points_arg(points)?;
        let radii = match radius {
            Some(r) if !r.is_none() => Some(radii_list_arg(r)?),
            _ => None,
        };
        PyCanvas::with(&mut slf, |st, l| {
            if let Some(rs) = &radii {
                st.rounded_polygon(l, &pts, rs, true);
            } else {
                st.polyline(l, &pts, true);
            }
        });
        Ok(())
    }

    /// A polygon (or open polyline when `close=False`) whose corners are rounded
    /// with circular arcs of `radius` (a single number or one per vertex).
    #[pyo3(signature = (points, radius, close = true))]
    fn rounded_polygon(
        mut slf: PyRefMut<'_, Self>,
        points: &Bound<'_, PyAny>,
        radius: &Bound<'_, PyAny>,
        close: bool,
    ) -> PyResult<()> {
        let pts = points_arg(points)?;
        let rs = radii_list_arg(radius)?;
        PyCanvas::with(&mut slf, |st, l| st.rounded_polygon(l, &pts, &rs, close));
        Ok(())
    }

    /// Many polylines: a list of `(n, 2)` arrays, each stroked (and filled and
    /// closed with `close=True`), with optional per-line `stroke` colors.
    #[pyo3(signature = (lines, close = false, stroke = None))]
    fn polylines(
        mut slf: PyRefMut<'_, Self>,
        lines: &Bound<'_, PyList>,
        close: bool,
        stroke: Option<&Bound<'_, PyAny>>,
    ) -> PyResult<()> {
        let all: Vec<Vec<Point>> = lines.iter().map(|l| points_arg(&l)).collect::<PyResult<_>>()?;
        let cols = colors_arg(stroke, all.len())?;
        batch(
            &mut slf,
            cols,
            true,
            |st, l, i| {
                if close {
                    st.polyline(l, &all[i], true);
                } else {
                    st.stroke_polyline(l, &all[i], false);
                }
            },
            all.len(),
        );
        Ok(())
    }
}

fn batch(
    slf: &mut PyRefMut<'_, PyCanvas>,
    cols: Option<Vec<Color>>,
    stroke: bool,
    f: impl Fn(&mut Canvas2D, &mut Layer, usize),
    n: usize,
) {
    PyCanvas::with(slf, |st, l| {
        let saved = if stroke { st.style.stroke.clone() } else { st.style.fill.clone() };
        for i in 0..n {
            if let Some(c) = &cols {
                let s = Some(Source::Solid(c[i]));
                if stroke {
                    st.style.stroke = s;
                } else {
                    st.style.fill = s;
                }
            }
            f(st, l, i);
        }
        if stroke {
            st.style.stroke = saved;
        } else {
            st.style.fill = saved;
        }
    });
}

fn radii(tl: Option<f64>, tr: Option<f64>, br: Option<f64>, bl: Option<f64>) -> [f64; 4] {
    match tl {
        None => [0.0; 4],
        Some(a) => {
            let b = tr.unwrap_or(a);
            let c = br.unwrap_or(b);
            let d = bl.unwrap_or(c);
            [a, b, c, d]
        }
    }
}

/// A width along a path: constant, evenly spaced samples, or a Python function.
enum Profile {
    Samples(Vec<f64>),
    Fn(Vec<f64>),
}

impl Profile {
    fn at(&self, t: f64) -> f64 {
        let v = match self {
            Profile::Samples(v) | Profile::Fn(v) => v,
        };
        if v.len() == 1 {
            return v[0];
        }
        let f = t.clamp(0.0, 1.0) * (v.len() - 1) as f64;
        let i = (f as usize).min(v.len() - 2);
        let u = f - i as f64;
        // Smoothstep between samples so a short profile still gives a smooth swell.
        let u = u * u * (3.0 - 2.0 * u);
        v[i] + (v[i + 1] - v[i]) * u
    }
}

fn width_profile(py: Python<'_>, width: Option<&Bound<'_, PyAny>>, base: f64) -> PyResult<Profile> {
    let Some(w) = width else { return Ok(Profile::Samples(vec![base])) };
    if let Ok(v) = w.extract::<f64>() {
        return Ok(Profile::Samples(vec![v]));
    }
    if w.is_callable() {
        // Sample the function finely once; the stroke interpolates between samples.
        let n = 513;
        let mut v = Vec::with_capacity(n);
        for i in 0..n {
            let t = i as f64 / (n - 1) as f64;
            v.push(w.call1((t,))?.extract::<f64>()?);
        }
        let _ = py;
        return Ok(Profile::Fn(v));
    }
    let v: Vec<f64> = w
        .extract()
        .map_err(|_| PyTypeError::new_err("width must be a number, a list of numbers, or a function of t"))?;
    if v.is_empty() {
        return Err(verr("width needs at least one value"));
    }
    Ok(Profile::Samples(v))
}

// ---------------------------------------------------------------------------
// Noise

const GRAD3_XY: [[f32; 2]; 16] = [
    [1.0, 1.0],
    [-1.0, 1.0],
    [1.0, -1.0],
    [-1.0, -1.0],
    [1.0, 0.0],
    [-1.0, 0.0],
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [1.0, 1.0],
    [-1.0, 1.0],
    [0.0, -1.0],
    [0.0, -1.0],
];

/// Exact bit-identical `Noise::gradient3(x, y, 0.0)` using only the 4 `k = 0` corners.
#[inline(always)]
fn gradient3_z0(seed: u64, x: f64, y: f64) -> f32 {
    let fi = x.floor();
    let fj = y.floor();
    let (i, fx) = (fi as i64, (x - fi) as f32);
    let (j, fy) = (fj as i64, (y - fj) as f32);
    let g = |a: i64, b: i64, dx: f32, dy: f32| {
        let gr = GRAD3_XY[(doodla_core::rng::hash3(seed, a, b, 0) >> 60) as usize];
        gr[0] * dx + gr[1] * dy
    };
    let u = fx * fx * fx * (fx * (fx * 6.0 - 15.0) + 10.0);
    let w = fy * fy * fy * (fy * (fy * 6.0 - 15.0) + 10.0);
    let a = g(i, j, fx, fy);
    let b = g(i + 1, j, fx - 1.0, fy);
    let c = g(i, j + 1, fx, fy - 1.0);
    let d = g(i + 1, j + 1, fx - 1.0, fy - 1.0);
    let r0 = a + (b - a) * u;
    let r1 = c + (d - c) * u;
    r0 + (r1 - r0) * w
}

/// p5-style noise in 0..1: octaves of 3D gradient noise, each twice the frequency
/// of the last and `falloff` times as strong, normalized.
#[pyfunction]
#[pyo3(signature = (seed, x, y = 0.0, z = 0.0, octaves = 4, falloff = 0.5))]
pub fn noise(seed: u64, x: f64, y: f64, z: f64, octaves: u32, falloff: f64) -> f64 {
    noise_at(&doodla_core::noise::Noise::new(seed), x, y, z, octaves, falloff)
}

#[inline]
fn noise_at(n: &doodla_core::noise::Noise, x: f64, y: f64, z: f64, octaves: u32, falloff: f64) -> f64 {
    let mut amp = 1.0;
    let mut freq = 1.0;
    let mut sum = 0.0;
    let mut norm = 0.0;
    let count = octaves.max(1);
    if z == 0.0 {
        let seed = n.seed;
        for _ in 0..count {
            sum += amp * gradient3_z0(seed, x * freq, y * freq) as f64;
            norm += amp;
            amp *= falloff;
            freq *= 2.0;
        }
    } else {
        for _ in 0..count {
            sum += amp * n.gradient3(x * freq, y * freq, z * freq) as f64;
            norm += amp;
            amp *= falloff;
            freq *= 2.0;
        }
    }
    (0.5 + 0.5 * sum / norm.max(1e-12)).clamp(0.0, 1.0)
}

/// `noise` for equal-length 1-D arrays of coordinates.
#[pyfunction]
#[pyo3(signature = (seed, x, y, z, octaves = 4, falloff = 0.5))]
pub fn noise_array<'py>(
    py: Python<'py>,
    seed: u64,
    x: &Bound<'py, PyAny>,
    y: &Bound<'py, PyAny>,
    z: &Bound<'py, PyAny>,
    octaves: u32,
    falloff: f64,
) -> PyResult<Bound<'py, PyAny>> {
    let xs = as_f32_array(x)?.to_vec()?;
    let ys = as_f32_array(y)?.to_vec()?;
    let zs = as_f32_array(z)?.to_vec()?;
    if xs.len() != ys.len() || xs.len() != zs.len() {
        return Err(verr("noise arrays must have the same length"));
    }
    let n = doodla_core::noise::Noise::new(seed);
    let out: Vec<f32> = py.detach(|| {
        doodla_core::par::map(xs.len(), |i| {
            noise_at(&n, xs[i] as f64, ys[i] as f64, zs[i] as f64, octaves, falloff) as f32
        })
    });
    Ok(PyArray1::from_vec(py, out).into_any())
}

/// Adds the canvas bindings to the module.
pub fn register(m: &Bound<'_, PyModule>) -> PyResult<()> {
    m.add_class::<PyCanvas>()?;
    m.add_class::<PyPath>()?;
    m.add_class::<PyGradient>()?;
    m.add_class::<PyPattern>()?;
    m.add_function(wrap_pyfunction!(noise, m)?)?;
    m.add_function(wrap_pyfunction!(noise_array, m)?)?;
    Ok(())
}
