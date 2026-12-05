//! Small helpers shared by this family's ops: argument parsing and result packing.

use doodla_core::op::{Array, Value};
use doodla_core::{Color, Error, Field, Rect, Result};
use std::sync::Arc;

/// A polyline in document units.
pub type Line = Vec<[f64; 2]>;

/// A 2D affine transform `[a, b, c, d, e, f]`, mapping `(x, y)` to
/// `(a x + c y + e, b x + d y + f)` (the order of p5's `apply_matrix`).
pub type Affine = [f64; 6];

/// The identity transform.
pub const IDENTITY: Affine = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];

/// Applies `t` to a point.
#[inline]
pub fn apply(t: &Affine, p: [f64; 2]) -> [f64; 2] {
    [t[0] * p[0] + t[2] * p[1] + t[4], t[1] * p[0] + t[3] * p[1] + t[5]]
}

/// `a` after `b`: the transform that applies `b` first, then `a`.
pub fn compose(a: &Affine, b: &Affine) -> Affine {
    [
        a[0] * b[0] + a[2] * b[1],
        a[1] * b[0] + a[3] * b[1],
        a[0] * b[2] + a[2] * b[3],
        a[1] * b[2] + a[3] * b[3],
        a[0] * b[4] + a[2] * b[5] + a[4],
        a[1] * b[4] + a[3] * b[5] + a[5],
    ]
}

/// Rotation by `angle` radians about the origin, then a move to `(x, y)`.
pub fn rotate_translate(angle: f64, x: f64, y: f64) -> Affine {
    let (s, c) = angle.sin_cos();
    [c, s, -s, c, x, y]
}

/// Wraps a field as a result value.
pub fn field_value(f: Field) -> Value {
    Value::Field(Arc::new(f))
}

/// Points `(n, 2)` as an array value.
pub fn line_value(line: &[[f64; 2]]) -> Value {
    Value::Array(Array {
        shape: vec![line.len(), 2],
        data: line.iter().flat_map(|p| [p[0] as f32, p[1] as f32]).collect(),
    })
}

/// A list of polylines as a list of `(n, 2)` arrays.
pub fn lines_value(lines: &[Line]) -> Value {
    Value::List(lines.iter().map(|l| line_value(l)).collect())
}

/// Rows of `k` numbers as an `(n, k)` array.
pub fn rows_value<const K: usize>(rows: &[[f64; K]]) -> Value {
    Value::Array(Array { shape: vec![rows.len(), K], data: rows.iter().flat_map(|r| r.map(|v| v as f32)).collect() })
}

/// Refuses NaN and infinite coordinates, which no geometry can place.
pub fn finite_line(line: Line, what: &str) -> Result<Line> {
    if line.iter().all(|p| p[0].is_finite() && p[1].is_finite()) {
        Ok(line)
    } else {
        Err(Error::value(format!("{what} contains a coordinate that is not a finite number")))
    }
}

/// Reads one polyline: an `(n, 2)` array, a list of points, or a list of `(x, y)` pairs.
/// Coordinates must be finite.
pub fn parse_line(v: &Value, what: &str) -> Result<Line> {
    finite_line(parse_line_raw(v, what)?, what)
}

fn parse_line_raw(v: &Value, what: &str) -> Result<Line> {
    match v {
        Value::Points(p) => Ok(p.clone()),
        Value::Array(a) if a.shape.len() == 2 && a.shape[1] == 2 => {
            Ok(a.data.chunks_exact(2).map(|c| [c[0] as f64, c[1] as f64]).collect())
        }
        Value::List(items) => items
            .iter()
            .map(|it| point(it).ok_or_else(|| Error::type_(format!("{what} expects a list of (x, y) points"))))
            .collect(),
        v => Err(Error::type_(format!(
            "{what} expects an (n, 2) array or a list of (x, y) points, got {}",
            v.type_name()
        ))),
    }
}

fn point(v: &Value) -> Option<[f64; 2]> {
    match v {
        Value::List(xy) if xy.len() == 2 => Some([xy[0].as_f64()?, xy[1].as_f64()?]),
        Value::Array(a) if a.data.len() == 2 => Some([a.data[0] as f64, a.data[1] as f64]),
        _ => None,
    }
}

/// Reads one polyline or a list of them.
pub fn parse_lines(v: &Value, what: &str) -> Result<Vec<Line>> {
    if let Value::List(items) = v {
        // A list of polylines, unless it is a list of points.
        if items.first().is_some_and(|it| point(it).is_none()) {
            return items.iter().map(|it| parse_line(it, what)).collect();
        }
    }
    if let Value::Array(a) = v {
        if a.shape.len() == 3 && a.shape[2] == 2 {
            let n = a.shape[1] * 2;
            if n == 0 {
                return Ok(vec![Vec::new(); a.shape[0]]);
            }
            return a
                .data
                .chunks_exact(n)
                .map(|c| finite_line(c.chunks_exact(2).map(|p| [p[0] as f64, p[1] as f64]).collect(), what))
                .collect();
        }
    }
    Ok(vec![parse_line(v, what)?])
}

/// Reads `(x, y, w, h)`, or `(w, h)` from the origin. `None` passes through.
pub fn parse_rect(v: &Value, what: &str) -> Result<Option<Rect>> {
    let nums: Vec<f64> = match v {
        Value::None => return Ok(None),
        Value::List(items) => items.iter().filter_map(Value::as_f64).collect(),
        Value::Array(a) => a.data.iter().map(|&x| x as f64).collect(),
        v => return Err(Error::type_(format!("{what} expects (x, y, width, height), got {}", v.type_name()))),
    };
    if nums.iter().any(|v| !v.is_finite()) {
        return Err(Error::value(format!("{what} must contain only finite numbers")));
    }
    match nums.as_slice() {
        [x, y, w, h] => Ok(Some(Rect::new(*x, *y, *w, *h))),
        [w, h] => Ok(Some(Rect::new(0.0, 0.0, *w, *h))),
        _ => Err(Error::value(format!("{what} expects (x, y, width, height)"))),
    }
}

/// Reads a list of numbers.
pub fn parse_numbers(v: &Value, what: &str) -> Result<Vec<f64>> {
    match v {
        Value::List(items) => items
            .iter()
            .map(|it| it.as_f64().ok_or_else(|| Error::type_(format!("{what} expects a list of numbers"))))
            .collect(),
        Value::Array(a) => Ok(a.data.iter().map(|&x| x as f64).collect()),
        v => v.as_f64().map(|x| vec![x]).ok_or_else(|| Error::type_(format!("{what} expects numbers"))),
    }
}

/// `#rrggbb` (or `#rrggbbaa` when not opaque) for a straight-alpha color.
pub fn hex(c: Color) -> String {
    let q = |v: f32| (v.clamp(0.0, 1.0) * 255.0).round() as u8;
    if c.a >= 0.999 {
        format!("#{:02x}{:02x}{:02x}", q(c.r), q(c.g), q(c.b))
    } else {
        format!("#{:02x}{:02x}{:02x}{:02x}", q(c.r), q(c.g), q(c.b), q(c.a))
    }
}

/// A rectangle as `[x, y, w, h]` numbers.
pub fn rect_value(r: Rect) -> Value {
    Value::List(vec![Value::Float(r.x), Value::Float(r.y), Value::Float(r.w), Value::Float(r.h)])
}

/// Builds a dict value.
pub fn dict(items: Vec<(&str, Value)>) -> Value {
    Value::Dict(items.into_iter().map(|(k, v)| (k.to_string(), v)).collect())
}

/// `b` on the grid of `a` (bilinear by document position); borrowed when they match.
pub fn on_grid<'a>(b: &'a Field, a: &Field) -> std::borrow::Cow<'a, Field> {
    if b.width == a.width && b.height == a.height && b.extent == a.extent {
        return std::borrow::Cow::Borrowed(b);
    }
    let mut out = Field::new(a.width, a.height, a.extent);
    let (w, h, e) = (a.width, a.height, a.extent);
    doodla_core::par::rows_mut(&mut out.data, w, |y, row| {
        let dy = e.y + (y as f64 + 0.5) * e.h / h as f64;
        for (x, v) in row.iter_mut().enumerate() {
            *v = b.sample(e.x + (x as f64 + 0.5) * e.w / w as f64, dy);
        }
    });
    std::borrow::Cow::Owned(out)
}

/// Document position of sample `(x, y)` of a field.
#[inline]
pub fn sample_pos(f: &Field, x: usize, y: usize) -> (f64, f64) {
    (
        f.extent.x + (x as f64 + 0.5) * f.extent.w / f.width as f64,
        f.extent.y + (y as f64 + 0.5) * f.extent.h / f.height as f64,
    )
}

/// Smooth Hermite step from 0 at `e0` to 1 at `e1`.
#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    if e1 == e0 {
        return if x < e0 { 0.0 } else { 1.0 };
    }
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Fast inline floor to `i64` without calling libm `floor` on baseline x86-64.
/// Exact for all finite values with `|x| < 2^52`.
#[inline(always)]
pub fn fast_floor_i64(x: f64) -> i64 {
    let i = x as i64;
    i - i64::from(x < i as f64)
}

/// Fast inline floor to `i32` without calling libm `floorf` on baseline x86-64.
/// Exact for all finite values with `|x| < 2^23`.
#[inline(always)]
pub fn fast_floor_i32(x: f32) -> i32 {
    let i = x as i32;
    i - i32::from(x < i as f32)
}
