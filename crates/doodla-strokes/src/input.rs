//! Reading stroke paths, per-point values and shapes from op arguments.
//!
//! Accepts polylines (`(N, 2..5)` arrays or lists of tuples), lists of polylines,
//! letter outlines from `text_paths()`, and SVG path strings (including `dd.Path`
//! objects normalized in Python).

use doodla_core::op::{Array, Value};
use doodla_core::{Error, Result};

/// One stroke as given: points in document units plus optional per-point columns.
#[derive(Clone, Debug, Default)]
pub struct StrokeIn {
    /// Positions in document units.
    pub pts: Vec<[f64; 2]>,
    /// Pressure per point, 0..1.
    pub pressure: Option<Vec<f32>>,
    /// Tilt per point, 0 (upright) to 1 (flat on its side).
    pub tilt: Option<Vec<f32>>,
    /// Speed per point, 0 (slow) to 1 (fast).
    pub speed: Option<Vec<f32>>,
}

fn from_rows(rows: &[Vec<f64>], who: &str) -> Result<StrokeIn> {
    let cols = rows.first().map(|r| r.len()).unwrap_or(2);
    if !(2..=5).contains(&cols) || rows.iter().any(|r| r.len() != cols) {
        return Err(Error::value(format!(
            "{who}: each point needs 2 to 5 numbers (x, y, then optional pressure, tilt, speed)"
        )));
    }
    if rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::value(format!("{who}: points must be finite numbers (found NaN or infinity)")));
    }
    let mut s = StrokeIn { pts: rows.iter().map(|r| [r[0], r[1]]).collect(), ..Default::default() };
    let col = |c: usize| -> Option<Vec<f32>> {
        (cols > c).then(|| rows.iter().map(|r| (r[c] as f32).clamp(0.0, 1.0)).collect())
    };
    s.pressure = col(2);
    s.tilt = col(3);
    s.speed = col(4);
    Ok(s)
}

fn array_rows(a: &Array, who: &str) -> Result<Option<Vec<Vec<f64>>>> {
    if a.shape.len() != 2 {
        return Ok(None);
    }
    let c = a.shape[1];
    if a.shape[0] > 0 && !(2..=5).contains(&c) {
        return Err(Error::value(format!(
            "{who}: each point needs 2 to 5 numbers (x, y, then optional pressure, tilt, speed); got an array of \
             shape ({}, {c})",
            a.shape[0]
        )));
    }
    Ok(Some(a.data.chunks_exact(c.max(1)).map(|r| r.iter().map(|&v| v as f64).collect()).collect()))
}

fn is_number(v: &Value) -> bool {
    matches!(v, Value::Float(_) | Value::Int(_))
}

/// A list of numbers, if `v` is one.
fn number_row(v: &Value) -> Option<Vec<f64>> {
    match v {
        Value::List(items) if !items.is_empty() && items.iter().all(is_number) => {
            Some(items.iter().filter_map(|x| x.as_f64()).collect())
        }
        Value::Array(a) if a.shape.len() == 1 => Some(a.data.iter().map(|&x| x as f64).collect()),
        _ => None,
    }
}

/// Parses an SVG path string into one polyline per subpath, flattened within `tol`
/// document units.
fn svg_strokes(s: &str, tol: f64, who: &str) -> Result<Vec<StrokeIn>> {
    let path = kurbo::BezPath::from_svg(s).map_err(|e| {
        Error::type_(format!(
            "{who} expects an (N, 2) array of points, a Path, or an SVG path string (could not parse SVG path: {e})"
        ))
    })?;
    let mut out: Vec<StrokeIn> = Vec::new();
    let mut cur: Vec<[f64; 2]> = Vec::new();
    let mut start: Option<[f64; 2]> = None;
    let finish = |cur: &mut Vec<[f64; 2]>, out: &mut Vec<StrokeIn>| {
        if !cur.is_empty() {
            out.push(StrokeIn { pts: std::mem::take(cur), ..Default::default() });
        }
    };
    kurbo::flatten(path.elements().iter().copied(), tol.max(1e-4), |el| match el {
        kurbo::PathEl::MoveTo(p) => {
            finish(&mut cur, &mut out);
            let q = [p.x, p.y];
            cur.push(q);
            start = Some(q);
        }
        kurbo::PathEl::LineTo(p) => {
            let q = [p.x, p.y];
            if cur.last() != Some(&q) {
                cur.push(q);
            }
        }
        kurbo::PathEl::ClosePath => {
            if let Some(s0) = start {
                if cur.len() >= 2 && cur.last() != Some(&s0) {
                    cur.push(s0);
                }
            }
            finish(&mut cur, &mut out);
            start = None;
        }
        _ => {}
    });
    finish(&mut cur, &mut out);
    Ok(out)
}

/// One stroke from a value that holds exactly one polyline.
fn single(v: &Value, who: &str) -> Result<Option<StrokeIn>> {
    match v {
        Value::Points(p) => Ok(Some(StrokeIn { pts: p.clone(), ..Default::default() })),
        Value::Array(a) => match array_rows(a, who)? {
            Some(rows) => from_rows(&rows, who).map(Some),
            None => Ok(None),
        },
        Value::List(items) => {
            let rows: Option<Vec<Vec<f64>>> = items.iter().map(number_row).collect();
            match rows {
                Some(rows) if !rows.is_empty() => from_rows(&rows, who).map(Some),
                _ => Ok(None),
            }
        }
        _ => Ok(None),
    }
}

/// Reads `points` with default curve-flattening tolerance (0.1 document units).
pub fn strokes(v: &Value, who: &str) -> Result<Vec<StrokeIn>> {
    strokes_with_tol(v, 0.1, who)
}

/// Reads `points`: one polyline (`(N, 2..5)` array, list of tuples), an SVG path string,
/// letter outlines from `text_paths()`, or several (a list of any of those, or an
/// `(M, N, C)` array). Curves in SVG paths are flattened within `tol` document units.
pub fn strokes_with_tol(v: &Value, tol: f64, who: &str) -> Result<Vec<StrokeIn>> {
    if let Value::Str(s) = v {
        return svg_strokes(s, tol, who);
    }
    if let Some(s) = single(v, who)? {
        return Ok(vec![s]);
    }
    let bad = || {
        Error::type_(format!(
            "{who} expects an (N, 2) array of x, y points (optionally with pressure, tilt and speed \
             columns), a Path, an SVG path string, or a list of those"
        ))
    };
    if let Some(contours) = outline_contours(v, who)? {
        return Ok(contours);
    }
    match v {
        Value::Array(a) if a.shape.len() == 3 => {
            let (m, n, c) = (a.shape[0], a.shape[1], a.shape[2]);
            if m * n > 0 && !(2..=5).contains(&c) {
                return Err(Error::value(format!(
                    "{who}: each point needs 2 to 5 numbers (x, y, then optional pressure, tilt, speed); got an \
                     array of shape ({m}, {n}, {c})"
                )));
            }
            let mut out = Vec::with_capacity(m);
            for k in 0..m {
                let chunk = &a.data[k * n * c..(k + 1) * n * c];
                let rows: Vec<Vec<f64>> =
                    chunk.chunks_exact(c.max(1)).map(|r| r.iter().map(|&x| x as f64).collect()).collect();
                out.push(from_rows(&rows, who)?);
            }
            Ok(out)
        }
        Value::List(items) => {
            let mut out = Vec::with_capacity(items.len());
            for it in items {
                if let Value::Str(s) = it {
                    out.extend(svg_strokes(s, tol, who)?);
                } else if let Some(s) = single(it, who)? {
                    out.push(s);
                } else if let Some(cs) = outline_contours(it, who)? {
                    out.extend(cs);
                } else {
                    return Err(bad());
                }
            }
            Ok(out)
        }
        _ => Err(bad()),
    }
}

fn dict_get<'a>(items: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
    items.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// Contours of letter outlines (the dict `text_paths` returns, or one glyph of it),
/// each closed, as strokes.
fn outline_contours(v: &Value, who: &str) -> Result<Option<Vec<StrokeIn>>> {
    let Value::Dict(items) = v else { return Ok(None) };
    let glyphs: Vec<&Value> = match (dict_get(items, "glyphs"), dict_get(items, "contours")) {
        (Some(Value::List(g)), _) => g.iter().collect(),
        (_, Some(_)) => vec![v],
        _ => return Err(Error::type_(format!("{who}: a dict must be letter outlines from text_paths()"))),
    };
    let mut out = Vec::new();
    for g in glyphs {
        let Value::Dict(gi) = g else { continue };
        let Some(Value::List(contours)) = dict_get(gi, "contours") else { continue };
        for c in contours {
            if let Some(mut s) = single(c, who)? {
                if s.pts.len() > 2 && s.pts.first() != s.pts.last() {
                    let first = s.pts[0];
                    s.pts.push(first);
                    for col in [&mut s.pressure, &mut s.tilt, &mut s.speed].into_iter().flatten() {
                        let f = col[0];
                        col.push(f);
                    }
                }
                out.push(s);
            }
        }
    }
    Ok(Some(out))
}

/// Per-point values for each stroke, or one constant.
#[derive(Clone, Debug)]
pub enum PerPoint {
    /// The same value everywhere.
    Const(f32),
    /// One list of values per stroke.
    Lists(Vec<Vec<f32>>),
}

impl PerPoint {
    /// The constant, or 1 for per-point values.
    pub fn level(&self) -> f32 {
        match self {
            PerPoint::Const(c) => *c,
            PerPoint::Lists(_) => 1.0,
        }
    }

    /// Checks that per-point values match the strokes: one list per stroke and one value
    /// per point.
    pub fn check(&self, strokes: &[StrokeIn], who: &str) -> Result<()> {
        let PerPoint::Lists(l) = self else { return Ok(()) };
        if l.len() != strokes.len() {
            return Err(Error::value(format!(
                "{who}: give one list of values per stroke ({} strokes, got {} lists)",
                strokes.len(),
                l.len()
            )));
        }
        for (i, (vals, s)) in l.iter().zip(strokes).enumerate() {
            if vals.len() != s.pts.len() {
                return Err(Error::value(format!(
                    "{who}: give one value per point (stroke {i} has {} points, got {} values)",
                    s.pts.len(),
                    vals.len()
                )));
            }
        }
        Ok(())
    }

    /// The per-point list for stroke `i`, when given.
    pub fn list(&self, i: usize) -> Option<&[f32]> {
        match self {
            PerPoint::Const(_) => None,
            PerPoint::Lists(l) => l.get(i).map(|v| v.as_slice()),
        }
    }
}

/// Reads a number or per-point values (an array per stroke) clamped to 0..1.
pub fn per_point(v: &Value, who: &str, default: f32) -> Result<PerPoint> {
    if let Some(x) = v.as_f64() {
        if !(0.0..=1.0).contains(&x) {
            return Err(Error::value(format!("{who} must be between 0 and 1, got {x}")));
        }
        return Ok(PerPoint::Const(x as f32));
    }
    let clamp = |r: Vec<f64>| -> Result<Vec<f32>> {
        if r.is_empty() {
            return Err(Error::value(format!("{who}: give one value per point, got an empty list")));
        }
        if r.iter().any(|x| !x.is_finite()) {
            return Err(Error::value(format!("{who}: values must be finite numbers (found NaN or infinity)")));
        }
        Ok(r.into_iter().map(|x| (x as f32).clamp(0.0, 1.0)).collect())
    };
    match v {
        Value::None => Ok(PerPoint::Const(default)),
        _ => {
            if let Some(row) = number_row(v) {
                return Ok(PerPoint::Lists(vec![clamp(row)?]));
            }
            if let Value::List(items) = v {
                let mut out = Vec::new();
                for it in items {
                    out.push(clamp(
                        number_row(it)
                            .ok_or_else(|| Error::type_(format!("{who} expects a number or one value per point")))?,
                    )?);
                }
                return Ok(PerPoint::Lists(out));
            }
            Err(Error::type_(format!(
                "{who} expects a number 0..1, 'direction', or one value per point, got {}",
                v.type_name()
            )))
        }
    }
}

/// Reads closed shapes with default curve-flattening tolerance.
pub fn shapes(v: &Value, who: &str) -> Result<Vec<Vec<[f64; 2]>>> {
    shapes_with_tol(v, 0.1, who)
}

/// Reads closed shapes: one polygon (`(N, 2)` points), a Path or SVG path string, or a
/// list of polygons (holes by the even-odd rule).
pub fn shapes_with_tol(v: &Value, tol: f64, who: &str) -> Result<Vec<Vec<[f64; 2]>>> {
    let strokes = strokes_with_tol(v, tol, who)?;
    let out: Vec<Vec<[f64; 2]>> = strokes
        .into_iter()
        .map(|mut s| {
            if s.pts.len() >= 4 && s.pts.first() == s.pts.last() {
                s.pts.pop();
            }
            s.pts
        })
        .filter(|p| p.len() >= 3)
        .collect();
    if out.is_empty() {
        return Err(Error::value(format!("{who} needs a closed shape of at least 3 points")));
    }
    Ok(out)
}

/// Builds an (N, 3) array of x, y, pressure.
pub fn to_array(pts: &[[f64; 3]]) -> Value {
    Value::Array(Array { shape: vec![pts.len(), 3], data: pts.iter().flat_map(|p| p.map(|v| v as f32)).collect() })
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parses_svg_path_curves_and_subpaths() {
        let s = Value::Str("M 0 0 C 10 20 30 20 40 0 M 10 10 L 30 10 L 30 30 Z".into());
        let st = strokes_with_tol(&s, 0.25, "points").unwrap();
        assert_eq!(st.len(), 2);
        assert!(st[0].pts.len() > 4);
        assert_eq!(st[1].pts.first(), st[1].pts.last());
        let sh = shapes_with_tol(&Value::Str("M 0 0 L 20 0 L 20 20 L 0 20 Z".into()), 0.25, "shape").unwrap();
        assert_eq!(sh.len(), 1);
        assert_eq!(sh[0].len(), 4);
    }

    #[test]
    fn rejects_invalid_svg_string_as_type_error() {
        let err = strokes(&Value::Str("not points".into()), "points").unwrap_err();
        assert!(err.message.contains("points"));
    }
}
