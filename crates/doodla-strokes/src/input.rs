//! Reading stroke paths, per-point values and shapes from op arguments.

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
    let mut s = StrokeIn { pts: rows.iter().map(|r| [r[0], r[1]]).collect(), ..Default::default() };
    let col = |c: usize| -> Option<Vec<f32>> {
        (cols > c).then(|| rows.iter().map(|r| (r[c] as f32).clamp(0.0, 1.0)).collect())
    };
    s.pressure = col(2);
    s.tilt = col(3);
    s.speed = col(4);
    if s.pts.iter().any(|p| !p[0].is_finite() || !p[1].is_finite()) {
        return Err(Error::value(format!("{who}: points must be finite numbers")));
    }
    Ok(s)
}

fn array_rows(a: &Array) -> Option<Vec<Vec<f64>>> {
    if a.shape.len() != 2 {
        return None;
    }
    let c = a.shape[1];
    Some(a.data.chunks_exact(c.max(1)).map(|r| r.iter().map(|&v| v as f64).collect()).collect())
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

/// One stroke from a value that holds exactly one polyline.
fn single(v: &Value, who: &str) -> Result<Option<StrokeIn>> {
    match v {
        Value::Points(p) => Ok(Some(StrokeIn { pts: p.clone(), ..Default::default() })),
        Value::Array(a) => match array_rows(a) {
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

/// Reads `points`: one polyline ((N, 2..5) array, list of tuples) or several (a list of
/// those, or an (M, N, C) array).
pub fn strokes(v: &Value, who: &str) -> Result<Vec<StrokeIn>> {
    if let Some(s) = single(v, who)? {
        return Ok(vec![s]);
    }
    let bad = || {
        Error::type_(format!(
            "{who} expects an (N, 2) array of x, y points (optionally with pressure, tilt and speed \
             columns), or a list of such arrays"
        ))
    };
    if let Some(contours) = outline_contours(v, who)? {
        return Ok(contours);
    }
    match v {
        Value::Array(a) if a.shape.len() == 3 => {
            let (m, n, c) = (a.shape[0], a.shape[1], a.shape[2]);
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
                match single(it, who)? {
                    Some(s) => out.push(s),
                    None => return Err(bad()),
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
    let clamp = |r: Vec<f64>| r.into_iter().map(|x| (x as f32).clamp(0.0, 1.0)).collect::<Vec<f32>>();
    match v {
        Value::None => Ok(PerPoint::Const(default)),
        _ => {
            if let Some(row) = number_row(v) {
                return Ok(PerPoint::Lists(vec![clamp(row)]));
            }
            if let Value::List(items) = v {
                let mut out = Vec::new();
                for it in items {
                    out.push(clamp(
                        number_row(it)
                            .ok_or_else(|| Error::type_(format!("{who} expects a number or one value per point")))?,
                    ));
                }
                return Ok(PerPoint::Lists(out));
            }
            Err(Error::type_(format!("{who} expects a number 0..1 or one value per point, got {}", v.type_name())))
        }
    }
}

/// Reads closed shapes: one polygon ((N, 2) points) or a list of polygons (holes by
/// the even-odd rule).
pub fn shapes(v: &Value, who: &str) -> Result<Vec<Vec<[f64; 2]>>> {
    let strokes = strokes(v, who)?;
    let out: Vec<Vec<[f64; 2]>> = strokes.into_iter().map(|s| s.pts).filter(|p| p.len() >= 3).collect();
    if out.is_empty() {
        return Err(Error::value(format!("{who} needs a closed shape of at least 3 points")));
    }
    Ok(out)
}

/// Builds an (N, 3) array of x, y, pressure.
pub fn to_array(pts: &[[f64; 3]]) -> Value {
    Value::Array(Array { shape: vec![pts.len(), 3], data: pts.iter().flat_map(|p| p.map(|v| v as f32)).collect() })
}
