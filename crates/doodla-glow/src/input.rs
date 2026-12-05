//! Reading polylines from op arguments.

use doodla_core::op::{Array, Value, check_count};
use doodla_core::{Error, Layer, Result};

/// Most points all the paths of one call may hold.
pub const MAX_POINTS: usize = 4_000_000;

/// Most separate paths one call may hold.
pub const MAX_LINES: usize = 1_000_000;

/// Largest brightness a point may ask for (a third column); more cannot be told apart.
const MAX_LEVEL: f64 = 1e6;

/// One polyline in document units, with an optional brightness per point.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Line {
    /// Points in document units.
    pub pts: Vec<[f64; 2]>,
    /// Brightness per point (a third column), if given.
    pub level: Option<Vec<f32>>,
}

impl Line {
    /// The line in pixel coordinates of `layer`.
    pub fn to_px(&self, layer: &Layer) -> Vec<[f32; 2]> {
        let (ox, oy, d) = (layer.origin.0, layer.origin.1, layer.density);
        self.pts.iter().map(|p| [((p[0] - ox) * d) as f32, ((p[1] - oy) * d) as f32]).collect()
    }

    /// The brightness of point `i` (one when no column was given).
    pub fn level_at(&self, i: usize) -> f32 {
        self.level.as_ref().map_or(1.0, |l| l[i])
    }
}

fn from_rows(rows: &[Vec<f64>], who: &str) -> Result<Line> {
    let cols = rows.first().map_or(2, |r| r.len());
    if !(2..=3).contains(&cols) || rows.iter().any(|r| r.len() != cols) {
        return Err(Error::value(format!(
            "{who}: each point needs 2 or 3 numbers (x, y, then an optional brightness)"
        )));
    }
    if rows.iter().flatten().any(|v| !v.is_finite()) {
        return Err(Error::value(format!("{who}: points must be finite numbers")));
    }
    Ok(Line {
        pts: rows.iter().map(|r| [r[0], r[1]]).collect(),
        level: (cols == 3).then(|| rows.iter().map(|r| r[2].clamp(0.0, MAX_LEVEL) as f32).collect()),
    })
}

fn array_rows(a: &Array) -> Option<Vec<Vec<f64>>> {
    if a.shape.len() != 2 || a.shape[1] == 0 || a.shape[0] > MAX_POINTS {
        return None;
    }
    Some(a.data.chunks_exact(a.shape[1]).map(|r| r.iter().map(|&v| v as f64).collect()).collect())
}

fn number_row(v: &Value) -> Option<Vec<f64>> {
    match v {
        Value::List(items) if !items.is_empty() && items.iter().all(|x| x.as_f64().is_some()) => {
            Some(items.iter().filter_map(Value::as_f64).collect())
        }
        Value::Array(a) if a.shape.len() == 1 => Some(a.data.iter().map(|&x| x as f64).collect()),
        _ => None,
    }
}

fn single(v: &Value, who: &str) -> Result<Option<Line>> {
    match v {
        Value::Points(p) => Ok(Some(Line { pts: p.clone(), level: None })),
        Value::Array(a) => match array_rows(a) {
            Some(rows) => from_rows(&rows, who).map(Some),
            None => Ok(None),
        },
        Value::List(items) => match items.iter().map(number_row).collect::<Option<Vec<_>>>() {
            Some(rows) if !rows.is_empty() => from_rows(&rows, who).map(Some),
            _ => Ok(None),
        },
        _ => Ok(None),
    }
}

fn dict_get<'a>(items: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
    items.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

/// Reads polylines: one `(N, 2)` or `(N, 3)` array or list of points, a list of
/// them, an `(M, N, 2)` array, or letter outlines from `text_paths()` (each contour
/// closed). Lines with fewer than two points are dropped.
pub fn lines(v: &Value, who: &str) -> Result<Vec<Line>> {
    let out = lines_inner(v, who, 0)?;
    let total: usize = out.iter().map(|l| l.pts.len()).sum();
    check_count(who, "points", total, MAX_POINTS)?;
    Ok(out)
}

/// Rough count of the points `v` holds, before anything is read from it.
fn size_of(v: &Value) -> usize {
    match v {
        Value::Points(p) => p.len(),
        Value::Array(a) => a.shape.iter().take(a.shape.len().saturating_sub(1)).product::<usize>().max(1),
        Value::List(items) => items.iter().map(size_of).fold(0usize, usize::saturating_add).max(items.len()),
        Value::Dict(items) => items.iter().map(|(_, v)| size_of(v)).fold(0usize, usize::saturating_add),
        _ => 1,
    }
}

fn lines_inner(v: &Value, who: &str, depth: usize) -> Result<Vec<Line>> {
    check_count(who, "points", size_of(v), MAX_POINTS)?;
    if depth > 16 {
        return Err(Error::type_(format!("{who}: paths are nested too deeply")));
    }
    let bad = || {
        Error::type_(format!(
            "{who} expects an (N, 2) array of x, y points (a third column sets brightness per point), \
             a list of such arrays, a Path, or letter outlines from text_paths()"
        ))
    };
    let mut out = Vec::new();
    if let Some(l) = single(v, who)? {
        out.push(l);
    } else if let Value::Dict(items) = v {
        let glyphs: Vec<&Value> = match (dict_get(items, "glyphs"), dict_get(items, "contours")) {
            (Some(Value::List(g)), _) => g.iter().collect(),
            (_, Some(_)) => vec![v],
            _ => return Err(Error::type_(format!("{who}: a dict must be letter outlines from text_paths()"))),
        };
        for g in glyphs {
            let Value::Dict(gi) = g else { continue };
            let Some(Value::List(contours)) = dict_get(gi, "contours") else { continue };
            for c in contours {
                if let Some(mut l) = single(c, who)? {
                    close(&mut l);
                    out.push(l);
                }
            }
        }
    } else {
        match v {
            Value::Array(a) if a.shape.len() == 3 => {
                let (m, n, c) = (a.shape[0], a.shape[1], a.shape[2]);
                if n < 2 {
                    return Ok(Vec::new());
                }
                check_count(who, "paths", m, MAX_LINES)?;
                for k in 0..m {
                    let chunk = &a.data[k * n * c..(k + 1) * n * c];
                    let rows: Vec<Vec<f64>> =
                        chunk.chunks_exact(c.max(1)).map(|r| r.iter().map(|&x| x as f64).collect()).collect();
                    out.push(from_rows(&rows, who)?);
                }
            }
            Value::List(items) => {
                for it in items {
                    if let Value::List(_) | Value::Dict(_) = it {
                        // Nested lists of lines, and outlines among lines.
                        if single(it, who)?.is_none() {
                            out.extend(lines_inner(it, who, depth + 1)?);
                            continue;
                        }
                    }
                    out.push(single(it, who)?.ok_or_else(bad)?);
                }
            }
            _ => return Err(bad()),
        }
    }
    out.retain(|l| l.pts.len() >= 2);
    check_count(who, "paths", out.len(), MAX_LINES)?;
    Ok(out)
}

/// Closes a line by repeating its first point (if it is not already closed).
pub fn close(l: &mut Line) {
    if let (Some(&f), Some(&e)) = (l.pts.first(), l.pts.last()) {
        if (f[0] - e[0]).abs() + (f[1] - e[1]).abs() > 1e-9 {
            l.pts.push(f);
            if let Some(lv) = &mut l.level {
                let v = lv[0];
                lv.push(v);
            }
        }
    }
}

/// Whether a line ends where it starts.
pub fn is_closed(pts: &[[f32; 2]]) -> bool {
    match (pts.first(), pts.last()) {
        (Some(a), Some(b)) if pts.len() > 2 => (a[0] - b[0]).abs() + (a[1] - b[1]).abs() < 1e-3,
        _ => false,
    }
}

/// Reads a list of colors (names, hex strings, or tuples), or one color.
pub fn colors(v: &Value, who: &str) -> Result<Vec<doodla_core::Color>> {
    use doodla_core::op::to_color;
    match v {
        Value::None => Ok(Vec::new()),
        Value::List(items) if items.iter().all(|x| !matches!(x, Value::Float(_) | Value::Int(_))) => {
            items.iter().map(to_color).collect::<Result<Vec<_>>>().map_err(|e| Error::type_(format!("{who}: {e}")))
        }
        v => Ok(vec![to_color(v).map_err(|e| Error::type_(format!("{who}: {e}")))?]),
    }
}

/// Reads `(x, y, w, h)` in document units; `None` when not given.
pub fn rect(v: &Value, who: &str) -> Result<Option<[f64; 4]>> {
    let nums: Vec<f64> = match v {
        Value::None => return Ok(None),
        Value::List(items) => items.iter().filter_map(Value::as_f64).collect(),
        Value::Array(a) => a.data.iter().map(|&x| x as f64).collect(),
        v => return Err(Error::type_(format!("{who} expects (x, y, width, height), got {}", v.type_name()))),
    };
    match nums.as_slice() {
        [x, y, w, h] if *w > 0.0 && *h > 0.0 => Ok(Some([*x, *y, *w, *h])),
        _ => Err(Error::value(format!("{who} expects (x, y, width, height) with a positive size"))),
    }
}

/// A rectangle in pixels of `layer`: the given one, or the whole document `canvas`
/// (never the layer itself, which in a region render is only part of the document).
pub fn rect_px(r: Option<[f64; 4]>, canvas: doodla_core::Rect, layer: &Layer) -> [f64; 4] {
    let [x, y, w, h] = r.unwrap_or([canvas.x, canvas.y, canvas.w, canvas.h]);
    let d = layer.density;
    [(x - layer.origin.0) * d, (y - layer.origin.1) * d, w * d, h * d]
}

/// The document pixel index of `layer`'s first pixel, per axis.
pub fn origin_px(layer: &Layer) -> [f64; 2] {
    [(layer.origin.0 * layer.density).round(), (layer.origin.1 * layer.density).round()]
}

#[cfg(test)]
mod tests {
    use super::*;

    fn arr(rows: &[[f32; 2]]) -> Value {
        Value::Array(Array { shape: vec![rows.len(), 2], data: rows.iter().flatten().cloned().collect() })
    }

    #[test]
    fn reads_one_or_many_lines() {
        let one = lines(&arr(&[[0.0, 0.0], [1.0, 1.0]]), "t").unwrap();
        assert_eq!(one.len(), 1);
        let many =
            lines(&Value::List(vec![arr(&[[0.0, 0.0], [1.0, 1.0]]), arr(&[[2.0, 2.0], [3.0, 3.0]])]), "t").unwrap();
        assert_eq!(many.len(), 2);
        let tuples = Value::List(vec![
            Value::List(vec![Value::Float(0.0), Value::Float(1.0)]),
            Value::List(vec![Value::Float(2.0), Value::Float(3.0)]),
        ]);
        assert_eq!(lines(&tuples, "t").unwrap()[0].pts, vec![[0.0, 1.0], [2.0, 3.0]]);
    }

    #[test]
    fn a_third_column_is_brightness() {
        let v = Value::Array(Array { shape: vec![2, 3], data: vec![0.0, 0.0, 0.5, 1.0, 0.0, 2.0] });
        let l = &lines(&v, "t").unwrap()[0];
        assert_eq!(l.level, Some(vec![0.5, 2.0]));
    }

    #[test]
    fn outlines_are_closed() {
        let contour = arr(&[[0.0, 0.0], [1.0, 0.0], [1.0, 1.0]]);
        let glyph = Value::Dict(vec![("contours".into(), Value::List(vec![contour]))]);
        let v = Value::Dict(vec![("glyphs".into(), Value::List(vec![glyph]))]);
        let l = lines(&v, "t").unwrap();
        assert_eq!(l[0].pts.len(), 4);
        assert_eq!(l[0].pts[3], [0.0, 0.0]);
    }
}
