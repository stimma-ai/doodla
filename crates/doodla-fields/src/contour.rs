//! Contour lines of a field (marching squares), stitched into clean polylines.
//! This is the basis of topographic drawings.

use crate::util::{Line, dict, lines_value, parse_numbers};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Field, Result};
use std::collections::HashMap;

/// Contours.
pub const CONTOURS: OpSpec = OpSpec {
    name: "field_contours",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Contour lines where the field crosses given levels, as clean polylines in document units: a list of {'level': v, 'lines': [(n, 2) arrays]}. Closed loops repeat their first point at the end.",
    params: &[
        ParamSpec::field("field").required().doc("The input field."),
        ParamSpec::new("levels", ParamKind::Any, DefaultValue::Int(10))
            .doc("How many evenly spaced levels between the field's min and max, or a list of exact levels."),
        ParamSpec::length("min_length", 0.0)
            .range(0.0, 1e9)
            .doc("Drop lines shorter than this, in document units (removes specks)."),
    ],
    run: contours_op,
};

fn contours_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let f = p.field("field").cloned().ok_or_else(|| Error::type_("pass field=<Field>"))?;
    let (lo, hi) = f.min_max();
    let levels: Vec<f64> = match p.get("levels") {
        Value::Int(n) => {
            let n = (*n).max(1) as usize;
            (0..n).map(|k| lo as f64 + (hi - lo) as f64 * (k + 1) as f64 / (n + 1) as f64).collect()
        }
        v => parse_numbers(v, "field_contours: levels")?,
    };
    let min_len = p.f("min_length");
    let per: Vec<Vec<Line>> = doodla_core::par::map(levels.len(), |k| {
        contour(&f, levels[k] as f32).into_iter().filter(|l| min_len <= 0.0 || length(l) >= min_len).collect()
    });
    Ok(Value::List(
        levels
            .iter()
            .zip(per)
            .map(|(lv, lines)| dict(vec![("level", Value::Float(*lv)), ("lines", lines_value(&lines))]))
            .collect(),
    ))
}

fn length(l: &Line) -> f64 {
    l.windows(2).map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt()).sum()
}

/// Contour polylines of `f` at `level`, in document units.
pub fn contour(f: &Field, level: f32) -> Vec<Line> {
    let (w, h) = (f.width, f.height);
    if w < 2 || h < 2 {
        return Vec::new();
    }
    let v = |i: usize, j: usize| f.data[j * w + i];
    // Edge ids: horizontal edge from sample (i, j) to (i+1, j) is 2k, vertical from
    // (i, j) to (i, j+1) is 2k+1, with k = j * w + i.
    let hz = |i: usize, j: usize| 2 * (j * w + i) as u64;
    let vt = |i: usize, j: usize| 2 * (j * w + i) as u64 + 1;
    // Segments per row band, in parallel; each is a pair of edge ids.
    let rows: Vec<Vec<(u64, u64)>> = doodla_core::par::map(h - 1, |j| {
        let mut segs = Vec::new();
        for i in 0..w - 1 {
            let (a, b, c, d) = (v(i, j), v(i + 1, j), v(i + 1, j + 1), v(i, j + 1));
            let case =
                (a >= level) as u8 | ((b >= level) as u8) << 1 | ((c >= level) as u8) << 2 | ((d >= level) as u8) << 3;
            let (top, right, bottom, left) = (hz(i, j), vt(i + 1, j), hz(i, j + 1), vt(i, j));
            match case {
                0 | 15 => {}
                1 | 14 => segs.push((left, top)),
                2 | 13 => segs.push((top, right)),
                3 | 12 => segs.push((left, right)),
                4 | 11 => segs.push((right, bottom)),
                6 | 9 => segs.push((top, bottom)),
                7 | 8 => segs.push((left, bottom)),
                5 | 10 => {
                    let center = (a + b + c + d) * 0.25 >= level;
                    // Corners a and c share a side; join them through the middle when the
                    // center agrees with them.
                    if (case == 5) == center {
                        segs.push((left, bottom));
                        segs.push((top, right));
                    } else {
                        segs.push((left, top));
                        segs.push((right, bottom));
                    }
                }
                _ => {}
            }
        }
        segs
    });
    let segs: Vec<(u64, u64)> = rows.concat();
    if segs.is_empty() {
        return Vec::new();
    }
    let mut at: HashMap<u64, [u32; 2]> = HashMap::with_capacity(segs.len() * 2);
    for (s, &(e1, e2)) in segs.iter().enumerate() {
        for e in [e1, e2] {
            let slot = at.entry(e).or_insert([u32::MAX; 2]);
            if slot[0] == u32::MAX {
                slot[0] = s as u32;
            } else {
                slot[1] = s as u32;
            }
        }
    }
    let point = |e: u64| -> [f64; 2] {
        let k = (e / 2) as usize;
        let (i, j) = (k % w, k / w);
        let (i2, j2) = if e.is_multiple_of(2) { (i + 1, j) } else { (i, j + 1) };
        let (va, vb) = (v(i, j), v(i2, j2));
        let t = if (vb - va).abs() > 1e-20 { ((level - va) / (vb - va)).clamp(0.0, 1.0) as f64 } else { 0.5 };
        let (ax, ay) = crate::util::sample_pos(f, i, j);
        let (bx, by) = crate::util::sample_pos(f, i2, j2);
        [ax + (bx - ax) * t, ay + (by - ay) * t]
    };
    let mut used = vec![false; segs.len()];
    let mut lines = Vec::new();
    // Walks from segment s leaving through edge `from`'s other end.
    let walk = |start: usize, start_edge: u64, used: &mut Vec<bool>| -> (Vec<u64>, bool) {
        let mut edges = vec![start_edge];
        let mut s = start;
        let mut e = start_edge;
        loop {
            used[s] = true;
            let (a, b) = segs[s];
            let next_e = if a == e { b } else { a };
            edges.push(next_e);
            let slot = at[&next_e];
            let ns = if slot[0] as usize == s { slot[1] } else { slot[0] };
            if ns == u32::MAX {
                return (edges, false);
            }
            if used[ns as usize] {
                return (edges, next_e == start_edge);
            }
            s = ns as usize;
            e = next_e;
        }
    };
    // Open lines first: start from edges used by only one segment.
    let mut starts: Vec<(u64, u32)> = at.iter().filter(|(_, s)| s[1] == u32::MAX).map(|(e, s)| (*e, s[0])).collect();
    starts.sort_unstable();
    for (e, s) in starts {
        if !used[s as usize] {
            let (edges, _) = walk(s as usize, e, &mut used);
            lines.push(edges.iter().map(|&e| point(e)).collect::<Line>());
        }
    }
    for s in 0..segs.len() {
        if !used[s] {
            let (edges, _) = walk(s, segs[s].0, &mut used);
            lines.push(edges.iter().map(|&e| point(e)).collect::<Line>());
        }
    }
    lines
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Rect;

    #[test]
    fn circle_contour_is_one_closed_loop() {
        let n = 64;
        let mut f = Field::new(n, n, Rect::new(0.0, 0.0, 64.0, 64.0));
        for j in 0..n {
            for i in 0..n {
                let (x, y) = (i as f32 + 0.5 - 32.0, j as f32 + 0.5 - 32.0);
                f.data[j * n + i] = (x * x + y * y).sqrt();
            }
        }
        let ls = contour(&f, 20.0);
        assert_eq!(ls.len(), 1);
        let l = &ls[0];
        assert_eq!(l.first(), l.last());
        for p in l {
            let r = ((p[0] - 32.0).powi(2) + (p[1] - 32.0).powi(2)).sqrt();
            assert!((r - 20.0).abs() < 0.1, "{r}");
        }
        // A level crossing the border gives open lines.
        let open = contour(&f, 40.0);
        assert!(!open.is_empty() && open.iter().all(|l| l.first() != l.last()));
    }
}
