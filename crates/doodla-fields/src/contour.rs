//! Contour lines of a field (marching squares), stitched into clean polylines.
//! This is the basis of topographic drawings.

use crate::util::{Line, dict, lines_value, parse_numbers};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Field, Result};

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

const TILE: usize = 16;

struct TileGrid {
    tw: usize,
    th: usize,
    bounds: Vec<(f32, f32)>,
    lo: f32,
    hi: f32,
}

impl TileGrid {
    fn build(f: &Field) -> Self {
        let (w, h) = (f.width, f.height);
        if w < 2 || h < 2 {
            let (lo, hi) = f.min_max();
            return Self { tw: 0, th: 0, bounds: Vec::new(), lo, hi };
        }
        let tw = (w - 1).div_ceil(TILE);
        let th = (h - 1).div_ceil(TILE);
        let rows: Vec<Vec<(f32, f32)>> = doodla_core::par::map(th, |ty| {
            let j0 = ty * TILE;
            let j1 = ((ty + 1) * TILE).min(h - 1);
            let mut row = vec![(f32::INFINITY, f32::NEG_INFINITY); tw];
            for j in j0..=j1 {
                let slice = &f.data[j * w..j * w + w];
                for tx in 0..tw {
                    let i0 = tx * TILE;
                    let i1 = ((tx + 1) * TILE).min(w - 1);
                    let (mut mn, mut mx) = row[tx];
                    for &val in &slice[i0..=i1] {
                        if val < mn {
                            mn = val;
                        }
                        if val > mx {
                            mx = val;
                        }
                    }
                    row[tx] = (mn, mx);
                }
            }
            row
        });
        let mut bounds = Vec::with_capacity(tw * th);
        let (mut lo, mut hi) = (f32::INFINITY, f32::NEG_INFINITY);
        for row in rows {
            for &(mn, mx) in &row {
                if mn < lo {
                    lo = mn;
                }
                if mx > hi {
                    hi = mx;
                }
            }
            bounds.extend_from_slice(&row);
        }
        Self { tw, th, bounds, lo, hi }
    }
}

/// Fast power-of-two linear-probing table mapping edge id -> up to 2 incident segment indices.
struct EdgeMap {
    keys: Vec<u64>,
    vals: Vec<[u32; 2]>,
    mask: usize,
}

impl EdgeMap {
    fn with_capacity(entries: usize) -> Self {
        let cap = (entries * 2).next_power_of_two().max(16);
        Self { keys: vec![u64::MAX; cap], vals: vec![[u32::MAX; 2]; cap], mask: cap - 1 }
    }

    #[inline]
    fn hash(&self, k: u64) -> usize {
        let h = k.wrapping_mul(0x9e37_79b9_7f4a_7c15);
        ((h ^ (h >> 32)) as usize) & self.mask
    }

    #[inline]
    fn insert(&mut self, key: u64, seg: u32) {
        let mut i = self.hash(key);
        loop {
            let k = self.keys[i];
            if k == key {
                self.vals[i][1] = seg;
                return;
            }
            if k == u64::MAX {
                self.keys[i] = key;
                self.vals[i][0] = seg;
                return;
            }
            i = (i + 1) & self.mask;
        }
    }

    #[inline]
    fn get(&self, key: u64) -> [u32; 2] {
        let mut i = self.hash(key);
        loop {
            let k = self.keys[i];
            if k == key {
                return self.vals[i];
            }
            i = (i + 1) & self.mask;
        }
    }
}

fn contours_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let f = p.field("field").cloned().ok_or_else(|| Error::type_("pass field=<Field>"))?;
    let tiles = TileGrid::build(&f);
    let levels: Vec<f64> = match p.get("levels") {
        Value::Int(n) => {
            let n = (*n).max(1) as usize;
            (0..n).map(|k| tiles.lo as f64 + (tiles.hi - tiles.lo) as f64 * (k + 1) as f64 / (n + 1) as f64).collect()
        }
        v => parse_numbers(v, "field_contours: levels")?,
    };
    let min_len = p.f("min_length");
    let per: Vec<Vec<Line>> = if levels.len() <= 2 {
        levels
            .iter()
            .map(|&lv| {
                contour_with_tiles(&f, &tiles, lv as f32, true)
                    .into_iter()
                    .filter(|l| min_len <= 0.0 || length(l) >= min_len)
                    .collect()
            })
            .collect()
    } else {
        doodla_core::par::map(levels.len(), |k| {
            contour_with_tiles(&f, &tiles, levels[k] as f32, false)
                .into_iter()
                .filter(|l| min_len <= 0.0 || length(l) >= min_len)
                .collect()
        })
    };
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

#[inline]
fn extract_tile(
    f: &Field,
    w: usize,
    i0: usize,
    i1: usize,
    j0: usize,
    j1: usize,
    level: f32,
    segs: &mut Vec<(u64, u64)>,
) {
    let data = &f.data;
    for j in j0..j1 {
        let row0 = j * w;
        let row1 = row0 + w;
        for i in i0..i1 {
            let a = data[row0 + i];
            let b = data[row0 + i + 1];
            let c = data[row1 + i + 1];
            let d = data[row1 + i];
            let case =
                (a >= level) as u8 | ((b >= level) as u8) << 1 | ((c >= level) as u8) << 2 | ((d >= level) as u8) << 3;
            if case == 0 || case == 15 {
                continue;
            }
            let k0 = (row0 + i) as u64;
            let top = 2 * k0;
            let left = top + 1;
            let right = top + 3;
            let bottom = 2 * (row1 + i) as u64;
            match case {
                1 | 14 => segs.push((left, top)),
                2 | 13 => segs.push((top, right)),
                3 | 12 => segs.push((left, right)),
                4 | 11 => segs.push((right, bottom)),
                6 | 9 => segs.push((top, bottom)),
                7 | 8 => segs.push((left, bottom)),
                5 | 10 => {
                    // The bilinear surface's saddle value decides which corners connect.
                    let den = a + c - b - d;
                    let saddle = if den.abs() > 1e-20 { (a * c - b * d) / den } else { (a + b + c + d) * 0.25 };
                    let center = saddle >= level;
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
    }
}

/// Contour polylines of `f` at `level`, in document units.
pub fn contour(f: &Field, level: f32) -> Vec<Line> {
    let tiles = TileGrid::build(f);
    contour_with_tiles(f, &tiles, level, true)
}

fn contour_with_tiles(f: &Field, tiles: &TileGrid, level: f32, parallel_tiles: bool) -> Vec<Line> {
    let (w, h) = (f.width, f.height);
    if w < 2 || h < 2 || level < tiles.lo || level > tiles.hi {
        return Vec::new();
    }
    let segs: Vec<(u64, u64)> = if parallel_tiles {
        let rows: Vec<Vec<(u64, u64)>> = doodla_core::par::map(tiles.th, |ty| {
            let j0 = ty * TILE;
            let j1 = ((ty + 1) * TILE).min(h - 1);
            let mut local = Vec::new();
            let base = ty * tiles.tw;
            for tx in 0..tiles.tw {
                let (mn, mx) = tiles.bounds[base + tx];
                if level < mn || level > mx {
                    continue;
                }
                let i0 = tx * TILE;
                let i1 = ((tx + 1) * TILE).min(w - 1);
                extract_tile(f, w, i0, i1, j0, j1, level, &mut local);
            }
            local
        });
        let total: usize = rows.iter().map(|r| r.len()).sum();
        let mut all = Vec::with_capacity(total);
        for r in rows {
            all.extend_from_slice(&r);
        }
        all
    } else {
        let mut all = Vec::new();
        for ty in 0..tiles.th {
            let j0 = ty * TILE;
            let j1 = ((ty + 1) * TILE).min(h - 1);
            let base = ty * tiles.tw;
            for tx in 0..tiles.tw {
                let (mn, mx) = tiles.bounds[base + tx];
                if level < mn || level > mx {
                    continue;
                }
                let i0 = tx * TILE;
                let i1 = ((tx + 1) * TILE).min(w - 1);
                extract_tile(f, w, i0, i1, j0, j1, level, &mut all);
            }
        }
        all
    };
    if segs.is_empty() {
        return Vec::new();
    }
    let mut at = EdgeMap::with_capacity(segs.len() * 2);
    for (s, &(e1, e2)) in segs.iter().enumerate() {
        at.insert(e1, s as u32);
        at.insert(e2, s as u32);
    }
    let ex = f.extent.x;
    let ey = f.extent.y;
    let dx_px = f.extent.w / w as f64;
    let dy_px = f.extent.h / h as f64;
    let data = &f.data;
    let point = |e: u64| -> [f64; 2] {
        let k = (e >> 1) as usize;
        let i = k % w;
        let j = k / w;
        let horiz = (e & 1) == 0;
        let k2 = if horiz { k + 1 } else { k + w };
        let va = data[k];
        let vb = data[k2];
        let t = if (vb - va).abs() > 1e-20 { ((level - va) / (vb - va)).clamp(0.0, 1.0) as f64 } else { 0.5 };
        if horiz {
            [ex + (i as f64 + 0.5 + t) * dx_px, ey + (j as f64 + 0.5) * dy_px]
        } else {
            [ex + (i as f64 + 0.5) * dx_px, ey + (j as f64 + 0.5 + t) * dy_px]
        }
    };
    let mut used = vec![false; segs.len()];
    let mut lines = Vec::new();
    // Walks from segment s leaving through edge `from`'s other end.
    let walk = |start: usize, start_edge: u64, used: &mut [bool]| -> Line {
        let mut pts = Vec::with_capacity(32);
        pts.push(point(start_edge));
        let mut s = start;
        let mut e = start_edge;
        loop {
            used[s] = true;
            let (a, b) = segs[s];
            let next_e = if a == e { b } else { a };
            pts.push(point(next_e));
            let slot = at.get(next_e);
            let ns = if slot[0] as usize == s { slot[1] } else { slot[0] };
            if ns == u32::MAX || used[ns as usize] {
                return pts;
            }
            s = ns as usize;
            e = next_e;
        }
    };
    // Open lines first: start from edges used by only one segment.
    let mut starts: Vec<(u64, u32)> = Vec::new();
    for (&k, &v) in at.keys.iter().zip(&at.vals) {
        if k != u64::MAX && v[1] == u32::MAX {
            starts.push((k, v[0]));
        }
    }
    starts.sort_unstable();
    for (e, s) in starts {
        if !used[s as usize] {
            lines.push(walk(s as usize, e, &mut used));
        }
    }
    for s in 0..segs.len() {
        if !used[s] {
            lines.push(walk(s, segs[s].0, &mut used));
        }
    }
    clean(lines, 1e-7 * (dx_px + dy_px))
}

/// Samples exactly at the level put several crossings on one point: drops repeated
/// points, lines that shrink to a point, and lines that repeat another (either way).
fn clean(lines: Vec<Line>, eps: f64) -> Vec<Line> {
    let same = |a: &[f64; 2], b: &[f64; 2]| (a[0] - b[0]).abs() <= eps && (a[1] - b[1]).abs() <= eps;
    let mut out: Vec<Line> = Vec::with_capacity(lines.len());
    let mut seen = std::collections::HashSet::new();
    for mut l in lines {
        l.dedup_by(|a, b| same(a, b));
        if l.len() < 2 {
            continue;
        }
        // A key that is the same forward and backward.
        let q = |p: &[f64; 2]| ((p[0] / eps).round() as i64, (p[1] / eps).round() as i64);
        let fwd: Vec<(i64, i64)> = l.iter().map(q).collect();
        let mut rev = fwd.clone();
        rev.reverse();
        if seen.insert(fwd.clone().min(rev)) {
            out.push(l);
        }
    }
    out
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
        assert!(contour(&f, 40.0).iter().all(|l| l.len() >= 2));
        let open = contour(&f, 40.0);
        assert!(!open.is_empty() && open.iter().all(|l| l.first() != l.last()));
    }
}

#[cfg(test)]
mod exact_level_tests {
    use super::*;
    use doodla_core::Rect;

    fn field(w: usize, h: usize, v: &[f32]) -> Field {
        Field::from_data(w, h, Rect::new(0.0, 0.0, w as f64, h as f64), v.to_vec())
    }

    #[test]
    fn samples_on_the_level_give_one_clean_line() {
        let ls = contour(&field(3, 3, &[0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 0.0, 0.0, 0.0]), 1.0);
        assert_eq!(ls, vec![vec![[0.5, 1.5], [1.5, 1.5], [2.5, 1.5]]]);
        let ls = contour(&field(3, 3, &[0.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0]), 1.0);
        assert!(ls.is_empty(), "{ls:?}");
    }

    #[test]
    fn saddles_follow_the_bilinear_surface() {
        // Saddle value (10 * 1 - 16) / 19 < 0: the two high corners stay apart.
        let ls = contour(&field(2, 2, &[10.0, -4.0, -4.0, 1.0]), 0.0);
        assert_eq!(ls.len(), 2);
        for l in &ls {
            // Each line cuts off one high corner: it ends on the two edges at that corner.
            let near_tl = l.iter().all(|p| p[0] <= 1.5 && p[1] <= 1.5 && (p[0] == 0.5 || p[1] == 0.5));
            let near_br = l.iter().all(|p| p[0] >= 0.5 && p[1] >= 0.5 && (p[0] == 1.5 || p[1] == 1.5));
            assert!(near_tl || near_br, "{l:?}");
        }
    }
}
