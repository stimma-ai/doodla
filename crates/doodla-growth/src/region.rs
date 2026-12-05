//! Shapes that growth fills, avoids or follows: rectangles, polygons, Fields and
//! Layers, read from op arguments.

use doodla_core::op::{Value, check_count_f64, check_field};
use doodla_core::rng::{hash3, unit_f64};
use doodla_core::{Error, Field, Rect, Result};
use std::sync::Arc;

/// An area of the canvas.
#[derive(Clone, Debug)]
pub enum Region {
    /// A rectangle.
    Rect(Rect),
    /// A closed polygon (even-odd).
    Polygon(Vec<[f64; 2]>),
    /// Where a field is above 0.5 (a Layer's alpha, a mask, text coverage).
    Field(Arc<Field>),
    /// An ellipse: center and radii.
    Ellipse([f64; 2], [f64; 2]),
}

impl Region {
    /// Reads a Layer (alpha), a Field (above 0.5) or a polygon. `None` gives `None`.
    pub fn from_value(v: &Value, what: &str) -> Result<Option<Region>> {
        Ok(match v {
            Value::None => None,
            Value::Layer(l) => Some(Region::Field(Arc::new(Field::from_alpha(l)))),
            Value::Field(f) => {
                check_field(f, false).map_err(|m| Error::value(format!("{what}: {m}")))?;
                Some(Region::Field(f.clone()))
            }
            other => {
                let pts = doodla_fields::util::parse_line(other, what).map_err(|_| {
                    Error::type_(format!("{what} expects a Layer, a Field or a polygon as (n, 2) points"))
                })?;
                if pts.len() < 3 {
                    return Err(Error::value(format!("{what}: a polygon needs at least 3 points")));
                }
                Some(Region::Polygon(pts))
            }
        })
    }

    /// Whether a point is inside.
    pub fn contains(&self, x: f64, y: f64) -> bool {
        match self {
            Region::Rect(r) => x >= r.x && x <= r.x + r.w && y >= r.y && y <= r.y + r.h,
            Region::Polygon(p) => point_in_polygon(p, x, y),
            Region::Field(f) => {
                let e = f.extent;
                x >= e.x && x <= e.x + e.w && y >= e.y && y <= e.y + e.h && f.sample(x, y) > 0.5
            }
            Region::Ellipse(c, r) => {
                let (dx, dy) = ((x - c[0]) / r[0].max(1e-9), (y - c[1]) / r[1].max(1e-9));
                dx * dx + dy * dy <= 1.0
            }
        }
    }

    /// Whether the segment from `a` to `b` touches the region anywhere (not only at
    /// its ends), so a step cannot jump across a thin obstacle.
    pub fn touches_segment(&self, a: [f64; 2], b: [f64; 2]) -> bool {
        if self.contains(a[0], a[1]) || self.contains(b[0], b[1]) {
            return true;
        }
        let bb = self.bounds();
        if a[0].max(b[0]) < bb.x
            || a[0].min(b[0]) > bb.x + bb.w
            || a[1].max(b[1]) < bb.y
            || a[1].min(b[1]) > bb.y + bb.h
        {
            return false;
        }
        match self {
            Region::Polygon(p) => {
                let n = p.len();
                (0..n).any(|i| segments_cross(a, b, p[i], p[(i + 1) % n]))
            }
            Region::Rect(r) => {
                let c = [[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]];
                (0..4).any(|i| segments_cross(a, b, c[i], c[(i + 1) % 4]))
            }
            Region::Ellipse(c, r) => {
                // Closest point of the segment to the center, in the ellipse's unit circle.
                let s = |q: [f64; 2]| [(q[0] - c[0]) / r[0].max(1e-9), (q[1] - c[1]) / r[1].max(1e-9)];
                let (p, q) = (s(a), s(b));
                let d = [q[0] - p[0], q[1] - p[1]];
                let dd = d[0] * d[0] + d[1] * d[1];
                let u = if dd > 0.0 { (-(p[0] * d[0] + p[1] * d[1]) / dd).clamp(0.0, 1.0) } else { 0.0 };
                let m = [p[0] + d[0] * u, p[1] + d[1] * u];
                m[0] * m[0] + m[1] * m[1] <= 1.0
            }
            Region::Field(f) => {
                // March at half a sample of the field.
                let cell = (f.extent.w / f.width.max(1) as f64).min(f.extent.h / f.height.max(1) as f64) * 0.5;
                let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
                let n = (len / cell.max(1e-12)).ceil().clamp(1.0, 4096.0) as usize;
                (1..n).any(|k| {
                    let u = k as f64 / n as f64;
                    self.contains(a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u)
                })
            }
        }
    }

    /// The bounding rectangle of what is actually inside: for a Field, of the samples
    /// above 0.5 (so a text mask gives the bounds of its letters), else [`Region::bounds`].
    /// `None` when a Field has nothing inside.
    pub fn ink_bounds(&self) -> Option<Rect> {
        let Region::Field(f) = self else { return Some(self.bounds()) };
        let (mut i0, mut j0, mut i1, mut j1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        for j in 0..f.height {
            for (i, &v) in f.data[j * f.width..(j + 1) * f.width].iter().enumerate() {
                if v > 0.5 {
                    i0 = i0.min(i);
                    i1 = i1.max(i);
                    j0 = j0.min(j);
                    j1 = j1.max(j);
                }
            }
        }
        if i0 == usize::MAX {
            return None;
        }
        let (sx, sy) = (f.extent.w / f.width as f64, f.extent.h / f.height as f64);
        Some(Rect::new(
            f.extent.x + i0 as f64 * sx,
            f.extent.y + j0 as f64 * sy,
            (i1 - i0 + 1) as f64 * sx,
            (j1 - j0 + 1) as f64 * sy,
        ))
    }

    /// A bounding rectangle.
    pub fn bounds(&self) -> Rect {
        match self {
            Region::Rect(r) => *r,
            Region::Polygon(p) => poly_bounds(p),
            Region::Field(f) => f.extent,
            Region::Ellipse(c, r) => Rect::new(c[0] - r[0], c[1] - r[1], 2.0 * r[0], 2.0 * r[1]),
        }
    }

    /// Evenly spread random points inside, about `spacing` apart (a jittered grid),
    /// in a fixed order. More than [`MAX_SCATTER`] candidate points is an error naming
    /// `op`: the spacing is too fine for the shape.
    pub fn scatter(&self, spacing: f64, seed: u64, op: &str) -> Result<Vec<[f64; 2]>> {
        let b = self.bounds();
        let s = spacing.max(1e-6);
        let fx = (b.w / s).ceil().max(1.0);
        let fy = (b.h / s).ceil().max(1.0);
        check_count_f64(op, "scattered points (shape size / spacing, squared)", fx * fy, MAX_SCATTER)?;
        let (nx, ny) = (fx as i64, fy as i64);
        let mut out = Vec::new();
        for j in 0..ny {
            for i in 0..nx {
                let h = hash3(seed, i, j, 17);
                let x = b.x + (i as f64 + 0.1 + 0.8 * unit_f64(h)) * s;
                let y = b.y + (j as f64 + 0.1 + 0.8 * unit_f64(h.rotate_left(29))) * s;
                if self.contains(x, y) {
                    out.push([x, y]);
                }
            }
        }
        Ok(out)
    }
}

/// Most candidate points [`Region::scatter`] lays out.
pub const MAX_SCATTER: usize = 4_000_000;

/// Grid dimensions for `w x h` in cells of at least `cell`, doubling the cell until
/// there are at most `max` cells. Computed in floating point, so huge or tiny inputs
/// cannot overflow.
pub fn grid_dims(w: f64, h: f64, cell: f64, max: usize) -> (f64, usize, usize) {
    let mut cell = if cell.is_finite() && cell > 1e-9 { cell } else { 1e-9 };
    let (w, h) = (if w.is_finite() { w.max(0.0) } else { 0.0 }, if h.is_finite() { h.max(0.0) } else { 0.0 });
    let count = |c: f64| ((w / c).floor() + 1.0, (h / c).floor() + 1.0);
    let (mut nx, mut ny) = count(cell);
    while nx * ny > max as f64 {
        cell *= 2.0;
        (nx, ny) = count(cell);
    }
    (cell, nx as usize, ny as usize)
}

/// Whether segments `ab` and `cd` intersect (touching counts).
fn segments_cross(a: [f64; 2], b: [f64; 2], c: [f64; 2], d: [f64; 2]) -> bool {
    let orient = |p: [f64; 2], q: [f64; 2], r: [f64; 2]| (q[0] - p[0]) * (r[1] - p[1]) - (q[1] - p[1]) * (r[0] - p[0]);
    let (d1, d2) = (orient(c, d, a), orient(c, d, b));
    let (d3, d4) = (orient(a, b, c), orient(a, b, d));
    if ((d1 > 0.0 && d2 < 0.0) || (d1 < 0.0 && d2 > 0.0)) && ((d3 > 0.0 && d4 < 0.0) || (d3 < 0.0 && d4 > 0.0)) {
        return true;
    }
    let on = |p: [f64; 2], q: [f64; 2], r: [f64; 2], o: f64| {
        o == 0.0 && r[0] >= p[0].min(q[0]) && r[0] <= p[0].max(q[0]) && r[1] >= p[1].min(q[1]) && r[1] <= p[1].max(q[1])
    };
    on(c, d, a, d1) || on(c, d, b, d2) || on(a, b, c, d3) || on(a, b, d, d4)
}

/// Even-odd point in polygon.
pub fn point_in_polygon(p: &[[f64; 2]], x: f64, y: f64) -> bool {
    let mut inside = false;
    let n = p.len();
    let mut j = n - 1;
    for i in 0..n {
        let (a, b) = (p[i], p[j]);
        if (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] {
            inside = !inside;
        }
        j = i;
    }
    inside
}

/// Bounding rectangle of points.
pub fn poly_bounds(p: &[[f64; 2]]) -> Rect {
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for q in p {
        x0 = x0.min(q[0]);
        y0 = y0.min(q[1]);
        x1 = x1.max(q[0]);
        y1 = y1.max(q[1]);
    }
    if !x0.is_finite() {
        return Rect::new(0.0, 0.0, 0.0, 0.0);
    }
    Rect::new(x0, y0, x1 - x0, y1 - y0)
}

/// Reads `(x, y)`.
pub fn point(v: &Value, what: &str) -> Result<[f64; 2]> {
    let nums = doodla_fields::util::parse_numbers(v, what)?;
    match nums.as_slice() {
        [x, y] => Ok([*x, *y]),
        _ => Err(Error::value(format!("{what} expects (x, y)"))),
    }
}

/// Reads one point or a list of points.
pub fn points(v: &Value, what: &str) -> Result<Vec<[f64; 2]>> {
    if let Ok(p) = point(v, what) {
        if !matches!(v, Value::List(items) if items.iter().any(|i| matches!(i, Value::List(_) | Value::Array(_)))) {
            return Ok(vec![p]);
        }
    }
    doodla_fields::util::parse_line(v, what)
}

/// A uniform grid of buckets for nearest-neighbor queries over growing point sets.
pub struct Grid {
    x0: f64,
    y0: f64,
    cell: f64,
    nx: usize,
    ny: usize,
    cells: Vec<Vec<u32>>,
}

impl Grid {
    /// A grid over `b` (grown by `margin`) with square cells of `cell`.
    pub fn new(b: Rect, margin: f64, cell: f64) -> Self {
        let (x0, y0) = (b.x - margin, b.y - margin);
        // Keep the table bounded; queries stay correct (cells just hold more points).
        let (c, nx, ny) = grid_dims(b.w + 2.0 * margin, b.h + 2.0 * margin, cell.max(1e-6), 4_000_000);
        Grid { x0, y0, cell: c, nx, ny, cells: vec![Vec::new(); nx * ny] }
    }

    #[inline]
    fn index(&self, x: f64, y: f64) -> (usize, usize) {
        let i = ((x - self.x0) / self.cell).floor().clamp(0.0, (self.nx - 1) as f64) as usize;
        let j = ((y - self.y0) / self.cell).floor().clamp(0.0, (self.ny - 1) as f64) as usize;
        (i, j)
    }

    /// Adds item `id` at a point.
    pub fn insert(&mut self, p: [f64; 2], id: u32) {
        let (i, j) = self.index(p[0], p[1]);
        self.cells[j * self.nx + i].push(id);
    }

    /// Calls `f(id)` for every item in the cells within `r` of a point.
    #[inline]
    pub fn near(&self, p: [f64; 2], r: f64, mut f: impl FnMut(u32)) {
        let (i0, j0) = self.index(p[0] - r, p[1] - r);
        let (i1, j1) = self.index(p[0] + r, p[1] + r);
        for j in j0..=j1 {
            for i in i0..=i1 {
                for &id in &self.cells[j * self.nx + i] {
                    f(id);
                }
            }
        }
    }
}

/// A uniform grid built once over a fixed point set (counting sort): cheap to
/// rebuild every step, for simulations whose points all move.
pub struct FlatGrid {
    x0: f64,
    y0: f64,
    cell: f64,
    nx: usize,
    ny: usize,
    start: Vec<u32>,
    items: Vec<u32>,
}

impl FlatGrid {
    /// Buckets `pts` (item `i` is `pts[i]`) in square cells of `cell`.
    pub fn build(pts: &[[f64; 2]], cell: f64) -> Self {
        let b = poly_bounds(pts);
        let (cell, nx, ny) = grid_dims(b.w, b.h, cell, 8_000_000);
        let idx = |q: &[f64; 2]| {
            let i = (((q[0] - b.x) / cell).max(0.0) as usize).min(nx - 1);
            let j = (((q[1] - b.y) / cell).max(0.0) as usize).min(ny - 1);
            j * nx + i
        };
        let mut start = vec![0u32; nx * ny + 1];
        for q in pts {
            start[idx(q) + 1] += 1;
        }
        for k in 0..nx * ny {
            start[k + 1] += start[k];
        }
        let mut fill = start.clone();
        let mut items = vec![0u32; pts.len()];
        for (i, q) in pts.iter().enumerate() {
            let c = idx(q);
            items[fill[c] as usize] = i as u32;
            fill[c] += 1;
        }
        FlatGrid { x0: b.x, y0: b.y, cell, nx, ny, start, items }
    }

    /// Calls `f(item)` for every item in the cells within `r` of a point.
    #[inline]
    pub fn near(&self, p: [f64; 2], r: f64, mut f: impl FnMut(u32)) {
        let lo = |v: f64, o: f64, n: usize| (((v - o) / self.cell).floor().max(0.0) as usize).min(n - 1);
        let (i0, j0) = (lo(p[0] - r, self.x0, self.nx), lo(p[1] - r, self.y0, self.ny));
        let (i1, j1) = (lo(p[0] + r, self.x0, self.nx), lo(p[1] + r, self.y0, self.ny));
        for j in j0..=j1 {
            let row = j * self.nx;
            let (a, b) = (self.start[row + i0] as usize, self.start[row + i1 + 1] as usize);
            for &id in &self.items[a..b] {
                f(id);
            }
        }
    }
}
