//! Exact-area coverage rasterization.
//!
//! Every edge adds its signed area to an accumulation buffer; a running sum along each
//! row then gives, per pixel, the exact fraction of the pixel square that lies inside
//! the outline (the box-filtered coverage). There is no supersampling, so thin lines,
//! hairlines and tiny shapes get their true average intensity and edges have no
//! stair-stepping at any slope.
//!
//! The buffer is filled in horizontal bands. Small shapes use one band on the calling
//! thread; large shapes are split into bands that run in parallel through
//! `doodla_core::par`, each band writing only its own rows, so results do not depend on
//! the thread count.

use doodla_core::par;
use kurbo::{Affine, BezPath, PathEl, Point};

/// Flattening tolerance in pixels: the largest distance between a curve and the
/// polyline that replaces it.
pub const TOLERANCE: f64 = 0.06;

/// How overlapping parts of an outline combine.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum FillRule {
    /// Inside where the winding number is not zero.
    #[default]
    NonZero,
    /// Inside where the winding number is odd.
    EvenOdd,
}

impl FillRule {
    /// Parses `"nonzero"` or `"evenodd"` (also `"even_odd"`, `"winding"`).
    pub fn parse(s: &str) -> Option<FillRule> {
        match s.to_ascii_lowercase().replace(['-', '_'], "").as_str() {
            "nonzero" | "winding" => Some(FillRule::NonZero),
            "evenodd" => Some(FillRule::EvenOdd),
            _ => None,
        }
    }

    #[inline]
    fn apply(self, s: f32) -> f32 {
        match self {
            FillRule::NonZero => s.abs().min(1.0),
            FillRule::EvenOdd => {
                let m = s.abs() % 2.0;
                if m > 1.0 { 2.0 - m } else { m }
            }
        }
    }
}

/// One edge in pixel space, stored top to bottom with its original direction.
#[derive(Clone, Copy, Debug)]
struct Edge {
    x0: f32,
    y0: f32,
    x1: f32,
    y1: f32,
    dir: f32,
}

/// A reusable edge list and accumulation scratch. Add outlines in pixel coordinates
/// (with [`Rasterizer::add_path`], [`Rasterizer::line`] or
/// [`Rasterizer::add_polygon`]), then call [`Rasterizer::render`].
#[derive(Default)]
pub struct Rasterizer {
    edges: Vec<Edge>,
    width: f32,
    min_x: f32,
    max_x: f32,
    min_y: f32,
    max_y: f32,
    acc: Vec<f32>,
    flat: Vec<Point>,
}

/// Flattening tolerance for one curve segment: `tol`, tightened for tiny curves so
/// that small dots and thin loops keep their true area.
pub fn seg_tolerance(start: Point, seg: &PathEl, tol: f64) -> f64 {
    let mut r = kurbo::Rect::from_points(start, start);
    match *seg {
        PathEl::QuadTo(a, b) => r = r.union_pt(a).union_pt(b),
        PathEl::CurveTo(a, b, c) => r = r.union_pt(a).union_pt(b).union_pt(c),
        _ => {}
    }
    let diag = r.width().hypot(r.height());
    (diag * 0.004).clamp(tol * 0.01, tol)
}

/// The pixel rectangle `[x0, x1) x [y0, y1)` an outline touches.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct PixelBounds {
    /// First column.
    pub x0: usize,
    /// First row.
    pub y0: usize,
    /// One past the last column.
    pub x1: usize,
    /// One past the last row.
    pub y1: usize,
}

/// Rows per band when a shape is split for parallel work.
const BAND: usize = 16;
/// Shapes with fewer pixels than this run on the calling thread.
const PAR_MIN_AREA: usize = 96 * 96;

impl Rasterizer {
    /// An empty rasterizer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Removes every edge and sets the clip width (pixels) edges are limited to.
    pub fn reset(&mut self, width: usize) {
        self.edges.clear();
        self.width = width as f32;
        self.min_x = f32::INFINITY;
        self.max_x = f32::NEG_INFINITY;
        self.min_y = f32::INFINITY;
        self.max_y = f32::NEG_INFINITY;
    }

    /// Whether no edge has been added since the last reset.
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    /// Adds one directed edge in pixel coordinates. Outlines must be closed: every
    /// contour's edges should return to its start.
    #[inline]
    pub fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) {
        if y0 == y1 || !(x0.is_finite() && y0.is_finite() && x1.is_finite() && y1.is_finite()) {
            return;
        }
        let w = self.width;
        // Split at the left and right clip edges. Left of 0 the edge becomes vertical at
        // 0 (it still covers everything to its right); right of the width it is dropped
        // (it covers nothing visible).
        if (x0 < 0.0 && x1 > 0.0) || (x0 > 0.0 && x1 < 0.0) {
            let t = x0 / (x0 - x1);
            let ym = y0 + (y1 - y0) * t;
            self.line(x0, y0, 0.0, ym);
            self.line(0.0, ym, x1, y1);
            return;
        }
        if (x0 > w && x1 < w) || (x0 < w && x1 > w) {
            let t = (w - x0) / (x1 - x0);
            let ym = y0 + (y1 - y0) * t;
            self.line(x0, y0, w, ym);
            self.line(w, ym, x1, y1);
            return;
        }
        if x0 >= w && x1 >= w {
            // Covers nothing visible, but whatever lies left of it reaches the right edge.
            self.max_x = w;
            return;
        }
        let (x0, x1) = if x0 <= 0.0 && x1 <= 0.0 { (0.0, 0.0) } else { (x0, x1) };
        let e = if y0 < y1 {
            Edge { x0, y0, x1, y1, dir: 1.0 }
        } else {
            Edge { x0: x1, y0: y1, x1: x0, y1: y0, dir: -1.0 }
        };
        self.min_x = self.min_x.min(e.x0.min(e.x1));
        self.max_x = self.max_x.max(e.x0.max(e.x1));
        self.min_y = self.min_y.min(e.y0);
        self.max_y = self.max_y.max(e.y1);
        self.edges.push(e);
    }

    /// Adds a closed polygon in pixel coordinates.
    pub fn add_polygon(&mut self, pts: &[Point]) {
        if pts.len() < 2 {
            return;
        }
        let mut prev = pts[pts.len() - 1];
        for &p in pts {
            self.line(prev.x as f32, prev.y as f32, p.x as f32, p.y as f32);
            prev = p;
        }
    }

    /// Adds a polygon given in user space, mapped through `xf` to pixels.
    pub fn add_polygon_xf(&mut self, pts: &[Point], xf: Affine) {
        if pts.len() < 2 {
            return;
        }
        let mut prev = xf * pts[pts.len() - 1];
        for &p in pts {
            let q = xf * p;
            self.line(prev.x as f32, prev.y as f32, q.x as f32, q.y as f32);
            prev = q;
        }
    }

    /// Adds a path, mapped through `xf` to pixels and flattened. Open subpaths are
    /// closed with a straight edge, as fills are.
    pub fn add_path(&mut self, path: &BezPath, xf: Affine) {
        let mut flat = std::mem::take(&mut self.flat);
        flat.clear();
        let mut start: Option<Point> = None;
        let mut cur = Point::ZERO;
        let close = |r: &mut Self, flat: &mut Vec<Point>| {
            if flat.len() > 1 {
                r.add_polygon(flat);
            }
            flat.clear();
        };
        for el in path.elements() {
            match *el {
                PathEl::MoveTo(p) => {
                    close(self, &mut flat);
                    cur = xf * p;
                    start = Some(cur);
                    flat.push(cur);
                }
                PathEl::LineTo(p) => {
                    cur = xf * p;
                    flat.push(cur);
                }
                PathEl::QuadTo(..) | PathEl::CurveTo(..) => {
                    let seg = match *el {
                        PathEl::QuadTo(a, b) => PathEl::QuadTo(xf * a, xf * b),
                        PathEl::CurveTo(a, b, c) => PathEl::CurveTo(xf * a, xf * b, xf * c),
                        _ => unreachable!(),
                    };
                    if flat.is_empty() {
                        flat.push(cur);
                    }
                    kurbo::flatten([PathEl::MoveTo(cur), seg], seg_tolerance(cur, &seg, TOLERANCE), |e| {
                        if let PathEl::LineTo(p) = e {
                            flat.push(p);
                        }
                    });
                    cur = seg.end_point().unwrap_or(cur);
                }
                PathEl::ClosePath => {
                    close(self, &mut flat);
                    if let Some(s) = start {
                        cur = s;
                    }
                }
            }
        }
        close(self, &mut flat);
        self.flat = flat;
    }

    /// The pixel rectangle the current edges touch, clipped to `width x height`.
    pub fn bounds(&self, height: usize) -> Option<PixelBounds> {
        if self.edges.is_empty() {
            return None;
        }
        let x0 = self.min_x.floor().max(0.0) as usize;
        let x1 = (self.max_x.ceil().max(0.0) as usize + 1).min(self.width as usize);
        let y0 = self.min_y.floor().max(0.0) as usize;
        let y1 = (self.max_y.ceil().max(0.0) as usize).min(height);
        (x0 < x1 && y0 < y1).then_some(PixelBounds { x0, y0, x1, y1 })
    }

    /// Computes coverage and hands it to `sink` one row at a time.
    ///
    /// `out` is a row-major buffer `height` rows tall with `row_len` elements per row
    /// (for a layer, `width * 4`). `sink(y, x0, coverage, row)` receives the row index,
    /// the first column of the coverage span, the coverage values (0..1) for columns
    /// `x0..x0 + coverage.len()`, and that row of `out` to write. Rows the outline does
    /// not touch are not visited. Large outlines are processed in parallel bands.
    pub fn render<T, S>(&mut self, out: &mut [T], row_len: usize, height: usize, rule: FillRule, sink: S)
    where
        T: Send,
        S: Fn(usize, usize, &[f32], &mut [T]) + Sync + Send,
    {
        let Some(b) = self.bounds(height) else { return };
        let bw = b.x1 - b.x0;
        let stride = bw + 3;
        let bh = b.y1 - b.y0;
        let rows = &mut out[b.y0 * row_len..b.y1 * row_len];
        if bw * bh < PAR_MIN_AREA || bh <= BAND {
            let mut acc = std::mem::take(&mut self.acc);
            acc.clear();
            acc.resize(stride * bh, 0.0);
            for e in &self.edges {
                accumulate(&mut acc, stride, b.x0 as f32, b.y0 as f32, b.y1 as f32, e);
            }
            emit(&mut acc, stride, bw, b, b.y0, rows, row_len, rule, &sink);
            self.acc = acc;
            return;
        }
        // Parallel bands: edges sorted by top so each band scans a prefix.
        self.edges.sort_unstable_by(|a, c| a.y0.total_cmp(&c.y0));
        let edges = &self.edges;
        par::bands_mut(rows, row_len, BAND, |band_y, band| {
            let y0 = b.y0 + band_y;
            let nrows = band.len() / row_len;
            let y1 = y0 + nrows;
            let mut acc = vec![0.0f32; stride * nrows];
            let end = edges.partition_point(|e| e.y0 < y1 as f32);
            let mut any = false;
            for e in &edges[..end] {
                if e.y1 > y0 as f32 {
                    accumulate(&mut acc, stride, b.x0 as f32, y0 as f32, y1 as f32, e);
                    any = true;
                }
            }
            if any {
                let bb = PixelBounds { y0, y1, ..b };
                emit(&mut acc, stride, bw, bb, y0, band, row_len, rule, &sink);
            }
        });
    }
}

/// Running sums over each accumulated row, then the sink.
#[allow(clippy::too_many_arguments)]
fn emit<T, S>(
    acc: &mut [f32],
    stride: usize,
    bw: usize,
    b: PixelBounds,
    first_row: usize,
    rows: &mut [T],
    row_len: usize,
    rule: FillRule,
    sink: &S,
) where
    S: Fn(usize, usize, &[f32], &mut [T]),
{
    for y in b.y0..b.y1 {
        let r = y - b.y0;
        let a = &mut acc[r * stride..r * stride + bw];
        let mut s = 0.0f32;
        let mut lo = usize::MAX;
        let mut hi = 0;
        for (i, v) in a.iter_mut().enumerate() {
            s += *v;
            let c = rule.apply(s);
            *v = c;
            if c > 0.0 {
                if lo == usize::MAX {
                    lo = i;
                }
                hi = i + 1;
            }
        }
        if lo < hi {
            let ry = y - first_row;
            sink(y, b.x0 + lo, &a[lo..hi], &mut rows[ry * row_len..(ry + 1) * row_len]);
        }
    }
}

/// `R(z) = integral from 0 to z of clamp(s, 0, 1) ds`.
#[inline]
fn ramp(z: f32) -> f32 {
    if z <= 0.0 {
        0.0
    } else if z < 1.0 {
        0.5 * z * z
    } else {
        z - 0.5
    }
}

/// Adds one edge's signed area to the rows `[band_y0, band_y1)` of `acc`, whose
/// column 0 is pixel `ox`.
#[inline]
fn accumulate(acc: &mut [f32], stride: usize, ox: f32, band_y0: f32, band_y1: f32, e: &Edge) {
    let ya = e.y0.max(band_y0);
    let yb = e.y1.min(band_y1);
    if ya >= yb {
        return;
    }
    let dxdy = (e.x1 - e.x0) / (e.y1 - e.y0);
    let x_at = |y: f32| e.x0 + (y - e.y0) * dxdy;
    let first = ya.floor() as i32;
    let last = yb.ceil() as i32;
    let mut x = x_at(ya) - ox;
    let maxx = (stride - 2) as f32;
    for row in first..last {
        let top = (row as f32).max(ya);
        let bot = ((row + 1) as f32).min(yb);
        if bot <= top {
            continue;
        }
        let xn = if bot == yb { x_at(yb) - ox } else { x + (bot - top) * dxdy };
        let d = (bot - top) * e.dir;
        let r = (row - band_y0 as i32) as usize;
        let line = &mut acc[r * stride..(r + 1) * stride];
        cell_area(line, x.clamp(0.0, maxx), xn.clamp(0.0, maxx), d);
        x = xn;
    }
}

/// Distributes the area of one row-crossing piece of edge, from `xa` to `xb`, with
/// signed height `d`. After a running sum, cell `c` holds `d` times the fraction of
/// pixel `c` that lies right of the edge.
#[inline]
fn cell_area(line: &mut [f32], xa: f32, xb: f32, d: f32) {
    let (lo, hi) = if xa < xb { (xa, xb) } else { (xb, xa) };
    let c0 = lo as usize;
    let c1 = hi as usize;
    if c0 == c1 {
        let f = (c0 + 1) as f32 - 0.5 * (lo + hi);
        line[c0] += d * f;
        line[c0 + 1] += d * (1.0 - f);
        return;
    }
    let inv = 1.0 / (hi - lo);
    let mut prev = 0.0;
    for c in c0..=c1 {
        let t = (c + 1) as f32;
        let f = (ramp(t - lo) - ramp(t - hi)) * inv;
        line[c] += d * (f - prev);
        prev = f;
    }
    line[c1 + 1] += d * (1.0 - prev);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cov(r: &mut Rasterizer, w: usize, h: usize, rule: FillRule) -> Vec<f32> {
        let mut out = vec![0.0f32; w * h];
        r.render(&mut out, w, h, rule, |_, x0, c, row| row[x0..x0 + c.len()].copy_from_slice(c));
        out
    }

    #[test]
    fn rectangle_area_is_exact() {
        let mut r = Rasterizer::new();
        r.reset(10);
        r.add_polygon(&[Point::new(1.25, 1.5), Point::new(6.75, 1.5), Point::new(6.75, 4.0), Point::new(1.25, 4.0)]);
        let c = cov(&mut r, 10, 6, FillRule::NonZero);
        let total: f32 = c.iter().sum();
        assert!((total - 5.5 * 2.5).abs() < 1e-4, "{total}");
        assert!((c[10 + 1] - 0.375).abs() < 1e-6);
        assert!((c[2 * 10 + 3] - 1.0).abs() < 1e-6);
    }

    #[test]
    fn triangle_and_circle_area() {
        let mut r = Rasterizer::new();
        r.reset(40);
        r.add_polygon(&[Point::new(3.3, 2.1), Point::new(37.7, 9.4), Point::new(11.2, 33.9)]);
        let c = cov(&mut r, 40, 40, FillRule::NonZero);
        let total: f32 = c.iter().sum();
        let area = 0.5 * ((37.7 - 3.3) * (33.9 - 2.1) - (11.2 - 3.3) * (9.4 - 2.1)) as f32;
        assert!((total - area).abs() < 1e-2, "{total} vs {area}");
        // A tiny circle keeps its true area.
        let mut r = Rasterizer::new();
        r.reset(8);
        let mut p = BezPath::new();
        kurbo::Shape::path_elements(&kurbo::Circle::new((3.6, 4.2), 0.4), 0.01).for_each(|e| p.push(e));
        r.add_path(&p, Affine::IDENTITY);
        let total: f32 = cov(&mut r, 8, 8, FillRule::NonZero).iter().sum();
        assert!((total - std::f32::consts::PI * 0.16).abs() < 5e-3, "{total}");
    }

    #[test]
    fn rules_and_clipping() {
        // Two overlapping squares wound the same way.
        let sq =
            |x: f64| vec![Point::new(x, 0.0), Point::new(x + 4.0, 0.0), Point::new(x + 4.0, 4.0), Point::new(x, 4.0)];
        let mut r = Rasterizer::new();
        r.reset(8);
        r.add_polygon(&sq(0.0));
        r.add_polygon(&sq(2.0));
        let nz = cov(&mut r, 8, 4, FillRule::NonZero);
        assert_eq!(nz[2], 1.0);
        let mut r2 = Rasterizer::new();
        r2.reset(8);
        r2.add_polygon(&sq(0.0));
        r2.add_polygon(&sq(2.0));
        let eo = cov(&mut r2, 8, 4, FillRule::EvenOdd);
        assert_eq!(eo[2], 0.0);
        assert_eq!(eo[1], 1.0);
        // Off the left and right edges.
        let mut r3 = Rasterizer::new();
        r3.reset(4);
        r3.add_polygon(&[Point::new(-3.0, 0.0), Point::new(9.0, 0.0), Point::new(9.0, 2.0), Point::new(-3.0, 2.0)]);
        let c = cov(&mut r3, 4, 2, FillRule::NonZero);
        assert!(c.iter().all(|&v| (v - 1.0).abs() < 1e-6), "{c:?}");
    }

    #[test]
    fn parallel_bands_match_serial() {
        let mut p = BezPath::new();
        kurbo::Shape::path_elements(&kurbo::Circle::new((150.0, 140.0), 120.3), 0.01).for_each(|e| p.push(e));
        let mut r = Rasterizer::new();
        r.reset(300);
        r.add_path(&p, Affine::IDENTITY);
        let a = cov(&mut r, 300, 300, FillRule::NonZero);
        let b = doodla_core::par::with_threads(1, || {
            let mut r = Rasterizer::new();
            r.reset(300);
            r.add_path(&p, Affine::IDENTITY);
            cov(&mut r, 300, 300, FillRule::NonZero)
        });
        assert_eq!(a, b);
        let total: f32 = a.iter().sum();
        let area = std::f32::consts::PI * 120.3 * 120.3;
        assert!((total - area).abs() / area < 1e-3, "{total} {area}");
    }
}
