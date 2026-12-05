//! Exact-area coverage rasterization.
//!
//! Every edge adds its signed area to an accumulation buffer; a running sum along each
//! row then gives, per pixel, the exact fraction of the pixel square that lies inside
//! the outline (the box-filtered coverage). There is no supersampling, so thin lines,
//! hairlines and tiny shapes get their true average intensity and edges have no
//! stair-stepping at any slope.
//!
//! Small shapes accumulate into a stack buffer with zero heap allocation; sparse shapes
//! track per-row active column spans so thin strokes across large canvases never zero
//! or scan untouched pixels; large dense shapes bin edges into horizontal bands in
//! O(N) time and render bands in parallel through `doodla_core::par`, each band
//! writing only its own rows, so results are identical for any thread count.

use doodla_core::par;
use kurbo::{Affine, BezPath, PathEl, Point};
use std::f64::consts::TAU;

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

    #[inline(always)]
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
    right_clipped: bool,
    signed_area: f32,
    /// Persistent accumulation buffer, kept all-zero between renders.
    acc: Vec<f32>,
    row_lo: Vec<usize>,
    row_hi: Vec<usize>,
    flat: Vec<Point>,
    /// Reusable CSR band binning scratch for parallel renders.
    band_offsets: Vec<usize>,
    band_cursor: Vec<usize>,
    band_edges: Vec<u32>,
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
/// Maximum `stride * bh` for the stack-allocated tiny-shape fast path.
const STACK_ACC: usize = 512;

impl Rasterizer {
    /// An empty rasterizer.
    pub fn new() -> Self {
        Self::default()
    }

    /// Removes every edge and sets the clip width (pixels) edges are limited to.
    #[inline]
    pub fn reset(&mut self, width: usize) {
        self.edges.clear();
        self.width = width as f32;
        self.min_x = f32::INFINITY;
        self.max_x = f32::NEG_INFINITY;
        self.min_y = f32::INFINITY;
        self.max_y = f32::NEG_INFINITY;
        self.right_clipped = false;
        self.signed_area = 0.0;
    }

    /// Whether no edge has been added since the last reset.
    pub fn is_empty(&self) -> bool {
        self.edges.is_empty()
    }

    /// Adds one directed edge in pixel coordinates. Outlines must be closed: every
    /// contour's edges should return to its start.
    #[inline(always)]
    pub fn line(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) {
        if y0 == y1 {
            return;
        }
        let w = self.width;
        // Fast path: finite and strictly inside horizontal clip bounds [0, w].
        if x0 >= 0.0 && x1 >= 0.0 && x0 <= w && x1 <= w && y0.is_finite() && y1.is_finite() {
            let (e, ex_min, ex_max) = if y0 < y1 {
                let (lo, hi) = if x0 < x1 { (x0, x1) } else { (x1, x0) };
                (Edge { x0, y0, x1, y1, dir: 1.0 }, lo, hi)
            } else {
                let (lo, hi) = if x0 < x1 { (x0, x1) } else { (x1, x0) };
                (Edge { x0: x1, y0: y1, x1: x0, y1: y0, dir: -1.0 }, lo, hi)
            };
            self.min_x = self.min_x.min(ex_min);
            self.max_x = self.max_x.max(ex_max);
            self.min_y = self.min_y.min(e.y0);
            self.max_y = self.max_y.max(e.y1);
            self.signed_area += (e.x0 + e.x1) * (e.y1 - e.y0) * e.dir * 0.5;
            self.edges.push(e);
            return;
        }
        self.line_clipped(x0, y0, x1, y1);
    }

    #[cold]
    fn line_clipped(&mut self, x0: f32, y0: f32, x1: f32, y1: f32) {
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
            self.line_clipped(x0, y0, 0.0, ym);
            self.line_clipped(0.0, ym, x1, y1);
            return;
        }
        if (x0 > w && x1 < w) || (x0 < w && x1 > w) {
            let t = (w - x0) / (x1 - x0);
            let ym = y0 + (y1 - y0) * t;
            self.line_clipped(x0, y0, w, ym);
            self.line_clipped(w, ym, x1, y1);
            return;
        }
        if x0 >= w && x1 >= w {
            // Covers nothing visible, but whatever lies left of it reaches the right edge.
            self.max_x = w;
            self.right_clipped = true;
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
        self.signed_area += (e.x0 + e.x1) * (e.y1 - e.y0) * e.dir * 0.5;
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
        let [a, b, c, d, e, f] = xf.as_coeffs();
        let last = pts[pts.len() - 1];
        let mut px = (a * last.x + c * last.y + e) as f32;
        let mut py = (b * last.x + d * last.y + f) as f32;
        for &p in pts {
            let qx = (a * p.x + c * p.y + e) as f32;
            let qy = (b * p.x + d * p.y + f) as f32;
            self.line(px, py, qx, qy);
            px = qx;
            py = qy;
        }
    }

    /// Adds an area-corrected ellipse in user space directly into the edge list with
    /// zero heap allocation, using angle recurrence and 4-quadrant symmetry.
    /// `reverse` winds the contour opposite to forward (used for inner stroke rings).
    #[inline]
    pub fn add_ellipse_xf(&mut self, cx: f64, cy: f64, rx: f64, ry: f64, steps: usize, xf: Affine, reverse: bool) {
        if rx <= 0.0 || ry <= 0.0 {
            return;
        }
        // Round up to a multiple of 4 so one quarter-turn generates all 4 quadrants.
        let n = ((steps.max(8) + 3) & !3).min(20000);
        let q = n >> 2;
        let da = TAU / n as f64;
        // Scale polygon so its area equals pi * rx * ry.
        let k = (da / da.sin()).sqrt();
        let (rx, ry) = (rx * k, ry * k);
        let [a, b, c, d, e, f] = xf.as_coeffs();
        let pcx = a * cx + c * cy + e;
        let pcy = b * cx + d * cy + f;
        let (ux, uy) = (a * rx, b * rx);
        let (vx, vy) = (c * ry, d * ry);

        let (ds, dc) = da.sin_cos();
        let mut emit = |x0: f32, y0: f32, x1: f32, y1: f32| {
            if reverse {
                self.line(x1, y1, x0, y0);
            } else {
                self.line(x0, y0, x1, y1);
            }
        };

        // Four quadrant runs simultaneously from a single (cos, sin) recurrence.
        let mut cs = 1.0f64;
        let mut sn = 0.0f64;
        let mut p0x = (pcx + ux) as f32;
        let mut p0y = (pcy + uy) as f32;
        let mut p1x = (pcx + vx) as f32;
        let mut p1y = (pcy + vy) as f32;
        let mut p2x = (pcx - ux) as f32;
        let mut p2y = (pcy - uy) as f32;
        let mut p3x = (pcx - vx) as f32;
        let mut p3y = (pcy - vy) as f32;
        for i in 1..=q {
            let (ncs, nsn) = if i == q { (0.0, 1.0) } else { (cs * dc - sn * ds, sn * dc + cs * ds) };
            let (u_c_x, u_c_y) = (ux * ncs, uy * ncs);
            let (u_s_x, u_s_y) = (ux * nsn, uy * nsn);
            let (v_c_x, v_c_y) = (vx * ncs, vy * ncs);
            let (v_s_x, v_s_y) = (vx * nsn, vy * nsn);

            let q0x = (pcx + u_c_x + v_s_x) as f32;
            let q0y = (pcy + u_c_y + v_s_y) as f32;
            let q1x = (pcx - u_s_x + v_c_x) as f32;
            let q1y = (pcy - u_s_y + v_c_y) as f32;
            let q2x = (pcx - u_c_x - v_s_x) as f32;
            let q2y = (pcy - u_c_y - v_s_y) as f32;
            let q3x = (pcx + u_s_x - v_c_x) as f32;
            let q3y = (pcy + u_s_y - v_c_y) as f32;

            emit(p0x, p0y, q0x, q0y);
            emit(p1x, p1y, q1x, q1y);
            emit(p2x, p2y, q2x, q2y);
            emit(p3x, p3y, q3x, q3y);

            p0x = q0x;
            p0y = q0y;
            p1x = q1x;
            p1y = q1y;
            p2x = q2x;
            p2y = q2y;
            p3x = q3x;
            p3y = q3y;
            cs = ncs;
            sn = nsn;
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
    #[inline]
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

        // Tiny-shape fast path: accumulate in a stack buffer with zero heap allocation.
        if stride * bh <= STACK_ACC {
            let mut acc = [0.0f32; STACK_ACC];
            let used = &mut acc[..stride * bh];
            for e in &self.edges {
                accumulate(used, stride, b.x0 as f32, b.y0 as f32, b.y1 as f32, e);
            }
            emit_dense(used, stride, bw, b, b.y0, rows, row_len, rule, &sink);
            return;
        }

        // Only spawn parallel bands when the actual filled work justifies thread dispatch.
        // Thin diagonal strokes can have large bounding boxes but tiny active area.
        let want_par = bw * bh >= PAR_MIN_AREA
            && bh > BAND
            && (rule == FillRule::EvenOdd
                || self.right_clipped
                || self.signed_area.abs() >= (PAR_MIN_AREA / 2) as f32
                || self.edges.len() >= 2048);

        if !want_par {
            let need = stride * bh;
            let mut acc = std::mem::take(&mut self.acc);
            if acc.len() < need {
                acc.resize(need, 0.0);
            }
            let mut row_lo = std::mem::take(&mut self.row_lo);
            let mut row_hi = std::mem::take(&mut self.row_hi);
            if row_lo.len() < bh {
                row_lo.resize(bh, usize::MAX);
                row_hi.resize(bh, 0);
            }
            let lo = &mut row_lo[..bh];
            let hi = &mut row_hi[..bh];
            for e in &self.edges {
                accumulate_tracked(&mut acc, stride, b.x0 as f32, b.y0 as f32, b.y1 as f32, e, lo, hi);
            }
            emit_sparse_and_clear(
                &mut acc,
                stride,
                bw,
                b,
                b.y0,
                rows,
                row_len,
                rule,
                self.right_clipped,
                lo,
                hi,
                &sink,
            );
            self.acc = acc;
            self.row_lo = row_lo;
            self.row_hi = row_hi;
            return;
        }

        // Parallel bands with O(N) CSR edge binning (preserves exact insertion order).
        let nbands = bh.div_ceil(BAND);
        self.band_offsets.clear();
        self.band_offsets.resize(nbands + 1, 0);
        let by0 = b.y0 as f32;
        let by1 = b.y1 as f32;
        for e in &self.edges {
            let ya = e.y0.max(by0);
            let yb = e.y1.min(by1);
            if ya >= yb {
                continue;
            }
            let r0 = (ya.floor() as usize).saturating_sub(b.y0);
            let r1 = ((yb.ceil() as usize).saturating_sub(b.y0)).saturating_sub(1).min(bh - 1);
            let b0 = r0 / BAND;
            let b1 = r1 / BAND;
            for bi in b0..=b1 {
                self.band_offsets[bi + 1] += 1;
            }
        }
        let mut total = 0usize;
        for bi in 0..nbands {
            total += self.band_offsets[bi + 1];
            self.band_offsets[bi + 1] = total;
        }
        self.band_cursor.clear();
        self.band_cursor.extend_from_slice(&self.band_offsets[..nbands]);
        self.band_edges.resize(total, 0);
        for (idx, e) in self.edges.iter().enumerate() {
            let ya = e.y0.max(by0);
            let yb = e.y1.min(by1);
            if ya >= yb {
                continue;
            }
            let r0 = (ya.floor() as usize).saturating_sub(b.y0);
            let r1 = ((yb.ceil() as usize).saturating_sub(b.y0)).saturating_sub(1).min(bh - 1);
            let b0 = r0 / BAND;
            let b1 = r1 / BAND;
            for bi in b0..=b1 {
                let pos = self.band_cursor[bi];
                self.band_edges[pos] = idx as u32;
                self.band_cursor[bi] = pos + 1;
            }
        }

        let edges = &self.edges;
        let band_offsets = &self.band_offsets;
        let band_edges = &self.band_edges;
        let right_clipped = self.right_clipped;
        par::bands_mut(rows, row_len, BAND, |band_y, band| {
            let bi = band_y / BAND;
            let b_edges = &band_edges[band_offsets[bi]..band_offsets[bi + 1]];
            if b_edges.is_empty() {
                return;
            }
            let y0 = b.y0 + band_y;
            let nrows = band.len() / row_len;
            let y1 = y0 + nrows;
            let mut acc = vec![0.0f32; stride * nrows];
            let mut lo = [usize::MAX; BAND];
            let mut hi = [0usize; BAND];
            for &ei in b_edges {
                accumulate_tracked(
                    &mut acc,
                    stride,
                    b.x0 as f32,
                    y0 as f32,
                    y1 as f32,
                    &edges[ei as usize],
                    &mut lo[..nrows],
                    &mut hi[..nrows],
                );
            }
            let bb = PixelBounds { y0, y1, ..b };
            emit_sparse_noclear(
                &mut acc,
                stride,
                bw,
                bb,
                y0,
                band,
                row_len,
                rule,
                right_clipped,
                &lo[..nrows],
                &hi[..nrows],
                &sink,
            );
        });
    }
}

/// Running sums over each accumulated row, then the sink (dense small buffer).
fn emit_dense<T, S>(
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

/// Sparse emit over `[row_lo[r]..=row_hi[r]]` that zeroes every touched cell back to
/// `0.0` and resets `row_lo`/`row_hi`, keeping `acc` clean for the next render.
fn emit_sparse_and_clear<T, S>(
    acc: &mut [f32],
    stride: usize,
    bw: usize,
    b: PixelBounds,
    first_row: usize,
    rows: &mut [T],
    row_len: usize,
    rule: FillRule,
    right_clipped: bool,
    row_lo: &mut [usize],
    row_hi: &mut [usize],
    sink: &S,
) where
    S: Fn(usize, usize, &[f32], &mut [T]),
{
    for y in b.y0..b.y1 {
        let r = y - b.y0;
        let rlo = row_lo[r];
        let rhi = row_hi[r];
        if rlo > rhi {
            continue;
        }
        row_lo[r] = usize::MAX;
        row_hi[r] = 0;
        let scan_end = if right_clipped { bw } else { (rhi + 1).min(bw) };
        let base = r * stride;
        let a = &mut acc[base..base + stride];
        let mut s = 0.0f32;
        let mut lo = usize::MAX;
        let mut hi = 0;
        if rlo < scan_end {
            for i in rlo..scan_end {
                s += a[i];
                let c = rule.apply(s);
                a[i] = c;
                if c > 0.0 {
                    if lo == usize::MAX {
                        lo = i;
                    }
                    hi = i + 1;
                }
            }
        }
        if lo < hi {
            let ry = y - first_row;
            sink(y, b.x0 + lo, &a[lo..hi], &mut rows[ry * row_len..(ry + 1) * row_len]);
        }
        let clear_end = (rhi + 1).max(scan_end).min(stride);
        a[rlo..clear_end].fill(0.0);
    }
}

/// Sparse emit for a band-local buffer (dropped after the band finishes).
fn emit_sparse_noclear<T, S>(
    acc: &mut [f32],
    stride: usize,
    bw: usize,
    b: PixelBounds,
    first_row: usize,
    rows: &mut [T],
    row_len: usize,
    rule: FillRule,
    right_clipped: bool,
    row_lo: &[usize],
    row_hi: &[usize],
    sink: &S,
) where
    S: Fn(usize, usize, &[f32], &mut [T]),
{
    for y in b.y0..b.y1 {
        let r = y - b.y0;
        let rlo = row_lo[r];
        let rhi = row_hi[r];
        if rlo > rhi {
            continue;
        }
        let scan_end = if right_clipped { bw } else { (rhi + 1).min(bw) };
        if rlo >= scan_end {
            continue;
        }
        let base = r * stride;
        let a = &mut acc[base..base + stride];
        let mut s = 0.0f32;
        let mut lo = usize::MAX;
        let mut hi = 0;
        for i in rlo..scan_end {
            s += a[i];
            let c = rule.apply(s);
            a[i] = c;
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
#[inline(always)]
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

/// Like [`accumulate`], also recording the leftmost and rightmost touched cell index
/// on each row.
#[inline]
fn accumulate_tracked(
    acc: &mut [f32],
    stride: usize,
    ox: f32,
    band_y0: f32,
    band_y1: f32,
    e: &Edge,
    row_lo: &mut [usize],
    row_hi: &mut [usize],
) {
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
        let (c0, c1) = cell_area(line, x.clamp(0.0, maxx), xn.clamp(0.0, maxx), d);
        if c0 < row_lo[r] {
            row_lo[r] = c0;
        }
        if c1 + 1 > row_hi[r] {
            row_hi[r] = c1 + 1;
        }
        x = xn;
    }
}

/// Distributes the area of one row-crossing piece of edge, from `xa` to `xb`, with
/// signed height `d`. After a running sum, cell `c` holds `d` times the fraction of
/// pixel `c` that lies right of the edge. Returns `(c0, c1)` where touched cells are
/// `c0..=c1 + 1`.
#[inline(always)]
fn cell_area(line: &mut [f32], xa: f32, xb: f32, d: f32) -> (usize, usize) {
    let (lo, hi) = if xa < xb { (xa, xb) } else { (xb, xa) };
    let c0 = lo as usize;
    let c1 = hi as usize;
    if c0 == c1 {
        let f = (c0 + 1) as f32 - 0.5 * (lo + hi);
        line[c0] += d * f;
        line[c0 + 1] += d * (1.0 - f);
        return (c0, c1);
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
    (c0, c1)
}

/// Row-precomputed circle parameters for exact analytical coverage.
#[derive(Clone, Copy)]
struct DiskRow {
    r: f32,
    r2: f32,
    inv_r2: f32,
    /// Clamped non-negative vertical bounds for non-straddling rows (`0 <= c < d`).
    c: f32,
    d: f32,
    c2: f32,
    d2: f32,
    xc: f32,
    xd: f32,
    straddles_y: bool,
    y0: f32,
    y1: f32,
}

impl DiskRow {
    #[inline(always)]
    fn new(r: f32, y0: f32, y1: f32) -> Self {
        let r2 = r * r;
        let inv_r2 = if r2 > 0.0 { 1.0 / r2 } else { 0.0 };
        let straddles_y = y0 < 0.0 && y1 > 0.0;
        let (c, d) = if straddles_y {
            (0.0, 0.0)
        } else if y1 <= 0.0 {
            (-y1, -y0)
        } else {
            (y0, y1)
        };
        let c2 = c * c;
        let d2 = d * d;
        let xc = (r2 - c2).max(0.0).sqrt();
        let xd = (r2 - d2).max(0.0).sqrt();
        Self { r, r2, inv_r2, c, d, c2, d2, xc, xd, straddles_y, y0, y1 }
    }

    #[inline(always)]
    fn quad_pre(&self, a: f32, b: f32) -> f32 {
        let a2 = a * a;
        if a2 + self.c2 >= self.r2 {
            return 0.0;
        }
        let b2 = b * b;
        if b2 + self.d2 <= self.r2 {
            return (b - a) * (self.d - self.c);
        }
        let (px0, py0) = if a2 + self.d2 > self.r2 { (a, (self.r2 - a2).max(0.0).sqrt()) } else { (self.xd, self.d) };
        let (px1, py1) = if b2 + self.c2 < self.r2 { (b, (self.r2 - b2).max(0.0).sqrt()) } else { (self.xc, self.c) };
        let poly = (px0 - a) * (self.d - self.c) + 0.5 * (px1 - px0) * ((py0 - self.c) + (py1 - self.c));
        let dx = px1 - px0;
        let dy = py0 - py1;
        let l2 = dx * dx + dy * dy;
        let l = l2.sqrt();
        let seg = if l < 0.7 * self.r {
            let u = l2 * self.inv_r2;
            l * u * self.r * (1.0 / 12.0 + u * (1.0 / 160.0 + u * (1.0 / 1792.0)))
        } else {
            let s = (0.5 * l / self.r).min(1.0);
            self.r2 * s.asin() - 0.5 * l * (self.r2 - 0.25 * l2).max(0.0).sqrt()
        };
        poly + seg
    }

    #[inline(always)]
    fn quad_any(&self, a: f32, b: f32, c: f32, d: f32) -> f32 {
        let a2 = a * a;
        let c2 = c * c;
        if a2 + c2 >= self.r2 {
            return 0.0;
        }
        let b2 = b * b;
        let d2 = d * d;
        if b2 + d2 <= self.r2 {
            return (b - a) * (d - c);
        }
        let (px0, py0) =
            if a2 + d2 > self.r2 { (a, (self.r2 - a2).max(0.0).sqrt()) } else { ((self.r2 - d2).max(0.0).sqrt(), d) };
        let (px1, py1) =
            if b2 + c2 < self.r2 { (b, (self.r2 - b2).max(0.0).sqrt()) } else { ((self.r2 - c2).max(0.0).sqrt(), c) };
        let poly = (px0 - a) * (d - c) + 0.5 * (px1 - px0) * ((py0 - c) + (py1 - c));
        let dx = px1 - px0;
        let dy = py0 - py1;
        let l2 = dx * dx + dy * dy;
        let l = l2.sqrt();
        let seg = if l < 0.7 * self.r {
            let u = l2 * self.inv_r2;
            l * u * self.r * (1.0 / 12.0 + u * (1.0 / 160.0 + u * (1.0 / 1792.0)))
        } else {
            let s = (0.5 * l / self.r).min(1.0);
            self.r2 * s.asin() - 0.5 * l * (self.r2 - 0.25 * l2).max(0.0).sqrt()
        };
        poly + seg
    }

    #[inline(always)]
    fn cov(&self, x0: f32) -> f32 {
        if self.r <= 0.0 {
            return 0.0;
        }
        let x1 = x0 + 1.0;
        if !self.straddles_y {
            if x1 <= 0.0 {
                return self.quad_pre(-x1, -x0).clamp(0.0, 1.0);
            }
            if x0 >= 0.0 {
                return self.quad_pre(x0, x1).clamp(0.0, 1.0);
            }
            return (self.quad_pre(0.0, -x0) + self.quad_pre(0.0, x1)).clamp(0.0, 1.0);
        }
        let area = if x0 < 0.0 && x1 > 0.0 {
            self.quad_any(0.0, -x0, 0.0, -self.y0)
                + self.quad_any(0.0, x1, 0.0, -self.y0)
                + self.quad_any(0.0, -x0, 0.0, self.y1)
                + self.quad_any(0.0, x1, 0.0, self.y1)
        } else {
            let (a, b) = if x1 <= 0.0 { (-x1, -x0) } else { (x0, x1) };
            self.quad_any(a, b, 0.0, -self.y0) + self.quad_any(a, b, 0.0, self.y1)
        };
        area.clamp(0.0, 1.0)
    }
}

/// Exact area of the intersection of the first-quadrant rectangle `[a, b] x [c, d]`
/// (`0 <= a < b`, `0 <= c < d`) with the disk `x^2 + y^2 <= r2`.
#[inline(always)]
fn quad_disk_area(a: f64, b: f64, c: f64, d: f64, r: f64, r2: f64) -> f64 {
    let a2 = a * a;
    let c2 = c * c;
    if a2 + c2 >= r2 {
        return 0.0;
    }
    let b2 = b * b;
    let d2 = d * d;
    if b2 + d2 <= r2 {
        return (b - a) * (d - c);
    }
    let (px0, py0) = if a2 + d2 > r2 { (a, (r2 - a2).max(0.0).sqrt()) } else { ((r2 - d2).max(0.0).sqrt(), d) };
    let (px1, py1) = if b2 + c2 < r2 { (b, (r2 - b2).max(0.0).sqrt()) } else { ((r2 - c2).max(0.0).sqrt(), c) };
    let poly = (px0 - a) * (d - c) + 0.5 * (px1 - px0) * ((py0 - c) + (py1 - c));
    let dx = px1 - px0;
    let dy = py0 - py1;
    let l2 = dx * dx + dy * dy;
    let l = l2.sqrt();
    let seg = if l < 0.7 * r {
        let u = l2 / r2;
        l * u * r * (1.0 / 12.0 + u * (1.0 / 160.0 + u * (1.0 / 1792.0)))
    } else {
        let s = (0.5 * l / r).min(1.0);
        r2 * s.asin() - 0.5 * l * (r2 - 0.25 * l2).max(0.0).sqrt()
    };
    poly + seg
}

/// Exact analytical coverage in `0..=1` of pixel `[px, px+1] x [py, py+1]` by the
/// disk centered at `(cx, cy)` with radius `r` (`r2 = r * r`).
#[inline(always)]
fn disk_px_cov(cx: f64, cy: f64, r: f64, r2: f64, px: usize, py: usize) -> f32 {
    let x0 = px as f64 - cx;
    let x1 = x0 + 1.0;
    let y0 = py as f64 - cy;
    let y1 = y0 + 1.0;
    let nx = if x0 > 0.0 {
        x0
    } else if x1 < 0.0 {
        -x1
    } else {
        0.0
    };
    let ny = if y0 > 0.0 {
        y0
    } else if y1 < 0.0 {
        -y1
    } else {
        0.0
    };
    if nx * nx + ny * ny >= r2 {
        return 0.0;
    }
    let fx = x0.abs().max(x1.abs());
    let fy = y0.abs().max(y1.abs());
    if fx * fx + fy * fy <= r2 {
        return 1.0;
    }
    let mut area = 0.0;
    if x0 < 0.0 && x1 > 0.0 {
        if y0 < 0.0 && y1 > 0.0 {
            area += quad_disk_area(0.0, -x0, 0.0, -y0, r, r2);
            area += quad_disk_area(0.0, x1, 0.0, -y0, r, r2);
            area += quad_disk_area(0.0, -x0, 0.0, y1, r, r2);
            area += quad_disk_area(0.0, x1, 0.0, y1, r, r2);
        } else {
            let (c, d) = if y1 <= 0.0 { (-y1, -y0) } else { (y0, y1) };
            area += quad_disk_area(0.0, -x0, c, d, r, r2);
            area += quad_disk_area(0.0, x1, c, d, r, r2);
        }
    } else {
        let (a, b) = if x1 <= 0.0 { (-x1, -x0) } else { (x0, x1) };
        if y0 < 0.0 && y1 > 0.0 {
            area += quad_disk_area(a, b, 0.0, -y0, r, r2);
            area += quad_disk_area(a, b, 0.0, y1, r, r2);
        } else {
            let (c, d) = if y1 <= 0.0 { (-y1, -y0) } else { (y0, y1) };
            area += quad_disk_area(a, b, c, d, r, r2);
        }
    }
    (area as f32).clamp(0.0, 1.0)
}

#[inline(always)]
fn over_premul(dst: &mut [f32; 4], src: [f32; 4], cov: f32) {
    let sa = src[3] * cov;
    if sa >= 1.0 {
        *dst = src;
        return;
    }
    let inv = 1.0 - sa;
    dst[0] = src[0] * cov + dst[0] * inv;
    dst[1] = src[1] * cov + dst[1] * inv;
    dst[2] = src[2] * cov + dst[2] * inv;
    dst[3] = sa + dst[3] * inv;
}

/// Draws a solid-filled and/or solid-stroked circle (`Normal` + `Over`, no clip)
/// with exact analytical pixel-circle intersection area in a single pass.
/// `fill` and `stroke` are premultiplied RGBA with opacity already applied.
#[allow(clippy::too_many_arguments)]
pub fn draw_circle_solid(
    layer: &mut doodla_core::Layer,
    cx: f64,
    cy: f64,
    r_fill: f64,
    fill: Option<[f32; 4]>,
    r_out: f64,
    r_in: f64,
    stroke: Option<[f32; 4]>,
) {
    let r_max = match (fill.is_some(), stroke.is_some()) {
        (true, true) => r_out.max(r_fill),
        (true, false) => r_fill,
        (false, true) => r_out,
        (false, false) => return,
    };
    if r_max <= 0.0 || !cx.is_finite() || !cy.is_finite() || !r_max.is_finite() {
        return;
    }
    let lw = layer.width;
    let lh = layer.height;
    let y0 = (cy - r_max).floor().max(0.0) as usize;
    let y1 = (cy + r_max).ceil().min(lh as f64).max(0.0) as usize;
    if y0 >= y1 {
        return;
    }
    let r_max2 = r_max * r_max;
    let r_fill2 = r_fill * r_fill;
    let r_out2 = r_out * r_out;
    let r_in2 = r_in * r_in;
    let r_core = if stroke.is_some() { r_in } else { r_fill };
    let r_core2 = r_core * r_core;
    let row_len = lw * 4;
    let use_f32 = r_max <= 128.0;

    let paint_row = |py: usize, row: &mut [f32]| {
        let ry0 = py as f64 - cy;
        let ry1 = ry0 + 1.0;
        let ny = if ry0 > 0.0 {
            ry0
        } else if ry1 < 0.0 {
            -ry1
        } else {
            0.0
        };
        let d2 = r_max2 - ny * ny;
        if d2 <= 0.0 {
            return;
        }
        let hx = d2.sqrt();
        let x0 = (cx - hx).floor().max(0.0) as usize;
        let x1 = (cx + hx).ceil().min(lw as f64).max(0.0) as usize;
        if x0 >= x1 {
            return;
        }
        let fy = ry0.abs().max(ry1.abs());
        let (xi0, xi1) = if fy < r_core {
            let hc = (r_core2 - fy * fy).sqrt();
            let a = (cx - hc).ceil().max(x0 as f64).min(x1 as f64) as usize;
            let b = (cx + hc).floor().max(a as f64).min(x1 as f64) as usize;
            (a, b)
        } else {
            (x1, x1)
        };

        if use_f32 {
            let y0f = ry0 as f32;
            let y1f = ry1 as f32;
            let dr_out = DiskRow::new(r_out as f32, y0f, y1f);
            let dr_in = DiskRow::new(r_in as f32, y0f, y1f);
            let dr_fill = DiskRow::new(r_fill as f32, y0f, y1f);
            let paint_border_f32 = |row: &mut [f32], xs: std::ops::Range<usize>| match (fill, stroke) {
                (Some(fc), Some(sc)) => {
                    for px in xs {
                        let x0f = (px as f64 - cx) as f32;
                        let cov_out = dr_out.cov(x0f);
                        if cov_out <= 0.0 {
                            continue;
                        }
                        let cov_in = dr_in.cov(x0f);
                        let cov_s = (cov_out - cov_in).max(0.0);
                        let off = px * 4;
                        if sc[3] >= 1.0 && cov_s >= 1.0 {
                            row[off..off + 4].copy_from_slice(&sc);
                            continue;
                        }
                        let cov_f = dr_fill.cov(x0f);
                        let mut d = [row[off], row[off + 1], row[off + 2], row[off + 3]];
                        if cov_f > 0.0 {
                            over_premul(&mut d, fc, cov_f);
                        }
                        if cov_s > 0.0 {
                            over_premul(&mut d, sc, cov_s);
                        }
                        row[off..off + 4].copy_from_slice(&d);
                    }
                }
                (Some(fc), None) => {
                    for px in xs {
                        let cov = dr_fill.cov((px as f64 - cx) as f32);
                        if cov <= 0.0 {
                            continue;
                        }
                        let off = px * 4;
                        if fc[3] >= 1.0 && cov >= 1.0 {
                            row[off..off + 4].copy_from_slice(&fc);
                        } else {
                            let mut d = [row[off], row[off + 1], row[off + 2], row[off + 3]];
                            over_premul(&mut d, fc, cov);
                            row[off..off + 4].copy_from_slice(&d);
                        }
                    }
                }
                (None, Some(sc)) => {
                    for px in xs {
                        let x0f = (px as f64 - cx) as f32;
                        let cov_out = dr_out.cov(x0f);
                        if cov_out <= 0.0 {
                            continue;
                        }
                        let cov_s = (cov_out - dr_in.cov(x0f)).max(0.0);
                        if cov_s <= 0.0 {
                            continue;
                        }
                        let off = px * 4;
                        if sc[3] >= 1.0 && cov_s >= 1.0 {
                            row[off..off + 4].copy_from_slice(&sc);
                        } else {
                            let mut d = [row[off], row[off + 1], row[off + 2], row[off + 3]];
                            over_premul(&mut d, sc, cov_s);
                            row[off..off + 4].copy_from_slice(&d);
                        }
                    }
                }
                (None, None) => {}
            };
            paint_border_f32(row, x0..xi0);
            if xi0 < xi1 {
                if let Some(fc) = fill {
                    let slice = &mut row[xi0 * 4..xi1 * 4];
                    if fc[3] >= 1.0 {
                        for dst in slice.chunks_exact_mut(4) {
                            dst.copy_from_slice(&fc);
                        }
                    } else if fc[3] > 0.0 {
                        let inv = 1.0 - fc[3];
                        for dst in slice.chunks_exact_mut(4) {
                            dst[0] = fc[0] + dst[0] * inv;
                            dst[1] = fc[1] + dst[1] * inv;
                            dst[2] = fc[2] + dst[2] * inv;
                            dst[3] = fc[3] + dst[3] * inv;
                        }
                    }
                }
            }
            paint_border_f32(row, xi1..x1);
            return;
        }

        // Helper closure for border pixels.
        let paint_border = |row: &mut [f32], xs: std::ops::Range<usize>| match (fill, stroke) {
            (Some(fc), Some(sc)) => {
                for px in xs {
                    let cov_out = disk_px_cov(cx, cy, r_out, r_out2, px, py);
                    if cov_out <= 0.0 {
                        continue;
                    }
                    let cov_in = if r_in > 0.0 { disk_px_cov(cx, cy, r_in, r_in2, px, py) } else { 0.0 };
                    let cov_s = (cov_out - cov_in).max(0.0);
                    let off = px * 4;
                    if sc[3] >= 1.0 && cov_s >= 1.0 {
                        row[off..off + 4].copy_from_slice(&sc);
                        continue;
                    }
                    let cov_f = if r_fill > 0.0 { disk_px_cov(cx, cy, r_fill, r_fill2, px, py) } else { 0.0 };
                    let mut d = [row[off], row[off + 1], row[off + 2], row[off + 3]];
                    if cov_f > 0.0 {
                        over_premul(&mut d, fc, cov_f);
                    }
                    if cov_s > 0.0 {
                        over_premul(&mut d, sc, cov_s);
                    }
                    row[off..off + 4].copy_from_slice(&d);
                }
            }
            (Some(fc), None) => {
                for px in xs {
                    let cov = disk_px_cov(cx, cy, r_fill, r_fill2, px, py);
                    if cov <= 0.0 {
                        continue;
                    }
                    let off = px * 4;
                    if fc[3] >= 1.0 && cov >= 1.0 {
                        row[off..off + 4].copy_from_slice(&fc);
                    } else {
                        let mut d = [row[off], row[off + 1], row[off + 2], row[off + 3]];
                        over_premul(&mut d, fc, cov);
                        row[off..off + 4].copy_from_slice(&d);
                    }
                }
            }
            (None, Some(sc)) => {
                for px in xs {
                    let cov_out = disk_px_cov(cx, cy, r_out, r_out2, px, py);
                    if cov_out <= 0.0 {
                        continue;
                    }
                    let cov_in = if r_in > 0.0 { disk_px_cov(cx, cy, r_in, r_in2, px, py) } else { 0.0 };
                    let cov_s = (cov_out - cov_in).max(0.0);
                    if cov_s <= 0.0 {
                        continue;
                    }
                    let off = px * 4;
                    if sc[3] >= 1.0 && cov_s >= 1.0 {
                        row[off..off + 4].copy_from_slice(&sc);
                    } else {
                        let mut d = [row[off], row[off + 1], row[off + 2], row[off + 3]];
                        over_premul(&mut d, sc, cov_s);
                        row[off..off + 4].copy_from_slice(&d);
                    }
                }
            }
            (None, None) => {}
        };

        paint_border(row, x0..xi0);
        if xi0 < xi1 {
            if let Some(fc) = fill {
                let slice = &mut row[xi0 * 4..xi1 * 4];
                if fc[3] >= 1.0 {
                    for dst in slice.chunks_exact_mut(4) {
                        dst.copy_from_slice(&fc);
                    }
                } else if fc[3] > 0.0 {
                    let inv = 1.0 - fc[3];
                    for dst in slice.chunks_exact_mut(4) {
                        dst[0] = fc[0] + dst[0] * inv;
                        dst[1] = fc[1] + dst[1] * inv;
                        dst[2] = fc[2] + dst[2] * inv;
                        dst[3] = fc[3] + dst[3] * inv;
                    }
                }
            }
        }
        paint_border(row, xi1..x1);
    };

    let nrows = y1 - y0;
    let approx_area = nrows * ((r_max * 2.0) as usize).min(lw);
    let rows = &mut layer.data[y0 * row_len..y1 * row_len];
    if approx_area >= PAR_MIN_AREA && nrows >= BAND {
        par::bands_mut(rows, row_len, BAND, |band_y, band| {
            for (r, row) in band.chunks_exact_mut(row_len).enumerate() {
                paint_row(y0 + band_y + r, row);
            }
        });
    } else {
        for (r, row) in rows.chunks_exact_mut(row_len).enumerate() {
            paint_row(y0 + r, row);
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cov(r: &mut Rasterizer, w: usize, h: usize, rule: FillRule) -> Vec<f32> {
        let mut out = vec![0.0f32; w * h];
        r.render(&mut out, w, h, rule, |_, x0, c, row| row[x0..x0 + c.len()].copy_from_slice(c));
        assert!(r.acc.iter().all(|&v| v == 0.0), "acc must stay zeroed after render");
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
        // Off the left and right edges (both small stack path and large sparse path).
        for size in [4usize, 64] {
            let mut r3 = Rasterizer::new();
            r3.reset(size);
            let s = size as f64;
            r3.add_polygon(&[
                Point::new(-3.0, 0.0),
                Point::new(s + 5.0, 0.0),
                Point::new(s + 5.0, s),
                Point::new(-3.0, s),
            ]);
            let c = cov(&mut r3, size, size, FillRule::NonZero);
            assert!(c.iter().all(|&v| (v - 1.0).abs() < 1e-6), "size {size}");
        }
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

    #[test]
    fn add_ellipse_xf_keeps_area_and_reuses_acc() {
        let mut r = Rasterizer::new();
        r.reset(64);
        r.add_ellipse_xf(32.3, 31.7, 15.0, 10.0, 64, Affine::IDENTITY, false);
        let c = cov(&mut r, 64, 64, FillRule::NonZero);
        let total: f32 = c.iter().sum();
        assert!((total - std::f32::consts::PI * 150.0).abs() < 0.2, "{total}");
    }
}
