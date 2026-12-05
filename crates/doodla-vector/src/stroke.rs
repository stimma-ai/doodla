//! Strokes: flattening paths to polylines, dashing, and turning a polyline with a
//! (possibly varying) width into a closed outline that is then filled nonzero.
//!
//! The outline of each polyline is one contour: the left offset forward, an end cap,
//! the left offset of the reversed polyline, and a start cap. On the inner side of a
//! turn the outline either meets at the offsets' intersection or routes through the
//! centerline vertex, so every region the stroke covers has a nonzero winding number
//! and overlaps never cancel. Widths that change along the path use offsets tangent to
//! the disks at each vertex, so the outline is the true envelope of a disk of varying
//! radius swept along the path.

use kurbo::{BezPath, ParamCurve, ParamCurveDeriv, PathEl, PathSeg, Point, Vec2};

/// The end of an open stroke.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Cap {
    /// Flat, at the endpoint.
    Butt,
    /// Flat, extended past the endpoint by half the width (p5 `PROJECT`).
    Square,
    /// A half disk.
    #[default]
    Round,
}

impl Cap {
    /// Parses p5 and SVG names: `round`, `square`/`project`, `butt`.
    pub fn parse(s: &str) -> Option<Cap> {
        match s.to_ascii_lowercase().as_str() {
            "round" => Some(Cap::Round),
            "square" | "project" => Some(Cap::Square),
            "butt" | "flat" => Some(Cap::Butt),
            _ => None,
        }
    }
}

/// How a stroke turns a corner.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Join {
    /// A sharp point, beveled past the miter limit.
    #[default]
    Miter,
    /// A flat cut.
    Bevel,
    /// A circular arc.
    Round,
}

impl Join {
    /// Parses `miter`, `bevel`, `round`.
    pub fn parse(s: &str) -> Option<Join> {
        match s.to_ascii_lowercase().as_str() {
            "miter" => Some(Join::Miter),
            "bevel" => Some(Join::Bevel),
            "round" => Some(Join::Round),
            _ => None,
        }
    }
}

/// Everything about a stroke except its paint.
#[derive(Clone, Debug, PartialEq)]
pub struct StrokeStyle {
    /// Width in the path's units.
    pub width: f64,
    /// Ends of open subpaths and dashes.
    pub cap: Cap,
    /// Corners.
    pub join: Join,
    /// Longest miter, as a multiple of the width, before it is beveled.
    pub miter_limit: f64,
    /// Alternating dash and gap lengths in the path's units; empty for a solid line.
    pub dash: Vec<f64>,
    /// How far into the dash pattern the stroke starts.
    pub dash_offset: f64,
}

impl Default for StrokeStyle {
    fn default() -> Self {
        Self { width: 1.0, cap: Cap::Round, join: Join::Miter, miter_limit: 10.0, dash: Vec::new(), dash_offset: 0.0 }
    }
}

/// A flattened subpath. `corner[i]` marks vertices where two path segments meet at an
/// angle (joins apply there); other vertices are inside a smooth curve.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Polyline {
    /// Vertices.
    pub pts: Vec<Point>,
    /// Whether each vertex is a corner.
    pub corner: Vec<bool>,
    /// Whether the last vertex connects back to the first.
    pub closed: bool,
}

impl Polyline {
    /// An open or closed polyline whose every vertex is a corner.
    pub fn from_points(pts: Vec<Point>, closed: bool) -> Self {
        let corner = vec![true; pts.len()];
        Self { pts, corner, closed }
    }

    /// An open or closed polyline whose vertices are all smooth (a sampled curve).
    pub fn smooth(pts: Vec<Point>, closed: bool) -> Self {
        let corner = vec![false; pts.len()];
        Self { pts, corner, closed }
    }

    /// Total length, including the closing segment of a closed polyline.
    pub fn length(&self) -> f64 {
        let mut l: f64 = self.pts.windows(2).map(|w| (w[1] - w[0]).hypot()).sum();
        if self.closed && self.pts.len() > 1 {
            l += (self.pts[0] - self.pts[self.pts.len() - 1]).hypot();
        }
        l
    }

    fn push(&mut self, p: Point, corner: bool) {
        if let Some(last) = self.pts.last() {
            if (p - *last).hypot2() < 1e-18 {
                if corner {
                    *self.corner.last_mut().unwrap() = true;
                }
                return;
            }
        }
        self.pts.push(p);
        self.corner.push(corner);
    }
}

fn seg_tangents(seg: &PathSeg) -> (Vec2, Vec2) {
    let d = |s: &PathSeg, t: f64| -> Vec2 {
        match s {
            PathSeg::Line(l) => l.p1 - l.p0,
            PathSeg::Quad(q) => q.deriv().eval(t).to_vec2(),
            PathSeg::Cubic(c) => c.deriv().eval(t).to_vec2(),
        }
    };
    let mut a = d(seg, 0.0);
    let mut b = d(seg, 1.0);
    // Degenerate control points: fall back to the chord toward the far end.
    if a.hypot2() < 1e-18 {
        a = seg.eval(0.01) - seg.eval(0.0);
    }
    if b.hypot2() < 1e-18 {
        b = seg.eval(1.0) - seg.eval(0.99);
    }
    (a, b)
}

fn smooth_turn(a: Vec2, b: Vec2) -> bool {
    let (la, lb) = (a.hypot(), b.hypot());
    la > 0.0 && lb > 0.0 && a.dot(b) / (la * lb) > 0.9995
}

/// Flattens a path into polylines with at most `tol` error, marking corners.
pub fn flatten(path: &BezPath, tol: f64) -> Vec<Polyline> {
    let mut out = Vec::new();
    let mut cur = Polyline::default();
    let mut start = Point::ZERO;
    let mut pos = Point::ZERO;
    let mut first_tan: Option<Vec2> = None;
    let mut last_tan: Option<Vec2> = None;
    let finish = |cur: &mut Polyline, out: &mut Vec<Polyline>| {
        if !cur.pts.is_empty() {
            out.push(std::mem::take(cur));
        }
    };
    for el in path.elements() {
        let seg = match *el {
            PathEl::MoveTo(p) => {
                finish(&mut cur, &mut out);
                cur.push(p, true);
                start = p;
                pos = p;
                first_tan = None;
                last_tan = None;
                continue;
            }
            PathEl::ClosePath => {
                if cur.pts.is_empty() {
                    continue;
                }
                if (pos - start).hypot2() > 1e-18 {
                    let t = start - pos;
                    if let Some(lt) = last_tan {
                        if smooth_turn(lt, t) {
                            *cur.corner.last_mut().unwrap() = false;
                        }
                    }
                    cur.push(start, true);
                    last_tan = Some(t);
                }
                // The closing vertex duplicates the start; drop it and decide the start's
                // corner from the tangents on either side.
                if cur.pts.len() > 1 && (cur.pts[cur.pts.len() - 1] - cur.pts[0]).hypot2() < 1e-18 {
                    cur.pts.pop();
                    cur.corner.pop();
                }
                if let (Some(a), Some(b)) = (last_tan, first_tan) {
                    cur.corner[0] = !smooth_turn(a, b);
                }
                cur.closed = true;
                finish(&mut cur, &mut out);
                pos = start;
                first_tan = None;
                last_tan = None;
                continue;
            }
            PathEl::LineTo(p) => PathSeg::Line(kurbo::Line::new(pos, p)),
            PathEl::QuadTo(a, b) => PathSeg::Quad(kurbo::QuadBez::new(pos, a, b)),
            PathEl::CurveTo(a, b, c) => PathSeg::Cubic(kurbo::CubicBez::new(pos, a, b, c)),
        };
        if cur.pts.is_empty() {
            cur.push(pos, true);
        }
        let (t0, t1) = seg_tangents(&seg);
        if let Some(lt) = last_tan {
            if smooth_turn(lt, t0) {
                *cur.corner.last_mut().unwrap() = false;
            }
        }
        if first_tan.is_none() {
            first_tan = Some(t0);
        }
        match seg {
            PathSeg::Line(l) => cur.push(l.p1, true),
            _ => {
                let end = seg.end();
                let el = seg.as_path_el();
                let tol = crate::raster::seg_tolerance(pos, &el, tol);
                kurbo::flatten([PathEl::MoveTo(pos), el], tol, |e| {
                    if let PathEl::LineTo(p) = e {
                        if p != end {
                            cur.push(p, false);
                        }
                    }
                });
                cur.push(end, true);
            }
        }
        last_tan = Some(t1);
        pos = seg.end();
    }
    finish(&mut cur, &mut out);
    out
}

/// Number of steps for an arc of `angle` radians at radius `r` with error `tol`.
#[inline]
fn arc_steps(angle: f64, r: f64, tol: f64) -> usize {
    if r <= tol {
        return (angle.abs() / std::f64::consts::FRAC_PI_2).ceil().max(1.0) as usize;
    }
    let step = 2.0 * (1.0 - tol / r).acos();
    (angle.abs() / step.max(1e-3)).ceil().clamp(1.0, 1000.0) as usize
}

/// Pushes points on the arc around `c` from direction `a0` turning by `sweep` radians,
/// excluding the start and including the end.
fn push_arc(out: &mut Vec<Point>, c: Point, r: f64, a0: f64, sweep: f64, tol: f64) {
    let n = arc_steps(sweep, r, tol);
    for i in 1..=n {
        let a = a0 + sweep * i as f64 / n as f64;
        out.push(c + Vec2::new(a.cos(), a.sin()) * r);
    }
}

fn line_intersect(a0: Point, a1: Point, b0: Point, b1: Point) -> Option<(f64, f64)> {
    let da = a1 - a0;
    let db = b1 - b0;
    let den = da.cross(db);
    if den.abs() < 1e-12 * da.hypot() * db.hypot() || den == 0.0 {
        return None;
    }
    let w = b0 - a0;
    Some((w.cross(db) / den, w.cross(da) / den))
}

/// One segment's offset geometry.
#[derive(Clone, Copy)]
struct Seg {
    a: Point,
    b: Point,
    ra: f64,
    rb: f64,
    t: Vec2,
    /// Unit offset direction on the left, corrected for the change in radius.
    ml: Vec2,
}

impl Seg {
    fn new(a: Point, b: Point, ra: f64, rb: f64) -> Self {
        let d = b - a;
        let len = d.hypot();
        let t = d / len;
        let n = Vec2::new(-t.y, t.x);
        let s = ((rb - ra) / len).clamp(-0.98, 0.98);
        let c = (1.0 - s * s).sqrt();
        Self { a, b, ra, rb, t, ml: n * c - t * s }
    }
    fn left_a(&self) -> Point {
        self.a + self.ml * self.ra
    }
    fn left_b(&self) -> Point {
        self.b + self.ml * self.rb
    }
}

/// The left offset of a polyline's segments with joins, as a point list. For a closed
/// polyline the list is a closed loop.
fn left_side(segs: &[Seg], corners: &[bool], closed: bool, style: &StrokeStyle, tol: f64, out: &mut Vec<Point>) {
    let m = segs.len();
    let start = out.len();
    if closed {
        out.push(segs[m - 1].left_b());
    } else {
        out.push(segs[0].left_a());
    }
    let mut prev_w = 0.0;
    for i in 0..m {
        let s = segs[i];
        if i > 0 || closed {
            let p = segs[(i + m - 1) % m];
            prev_w = join(out, start, &p, &s, corners[i], prev_w, style, tol);
        }
        out.push(s.left_b());
    }
    if closed {
        // The loop ends where it began (at the first point, which a join may have moved).
        out.pop();
    }
}

/// Adds the left-side join at the vertex between `p` and `s`, after `p`'s end point.
/// `prev_w` is where along `p`'s offset edge the outline currently starts (0..1).
/// Returns where along `s`'s offset edge the outline continues from.
#[allow(clippy::too_many_arguments)]
fn join(
    out: &mut Vec<Point>,
    start: usize,
    p: &Seg,
    s: &Seg,
    corner: bool,
    prev_w: f64,
    style: &StrokeStyle,
    tol: f64,
) -> f64 {
    let v = s.a;
    let r = s.ra;
    let turn = p.t.cross(s.t);
    let cos = p.t.dot(s.t).clamp(-1.0, 1.0);
    let a_next = s.left_a();
    if turn > 0.0 || (turn == 0.0 && cos > 0.0) {
        // Left is the inner side: meet at the offsets' intersection when it lies on both,
        // otherwise go through the centerline vertex.
        if let Some((u, w)) = line_intersect(p.left_a(), p.left_b(), s.left_a(), s.left_b()) {
            if u >= prev_w && u <= 1.0 && (0.0..=1.0).contains(&w) && out.len() > start {
                let q = p.left_a() + (p.left_b() - p.left_a()) * u;
                *out.last_mut().unwrap() = q;
                return w;
            }
        }
        if turn != 0.0 || cos < 0.0 {
            out.push(v);
        }
        out.push(a_next);
        return 0.0;
    }
    // Left is the outer side.
    let join = if corner { style.join } else { Join::Round };
    match join {
        Join::Round => {
            let a0 = p.ml.y.atan2(p.ml.x);
            let a1 = s.ml.y.atan2(s.ml.x);
            let mut sweep = a1 - a0;
            // The outer arc turns the same way as the path (clockwise in math terms here).
            while sweep > 0.0 {
                sweep -= std::f64::consts::TAU;
            }
            while sweep <= -std::f64::consts::TAU {
                sweep += std::f64::consts::TAU;
            }
            push_arc(out, v, r, a0, sweep, tol);
        }
        Join::Miter => {
            // Miter length over width is 1 / sin(theta / 2), theta the angle between
            // the segments; cos(theta) = -cos(turn).
            let half = ((1.0 - (-cos)) / 2.0).max(0.0).sqrt();
            if half > 0.0 && 1.0 / half <= style.miter_limit {
                if let Some((u, _)) = line_intersect(p.left_a(), p.left_b(), s.left_a(), s.left_b()) {
                    out.push(p.left_a() + (p.left_b() - p.left_a()) * u);
                }
            }
            out.push(a_next);
        }
        Join::Bevel => out.push(a_next),
    }
    0.0
}

/// Adds the cap at the end of `s` (from its left end to its right end).
fn cap(out: &mut Vec<Point>, s: &Seg, style: &StrokeStyle, tol: f64) {
    let v = s.b;
    let r = s.rb;
    let n = Vec2::new(-s.t.y, s.t.x);
    match style.cap {
        Cap::Butt => {}
        Cap::Square => {
            out.push(v + (n + s.t) * r);
            out.push(v + (s.t - n) * r);
        }
        Cap::Round => {
            // From the left offset direction around the front to the mirrored right one.
            let ml = s.ml;
            let mr = ml - n * (2.0 * ml.dot(n));
            let a0 = ml.y.atan2(ml.x);
            let a1 = mr.y.atan2(mr.x);
            let mut sweep = a1 - a0;
            while sweep > 0.0 {
                sweep -= std::f64::consts::TAU;
            }
            push_arc(out, v, r, a0, sweep, tol);
            out.pop();
        }
    }
}

fn segments(pts: &[Point], radii: &[f64], closed: bool) -> Vec<Seg> {
    let n = pts.len();
    let m = if closed { n } else { n - 1 };
    (0..m).map(|i| Seg::new(pts[i], pts[(i + 1) % n], radii[i], radii[(i + 1) % n])).collect()
}

/// Outlines one polyline with per-vertex half widths `radii`, calling `emit` with each
/// closed contour (in the polyline's coordinates). Fill the contours nonzero.
pub fn outline(pl: &Polyline, radii: &[f64], style: &StrokeStyle, tol: f64, emit: &mut dyn FnMut(&[Point])) {
    let n = pl.pts.len();
    if n == 0 {
        return;
    }
    let mut pts = pl.pts.clone();
    let mut radii = radii.to_vec();
    let mut corners = pl.corner.clone();
    let mut closed = pl.closed;
    if closed && n > 1 && (pts[0] - pts[n - 1]).hypot2() < 1e-18 {
        pts.pop();
        radii.pop();
        corners.pop();
    }
    if pts.len() == 2 && closed {
        closed = false;
        pts.push(pts[0]);
        radii.push(radii[0]);
        corners.push(true);
    }
    let rmax = radii.iter().cloned().fold(0.0, f64::max);
    if rmax <= 0.0 {
        return;
    }
    if pts.len() == 1 || pts.iter().all(|p| (*p - pts[0]).hypot2() < 1e-18) {
        dot(pts[0], radii[0], style.cap, tol, emit);
        return;
    }
    let mut buf = Vec::with_capacity(pts.len() * 4 + 16);
    if closed {
        let segs = segments(&pts, &radii, true);
        left_side(&segs, &corners, true, style, tol, &mut buf);
        emit(&buf);
        buf.clear();
        let rp: Vec<Point> = pts.iter().rev().copied().collect();
        let rr: Vec<f64> = radii.iter().rev().copied().collect();
        // Vertex i of the reversed loop is vertex n-1-i; its segment list starts there.
        let rc: Vec<bool> = corners.iter().rev().copied().collect();
        let segs = segments(&rp, &rr, true);
        left_side(&segs, &rc, true, style, tol, &mut buf);
        emit(&buf);
        return;
    }
    let segs = segments(&pts, &radii, false);
    left_side(&segs, &corners, false, style, tol, &mut buf);
    cap(&mut buf, segs.last().unwrap(), style, tol);
    let rp: Vec<Point> = pts.iter().rev().copied().collect();
    let rr: Vec<f64> = radii.iter().rev().copied().collect();
    let rc: Vec<bool> = corners.iter().rev().copied().collect();
    let rsegs = segments(&rp, &rr, false);
    left_side(&rsegs, &rc, false, style, tol, &mut buf);
    cap(&mut buf, rsegs.last().unwrap(), style, tol);
    emit(&buf);
}

/// A stroked point: a disk or square of radius `r`.
fn dot(c: Point, r: f64, cap: Cap, tol: f64, emit: &mut dyn FnMut(&[Point])) {
    match cap {
        Cap::Butt => {}
        Cap::Square => emit(&[
            Point::new(c.x - r, c.y - r),
            Point::new(c.x + r, c.y - r),
            Point::new(c.x + r, c.y + r),
            Point::new(c.x - r, c.y + r),
        ]),
        Cap::Round => {
            let mut pts = Vec::new();
            let n = arc_steps(std::f64::consts::TAU, r, tol).max(8);
            for i in 0..n {
                let a = std::f64::consts::TAU * i as f64 / n as f64;
                pts.push(c + Vec2::new(a.cos(), a.sin()) * r);
            }
            emit(&pts);
        }
    }
}

/// Splits polylines into dashes. `pattern` alternates on and off lengths; `offset`
/// shifts where the pattern starts. Each subpath restarts the pattern. Per-vertex
/// values in `radii` are interpolated at dash ends.
pub fn dash(lines: &[(Polyline, Vec<f64>)], pattern: &[f64], offset: f64) -> Vec<(Polyline, Vec<f64>)> {
    let total: f64 = pattern.iter().sum();
    if pattern.is_empty() || total <= 0.0 || pattern.iter().any(|v| *v < 0.0 || !v.is_finite()) {
        return lines.to_vec();
    }
    let pattern: Vec<f64> = if pattern.len() % 2 == 1 { pattern.repeat(2) } else { pattern.to_vec() };
    let mut out = Vec::new();
    for (pl, radii) in lines {
        let mut pts = pl.pts.clone();
        let mut rs = radii.clone();
        let mut cs = pl.corner.clone();
        if pl.closed && !pts.is_empty() {
            pts.push(pts[0]);
            rs.push(rs[0]);
            cs.push(cs[0]);
        }
        // Position in the pattern.
        let mut idx = 0;
        let mut left = pattern[0];
        let mut o = offset.rem_euclid(total);
        while o > 0.0 {
            if o >= left {
                o -= left;
                idx = (idx + 1) % pattern.len();
                left = pattern[idx];
            } else {
                left -= o;
                o = 0.0;
            }
        }
        let mut on = idx % 2 == 0;
        let mut cur: Option<(Polyline, Vec<f64>)> = on.then(|| (Polyline::default(), Vec::new()));
        if let Some((c, r)) = cur.as_mut() {
            if !pts.is_empty() {
                c.push(pts[0], true);
                r.push(rs[0]);
            }
        }
        for i in 1..pts.len() {
            let (a, b) = (pts[i - 1], pts[i]);
            let len = (b - a).hypot();
            let mut s = 0.0;
            while len - s > left {
                s += left;
                let t = s / len;
                let p = a.lerp(b, t);
                let r = rs[i - 1] + (rs[i] - rs[i - 1]) * t;
                if on {
                    if let Some((mut c, mut rr)) = cur.take() {
                        c.push(p, true);
                        if c.pts.len() > rr.len() {
                            rr.push(r);
                        }
                        out.push((c, rr));
                    }
                } else {
                    let mut c = Polyline::default();
                    c.push(p, true);
                    cur = Some((c, vec![r]));
                }
                on = !on;
                idx = (idx + 1) % pattern.len();
                left = pattern[idx];
            }
            left -= len - s;
            if on {
                if let Some((c, rr)) = cur.as_mut() {
                    let before = c.pts.len();
                    c.push(b, cs[i]);
                    if c.pts.len() > before {
                        rr.push(rs[i]);
                    }
                }
            }
        }
        if let Some((c, rr)) = cur.take() {
            if c.pts.len() > 1 {
                out.push((c, rr));
            }
        }
    }
    out
}

/// Inserts vertices so no segment is longer than `max_len`, keeping corner flags.
pub fn densify(pl: &Polyline, max_len: f64) -> Polyline {
    let n = pl.pts.len();
    if n < 2 || max_len <= 0.0 {
        return pl.clone();
    }
    let mut out = Polyline { closed: pl.closed, ..Default::default() };
    let m = if pl.closed { n } else { n - 1 };
    for i in 0..m {
        let (a, b) = (pl.pts[i], pl.pts[(i + 1) % n]);
        out.pts.push(a);
        out.corner.push(pl.corner[i]);
        let k = ((b - a).hypot() / max_len).ceil() as usize;
        for j in 1..k {
            out.pts.push(a.lerp(b, j as f64 / k as f64));
            out.corner.push(false);
        }
    }
    if !pl.closed {
        out.pts.push(pl.pts[n - 1]);
        out.corner.push(pl.corner[n - 1]);
    }
    out
}

/// Arc length at every vertex of a polyline (the closing segment is not included).
pub fn cumulative_lengths(pts: &[Point]) -> Vec<f64> {
    let mut out = Vec::with_capacity(pts.len());
    let mut s = 0.0;
    for (i, p) in pts.iter().enumerate() {
        if i > 0 {
            s += (*p - pts[i - 1]).hypot();
        }
        out.push(s);
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::raster::{FillRule, Rasterizer};

    fn area(pl: &Polyline, r: f64, style: &StrokeStyle) -> f32 {
        let mut ras = Rasterizer::new();
        ras.reset(200);
        let radii = vec![r; pl.pts.len()];
        outline(pl, &radii, style, 0.01, &mut |c| ras.add_polygon(c));
        let mut out = vec![0.0f32; 200 * 200];
        ras.render(&mut out, 200, 200, FillRule::NonZero, |_, x0, c, row| row[x0..x0 + c.len()].copy_from_slice(c));
        out.iter().sum()
    }

    #[test]
    fn straight_line_areas() {
        let pl = Polyline::from_points(vec![Point::new(50.0, 50.0), Point::new(150.0, 50.0)], false);
        let butt = StrokeStyle { cap: Cap::Butt, ..Default::default() };
        assert!((area(&pl, 5.0, &butt) - 1000.0).abs() < 0.5);
        let sq = StrokeStyle { cap: Cap::Square, ..Default::default() };
        assert!((area(&pl, 5.0, &sq) - 1100.0).abs() < 0.5);
        let round = StrokeStyle { cap: Cap::Round, ..Default::default() };
        let want = 1000.0 + std::f32::consts::PI * 25.0;
        assert!((area(&pl, 5.0, &round) - want).abs() < 0.5);
    }

    #[test]
    fn corners_and_rings() {
        // An L with a miter join: two 105 x 10 arms sharing a 10 x 10 corner.
        let pl = Polyline::from_points(
            vec![Point::new(40.0, 40.0), Point::new(140.0, 40.0), Point::new(140.0, 140.0)],
            false,
        );
        let st = StrokeStyle { cap: Cap::Butt, join: Join::Miter, ..Default::default() };
        assert!((area(&pl, 5.0, &st) - 2000.0).abs() < 1.0, "{}", area(&pl, 5.0, &st));
        // Turning the other way gives the same area.
        let pl2 = Polyline::from_points(
            vec![Point::new(140.0, 140.0), Point::new(140.0, 40.0), Point::new(40.0, 40.0)],
            false,
        );
        assert!((area(&pl, 5.0, &st) - area(&pl2, 5.0, &st)).abs() < 0.5);
        // A closed square ring: outer 110^2 minus inner 90^2.
        let sq = Polyline::from_points(
            vec![Point::new(40.0, 40.0), Point::new(140.0, 40.0), Point::new(140.0, 140.0), Point::new(40.0, 140.0)],
            true,
        );
        assert!((area(&sq, 5.0, &st) - (110.0 * 110.0 - 90.0 * 90.0)).abs() < 1.0, "{}", area(&sq, 5.0, &st));
        let sq_rev = Polyline::from_points(sq.pts.iter().rev().copied().collect(), true);
        assert!((area(&sq_rev, 5.0, &st) - (110.0 * 110.0 - 90.0 * 90.0)).abs() < 1.0);
    }

    #[test]
    fn hairpin_stays_covered() {
        // A sharp reversal with a thick width must not punch holes.
        let pl = Polyline::from_points(
            vec![Point::new(30.0, 100.0), Point::new(150.0, 100.0), Point::new(30.0, 106.0)],
            false,
        );
        let st = StrokeStyle { cap: Cap::Butt, join: Join::Round, ..Default::default() };
        let a = area(&pl, 10.0, &st);
        assert!(a > 120.0 * 20.0, "{a}");
    }

    #[test]
    fn dashes_split_length() {
        let pl = Polyline::from_points(vec![Point::new(0.0, 0.0), Point::new(100.0, 0.0)], false);
        let d = dash(&[(pl, vec![1.0, 1.0])], &[10.0, 5.0], 0.0);
        assert_eq!(d.len(), 7);
        assert!((d[0].0.length() - 10.0).abs() < 1e-9);
        assert!((d[6].0.length() - 10.0).abs() < 1e-9);
    }

    #[test]
    fn flatten_marks_corners() {
        let mut p = BezPath::new();
        p.move_to((0.0, 0.0));
        p.line_to((10.0, 0.0));
        p.curve_to((15.0, 0.0), (20.0, 5.0), (20.0, 10.0));
        p.line_to((0.0, 10.0));
        p.close_path();
        let f = flatten(&p, 0.01);
        assert_eq!(f.len(), 1);
        let pl = &f[0];
        assert!(pl.closed);
        assert!(pl.corner[0]);
        assert!(!pl.corner[1], "line into a tangent curve is smooth");
        assert!(pl.pts.len() > 6);
    }
}
