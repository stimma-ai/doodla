//! Text on a path: glyphs follow a polyline or exact circle, either turned rigidly
//! to its direction or bent smoothly along it.

use crate::layout::Layout;
use crate::outline::{OutlineCache, Path, SYNTH_SLANT};
use crate::shape::Shaped;
use std::f64::consts::TAU;

/// Where along the path the text sits.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum PathAlign {
    /// Starts at `offset` from the path start.
    #[default]
    Start,
    /// Centered on the middle of the path (plus `offset`).
    Center,
    /// Ends at `offset` before the path end.
    End,
    /// Spread with extra letter spacing to fill the whole path.
    Stretch,
}

/// A polyline with arc length and $C^1$ interpolated vertex tangents.
#[derive(Clone)]
pub struct Polyline {
    pts: Vec<[f64; 2]>,
    cum: Vec<f64>,
    tans: Vec<[f64; 2]>,
    closed: bool,
}

impl Polyline {
    /// Builds from points; `closed` joins the last point back to the first.
    pub fn new(points: &[[f64; 2]], closed: bool) -> Self {
        let mut pts: Vec<[f64; 2]> = Vec::with_capacity(points.len() + 1);
        for p in points {
            if pts.last().is_none_or(|q: &[f64; 2]| (q[0] - p[0]).abs() + (q[1] - p[1]).abs() > 1e-12) {
                pts.push(*p);
            }
        }
        if closed && pts.len() > 2 {
            let f = pts[0];
            if (pts[pts.len() - 1][0] - f[0]).abs() + (pts[pts.len() - 1][1] - f[1]).abs() > 1e-12 {
                pts.push(f);
            }
        }
        let n = pts.len();
        let mut cum = vec![0.0; n];
        let mut seg_dir = vec![[1.0, 0.0]; n.saturating_sub(1)];
        for i in 1..n {
            let dx = pts[i][0] - pts[i - 1][0];
            let dy = pts[i][1] - pts[i - 1][1];
            let l = dx.hypot(dy);
            cum[i] = cum[i - 1] + l;
            if l > 0.0 {
                seg_dir[i - 1] = [dx / l, dy / l];
            }
        }
        // Smooth per-vertex unit tangents so warped glyphs never kink across polyline vertices.
        let mut tans = vec![[1.0, 0.0]; n];
        if n >= 2 {
            let norm = |a: [f64; 2], b: [f64; 2]| -> [f64; 2] {
                let (x, y) = (a[0] + b[0], a[1] + b[1]);
                let l = x.hypot(y);
                if l > 1e-9 { [x / l, y / l] } else { b }
            };
            for i in 1..n - 1 {
                tans[i] = norm(seg_dir[i - 1], seg_dir[i]);
            }
            if closed && n >= 3 {
                let seam = norm(seg_dir[n - 2], seg_dir[0]);
                tans[0] = seam;
                tans[n - 1] = seam;
            } else {
                tans[0] = seg_dir[0];
                tans[n - 1] = seg_dir[n - 2];
            }
        }
        Self { pts, cum, tans, closed }
    }

    /// Total length.
    pub fn length(&self) -> f64 {
        self.cum.last().copied().unwrap_or(0.0)
    }

    fn locate(&self, s: f64) -> (usize, f64) {
        let n = self.pts.len();
        let len = self.length();
        let s = if self.closed && len > 0.0 { s.rem_euclid(len) } else { s };
        let i = match self.cum.binary_search_by(|c| c.partial_cmp(&s).unwrap_or(std::cmp::Ordering::Less)) {
            Ok(i) => i.min(n - 2),
            Err(i) => i.clamp(1, n - 1) - 1,
        };
        let seg = self.cum[i + 1] - self.cum[i];
        let t = if seg > 0.0 { (s - self.cum[i]) / seg } else { 0.0 };
        (i, t)
    }

    /// Point at distance `s` along the path (extended straight past the ends, or
    /// wrapped around when closed).
    pub fn at(&self, s: f64) -> [f64; 2] {
        let n = self.pts.len();
        if n == 0 {
            return [0.0, 0.0];
        }
        if n == 1 {
            return self.pts[0];
        }
        let (i, t) = self.locate(s);
        let (a, b) = (self.pts[i], self.pts[i + 1]);
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    }

    /// Smooth unit direction at `s` interpolated from vertex tangents.
    pub fn smooth_tangent(&self, s: f64) -> [f64; 2] {
        let n = self.pts.len();
        if n < 2 {
            return [1.0, 0.0];
        }
        let (i, t) = self.locate(s);
        let tc = t.clamp(0.0, 1.0);
        let a = self.tans[i];
        let b = self.tans[i + 1];
        let x = a[0] + (b[0] - a[0]) * tc;
        let y = a[1] + (b[1] - a[1]) * tc;
        let l = x.hypot(y);
        if l > 1e-9 { [x / l, y / l] } else { a }
    }

    /// The parallel polyline `d` to the left of the direction of travel (toward the
    /// letter tops in y-down coordinates); negative `d` goes right.
    pub fn offset(&self, d: f64) -> Polyline {
        let n = if self.closed && self.pts.len() > 2 { self.pts.len() - 1 } else { self.pts.len() };
        let pts: Vec<[f64; 2]> =
            (0..n).map(|i| [self.pts[i][0] + self.tans[i][1] * d, self.pts[i][1] - self.tans[i][0] * d]).collect();
        Polyline::new(&pts, self.closed)
    }

    /// Unit direction around `s`, averaged over `window` so corners turn smoothly.
    pub fn tangent(&self, s: f64, window: f64) -> [f64; 2] {
        let h = (window * 0.5).max(self.length() * 1e-4).max(1e-6);
        let a = self.at(s - h);
        let b = self.at(s + h);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dy);
        if l > 0.0 { [dx / l, dy / l] } else { self.smooth_tangent(s) }
    }
}

/// An exact analytic circle curve for crisp, zero-polygonization circular text.
#[derive(Clone, Copy, Debug)]
pub struct CirclePath {
    /// Center x.
    pub cx: f64,
    /// Center y.
    pub cy: f64,
    /// Radius.
    pub r: f64,
    /// Starting angle in radians (`0` = right, y down).
    pub start: f64,
    /// Direction of travel.
    pub clockwise: bool,
}

impl CirclePath {
    fn length(&self) -> f64 {
        TAU * self.r.abs()
    }

    fn angle_at(&self, s: f64) -> f64 {
        let da = if self.r.abs() > 1e-12 { s / self.r } else { 0.0 };
        if self.clockwise { self.start + da } else { self.start - da }
    }

    fn at(&self, s: f64) -> [f64; 2] {
        let a = self.angle_at(s);
        [self.cx + self.r * a.cos(), self.cy + self.r * a.sin()]
    }

    fn tangent(&self, s: f64) -> [f64; 2] {
        let a = self.angle_at(s);
        if self.clockwise { [-a.sin(), a.cos()] } else { [a.sin(), -a.cos()] }
    }
}

/// Either a polyline or an exact circle along which glyphs are placed.
enum Curve<'a> {
    Poly(std::borrow::Cow<'a, Polyline>),
    Circle(CirclePath),
}

impl Curve<'_> {
    fn length(&self) -> f64 {
        match self {
            Curve::Poly(p) => p.length(),
            Curve::Circle(c) => c.length(),
        }
    }

    fn closed(&self) -> bool {
        match self {
            Curve::Poly(p) => p.closed,
            Curve::Circle(_) => true,
        }
    }

    fn at(&self, s: f64) -> [f64; 2] {
        match self {
            Curve::Poly(p) => p.at(s),
            Curve::Circle(c) => c.at(s),
        }
    }

    fn rigid_tangent(&self, s: f64, window: f64) -> [f64; 2] {
        match self {
            Curve::Poly(p) => p.tangent(s, window),
            Curve::Circle(c) => c.tangent(s),
        }
    }

    fn warp_tangent(&self, s: f64) -> [f64; 2] {
        match self {
            Curve::Poly(p) => p.smooth_tangent(s),
            Curve::Circle(c) => c.tangent(s),
        }
    }

    /// The parallel curve `d` toward the letter tops (negative: below the baseline).
    fn offset(&self, d: f64) -> Curve<'static> {
        match self {
            Curve::Poly(p) => Curve::Poly(std::borrow::Cow::Owned(p.offset(d))),
            Curve::Circle(c) => {
                // Clockwise text stands outward, counterclockwise text inward.
                let r = if c.clockwise { c.r + d } else { c.r - d };
                Curve::Circle(CirclePath { r: r.max(0.0), ..*c })
            }
        }
    }
}

/// How the glyphs follow the path.
#[derive(Clone, Copy, Debug)]
pub struct OnPathOpts {
    /// Placement along the path.
    pub align: PathAlign,
    /// Distance along the path to shift the text (document units).
    pub offset: f64,
    /// Distance of the baseline from the path, toward the glyph tops (document units).
    pub baseline_shift: f64,
    /// Bend each glyph's outline along the curve instead of turning it rigidly.
    pub warp: bool,
    /// Flattening tolerance for warping, in document units.
    pub tolerance: f64,
}

/// Glyph outlines placed along a curve: one list of closed contours per glyph, in
/// document units, and whether text ran past the end of an open path.
pub type OnPath = (Vec<Vec<Vec<[f64; 2]>>>, bool);

/// Places a layout along `line`. The first line of text stands on the path; each
/// further line follows the parallel curve one leading below the one before.
pub fn text_on_path(
    shaped: &Shaped,
    layout: &Layout,
    line: &Polyline,
    opts: &OnPathOpts,
    cache: &mut OutlineCache,
) -> OnPath {
    place_on_curve(shaped, layout, &Curve::Poly(std::borrow::Cow::Borrowed(line)), opts, cache)
}

/// Places a layout around an exact circle (further lines on smaller or larger circles).
pub fn text_on_circle(
    shaped: &Shaped,
    layout: &Layout,
    circle: CirclePath,
    opts: &OnPathOpts,
    cache: &mut OutlineCache,
) -> OnPath {
    place_on_curve(shaped, layout, &Curve::Circle(circle), opts, cache)
}

/// Subdivides long straight segments of a flattened contour so stems, serifs, and
/// horizontal crossbars bend smoothly when `warp=True`.
fn densify_contour(contour: &[[f64; 2]], max_step: f64) -> Vec<[f64; 2]> {
    if contour.len() < 2 || max_step <= 0.0 {
        return contour.to_vec();
    }
    let mut out = Vec::with_capacity(contour.len() * 2);
    out.push(contour[0]);
    for win in contour.windows(2) {
        let (a, b) = (win[0], win[1]);
        let len = (b[0] - a[0]).hypot(b[1] - a[1]);
        let segs = (len / max_step).ceil() as usize;
        if segs <= 1 {
            out.push(b);
        } else {
            for k in 1..=segs {
                let t = k as f64 / segs as f64;
                out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
            }
        }
    }
    out
}

fn place_on_curve(
    shaped: &Shaped,
    layout: &Layout,
    curve: &Curve<'_>,
    opts: &OnPathOpts,
    cache: &mut OutlineCache,
) -> OnPath {
    let size = layout.size;
    let mut out: Vec<Vec<Vec<[f64; 2]>>> = Vec::with_capacity(layout.glyphs.len());
    let mut past_end = false;
    let max_warp_step = (opts.tolerance * 8.0).clamp(0.5, (size * 0.04).max(0.5));
    let base0 = layout.lines.first().map(|l| l.baseline).unwrap_or(0.0);
    // Flattened outlines per glyph, in ems with y up, shared across lines.
    let mut flat: std::collections::HashMap<(u16, u32), Vec<Vec<[f64; 2]>>> = std::collections::HashMap::new();
    let tol_em = opts.tolerance / size.max(1e-9);

    for line in &layout.lines {
        let glyphs = &layout.glyphs[line.glyphs.clone()];
        let n = glyphs.len();
        if n == 0 {
            continue;
        }
        let below = line.baseline - base0;
        let owned;
        let curve: &Curve<'_> = if below.abs() > 1e-12 {
            owned = curve.offset(-below);
            &owned
        } else {
            curve
        };

        // Group contiguous glyphs belonging to the same cluster (or trailing zero-advance
        // combining marks) so diacritics always rotate and stretch with their base letter.
        let mut groups: Vec<(usize, usize)> = Vec::with_capacity(n);
        let mut gi = 0;
        while gi < n {
            let start_g = gi;
            let cl = glyphs[gi].cluster;
            gi += 1;
            while gi < n && (glyphs[gi].cluster == cl || glyphs[gi].advance == 0.0) {
                gi += 1;
            }
            groups.push((start_g, gi));
        }

        let x_min = glyphs.iter().map(|g| g.x).fold(f64::INFINITY, f64::min);
        let total = line.width;
        let len = curve.length();
        let ng = groups.len();
        let mut extra = 0.0;
        let start = match opts.align {
            PathAlign::Start => opts.offset,
            PathAlign::Center => (len - total) / 2.0 + opts.offset,
            PathAlign::End => len - total - opts.offset,
            PathAlign::Stretch => {
                if ng > 1 {
                    let span = if curve.closed() { len } else { len - opts.offset };
                    extra = (span - total) / if curve.closed() { ng as f64 } else { (ng - 1) as f64 };
                }
                opts.offset
            }
        };

        for (ci, &(g0, g1)) in groups.iter().enumerate() {
            let base = &glyphs[g0];
            let cluster_adv: f64 = glyphs[g0..g1].iter().map(|g| g.advance).sum();
            let cluster_x = base.x - x_min + extra * ci as f64;
            let mid = start + cluster_x + cluster_adv * 0.5;
            if !curve.closed() && (start + cluster_x < -1e-6 || start + cluster_x + cluster_adv > len + 1e-6) {
                past_end = true;
            }
            let c = curve.at(mid);
            let t = curve.rigid_tangent(mid, cluster_adv.max(size * 0.25));
            let nrm = [t[1], -t[0]];
            for g in &glyphs[g0..g1] {
                let contours = flat.entry((g.inst, g.gid)).or_insert_with(|| {
                    let cmds = cache.get(&shaped.insts, g.inst, g.gid);
                    Path { cmds: (*cmds).clone() }.flatten(tol_em)
                });
                let slant = if shaped.insts[g.inst as usize].synth_italic { SYNTH_SLANT } else { 0.0 };
                let dy_base = opts.baseline_shift - (g.y - line.baseline);
                let rel_x = (g.x - base.x) - cluster_adv * 0.5;
                // Glyph space (ems, y up) to the local frame: x along the path from the
                // cluster middle, y up from the baseline.
                let local = |q: [f64; 2]| [rel_x + size * (q[0] + slant * q[1]), dy_base + size * q[1]];
                let mut placed = Vec::with_capacity(contours.len());
                for contour in contours.iter() {
                    let pts: Vec<[f64; 2]> = contour.iter().map(|&q| local(q)).collect();
                    if opts.warp {
                        let dense = densify_contour(&pts, max_warp_step);
                        placed.push(
                            dense
                                .iter()
                                .map(|p| {
                                    let s = mid + p[0];
                                    let c = curve.at(s);
                                    let t = curve.warp_tangent(s);
                                    // Normal toward the glyph tops: left of travel, y down.
                                    let nrm = [t[1], -t[0]];
                                    [c[0] + nrm[0] * p[1], c[1] + nrm[1] * p[1]]
                                })
                                .collect(),
                        );
                    } else {
                        // Columns: local x maps to the tangent, local y (up) to the normal.
                        placed.push(
                            pts.iter()
                                .map(|p| [c[0] + t[0] * p[0] + nrm[0] * p[1], c[1] + t[1] * p[0] + nrm[1] * p[1]])
                                .collect(),
                        );
                    }
                }
                out.push(placed);
            }
        }
    }
    (out, past_end)
}

/// Points of a circle of radius `r` around `(cx, cy)`, starting at `angle` (radians,
/// 0 = right, clockwise on screen) and going clockwise (or counterclockwise).
pub fn circle_points(cx: f64, cy: f64, r: f64, angle: f64, clockwise: bool, segments: usize) -> Vec<[f64; 2]> {
    let n = segments.max(8);
    (0..n)
        .map(|i| {
            let t = i as f64 / n as f64 * TAU;
            let a = if clockwise { angle + t } else { angle - t };
            [cx + r * a.cos(), cy + r * a.sin()]
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn polyline_walks_and_wraps() {
        let p = Polyline::new(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]], false);
        assert_eq!(p.length(), 20.0);
        assert_eq!(p.at(5.0), [5.0, 0.0]);
        assert_eq!(p.at(15.0), [10.0, 5.0]);
        let c = Polyline::new(&[[0.0, 0.0], [10.0, 0.0], [10.0, 10.0], [0.0, 10.0]], true);
        assert_eq!(c.length(), 40.0);
        let q = c.at(45.0);
        assert!((q[0] - 5.0).abs() < 1e-9 && q[1].abs() < 1e-9);
    }

    #[test]
    fn smooth_tangent_is_continuous_at_vertices() {
        let p = Polyline::new(&[[0.0, 0.0], [10.0, 0.0], [20.0, 10.0]], false);
        let t_before = p.smooth_tangent(9.999);
        let t_after = p.smooth_tangent(10.001);
        assert!((t_before[0] - t_after[0]).abs() < 1e-3);
        assert!((t_before[1] - t_after[1]).abs() < 1e-3);
    }

    #[test]
    fn circle_path_is_exact() {
        let c = CirclePath { cx: 100.0, cy: 100.0, r: 50.0, start: 0.0, clockwise: true };
        let q = c.at(c.length() * 0.25);
        assert!((q[0] - 100.0).abs() < 1e-9 && (q[1] - 150.0).abs() < 1e-9);
        let t = c.tangent(c.length() * 0.25);
        assert!((t[0] + 1.0).abs() < 1e-9 && t[1].abs() < 1e-9);
    }
}
