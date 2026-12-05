//! Text on a path: glyphs follow a polyline, either turned to its direction or bent
//! along it.

use crate::layout::Layout;
use crate::outline::{Affine, Cmd, OutlineCache, Path, SYNTH_SLANT};
use crate::shape::Shaped;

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

/// A polyline with arc length, for placing things along it.
pub struct Polyline {
    pts: Vec<[f64; 2]>,
    cum: Vec<f64>,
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
            pts.push(f);
        }
        let mut cum = vec![0.0; pts.len()];
        for i in 1..pts.len() {
            cum[i] = cum[i - 1] + (pts[i][0] - pts[i - 1][0]).hypot(pts[i][1] - pts[i - 1][1]);
        }
        Self { pts, cum, closed }
    }

    /// Total length.
    pub fn length(&self) -> f64 {
        self.cum.last().copied().unwrap_or(0.0)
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
        let len = self.length();
        let s = if self.closed && len > 0.0 { s.rem_euclid(len) } else { s };
        let i = match self.cum.binary_search_by(|c| c.partial_cmp(&s).unwrap_or(std::cmp::Ordering::Less)) {
            Ok(i) => i.min(n - 2),
            Err(i) => i.clamp(1, n - 1) - 1,
        };
        let (a, b) = (self.pts[i], self.pts[i + 1]);
        let seg = self.cum[i + 1] - self.cum[i];
        let t = if seg > 0.0 { (s - self.cum[i]) / seg } else { 0.0 };
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    }

    /// Unit direction around `s`, averaged over `window` so corners turn smoothly.
    pub fn tangent(&self, s: f64, window: f64) -> [f64; 2] {
        let h = (window * 0.5).max(self.length() * 1e-4).max(1e-6);
        let a = self.at(s - h);
        let b = self.at(s + h);
        let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
        let l = dx.hypot(dy);
        if l > 0.0 { [dx / l, dy / l] } else { [1.0, 0.0] }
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

/// Places a single-line layout along `line`. Returns one path for all glyphs and
/// whether text ran past the end of an open path.
pub fn text_on_path(
    shaped: &Shaped,
    layout: &Layout,
    line: &Polyline,
    opts: &OnPathOpts,
    cache: &mut OutlineCache,
) -> (Path, bool) {
    let size = layout.size;
    let n = layout.glyphs.len();
    if n == 0 {
        return (Path::default(), false);
    }
    let x_min = layout.glyphs.iter().map(|g| g.x).fold(f64::INFINITY, f64::min);
    let total = layout.lines.iter().map(|l| l.width).fold(0.0, f64::max);
    let len = line.length();
    let mut extra = 0.0;
    let start = match opts.align {
        PathAlign::Start => opts.offset,
        PathAlign::Center => (len - total) / 2.0 + opts.offset,
        PathAlign::End => len - total - opts.offset,
        PathAlign::Stretch => {
            if n > 1 {
                let span = if line.closed { len } else { len - opts.offset };
                extra = (span - total) / if line.closed { n as f64 } else { (n - 1) as f64 };
            }
            opts.offset
        }
    };
    let mut out = Path::default();
    let mut past_end = false;
    for (i, g) in layout.glyphs.iter().enumerate() {
        let cmds = cache.get(&shaped.insts, g.inst, g.gid);
        let slant = if shaped.insts[g.inst as usize].synth_italic { SYNTH_SLANT } else { 0.0 };
        let local_x = g.x - x_min + extra * i as f64;
        let mid = start + local_x + g.advance * 0.5;
        if !line.closed && (start + local_x < -1e-6 || start + local_x + g.advance > len + 1e-6) {
            past_end = true;
        }
        // Glyph space: x along the path from the glyph's center, y up from the baseline.
        let dy_base = opts.baseline_shift - (g.y - layout.lines[g.line as usize].baseline);
        if opts.warp {
            let gt = Affine([size, 0.0, slant * size, size, -g.advance * 0.5, dy_base]);
            let mut local = Path::default();
            local.extend_transformed(&cmds, &gt);
            for contour in local.flatten(opts.tolerance) {
                for (k, p) in contour.iter().enumerate() {
                    let s = mid + p[0];
                    let c = line.at(s);
                    let t = line.tangent(s, opts.tolerance * 4.0);
                    // Normal pointing to the glyph tops: left of the direction of travel
                    // in y-down coordinates.
                    let nrm = [t[1], -t[0]];
                    let q = [c[0] + nrm[0] * p[1], c[1] + nrm[1] * p[1]];
                    out.cmds.push(if k == 0 { Cmd::Move(q) } else { Cmd::Line(q) });
                }
                out.cmds.push(Cmd::Close);
            }
        } else {
            let c = line.at(mid);
            let t = line.tangent(mid, g.advance.max(size * 0.25));
            let nrm = [t[1], -t[0]];
            // Columns: glyph x maps to the tangent, glyph y (up) to the normal.
            let place = Affine([t[0], t[1], nrm[0], nrm[1], c[0], c[1]]);
            let gt = place.then(&Affine([size, 0.0, slant * size, size, -g.advance * 0.5, dy_base]));
            out.extend_transformed(&cmds, &gt);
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
            let t = i as f64 / n as f64 * std::f64::consts::TAU;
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
}
