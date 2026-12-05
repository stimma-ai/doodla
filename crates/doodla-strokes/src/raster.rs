//! Stroke-space rasterization.
//!
//! For every pixel near a stroke this finds the closest part of the swept tip and
//! records three numbers: the signed distance to the mark's edge (pixels, negative
//! inside), the arc length `s` along the stroke, and the across-coordinate `v` (-1 on
//! one edge, +1 on the other). Media shade from these, so bristle streaks run along the
//! stroke, ink pools at its edges and dry-brush breaks up as the stroke goes on.
//!
//! Rows are filled in parallel; each row only reads the segments bucketed for it, so
//! results do not depend on the thread count.

use crate::path::Track;

/// The shape of the tool's contact with the paper.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Tip {
    /// A round tip of the sample radius.
    Round,
    /// A flat edge (broad nib, chisel): the sample radius is half the edge length,
    /// `angle` its direction in layer pixels (y down), `thin` its thickness radius.
    Flat {
        /// Edge direction, radians, y down.
        angle: f32,
        /// Half thickness of the edge, pixels.
        thin: f32,
    },
}

/// Per-pixel stroke coordinates over a bounding box of the layer.
#[derive(Clone, Debug, Default)]
pub struct Raster {
    /// Left pixel of the box.
    pub x0: usize,
    /// Top pixel of the box.
    pub y0: usize,
    /// Width of the box.
    pub w: usize,
    /// Height of the box.
    pub h: usize,
    /// `[signed distance, s, v]` per pixel; distance is +inf where nothing is near.
    pub cells: Vec<[f32; 3]>,
}

impl Raster {
    /// An empty raster over a box.
    pub fn empty(x0: usize, y0: usize, w: usize, h: usize) -> Self {
        Self { x0, y0, w, h, cells: vec![[f32::INFINITY, 0.0, 0.0]; w * h] }
    }
}

/// Rasterizes `track` with `tip`, recording pixels up to `pad` pixels outside the mark,
/// clipped to a `lw x lh` layer. Returns `None` when nothing lands on the layer.
pub fn rasterize(track: &Track, tip: Tip, pad: f32, lw: usize, lh: usize) -> Option<Raster> {
    let pts = &track.pts;
    if pts.len() < 2 || lw == 0 || lh == 0 {
        return None;
    }
    let extra = match tip {
        Tip::Round => 0.0,
        Tip::Flat { thin, .. } => thin,
    } + pad
        + 1.5;
    let (bx0, by0, bx1, by1) = track.bounds(extra);
    let x0 = bx0.floor().max(0.0) as isize;
    let y0 = by0.floor().max(0.0) as isize;
    let x1 = (bx1.ceil() as isize).min(lw as isize);
    let y1 = (by1.ceil() as isize).min(lh as isize);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (x0, y0) = (x0 as usize, y0 as usize);
    let (w, h) = (x1 as usize - x0, y1 as usize - y0);
    // Bucket segments by the rows they can touch (CSR layout).
    let nseg = pts.len() - 1;
    let seg_rows = |i: usize| -> (usize, usize) {
        let (a, b) = (&pts[i], &pts[i + 1]);
        let r = a.r.max(b.r) + extra;
        let lo = (a.y.min(b.y) - r).floor() as isize - y0 as isize;
        let hi = (a.y.max(b.y) + r).ceil() as isize - y0 as isize;
        (lo.max(0) as usize, (hi.max(-1) + 1).min(h as isize) as usize)
    };
    let mut counts = vec![0u32; h + 1];
    for i in 0..nseg {
        let (lo, hi) = seg_rows(i);
        for c in counts.iter_mut().take(hi).skip(lo) {
            *c += 1;
        }
    }
    let mut start = vec![0usize; h + 1];
    for y in 0..h {
        start[y + 1] = start[y] + counts[y] as usize;
    }
    let mut fill = start.clone();
    let mut list = vec![0u32; start[h]];
    for i in 0..nseg {
        let (lo, hi) = seg_rows(i);
        for y in lo..hi {
            list[fill[y]] = i as u32;
            fill[y] += 1;
        }
    }
    let mut ras = Raster::empty(x0, y0, w, h);
    doodla_core::par::rows_mut(&mut ras.cells, w, |ry, row| {
        let py = (y0 + ry) as f32 + 0.5;
        for &si in &list[start[ry]..start[ry + 1]] {
            let i = si as usize;
            match tip {
                Tip::Round => round_segment(track, i, py, x0, row, extra),
                Tip::Flat { angle, thin } => {
                    flat_segment(track, i, py, x0, row, extra, angle, thin, i == 0, i + 2 == pts.len())
                }
            }
        }
    });
    Some(ras)
}

/// Pixel columns (relative to the row slice) where a segment's padded footprint can
/// cross row `py`.
#[inline]
fn span(ax: f32, ay: f32, bx: f32, by: f32, r: f32, py: f32, x0: usize, w: usize) -> (usize, usize) {
    let dy = by - ay;
    let (mut lo, mut hi) = (ax.min(bx), ax.max(bx));
    if dy.abs() > 1e-6 {
        let t0 = ((py - r - ay) / dy).clamp(0.0, 1.0);
        let t1 = ((py + r - ay) / dy).clamp(0.0, 1.0);
        let xa = ax + (bx - ax) * t0;
        let xb = ax + (bx - ax) * t1;
        lo = xa.min(xb);
        hi = xa.max(xb);
    }
    let l = (((lo - r).floor() as isize - x0 as isize).max(0) as usize).min(w);
    let h = (((hi + r).ceil() as isize - x0 as isize + 1).max(0) as usize).clamp(l, w);
    (l, h)
}

#[inline]
fn round_segment(track: &Track, i: usize, py: f32, x0: usize, row: &mut [[f32; 3]], extra: f32) {
    let (a, b) = (&track.pts[i], &track.pts[i + 1]);
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let l2 = dx * dx + dy * dy;
    let len = l2.sqrt();
    let (tx, ty) = if len > 1e-6 { (dx / len, dy / len) } else { (a.tx, a.ty) };
    let rmax = a.r.max(b.r) + extra;
    let (lo, hi) = span(a.x, a.y, b.x, b.y, rmax, py, x0, row.len());
    let qy = py - a.y;
    let inv = if l2 > 1e-12 { 1.0 / l2 } else { 0.0 };
    let lim2 = rmax * rmax;
    for (k, cell) in row[lo..hi].iter_mut().enumerate() {
        let qx = (x0 + lo + k) as f32 + 0.5 - a.x;
        let t = ((qx * dx + qy * dy) * inv).clamp(0.0, 1.0);
        let ex = qx - t * dx;
        let ey = qy - t * dy;
        let d2 = ex * ex + ey * ey;
        if d2 > lim2 {
            continue;
        }
        let r = a.r + (b.r - a.r) * t;
        let sd = d2.sqrt() - r;
        if sd < cell[0] {
            let v = (tx * ey - ty * ex) / r.max(1e-3);
            *cell = [sd, a.s + t * len, v.clamp(-1.5, 1.5)];
        }
    }
}

#[inline]
#[allow(clippy::too_many_arguments)]
fn flat_segment(
    track: &Track,
    i: usize,
    py: f32,
    x0: usize,
    row: &mut [[f32; 3]],
    extra: f32,
    angle: f32,
    thin: f32,
    first: bool,
    last: bool,
) {
    let (a, b) = (&track.pts[i], &track.pts[i + 1]);
    let hl = 0.5 * (a.r + b.r);
    let (nx, ny) = (angle.cos(), angle.sin());
    let (vx, vy) = (nx * hl, ny * hl);
    let (dx, dy) = (b.x - a.x, b.y - a.y);
    let l2 = dx * dx + dy * dy;
    let len = l2.sqrt();
    let inv_l2 = if l2 > 1e-12 { 1.0 / l2 } else { 0.0 };
    let det = dx * vy - dy * vx;
    let usable = det.abs() > 1e-4 * (len * hl).max(1e-6);
    let inv = if usable { 1.0 / det } else { 0.0 };
    let w_scale = if len > 1e-6 { det.abs() / len } else { 0.0 };
    let reach = a.r.max(b.r) + extra;
    // The footprint can stretch along the nib direction; bound it by the full nib.
    let (lo, hi) = span(a.x, a.y, b.x, b.y, reach, py, x0, row.len());
    let qy = py - a.y;
    let inv_hl = 1.0 / hl.max(1e-6);
    for (k, cell) in row[lo..hi].iter_mut().enumerate() {
        let qx = (x0 + lo + k) as f32 + 0.5 - a.x;
        let mut best = cell[0];
        let mut out = *cell;
        let mut inside = false;
        if usable {
            let u = (qx * vy - qy * vx) * inv;
            let w = (dx * qy - dy * qx) * inv;
            if (0.0..=1.0).contains(&u) && w.abs() <= 1.0 {
                inside = true;
                let sd = (w.abs() - 1.0) * w_scale - thin;
                if sd < best {
                    best = sd;
                    out = [sd, a.s + u * len, w];
                }
            }
        }
        if !inside {
            // Exact Euclidean distance to the two swept side edges (a +- v) -> (b +- v).
            if l2 > 1e-12 {
                for (sign, sx, sy) in [(1.0f32, vx, vy), (-1.0f32, -vx, -vy)] {
                    let rx = qx - sx;
                    let ry = qy - sy;
                    let u = ((rx * dx + ry * dy) * inv_l2).clamp(0.0, 1.0);
                    let ex = rx - u * dx;
                    let ey = ry - u * dy;
                    let sd = (ex * ex + ey * ey).sqrt() - thin;
                    if sd < best {
                        best = sd;
                        out = [sd, a.s + u * len, sign];
                    }
                }
            }
            // The nib edge itself at the segment's end (and start for the first): covers
            // motion along the edge and gives exact chiseled terminals.
            let _ = last;
            for (c, cs, use_it) in [(b, b.s, true), (a, a.s, first)] {
                if !use_it {
                    continue;
                }
                let (px, pyy) = (qx + a.x - c.x, qy + a.y - c.y);
                let along = (px * nx + pyy * ny).clamp(-hl, hl);
                let ex = px - along * nx;
                let ey = pyy - along * ny;
                let sd = (ex * ex + ey * ey).sqrt() - thin;
                if sd < best {
                    best = sd;
                    out = [sd, cs, (along * inv_hl).clamp(-1.5, 1.5)];
                }
            }
        }
        if best < cell[0] {
            *cell = out;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::input::StrokeIn;
    use crate::path::{Profile, TrackOpts, build};

    fn track(pts: Vec<[f64; 2]>, r: f32) -> Track {
        let o = TrackOpts {
            origin: (0.0, 0.0),
            density: 1.0,
            px_per_inch: 96.0,
            size_px: r * 2.0,
            smooth: 0.0,
            wobble: 0.0,
            profile: Profile::Even,
            pressure: 1.0,
            speed: 0.5,
            tilt: 0.0,
            seed: 0,
            clip: None,
        };
        build(&StrokeIn { pts, ..Default::default() }, None, &o, |_| r).unwrap().unwrap()
    }

    #[test]
    fn round_line_has_the_right_width() {
        let t = track(vec![[10.0, 32.0], [90.0, 32.0]], 5.0);
        let r = rasterize(&t, Tip::Round, 0.0, 100, 64).unwrap();
        let at = |x: usize, y: usize| r.cells[(y - r.y0) * r.w + (x - r.x0)];
        assert!(at(50, 32)[0] < -4.0);
        assert!((at(50, 36)[0] - (-0.5)).abs() < 0.01);
        assert!(at(50, 38)[0] > 0.0);
        assert!((at(50, 32)[1] - 40.0).abs() < 1.0);
        assert!(at(50, 35)[2].abs() > 0.5);
        assert!(at(50, 29)[2] * at(50, 35)[2] < 0.0);
    }

    #[test]
    fn strokes_leaving_the_layer_are_clipped() {
        // Diagonal strokes that run off every edge, round and flat.
        for tip in [Tip::Round, Tip::Flat { angle: 0.7, thin: 0.5 }] {
            for pts in [vec![[-40.0, 10.0], [50.0, 30.0], [140.0, 80.0]], vec![[90.0, -30.0], [20.0, 90.0]]] {
                let t = track(pts, 9.0);
                if let Some(r) = rasterize(&t, tip, 3.0, 100, 64) {
                    assert!(r.x0 + r.w <= 100 && r.y0 + r.h <= 64);
                }
            }
        }
    }

    #[test]
    fn flat_nib_is_wide_across_and_thin_along() {
        // Edge vertical: a horizontal move is full width, a vertical move is thin.
        let tip = Tip::Flat { angle: std::f32::consts::FRAC_PI_2, thin: 0.5 };
        let t = track(vec![[10.0, 32.0], [90.0, 32.0]], 8.0);
        let r = rasterize(&t, tip, 0.0, 100, 64).unwrap();
        let inside = r.cells.iter().filter(|c| c[0] < 0.0).count();
        assert!((inside as f32 - 80.0 * 17.0).abs() < 120.0, "{inside}");
        let t = track(vec![[50.0, 5.0], [50.0, 60.0]], 8.0);
        let r = rasterize(&t, tip, 0.0, 100, 64).unwrap();
        let inside = r.cells.iter().filter(|c| c[0] < 0.0).count();
        assert!(inside < 72 * 2, "{inside}");
    }
}
