//! Signed distance to the edge of a layer's alpha, with sub-pixel accuracy, and the
//! same distance with convex corners kept sharp.
//!
//! The distances and each pixel's nearest piece of edge come from
//! [`doodla_core::distance::signed_distance_with_edges`] (the edge is where coverage
//! crosses one half, placed from the coverage of each boundary pixel; pixels outside the
//! layer count as uncovered). Distances are in pixels, positive outside the shape and
//! negative inside. Mitering fits each wall of a corner from the edge pieces near the
//! nearest one.

use doodla_core::distance::{self, EdgePoint};
use doodla_core::par;

/// A distance field with the nearest piece of edge of every pixel.
pub struct Sdf {
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
    /// Signed distance in pixels (positive outside); `±INFINITY` if the layer has no edge.
    pub d: Vec<f32>,
    /// Index into `edges` of each pixel's nearest piece of edge, or `u32::MAX`.
    near: Vec<u32>,
    /// The pieces of edge.
    edges: Vec<EdgePoint>,
}

/// The pieces of edge each pixel holds, for scanning the edge near a point.
struct Cells {
    /// Offsets into `of` per pixel (`w * h + 1` entries).
    start: Vec<u32>,
    /// Piece indices, pixel by pixel.
    of: Vec<u32>,
    /// The pixel each piece lies in.
    pix: Vec<(isize, isize)>,
}

impl Cells {
    fn new(edges: &[EdgePoint], w: usize, h: usize) -> Self {
        let pix: Vec<(isize, isize)> = edges
            .iter()
            .map(|e| {
                // A piece on a pixel side belongs to the covered pixel behind it.
                let x = (e.x - 0.25 * e.nx).floor().clamp(0.0, (w - 1) as f32) as isize;
                let y = (e.y - 0.25 * e.ny).floor().clamp(0.0, (h - 1) as f32) as isize;
                (x, y)
            })
            .collect();
        let mut start = vec![0u32; w * h + 1];
        for &(x, y) in &pix {
            start[y as usize * w + x as usize + 1] += 1;
        }
        for i in 0..w * h {
            start[i + 1] += start[i];
        }
        let mut fill = start.clone();
        let mut of = vec![0u32; edges.len()];
        for (k, &(x, y)) in pix.iter().enumerate() {
            let c = &mut fill[y as usize * w + x as usize];
            of[*c as usize] = k as u32;
            *c += 1;
        }
        Self { start, of, pix }
    }

    /// The pieces held by pixel `j`.
    #[inline]
    fn at(&self, j: usize) -> &[u32] {
        &self.of[self.start[j] as usize..self.start[j + 1] as usize]
    }
}

impl Sdf {
    /// The exact sub-pixel signed distance field of `alpha` (`w x h`).
    /// `_range` is accepted for callers that know their reach; distances are exact
    /// everywhere.
    pub fn new(alpha: &[f32], w: usize, h: usize, _range: f32) -> Self {
        let f = distance::signed_distance_with_edges(alpha, w, h, distance::Edge::Coverage);
        Self { w, h, d: f.d, near: f.nearest, edges: f.edges }
    }

    /// The distance field with convex corners kept sharp (mitered) instead of rounded,
    /// as an offset by straight edges would give. `miter` limits how far a sharp
    /// corner may reach, as a multiple of the distance.
    pub fn sharp(&self, miter: f32) -> Vec<f32> {
        self.sharp_within(miter, f32::INFINITY)
    }

    /// Like [`Sdf::sharp`], skipping the wall half-plane scan beyond `max_dist` pixels.
    pub fn sharp_within(&self, miter: f32, max_dist: f32) -> Vec<f32> {
        let (w, h) = (self.w, self.h);
        let miter = miter.max(1.0);
        let mut out = self.d.clone();
        if self.edges.is_empty() {
            return out;
        }
        let cells = Cells::new(&self.edges, w, h);
        par::rows_mut(&mut out, w, |y, row| {
            let py = y as f32 + 0.5;
            for (x, v) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let dist = self.d[i].abs();
                let n = self.near[i];
                if !(dist > 1.0 && dist <= max_dist) || !dist.is_finite() || n == u32::MAX {
                    continue;
                }
                let px = x as f32 + 0.5;
                let side = if self.d[i] >= 0.0 { 1.0 } else { -1.0 };
                let (nx, ny) = cells.pix[n as usize];
                let e = &self.edges[n as usize];
                let e0 = [e.x, e.y];
                let (dx0, dy0) = (px - e0[0], py - e0[1]);

                // First pass: check a tight 9x9 ring around `e0` to split the two candidate
                // walls by which side of `(p - e0)` their outward normal faces. Reject
                // backward-facing seeds (inner glyph holes / opposite edges behind `e0`),
                // while keeping orthogonal staircase seeds near thin acute tips so the
                // wider WallFit pass can measure the true wall angle.
                let min_face = -0.15 * dist;
                let (mut np, mut nn) = ([0.0f32; 2], [0.0f32; 2]);
                for yy in (ny - 4).max(0)..(ny + 5).min(h as isize) {
                    for xx in (nx - 4).max(0)..(nx + 5).min(w as isize) {
                        for &k in cells.at(yy as usize * w + xx as usize) {
                            let q = &self.edges[k as usize];
                            let (rx, ry) = (q.x - e0[0], q.y - e0[1]);
                            let r2 = rx * rx + ry * ry;
                            if !(2.0..=20.0).contains(&r2) {
                                continue;
                            }
                            let nrm = [q.nx, q.ny];
                            if (dx0 * nrm[0] + dy0 * nrm[1]) * side < min_face {
                                continue;
                            }
                            if dx0 * nrm[1] - dy0 * nrm[0] >= 0.0 {
                                np[0] += nrm[0];
                                np[1] += nrm[1];
                            } else {
                                nn[0] += nrm[0];
                                nn[1] += nrm[1];
                            }
                        }
                    }
                }
                let lp = (np[0] * np[0] + np[1] * np[1]).sqrt();
                let ln = (nn[0] * nn[0] + nn[1] * nn[1]).sqrt();
                if lp <= 1e-6 || ln <= 1e-6 {
                    continue;
                }
                let up = [np[0] / lp, np[1] / lp];
                let un = [nn[0] / ln, nn[1] / ln];
                // Smooth curves and straight edges keep their exact Euclidean distance.
                if up[0] * un[0] + up[1] * un[1] > 0.88 {
                    continue;
                }

                // Second pass (only inside actual corner cones): fit each wall's line by
                // orthogonal regression over seeds within 8 px whose normals agree with that
                // wall, eliminating binary staircase bias on acute corners while rejecting
                // unrelated opposite edges on thin shapes.
                let mut fp = WallFit::default();
                let mut fn_ = WallFit::default();
                for yy in (ny - 8).max(0)..(ny + 9).min(h as isize) {
                    for xx in (nx - 8).max(0)..(nx + 9).min(w as isize) {
                        for &k in cells.at(yy as usize * w + xx as usize) {
                            let q = &self.edges[k as usize];
                            let (rx, ry) = (q.x - e0[0], q.y - e0[1]);
                            let r2 = rx * rx + ry * ry;
                            if !(0.25..=64.0).contains(&r2) {
                                continue;
                            }
                            let nrm = [q.nx, q.ny];
                            if (dx0 * nrm[0] + dy0 * nrm[1]) * side < min_face {
                                continue;
                            }
                            let dp = nrm[0] * up[0] + nrm[1] * up[1];
                            let dn = nrm[0] * un[0] + nrm[1] * un[1];
                            if dp > 0.65 && dp > dn + 0.05 && (rx * up[0] + ry * up[1]).abs() <= 2.5 {
                                fp.push(q.x, q.y);
                            } else if dn > 0.65 && dn > dp + 0.05 && (rx * un[0] + ry * un[1]).abs() <= 2.5 {
                                fn_.push(q.x, q.y);
                            }
                        }
                    }
                }
                let (qpx, qpy, upx, upy) = fp.line(e0, up);
                let (qnx, qny, unx, uny) = fn_.line(e0, un);
                if upx * unx + upy * uny < -0.97 {
                    continue;
                }
                let hp =
                    (((px - qpx) * upx + (py - qpy) * upy) * side).max(((px - qnx) * unx + (py - qny) * uny) * side);
                if hp > 0.0 {
                    *v = side * dist.min(hp.max(dist / miter));
                }
            }
        });
        out
    }
}

#[derive(Default)]
struct WallFit {
    n: f32,
    sx: f32,
    sy: f32,
    sxx: f32,
    sxy: f32,
    syy: f32,
}

impl WallFit {
    #[inline]
    fn push(&mut self, x: f32, y: f32) {
        self.n += 1.0;
        self.sx += x;
        self.sy += y;
        self.sxx += x * x;
        self.sxy += x * y;
        self.syy += y * y;
    }

    #[inline]
    fn line(&self, anchor: [f32; 2], fallback: [f32; 2]) -> (f32, f32, f32, f32) {
        if self.n < 3.0 {
            return (anchor[0], anchor[1], fallback[0], fallback[1]);
        }
        let inv = 1.0 / self.n;
        let mx = self.sx * inv;
        let my = self.sy * inv;
        let cxx = (self.sxx * inv - mx * mx).max(0.0);
        let cxy = self.sxy * inv - mx * my;
        let cyy = (self.syy * inv - my * my).max(0.0);
        let diff = cxx - cyy;
        let disc = (diff * diff + 4.0 * cxy * cxy).sqrt();
        if disc < 0.25 {
            return (anchor[0], anchor[1], fallback[0], fallback[1]);
        }
        let (tx, ty) = if cxx >= cyy { (0.5 * (diff + disc), cxy) } else { (cxy, 0.5 * (-diff + disc)) };
        let tl = (tx * tx + ty * ty).sqrt();
        if tl <= 1e-6 {
            return (anchor[0], anchor[1], fallback[0], fallback[1]);
        }
        let (mut ux, mut uy) = (-ty / tl, tx / tl);
        if ux * fallback[0] + uy * fallback[1] < 0.0 {
            ux = -ux;
            uy = -uy;
        }
        let align = ux * fallback[0] + uy * fallback[1];
        let anchor_dist = ((mx - anchor[0]) * ux + (my - anchor[1]) * uy).abs();
        if align < 0.88 || anchor_dist > 1.5 {
            return (anchor[0], anchor[1], fallback[0], fallback[1]);
        }
        (mx, my, ux, uy)
    }
}

/// Coverage of `{ d <= r }` for one pixel with a one-pixel antialiasing ramp.
#[inline]
pub fn cover(d: f32, r: f32) -> f32 {
    (r - d + 0.5).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disc_distances_are_accurate() {
        let (w, h) = (96, 96);
        let (cx, cy, r) = (48.0f32, 48.0f32, 20.0f32);
        // Antialiased disc by supersampling.
        let mut a = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut s = 0.0;
                for sy in 0..4 {
                    for sx in 0..4 {
                        let px = x as f32 + (sx as f32 + 0.5) / 4.0;
                        let py = y as f32 + (sy as f32 + 0.5) / 4.0;
                        if ((px - cx).powi(2) + (py - cy).powi(2)).sqrt() < r {
                            s += 1.0 / 16.0;
                        }
                    }
                }
                a[y * w + x] = s;
            }
        }
        let f = Sdf::new(&a, w, h, 40.0);
        let mut worst = 0.0f32;
        for y in 0..h {
            for x in 0..w {
                let true_d = ((x as f32 + 0.5 - cx).powi(2) + (y as f32 + 0.5 - cy).powi(2)).sqrt() - r;
                if true_d.abs() < 30.0 {
                    worst = worst.max((f.d[y * w + x] - true_d).abs());
                }
            }
        }
        assert!(worst < 0.25, "worst error {worst}");
    }

    #[test]
    fn square_corner_is_sharp_when_asked() {
        let (w, h) = (64, 64);
        let mut a = vec![0.0f32; w * h];
        for y in 16..48 {
            for x in 16..48 {
                a[y * w + x] = 1.0;
            }
        }
        let f = Sdf::new(&a, w, h, 20.0);
        let s = f.sharp(2.0);
        // Diagonally out from the corner (16, 16): euclidean ~ 7.78, mitered 5.5.
        let i = 10 * w + 10;
        assert!((f.d[i] - 7.778).abs() < 0.2, "{}", f.d[i]);
        assert!((s[i] - 5.5).abs() < 0.2, "{}", s[i]);
        // Straight edge unchanged.
        let j = 32 * w + 10;
        assert!((s[j] - 5.5).abs() < 0.2 && (f.d[j] - 5.5).abs() < 0.2);
    }

    #[test]
    fn acute_corner_respects_miter_limit() {
        let (w, h) = (128, 128);
        // 30-degree wedge pointing left from x = 90 toward tip at (64, 64).
        let half = 15.0f32.to_radians().tan();
        let mut a = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let dx = x as f32 + 0.5 - 64.0;
                let dy = (y as f32 + 0.5 - 64.0).abs();
                if (0.0..=40.0).contains(&dx) && dy <= dx * half {
                    a[y * w + x] = 1.0;
                }
            }
        }
        let f = Sdf::new(&a, w, h, 40.0);
        let s2 = f.sharp(2.0);
        let s6 = f.sharp(6.0);
        // 24 px straight left of tip: true miter distance is 24 * sin(15 deg) ~ 6.21.
        // With miter=2 it is clamped to 24 / 2 = 12; with miter=6 it stays near 6.21.
        let i = 64 * w + 40;
        assert!(s2[i] > 11.0, "expected miter=2 clamp, got {}", s2[i]);
        assert!(s6[i] < 7.2, "expected miter=6 sharp tip, got {}", s6[i]);
    }
}
