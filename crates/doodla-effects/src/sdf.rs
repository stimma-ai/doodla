//! Signed distance to the edge of a layer's alpha, with sub-pixel accuracy.
//!
//! The edge is where alpha crosses 0.5 (treating pixels outside the layer as alpha 0).
//! Every pair of neighboring pixels whose alphas straddle 0.5 contributes a crossing
//! point, placed by linear interpolation, so both antialiased and hard edges are
//! located to a fraction of a pixel. A separable exact 2D Euclidean distance transform
//! (Felzenszwalb & Huttenlocher) finds every pixel's nearest boundary seed in O(W*H)
//! independent of range, followed by a 3x3 sub-pixel seed refinement. Distances are in
//! pixels, positive outside the shape and negative inside.
//!
//! TODO(consolidate): `doodla_core::distance::signed_distance_with_edges` gives the same
//! distances, edge points and normals (with coverage-placed edges), and the mitering
//! below ports to it directly. Measured on the effects benchmark inputs at 1024 x 1024
//! it was slower for outline (about 14 to 16.5 ms) and neon (about 29 to 31 ms), and a
//! little faster for bevel (about 19 to 17.5 ms); switch once it is at least as fast.

use doodla_core::par;

/// A distance field with the nearest edge point of every pixel.
pub struct Sdf {
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
    /// Signed distance in pixels (positive outside); `±INFINITY` if the layer has no edge.
    pub d: Vec<f32>,
    /// Index of the pixel whose seed is nearest, or `u32::MAX`.
    near: Vec<u32>,
    /// Seed point per pixel (pixel coordinates; NaN for none).
    seed: Vec<[f32; 2]>,
    /// Outward unit normal of the edge at each seed.
    normal: Vec<[f32; 2]>,
}

/// Band width for cache-friendly transposed column passes.
const TILE: usize = 32;

impl Sdf {
    /// The exact sub-pixel signed distance field of `alpha` (`w x h`).
    /// `_range` is accepted for callers that know their reach; the separable transform
    /// computes exact distances everywhere in O(w * h).
    pub fn new(alpha: &[f32], w: usize, h: usize, _range: f32) -> Self {
        if w == 0 || h == 0 {
            return Self { w, h, d: Vec::new(), near: Vec::new(), seed: Vec::new(), normal: Vec::new() };
        }
        let a_at = |qx: isize, qy: isize| -> f32 {
            if qx < 0 || qy < 0 || qx >= w as isize || qy >= h as isize {
                0.0
            } else {
                alpha[qy as usize * w + qx as usize]
            }
        };
        let mut seed = vec![[f32::NAN; 2]; w * h];
        let mut normal = vec![[0.0f32; 2]; w * h];
        par::rows_mut(&mut seed, w, |y, row| {
            let yi = y as isize;
            for (x, s) in row.iter_mut().enumerate() {
                let xi = x as isize;
                let ap = alpha[y * w + x];
                let pin = ap >= 0.5;
                let cross = |qx: isize, qy: isize, hard: bool| -> Option<(f32, [f32; 2])> {
                    let aq = a_at(qx, qy);
                    if (aq >= 0.5) == pin || (hard && (ap - aq).abs() < 0.9) {
                        return None;
                    }
                    let t = ((ap - 0.5) / (ap - aq)).clamp(0.0, 1.0);
                    let dx = (qx - xi) as f32 * t;
                    let dy = (qy - yi) as f32 * t;
                    Some((dx * dx + dy * dy, [x as f32 + 0.5 + dx, y as f32 + 0.5 + dy]))
                };
                let pick = |offs: &[(isize, isize)], hard: bool| {
                    offs.iter()
                        .filter_map(|&(dx, dy)| cross(xi + dx, yi + dy, hard))
                        .fold((f32::INFINITY, [f32::NAN; 2]), |b, c| if c.0 < b.0 { c } else { b })
                };
                let mut best = pick(&[(1, 0), (-1, 0), (0, 1), (0, -1)], false);
                // Diagonals catch the tips of hard (unantialiased) corners, where no
                // axial pair crosses.
                if best.1[0].is_nan() {
                    best = pick(&[(1, 1), (-1, 1), (1, -1), (-1, -1)], true);
                }
                *s = best.1;
            }
        });
        // Normals from the alpha gradient (Sobel), pointing toward lower alpha.
        par::rows_mut(&mut normal, w, |y, row| {
            let yi = y as isize;
            for (x, n) in row.iter_mut().enumerate() {
                if seed[y * w + x][0].is_nan() {
                    continue;
                }
                let xi = x as isize;
                let g = |dx: isize, dy: isize| a_at(xi + dx, yi + dy);
                let gx = (g(1, -1) + 2.0 * g(1, 0) + g(1, 1)) - (g(-1, -1) + 2.0 * g(-1, 0) + g(-1, 1));
                let gy = (g(-1, 1) + 2.0 * g(0, 1) + g(1, 1)) - (g(-1, -1) + 2.0 * g(0, -1) + g(1, -1));
                let l = (gx * gx + gy * gy).sqrt();
                *n = if l > 1e-6 { [-gx / l, -gy / l] } else { [0.0, 0.0] };
            }
        });

        // Pass 1 (rows): nearest seed column x in each row via forward + backward sweep.
        let mut row_bx = vec![u32::MAX; w * h];
        par::rows_mut(&mut row_bx, w, |y, row| {
            let srow = &seed[y * w..(y + 1) * w];
            let mut last = u32::MAX;
            for x in 0..w {
                if !srow[x][0].is_nan() {
                    last = x as u32;
                }
                row[x] = last;
            }
            let mut right = u32::MAX;
            for x in (0..w).rev() {
                if !srow[x][0].is_nan() {
                    right = x as u32;
                }
                if right != u32::MAX {
                    let left = row[x];
                    if left == u32::MAX || (right as usize - x) < (x - left as usize) {
                        row[x] = right;
                    }
                }
            }
        });

        // Pass 2 (columns, transposed into bands of TILE columns for cache locality):
        // exact 1D Felzenszwalb-Huttenlocher lower envelope of parabolas.
        let mut col_near = vec![u32::MAX; w * h];
        par::bands_mut(&mut col_near, h, TILE, |x0, band| {
            let bw = band.len() / h;
            let mut bx_tile = vec![u32::MAX; bw * h];
            for y in 0..h {
                let src = &row_bx[y * w + x0..y * w + x0 + bw];
                for k in 0..bw {
                    bx_tile[k * h + y] = src[k];
                }
            }
            let mut f = vec![0.0f64; h];
            let mut v = vec![0usize; h];
            let mut z = vec![0.0f64; h + 1];
            for k in 0..bw {
                let x = (x0 + k) as i64;
                let bx_col = &bx_tile[k * h..(k + 1) * h];
                let out_col = &mut band[k * h..(k + 1) * h];
                let mut env: isize = -1;
                for q in 0..h {
                    let bx = bx_col[q];
                    if bx == u32::MAX {
                        continue;
                    }
                    let dx = (x - bx as i64) as f64;
                    let fq = dx * dx;
                    f[q] = fq;
                    let qf = q as f64;
                    let fq_q2 = fq + qf * qf;
                    loop {
                        if env < 0 {
                            env = 0;
                            v[0] = q;
                            z[0] = f64::NEG_INFINITY;
                            z[1] = f64::INFINITY;
                            break;
                        }
                        let vk = v[env as usize];
                        let vkf = vk as f64;
                        let s = (fq_q2 - (f[vk] + vkf * vkf)) / (2.0 * (qf - vkf));
                        if s <= z[env as usize] {
                            env -= 1;
                        } else {
                            env += 1;
                            v[env as usize] = q;
                            z[env as usize] = s;
                            z[env as usize + 1] = f64::INFINITY;
                            break;
                        }
                    }
                }
                if env < 0 {
                    out_col.fill(u32::MAX);
                } else {
                    let mut ki = 0usize;
                    let kmax = env as usize;
                    for (q, dst) in out_col.iter_mut().enumerate() {
                        let qf = q as f64;
                        while ki < kmax && z[ki + 1] < qf {
                            ki += 1;
                        }
                        let sy = v[ki];
                        *dst = (sy * w) as u32 + bx_col[sy];
                    }
                }
            }
        });

        // Transpose back in TILE-row bands and refine each nearest discrete seed over its
        // 3x3 neighborhood so the closest sub-pixel crossing is always chosen.
        let mut near = vec![u32::MAX; w * h];
        par::bands_mut(&mut near, w, TILE, |y0, band| {
            let bh = band.len() / w;
            for x in 0..w {
                let col = &col_near[x * h + y0..x * h + y0 + bh];
                for dy in 0..bh {
                    band[dy * w + x] = col[dy];
                }
            }
        });
        let mut d = vec![0.0f32; w * h];
        par::rows_zip_mut(&mut d, w, alpha, w, |y, drow, arow| {
            let py = y as f32 + 0.5;
            let nrow = &near[y * w..(y + 1) * w];
            for x in 0..w {
                let inside = arow[x] >= 0.5;
                let n = nrow[x];
                let dist = if n == u32::MAX {
                    f32::INFINITY
                } else {
                    let px = x as f32 + 0.5;
                    let (nx, ny) = ((n as usize % w) as isize, (n as usize / w) as isize);
                    let mut bd = f32::INFINITY;
                    let y_lo = (ny - 1).max(0) as usize;
                    let y_hi = (ny + 1).min(h as isize - 1) as usize;
                    let x_lo = (nx - 1).max(0) as usize;
                    let x_hi = (nx + 1).min(w as isize - 1) as usize;
                    for yy in y_lo..=y_hi {
                        let srow = &seed[yy * w..];
                        for xx in x_lo..=x_hi {
                            let q = srow[xx];
                            if !q[0].is_nan() {
                                let d2 = (q[0] - px) * (q[0] - px) + (q[1] - py) * (q[1] - py);
                                if d2 < bd {
                                    bd = d2;
                                }
                            }
                        }
                    }
                    bd.sqrt()
                };
                drow[x] = if inside { -dist } else { dist };
            }
        });
        Self { w, h, d, near, seed, normal }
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
                let (nx, ny) = ((n as usize % w) as isize, (n as usize / w) as isize);
                let e0 = self.seed[n as usize];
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
                        let j = yy as usize * w + xx as usize;
                        let q = self.seed[j];
                        if q[0].is_nan() {
                            continue;
                        }
                        let (rx, ry) = (q[0] - e0[0], q[1] - e0[1]);
                        let r2 = rx * rx + ry * ry;
                        if !(2.0..=20.0).contains(&r2) {
                            continue;
                        }
                        let nrm = self.normal[j];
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
                        let j = yy as usize * w + xx as usize;
                        let q = self.seed[j];
                        if q[0].is_nan() {
                            continue;
                        }
                        let (rx, ry) = (q[0] - e0[0], q[1] - e0[1]);
                        let r2 = rx * rx + ry * ry;
                        if !(0.25..=64.0).contains(&r2) {
                            continue;
                        }
                        let nrm = self.normal[j];
                        if (dx0 * nrm[0] + dy0 * nrm[1]) * side < min_face {
                            continue;
                        }
                        let dp = nrm[0] * up[0] + nrm[1] * up[1];
                        let dn = nrm[0] * un[0] + nrm[1] * un[1];
                        if dp > 0.65 && dp > dn + 0.05 && (rx * up[0] + ry * up[1]).abs() <= 2.5 {
                            fp.push(q[0], q[1]);
                        } else if dn > 0.65 && dn > dp + 0.05 && (rx * un[0] + ry * un[1]).abs() <= 2.5 {
                            fn_.push(q[0], q[1]);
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
