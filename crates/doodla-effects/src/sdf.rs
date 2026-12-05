//! Signed distance to the edge of a layer's alpha, with sub-pixel accuracy.
//!
//! The edge is where alpha crosses 0.5. Every pair of neighboring pixels whose alphas
//! straddle 0.5 contributes a crossing point, placed by linear interpolation, so both
//! antialiased and hard edges are located to a fraction of a pixel. Each pixel keeps
//! its nearest crossing as a seed; jump flooding then gives every pixel within the
//! requested range its nearest seed. Distances are in pixels, positive outside the
//! shape and negative inside.
//!
// TODO(consolidate): a distance transform belongs in doodla-core once a second family needs it.

use doodla_core::par;

/// A distance field with the nearest edge point of every pixel.
pub struct Sdf {
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
    /// Signed distance in pixels (positive outside); `±INFINITY` beyond the range.
    pub d: Vec<f32>,
    /// Index of the pixel whose seed is nearest, or `u32::MAX`.
    near: Vec<u32>,
    /// Seed point per pixel (pixel coordinates; NaN for none).
    seed: Vec<[f32; 2]>,
    /// Outward unit normal of the edge at each seed.
    normal: Vec<[f32; 2]>,
}

impl Sdf {
    /// The distance field of `alpha` (`w x h`), exact out to `range` pixels from the edge.
    pub fn new(alpha: &[f32], w: usize, h: usize, range: f32) -> Self {
        let a = |x: usize, y: usize| alpha[y * w + x];
        let mut seed = vec![[f32::NAN; 2]; w * h];
        let mut normal = vec![[0.0f32; 2]; w * h];
        par::rows_mut(&mut seed, w, |y, row| {
            for (x, s) in row.iter_mut().enumerate() {
                let ap = a(x, y);
                let pin = ap >= 0.5;
                let cross = |qx: isize, qy: isize, hard: bool| -> Option<(f32, [f32; 2])> {
                    if qx < 0 || qy < 0 || qx >= w as isize || qy >= h as isize {
                        return None;
                    }
                    let aq = a(qx as usize, qy as usize);
                    if (aq >= 0.5) == pin || hard && (ap - aq).abs() < 0.9 {
                        return None;
                    }
                    let t = ((ap - 0.5) / (ap - aq)).clamp(0.0, 1.0);
                    let dx = (qx - x as isize) as f32 * t;
                    let dy = (qy - y as isize) as f32 * t;
                    Some((dx * dx + dy * dy, [x as f32 + 0.5 + dx, y as f32 + 0.5 + dy]))
                };
                let pick = |offs: &[(isize, isize)], hard: bool| {
                    offs.iter()
                        .filter_map(|&(dx, dy)| cross(x as isize + dx, y as isize + dy, hard))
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
            for (x, n) in row.iter_mut().enumerate() {
                if seed[y * w + x][0].is_nan() {
                    continue;
                }
                let g = |dx: isize, dy: isize| {
                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    a(xx, yy)
                };
                let gx = (g(1, -1) + 2.0 * g(1, 0) + g(1, 1)) - (g(-1, -1) + 2.0 * g(-1, 0) + g(-1, 1));
                let gy = (g(-1, 1) + 2.0 * g(0, 1) + g(1, 1)) - (g(-1, -1) + 2.0 * g(0, -1) + g(1, -1));
                let l = (gx * gx + gy * gy).sqrt();
                *n = if l > 1e-6 { [-gx / l, -gy / l] } else { [0.0, 0.0] };
            }
        });
        let mut near: Vec<u32> = (0..w * h).map(|i| if seed[i][0].is_nan() { u32::MAX } else { i as u32 }).collect();
        // Jump flooding: steps from the largest power of two within range down to 1,
        // then one more pass at 1 to mend the rare misses.
        let mut steps = Vec::new();
        let mut k = (range.max(1.0) + 2.0).min((w.max(h)) as f32) as usize;
        k = k.next_power_of_two();
        while k >= 1 {
            steps.push(k);
            k /= 2;
        }
        steps.push(1);
        let mut next = near.clone();
        for &st in &steps {
            let s = st as isize;
            let (cur, sd) = (&near, &seed);
            par::rows_mut(&mut next, w, |y, row| {
                let py = y as f32 + 0.5;
                for (x, out) in row.iter_mut().enumerate() {
                    let px = x as f32 + 0.5;
                    let mut best = cur[y * w + x];
                    let mut bd = if best == u32::MAX {
                        f32::INFINITY
                    } else {
                        let q = sd[best as usize];
                        (q[0] - px).powi(2) + (q[1] - py).powi(2)
                    };
                    for dy in [-s, 0, s] {
                        let yy = y as isize + dy;
                        if yy < 0 || yy >= h as isize {
                            continue;
                        }
                        for dx in [-s, 0, s] {
                            let xx = x as isize + dx;
                            if xx < 0 || xx >= w as isize || (dx == 0 && dy == 0) {
                                continue;
                            }
                            let c = cur[yy as usize * w + xx as usize];
                            if c == u32::MAX || c == best {
                                continue;
                            }
                            let q = sd[c as usize];
                            let d = (q[0] - px).powi(2) + (q[1] - py).powi(2);
                            if d < bd {
                                bd = d;
                                best = c;
                            }
                        }
                    }
                    *out = best;
                }
            });
            std::mem::swap(&mut near, &mut next);
        }
        let mut d = vec![0.0f32; w * h];
        par::rows_mut(&mut d, w, |y, row| {
            for (x, v) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let inside = alpha[i] >= 0.5;
                let n = near[i];
                let dist = if n == u32::MAX {
                    f32::INFINITY
                } else {
                    let q = seed[n as usize];
                    ((q[0] - x as f32 - 0.5).powi(2) + (q[1] - y as f32 - 0.5).powi(2)).sqrt()
                };
                *v = if inside { -dist } else { dist };
            }
        });
        Self { w, h, d, near, seed, normal }
    }

    /// The distance field with convex corners kept sharp (mitered) instead of rounded,
    /// as an offset by straight edges would give. `miter` limits how far a sharp
    /// corner may reach, as a multiple of the distance.
    pub fn sharp(&self, miter: f32) -> Vec<f32> {
        let (w, h) = (self.w, self.h);
        let mut out = self.d.clone();
        par::rows_mut(&mut out, w, |y, row| {
            let py = y as f32 + 0.5;
            for (x, v) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let dist = self.d[i].abs();
                let n = self.near[i];
                if !(dist > 1.0) || !dist.is_finite() || n == u32::MAX {
                    continue;
                }
                let px = x as f32 + 0.5;
                let side = if self.d[i] >= 0.0 { 1.0 } else { -1.0 };
                // Edge points two to four pixels from the nearest one (the walls meeting
                // at a corner, past its rounded tip), each as a half-plane.
                let (nx, ny) = ((n as usize % w) as isize, (n as usize / w) as isize);
                let e0 = self.seed[n as usize];
                let mut hp = f32::NEG_INFINITY;
                for yy in (ny - 4).max(0)..(ny + 5).min(h as isize) {
                    for xx in (nx - 4).max(0)..(nx + 5).min(w as isize) {
                        let j = yy as usize * w + xx as usize;
                        let q = self.seed[j];
                        if q[0].is_nan() {
                            continue;
                        }
                        let r2 = (q[0] - e0[0]).powi(2) + (q[1] - e0[1]).powi(2);
                        if !(4.0..=16.0).contains(&r2) {
                            continue;
                        }
                        let nn = self.normal[j];
                        let v2 = ((px - q[0]) * nn[0] + (py - q[1]) * nn[1]) * side;
                        hp = hp.max(v2);
                    }
                }
                if hp.is_finite() {
                    *v = side * dist.min(hp.max(dist / miter));
                }
            }
        });
        out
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
}
