//! Signed distance from coverage, with sub-pixel accuracy at antialiased edges.
//!
//! Every pixel on the boundary (partly covered, or fully covered next to an
//! uncovered neighbor) becomes a seed holding its own estimate of where the edge
//! crosses it, found from the coverage value and the coverage gradient. An exact
//! Euclidean feature transform (a nearest-seed scan along rows, then the lower
//! envelope of parabolas down columns) finds each pixel's nearest seed, and the
//! distance is measured to that seed's edge point rather than to its center. The
//! result is smooth enough to differentiate: slanted and curved edges give clean
//! normals with no pixel-step ripples.
//!
//! TODO(consolidate): the fields family has an exact distance transform too
//! (`doodla_fields::distance`). It corrects distances by the nearest site's
//! coverage along one axis, which leaves pixel-step ripples on slanted edges that
//! show up as terracing once lit; this one measures to sub-pixel edge points.
//! Fold this into core (or fields) so both families share it.

use doodla_core::par;

const INF: f32 = 1.0e20;

/// Transposes a `w x h` row-major buffer into `h x w`.
pub(crate) fn transpose<T: Copy + Send + Sync + Default>(src: &[T], w: usize, h: usize) -> Vec<T> {
    let mut dst = vec![T::default(); w * h];
    const B: usize = 16;
    par::bands_mut(&mut dst, h, B, |x0, band| {
        let rows = band.len() / h;
        for y in 0..h {
            let s = &src[y * w + x0..y * w + x0 + rows];
            for (i, v) in s.iter().enumerate() {
                band[i * h + y] = *v;
            }
        }
    });
    dst
}

/// Signed distance from a pixel center to a straight edge crossing it (positive
/// when the center is inside), from the pixel's box-filtered coverage `a` and the
/// edge normal's absolute components. Inverts the exact area of a unit square cut
/// by a line: linear while the line crosses two opposite sides, quadratic once it
/// only clips a corner.
#[inline]
fn edge_offset(a: f32, nx: f32, ny: f32) -> f32 {
    let (p, q) = if nx >= ny { (nx, ny) } else { (ny, nx) };
    let lin = (a - 0.5) * p;
    if q < 1.0e-4 {
        return lin;
    }
    let c = 0.5 * (p - q);
    if lin.abs() <= c {
        return lin;
    }
    let e = 0.5 * (p + q);
    let k = 2.0 * p * q;
    if a > 0.5 { e - (k * (1.0 - a)).max(0.0).sqrt() } else { (k * a).max(0.0).sqrt() - e }
}

/// Where the edge crosses each boundary pixel, in pixel coordinates (centers at
/// integers), and the edge's outward normal: `[x, y, nx, ny]`; `NaN` for pixels
/// that are not on the boundary.
fn edge_points(cov: &[f32], w: usize, h: usize) -> Vec<[f32; 4]> {
    let mut pts = vec![[f32::NAN; 4]; w * h];
    par::rows_mut(&mut pts, w, |y, row| {
        let at = |x: isize, y: isize| -> f32 {
            let x = x.clamp(0, w as isize - 1) as usize;
            let y = y.clamp(0, h as isize - 1) as usize;
            cov[y * w + x]
        };
        let yi = y as isize;
        for (x, out) in row.iter_mut().enumerate() {
            let xi = x as isize;
            let a = cov[y * w + x].clamp(0.0, 1.0);
            let inside = a >= 0.5;
            let mut seed = a > 1.0e-3 && a < 1.0 - 1.0e-3;
            if !seed {
                // A hard step to a neighbor that is itself fully on or off. A partly covered
                // neighbor is a seed already, with a better estimate of the edge.
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let (nx, ny) = (xi + dx, yi + dy);
                    if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                        let b = at(nx, ny);
                        if (b >= 0.5) != inside && !(1.0e-3..=1.0 - 1.0e-3).contains(&b) {
                            seed = true;
                            break;
                        }
                    }
                }
            }
            if !seed {
                continue;
            }
            // Sobel gradient of coverage; the outward normal points down the gradient.
            let gx = (at(xi + 1, yi - 1) + 2.0 * at(xi + 1, yi) + at(xi + 1, yi + 1))
                - (at(xi - 1, yi - 1) + 2.0 * at(xi - 1, yi) + at(xi - 1, yi + 1));
            let gy = (at(xi - 1, yi + 1) + 2.0 * at(xi, yi + 1) + at(xi + 1, yi + 1))
                - (at(xi - 1, yi - 1) + 2.0 * at(xi, yi - 1) + at(xi + 1, yi - 1));
            let len = (gx * gx + gy * gy).sqrt();
            let (nx, ny) = if len > 1.0e-6 { (-gx / len, -gy / len) } else { (0.0, 0.0) };
            let off = if len > 1.0e-6 { edge_offset(a, nx.abs(), ny.abs()) } else { a - 0.5 };
            *out = [x as f32 + nx * off, y as f32 + ny * off, nx, ny];
        }
    });
    pts
}

/// Half-length of the piece of edge each seed stands for, in pixels.
const SEGMENT: f32 = 0.6;

/// Squared distance from `(x, y)` to a seed's piece of edge: a short segment
/// through its edge point along the edge tangent.
#[inline]
fn seg_dist2(x: f32, y: f32, e: &[f32; 4]) -> f32 {
    let (dx, dy) = (x - e[0], y - e[1]);
    let (tx, ty) = (-e[3], e[2]);
    let along = (dx * tx + dy * ty).clamp(-SEGMENT, SEGMENT);
    let (rx, ry) = (dx - tx * along, dy - ty * along);
    rx * rx + ry * ry
}

/// Scratch for the 1D lower-envelope transform.
#[derive(Default)]
struct Envelope {
    v: Vec<usize>,
    z: Vec<f64>,
}

/// Signed distance in pixels from a coverage raster (`w x h`, values 0..1):
/// positive inside (coverage above one half), negative outside, zero on the edge.
/// With no edge at all, every value is `±(w + h)`.
pub fn signed_distance_px(cov: &[f32], w: usize, h: usize) -> Vec<f32> {
    assert_eq!(cov.len(), w * h, "coverage length");
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let pts = edge_points(cov, w, h);
    let far = (w + h) as f32;
    // Rows: squared distance to, and column of, the nearest seed in the same row.
    let mut rowd: Vec<(f32, u32)> = vec![(INF, 0); w * h];
    par::rows_mut(&mut rowd, w, |y, row| {
        let p = &pts[y * w..(y + 1) * w];
        let mut last: Option<usize> = None;
        for x in 0..w {
            if !p[x][0].is_nan() {
                last = Some(x);
            }
            if let Some(s) = last {
                let d = (x - s) as f32;
                row[x] = (d * d, s as u32);
            }
        }
        let mut next: Option<usize> = None;
        for x in (0..w).rev() {
            if !p[x][0].is_nan() {
                next = Some(x);
            }
            if let Some(s) = next {
                let d = (s - x) as f32;
                if d * d < row[x].0 {
                    row[x] = (d * d, s as u32);
                }
            }
        }
    });
    // Columns (as rows of the transposed buffer): lower envelope of parabolas gives
    // each pixel its nearest seed, as a pixel index (`u32::MAX` for none).
    let colt = transpose(&rowd, w, h);
    drop(rowd);
    let mut seedt = vec![u32::MAX; w * h];
    par::rows_mut_init(&mut seedt, h, Envelope::default, |env, x, out| {
        let col = &colt[x * h..(x + 1) * h];
        let n = h;
        env.v.clear();
        env.v.resize(n, 0);
        env.z.clear();
        env.z.resize(n + 1, 0.0);
        let Some(first) = col.iter().position(|c| c.0 < INF) else {
            return;
        };
        let f = |q: usize| col[q].0 as f64 + (q * q) as f64;
        let mut k = 0usize;
        env.v[0] = first;
        env.z[0] = f64::NEG_INFINITY;
        env.z[1] = f64::INFINITY;
        for q in first + 1..n {
            if col[q].0 >= INF {
                continue;
            }
            let fq = f(q);
            loop {
                let p = env.v[k];
                let s = (fq - f(p)) / (2.0 * (q - p) as f64);
                if s <= env.z[k] {
                    k -= 1;
                    continue;
                }
                k += 1;
                env.v[k] = q;
                env.z[k] = s;
                env.z[k + 1] = f64::INFINITY;
                break;
            }
        }
        k = 0;
        for (y, o) in out.iter_mut().enumerate() {
            while env.z[k + 1] < y as f64 {
                k += 1;
            }
            let sy = env.v[k];
            *o = (sy * w + col[sy].1 as usize) as u32;
        }
    });
    drop(colt);
    let mut seed = transpose(&seedt, h, w);
    drop(seedt);
    if seed[0] == u32::MAX {
        // No seed anywhere: no edge.
        return cov.iter().map(|&a| if a >= 0.5 { far } else { -far }).collect();
    }
    // The nearest seed by center is not always the one with the nearest edge point;
    // a neighbor's seed often is. Two passes of checking the 3 x 3 neighborhood fix it.
    let dist2 = |x: usize, y: usize, s: u32| seg_dist2(x as f32, y as f32, &pts[s as usize]);
    for _ in 0..2 {
        let prev = seed.clone();
        par::rows_mut(&mut seed, w, |y, row| {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for (x, s) in row.iter_mut().enumerate() {
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut best = *s;
                let mut bd = dist2(x, y, best);
                for ny in y0..=y1 {
                    for nx in x0..=x1 {
                        let c = prev[ny * w + nx];
                        if c != best {
                            let d = dist2(x, y, c);
                            if d < bd {
                                bd = d;
                                best = c;
                            }
                        }
                    }
                }
                *s = best;
            }
        });
    }
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let d = dist2(x, y, seed[i]).sqrt();
            *o = if cov[i] >= 0.5 { d } else { -d };
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    fn disc(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Vec<f32> {
        // Box-filtered coverage, 8 x 8 samples per pixel, like a rasterizer.
        let mut c = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut n = 0;
                for j in 0..8 {
                    for i in 0..8 {
                        let sx = x as f32 - 0.5 + (i as f32 + 0.5) / 8.0;
                        let sy = y as f32 - 0.5 + (j as f32 + 0.5) / 8.0;
                        if (sx - cx).powi(2) + (sy - cy).powi(2) <= r * r {
                            n += 1;
                        }
                    }
                }
                c[y * w + x] = n as f32 / 64.0;
            }
        }
        c
    }

    #[test]
    fn disc_distance_is_accurate() {
        let (w, h) = (96, 80);
        let (cx, cy, r) = (47.3, 39.6, 25.0);
        let sd = signed_distance_px(&disc(w, h, cx, cy, r), w, h);
        let mut worst = 0.0f32;
        let mut near = 0.0f32;
        let mut near_at = (0, 0, 0.0f32, 0.0f32);
        let mut at = (0, 0);
        for y in 0..h {
            for x in 0..w {
                let truth = r - ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
                let err = (sd[y * w + x] - truth).abs();
                if truth.abs() < 3.0 && err > near {
                    near = err;
                    near_at = (x, y, truth, sd[y * w + x]);
                }
                if truth.abs() < 12.0 && err > worst {
                    worst = err;
                    at = (x, y);
                }
            }
        }
        let (x, y) = at;
        let truth = r - ((x as f32 - cx).powi(2) + (y as f32 - cy).powi(2)).sqrt();
        assert!(near < 0.15, "worst error near the edge {near} at {near_at:?}");
        assert!(worst < 0.45, "worst error {worst} at {at:?}: truth {truth}, got {}", sd[y * w + x]);
    }

    #[test]
    fn empty_and_full() {
        let sd = signed_distance_px(&[0.0; 12], 4, 3);
        assert!(sd.iter().all(|&v| v == -7.0));
        let sd = signed_distance_px(&[1.0; 12], 4, 3);
        assert!(sd.iter().all(|&v| v == 7.0));
    }

    #[test]
    fn transpose_round_trip() {
        let src: Vec<u32> = (0..35).collect();
        let t = transpose(&src, 7, 5);
        assert_eq!(t[5 + 2], src[2 * 7 + 1]);
        assert_eq!(transpose(&t, 5, 7), src);
    }
}
