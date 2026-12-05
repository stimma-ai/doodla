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
//! TODO(consolidate): the core now has the same transform (`doodla_core::distance`,
//! negative inside). Switching to it lights slanted edges identically, but at 4
//! threads it is about a quarter slower here (`relief_height` of a 2048 px shape:
//! 21 to 22 ms with this copy, 27 to 29 ms with the core's), and every material
//! that raises a shape pays it. Move to the core once it is as fast.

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

/// Collects boundary seeds per row: `(x_column, [edge_x, edge_y, nx, ny])`,
/// sorted by ascending `x` within each row.
fn row_edge_points(cov: &[f32], w: usize, h: usize) -> Vec<Vec<(u32, [f32; 4])>> {
    par::map(h, |y| {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(h - 1);
        let r_prev = &cov[ym1 * w..(ym1 + 1) * w];
        let r_curr = &cov[y * w..(y + 1) * w];
        let r_next = &cov[yp1 * w..(yp1 + 1) * w];
        let mut seeds = Vec::new();
        for x in 0..w {
            let a = r_curr[x].clamp(0.0, 1.0);
            let inside = a >= 0.5;
            let mut seed = a > 1.0e-3 && a < 1.0 - 1.0e-3;
            if !seed {
                // A hard step to a neighbor that is itself fully on or off. A partly covered
                // neighbor is a seed already, with a better estimate of the edge.
                let check = |b: f32| (b >= 0.5) != inside && !(1.0e-3..=1.0 - 1.0e-3).contains(&b);
                if (x + 1 < w && check(r_curr[x + 1]))
                    || (x > 0 && check(r_curr[x - 1]))
                    || (y + 1 < h && check(r_next[x]))
                    || (y > 0 && check(r_prev[x]))
                {
                    seed = true;
                }
            }
            if !seed {
                continue;
            }
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            // Sobel gradient of coverage; the outward normal points down the gradient.
            let gx = (r_prev[xp1] + 2.0 * r_curr[xp1] + r_next[xp1]) - (r_prev[xm1] + 2.0 * r_curr[xm1] + r_next[xm1]);
            let gy = (r_next[xm1] + 2.0 * r_next[x] + r_next[xp1]) - (r_prev[xm1] + 2.0 * r_prev[x] + r_prev[xp1]);
            let len = (gx * gx + gy * gy).sqrt();
            let (nx, ny) = if len > 1.0e-6 { (-gx / len, -gy / len) } else { (0.0, 0.0) };
            let off = if len > 1.0e-6 { edge_offset(a, nx.abs(), ny.abs()) } else { a - 0.5 };
            seeds.push((x as u32, [x as f32 + nx * off, y as f32 + ny * off, nx, ny]));
        }
        seeds
    })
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

/// Active window of a bounded distance field in pixel coordinates.
#[derive(Clone, Debug)]
pub(crate) struct BoundedDistance {
    /// Window origin `(x0, y0)` and size `(bw, bh)` inside the full `w x h` grid.
    pub x0: usize,
    pub y0: usize,
    pub bw: usize,
    pub bh: usize,
    /// Signed distances in pixels for the window (`bw * bh`, positive inside).
    pub data: Vec<f32>,
    /// Sign outside the window: `true` if the exterior is inside the shape (`cov >= 0.5`).
    pub exterior_inside: bool,
    /// True if there was no edge anywhere in the coverage raster.
    pub empty: bool,
}

/// Computes signed distance in pixels on a sub-window `[bx0..bx1, by0..by1]` using
/// already-collected per-row seeds. When `max_dist` is `Some(d)`, relaxation skips
/// pixels clearly farther than `d` from the edge.
fn solve_window(
    cov: &[f32],
    w: usize,
    row_seeds: &[Vec<(u32, [f32; 4])>],
    pts: &[[f32; 4]],
    row_offsets: &[u32],
    bx0: usize,
    by0: usize,
    bw: usize,
    bh: usize,
    max_dist: Option<f32>,
) -> Vec<f32> {
    // Rows: squared distance to, and global seed ID of, the nearest seed in the same row.
    // Because each row's seeds are sorted by ascending x, one linear sweep finds the nearest.
    let mut rowd: Vec<(f32, u32)> = vec![(INF, u32::MAX); bw * bh];
    par::rows_mut(&mut rowd, bw, |ly, row| {
        let y = by0 + ly;
        let seeds = &row_seeds[y];
        if seeds.is_empty() {
            return;
        }
        let base_id = row_offsets[y];
        let mut j = 0usize;
        let last_j = seeds.len() - 1;
        for (lx, slot) in row.iter_mut().enumerate() {
            let x = (bx0 + lx) as u32;
            while j < last_j && (seeds[j].0 + seeds[j + 1].0) < 2 * x {
                j += 1;
            }
            let d = x as f32 - seeds[j].0 as f32;
            *slot = (d * d, base_id + j as u32);
        }
    });

    // Columns (as rows of the transposed buffer): lower envelope of parabolas gives
    // each pixel its nearest seed's global ID (`u32::MAX` for none).
    let colt = transpose(&rowd, bw, bh);
    drop(rowd);
    let mut seedt = vec![u32::MAX; bw * bh];
    par::rows_mut_init(&mut seedt, bh, Envelope::default, |env, lx, out| {
        let col = &colt[lx * bh..(lx + 1) * bh];
        let n = bh;
        env.v.resize(n, 0);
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
        for (ly, o) in out.iter_mut().enumerate() {
            while env.z[k + 1] < ly as f64 {
                k += 1;
            }
            let sy = env.v[k];
            *o = col[sy].1;
        }
    });
    drop(colt);
    let mut seed = transpose(&seedt, bh, bw);
    let mut scratch = seedt; // reuse allocation (same length bw * bh)

    // The nearest seed by center is not always the one with the nearest edge point;
    // a neighbor's seed often is. Two passes of checking the 3 x 3 neighborhood fix it,
    // skipping pixels whose entire 3 x 3 neighborhood already shares the same seed.
    let relax_lim2 = max_dist.map(|d| (d + 2.5) * (d + 2.5));
    for _ in 0..2 {
        std::mem::swap(&mut seed, &mut scratch);
        let prev = &scratch;
        par::rows_mut(&mut seed, bw, |ly, row| {
            let y0 = ly.saturating_sub(1);
            let y1 = (ly + 1).min(bh - 1);
            let gy = (by0 + ly) as f32;
            let r0 = &prev[y0 * bw..(y0 + 1) * bw];
            let r1 = &prev[ly * bw..(ly + 1) * bw];
            let r2 = &prev[y1 * bw..(y1 + 1) * bw];
            for (lx, s_out) in row.iter_mut().enumerate() {
                let best_init = r1[lx];
                let x0 = lx.saturating_sub(1);
                let x1 = (lx + 1).min(bw - 1);
                let c00 = r0[x0];
                let c01 = r0[lx];
                let c02 = r0[x1];
                let c10 = r1[x0];
                let c12 = r1[x1];
                let c20 = r2[x0];
                let c21 = r2[lx];
                let c22 = r2[x1];
                if (c00 == best_init)
                    & (c01 == best_init)
                    & (c02 == best_init)
                    & (c10 == best_init)
                    & (c12 == best_init)
                    & (c20 == best_init)
                    & (c21 == best_init)
                    & (c22 == best_init)
                {
                    *s_out = best_init;
                    continue;
                }
                let gx = (bx0 + lx) as f32;
                let mut best = best_init;
                let mut bd = seg_dist2(gx, gy, &pts[best as usize]);
                if let Some(lim2) = relax_lim2
                    && bd > lim2
                {
                    *s_out = best;
                    continue;
                }
                for c in [c00, c01, c02, c10, c12, c20, c21, c22] {
                    if c != best {
                        let d = seg_dist2(gx, gy, &pts[c as usize]);
                        if d < bd {
                            bd = d;
                            best = c;
                        }
                    }
                }
                *s_out = best;
            }
        });
    }
    drop(scratch);

    let mut out = vec![0.0f32; bw * bh];
    par::rows_mut(&mut out, bw, |ly, row| {
        let y = by0 + ly;
        let gy = y as f32;
        let cov_row = &cov[y * w + bx0..y * w + bx0 + bw];
        let seed_row = &seed[ly * bw..(ly + 1) * bw];
        for lx in 0..bw {
            let gx = (bx0 + lx) as f32;
            let d = seg_dist2(gx, gy, &pts[seed_row[lx] as usize]).sqrt();
            row[lx] = if cov_row[lx] >= 0.5 { d } else { -d };
        }
    });
    out
}

/// Flattens per-row seeds into `pts`, returning `(pts, row_offsets, seed_bbox)`.
fn pack_seeds(row_seeds: &[Vec<(u32, [f32; 4])>]) -> (Vec<[f32; 4]>, Vec<u32>, Option<[usize; 4]>) {
    let mut total = 0usize;
    let mut row_offsets = Vec::with_capacity(row_seeds.len());
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for (y, rs) in row_seeds.iter().enumerate() {
        row_offsets.push(total as u32);
        if !rs.is_empty() {
            total += rs.len();
            x0 = x0.min(rs[0].0 as usize);
            x1 = x1.max(rs[rs.len() - 1].0 as usize);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
    }
    if total == 0 {
        return (Vec::new(), row_offsets, None);
    }
    let mut pts = Vec::with_capacity(total);
    for rs in row_seeds {
        for &(_, pt) in rs {
            pts.push(pt);
        }
    }
    (pts, row_offsets, Some([x0, y0, x1 + 1, y1 + 1]))
}

/// Signed distance in pixels on the active bounding box of the shape's boundary,
/// padded by `margin` pixels. Every pixel outside the returned window is guaranteed
/// to be at least `margin` pixels from any edge.
pub(crate) fn signed_distance_bounded_px(cov: &[f32], w: usize, h: usize, margin: f32) -> BoundedDistance {
    assert_eq!(cov.len(), w * h, "coverage length");
    if w == 0 || h == 0 {
        return BoundedDistance { x0: 0, y0: 0, bw: 0, bh: 0, data: Vec::new(), exterior_inside: false, empty: true };
    }
    let row_seeds = row_edge_points(cov, w, h);
    let (pts, row_offsets, bbox) = pack_seeds(&row_seeds);
    let Some([sx0, sy0, sx1, sy1]) = bbox else {
        return BoundedDistance {
            x0: 0,
            y0: 0,
            bw: 0,
            bh: 0,
            data: Vec::new(),
            exterior_inside: cov[0] >= 0.5,
            empty: true,
        };
    };
    let pad = margin.ceil().max(2.0) as usize + 2;
    let bx0 = sx0.saturating_sub(pad);
    let by0 = sy0.saturating_sub(pad);
    let bx1 = (sx1 + pad).min(w);
    let by1 = (sy1 + pad).min(h);
    let bw = bx1 - bx0;
    let bh = by1 - by0;
    // Check a corner outside the window (or cov[0] if window covers the whole image).
    let exterior_inside = if bx0 > 0 || by0 > 0 {
        cov[0] >= 0.5
    } else if bx1 < w || by1 < h {
        cov[w * h - 1] >= 0.5
    } else {
        false
    };
    let data = solve_window(cov, w, &row_seeds, &pts, &row_offsets, bx0, by0, bw, bh, Some(margin));
    BoundedDistance { x0: bx0, y0: by0, bw, bh, data, exterior_inside, empty: false }
}

/// Signed distance in pixels from a coverage raster (`w x h`, values 0..1):
/// positive inside (coverage above one half), negative outside, zero on the edge.
/// With no edge at all, every value is `±(w + h)`.
pub fn signed_distance_px(cov: &[f32], w: usize, h: usize) -> Vec<f32> {
    assert_eq!(cov.len(), w * h, "coverage length");
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let row_seeds = row_edge_points(cov, w, h);
    let (pts, row_offsets, bbox) = pack_seeds(&row_seeds);
    let far = (w + h) as f32;
    if bbox.is_none() {
        return cov.iter().map(|&a| if a >= 0.5 { far } else { -far }).collect();
    }
    solve_window(cov, w, &row_seeds, &pts, &row_offsets, 0, 0, w, h, None)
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
