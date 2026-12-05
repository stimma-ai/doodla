//! Exact Euclidean distance transforms.
//!
//! Two-pass separable exact squared Euclidean distance transform:
//! 1. Vertical pass in horizontal bands of rows (row-major, SIMD-friendly, no transpose)
//!    computing exact distance to the nearest feature in the same column.
//! 2. Horizontal pass using the lower envelope of parabolas (Felzenszwalb and Huttenlocher)
//!    with per-worker reusable scratch buffers.
//!
//! TODO(consolidate): `doodla_fields::distance::edt` computes nearest sites as well as
//! distances, which makes it much slower than a distance-only transform; switch once
//! `doodla-fields` exposes a fast distance-only path.

use doodla_core::par;

const INF: f32 = 1.0e20;
const INF_I64: i64 = i64::MAX / 4;
const BAND_ROWS: usize = 64;

/// One 1D squared distance transform of `f` (squared column distances, or `INF_I64`)
/// into `d`. `v` and `z` are reusable scratch buffers of length at least `n` and `n + 1`.
#[inline]
fn dt1(f: &[i64], d: &mut [f32], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let mut k: isize = -1;
    for q in 0..n {
        let fq = f[q];
        if fq >= INF_I64 {
            continue;
        }
        let q64 = q as i64;
        let q2 = q64 * q64;
        loop {
            if k < 0 {
                k = 0;
                v[0] = q;
                z[0] = f64::NEG_INFINITY;
                z[1] = f64::INFINITY;
                break;
            }
            let p = v[k as usize];
            let p64 = p as i64;
            let num = (fq - f[p]) + (q2 - p64 * p64);
            let s = num as f64 / (2 * (q64 - p64)) as f64;
            if s <= z[k as usize] {
                k -= 1;
                continue;
            }
            k += 1;
            v[k as usize] = q;
            z[k as usize] = s;
            z[k as usize + 1] = f64::INFINITY;
            break;
        }
    }
    if k < 0 {
        d.fill(INF);
        return;
    }
    let mut j = 0usize;
    for (q, out) in d.iter_mut().enumerate() {
        let qf = q as f64;
        while z[j + 1] < qf {
            j += 1;
        }
        let p = v[j];
        let dq = q as i64 - p as i64;
        *out = (dq * dq + f[p]) as f32;
    }
}

/// Squared distance in pixels from every pixel center to the nearest pixel where
/// `feat(y, x)` is true. Pixels with no feature anywhere get a huge value.
pub fn edt_sq_fn(w: usize, h: usize, feat: impl Fn(usize, usize) -> bool + Sync + Send) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    edt_sq_banded(w, h, feat)
}

/// Banded row-major exact squared EDT using `u16` when `h < 60_000` (fast SIMD path)
/// and `u32` otherwise.
fn edt_sq_banded(w: usize, h: usize, feat: impl Fn(usize, usize) -> bool + Sync + Send) -> Vec<f32> {
    if h < 60_000 { edt_sq_u16(w, h, feat) } else { edt_sq_u32(w, h, feat) }
}

fn edt_sq_u16(w: usize, h: usize, feat: impl Fn(usize, usize) -> bool + Sync + Send) -> Vec<f32> {
    const MAX: u16 = u16::MAX;
    let nb = h.div_ceil(BAND_ROWS);
    // Pass 1: each band computes its local vertical distances in row-major order.
    let bands: Vec<(Vec<u16>, Vec<u16>, Vec<u16>)> = par::map(nb, |b| {
        let y0 = b * BAND_ROWS;
        let y1 = (y0 + BAND_ROWS).min(h);
        let bh = y1 - y0;
        let mut local = vec![MAX; bh * w];
        let mut down = vec![MAX; w];
        for j in 0..bh {
            let y = y0 + j;
            let row = &mut local[j * w..(j + 1) * w];
            for x in 0..w {
                let d = if feat(y, x) { 0 } else { down[x].saturating_add(1) };
                down[x] = d;
                row[x] = d;
            }
        }
        let mut up = vec![MAX; w];
        for j in (0..bh).rev() {
            let y = y0 + j;
            let row = &mut local[j * w..(j + 1) * w];
            for x in 0..w {
                let d = if feat(y, x) { 0 } else { up[x].saturating_add(1) };
                up[x] = d;
                row[x] = row[x].min(d);
            }
        }
        (local, down, up)
    });

    // Pass 1b: propagate band boundary carries across the `nb` bands.
    let mut carry_above = vec![vec![MAX; w]; nb];
    for b in 1..nb {
        let prev_h = ((b * BAND_ROWS).min(h) - (b - 1) * BAND_ROWS) as u16;
        let prev_bot = &bands[b - 1].1;
        let (left, right) = carry_above.split_at_mut(b);
        let prev_carry = &left[b - 1];
        let dst = &mut right[0];
        for x in 0..w {
            dst[x] = prev_bot[x].min(prev_carry[x].saturating_add(prev_h));
        }
    }
    let mut carry_below = vec![vec![MAX; w]; nb];
    for b in (0..nb.saturating_sub(1)).rev() {
        let next_y0 = (b + 1) * BAND_ROWS;
        let next_h = ((next_y0 + BAND_ROWS).min(h) - next_y0) as u16;
        let next_top = &bands[b + 1].2;
        let (left, right) = carry_below.split_at_mut(b + 1);
        let next_carry = &right[0];
        let dst = &mut left[b];
        for x in 0..w {
            dst[x] = next_top[x].min(next_carry[x].saturating_add(next_h));
        }
    }

    // Pass 2: combine global vertical distance, square, and run 1D row EDT.
    let mut out = vec![0.0f32; w * h];
    par::rows_mut_init(
        &mut out,
        w,
        || (vec![0i64; w], vec![0usize; w], vec![0.0f64; w + 1]),
        |(f, v, z), y, row| {
            let b = y / BAND_ROWS;
            let y0 = b * BAND_ROWS;
            let y1 = (y0 + BAND_ROWS).min(h);
            let local_row = &bands[b].0[(y - y0) * w..(y - y0 + 1) * w];
            let ca = &carry_above[b];
            let cb = &carry_below[b];
            let dy_top = (y - y0 + 1) as u16;
            let dy_bot = (y1 - y) as u16;
            for x in 0..w {
                let d = local_row[x].min(ca[x].saturating_add(dy_top)).min(cb[x].saturating_add(dy_bot));
                f[x] = if d == MAX { INF_I64 } else { (d as i64) * (d as i64) };
            }
            dt1(f, row, v, z);
        },
    );
    out
}

fn edt_sq_u32(w: usize, h: usize, feat: impl Fn(usize, usize) -> bool + Sync + Send) -> Vec<f32> {
    const MAX: u32 = u32::MAX;
    let nb = h.div_ceil(BAND_ROWS);
    let bands: Vec<(Vec<u32>, Vec<u32>, Vec<u32>)> = par::map(nb, |b| {
        let y0 = b * BAND_ROWS;
        let y1 = (y0 + BAND_ROWS).min(h);
        let bh = y1 - y0;
        let mut local = vec![MAX; bh * w];
        let mut down = vec![MAX; w];
        for j in 0..bh {
            let y = y0 + j;
            let row = &mut local[j * w..(j + 1) * w];
            for x in 0..w {
                let d = if feat(y, x) { 0 } else { down[x].saturating_add(1) };
                down[x] = d;
                row[x] = d;
            }
        }
        let mut up = vec![MAX; w];
        for j in (0..bh).rev() {
            let y = y0 + j;
            let row = &mut local[j * w..(j + 1) * w];
            for x in 0..w {
                let d = if feat(y, x) { 0 } else { up[x].saturating_add(1) };
                up[x] = d;
                row[x] = row[x].min(d);
            }
        }
        (local, down, up)
    });

    let mut carry_above = vec![vec![MAX; w]; nb];
    for b in 1..nb {
        let prev_h = ((b * BAND_ROWS).min(h) - (b - 1) * BAND_ROWS) as u32;
        let prev_bot = &bands[b - 1].1;
        let (left, right) = carry_above.split_at_mut(b);
        let prev_carry = &left[b - 1];
        let dst = &mut right[0];
        for x in 0..w {
            dst[x] = prev_bot[x].min(prev_carry[x].saturating_add(prev_h));
        }
    }
    let mut carry_below = vec![vec![MAX; w]; nb];
    for b in (0..nb.saturating_sub(1)).rev() {
        let next_y0 = (b + 1) * BAND_ROWS;
        let next_h = ((next_y0 + BAND_ROWS).min(h) - next_y0) as u32;
        let next_top = &bands[b + 1].2;
        let (left, right) = carry_below.split_at_mut(b + 1);
        let next_carry = &right[0];
        let dst = &mut left[b];
        for x in 0..w {
            dst[x] = next_top[x].min(next_carry[x].saturating_add(next_h));
        }
    }

    let mut out = vec![0.0f32; w * h];
    par::rows_mut_init(
        &mut out,
        w,
        || (vec![0i64; w], vec![0usize; w], vec![0.0f64; w + 1]),
        |(f, v, z), y, row| {
            let b = y / BAND_ROWS;
            let y0 = b * BAND_ROWS;
            let y1 = (y0 + BAND_ROWS).min(h);
            let local_row = &bands[b].0[(y - y0) * w..(y - y0 + 1) * w];
            let ca = &carry_above[b];
            let cb = &carry_below[b];
            let dy_top = (y - y0 + 1) as u32;
            let dy_bot = (y1 - y) as u32;
            for x in 0..w {
                let d = local_row[x].min(ca[x].saturating_add(dy_top)).min(cb[x].saturating_add(dy_bot));
                f[x] = if d == MAX { INF_I64 } else { (d as i64) * (d as i64) };
            }
            dt1(f, row, v, z);
        },
    );
    out
}

/// Squared distance in pixels from every pixel center to the nearest pixel where
/// `feature` is true. Pixels with no feature anywhere get a huge value.
pub fn edt_sq(feature: &[bool], w: usize, h: usize) -> Vec<f32> {
    edt_sq_fn(w, h, |y, x| feature[y * w + x])
}

/// Distance in pixels from each pixel to the 0.5 contour of `alpha`, positive inside
/// and negative outside. Pixels on a soft edge use their alpha for sub-pixel
/// placement. With `border_outside`, everything beyond the grid counts as outside,
/// so a fully opaque layer measures distance to its own edges.
pub fn signed_distance(alpha: &[f32], w: usize, h: usize, border_outside: bool) -> Vec<f32> {
    let pad = usize::from(border_outside);
    let (pw, ph) = (w + 2 * pad, h + 2 * pad);
    let is_in = |y: usize, x: usize| -> bool {
        if border_outside && (x == 0 || y == 0 || x == pw - 1 || y == ph - 1) {
            false
        } else {
            alpha[(y - pad) * w + (x - pad)] >= 0.5
        }
    };
    let (to_in, to_out) = par::join(|| edt_sq_fn(pw, ph, is_in), || edt_sq_fn(pw, ph, |y, x| !is_in(y, x)));
    let mut sd = vec![0.0f32; w * h];
    par::rows_mut(&mut sd, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let i = (y + pad) * pw + x + pad;
            let a = alpha[y * w + x];
            let mut d = if a >= 0.5 { to_out[i].sqrt() - 0.5 } else { -(to_in[i].sqrt() - 0.5) };
            if a > 0.0 && a < 1.0 && d.abs() <= 1.0 {
                d = a - 0.5;
            }
            *out = d;
        }
    });
    sd
}

/// Distance in pixels from each pixel to the 0.5 contour of `alpha`, measured only
/// inside (outside pixels get a value at or below zero). Cheaper than
/// [`signed_distance`] when only the inside matters.
pub fn inside_distance(alpha: &[f32], w: usize, h: usize, border_outside: bool) -> Vec<f32> {
    let pad = usize::from(border_outside);
    let (pw, ph) = (w + 2 * pad, h + 2 * pad);
    let is_out = |y: usize, x: usize| -> bool {
        if border_outside && (x == 0 || y == 0 || x == pw - 1 || y == ph - 1) {
            true
        } else {
            alpha[(y - pad) * w + (x - pad)] < 0.5
        }
    };
    let to_out = edt_sq_fn(pw, ph, is_out);
    let mut d = vec![0.0f32; w * h];
    par::rows_mut(&mut d, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let i = (y + pad) * pw + x + pad;
            let a = alpha[y * w + x];
            let mut v = if a < 0.5 { a - 0.5 } else { to_out[i].sqrt() - 0.5 };
            if a > 0.0 && a < 1.0 && v <= 1.0 {
                v = a - 0.5;
            }
            *out = v;
        }
    });
    d
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn matches_brute_force() {
        for &(w, h) in &[(37, 23), (31, 140), (130, 130)] {
            let mut feat = vec![false; w * h];
            for (i, f) in feat.iter_mut().enumerate() {
                *f = doodla_core::rng::hash1(5, i as i64).is_multiple_of(41);
            }
            let d = edt_sq(&feat, w, h);
            for y in 0..h {
                for x in 0..w {
                    let mut best = f32::MAX;
                    for yy in 0..h {
                        for xx in 0..w {
                            if feat[yy * w + xx] {
                                let dx = x as f32 - xx as f32;
                                let dy = y as f32 - yy as f32;
                                best = best.min(dx * dx + dy * dy);
                            }
                        }
                    }
                    assert_eq!(d[y * w + x], best, "at {x},{y} for {w}x{h}");
                }
            }
        }
    }

    #[test]
    fn signed_distance_of_a_square() {
        let (w, h) = (40, 40);
        let mut a = vec![0.0f32; w * h];
        for y in 10..30 {
            for x in 10..30 {
                a[y * w + x] = 1.0;
            }
        }
        let sd = signed_distance(&a, w, h, false);
        assert!((sd[20 * w + 20] - 9.5).abs() < 1e-4);
        assert!((sd[20 * w + 5] + 4.5).abs() < 1e-4);
        let full = vec![1.0f32; 16];
        let sd = signed_distance(&full, 4, 4, true);
        assert!((sd[0] - 0.5).abs() < 1e-4 && (sd[5] - 1.5).abs() < 1e-4);
    }
}
