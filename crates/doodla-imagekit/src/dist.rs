//! Exact Euclidean distance transforms.
//!
//! The 1D pass is the lower envelope of parabolas (Felzenszwalb and Huttenlocher), run
//! down every column and then along every row, which gives exact squared distances in
//! linear time at any radius.
//!
//! TODO(consolidate): `doodla_fields::distance::edt` computes the same exact distances
//! but also returns the nearest site of every pixel, which makes the sticker outline
//! about 1.5 times slower; switch to it once fields has a distance-only path.

use doodla_core::par;

const INF: f32 = 1.0e20;

/// One 1D squared distance transform of `f` into `d`. `v` and `z` are scratch of
/// length `n` and `n + 1`.
fn dt1(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f64]) {
    let n = f.len();
    let mut k: isize = -1;
    for q in 0..n {
        let fq = f[q];
        if fq >= INF {
            continue;
        }
        let qf = q as f64;
        loop {
            if k < 0 {
                k = 0;
                v[0] = q;
                z[0] = f64::NEG_INFINITY;
                z[1] = f64::INFINITY;
                break;
            }
            let p = v[k as usize];
            let pf = p as f64;
            let s = ((fq as f64 + qf * qf) - (f[p] as f64 + pf * pf)) / (2.0 * (qf - pf));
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
        let dq = qf - p as f64;
        *out = (dq * dq) as f32 + f[p];
    }
}

/// Squared distance in pixels from every pixel center to the nearest pixel where
/// `feature` is true. Pixels with no feature anywhere get a huge value.
pub fn edt_sq(feature: &[bool], w: usize, h: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    // Columns, written transposed (one column per row of `cols`). Blocks of 16
    // columns are gathered together so the reads walk memory row by row.
    const B: usize = 16;
    let mut cols = vec![0.0f32; w * h];
    par::bands_mut(&mut cols, h, B, |x0, band| {
        let nb = band.len() / h;
        let mut f = vec![0.0f32; h * nb];
        for y in 0..h {
            let row = &feature[y * w + x0..y * w + x0 + nb];
            for (i, &on) in row.iter().enumerate() {
                f[i * h + y] = if on { 0.0 } else { INF };
            }
        }
        let mut v = vec![0usize; h];
        let mut z = vec![0.0f64; h + 1];
        for i in 0..nb {
            dt1(&f[i * h..(i + 1) * h], &mut band[i * h..(i + 1) * h], &mut v, &mut z);
        }
    });
    // Rows, gathering from the transposed columns in blocks of 16 rows.
    let mut out = vec![0.0f32; w * h];
    par::bands_mut(&mut out, w, B, |y0, band| {
        let nb = band.len() / w;
        let mut f = vec![0.0f32; w * nb];
        for x in 0..w {
            let col = &cols[x * h + y0..x * h + y0 + nb];
            for (i, &d) in col.iter().enumerate() {
                f[i * w + x] = d;
            }
        }
        let mut v = vec![0usize; w];
        let mut z = vec![0.0f64; w + 1];
        for i in 0..nb {
            dt1(&f[i * w..(i + 1) * w], &mut band[i * w..(i + 1) * w], &mut v, &mut z);
        }
    });
    out
}

/// Distance in pixels from each pixel to the 0.5 contour of `alpha`, positive inside
/// and negative outside. Pixels on a soft edge use their alpha for sub-pixel
/// placement. With `border_outside`, everything beyond the grid counts as outside,
/// so a fully opaque layer measures distance to its own edges.
pub fn signed_distance(alpha: &[f32], w: usize, h: usize, border_outside: bool) -> Vec<f32> {
    let pad = usize::from(border_outside);
    let (pw, ph) = (w + 2 * pad, h + 2 * pad);
    let mut inside = vec![false; pw * ph];
    for y in 0..h {
        for x in 0..w {
            inside[(y + pad) * pw + x + pad] = alpha[y * w + x] >= 0.5;
        }
    }
    let outside: Vec<bool> = inside.iter().map(|&b| !b).collect();
    let (to_in, to_out) = par::join(|| edt_sq(&inside, pw, ph), || edt_sq(&outside, pw, ph));
    let mut sd = vec![0.0f32; w * h];
    par::rows_mut(&mut sd, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let i = (y + pad) * pw + x + pad;
            let a = alpha[y * w + x];
            let mut d = if inside[i] { to_out[i].sqrt() - 0.5 } else { -(to_in[i].sqrt() - 0.5) };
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
    let mut outside = vec![true; pw * ph];
    for y in 0..h {
        for x in 0..w {
            outside[(y + pad) * pw + x + pad] = alpha[y * w + x] < 0.5;
        }
    }
    let to_out = edt_sq(&outside, pw, ph);
    let mut d = vec![0.0f32; w * h];
    par::rows_mut(&mut d, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let i = (y + pad) * pw + x + pad;
            let a = alpha[y * w + x];
            let mut v = if outside[i] { a - 0.5 } else { to_out[i].sqrt() - 0.5 };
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
        let (w, h) = (37, 23);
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
                assert_eq!(d[y * w + x], best, "at {x},{y}");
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
