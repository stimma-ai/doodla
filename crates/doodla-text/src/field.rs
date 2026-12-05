//! Text as a field: coverage, signed distance, and shaped profiles built from them.

use doodla_core::par;

/// Squared distance used for "no seed".
const FAR: f32 = 1e20;

/// One-dimensional squared Euclidean distance transform of `f` in place (lower
/// envelope of parabolas rooted at each sample). `v` and `z` are scratch.
fn edt_1d(f: &mut [f32], v: &mut Vec<usize>, z: &mut Vec<f32>, d: &mut Vec<f32>) {
    let n = f.len();
    if n == 0 {
        return;
    }
    v.clear();
    z.clear();
    d.clear();
    d.resize(n, 0.0);
    v.resize(n, 0);
    z.resize(n + 1, 0.0);
    let mut k = 0usize;
    // Skip leading samples with no seed so the envelope starts at a real one.
    let first = match f.iter().position(|&x| x < FAR) {
        Some(i) => i,
        None => return,
    };
    v[0] = first;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in first + 1..n {
        if f[q] >= FAR {
            continue;
        }
        let qf = q as f32;
        loop {
            let p = v[k];
            let pf = p as f32;
            let s = ((f[q] + qf * qf) - (f[p] + pf * pf)) / (2.0 * qf - 2.0 * pf);
            if s <= z[k] && k > 0 {
                k -= 1;
                continue;
            }
            if s <= z[k] {
                // k == 0 and the new parabola wins everywhere.
                v[0] = q;
                z[0] = f32::NEG_INFINITY;
                z[1] = f32::INFINITY;
                break;
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f32::INFINITY;
            break;
        }
    }
    k = 0;
    for q in 0..n {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let p = v[k];
        let dx = qf - p as f32;
        d[q] = dx * dx + f[p];
    }
    f.copy_from_slice(d);
}

/// Squared distance (in pixels) from every pixel to the nearest pixel where `seed`
/// is true.
fn edt_2d(seed: impl Fn(usize) -> bool + Sync, w: usize, h: usize) -> Vec<f32> {
    // Columns first, through a transposed buffer so both passes run on rows.
    let mut t = vec![0.0f32; w * h];
    par::rows_mut(&mut t, h, |x, col| {
        for (y, v) in col.iter_mut().enumerate() {
            *v = if seed(y * w + x) { 0.0 } else { FAR };
        }
        let (mut v, mut z, mut d) = (Vec::new(), Vec::new(), Vec::new());
        edt_1d(col, &mut v, &mut z, &mut d);
    });
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = t[x * h + y];
        }
        let (mut v, mut z, mut d) = (Vec::new(), Vec::new(), Vec::new());
        edt_1d(row, &mut v, &mut z, &mut d);
    });
    out
}

/// Signed distance in pixels from coverage: negative inside the shape, positive
/// outside, zero on the edge. Partly covered pixels use their coverage to place the
/// edge within the pixel.
pub fn signed_distance(cov: &[f32], w: usize, h: usize) -> Vec<f32> {
    // Running-sum rasterizers leave float residue of about 1e-7 beside edges; it is
    // not ink and must not count as a partly covered edge pixel.
    const EPS: f32 = 1e-3;
    let cov: Vec<f32> = cov
        .iter()
        .map(|&c| {
            if c < EPS {
                0.0
            } else if c > 1.0 - EPS {
                1.0
            } else {
                c
            }
        })
        .collect();
    let cov = &cov[..];
    let (din, dout) = par::join(|| edt_2d(|i| cov[i] < 0.5, w, h), || edt_2d(|i| cov[i] >= 0.5, w, h));
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let c = cov[i];
            *o = if c > 0.0 && c < 1.0 {
                0.5 - c
            } else if c >= 0.5 {
                if din[i] >= FAR { -1e6 } else { -(din[i].sqrt() - 0.5) }
            } else if dout[i] >= FAR {
                1e6
            } else {
                dout[i].sqrt() - 0.5
            };
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn distance_of_a_block() {
        let (w, h) = (20, 10);
        let mut cov = vec![0.0f32; w * h];
        for y in 2..8 {
            for x in 5..15 {
                cov[y * w + x] = 1.0;
            }
        }
        let d = signed_distance(&cov, w, h);
        // Center of the block: 3 pixels from the top and bottom edges.
        assert!((d[5 * w + 10] + 2.5).abs() < 1e-4, "{}", d[5 * w + 10]);
        // Two pixels left of the left edge.
        assert!((d[5 * w + 3] - 1.5).abs() < 1e-4, "{}", d[5 * w + 3]);
    }
}
