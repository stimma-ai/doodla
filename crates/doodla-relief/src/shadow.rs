//! Cast shadows from a height field.
//!
//! **Directional light:** a horizon sweep. Rows are visited moving away from the
//! light; every pixel keeps the highest shadow line carried to it along its ray, so
//! one pass finds every shadow at constant cost per pixel and any light angle. The
//! rays are carried as straight staircases (each row shifts the carried horizons by a
//! whole number of pixels), so a narrow caster keeps its full height however far its
//! shadow runs; only the value read out for each pixel is interpolated, once, at the
//! exact position of that pixel's own ray.
//!
//! **Positioned light:** every pixel marches toward the light over the relief, with
//! steps that lengthen with distance, and stops as soon as its ray clears the highest
//! point of the field.

use crate::distance::transpose;
use doodla_core::par;

/// How one row of a sweep reads the row before it.
#[derive(Clone, Copy)]
struct Step {
    /// Whole-pixel shift of the carried horizons.
    carry: isize,
    /// Integer part of where this row's own rays cross the previous row.
    read: isize,
    /// Fractional part of it.
    frac: f32,
}

/// The step for row `i` (counted from the first row of the sweep) of rays that move
/// `k` pixels sideways per row.
#[inline]
fn step_for(k: f64, i: usize) -> Step {
    let i = i as f64;
    let r_now = (k * i).round();
    let r_prev = (k * (i - 1.0)).round();
    // Where the carried staircase rays of the previous row really are, relative to
    // their columns, and so where this row's own rays meet them.
    let e = k * (i - 1.0) - r_prev;
    let f = k + e;
    let fi = f.floor();
    Step { carry: (r_now - r_prev) as isize, read: fi as isize, frac: (f - fi) as f32 }
}

#[inline]
fn clamp_idx(x: isize, last: isize) -> usize {
    x.clamp(0, last) as usize
}

/// Carries the horizons of `prev` one row into `cur`.
#[inline]
fn carry_row(hrow: &[f32], prev: &[f32], cur: &mut [f32], st: Step, drop: f32) {
    let w = hrow.len() as isize;
    let last = w - 1;
    let lo = (-st.carry).clamp(0, w);
    let hi = (w - st.carry).clamp(lo, w);
    for x in (0..lo).chain(hi..w) {
        let m = prev[clamp_idx(x + st.carry, last)] - drop;
        cur[x as usize] = hrow[x as usize].max(m);
    }
    let (lo, hi) = (lo as usize, hi as usize);
    if lo < hi {
        let p = &prev[(lo as isize + st.carry) as usize..(hi as isize + st.carry) as usize];
        for ((c, &hv), &pv) in cur[lo..hi].iter_mut().zip(&hrow[lo..hi]).zip(p) {
            *c = hv.max(pv - drop);
        }
    }
}

/// Writes `map_out(shadow line - height)` for one row.
#[inline]
fn read_row(hrow: &[f32], prev: &[f32], orow: &mut [f32], st: Step, drop: f32, map_out: &impl Fn(f32) -> f32) {
    let w = hrow.len() as isize;
    let last = w - 1;
    let t = st.frac;
    let lo = (-st.read).clamp(0, w);
    let hi = (w - 1 - st.read).clamp(lo, w);
    for x in (0..lo).chain(hi..w) {
        let a = prev[clamp_idx(x + st.read, last)];
        let b = prev[clamp_idx(x + st.read + 1, last)];
        orow[x as usize] = map_out(a + (b - a) * t - drop - hrow[x as usize]);
    }
    let (lo, hi) = (lo as usize, hi as usize);
    if lo < hi {
        let o = (lo as isize + st.read) as usize;
        let p0 = &prev[o..o + (hi - lo)];
        let p1 = &prev[o + 1..o + 1 + (hi - lo)];
        for (((out, &hv), &a), &b) in orow[lo..hi].iter_mut().zip(&hrow[lo..hi]).zip(p0).zip(p1) {
            *out = map_out(a + (b - a) * t - drop - hv);
        }
    }
}

/// How far each pixel lies below the shadow line cast toward it, in pixels
/// (positive: in shadow). `hp` holds heights in pixels; `(dx, dy)` points toward the
/// light in the canvas plane and `tan_e` is the tangent of its elevation.
pub fn shadow_depth(hp: &[f32], w: usize, h: usize, dx: f32, dy: f32, tan_e: f32) -> Vec<f32> {
    if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
        return vec![f32::NEG_INFINITY; w * h];
    }
    let (h_min, h_max) = min_max_par(hp);
    let range = h_max - h_min;
    if range <= 1e-6 {
        return vec![f32::NEG_INFINITY; w * h];
    }
    sweep(hp, w, h, dx, dy, tan_e, range, f32::NEG_INFINITY, |v| v)
}

/// A directional sweep in whichever orientation keeps rays steeper than 45 degrees
/// to the rows, writing `map_out(depth below the shadow line)` per pixel.
#[allow(clippy::too_many_arguments)]
pub(crate) fn sweep(
    hp: &[f32],
    w: usize,
    h: usize,
    dx: f32,
    dy: f32,
    tan_e: f32,
    range: f32,
    first_val: f32,
    map_out: impl Fn(f32) -> f32 + Sync + Send,
) -> Vec<f32> {
    if dx.abs() > dy.abs() + 1e-6 {
        let t = transpose(hp, w, h);
        let d = sweep_rows(&t, h, w, dy, dx, tan_e, range, first_val, map_out);
        transpose(&d, h, w)
    } else {
        sweep_rows(hp, w, h, dx, dy, tan_e, range, first_val, map_out)
    }
}

/// Computes `(min, max)` of a slice in parallel.
pub(crate) fn min_max_par(data: &[f32]) -> (f32, f32) {
    const CHUNK: usize = 16384;
    let n = data.len();
    if n == 0 {
        return (0.0, 0.0);
    }
    let chunks = n.div_ceil(CHUNK);
    par::map(chunks, |c| {
        let s = &data[c * CHUNK..((c + 1) * CHUNK).min(n)];
        s.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)))
    })
    .into_iter()
    .fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), (a, b)| (lo.min(a), hi.max(b)))
}

/// Parallel banded horizon sweep for lights with `|dy| >= |dx|`. Each band of rows
/// warms up for `ceil(range / drop)` rows ahead of itself (after which every carried
/// horizon has dropped below the lowest point), so the result is identical to one
/// sequential sweep and does not depend on the thread count.
#[allow(clippy::too_many_arguments)]
fn sweep_rows(
    hp: &[f32],
    w: usize,
    h: usize,
    dx: f32,
    dy: f32,
    tan_e: f32,
    range: f32,
    first_val: f32,
    map_out: impl Fn(f32) -> f32 + Sync + Send,
) -> Vec<f32> {
    sweep_rows_banded(hp, w, h, dx, dy, tan_e, range, first_val, map_out, 64)
}

#[allow(clippy::too_many_arguments)]
fn sweep_rows_banded(
    hp: &[f32],
    w: usize,
    h: usize,
    dx: f32,
    dy: f32,
    tan_e: f32,
    range: f32,
    first_val: f32,
    map_out: impl Fn(f32) -> f32 + Sync + Send,
    band: usize,
) -> Vec<f32> {
    let k = (dx / dy.abs()) as f64;
    let drop = ((1.0 + k * k).sqrt() as f32) * tan_e;
    let mut out = vec![0.0f32; w * h];
    if w == 0 || h == 0 {
        return out;
    }
    let warmup = if drop > 1e-5 { ((range / drop).ceil() as usize).min(h) } else { h };
    let top_down = dy < 0.0;
    // Row index along the sweep for image row `y`.
    let idx = |y: usize| if top_down { y } else { h - 1 - y };
    let band_rows = if warmup <= 256 && h > band { band } else { h };
    par::bands_mut(&mut out, w, band_rows, |y0, band| {
        let bh = band.len() / w;
        // The band in sweep order: indices i0..i0 + bh.
        let i0 = if top_down { y0 } else { h - (y0 + bh) };
        let start = i0.saturating_sub(warmup);
        let row = |i: usize| {
            let y = idx(i);
            &hp[y * w..(y + 1) * w]
        };
        let mut prev = row(start).to_vec();
        let mut cur = vec![0.0f32; w];
        for i in start + 1..i0 {
            carry_row(row(i), &prev, &mut cur, step_for(k, i), drop);
            std::mem::swap(&mut prev, &mut cur);
        }
        for i in i0..i0 + bh {
            let y = idx(i);
            let orow = &mut band[(y - y0) * w..(y - y0 + 1) * w];
            if i == 0 {
                orow.fill(first_val);
                cur.copy_from_slice(row(0));
            } else if i == start {
                // The first row of a band that needs no warmup was loaded into prev.
                orow.fill(first_val);
                std::mem::swap(&mut prev, &mut cur);
            } else {
                let st = step_for(k, i);
                read_row(row(i), &prev, orow, st, drop, &map_out);
                carry_row(row(i), &prev, &mut cur, st, drop);
            }
            std::mem::swap(&mut prev, &mut cur);
        }
    });
    out
}

/// Shadow amount (0 lit to 1 fully shadowed, before softening) for a positioned
/// light at `light` = (x, y, z) in grid pixels (pixel centers at integers, `z`
/// above the zero height), on heights `hp` in pixels. `soft_px` is the penumbra
/// width in pixels at the caster.
pub(crate) fn point_shadow(hp: &[f32], w: usize, h: usize, light: [f32; 3], soft_px: f32) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    let (_, h_max) = min_max_par(hp);
    let last_x = w as f32 - 1.0;
    let last_y = h as f32 - 1.0;
    let sample = |x: f32, y: f32| -> f32 {
        let x0 = x.floor();
        let y0 = y.floor();
        let (tx, ty) = (x - x0, y - y0);
        let (i, j) = (x0 as usize, y0 as usize);
        let i1 = (i + 1).min(w - 1);
        let j1 = (j + 1).min(h - 1);
        let a = hp[j * w + i] + (hp[j * w + i1] - hp[j * w + i]) * tx;
        let b = hp[j1 * w + i] + (hp[j1 * w + i1] - hp[j1 * w + i]) * tx;
        a + (b - a) * ty
    };
    par::rows_mut(&mut out, w, |y, row| {
        let yf = y as f32;
        for (x, o) in row.iter_mut().enumerate() {
            let xf = x as f32;
            let hv = hp[y * w + x];
            let (vx, vy) = (light[0] - xf, light[1] - yf);
            let dist = (vx * vx + vy * vy).sqrt();
            let rise = light[2] - hv;
            if dist < 0.5 || rise <= 0.0 {
                continue;
            }
            let tan = rise / dist;
            let (ux, uy) = (vx / dist, vy / dist);
            let reach = ((h_max - hv) / tan).min(dist);
            let mut best = f32::NEG_INFINITY;
            let mut s = 1.0f32;
            while s <= reach {
                let (sx, sy) = (xf + ux * s, yf + uy * s);
                if sx < 0.0 || sy < 0.0 || sx > last_x || sy > last_y {
                    break;
                }
                let over = sample(sx, sy) - (hv + s * tan);
                best = best.max(over);
                s += (s * 0.04).max(1.0);
            }
            if best > f32::NEG_INFINITY {
                let ramp = (soft_px * tan).max(0.02);
                let t = (best / ramp).clamp(0.0, 1.0);
                *o = t * t * (3.0 - 2.0 * t);
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Brute-force reference: march every ray exactly, one hundredth of a pixel at a time.
    fn reference(hp: &[f32], w: usize, h: usize, dx: f32, dy: f32, tan_e: f32) -> Vec<f32> {
        let n = (dx * dx + dy * dy).sqrt();
        let (ux, uy) = (dx / n, dy / n);
        let mut out = vec![f32::NEG_INFINITY; w * h];
        for y in 0..h {
            for x in 0..w {
                let hv = hp[y * w + x];
                let mut best = f32::NEG_INFINITY;
                let mut s = 0.01f32;
                loop {
                    let (sx, sy) = (x as f32 + ux * s, y as f32 + uy * s);
                    if sx < -0.5 || sy < -0.5 || sx > w as f32 - 0.5 || sy > h as f32 - 0.5 {
                        break;
                    }
                    let (i, j) = (sx.round() as usize, sy.round() as usize);
                    best = best.max(hp[j.min(h - 1) * w + i.min(w - 1)] - (hv + s * tan_e));
                    s += 0.01;
                }
                out[y * w + x] = best;
            }
        }
        out
    }

    #[test]
    fn shadow_falls_away_from_the_light() {
        // A wall along x = 20; light from the left, low.
        let (w, h) = (64, 8);
        let mut hp = vec![0.0f32; w * h];
        for y in 0..h {
            hp[y * w + 20] = 10.0;
        }
        let d = shadow_depth(&hp, w, h, -1.0, 0.0, 0.5);
        // Right of the wall: shadowed out to 10 / 0.5 = 20 px.
        assert!(d[4 * w + 30] > 0.0 && d[4 * w + 39] > 0.0);
        assert!(d[4 * w + 42] < 0.0);
        // Left of the wall (light side): lit.
        assert!(d[4 * w + 10] < 0.0);
        let d = shadow_depth(&hp, w, h, -1.0, -0.3, 0.5);
        assert!(d[4 * w + 30] > 0.0 && d[4 * w + 10] < 0.0);
    }

    #[test]
    fn a_narrow_oblique_caster_keeps_its_full_shadow() {
        // A single 1 px post, height 20, light low from the upper left at a slant.
        let (w, h) = (96, 96);
        let mut hp = vec![0.0f32; w * h];
        hp[10 * w + 10] = 20.0;
        let (dx, dy, tan_e) = (-0.37f32, -1.0f32, 0.2f32);
        let got = shadow_depth(&hp, w, h, dx, dy, tan_e);
        let want = reference(&hp, w, h, dx, dy, tan_e);
        // Along the ray, 60 px from the post: the exact depth is 20 - 60 * 0.2 * |d| = 7.2.
        let n = (dx * dx + dy * dy).sqrt();
        let (x, y) = ((10.0 - dx / n * 60.0).round() as usize, (10.0 - dy / n * 60.0).round() as usize);
        // The carried shadow is antialiased across the ray (split between the two
        // pixels it passes between), not spread out: across a row it still adds up to
        // its full depth however far it has run.
        let g: f32 = (x - 2..=x + 2).map(|xx| got[y * w + xx].max(0.0)).sum();
        let r = want[y * w + x];
        assert!(g > 0.85 * r && g < 1.15 * r && r > 3.0, "got {g}, exact {r}");
    }

    #[test]
    fn bands_match_a_sequential_sweep() {
        let (w, h) = (37, 300);
        let hp: Vec<f32> = (0..w * h).map(|i| ((i * 7919) % 97) as f32 * 0.05).collect();
        for (dx, dy) in [(0.3f32, 1.0f32), (-0.7, -1.0), (0.0, 1.0)] {
            let banded = sweep_rows_banded(&hp, w, h, dx, dy, 1.5, 4.8, 0.0, |v| v, 16);
            let seq = sweep_rows_banded(&hp, w, h, dx, dy, 1.5, 4.8, 0.0, |v| v, h);
            assert_eq!(banded, seq);
        }
    }

    #[test]
    fn point_light_shadows_a_wall_between_pixel_and_light() {
        let (w, h) = (128, 16);
        let mut hp = vec![0.0f32; w * h];
        for y in 0..h {
            hp[y * w + 80] = 8.0;
        }
        let s = point_shadow(&hp, w, h, [64.0, 8.0, 10.0], 0.5);
        assert!(s[8 * w + 96] > 0.9, "{}", s[8 * w + 96]);
        assert_eq!(s[8 * w + 40], 0.0);
    }
}
