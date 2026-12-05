//! Smudging: a finger or blending stump that picks up pigment and drags it along a path.
//!
//! The tool carries pigment across a fixed-resolution normalized pad indexed by the
//! continuous across-stroke coordinate `v` in `-1..1` (linearly interpolated per pixel),
//! with exponential transfer rates scaled by `step / radius`. Because nothing snaps to
//! integer pixel grids and the falloff kernel `(1 - d^2)^2` is smooth at its boundary,
//! drags are free of step banding and match across preview and final densities.

use crate::paper::Paper;
use crate::path::{Sample, Track};
use doodla_core::Layer;

/// Number of samples across the width of the finger or blending stump (`v` in -1..1).
const BINS: usize = 25;

/// Step along the path as a fraction of the tip radius: the kernel spans 14 steps, so
/// its overlapping passes sum without ripple and drags stay free of banding.
const STEP: f32 = 0.14;

/// Drags pigment along `track`: at each step the tool lays down part of what it
/// carries and picks up part of what lies beneath. `strength` 0..1.
pub fn smudge(layer: &mut Layer, track: &Track, strength: f32, paper: &Paper) {
    let (lw, lh) = (layer.width as isize, layer.height as isize);
    if lw == 0 || lh == 0 || track.pts.len() < 2 || strength <= 1e-5 {
        return;
    }
    let (bx0, by0, bx1, by1) = track.bounds(2.0);
    let hx0 = (bx0.floor().max(0.0) as usize).min(layer.width);
    let hy0 = (by0.floor().max(0.0) as usize).min(layer.height);
    let hx1 = (bx1.ceil().max(0.0) as usize).clamp(hx0, layer.width);
    let hy1 = (by1.ceil().max(0.0) as usize).clamp(hy0, layer.height);
    if hx1 == hx0 || hy1 == hy0 {
        return;
    }
    let steps = steps(track);
    let footprint = |a: &Sample, f: &mut dyn FnMut(usize, usize, usize)| {
        let r = a.r.max(0.5);
        let y_lo = ((a.y - r - 0.5).ceil() as isize).max(hy0 as isize);
        let y_hi = ((a.y + r - 0.5).floor() as isize).min(hy1 as isize - 1);
        for y in y_lo..=y_hi {
            let dy = y as f32 + 0.5 - a.y;
            let rem = r * r - dy * dy;
            if rem <= 0.0 {
                continue;
            }
            let span = rem.sqrt();
            let x_lo = ((a.x - span - 0.5).ceil() as isize).max(hx0 as isize);
            let x_hi = ((a.x + span - 0.5).floor() as isize).min(hx1 as isize - 1);
            if x_hi >= x_lo {
                f(y as usize, x_lo as usize, x_hi as usize);
            }
        }
    };
    // How strongly smudging presses pigment into the paper's valleys, for just the
    // pixels the tool passes over: the runs of each row it touches, computed in
    // parallel before the (sequential) drag.
    let mut runs: Vec<Vec<(usize, usize)>> = vec![Vec::new(); hy1 - hy0];
    for (_, a) in &steps {
        footprint(a, &mut |y, x0, x1| {
            let row = &mut runs[y - hy0];
            match row.last_mut() {
                Some(last) if x0 <= last.1 + 1 && x1 + 1 >= last.0 => *last = (last.0.min(x0), last.1.max(x1)),
                _ => row.push((x0, x1)),
            }
        });
    }
    for row in runs.iter_mut() {
        row.sort_unstable();
        let mut merged: Vec<(usize, usize)> = Vec::with_capacity(row.len());
        for &(a, b) in row.iter() {
            match merged.last_mut() {
                Some(last) if a <= last.1 + 1 => last.1 = last.1.max(b),
                _ => merged.push((a, b)),
            }
        }
        *row = merged;
    }
    let press_in: Vec<Vec<f32>> = doodla_core::par::map(runs.len(), |ry| {
        let y = (hy0 + ry) as f32 + 0.5;
        let mut out = Vec::with_capacity(runs[ry].iter().map(|r| r.1 + 1 - r.0).sum());
        for &(a, b) in &runs[ry] {
            out.extend((a..=b).map(|x| 0.85 + 0.30 * (0.5 - paper.tooth(x as f32 + 0.5, y))));
        }
        out
    });
    // Where pixel `x` of row `y` sits in `press_in[y]`.
    let press_at = |y: usize, x: usize| -> usize {
        let mut off = 0;
        for &(a, b) in &runs[y - hy0] {
            if x <= b {
                return off + x - a;
            }
            off += b + 1 - a;
        }
        off
    };

    let mut carried = [[0.0f32; 4]; BINS];
    let mut have = [false; BINS];
    let bin_max = (BINS - 1) as f32;
    let width = layer.width;
    let mut first = true;

    for (step, a) in &steps {
        let (step, a) = (*step, *a);
        let r = a.r.max(0.5);
        let inv_r = 1.0 / r;
        let inv_r2 = inv_r * inv_r;
        let ds_norm = step * inv_r;
        // Across-stroke unit normal, and the bin coordinate's change per pixel.
        let (nx, ny) = (-a.ty, a.tx);
        let half = bin_max * 0.5;
        let dbf = nx * inv_r * half;

        let mut pick_sum = [[0.0f32; 4]; BINS];
        let mut pick_w = [0.0f32; BINS];
        let press = 0.35 + 0.65 * a.p;
        let lay_rate = 3.2 * strength * press * ds_norm;
        // 1 - exp(-x) by its cubic series when every exponent is at most 0.25 (error
        // under 2e-4), exactly otherwise. The tooth factor is at most 1.
        let series = lay_rate <= 0.25;

        footprint(&a, &mut |yu, xl, xh| {
            let dy = yu as f32 + 0.5 - a.y;
            let row = &mut layer.data[(yu * width + xl) * 4..(yu * width + xh + 1) * 4];
            let o = press_at(yu, xl);
            let prow = &press_in[yu - hy0][o..o + (xh - xl) + 1];
            let dy2 = dy * dy;
            let mut dx = xl as f32 + 0.5 - a.x;
            let mut bf = (dx * nx + dy * ny) * inv_r * half + half;
            for (px, &pin) in row.chunks_exact_mut(4).zip(prow) {
                let d2 = (dx * dx + dy2) * inv_r2;
                let b = bf.clamp(0.0, bin_max);
                dx += 1.0;
                bf += dbf;
                if d2 >= 1.0 {
                    continue;
                }
                let t = 1.0 - d2;
                let fall = t * t;
                let bi = (b as usize).min(BINS - 2);
                let bt = b - bi as f32;
                let dst = [px[0], px[1], px[2], px[3]];

                // Splat what lies underneath into the pad's pickup accumulator.
                let w1 = fall * bt;
                let w0 = fall - w1;
                pick_w[bi] += w0;
                pick_w[bi + 1] += w1;
                let (p0, p1) = pick_sum.split_at_mut(bi + 1);
                let (p0, p1) = (&mut p0[bi], &mut p1[0]);
                for ch in 0..4 {
                    p0[ch] += dst[ch] * w0;
                    p1[ch] += dst[ch] * w1;
                }

                if first {
                    continue;
                }
                // Lay down what the pad carries, sampled linearly across the finger;
                // smudging presses pigment slightly deeper into the paper's valleys.
                let (c0, c1) = (&carried[bi], &carried[bi + 1]);
                let x = lay_rate * fall * pin;
                let lay = if series { x * (1.0 - x * (0.5 - x * (1.0 / 6.0))) } else { 1.0 - (-x).exp() };
                for ch in 0..4 {
                    let c = c0[ch] + (c1[ch] - c0[ch]) * bt;
                    px[ch] = dst[ch] + (c - dst[ch]) * lay;
                }
            }
        });

        // Update carried pad from the pixels just passed over.
        let pick_alpha = 1.0 - (-1.25 * strength * press * ds_norm).exp();
        for b in 0..BINS {
            if pick_w[b] > 1e-6 {
                let inv_w = 1.0 / pick_w[b];
                let avg =
                    [pick_sum[b][0] * inv_w, pick_sum[b][1] * inv_w, pick_sum[b][2] * inv_w, pick_sum[b][3] * inv_w];
                if first || !have[b] {
                    carried[b] = avg;
                    have[b] = true;
                } else {
                    for ch in 0..4 {
                        carried[b][ch] += (avg[ch] - carried[b][ch]) * pick_alpha;
                    }
                }
            }
        }
        // Fill any edge bin that missed pixels on the very first step from its neighbor.
        if first {
            for b in 1..BINS {
                if !have[b] && have[b - 1] {
                    carried[b] = carried[b - 1];
                    have[b] = true;
                }
            }
            for b in (0..BINS - 1).rev() {
                if !have[b] && have[b + 1] {
                    carried[b] = carried[b + 1];
                    have[b] = true;
                }
            }
        } else {
            // Very slight lateral diffusion across the pad so sharp lines smear smoothly.
            let diff = (0.06 * ds_norm).min(0.2);
            let prev = carried;
            for b in 1..BINS - 1 {
                for ch in 0..4 {
                    carried[b][ch] = prev[b][ch] * (1.0 - 2.0 * diff) + (prev[b - 1][ch] + prev[b + 1][ch]) * diff;
                }
            }
        }

        first = false;
    }
}

/// The tool's positions along the track and the step taken from each. Steps scale with
/// the tip, so the work and the result per unit length are the same at every density.
fn steps(track: &Track) -> Vec<(f32, Sample)> {
    let s_end = track.s_end();
    let mut out = Vec::new();
    let mut s = 0.0f32;
    while s <= s_end + 0.05 {
        let a = track.attrs(s.min(s_end));
        let step = (a.r.max(0.5) * STEP).max(0.4);
        out.push((step, a));
        s += step;
    }
    out
}
