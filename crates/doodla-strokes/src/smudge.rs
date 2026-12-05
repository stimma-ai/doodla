//! Smudging: a finger or blending stump that picks up pigment and drags it along a path.
//!
//! The tool carries pigment across a fixed-resolution normalized pad indexed by the
//! continuous across-stroke coordinate `v` in `-1..1` (linearly interpolated per pixel),
//! with exponential transfer rates scaled by `step / radius`. Because nothing snaps to
//! integer pixel grids and the falloff kernel `(1 - d^2)^2` is smooth at its boundary,
//! drags are free of step banding and match across preview and final densities.

use crate::paper::Paper;
use crate::path::Track;
use doodla_core::Layer;

/// Number of samples across the width of the finger or blending stump (`v` in -1..1).
const BINS: usize = 25;

/// Drags pigment along `track`: at each step the tool lays down part of what it
/// carries and picks up part of what lies beneath. `strength` 0..1.
pub fn smudge(layer: &mut Layer, track: &Track, strength: f32, paper: &Paper) {
    let (lw, lh) = (layer.width as isize, layer.height as isize);
    if lw == 0 || lh == 0 || track.pts.len() < 2 || strength <= 1e-5 {
        return;
    }
    let rmax = track.pts.iter().map(|q| q.r).fold(0.5f32, f32::max);
    // Paper tooth under the whole path, computed once in parallel.
    let (bx0, by0, bx1, by1) = track.bounds(2.0);
    let hx0 = (bx0.floor().max(0.0) as usize).min(layer.width);
    let hy0 = (by0.floor().max(0.0) as usize).min(layer.height);
    let hx1 = (bx1.ceil().max(0.0) as usize).clamp(hx0, layer.width);
    let hy1 = (by1.ceil().max(0.0) as usize).clamp(hy0, layer.height);
    let hw = hx1 - hx0;
    let mut heights = vec![0.5f32; hw * (hy1 - hy0)];
    doodla_core::par::rows_mut(&mut heights, hw, |ry, row| {
        for (k, h) in row.iter_mut().enumerate() {
            *h = paper.tooth((hx0 + k) as f32 + 0.5, (hy0 + ry) as f32 + 0.5);
        }
    });
    let tooth_at = |x: usize, y: usize| -> f32 {
        if x >= hx0 && x < hx1 && y >= hy0 && y < hy1 { heights[(y - hy0) * hw + (x - hx0)] } else { 0.5 }
    };

    let mut carried = [[0.0f32; 4]; BINS];
    let mut have = [false; BINS];
    let step = (rmax * 0.08).clamp(0.4, 2.0);
    let bin_max = (BINS - 1) as f32;
    let mut s = 0.0f32;
    let mut first = true;
    let width = layer.width;

    while s <= track.len + step * 0.25 {
        let a = track.attrs(s.min(track.len));
        let r = a.r.max(0.5);
        let r2 = r * r;
        let inv_r = 1.0 / r;
        let inv_r2 = inv_r * inv_r;
        let ds_norm = step * inv_r;
        // Across-stroke unit normal.
        let (nx, ny) = (-a.ty, a.tx);
        let y_lo = ((a.y - r - 0.5).ceil() as isize).max(0);
        let y_hi = ((a.y + r - 0.5).floor() as isize).min(lh - 1);

        let mut pick_sum = [[0.0f32; 4]; BINS];
        let mut pick_w = [0.0f32; BINS];
        let press = 0.35 + 0.65 * a.p;
        let lay_rate = 3.2 * strength * press * ds_norm;

        for y in y_lo..=y_hi {
            let dy = y as f32 + 0.5 - a.y;
            let rem = r2 - dy * dy;
            if rem <= 0.0 {
                continue;
            }
            let span = rem.sqrt();
            let x_lo = ((a.x - span - 0.5).ceil() as isize).max(0);
            let x_hi = ((a.x + span - 0.5).floor() as isize).min(lw - 1);
            let yu = y as usize;
            let row_off = yu * width;

            for x in x_lo..=x_hi {
                let dx = x as f32 + 0.5 - a.x;
                let d2 = (dx * dx + dy * dy) * inv_r2;
                if d2 >= 1.0 {
                    continue;
                }
                let t = 1.0 - d2;
                let fall = t * t;
                let v = ((dx * nx + dy * ny) * inv_r).clamp(-1.0, 1.0);
                let bf = (v * 0.5 + 0.5) * bin_max;
                let bi = (bf as usize).min(BINS - 2);
                let bt = bf - bi as f32;
                let xu = x as usize;
                let idx = (row_off + xu) * 4;
                let dst = [layer.data[idx], layer.data[idx + 1], layer.data[idx + 2], layer.data[idx + 3]];

                // Splat underneath color into the pad's pickup accumulator.
                let w0 = fall * (1.0 - bt);
                let w1 = fall * bt;
                pick_w[bi] += w0;
                pick_w[bi + 1] += w1;
                for ch in 0..4 {
                    pick_sum[bi][ch] += dst[ch] * w0;
                    pick_sum[bi + 1][ch] += dst[ch] * w1;
                }

                if first {
                    continue;
                }
                // Linearly sample carried pad across the finger.
                let c0 = carried[bi];
                let c1 = carried[bi + 1];
                let h = tooth_at(xu, yu);
                // Smudging presses pigment subtly deeper into the paper's valleys.
                let tooth_mod = 0.85 + 0.30 * (0.5 - h);
                let lay = 1.0 - (-lay_rate * fall * tooth_mod).exp();
                for ch in 0..4 {
                    let c = c0[ch] + (c1[ch] - c0[ch]) * bt;
                    layer.data[idx + ch] = dst[ch] + (c - dst[ch]) * lay;
                }
            }
        }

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
        s += step;
    }
}
