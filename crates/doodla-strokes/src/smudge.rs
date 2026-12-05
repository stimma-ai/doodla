//! Smudging: a finger or stump that picks up pigment and drags it along a path.

use crate::paper::Paper;
use crate::path::Track;
use doodla_core::Layer;

/// Drags pigment along `track`: at each step the tool lays down part of what it
/// carries and picks up part of what lies beneath. `strength` 0..1.
pub fn smudge(layer: &mut Layer, track: &Track, strength: f32, paper: &Paper) {
    let (lw, lh) = (layer.width as isize, layer.height as isize);
    let rmax = track.pts.iter().map(|q| q.r).fold(0.5f32, f32::max);
    let rr = rmax.ceil() as isize + 1;
    let side = (2 * rr + 1) as usize;
    let mut carried = vec![[0.0f32; 4]; side * side];
    let mut have = vec![false; side * side];
    let step = (rmax * 0.12).max(0.75);
    let mut s = 0.0;
    let mut first = true;
    while s <= track.len {
        let a = track.attrs(s);
        let (cx, cy) = (a.x.round() as isize, a.y.round() as isize);
        let r = a.r.max(0.5);
        for j in -rr..=rr {
            let y = cy + j;
            if y < 0 || y >= lh {
                continue;
            }
            for i in -rr..=rr {
                let x = cx + i;
                if x < 0 || x >= lw {
                    continue;
                }
                let (dx, dy) = (x as f32 + 0.5 - a.x, y as f32 + 0.5 - a.y);
                let d = (dx * dx + dy * dy).sqrt() / r;
                if d >= 1.0 {
                    continue;
                }
                let k = ((j + rr) as usize) * side + (i + rr) as usize;
                let idx = (y as usize * layer.width + x as usize) * 4;
                let dst = [layer.data[idx], layer.data[idx + 1], layer.data[idx + 2], layer.data[idx + 3]];
                if first || !have[k] {
                    carried[k] = dst;
                    have[k] = true;
                    continue;
                }
                let fall = (1.0 - d * d).powf(1.5);
                // Smudging pushes pigment into the paper's valleys slightly harder.
                let h = paper.height(x as f32 + 0.5, y as f32 + 0.5);
                let wgt = (fall * strength * (0.4 + 0.6 * a.p) * (0.8 + 0.4 * (0.5 - h))).clamp(0.0, 1.0);
                let lay = wgt * 0.55;
                let pick = wgt * 0.3;
                let c = carried[k];
                for ch in 0..4 {
                    layer.data[idx + ch] = dst[ch] + (c[ch] - dst[ch]) * lay;
                    carried[k][ch] = c[ch] + (dst[ch] - c[ch]) * pick;
                }
            }
        }
        first = false;
        s += step;
    }
}
