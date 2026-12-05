//! Rasterizing line work: variable-width polylines into an antialiased coverage
//! buffer, and that coverage into a layer as ink.
//!
//! Every segment is a capsule whose radius changes linearly along it; coverage is
//! the exact distance to the capsule with a one-pixel ramp, and overlapping ink
//! keeps the larger coverage (ink on ink does not get darker). Lines thinner than a
//! pixel are drawn a pixel wide at proportionally lower strength, so their mean tone
//! is right at any density. When the line pitch nears the pixel size the coverage
//! is blended toward the exact ink area, low-passed, so fine work settles to its
//! true tone instead of beating into moire.

use crate::geom::{Stroke, smoothstep};
use doodla_core::blur::{Edge, gaussian_planes};
use doodla_core::{Color, Layer, par};

/// Rows per band in the parallel rasterizer.
const BAND: usize = 16;

#[derive(Clone, Copy)]
struct Seg {
    ax: f32,
    ay: f32,
    bx: f32,
    by: f32,
    ra: f32,
    rb: f32,
}

impl Seg {
    fn reach(&self) -> f32 {
        self.ra.max(self.rb).max(0.5) + 1.0
    }
}

/// Coverage (0..1) of `strokes` on a `w x h` pixel grid whose pixel (0, 0) starts at
/// document position `origin`, with `density` pixels per document unit.
pub fn coverage(strokes: &[Stroke], w: usize, h: usize, origin: (f64, f64), density: f64) -> Vec<f32> {
    let mut cov = vec![0.0f32; w * h];
    if w == 0 || h == 0 {
        return cov;
    }
    let to_px = |p: [f64; 2]| (((p[0] - origin.0) * density) as f32, ((p[1] - origin.1) * density) as f32);
    let half = (density * 0.5) as f32;
    let mut segs: Vec<Seg> = Vec::new();
    for s in strokes {
        let n = s.pts.len().min(s.w.len());
        if n == 0 {
            continue;
        }
        if n == 1 {
            let (x, y) = to_px(s.pts[0]);
            let r = s.w[0] as f32 * half;
            segs.push(Seg { ax: x, ay: y, bx: x, by: y, ra: r, rb: r });
            continue;
        }
        for i in 0..n - 1 {
            let (ax, ay) = to_px(s.pts[i]);
            let (bx, by) = to_px(s.pts[i + 1]);
            let (ra, rb) = (s.w[i] as f32 * half, s.w[i + 1] as f32 * half);
            if ra.max(rb) < 0.005 {
                continue;
            }
            segs.push(Seg { ax, ay, bx, by, ra, rb });
        }
    }
    let (wf, hf) = (w as f32, h as f32);
    let nb = h.div_ceil(BAND);
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for (i, s) in segs.iter().enumerate() {
        let m = s.reach();
        if s.ax.max(s.bx) + m < 0.0 || s.ax.min(s.bx) - m > wf {
            continue;
        }
        let y0 = s.ay.min(s.by) - m;
        let y1 = s.ay.max(s.by) + m;
        if y1 < 0.0 || y0 > hf {
            continue;
        }
        let b0 = (y0.max(0.0) as usize / BAND).min(nb - 1);
        let b1 = (y1.min(hf - 1.0).max(0.0) as usize / BAND).min(nb - 1);
        for bin in &mut bins[b0..=b1] {
            bin.push(i as u32);
        }
    }
    par::bands_mut(&mut cov, w, BAND, |y0, band| {
        let rows = band.len() / w;
        for &si in &bins[y0 / BAND] {
            let s = segs[si as usize];
            let m = s.reach();
            let x0 = (s.ax.min(s.bx) - m).floor().max(0.0) as usize;
            let x1 = ((s.ax.max(s.bx) + m).ceil().max(0.0) as usize).min(w - 1);
            let ys = ((s.ay.min(s.by) - m).floor().max(y0 as f32) as usize).max(y0);
            let ye = ((s.ay.max(s.by) + m).ceil().max(0.0) as usize).min(y0 + rows - 1);
            if x0 > x1 || ys > ye {
                continue;
            }
            let (ex, ey) = (s.bx - s.ax, s.by - s.ay);
            let l2 = ex * ex + ey * ey;
            let inv = if l2 > 1e-12 { 1.0 / l2 } else { 0.0 };
            let dr = s.rb - s.ra;
            for py in ys..=ye {
                let dy = py as f32 + 0.5 - s.ay;
                let row = &mut band[(py - y0) * w..(py - y0 + 1) * w];
                for (px, o) in row.iter_mut().enumerate().take(x1 + 1).skip(x0) {
                    let dx = px as f32 + 0.5 - s.ax;
                    let t = ((dx * ex + dy * ey) * inv).clamp(0.0, 1.0);
                    let (qx, qy) = (dx - t * ex, dy - t * ey);
                    let d = (qx * qx + qy * qy).sqrt();
                    let rr = s.ra + t * dr;
                    let r = rr.max(0.5);
                    let c = (2.0 * rr).min(1.0) * (r + 0.5 - d).clamp(0.0, 1.0);
                    if c > *o {
                        *o = c;
                    }
                }
            }
        }
    });
    cov
}

/// Ink area of `strokes` (pixels of full coverage) splatted into a pixel grid:
/// the exact mean tone of the work, whatever its pitch.
pub fn ink_area(strokes: &[Stroke], w: usize, h: usize, origin: (f64, f64), density: f64) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    if w == 0 || h == 0 {
        return out;
    }
    let mut splat = |x: f64, y: f64, a: f64| {
        let (gx, gy) = (x - 0.5, y - 0.5);
        let (x0, y0) = (gx.floor(), gy.floor());
        let (tx, ty) = ((gx - x0) as f32, (gy - y0) as f32);
        let a = a as f32;
        for (dx, dy, k) in
            [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)]
        {
            let (i, j) = (x0 as i64 + dx, y0 as i64 + dy);
            if i >= 0 && j >= 0 && (i as usize) < w && (j as usize) < h {
                out[j as usize * w + i as usize] += a * k;
            }
        }
    };
    for s in strokes {
        let n = s.pts.len().min(s.w.len());
        let px = |i: usize| ((s.pts[i][0] - origin.0) * density, (s.pts[i][1] - origin.1) * density);
        if n == 1 {
            let (x, y) = px(0);
            let r = s.w[0] * density * 0.5;
            splat(x, y, std::f64::consts::PI * r * r);
            continue;
        }
        for i in 0..n.saturating_sub(1) {
            let ((ax, ay), (bx, by)) = (px(i), px(i + 1));
            let len = ((bx - ax).powi(2) + (by - ay).powi(2)).sqrt();
            let width = (s.w[i] + s.w[i + 1]) * 0.5 * density;
            splat((ax + bx) * 0.5, (ay + by) * 0.5, len * width);
        }
    }
    out
}

/// How far work of this pitch (in pixels) is low-passed to its mean: 0 at 2.6 px
/// and coarser, 1 at 1.3 px and finer.
pub fn band_weight(pitch_px: f64) -> f32 {
    smoothstep(2.6, 1.3, pitch_px) as f32
}

/// Coverage of one group of strokes that do not overlap each other much (one set of
/// lines), band-limited for its pitch.
fn group_coverage(strokes: &[Stroke], layer: &Layer, pitch_px: f64) -> Vec<f32> {
    let (w, h) = (layer.width, layer.height);
    let mut cov = coverage(strokes, w, h, layer.origin, layer.density);
    let k = band_weight(pitch_px);
    if k > 0.0 {
        let mut mean = ink_area(strokes, w, h, layer.origin, layer.density);
        let sigma = (0.5 * pitch_px).max(0.7) as f32;
        gaussian_planes::<1>(&mut mean, w, h, sigma, sigma, Edge::Transparent);
        par::rows_zip_mut(&mut cov, w, &mean, w, |_, c, m| {
            for (c, m) in c.iter_mut().zip(m) {
                *c += (m.min(1.0) - *c) * k;
            }
        });
    }
    cov
}

/// Lays ink of `color` onto `layer` with per-pixel `cov`erage (source-over).
pub fn lay_ink(layer: &mut Layer, cov: &[f32], color: Color) {
    let ink = color.premultiplied();
    let w = layer.width;
    par::rows_zip_mut(&mut layer.data, w * 4, cov, w, |_, row, c| {
        for (px, &k) in row.chunks_exact_mut(4).zip(c) {
            if k <= 0.0 {
                continue;
            }
            let keep = 1.0 - k * ink[3];
            for ch in 0..4 {
                px[ch] = px[ch] * keep + ink[ch] * k;
            }
        }
    });
}

/// Draws groups of strokes onto `layer` in `color`. Within a group overlapping ink
/// keeps the larger coverage; groups (crossing sets of lines, dots, outlines)
/// combine like overlapping films of ink, `1 - (1 - a)(1 - b)`. `pitch` is the finest
/// repeat of the work in document units, used for band limiting.
pub fn draw_groups(layer: &mut Layer, groups: &[&[Stroke]], color: Color, pitch: f64) {
    let pitch_px = pitch * layer.density;
    let mut total: Option<Vec<f32>> = None;
    for g in groups.iter().filter(|g| !g.is_empty()) {
        let cov = group_coverage(g, layer, pitch_px);
        total = Some(match total {
            None => cov,
            Some(mut t) => {
                let w = layer.width;
                par::rows_zip_mut(&mut t, w, &cov, w, |_, t, c| {
                    for (t, c) in t.iter_mut().zip(c) {
                        *t = 1.0 - (1.0 - *t) * (1.0 - c);
                    }
                });
                t
            }
        });
    }
    if let Some(t) = total {
        lay_ink(layer, &t, color);
    }
}

/// Draws one group of strokes (see [`draw_groups`]).
pub fn draw(layer: &mut Layer, strokes: &[Stroke], color: Color, pitch: f64) {
    draw_groups(layer, &[strokes], color, pitch);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_covers_its_width() {
        let s = Stroke::even(vec![[2.0, 16.0], [62.0, 16.0]], 4.0);
        let cov = coverage(&[s], 64, 32, (0.0, 0.0), 1.0);
        let col: f32 = (0..32).map(|y| cov[y * 64 + 32]).sum();
        assert!((col - 4.0).abs() < 0.05, "column coverage {col}");
        assert!(cov[16 * 64 + 32] > 0.99);
        assert_eq!(cov[2 * 64 + 32], 0.0);
    }

    #[test]
    fn thin_lines_keep_their_mean() {
        let s = Stroke::even(vec![[2.0, 16.3], [62.0, 16.3]], 0.3);
        let cov = coverage(&[s], 64, 32, (0.0, 0.0), 1.0);
        let col: f32 = (0..32).map(|y| cov[y * 64 + 32]).sum();
        assert!((col - 0.3).abs() < 0.03, "column coverage {col}");
    }

    #[test]
    fn dots_are_round() {
        let cov = coverage(&[Stroke::dot(16.0, 16.0, 10.0)], 32, 32, (0.0, 0.0), 1.0);
        let area: f32 = cov.iter().sum();
        let want = std::f32::consts::PI * 25.0;
        assert!((area - want).abs() / want < 0.03, "area {area}");
    }
}
