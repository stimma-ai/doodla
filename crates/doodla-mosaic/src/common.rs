//! Shared pieces: reading a picture at document points, a coarse working grid,
//! a seed lookup grid, palettes by k-means, and noise.

use doodla_core::color::{Oklab, linear_to_oklab, oklab_to_linear, srgb_to_linear};
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::rng::{mix64, unit_f64};
use doodla_core::{Layer, Rect, par};

/// A point.
pub type P = [f64; 2];

/// A uniform random number in 0..1 for `(seed, i, k)`.
#[inline]
pub fn rand(seed: u64, i: u64, k: u64) -> f64 {
    unit_f64(mix64(seed ^ mix64(i.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ k.wrapping_mul(0xc2b2_ae3d_27d4_eb4f))))
}

/// Smooth 0..1 step between `e0` and `e1`.
#[inline]
pub fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Straight (unpremultiplied) color of `layer` at a document point, bilinear; the
/// last row and column repeat past the edge. Transparent pixels read as `bg`.
pub fn sample(layer: &Layer, x: f64, y: f64, bg: [f32; 3]) -> [f32; 3] {
    let (w, h) = (layer.width, layer.height);
    let gx = (x - layer.origin.0) * layer.density - 0.5;
    let gy = (y - layer.origin.1) * layer.density - 0.5;
    let x0 = gx.floor().clamp(0.0, (w - 1) as f64) as usize;
    let y0 = gy.floor().clamp(0.0, (h - 1) as f64) as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let fx = (gx - x0 as f64).clamp(0.0, 1.0) as f32;
    let fy = (gy - y0 as f64).clamp(0.0, 1.0) as f32;
    let px = |xx: usize, yy: usize| -> [f32; 4] {
        let i = (yy * w + xx) * 4;
        [layer.data[i], layer.data[i + 1], layer.data[i + 2], layer.data[i + 3]]
    };
    let (a, b, c, d) = (px(x0, y0), px(x1, y0), px(x0, y1), px(x1, y1));
    let mut o = [0.0f32; 4];
    for k in 0..4 {
        let top = a[k] + (b[k] - a[k]) * fx;
        let bot = c[k] + (d[k] - c[k]) * fx;
        o[k] = top + (bot - top) * fy;
    }
    let al = o[3].clamp(0.0, 1.0);
    // Premultiplied over the background.
    [o[0] + bg[0] * (1.0 - al), o[1] + bg[1] * (1.0 - al), o[2] + bg[2] * (1.0 - al)]
}

/// sRGB to OKLab.
#[inline]
pub fn lab(c: [f32; 3]) -> [f32; 3] {
    let o = linear_to_oklab(
        srgb_to_linear(c[0].clamp(0.0, 1.0)),
        srgb_to_linear(c[1].clamp(0.0, 1.0)),
        srgb_to_linear(c[2].clamp(0.0, 1.0)),
    );
    [o.l, o.a, o.b]
}

/// OKLab to sRGB.
#[inline]
pub fn rgb(l: [f32; 3]) -> [f32; 3] {
    let v = oklab_to_linear(Oklab { l: l[0], a: l[1], b: l[2] });
    [
        doodla_core::color::linear_to_srgb(v[0].max(0.0)).clamp(0.0, 1.0),
        doodla_core::color::linear_to_srgb(v[1].max(0.0)).clamp(0.0, 1.0),
        doodla_core::color::linear_to_srgb(v[2].max(0.0)).clamp(0.0, 1.0),
    ]
}

/// A grid of samples over a document rectangle at `cell` spacing.
pub struct Work {
    /// Samples across.
    pub w: usize,
    /// Samples down.
    pub h: usize,
    /// Covered rectangle.
    pub r: Rect,
    /// Spacing.
    pub cell: f64,
}

impl Work {
    /// A grid over `r` with about `cell` spacing, at most `max` samples on a side.
    pub fn new(r: Rect, cell: f64, max: usize) -> Self {
        let cell = cell.max(r.w.max(r.h) / max as f64);
        let w = ((r.w / cell).ceil() as usize).max(2);
        let h = ((r.h / cell).ceil() as usize).max(2);
        Work { w, h, r, cell }
    }

    /// The document point of sample `(i, j)`.
    #[inline]
    pub fn at(&self, i: usize, j: usize) -> P {
        [self.r.x + (i as f64 + 0.5) * self.cell, self.r.y + (j as f64 + 0.5) * self.cell]
    }

    /// As a Field (for contours and sampling).
    pub fn field(&self, data: Vec<f32>) -> doodla_core::Field {
        doodla_core::Field::from_data(
            self.w,
            self.h,
            Rect::new(self.r.x, self.r.y, self.w as f64 * self.cell, self.h as f64 * self.cell),
            data,
        )
    }
}

/// OKLab colors of `src` on a work grid, each the mean over its cell (a box
/// filter, so the result barely depends on the picture's resolution).
pub fn lab_grid(src: &Layer, wk: &Work, bg: [f32; 3]) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; wk.w * wk.h];
    let sub = 3;
    par::rows_mut(&mut out, wk.w, |j, row| {
        for (i, o) in row.iter_mut().enumerate() {
            let p = wk.at(i, j);
            let mut acc = [0.0f32; 3];
            for a in 0..sub {
                for b in 0..sub {
                    let dx = ((a as f64 + 0.5) / sub as f64 - 0.5) * wk.cell;
                    let dy = ((b as f64 + 0.5) / sub as f64 - 0.5) * wk.cell;
                    let c = lab(sample(src, p[0] + dx, p[1] + dy, bg));
                    for k in 0..3 {
                        acc[k] += c[k];
                    }
                }
            }
            *o = acc.map(|v| v / (sub * sub) as f32);
        }
    });
    out
}

/// Bilinear sample of a work grid of 3-vectors at a document point.
#[inline]
pub fn bilinear3(grid: &[[f32; 3]], wk: &Work, p: P) -> [f32; 3] {
    let gx = ((p[0] - wk.r.x) / wk.cell - 0.5).clamp(0.0, (wk.w - 1) as f64);
    let gy = ((p[1] - wk.r.y) / wk.cell - 0.5).clamp(0.0, (wk.h - 1) as f64);
    let (i0, j0) = (gx.floor() as usize, gy.floor() as usize);
    let (i1, j1) = ((i0 + 1).min(wk.w - 1), (j0 + 1).min(wk.h - 1));
    let (fx, fy) = ((gx - i0 as f64) as f32, (gy - j0 as f64) as f32);
    let (a, b, c, d) = (grid[j0 * wk.w + i0], grid[j0 * wk.w + i1], grid[j1 * wk.w + i0], grid[j1 * wk.w + i1]);
    let mut o = [0.0f32; 3];
    for k in 0..3 {
        let t = a[k] + (b[k] - a[k]) * fx;
        let u = c[k] + (d[k] - c[k]) * fx;
        o[k] = t + (u - t) * fy;
    }
    o
}

/// Blurs a grid of 3-vectors with a Gaussian of `sigma` samples.
pub fn blur3(data: &mut [[f32; 3]], w: usize, h: usize, sigma: f32) {
    if sigma <= 0.3 {
        return;
    }
    let mut planes: Vec<f32> = data.iter().flat_map(|v| [v[0], v[1], v[2], 0.0]).collect();
    doodla_core::blur::gaussian_planes::<4>(&mut planes, w, h, sigma, sigma, doodla_core::blur::Edge::Extend);
    for (i, v) in data.iter_mut().enumerate() {
        *v = [planes[i * 4], planes[i * 4 + 1], planes[i * 4 + 2]];
    }
}

/// `k` representative colors of `cols` (OKLab, weighted), by k-means with a
/// deterministic start (spread by farthest-point picking from the most common).
pub fn kmeans(cols: &[[f32; 3]], weights: &[f32], k: usize, iters: usize) -> Vec<[f32; 3]> {
    if cols.is_empty() || k == 0 {
        return Vec::new();
    }
    let k = k.min(cols.len());
    let d2 = |a: &[f32; 3], b: &[f32; 3]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
    // Start: the weighted mean, then repeatedly the color farthest from all chosen.
    let tw: f32 = weights.iter().sum::<f32>().max(1e-9);
    let mut mean = [0.0f32; 3];
    for (c, w) in cols.iter().zip(weights) {
        for q in 0..3 {
            mean[q] += c[q] * w / tw;
        }
    }
    let mut centers = vec![mean];
    let mut near: Vec<f32> = cols.iter().map(|c| d2(c, &mean)).collect();
    while centers.len() < k {
        let (bi, _) = near
            .iter()
            .zip(weights)
            .enumerate()
            .map(|(i, (d, w))| (i, d * w.sqrt()))
            .fold((0, -1.0f32), |a, b| if b.1 > a.1 { b } else { a });
        let c = cols[bi];
        centers.push(c);
        for (i, n) in near.iter_mut().enumerate() {
            *n = n.min(d2(&cols[i], &c));
        }
    }
    // Distinct colors only: a picture with fewer colors than asked for gets fewer.
    let mut distinct: Vec<[f32; 3]> = Vec::new();
    for c in centers {
        if distinct.iter().all(|d| d2(d, &c) > 0.03f32 * 0.03) {
            distinct.push(c);
        }
    }
    let mut centers = distinct;
    for _ in 0..iters {
        let mut sum = vec![[0.0f32; 4]; centers.len()];
        for (c, w) in cols.iter().zip(weights) {
            let j = nearest(&centers, c);
            for q in 0..3 {
                sum[j][q] += c[q] * w;
            }
            sum[j][3] += w;
        }
        for (j, s) in sum.iter().enumerate() {
            if s[3] > 0.0 {
                centers[j] = [s[0] / s[3], s[1] / s[3], s[2] / s[3]];
            }
        }
    }
    let mut out: Vec<[f32; 3]> = Vec::new();
    for c in centers {
        if out.iter().all(|d| d2(d, &c) > 0.03f32 * 0.03) {
            out.push(c);
        }
    }
    out
}

/// Index of the nearest of `centers`.
#[inline]
pub fn nearest(centers: &[[f32; 3]], c: &[f32; 3]) -> usize {
    let mut best = (0, f32::INFINITY);
    for (j, m) in centers.iter().enumerate() {
        let d = (m[0] - c[0]).powi(2) + (m[1] - c[1]).powi(2) + (m[2] - c[2]).powi(2);
        if d < best.1 {
            best = (j, d);
        }
    }
    best.0
}

/// Points bucketed on a grid for nearest-neighbor queries.
pub struct Buckets {
    x0: f64,
    y0: f64,
    cell: f64,
    nx: usize,
    ny: usize,
    start: Vec<u32>,
    items: Vec<u32>,
}

impl Buckets {
    /// Buckets of `cell` size covering `r` for `pts`.
    pub fn new(pts: &[P], r: Rect, cell: f64) -> Self {
        let nx = ((r.w / cell).ceil() as usize).max(1) + 2;
        let ny = ((r.h / cell).ceil() as usize).max(1) + 2;
        let (x0, y0) = (r.x - cell, r.y - cell);
        let key = |p: &P| -> usize {
            let i = (((p[0] - x0) / cell).floor().max(0.0) as usize).min(nx - 1);
            let j = (((p[1] - y0) / cell).floor().max(0.0) as usize).min(ny - 1);
            j * nx + i
        };
        let mut count = vec![0u32; nx * ny + 1];
        for p in pts {
            count[key(p) + 1] += 1;
        }
        for i in 1..count.len() {
            count[i] += count[i - 1];
        }
        let mut fill = count.clone();
        let mut items = vec![0u32; pts.len()];
        for (n, p) in pts.iter().enumerate() {
            let k = key(p);
            items[fill[k] as usize] = n as u32;
            fill[k] += 1;
        }
        Buckets { x0, y0, cell, nx, ny, start: count, items }
    }

    /// Calls `f` with every point index in the buckets within `reach` cells of `(x, y)`.
    #[inline]
    pub fn near(&self, x: f64, y: f64, reach: i64, mut f: impl FnMut(usize)) {
        let ci = ((x - self.x0) / self.cell).floor() as i64;
        let cj = ((y - self.y0) / self.cell).floor() as i64;
        for j in (cj - reach).max(0)..=(cj + reach).min(self.ny as i64 - 1) {
            for i in (ci - reach).max(0)..=(ci + reach).min(self.nx as i64 - 1) {
                let k = j as usize * self.nx + i as usize;
                for &n in &self.items[self.start[k] as usize..self.start[k + 1] as usize] {
                    f(n as usize);
                }
            }
        }
    }
}

/// Band-limited fractal noise in 0..1 at document points.
#[derive(Clone, Copy)]
pub struct Fbm {
    noise: Noise,
    scale: f64,
    cell_px: f64,
    octaves: f32,
    gain: f32,
}

impl Fbm {
    /// Noise with largest features `scale` across, seen at `density` pixels per unit.
    pub fn new(seed: u64, scale: f64, octaves: f32, gain: f32, density: f64) -> Self {
        Fbm { noise: Noise::new(seed), scale: scale.max(1e-9), cell_px: scale * density, octaves, gain }
    }

    /// The value at `(x, y)`, mean 0.5.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f32 {
        0.5 + 0.5
            * self.noise.fbm2_px(
                NoiseKind::Simplex,
                x / self.scale,
                y / self.scale,
                self.octaves,
                self.cell_px,
                self.gain,
            )
    }
}
