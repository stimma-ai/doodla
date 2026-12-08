//! Shared pieces: the pixel grid in document units, band-limited noise, marks laid
//! down item by item, and the ways wear changes a pixel.

use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::rng::{mix64, unit_f64};
use doodla_core::{Layer, Rect, par};

/// The layer's pixel grid in document units.
#[derive(Clone, Copy, Debug)]
pub struct Grid {
    /// Pixels across.
    pub w: usize,
    /// Pixels down.
    pub h: usize,
    /// Document position of the top-left corner.
    pub x0: f64,
    /// Document position of the top-left corner.
    pub y0: f64,
    /// Document units per pixel.
    pub d: f64,
}

impl Grid {
    /// The grid of `layer`.
    pub fn of(layer: &Layer) -> Self {
        let e = layer.extent();
        Grid { w: layer.width, h: layer.height, x0: e.x, y0: e.y, d: 1.0 / layer.density.max(1e-12) }
    }

    /// The document position of pixel `(x, y)`'s center.
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> (f64, f64) {
        (self.x0 + (x as f64 + 0.5) * self.d, self.y0 + (y as f64 + 0.5) * self.d)
    }

    /// Pixel columns and rows covering a document rectangle (clamped).
    pub fn span(&self, r: [f64; 4]) -> Option<(usize, usize, usize, usize)> {
        let x0 = ((r[0] - self.x0) / self.d).floor().max(0.0);
        let y0 = ((r[1] - self.y0) / self.d).floor().max(0.0);
        let x1 = ((r[2] - self.x0) / self.d).ceil().min(self.w as f64);
        let y1 = ((r[3] - self.y0) / self.d).ceil().min(self.h as f64);
        (x1 > x0 && y1 > y0).then_some((x0 as usize, y0 as usize, x1 as usize, y1 as usize))
    }
}

/// Fractal noise in 0..1 at a document point, band-limited to the pixel size.
#[derive(Clone, Copy)]
pub struct Fbm {
    noise: Noise,
    scale: f64,
    cell_px: f64,
    octaves: f32,
    gain: f32,
}

impl Fbm {
    /// Noise whose largest features are `scale` document units across.
    pub fn new(seed: u64, scale: f64, octaves: f32, gain: f32, g: &Grid) -> Self {
        Fbm { noise: Noise::new(seed), scale: scale.max(1e-9), cell_px: scale / g.d, octaves, gain }
    }

    /// The value at `(x, y)`, roughly 0..1 with mean 0.5.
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

    /// The value in a frame stretched `stretch` times along `angle` (streaks).
    #[inline]
    pub fn streak(&self, x: f64, y: f64, cos: f64, sin: f64, stretch: f64) -> f32 {
        let u = (x * cos + y * sin) / stretch;
        let v = -x * sin + y * cos;
        self.at(u, v)
    }
}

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

/// Something laid down over a rectangle of the page: its bounds in document units.
pub trait Mark: Sync {
    /// `[x0, y0, x1, y1]` in document units.
    fn bounds(&self) -> [f64; 4];
    /// Adds this mark's contribution at document point `(x, y)` to `acc`.
    fn add(&self, x: f64, y: f64, acc: &mut f32);
}

/// Accumulates many marks into a per-pixel buffer, rows in parallel. Marks are
/// visited in their given order, so the result does not depend on thread count.
pub fn accumulate<M: Mark>(g: &Grid, marks: &[M]) -> Vec<f32> {
    let mut out = vec![0.0f32; g.w * g.h];
    if marks.is_empty() {
        return out;
    }
    // Rows each mark touches.
    let spans: Vec<Option<(usize, usize, usize, usize)>> = marks.iter().map(|m| g.span(m.bounds())).collect();
    // For each band of 32 rows, the marks that touch it.
    let band = 32usize;
    let nb = g.h.div_ceil(band);
    let mut per: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for (i, s) in spans.iter().enumerate() {
        if let Some((_, y0, _, y1)) = s {
            for b in (y0 / band)..=((y1 - 1) / band).min(nb - 1) {
                per[b].push(i as u32);
            }
        }
    }
    par::rows_mut(&mut out, g.w, |y, row| {
        let list = &per[y / band];
        for &i in list {
            let (x0, y0, x1, y1) = spans[i as usize].unwrap();
            if y < y0 || y >= y1 {
                continue;
            }
            let m = &marks[i as usize];
            let py = g.y0 + (y as f64 + 0.5) * g.d;
            for (x, o) in row.iter_mut().enumerate().take(x1).skip(x0) {
                m.add(g.x0 + (x as f64 + 0.5) * g.d, py, o);
            }
        }
    });
    out
}

/// What worn-away ink turns into.
#[derive(Clone, Copy, Debug)]
pub enum Reveal {
    /// The bare stock in this color.
    Paper([f32; 3]),
    /// Transparency (the ink leaves the layer).
    Clear,
}

/// Lifts ink by `lift` (0..1 per pixel): toward the paper, or away entirely.
pub fn lift(layer: &mut Layer, lift: &[f32], to: Reveal) {
    let w = layer.width;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let k = lift[y * w + x].clamp(0.0, 1.0);
            if k <= 0.0 {
                continue;
            }
            let px = &mut row[x * 4..x * 4 + 4];
            match to {
                Reveal::Paper(p) => {
                    let a = px[3];
                    for c in 0..3 {
                        px[c] += (p[c] * a - px[c]) * k;
                    }
                }
                Reveal::Clear => {
                    for v in px.iter_mut() {
                        *v *= 1.0 - k;
                    }
                }
            }
        }
    });
}

/// Darkens by a stain: each channel multiplied toward `color` by `amt` (0..1, more
/// for a heavier stain; values above 1 deepen it further).
pub fn stain(layer: &mut Layer, amt: &[f32], color: [f32; 3]) {
    let w = layer.width;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let k = amt[y * w + x].max(0.0);
            if k <= 0.0 {
                continue;
            }
            let px = &mut row[x * 4..x * 4 + 4];
            for c in 0..3 {
                // Beer-Lambert: a stain twice as heavy transmits the square.
                let t = color[c].max(1e-3).powf(k);
                px[c] *= t;
            }
        }
    });
}

/// The layer's own rectangle in document units.
pub fn rect_of(layer: &Layer) -> Rect {
    layer.extent()
}

/// A Field, a number or nothing, read per pixel on the layer's grid.
pub fn per_pixel(s: &doodla_core::op::Scalar, layer: &Layer) -> Vec<f32> {
    s.on_grid_of(layer)
}

/// The color as straight RGB.
pub fn rgb(c: doodla_core::Color) -> [f32; 3] {
    [c.r, c.g, c.b]
}
