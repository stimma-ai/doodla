//! [`Field`]: one `f32` channel over a document-space rectangle, sampled anywhere.

use crate::layer::{Layer, Rect};

/// A scalar raster with its own resolution and extent in document units.
///
/// Sample `(i, j)` sits at the center of its cell. Sampling outside the extent clamps
/// to the nearest edge sample.
#[derive(Clone, Debug, PartialEq)]
pub struct Field {
    /// Samples across.
    pub width: usize,
    /// Samples down.
    pub height: usize,
    /// The document-space rectangle the samples cover.
    pub extent: Rect,
    /// `width * height` values, row-major.
    pub data: Vec<f32>,
}

impl Field {
    /// A zero field.
    pub fn new(width: usize, height: usize, extent: Rect) -> Self {
        Self { width, height, extent, data: vec![0.0; width * height] }
    }

    /// Wraps existing data. Panics if the length does not match.
    pub fn from_data(width: usize, height: usize, extent: Rect, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), width * height, "field data length");
        Self { width, height, extent, data }
    }

    /// A zero field on the same pixel grid as `layer`.
    pub fn like_layer(layer: &Layer) -> Self {
        Self::new(layer.width, layer.height, layer.extent())
    }

    /// The alpha channel of a layer as a field on its pixel grid.
    pub fn from_alpha(layer: &Layer) -> Self {
        let mut out = Field::new(layer.width, layer.height, layer.extent());
        let w = layer.width;
        if w > 0 && layer.height > 0 {
            crate::par::rows_mut(&mut out.data, w, |y, row| {
                let srow = layer.row(y);
                for x in 0..w {
                    row[x] = srow[x * 4 + 3];
                }
            });
        }
        out
    }

    /// Samples per document unit along x.
    pub fn density_x(&self) -> f64 {
        self.width as f64 / self.extent.w
    }

    /// Samples per document unit along y.
    pub fn density_y(&self) -> f64 {
        self.height as f64 / self.extent.h
    }

    /// The raw sample at `(i, j)`, clamped to the grid.
    #[inline]
    pub fn at(&self, i: isize, j: isize) -> f32 {
        let i = i.clamp(0, self.width as isize - 1) as usize;
        let j = j.clamp(0, self.height as isize - 1) as usize;
        self.data[j * self.width + i]
    }

    /// Document position to continuous sample coordinates (sample centers at integers).
    #[inline]
    pub fn to_grid(&self, x: f64, y: f64) -> (f64, f64) {
        (
            (x - self.extent.x) * self.width as f64 / self.extent.w - 0.5,
            (y - self.extent.y) * self.height as f64 / self.extent.h - 0.5,
        )
    }

    /// Bilinear sample at a document position.
    #[inline]
    pub fn sample(&self, x: f64, y: f64) -> f32 {
        let (gx, gy) = self.to_grid(x, y);
        self.sample_grid(gx, gy)
    }

    /// Bilinear sample at continuous grid coordinates.
    #[inline]
    pub fn sample_grid(&self, gx: f64, gy: f64) -> f32 {
        let x0 = crate::simd::fast_floor(gx);
        let y0 = crate::simd::fast_floor(gy);
        let tx = (gx - x0) as f32;
        let ty = (gy - y0) as f32;
        let (i, j) = (x0 as isize, y0 as isize);
        let a = self.at(i, j) + (self.at(i + 1, j) - self.at(i, j)) * tx;
        let b = self.at(i, j + 1) + (self.at(i + 1, j + 1) - self.at(i, j + 1)) * tx;
        a + (b - a) * ty
    }

    /// Bicubic (Catmull-Rom) sample at a document position.
    pub fn sample_bicubic(&self, x: f64, y: f64) -> f32 {
        let (gx, gy) = self.to_grid(x, y);
        let x0 = crate::simd::fast_floor(gx);
        let y0 = crate::simd::fast_floor(gy);
        let wx = catmull_rom((gx - x0) as f32);
        let wy = catmull_rom((gy - y0) as f32);
        let (i, j) = (x0 as isize, y0 as isize);
        let mut acc = 0.0;
        for (dj, wyj) in wy.iter().enumerate() {
            let jj = j + dj as isize - 1;
            let mut row = 0.0;
            for (di, wxi) in wx.iter().enumerate() {
                row += wxi * self.at(i + di as isize - 1, jj);
            }
            acc += wyj * row;
        }
        acc
    }

    /// Smallest and largest sample.
    pub fn min_max(&self) -> (f32, f32) {
        self.data.iter().fold((f32::INFINITY, f32::NEG_INFINITY), |(lo, hi), &v| (lo.min(v), hi.max(v)))
    }

    /// Whether this field has the exact same pixel grid and extent as `layer`.
    #[inline]
    pub fn matches_layer(&self, layer: &Layer) -> bool {
        self.width == layer.width && self.height == layer.height && self.extent == layer.extent()
    }

    /// Borrows this field when it already matches `layer`'s pixel grid, or resamples it
    /// (bilinear) onto `layer`'s grid otherwise.
    pub fn on_grid_of_cow<'a>(&'a self, layer: &Layer) -> std::borrow::Cow<'a, Field> {
        if self.matches_layer(layer) {
            return std::borrow::Cow::Borrowed(self);
        }
        std::borrow::Cow::Owned(self.on_grid_of(layer))
    }

    /// Resamples this field onto the pixel grid of `layer` (bilinear). Returns a clone
    /// when the grids already match.
    pub fn on_grid_of(&self, layer: &Layer) -> Field {
        let ext = layer.extent();
        if self.width == layer.width && self.height == layer.height && self.extent == ext {
            return self.clone();
        }
        let mut out = Field::new(layer.width, layer.height, ext);
        let w = layer.width;
        crate::par::rows_mut(&mut out.data, w, |y, row| {
            for (x, v) in row.iter_mut().enumerate() {
                let (dx, dy) = layer.pixel_center(x, y);
                *v = self.sample(dx, dy);
            }
        });
        out
    }
}

/// Catmull-Rom weights for the four taps around a fractional offset `t` in [0, 1).
#[inline]
fn catmull_rom(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [0.5 * (-t3 + 2.0 * t2 - t), 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0), 0.5 * (-3.0 * t3 + 4.0 * t2 + t), 0.5 * (t3 - t2)]
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn samples_at_centers_and_between() {
        let f = Field::from_data(2, 1, Rect::new(0.0, 0.0, 2.0, 1.0), vec![0.0, 1.0]);
        assert_eq!(f.sample(0.5, 0.5), 0.0);
        assert_eq!(f.sample(1.5, 0.5), 1.0);
        assert!((f.sample(1.0, 0.5) - 0.5).abs() < 1e-6);
        assert!((f.sample_bicubic(1.0, 0.5) - 0.5).abs() < 1e-6);
        assert_eq!(f.sample(-5.0, 0.5), 0.0);
    }
}
