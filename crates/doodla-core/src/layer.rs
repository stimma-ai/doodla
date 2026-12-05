//! [`Layer`]: an RGBA float raster with a density and a position in document units.

use crate::color::Color;

/// An axis-aligned rectangle in document units.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Rect {
    /// Left edge.
    pub x: f64,
    /// Top edge.
    pub y: f64,
    /// Width.
    pub w: f64,
    /// Height.
    pub h: f64,
}

impl Rect {
    /// Builds a rectangle.
    pub const fn new(x: f64, y: f64, w: f64, h: f64) -> Self {
        Self { x, y, w, h }
    }
}

/// The most pixels a layer may have (2^28, 4 GiB of samples): enough for a poster at
/// print resolution, small enough that a typo in a density fails cleanly.
pub const MAX_LAYER_PIXELS: usize = 1 << 28;

/// RGBA pixels: `f32`, premultiplied alpha, sRGB-encoded, unclamped, row-major,
/// four values per pixel.
///
/// `density` is pixels per document unit; `origin` is the document position of the
/// top-left corner of pixel (0, 0).
#[derive(Clone, Debug, PartialEq)]
pub struct Layer {
    /// Width in pixels.
    pub width: usize,
    /// Height in pixels.
    pub height: usize,
    /// Pixels per document unit.
    pub density: f64,
    /// Document position of the top-left corner.
    pub origin: (f64, f64),
    /// `width * height * 4` premultiplied sRGB-encoded values.
    pub data: Vec<f32>,
}

impl Default for Layer {
    fn default() -> Self {
        Self::new(0, 0, 1.0)
    }
}

impl Layer {
    /// A transparent layer of `width x height` pixels.
    pub fn new(width: usize, height: usize, density: f64) -> Self {
        Self { width, height, density, origin: (0.0, 0.0), data: vec![0.0; width * height * 4] }
    }

    /// A layer whose document size is `w x h` units at `density` pixels per unit.
    /// Each side is `round(size * density)` pixels (halves round up), at least one.
    pub fn with_doc_size(w: f64, h: f64, density: f64) -> Self {
        let (pw, ph) = Self::doc_pixels(w, h, density);
        Self::new(pw, ph, density)
    }

    /// Pixel size for a document size: `round(size * density)` (halves round up), at
    /// least 1 on each side.
    pub fn doc_pixels(w: f64, h: f64, density: f64) -> (usize, usize) {
        ((w * density).round().max(1.0) as usize, (h * density).round().max(1.0) as usize)
    }

    /// Like [`Layer::with_doc_size`], but checks that the size and density are finite
    /// and positive and that the layer stays under [`MAX_LAYER_PIXELS`].
    pub fn try_with_doc_size(w: f64, h: f64, density: f64) -> crate::Result<Self> {
        let ok = |v: f64| v.is_finite() && v > 0.0;
        if !(ok(w) && ok(h) && ok(density)) {
            return Err(crate::Error::value(format!(
                "layer width, height and density must be positive finite numbers, got {w} x {h} at density {density}"
            )));
        }
        let (pw, ph) = ((w * density).round().max(1.0), (h * density).round().max(1.0));
        if !(pw * ph <= MAX_LAYER_PIXELS as f64) {
            return Err(crate::Error::value(format!(
                "a {w} x {h} layer at density {density} would be {pw} x {ph} pixels, over the limit of \
                 {MAX_LAYER_PIXELS} pixels"
            )));
        }
        Ok(Self::new(pw as usize, ph as usize, density))
    }

    /// Wraps existing premultiplied data. Panics if the length does not match.
    pub fn from_data(width: usize, height: usize, density: f64, data: Vec<f32>) -> Self {
        assert_eq!(data.len(), width * height * 4, "layer data length");
        Self { width, height, density, origin: (0.0, 0.0), data }
    }

    /// A layer filled with one straight-alpha color.
    pub fn filled(width: usize, height: usize, density: f64, color: Color) -> Self {
        let mut l = Self::new(width, height, density);
        l.fill(color);
        l
    }

    /// Fills every pixel with `color` (straight alpha; stored premultiplied).
    pub fn fill(&mut self, color: Color) {
        let p = color.premultiplied();
        for px in self.data.chunks_exact_mut(4) {
            px.copy_from_slice(&p);
        }
    }

    /// Number of `f32` values in one row.
    #[inline]
    pub fn stride(&self) -> usize {
        self.width * 4
    }

    /// The premultiplied pixel at `(x, y)`.
    #[inline]
    pub fn pixel(&self, x: usize, y: usize) -> [f32; 4] {
        let i = (y * self.width + x) * 4;
        [self.data[i], self.data[i + 1], self.data[i + 2], self.data[i + 3]]
    }

    /// Sets the premultiplied pixel at `(x, y)`.
    #[inline]
    pub fn set_pixel(&mut self, x: usize, y: usize, p: [f32; 4]) {
        let i = (y * self.width + x) * 4;
        self.data[i..i + 4].copy_from_slice(&p);
    }

    /// One row of premultiplied values.
    #[inline]
    pub fn row(&self, y: usize) -> &[f32] {
        &self.data[y * self.stride()..(y + 1) * self.stride()]
    }

    /// The document-space rectangle this layer covers.
    pub fn extent(&self) -> Rect {
        Rect::new(self.origin.0, self.origin.1, self.width as f64 / self.density, self.height as f64 / self.density)
    }

    /// Document coordinates of the center of pixel `(x, y)`.
    #[inline]
    pub fn pixel_center(&self, x: usize, y: usize) -> (f64, f64) {
        (self.origin.0 + (x as f64 + 0.5) / self.density, self.origin.1 + (y as f64 + 0.5) / self.density)
    }

    /// A transparent layer with the same size, density and origin.
    pub fn blank_like(&self) -> Self {
        Self { data: vec![0.0; self.data.len()], ..self.clone_meta() }
    }

    fn clone_meta(&self) -> Self {
        Self { width: self.width, height: self.height, density: self.density, origin: self.origin, data: Vec::new() }
    }
}
