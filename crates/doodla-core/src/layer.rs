//! [`Layer`]: an RGBA float raster with a density and a position in document units.

use crate::color::Color;
use std::sync::Mutex;

/// Maximum number of recycled pixel buffers held in the process-wide pool.
const MAX_POOL_SLOTS: usize = 4;
/// Minimum `f32` count (256 KiB) to pool; small scratch layers allocate directly.
const POOL_MIN_LEN: usize = 65_536;
/// Maximum `f32` count (128 MiB) to pool; poster-sized layers are freed immediately.
const POOL_MAX_LEN: usize = 32 * 1024 * 1024;

static LAYER_POOL: Mutex<Vec<(Vec<f32>, bool)>> = Mutex::new(Vec::new());

fn take_pooled(len: usize) -> Option<(Vec<f32>, bool)> {
    if !(POOL_MIN_LEN..=POOL_MAX_LEN).contains(&len) {
        return None;
    }
    let mut pool = LAYER_POOL.lock().ok()?;
    let max_cap = len.saturating_add(len / 2);
    let idx = pool
        .iter()
        .enumerate()
        .filter(|(_, (v, _))| v.capacity() >= len && v.capacity() <= max_cap)
        .min_by_key(|(_, (v, zeroed))| (usize::from(!(*zeroed && v.len() >= len)), v.capacity()))
        .map(|(i, _)| i)?;
    Some(pool.swap_remove(idx))
}

fn alloc_zeroed(len: usize) -> Vec<f32> {
    if let Some((mut v, zeroed)) = take_pooled(len) {
        if zeroed {
            if v.len() >= len {
                v.truncate(len);
            } else {
                v.resize(len, 0.0);
            }
        } else {
            v.clear();
            v.resize(len, 0.0);
        }
        return v;
    }
    vec![0.0; len]
}

fn return_to_pool(data: Vec<f32>, zeroed: bool) {
    let cap = data.capacity();
    if !(POOL_MIN_LEN..=POOL_MAX_LEN).contains(&cap) {
        return;
    }
    if let Ok(mut pool) = LAYER_POOL.lock() {
        if pool.len() >= MAX_POOL_SLOTS {
            pool.remove(0);
        }
        pool.push((data, zeroed));
    }
}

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
#[derive(Debug)]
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
    /// Conservative vertical range `(y0, y1)` of rows that may contain non-zero
    /// pixels; every row outside `y0..y1` is guaranteed transparent black (`0.0`).
    /// `None` means unknown (all rows `0..height` may be non-zero).
    pub dirty_rows: Option<(usize, usize)>,
}

impl PartialEq for Layer {
    fn eq(&self, other: &Self) -> bool {
        self.width == other.width
            && self.height == other.height
            && self.density == other.density
            && self.origin == other.origin
            && self.data == other.data
    }
}

impl Clone for Layer {
    fn clone(&self) -> Self {
        let data = if let Some((mut v, _)) = take_pooled(self.data.len()) {
            v.clear();
            v.extend_from_slice(&self.data);
            v
        } else {
            self.data.clone()
        };
        Self {
            width: self.width,
            height: self.height,
            density: self.density,
            origin: self.origin,
            data,
            dirty_rows: None,
        }
    }
}

impl Drop for Layer {
    fn drop(&mut self) {
        let cap = self.data.capacity();
        if !(POOL_MIN_LEN..=POOL_MAX_LEN).contains(&cap) {
            return;
        }
        // If dirty rows are tracked and narrow, zero only them before pooling so the
        // next Layer::new reuses an already-zeroed buffer without a full memset.
        let zeroed = match self.dirty_rows {
            Some((y0, y1)) if self.data.len() == self.width * self.height * 4 => {
                let a = y0.min(self.height);
                let b = y1.min(self.height);
                if a < b {
                    let stride = self.width * 4;
                    self.data[a * stride..b * stride].fill(0.0);
                }
                true
            }
            _ => false,
        };
        let data = std::mem::take(&mut self.data);
        return_to_pool(data, zeroed);
    }
}

impl Default for Layer {
    fn default() -> Self {
        Self::new(0, 0, 1.0)
    }
}

impl Layer {
    /// A transparent layer of `width x height` pixels.
    pub fn new(width: usize, height: usize, density: f64) -> Self {
        Self { width, height, density, origin: (0.0, 0.0), data: alloc_zeroed(width * height * 4), dirty_rows: None }
    }

    /// A transparent layer of `width x height` pixels with dirty-row tracking enabled
    /// (initially empty: `dirty_rows = Some((0, 0))`). Callers that mutate `data`
    /// directly without going through tracked drawing methods must call
    /// [`Layer::mark_all_dirty`].
    pub fn new_tracked(width: usize, height: usize, density: f64) -> Self {
        Self {
            width,
            height,
            density,
            origin: (0.0, 0.0),
            data: alloc_zeroed(width * height * 4),
            dirty_rows: Some((0, 0)),
        }
    }

    /// Conservative `[y0, y1)` row range that may hold non-zero pixels.
    #[inline]
    pub fn dirty_row_range(&self) -> (usize, usize) {
        match self.dirty_rows {
            Some((y0, y1)) => {
                let a = y0.min(self.height);
                let b = y1.min(self.height);
                if a < b { (a, b) } else { (0, 0) }
            }
            None => (0, self.height),
        }
    }

    /// Expands tracked dirty rows to include `[y0, y1)`.
    #[inline]
    pub fn mark_dirty_rows(&mut self, y0: usize, y1: usize) {
        let y0 = y0.min(self.height);
        let y1 = y1.min(self.height);
        if y0 >= y1 {
            return;
        }
        self.dirty_rows = match self.dirty_rows {
            None => None,
            Some((a, b)) if a >= b => Some((y0, y1)),
            Some((a, b)) => Some((a.min(y0), b.max(y1))),
        };
    }

    /// Replaces tracked dirty rows with `[y0, y1)` when tracking is active
    /// (caller guarantees rows outside `[y0, y1)` are already all zero).
    #[inline]
    pub fn set_dirty_rows(&mut self, y0: usize, y1: usize) {
        if self.dirty_rows.is_some() {
            let y0 = y0.min(self.height);
            let y1 = y1.min(self.height);
            self.dirty_rows = Some(if y0 < y1 { (y0, y1) } else { (0, 0) });
        }
    }

    /// Disables narrow dirty-row tracking so all rows are treated as potentially dirty.
    #[inline]
    pub fn mark_all_dirty(&mut self) {
        self.dirty_rows = None;
    }

    /// Clears every pixel to transparent black in place without reallocating,
    /// touching only dirty rows when tracked.
    pub fn clear_transparent(&mut self) {
        let (y0, y1) = self.dirty_row_range();
        if y0 < y1 {
            let stride = self.width * 4;
            self.data[y0 * stride..y1 * stride].fill(0.0);
        }
        if self.dirty_rows.is_some() {
            self.dirty_rows = Some((0, 0));
        }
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
        Self { width, height, density, origin: (0.0, 0.0), data, dirty_rows: None }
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
        if p == [0.0; 4] {
            self.clear_transparent();
            return;
        }
        for px in self.data.chunks_exact_mut(4) {
            px.copy_from_slice(&p);
        }
        if self.dirty_rows.is_some() {
            self.dirty_rows = Some((0, self.height));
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
        self.mark_dirty_rows(y, y + 1);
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
        let mut out = Self::new(self.width, self.height, self.density);
        out.origin = self.origin;
        out
    }
}
