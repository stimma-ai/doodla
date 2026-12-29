//! Per-glyph coverage bitmap cache for fast repeated text drawing.
//!
//! Caches exact-area coverage masks (both fills and strokes) per font instance, glyph
//! id, pixel size, stroke style, and 1/8-pixel subpixel phase anchored to the document
//! pixel grid (so region renders match full renders identically). Falls back to direct
//! vector rasterization for rotated/skewed transforms, overlapping glyph fills (such as
//! connected script fonts), or oversized glyphs.

use crate::layout::Layout;
use crate::outline::{OutlineCache, SYNTH_SLANT, cached_flat_em, cached_merged_em};
use crate::shape::{FontInst, Shaped};
use doodla_core::{Color, Layer};
use doodla_vector::stroke::{self, Join, Polyline, StrokeStyle};
use doodla_vector::{Affine, FillRule, Point};
use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

thread_local! {
    static MERGE_SCRATCH: RefCell<Vec<f32>> = const { RefCell::new(Vec::new()) };
}

/// Subpixel quantization bins per pixel along each axis (max positional error 1/16 px).
const SUB: f64 = 8.0;
/// Smallest pixel font size eligible for the raster cache; tiny glyphs stay exact-vector
/// so subpixel quantization never shifts thin sub-pixel stems.
const MIN_CACHE_FONT_PX: f64 = 12.0;
/// Largest pixel font size eligible for the raster cache.
const MAX_CACHE_FONT_PX: f64 = 512.0;
/// Largest pixel stroke width eligible for the raster cache.
const MAX_CACHE_STROKE_PX: f64 = 64.0;
/// Approximate byte budget for cached coverage masks (16 MiB).
const MAX_CACHE_BYTES: usize = 16 * 1024 * 1024;

/// A single rasterized glyph's coverage mask in tight pixel bounds.
pub struct GlyphMask {
    /// Pixel offset from the glyph's snapped baseline origin to column 0 of `cov`.
    pub ox: i32,
    /// Pixel offset from the glyph's snapped baseline origin to row 0 of `cov`.
    pub oy: i32,
    /// Mask width in pixels.
    pub w: usize,
    /// Mask height in pixels.
    pub h: usize,
    /// Coverage values in `0..=1`, row-major (`w * h`).
    pub cov: Vec<f32>,
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct MaskKey {
    inst_id: u64,
    gid: u32,
    size_q: u32,
    synth_italic: bool,
    stroke_q: u32,
    join: u8,
    sub_x: u8,
    sub_y: u8,
}

struct MaskStore {
    map: HashMap<MaskKey, Arc<GlyphMask>>,
    bytes: usize,
}

impl MaskStore {
    fn new() -> Self {
        Self { map: HashMap::new(), bytes: 0 }
    }
}

fn store() -> &'static Mutex<MaskStore> {
    static STORE: OnceLock<Mutex<MaskStore>> = OnceLock::new();
    STORE.get_or_init(|| Mutex::new(MaskStore::new()))
}

fn join_tag(j: Join) -> u8 {
    match j {
        Join::Miter => 0,
        Join::Bevel => 1,
        Join::Round => 2,
    }
}

/// Marks vertices of a flattened contour as corners only where consecutive segments turn
/// sharply, avoiding redundant round-join fans on smooth flattened curves.
pub fn polyline_with_corners(pts: Vec<Point>, closed: bool) -> Polyline {
    let n = pts.len();
    if n < 3 {
        return Polyline::from_points(pts, closed);
    }
    let mut corner = vec![true; n];
    for i in 0..n {
        if !closed && (i == 0 || i + 1 == n) {
            continue;
        }
        let prev = pts[(i + n - 1) % n];
        let cur = pts[i];
        let next = pts[(i + 1) % n];
        let a = cur - prev;
        let b = next - cur;
        let (la, lb) = (a.hypot(), b.hypot());
        if la > 1e-9 && lb > 1e-9 && a.dot(b) / (la * lb) > 0.96 {
            corner[i] = false;
        }
    }
    Polyline { pts, corner, closed }
}

#[derive(Clone, Copy, PartialEq, Eq, Hash)]
struct StrokePolyKey {
    inst_id: u64,
    gid: u32,
    size_q: u32,
    synth_italic: bool,
    stroke_q: u32,
    join: u8,
}

type StrokePolys = Arc<Vec<Vec<Point>>>;

fn stroke_poly_cache() -> &'static Mutex<HashMap<StrokePolyKey, StrokePolys>> {
    static CACHE: OnceLock<Mutex<HashMap<StrokePolyKey, StrokePolys>>> = OnceLock::new();
    CACHE.get_or_init(|| Mutex::new(HashMap::new()))
}

fn cached_stroke_polys(
    fi: &FontInst,
    gid: u32,
    size_px: f64,
    size_q: u32,
    stroke_px: f64,
    stroke_q: u32,
    join: Join,
    tol_em: f64,
    flat: &[Vec<[f64; 2]>],
) -> StrokePolys {
    let key = StrokePolyKey {
        inst_id: fi.inst_id,
        gid,
        size_q,
        synth_italic: fi.synth_italic,
        stroke_q,
        join: join_tag(join),
    };
    if fi.inst_id != 0 {
        if let Ok(map) = stroke_poly_cache().lock() {
            if let Some(hit) = map.get(&key) {
                return hit.clone();
            }
        }
    }
    let merged = cached_merged_em(fi, gid, tol_em, flat);
    let k = if fi.synth_italic { SYNTH_SLANT } else { 0.0 };
    let style = StrokeStyle { width: stroke_px, join, ..StrokeStyle::default() };
    let r = stroke_px * 0.5;
    let tol = 0.06;
    let mut polys: Vec<Vec<Point>> = Vec::new();
    doodla_vector::with_stroke_scratch(|scratch| {
        for (pts, closed) in merged.iter() {
            if pts.len() < 2 {
                continue;
            }
            let mapped: Vec<Point> =
                pts.iter().map(|&q| Point::new(size_px * (q[0] + k * q[1]), -size_px * q[1])).collect();
            let pl = polyline_with_corners(mapped, *closed);
            stroke::outline_const_scratch(&pl, r, &style, tol, scratch, &mut |c| {
                polys.push(c.to_vec());
            });
        }
    });
    let out = Arc::new(polys);
    if fi.inst_id != 0 {
        if let Ok(mut map) = stroke_poly_cache().lock() {
            if map.len() >= 2048 {
                map.clear();
            }
            map.insert(key, out.clone());
        }
    }
    out
}

/// Rasterizes one glyph's fill or stroke into a tight `GlyphMask`.
#[allow(clippy::too_many_arguments)]
fn rasterize_glyph(
    insts: &[FontInst],
    inst: u16,
    gid: u32,
    size_px: f64,
    size_q: u32,
    stroke_px: f64,
    stroke_q: u32,
    join: Join,
    sub_x: f64,
    sub_y: f64,
    cache: &mut OutlineCache,
) -> Arc<GlyphMask> {
    let fi = &insts[inst as usize];
    let tol_em = 0.05 / size_px.max(1e-9);
    let flat = cached_flat_em(insts, inst, gid, tol_em, cache);
    let k = if fi.synth_italic { SYNTH_SLANT } else { 0.0 };

    // Compute pixel bounds of the outline first so we can allocate a tight mask.
    let (mut min_x, mut min_y) = (f64::INFINITY, f64::INFINITY);
    let (mut max_x, mut max_y) = (f64::NEG_INFINITY, f64::NEG_INFINITY);
    let map = |q: [f64; 2]| -> Point { Point::new(sub_x + size_px * (q[0] + k * q[1]), sub_y - size_px * q[1]) };
    for c in flat.iter() {
        for &q in c {
            let p = map(q);
            min_x = min_x.min(p.x);
            min_y = min_y.min(p.y);
            max_x = max_x.max(p.x);
            max_y = max_y.max(p.y);
        }
    }
    if !(min_x <= max_x && min_y <= max_y) {
        return Arc::new(GlyphMask { ox: 0, oy: 0, w: 0, h: 0, cov: Vec::new() });
    }
    let pad = if stroke_px > 0.0 {
        // Miter joins can extend past half the stroke width.
        let miter = if join == Join::Miter { 10.0 } else { 1.0 };
        (stroke_px * 0.5 * miter).ceil() as i32 + 2
    } else {
        2
    };
    let ox = min_x.floor() as i32 - pad;
    let oy = min_y.floor() as i32 - pad;
    let x1 = max_x.ceil() as i32 + pad;
    let y1 = max_y.ceil() as i32 + pad;
    let w = (x1 - ox).max(0) as usize;
    let h = (y1 - oy).max(0) as usize;
    if w == 0 || h == 0 || w * h > 2 * 1024 * 1024 {
        return Arc::new(GlyphMask { ox: 0, oy: 0, w: 0, h: 0, cov: Vec::new() });
    }
    let shift = Affine::translate((-ox as f64, -oy as f64));
    let mut cov = vec![0.0f32; w * h];
    if stroke_px > 0.0 {
        let polys = cached_stroke_polys(fi, gid, size_px, size_q, stroke_px, stroke_q, join, tol_em, &flat);
        let stroke_shift = Affine::translate((sub_x - ox as f64, sub_y - oy as f64));
        doodla_vector::with_rasterizer(|ras| {
            ras.reset(w);
            for poly in polys.iter() {
                ras.add_polygon_xf(poly, stroke_shift);
            }
            ras.render(&mut cov, w, h, FillRule::NonZero, |_y, x0, span, row| {
                row[x0..x0 + span.len()].copy_from_slice(span);
            });
        });
    } else {
        doodla_vector::with_rasterizer(|ras| {
            ras.reset(w);
            for c in flat.iter() {
                if c.len() < 2 {
                    continue;
                }
                let mapped: Vec<Point> = c.iter().map(|&q| map(q)).collect();
                ras.add_polygon_xf(&mapped, shift);
            }
            ras.render(&mut cov, w, h, FillRule::NonZero, |_y, x0, span, row| {
                row[x0..x0 + span.len()].copy_from_slice(span);
            });
        });
    }
    // Trim transparent border rows/columns so blitting touches only active pixels.
    let (mut tx0, mut ty0, mut tx1, mut ty1) = (w, h, 0usize, 0usize);
    for y in 0..h {
        let row = &cov[y * w..(y + 1) * w];
        for (x, &v) in row.iter().enumerate() {
            if v > 0.0 {
                tx0 = tx0.min(x);
                ty0 = ty0.min(y);
                tx1 = tx1.max(x + 1);
                ty1 = ty1.max(y + 1);
            }
        }
    }
    if tx0 >= tx1 || ty0 >= ty1 {
        return Arc::new(GlyphMask { ox: 0, oy: 0, w: 0, h: 0, cov: Vec::new() });
    }
    let tw = tx1 - tx0;
    let th = ty1 - ty0;
    let mut trimmed = Vec::with_capacity(tw * th);
    for y in ty0..ty1 {
        trimmed.extend_from_slice(&cov[y * w + tx0..y * w + tx1]);
    }
    Arc::new(GlyphMask { ox: ox + tx0 as i32, oy: oy + ty0 as i32, w: tw, h: th, cov: trimmed })
}

#[allow(clippy::too_many_arguments)]
fn get_mask(
    insts: &[FontInst],
    inst: u16,
    gid: u32,
    size_px: f64,
    stroke_px: f64,
    join: Join,
    sub_x: u8,
    sub_y: u8,
    cache: &mut OutlineCache,
) -> Arc<GlyphMask> {
    let fi = &insts[inst as usize];
    // Quantize pixel size and stroke width to 1/16 px for exact reuse across frames.
    let size_q = (size_px * 16.0).round() as u32;
    let stroke_q = if stroke_px > 0.0 { (stroke_px * 16.0).round().max(1.0) as u32 } else { 0 };
    let key = MaskKey {
        inst_id: fi.inst_id,
        gid,
        size_q,
        synth_italic: fi.synth_italic,
        stroke_q,
        join: if stroke_q > 0 { join_tag(join) } else { 0 },
        sub_x,
        sub_y,
    };
    if fi.inst_id != 0 {
        if let Ok(st) = store().lock() {
            if let Some(hit) = st.map.get(&key) {
                return hit.clone();
            }
        }
    }
    let q_size = size_q as f64 / 16.0;
    let q_stroke = stroke_q as f64 / 16.0;
    let mask = rasterize_glyph(
        insts,
        inst,
        gid,
        q_size,
        size_q,
        q_stroke,
        stroke_q,
        join,
        sub_x as f64 / SUB,
        sub_y as f64 / SUB,
        cache,
    );
    if fi.inst_id != 0 {
        if let Ok(mut st) = store().lock() {
            let add = mask.cov.len() * 4;
            if st.bytes + add > MAX_CACHE_BYTES {
                st.map.clear();
                st.bytes = 0;
            }
            if st.map.insert(key, mask.clone()).is_none() {
                st.bytes += add;
            }
        }
    }
    mask
}

/// Blits a coverage mask onto `layer` at `(dx, dy)` with solid premultiplied color `c`.
#[inline]
fn blit_mask(layer: &mut Layer, dx: i32, dy: i32, w: usize, h: usize, cov: &[f32], color: Color) {
    if w == 0 || h == 0 || color.a <= 0.0 {
        return;
    }
    let lw = layer.width as i32;
    let lh = layer.height as i32;
    let x0 = dx.max(0);
    let y0 = dy.max(0);
    let x1 = (dx + w as i32).min(lw);
    let y1 = (dy + h as i32).min(lh);
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let sx0 = (x0 - dx) as usize;
    let span = (x1 - x0) as usize;
    let cp = color.premultiplied();
    let (pr, pg, pb, pa) = (cp[0], cp[1], cp[2], cp[3]);
    let stride = layer.width * 4;
    layer.mark_dirty_rows(y0 as usize, y1 as usize);
    for y in y0..y1 {
        let sy = (y - dy) as usize;
        let mrow = &cov[sy * w + sx0..sy * w + sx0 + span];
        let drow = &mut layer.data[y as usize * stride + x0 as usize * 4..y as usize * stride + x1 as usize * 4];
        for (i, &c) in mrow.iter().enumerate() {
            if c <= 0.0 {
                continue;
            }
            let o = i * 4;
            let sa = pa * c;
            if sa >= 1.0 && c >= 1.0 {
                drow[o] = pr;
                drow[o + 1] = pg;
                drow[o + 2] = pb;
                drow[o + 3] = 1.0;
            } else {
                let k = 1.0 - sa;
                drow[o] = pr * c + drow[o] * k;
                drow[o + 1] = pg * c + drow[o + 1] * k;
                drow[o + 2] = pb * c + drow[o + 2] * k;
                drow[o + 3] = sa + drow[o + 3] * k;
            }
        }
    }
}

/// Checks if any two placed rectangles `[x0, y0, x1, y1]` overlap.
fn any_overlap(boxes: &[[i32; 4]]) -> bool {
    if boxes.len() <= 1 {
        return false;
    }
    // Check adjacent pairs first (common case), then full sweep if needed.
    for i in 0..boxes.len() {
        let a = boxes[i];
        if a[0] >= a[2] || a[1] >= a[3] {
            continue;
        }
        for b in &boxes[i + 1..] {
            if b[0] >= b[2] || b[1] >= b[3] {
                continue;
            }
            if a[0] < b[2] && b[0] < a[2] && a[1] < b[3] && b[1] < a[3] {
                return true;
            }
        }
    }
    false
}

/// Blits a list of `(x, y, Arc<GlyphMask>)` onto `layer`, combining overlapping masks
/// with `max` in a tight scratch buffer when their pixel boxes intersect so translucent
/// strokes never double-blend at seams.
fn blit_masks(layer: &mut Layer, placed: &[(i32, i32, Arc<GlyphMask>)], color: Color) {
    if placed.is_empty() || color.a <= 0.0 {
        return;
    }
    let boxes: Vec<[i32; 4]> = placed.iter().map(|(x, y, m)| [*x, *y, *x + m.w as i32, *y + m.h as i32]).collect();
    if !any_overlap(&boxes) {
        for (x, y, m) in placed {
            blit_mask(layer, *x, *y, m.w, m.h, &m.cov, color);
        }
        return;
    }
    // Merge into a tight scratch coverage buffer clamped to the layer bounds.
    let (lw, lh) = (layer.width as i32, layer.height as i32);
    let (mut bx0, mut by0, mut bx1, mut by1) = (lw, lh, 0i32, 0i32);
    for b in &boxes {
        if b[0] < b[2] && b[1] < b[3] {
            bx0 = bx0.min(b[0].max(0));
            by0 = by0.min(b[1].max(0));
            bx1 = bx1.max(b[2].min(lw));
            by1 = by1.max(b[3].min(lh));
        }
    }
    if bx0 >= bx1 || by0 >= by1 {
        return;
    }
    let bw = (bx1 - bx0) as usize;
    let bh = (by1 - by0) as usize;
    MERGE_SCRATCH.with(|cell| {
        let mut acc = cell.borrow_mut();
        acc.clear();
        acc.resize(bw * bh, 0.0);
        for (dx, dy, m) in placed {
            let x0 = (*dx).max(bx0);
            let y0 = (*dy).max(by0);
            let x1 = (*dx + m.w as i32).min(bx1);
            let y1 = (*dy + m.h as i32).min(by1);
            if x0 >= x1 || y0 >= y1 {
                continue;
            }
            let sx0 = (x0 - *dx) as usize;
            let span = (x1 - x0) as usize;
            for y in y0..y1 {
                let sy = (y - *dy) as usize;
                let dst_y = (y - by0) as usize;
                let dst_x = (x0 - bx0) as usize;
                let mrow = &m.cov[sy * m.w + sx0..sy * m.w + sx0 + span];
                let arow = &mut acc[dst_y * bw + dst_x..dst_y * bw + dst_x + span];
                for (d, &s) in arow.iter_mut().zip(mrow) {
                    if s > *d {
                        *d = s;
                    }
                }
            }
        }
        blit_mask(layer, bx0, by0, bw, bh, &acc, color);
        if acc.capacity() > 2 * 1024 * 1024 {
            acc.clear();
            acc.shrink_to_fit();
        }
    });
}

/// Attempts to draw `lay` into `layer` using cached per-glyph coverage bitmaps.
/// Returns `true` if drawn, or `false` when the caller should fall back to full vector
/// rasterization (rotated/skewed transform, overlapping fill outlines, or huge glyphs).
#[allow(clippy::too_many_arguments)]
pub fn try_paint_cached(
    layer: &mut Layer,
    shaped: &Shaped,
    lay: &Layout,
    xf: Affine,
    fill: Option<Color>,
    stroke: Option<(Color, f64, Join)>,
    stroke_behind: bool,
) -> bool {
    if lay.glyphs.is_empty() {
        return true;
    }
    let [a, b, c, d, e, f] = xf.as_coeffs();
    // Require uniform positive scale + translation (no rotation/skew/flip).
    if b != 0.0 || c != 0.0 || a <= 0.0 || (a - d).abs() > 1e-9 * a {
        return false;
    }
    let scale = a * layer.density;
    let size_px = lay.size * scale;
    if !(MIN_CACHE_FONT_PX..=MAX_CACHE_FONT_PX).contains(&size_px) {
        return false;
    }
    let stroke_px = stroke.map(|(_, w, _)| w * scale).unwrap_or(0.0);
    if stroke_px > MAX_CACHE_STROKE_PX {
        return false;
    }
    // Check that every glyph has a valid cacheable instance id.
    if shaped.insts.iter().any(|fi| fi.inst_id == 0) {
        return false;
    }

    // Document-pixel origin of the layer, so subpixel quantization is invariant to
    // region cropping. Fall back when the layer origin is not pixel-aligned.
    let org_fx = layer.origin.0 * layer.density;
    let org_fy = layer.origin.1 * layer.density;
    if (org_fx - org_fx.round()).abs() > 1e-4 || (org_fy - org_fy.round()).abs() > 1e-4 {
        return false;
    }
    let org_x = org_fx.round() as i64;
    let org_y = org_fy.round() as i64;

    let mut cache = OutlineCache::default();
    let mut fill_placed: Vec<(i32, i32, Arc<GlyphMask>)> = Vec::with_capacity(lay.glyphs.len());
    let mut fill_boxes: Vec<[i32; 4]> = Vec::with_capacity(lay.glyphs.len());
    let mut positions: Vec<(i64, i64, u8, u8)> = Vec::with_capacity(lay.glyphs.len());

    // Use 1/4-px subpixel bins for display text (>= 24 px) and 1/8-px for small body text.
    let (sub_div, sub_mul) = if size_px >= 24.0 { (4.0, 2u8) } else { (SUB, 1u8) };

    for g in &lay.glyphs {
        // Document-pixel coordinates of the glyph baseline origin.
        let doc_px_x = (a * g.x + e) * layer.density;
        let doc_px_y = (d * g.y + f) * layer.density;
        let qx = (doc_px_x * sub_div).round();
        let qy = (doc_px_y * sub_div).round();
        let base_x = (qx / sub_div).floor() as i64;
        let base_y = (qy / sub_div).floor() as i64;
        let sub_x = ((qx - base_x as f64 * sub_div) as u8) * sub_mul;
        let sub_y = ((qy - base_y as f64 * sub_div) as u8) * sub_mul;
        positions.push((base_x, base_y, sub_x, sub_y));

        // Always obtain fill masks when filling or to check whether glyph fills overlap
        // before stroking (overlapping fills such as script fonts must merge outlines).
        let m = get_mask(&shaped.insts, g.inst, g.gid, size_px, 0.0, Join::Round, sub_x, sub_y, &mut cache);
        if m.w > 0 && m.h > 0 {
            let dx = (base_x - org_x) as i32 + m.ox;
            let dy = (base_y - org_y) as i32 + m.oy;
            fill_boxes.push([dx, dy, dx + m.w as i32, dy + m.h as i32]);
            fill_placed.push((dx, dy, m));
        }
    }

    // If strokes are requested and two glyphs' fill boxes overlap (e.g. cursive script),
    // fall back to exact outline merging so internal overlaps do not get stroked.
    if stroke.is_some() && any_overlap(&fill_boxes) {
        return false;
    }

    let stroke_placed = stroke.map(|(_, _, join)| {
        let mut out = Vec::with_capacity(lay.glyphs.len());
        for (g, &(base_x, base_y, sub_x, sub_y)) in lay.glyphs.iter().zip(&positions) {
            let m = get_mask(&shaped.insts, g.inst, g.gid, size_px, stroke_px, join, sub_x, sub_y, &mut cache);
            if m.w > 0 && m.h > 0 {
                let dx = (base_x - org_x) as i32 + m.ox;
                let dy = (base_y - org_y) as i32 + m.oy;
                out.push((dx, dy, m));
            }
        }
        out
    });

    if let (Some((sc, _, _)), true, Some(sp)) = (stroke, stroke_behind, stroke_placed.as_ref()) {
        blit_masks(layer, sp, sc);
    }
    if let Some(fc) = fill {
        blit_masks(layer, &fill_placed, fc);
    }
    if let (Some((sc, _, _)), false, Some(sp)) = (stroke, stroke_behind, stroke_placed.as_ref()) {
        blit_masks(layer, sp, sc);
    }
    true
}
