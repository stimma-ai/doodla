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
use doodla_core::{Color, Layer, Result, par};

/// The most segment references the band bins may hold (4 bytes each).
const MAX_BIN_REFS: usize = 64 * 1024 * 1024;

/// Radius and strength to draw a dot of true radius `rr` (pixels) with, so its
/// drawn area (the disk plus its one-pixel antialiasing ramp, `pi (r^2 + 1/12)` at
/// full strength) equals the dot's true area `pi rr^2` at every size: dots shrink
/// a little, and those under about a pixel across fade by area instead.
#[inline]
fn dot_shape(rr: f32) -> (f32, f32) {
    const RAMP: f32 = 1.0 / 12.0;
    let a = rr * rr;
    if a >= 0.25 + RAMP { ((a - RAMP).sqrt(), 1.0) } else { (0.5, a / (0.25 + RAMP)) }
}

/// Coverage of a pixel `d2` (squared distance) from the center of a dot drawn at
/// radius `r` and strength `scale`.
#[inline]
fn disk_cov(d2: f32, r: f32, scale: f32) -> f32 {
    let outer = r + 0.5;
    if d2 >= outer * outer {
        return 0.0;
    }
    let inner = (r - 0.5).max(0.0);
    if d2 <= inner * inner { scale } else { scale * (outer - d2.sqrt()) }
}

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
    #[inline]
    fn reach(&self) -> f32 {
        self.ra.max(self.rb).max(0.5) + 1.0
    }
}

#[derive(Clone, Copy)]
struct DotPx {
    x: f32,
    y: f32,
    r: f32,
}

type Bins = (Vec<Seg>, Vec<Vec<u32>>);

/// Converts strokes into pixel-space segments and bins them by horizontal band.
/// Fails before the bins outgrow [`MAX_BIN_REFS`] (long segments crossing many bands).
fn build_bins(strokes: &[Stroke], w: usize, h: usize, origin: (f64, f64), density: f64) -> Result<Bins> {
    let nb = h.div_ceil(BAND);
    let mut segs: Vec<Seg> = Vec::new();
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); nb];
    if w == 0 || h == 0 {
        return Ok((segs, bins));
    }
    let mut refs = 0usize;
    let mut account = |n: usize| {
        refs += n;
        doodla_core::op::check_count("line work", "raster bin entries", refs, MAX_BIN_REFS)
    };
    let (ox, oy) = origin;
    let half = (density * 0.5) as f32;
    let (wf, hf) = (w as f32, h as f32);

    // Reserve roughly based on point count.
    let est: usize = strokes.iter().map(|s| s.pts.len()).sum();
    segs.reserve(est);

    for s in strokes {
        let n = s.pts.len().min(s.w.len());
        if n == 0 {
            continue;
        }
        if n == 1 {
            let x = ((s.pts[0][0] - ox) * density) as f32;
            let y = ((s.pts[0][1] - oy) * density) as f32;
            let r = s.w[0] as f32 * half;
            let m = r.max(0.5) + 1.0;
            if x + m < 0.0 || x - m > wf || y + m < 0.0 || y - m > hf {
                continue;
            }
            let idx = segs.len() as u32;
            segs.push(Seg { ax: x, ay: y, bx: x, by: y, ra: r, rb: r });
            let b0 = ((y - m).max(0.0) as usize / BAND).min(nb - 1);
            let b1 = ((y + m).min(hf - 1.0).max(0.0) as usize / BAND).min(nb - 1);
            account(b1 - b0 + 1)?;
            for bin in &mut bins[b0..=b1] {
                bin.push(idx);
            }
            continue;
        }
        let mut ax = ((s.pts[0][0] - ox) * density) as f32;
        let mut ay = ((s.pts[0][1] - oy) * density) as f32;
        let mut ra = s.w[0] as f32 * half;
        for i in 0..n - 1 {
            let bx = ((s.pts[i + 1][0] - ox) * density) as f32;
            let by = ((s.pts[i + 1][1] - oy) * density) as f32;
            let rb = s.w[i + 1] as f32 * half;
            let rmax = ra.max(rb);
            if rmax >= 0.005 {
                let m = rmax.max(0.5) + 1.0;
                if ax.max(bx) + m >= 0.0 && ax.min(bx) - m <= wf {
                    let y0 = ay.min(by) - m;
                    let y1 = ay.max(by) + m;
                    if y1 >= 0.0 && y0 <= hf {
                        let idx = segs.len() as u32;
                        segs.push(Seg { ax, ay, bx, by, ra, rb });
                        let b0 = (y0.max(0.0) as usize / BAND).min(nb - 1);
                        let b1 = (y1.min(hf - 1.0).max(0.0) as usize / BAND).min(nb - 1);
                        account(b1 - b0 + 1)?;
                        for bin in &mut bins[b0..=b1] {
                            bin.push(idx);
                        }
                    }
                }
            }
            ax = bx;
            ay = by;
            ra = rb;
        }
    }
    Ok((segs, bins))
}

/// Rasterizes one band's segments into `band` (size `rows * w`, initialized to 0).
#[inline]
fn raster_band_segs(segs: &[Seg], bin: &[u32], y0: usize, rows: usize, w: usize, band: &mut [f32]) {
    let y1_max = y0 + rows - 1;
    let wf_max = w - 1;
    for &si in bin {
        let s = segs[si as usize];
        let m = s.reach();
        let x0 = (s.ax.min(s.bx) - m).floor().max(0.0) as usize;
        let x1 = ((s.ax.max(s.bx) + m).ceil().max(0.0) as usize).min(wf_max);
        let ys = ((s.ay.min(s.by) - m).floor().max(y0 as f32) as usize).max(y0);
        let ye = ((s.ay.max(s.by) + m).ceil().max(0.0) as usize).min(y1_max);
        if x0 > x1 || ys > ye {
            continue;
        }
        let ex = s.bx - s.ax;
        let ey = s.by - s.ay;
        let l2 = ex * ex + ey * ey;
        if l2 <= 1e-12 {
            // Fast dot path.
            let (r, scale) = dot_shape(s.ra);
            let outer = r + 0.5;
            let outer2 = outer * outer;
            let inner = (r - 0.5).max(0.0);
            let inner2 = inner * inner;
            for py in ys..=ye {
                let dy = py as f32 + 0.5 - s.ay;
                let dy2 = dy * dy;
                if dy2 >= outer2 {
                    continue;
                }
                let row = &mut band[(py - y0) * w..(py - y0 + 1) * w];
                let mut dx = x0 as f32 + 0.5 - s.ax;
                for o in &mut row[x0..=x1] {
                    let d2 = dx * dx + dy2;
                    if d2 < outer2 {
                        let c = if d2 <= inner2 { scale } else { scale * (outer - d2.sqrt()) };
                        if c > *o {
                            *o = c;
                        }
                    }
                    dx += 1.0;
                }
            }
            continue;
        }
        let inv = 1.0 / l2;
        let dr = s.rb - s.ra;
        let rmax = s.ra.max(s.rb).max(0.5) + 0.5;
        let rmax2 = rmax * rmax;
        let ex_inv = ex * inv;
        let ey_inv = ey * inv;
        // A width that changes faster than the segment is long: the projection onto
        // the centerline misses part of the wider end's cap, so test the end disks too.
        let steep = dr * dr > 0.25 * l2;
        let (ca, cb) = ((s.ra.max(0.5), (2.0 * s.ra).min(1.0)), (s.rb.max(0.5), (2.0 * s.rb).min(1.0)));
        for py in ys..=ye {
            let dy = py as f32 + 0.5 - s.ay;
            // Only the stretch of this row within reach of the segment: a long
            // diagonal costs its length, not its bounding box.
            let (rx0, rx1) = if ey.abs() > 1e-6 {
                let (ta, tb) = ((dy - m) / ey, (dy + m) / ey);
                let (t0, t1) = (ta.min(tb).max(0.0), ta.max(tb).min(1.0));
                if t0 > t1 {
                    continue;
                }
                let (xa, xb) = (s.ax + ex * t0, s.ax + ex * t1);
                (
                    ((xa.min(xb) - m).floor().max(0.0) as usize).max(x0),
                    ((xa.max(xb) + m).ceil().max(0.0) as usize).min(x1),
                )
            } else {
                (x0, x1)
            };
            if rx0 > rx1 {
                continue;
            }
            let row = &mut band[(py - y0) * w..(py - y0 + 1) * w];
            let dx0 = rx0 as f32 + 0.5 - s.ax;
            let mut dx = dx0;
            let mut t_raw = dx0 * ex_inv + dy * ey_inv;
            for o in &mut row[rx0..=rx1] {
                if steep {
                    let c = disk_cov(dx * dx + dy * dy, ca.0, ca.1).max(disk_cov(
                        (dx - ex) * (dx - ex) + (dy - ey) * (dy - ey),
                        cb.0,
                        cb.1,
                    ));
                    if c > *o {
                        *o = c;
                    }
                }
                let t = t_raw.clamp(0.0, 1.0);
                let qx = dx - t * ex;
                let qy = dy - t * ey;
                let d2 = qx * qx + qy * qy;
                if d2 < rmax2 {
                    let rr = s.ra + t * dr;
                    let r = rr.max(0.5);
                    let outer = r + 0.5;
                    if d2 < outer * outer {
                        let scale = (2.0 * rr).min(1.0);
                        let inner = (r - 0.5).max(0.0);
                        let c = if d2 <= inner * inner { scale } else { scale * (outer - d2.sqrt()) };
                        if c > *o {
                            *o = c;
                        }
                    }
                }
                dx += 1.0;
                t_raw += ex_inv;
            }
        }
    }
}

/// Rasterizes one band's dots into `band` (size `rows * w`, initialized to 0).
#[inline]
fn raster_band_dots(dots: &[DotPx], bin: &[u32], y0: usize, rows: usize, w: usize, band: &mut [f32]) {
    let y1_max = y0 + rows - 1;
    let wf_max = w - 1;
    for &di in bin {
        let d = dots[di as usize];
        let (r, scale) = dot_shape(d.r);
        let outer = r + 0.5;
        let outer2 = outer * outer;
        let inner = (r - 0.5).max(0.0);
        let inner2 = inner * inner;
        let m = outer + 0.5;
        let x0 = (d.x - m).floor().max(0.0) as usize;
        let x1 = ((d.x + m).ceil().max(0.0) as usize).min(wf_max);
        let ys = ((d.y - m).floor().max(y0 as f32) as usize).max(y0);
        let ye = ((d.y + m).ceil().max(0.0) as usize).min(y1_max);
        if x0 > x1 || ys > ye {
            continue;
        }
        for py in ys..=ye {
            let dy = py as f32 + 0.5 - d.y;
            let dy2 = dy * dy;
            if dy2 >= outer2 {
                continue;
            }
            let row = &mut band[(py - y0) * w..(py - y0 + 1) * w];
            let mut dx = x0 as f32 + 0.5 - d.x;
            for o in &mut row[x0..=x1] {
                let d2 = dx * dx + dy2;
                if d2 < outer2 {
                    let c = if d2 <= inner2 { scale } else { scale * (outer - d2.sqrt()) };
                    if c > *o {
                        *o = c;
                    }
                }
                dx += 1.0;
            }
        }
    }
}

/// Coverage (0..1) of `strokes` on a `w x h` pixel grid whose pixel (0, 0) starts at
/// document position `origin`, with `density` pixels per document unit.
pub fn coverage(strokes: &[Stroke], w: usize, h: usize, origin: (f64, f64), density: f64) -> Result<Vec<f32>> {
    let mut cov = vec![0.0f32; w * h];
    if w == 0 || h == 0 {
        return Ok(cov);
    }
    let (segs, bins) = build_bins(strokes, w, h, origin, density)?;
    par::bands_mut(&mut cov, w, BAND, |y0, band| {
        let rows = band.len() / w;
        raster_band_segs(&segs, &bins[y0 / BAND], y0, rows, w, band);
    });
    Ok(cov)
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

/// How far work of this pitch (in pixels) is low-passed to its mean: 0 at
/// [`BAND_FROM`] px and coarser, 1 at [`BAND_FULL`] px and finer. A screen near the
/// pixel Nyquist limit (2 px) beats against the grid, so it is fully smoothed there.
pub fn band_weight(pitch_px: f64) -> f32 {
    smoothstep(BAND_FROM, BAND_FULL, pitch_px) as f32
}

/// Pitch (pixels) at which band limiting starts.
pub const BAND_FROM: f64 = 3.6;
/// Pitch (pixels) at and below which work is fully band-limited.
pub const BAND_FULL: f64 = 2.4;

/// Coverage of one group of strokes that do not overlap each other much (one set of
/// lines), band-limited for its pitch.
fn group_coverage(strokes: &[Stroke], layer: &Layer, pitch_px: f64) -> Result<Vec<f32>> {
    let (w, h) = (layer.width, layer.height);
    let mut cov = coverage(strokes, w, h, layer.origin, layer.density)?;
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
    Ok(cov)
}

/// Composites one band of coverage into RGBA pixels (source-over).
#[inline]
fn lay_ink_band(band_rgba: &mut [f32], cov: &[f32], ink: [f32; 4]) {
    let a = ink[3];
    for (px, &k) in band_rgba.chunks_exact_mut(4).zip(cov) {
        if k <= 0.0 {
            continue;
        }
        let keep = 1.0 - k * a;
        px[0] = px[0] * keep + ink[0] * k;
        px[1] = px[1] * keep + ink[1] * k;
        px[2] = px[2] * keep + ink[2] * k;
        px[3] = px[3] * keep + a * k;
    }
}

/// Lays ink of `color` onto `layer` with per-pixel `cov`erage (source-over).
pub fn lay_ink(layer: &mut Layer, cov: &[f32], color: Color) {
    let ink = color.premultiplied();
    let w = layer.width;
    par::rows_zip_mut(&mut layer.data, w * 4, cov, w, |_, row, c| {
        lay_ink_band(row, c, ink);
    });
}

/// Draws groups of strokes onto `layer` in `color`. Within a group overlapping ink
/// keeps the larger coverage; groups (crossing sets of lines, dots, outlines)
/// combine like overlapping films of ink, `1 - (1 - a)(1 - b)`. `pitch` is the finest
/// repeat of the work in document units, used for band limiting.
pub fn draw_groups(layer: &mut Layer, groups: &[&[Stroke]], color: Color, pitch: f64) -> Result<()> {
    let active: Vec<&[Stroke]> = groups.iter().copied().filter(|g| !g.is_empty()).collect();
    if active.is_empty() || layer.width == 0 || layer.height == 0 {
        return Ok(());
    }
    let pitch_px = pitch * layer.density;
    let k = band_weight(pitch_px);
    if k == 0.0 {
        // Fast band-local fused path: zero full-frame coverage allocations, L2-resident.
        let (w, h) = (layer.width, layer.height);
        let origin = layer.origin;
        let density = layer.density;
        let ink = color.premultiplied();
        let built: Vec<Bins> = par::map(active.len(), |i| build_bins(active[i], w, h, origin, density))
            .into_iter()
            .collect::<Result<_>>()?;
        par::bands_mut(&mut layer.data, w * 4, BAND, |y0, band_rgba| {
            let rows = band_rgba.len() / (w * 4);
            let n = rows * w;
            let bi = y0 / BAND;
            if built.len() == 1 {
                let (segs, bins) = &built[0];
                if bins[bi].is_empty() {
                    return;
                }
                let mut cov = vec![0.0f32; n];
                raster_band_segs(segs, &bins[bi], y0, rows, w, &mut cov);
                lay_ink_band(band_rgba, &cov, ink);
            } else {
                let mut total = vec![0.0f32; n];
                let mut gcov = vec![0.0f32; n];
                let mut any = false;
                for (segs, bins) in &built {
                    if bins[bi].is_empty() {
                        continue;
                    }
                    gcov.fill(0.0);
                    raster_band_segs(segs, &bins[bi], y0, rows, w, &mut gcov);
                    if !any {
                        total.copy_from_slice(&gcov);
                        any = true;
                    } else {
                        for (t, &c) in total.iter_mut().zip(&gcov) {
                            *t = 1.0 - (1.0 - *t) * (1.0 - c);
                        }
                    }
                }
                if any {
                    lay_ink_band(band_rgba, &total, ink);
                }
            }
        });
        return Ok(());
    }

    let mut total: Option<Vec<f32>> = None;
    for g in active {
        let cov = group_coverage(g, layer, pitch_px)?;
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
    Ok(())
}

/// Fast direct dot rasterizer for stippling: takes `[x, y, diameter, share]` entries
/// in document units without allocating per-dot `Stroke` vectors. `share` is the
/// ink (area) the dot stands for in the band-limited mean: overlapping dots in a
/// fine stipple cover less than the sum of their areas.
pub fn draw_dots(layer: &mut Layer, dots_doc: &[[f32; 4]], color: Color, pitch: f64) {
    let (w, h) = (layer.width, layer.height);
    if dots_doc.is_empty() || w == 0 || h == 0 {
        return;
    }
    let origin = layer.origin;
    let density = layer.density;
    let half = (density * 0.5) as f32;
    let (wf, hf) = (w as f32, h as f32);
    let nb = h.div_ceil(BAND);
    let mut dots: Vec<DotPx> = Vec::with_capacity(dots_doc.len());
    let mut shares: Vec<f32> = Vec::with_capacity(dots_doc.len());
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for d in dots_doc {
        let x = ((d[0] as f64 - origin.0) * density) as f32;
        let y = ((d[1] as f64 - origin.1) * density) as f32;
        let r = d[2] * half;
        if r < 0.005 {
            continue;
        }
        let m = r.max(0.5) + 1.0;
        if x + m < 0.0 || x - m > wf || y + m < 0.0 || y - m > hf {
            continue;
        }
        let idx = dots.len() as u32;
        dots.push(DotPx { x, y, r });
        shares.push(d[3] * (density * density) as f32);
        let b0 = ((y - m).max(0.0) as usize / BAND).min(nb - 1);
        let b1 = ((y + m).min(hf - 1.0).max(0.0) as usize / BAND).min(nb - 1);
        for bin in &mut bins[b0..=b1] {
            bin.push(idx);
        }
    }
    if dots.is_empty() {
        return;
    }
    let pitch_px = pitch * density;
    let k = band_weight(pitch_px);
    let ink = color.premultiplied();
    if k == 0.0 {
        par::bands_mut(&mut layer.data, w * 4, BAND, |y0, band_rgba| {
            let bi = y0 / BAND;
            if bins[bi].is_empty() {
                return;
            }
            let rows = band_rgba.len() / (w * 4);
            let mut cov = vec![0.0f32; rows * w];
            raster_band_dots(&dots, &bins[bi], y0, rows, w, &mut cov);
            lay_ink_band(band_rgba, &cov, ink);
        });
        return;
    }
    let mut cov = vec![0.0f32; w * h];
    par::bands_mut(&mut cov, w, BAND, |y0, band| {
        let rows = band.len() / w;
        raster_band_dots(&dots, &bins[y0 / BAND], y0, rows, w, band);
    });
    let mut mean = vec![0.0f32; w * h];
    for (d, &a) in dots.iter().zip(&shares) {
        let (gx, gy) = (d.x - 0.5, d.y - 0.5);
        let (x0, y0) = (gx.floor(), gy.floor());
        let (tx, ty) = (gx - x0, gy - y0);
        for (dx, dy, wgt) in
            [(0, 0, (1.0 - tx) * (1.0 - ty)), (1, 0, tx * (1.0 - ty)), (0, 1, (1.0 - tx) * ty), (1, 1, tx * ty)]
        {
            let (i, j) = (x0 as i64 + dx, y0 as i64 + dy);
            if i >= 0 && j >= 0 && (i as usize) < w && (j as usize) < h {
                mean[j as usize * w + i as usize] += a * wgt;
            }
        }
    }
    let sigma = (0.5 * pitch_px).max(0.7) as f32;
    gaussian_planes::<1>(&mut mean, w, h, sigma, sigma, Edge::Transparent);
    par::rows_zip_mut(&mut cov, w, &mean, w, |_, c, m| {
        for (c, m) in c.iter_mut().zip(m) {
            *c += (m.min(1.0) - *c) * k;
        }
    });
    lay_ink(layer, &cov, color);
}

/// Draws relief-block cutting in one band-local pass: solid carved ink masses
/// evaluated in document coordinates by `mass_fn`, carved back by subtractive
/// gouges (`sub_strokes`), and combined with raised ink ridges (`add_strokes`)
/// and carved outlines (`edge_strokes`).
pub fn draw_carve(
    layer: &mut Layer,
    mass_fn: impl Fn(f64, f64) -> f32 + Sync,
    sub_strokes: &[Stroke],
    add_strokes: &[Stroke],
    edge_strokes: &[Stroke],
    color: Color,
) -> Result<()> {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(());
    }
    let origin = layer.origin;
    let density = layer.density;
    let inv_d = 1.0 / density;
    let ink = color.premultiplied();
    let lists: [&[Stroke]; 3] = [sub_strokes, add_strokes, edge_strokes];
    let built: Vec<Bins> =
        par::map(3, |i| build_bins(lists[i], w, h, origin, density)).into_iter().collect::<Result<_>>()?;
    let (sub_segs, sub_bins) = &built[0];
    let (add_segs, add_bins) = &built[1];
    let (edge_segs, edge_bins) = &built[2];

    par::bands_mut(&mut layer.data, w * 4, BAND, |y0, band_rgba| {
        let rows = band_rgba.len() / (w * 4);
        let n = rows * w;
        let bi = y0 / BAND;
        let mut cov = vec![0.0f32; n];
        for r in 0..rows {
            let y = origin.1 + ((y0 + r) as f64 + 0.5) * inv_d;
            let row = &mut cov[r * w..(r + 1) * w];
            for (px, out) in row.iter_mut().enumerate() {
                let x = origin.0 + (px as f64 + 0.5) * inv_d;
                *out = mass_fn(x, y);
            }
        }
        let mut tmp = vec![0.0f32; n];
        if !sub_bins[bi].is_empty() {
            raster_band_segs(sub_segs, &sub_bins[bi], y0, rows, w, &mut tmp);
            for (c, &s) in cov.iter_mut().zip(&tmp) {
                if s > 0.0 {
                    *c *= 1.0 - s;
                }
            }
        }
        if !add_bins[bi].is_empty() {
            tmp.fill(0.0);
            raster_band_segs(add_segs, &add_bins[bi], y0, rows, w, &mut tmp);
            for (c, &a) in cov.iter_mut().zip(&tmp) {
                if a > *c {
                    *c = a;
                }
            }
        }
        if !edge_bins[bi].is_empty() {
            tmp.fill(0.0);
            raster_band_segs(edge_segs, &edge_bins[bi], y0, rows, w, &mut tmp);
            for (c, &e) in cov.iter_mut().zip(&tmp) {
                if e > *c {
                    *c = e;
                }
            }
        }
        lay_ink_band(band_rgba, &cov, ink);
    });
    Ok(())
}

/// Draws one group of strokes (see [`draw_groups`]).
pub fn draw(layer: &mut Layer, strokes: &[Stroke], color: Color, pitch: f64) -> Result<()> {
    draw_groups(layer, &[strokes], color, pitch)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_line_covers_its_width() {
        let s = Stroke::even(vec![[2.0, 16.0], [62.0, 16.0]], 4.0);
        let cov = coverage(&[s], 64, 32, (0.0, 0.0), 1.0).unwrap();
        let col: f32 = (0..32).map(|y| cov[y * 64 + 32]).sum();
        assert!((col - 4.0).abs() < 0.05, "column coverage {col}");
        assert!(cov[16 * 64 + 32] > 0.99);
        assert_eq!(cov[2 * 64 + 32], 0.0);
    }

    #[test]
    fn thin_lines_keep_their_mean() {
        let s = Stroke::even(vec![[2.0, 16.3], [62.0, 16.3]], 0.3);
        let cov = coverage(&[s], 64, 32, (0.0, 0.0), 1.0).unwrap();
        let col: f32 = (0..32).map(|y| cov[y * 64 + 32]).sum();
        assert!((col - 0.3).abs() < 0.03, "column coverage {col}");
    }

    #[test]
    fn dots_are_round() {
        let cov = coverage(&[Stroke::dot(16.0, 16.0, 10.0)], 32, 32, (0.0, 0.0), 1.0).unwrap();
        let area: f32 = cov.iter().sum();
        let want = std::f32::consts::PI * 25.0;
        assert!((area - want).abs() / want < 0.03, "area {area}");
    }
}
