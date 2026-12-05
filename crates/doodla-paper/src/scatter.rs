//! Visible fibers and flecks, scattered procedurally and drawn band by band.
//!
//! The sheet is divided into cells about one fiber long. Each cell's fibers are a
//! pure function of the seed and the cell index, so every band of rows can find
//! and draw the fibers that cross it independently: the result does not depend on
//! the thread count. Fibers and flecks thinner than a pixel are drawn one pixel
//! wide with proportionally less strength, so their average effect is the same at
//! every density.

use crate::common::{Grid, lin3, resolve, sub_seed};
use doodla_core::rng::{Rng, hash};

/// One population of fibers in a stock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct FiberSet {
    /// Visible fibers per square inch.
    pub per_in2: f64,
    /// Mean length in inches.
    pub len: f64,
    /// Mean width in inches.
    pub width: f64,
    /// Bend, as a fraction of the length.
    pub curl: f32,
    /// 0: any direction; 1: all along the machine direction (x).
    pub align: f32,
    /// Brightness change: positive is lighter than the sheet, negative darker.
    pub light: f32,
    /// How far a fiber stands up from the surface, in relief units.
    pub height: f32,
    /// Extra opacity a fiber gives a translucent sheet.
    pub alpha: f32,
    /// Absolute fiber colors; empty means fibers take the sheet's own tone.
    pub palette: &'static [[u8; 3]],
    /// Opacity of colored fibers.
    pub opacity: f32,
}

/// One population of flecks (bark, dirt, ink specks, plant inclusions).
#[derive(Clone, Copy, Debug)]
pub(crate) struct FleckSet {
    /// Flecks per square inch.
    pub per_in2: f64,
    /// Mean diameter in inches.
    pub size: f64,
    /// Elongation: 1 is round, larger is longer.
    pub aspect: f32,
    /// Colors to choose from.
    pub palette: &'static [[u8; 3]],
    /// Opacity.
    pub opacity: f32,
}

/// What fibers and flecks leave at one pixel.
#[derive(Clone, Copy, Debug, Default)]
pub(crate) struct Mark {
    /// Relief added (relief units).
    pub h: f32,
    /// Lightening, 0..1.
    pub light: f32,
    /// Darkening, 0..1.
    pub dark: f32,
    /// Coverage by an absolute color, 0..1.
    pub cover: f32,
    /// That color, linear.
    pub color: [f32; 3],
    /// Opacity added to a translucent sheet.
    pub alpha: f32,
}

/// Multipliers the caller applies to a stock's populations.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Amounts {
    pub fibers: f64,
    pub flecks: f64,
    pub scale: f64,
}

/// Draws every fiber and fleck population onto a buffer the size of the grid.
/// Returns an empty buffer when there is nothing to draw.
pub(crate) fn scatter(g: &Grid, seed: u64, fibers: &[FiberSet], flecks: &[FleckSet], amt: Amounts) -> Vec<Mark> {
    let any =
        fibers.iter().any(|f| f.per_in2 * amt.fibers > 0.0) || flecks.iter().any(|f| f.per_in2 * amt.flecks > 0.0);
    if !any || g.w == 0 || g.h == 0 {
        return Vec::new();
    }
    let mut buf = vec![Mark::default(); g.w * g.h];
    let palettes: Vec<Vec<[f32; 3]>> = fibers
        .iter()
        .map(|f| f.palette.iter().map(|&c| lin3(c)).collect())
        .chain(flecks.iter().map(|f| f.palette.iter().map(|&c| lin3(c)).collect()))
        .collect();
    let band_rows = if g.h >= 256 { 64 } else { 24 };
    doodla_core::par::bands_mut(&mut buf, g.w, band_rows, |y0, band| {
        let rows = band.len() / g.w;
        let mut b = Band { g, y0, rows, buf: band };
        for (si, f) in fibers.iter().enumerate() {
            let n = f.per_in2 * amt.fibers;
            if n > 0.0 {
                b.fibers(seed, si as i64, f, n, amt.scale, &palettes[si]);
            }
        }
        for (si, f) in flecks.iter().enumerate() {
            let n = f.per_in2 * amt.flecks;
            if n > 0.0 {
                b.flecks(seed, 100 + si as i64, f, n, amt.scale, &palettes[fibers.len() + si]);
            }
        }
    });
    buf
}

struct Band<'a> {
    g: &'a Grid,
    y0: usize,
    rows: usize,
    buf: &'a mut [Mark],
}

/// Cells of about `cell` inches that cover the band's rows, widened by `reach`.
/// Calls `f(cell_rng, x0, y0, cw, ch)` with the cell's corner and size in inches.
fn cells(
    g: &Grid,
    y0: usize,
    rows: usize,
    cell: f64,
    reach: f64,
    seed: u64,
    stream: i64,
    mut f: impl FnMut(Rng, f64, f64, f64, f64),
) {
    let (wi, hi) = g.size_in();
    let (ncx, ncy, cw, ch) = match g.tile {
        Some(_) => {
            let ncx = (wi / cell).round().max(1.0);
            let ncy = (hi / cell).round().max(1.0);
            (ncx as i64, ncy as i64, wi / ncx, hi / ncy)
        }
        None => (0, 0, cell, cell),
    };
    let v0 = g.oy + y0 as f64 / g.ppi - reach;
    let v1 = g.oy + (y0 + rows) as f64 / g.ppi + reach;
    let u0 = g.ox - reach;
    let u1 = g.ox + wi + reach;
    let (j0, j1) = ((v0 / ch).floor() as i64, (v1 / ch).floor() as i64);
    let (i0, i1) = ((u0 / cw).floor() as i64, (u1 / cw).floor() as i64);
    for j in j0..=j1 {
        let jw = if ncy > 0 { j.rem_euclid(ncy) } else { j };
        for i in i0..=i1 {
            let iw = if ncx > 0 { i.rem_euclid(ncx) } else { i };
            let r = Rng::new(hash(seed, &[stream, iw, jw]), 7);
            f(r, i as f64 * cw, j as f64 * ch, cw, ch);
        }
    }
}

/// A count with the right mean: `floor(n)` plus one more with probability `fract(n)`.
#[inline]
fn count(r: &mut Rng, n: f64) -> usize {
    let c = n.floor();
    c as usize + (r.f64() < n - c) as usize
}

impl Band<'_> {
    fn fibers(&mut self, seed: u64, stream: i64, f: &FiberSet, per_in2: f64, scale: f64, palette: &[[f32; 3]]) {
        let g = *self.g;
        let len = f.len * scale;
        let width = f.width * scale.sqrt();
        // Fibers too short to see are left to the sheet's fine grain.
        let shown = resolve(len * g.ppi);
        if shown <= 0.0 {
            return;
        }
        let cell = len.max(0.01);
        let seed = sub_seed(seed, 0xf1be);
        let (y0, rows) = (self.y0, self.rows);
        let band_y0 = y0 as f64;
        let band_y1 = (y0 + rows) as f64;
        let colored = !palette.is_empty();
        cells(&g, y0, rows, cell, len * 1.6, seed, stream, |mut r, cx, cy, cw, ch| {
            let n = count(&mut r, per_in2 * cw * ch);
            for _ in 0..n {
                let ax = cx + r.f64() * cw;
                let ay = cy + r.f64() * ch;
                let l = len * (0.45 + 1.1 * r.f64());
                let theta = if r.f32() < f.align { r.normal() * 0.22 } else { r.f64() * std::f64::consts::PI };
                let bend1 = r.normal() * f.curl as f64 * l * 0.6;
                let bend2 = r.normal() * f.curl as f64 * l * 0.6;
                let wig_amp = f.curl as f64 * l * 0.05 * r.f64();
                let wig_n = 1.0 + 3.0 * r.f64();
                let wig_ph = r.f64() * std::f64::consts::TAU;
                let vis_n = 0.6 + 1.8 * r.f64();
                let vis_ph = r.f64() * std::f64::consts::TAU;
                let wpx = width * (0.55 + 0.9 * r.f64()) * g.ppi;
                let strength = (0.45 + 0.55 * r.f32()) * shown;
                let color = if colored { palette[r.below(palette.len() as u64) as usize] } else { [0.0; 3] };

                let eff = wpx.max(1.0);
                let k = (wpx / eff) as f32 * strength;
                if k < 0.004 {
                    continue;
                }
                let lpx = l * g.ppi;
                let ay_px = (ay - g.oy) * g.ppi;
                let max_dy = lpx * 0.55 + (bend1.abs().max(bend2.abs()) + wig_amp) * g.ppi + eff + 1.0;
                if ay_px + max_dy < band_y0 || ay_px - max_dy > band_y1 {
                    continue;
                }

                let (dy, dx) = theta.sin_cos();
                let (nx, ny) = (-dy, dx);
                // A cubic through the anchor with two independent bends.
                let p0 = (ax - dx * l * 0.5, ay - dy * l * 0.5);
                let p3 = (ax + dx * l * 0.5, ay + dy * l * 0.5);
                let p1 = (p0.0 + dx * l / 3.0 + nx * bend1, p0.1 + dy * l / 3.0 + ny * bend1);
                let p2 = (p0.0 + dx * l * 2.0 / 3.0 + nx * bend2, p0.1 + dy * l * 2.0 / 3.0 + ny * bend2);
                let to_px = |p: (f64, f64)| (((p.0 - g.ox) * g.ppi) as f32, ((p.1 - g.oy) * g.ppi) as f32);
                let (q0, q1, q2, q3) = (to_px(p0), to_px(p1), to_px(p2), to_px(p3));
                let r_pad = (eff * 0.5 + 1.0 + wig_amp * g.ppi) as f32;
                let min_y = q0.1.min(q1.1).min(q2.1).min(q3.1) - r_pad;
                let max_y = q0.1.max(q1.1).max(q2.1).max(q3.1) + r_pad;
                if (max_y as f64) < band_y0 || (min_y as f64) > band_y1 {
                    continue;
                }

                let (wnx, wny) = ((nx * g.ppi * wig_amp) as f32, (ny * g.ppi * wig_amp) as f32);
                let segs = ((lpx / 5.0).ceil() as usize).clamp(1, 48);
                let inv_segs = 1.0f32 / segs as f32;
                let wig_n = wig_n as f32;
                let wig_ph = wig_ph as f32;
                let vis_n = vis_n as f32;
                let vis_ph = vis_ph as f32;
                let eff32 = eff as f32;
                let point = |t: f32| {
                    let mt = 1.0 - t;
                    let mt2 = mt * mt;
                    let t2 = t * t;
                    let wg = (std::f32::consts::TAU * t * wig_n + wig_ph).sin();
                    (
                        mt2 * mt * q0.0 + 3.0 * mt2 * t * q1.0 + 3.0 * mt * t2 * q2.0 + t2 * t * q3.0 + wnx * wg,
                        mt2 * mt * q0.1 + 3.0 * mt2 * t * q1.1 + 3.0 * mt * t2 * q2.1 + t2 * t * q3.1 + wny * wg,
                    )
                };
                let mut prev = point(0.0);
                for s in 1..=segs {
                    let t = s as f32 * inv_segs;
                    let pt = point(t);
                    // Fibers dip in and out of the mat and taper at their ends.
                    let tm = t - 0.5 * inv_segs;
                    let taper = (std::f32::consts::PI * tm).sin().max(0.0).sqrt();
                    let dip = 0.5 + 0.5 * (std::f32::consts::TAU * tm * vis_n + vis_ph).sin();
                    let ks = k * (taper * (0.2 + 0.8 * dip));
                    self.segment(prev, pt, eff32, |m, cov| {
                        let c = cov * ks;
                        m.h = m.h.max(c * f.height);
                        if colored {
                            let a = c * f.opacity;
                            if a > m.cover {
                                m.cover = a;
                                m.color = color;
                            }
                        } else if f.light >= 0.0 {
                            m.light = m.light.max(c * f.light);
                        } else {
                            m.dark = m.dark.max(-c * f.light);
                        }
                        m.alpha = m.alpha.max(c * f.alpha);
                    });
                    prev = pt;
                }
            }
        });
    }

    fn flecks(&mut self, seed: u64, stream: i64, f: &FleckSet, per_in2: f64, scale: f64, palette: &[[f32; 3]]) {
        let g = *self.g;
        let size = f.size * scale;
        let cell = (size * 8.0).max(0.05);
        let seed = sub_seed(seed, 0xf1ec);
        let (y0, rows) = (self.y0, self.rows);
        let band_y0 = y0 as f64;
        let band_y1 = (y0 + rows) as f64;
        cells(&g, y0, rows, cell, size * 2.0, seed, stream, |mut r, cx, cy, cw, ch| {
            let n = count(&mut r, per_in2 * cw * ch);
            for _ in 0..n {
                let ax = (cx + r.f64() * cw - g.ox) * g.ppi;
                let ay = (cy + r.f64() * ch - g.oy) * g.ppi;
                // Sizes are skewed: many small specks, a few larger ones.
                let u = r.f64();
                let d = size * (0.35 + 1.6 * u * u * u) * g.ppi;
                let aspect = 1.0 + (f.aspect as f64 - 1.0) * r.f64();
                let rx = (d * 0.5 * aspect.sqrt()).max(0.5);
                let ry = (d * 0.5 / aspect.sqrt()).max(0.5);
                // Specks smaller than a pixel keep their area by fading.
                let area_k = ((d * d * 0.25) / (rx * ry)).min(1.0) as f32;
                let theta = r.f64() * std::f64::consts::PI;
                let wob =
                    [r.f64() * 0.25, r.f64() * std::f64::consts::TAU, r.f64() * 0.15, r.f64() * std::f64::consts::TAU];
                let color = palette[r.below(palette.len().max(1) as u64) as usize % palette.len().max(1)];
                let op = f.opacity * (0.6 + 0.4 * r.f32()) * area_k;
                let reach = rx.max(ry) * 1.3 + 1.0;
                if ay + reach < band_y0 || ay - reach > band_y1 {
                    continue;
                }
                let (s, c) = theta.sin_cos();
                let reach2 = reach * reach;
                let inv_rx = 1.0 / rx;
                let inv_ry = 1.0 / ry;
                let rmin = rx.min(ry);
                self.area(ax, ay, reach, |m, px, py| {
                    let (qx, qy) = (px - ax, py - ay);
                    if qx * qx + qy * qy > reach2 {
                        return;
                    }
                    let (lx, ly) = (qx * c + qy * s, -qx * s + qy * c);
                    let ang = ly.atan2(lx);
                    let rr = 1.0 + wob[0] * (2.0 * ang + wob[1]).cos() + wob[2] * (3.0 * ang + wob[3]).cos();
                    let e = ((lx * inv_rx).powi(2) + (ly * inv_ry).powi(2)).sqrt() / rr;
                    let cov = ((1.0 - e) * rmin + 0.5).clamp(0.0, 1.0) as f32;
                    if cov > 0.0 {
                        let a = cov * op;
                        if a > m.cover {
                            m.cover = a;
                            m.color = color;
                        }
                        m.h = m.h.max(cov * 0.25 * area_k);
                        m.alpha = m.alpha.max(a);
                    }
                });
            }
        });
    }

    /// Calls `f(mark, coverage)` for pixels near a segment in this band, with a
    /// box-filtered coverage for a stroke `width` pixels wide.
    #[inline]
    fn segment(&mut self, a: (f32, f32), b: (f32, f32), width: f32, mut f: impl FnMut(&mut Mark, f32)) {
        let r = width * 0.5 + 0.5;
        let (w, y0, y1) = (self.g.w, self.y0, self.y0 + self.rows);
        let ymin = ((a.1.min(b.1) - r).floor().max(y0 as f32)) as isize;
        let ymax = ((a.1.max(b.1) + r).ceil().min(y1 as f32 - 1.0)) as isize;
        if ymax < ymin {
            return;
        }
        let xmin = ((a.0.min(b.0) - r).floor().max(0.0)) as isize;
        let xmax = ((a.0.max(b.0) + r).ceil().min(w as f32 - 1.0)) as isize;
        if xmax < xmin {
            return;
        }
        let (ex, ey) = (b.0 - a.0, b.1 - a.1);
        let inv_ll = 1.0 / (ex * ex + ey * ey).max(1e-12);
        let r2 = r * r;
        for y in ymin..=ymax {
            let py = y as f32 + 0.5;
            let dy0 = py - a.1;
            let row = (y as usize - y0) * w;
            for x in xmin..=xmax {
                let px = x as f32 + 0.5;
                let t = (((px - a.0) * ex + dy0 * ey) * inv_ll).clamp(0.0, 1.0);
                let qx = a.0 + ex * t - px;
                let qy = a.1 + ey * t - py;
                let d2 = qx * qx + qy * qy;
                if d2 < r2 {
                    let cov = (r - d2.sqrt()).min(1.0);
                    f(&mut self.buf[row + x as usize], cov);
                }
            }
        }
    }

    /// Calls `f(mark, px, py)` for every pixel of this band within `reach` pixels
    /// of `(cx, cy)` (a square), wrapping around when the grid tiles.
    fn area(&mut self, cx: f64, cy: f64, reach: f64, mut f: impl FnMut(&mut Mark, f64, f64)) {
        let (w, y0, y1) = (self.g.w, self.y0, self.y0 + self.rows);
        let ymin = ((cy - reach).floor().max(y0 as f64)) as isize;
        let ymax = ((cy + reach).ceil().min(y1 as f64 - 1.0)) as isize;
        if ymax < ymin {
            return;
        }
        let xmin = ((cx - reach).floor().max(0.0)) as isize;
        let xmax = ((cx + reach).ceil().min(w as f64 - 1.0)) as isize;
        if xmax < xmin {
            return;
        }
        for y in ymin..=ymax {
            let row = (y as usize - y0) * w;
            for x in xmin..=xmax {
                f(&mut self.buf[row + x as usize], x as f64 + 0.5, y as f64 + 0.5);
            }
        }
    }
}
