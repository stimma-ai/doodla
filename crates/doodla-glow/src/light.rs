//! The light buffer every emitter in this family draws into.
//!
//! Emitters deposit energy (linear RGB) with soft spots: a segment is a spot swept
//! along a line, a dot is a spot held still. Energy adds, so overlapping passes
//! brighten. The buffer is then spread by glass and lens scatter at several scales
//! (using a cropped tight pass and a multi-resolution Gaussian pyramid for the wide
//! tails) and exposed onto the layer: light adds to what is there in linear light,
//! and very bright light runs toward white while its halo keeps its color.

use doodla_core::blur::{self, Edge};
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast, to_linear_premul, to_srgb_premul};
use doodla_core::{Color, Layer, par};

const BAND: usize = 16;
const INV_SQRT_2PI: f32 = 0.398_942_3;
const SQRT_2PI: f32 = 2.506_628_3;

/// Sigma threshold below which a scale runs at full resolution (level 0); wider scales
/// drop one pyramid level per doubling so every blur stays small and uses AVX2 `C = 4`.
const PYRAMID_MIN_SIGMA: f32 = 4.2;

/// Linear-light RGB energy stored as 4-float-aligned `[r, g, b, 0.0]` pixels on a
/// layer's grid (4-channel layout unlocks core's AVX2 blur and keeps pixels cache-aligned).
#[derive(Clone, Debug)]
pub struct LightBuf {
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
    /// `r, g, b, 0.0` per pixel, row-major.
    pub data: Vec<f32>,
    /// Inclusive-exclusive `[x0, y0, x1, y1]` bounding box of potentially nonzero pixels,
    /// or `None` if unknown (or empty if `x0 >= x1 || y0 >= y1`).
    pub bounds: Option<[usize; 4]>,
}

impl LightBuf {
    /// A dark buffer of `w` by `h` pixels.
    pub fn new(w: usize, h: usize) -> Self {
        Self { w, h, data: vec![0.0; w * h * 4], bounds: Some([w, h, 0, 0]) }
    }

    /// A dark buffer on `layer`'s grid.
    pub fn like(layer: &Layer) -> Self {
        Self::new(layer.width, layer.height)
    }

    /// Expands the tracked active bounding box to include `[x0..x1, y0..y1]`.
    #[inline]
    pub fn expand_bounds(&mut self, x0: usize, y0: usize, x1: usize, y1: usize) {
        let x0 = x0.min(self.w);
        let y0 = y0.min(self.h);
        let x1 = x1.min(self.w);
        let y1 = y1.min(self.h);
        if x0 >= x1 || y0 >= y1 {
            return;
        }
        self.bounds = Some(match self.bounds {
            Some([ax0, ay0, ax1, ay1]) if ax0 < ax1 && ay0 < ay1 => {
                [ax0.min(x0), ay0.min(y0), ax1.max(x1), ay1.max(y1)]
            }
            _ => [x0, y0, x1, y1],
        });
    }

    /// Marks the entire buffer as potentially active.
    #[inline]
    pub fn mark_full(&mut self) {
        self.bounds = Some([0, 0, self.w, self.h]);
    }

    /// Returns the active bounding box `[x0, y0, x1, y1]`, or `None` if the buffer is empty.
    pub fn active_bounds(&self) -> Option<[usize; 4]> {
        if self.w == 0 || self.h == 0 {
            return None;
        }
        let b = match self.bounds {
            Some(b) => b,
            None => [0, 0, self.w, self.h],
        };
        if b[0] >= b[2] || b[1] >= b[3] {
            None
        } else {
            Some([b[0].min(self.w), b[1].min(self.h), b[2].min(self.w), b[3].min(self.h)])
        }
    }
}

/// One soft deposit of light, in pixel coordinates.
#[derive(Clone, Copy, Debug)]
pub enum Prim {
    /// A spot of deviation `sigma` swept from `a` to `b`. `ca` and `cb` are the energy
    /// per pixel of length at each end (linear RGB), interpolated between.
    Seg {
        /// Start.
        a: [f32; 2],
        /// End.
        b: [f32; 2],
        /// Energy per pixel of length at `a`.
        ca: [f32; 3],
        /// Energy per pixel of length at `b`.
        cb: [f32; 3],
        /// Spot deviation in pixels.
        sigma: f32,
    },
    /// A spot of deviation `sigma` with total energy `e` at `c`.
    Dot {
        /// Center.
        c: [f32; 2],
        /// Total energy (linear RGB).
        e: [f32; 3],
        /// Spot deviation in pixels.
        sigma: f32,
    },
}

impl Prim {
    /// Peak-normalized segment: a line whose core reads `rgb` (linear) when its spot
    /// has the nominal deviation `nominal`, drawn with deviation `sigma` (at least
    /// `nominal`) so a wider spot spreads the same energy.
    pub fn line(a: [f32; 2], b: [f32; 2], rgb_a: [f32; 3], rgb_b: [f32; 3], nominal: f32, sigma: f32) -> Prim {
        let k = SQRT_2PI * nominal;
        Prim::Seg { a, b, ca: rgb_a.map(|v| v * k), cb: rgb_b.map(|v| v * k), sigma: sigma.max(0.5) }
    }

    fn bounds(&self) -> (f32, f32, f32, f32) {
        match *self {
            Prim::Seg { a, b, sigma, .. } => {
                let r = 4.0 * sigma;
                (a[0].min(b[0]) - r, a[1].min(b[1]) - r, a[0].max(b[0]) + r, a[1].max(b[1]) + r)
            }
            Prim::Dot { c, sigma, .. } => {
                let r = 4.0 * sigma;
                (c[0] - r, c[1] - r, c[0] + r, c[1] + r)
            }
        }
    }

    fn energy(&self) -> f32 {
        match *self {
            Prim::Seg { ca, cb, .. } => ca.iter().chain(&cb).cloned().fold(0.0, f32::max),
            Prim::Dot { e, .. } => e.iter().cloned().fold(0.0, f32::max),
        }
    }
}

/// The normal cumulative distribution, accurate to about 1e-7.
#[inline]
pub fn phi(x: f32) -> f32 {
    // Abramowitz and Stegun 7.1.26 for erf.
    let z = x * std::f32::consts::FRAC_1_SQRT_2;
    let a = z.abs();
    let t = 1.0 / (1.0 + 0.327_591_1 * a);
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_7) * t - 0.284_496_74) * t + 0.254_829_6)
            * t
            * (-a * a).exp();
    0.5 * (1.0 + y.copysign(z))
}

/// Adds every primitive to `buf`. Rows are split into bands that run in parallel;
/// within a band primitives are added in order, so the result never depends on the
/// thread count.
pub fn splat(buf: &mut LightBuf, prims: &[Prim]) {
    let (w, h) = (buf.w, buf.h);
    if w == 0 || h == 0 || prims.is_empty() {
        return;
    }
    let nb = h.div_ceil(BAND);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nb];
    let (mut min_x, mut min_y, mut max_x, mut max_y) = (w, h, 0usize, 0usize);
    for (i, p) in prims.iter().enumerate() {
        if p.energy() <= 0.0 {
            continue;
        }
        let (x0, y0, x1, y1) = p.bounds();
        if x1 < 0.0 || y1 < 0.0 || x0 > w as f32 || y0 > h as f32 || !(x0.is_finite() && y1.is_finite()) {
            continue;
        }
        let ix0 = x0.floor().max(0.0) as usize;
        let iy0 = y0.floor().max(0.0) as usize;
        let ix1 = (x1.ceil().max(0.0) as usize).min(w);
        let iy1 = (y1.ceil().max(0.0) as usize).min(h);
        if ix0 < ix1 && iy0 < iy1 {
            min_x = min_x.min(ix0);
            min_y = min_y.min(iy0);
            max_x = max_x.max(ix1);
            max_y = max_y.max(iy1);
        }
        let b0 = iy0 / BAND;
        let b1 = (iy1.saturating_sub(1) / BAND).min(nb - 1);
        for b in buckets.iter_mut().take(b1 + 1).skip(b0) {
            b.push(i as u32);
        }
    }
    if min_x >= max_x || min_y >= max_y {
        return;
    }
    buf.expand_bounds(min_x, min_y, max_x, max_y);
    let b_start = min_y / BAND;
    let b_end = (max_y - 1) / BAND;
    let row_start = b_start * BAND;
    let row_end = ((b_end + 1) * BAND).min(h);
    let active_slice = &mut buf.data[row_start * w * 4..row_end * w * 4];
    par::bands_mut(active_slice, w * 4, BAND, |rel_y0, band| {
        let y0 = row_start + rel_y0;
        let rows = band.len() / (w * 4);
        for &i in &buckets[y0 / BAND] {
            match prims[i as usize] {
                Prim::Seg { a, b, ca, cb, sigma } => seg_band(band, w, y0, rows, a, b, ca, cb, sigma),
                Prim::Dot { c, e, sigma } => dot_band(band, w, y0, rows, c, e, sigma),
            }
        }
    });
}

#[allow(clippy::too_many_arguments)]
fn seg_band(
    band: &mut [f32],
    w: usize,
    y0: usize,
    rows: usize,
    a: [f32; 2],
    b: [f32; 2],
    ca: [f32; 3],
    cb: [f32; 3],
    sigma: f32,
) {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let len = (dx * dx + dy * dy).sqrt();
    if len < 1e-4 {
        return;
    }
    let inv_len = 1.0 / len;
    let (ux, uy) = (dx * inv_len, dy * inv_len);
    let r = 4.0 * sigma;
    let r2 = r * r;
    let inv2s2 = 0.5 / (sigma * sigma);
    let norm = INV_SQRT_2PI / sigma;
    let inv_s = 1.0 / sigma;
    let dc = [cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]];
    for j in 0..rows {
        let py = (y0 + j) as f32 + 0.5;
        let (xa, xb) = if dy.abs() < 1e-6 {
            if (py - a[1]).abs() > r {
                continue;
            }
            (a[0].min(b[0]) - r, a[0].max(b[0]) + r)
        } else {
            let t0 = ((py - r - a[1]) / dy).clamp(0.0, 1.0);
            let t1 = ((py + r - a[1]) / dy).clamp(0.0, 1.0);
            let (x0, x1) = (a[0] + dx * t0, a[0] + dx * t1);
            (x0.min(x1) - r, x0.max(x1) + r)
        };
        let xs = xa.floor().max(0.0) as usize;
        let xe = (xb.ceil().max(0.0) as usize).min(w);
        if xs >= xe {
            continue;
        }
        let row = &mut band[j * w * 4..(j + 1) * w * 4];
        let ry = py - a[1];
        for x in xs..xe {
            let rx = x as f32 + 0.5 - a[0];
            let s = rx * ux + ry * uy;
            let d = rx * uy - ry * ux;
            let d2 = d * d;
            if d2 > r2 {
                continue;
            }
            let lo = -s * inv_s;
            let hi = (len - s) * inv_s;
            if hi < -4.0 || lo > 4.0 {
                continue;
            }
            let along = if lo < -4.0 && hi > 4.0 { 1.0 } else { phi(hi) - phi(lo) };
            let k = (-d2 * inv2s2).exp() * norm * along;
            let u = (s * inv_len).clamp(0.0, 1.0);
            let o = &mut row[x * 4..x * 4 + 3];
            o[0] += k * (ca[0] + dc[0] * u);
            o[1] += k * (ca[1] + dc[1] * u);
            o[2] += k * (ca[2] + dc[2] * u);
        }
    }
}

fn dot_band(band: &mut [f32], w: usize, y0: usize, rows: usize, c: [f32; 2], e: [f32; 3], sigma: f32) {
    if e.iter().all(|&v| v <= 0.0) {
        return;
    }
    let r = 4.0 * sigma;
    let r2 = r * r;
    let inv2s2 = 0.5 / (sigma * sigma);
    let norm = 1.0 / (std::f32::consts::TAU * sigma * sigma);
    let xs = (c[0] - r).floor().max(0.0) as usize;
    let xe = ((c[0] + r).ceil().max(0.0) as usize).min(w);
    for j in 0..rows {
        let py = (y0 + j) as f32 + 0.5 - c[1];
        if py.abs() > r {
            continue;
        }
        let py2 = py * py;
        let row = &mut band[j * w * 4..(j + 1) * w * 4];
        for x in xs..xe {
            let px = x as f32 + 0.5 - c[0];
            let d2 = px * px + py2;
            if d2 > r2 {
                continue;
            }
            let k = (-d2 * inv2s2).exp() * norm;
            let o = &mut row[x * 4..x * 4 + 3];
            o[0] += k * e[0];
            o[1] += k * e[1];
            o[2] += k * e[2];
        }
    }
}

// ---------------------------------------------------------------------------
// Multi-resolution Gaussian pyramid for fast multi-scale scatter & glow

/// One level of a 4-channel linear-light pyramid.
#[derive(Clone)]
pub struct HalfBuf {
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
    /// `r, g, b, 0.0` per pixel, row-major.
    pub data: Vec<f32>,
}

impl HalfBuf {
    /// Samples this half-resolution buffer bilinearly at full-resolution pixel `(x, y)`
    /// with `Edge::Transparent` boundary weights.
    #[inline]
    pub fn sample_at_full(&self, x: usize, y: usize) -> [f32; 3] {
        let (hw, hh) = (self.w, self.h);
        if hw == 0 || hh == 0 {
            return [0.0; 3];
        }
        let (ix0, ix1, wx0, wx1) = half_taps(x, hw);
        let (iy0, iy1, wy0, wy1) = half_taps(y, hh);
        let w00 = wx0 * wy0;
        let w10 = wx1 * wy0;
        let w01 = wx0 * wy1;
        let w11 = wx1 * wy1;
        let p00 = (iy0 * hw + ix0) * 4;
        let p10 = (iy0 * hw + ix1) * 4;
        let p01 = (iy1 * hw + ix0) * 4;
        let p11 = (iy1 * hw + ix1) * 4;
        let d = &self.data;
        [
            w00 * d[p00] + w10 * d[p10] + w01 * d[p01] + w11 * d[p11],
            w00 * d[p00 + 1] + w10 * d[p10 + 1] + w01 * d[p01 + 1] + w11 * d[p11 + 1],
            w00 * d[p00 + 2] + w10 * d[p10 + 2] + w01 * d[p01 + 2] + w11 * d[p11 + 2],
        ]
    }
}

/// Returns `(i0, i1, w0, w1)` for bilinear upsampling at full coordinate `x` from a
/// half-resolution axis of length `n` with `Edge::Transparent` (indices are always in bounds;
/// out-of-bounds taps carry weight 0).
#[inline]
fn half_taps(x: usize, n: usize) -> (usize, usize, f32, f32) {
    let last = n - 1;
    let i = x >> 1;
    if x & 1 == 0 {
        if i == 0 {
            (0, 0, 0.0, 0.75)
        } else if i < n {
            (i - 1, i, 0.25, 0.75)
        } else {
            (last, last, 0.25, 0.0)
        }
    } else if i + 1 < n {
        (i, i + 1, 0.75, 0.25)
    } else {
        (last, last, 0.75, 0.0)
    }
}

/// Precomputed downward mipmap pyramid of a `LightBuf`, built once and reusable for
/// multiple scatter combinations (such as `neon_tube`'s wall spill + tube halo).
pub struct Pyramid {
    /// Level `k` has size `(w.div_ceil(2^k), h.div_ceil(2^k))`; `levels[0]` is empty
    /// (level 0 lives in the caller's `LightBuf`).
    levels: Vec<(usize, usize, Vec<f32>)>,
    /// Active bounds at level 0 (`[x0, y0, x1, y1]`).
    bounds0: [usize; 4],
    /// Full width & height.
    w: usize,
    h: usize,
}

impl Pyramid {
    /// Chooses the coarsest pyramid level `L` for `sigma` (keeping `sigma_L >= ~2.5`
    /// so upsampling is smooth and blur kernels stay small).
    fn level_for(sigma: f32, w: usize, h: usize) -> usize {
        let mut lvl = 0usize;
        let mut s = sigma;
        let (mut cw, mut ch) = (w, h);
        while s >= PYRAMID_MIN_SIGMA && cw >= 64 && ch >= 64 && lvl < 6 {
            s *= 0.5;
            cw = cw.div_ceil(2);
            ch = ch.div_ceil(2);
            lvl += 1;
        }
        lvl
    }

    /// Residual standard deviation in pixels of level `lvl` after subtracting the exact
    /// variance added by `2^lvl` box downsampling `(f^2 - 1) / 12`, bilinear expansion
    /// from `lvl` to level 1 (`(f/2)^2 / 6` when `lvl >= 2`), and final 2x expansion (`2/3`).
    #[inline]
    fn residual_sigma(sigma: f32, lvl: usize) -> f32 {
        if lvl == 0 {
            return sigma;
        }
        let f = (1u32 << lvl) as f32;
        let f2 = f * f;
        let var_added = if lvl == 1 {
            (f2 - 1.0) / 12.0 + 2.0 / 3.0
        } else {
            (f2 - 1.0) / 12.0 + f2 / 24.0 + 2.0 / 3.0
        };
        (sigma * sigma - var_added).max(0.0).sqrt() / f
    }

    /// Builds pyramid levels `1..=max_level` from `buf`.
    pub fn build(buf: &LightBuf, max_sigma: f32) -> Option<Self> {
        let bounds0 = buf.active_bounds()?;
        let max_lvl = Self::level_for(max_sigma, buf.w, buf.h);
        let mut levels: Vec<(usize, usize, Vec<f32>)> = Vec::with_capacity(max_lvl + 1);
        levels.push((buf.w, buf.h, Vec::new()));
        if max_lvl >= 1 {
            let (w1, h1) = (buf.w.div_ceil(2), buf.h.div_ceil(2));
            let d1 = downsample2_cropped(&buf.data, buf.w, buf.h, bounds0);
            levels.push((w1, h1, d1));
            for lvl in 2..=max_lvl {
                let (pw, ph, ref prev) = levels[lvl - 1];
                let (nw, nh) = (pw.div_ceil(2), ph.div_ceil(2));
                let nd = downsample2(prev, pw, ph);
                levels.push((nw, nh, nd));
            }
        }
        Some(Self { levels, bounds0, w: buf.w, h: buf.h })
    }

    /// Evaluates `sum_i weights[i] * G(sigmas[i]) * buf` without modifying `buf`:
    /// returns an optional cropped level-0 contribution `(x0, y0, cw, ch, data)` for
    /// tight scales (`L == 0`) and an optional half-resolution buffer for all wider scales
    /// (`L >= 1`).
    pub fn eval(
        &self,
        buf: &LightBuf,
        sigmas: &[f32],
        weights: &[f32],
    ) -> (Option<([usize; 4], Vec<f32>)>, Option<HalfBuf>) {
        let mut by_lvl: Vec<Vec<(f32, f32)>> = vec![Vec::new(); self.levels.len()];
        for (&s, &wt) in sigmas.iter().zip(weights) {
            if s <= 0.0 || wt <= 0.0 {
                continue;
            }
            let lvl = Self::level_for(s, self.w, self.h).min(self.levels.len() - 1);
            by_lvl[lvl].push((Self::residual_sigma(s, lvl), wt));
        }

        // Tight scales (level 0): blur only inside the padded active bounding box.
        let tight = if !by_lvl[0].is_empty() {
            let mut l0 = std::mem::take(&mut by_lvl[0]);
            l0.sort_by(|a, b| a.0.total_cmp(&b.0));
            let max_s0 = l0.last().map_or(0.0, |v| v.0);
            let pad = (max_s0 * 3.5).ceil() as usize + 1;
            let [bx0, by0, bx1, by1] = self.bounds0;
            let cx0 = bx0.saturating_sub(pad);
            let cy0 = by0.saturating_sub(pad);
            let cx1 = (bx1 + pad).min(self.w);
            let cy1 = (by1 + pad).min(self.h);
            let (cw, ch) = (cx1 - cx0, cy1 - cy0);
            let mut cur = extract_rect(&buf.data, self.w, cx0, cy0, cw, ch);
            if l0.len() == 1 {
                let (s, wt) = l0[0];
                if s > 0.0 {
                    blur::gaussian_planes::<4>(&mut cur, cw, ch, s, s, Edge::Transparent);
                }
                scale_in_place(&mut cur, wt);
                Some(([cx0, cy0, cx1, cy1], cur))
            } else {
                let mut acc = vec![0.0f32; cw * ch * 4];
                let mut done = 0.0f32;
                for (s, wt) in l0 {
                    let extra = (s * s - done * done).max(0.0).sqrt();
                    if extra > 0.0 {
                        blur::gaussian_planes::<4>(&mut cur, cw, ch, extra, extra, Edge::Transparent);
                    }
                    done = s;
                    add_scaled(&mut acc, &cur, wt);
                }
                Some(([cx0, cy0, cx1, cy1], acc))
            }
        } else {
            None
        };

        // Wide scales (levels 1..=max): blur at reduced resolution and expand each active
        // coarse level directly into level 1 with Edge::Transparent so edges match exact blur.
        let has_wide = (1..by_lvl.len()).any(|l| !by_lvl[l].is_empty());
        let half = has_wide.then(|| {
            let (hw, hh, ref src1) = self.levels[1];
            let mut hdata = vec![0.0f32; hw * hh * 4];
            if !by_lvl[1].is_empty() {
                let mut list = std::mem::take(&mut by_lvl[1]);
                list.sort_by(|a, b| a.0.total_cmp(&b.0));
                let max_s = list.last().map_or(0.0, |v| v.0);
                let pad = (max_s * 3.5).ceil() as usize + 1;
                let [bx0, by0, bx1, by1] = self.bounds0;
                let cx0 = (bx0 / 2).saturating_sub(pad);
                let cy0 = (by0 / 2).saturating_sub(pad);
                let cx1 = (bx1.div_ceil(2) + pad).min(hw);
                let cy1 = (by1.div_ceil(2) + pad).min(hh);
                let (cw, ch) = (cx1 - cx0, cy1 - cy0);
                let mut cur = extract_rect(src1, hw, cx0, cy0, cw, ch);
                let mut done = 0.0f32;
                for (s, wt) in list {
                    let extra = (s * s - done * done).max(0.0).sqrt();
                    if extra > 0.0 {
                        blur::gaussian_planes::<4>(&mut cur, cw, ch, extra, extra, Edge::Transparent);
                    }
                    done = s;
                    add_scaled_rect(&mut hdata, hw, &cur, cx0, cy0, cw, ch, wt);
                }
            }
            for lvl in 2..by_lvl.len() {
                if by_lvl[lvl].is_empty() {
                    continue;
                }
                let (lw, lh, ref src) = self.levels[lvl];
                let mut list = std::mem::take(&mut by_lvl[lvl]);
                list.sort_by(|a, b| a.0.total_cmp(&b.0));
                let mut cur = src.clone();
                let factor = 1usize << (lvl - 1);
                if list.len() == 1 {
                    let (s, wt) = list[0];
                    if s > 0.0 {
                        blur::gaussian_planes::<4>(&mut cur, lw, lh, s, s, Edge::Transparent);
                    }
                    expand_transparent_add(&cur, lw, lh, factor, wt, &mut hdata, hw, hh);
                } else {
                    let mut acc = vec![0.0f32; lw * lh * 4];
                    let mut done = 0.0f32;
                    for (s, wt) in list {
                        let extra = (s * s - done * done).max(0.0).sqrt();
                        if extra > 0.0 {
                            blur::gaussian_planes::<4>(&mut cur, lw, lh, extra, extra, Edge::Transparent);
                        }
                        done = s;
                        add_scaled(&mut acc, &cur, wt);
                    }
                    expand_transparent_add(&acc, lw, lh, factor, 1.0, &mut hdata, hw, hh);
                }
            }
            HalfBuf { w: hw, h: hh, data: hdata }
        });

        (tight, half)
    }
}

/// Bilinearly expands a coarse 4-channel buffer by `factor` (a power of two) with
/// `Edge::Transparent`, scales by `gain`, and adds into `(dw, dh)`.
#[allow(clippy::too_many_arguments)]
fn expand_transparent_add(
    src: &[f32],
    sw: usize,
    sh: usize,
    factor: usize,
    gain: f32,
    dst: &mut [f32],
    dw: usize,
    dh: usize,
) {
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 || gain == 0.0 {
        return;
    }
    let f = factor as f32;
    let taps = |n: usize, sn: usize| -> Vec<(usize, usize, f32, f32)> {
        let last = sn - 1;
        (0..n)
            .map(|x| {
                let u = (x as f32 + 0.5) / f - 0.5;
                let i0 = u.floor();
                let t = u - i0;
                let k0 = i0 as isize;
                let k1 = k0 + 1;
                let (c0, w0) = if k0 >= 0 && (k0 as usize) < sn { (k0 as usize, 1.0 - t) } else { (0, 0.0) };
                let (c1, w1) = if k1 >= 0 && (k1 as usize) < sn { (k1 as usize, t) } else { (last, 0.0) };
                (c0 * 4, c1 * 4, w0, w1)
            })
            .collect()
    };
    let tx = taps(dw, sw);
    let ty = taps(dh, sh);
    let row_fn = |y: usize, row: &mut [f32]| {
        let (r0_off, r1_off, wy0, wy1) = ty[y];
        let r0 = r0_off / 4;
        let r1 = r1_off / 4;
        let ra = &src[r0 * sw * 4..(r0 + 1) * sw * 4];
        let rb = &src[r1 * sw * 4..(r1 + 1) * sw * 4];
        let gy0 = wy0 * gain;
        let gy1 = wy1 * gain;
        for (x, &(c0, c1, wx0, wx1)) in tx.iter().enumerate() {
            let o = x * 4;
            for c in 0..3 {
                let top = ra[c0 + c] * wx0 + ra[c1 + c] * wx1;
                let bot = rb[c0 + c] * wx0 + rb[c1 + c] * wx1;
                row[o + c] += top * gy0 + bot * gy1;
            }
        }
    };
    if dw * dh >= 16384 {
        par::rows_mut(dst, dw * 4, row_fn);
    } else {
        for y in 0..dh {
            row_fn(y, &mut dst[y * dw * 4..(y + 1) * dw * 4]);
        }
    }
}

fn scale_in_place(dst: &mut [f32], wt: f32) {
    if (wt - 1.0).abs() < 1e-7 {
        return;
    }
    if dst.len() >= 4 * 16384 {
        par::chunks_mut(dst, 4 * 4096, |_, chunk| {
            for v in chunk.iter_mut() {
                *v *= wt;
            }
        });
    } else {
        for v in dst.iter_mut() {
            *v *= wt;
        }
    }
}

fn extract_rect(src: &[f32], sw: usize, x0: usize, y0: usize, cw: usize, ch: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; cw * ch * 4];
    par::rows_mut(&mut out, cw * 4, |j, row| {
        let srow = &src[((y0 + j) * sw + x0) * 4..((y0 + j) * sw + x0 + cw) * 4];
        row.copy_from_slice(srow);
    });
    out
}

fn add_scaled(dst: &mut [f32], src: &[f32], wt: f32) {
    if dst.len() >= 4 * 16384 {
        par::chunks_mut(dst, 4 * 4096, |ci, chunk| {
            let base = ci * 4 * 4096;
            let s = &src[base..base + chunk.len()];
            for (d, &v) in chunk.iter_mut().zip(s) {
                *d += wt * v;
            }
        });
    } else {
        for (d, &v) in dst.iter_mut().zip(src) {
            *d += wt * v;
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn add_scaled_rect(
    dst: &mut [f32],
    dw: usize,
    src: &[f32],
    x0: usize,
    y0: usize,
    cw: usize,
    ch: usize,
    wt: f32,
) {
    let start = y0 * dw * 4;
    let end = (y0 + ch) * dw * 4;
    par::rows_mut(&mut dst[start..end], dw * 4, |j, row| {
        let d = &mut row[x0 * 4..(x0 + cw) * 4];
        let s = &src[j * cw * 4..(j + 1) * cw * 4];
        for (dv, &sv) in d.iter_mut().zip(s) {
            *dv += wt * sv;
        }
    });
}

/// 2x2 box downsample (zero-padded outside image bounds), touching only the active bbox.
fn downsample2_cropped(src: &[f32], w: usize, h: usize, bounds: [usize; 4]) -> Vec<f32> {
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = vec![0.0f32; nw * nh * 4];
    let x0 = bounds[0] / 2;
    let y0 = bounds[1] / 2;
    let x1 = bounds[2].div_ceil(2).min(nw);
    let y1 = bounds[3].div_ceil(2).min(nh);
    if x0 >= x1 || y0 >= y1 {
        return out;
    }
    let slice = &mut out[y0 * nw * 4..y1 * nw * 4];
    par::rows_mut(slice, nw * 4, |rj, row| {
        let j = y0 + rj;
        let sy0 = j * 2;
        let sy1 = sy0 + 1;
        let r0 = &src[sy0 * w * 4..(sy0 + 1) * w * 4];
        let r1 = (sy1 < h).then(|| &src[sy1 * w * 4..(sy1 + 1) * w * 4]);
        let full_x1 = x1.min(w / 2);
        if let Some(r1) = r1 {
            for i in x0..full_x1 {
                let p = i * 8;
                let o = i * 4;
                for c in 0..3 {
                    row[o + c] = 0.25 * (r0[p + c] + r0[p + 4 + c] + r1[p + c] + r1[p + 4 + c]);
                }
            }
            for i in full_x1..x1 {
                let sx0 = i * 2;
                let o = i * 4;
                for c in 0..3 {
                    let mut sum = r0[sx0 * 4 + c] + r1[sx0 * 4 + c];
                    if sx0 + 1 < w {
                        sum += r0[(sx0 + 1) * 4 + c] + r1[(sx0 + 1) * 4 + c];
                    }
                    row[o + c] = 0.25 * sum;
                }
            }
        } else {
            for i in x0..x1 {
                let sx0 = i * 2;
                let o = i * 4;
                for c in 0..3 {
                    let mut sum = r0[sx0 * 4 + c];
                    if sx0 + 1 < w {
                        sum += r0[(sx0 + 1) * 4 + c];
                    }
                    row[o + c] = 0.25 * sum;
                }
            }
        }
    });
    out
}

/// 2x2 box downsample over the full buffer (used for small levels `>= 2`).
fn downsample2(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    downsample2_cropped(src, w, h, [0, 0, w, h])
}

/// Exact 2x bilinear upsample from `(sw, sh)` to `(dw, dh)` with `Edge::Transparent`.
fn upsample2_new(src: &[f32], sw: usize, sh: usize, dw: usize, dh: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; dw * dh * 4];
    if sw == 0 || sh == 0 || dw == 0 || dh == 0 {
        return out;
    }
    let row_fn = |y: usize, row: &mut [f32]| {
        let (iy0, iy1, wy0, wy1) = half_taps(y, sh);
        let a = &src[iy0 * sw * 4..(iy0 + 1) * sw * 4];
        let b = &src[iy1 * sw * 4..(iy1 + 1) * sw * 4];
        upsample_row_into(a, b, sw, wy0, wy1, dw, row);
    };
    if dw * dh >= 16384 {
        par::rows_mut(&mut out, dw * 4, row_fn);
    } else {
        for y in 0..dh {
            row_fn(y, &mut out[y * dw * 4..(y + 1) * dw * 4]);
        }
    }
    out
}

/// Adds scattered copies of the buffer to itself: `weights[i]` of the light spread
/// by a Gaussian of deviation `sigmas[i]` pixels. Glass, lens and eye scatter at
/// several scales at once, so a glow is a sum of a few, not one blur.
pub fn scatter(buf: &mut LightBuf, sigmas: &[f32], weights: &[f32]) {
    let max_s = sigmas
        .iter()
        .zip(weights)
        .filter(|(s, wt)| **s > 0.0 && **wt > 0.0)
        .map(|(s, _)| *s)
        .fold(0.0f32, f32::max);
    if max_s <= 0.0 || buf.w == 0 || buf.h == 0 {
        return;
    }
    let Some(pyr) = Pyramid::build(buf, max_s) else { return };
    let (tight, half) = pyr.eval(buf, sigmas, weights);
    if let Some(([cx0, cy0, cx1, cy1], tdata)) = tight {
        let cw = cx1 - cx0;
        let ch = cy1 - cy0;
        add_scaled_rect(&mut buf.data, buf.w, &tdata, cx0, cy0, cw, ch, 1.0);
        buf.expand_bounds(cx0, cy0, cx1, cy1);
    }
    if let Some(hb) = half {
        let (w, h) = (buf.w, buf.h);
        let up = upsample2_new(&hb.data, hb.w, hb.h, w, h);
        add_scaled(&mut buf.data, &up, 1.0);
        buf.mark_full();
    }
}

/// The usual glow of a bright line: a tight halo, a wider glow and a faint skirt,
/// out to `radius` pixels, with overall `strength`.
pub fn glow(buf: &mut LightBuf, radius: f32, strength: f32) {
    if strength <= 0.0 || radius <= 0.0 {
        return;
    }
    let r = radius.max(1.0);
    scatter(
        buf,
        &[r * 0.06, r * 0.18, r * 0.45, r],
        &[0.55 * strength, 0.35 * strength, 0.22 * strength, 0.12 * strength],
    );
}

/// Applies the standard multi-scale glow plus optional wide haze and exposes directly
/// onto `layer` in one fused pass (wide tails stay at half resolution until exposure).
pub fn finish_glow(layer: &mut Layer, mut buf: LightBuf, glow_str: f32, radius: f32, haze: f32, whiten: f32) {
    let mut sigmas = [0.0f32; 5];
    let mut weights = [0.0f32; 5];
    let mut count = 0usize;
    let mut energy_gain = 1.0f32;
    if glow_str > 0.0 && radius > 0.0 {
        let r = radius.max(1.0);
        sigmas[0] = r * 0.06;
        sigmas[1] = r * 0.18;
        sigmas[2] = r * 0.45;
        sigmas[3] = r;
        weights[0] = 0.55 * glow_str;
        weights[1] = 0.35 * glow_str;
        weights[2] = 0.22 * glow_str;
        weights[3] = 0.12 * glow_str;
        energy_gain += 1.24 * glow_str;
        count = 4;
    }
    if haze > 0.0 {
        let s = (radius * 5.0).min(layer.width.max(layer.height) as f32 * 0.35);
        if s > 0.0 {
            sigmas[count] = s;
            // Haze scatters the post-glow energy (1 + 1.24 * glow_str).
            weights[count] = haze * 0.6 * energy_gain;
            count += 1;
        }
    }
    if count == 0 {
        expose(layer, &buf, 1.0, whiten);
        return;
    }
    let max_s = sigmas[..count].iter().copied().fold(0.0f32, f32::max);
    let Some(pyr) = Pyramid::build(&buf, max_s) else { return };
    let (tight, half) = pyr.eval(&buf, &sigmas[..count], &weights[..count]);
    if let Some(([cx0, cy0, cx1, cy1], tdata)) = tight {
        add_scaled_rect(&mut buf.data, buf.w, &tdata, cx0, cy0, cx1 - cx0, cy1 - cy0, 1.0);
        buf.expand_bounds(cx0, cy0, cx1, cy1);
    }
    expose_with_half(layer, &buf, half.as_ref(), 1.0, whiten);
}

/// Exposes the light onto the layer in linear light. Each channel adds as exposure
/// does (`1 - (1 - under) * exp(-light)`), so light never clips hard; light above
/// a threshold in any channel also spills into the others by `whiten`, so hot cores turn
/// white while dim halos keep their color. Transparent pixels gain alpha where the
/// light is.
pub fn expose(layer: &mut Layer, buf: &LightBuf, exposure: f32, whiten: f32) {
    expose_with_half(layer, buf, None, exposure, whiten);
}

/// Exposes `buf` plus an optional half-resolution wide-glow buffer `half` onto `layer`
/// in a single linear-light pass.
pub fn expose_with_half(layer: &mut Layer, buf: &LightBuf, half: Option<&HalfBuf>, exposure: f32, whiten: f32) {
    let w = layer.width;
    let h = layer.height;
    debug_assert_eq!(w, buf.w);
    if w == 0 || h == 0 || exposure <= 0.0 {
        return;
    }
    let [bx0, by0, bx1, by1] = if half.is_some() {
        [0, 0, w, h]
    } else {
        match buf.active_bounds() {
            Some(b) => b,
            None => return,
        }
    };
    let slice = &mut layer.data[by0 * w * 4..by1 * w * 4];
    par::rows_mut_init(
        slice,
        w * 4,
        || vec![0.0f32; w * 4],
        |hrow, rel_y, row| {
            let y = by0 + rel_y;
            let src = &buf.data[y * w * 4..(y + 1) * w * 4];
            if let Some(hb) = half {
                // Upsample one row of the half-res wide glow into L1-resident scratch.
                let (iy0, iy1, wy0, wy1) = half_taps(y, hb.h);
                let r0 = &hb.data[iy0 * hb.w * 4..(iy0 + 1) * hb.w * 4];
                let r1 = &hb.data[iy1 * hb.w * 4..(iy1 + 1) * hb.w * 4];
                upsample_row_into(r0, r1, hb.w, wy0, wy1, w, hrow);
            }
            // Find the active x span on this row so dark regions skip conversion completely.
            let mut x_lo = bx1;
            let mut x_hi = bx0;
            if half.is_some() {
                for x in bx0..bx1 {
                    let o = x * 4;
                    let m = (src[o] + hrow[o]).max(src[o + 1] + hrow[o + 1]).max(src[o + 2] + hrow[o + 2]);
                    if m * exposure > 1e-6 {
                        if x_lo == bx1 {
                            x_lo = x;
                        }
                        x_hi = x + 1;
                    }
                }
            } else {
                for x in bx0..bx1 {
                    let o = x * 4;
                    let m = src[o].max(src[o + 1]).max(src[o + 2]);
                    if m * exposure > 1e-6 {
                        if x_lo == bx1 {
                            x_lo = x;
                        }
                        x_hi = x + 1;
                    }
                }
            }
            if x_lo >= x_hi {
                return;
            }
            let active = &mut row[x_lo * 4..x_hi * 4];
            let span = x_hi - x_lo;
            // Batch AVX2 conversion when the active span is wide enough to amortize it.
            if span >= 32 {
                to_linear_premul(active);
                for i in 0..span {
                    let x = x_lo + i;
                    let o = x * 4;
                    let mut c = if half.is_some() {
                        [
                            (src[o] + hrow[o]) * exposure,
                            (src[o + 1] + hrow[o + 1]) * exposure,
                            (src[o + 2] + hrow[o + 2]) * exposure,
                        ]
                    } else {
                        [src[o] * exposure, src[o + 1] * exposure, src[o + 2] * exposure]
                    };
                    let m = c[0].max(c[1]).max(c[2]);
                    if m <= 1e-6 {
                        continue;
                    }
                    if whiten > 0.0 && m > 0.6 {
                        let hot = (m - 0.6) * whiten;
                        c[0] += hot * 0.85;
                        c[1] += hot;
                        c[2] += hot * 0.7;
                    }
                    let p = &mut active[i * 4..i * 4 + 4];
                    let a = p[3].clamp(0.0, 1.0);
                    let e0 = (-c[0]).exp();
                    let e1 = (-c[1]).exp();
                    let e2 = (-c[2]).exp();
                    p[0] = 1.0 - (1.0 - p[0]) * e0;
                    p[1] = 1.0 - (1.0 - p[1]) * e1;
                    p[2] = 1.0 - (1.0 - p[2]) * e2;
                    if a < 1.0 {
                        let em = e0.min(e1).min(e2);
                        p[3] = 1.0 - (1.0 - a) * em;
                    } else {
                        p[3] = 1.0;
                    }
                }
                to_srgb_premul(active);
            } else {
                for i in 0..span {
                    let x = x_lo + i;
                    let o = x * 4;
                    let mut c = if half.is_some() {
                        [
                            (src[o] + hrow[o]) * exposure,
                            (src[o + 1] + hrow[o + 1]) * exposure,
                            (src[o + 2] + hrow[o + 2]) * exposure,
                        ]
                    } else {
                        [src[o] * exposure, src[o + 1] * exposure, src[o + 2] * exposure]
                    };
                    let m = c[0].max(c[1]).max(c[2]);
                    if m <= 1e-6 {
                        continue;
                    }
                    if whiten > 0.0 && m > 0.6 {
                        let hot = (m - 0.6) * whiten;
                        c[0] += hot * 0.85;
                        c[1] += hot;
                        c[2] += hot * 0.7;
                    }
                    let p = &mut active[i * 4..i * 4 + 4];
                    let a = p[3].clamp(0.0, 1.0);
                    let mut under = [0.0f32; 3];
                    if a > 0.0 {
                        let inv_a = 1.0 / a;
                        for k in 0..3 {
                            under[k] = srgb_to_linear_fast((p[k] * inv_a).clamp(0.0, 1.0)) * a;
                        }
                    }
                    let e0 = (-c[0]).exp();
                    let e1 = (-c[1]).exp();
                    let e2 = (-c[2]).exp();
                    let na = if a < 1.0 { 1.0 - (1.0 - a) * e0.min(e1).min(e2) } else { 1.0 };
                    let es = [e0, e1, e2];
                    let inv_na = if na > 0.0 { 1.0 / na } else { 0.0 };
                    for k in 0..3 {
                        let v = 1.0 - (1.0 - under[k]) * es[k];
                        let s = if na > 0.0 { linear_to_srgb_fast((v * inv_na).clamp(0.0, 1.0)) } else { 0.0 };
                        p[k] = s * na;
                    }
                    p[3] = na;
                }
            }
        },
    );
}

/// Bilinearly upsamples one horizontal row from a half-res 4-channel buffer into `out`
/// with `Edge::Transparent` boundary weights.
pub fn upsample_row_into(a: &[f32], b: &[f32], sw: usize, wy0: f32, wy1: f32, dw: usize, out: &mut [f32]) {
    if dw == 0 || sw == 0 {
        return;
    }
    // Edge x = 0 has 0.75 weight on source pixel 0 and 0.25 on transparent zero.
    for c in 0..3 {
        out[c] = 0.75 * (wy0 * a[c] + wy1 * b[c]);
    }
    let pairs_end = dw.min(sw * 2 - 1);
    let mut x = 1usize;
    while x + 1 < pairs_end {
        let i = x >> 1;
        let p0 = i * 4;
        let p1 = (i + 1) * 4;
        let o0 = x * 4;
        let o1 = (x + 1) * 4;
        for c in 0..3 {
            let v0 = wy0 * a[p0 + c] + wy1 * b[p0 + c];
            let v1 = wy0 * a[p1 + c] + wy1 * b[p1 + c];
            out[o0 + c] = 0.75 * v0 + 0.25 * v1;
            out[o1 + c] = 0.25 * v0 + 0.75 * v1;
        }
        x += 2;
    }
    for rx in x..dw {
        let (ix0, ix1, wx0, wx1) = half_taps(rx, sw);
        let o = rx * 4;
        for c in 0..3 {
            let v0 = wy0 * a[ix0 * 4 + c] + wy1 * b[ix0 * 4 + c];
            let v1 = wy0 * a[ix1 * 4 + c] + wy1 * b[ix1 * 4 + c];
            out[o + c] = wx0 * v0 + wx1 * v1;
        }
    }
}

/// Row taps for half-res upsampling, exposed for callers fusing their own row loops.
#[inline]
pub fn half_row_taps(y: usize, sh: usize) -> (usize, usize, f32, f32) {
    half_taps(y, sh)
}

/// A color in linear light, scaled by its alpha.
pub fn lin(c: Color) -> [f32; 3] {
    use doodla_core::color::srgb_to_linear;
    [srgb_to_linear(c.r) * c.a, srgb_to_linear(c.g) * c.a, srgb_to_linear(c.b) * c.a]
}

/// Mixes two linear colors.
#[inline]
pub fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

/// Scales a linear color.
#[inline]
pub fn scale3(a: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

/// A linear color normalized so its brightest channel is one (the hue of a light,
/// without its brightness). Black stays black.
pub fn hue_of(c: [f32; 3]) -> [f32; 3] {
    let m = c[0].max(c[1]).max(c[2]);
    if m > 0.0 { scale3(c, 1.0 / m) } else { c }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn phi_is_a_cdf() {
        assert!((phi(0.0) - 0.5).abs() < 1e-6);
        assert!((phi(1.0) - 0.841_344_7).abs() < 1e-5);
        assert!((phi(-2.0) - 0.022_750_1).abs() < 1e-5);
        assert!(phi(8.0) > 0.999_999);
    }

    #[test]
    fn a_segment_deposits_its_energy() {
        let mut b = LightBuf::new(200, 100);
        let p = Prim::Seg { a: [40.0, 50.0], b: [160.0, 50.0], ca: [1.0; 3], cb: [1.0; 3], sigma: 2.0 };
        splat(&mut b, &[p]);
        let total: f32 = b.data.iter().step_by(4).sum();
        assert!((total - 120.0).abs() < 0.5, "total {total}");
        // Core height is energy per length over sqrt(2 pi) sigma.
        let core = b.data[(50 * 200 + 100) * 4];
        assert!((core - INV_SQRT_2PI / 2.0).abs() < 0.02, "core {core}");
    }

    #[test]
    fn a_diagonal_segment_is_whole() {
        let mut b = LightBuf::new(100, 100);
        let p = Prim::Seg { a: [10.0, 15.0], b: [85.0, 90.0], ca: [1.0; 3], cb: [1.0; 3], sigma: 1.5 };
        splat(&mut b, &[p]);
        let total: f32 = b.data.iter().step_by(4).sum();
        let len = (75.0f32 * 75.0 * 2.0).sqrt();
        assert!((total - len).abs() < 0.5, "total {total} vs {len}");
    }

    #[test]
    fn a_dot_deposits_its_energy() {
        let mut b = LightBuf::new(64, 64);
        splat(&mut b, &[Prim::Dot { c: [32.0, 30.0], e: [5.0, 0.0, 0.0], sigma: 3.0 }]);
        let total: f32 = b.data.iter().step_by(4).sum();
        assert!((total - 5.0).abs() < 0.05, "total {total}");
    }

    #[test]
    fn exposure_saturates_to_white_at_the_core() {
        let mut l = Layer::filled(3, 1, 1.0, Color::BLACK);
        let mut b = LightBuf::new(3, 1);
        b.data[0..3].copy_from_slice(&[0.0, 0.2, 0.0]);
        b.data[4..7].copy_from_slice(&[0.05, 8.0, 0.1]);
        b.mark_full();
        expose(&mut l, &b, 1.0, 0.5);
        let dim = l.pixel(0, 0);
        let hot = l.pixel(1, 0);
        assert!(dim[0] < 0.01 && dim[1] > 0.3);
        assert!(hot[0] > 0.8 && hot[1] > 0.99 && hot[2] > 0.8, "{hot:?}");
        assert_eq!(l.pixel(2, 0), [0.0, 0.0, 0.0, 1.0]);
    }

    #[test]
    fn pyramid_scatter_matches_exact_gaussian_sum() {
        let (w, h) = (160, 160);
        let mut b_pyr = LightBuf::new(w, h);
        splat(&mut b_pyr, &[Prim::Dot { c: [80.0, 80.0], e: [200.0, 50.0, 10.0], sigma: 2.0 }]);
        let orig = b_pyr.data.clone();
        let sigmas = [2.4f32, 7.2, 18.0, 36.0];
        let weights = [0.55f32, 0.35, 0.22, 0.12];
        scatter(&mut b_pyr, &sigmas, &weights);

        let mut exact = orig.clone();
        for (&s, &wt) in sigmas.iter().zip(&weights) {
            let mut tmp = orig.clone();
            blur::gaussian_planes::<4>(&mut tmp, w, h, s, s, Edge::Transparent);
            for (d, v) in exact.iter_mut().zip(&tmp) {
                *d += wt * v;
            }
        }
        let peak = exact[(80 * w + 80) * 4];
        let max_err =
            b_pyr.data.iter().zip(&exact).map(|(a, b)| (a - b).abs()).fold(0.0f32, f32::max);
        assert!(max_err / peak < 0.005, "relative max err {} (abs {max_err} / peak {peak})", max_err / peak);
    }

    #[test]
    fn glow_halo_has_tight_core_plus_long_tail_not_single_gaussian() {
        let (w, h) = (256, 256);
        let mut b = LightBuf::new(w, h);
        splat(&mut b, &[Prim::Dot { c: [128.0, 128.0], e: [500.0, 0.0, 0.0], sigma: 1.5 }]);
        glow(&mut b, 40.0, 1.0);
        let at = |dx: usize| b.data[(128 * w + 128 + dx) * 4];
        let c0 = at(0);
        let c4 = at(4);
        let c32 = at(32);
        let c64 = at(64);
        // Fit a single Gaussian through c0 and c4: g(r) = c0 * exp(-r^2 / (2 s^2)).
        let s2 = -16.0 / (2.0 * (c4 / c0).ln());
        let single_at_32 = c0 * (-1024.0 / (2.0 * s2)).exp();
        // The multi-scale halo carries far more energy in its tail than a single Gaussian.
        assert!(c32 > single_at_32 * 5.0 && c64 > 0.001, "c0={c0} c4={c4} c32={c32} single32={single_at_32} c64={c64}");
    }
}
