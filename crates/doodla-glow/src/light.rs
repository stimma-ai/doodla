//! The light buffer every emitter in this family draws into.
//!
//! Emitters deposit energy (linear RGB) with soft spots: a segment is a spot swept
//! along a line, a dot is a spot held still. Energy adds, so overlapping passes
//! brighten. The buffer is then spread by glass and lens scatter at several scales
//! and exposed onto the layer: light adds to what is there in linear light, and very
//! bright light runs toward white while its halo keeps its color.

use doodla_core::blur::{self, Edge};
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::{Color, Layer, par};

const BAND: usize = 16;
const INV_SQRT_2PI: f32 = 0.398_942_3;
const SQRT_2PI: f32 = 2.506_628_3;

/// Linear-light RGB energy, three floats per pixel, on a layer's pixel grid.
#[derive(Clone, Debug)]
pub struct LightBuf {
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
    /// `r, g, b` per pixel, row-major.
    pub data: Vec<f32>,
}

impl LightBuf {
    /// A dark buffer of `w` by `h` pixels.
    pub fn new(w: usize, h: usize) -> Self {
        Self { w, h, data: vec![0.0; w * h * 3] }
    }

    /// A dark buffer on `layer`'s grid.
    pub fn like(layer: &Layer) -> Self {
        Self::new(layer.width, layer.height)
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
    for (i, p) in prims.iter().enumerate() {
        if p.energy() <= 0.0 {
            continue;
        }
        let (x0, y0, x1, y1) = p.bounds();
        if x1 < 0.0 || y1 < 0.0 || x0 > w as f32 || y0 > h as f32 || !(x0.is_finite() && y1.is_finite()) {
            continue;
        }
        let b0 = (y0.max(0.0) as usize) / BAND;
        let b1 = ((y1.min(h as f32 - 1.0)).max(0.0) as usize) / BAND;
        for b in buckets.iter_mut().take(b1.min(nb - 1) + 1).skip(b0) {
            b.push(i as u32);
        }
    }
    par::bands_mut(&mut buf.data, w * 3, BAND, |y0, band| {
        let rows = band.len() / (w * 3);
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
        // No length, no energy.
        return;
    }
    let (ux, uy) = (dx / len, dy / len);
    let r = 4.0 * sigma;
    let inv2s2 = 0.5 / (sigma * sigma);
    let norm = INV_SQRT_2PI / sigma;
    let inv_s = 1.0 / sigma;
    let dc = [cb[0] - ca[0], cb[1] - ca[1], cb[2] - ca[2]];
    for j in 0..rows {
        let py = (y0 + j) as f32 + 0.5;
        // The x-range of the swept spot on this row.
        let (xa, xb) = if dy.abs() < 1e-6 {
            if (py - a[1]).abs() > r {
                continue;
            }
            (a[0].min(b[0]) - r, a[0].max(b[0]) + r)
        } else {
            let t0 = ((py - r - a[1]) / dy).clamp(0.0, 1.0);
            let t1 = ((py + r - a[1]) / dy).clamp(0.0, 1.0);
            // Any pixel within r of the segment has its nearest point in this t-range.
            let (x0, x1) = (a[0] + dx * t0, a[0] + dx * t1);
            (x0.min(x1) - r, x0.max(x1) + r)
        };
        let xs = xa.floor().max(0.0) as usize;
        let xe = (xb.ceil().max(0.0) as usize).min(w);
        if xs >= xe {
            continue;
        }
        let row = &mut band[j * w * 3..(j + 1) * w * 3];
        let ry = py - a[1];
        for x in xs..xe {
            let rx = x as f32 + 0.5 - a[0];
            let s = rx * ux + ry * uy;
            let d = rx * uy - ry * ux;
            let d2 = d * d;
            if d2 > r * r {
                continue;
            }
            let lo = -s * inv_s;
            let hi = (len - s) * inv_s;
            if hi < -4.0 || lo > 4.0 {
                continue;
            }
            let along = if lo < -4.0 && hi > 4.0 { 1.0 } else { phi(hi) - phi(lo) };
            let k = (-d2 * inv2s2).exp() * norm * along;
            let u = (s / len).clamp(0.0, 1.0);
            let o = &mut row[x * 3..x * 3 + 3];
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
    let inv2s2 = 0.5 / (sigma * sigma);
    let norm = 1.0 / (std::f32::consts::TAU * sigma * sigma);
    let xs = (c[0] - r).floor().max(0.0) as usize;
    let xe = ((c[0] + r).ceil().max(0.0) as usize).min(w);
    for j in 0..rows {
        let py = (y0 + j) as f32 + 0.5 - c[1];
        if py.abs() > r {
            continue;
        }
        let row = &mut band[j * w * 3..(j + 1) * w * 3];
        for x in xs..xe {
            let px = x as f32 + 0.5 - c[0];
            let d2 = px * px + py * py;
            if d2 > r * r {
                continue;
            }
            let k = (-d2 * inv2s2).exp() * norm;
            let o = &mut row[x * 3..x * 3 + 3];
            o[0] += k * e[0];
            o[1] += k * e[1];
            o[2] += k * e[2];
        }
    }
}

/// Adds scattered copies of the buffer to itself: `weights[i]` of the light spread
/// by a Gaussian of deviation `sigmas[i]` pixels. Glass, lens and eye scatter at
/// several scales at once, so a glow is a sum of a few, not one blur.
pub fn scatter(buf: &mut LightBuf, sigmas: &[f32], weights: &[f32]) {
    let (w, h) = (buf.w, buf.h);
    let mut order: Vec<(f32, f32)> =
        sigmas.iter().zip(weights).filter(|(s, wt)| **s > 0.0 && **wt > 0.0).map(|(s, wt)| (*s, *wt)).collect();
    if order.is_empty() || w == 0 || h == 0 {
        return;
    }
    order.sort_by(|a, b| a.0.total_cmp(&b.0));
    // Each scale blurs the previous one a little more, so the cost of a wide
    // scale is the cost of the extra spread only.
    let mut acc = vec![0.0f32; buf.data.len()];
    let mut cur = buf.data.clone();
    let mut done = 0.0f32;
    for (s, wt) in order {
        let extra = (s * s - done * done).max(0.0).sqrt();
        if extra > 0.0 {
            blur::gaussian_planes::<3>(&mut cur, w, h, extra, extra, Edge::Transparent);
        }
        done = s;
        par::chunks_mut(&mut acc, 3 * 4096, |ci, chunk| {
            let base = ci * 3 * 4096;
            for (i, v) in chunk.iter_mut().enumerate() {
                *v += wt * cur[base + i];
            }
        });
    }
    par::chunks_mut(&mut buf.data, 3 * 4096, |ci, chunk| {
        let base = ci * 3 * 4096;
        for (i, v) in chunk.iter_mut().enumerate() {
            *v += acc[base + i];
        }
    });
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

/// Exposes the light onto the layer in linear light. Each channel adds as exposure
/// does (`1 - (1 - under) * exp(-light)`), so light never clips hard; light above
/// a threshold in any channel also spills into the others by `whiten`, so hot cores turn
/// white while dim halos keep their color. Transparent pixels gain alpha where the
/// light is.
pub fn expose(layer: &mut Layer, buf: &LightBuf, exposure: f32, whiten: f32) {
    let w = layer.width;
    debug_assert_eq!(w, buf.w);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let src = &buf.data[y * w * 3..(y + 1) * w * 3];
        for x in 0..w {
            let l = &src[x * 3..x * 3 + 3];
            let mut c = [l[0] * exposure, l[1] * exposure, l[2] * exposure];
            let m = c[0].max(c[1]).max(c[2]);
            if m <= 1e-6 {
                continue;
            }
            if whiten > 0.0 && m > 0.6 {
                // Overexposed light bleeds into the other channels, green most, as film
                // and sensors do: red runs through orange and yellow to white, blue
                // through pale blue.
                let hot = (m - 0.6) * whiten;
                c[0] += hot * 0.85;
                c[1] += hot;
                c[2] += hot * 0.7;
            }
            let p = &mut row[x * 4..x * 4 + 4];
            let a = p[3].clamp(0.0, 1.0);
            let mut under = [0.0f32; 3];
            if a > 0.0 {
                for k in 0..3 {
                    under[k] = srgb_to_linear_fast((p[k] / a).clamp(0.0, 1.0)) * a;
                }
            }
            let cm = c[0].max(c[1]).max(c[2]);
            let na = 1.0 - (1.0 - a) * (-cm).exp();
            for k in 0..3 {
                let v = 1.0 - (1.0 - under[k]) * (-c[k]).exp();
                // Back to straight sRGB, then premultiply by the new alpha.
                let s = if na > 0.0 { linear_to_srgb_fast((v / na).clamp(0.0, 1.0)) } else { 0.0 };
                p[k] = s * na;
            }
            p[3] = na;
        }
    });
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
        let total: f32 = b.data.iter().step_by(3).sum();
        assert!((total - 120.0).abs() < 0.5, "total {total}");
        // Core height is energy per length over sqrt(2 pi) sigma.
        let core = b.data[(50 * 200 + 100) * 3];
        assert!((core - INV_SQRT_2PI / 2.0).abs() < 0.02, "core {core}");
    }

    #[test]
    fn a_diagonal_segment_is_whole() {
        let mut b = LightBuf::new(100, 100);
        let p = Prim::Seg { a: [10.0, 15.0], b: [85.0, 90.0], ca: [1.0; 3], cb: [1.0; 3], sigma: 1.5 };
        splat(&mut b, &[p]);
        let total: f32 = b.data.iter().step_by(3).sum();
        let len = (75.0f32 * 75.0 * 2.0).sqrt();
        assert!((total - len).abs() < 0.5, "total {total} vs {len}");
    }

    #[test]
    fn a_dot_deposits_its_energy() {
        let mut b = LightBuf::new(64, 64);
        splat(&mut b, &[Prim::Dot { c: [32.0, 30.0], e: [5.0, 0.0, 0.0], sigma: 3.0 }]);
        let total: f32 = b.data.iter().step_by(3).sum();
        assert!((total - 5.0).abs() < 0.05, "total {total}");
    }

    #[test]
    fn exposure_saturates_to_white_at_the_core() {
        let mut l = Layer::filled(3, 1, 1.0, Color::BLACK);
        let mut b = LightBuf::new(3, 1);
        b.data[..3].copy_from_slice(&[0.0, 0.2, 0.0]);
        b.data[3..6].copy_from_slice(&[0.05, 8.0, 0.1]);
        expose(&mut l, &b, 1.0, 0.5);
        let dim = l.pixel(0, 0);
        let hot = l.pixel(1, 0);
        assert!(dim[0] < 0.01 && dim[1] > 0.3);
        assert!(hot[0] > 0.8 && hot[1] > 0.99 && hot[2] > 0.8, "{hot:?}");
        assert_eq!(l.pixel(2, 0), [0.0, 0.0, 0.0, 1.0]);
    }
}
