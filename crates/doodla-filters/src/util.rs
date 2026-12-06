//! Helpers shared by the filters: per-pixel maps, argument parsing, edge sampling,
//! luminance, smooth steps and a few small numeric tools.

use doodla_core::blur::Edge;
use doodla_core::op::{Params, Value, to_color};
use doodla_core::{Color, Error, Layer, Result};

/// Rec. 709 luma weights, applied to encoded values for tone decisions.
pub const LUMA: [f32; 3] = [0.2126, 0.7152, 0.0722];

/// Luma of encoded straight RGB.
#[inline]
pub fn luma(c: [f32; 3]) -> f32 {
    LUMA[0] * c[0] + LUMA[1] * c[1] + LUMA[2] * c[2]
}

/// Cubic smooth step from `a` to `b`.
#[inline]
pub fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    if b <= a {
        return if x >= b { 1.0 } else { 0.0 };
    }
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Splits a premultiplied pixel into straight color and alpha.
#[inline]
pub fn unpremul(p: &[f32]) -> ([f32; 3], f32) {
    let a = p[3];
    if a > 0.0 && a != 1.0 {
        let inv = 1.0 / a;
        ([p[0] * inv, p[1] * inv, p[2] * inv], a)
    } else {
        ([p[0], p[1], p[2]], a)
    }
}

/// Applies `f` to the straight, encoded color of every visible pixel; alpha is kept.
/// `f` gets the pixel position too.
pub fn map_rgb_xy(layer: &mut Layer, f: impl Fn(usize, usize, [f32; 3]) -> [f32; 3] + Sync + Send) {
    let w = layer.width;
    doodla_core::par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
        let rows = band.len() / (w * 4);
        for r in 0..rows {
            let y = y0 + r;
            let row = &mut band[r * w * 4..(r + 1) * w * 4];
            for (x, p) in row.chunks_exact_mut(4).enumerate() {
                let a = p[3];
                if a == 1.0 {
                    let o = f(x, y, [p[0], p[1], p[2]]);
                    p[0] = o[0];
                    p[1] = o[1];
                    p[2] = o[2];
                } else if a > 0.0 {
                    let inv = 1.0 / a;
                    let o = f(x, y, [p[0] * inv, p[1] * inv, p[2] * inv]);
                    p[0] = o[0] * a;
                    p[1] = o[1] * a;
                    p[2] = o[2] * a;
                }
            }
        }
    });
}

/// Applies `f` to the straight, encoded color of every visible pixel; alpha is kept.
pub fn map_rgb(layer: &mut Layer, f: impl Fn([f32; 3]) -> [f32; 3] + Sync + Send) {
    doodla_core::par::chunks_mut(&mut layer.data, 4 * 4096, |_, chunk| {
        for p in chunk.chunks_exact_mut(4) {
            let a = p[3];
            if a == 1.0 {
                let o = f([p[0], p[1], p[2]]);
                p[0] = o[0];
                p[1] = o[1];
                p[2] = o[2];
            } else if a > 0.0 {
                let inv = 1.0 / a;
                let o = f([p[0] * inv, p[1] * inv, p[2] * inv]);
                p[0] = o[0] * a;
                p[1] = o[1] * a;
                p[2] = o[2] * a;
            }
        }
    });
}

/// Applies `f` to every premultiplied pixel with its position.
pub fn map_px(layer: &mut Layer, f: impl Fn(usize, usize, &mut [f32]) + Sync + Send) {
    let w = layer.width;
    doodla_core::par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
        let rows = band.len() / (w * 4);
        for r in 0..rows {
            let y = y0 + r;
            let row = &mut band[r * w * 4..(r + 1) * w * 4];
            for (x, p) in row.chunks_exact_mut(4).enumerate() {
                f(x, y, p);
            }
        }
    });
}

/// A 1D lookup table over `0..1` with linear interpolation and linear extension
/// outside the range (using the end slopes).
pub struct Lut1 {
    t: Vec<f32>,
}

impl Lut1 {
    /// Tabulates `f` with `n` intervals.
    pub fn new(n: usize, f: impl Fn(f32) -> f32) -> Self {
        Self { t: (0..=n).map(|i| f(i as f32 / n as f32)).collect() }
    }

    /// Looks up `x`.
    #[inline]
    pub fn get(&self, x: f32) -> f32 {
        let n = self.t.len() - 1;
        let f = x * n as f32;
        if !(f > 0.0) {
            let s = (self.t[1] - self.t[0]) * n as f32;
            return self.t[0] + s * x.min(0.0);
        }
        if f >= n as f32 {
            let s = (self.t[n] - self.t[n - 1]) * n as f32;
            return self.t[n] + s * (x - 1.0);
        }
        let i = f as usize;
        let fr = f - i as f32;
        self.t[i] + (self.t[i + 1] - self.t[i]) * fr
    }
}

/// Reads the `edges` parameter.
pub fn edge(p: &Params) -> Edge {
    Edge::from_name(p.s("edges")).unwrap_or_default()
}

/// A list of numbers from a list, tuple or array argument.
pub fn numbers(op: &str, name: &str, v: &Value) -> Result<Vec<f64>> {
    match v {
        Value::List(items) => items
            .iter()
            .map(|it| it.as_f64().ok_or_else(|| Error::type_(format!("{op}: {name} must hold numbers"))))
            .collect(),
        Value::Array(a) => Ok(a.data.iter().map(|&x| x as f64).collect()),
        Value::Points(p) => Ok(p.iter().flat_map(|q| [q[0], q[1]]).collect()),
        v => v
            .as_f64()
            .map(|x| vec![x])
            .ok_or_else(|| Error::type_(format!("{op}: {name} expects a list of numbers, got {}", v.type_name()))),
    }
}

/// Exactly `n` numbers, or `None` when the argument is unset.
pub fn triple(op: &str, name: &str, v: &Value, n: usize) -> Result<Option<Vec<f64>>> {
    if matches!(v, Value::None) {
        return Ok(None);
    }
    let x = numbers(op, name, v)?;
    if x.len() != n {
        return Err(Error::value(format!("{op}: {name} takes {n} numbers, got {}", x.len())));
    }
    Ok(Some(x))
}

/// A list of colors.
pub fn colors(op: &str, name: &str, v: &Value) -> Result<Vec<Color>> {
    match v {
        Value::List(items) => items
            .iter()
            .map(|it| to_color(it).map_err(|e| Error::new(e.kind, format!("{op}: {name}: {}", e.message))))
            .collect(),
        Value::Array(a) if a.shape.len() == 2 && (3..=4).contains(&a.shape[1]) => Ok(a
            .data
            .chunks_exact(a.shape[1])
            .map(|c| {
                let k = if c.iter().any(|&v| v > 1.0) { 1.0 / 255.0 } else { 1.0 };
                Color::rgba(c[0] * k, c[1] * k, c[2] * k, if c.len() == 4 { c[3] * k } else { 1.0 })
            })
            .collect()),
        Value::None => Ok(Vec::new()),
        v => Err(Error::type_(format!("{op}: {name} expects a list of colors, got {}", v.type_name()))),
    }
}

/// `(x, y)` points from a list of pairs, a flat list or an `(n, 2)` array.
pub fn points(op: &str, name: &str, v: &Value) -> Result<Vec<[f64; 2]>> {
    match v {
        Value::Points(p) => Ok(p.clone()),
        Value::None => Ok(Vec::new()),
        Value::List(items) if items.iter().all(|i| matches!(i, Value::List(_))) => items
            .iter()
            .map(|i| {
                let n = numbers(op, name, i)?;
                if n.len() != 2 {
                    return Err(Error::value(format!("{op}: {name} must be a list of (x, y) pairs")));
                }
                Ok([n[0], n[1]])
            })
            .collect(),
        v => {
            let n = numbers(op, name, v)?;
            if n.len() % 2 != 0 {
                return Err(Error::value(format!("{op}: {name} must be a list of (x, y) pairs")));
            }
            Ok(n.chunks_exact(2).map(|c| [c[0], c[1]]).collect())
        }
    }
}

/// Bilinear sample of an interleaved RGBA buffer at continuous pixel coordinates
/// (pixel centers at integer + 0.5), following the edge rule.
#[inline]
pub fn sample4(src: &[f32], w: usize, h: usize, x: f32, y: f32, edge: Edge) -> [f32; 4] {
    let fx = x - 0.5;
    let fy = y - 0.5;
    let x0 = fx.floor();
    let y0 = fy.floor();
    let tx = fx - x0;
    let ty = fy - y0;
    let (ix, iy) = (x0 as isize, y0 as isize);
    let px = |i: isize, j: isize| -> [f32; 4] {
        match (idx(i, w, edge), idx(j, h, edge)) {
            (Some(i), Some(j)) => {
                let k = (j * w + i) * 4;
                [src[k], src[k + 1], src[k + 2], src[k + 3]]
            }
            _ => [0.0; 4],
        }
    };
    let (a, b, c, d) = (px(ix, iy), px(ix + 1, iy), px(ix, iy + 1), px(ix + 1, iy + 1));
    let mut o = [0.0f32; 4];
    for k in 0..4 {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bot = c[k] + (d[k] - c[k]) * tx;
        o[k] = top + (bot - top) * ty;
    }
    o
}

/// An index under an edge rule, or `None` beyond a transparent edge.
#[inline]
pub fn idx(i: isize, n: usize, edge: Edge) -> Option<usize> {
    if i >= 0 && (i as usize) < n {
        return Some(i as usize);
    }
    match edge {
        Edge::Transparent => None,
        Edge::Extend => Some(i.clamp(0, n as isize - 1) as usize),
        Edge::Wrap => Some(i.rem_euclid(n as isize) as usize),
    }
}

/// Runs `f` on the layer's data in linear light when `linear` is set.
pub fn in_linear(layer: &mut Layer, linear: bool, f: impl FnOnce(&mut Layer)) {
    if linear {
        to_linear_premul(&mut layer.data);
    }
    f(layer);
    if linear {
        to_srgb_premul(&mut layer.data);
    }
}

/// Converts premultiplied sRGB-encoded RGBA in place to premultiplied linear light,
/// preserving zero-alpha additive light just like `doodla_core::color::to_linear_premul`.
pub fn to_linear_premul(data: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2_fma() {
        doodla_core::par::chunks_mut(data, 4 * 4096, |_, ch| unsafe {
            to_linear_premul_avx2(ch);
        });
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::has_neon() {
        doodla_core::par::chunks_mut(data, 4 * 4096, |_, ch| unsafe {
            to_linear_premul_neon(ch);
        });
        return;
    }
    doodla_core::color::to_linear_premul(data);
}

/// Converts premultiplied linear-light RGBA in place back to premultiplied sRGB-encoded.
pub fn to_srgb_premul(data: &mut [f32]) {
    #[cfg(target_arch = "x86_64")]
    if crate::simd::has_avx2_fma() {
        doodla_core::par::chunks_mut(data, 4 * 4096, |_, ch| unsafe {
            to_srgb_premul_avx2(ch);
        });
        return;
    }
    #[cfg(target_arch = "aarch64")]
    if crate::simd::has_neon() {
        doodla_core::par::chunks_mut(data, 4 * 4096, |_, ch| unsafe {
            to_srgb_premul_neon(ch);
        });
        return;
    }
    doodla_core::color::to_srgb_premul(data);
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn to_linear_premul_avx2(chunk: &mut [f32]) {
    use crate::simd::avx2::{load_rgba8, srgb_to_linear8, store_rgba8};
    use std::arch::x86_64::*;

    unsafe {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let n = chunk.len() / 4;
        let ptr = chunk.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let p = ptr.add(i * 4);
            let (r, g, b, a) = load_rgba8(p);
            let unpre = _mm256_and_ps(_mm256_cmp_ps(a, zero, _CMP_GT_OQ), _mm256_cmp_ps(a, one, _CMP_NEQ_OQ));
            if _mm256_movemask_ps(unpre) == 0 {
                store_rgba8(p, srgb_to_linear8(r), srgb_to_linear8(g), srgb_to_linear8(b), a);
            } else {
                let scale = _mm256_blendv_ps(one, _mm256_div_ps(one, _mm256_blendv_ps(one, a, unpre)), unpre);
                let mul = _mm256_blendv_ps(one, a, unpre);
                let or = _mm256_mul_ps(srgb_to_linear8(_mm256_mul_ps(r, scale)), mul);
                let og = _mm256_mul_ps(srgb_to_linear8(_mm256_mul_ps(g, scale)), mul);
                let ob = _mm256_mul_ps(srgb_to_linear8(_mm256_mul_ps(b, scale)), mul);
                store_rgba8(p, or, og, ob, a);
            }
            i += 8;
        }
        if i < n {
            doodla_core::color::to_linear_premul(&mut chunk[i * 4..]);
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
unsafe fn to_srgb_premul_avx2(chunk: &mut [f32]) {
    use crate::simd::avx2::{linear_to_srgb8, load_rgba8, store_rgba8};
    use std::arch::x86_64::*;

    unsafe {
        let zero = _mm256_setzero_ps();
        let one = _mm256_set1_ps(1.0);
        let n = chunk.len() / 4;
        let ptr = chunk.as_mut_ptr();
        let mut i = 0usize;
        while i + 8 <= n {
            let p = ptr.add(i * 4);
            let (r, g, b, a) = load_rgba8(p);
            let unpre = _mm256_and_ps(_mm256_cmp_ps(a, zero, _CMP_GT_OQ), _mm256_cmp_ps(a, one, _CMP_NEQ_OQ));
            if _mm256_movemask_ps(unpre) == 0 {
                store_rgba8(p, linear_to_srgb8(r), linear_to_srgb8(g), linear_to_srgb8(b), a);
            } else {
                let scale = _mm256_blendv_ps(one, _mm256_div_ps(one, _mm256_blendv_ps(one, a, unpre)), unpre);
                let mul = _mm256_blendv_ps(one, a, unpre);
                let or = _mm256_mul_ps(linear_to_srgb8(_mm256_mul_ps(r, scale)), mul);
                let og = _mm256_mul_ps(linear_to_srgb8(_mm256_mul_ps(g, scale)), mul);
                let ob = _mm256_mul_ps(linear_to_srgb8(_mm256_mul_ps(b, scale)), mul);
                store_rgba8(p, or, og, ob, a);
            }
            i += 8;
        }
        if i < n {
            doodla_core::color::to_srgb_premul(&mut chunk[i * 4..]);
        }
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn to_linear_premul_neon(chunk: &mut [f32]) {
    use crate::simd::neon::{load_rgba4, srgb_to_linear4, store_rgba4};
    use std::arch::aarch64::*;

    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let n = chunk.len() / 4;
    let ptr = chunk.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let p = unsafe { ptr.add(i * 4) };
        let (r, g, b, a) = unsafe { load_rgba4(p) };
        let unpre = vandq_u32(vcgtq_f32(a, zero), vmvnq_u32(vceqq_f32(a, one)));
        if vmaxvq_u32(unpre) == 0 {
            unsafe { store_rgba4(p, srgb_to_linear4(r), srgb_to_linear4(g), srgb_to_linear4(b), a) };
        } else {
            let scale = vbslq_f32(unpre, vdivq_f32(one, vbslq_f32(unpre, a, one)), one);
            let mul = vbslq_f32(unpre, a, one);
            let or = vmulq_f32(unsafe { srgb_to_linear4(vmulq_f32(r, scale)) }, mul);
            let og = vmulq_f32(unsafe { srgb_to_linear4(vmulq_f32(g, scale)) }, mul);
            let ob = vmulq_f32(unsafe { srgb_to_linear4(vmulq_f32(b, scale)) }, mul);
            unsafe { store_rgba4(p, or, og, ob, a) };
        }
        i += 4;
    }
    if i < n {
        doodla_core::color::to_linear_premul(&mut chunk[i * 4..]);
    }
}

#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
unsafe fn to_srgb_premul_neon(chunk: &mut [f32]) {
    use crate::simd::neon::{linear_to_srgb4, load_rgba4, store_rgba4};
    use std::arch::aarch64::*;

    let zero = vdupq_n_f32(0.0);
    let one = vdupq_n_f32(1.0);
    let n = chunk.len() / 4;
    let ptr = chunk.as_mut_ptr();
    let mut i = 0usize;
    while i + 4 <= n {
        let p = unsafe { ptr.add(i * 4) };
        let (r, g, b, a) = unsafe { load_rgba4(p) };
        let unpre = vandq_u32(vcgtq_f32(a, zero), vmvnq_u32(vceqq_f32(a, one)));
        if vmaxvq_u32(unpre) == 0 {
            unsafe { store_rgba4(p, linear_to_srgb4(r), linear_to_srgb4(g), linear_to_srgb4(b), a) };
        } else {
            let scale = vbslq_f32(unpre, vdivq_f32(one, vbslq_f32(unpre, a, one)), one);
            let mul = vbslq_f32(unpre, a, one);
            let or = vmulq_f32(unsafe { linear_to_srgb4(vmulq_f32(r, scale)) }, mul);
            let og = vmulq_f32(unsafe { linear_to_srgb4(vmulq_f32(g, scale)) }, mul);
            let ob = vmulq_f32(unsafe { linear_to_srgb4(vmulq_f32(b, scale)) }, mul);
            unsafe { store_rgba4(p, or, og, ob, a) };
        }
        i += 4;
    }
    if i < n {
        doodla_core::color::to_srgb_premul(&mut chunk[i * 4..]);
    }
}

/// Weight of a hue (degrees) inside a band centered on `center` with full weight
/// within `inner` degrees and falling to zero at `outer` degrees.
#[inline]
pub fn hue_band(h: f32, center: f32, inner: f32, outer: f32) -> f32 {
    let d = ((h - center + 540.0).rem_euclid(360.0) - 180.0).abs();
    1.0 - smoothstep(inner, outer.max(inner + 1e-3), d)
}

/// HSV-style hue (degrees), saturation (max - min) and max of encoded RGB.
#[inline]
pub fn hue_sat(c: [f32; 3]) -> (f32, f32) {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    let d = max - min;
    if d <= 1e-6 {
        return (0.0, 0.0);
    }
    let h = if max == c[0] {
        ((c[1] - c[2]) / d).rem_euclid(6.0)
    } else if max == c[1] {
        (c[2] - c[0]) / d + 2.0
    } else {
        (c[0] - c[1]) / d + 4.0
    };
    (h * 60.0, d)
}

/// The six hue families by name, with their HSV hue centers in degrees.
pub const HUES: [(&str, f32); 6] =
    [("reds", 0.0), ("yellows", 60.0), ("greens", 120.0), ("cyans", 180.0), ("blues", 240.0), ("magentas", 300.0)];

/// Weight of each of the six hue families for a color (they sum to the pixel's
/// saturation, so gray pixels belong to none).
#[inline]
pub fn hue_weights(c: [f32; 3]) -> [f32; 6] {
    let (h, s) = hue_sat(c);
    let mut w = [0.0f32; 6];
    if s <= 0.0 {
        return w;
    }
    let f = h / 60.0;
    let i = f.floor() as usize % 6;
    let t = f - f.floor();
    // Smooth partition of unity between neighboring families.
    let t = t * t * (3.0 - 2.0 * t);
    w[i] = (1.0 - t) * s;
    w[(i + 1) % 6] = t * s;
    w
}

/// Largest blur radius a Field may ask for, in document units: the same limit the
/// scalar radius has in the schema.
pub const MAX_RADIUS: f64 = 1.0e5;

/// Makes per-pixel radii safe to use: anything that is not a positive number becomes
/// zero, and values past [`MAX_RADIUS`] (in pixels at `density`) are clamped, as the
/// schema already does for a single number.
pub fn sanitize_radii(r: &mut [f32], density: f64) {
    let max = (MAX_RADIUS * density).min(f32::MAX as f64) as f32;
    for v in r.iter_mut() {
        *v = if *v > 0.0 { v.min(max) } else { 0.0 };
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn lut_extends_linearly() {
        let l = Lut1::new(256, |x| 2.0 * x);
        assert!((l.get(0.5) - 1.0).abs() < 1e-6);
        assert!((l.get(1.5) - 3.0).abs() < 1e-4);
        assert!((l.get(-0.5) + 1.0).abs() < 1e-4);
    }

    #[test]
    fn hue_weights_partition() {
        let w = hue_weights([1.0, 0.0, 0.0]);
        assert!((w[0] - 1.0).abs() < 1e-6);
        let w = hue_weights([1.0, 1.0, 0.0]);
        assert!((w[1] - 1.0).abs() < 1e-6);
        let w = hue_weights([0.5, 0.5, 0.5]);
        assert_eq!(w.iter().sum::<f32>(), 0.0);
    }
}
