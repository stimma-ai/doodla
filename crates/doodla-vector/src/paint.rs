//! What fills and strokes are painted with: solid colors, gradients and image
//! patterns, composited with a blend mode, an opacity and an optional clip mask.

use doodla_core::blend::composite_pixel;
use doodla_core::color::{Color, linear_to_oklab, linear_to_srgb, oklab_to_linear, srgb_to_linear};
use doodla_core::{BlendMode, Layer};
use kurbo::{Affine, Point};
use std::sync::Arc;

/// How a painted pixel combines with what is already there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Compose {
    /// Composite with a blend mode (source over).
    #[default]
    Over,
    /// Replace the backdrop wherever the shape covers it (p5 `REPLACE`).
    Replace,
    /// Remove the backdrop by the painted alpha (p5 `erase()` and `REMOVE`).
    Erase,
}

/// Where a gradient's colors repeat beyond its ends.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Spread {
    /// The end colors extend forever.
    #[default]
    Pad,
    /// The gradient repeats.
    Repeat,
    /// The gradient repeats, mirrored every other time.
    Reflect,
}

impl Spread {
    /// Parses `"pad"`, `"repeat"` or `"reflect"`.
    pub fn parse(s: &str) -> Option<Spread> {
        match s {
            "pad" => Some(Spread::Pad),
            "repeat" => Some(Spread::Repeat),
            "reflect" | "mirror" => Some(Spread::Reflect),
            _ => None,
        }
    }

    #[inline]
    fn apply(self, t: f32) -> f32 {
        match self {
            Spread::Pad => t.clamp(0.0, 1.0),
            Spread::Repeat => t - t.floor(),
            Spread::Reflect => {
                let m = t.rem_euclid(2.0);
                if m > 1.0 { 2.0 - m } else { m }
            }
        }
    }
}

/// The color space gradient stops are mixed in.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum MixSpace {
    /// Perceptually even (the default).
    #[default]
    Oklab,
    /// OKLab lightness and chroma with hue taken the short way around.
    Oklch,
    /// Plain sRGB-encoded values (what browsers and p5's `lerpColor` do).
    Srgb,
    /// Linear light (physically correct mixing of light).
    Linear,
}

impl MixSpace {
    /// Parses `"oklab"`, `"oklch"`, `"srgb"` or `"linear"`.
    pub fn parse(s: &str) -> Option<MixSpace> {
        match s.to_ascii_lowercase().as_str() {
            "oklab" => Some(MixSpace::Oklab),
            "oklch" => Some(MixSpace::Oklch),
            "srgb" | "rgb" => Some(MixSpace::Srgb),
            "linear" | "linear_rgb" | "linear-rgb" => Some(MixSpace::Linear),
            _ => None,
        }
    }
}

/// The shape of a gradient, in the coordinates of the shape it fills.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum GradientShape {
    /// Colors run from `p0` (t = 0) to `p1` (t = 1).
    Linear {
        /// Start.
        p0: Point,
        /// End.
        p1: Point,
    },
    /// Colors run outward from `focal` (t = 0, usually the center) to the circle
    /// `center`, `radius` (t = 1). `inner` is the radius where t = 0 starts.
    Radial {
        /// Center of the outer circle.
        center: Point,
        /// Outer radius.
        radius: f64,
        /// Where t = 0 sits; equal to `center` for a plain radial gradient.
        focal: Point,
        /// Radius of the t = 0 circle around `focal`.
        inner: f64,
    },
    /// Colors run around `center`, starting at angle `start` (radians, clockwise on
    /// screen from the +x axis), once per turn.
    Conic {
        /// Center.
        center: Point,
        /// Starting angle.
        start: f64,
    },
}

/// Gradient stops are baked into a table of this many entries.
const LUT: usize = 1024;

/// A gradient: a shape, color stops and how they mix.
#[derive(Clone, Debug)]
pub struct Gradient {
    /// Geometry.
    pub shape: GradientShape,
    /// `(offset 0..1, color)` pairs, sorted by offset.
    pub stops: Vec<(f32, Color)>,
    /// Mixing space.
    pub space: MixSpace,
    /// Behavior past the ends.
    pub spread: Spread,
    lut: Vec<[f32; 4]>,
}

impl Gradient {
    /// Builds a gradient. Stops are sorted; an empty list paints transparent.
    pub fn new(shape: GradientShape, mut stops: Vec<(f32, Color)>, space: MixSpace, spread: Spread) -> Self {
        stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        let lut = bake(&stops, space);
        Self { shape, stops, space, spread, lut }
    }

    /// The premultiplied color at parameter `t` (after spread).
    #[inline]
    pub fn at(&self, t: f32) -> [f32; 4] {
        let t = self.spread.apply(if t.is_finite() { t } else { 0.0 });
        let f = t * (LUT - 1) as f32;
        let i = (f as usize).min(LUT - 2);
        let fr = f - i as f32;
        let a = &self.lut[i];
        let b = &self.lut[i + 1];
        [a[0] + (b[0] - a[0]) * fr, a[1] + (b[1] - a[1]) * fr, a[2] + (b[2] - a[2]) * fr, a[3] + (b[3] - a[3]) * fr]
    }
}

/// Mixes two straight-alpha colors at `t` in `space`. Alpha mixes linearly and colors
/// mix premultiplied, so a fade to transparent keeps its hue.
pub fn mix(a: Color, b: Color, t: f32, space: MixSpace) -> Color {
    let alpha = a.a + (b.a - a.a) * t;
    if alpha <= 0.0 {
        return Color::TRANSPARENT;
    }
    let (wa, wb) = (a.a * (1.0 - t) / alpha, b.a * t / alpha);
    let lerp3 = |x: [f32; 3], y: [f32; 3]| [x[0] * wa + y[0] * wb, x[1] * wa + y[1] * wb, x[2] * wa + y[2] * wb];
    match space {
        MixSpace::Srgb => {
            let c = lerp3([a.r, a.g, a.b], [b.r, b.g, b.b]);
            Color::rgba(c[0], c[1], c[2], alpha)
        }
        MixSpace::Linear => {
            let la = [srgb_to_linear(a.r), srgb_to_linear(a.g), srgb_to_linear(a.b)];
            let lb = [srgb_to_linear(b.r), srgb_to_linear(b.g), srgb_to_linear(b.b)];
            let c = lerp3(la, lb);
            Color::rgba(linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2]), alpha)
        }
        MixSpace::Oklab => {
            let (oa, ob) = (a.to_oklab(), b.to_oklab());
            let c = lerp3([oa.l, oa.a, oa.b], [ob.l, ob.a, ob.b]);
            Color::from_oklab(doodla_core::color::Oklab { l: c[0], a: c[1], b: c[2] }, alpha)
        }
        MixSpace::Oklch => {
            let (oa, ob) = (a.to_oklch(), b.to_oklch());
            let mut dh = ob.h - oa.h;
            if dh > 180.0 {
                dh -= 360.0;
            } else if dh < -180.0 {
                dh += 360.0;
            }
            // Gray ends take the other end's hue so they do not swing through a rainbow.
            let (ha, hb) = if oa.c < 1e-4 {
                (ob.h, ob.h)
            } else if ob.c < 1e-4 {
                (oa.h, oa.h)
            } else {
                (oa.h, oa.h + dh)
            };
            let h = ha + (hb - ha) * (b.a * t / alpha / (wa + wb).max(1e-6));
            Color::from_oklch(
                doodla_core::color::Oklch {
                    l: oa.l * wa + ob.l * wb,
                    c: oa.c * wa + ob.c * wb,
                    h: h.rem_euclid(360.0),
                },
                alpha,
            )
        }
    }
}

fn bake(stops: &[(f32, Color)], space: MixSpace) -> Vec<[f32; 4]> {
    let mut lut = vec![[0.0f32; 4]; LUT];
    if stops.is_empty() {
        return lut;
    }
    // Precompute stop coordinates once for the perceptual spaces.
    let lab: Vec<[f32; 3]> = stops
        .iter()
        .map(|(_, c)| {
            let o = linear_to_oklab(srgb_to_linear(c.r), srgb_to_linear(c.g), srgb_to_linear(c.b));
            [o.l, o.a, o.b]
        })
        .collect();
    let mut k = 0;
    for (i, out) in lut.iter_mut().enumerate() {
        let t = i as f32 / (LUT - 1) as f32;
        while k + 1 < stops.len() && stops[k + 1].0 < t {
            k += 1;
        }
        let c = if t <= stops[0].0 {
            stops[0].1
        } else if t >= stops[stops.len() - 1].0 {
            stops[stops.len() - 1].1
        } else {
            let (t0, a) = stops[k];
            let (t1, b) = stops[k + 1];
            let u = if t1 > t0 { (t - t0) / (t1 - t0) } else { 1.0 };
            if space == MixSpace::Oklab {
                let alpha = a.a + (b.a - a.a) * u;
                if alpha <= 0.0 {
                    Color::TRANSPARENT
                } else {
                    let (wa, wb) = (a.a * (1.0 - u) / alpha, b.a * u / alpha);
                    let (la, lb) = (lab[k], lab[k + 1]);
                    let o = doodla_core::color::Oklab {
                        l: la[0] * wa + lb[0] * wb,
                        a: la[1] * wa + lb[1] * wb,
                        b: la[2] * wa + lb[2] * wb,
                    };
                    let [r, g, bb] = oklab_to_linear(o);
                    Color::rgba(linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(bb), alpha)
                }
            } else {
                mix(a, b, u, space)
            }
        };
        *out = c.premultiplied();
    }
    lut
}

/// An image used as paint, placed by `transform` (shape coordinates to image pixels).
#[derive(Clone, Debug)]
pub struct Pattern {
    /// The image (premultiplied). For drawing at a reduced size it should already be
    /// filtered down near the target scale; sampling is bilinear.
    pub image: Arc<Layer>,
    /// Shape coordinates to image pixel coordinates.
    pub transform: Affine,
    /// Tile the image; otherwise samples past its edge repeat the edge pixels (the
    /// shape's own outline limits where it is painted).
    pub repeat: bool,
    /// How samples between pixels are interpolated.
    pub filter: Filter,
    /// Multiplies every sample (p5 `tint`), straight alpha.
    pub tint: Option<Color>,
}

/// Interpolation between image pixels.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Filter {
    /// The nearest pixel (p5 `noSmooth`).
    Nearest,
    /// Linear between the four nearest pixels.
    Bilinear,
    /// Catmull-Rom over the sixteen nearest pixels: sharp when enlarging.
    #[default]
    Bicubic,
}

/// The color source of a paint.
#[derive(Clone, Debug)]
pub enum Source {
    /// One color, straight alpha.
    Solid(Color),
    /// A gradient.
    Gradient(Arc<Gradient>),
    /// An image.
    Pattern(Arc<Pattern>),
}

/// A complete paint: source, blending, opacity and clip.
#[derive(Clone, Debug)]
pub struct Paint {
    /// Color source.
    pub source: Source,
    /// Blend mode for [`Compose::Over`].
    pub blend: BlendMode,
    /// How the paint combines with the layer.
    pub compose: Compose,
    /// Overall opacity, 0..1.
    pub opacity: f32,
    /// Optional coverage mask on the target layer's pixel grid (row-major, one value
    /// per pixel, 0..1). Painting is limited to it.
    pub clip: Option<Arc<Vec<f32>>>,
}

impl Paint {
    /// A plain solid paint.
    pub fn solid(color: Color) -> Self {
        Self {
            source: Source::Solid(color),
            blend: BlendMode::Normal,
            compose: Compose::Over,
            opacity: 1.0,
            clip: None,
        }
    }

    /// The same paint with a different source.
    pub fn with_source(&self, source: Source) -> Self {
        Self { source, ..self.clone() }
    }
}

impl From<Color> for Paint {
    fn from(c: Color) -> Self {
        Paint::solid(c)
    }
}

/// A paint ready to shade pixels: shape-to-pixel mapping resolved.
pub(crate) struct Shader<'a> {
    paint: &'a Paint,
    solid: [f32; 4],
    /// Pixel to shape coordinates.
    inv: Affine,
    width: usize,
}

impl<'a> Shader<'a> {
    /// `to_pixels` maps the shape's coordinates to layer pixels.
    pub(crate) fn new(paint: &'a Paint, to_pixels: Affine, width: usize) -> Self {
        let solid = match &paint.source {
            Source::Solid(c) => c.premultiplied(),
            _ => [0.0; 4],
        };
        let inv = if to_pixels.determinant().abs() > 1e-300 { to_pixels.inverse() } else { Affine::IDENTITY };
        Self { paint, solid, inv, width }
    }

    /// Fills `out` (premultiplied RGBA for pixels `x0..x0 + n` on row `y`).
    fn shade(&self, y: usize, x0: usize, out: &mut [[f32; 4]]) {
        match &self.paint.source {
            Source::Solid(_) => out.iter_mut().for_each(|o| *o = self.solid),
            Source::Gradient(g) => shade_gradient(g, &self.inv, y, x0, out),
            Source::Pattern(p) => shade_pattern(p, &self.inv, y, x0, out),
        }
    }

    /// Composites coverage `cov` for pixels `x0..` of row `y` into `row` (one layer row).
    #[inline]
    pub(crate) fn span(&self, y: usize, x0: usize, cov: &[f32], row: &mut [f32]) {
        let p = self.paint;
        let clip = p.clip.as_ref().map(|c| &c[y * self.width..(y + 1) * self.width]);
        let op = p.opacity;
        if let (Source::Solid(_), Compose::Over, BlendMode::Normal) = (&p.source, p.compose, p.blend) {
            let s = self.solid;
            for (i, &c) in cov.iter().enumerate() {
                let x = x0 + i;
                let mut k = c * op;
                if let Some(cl) = clip {
                    k *= cl[x];
                }
                if k <= 0.0 {
                    continue;
                }
                let d = &mut row[x * 4..x * 4 + 4];
                let inv = 1.0 - s[3] * k;
                d[0] = s[0] * k + d[0] * inv;
                d[1] = s[1] * k + d[1] * inv;
                d[2] = s[2] * k + d[2] * inv;
                d[3] = s[3] * k + d[3] * inv;
            }
            return;
        }
        const CHUNK: usize = 64;
        let mut buf = [[0.0f32; 4]; CHUNK];
        let mut start = 0;
        while start < cov.len() {
            let n = (cov.len() - start).min(CHUNK);
            self.shade(y, x0 + start, &mut buf[..n]);
            for i in 0..n {
                let x = x0 + start + i;
                let mut k = cov[start + i] * op;
                if let Some(cl) = clip {
                    k *= cl[x];
                }
                if k <= 0.0 {
                    continue;
                }
                let d = &mut row[x * 4..x * 4 + 4];
                let s = &buf[i];
                match p.compose {
                    Compose::Over => composite_pixel(p.blend, d, s, k),
                    Compose::Replace => {
                        for c in 0..4 {
                            d[c] += (s[c] - d[c]) * k;
                        }
                    }
                    Compose::Erase => {
                        let e = 1.0 - s[3] * k;
                        for c in d.iter_mut() {
                            *c *= e;
                        }
                    }
                }
            }
            start += n;
        }
    }
}

fn shade_gradient(g: &Gradient, inv: &Affine, y: usize, x0: usize, out: &mut [[f32; 4]]) {
    let [a, b, c, d, e, f] = inv.as_coeffs();
    let py = y as f64 + 0.5;
    // Shape coordinates of pixel x0's center, and the step per pixel.
    let px = x0 as f64 + 0.5;
    let mut u = a * px + c * py + e;
    let mut v = b * px + d * py + f;
    let (du, dv) = (a, b);
    match g.shape {
        GradientShape::Linear { p0, p1 } => {
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let l2 = dx * dx + dy * dy;
            let (kx, ky) = if l2 > 0.0 { (dx / l2, dy / l2) } else { (0.0, 0.0) };
            let t0 = (u - p0.x) * kx + (v - p0.y) * ky;
            let dt = du * kx + dv * ky;
            for (i, o) in out.iter_mut().enumerate() {
                *o = g.at((t0 + dt * i as f64) as f32);
            }
        }
        GradientShape::Radial { center, radius, focal, inner } => {
            // Circles interpolate from (focal, inner) at t = 0 to (center, radius) at
            // t = 1; solve |p - c(t)| = r(t) for the largest t with r(t) >= 0.
            let cdx = center.x - focal.x;
            let cdy = center.y - focal.y;
            let dr = radius - inner;
            let qa = cdx * cdx + cdy * cdy - dr * dr;
            let simple = cdx == 0.0 && cdy == 0.0;
            for o in out.iter_mut() {
                let qx = u - focal.x;
                let qy = v - focal.y;
                let t = if simple {
                    if dr != 0.0 { ((qx * qx + qy * qy).sqrt() - inner) / dr } else { 0.0 }
                } else {
                    let qb = qx * cdx + qy * cdy + inner * dr;
                    let qc = qx * qx + qy * qy - inner * inner;
                    if qa.abs() < 1e-12 {
                        if qb != 0.0 { qc / (2.0 * qb) } else { 0.0 }
                    } else {
                        let disc = qb * qb - qa * qc;
                        if disc < 0.0 {
                            f64::NAN
                        } else {
                            let s = disc.sqrt();
                            let t1 = (qb + s) / qa;
                            let t2 = (qb - s) / qa;
                            let (hi, lo) = if t1 > t2 { (t1, t2) } else { (t2, t1) };
                            if inner + hi * dr >= 0.0 { hi } else { lo }
                        }
                    }
                };
                *o = if t.is_nan() { [0.0; 4] } else { g.at(t as f32) };
                u += du;
                v += dv;
            }
        }
        GradientShape::Conic { center, start } => {
            for o in out.iter_mut() {
                let ang = (v - center.y).atan2(u - center.x) - start;
                let t = (ang / std::f64::consts::TAU).rem_euclid(1.0);
                *o = g.at(t as f32);
                u += du;
                v += dv;
            }
        }
    }
}

#[inline]
fn catmull(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [0.5 * (-t3 + 2.0 * t2 - t), 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0), 0.5 * (-3.0 * t3 + 4.0 * t2 + t), 0.5 * (t3 - t2)]
}

fn shade_pattern(p: &Pattern, inv: &Affine, y: usize, x0: usize, out: &mut [[f32; 4]]) {
    let m = p.transform * *inv;
    let [a, b, c, d, e, f] = m.as_coeffs();
    let py = y as f64 + 0.5;
    let px = x0 as f64 + 0.5;
    let mut u = a * px + c * py + e;
    let mut v = b * px + d * py + f;
    let img = &*p.image;
    let (w, h) = (img.width as i64, img.height as i64);
    if w == 0 || h == 0 {
        out.iter_mut().for_each(|o| *o = [0.0; 4]);
        return;
    }
    let tint = p.tint.map(|t| [t.r * t.a, t.g * t.a, t.b * t.a, t.a]);
    let data = &img.data;
    let iw = img.width;
    let tap = |x: i64, y: i64| -> &[f32] {
        let (x, y) = if p.repeat { (x.rem_euclid(w), y.rem_euclid(h)) } else { (x.clamp(0, w - 1), y.clamp(0, h - 1)) };
        let i = (y as usize * iw + x as usize) * 4;
        &data[i..i + 4]
    };
    for o in out.iter_mut() {
        let mut s = [0.0f32; 4];
        match p.filter {
            Filter::Nearest => s.copy_from_slice(tap(u.floor() as i64, v.floor() as i64)),
            Filter::Bilinear => {
                let gx = u - 0.5;
                let gy = v - 0.5;
                let (fx, fy) = (gx.floor(), gy.floor());
                let (tx, ty) = ((gx - fx) as f32, (gy - fy) as f32);
                let (ix, iy) = (fx as i64, fy as i64);
                let (p00, p10, p01, p11) = (tap(ix, iy), tap(ix + 1, iy), tap(ix, iy + 1), tap(ix + 1, iy + 1));
                for k in 0..4 {
                    let top = p00[k] + (p10[k] - p00[k]) * tx;
                    let bot = p01[k] + (p11[k] - p01[k]) * tx;
                    s[k] = top + (bot - top) * ty;
                }
            }
            Filter::Bicubic => {
                let gx = u - 0.5;
                let gy = v - 0.5;
                let (fx, fy) = (gx.floor(), gy.floor());
                let wx = catmull((gx - fx) as f32);
                let wy = catmull((gy - fy) as f32);
                let (ix, iy) = (fx as i64, fy as i64);
                for (j, wyj) in wy.iter().enumerate() {
                    let mut row = [0.0f32; 4];
                    for (i, wxi) in wx.iter().enumerate() {
                        let t = tap(ix + i as i64 - 1, iy + j as i64 - 1);
                        for k in 0..4 {
                            row[k] += wxi * t[k];
                        }
                    }
                    for k in 0..4 {
                        s[k] += wyj * row[k];
                    }
                }
                // Keep the overshoot of the cubic inside premultiplied bounds.
                s[3] = s[3].clamp(0.0, 1.0);
                for k in 0..3 {
                    s[k] = s[k].clamp(0.0, s[3]);
                }
            }
        }
        if let Some(t) = tint {
            s = [s[0] * t[0], s[1] * t[1], s[2] * t[2], s[3] * t[3]];
        }
        *o = s;
        u += a;
        v += b;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn gradient_ends_and_middle() {
        let g = Gradient::new(
            GradientShape::Linear { p0: Point::ZERO, p1: Point::new(1.0, 0.0) },
            vec![(0.0, Color::BLACK), (1.0, Color::WHITE)],
            MixSpace::Srgb,
            Spread::Pad,
        );
        assert_eq!(g.at(-1.0), [0.0, 0.0, 0.0, 1.0]);
        assert!((g.at(0.5)[0] - 0.5).abs() < 1e-3);
        // The OKLab midpoint of black and white is perceptual mid-gray (L = 0.5).
        let g = Gradient::new(g.shape, g.stops.clone(), MixSpace::Oklab, Spread::Pad);
        assert!(g.at(0.5)[0] > 0.36 && g.at(0.5)[0] < 0.42, "{:?}", g.at(0.5));
    }
}
