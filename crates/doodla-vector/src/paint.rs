//! What fills and strokes are painted with: solid colors, gradients (linear, radial,
//! conic and multi-point mesh) and image patterns, composited with a blend mode, an
//! opacity and an optional clip mask.

use doodla_core::blend::composite_pixel;
use doodla_core::color::{Color, Oklab, linear_to_oklab, linear_to_srgb, oklab_to_linear, srgb_to_linear};
use doodla_core::{BlendMode, Layer, par};
use kurbo::{Affine, Point};
use std::sync::Arc;

/// How a painted pixel combines with what is already there.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Compose {
    /// Composite with a blend mode (source over).
    #[default]
    Over,
    /// Replace the backdrop with the shape (p5 `REPLACE`, canvas `copy`): inside
    /// the clip, everything outside the shape becomes transparent.
    Replace,
    /// Add color and alpha (p5 `ADD`, canvas `lighter`), clamped to 1.
    Add,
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

    #[inline(always)]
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

/// One colored control point of a multi-point mesh gradient.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct MeshPoint {
    /// Position in shape coordinates.
    pub pos: Point,
    /// Color at this point (straight alpha).
    pub color: Color,
    /// Relative influence weight (default 1.0).
    pub weight: f32,
}

/// The shape of a gradient, in the coordinates of the shape it fills.
#[derive(Clone, Debug, PartialEq)]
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
    /// Smooth multi-point color field (inverse-distance weighted in `space`).
    Mesh {
        /// Control points.
        points: Vec<MeshPoint>,
        /// Distance falloff exponent (default 2.0). Higher values localize each color.
        power: f32,
    },
}

/// Gradient stops are baked into a table of this many entries (+ 1 duplicate end entry).
const LUT: usize = 1024;

#[derive(Clone, Copy, Debug)]
struct BakedMesh {
    x: f64,
    y: f64,
    c: [f32; 3],
    a: f32,
    weight: f32,
}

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
    /// True when every output pixel has alpha == 1.0.
    pub(crate) opaque: bool,
    lut: Vec<[f32; 4]>,
    mesh: Vec<BakedMesh>,
}

impl Gradient {
    /// Builds a gradient. Stops are sorted; an empty list paints transparent.
    pub fn new(shape: GradientShape, mut stops: Vec<(f32, Color)>, space: MixSpace, spread: Spread) -> Self {
        stops.sort_by(|a, b| a.0.total_cmp(&b.0));
        let mut mesh = Vec::new();
        let opaque = match &shape {
            GradientShape::Mesh { points, .. } => {
                if stops.is_empty() && !points.is_empty() {
                    let n = points.len();
                    for (i, mp) in points.iter().enumerate() {
                        let off = if n > 1 { i as f32 / (n - 1) as f32 } else { 0.0 };
                        stops.push((off, mp.color));
                    }
                }
                for mp in points {
                    let c = match space {
                        MixSpace::Srgb => [mp.color.r, mp.color.g, mp.color.b],
                        MixSpace::Linear => {
                            [srgb_to_linear(mp.color.r), srgb_to_linear(mp.color.g), srgb_to_linear(mp.color.b)]
                        }
                        MixSpace::Oklab | MixSpace::Oklch => {
                            let o = linear_to_oklab(
                                srgb_to_linear(mp.color.r),
                                srgb_to_linear(mp.color.g),
                                srgb_to_linear(mp.color.b),
                            );
                            [o.l, o.a, o.b]
                        }
                    };
                    mesh.push(BakedMesh { x: mp.pos.x, y: mp.pos.y, c, a: mp.color.a, weight: mp.weight.max(0.0) });
                }
                !points.is_empty() && points.iter().all(|p| p.color.a >= 1.0 - 1e-6)
            }
            _ => !stops.is_empty() && stops.iter().all(|(_, c)| c.a >= 1.0 - 1e-6),
        };
        let lut = bake(&stops, space);
        Self { shape, stops, space, spread, opaque, lut, mesh }
    }

    /// The premultiplied color at parameter `t` (after spread).
    #[inline(always)]
    pub fn at(&self, t: f32) -> [f32; 4] {
        let t = self.spread.apply(if t.is_finite() { t } else { 0.0 });
        let f = t * (LUT - 1) as f32;
        let i = f as usize;
        let fr = f - i as f32;
        // lut has LUT + 1 entries (last duplicated), so i + 1 is always in bounds for t in [0, 1].
        let a = self.lut[i];
        let b = self.lut[i + 1];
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
            Color::from_oklab(Oklab { l: c[0], a: c[1], b: c[2] }, alpha)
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
    let mut lut = vec![[0.0f32; 4]; LUT + 1];
    if stops.is_empty() {
        return lut;
    }
    let lab: Vec<[f32; 3]> = stops
        .iter()
        .map(|(_, c)| {
            let o = linear_to_oklab(srgb_to_linear(c.r), srgb_to_linear(c.g), srgb_to_linear(c.b));
            [o.l, o.a, o.b]
        })
        .collect();
    let mut k = 0;
    for i in 0..LUT {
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
                    let o =
                        Oklab { l: la[0] * wa + lb[0] * wb, a: la[1] * wa + lb[1] * wb, b: la[2] * wa + lb[2] * wb };
                    let [r, g, bb] = oklab_to_linear(o);
                    Color::rgba(linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(bb), alpha)
                }
            } else {
                mix(a, b, u, space)
            }
        };
        lut[i] = c.premultiplied();
    }
    lut[LUT] = lut[LUT - 1];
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
    /// The image holds premultiplied linear-light values: samples are filtered in
    /// linear light and encoded back to sRGB (then tinted) before compositing.
    pub linear: bool,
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

impl Filter {
    /// Parses `"nearest"`, `"bilinear"` or `"bicubic"`.
    pub fn parse(s: &str) -> Option<Filter> {
        match s.to_ascii_lowercase().as_str() {
            "nearest" => Some(Filter::Nearest),
            "bilinear" | "linear" => Some(Filter::Bilinear),
            "bicubic" | "cubic" => Some(Filter::Bicubic),
            _ => None,
        }
    }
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
pub struct Shader<'a> {
    paint: &'a Paint,
    solid: [f32; 4],
    /// Pixel to shape coordinates (only computed for non-solid paints).
    inv: Affine,
    width: usize,
}

impl<'a> Shader<'a> {
    /// `to_pixels` maps the shape's coordinates to layer pixels.
    #[inline]
    pub fn new(paint: &'a Paint, to_pixels: Affine, width: usize) -> Self {
        let (solid, inv) = match &paint.source {
            Source::Solid(c) => (c.premultiplied(), Affine::IDENTITY),
            _ => {
                let inv = if to_pixels.determinant().abs() > 1e-300 { to_pixels.inverse() } else { Affine::IDENTITY };
                ([0.0; 4], inv)
            }
        };
        Self { paint, solid, inv, width }
    }

    /// Fills `out` (premultiplied RGBA for pixels `x0..x0 + n` on row `y`).
    #[inline]
    fn shade(&self, y: usize, x0: usize, out: &mut [[f32; 4]]) {
        match &self.paint.source {
            Source::Solid(_) => out.fill(self.solid),
            Source::Gradient(g) => shade_gradient(g, &self.inv, y, x0, out),
            Source::Pattern(p) => shade_pattern(p, &self.inv, y, x0, out),
        }
    }

    /// Composites a uniform-coverage run `[x0..x0 + len)` on row `y` with coverage `cov_val`
    /// (typically 1.0 for interior rows of axis-aligned rectangles).
    pub fn span_uniform(&self, y: usize, x0: usize, len: usize, cov_val: f32, row: &mut [f32]) {
        if len == 0 || cov_val <= 0.0 {
            return;
        }
        let p = self.paint;
        let op = p.opacity;
        let k = cov_val * op;
        if k <= 0.0 {
            return;
        }
        let no_clip = p.clip.is_none();
        if no_clip && p.compose == Compose::Over && p.blend == BlendMode::Normal {
            let dst = &mut row[x0 * 4..(x0 + len) * 4];
            match &p.source {
                Source::Solid(_) => {
                    let sr = self.solid[0] * k;
                    let sg = self.solid[1] * k;
                    let sb = self.solid[2] * k;
                    let sa = self.solid[3] * k;
                    if sa >= 1.0 - 1e-6 {
                        for d in dst.chunks_exact_mut(4) {
                            d[0] = sr;
                            d[1] = sg;
                            d[2] = sb;
                            d[3] = sa;
                        }
                    } else {
                        let inv = 1.0 - sa;
                        for d in dst.chunks_exact_mut(4) {
                            d[0] = sr + d[0] * inv;
                            d[1] = sg + d[1] * inv;
                            d[2] = sb + d[2] * inv;
                            d[3] = sa + d[3] * inv;
                        }
                    }
                    return;
                }
                Source::Gradient(g) => {
                    if g.opaque && k >= 1.0 - 1e-6 {
                        shade_gradient_direct(g, &self.inv, y, x0, len, dst);
                        return;
                    }
                    const CHUNK: usize = 64;
                    let mut buf = [[0.0f32; 4]; CHUNK];
                    let mut start = 0;
                    while start < len {
                        let n = (len - start).min(CHUNK);
                        shade_gradient(g, &self.inv, y, x0 + start, &mut buf[..n]);
                        over_uniform(&mut dst[start * 4..(start + n) * 4], &buf[..n], k);
                        start += n;
                    }
                    return;
                }
                Source::Pattern(pat) => {
                    const CHUNK: usize = 64;
                    let mut buf = [[0.0f32; 4]; CHUNK];
                    let mut start = 0;
                    while start < len {
                        let n = (len - start).min(CHUNK);
                        shade_pattern(pat, &self.inv, y, x0 + start, &mut buf[..n]);
                        over_uniform(&mut dst[start * 4..(start + n) * 4], &buf[..n], k);
                        start += n;
                    }
                    return;
                }
            }
        }
        // Fallback through chunked span with constant coverage buffer.
        const CHUNK: usize = 64;
        let cov_buf = [cov_val; CHUNK];
        let mut start = 0;
        while start < len {
            let n = (len - start).min(CHUNK);
            self.span(y, x0 + start, &cov_buf[..n], row);
            start += n;
        }
    }

    /// Composites coverage `cov` for pixels `x0..` of row `y` into `row` (one layer row).
    #[inline]
    pub fn span(&self, y: usize, x0: usize, cov: &[f32], row: &mut [f32]) {
        let p = self.paint;
        // A clip on another pixel grid (the target was resized) cannot apply here.
        let clip = p
            .clip
            .as_ref()
            .filter(|c| c.len() >= (y + 1) * self.width)
            .map(|c| &c[y * self.width..(y + 1) * self.width]);
        let op = p.opacity;

        if p.compose == Compose::Over && p.blend == BlendMode::Normal {
            match &p.source {
                Source::Solid(_) => {
                    let s = self.solid;
                    let [sr, sg, sb, sa] = [s[0] * op, s[1] * op, s[2] * op, s[3] * op];
                    let dst = &mut row[x0 * 4..(x0 + cov.len()) * 4];
                    if let Some(cl) = clip {
                        let cl = &cl[x0..x0 + cov.len()];
                        for ((&c, &m), d) in cov.iter().zip(cl).zip(dst.chunks_exact_mut(4)) {
                            let k = c * m;
                            if k <= 0.0 {
                                continue;
                            }
                            let inv = 1.0 - sa * k;
                            d[0] = sr * k + d[0] * inv;
                            d[1] = sg * k + d[1] * inv;
                            d[2] = sb * k + d[2] * inv;
                            d[3] = sa * k + d[3] * inv;
                        }
                    } else if sa >= 1.0 - 1e-6 {
                        for (&c, d) in cov.iter().zip(dst.chunks_exact_mut(4)) {
                            if c >= 1.0 {
                                d[0] = sr;
                                d[1] = sg;
                                d[2] = sb;
                                d[3] = sa;
                            } else if c > 0.0 {
                                let inv = 1.0 - sa * c;
                                d[0] = sr * c + d[0] * inv;
                                d[1] = sg * c + d[1] * inv;
                                d[2] = sb * c + d[2] * inv;
                                d[3] = sa * c + d[3] * inv;
                            }
                        }
                    } else {
                        for (&c, d) in cov.iter().zip(dst.chunks_exact_mut(4)) {
                            if c > 0.0 {
                                let inv = 1.0 - sa * c;
                                d[0] = sr * c + d[0] * inv;
                                d[1] = sg * c + d[1] * inv;
                                d[2] = sb * c + d[2] * inv;
                                d[3] = sa * c + d[3] * inv;
                            }
                        }
                    }
                    return;
                }
                Source::Gradient(g) if clip.is_none() => {
                    const CHUNK: usize = 64;
                    let mut buf = [[0.0f32; 4]; CHUNK];
                    let dst = &mut row[x0 * 4..(x0 + cov.len()) * 4];
                    let mut start = 0;
                    let opaque_full = g.opaque && op >= 1.0 - 1e-6;
                    while start < cov.len() {
                        let n = (cov.len() - start).min(CHUNK);
                        let cslice = &cov[start..start + n];
                        let dslice = &mut dst[start * 4..(start + n) * 4];
                        if opaque_full && cslice.iter().all(|&c| c >= 1.0) {
                            shade_gradient_direct(g, &self.inv, y, x0 + start, n, dslice);
                        } else {
                            shade_gradient(g, &self.inv, y, x0 + start, &mut buf[..n]);
                            over_cov(dslice, &buf[..n], cslice, op);
                        }
                        start += n;
                    }
                    return;
                }
                Source::Pattern(pat) if clip.is_none() => {
                    const CHUNK: usize = 64;
                    let mut buf = [[0.0f32; 4]; CHUNK];
                    let dst = &mut row[x0 * 4..(x0 + cov.len()) * 4];
                    let mut start = 0;
                    while start < cov.len() {
                        let n = (cov.len() - start).min(CHUNK);
                        shade_pattern(pat, &self.inv, y, x0 + start, &mut buf[..n]);
                        over_cov(&mut dst[start * 4..(start + n) * 4], &buf[..n], &cov[start..start + n], op);
                        start += n;
                    }
                    return;
                }
                _ => {}
            }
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
                        // The backdrop was already cleared inside the clip (see
                        // `prepare_replace`), so the shape is simply added.
                        for c in 0..4 {
                            d[c] += s[c] * k;
                        }
                    }
                    Compose::Add => {
                        for c in 0..4 {
                            d[c] = (d[c] + s[c] * k).min(1.0);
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

#[inline(always)]
fn over_uniform(dst: &mut [f32], src: &[[f32; 4]], k: f32) {
    if k >= 1.0 - 1e-6 {
        for (d, s) in dst.chunks_exact_mut(4).zip(src) {
            let sa = s[3];
            if sa >= 1.0 - 1e-6 {
                d.copy_from_slice(s);
            } else if sa > 0.0 {
                let inv = 1.0 - sa;
                d[0] = s[0] + d[0] * inv;
                d[1] = s[1] + d[1] * inv;
                d[2] = s[2] + d[2] * inv;
                d[3] = sa + d[3] * inv;
            }
        }
    } else {
        for (d, s) in dst.chunks_exact_mut(4).zip(src) {
            let inv = 1.0 - s[3] * k;
            d[0] = s[0] * k + d[0] * inv;
            d[1] = s[1] * k + d[1] * inv;
            d[2] = s[2] * k + d[2] * inv;
            d[3] = s[3] * k + d[3] * inv;
        }
    }
}

#[inline(always)]
fn over_cov(dst: &mut [f32], src: &[[f32; 4]], cov: &[f32], op: f32) {
    for ((d, s), &c) in dst.chunks_exact_mut(4).zip(src).zip(cov) {
        let k = c * op;
        if k <= 0.0 {
            continue;
        }
        let sa = s[3] * k;
        if sa >= 1.0 - 1e-6 && k >= 1.0 - 1e-6 {
            d.copy_from_slice(s);
        } else {
            let inv = 1.0 - sa;
            d[0] = s[0] * k + d[0] * inv;
            d[1] = s[1] * k + d[1] * inv;
            d[2] = s[2] * k + d[2] * inv;
            d[3] = sa + d[3] * inv;
        }
    }
}

/// For [`Compose::Replace`]: clears the layer inside the paint's clip (all of it
/// without one) before the shape is added, which is the canvas `copy` operator.
pub(crate) fn prepare_replace(layer: &mut Layer, paint: &Paint) {
    if paint.compose != Compose::Replace {
        return;
    }
    match &paint.clip {
        Some(clip) if clip.len() == layer.width * layer.height => {
            layer.mark_all_dirty();
            for (px, &m) in layer.data.chunks_exact_mut(4).zip(clip.iter()) {
                let k = 1.0 - m.clamp(0.0, 1.0);
                px.iter_mut().for_each(|v| *v *= k);
            }
        }
        _ => layer.clear_transparent(),
    }
}

/// Fills an axis-aligned pixel-space rectangle `[px0, px1] x [py0, py1]` directly,
/// computing exact separable box-filtered coverage without building rasterizer edges.
pub(crate) fn fill_rect_aa(
    layer: &mut Layer,
    px0: f64,
    py0: f64,
    px1: f64,
    py1: f64,
    paint: &Paint,
    to_pixels: Affine,
) {
    let (w, h) = (layer.width, layer.height);
    let x0 = px0.min(px1).max(0.0);
    let x1 = px0.max(px1).min(w as f64);
    let y0 = py0.min(py1).max(0.0);
    let y1 = py0.max(py1).min(h as f64);
    if x0 >= x1 || y0 >= y1 || !(x0.is_finite() && x1.is_finite() && y0.is_finite() && y1.is_finite()) {
        prepare_replace(layer, paint);
        return;
    }
    let iy_start = y0.floor() as usize;
    let iy_end = (y1.ceil() as usize).min(h);
    let ix_start = x0.floor() as usize;
    let ix_end = (x1.ceil() as usize).min(w);
    if ix_start >= ix_end || iy_start >= iy_end {
        prepare_replace(layer, paint);
        return;
    }
    prepare_replace(layer, paint);
    let shader = Shader::new(paint, to_pixels, w);
    let row_len = w * 4;
    let bh = iy_end - iy_start;
    let bw = ix_end - ix_start;

    // Split horizontal range into optional left fractional pixel, solid interior, optional right fractional pixel.
    let (left_cov, mid_x0, mid_x1, right_cov) = if ix_end - ix_start == 1 {
        ((x1 - x0) as f32, ix_end, ix_end, 0.0f32)
    } else {
        let lc = ((ix_start + 1) as f64 - x0).clamp(0.0, 1.0) as f32;
        let rc = (x1 - (ix_end - 1) as f64).clamp(0.0, 1.0) as f32;
        let m0 = if lc < 1.0 { ix_start + 1 } else { ix_start };
        let m1 = if rc < 1.0 { ix_end - 1 } else { ix_end };
        (if lc < 1.0 { lc } else { 0.0 }, m0, m1, if rc < 1.0 { rc } else { 0.0 })
    };

    let paint_row = |y: usize, row: &mut [f32]| {
        let cy = ((y + 1) as f64).min(y1) - (y as f64).max(y0);
        if cy <= 0.0 {
            return;
        }
        let cy = cy as f32;
        if left_cov > 0.0 {
            let c = [left_cov * cy];
            shader.span(y, ix_start, &c, row);
        }
        if mid_x0 < mid_x1 {
            shader.span_uniform(y, mid_x0, mid_x1 - mid_x0, cy, row);
        }
        if right_cov > 0.0 {
            let c = [right_cov * cy];
            shader.span(y, ix_end - 1, &c, row);
        }
    };

    layer.mark_dirty_rows(iy_start, iy_end);
    let rows = &mut layer.data[iy_start * row_len..iy_end * row_len];
    if bw * bh >= 96 * 96 && bh > 16 {
        par::bands_mut(rows, row_len, 16, |band_y, band| {
            let nrows = band.len() / row_len;
            for r in 0..nrows {
                let y = iy_start + band_y + r;
                paint_row(y, &mut band[r * row_len..(r + 1) * row_len]);
            }
        });
    } else {
        for r in 0..bh {
            let y = iy_start + r;
            paint_row(y, &mut rows[r * row_len..(r + 1) * row_len]);
        }
    }
}

/// Shades an opaque gradient directly into a flat RGBA `f32` destination slice.
#[inline]
fn shade_gradient_direct(g: &Gradient, inv: &Affine, y: usize, x0: usize, n: usize, dst: &mut [f32]) {
    let [a, b, c, d, e, f] = inv.as_coeffs();
    let py = y as f64 + 0.5;
    let px = x0 as f64 + 0.5;
    let mut u = a * px + c * py + e;
    let mut v = b * px + d * py + f;
    let (du, dv) = (a, b);
    match &g.shape {
        GradientShape::Linear { p0, p1 } => {
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let l2 = dx * dx + dy * dy;
            let (kx, ky) = if l2 > 0.0 { (dx / l2, dy / l2) } else { (0.0, 0.0) };
            let t0 = (u - p0.x) * kx + (v - p0.y) * ky;
            let dt = du * kx + dv * ky;
            let mut t = t0;
            for o in dst.chunks_exact_mut(4).take(n) {
                o.copy_from_slice(&g.at(t as f32));
                t += dt;
            }
        }
        GradientShape::Radial { center, radius, focal, inner } => {
            let cdx = center.x - focal.x;
            let cdy = center.y - focal.y;
            let dr = radius - inner;
            let simple = cdx == 0.0 && cdy == 0.0;
            if simple {
                let inv_dr = if dr != 0.0 { 1.0 / dr } else { 0.0 };
                for o in dst.chunks_exact_mut(4).take(n) {
                    let qx = u - focal.x;
                    let qy = v - focal.y;
                    let t = ((qx * qx + qy * qy).sqrt() - inner) * inv_dr;
                    o.copy_from_slice(&g.at(t as f32));
                    u += du;
                    v += dv;
                }
            } else {
                let qa = cdx * cdx + cdy * cdy - dr * dr;
                let inv_qa = if qa.abs() >= 1e-12 { 1.0 / qa } else { 0.0 };
                for o in dst.chunks_exact_mut(4).take(n) {
                    let qx = u - focal.x;
                    let qy = v - focal.y;
                    let qb = qx * cdx + qy * cdy + inner * dr;
                    let qc = qx * qx + qy * qy - inner * inner;
                    let col = if inv_qa == 0.0 {
                        let t = if qb != 0.0 { qc / (2.0 * qb) } else { 0.0 };
                        g.at(t as f32)
                    } else {
                        let disc = qb * qb - qa * qc;
                        if disc < 0.0 {
                            [0.0; 4]
                        } else {
                            let s = disc.sqrt();
                            let t1 = (qb + s) * inv_qa;
                            let t2 = (qb - s) * inv_qa;
                            let (hi, lo) = if t1 > t2 { (t1, t2) } else { (t2, t1) };
                            g.at((if inner + hi * dr >= 0.0 { hi } else { lo }) as f32)
                        }
                    };
                    o.copy_from_slice(&col);
                    u += du;
                    v += dv;
                }
            }
        }
        GradientShape::Conic { center, start } => {
            let inv_tau = 1.0 / std::f64::consts::TAU;
            for o in dst.chunks_exact_mut(4).take(n) {
                let ang = (v - center.y).atan2(u - center.x) - start;
                let t = (ang * inv_tau).rem_euclid(1.0);
                o.copy_from_slice(&g.at(t as f32));
                u += du;
                v += dv;
            }
        }
        GradientShape::Mesh { power, .. } => {
            for o in dst.chunks_exact_mut(4).take(n) {
                o.copy_from_slice(&eval_mesh(&g.mesh, *power, g.space, u, v));
                u += du;
                v += dv;
            }
        }
    }
}

#[inline]
fn eval_mesh(mesh: &[BakedMesh], power: f32, space: MixSpace, u: f64, v: f64) -> [f32; 4] {
    if mesh.is_empty() {
        return [0.0; 4];
    }
    let eps = 1e-4f64;
    let mut w_sum = 0.0f32;
    let mut wa_sum = 0.0f32;
    let mut c0 = 0.0f32;
    let mut c1 = 0.0f32;
    let mut c2 = 0.0f32;
    let pow2 = (power - 2.0).abs() < 1e-5;
    let half_p = (power as f64) * 0.5;
    for pt in mesh {
        let dx = u - pt.x;
        let dy = v - pt.y;
        let d2 = dx * dx + dy * dy + eps;
        let w = if pow2 { pt.weight / (d2 as f32) } else { pt.weight / (d2.powf(half_p) as f32) };
        let wa = w * pt.a;
        w_sum += w;
        wa_sum += wa;
        c0 += wa * pt.c[0];
        c1 += wa * pt.c[1];
        c2 += wa * pt.c[2];
    }
    if w_sum <= 0.0 || wa_sum <= 0.0 {
        return [0.0; 4];
    }
    let alpha = (wa_sum / w_sum).clamp(0.0, 1.0);
    let inv_wa = 1.0 / wa_sum;
    let (x0, x1, x2) = (c0 * inv_wa, c1 * inv_wa, c2 * inv_wa);
    let [r, g, b] = match space {
        MixSpace::Srgb => [x0, x1, x2],
        MixSpace::Linear => [linear_to_srgb(x0), linear_to_srgb(x1), linear_to_srgb(x2)],
        MixSpace::Oklab | MixSpace::Oklch => {
            let [lr, lg, lb] = oklab_to_linear(Oklab { l: x0, a: x1, b: x2 });
            [linear_to_srgb(lr), linear_to_srgb(lg), linear_to_srgb(lb)]
        }
    };
    [r * alpha, g * alpha, b * alpha, alpha]
}

fn shade_gradient(g: &Gradient, inv: &Affine, y: usize, x0: usize, out: &mut [[f32; 4]]) {
    let [a, b, c, d, e, f] = inv.as_coeffs();
    let py = y as f64 + 0.5;
    let px = x0 as f64 + 0.5;
    let mut u = a * px + c * py + e;
    let mut v = b * px + d * py + f;
    let (du, dv) = (a, b);
    match &g.shape {
        GradientShape::Linear { p0, p1 } => {
            let dx = p1.x - p0.x;
            let dy = p1.y - p0.y;
            let l2 = dx * dx + dy * dy;
            let (kx, ky) = if l2 > 0.0 { (dx / l2, dy / l2) } else { (0.0, 0.0) };
            let mut t = (u - p0.x) * kx + (v - p0.y) * ky;
            let dt = du * kx + dv * ky;
            for o in out.iter_mut() {
                *o = g.at(t as f32);
                t += dt;
            }
        }
        GradientShape::Radial { center, radius, focal, inner } => {
            let cdx = center.x - focal.x;
            let cdy = center.y - focal.y;
            let dr = radius - inner;
            let simple = cdx == 0.0 && cdy == 0.0;
            if simple {
                let inv_dr = if dr != 0.0 { 1.0 / dr } else { 0.0 };
                for o in out.iter_mut() {
                    let qx = u - focal.x;
                    let qy = v - focal.y;
                    let t = ((qx * qx + qy * qy).sqrt() - inner) * inv_dr;
                    *o = g.at(t as f32);
                    u += du;
                    v += dv;
                }
            } else {
                let qa = cdx * cdx + cdy * cdy - dr * dr;
                let inv_qa = if qa.abs() >= 1e-12 { 1.0 / qa } else { 0.0 };
                for o in out.iter_mut() {
                    let qx = u - focal.x;
                    let qy = v - focal.y;
                    let qb = qx * cdx + qy * cdy + inner * dr;
                    let qc = qx * qx + qy * qy - inner * inner;
                    *o = if inv_qa == 0.0 {
                        let t = if qb != 0.0 { qc / (2.0 * qb) } else { 0.0 };
                        g.at(t as f32)
                    } else {
                        let disc = qb * qb - qa * qc;
                        if disc < 0.0 {
                            [0.0; 4]
                        } else {
                            let s = disc.sqrt();
                            let t1 = (qb + s) * inv_qa;
                            let t2 = (qb - s) * inv_qa;
                            let (hi, lo) = if t1 > t2 { (t1, t2) } else { (t2, t1) };
                            g.at((if inner + hi * dr >= 0.0 { hi } else { lo }) as f32)
                        }
                    };
                    u += du;
                    v += dv;
                }
            }
        }
        GradientShape::Conic { center, start } => {
            let inv_tau = 1.0 / std::f64::consts::TAU;
            for o in out.iter_mut() {
                let ang = (v - center.y).atan2(u - center.x) - start;
                let t = (ang * inv_tau).rem_euclid(1.0);
                *o = g.at(t as f32);
                u += du;
                v += dv;
            }
        }
        GradientShape::Mesh { power, .. } => {
            for o in out.iter_mut() {
                *o = eval_mesh(&g.mesh, *power, g.space, u, v);
                u += du;
                v += dv;
            }
        }
    }
}

#[inline(always)]
fn catmull(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [0.5 * (-t3 + 2.0 * t2 - t), 0.5 * (3.0 * t3 - 5.0 * t2 + 2.0), 0.5 * (-3.0 * t3 + 4.0 * t2 + t), 0.5 * (t3 - t2)]
}

fn shade_pattern(p: &Pattern, inv: &Affine, y: usize, x0: usize, out: &mut [[f32; 4]]) {
    shade_pattern_raw(p, inv, y, x0, out);
    if p.linear {
        let tint = p.tint.map(|t| [t.r * t.a, t.g * t.a, t.b * t.a, t.a]);
        for o in out.iter_mut() {
            let a = o[3];
            if a > 0.0 {
                let k = 1.0 / a;
                for c in &mut o[..3] {
                    *c = doodla_core::color::linear_to_srgb_fast((*c * k).clamp(0.0, 1.0)) * a;
                }
            }
            if let Some(t) = tint {
                *o = [o[0] * t[0], o[1] * t[1], o[2] * t[2], o[3] * t[3]];
            }
        }
    }
}

fn shade_pattern_raw(p: &Pattern, inv: &Affine, y: usize, x0: usize, out: &mut [[f32; 4]]) {
    let m = p.transform * *inv;
    let [a, b, c, d, e, f] = m.as_coeffs();
    let py = y as f64 + 0.5;
    let px = x0 as f64 + 0.5;
    let mut u = a * px + c * py + e;
    let mut v = b * px + d * py + f;
    let img = &*p.image;
    let (w, h) = (img.width as i64, img.height as i64);
    if w == 0 || h == 0 {
        out.fill([0.0; 4]);
        return;
    }
    let tint = if p.linear { None } else { p.tint.map(|t| [t.r * t.a, t.g * t.a, t.b * t.a, t.a]) };
    let data = &img.data;
    let iw = img.width;

    // Fast 1:1 axis-aligned pixel copy when pixel centers align with source centers.
    if b == 0.0
        && (a - 1.0).abs() < 1e-9
        && (u - 0.5 - (u - 0.5).round()).abs() < 1e-6
        && (v - 0.5 - (v - 0.5).round()).abs() < 1e-6
    {
        let mut sx = (u - 0.5).round() as i64;
        let sy = (v - 0.5).round() as i64;
        if !p.repeat && sy >= 0 && sy < h && sx >= 0 && sx + out.len() as i64 <= w {
            let base = (sy as usize * iw + sx as usize) * 4;
            let src = &data[base..base + out.len() * 4];
            if let Some(t) = tint {
                for (o, s) in out.iter_mut().zip(src.chunks_exact(4)) {
                    *o = [s[0] * t[0], s[1] * t[1], s[2] * t[2], s[3] * t[3]];
                }
            } else {
                for (o, s) in out.iter_mut().zip(src.chunks_exact(4)) {
                    o.copy_from_slice(s);
                }
            }
            return;
        }
        let sy_c = if p.repeat { sy.rem_euclid(h) } else { sy.clamp(0, h - 1) } as usize;
        let row_base = sy_c * iw;
        for o in out.iter_mut() {
            let xc = if p.repeat { sx.rem_euclid(w) } else { sx.clamp(0, w - 1) } as usize;
            let idx = (row_base + xc) * 4;
            let s = &data[idx..idx + 4];
            *o = match tint {
                Some(t) => [s[0] * t[0], s[1] * t[1], s[2] * t[2], s[3] * t[3]],
                None => [s[0], s[1], s[2], s[3]],
            };
            sx += 1;
        }
        return;
    }

    let tap = |x: i64, y: i64| -> &[f32] {
        let (x, y) = if p.repeat { (x.rem_euclid(w), y.rem_euclid(h)) } else { (x.clamp(0, w - 1), y.clamp(0, h - 1)) };
        let i = (y as usize * iw + x as usize) * 4;
        &data[i..i + 4]
    };

    match p.filter {
        Filter::Nearest => {
            for o in out.iter_mut() {
                let t0 = tap(u.floor() as i64, v.floor() as i64);
                let mut s = [t0[0], t0[1], t0[2], t0[3]];
                if let Some(t) = tint {
                    s = [s[0] * t[0], s[1] * t[1], s[2] * t[2], s[3] * t[3]];
                }
                *o = s;
                u += a;
                v += b;
            }
        }
        Filter::Bilinear => {
            let wm1 = w - 1;
            let hm1 = h - 1;
            for o in out.iter_mut() {
                let gx = u - 0.5;
                let gy = v - 0.5;
                let (fx, fy) = (gx.floor(), gy.floor());
                let (tx, ty) = ((gx - fx) as f32, (gy - fy) as f32);
                let (ix, iy) = (fx as i64, fy as i64);
                let (p00, p10, p01, p11) = if ix >= 0 && ix < wm1 && iy >= 0 && iy < hm1 {
                    let i0 = (iy as usize * iw + ix as usize) * 4;
                    let i1 = i0 + iw * 4;
                    (&data[i0..i0 + 4], &data[i0 + 4..i0 + 8], &data[i1..i1 + 4], &data[i1 + 4..i1 + 8])
                } else {
                    (tap(ix, iy), tap(ix + 1, iy), tap(ix, iy + 1), tap(ix + 1, iy + 1))
                };
                let mut s = [0.0f32; 4];
                for k in 0..4 {
                    let top = p00[k] + (p10[k] - p00[k]) * tx;
                    let bot = p01[k] + (p11[k] - p01[k]) * tx;
                    s[k] = top + (bot - top) * ty;
                }
                if let Some(t) = tint {
                    s = [s[0] * t[0], s[1] * t[1], s[2] * t[2], s[3] * t[3]];
                }
                *o = s;
                u += a;
                v += b;
            }
        }
        Filter::Bicubic => {
            let wm2 = w - 2;
            let hm2 = h - 2;
            for o in out.iter_mut() {
                let gx = u - 0.5;
                let gy = v - 0.5;
                let (fx, fy) = (gx.floor(), gy.floor());
                let wx = catmull((gx - fx) as f32);
                let wy = catmull((gy - fy) as f32);
                let (ix, iy) = (fx as i64, fy as i64);
                let mut s = [0.0f32; 4];
                if ix >= 1 && ix < wm2 && iy >= 1 && iy < hm2 {
                    let xbase = (ix - 1) as usize * 4;
                    let y0 = (iy - 1) as usize;
                    for j in 0..4 {
                        let rbase = (y0 + j) * iw * 4 + xbase;
                        let r = &data[rbase..rbase + 16];
                        let wyj = wy[j];
                        for k in 0..4 {
                            let val = wx[0] * r[k] + wx[1] * r[4 + k] + wx[2] * r[8 + k] + wx[3] * r[12 + k];
                            s[k] += wyj * val;
                        }
                    }
                } else {
                    for j in 0..4 {
                        let mut row = [0.0f32; 4];
                        for i in 0..4 {
                            let t = tap(ix + i as i64 - 1, iy + j as i64 - 1);
                            let wxi = wx[i];
                            for k in 0..4 {
                                row[k] += wxi * t[k];
                            }
                        }
                        let wyj = wy[j];
                        for k in 0..4 {
                            s[k] += wyj * row[k];
                        }
                    }
                }
                s[3] = s[3].clamp(0.0, 1.0);
                for k in 0..3 {
                    s[k] = s[k].clamp(0.0, s[3]);
                }
                if let Some(t) = tint {
                    s = [s[0] * t[0], s[1] * t[1], s[2] * t[2], s[3] * t[3]];
                }
                *o = s;
                u += a;
                v += b;
            }
        }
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
        let g = Gradient::new(g.shape, g.stops.clone(), MixSpace::Oklab, Spread::Pad);
        assert!(g.at(0.5)[0] > 0.36 && g.at(0.5)[0] < 0.42, "{:?}", g.at(0.5));
    }

    fn xorshift(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    fn test_gradients() -> Vec<Gradient> {
        let stops = vec![(0.0, Color::rgb(1.0, 0.2, 0.1)), (0.6, Color::rgba(0.1, 0.4, 1.0, 1.0)), (1.0, Color::WHITE)];
        let shapes = vec![
            GradientShape::Linear { p0: Point::new(3.0, 4.0), p1: Point::new(60.0, 20.0) },
            GradientShape::Radial {
                center: Point::new(20.0, 18.0),
                radius: 30.0,
                focal: Point::new(20.0, 18.0),
                inner: 2.0,
            },
            GradientShape::Radial {
                center: Point::new(20.0, 18.0),
                radius: 30.0,
                focal: Point::new(26.0, 12.0),
                inner: 0.0,
            },
            GradientShape::Conic { center: Point::new(31.0, 17.0), start: 0.4 },
            GradientShape::Mesh {
                points: vec![
                    MeshPoint { pos: Point::new(0.0, 0.0), color: Color::rgb(1.0, 0.0, 0.0), weight: 1.0 },
                    MeshPoint { pos: Point::new(60.0, 40.0), color: Color::rgb(0.0, 0.0, 1.0), weight: 2.0 },
                ],
                power: 2.5,
            },
        ];
        let mut out = Vec::new();
        for sh in shapes {
            for spread in [Spread::Pad, Spread::Repeat, Spread::Reflect] {
                out.push(Gradient::new(sh.clone(), stops.clone(), MixSpace::Oklab, spread));
            }
        }
        out
    }

    #[test]
    fn direct_gradient_spans_match_the_general_shader() {
        let inv = Affine::new([0.9, 0.2, -0.1, 1.1, 3.0, -2.0]);
        for g in test_gradients() {
            for y in [0usize, 7, 33] {
                let mut general = vec![[0.0f32; 4]; 50];
                shade_gradient(&g, &inv, y, 5, &mut general);
                let mut direct = vec![0.0f32; 200];
                shade_gradient_direct(&g, &inv, y, 5, 50, &mut direct);
                for (i, px) in general.iter().enumerate() {
                    assert_eq!(&direct[i * 4..i * 4 + 4], px, "{:?} pixel {i}", g.shape);
                }
            }
        }
    }

    #[test]
    fn uniform_spans_match_coverage_spans_on_random_inputs() {
        let mut seed = 0x1234_5678_9abc_def1u64;
        let img = {
            let mut l = Layer::new(9, 7, 1.0);
            for (i, v) in l.data.iter_mut().enumerate() {
                *v = ((i * 37) % 101) as f32 / 101.0;
            }
            for px in l.data.chunks_exact_mut(4) {
                let a = px[3];
                px[0] *= a;
                px[1] *= a;
                px[2] *= a;
            }
            Arc::new(l)
        };
        let mut sources =
            vec![Source::Solid(Color::rgba(0.9, 0.3, 0.2, 1.0)), Source::Solid(Color::rgba(0.1, 0.8, 0.4, 0.45))];
        sources.extend(test_gradients().into_iter().map(|g| Source::Gradient(Arc::new(g))));
        for filter in [Filter::Nearest, Filter::Bilinear, Filter::Bicubic] {
            sources.push(Source::Pattern(Arc::new(Pattern {
                image: img.clone(),
                transform: Affine::new([0.37, 0.05, -0.04, 0.41, 1.3, 0.2]),
                repeat: true,
                filter,
                tint: Some(Color::rgba(1.0, 0.7, 0.5, 0.8)),
                linear: false,
            })));
        }
        for src in sources {
            for _ in 0..6 {
                let op = [1.0f32, 0.6][(xorshift(&mut seed) * 2.0) as usize];
                let cov = [1.0f32, 0.73, 0.2][(xorshift(&mut seed) * 3.0) as usize];
                let paint = Paint { opacity: op, ..Paint::solid(Color::BLACK).with_source(src.clone()) };
                let shader = Shader::new(&paint, Affine::scale(1.3), 40);
                let y = (xorshift(&mut seed) * 30.0) as usize;
                let (x0, len) = (3usize, 30usize);
                let mut a: Vec<f32> = (0..160).map(|i| ((i * 13) % 17) as f32 / 17.0 * 0.8).collect();
                for px in a.chunks_exact_mut(4) {
                    px[3] = px[3].max(px[0]).max(px[1]).max(px[2]);
                }
                let mut b = a.clone();
                shader.span_uniform(y, x0, len, cov, &mut a);
                shader.span(y, x0, &vec![cov; len], &mut b);
                for (i, (u, v)) in a.iter().zip(&b).enumerate() {
                    assert!((u - v).abs() < 2e-5, "{:?} op {op} cov {cov} index {i}: {u} vs {v}", paint.source);
                }
            }
        }
    }

    #[test]
    fn aligned_image_copies_match_filtered_sampling() {
        let mut l = Layer::new(6, 5, 1.0);
        for (i, v) in l.data.iter_mut().enumerate() {
            *v = ((i * 29) % 97) as f32 / 97.0;
        }
        for px in l.data.chunks_exact_mut(4) {
            let a = px[3];
            px[..3].iter_mut().for_each(|c| *c *= a);
        }
        let img = Arc::new(l);
        for (dx, dy, repeat) in [(0.0, 0.0, false), (2.0, 1.0, false), (-3.0, -2.0, false), (-3.0, 4.0, true)] {
            for filter in [Filter::Bilinear, Filter::Bicubic, Filter::Nearest] {
                let pat = |shift: f64| Pattern {
                    image: img.clone(),
                    transform: Affine::translate((dx + shift, dy)),
                    repeat,
                    filter,
                    tint: None,
                    linear: false,
                };
                for y in 0..8 {
                    let mut fast = vec![[0.0f32; 4]; 10];
                    shade_pattern(&pat(0.0), &Affine::IDENTITY, y, 0, &mut fast);
                    let mut slow = vec![[0.0f32; 4]; 10];
                    shade_pattern(&pat(1e-5), &Affine::IDENTITY, y, 0, &mut slow);
                    for (f, s) in fast.iter().zip(&slow) {
                        for k in 0..4 {
                            assert!((f[k] - s[k]).abs() < 1e-3, "{dx},{dy} {filter:?} row {y}: {f:?} vs {s:?}");
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn mesh_gradient_hits_control_points() {
        let shape = GradientShape::Mesh {
            points: vec![
                MeshPoint { pos: Point::new(0.0, 0.0), color: Color::rgb(1.0, 0.0, 0.0), weight: 1.0 },
                MeshPoint { pos: Point::new(100.0, 0.0), color: Color::rgb(0.0, 0.0, 1.0), weight: 1.0 },
            ],
            power: 2.0,
        };
        let g = Gradient::new(shape, vec![], MixSpace::Oklab, Spread::Pad);
        let mut out = [[0.0f32; 4]; 1];
        shade_gradient(&g, &Affine::IDENTITY, 0, 0, &mut out);
        assert!(out[0][0] > 0.99 && out[0][2] < 0.01, "{:?}", out[0]);
        shade_gradient(&g, &Affine::IDENTITY, 0, 50, &mut out);
        assert!(out[0][0] > 0.2 && out[0][2] > 0.2, "{:?}", out[0]);
    }
}
