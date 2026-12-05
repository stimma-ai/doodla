//! Compositing: source-over with the standard separable and non-separable blend modes.
//!
//! Formulas follow the W3C Compositing and Blending model on sRGB-encoded values, so
//! results match browsers, canvas and image editors. All math is premultiplied.

use crate::error::{Error, Result};
use crate::field::Field;
use crate::layer::Layer;

/// How a source color mixes with the backdrop where both are present.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BlendMode {
    /// Source over backdrop.
    #[default]
    Normal,
    /// Darkens by multiplying.
    Multiply,
    /// Lightens by inverse multiplying.
    Screen,
    /// Multiply or screen, keyed on the backdrop.
    Overlay,
    /// The darker of the two.
    Darken,
    /// The lighter of the two.
    Lighten,
    /// Brightens the backdrop toward the source.
    ColorDodge,
    /// Darkens the backdrop toward the source.
    ColorBurn,
    /// Multiply or screen, keyed on the source.
    HardLight,
    /// A gentle overlay.
    SoftLight,
    /// Absolute difference.
    Difference,
    /// Like difference with lower contrast.
    Exclusion,
    /// Sum of the two (linear dodge).
    Add,
    /// Source hue with backdrop saturation and luminosity.
    Hue,
    /// Source saturation with backdrop hue and luminosity.
    Saturation,
    /// Source hue and saturation with backdrop luminosity.
    Color,
    /// Source luminosity with backdrop hue and saturation.
    Luminosity,
}

impl BlendMode {
    /// Every mode with its name, in a stable order.
    pub const ALL: [(&'static str, BlendMode); 17] = [
        ("normal", BlendMode::Normal),
        ("multiply", BlendMode::Multiply),
        ("screen", BlendMode::Screen),
        ("overlay", BlendMode::Overlay),
        ("darken", BlendMode::Darken),
        ("lighten", BlendMode::Lighten),
        ("color_dodge", BlendMode::ColorDodge),
        ("color_burn", BlendMode::ColorBurn),
        ("hard_light", BlendMode::HardLight),
        ("soft_light", BlendMode::SoftLight),
        ("difference", BlendMode::Difference),
        ("exclusion", BlendMode::Exclusion),
        ("add", BlendMode::Add),
        ("hue", BlendMode::Hue),
        ("saturation", BlendMode::Saturation),
        ("color", BlendMode::Color),
        ("luminosity", BlendMode::Luminosity),
    ];

    /// The mode names, for enum parameters.
    pub const NAMES: [&'static str; 17] = {
        let mut out = [""; 17];
        let mut i = 0;
        while i < 17 {
            out[i] = Self::ALL[i].0;
            i += 1;
        }
        out
    };

    /// Parses a mode name. Accepts `snake_case`, `kebab-case`, `camelCase` and the p5
    /// constants (`MULTIPLY`, `BLEND` for normal, `ADD`).
    pub fn parse(name: &str) -> Result<BlendMode> {
        let key = crate::op::snake_case(name).replace('-', "_");
        let key = if key == "blend" || key == "source_over" { "normal".to_string() } else { key };
        Self::ALL.iter().find(|(n, _)| *n == key).map(|(_, m)| *m).ok_or_else(|| {
            let hint = crate::op::did_you_mean(&key, Self::NAMES.iter().copied());
            Error::value(format!("'{name}' is not a blend mode.{hint}"))
        })
    }

    /// The mode's name.
    pub fn name(self) -> &'static str {
        Self::ALL.iter().find(|(_, m)| *m == self).map(|(n, _)| *n).unwrap_or("normal")
    }

    fn separable(self) -> bool {
        !matches!(self, BlendMode::Hue | BlendMode::Saturation | BlendMode::Color | BlendMode::Luminosity)
    }
}

#[inline]
fn blend_channel(mode: BlendMode, b: f32, s: f32) -> f32 {
    match mode {
        BlendMode::Normal => s,
        BlendMode::Multiply => b * s,
        BlendMode::Screen => b + s - b * s,
        BlendMode::Overlay => hard_light(s, b),
        BlendMode::Darken => b.min(s),
        BlendMode::Lighten => b.max(s),
        BlendMode::ColorDodge => {
            if b <= 0.0 {
                0.0
            } else if s >= 1.0 {
                1.0
            } else {
                (b / (1.0 - s)).min(1.0)
            }
        }
        BlendMode::ColorBurn => {
            if b >= 1.0 {
                1.0
            } else if s <= 0.0 {
                0.0
            } else {
                1.0 - ((1.0 - b) / s).min(1.0)
            }
        }
        BlendMode::HardLight => hard_light(b, s),
        BlendMode::SoftLight => {
            if s <= 0.5 {
                b - (1.0 - 2.0 * s) * b * (1.0 - b)
            } else {
                let d = if b <= 0.25 { ((16.0 * b - 12.0) * b + 4.0) * b } else { b.max(0.0).sqrt() };
                b + (2.0 * s - 1.0) * (d - b)
            }
        }
        BlendMode::Difference => (b - s).abs(),
        BlendMode::Exclusion => b + s - 2.0 * b * s,
        BlendMode::Add => b + s,
        _ => s,
    }
}

#[inline]
fn hard_light(b: f32, s: f32) -> f32 {
    if s <= 0.5 {
        b * 2.0 * s
    } else {
        let t = 2.0 * s - 1.0;
        b + t - b * t
    }
}

#[inline]
fn lum(c: [f32; 3]) -> f32 {
    0.3 * c[0] + 0.59 * c[1] + 0.11 * c[2]
}

fn clip_color(c: [f32; 3]) -> [f32; 3] {
    let l = lum(c);
    let n = c[0].min(c[1]).min(c[2]);
    let x = c[0].max(c[1]).max(c[2]);
    let mut out = c;
    if n < 0.0 && l - n > 0.0 {
        for v in &mut out {
            *v = l + (*v - l) * l / (l - n);
        }
    }
    if x > 1.0 && x - l > 0.0 {
        for v in &mut out {
            *v = l + (*v - l) * (1.0 - l) / (x - l);
        }
    }
    out
}

fn set_lum(c: [f32; 3], l: f32) -> [f32; 3] {
    let d = l - lum(c);
    clip_color([c[0] + d, c[1] + d, c[2] + d])
}

fn sat(c: [f32; 3]) -> f32 {
    c[0].max(c[1]).max(c[2]) - c[0].min(c[1]).min(c[2])
}

fn set_sat(c: [f32; 3], s: f32) -> [f32; 3] {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    if max > min {
        let k = s / (max - min);
        [(c[0] - min) * k, (c[1] - min) * k, (c[2] - min) * k]
    } else {
        [0.0; 3]
    }
}

fn blend_nonseparable(mode: BlendMode, b: [f32; 3], s: [f32; 3]) -> [f32; 3] {
    match mode {
        BlendMode::Hue => set_lum(set_sat(s, sat(b)), lum(b)),
        BlendMode::Saturation => set_lum(set_sat(b, sat(s)), lum(b)),
        BlendMode::Color => set_lum(s, lum(b)),
        _ => set_lum(b, lum(s)),
    }
}

/// Composites one premultiplied source pixel onto a premultiplied backdrop pixel.
/// `cover` scales the source (opacity times mask).
#[inline]
pub fn composite_pixel(mode: BlendMode, dst: &mut [f32], src: &[f32], cover: f32) {
    let sa = src[3] * cover;
    if sa == 0.0 && mode != BlendMode::Add {
        return;
    }
    let ba = dst[3];
    if mode == BlendMode::Normal {
        let k = 1.0 - sa;
        for i in 0..3 {
            dst[i] = src[i] * cover + dst[i] * k;
        }
        dst[3] = sa + ba * k;
        return;
    }
    // Straight colors for the blend function.
    let sinv = if src[3] > 0.0 { 1.0 / src[3] } else { 0.0 };
    let binv = if ba > 0.0 { 1.0 / ba } else { 0.0 };
    let cs = [src[0] * sinv, src[1] * sinv, src[2] * sinv];
    let cb = [dst[0] * binv, dst[1] * binv, dst[2] * binv];
    let mixed = if mode.separable() {
        [blend_channel(mode, cb[0], cs[0]), blend_channel(mode, cb[1], cs[1]), blend_channel(mode, cb[2], cs[2])]
    } else {
        blend_nonseparable(mode, cb, cs)
    };
    let both = sa * ba;
    for i in 0..3 {
        dst[i] = cs[i] * sa * (1.0 - ba) + dst[i] * (1.0 - sa) + both * mixed[i];
    }
    dst[3] = sa + ba - both;
}

/// Options for [`composite`].
#[derive(Clone, Copy, Debug)]
pub struct Composite<'a> {
    /// Blend mode.
    pub mode: BlendMode,
    /// Overall opacity, 0..1.
    pub opacity: f32,
    /// Source position relative to the destination, in destination pixels.
    pub offset: (i64, i64),
    /// Optional coverage mask sampled at destination pixel centers in document units.
    pub mask: Option<&'a Field>,
}

impl Default for Composite<'_> {
    fn default() -> Self {
        Self { mode: BlendMode::Normal, opacity: 1.0, offset: (0, 0), mask: None }
    }
}

/// Composites `src` onto `dst`. Pixels of `src` outside `dst` are ignored. Both layers
/// should share a density; the source is not resampled.
pub fn composite(dst: &mut Layer, src: &Layer, opts: &Composite) {
    let (dx, dy) = opts.offset;
    let w = dst.width;
    let x0 = dx.max(0) as usize;
    let x1 = (dx + src.width as i64).clamp(0, w as i64) as usize;
    if x0 >= x1 {
        return;
    }
    let mask = opts.mask.map(|m| m.on_grid_of(dst));
    crate::par::rows_mut(&mut dst.data, w * 4, |y, row| {
        let sy = y as i64 - dy;
        if sy < 0 || sy >= src.height as i64 {
            return;
        }
        let srow = src.row(sy as usize);
        for x in x0..x1 {
            let sx = (x as i64 - dx) as usize;
            let mut cover = opts.opacity;
            if let Some(m) = &mask {
                cover *= m.data[y * w + x].clamp(0.0, 1.0);
            }
            composite_pixel(opts.mode, &mut row[x * 4..x * 4 + 4], &srow[sx * 4..sx * 4 + 4], cover);
        }
    });
}

/// Mixes `processed` back toward `original` by a per-pixel weight in 0..1 (1 keeps
/// `processed`). This is how filters honor `mask=` and `amount=`.
pub fn mix_by(processed: &mut Layer, original: &Layer, weight: &(dyn Fn(usize, usize) -> f32 + Sync)) {
    let w = processed.width;
    crate::par::rows_zip_mut(&mut processed.data, w * 4, &original.data, w * 4, |y, out, orig| {
        for x in 0..w {
            let t = weight(x, y).clamp(0.0, 1.0);
            if t >= 1.0 {
                continue;
            }
            for c in 0..4 {
                let i = x * 4 + c;
                out[i] = orig[i] + (out[i] - orig[i]) * t;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Color;

    fn one(mode: BlendMode, b: Color, s: Color) -> Color {
        let mut d = b.premultiplied();
        composite_pixel(mode, &mut d, &s.premultiplied(), 1.0);
        Color::from_premultiplied(d)
    }

    fn close(a: Color, b: Color) -> bool {
        (a.r - b.r).abs() < 1e-5 && (a.g - b.g).abs() < 1e-5 && (a.b - b.b).abs() < 1e-5 && (a.a - b.a).abs() < 1e-5
    }

    #[test]
    fn source_over() {
        let r = one(BlendMode::Normal, Color::rgb(0.0, 0.0, 1.0), Color::rgba(1.0, 0.0, 0.0, 0.5));
        assert!(close(r, Color::rgb(0.5, 0.0, 0.5)));
        let r = one(BlendMode::Normal, Color::TRANSPARENT, Color::rgba(1.0, 0.5, 0.0, 0.5));
        assert!(close(r, Color::rgba(1.0, 0.5, 0.0, 0.5)));
    }

    #[test]
    fn separable_modes_on_opaque() {
        let b = Color::rgb(0.25, 0.5, 0.75);
        let s = Color::rgb(0.5, 0.5, 0.5);
        assert!(close(one(BlendMode::Multiply, b, s), Color::rgb(0.125, 0.25, 0.375)));
        assert!(close(one(BlendMode::Screen, b, s), Color::rgb(0.625, 0.75, 0.875)));
        assert!(close(one(BlendMode::Difference, b, s), Color::rgb(0.25, 0.0, 0.25)));
        assert!(close(one(BlendMode::Darken, b, s), Color::rgb(0.25, 0.5, 0.5)));
        assert!(close(one(BlendMode::Add, b, s), Color::rgb(0.75, 1.0, 1.25)));
        // Overlay with mid gray source leaves... it is keyed on backdrop: 2*b*s for b<=.5.
        assert!(close(one(BlendMode::Overlay, b, s), Color::rgb(0.25, 0.5, 0.75)));
        assert!(close(one(BlendMode::SoftLight, b, s), b));
        assert!(close(one(BlendMode::ColorDodge, b, Color::rgb(0.5, 0.5, 0.5)), Color::rgb(0.5, 1.0, 1.0)));
        assert!(close(one(BlendMode::ColorBurn, b, Color::rgb(0.5, 0.5, 0.5)), Color::rgb(0.0, 0.0, 0.5)));
    }

    #[test]
    fn nonseparable_preserve_luminosity() {
        let b = Color::rgb(0.2, 0.4, 0.6);
        let s = Color::rgb(0.9, 0.1, 0.1);
        let l = lum([b.r, b.g, b.b]);
        for m in [BlendMode::Hue, BlendMode::Saturation, BlendMode::Color] {
            let r = one(m, b, s);
            assert!((lum([r.r, r.g, r.b]) - l).abs() < 1e-5, "{m:?}");
        }
        let r = one(BlendMode::Luminosity, b, s);
        assert!((lum([r.r, r.g, r.b]) - lum([s.r, s.g, s.b])).abs() < 1e-5);
    }

    #[test]
    fn layer_composite_with_offset_opacity_and_mask() {
        let mut dst = Layer::filled(4, 4, 1.0, Color::WHITE);
        let src = Layer::filled(2, 2, 1.0, Color::BLACK);
        let mut mask = Field::like_layer(&dst);
        mask.data.iter_mut().enumerate().for_each(|(i, v)| *v = if i % 4 < 2 { 1.0 } else { 0.0 });
        composite(&mut dst, &src, &Composite { opacity: 0.5, offset: (1, 1), mask: Some(&mask), ..Default::default() });
        assert_eq!(dst.pixel(0, 0), [1.0; 4]);
        assert_eq!(dst.pixel(1, 1), [0.5, 0.5, 0.5, 1.0]);
        assert_eq!(dst.pixel(2, 1), [1.0; 4]);
        assert_eq!(BlendMode::parse("colorDodge").unwrap(), BlendMode::ColorDodge);
        assert_eq!(BlendMode::parse("BLEND").unwrap(), BlendMode::Normal);
        assert!(BlendMode::parse("multipy").unwrap_err().message.contains("multiply"));
    }
}
