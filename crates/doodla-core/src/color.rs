//! Color values, transfer functions, perceptual spaces and parsing.
//!
//! Layers store sRGB-encoded premultiplied values. Light-transport ops convert a whole
//! buffer to linear light with [`to_linear_premul`], work, and convert back with
//! [`to_srgb_premul`]. Both are table driven and exact to well under 16-bit precision.

use crate::error::{Error, Result};
use std::sync::OnceLock;

/// A straight-alpha sRGB-encoded color with components nominally in 0..1.
#[derive(Clone, Copy, Debug, PartialEq, Default)]
pub struct Color {
    /// Red.
    pub r: f32,
    /// Green.
    pub g: f32,
    /// Blue.
    pub b: f32,
    /// Alpha.
    pub a: f32,
}

impl Color {
    /// Opaque black.
    pub const BLACK: Color = Color::rgba(0.0, 0.0, 0.0, 1.0);
    /// Opaque white.
    pub const WHITE: Color = Color::rgba(1.0, 1.0, 1.0, 1.0);
    /// Fully transparent.
    pub const TRANSPARENT: Color = Color::rgba(0.0, 0.0, 0.0, 0.0);

    /// A color from 0..1 components.
    pub const fn rgba(r: f32, g: f32, b: f32, a: f32) -> Self {
        Self { r, g, b, a }
    }

    /// An opaque color from 0..1 components.
    pub const fn rgb(r: f32, g: f32, b: f32) -> Self {
        Self { r, g, b, a: 1.0 }
    }

    /// A color from 0..255 bytes.
    pub fn from_u8(r: u8, g: u8, b: u8, a: u8) -> Self {
        Self::rgba(r as f32 / 255.0, g as f32 / 255.0, b as f32 / 255.0, a as f32 / 255.0)
    }

    /// The color as premultiplied `[r, g, b, a]`, the layout layers use.
    pub fn premultiplied(self) -> [f32; 4] {
        [self.r * self.a, self.g * self.a, self.b * self.a, self.a]
    }

    /// The straight-alpha color of a premultiplied pixel.
    pub fn from_premultiplied(p: [f32; 4]) -> Self {
        if p[3] > 0.0 {
            let inv = 1.0 / p[3];
            Self::rgba(p[0] * inv, p[1] * inv, p[2] * inv, p[3])
        } else {
            Self::TRANSPARENT
        }
    }

    /// The same color with a new alpha.
    pub fn with_alpha(self, a: f32) -> Self {
        Self { a, ..self }
    }

    /// Parses `#rgb`, `#rgba`, `#rrggbb`, `#rrggbbaa`, a CSS color name, or
    /// `transparent`. Case and surrounding whitespace are ignored.
    pub fn parse(s: &str) -> Result<Color> {
        let t = s.trim();
        if let Some(hex) = t.strip_prefix('#') {
            return parse_hex(hex).ok_or_else(|| {
                Error::value(format!("'{s}' is not a hex color; use #rgb, #rgba, #rrggbb or #rrggbbaa"))
            });
        }
        let lower = t.to_ascii_lowercase();
        if lower == "transparent" {
            return Ok(Color::TRANSPARENT);
        }
        if let Some(rgb) = crate::color_names::lookup(&lower) {
            return Ok(Color::from_u8((rgb >> 16) as u8, (rgb >> 8) as u8, rgb as u8, 255));
        }
        let hint = crate::op::did_you_mean(&lower, crate::color_names::NAMES.iter().map(|(n, _)| *n));
        Err(Error::lookup(format!("'{s}' is not a color name or hex color.{hint}")))
    }

    /// Builds a color from p5-style numeric arguments under a color mode:
    /// `(gray)`, `(gray, alpha)`, `(a, b, c)` or `(a, b, c, alpha)`.
    pub fn from_p5(args: &[f64], mode: &ColorMode) -> Result<Color> {
        let m = mode.max;
        let n = |v: f64, max: f64| (v / max) as f32;
        match args.len() {
            1 | 2 => {
                let g = n(args[0], if mode.space == ColorSpace::Rgb { m[0] } else { m[2] });
                let a = if args.len() == 2 { n(args[1], m[3]) } else { 1.0 };
                Ok(Color::rgba(g, g, g, a))
            }
            3 | 4 => {
                let a = if args.len() == 4 { n(args[3], m[3]) } else { 1.0 };
                let (x, y, z) = (n(args[0], m[0]), n(args[1], m[1]), n(args[2], m[2]));
                let c = match mode.space {
                    ColorSpace::Rgb => Color::rgb(x, y, z),
                    ColorSpace::Hsb => hsb_to_rgb(x * 360.0, y, z),
                    ColorSpace::Hsl => hsl_to_rgb(x * 360.0, y, z),
                };
                Ok(c.with_alpha(a))
            }
            k => Err(Error::type_(format!("a color takes 1 to 4 numbers, got {k}"))),
        }
    }
}

fn parse_hex(hex: &str) -> Option<Color> {
    let d = |c: u8| (c as char).to_digit(16).map(|v| v as u8);
    let b = hex.as_bytes();
    let short = |i: usize| d(b[i]).map(|v| v * 17);
    let long = |i: usize| Some(d(b[i])? * 16 + d(b[i + 1])?);
    match b.len() {
        3 => Some(Color::from_u8(short(0)?, short(1)?, short(2)?, 255)),
        4 => Some(Color::from_u8(short(0)?, short(1)?, short(2)?, short(3)?)),
        6 => Some(Color::from_u8(long(0)?, long(2)?, long(4)?, 255)),
        8 => Some(Color::from_u8(long(0)?, long(2)?, long(4)?, long(6)?)),
        _ => None,
    }
}

/// The color space numeric color arguments are read in (p5 `colorMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ColorSpace {
    /// Red, green, blue.
    Rgb,
    /// Hue, saturation, brightness.
    Hsb,
    /// Hue, saturation, lightness.
    Hsl,
}

/// p5's color mode: a space and the maximum value of each of the four arguments.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ColorMode {
    /// The space arguments are read in.
    pub space: ColorSpace,
    /// Maximum of each argument (the last is alpha).
    pub max: [f64; 4],
}

impl Default for ColorMode {
    fn default() -> Self {
        Self { space: ColorSpace::Rgb, max: [255.0; 4] }
    }
}

impl ColorMode {
    /// The mode p5 sets with `colorMode(space)`: RGB 255, HSB and HSL as 360/100/100/1.
    pub fn new(space: ColorSpace) -> Self {
        match space {
            ColorSpace::Rgb => Self::default(),
            _ => Self { space, max: [360.0, 100.0, 100.0, 1.0] },
        }
    }
}

// ---------------------------------------------------------------------------
// Transfer functions

/// Exact sRGB decode of one value. Negative values mirror.
#[inline]
pub fn srgb_to_linear(c: f32) -> f32 {
    let a = c.abs();
    let v = if a <= 0.04045 { a / 12.92 } else { ((a + 0.055) / 1.055).powf(2.4) };
    v.copysign(c)
}

/// Exact sRGB encode of one value. Negative values mirror.
#[inline]
pub fn linear_to_srgb(c: f32) -> f32 {
    let a = c.abs();
    let v = if a <= 0.003_130_8 { a * 12.92 } else { 1.055 * a.powf(1.0 / 2.4) - 0.055 };
    v.copysign(c)
}

const LUT_N: usize = 4096;

struct Luts {
    decode: Vec<f32>,
    encode_sqrt: Vec<f32>,
}

fn luts() -> &'static Luts {
    static L: OnceLock<Luts> = OnceLock::new();
    L.get_or_init(|| Luts {
        decode: (0..=LUT_N + 1).map(|i| srgb_to_linear((i as f32 / LUT_N as f32).min(1.0))).collect(),
        encode_sqrt: (0..=LUT_N + 1)
            .map(|i| {
                let u = (i as f32 / LUT_N as f32).min(1.0);
                linear_to_srgb(u * u)
            })
            .collect(),
    })
}

#[inline]
fn lut_lerp(t: &[f32], x: f32) -> f32 {
    let f = x * LUT_N as f32;
    let i = f as usize;
    let fr = f - i as f32;
    t[i] + (t[i + 1] - t[i]) * fr
}

/// Fast sRGB decode (table + linear interpolation inside 0..1, exact outside).
#[inline]
pub fn srgb_to_linear_fast(c: f32) -> f32 {
    if (0.0..=1.0).contains(&c) { lut_lerp(&luts().decode, c) } else { srgb_to_linear(c) }
}

/// Fast sRGB encode (table indexed by the square root, exact outside 0..1).
#[inline]
pub fn linear_to_srgb_fast(c: f32) -> f32 {
    if (0.0..=1.0).contains(&c) { lut_lerp(&luts().encode_sqrt, c.sqrt()) } else { linear_to_srgb(c) }
}

fn convert_premul(px: &mut [f32], f: impl Fn(&[f32], f32) -> f32, t: &[f32]) {
    for p in px.chunks_exact_mut(4) {
        let a = p[3];
        if a > 0.0 && a != 1.0 {
            let inv = 1.0 / a;
            for c in &mut p[..3] {
                *c = f(t, *c * inv) * a;
            }
        } else {
            // Opaque pixels, and zero-alpha pixels carrying additive light, convert directly.
            for c in &mut p[..3] {
                *c = f(t, *c);
            }
        }
    }
}

/// Converts premultiplied sRGB-encoded RGBA in place to premultiplied linear light.
pub fn to_linear_premul(data: &mut [f32]) {
    let t = &luts().decode;
    crate::par::chunks_mut(data, 4 * 4096, |_, c| {
        convert_premul(c, |t, v| if (0.0..=1.0).contains(&v) { lut_lerp(t, v) } else { srgb_to_linear(v) }, t)
    });
}

/// Converts premultiplied linear-light RGBA in place back to premultiplied sRGB-encoded.
pub fn to_srgb_premul(data: &mut [f32]) {
    let t = &luts().encode_sqrt;
    crate::par::chunks_mut(data, 4 * 4096, |_, c| {
        convert_premul(c, |t, v| if (0.0..=1.0).contains(&v) { lut_lerp(t, v.sqrt()) } else { linear_to_srgb(v) }, t)
    });
}

// ---------------------------------------------------------------------------
// Perceptual spaces

/// OKLab coordinates: lightness `l` (0..1) and opponent axes `a`, `b`.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oklab {
    /// Lightness.
    pub l: f32,
    /// Green-red axis.
    pub a: f32,
    /// Blue-yellow axis.
    pub b: f32,
}

/// OKLCH coordinates: lightness, chroma and hue in degrees.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Oklch {
    /// Lightness.
    pub l: f32,
    /// Chroma.
    pub c: f32,
    /// Hue in degrees, 0..360.
    pub h: f32,
}

/// Linear-light sRGB to OKLab.
pub fn linear_to_oklab(r: f32, g: f32, b: f32) -> Oklab {
    let l = 0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b;
    let m = 0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b;
    let s = 0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b;
    let (l, m, s) = (l.cbrt(), m.cbrt(), s.cbrt());
    Oklab {
        l: 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        a: 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        b: 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    }
}

/// OKLab to linear-light sRGB.
pub fn oklab_to_linear(c: Oklab) -> [f32; 3] {
    let l = c.l + 0.396_337_78 * c.a + 0.215_803_76 * c.b;
    let m = c.l - 0.105_561_346 * c.a - 0.063_854_17 * c.b;
    let s = c.l - 0.089_484_18 * c.a - 1.291_485_5 * c.b;
    let (l, m, s) = (l * l * l, m * m * m, s * s * s);
    [
        4.076_741_7 * l - 3.307_711_6 * m + 0.230_969_94 * s,
        -1.268_438 * l + 2.609_757_4 * m - 0.341_319_38 * s,
        -0.004_196_086_3 * l - 0.703_418_6 * m + 1.707_614_7 * s,
    ]
}

impl Color {
    /// This color in OKLab (alpha dropped).
    pub fn to_oklab(self) -> Oklab {
        linear_to_oklab(srgb_to_linear(self.r), srgb_to_linear(self.g), srgb_to_linear(self.b))
    }
    /// A color from OKLab and an alpha.
    pub fn from_oklab(c: Oklab, alpha: f32) -> Color {
        let [r, g, b] = oklab_to_linear(c);
        Color::rgba(linear_to_srgb(r), linear_to_srgb(g), linear_to_srgb(b), alpha)
    }
    /// This color in OKLCH (alpha dropped).
    pub fn to_oklch(self) -> Oklch {
        let o = self.to_oklab();
        let h = o.b.atan2(o.a).to_degrees();
        Oklch { l: o.l, c: o.a.hypot(o.b), h: if h < 0.0 { h + 360.0 } else { h } }
    }
    /// A color from OKLCH and an alpha.
    pub fn from_oklch(c: Oklch, alpha: f32) -> Color {
        let h = c.h.to_radians();
        Color::from_oklab(Oklab { l: c.l, a: c.c * h.cos(), b: c.c * h.sin() }, alpha)
    }
    /// Hue (degrees), saturation and brightness (0..1).
    pub fn to_hsb(self) -> [f32; 3] {
        let max = self.r.max(self.g).max(self.b);
        let min = self.r.min(self.g).min(self.b);
        let d = max - min;
        let s = if max > 0.0 { d / max } else { 0.0 };
        [hue_of(self.r, self.g, self.b, max, d), s, max]
    }
}

fn hue_of(r: f32, g: f32, b: f32, max: f32, d: f32) -> f32 {
    if d <= 0.0 {
        return 0.0;
    }
    let h = if max == r {
        ((g - b) / d).rem_euclid(6.0)
    } else if max == g {
        (b - r) / d + 2.0
    } else {
        (r - g) / d + 4.0
    };
    h * 60.0
}

/// HSB (hue in degrees, saturation and brightness 0..1) to an opaque color.
pub fn hsb_to_rgb(h: f32, s: f32, v: f32) -> Color {
    let f = |n: f32| {
        let k = (n + h / 60.0).rem_euclid(6.0);
        v - v * s * k.min(4.0 - k).clamp(0.0, 1.0)
    };
    Color::rgb(f(5.0), f(3.0), f(1.0))
}

/// HSL (hue in degrees, saturation and lightness 0..1) to an opaque color.
pub fn hsl_to_rgb(h: f32, s: f32, l: f32) -> Color {
    let a = s * l.min(1.0 - l);
    let f = |n: f32| {
        let k = (n + h / 30.0).rem_euclid(12.0);
        l - a * (k - 3.0).min(9.0 - k).clamp(-1.0, 1.0)
    };
    Color::rgb(f(0.0), f(8.0), f(4.0))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn transfer_round_trip_and_fast_paths() {
        for i in 0..=1000 {
            let x = i as f32 / 1000.0;
            assert!((linear_to_srgb(srgb_to_linear(x)) - x).abs() < 1e-5);
            assert!((srgb_to_linear_fast(x) - srgb_to_linear(x)).abs() < 2e-6, "decode {x}");
            assert!((linear_to_srgb_fast(x) - linear_to_srgb(x)).abs() < 2e-6, "encode {x}");
        }
        assert!((srgb_to_linear(0.5) - 0.214_041).abs() < 1e-5);
    }

    #[test]
    fn premultiplied_batch_round_trip() {
        let mut px = vec![0.25, 0.1, 0.4, 0.5, 1.0, 0.5, 0.0, 1.0, 0.0, 0.0, 0.0, 0.0];
        let orig = px.clone();
        to_linear_premul(&mut px);
        // 0.5 straight at alpha 0.5 decodes to 0.214 straight.
        assert!((px[0] / px[3] - srgb_to_linear(0.5)).abs() < 1e-5);
        to_srgb_premul(&mut px);
        for (a, b) in px.iter().zip(&orig) {
            assert!((a - b).abs() < 1e-5);
        }
    }

    #[test]
    fn oklab_reference_values() {
        let w = Color::WHITE.to_oklab();
        assert!((w.l - 1.0).abs() < 1e-3 && w.a.abs() < 1e-3 && w.b.abs() < 1e-3);
        let red = Color::rgb(1.0, 0.0, 0.0).to_oklch();
        assert!((red.l - 0.628).abs() < 2e-3 && (red.c - 0.2577).abs() < 2e-3 && (red.h - 29.23).abs() < 0.2);
        let back = Color::from_oklch(red, 1.0);
        assert!((back.r - 1.0).abs() < 1e-3 && back.g.abs() < 1e-3 && back.b.abs() < 1e-3);
    }

    #[test]
    fn parse_and_p5_args() {
        assert_eq!(Color::parse("#f80").unwrap(), Color::from_u8(255, 136, 0, 255));
        assert_eq!(Color::parse("#11223344").unwrap(), Color::from_u8(0x11, 0x22, 0x33, 0x44));
        assert_eq!(Color::parse(" RebeccaPurple ").unwrap(), Color::from_u8(102, 51, 153, 255));
        let e = Color::parse("bluee").unwrap_err();
        assert!(e.message.contains("blue"), "{}", e.message);
        let m = ColorMode::default();
        assert_eq!(Color::from_p5(&[255.0, 0.0, 0.0], &m).unwrap(), Color::rgb(1.0, 0.0, 0.0));
        assert_eq!(Color::from_p5(&[51.0], &m).unwrap(), Color::rgb(0.2, 0.2, 0.2));
        let hsb = ColorMode::new(ColorSpace::Hsb);
        let c = Color::from_p5(&[120.0, 100.0, 100.0], &hsb).unwrap();
        assert!((c.g - 1.0).abs() < 1e-6 && c.r.abs() < 1e-6);
        let h = Color::rgb(0.0, 0.0, 1.0).to_hsb();
        assert!((h[0] - 240.0).abs() < 1e-4);
        let l = hsl_to_rgb(0.0, 1.0, 0.5);
        assert!((l.r - 1.0).abs() < 1e-6 && l.g.abs() < 1e-6);
    }
}
