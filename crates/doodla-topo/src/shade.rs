//! Shaded relief and hypsometric tints.

use doodla_core::color::{Oklab, linear_to_oklab, linear_to_srgb, oklab_to_linear, srgb_to_linear};
use doodla_core::{Color, Field, Layer, par};

/// How the relief shading is put on the layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum ShadeStyle {
    /// Darkens slopes turned from the light and lightens those facing it.
    Multiply,
    /// Replaces the layer with the gray shaded relief alone.
    Gray,
    /// Cartographic relief: cool blue-gray shadows, warm light, hazier lowlands.
    Swiss,
}

/// Settings for [`hillshade`].
#[derive(Clone, Copy, Debug)]
pub struct Shade {
    /// Direction the light comes from in the page plane, radians clockwise from +x.
    pub angle: f64,
    /// Height of the light above the horizon, radians.
    pub elevation: f64,
    /// Document units of rise per unit of the field.
    pub z_scale: f64,
    /// 0 none, 1 full.
    pub strength: f32,
    /// How the shading is applied.
    pub style: ShadeStyle,
    /// Shadow color (multiplied in).
    pub shadow: [f32; 3],
    /// Light color (mixed toward).
    pub light: [f32; 3],
    /// Lowest and highest field value, for the haze of the Swiss style.
    pub range: (f32, f32),
}

/// The field resampled onto the layer's pixel grid.
pub fn on_layer(f: &Field, layer: &Layer) -> Field {
    f.on_grid_of(layer)
}

/// The lit factor at every pixel: 1 on flat ground, below 1 on slopes turned away
/// from the light, above 1 on slopes facing it.
pub fn lit(h: &Field, s: &Shade) -> Vec<f32> {
    let (w, hh) = (h.width, h.height);
    let dx = h.extent.w / w as f64;
    let dy = h.extent.h / hh as f64;
    let (sa, ca) = s.angle.sin_cos();
    let (se, ce) = s.elevation.sin_cos();
    let l = [(ca * ce) as f32, (sa * ce) as f32, se as f32];
    let flat = (se as f32).max(1e-3);
    let kx = (s.z_scale / (2.0 * dx)) as f32;
    let ky = (s.z_scale / (2.0 * dy)) as f32;
    let mut out = vec![0.0f32; w * hh];
    par::rows_mut(&mut out, w, |y, row| {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(hh - 1);
        let fy = if yp - ym == 2 { 1.0 } else { 2.0 };
        for x in 0..w {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let fx = if xp - xm == 2 { 1.0 } else { 2.0 };
            let gx = (h.data[y * w + xp] - h.data[y * w + xm]) * kx * fx;
            let gy = (h.data[yp * w + x] - h.data[ym * w + x]) * ky * fy;
            let inv = 1.0 / (gx * gx + gy * gy + 1.0).sqrt();
            let d = (-gx * l[0] - gy * l[1] + l[2]) * inv;
            row[x] = d.max(0.0) / flat;
        }
    });
    out
}

/// Shades `layer` by the relief of `h` (on the layer's grid).
pub fn hillshade(layer: &mut Layer, h: &Field, s: &Shade) {
    let lit = lit(h, s);
    let w = layer.width;
    let k = s.strength;
    let flat = (s.elevation.sin() as f32).max(1e-3);
    let (lo, hi) = s.range;
    let span = (hi - lo).max(1e-9);
    let haze = [0.80f32, 0.84, 0.86];
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let v = lit[y * w + x];
            let px = &mut row[x * 4..x * 4 + 4];
            let a = px[3];
            match s.style {
                ShadeStyle::Gray => {
                    // The classic gray relief: the cosine of the angle to the light.
                    let g = (v * flat).clamp(0.0, 1.0) * 0.92 + 0.04;
                    let g = g * k + 0.5 * (1.0 - k);
                    px[0] = g;
                    px[1] = g;
                    px[2] = g;
                    px[3] = 1.0;
                }
                _ => {
                    if a <= 0.0 {
                        continue;
                    }
                    let dark = ((1.0 - v).clamp(0.0, 1.0) * k).min(1.0);
                    let light = ((v - 1.0).clamp(0.0, 1.0 / flat - 1.0) * k * 0.7).min(1.0);
                    let t = if s.style == ShadeStyle::Swiss {
                        ((h.data[y * w + x] - lo) / span).clamp(0.0, 1.0)
                    } else {
                        1.0
                    };
                    for c in 0..3 {
                        let mut col = px[c] / a;
                        col *= 1.0 - dark * (1.0 - s.shadow[c]);
                        col += (s.light[c] - col) * light;
                        if s.style == ShadeStyle::Swiss {
                            // Aerial perspective: low ground recedes into a pale haze.
                            col += (haze[c] - col) * (1.0 - t) * 0.22 * k;
                        }
                        px[c] = col.max(0.0) * a;
                    }
                }
            }
        }
    });
}

/// A color ramp sampled in OKLab, looked up by a value in 0..1.
pub struct Ramp {
    lut: Vec<[f32; 3]>,
}

impl Ramp {
    /// A ramp through `stops` (`(position 0..1, sRGB color)`), sorted by position.
    pub fn new(stops: &[(f32, [f32; 3])]) -> Self {
        let n = 1024;
        let labs: Vec<(f32, Oklab)> = stops
            .iter()
            .map(|&(t, c)| (t, linear_to_oklab(srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]))))
            .collect();
        let lut = (0..n)
            .map(|i| {
                let t = i as f32 / (n - 1) as f32;
                let j = labs.iter().position(|s| s.0 >= t).unwrap_or(labs.len() - 1);
                let lab = if j == 0 {
                    labs[0].1
                } else {
                    let (t0, a) = labs[j - 1];
                    let (t1, b) = labs[j];
                    let u = if t1 > t0 { ((t - t0) / (t1 - t0)).clamp(0.0, 1.0) } else { 1.0 };
                    Oklab { l: a.l + (b.l - a.l) * u, a: a.a + (b.a - a.a) * u, b: a.b + (b.b - a.b) * u }
                };
                let lin = oklab_to_linear(lab);
                [linear_to_srgb(lin[0]), linear_to_srgb(lin[1]), linear_to_srgb(lin[2])]
            })
            .collect();
        Ramp { lut }
    }

    /// A ramp through evenly spaced colors.
    pub fn even(colors: &[Color]) -> Self {
        let n = colors.len().max(2);
        let stops: Vec<(f32, [f32; 3])> = (0..n)
            .map(|i| {
                let c = colors[i.min(colors.len() - 1)];
                (i as f32 / (n - 1) as f32, [c.r, c.g, c.b])
            })
            .collect();
        Ramp::new(&stops)
    }

    /// The color at `t` (clamped to 0..1).
    #[inline]
    pub fn at(&self, t: f32) -> [f32; 3] {
        let n = self.lut.len();
        let i = (t.clamp(0.0, 1.0) * (n - 1) as f32).round() as usize;
        self.lut[i.min(n - 1)]
    }
}

fn hex(s: &str) -> [f32; 3] {
    let v = u32::from_str_radix(s.trim_start_matches('#'), 16).unwrap_or(0);
    [((v >> 16) & 255) as f32 / 255.0, ((v >> 8) & 255) as f32 / 255.0, (v & 255) as f32 / 255.0]
}

/// The land palettes by name: elevation 0..1 (sea level to the top) to color.
pub const PALETTES: [&str; 5] = ["atlas", "relief", "arid", "alpine", "gray"];

/// The land ramp for a named palette.
pub fn land_ramp(name: &str) -> Ramp {
    let stops: &[(f32, &str)] = match name {
        // Lush lowland greens through straw and tan to russet uplands and pale summits,
        // as on a school atlas.
        "atlas" => &[
            (0.00, "#4f8a4c"),
            (0.07, "#6e9e57"),
            (0.18, "#a3bd72"),
            (0.32, "#dbd593"),
            (0.46, "#e2c182"),
            (0.60, "#c99b66"),
            (0.74, "#a8744f"),
            (0.86, "#8f6a58"),
            (0.94, "#bdb2a8"),
            (1.00, "#f5f3ef"),
        ],
        // Quiet, pale tints that let shaded relief carry the form.
        "relief" => &[(0.00, "#b7c79d"), (0.20, "#d3d8ac"), (0.45, "#e6dfbf"), (0.70, "#ebe3d3"), (1.00, "#fbfaf6")],
        // Desert: sand and ochre to burnt rock.
        "arid" => &[
            (0.00, "#d8c89a"),
            (0.25, "#e2c992"),
            (0.50, "#d2a56d"),
            (0.75, "#a9785a"),
            (0.90, "#8c6656"),
            (1.00, "#cdbfb2"),
        ],
        // Valley meadows, dark forest, bare rock, snow.
        "alpine" => &[
            (0.00, "#8db36b"),
            (0.18, "#5f8f4e"),
            (0.38, "#4d7343"),
            (0.55, "#8a8a6a"),
            (0.70, "#a39a8c"),
            (0.82, "#c9c4be"),
            (0.88, "#f2f3f5"),
            (1.00, "#ffffff"),
        ],
        _ => &[(0.0, "#3a3a3a"), (1.0, "#f2f2f2")],
    };
    let s: Vec<(f32, [f32; 3])> = stops.iter().map(|&(t, c)| (t, hex(c))).collect();
    Ramp::new(&s)
}

/// The water ramp: shallow (0) to the deepest (1).
pub fn water_ramp() -> Ramp {
    let stops: Vec<(f32, [f32; 3])> =
        [(0.0, "#cfe8f3"), (0.15, "#a9d4ec"), (0.45, "#6fa9d6"), (0.75, "#3f7bb8"), (1.0, "#27588f")]
            .iter()
            .map(|&(t, c)| (t, hex(c)))
            .collect();
    Ramp::new(&stops)
}

/// Settings for [`tint`].
pub struct Tint {
    /// Land colors, from sea level (or `low`) to `high`.
    pub land: Ramp,
    /// Water colors, shallow to deep; `None` tints water like the lowest land.
    pub water: Option<Ramp>,
    /// Field value of sea level.
    pub sea_level: f32,
    /// Field value at the top of the land ramp.
    pub high: f32,
    /// Field value at the deepest water (or the bottom of the land ramp without water).
    pub low: f32,
    /// Band height for stepped tints, in field units; 0 for smooth.
    pub step: f32,
}

/// Paints the layer with elevation tints.
pub fn tint(layer: &mut Layer, h: &Field, t: &Tint) {
    let w = layer.width;
    let up = (t.high - t.sea_level).max(1e-9);
    let down = (t.sea_level - t.low).max(1e-9);
    let base = if t.water.is_some() { t.sea_level } else { t.low.min(t.sea_level) };
    let span = (t.high - base).max(1e-9);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let mut z = h.data[y * w + x];
            if t.step > 0.0 {
                // Each band takes the color of its middle.
                let k = ((z - t.sea_level) / t.step).floor();
                z = t.sea_level + (k + 0.5) * t.step;
                if z > t.high {
                    z = t.high;
                }
            }
            let c = match &t.water {
                Some(water) if h.data[y * w + x] < t.sea_level => water.at((t.sea_level - z) / down),
                _ => {
                    let _ = up;
                    t.land.at((z - base) / span)
                }
            };
            row[x * 4] = c[0];
            row[x * 4 + 1] = c[1];
            row[x * 4 + 2] = c[2];
            row[x * 4 + 3] = 1.0;
        }
    });
}
