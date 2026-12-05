//! Laying a stroke's deposit onto a layer.
//!
//! Transparent media (ink, graphite, charcoal, marker, watercolor) are dyes: a density
//! `d` filters light by `color^d` per channel (Beer-Lambert in the encoded space, where
//! multiplication matches linear light because the transfer curve is close to a power
//! law). A dye covers a fraction `c` of each pixel, so the pixel passes
//! `1 - c + c * color^d`: a partly covered pixel averages light, as the eye and a
//! downsampled final do. On white that gives exactly `color` at density 1, darker where ink pools, and
//! layers multiply where strokes cross. On transparent pixels the same filter becomes
//! a straight color with alpha, so a stroke drawn on its own layer composites back to
//! the identical result. Body media (gouache, pastel, crayon, airbrush) cover what is
//! beneath with their own color.

use doodla_core::{Color, Layer};

/// A stroke's per-pixel deposit over a box of the layer.
#[derive(Clone, Debug, Default)]
pub struct Deposit {
    /// Left pixel of the box.
    pub x0: usize,
    /// Top pixel of the box.
    pub y0: usize,
    /// Box width.
    pub w: usize,
    /// Box height.
    pub h: usize,
    /// Per pixel: `[density, coverage]` for a dye; `[alpha, tint]` for a body color,
    /// where tint shifts it lighter (+) or darker (-); `[strength, 0]` for erasing.
    pub data: Vec<[f32; 2]>,
}

impl Deposit {
    /// A zero deposit over a box.
    pub fn new(x0: usize, y0: usize, w: usize, h: usize) -> Self {
        Self { x0, y0, w, h, data: vec![[0.0; 2]; w * h] }
    }
}

/// How a deposit combines with the layer.
#[derive(Clone, Copy, Debug)]
pub enum Comp {
    /// Transparent dye of this color.
    Dye(Color),
    /// Opaque body color.
    Body(Color),
    /// Removes pigment, revealing transparency or the given ground color.
    Erase(Option<Color>),
}

/// Composites `dep` onto `layer`.
pub fn apply(layer: &mut Layer, dep: &Deposit, comp: Comp) {
    if dep.w == 0 || dep.h == 0 {
        return;
    }
    let stride = layer.width * 4;
    let rows = &mut layer.data[dep.y0 * stride..(dep.y0 + dep.h) * stride];
    let x0 = dep.x0;
    match comp {
        Comp::Dye(c) => {
            let lc = [c.r, c.g, c.b].map(|v| v.clamp(0.002, 1.0).ln());
            doodla_core::par::rows_mut(rows, stride, |ry, row| {
                let src = &dep.data[ry * dep.w..(ry + 1) * dep.w];
                for (k, s) in src.iter().enumerate() {
                    let (d, cv) = (s[0] * c.a, s[1].clamp(0.0, 1.0));
                    if d * cv <= 1e-5 {
                        continue;
                    }
                    let px = &mut row[(x0 + k) * 4..(x0 + k) * 4 + 4];
                    let t = [
                        1.0 - cv * (1.0 - (lc[0] * d).exp()),
                        1.0 - cv * (1.0 - (lc[1] * d).exp()),
                        1.0 - cv * (1.0 - (lc[2] * d).exp()),
                    ];
                    let a_s = 1.0 - t[0].min(t[1]).min(t[2]);
                    let ab = px[3];
                    for ch in 0..3 {
                        px[ch] = px[ch] * t[ch] + (t[ch] - 1.0 + a_s) * (1.0 - ab);
                    }
                    px[3] = a_s + ab * (1.0 - a_s);
                }
            });
        }
        Comp::Body(c) => {
            doodla_core::par::rows_mut(rows, stride, |ry, row| {
                let src = &dep.data[ry * dep.w..(ry + 1) * dep.w];
                for (k, s) in src.iter().enumerate() {
                    let a = (s[0] * c.a).clamp(0.0, 1.0);
                    if a <= 1e-5 {
                        continue;
                    }
                    let tint = s[1];
                    let col = if tint >= 0.0 {
                        [c.r + (1.0 - c.r) * tint, c.g + (1.0 - c.g) * tint, c.b + (1.0 - c.b) * tint]
                    } else {
                        [c.r * (1.0 + tint), c.g * (1.0 + tint), c.b * (1.0 + tint)]
                    };
                    let px = &mut row[(x0 + k) * 4..(x0 + k) * 4 + 4];
                    for ch in 0..3 {
                        px[ch] = col[ch] * a + px[ch] * (1.0 - a);
                    }
                    px[3] = a + px[3] * (1.0 - a);
                }
            });
        }
        Comp::Erase(ground) => {
            let g = ground.map(|g| g.premultiplied());
            doodla_core::par::rows_mut(rows, stride, |ry, row| {
                let src = &dep.data[ry * dep.w..(ry + 1) * dep.w];
                for (k, s) in src.iter().enumerate() {
                    let e = s[0].clamp(0.0, 1.0);
                    if e <= 1e-5 {
                        continue;
                    }
                    let px = &mut row[(x0 + k) * 4..(x0 + k) * 4 + 4];
                    match g {
                        Some(g) => {
                            for ch in 0..4 {
                                px[ch] += (g[ch] - px[ch]) * e;
                            }
                        }
                        None => px.iter_mut().for_each(|v| *v *= 1.0 - e),
                    }
                }
            });
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn one(comp: Comp, bg: Option<Color>, amount: f32) -> [f32; 4] {
        let mut l = match bg {
            Some(c) => Layer::filled(1, 1, 1.0, c),
            None => Layer::new(1, 1, 1.0),
        };
        let mut d = Deposit::new(0, 0, 1, 1);
        d.data[0] = [amount, if matches!(comp, Comp::Dye(_)) { 1.0 } else { 0.0 }];
        apply(&mut l, &d, comp);
        l.pixel(0, 0)
    }

    #[test]
    fn dye_on_white_matches_on_layer_then_composited() {
        let ink = Color::rgba(0.2, 0.3, 0.6, 1.0);
        let direct = one(Comp::Dye(ink), Some(Color::rgba(1.0, 1.0, 1.0, 1.0)), 1.0);
        assert!((direct[0] - 0.2).abs() < 1e-4 && (direct[2] - 0.6).abs() < 1e-4);
        // On its own layer, then over white.
        let p = one(Comp::Dye(ink), None, 1.0);
        let over = [p[0] + (1.0 - p[3]), p[1] + (1.0 - p[3]), p[2] + (1.0 - p[3])];
        for ch in 0..3 {
            assert!((over[ch] - direct[ch]).abs() < 1e-4);
        }
        // Two passes are darker than one.
        let mut l = Layer::filled(1, 1, 1.0, Color::rgba(1.0, 1.0, 1.0, 1.0));
        let mut d = Deposit::new(0, 0, 1, 1);
        d.data[0] = [0.5, 1.0];
        apply(&mut l, &d, Comp::Dye(ink));
        let once = l.pixel(0, 0)[0];
        apply(&mut l, &d, Comp::Dye(ink));
        assert!(l.pixel(0, 0)[0] < once);
    }
}
