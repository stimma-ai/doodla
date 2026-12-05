//! Relief lighting: shading a layer by a height field.
//!
//! The pieces are computed once per call and are public so other crates can use
//! them in their own compositing ([`relief_terms`]):
//!
//! - **normals** from the height field (heights in document units, so slopes do
//!   not change with density);
//! - **cast shadows** from a horizon sweep toward the light: each pixel keeps the
//!   highest shadow line cast by everything between it and the light, found in one
//!   pass by stepping one pixel at a time toward the light (exact for a directional
//!   light, constant cost per pixel at any light angle), softened into a penumbra;
//! - **ambient occlusion** from how far each point sits below the average of its
//!   surroundings at two scales.
//!
//! [`shade_relief`] combines them in linear light with Lambert diffuse, a Blinn
//! highlight, and colored key and ambient light. By default flat areas keep their
//! own color exactly (`keep_flat`), so relief can be added to finished artwork.

use crate::distance::transpose;
use doodla_core::blur::{self, Edge};
use doodla_core::normals::normals_from_height;
use doodla_core::{Field, Layer, color, par};

/// A light. Directions are in canvas coordinates: x right, y down, z toward the viewer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Light {
    /// Where the light comes from in the canvas plane, radians: 0 from the right,
    /// `-PI/2` from the top, `-3PI/4` from the top left.
    pub angle: f64,
    /// Height of the light above the horizon, radians (0 grazing, `PI/2` overhead).
    pub elevation: f64,
    /// A positioned light at `(x, y, z)` in document units (`z` above the surface);
    /// when set it replaces `angle` and `elevation`.
    pub position: Option<[f64; 3]>,
    /// Light color, linear RGB.
    pub color: [f32; 3],
    /// Brightness multiplier.
    pub intensity: f32,
}

impl Default for Light {
    fn default() -> Self {
        Self {
            angle: -0.75 * std::f64::consts::PI,
            elevation: 35f64.to_radians(),
            position: None,
            color: [1.0; 3],
            intensity: 1.0,
        }
    }
}

impl Light {
    /// A directional light from `angle` at `elevation` (radians).
    pub fn directional(angle: f64, elevation: f64) -> Self {
        Self { angle, elevation, ..Default::default() }
    }

    /// Unit vector toward a directional light.
    fn directional_vec(angle: f64, elevation: f64) -> [f32; 3] {
        let (se, ce) = elevation.sin_cos();
        let (sa, ca) = angle.sin_cos();
        [(ce * ca) as f32, (ce * sa) as f32, se as f32]
    }

    /// Unit vector from document point `(x, y)` at height `z` toward the light.
    #[inline]
    pub fn dir_at(&self, x: f64, y: f64, z: f64) -> [f32; 3] {
        match self.position {
            None => Self::directional_vec(self.angle, self.elevation),
            Some([lx, ly, lz]) => {
                let v = [lx - x, ly - y, lz - z];
                let n = (v[0] * v[0] + v[1] * v[1] + v[2] * v[2]).sqrt().max(1e-9);
                [(v[0] / n) as f32, (v[1] / n) as f32, (v[2] / n) as f32]
            }
        }
    }

    /// The direction used for cast shadows: exact for a directional light; for a
    /// positioned light, the direction seen from the middle of `extent`.
    fn shadow_dir(&self, cx: f64, cy: f64) -> [f32; 3] {
        self.dir_at(cx, cy, 0.0)
    }
}

/// How a relief is lit. Lengths are in document units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct ReliefShading {
    /// Multiplies the heights (exaggeration).
    pub strength: f32,
    /// Share of light that comes from everywhere (0..1); the rest is the key light.
    pub ambient: f32,
    /// Ambient light color, linear RGB.
    pub ambient_color: [f32; 3],
    /// Highlight strength.
    pub specular: f32,
    /// Highlight tightness, 0 broad and dull to 1 tight and glassy.
    pub gloss: f32,
    /// How dark cast shadows are, 0..1.
    pub shadow: f32,
    /// Penumbra width.
    pub shadow_softness: f64,
    /// How dark valleys get from ambient occlusion, 0..1.
    pub occlusion: f32,
    /// Size of the valleys occlusion looks for.
    pub occlusion_radius: f64,
    /// Keep flat areas exactly their own color; slopes get lighter or darker.
    pub keep_flat: bool,
    /// Light in linear light (true) or on the encoded values.
    pub linear: bool,
}

impl Default for ReliefShading {
    fn default() -> Self {
        Self {
            strength: 1.0,
            ambient: 0.35,
            ambient_color: [1.0; 3],
            specular: 0.15,
            gloss: 0.35,
            shadow: 0.5,
            shadow_softness: 1.0,
            occlusion: 0.3,
            occlusion_radius: 3.0,
            keep_flat: true,
            linear: true,
        }
    }
}

/// Per-pixel lighting inputs on a layer's grid.
#[derive(Clone, Debug, Default)]
pub struct ReliefTerms {
    /// Pixels across.
    pub width: usize,
    /// Pixels down.
    pub height: usize,
    /// Unit surface normals.
    pub normals: Vec<[f32; 3]>,
    /// Direct light reaching each pixel, 1 lit to 0 fully shadowed.
    pub lit: Vec<f32>,
    /// Ambient light reaching each pixel, 1 open to 0 fully occluded.
    pub open: Vec<f32>,
}

/// Exponent for a Blinn highlight from gloss 0..1.
#[inline]
pub(crate) fn gloss_exponent(gloss: f32) -> f32 {
    (2.0f32).powf(1.0 + 10.0 * gloss.clamp(0.0, 1.0))
}

/// Blinn highlight for normal `n`, light `l`, viewer straight above, with a mild
/// normalization so tighter highlights are brighter.
#[inline]
pub(crate) fn blinn(n: [f32; 3], l: [f32; 3], exp: f32) -> f32 {
    let nl = n[0] * l[0] + n[1] * l[1] + n[2] * l[2];
    if nl <= 0.0 {
        return 0.0;
    }
    let hx = l[0];
    let hy = l[1];
    let hz = l[2] + 1.0;
    let inv = 1.0 / (hx * hx + hy * hy + hz * hz).sqrt().max(1e-6);
    let nh = ((n[0] * hx + n[1] * hy + n[2] * hz) * inv).max(0.0);
    nh.powf(exp) * ((exp + 2.0) / 4.0).sqrt() * nl.min(1.0).sqrt()
}

#[inline]
fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// How far each pixel lies below the shadow line cast toward it, in pixels
/// (positive: in shadow). `hp` holds heights in pixels; `(dx, dy)` points toward the
/// light in the canvas plane and `tan_e` is the tangent of its elevation.
pub fn shadow_depth(hp: &[f32], w: usize, h: usize, dx: f32, dy: f32, tan_e: f32) -> Vec<f32> {
    if dx.abs() < 1e-6 && dy.abs() < 1e-6 {
        return vec![f32::NEG_INFINITY; w * h];
    }
    if dx.abs() > dy.abs() {
        let t = transpose(hp, w, h);
        let d = sweep_rows(&t, h, w, dy, dx, tan_e);
        return transpose(&d, h, w);
    }
    sweep_rows(hp, w, h, dx, dy, tan_e)
}

/// The sweep for lights that are more vertical than horizontal on the canvas
/// (`|dy| >= |dx|`): row after row, starting from the side the light is on.
fn sweep_rows(hp: &[f32], w: usize, h: usize, dx: f32, dy: f32, tan_e: f32) -> Vec<f32> {
    let k = dx / dy.abs();
    let drop = (1.0 + k * k).sqrt() * tan_e;
    let mut out = vec![0.0f32; w * h];
    let mut prev = vec![0.0f32; w];
    let mut cur = vec![0.0f32; w];
    let last = w as isize - 1;
    for i in 0..h {
        let y = if dy < 0.0 { i } else { h - 1 - i };
        let hrow = &hp[y * w..(y + 1) * w];
        let orow = &mut out[y * w..(y + 1) * w];
        if i == 0 {
            cur.copy_from_slice(hrow);
            orow.iter_mut().for_each(|v| *v = f32::NEG_INFINITY);
        } else {
            for x in 0..w {
                let xs = x as f32 + k;
                let x0 = xs.floor();
                let t = xs - x0;
                let i0 = (x0 as isize).clamp(0, last) as usize;
                let i1 = (x0 as isize + 1).clamp(0, last) as usize;
                let m = prev[i0] + (prev[i1] - prev[i0]) * t - drop;
                let hv = hrow[x];
                orow[x] = m - hv;
                cur[x] = hv.max(m);
            }
        }
        std::mem::swap(&mut prev, &mut cur);
    }
    out
}

/// Computes normals, cast shadow and ambient occlusion for `height` (document
/// units) resampled onto the grid of `layer`.
pub fn relief_terms(layer: &Layer, height: &Field, light: &Light, s: &ReliefShading) -> ReliefTerms {
    let hf = height.on_grid_of(layer);
    terms_on_grid(&hf, layer.density, light, s)
}

/// [`relief_terms`] for a height field already on the target grid.
pub(crate) fn terms_on_grid(hf: &Field, density: f64, light: &Light, s: &ReliefShading) -> ReliefTerms {
    let (w, h) = (hf.width, hf.height);
    let normals = normals_from_height(hf, s.strength);
    let k = (density * s.strength as f64) as f32;
    let need_px = s.shadow > 0.0 || s.occlusion > 0.0;
    let hp: Vec<f32> = if need_px { hf.data.iter().map(|v| v * k).collect() } else { Vec::new() };

    let lit = if s.shadow > 0.0 {
        let e = hf.extent;
        let l = light.shadow_dir(e.x + e.w * 0.5, e.y + e.h * 0.5);
        let horiz = (l[0] * l[0] + l[1] * l[1]).sqrt();
        if horiz < 1e-4 || l[2] <= 0.0 {
            vec![1.0; w * h]
        } else {
            let tan_e = l[2] / horiz;
            let soft_px = (s.shadow_softness * density).max(0.5) as f32;
            let ramp = (soft_px * tan_e).max(0.02);
            let depth = shadow_depth(&hp, w, h, l[0], l[1], tan_e);
            let mut amt =
                Field::from_data(w, h, hf.extent, depth.into_iter().map(|d| smoothstep01(d / ramp)).collect());
            blur::gaussian_field(&mut amt, soft_px * 0.5, soft_px * 0.5, Edge::Extend);
            let sh = s.shadow.clamp(0.0, 1.0);
            amt.data.iter().map(|a| 1.0 - sh * a).collect()
        }
    } else {
        vec![1.0; w * h]
    };

    let open = if s.occlusion > 0.0 {
        let r = (s.occlusion_radius * density).max(1.0) as f32;
        let base = Field::from_data(w, h, hf.extent, hp.clone());
        let (b1, b2) = par::join(
            || {
                let mut b = base.clone();
                blur::gaussian_field(&mut b, r, r, Edge::Extend);
                b
            },
            || {
                let mut b = base.clone();
                blur::gaussian_field(&mut b, 3.0 * r, 3.0 * r, Edge::Extend);
                b
            },
        );
        let occ = s.occlusion.clamp(0.0, 1.0);
        let mut out = vec![0.0f32; w * h];
        par::rows_mut(&mut out, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let v = hp[i];
                let depth = 0.6 * (b1.data[i] - v).max(0.0) / r + 0.4 * (b2.data[i] - v).max(0.0) / (3.0 * r);
                *o = 1.0 - occ * smoothstep01(depth * 2.5);
            }
        });
        out
    } else {
        vec![1.0; w * h]
    };
    ReliefTerms { width: w, height: h, normals, lit, open }
}

#[inline]
pub(crate) fn luminance(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

/// Lights `layer` in place by `height` (a field in document units, any grid).
pub fn shade_relief(layer: &mut Layer, height: &Field, light: &Light, s: &ReliefShading) {
    let hf = height.on_grid_of(layer);
    let terms = terms_on_grid(&hf, layer.density, light, s);
    if s.linear {
        color::to_linear_premul(&mut layer.data);
    }
    apply_terms_linear(layer, &hf, &terms, light, s);
    if s.linear {
        color::to_srgb_premul(&mut layer.data);
    }
}

/// Shades `layer` with precomputed terms, in whatever encoding the layer is in.
/// `hf` is the height on the layer's grid (used for positioned lights).
pub fn apply_terms_linear(layer: &mut Layer, hf: &Field, t: &ReliefTerms, light: &Light, s: &ReliefShading) {
    let (w, _h) = (layer.width, layer.height);
    let ext = layer.extent();
    let (cx, cy) = (ext.x + ext.w * 0.5, ext.y + ext.h * 0.5);
    let lref = light.dir_at(cx, cy, 0.0);
    let amb = s.ambient.clamp(0.0, 1.0);
    let dif = 1.0 - amb;
    let lcol = light.color.map(|c| c * light.intensity);
    let acol = s.ambient_color;
    let exp = gloss_exponent(s.gloss);
    let flat = [0.0, 0.0, 1.0];
    // With keep_flat, each channel is divided by what a flat pixel receives, so flat
    // areas keep their exact color even under colored light; slopes facing the key
    // take on its color and slopes facing away the ambient's.
    let norm: [f32; 3] = if s.keep_flat {
        std::array::from_fn(|c| 1.0 / (amb * acol[c] + dif * lcol[c] * lref[2].max(0.0)).max(1e-3))
    } else {
        [1.0; 3]
    };
    let spec_off = if s.keep_flat { s.specular * blinn(flat, lref, exp) } else { 0.0 };
    let positioned = light.position.is_some();
    let density = layer.density;
    let origin = layer.origin;
    let strength = s.strength as f64;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let mut l = lref;
        for x in 0..w {
            let i = y * w + x;
            if positioned {
                let px = origin.0 + (x as f64 + 0.5) / density;
                let py = origin.1 + (y as f64 + 0.5) / density;
                l = light.dir_at(px, py, hf.data[i] as f64 * strength);
            }
            let n = t.normals[i];
            let nl = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
            let lit = t.lit[i];
            let open = t.open[i];
            let spec = s.specular * blinn(n, l, exp) * lit - spec_off;
            let p = &mut row[x * 4..x * 4 + 4];
            let a = p[3];
            for c in 0..3 {
                let light_c = (amb * acol[c] * open + dif * lcol[c] * nl * lit) * norm[c];
                p[c] = (p[c] * light_c + spec * lcol[c] * a).max(0.0);
            }
        }
    });
}

/// Irons a surface's own texture flat where it is pressed: mixes `layer` toward a
/// blurred copy (`radius` pixels) by `amount` times how far each pixel has moved,
/// `height / depth` (0 untouched, 1 fully pressed). This is what a die does to the
/// tooth of a sheet on the face it presses.
pub fn burnish(layer: &mut Layer, height: &Field, depth: f32, amount: f32, radius: f32) {
    if amount <= 0.0 || depth == 0.0 || radius < 0.3 {
        return;
    }
    let hf = height.on_grid_of(layer);
    let mut soft = layer.clone();
    blur::gaussian_layer(&mut soft, radius, radius, Edge::Extend, false);
    let w = layer.width;
    let k = amount.clamp(0.0, 1.0) / depth;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let src = &soft.data[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let t = (hf.data[y * w + x] * k).clamp(0.0, 1.0);
            if t <= 0.0 {
                continue;
            }
            for c in 0..4 {
                let i = x * 4 + c;
                row[i] += (src[i] - row[i]) * t;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::{Color, Rect};

    fn bump(n: usize) -> Field {
        let mut f = Field::new(n, n, Rect::new(0.0, 0.0, n as f64, n as f64));
        let c = n as f32 / 2.0;
        for y in 0..n {
            for x in 0..n {
                let d = ((x as f32 - c).powi(2) + (y as f32 - c).powi(2)).sqrt();
                f.data[y * n + x] = (8.0 - d).clamp(0.0, 4.0);
            }
        }
        f
    }

    #[test]
    fn flat_stays_its_color_and_slopes_change() {
        let n = 48;
        let mut l = Layer::filled(n, n, 1.0, Color::rgb(0.6, 0.5, 0.4));
        let before = l.pixel(2, 2);
        shade_relief(&mut l, &bump(n), &Light::default(), &ReliefShading::default());
        let after = l.pixel(2, 2);
        for c in 0..4 {
            assert!((before[c] - after[c]).abs() < 2e-3, "{before:?} {after:?}");
        }
        // Light from the top left: the upper-left slope is lighter, the lower-right darker.
        let c = n / 2;
        assert!(l.pixel(c - 6, c - 6)[0] > before[0] + 0.05);
        assert!(l.pixel(c + 6, c + 6)[0] < before[0] - 0.05);
    }

    #[test]
    fn shadow_falls_away_from_the_light() {
        // A wall along x = 20; light from the left, low.
        let (w, h) = (64, 8);
        let mut hp = vec![0.0f32; w * h];
        for y in 0..h {
            hp[y * w + 20] = 10.0;
        }
        let tan_e = 0.5;
        let d = shadow_depth(&hp, w, h, -1.0, 0.0, tan_e);
        // Right of the wall: shadowed out to 10 / 0.5 = 20 px.
        assert!(d[4 * w + 30] > 0.0 && d[4 * w + 39] > 0.0);
        assert!(d[4 * w + 42] < 0.0);
        // Left of the wall (light side): lit.
        assert!(d[4 * w + 10] < 0.0);
        // Diagonal light from the top left also works.
        let d = shadow_depth(&hp, w, h, -1.0, -0.3, tan_e);
        assert!(d[4 * w + 30] > 0.0 && d[4 * w + 10] < 0.0);
    }
}
