//! Shaded materials built on the relief core: polished metals, glossy plastic and
//! enamel, inflated letterforms, clear gel, holographic films, wax seals and clay.
//!
//! Each material is a height profile and a [`Surface`] parameter set shaded by the
//! same [`Shader`] as foil and spot gloss. What differs is numbers, plus a few
//! per-pixel inputs: the artwork under an enamel fill, the scene refracted through a
//! gel, the film color of a holographic foil. The common steps live here:
//!
//! - a [`Window`] around the shape (with its exact signed distance) so work scales
//!   with the shape, not the sheet;
//! - heights: a bevel profile ([`bevel_heights`]) or an inflated dome
//!   ([`dome_heights`], a membrane inflated over the shape: strokes become round tubes
//!   and thick parts rise higher, smoothly through every junction);
//! - the ground: the relief's own cast shadow and contact occlusion on the sheet,
//!   plus an optional soft drop shadow ([`Drop`]), all in linear light.

use crate::distance::{signed_distance_bounded_px, signed_distance_px};
use crate::height::{HeightSpec, Profile, heights_from_px_buf};
use crate::light::{self, Light, ReliefShading, ReliefTerms, fast_blur_1ch, sub_extent, to_linear_sub, to_srgb_sub};
use crate::surface::{Environment, Geo, HORIZON, PreparedEnv, STUDIO, Shader, Surface, View, composite};
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::{Field, Layer, Rect, color, par, rng};

#[inline]
fn smooth(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

// ---------------------------------------------------------------------------
// The working window

/// The part of a layer a raised shape and its shadows touch, with the shape's
/// coverage and exact signed distance (pixels, positive inside) on it.
pub(crate) struct Window {
    pub x0: usize,
    pub y0: usize,
    pub bw: usize,
    pub bh: usize,
    pub cov: Vec<f32>,
    pub sd: Vec<f32>,
}

impl Window {
    /// The window around `cov` (the layer's grid) padded by `pad` pixels, or `None`
    /// when the shape is empty.
    pub fn new(cov: &[f32], w: usize, h: usize, pad: f32) -> Option<Self> {
        let bd = signed_distance_bounded_px(cov, w, h, pad);
        if bd.empty && !bd.exterior_inside {
            return None;
        }
        let (x0, y0, bw, bh) = if bd.empty { (0, 0, w, h) } else { (bd.x0, bd.y0, bd.bw, bd.bh) };
        let mut sub = vec![0.0f32; bw * bh];
        for ly in 0..bh {
            let src = &cov[(y0 + ly) * w + x0..(y0 + ly) * w + x0 + bw];
            sub[ly * bw..(ly + 1) * bw].copy_from_slice(src);
        }
        // The window holds every edge plus the pad, so distances measured inside it
        // are exact; deep interiors need them for domes.
        let sd = if bd.empty { vec![(w + h) as f32; bw * bh] } else { signed_distance_px(&sub, bw, bh) };
        Some(Self { x0, y0, bw, bh, cov: sub, sd })
    }

    /// The window's rectangle in document units.
    pub fn extent(&self, layer: &Layer) -> Rect {
        sub_extent(layer, self.x0, self.y0, self.bw, self.bh)
    }

    /// Largest inside distance, in pixels.
    pub fn max_inside(&self) -> f32 {
        self.sd.iter().fold(0.0f32, |a, &b| a.max(b))
    }
}

/// Heights (document units) of a bevel: `profile` rising over `bevel` to `depth`.
pub(crate) fn bevel_heights(win: &Window, density: f64, profile: Profile, bevel: f64, depth: f64) -> Vec<f32> {
    // A little softening keeps mirror bevels from sparkling along stepped edges.
    let spec = HeightSpec { profile, width: bevel, depth, soften: 1.5 / density, offset: 0.0 };
    heights_from_px_buf(&win.sd, win.bw, win.bh, density as f32, &spec)
}

/// Solves a membrane inflated over `inside` (Poisson's equation with a uniform load,
/// zero at the outline) on a `w x h` grid, coarse to fine: each level starts from the
/// level below and relaxes, so broad shapes converge as fast as thin strokes.
fn membrane(inside: &[f32], w: usize, h: usize, level: usize) -> Vec<f32> {
    let coarse = if w >= 24 && h >= 24 {
        let (cw, ch) = (w.div_ceil(2), h.div_ceil(2));
        let mut small = vec![0.0f32; cw * ch];
        par::rows_mut(&mut small, cw, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let (x0, y0) = (2 * x, 2 * y);
                let (x1, y1) = ((x0 + 1).min(w - 1), (y0 + 1).min(h - 1));
                *o = 0.25 * (inside[y0 * w + x0] + inside[y0 * w + x1] + inside[y1 * w + x0] + inside[y1 * w + x1]);
            }
        });
        let solved = membrane(&small, cw, ch, level + 1);
        Some((solved, cw, ch))
    } else {
        None
    };
    // Start from the coarse solution (heights scale with the square of the grid step).
    let mut cur = vec![0.0f32; w * h];
    if let Some((s, cw, ch)) = &coarse {
        par::rows_mut(&mut cur, w, |y, row| {
            let gy = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (*ch - 1) as f32);
            let (j0, ty) = (gy.floor() as usize, gy - gy.floor());
            let j1 = (j0 + 1).min(ch - 1);
            for (x, o) in row.iter_mut().enumerate() {
                if inside[y * w + x] < 0.5 {
                    continue;
                }
                let gx = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, (*cw - 1) as f32);
                let (i0, tx) = (gx.floor() as usize, gx - gx.floor());
                let i1 = (i0 + 1).min(cw - 1);
                let a = s[j0 * cw + i0] + (s[j0 * cw + i1] - s[j0 * cw + i0]) * tx;
                let b = s[j1 * cw + i0] + (s[j1 * cw + i1] - s[j1 * cw + i0]) * tx;
                *o = 4.0 * (a + (b - a) * ty);
            }
        });
    }
    // Coarser levels are cheap, so they relax longer; the finest only polishes.
    let iters = if coarse.is_none() {
        4 * w.max(h)
    } else if level == 0 {
        30
    } else {
        80
    };
    let mut next = cur.clone();
    for _ in 0..iters {
        par::rows_mut(&mut next, w, |y, row| {
            let up = if y > 0 { Some(&cur[(y - 1) * w..y * w]) } else { None };
            let dn = if y + 1 < h { Some(&cur[(y + 1) * w..(y + 2) * w]) } else { None };
            let c = &cur[y * w..(y + 1) * w];
            let m = &inside[y * w..(y + 1) * w];
            for x in 0..w {
                if m[x] < 0.5 {
                    row[x] = 0.0;
                    continue;
                }
                let l = if x > 0 { c[x - 1] } else { 0.0 };
                let r = if x + 1 < w { c[x + 1] } else { 0.0 };
                let u = up.map_or(0.0, |u| u[x]);
                let d = dn.map_or(0.0, |d| d[x]);
                // Weighted Jacobi on the 5-point Laplacian with a unit load.
                let target = 0.25 * (l + r + u + d + 1.0);
                row[x] = c[x] + 0.9 * (target - c[x]);
            }
        });
        std::mem::swap(&mut cur, &mut next);
    }
    cur
}

/// Heights (document units) of an inflated dome over the window's shape: a
/// membrane solution taken to the square root, so a stroke of half-width `a`
/// becomes a round tube of height `puff * a` and broad shapes swell higher, with
/// no creases where strokes meet.
pub(crate) fn dome_heights(win: &Window, density: f64, puff: f32) -> Vec<f32> {
    let (w, h) = (win.bw, win.bh);
    let inside: Vec<f32> = win.sd.iter().map(|&d| if d > 0.0 { 1.0 } else { 0.0 }).collect();
    let m = membrane(&inside, w, h, 0);
    let k = puff / density as f32;
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let d = win.sd[i];
            if d <= -1.0 {
                continue;
            }
            // Near the outline, follow the exact sub-pixel distance with a quarter
            // circle of the local radius, so the silhouette is smooth.
            let tube = (2.0 * m[i]).max(0.0).sqrt();
            let a = tube.max(0.75);
            let dd = (d + 0.5).max(0.0);
            let edge = (2.0 * a * dd - dd * dd).max(0.0).sqrt().min(a);
            let t = smooth(dd / 2.5);
            row[x] = k * (edge + (tube - edge) * t);
        }
    });
    fast_blur_1ch(&mut out, w, h, 0.7);
    out
}

// ---------------------------------------------------------------------------
// The ground

/// A soft shadow on the ground beside a raised shape: the shape moved away from the
/// light and blurred, as a large key light casts it in a product photo.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Drop {
    /// How dark, 0..1.
    pub opacity: f32,
    /// Height of the caster above the ground, document units (sets offset and blur).
    pub height: f64,
    /// Color the shadow takes on (linear; black for opaque things, the body color
    /// for clear ones).
    pub tint: [f32; 3],
}

impl Drop {
    /// Pixels the drop shadow reaches past the shape.
    fn reach_px(&self, density: f64, light: &Light) -> f32 {
        if self.opacity <= 0.0 {
            return 0.0;
        }
        let (off, blur) = self.offset_blur(density, light, (0.0, 0.0));
        off.0.hypot(off.1) + 3.0 * blur
    }

    fn offset_blur(&self, density: f64, light: &Light, at: (f64, f64)) -> ((f32, f32), f32) {
        let l = light.dir_at(at.0, at.1, 0.0);
        let horiz = l[0].hypot(l[1]);
        let h = (self.height * density) as f32;
        let along = if horiz > 1e-4 { (h * horiz / l[2].max(0.2)).min(6.0 * h) } else { 0.0 };
        let (ux, uy) = if horiz > 1e-4 { (-l[0] / horiz, -l[1] / horiz) } else { (0.0, 0.0) };
        // Mostly down the page, as a raised object lit from above shows it.
        let off = (0.55 * along * ux, 0.55 * along * uy + 0.25 * h);
        (off, 0.45 * h + 0.6)
    }
}

/// Converts the window to linear light, lights the ground by the relief's heights
/// (cast shadow and contact occlusion), lays the drop shadow, and returns the terms
/// for shading the material itself. Leaves the window in linear light.
pub(crate) fn ground(
    layer: &mut Layer,
    win: &Window,
    hf: &Field,
    light: &Light,
    shading: &ReliefShading,
    drop: Option<&Drop>,
) -> ReliefTerms {
    let terms = light::terms_on_grid(hf, layer.density, light, shading);
    to_linear_sub(layer, win.x0, win.y0, win.bw, win.bh);
    light::apply_terms_linear_sub(layer, win.x0, win.y0, hf, &terms, light, shading);
    if let Some(d) = drop
        && d.opacity > 0.0
    {
        let e = win.extent(layer);
        let (off, blur) = d.offset_blur(layer.density, light, (e.x + e.w * 0.5, e.y + e.h * 0.5));
        let (w, h) = (win.bw, win.bh);
        let mut s = vec![0.0f32; w * h];
        par::rows_mut(&mut s, w, |y, row| {
            let sy = y as f32 - off.1;
            for (x, o) in row.iter_mut().enumerate() {
                let sx = x as f32 - off.0;
                *o = sample_clamped(&win.cov, w, h, sx, sy);
            }
        });
        fast_blur_1ch(&mut s, w, h, blur);
        let lw = layer.width;
        let op = d.opacity.clamp(0.0, 1.0);
        let slice = &mut layer.data[win.y0 * lw * 4..(win.y0 + h) * lw * 4];
        par::rows_mut(slice, lw * 4, |y, row| {
            for x in 0..w {
                let k = op * s[y * w + x];
                if k <= 1e-4 {
                    continue;
                }
                let p = &mut row[(win.x0 + x) * 4..(win.x0 + x) * 4 + 4];
                for c in 0..3 {
                    p[c] *= 1.0 - k + k * d.tint[c];
                }
            }
        });
    }
    terms
}

/// Bilinear sample with zero outside the buffer.
#[inline]
fn sample_clamped(buf: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let (fx, fy) = (x.floor(), y.floor());
    let (tx, ty) = (x - fx, y - fy);
    let at = |i: f32, j: f32| -> f32 {
        if i < 0.0 || j < 0.0 || i >= w as f32 || j >= h as f32 { 0.0 } else { buf[j as usize * w + i as usize] }
    };
    let a = at(fx, fy) + (at(fx + 1.0, fy) - at(fx, fy)) * tx;
    let b = at(fx, fy + 1.0) + (at(fx + 1.0, fy + 1.0) - at(fx, fy + 1.0)) * tx;
    a + (b - a) * ty
}

/// How the sheet around a raised object is lit: a soft contact shadow, the cast
/// shadow of the object, and nothing else (flat paper keeps its color).
pub(crate) fn ground_shading(mm: f64, shadow: f32) -> ReliefShading {
    ReliefShading {
        ambient: 0.4,
        specular: 0.0,
        shadow: (0.75 * shadow).clamp(0.0, 1.0),
        shadow_softness: 0.35 * mm,
        occlusion: (0.8 * shadow).clamp(0.0, 1.0),
        occlusion_radius: 0.5 * mm,
        ..Default::default()
    }
}

/// Pixels of pad the ground needs around a relief of `height` document units.
pub(crate) fn ground_pad(height: f64, density: f64, light: &Light, ext: Rect, s: &ReliefShading, drop: &Drop) -> f32 {
    crate::surface::lighting_margin_px(height, density, light, ext, s).max(drop.reach_px(density, light)) + 4.0
}

/// Runs `shade` for every covered pixel of the window (linear light), compositing
/// its color with the shape's coverage, and converts the window back to sRGB.
pub(crate) fn finish(
    layer: &mut Layer,
    win: &Window,
    opaque: bool,
    shade: impl Fn(usize, usize, usize, &[f32]) -> [f32; 3] + Sync,
) {
    let lw = layer.width;
    let (x0, y0, bw, bh) = (win.x0, win.y0, win.bw, win.bh);
    let slice = &mut layer.data[y0 * lw * 4..(y0 + bh) * lw * 4];
    par::rows_mut(slice, lw * 4, |ly, row| {
        for lx in 0..bw {
            let i = ly * bw + lx;
            let cov = win.cov[i].clamp(0.0, 1.0);
            if !(cov > 0.0) {
                continue;
            }
            let x = x0 + lx;
            let p = &mut row[x * 4..x * 4 + 4];
            let c = shade(i, x, y0 + ly, p);
            composite(p, c, cov, opaque);
        }
    });
    to_srgb_sub(layer, x0, y0, bw, bh);
}

/// Bounding box `(x0, y0, x1, y1)` in document units of the samples of `f` above one
/// half, or `None` if there are none.
pub(crate) fn field_bounds(f: &Field) -> Option<Rect> {
    let (w, h) = (f.width, f.height);
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for y in 0..h {
        let row = &f.data[y * w..(y + 1) * w];
        if let Some(a) = row.iter().position(|&v| v > 0.5) {
            let b = row.iter().rposition(|&v| v > 0.5).unwrap_or(a);
            x0 = x0.min(a);
            x1 = x1.max(b);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
    }
    if x0 > x1 {
        return None;
    }
    let (sx, sy) = (f.extent.w / w as f64, f.extent.h / h as f64);
    Some(Rect::new(
        f.extent.x + x0 as f64 * sx,
        f.extent.y + y0 as f64 * sy,
        (x1 - x0 + 1) as f64 * sx,
        (y1 - y0 + 1) as f64 * sy,
    ))
}

// ---------------------------------------------------------------------------
// Polished metal

/// Mirror-polished metals: name and reflectance (linear RGB).
pub const POLISHED: [(&str, [f32; 3]); 6] = [
    ("chrome", [0.60, 0.62, 0.66]),
    ("gold", [1.0, 0.76, 0.36]),
    ("brass", [0.86, 0.72, 0.38]),
    ("gunmetal", [0.26, 0.27, 0.30]),
    ("silver", [0.95, 0.94, 0.91]),
    ("copper", [0.95, 0.58, 0.40]),
];

/// Names of [`POLISHED`].
pub const POLISHED_NAMES: [&str; 6] = ["chrome", "gold", "brass", "gunmetal", "silver", "copper"];

/// A raised, polished metal: badges and lettering in chrome, gold, brass.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Polished {
    /// Reflectance (linear RGB).
    pub f0: [f32; 3],
    /// Edge profile.
    pub profile: Profile,
    /// Width of the bevel, document units.
    pub bevel: f64,
    /// Height of the metal, document units.
    pub depth: f64,
    /// Microscopic roughness (0 a perfect mirror).
    pub roughness: f32,
    /// What it reflects.
    pub env: Environment,
    /// Document y of the horizon seen in flat faces.
    pub horizon: f64,
    /// Document x the camera stands over.
    pub center_x: f64,
    /// How far the camera stands from the page, document units (closer sweeps more
    /// of the sky and ground across a face).
    pub distance: f64,
    /// Turns the surroundings, radians.
    pub sheen_angle: f32,
    /// Drop shadow under the metal.
    pub drop: Drop,
    /// Document units per millimeter.
    pub mm: f64,
}

impl Polished {
    /// Raises `cov` (on `layer`'s grid) in polished metal.
    pub fn apply(&self, layer: &mut Layer, cov: &[f32], light: &Light) {
        let density = layer.density;
        let gs = ground_shading(self.mm, self.drop.opacity);
        let pad = ground_pad(self.depth, density, light, layer.extent(), &gs, &self.drop) + 2.0;
        let Some(win) = Window::new(cov, layer.width, layer.height, pad) else { return };
        let hf = Field::from_data(
            win.bw,
            win.bh,
            win.extent(layer),
            bevel_heights(&win, density, self.profile, self.bevel, self.depth),
        );
        let terms = ground(layer, &win, &hf, light, &gs, Some(&self.drop));
        let surface = Surface {
            f0: self.f0,
            base: Some([0.0; 3]),
            diffuse: 0.0,
            roughness: self.roughness,
            env: self.env,
            env_strength: 1.0,
            specular: 1.0,
            clearcoat: 0.0,
            coat_roughness: 0.0,
            edge: 0.35,
            iridescence: 0.0,
            sheen_angle: self.sheen_angle,
        };
        let view = View::at(self.center_x, self.horizon, self.distance, layer);
        let shader = Shader::new(layer, light, &surface, &view, std::f32::consts::FRAC_PI_2);
        finish(layer, &win, true, |i, x, y, _| {
            let g = shader.geo(x, y, terms.normals[i]);
            let f = shader.fresnel(&g, self.f0);
            shader.shade(&g, terms.lit[i], terms.open[i], [0.0; 3], f, 1.0)
        });
    }
}

// ---------------------------------------------------------------------------
// Glossy plastic and enamel

/// The clear-coated body of a glossy plastic or enamel of color `color` (`None`
/// takes the layer's own color).
pub(crate) fn plastic_surface(color: Option<[f32; 3]>, gloss: f32, env: Environment) -> Surface {
    let gloss = gloss.clamp(0.0, 1.0);
    Surface {
        f0: [0.0; 3],
        base: color,
        diffuse: 1.0,
        roughness: 0.42 - 0.12 * gloss,
        env,
        env_strength: 1.0 + 1.2 * gloss,
        specular: 0.2 + 0.35 * gloss,
        clearcoat: 0.25 + 0.75 * gloss,
        coat_roughness: 0.03 + 0.3 * (1.0 - gloss),
        edge: 0.0,
        iridescence: 0.0,
        sheen_angle: 0.0,
    }
}

/// Glossy plastic: a saturated body with a soft clear-coat highlight.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Plastic {
    /// Body color (linear).
    pub color: [f32; 3],
    /// Edge profile, bevel and depth (document units).
    pub profile: Profile,
    pub bevel: f64,
    pub depth: f64,
    /// 0 satin to 1 high gloss.
    pub gloss: f32,
    pub env: Environment,
    pub sheen_angle: f32,
    pub drop: Drop,
    pub mm: f64,
    /// The document rectangle (camera placement).
    pub canvas: Rect,
}

impl Plastic {
    /// Raises `cov` in glossy plastic.
    pub fn apply(&self, layer: &mut Layer, cov: &[f32], light: &Light) {
        let density = layer.density;
        let gs = ground_shading(self.mm, self.drop.opacity);
        let pad = ground_pad(self.depth, density, light, layer.extent(), &gs, &self.drop);
        let Some(win) = Window::new(cov, layer.width, layer.height, pad) else { return };
        let hf = Field::from_data(
            win.bw,
            win.bh,
            win.extent(layer),
            bevel_heights(&win, density, self.profile, self.bevel, self.depth),
        );
        let terms = ground(layer, &win, &hf, light, &gs, Some(&self.drop));
        let mut surface = plastic_surface(Some(self.color), self.gloss, self.env);
        surface.sheen_angle = self.sheen_angle;
        let view = View::over(self.canvas, layer);
        let shader = Shader::new(layer, light, &surface, &view, 0.0);
        finish(layer, &win, true, |i, x, y, _| {
            let g = shader.geo(x, y, terms.normals[i]);
            let f = shader.fresnel(&g, surface.f0);
            shader.shade(&g, terms.lit[i], terms.open[i], self.color, f, 1.0)
        });
    }
}

/// An enamel pin: a raised metal outline and metal lines (cloisons) with colored
/// enamel filling the cells between them.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Enamel {
    /// Metal reflectance (linear).
    pub metal: [f32; 3],
    /// Width of the outer metal rim, document units.
    pub rim: f64,
    /// Width of the inner metal lines, document units.
    pub line_width: f64,
    /// Height of the metal, document units.
    pub depth: f64,
    /// Hard enamel is polished flush with the metal; soft enamel sits below it in a
    /// curved meniscus.
    pub hard: bool,
    pub gloss: f32,
    pub env: Environment,
    pub drop: Drop,
    pub mm: f64,
    pub canvas: Rect,
}

impl Enamel {
    /// Makes an enamel pin of `cov`; the fills take the layer's own colors, and the
    /// metal lines are `lines` (coverage on the layer grid) or, when `None`, run
    /// along every edge between colors of the layer inside the shape.
    pub fn apply(&self, layer: &mut Layer, cov: &[f32], lines: Option<&[f32]>, light: &Light) {
        let density = layer.density;
        let gs = ground_shading(self.mm, self.drop.opacity);
        let pad = ground_pad(self.depth, density, light, layer.extent(), &gs, &self.drop);
        let Some(win) = Window::new(cov, layer.width, layer.height, pad) else { return };
        let (w, h) = (win.bw, win.bh);
        let lw = layer.width;
        let line_px = (self.line_width * density) as f32;
        // The art under the fills, straight sRGB, before anything darkens it.
        let art: Vec<[f32; 3]> = (0..w * h)
            .map(|i| {
                let (x, y) = (win.x0 + i % w, win.y0 + i / w);
                let p = &layer.data[(y * lw + x) * 4..(y * lw + x) * 4 + 4];
                if p[3] > 0.0 { [p[0] / p[3], p[1] / p[3], p[2] / p[3]] } else { [0.0; 3] }
            })
            .collect();
        // Metal lines: given, or found where the art's color changes.
        let line_cov: Vec<f32> = match lines {
            Some(l) => (0..w * h).map(|i| l[(win.y0 + i / w) * lw + win.x0 + i % w]).collect(),
            None => {
                let mut b = vec![0.0f32; w * h];
                par::rows_mut(&mut b, w, |y, row| {
                    for (x, o) in row.iter_mut().enumerate() {
                        if win.sd[y * w + x] < 1.0 {
                            continue;
                        }
                        let c = art[y * w + x];
                        let mut d = 0.0f32;
                        for (nx, ny) in [(x + 1, y), (x, y + 1)] {
                            if nx < w && ny < h && win.sd[ny * w + nx] >= 1.0 {
                                let n = art[ny * w + nx];
                                d = d.max((c[0] - n[0]).abs() + (c[1] - n[1]).abs() + (c[2] - n[2]).abs());
                            }
                        }
                        *o = smooth((d - 0.06) * 8.0);
                    }
                });
                let sd = signed_distance_px(&b, w, h);
                sd.iter().map(|&d| (d + 0.5 * line_px - 0.5).clamp(0.0, 1.0)).collect()
            }
        };
        // Metal: the rim inside the outline plus the lines.
        let rim_px = (self.rim * density) as f32;
        let metal: Vec<f32> = (0..w * h)
            .map(|i| {
                let rim = (rim_px - win.sd[i] + 0.5).clamp(0.0, 1.0);
                rim.max(line_cov[i]).min(win.cov[i].max(0.0))
            })
            .collect();
        let msd = signed_distance_px(&metal, w, h);
        let depth = self.depth as f32;
        let shoulder = (0.35 * line_px.min(rim_px)).max(0.75);
        let meniscus = (1.2 * line_px).max(1.5);
        let outer = Profile::Round;
        let mut hts = vec![0.0f32; w * h];
        // Fills sit at the fill level, metal stands at full height.
        par::rows_mut(&mut hts, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let m = msd[i];
                let metal_h = Profile::Round.eval((m + 0.5) / shoulder);
                let fill = if self.hard { 0.94 } else { 0.42 + 0.38 * (m / meniscus).exp().min(1.0) };
                let s = win.sd[i];
                let edge = if s <= -1.0 { 0.0 } else { outer.eval((s + 0.5) / shoulder.max(1.0)) };
                *o = depth * edge * (fill + (1.0 - fill) * metal_h);
            }
        });
        fast_blur_1ch(&mut hts, w, h, 0.6);
        let hf = Field::from_data(w, h, win.extent(layer), hts);
        let terms = ground(layer, &win, &hf, light, &gs, Some(&self.drop));
        let metal_s = Surface {
            f0: self.metal,
            base: Some([0.0; 3]),
            diffuse: 0.0,
            roughness: 0.05,
            env: self.env,
            env_strength: 1.0,
            specular: 0.9,
            clearcoat: 0.0,
            coat_roughness: 0.0,
            edge: 0.4,
            iridescence: 0.0,
            sheen_angle: 0.0,
        };
        let fill_s = plastic_surface(None, self.gloss, self.env);
        let view = View::over(self.canvas, layer);
        let sm = Shader::new(layer, light, &metal_s, &view, 0.0);
        let sf = Shader::new(layer, light, &fill_s, &view, 0.0);
        let art_lin: Vec<[f32; 3]> = art.iter().map(|c| c.map(color::srgb_to_linear_fast)).collect();
        finish(layer, &win, true, |i, x, y, _| {
            let g = sm.geo(x, y, terms.normals[i]);
            let m = smooth(msd[i] + 0.5);
            let (lit, open) = (terms.lit[i], terms.open[i]);
            let cm =
                if m > 0.0 { sm.shade(&g, lit, open, [0.0; 3], sm.fresnel(&g, self.metal), 1.0) } else { [0.0; 3] };
            let cf =
                if m < 1.0 { sf.shade(&g, lit, open, art_lin[i], sf.fresnel(&g, [0.0; 3]), 1.0) } else { [0.0; 3] };
            mix3(cf, cm, m)
        });
    }
}

// ---------------------------------------------------------------------------
// Inflated letterforms

/// How an inflated shape is finished.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Puffy {
    /// Soft matte rubber or vinyl.
    Matte,
    /// Glossy plastic or a lacquered balloon.
    Glossy,
    /// A metallic foil balloon.
    Metallic,
}

/// Inflated, balloon-like letterforms.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Inflate {
    /// Body color (linear).
    pub color: [f32; 3],
    pub finish: Puffy,
    /// Height as a multiple of the stroke's half-width (1 a round tube).
    pub puff: f32,
    pub env: Environment,
    pub sheen_angle: f32,
    /// Contact and drop shadow, 0..1.
    pub shadow: f32,
    pub mm: f64,
    pub canvas: Rect,
}

impl Inflate {
    /// Inflates `cov`.
    pub fn apply(&self, layer: &mut Layer, cov: &[f32], light: &Light) {
        let density = layer.density;
        // A first look at the shape for its size; the height of the dome scales with it.
        let Some(probe) = Window::new(cov, layer.width, layer.height, 2.0) else { return };
        let tall = (probe.max_inside() as f64 / density) * self.puff as f64;
        drop(probe);
        let drop = Drop { opacity: 0.55 * self.shadow, height: 0.5 * tall, tint: [0.0; 3] };
        let gs = ReliefShading {
            ambient: 0.4,
            specular: 0.0,
            shadow: (0.7 * self.shadow).clamp(0.0, 1.0),
            shadow_softness: 0.3 * tall,
            occlusion: (0.9 * self.shadow).clamp(0.0, 1.0),
            occlusion_radius: 0.25 * tall,
            ..Default::default()
        };
        let pad = ground_pad(tall, density, light, layer.extent(), &gs, &drop);
        let Some(win) = Window::new(cov, layer.width, layer.height, pad) else { return };
        let hf = Field::from_data(win.bw, win.bh, win.extent(layer), dome_heights(&win, density, self.puff));
        let terms = ground(layer, &win, &hf, light, &gs, Some(&drop));
        let c = self.color;
        let mut surface = match self.finish {
            Puffy::Matte => Surface {
                f0: [0.0; 3],
                base: Some(c),
                diffuse: 1.0,
                roughness: 0.55,
                env: self.env,
                env_strength: 1.0,
                specular: 0.28,
                clearcoat: 0.12,
                coat_roughness: 0.45,
                edge: 0.0,
                iridescence: 0.0,
                sheen_angle: 0.0,
            },
            Puffy::Glossy => plastic_surface(Some(c), 0.95, self.env),
            Puffy::Metallic => Surface {
                f0: c.map(|v| v.powf(0.5) * 0.92 + 0.06),
                base: Some(c.map(|v| v * 0.6)),
                diffuse: 0.3,
                roughness: 0.1,
                env: self.env,
                env_strength: 1.7,
                specular: 0.8,
                clearcoat: 0.0,
                coat_roughness: 0.0,
                edge: 0.0,
                iridescence: 0.0,
                sheen_angle: 0.0,
            },
        };
        surface.sheen_angle = self.sheen_angle;
        let view = View::over(self.canvas, layer);
        let shader = Shader::new(layer, light, &surface, &view, 0.0);
        let albedo = surface.base.unwrap_or(c);
        finish(layer, &win, true, |i, x, y, _| {
            let g = shader.geo(x, y, terms.normals[i]);
            let f = shader.fresnel(&g, surface.f0);
            shader.shade(&g, terms.lit[i], terms.open[i], albedo, f, 1.0)
        });
    }
}

// ---------------------------------------------------------------------------
// Clear gel and glass

/// A clear raised shape: gel, resin or glass lying on the layer.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gel {
    /// Color of the material (linear); white is clear.
    pub tint: [f32; 3],
    /// How deeply it colors what is seen through it, where it is thickest.
    pub saturation: f32,
    /// How far the scene beneath is bent at the edges.
    pub refraction: f32,
    /// Height as a multiple of the stroke's half-width.
    pub puff: f32,
    /// Bevel profile instead of a full dome (with `bevel` width), or `None` for a dome.
    pub profile: Option<(Profile, f64)>,
    /// Blur of the scene seen through it (frosted), 0..1.
    pub frost: f32,
    pub env: Environment,
    pub sheen_angle: f32,
    pub shadow: f32,
    pub mm: f64,
    pub canvas: Rect,
}

impl Gel {
    /// Lays a clear raised shape of `cov` on the layer.
    pub fn apply(&self, layer: &mut Layer, cov: &[f32], light: &Light) {
        let density = layer.density;
        let Some(probe) = Window::new(cov, layer.width, layer.height, 2.0) else { return };
        let tall = match self.profile {
            Some((_, bevel)) => bevel * self.puff as f64,
            None => (probe.max_inside() as f64 / density) * self.puff as f64,
        };
        drop(probe);
        let drop = Drop { opacity: 0.35 * self.shadow, height: 0.5 * tall, tint: self.tint.map(|v| v * 0.85) };
        let gs = ReliefShading {
            ambient: 0.55,
            specular: 0.0,
            shadow: (0.35 * self.shadow).clamp(0.0, 1.0),
            shadow_softness: 0.3 * tall,
            occlusion: (0.5 * self.shadow).clamp(0.0, 1.0),
            occlusion_radius: 0.2 * tall,
            ..Default::default()
        };
        let pad = ground_pad(tall, density, light, layer.extent(), &gs, &drop);
        let Some(win) = Window::new(cov, layer.width, layer.height, pad) else { return };
        let (w, h) = (win.bw, win.bh);
        let heights = match self.profile {
            Some((p, bevel)) => bevel_heights(&win, density, p, bevel, tall),
            None => dome_heights(&win, density, self.puff),
        };
        let max_h = heights.iter().fold(1e-6f32, |a, &b| a.max(b));
        let hf = Field::from_data(w, h, win.extent(layer), heights);
        // What lies beneath, before the shadow: the scene the gel refracts (linear).
        let lw = layer.width;
        let mut scene = vec![[0.0f32; 4]; w * h];
        for (i, s) in scene.iter_mut().enumerate() {
            let (x, y) = (win.x0 + i % w, win.y0 + i / w);
            let p = &layer.data[(y * lw + x) * 4..(y * lw + x) * 4 + 4];
            *s = [p[0], p[1], p[2], p[3]];
        }
        let frost_px = self.frost.clamp(0.0, 1.0) * (0.4 * tall * density) as f32;
        let terms = ground(layer, &win, &hf, light, &gs, Some(&drop));
        // The scene in linear light (premultiplied), frosted if asked.
        let mut chans: [Vec<f32>; 4] = std::array::from_fn(|c| {
            scene
                .iter()
                .map(|p| {
                    if c == 3 {
                        p[3]
                    } else if p[3] > 0.0 {
                        color::srgb_to_linear_fast(p[c] / p[3]) * p[3]
                    } else {
                        0.0
                    }
                })
                .collect()
        });
        drop_unused(&mut scene);
        if frost_px > 0.3 {
            for ch in chans.iter_mut() {
                fast_blur_1ch(ch, w, h, frost_px);
            }
        }
        // Light passing through the dome focuses onto the far side of its floor and
        // leaves the side facing the light dimmer: a bright caustic and an inner shadow.
        let e = win.extent(layer);
        let l = light.dir_at(e.x + e.w * 0.5, e.y + e.h * 0.5, 0.0);
        let lh = l[0].hypot(l[1]).max(1e-4);
        let (lx, ly) = (l[0] / lh, l[1] / lh);
        // `toward` drops near the inner edge facing the light, `away` near the far one.
        let shift = 0.35 * (tall * density) as f32;
        let shifted = |sign: f32| {
            let mut out = vec![0.0f32; w * h];
            par::rows_mut(&mut out, w, |y, row| {
                for (x, o) in row.iter_mut().enumerate() {
                    *o = sample_clamped(&win.cov, w, h, x as f32 + sign * lx * shift, y as f32 + sign * ly * shift);
                }
            });
            fast_blur_1ch(&mut out, w, h, 0.3 * shift + 0.5);
            out
        };
        let toward = shifted(1.0);
        let away = shifted(-1.0);
        let surface = Surface {
            f0: [0.0; 3],
            base: None,
            diffuse: 0.0,
            roughness: 0.03,
            env: self.env,
            env_strength: 1.0,
            specular: 1.6,
            clearcoat: 1.0,
            coat_roughness: 0.02 + 0.2 * self.frost.clamp(0.0, 1.0),
            edge: 0.0,
            iridescence: 0.0,
            sheen_angle: self.sheen_angle,
        };
        let view = View::over(self.canvas, layer);
        let shader = Shader::new(layer, light, &surface, &view, 0.0);
        let bend = self.refraction * 0.45 * (tall * density) as f32;
        let tint = self.tint.map(|v| v.clamp(1e-3, 1.0));
        let sat = self.saturation.max(0.0);
        finish(layer, &win, false, |i, x, y, p| {
            let n = terms.normals[i];
            let (lx_, ly_) = (x - win.x0, y - win.y0);
            // Refraction: the floor seen displaced against the slope.
            let (sx, sy) = (lx_ as f32 - n[0] * bend, ly_ as f32 - n[1] * bend);
            let a = sample_clamped(&chans[3], w, h, sx, sy).max(1e-6);
            let under = [
                sample_clamped(&chans[0], w, h, sx, sy) / a,
                sample_clamped(&chans[1], w, h, sx, sy) / a,
                sample_clamped(&chans[2], w, h, sx, sy) / a,
            ];
            let thick = hf.data[i] / max_h;
            // Beer-Lambert: thicker material colors the light more.
            let path = sat * (0.35 + 0.65 * thick) / n[2].max(0.25);
            let trans = tint.map(|t| t.powf(path));
            let inner = 1.0 - toward[i];
            let caustic = (1.0 - away[i]) * smooth(win.sd[i] / 2.0) * toward[i];
            let lumin = (1.0 - 0.35 * inner) * (1.0 + 0.9 * caustic);
            // Steep walls bend light out of view: they show dark, edged by reflections.
            let wall = smooth((1.0 - n[2]) * 2.2);
            let through: [f32; 3] =
                std::array::from_fn(|k| under[k] * trans[k] * lumin * (1.0 - 0.55 * wall) + 0.02 * wall * tint[k]);
            let g = shader.geo(x, y, n);
            let f = shader.fresnel(&g, [0.0; 3]);
            let c = shader.shade(&g, terms.lit[i], terms.open[i], through, f, 1.0);
            let _ = p;
            // `shade` adds reflections over the transmitted light (diffuse 0 keeps the
            // body out); put the transmitted light back underneath.
            std::array::from_fn(|k| through[k] * (1.0 - 0.04 - 0.96 * g.fres) + c[k])
        });
    }
}

fn drop_unused<T>(v: &mut Vec<T>) {
    v.clear();
    v.shrink_to_fit();
}

// ---------------------------------------------------------------------------
// Holographic and iridescent films

/// The look of a holographic or iridescent film.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilmKind {
    /// A diffraction grating: saturated rainbow bands that sweep with angle.
    Rainbow,
    /// A thin clear film on silver: soft pastel colors shifting with angle (pearl).
    Pearl,
    /// A thicker film, like oil on water: deep blue, magenta and gold.
    Oil,
}

/// A fine pattern embossed in a holographic film.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum FilmPattern {
    /// Smooth: the colors sweep across the whole stamp.
    Smooth,
    /// Fine parallel grooves in bands: rainbow stripes.
    Lines,
    /// A mosaic of small cells, each diffracting at its own angle.
    Mosaic,
    /// Tiny scattered cells that flash brightly (glitter).
    Sparkle,
}

/// Interference and diffraction color for a reflective foil.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Film {
    pub kind: FilmKind,
    pub pattern: FilmPattern,
    /// Pattern cell size, document units.
    pub cell: f64,
    /// Strength of the color, 0..1.
    pub strength: f32,
    pub seed: u64,
}

/// Wavelengths sampled for film color, nm.
const LAMBDAS: [f32; 12] = [405.0, 430.0, 455.0, 480.0, 505.0, 530.0, 555.0, 580.0, 605.0, 630.0, 655.0, 680.0];

/// Approximate linear RGB of a spectral color at `lambda` nm, fading at both ends of
/// the visible range.
fn spectral(lambda: f32) -> [f32; 3] {
    let l = lambda;
    let (r, g, b) = if l < 440.0 {
        ((440.0 - l) / 60.0, 0.0, 1.0)
    } else if l < 490.0 {
        (0.0, (l - 440.0) / 50.0, 1.0)
    } else if l < 510.0 {
        (0.0, 1.0, (510.0 - l) / 20.0)
    } else if l < 580.0 {
        ((l - 510.0) / 70.0, 1.0, 0.0)
    } else if l < 645.0 {
        (1.0, (645.0 - l) / 65.0, 0.0)
    } else {
        (1.0, 0.0, 0.0)
    };
    let fade = smooth((l - 380.0) / 45.0) * smooth((720.0 - l) / 60.0);
    [r.max(0.0) * fade, g.max(0.0) * fade, b.max(0.0) * fade].map(|v| v * v)
}

/// Per-channel normalization so the sampled spectrum adds up to white.
fn spectrum_norm() -> [f32; 3] {
    let mut s = [0.0f32; 3];
    for &l in &LAMBDAS {
        let c = spectral(l);
        for k in 0..3 {
            s[k] += c[k];
        }
    }
    s.map(|v| 1.0 / v.max(1e-6))
}

/// Constants for shading a [`Film`] over many pixels.
pub(crate) struct FilmPrep {
    norm: [f32; 3],
    noise: Noise,
    /// The surroundings as the diffracted orders see them (spread by the grating's
    /// irregularity).
    env: PreparedEnv,
    spectra: [[f32; 3]; 12],
    /// Smallest pattern cell, document units (about two pixels).
    min_cell: f64,
}

impl Film {
    /// Prepared constants for [`Film::shade`] against `env` turned by `rot` radians.
    pub(crate) fn prepare(&self, env: &Environment, rot: f32, density: f64) -> FilmPrep {
        FilmPrep {
            norm: spectrum_norm(),
            noise: Noise::new(rng::mix64(self.seed ^ 0x77e)),
            env: PreparedEnv::new(env, 0.3, rot.sin_cos()),
            spectra: LAMBDAS.map(spectral),
            min_cell: 2.2 / density.max(1e-9),
        }
    }

    /// The grating direction, period (relative) and brightness at document point
    /// `(u, w)` in pattern cells, with the slow warp of the film.
    fn pattern(&self, u: f64, w: f64, warp: f32, min_cell: f64) -> (f32, f32, f32) {
        match self.pattern {
            FilmPattern::Smooth => (0.6 + 0.12 * warp, 1.0 + 0.02 * warp, 1.0),
            FilmPattern::Lines => {
                let band = (u * 0.7 + w * 0.25 + 0.6 * warp as f64).rem_euclid(1.0) as f32;
                (0.3 + 0.2 * warp, 0.8 + 0.45 * band, 1.0)
            }
            FilmPattern::Mosaic | FilmPattern::Sparkle => {
                // Shards: the nearest of a jittered grid of points (cells never smaller
                // than about two pixels, so they do not dissolve into noise).
                let s: f64 = if self.pattern == FilmPattern::Sparkle { 0.35 } else { 1.6 };
                let s = s.max(min_cell);
                let (fu, fw) = (u / s, w / s);
                let (ci, cj) = (fu.floor() as i64, fw.floor() as i64);
                let mut best = (f64::INFINITY, 0u64);
                for j in cj - 1..=cj + 1 {
                    for i in ci - 1..=ci + 1 {
                        let hsh = rng::hash2(self.seed ^ 0x6f1, i, j);
                        let px = i as f64 + 0.15 + 0.7 * rng::unit_f64(rng::mix64(hsh ^ 1));
                        let py = j as f64 + 0.15 + 0.7 * rng::unit_f64(rng::mix64(hsh ^ 2));
                        let d = (fu - px).powi(2) + (fw - py).powi(2);
                        if d < best.0 {
                            best = (d, hsh);
                        }
                    }
                }
                let hsh = best.1;
                let a = rng::unit_f32(hsh) * std::f32::consts::TAU;
                let p = 0.7 + 0.6 * rng::unit_f32(rng::mix64(hsh));
                let b = if self.pattern == FilmPattern::Sparkle {
                    let on = rng::unit_f32(rng::mix64(hsh ^ 0x55));
                    0.3 + 1.5 * smooth((on - 0.6) * 4.0)
                } else {
                    1.0
                };
                (a, p, b)
            }
        }
    }

    /// The film at geometry `g` and document point `(dx, dy)`: a multiplier on the
    /// metal's reflectance, and light to add (linear).
    ///
    /// A grating (rainbow) sends each wavelength of what it reflects off at its own
    /// angle, so every light in the surroundings is smeared into a spectrum beside its
    /// mirror image; that light is added, and the mirror reflection loses what the
    /// grating diverts. A thin film colors the mirror reflection itself by
    /// interference, which changes with angle and with the film's thickness.
    pub(crate) fn shade(&self, g: &Geo, dx: f64, dy: f64, prep: &FilmPrep) -> ([f32; 3], [f32; 3]) {
        let cell = self.cell.max(1e-6);
        let (u, w) = (dx / cell, dy / cell);
        let s = self.strength.clamp(0.0, 1.0);
        match self.kind {
            FilmKind::Rainbow => {
                let warp = prep.noise.sample2(NoiseKind::Simplex, u * 0.08, w * 0.08);
                let (angle, period, bright) = self.pattern(u, w, warp, prep.min_cell / cell);
                let (ga, gb) = angle.sin_cos();
                // The grating equation: light from the key arrives at the viewer in the
                // wavelength lambda = d (sin in + sin out) / m for each order m. Across a
                // stamp the view turns, so the colors sweep through the spectrum.
                let n = g.n;
                let v = [2.0 * g.nv * n[0] - g.r[0], 2.0 * g.nv * n[1] - g.r[1]];
                let along = ((g.l[0] + v[0]) * gb + (g.l[1] + v[1]) * ga).abs();
                let base = 1700.0 * period * along + 15.0 * warp;
                let mut c = [0.0f32; 3];
                for (m, k) in [(1.0f32, 1.0f32), (2.0, 0.75), (3.0, 0.5)] {
                    let sp = spectral(base / m);
                    for ch in 0..3 {
                        c[ch] += k * sp[ch];
                    }
                }
                // It shows brightest where the surroundings are bright.
                let e = prep.env.radiance(g.r);
                let lum = 0.3 + (e[0] + e[1] + e[2]) * (1.0 / 3.0);
                let add = c.map(|v| 0.5 * s * bright * v.min(1.2) * lum);
                ([1.0 - 0.4 * s; 3], add)
            }
            FilmKind::Pearl | FilmKind::Oil => {
                let warp = prep.noise.fbm2(NoiseKind::Simplex, u * 0.06, w * 0.06, 2.0, 0.5);
                let (_, period, bright) = self.pattern(u, w, warp, prep.min_cell / cell);
                // Optical path 2 n d cos(theta_t) through a film of index n, thickness d.
                let (n_f, d0, spread) =
                    if self.kind == FilmKind::Pearl { (1.45, 300.0, 0.3) } else { (1.4, 560.0, 0.5) };
                let sin_t = (1.0 - g.nv * g.nv).max(0.0).sqrt() / n_f;
                let cos_t = (1.0 - sin_t * sin_t).max(0.0).sqrt();
                let d = d0 * (1.0 + spread * warp) * period;
                let opd = 2.0 * n_f * d * cos_t;
                let mut c = [0.0f32; 3];
                for (lam, sp) in LAMBDAS.iter().zip(&prep.spectra) {
                    let r = 0.5 - 0.5 * (std::f32::consts::TAU * opd / lam).cos();
                    for ch in 0..3 {
                        c[ch] += r * sp[ch];
                    }
                }
                let floor = if self.kind == FilmKind::Pearl { 0.45 } else { 0.12 };
                let mul = std::array::from_fn(|k| {
                    let film = (2.0 * c[k] * prep.norm[k]).clamp(0.0, 2.0);
                    (1.0 - s) + s * bright * (floor + (1.0 - floor) * film)
                });
                (mul, [0.0; 3])
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Wax seal and clay

/// A pressed sealing-wax seal.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WaxSeal {
    /// Center, document units.
    pub center: (f64, f64),
    /// Radius of the pool of wax, document units.
    pub radius: f64,
    /// Wax color (linear).
    pub color: [f32; 3],
    /// How irregular the poured edge is, 0..1.
    pub irregular: f32,
    /// 0 dull to 1 glossy.
    pub gloss: f32,
    pub seed: u64,
    pub shadow: f32,
    pub env: Environment,
    pub mm: f64,
    pub canvas: Rect,
}

impl WaxSeal {
    /// Pours and presses a seal; `design` (coverage on the layer grid) is the
    /// stamp's design, which stands up in the pressed face.
    pub fn apply(&self, layer: &mut Layer, design: Option<&[f32]>, light: &Light) {
        let density = layer.density;
        let (w, h) = (layer.width, layer.height);
        let (ox, oy) = layer.origin;
        let r = self.radius;
        let tall = 0.14 * r;
        let noise = Noise::new(rng::mix64(self.seed ^ 0x3a1));
        let fine = Noise::new(rng::mix64(self.seed ^ 0x91c));
        let irr = self.irregular.clamp(0.0, 1.0) as f64;
        // The pool's outline: a circle pushed out in a few soft lobes where wax ran.
        let lobe = |theta: f64| -> f64 {
            let (c, s) = theta.sin_cos();
            let a = noise.fbm2(NoiseKind::Simplex, 1.3 * c + 7.0, 1.3 * s + 3.0, 3.0, 0.5) as f64;
            1.0 + irr * (0.12 * a + 0.03 * (3.0 * theta + 1.7).sin())
        };
        let die = 0.74 * r;
        // Coverage of the pool on the layer.
        let mut cov = vec![0.0f32; w * h];
        par::rows_mut(&mut cov, w, |y, row| {
            let py = oy + (y as f64 + 0.5) / density - self.center.1;
            for (x, o) in row.iter_mut().enumerate() {
                let px = ox + (x as f64 + 0.5) / density - self.center.0;
                let d = px.hypot(py);
                if d > 1.4 * r {
                    continue;
                }
                let edge = r * lobe(py.atan2(px));
                *o = ((edge - d) * density + 0.5).clamp(0.0, 1.0) as f32;
            }
        });
        let drop = Drop { opacity: 0.5 * self.shadow, height: 0.6 * tall, tint: [0.0; 3] };
        let gs = ground_shading(self.mm, self.shadow);
        let gs = ReliefShading { shadow_softness: 0.25 * tall, occlusion_radius: 0.2 * tall, ..gs };
        let pad = ground_pad(tall, density, light, layer.extent(), &gs, &drop);
        let Some(win) = Window::new(&cov, w, h, pad) else { return };
        let (bw, bh) = (win.bw, win.bh);
        let design_win: Option<Vec<f32>> =
            design.map(|d| (0..bw * bh).map(|i| d[(win.y0 + i / bw) * w + win.x0 + i % bw]).collect());
        let dsd = design_win.as_ref().map(|d| signed_distance_px(d, bw, bh));
        let rise_px = (0.035 * r * density) as f32;
        let mut hts = vec![0.0f32; bw * bh];
        par::rows_mut(&mut hts, bw, |ly, row| {
            let y = win.y0 + ly;
            let py = oy + (y as f64 + 0.5) / density - self.center.1;
            for (lx, o) in row.iter_mut().enumerate() {
                let i = ly * bw + lx;
                let sd = win.sd[i] as f64 / density;
                if sd <= -1.0 / density {
                    continue;
                }
                let x = win.x0 + lx;
                let px = ox + (x as f64 + 0.5) / density - self.center.0;
                let d = px.hypot(py);
                // Rounded pool edge.
                let lip = Profile::Pillow.eval((sd / (0.28 * r)) as f32) as f64;
                // The die: a flat recessed face, with wax squeezed into a ring around it.
                let face = smooth(((die - d) / (0.05 * r)) as f32) as f64;
                let ring = (-((d - die - 0.08 * r) / (0.09 * r)).powi(2)).exp();
                let mut z = tall * (lip * (1.0 - 0.38 * face) + 0.22 * ring * lip);
                // The stamp's border ring and its design, standing up in the face.
                let border = (-((d - 0.88 * die) / (0.018 * r)).powi(2)).exp() * face;
                let mut emb = 0.6 * border;
                if let Some(ds) = &dsd {
                    emb = emb.max(Profile::Round.eval(ds[i] / rise_px.max(1.0)) as f64 * face);
                }
                z += 0.13 * tall * emb;
                // Fine surface: a few tiny bubbles and softness of poured wax.
                let n = fine.fbm2(NoiseKind::Simplex, px / (0.05 * r), py / (0.05 * r), 2.0, 0.5) as f64;
                z += 0.004 * tall * n * lip;
                *o = z as f32;
            }
        });
        fast_blur_1ch(&mut hts, bw, bh, 0.6);
        let hf = Field::from_data(bw, bh, win.extent(layer), hts);
        let terms = ground(layer, &win, &hf, light, &gs, Some(&drop));
        let gl = self.gloss.clamp(0.0, 1.0);
        let surface = Surface {
            f0: [0.0; 3],
            base: Some(self.color),
            diffuse: 0.9,
            roughness: 0.4 - 0.15 * gl,
            env: self.env,
            env_strength: 1.0,
            specular: 0.15 + 0.3 * gl,
            clearcoat: 0.25 + 0.6 * gl,
            coat_roughness: 0.25 - 0.17 * gl,
            edge: 0.0,
            iridescence: 0.0,
            sheen_angle: 0.0,
        };
        let view = View::over(self.canvas, layer);
        let shader = Shader::new(layer, light, &surface, &view, 0.0);
        let col = self.color;
        // Thin wax at the run-out lets light through: lighter and more saturated.
        let thin_col = col.map(|v| (v * 1.6).min(1.0));
        finish(layer, &win, true, |i, x, y, _| {
            let g = shader.geo(x, y, terms.normals[i]);
            let t = hf.data[i] / tall as f32;
            let albedo = mix3(thin_col, col, smooth(t * 3.0));
            shader.shade(&g, terms.lit[i], terms.open[i], albedo, shader.fresnel(&g, [0.0; 3]), 1.0)
        });
    }
}

/// Matte modeling clay or plasticine.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Clay {
    pub color: [f32; 3],
    /// Height as a multiple of the stroke's half-width.
    pub puff: f32,
    /// Strength of fingerprints, 0..1.
    pub fingerprints: f32,
    /// Lumps, dents and tool marks, 0..2.
    pub texture: f32,
    /// Fingerprint ridge spacing, document units.
    pub ridge: f64,
    pub seed: u64,
    pub shadow: f32,
    pub env: Environment,
    pub mm: f64,
    pub canvas: Rect,
}

impl Clay {
    /// Models `cov` in clay.
    pub fn apply(&self, layer: &mut Layer, cov: &[f32], light: &Light) {
        let density = layer.density;
        let Some(probe) = Window::new(cov, layer.width, layer.height, 2.0) else { return };
        let tall = (probe.max_inside() as f64 / density) * self.puff as f64;
        drop(probe);
        let drop = Drop { opacity: 0.5 * self.shadow, height: 0.5 * tall, tint: [0.0; 3] };
        let gs = ReliefShading {
            ambient: 0.4,
            specular: 0.0,
            shadow: (0.7 * self.shadow).clamp(0.0, 1.0),
            shadow_softness: 0.3 * tall,
            occlusion: (0.9 * self.shadow).clamp(0.0, 1.0),
            occlusion_radius: 0.25 * tall,
            ..Default::default()
        };
        let pad = ground_pad(tall, density, light, layer.extent(), &gs, &drop);
        let Some(win) = Window::new(cov, layer.width, layer.height, pad) else { return };
        let (w, h) = (win.bw, win.bh);
        let mut hts = dome_heights(&win, density, self.puff);
        let (ox, oy) = layer.origin;
        let lumps = Noise::new(rng::mix64(self.seed ^ 0x11));
        let marks = Noise::new(rng::mix64(self.seed ^ 0x2b));
        let warp = Noise::new(rng::mix64(self.seed ^ 0x47));
        let ridge = self.ridge.max(1e-6);
        // Fingerprint patches live on a grid of cells about 14 ridges across.
        let pcell = 16.0 * ridge;
        let tex = self.texture.max(0.0);
        let fp = self.fingerprints.clamp(0.0, 1.0);
        // Ridges finer than about two pixels cannot be drawn; fade them out.
        let ridge_vis = smooth(((ridge * density) as f32 - 1.6) / 1.4);
        let mm = self.mm;
        let seed = self.seed;
        par::rows_mut(&mut hts, w, |ly, row| {
            let dy = oy + ((win.y0 + ly) as f64 + 0.5) / density;
            for (lx, o) in row.iter_mut().enumerate() {
                let i = ly * w + lx;
                if win.sd[i] <= -1.0 {
                    continue;
                }
                let inside = smooth(win.sd[i] / 3.0);
                let dx = ox + ((win.x0 + lx) as f64 + 0.5) / density;
                // Broad lumps and shallow thumb dents.
                let lump = lumps.fbm2(NoiseKind::Simplex, dx / (3.0 * mm), dy / (3.0 * mm), 3.0, 0.5);
                let dent = marks.sample2(NoiseKind::Simplex, dx / (1.4 * mm), dy / (1.4 * mm));
                let mut z = tex * (0.05 * lump - 0.03 * smooth((dent - 0.35) * 3.0)) * mm as f32;
                // Fingerprints: whorls of ridges in a few oval patches.
                if fp > 0.0 && ridge_vis > 0.0 {
                    let (ci, cj) = ((dx / pcell).floor() as i64, (dy / pcell).floor() as i64);
                    let mut best = 0.0f32;
                    for j in cj - 1..=cj + 1 {
                        for i2 in ci - 1..=ci + 1 {
                            let hsh = rng::hash2(seed ^ 0xf1, i2, j);
                            if rng::unit_f32(hsh) > 0.45 {
                                continue;
                            }
                            let h2 = rng::mix64(hsh);
                            let cx = (i2 as f64 + rng::unit_f64(h2)) * pcell;
                            let cy = (j as f64 + rng::unit_f64(rng::mix64(h2))) * pcell;
                            let ang = rng::unit_f64(rng::mix64(h2 ^ 9)) * std::f64::consts::PI;
                            let (sa, ca) = ang.sin_cos();
                            let (px, py) = (dx - cx, dy - cy);
                            let (u, v) = (px * ca + py * sa, -px * sa + py * ca);
                            let rad = 0.55 * pcell;
                            let e = ((u / rad).powi(2) + (v / (0.72 * rad)).powi(2)).sqrt();
                            if e >= 1.0 {
                                continue;
                            }
                            let wv = warp.sample2(NoiseKind::Simplex, dx / (4.0 * ridge), dy / (4.0 * ridge)) as f64;
                            let f = (u * u + 1.6 * v * v).sqrt() / ridge + 0.9 * wv + 0.4 * (u / rad);
                            let wave = (std::f64::consts::TAU * f).cos() as f32;
                            let mask = smooth(((1.0 - e) / 0.35) as f32);
                            best += wave * mask;
                        }
                    }
                    z += fp * ridge_vis * 0.32 * ridge as f32 * best;
                }
                *o += z * inside;
            }
        });
        let hf = Field::from_data(w, h, win.extent(layer), hts);
        let terms = ground(layer, &win, &hf, light, &gs, Some(&drop));
        let surface = Surface {
            f0: [0.0; 3],
            base: Some(self.color),
            diffuse: 1.0,
            roughness: 0.6,
            env: self.env,
            env_strength: 1.0,
            specular: 0.14,
            clearcoat: 0.1,
            coat_roughness: 0.4,
            edge: 0.0,
            iridescence: 0.0,
            sheen_angle: 0.0,
        };
        let view = View::over(self.canvas, layer);
        let shader = Shader::new(layer, light, &surface, &view, 0.0);
        let col = self.color;
        finish(layer, &win, true, |i, x, y, _| {
            let g = shader.geo(x, y, terms.normals[i]);
            shader.shade(&g, terms.lit[i], terms.open[i], col, shader.fresnel(&g, [0.0; 3]), 1.0)
        });
    }
}

/// Default environment for chrome-like metals.
pub const DEFAULT_POLISHED_ENV: Environment = HORIZON;
/// Default environment for the other materials.
pub const DEFAULT_ENV: Environment = STUDIO;

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn membrane_of_a_strip_is_a_parabola() {
        // A strip 21 px wide: the discrete solution is (i + 1)(21 - i) / 2, 60.5 at its center.
        let (w, h) = (21, 200);
        let inside = vec![1.0f32; w * h];
        let m = membrane(&inside, w, h, 0);
        let c = m[100 * w + 10];
        assert!((c - 60.5).abs() < 6.0, "{c}");
    }

    #[test]
    fn membrane_of_a_square_converges() {
        // A square of side 101: the center of the continuous solution is 0.0737 L^2.
        let n = 101;
        let inside = vec![1.0f32; n * n];
        let m = membrane(&inside, n, n, 0);
        let c = m[50 * n + 50];
        let want = 0.0737 * 102.0f32 * 102.0;
        assert!((c - want).abs() < 0.08 * want, "{c} vs {want}");
    }

    #[test]
    fn spectrum_covers_the_rainbow() {
        assert!(spectral(450.0)[2] > 0.5 && spectral(450.0)[0] < 0.1);
        assert!(spectral(530.0)[1] > 0.5);
        assert!(spectral(640.0)[0] > 0.5 && spectral(640.0)[2] < 0.1);
    }
}
