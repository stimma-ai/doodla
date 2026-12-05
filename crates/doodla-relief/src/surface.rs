//! Reflective surfaces: foils, metals and clear gloss, shaded by surface normal
//! against a procedural environment.
//!
//! A believable metal is mostly a reflection of its surroundings. [`Environment`]
//! is an analytic photo studio: a sky-to-floor gradient plus soft-box strips, all
//! closed-form, so roughness is applied by widening every strip analytically
//! (a matte finish is the same studio seen through a blur, at no extra cost). The
//! view is a camera at a finite distance above the middle of the canvas, so even a
//! flat foil sweeps across the studio and picks up a sheen gradient, as foil does in
//! a product photo.
//!
//! Every material is a [`Surface`] parameter set: tinted Fresnel reflectance,
//! roughness, a diffuse share, clear coat, edge catch and iridescence. Gold foil,
//! matte foil, spot gloss, and later chrome or glossy plastic, differ only in their
//! numbers.

use crate::distance::signed_distance_bounded_px;
use crate::height::{HeightSpec, Profile, heights_from_px, heights_on_bounded, spec_margin_px};
use crate::light::{
    self, BlinnPrep, Light, ReliefShading, ReliefTerms, blinn, fast_blur_1ch, luminance, on_grid_cow, sub_extent,
    to_linear_sub, to_srgb_sub,
};
use crate::materials::Film;
use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::{Field, Layer, Rect, color, par};

/// A soft-box light in the environment: a glowing strip seen in reflections.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Strip {
    /// Direction across the strip, radians.
    pub angle: f32,
    /// Distance of the strip's center line from the zenith, in reflection-disk units
    /// (0 straight above, 1 at the horizon).
    pub offset: f32,
    /// Half-width (standard deviation) across the strip.
    pub width: f32,
    /// Half-length along the strip.
    pub length: f32,
    /// Brightness (linear; above 1 is a light source).
    pub intensity: f32,
}

const NO_STRIP: Strip = Strip { angle: 0.0, offset: 0.0, width: 0.1, length: 0.0, intensity: 0.0 };

/// A procedural environment seen in reflections.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Environment {
    /// Color straight above (linear).
    pub zenith: [f32; 3],
    /// Color at the horizon.
    pub horizon: [f32; 3],
    /// Color just below the horizon (seen by steep slopes).
    pub ground: [f32; 3],
    /// Color straight down; the ground fades to it away from the horizon.
    pub nadir: [f32; 3],
    /// Width of the step from sky to ground at the horizon (0.25 soft, 0.02 a crisp line).
    pub horizon_soft: f32,
    /// Brightness of a white glow just above the horizon (a bright distant sky).
    pub glow: f32,
    /// Width of that glow, in the same units as `horizon_soft`.
    pub glow_width: f32,
    /// How the sky fades from zenith to horizon: 0.5 holds the horizon color high
    /// up the sky, larger values keep the zenith color down toward the horizon.
    pub sky_curve: f32,
    /// Up to four soft boxes; unused ones have zero intensity.
    pub strips: [Strip; 4],
}

/// Precomputed per-strip constants for fast per-pixel evaluation.
#[derive(Clone, Copy, Default)]
struct PreparedStrip {
    sa: f32,
    ca: f32,
    offset: f32,
    length: f32,
    inv_2we2: f32,
    gain: f32,
    soft: f32,
    inv_2soft: f32,
}

/// Precomputed environment constants for a fixed roughness and rotation.
#[derive(Clone, Copy)]
pub(crate) struct PreparedEnv {
    zenith: [f32; 3],
    horizon_delta: [f32; 3],
    ground: [f32; 3],
    nadir_delta: [f32; 3],
    glow: f32,
    inv_glow: f32,
    rot_s: f32,
    rot_c: f32,
    sky_off: f32,
    inv_sky: f32,
    sky_curve: f32,
    inv_gnd: f32,
    n_strips: usize,
    strips: [PreparedStrip; 4],
}

impl PreparedEnv {
    pub(crate) fn new(env: &Environment, roughness: f32, rot: (f32, f32)) -> Self {
        let blur = roughness * 0.6;
        let rb = roughness * 0.45;
        let mut strips = [PreparedStrip::default(); 4];
        let mut n_strips = 0;
        let soft = 0.06 + rb * 1.5;
        let inv_2soft = 1.0 / (2.0 * soft);
        let rough_t = smooth((roughness - 0.10) * 5.0);
        let gain_exp = 1.0 - 0.38 * rough_t;
        for st in &env.strips {
            if st.intensity <= 0.0 {
                continue;
            }
            let (sa, ca) = st.angle.sin_cos();
            let we2 = st.width * st.width + rb * rb;
            let ratio = st.width / we2.sqrt();
            let gain = if rough_t > 0.0 { st.intensity * ratio.powf(gain_exp) } else { st.intensity * ratio };
            strips[n_strips] = PreparedStrip {
                sa,
                ca,
                offset: st.offset,
                length: st.length,
                inv_2we2: 0.5 / we2,
                gain,
                soft,
                inv_2soft,
            };
            n_strips += 1;
        }
        Self {
            zenith: env.zenith,
            horizon_delta: [
                env.horizon[0] - env.zenith[0],
                env.horizon[1] - env.zenith[1],
                env.horizon[2] - env.zenith[2],
            ],
            ground: env.ground,
            nadir_delta: [env.nadir[0] - env.ground[0], env.nadir[1] - env.ground[1], env.nadir[2] - env.ground[2]],
            glow: env.glow,
            inv_glow: 1.0 / (env.glow_width + blur * 0.5).max(1e-3),
            rot_s: rot.0,
            rot_c: rot.1,
            sky_off: blur * 0.5,
            inv_sky: 1.0 / (1.0 + blur),
            sky_curve: env.sky_curve,
            inv_gnd: 1.0 / (env.horizon_soft + blur),
            n_strips,
            strips,
        }
    }

    #[inline]
    pub(crate) fn radiance_parts(&self, r: [f32; 3]) -> ([f32; 3], f32) {
        let inv = 1.0 / (1.0 + r[2].max(-0.95));
        let (qx, qy) = (r[0] * inv, r[1] * inv);
        let px = qx * self.rot_c - qy * self.rot_s;
        let py = qx * self.rot_s + qy * self.rot_c;
        let q = (px * px + py * py).sqrt();
        let qs = if self.sky_curve == 0.5 { q.sqrt() } else { q.powf(self.sky_curve) };
        let t_sky = smooth((qs - self.sky_off) * self.inv_sky);
        let t_gnd = smooth((q - 1.0) * self.inv_gnd);
        let t_nadir = 1.0 - 1.0 / q.max(1.0);
        let mut room = [0.0f32; 3];
        for k in 0..3 {
            let sky = self.zenith[k] + self.horizon_delta[k] * t_sky;
            let gnd = self.ground[k] + self.nadir_delta[k] * t_nadir;
            room[k] = sky + (gnd - sky) * t_gnd;
        }
        let mut lights = 0.0;
        if self.glow > 0.0 {
            // Brightest at the horizon, fading up the sky and quickly into the ground.
            let u = (1.0 - q) * self.inv_glow;
            let u = if u < 0.0 { u * 4.0 } else { u };
            lights += self.glow * (-u * u).exp();
        }
        for st in &self.strips[..self.n_strips] {
            let u = px * st.ca + py * st.sa - st.offset;
            let v = -px * st.sa + py * st.ca;
            let g = (-u * u * st.inv_2we2).exp();
            let win = smooth((v + st.length + st.soft) * st.inv_2soft)
                * (1.0 - smooth((v - st.length + st.soft) * st.inv_2soft));
            lights += st.gain * g * win;
        }
        (room, lights)
    }

    #[inline]
    pub(crate) fn radiance(&self, r: [f32; 3]) -> [f32; 3] {
        let (room, lights) = self.radiance_parts(r);
        [room[0] + lights, room[1] + lights, room[2] + lights]
    }
}

impl Environment {
    /// Names of the built-in environments.
    pub const NAMES: [&'static str; 5] = ["studio", "softbox", "window", "dark", "sky"];

    /// Names of the built-in environments that include an open horizon, for
    /// mirror-like metals.
    pub const WITH_HORIZON: [&'static str; 6] = ["horizon", "studio", "softbox", "window", "dark", "sky"];

    /// A built-in environment by name.
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
            "horizon" => HORIZON,
            "studio" => STUDIO,
            "softbox" => SOFTBOX,
            "window" => WINDOW,
            "dark" => DARK,
            "sky" => SKY,
            _ => return None,
        })
    }

    /// Radiance reflected along unit direction `r`, seen through `roughness` (0..1).
    /// `rot` is the sine and cosine of an extra rotation of the studio.
    #[inline]
    pub fn radiance(&self, r: [f32; 3], roughness: f32, rot: (f32, f32)) -> [f32; 3] {
        PreparedEnv::new(self, roughness, rot).radiance(r)
    }

    /// [`Environment::radiance`] split into the room (the sky-to-floor gradient) and
    /// the light sources (the soft boxes, white). A clear coat reflects only a few
    /// percent, so in it the room all but disappears while the lights still show.
    #[inline]
    pub fn radiance_parts(&self, r: [f32; 3], roughness: f32, rot: (f32, f32)) -> ([f32; 3], f32) {
        PreparedEnv::new(self, roughness, rot).radiance_parts(r)
    }
}

#[inline]
fn smooth(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// An open landscape seen in a mirror finish: deep blue sky paling to a bright
/// line at a crisp horizon, dark ground below it that lightens toward the feet, and
/// two soft boxes high up. Tilted so the horizon crosses a flat face, it gives the
/// classic look of polished chrome lettering.
pub const HORIZON: Environment = Environment {
    zenith: [0.03, 0.065, 0.19],
    horizon: [0.62, 0.72, 0.90],
    ground: [0.03, 0.022, 0.016],
    nadir: [0.62, 0.46, 0.30],
    horizon_soft: 0.025,
    glow: 1.1,
    glow_width: 0.05,
    sky_curve: 1.5,
    strips: [
        Strip { angle: std::f32::consts::FRAC_PI_2, offset: 0.0, width: 0.05, length: 0.35, intensity: 1.4 },
        Strip { angle: 0.3, offset: 0.62, width: 0.03, length: 0.5, intensity: 1.2 },
        NO_STRIP,
        NO_STRIP,
    ],
};

/// A photo studio: a key soft box across the middle, a thin rim strip, a far fill,
/// in a dark room.
pub const STUDIO: Environment = Environment {
    zenith: [0.035, 0.035, 0.038],
    horizon: [0.02, 0.02, 0.022],
    ground: [0.012, 0.012, 0.012],
    nadir: [0.012, 0.012, 0.012],
    horizon_soft: 0.25,
    glow: 0.0,
    glow_width: 0.1,
    sky_curve: 0.5,
    strips: [
        Strip { angle: 0.5, offset: 0.07, width: 0.028, length: 0.9, intensity: 2.0 },
        Strip { angle: 0.5, offset: -0.17, width: 0.022, length: 1.0, intensity: 1.0 },
        Strip { angle: 0.5, offset: 0.55, width: 0.05, length: 0.8, intensity: 1.3 },
        Strip { angle: 0.5, offset: -0.06, width: 0.16, length: 1.0, intensity: 0.05 },
    ],
};

/// One large, very soft source to one side: a broad, even falloff.
pub const SOFTBOX: Environment = Environment {
    zenith: [0.03, 0.03, 0.03],
    horizon: [0.015, 0.015, 0.015],
    ground: [0.008, 0.008, 0.008],
    nadir: [0.008, 0.008, 0.008],
    horizon_soft: 0.25,
    glow: 0.0,
    glow_width: 0.1,
    sky_curve: 0.5,
    strips: [
        Strip { angle: 0.7, offset: 0.12, width: 0.07, length: 1.2, intensity: 1.5 },
        Strip { angle: 0.7, offset: -0.3, width: 0.08, length: 1.2, intensity: 0.12 },
        NO_STRIP,
        NO_STRIP,
    ],
};

/// Daylight from a window to one side: two bright panes, a dim room.
pub const WINDOW: Environment = Environment {
    zenith: [0.04, 0.042, 0.048],
    horizon: [0.03, 0.03, 0.032],
    ground: [0.02, 0.018, 0.016],
    nadir: [0.02, 0.018, 0.016],
    horizon_soft: 0.25,
    glow: 0.0,
    glow_width: 0.1,
    sky_curve: 0.5,
    strips: [
        Strip { angle: 0.0, offset: -0.1, width: 0.025, length: 0.1, intensity: 2.4 },
        Strip { angle: 0.0, offset: 0.03, width: 0.025, length: 0.1, intensity: 2.2 },
        Strip { angle: 0.0, offset: -0.03, width: 0.15, length: 0.3, intensity: 0.08 },
        NO_STRIP,
    ],
};

/// A dark room with one thin strip light: dramatic contrast.
pub const DARK: Environment = Environment {
    zenith: [0.015, 0.015, 0.017],
    horizon: [0.008, 0.008, 0.008],
    ground: [0.004, 0.004, 0.004],
    nadir: [0.004, 0.004, 0.004],
    horizon_soft: 0.25,
    glow: 0.0,
    glow_width: 0.1,
    sky_curve: 0.5,
    strips: [
        Strip { angle: 0.6, offset: 0.04, width: 0.02, length: 1.0, intensity: 2.6 },
        Strip { angle: 0.6, offset: 0.45, width: 0.04, length: 0.8, intensity: 0.8 },
        NO_STRIP,
        NO_STRIP,
    ],
};

/// Open sky over warm ground: deep blue overhead paling to a bright horizon, with a
/// band of bright cloud.
pub const SKY: Environment = Environment {
    zenith: [0.10, 0.20, 0.55],
    horizon: [0.85, 0.88, 0.95],
    ground: [0.16, 0.12, 0.08],
    nadir: [0.16, 0.12, 0.08],
    horizon_soft: 0.25,
    glow: 0.0,
    glow_width: 0.1,
    sky_curve: 0.5,
    strips: [
        Strip { angle: 1.2, offset: 0.16, width: 0.05, length: 1.0, intensity: 0.7 },
        NO_STRIP,
        NO_STRIP,
        NO_STRIP,
    ],
};

/// A material, as numbers. Colors are linear RGB.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Surface {
    /// Reflectance looking straight on; tinted for metals, about 0.04 for clear coats.
    pub f0: [f32; 3],
    /// Diffuse color; `None` uses the layer's own color.
    pub base: Option<[f32; 3]>,
    /// Share of diffusely lit base color, 0 for bare metal.
    pub diffuse: f32,
    /// Microscopic roughness, 0 mirror to 1 matte.
    pub roughness: f32,
    /// The surroundings seen in reflections.
    pub env: Environment,
    /// Reflection brightness.
    pub env_strength: f32,
    /// Direct highlight from the key light.
    pub specular: f32,
    /// A clear lacquer on top (white Fresnel reflection), 0..1.
    pub clearcoat: f32,
    /// Roughness of the clear lacquer, 0 mirror to 1 matte.
    pub coat_roughness: f32,
    /// Light catching edges and walls that face the light.
    pub edge: f32,
    /// Rainbow shift of reflectance with angle (holographic films).
    pub iridescence: f32,
    /// Rotates the studio, radians.
    pub sheen_angle: f32,
}

impl Default for Surface {
    fn default() -> Self {
        Self {
            f0: [0.95; 3],
            base: None,
            diffuse: 0.0,
            roughness: 0.08,
            env: STUDIO,
            env_strength: 1.0,
            specular: 0.6,
            clearcoat: 0.0,
            coat_roughness: 0.03,
            edge: 0.5,
            iridescence: 0.0,
            sheen_angle: 0.0,
        }
    }
}

/// Built-in foil metals: name and reflectance (linear RGB).
pub const METALS: [(&str, [f32; 3]); 6] = [
    ("gold", [1.0, 0.74, 0.32]),
    ("silver", [0.94, 0.94, 0.93]),
    ("rose_gold", [0.98, 0.66, 0.56]),
    ("copper", [0.95, 0.56, 0.38]),
    ("bronze", [0.78, 0.52, 0.28]),
    ("pewter", [0.62, 0.63, 0.65]),
];

/// Names of [`METALS`].
pub const METAL_NAMES: [&str; 6] = ["gold", "silver", "rose_gold", "copper", "bronze", "pewter"];

/// Built-in finishes: name, roughness, diffuse share, texture multiplier.
pub const FINISHES: [(&str, f32, f32, f32); 4] =
    [("mirror", 0.015, 0.0, 0.4), ("bright", 0.07, 0.0, 1.0), ("satin", 0.15, 0.06, 1.35), ("matte", 0.24, 0.36, 2.2)];

/// Names of [`FINISHES`].
pub const FINISH_NAMES: [&str; 4] = ["mirror", "bright", "satin", "matte"];

/// Brightness of the studio's lights as seen in a clear coat, relative to metals.
const COAT_GAIN: f32 = 4.0;

/// Soft shoulder for highlights above 0.7 (per channel, so hot highlights whiten).
#[inline]
fn shoulder(c: f32) -> f32 {
    if c <= 0.7 { c } else { 0.7 + 0.3 * (1.0 - (-(c - 0.7) / 0.3).exp()) }
}

/// Where the camera is: above `center` (pixels) at `distance` (pixels).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct View {
    /// Point under the camera, in pixels.
    pub center: (f32, f32),
    /// Camera height above the page, in pixels.
    pub distance: f32,
}

impl View {
    /// A view framing the covered area: centered on its bounding box, close enough
    /// that a flat surface sweeps across the middle of the studio.
    pub fn framing(coverage: &[f32], w: usize, h: usize) -> Self {
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        for ly in 0..h {
            let row = &coverage[ly * w..(ly + 1) * w];
            if let Some(a) = row.iter().position(|&c| c > 0.02) {
                let b = row.iter().rposition(|&c| c > 0.02).unwrap_or(a);
                x0 = x0.min(a);
                x1 = x1.max(b);
                y0 = y0.min(ly);
                y1 = y1.max(ly);
            }
        }
        if x0 > x1 {
            return Self { center: (w as f32 * 0.5, h as f32 * 0.5), distance: 1.25 * w.max(h) as f32 };
        }
        let size = ((x1 - x0 + 1).max(y1 - y0 + 1) as f32).max(16.0);
        Self { center: ((x0 + x1 + 1) as f32 * 0.5, (y0 + y1 + 1) as f32 * 0.5), distance: 1.25 * size }
    }

    /// A view of the whole document `canvas` (document units), in `layer`'s pixels:
    /// above its middle, at a distance of 1.25 times its long side. It belongs to the
    /// document, so a region render or another density sees the same reflections.
    pub fn over(canvas: Rect, layer: &Layer) -> Self {
        let d = layer.density;
        let (ox, oy) = layer.origin;
        let c = if canvas.w > 0.0 && canvas.h > 0.0 { canvas } else { layer.extent() };
        Self {
            center: (((c.x + c.w * 0.5 - ox) * d) as f32, ((c.y + c.h * 0.5 - oy) * d) as f32),
            distance: (1.25 * c.w.max(c.h) * d) as f32,
        }
    }

    /// A view above the document point `(x, y)` at `distance` document units.
    pub fn at(x: f64, y: f64, distance: f64, layer: &Layer) -> Self {
        let d = layer.density;
        let (ox, oy) = layer.origin;
        Self { center: (((x - ox) * d) as f32, ((y - oy) * d) as f32), distance: (distance * d).max(1.0) as f32 }
    }
}

/// The geometry of one shaded pixel: what it faces and what it reflects.
#[derive(Clone, Copy, Debug)]
pub struct Geo {
    /// Unit normal.
    pub n: [f32; 3],
    /// Cosine between normal and view.
    pub nv: f32,
    /// Reflected view direction in the environment's frame (after any tilt).
    pub r: [f32; 3],
    /// Schlick's Fresnel weight `(1 - nv)^5`.
    pub fres: f32,
    /// Direction toward the light.
    pub l: [f32; 3],
    /// Length of `l` in the page plane.
    pub lh: f32,
}

/// A [`Surface`] prepared for shading many pixels of one layer: the environment,
/// light and camera constants, computed once. Every material shades through this.
pub(crate) struct Shader<'a> {
    pub surface: &'a Surface,
    light: &'a Light,
    lref: [f32; 3],
    lcol: [f32; 3],
    exp: f32,
    bprep: BlinnPrep,
    env: PreparedEnv,
    coat: Option<PreparedEnv>,
    amb: f32,
    inv_ref_l: f32,
    positioned: bool,
    density: f64,
    origin: (f64, f64),
    view: View,
    /// Sine and cosine of the environment's tilt toward the viewer.
    tilt: (f32, f32),
}

/// Ambient share of a surface's diffuse light.
const SURFACE_AMBIENT: f32 = 0.35;

impl<'a> Shader<'a> {
    pub fn new(layer: &Layer, light: &'a Light, surface: &'a Surface, view: &View, tilt: f32) -> Self {
        let ext = layer.extent();
        let lref = light.dir_at(ext.x + ext.w * 0.5, ext.y + ext.h * 0.5, 0.0);
        let rough = surface.roughness.clamp(0.0, 1.0);
        let exp = (2.0 / (rough * rough + 1e-4) - 2.0).clamp(6.0, 6000.0);
        let rot = surface.sheen_angle.sin_cos();
        let amb = SURFACE_AMBIENT;
        let ref_l = (amb + (1.0 - amb) * lref[2].max(0.05)).max(1e-3);
        Self {
            surface,
            light,
            lref,
            lcol: light.color.map(|c| c * light.intensity),
            exp,
            bprep: BlinnPrep::new(lref, exp),
            env: PreparedEnv::new(&surface.env, rough, rot),
            coat: (surface.clearcoat > 0.0)
                .then(|| PreparedEnv::new(&surface.env, surface.coat_roughness.clamp(0.0, 1.0), rot)),
            amb,
            inv_ref_l: 1.0 / ref_l,
            positioned: light.position.is_some(),
            density: layer.density,
            origin: layer.origin,
            view: *view,
            tilt: tilt.sin_cos(),
        }
    }

    /// Geometry of pixel `(x, y)` of the layer with normal `n`.
    #[inline]
    pub fn geo(&self, x: usize, y: usize, n: [f32; 3]) -> Geo {
        let (l, lh) = if self.positioned {
            let px = self.origin.0 + (x as f64 + 0.5) / self.density;
            let py = self.origin.1 + (y as f64 + 0.5) / self.density;
            let l = self.light.dir_at(px, py, 0.0);
            (l, l[0].hypot(l[1]))
        } else {
            (self.lref, self.lref[0].hypot(self.lref[1]))
        };
        let d = self.view.distance.max(1.0);
        let vx = self.view.center.0 - (x as f32 + 0.5);
        let vy = self.view.center.1 - (y as f32 + 0.5);
        let vn = 1.0 / (vx * vx + vy * vy + d * d).sqrt();
        let v = [vx * vn, vy * vn, d * vn];
        let nv = (n[0] * v[0] + n[1] * v[1] + n[2] * v[2]).max(1e-3);
        let mut r = [2.0 * nv * n[0] - v[0], 2.0 * nv * n[1] - v[1], 2.0 * nv * n[2] - v[2]];
        if self.tilt.0 != 0.0 {
            // Tip the world back toward the viewer: what was straight up now lies
            // toward the top of the page, and the horizon crosses flat faces.
            let (st, ct) = self.tilt;
            r = [r[0], r[1] * ct + r[2] * st, -r[1] * st + r[2] * ct];
        }
        let om = 1.0 - nv;
        let om2 = om * om;
        Geo { n, nv, r, fres: om2 * om2 * om, l, lh }
    }

    /// Fresnel reflectance of the surface's own `f0` at this geometry, with its iridescence.
    #[inline]
    pub fn fresnel(&self, g: &Geo, f0: [f32; 3]) -> [f32; 3] {
        let mut f = [f0[0] + (1.0 - f0[0]) * g.fres, f0[1] + (1.0 - f0[1]) * g.fres, f0[2] + (1.0 - f0[2]) * g.fres];
        let irid = self.surface.iridescence;
        if irid > 0.0 {
            let r = g.r;
            let phase = 2.2 * (r[0] * 0.8 + r[1] * 0.45) + 3.0 * g.nv;
            for (k, fk) in f.iter_mut().enumerate() {
                let rb = 0.5 + 0.5 * (std::f32::consts::TAU * (phase + k as f32 / 3.0)).cos();
                *fk *= 1.0 + irid * (1.7 * rb - 1.0);
            }
        }
        f
    }

    /// The color of the surface (linear, straight alpha) at geometry `g`, lit by
    /// `lit` and `open` (shadow and occlusion), with diffuse color `albedo` and
    /// reflectance `f` (from [`Shader::fresnel`]). `bm` scales the reflection (brush
    /// grain).
    #[inline]
    pub fn shade(&self, g: &Geo, lit: f32, open: f32, albedo: [f32; 3], f: [f32; 3], bm: f32) -> [f32; 3] {
        let s = self.surface;
        let n = g.n;
        let l = g.l;
        let env = self.env.radiance(g.r);
        let shade = (0.55 + 0.45 * open) * (0.6 + 0.4 * lit);
        let nl = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
        let spec = if s.specular > 0.0 {
            let b = if self.positioned { blinn(n, l, self.exp) } else { self.bprep.eval(n, nl) };
            s.specular * b * lit
        } else {
            0.0
        };
        let edge = if s.edge > 0.0 {
            let slope = 1.0 - n[2];
            if slope > 0.01 {
                let hl = (n[0] * l[0] + n[1] * l[1]).max(0.0) / ((n[0] * n[0] + n[1] * n[1]).sqrt() + 1e-6) * g.lh;
                s.edge * smooth((slope - 0.01) * 5.0) * hl * lit
            } else {
                0.0
            }
        } else {
            0.0
        };
        let inv_ref_l = if self.positioned {
            1.0 / (self.amb + (1.0 - self.amb) * l[2].max(0.05)).max(1e-3)
        } else {
            self.inv_ref_l
        };
        let diffuse_light = (self.amb * open + (1.0 - self.amb) * nl * lit) * inv_ref_l;
        let coat = s.clearcoat * (0.04 + 0.96 * g.fres);
        let coat_env = match &self.coat {
            Some(cp) => {
                let (room, lights) = cp.radiance_parts(g.r);
                let lg = lights * COAT_GAIN;
                [room[0] + lg, room[1] + lg, room[2] + lg]
            }
            None => [0.0; 3],
        };
        let env_s = s.env_strength * bm;
        let e_lum = luminance(env) * env_s * shade;
        let deepen_amt = 1.3 * (1.0 - (s.diffuse * 2.4).min(0.85));
        let deepen = 1.0 + deepen_amt * (1.0 - smooth(e_lum * (1.0 / 0.45)));
        let lcol = self.lcol;
        let mut out = [0.0f32; 3];
        for k in 0..3 {
            let base = albedo[k] * s.diffuse * diffuse_light;
            let fk = f[k].clamp(1e-4, 1.0).powf(deepen);
            let refl = fk * env[k] * env_s * shade + f[k] * (spec * bm + edge) * lcol[k];
            let mut c = base + refl;
            if coat > 0.0 {
                c = c * (1.0 - coat) + coat * (coat_env[k] * s.env_strength + spec * lcol[k]);
            }
            out[k] = shoulder(c);
        }
        out
    }
}

/// Composites straight linear color `c` over premultiplied linear pixel `p` with
/// coverage `cov`. The mix of an edge happens in encoded sRGB, as every compositor
/// that later stacks doodla's output does. An opaque material (`opaque`) covers what
/// is under it; a clear one (a varnish) colors the pixel without changing its alpha.
#[inline]
pub(crate) fn composite(p: &mut [f32], c: [f32; 3], cov: f32, opaque: bool) {
    let a = p[3];
    if cov >= 1.0 {
        if opaque {
            p[..3].copy_from_slice(&c);
            p[3] = 1.0;
        } else {
            for k in 0..3 {
                p[k] = c[k] * a;
            }
        }
        return;
    }
    let inv_a = if a > 0.0 { 1.0 / a } else { 0.0 };
    let a_out = if opaque { a + (1.0 - a) * cov } else { a };
    if a_out <= 0.0 {
        return;
    }
    for k in 0..3 {
        let under = color::linear_to_srgb_fast((p[k] * inv_a).max(0.0));
        let over = color::linear_to_srgb_fast(c[k].max(0.0));
        // Premultiplied sRGB mix, then back to straight color and linear light.
        let mixed = if opaque { (under * a * (1.0 - cov) + over * cov) / a_out } else { under + (over - under) * cov };
        p[k] = color::srgb_to_linear_fast(mixed) * a_out;
    }
    p[3] = a_out;
}

/// Shades `surface` into `layer` (premultiplied **linear** light) wherever
/// `coverage` (one value per pixel, 0..1) is above zero, compositing it over what
/// is there. `terms` come from the height field of the surface.
pub fn shade_surface(
    layer: &mut Layer,
    coverage: &[f32],
    terms: &ReliefTerms,
    light: &Light,
    surface: &Surface,
    view: &View,
) {
    let (w, h) = (layer.width, layer.height);
    shade_surface_sub(layer, 0, 0, w, h, coverage, terms, light, surface, view, None, None);
}

/// Shades `surface` into a sub-rectangle `(x0..x0+bw, y0..y0+bh)` of `layer` (linear light).
#[allow(clippy::too_many_arguments)]
fn shade_surface_sub(
    layer: &mut Layer,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    coverage: &[f32],
    terms: &ReliefTerms,
    light: &Light,
    surface: &Surface,
    view: &View,
    brush_mod: Option<&[f32]>,
    film: Option<&Film>,
) {
    let lw = layer.width;
    let shader = Shader::new(layer, light, surface, view, 0.0);
    let film_prep = film.map(|f| (f, f.prepare(&surface.env, surface.sheen_angle, layer.density)));
    let (density, origin) = (layer.density, layer.origin);
    let opaque = surface.base.is_some();
    let slice = &mut layer.data[y0 * lw * 4..(y0 + bh) * lw * 4];
    par::rows_mut(slice, lw * 4, |ly, row| {
        let y = y0 + ly;
        for lx in 0..bw {
            let i = ly * bw + lx;
            let cov = coverage[i].clamp(0.0, 1.0);
            if !(cov > 0.0) {
                continue;
            }
            let x = x0 + lx;
            let p = &mut row[x * 4..x * 4 + 4];
            let g = shader.geo(x, y, terms.normals[i]);
            let mut f = shader.fresnel(&g, surface.f0);
            let mut extra = [0.0f32; 3];
            if let Some((fm, prep)) = &film_prep {
                let dx = origin.0 + (x as f64 + 0.5) / density;
                let dy = origin.1 + (y as f64 + 0.5) / density;
                let (mul, add) = fm.shade(&g, dx, dy, prep);
                f = std::array::from_fn(|k| (f[k] * mul[k]).min(1.0));
                let lit = 0.55 + 0.45 * terms.lit[i];
                extra = add.map(|a| a * lit);
            }
            let albedo = match surface.base {
                Some(b) => b,
                None => {
                    let inv_a = 1.0 / p[3].max(1e-6);
                    if p[3] > 0.0 { [p[0] * inv_a, p[1] * inv_a, p[2] * inv_a] } else { [0.0; 3] }
                }
            };
            let bm = brush_mod.map_or(1.0, |b| 1.0 + 0.16 * b[i]);
            let mut c = shader.shade(&g, terms.lit[i], terms.open[i], albedo, f, bm);
            if film_prep.is_some() {
                c = std::array::from_fn(|k| shoulder(c[k] + extra[k]));
            }
            composite(p, c, cov, opaque);
        }
    });
}

/// How a foil is stamped. Lengths are in document units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Foil {
    /// The foil's surface.
    pub surface: Surface,
    /// Surface texture strength (foil follows the paper and the die), 0..2.
    pub texture: f32,
    /// How far the die presses the foil into the sheet.
    pub deboss: f64,
    /// Lost foil at the edges and pinholes, 0 perfect to 1 worn.
    pub wear: f32,
    /// Document units per millimeter (sets the scale of texture and wear).
    pub mm: f64,
    /// Seed for texture and wear.
    pub seed: u64,
    /// Lighting of the sheet around the foil (the deboss shoulder and its shadow).
    pub paper: ReliefShading,
    /// The whole document, in document units: the camera that sees the reflection
    /// stands over it ([`View::over`]). An empty rectangle uses the layer's extent.
    pub canvas: Rect,
    /// A holographic or iridescent film on the metal, if any.
    pub film: Option<Film>,
}

/// Precomputed fBm simplex evaluator (avoids re-mixing octave seeds per pixel).
struct FastFbm {
    octs: Vec<(Noise, f32, f64)>,
    inv_norm: f32,
    inv_cell: f64,
    fade: f32,
}

impl FastFbm {
    fn new(seed: u64, cell: f64, density: f64, max_oct: f32) -> Self {
        Self::build(seed, cell, density, max_oct, 1.0, 2.0)
    }

    /// Variant with a tighter Nyquist fade so fine flakes and brush grain stay crisp
    /// at medium display densities while still fading cleanly before aliasing.
    fn new_crisp(seed: u64, cell: f64, density: f64, max_oct: f32) -> Self {
        Self::build(seed, cell, density, max_oct, 0.55, 1.1)
    }

    fn build(seed: u64, cell: f64, density: f64, max_oct: f32, fade_lo: f64, fade_span: f64) -> Self {
        let cell_px = cell * density;
        let fade = smooth(((cell_px - fade_lo) / fade_span) as f32);
        if fade <= 0.0 {
            return Self { octs: Vec::new(), inv_norm: 0.0, inv_cell: 1.0 / cell, fade: 0.0 };
        }
        let octaves = octaves_for(cell_px, max_oct).max(1.0);
        let full = octaves.floor() as u32;
        let frac = octaves - full as f32;
        let mut octs = Vec::with_capacity(full as usize + 1);
        let mut norm = 0.0f32;
        let mut amp = 1.0f32;
        let mut freq = 1.0f64;
        for o in 0..=full {
            let w = if o < full { 1.0 } else { frac };
            if w <= 0.0 {
                break;
            }
            let s = doodla_core::rng::mix64(seed ^ (o as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));
            octs.push((Noise::new(s), w * amp, freq));
            norm += w * amp;
            amp *= 0.5;
            freq *= 2.0;
        }
        Self { octs, inv_norm: if norm > 0.0 { 1.0 / norm } else { 0.0 }, inv_cell: 1.0 / cell, fade }
    }

    #[inline]
    fn sample(&self, dx: f64, dy: f64) -> f32 {
        if self.fade <= 0.0 {
            return 0.0;
        }
        let x = dx * self.inv_cell;
        let y = dy * self.inv_cell;
        let mut sum = 0.0f32;
        for &(n, w, freq) in &self.octs {
            sum += w * n.sample2(NoiseKind::Simplex, x * freq, y * freq);
        }
        sum * self.inv_norm * self.fade
    }

    /// Samples rotated and stretched along `(ca, sa)` by `along_scale` (e.g. 0.12 for 8:1 brushed streaks).
    #[inline]
    fn sample_aniso(&self, dx: f64, dy: f64, ca: f64, sa: f64, along_scale: f64) -> f32 {
        if self.fade <= 0.0 {
            return 0.0;
        }
        let u = (dx * ca + dy * sa) * self.inv_cell * along_scale;
        let v = (-dx * sa + dy * ca) * self.inv_cell;
        let mut sum = 0.0f32;
        for &(n, w, freq) in &self.octs {
            sum += w * n.sample2(NoiseKind::Simplex, u * freq, v * freq);
        }
        sum * self.inv_norm * self.fade
    }
}

/// How deep the tooth of a sheet shows through foil stamped on it, in millimeters
/// for a sheet height of 0 to 1. The die irons most of it flat; what is left is
/// what makes foil on rough stock glitter.
const PAPER_TOOTH_MM: f32 = 0.012;

/// Estimates the pixel padding needed around a relief's edge for shadows and AO.
pub(crate) fn lighting_margin_px(
    depth_doc: f64,
    density: f64,
    light: &Light,
    ext: doodla_core::Rect,
    s: &ReliefShading,
) -> f32 {
    let l = light.dir_at(ext.x + ext.w * 0.5, ext.y + ext.h * 0.5, 0.0);
    let horiz = (l[0] * l[0] + l[1] * l[1]).sqrt();
    let tan_e = if horiz > 1e-4 && l[2] > 0.0 { l[2] / horiz } else { 1.0 };
    let depth_px = (depth_doc.abs() * density * s.strength as f64) as f32;
    let shadow_reach = if s.shadow > 0.0 {
        (depth_px / tan_e.max(0.05)).min(256.0) + (s.shadow_softness * density) as f32 * 2.0
    } else {
        0.0
    };
    let ao_reach = if s.occlusion > 0.0 { (s.occlusion_radius * density) as f32 * 10.5 } else { 0.0 };
    shadow_reach.max(ao_reach) + 4.0
}

/// Stamps foil onto `layer` in the shape of `coverage` (0..1, any grid).
///
/// `paper` is the sheet's surface height (0 valleys to 1 peaks, as the paper
/// material returns it); when given, the foil follows the sheet's own tooth.
pub fn stamp_foil(layer: &mut Layer, coverage: &Field, foil: &Foil, light: &Light, paper: Option<&Field>) {
    // Infer subtle brush and paper-tooth pickup for direct Rust API callers.
    let r = foil.surface.roughness;
    let brush = if r > 0.12 && r < 0.25 { 1.0 } else { 0.0 };
    let tooth_boost = if r >= 0.25 {
        2.0
    } else if r > 0.12 {
        1.15
    } else {
        1.0
    };
    stamp_foil_with(layer, coverage, foil, light, paper, brush, tooth_boost);
}

/// Internal foil stamping with explicit satin brush strength and paper-tooth pickup multiplier.
pub(crate) fn stamp_foil_with(
    layer: &mut Layer,
    coverage: &Field,
    foil: &Foil,
    light: &Light,
    paper: Option<&Field>,
    brush: f32,
    tooth_boost: f32,
) {
    let (w, h) = (layer.width, layer.height);
    let density = layer.density;
    let cov = on_grid_cow(coverage, layer);
    let mm_px = (foil.mm * density) as f32;
    let die_w = (0.22 * mm_px).max(0.75);
    let spread = 0.1 * mm_px;
    let wear_band = if foil.wear > 0.0 { (0.60 * mm_px).max(1.0) } else { 0.0 };
    let light_pad = lighting_margin_px(foil.deboss, density, light, layer.extent(), &foil.paper);
    let margin = (die_w + spread).max(wear_band) + light_pad + 3.0;

    let bd = signed_distance_bounded_px(&cov.data, w, h, margin);
    let full_window = bd.empty || bd.exterior_inside || light.position.is_some();
    if bd.empty && !bd.exterior_inside {
        return;
    }

    let (x0, y0, bw, bh, sd_buf): (usize, usize, usize, usize, Vec<f32>) = if full_window {
        let sd = if bd.empty {
            let far = (w + h) as f32;
            vec![if bd.exterior_inside { far } else { -far }; w * h]
        } else {
            crate::distance::signed_distance_px(&cov.data, w, h)
        };
        (0, 0, w, h, sd)
    } else {
        (bd.x0, bd.y0, bd.bw, bd.bh, bd.data)
    };

    // Extract coverage for the active window.
    let mut held = vec![0.0f32; bw * bh];
    if bw == w && bh == h && x0 == 0 && y0 == 0 {
        held.copy_from_slice(&cov.data);
    } else {
        for ly in 0..bh {
            let src = &cov.data[(y0 + ly) * w + x0..(y0 + ly) * w + x0 + bw];
            held[ly * bw..(ly + 1) * bw].copy_from_slice(src);
        }
    }
    let view = View::over(foil.canvas, layer);
    let under = paper.map(|f| on_grid_cow(f, layer));

    // Imperfect adhesion: crisp small missing flakes at edges (leaving most of the
    // edge clean at moderate wear) and discrete pinholes, both biased toward the
    // paper's high grain so the debossed paper shows through underneath.
    if foil.wear > 0.0 {
        // Normalize the paper's height field over the stamped area so wear locks onto
        // high grain on every stock (fine kraft fibers, laid ribs, deep cotton rag).
        let (u_mean, u_std) = if let Some(u) = &under {
            let stats: Vec<(f64, f64, usize)> = par::map(bh, |ly| {
                let y = y0 + ly;
                let h_row = &held[ly * bw..(ly + 1) * bw];
                let u_row = &u.data[y * w + x0..y * w + x0 + bw];
                let (mut s, mut s2, mut n) = (0.0f64, 0.0f64, 0usize);
                for lx in 0..bw {
                    if h_row[lx] > 0.2 {
                        let v = u_row[lx] as f64;
                        s += v;
                        s2 += v * v;
                        n += 1;
                    }
                }
                (s, s2, n)
            });
            let (mut s, mut s2, mut n) = (0.0, 0.0, 0usize);
            for (a, b, c) in stats {
                s += a;
                s2 += b;
                n += c;
            }
            if n > 0 {
                let m = s / n as f64;
                let var = (s2 / n as f64 - m * m).max(0.0);
                (m as f32, (var.sqrt() as f32).max(0.03))
            } else {
                (0.5, 0.15)
            }
        } else {
            (0.5, 0.15)
        };
        let min_px = |px: f64| px / density.max(1e-6);
        let n_patch = FastFbm::new_crisp(foil.seed ^ 0x51, (1.25 * foil.mm).max(min_px(6.0)), density, 2.0);
        let n_flake = FastFbm::new_crisp(foil.seed ^ 0x9d, (0.46 * foil.mm).max(min_px(2.6)), density, 2.0);
        let n_pin1 = FastFbm::new_crisp(foil.seed ^ 0xa7, (0.42 * foil.mm).max(min_px(2.4)), density, 2.0);
        let n_pin2 = FastFbm::new_crisp(foil.seed ^ 0xe3, (0.26 * foil.mm).max(min_px(1.7)), density, 1.0);
        let n_grain = under
            .is_none()
            .then(|| FastFbm::new_crisp(foil.seed ^ 0x3b, (0.48 * foil.mm).max(min_px(2.5)), density, 2.0));
        let wear = foil.wear.clamp(0.0, 1.0);
        let inv_mm_px = 1.0 / mm_px.max(1e-3);
        let inv_decay = 1.0 / (0.20 + 0.55 * wear);
        let edge_thr = 0.87 - 0.50 * wear;
        let pin_thr = 0.86 - 0.40 * wear;
        let inv_2std = 1.0 / (1.8 * u_std);
        let u_lo = u_mean + 0.10 * u_std;
        let inv_d = 1.0 / density;
        let ox = layer.origin.0;
        let oy = layer.origin.1;
        par::rows_mut(&mut held, bw, |ly, row| {
            let y = y0 + ly;
            let dy = oy + (y as f64 + 0.5) * inv_d;
            let sd_row = &sd_buf[ly * bw..(ly + 1) * bw];
            let ym1 = y.saturating_sub(1);
            let yp1 = (y + 1).min(h - 1);
            let u_rows = under.as_ref().map(|u| {
                (&u.data[ym1 * w..(ym1 + 1) * w], &u.data[y * w..(y + 1) * w], &u.data[yp1 * w..(yp1 + 1) * w])
            });
            for (lx, a) in row.iter_mut().enumerate() {
                if *a <= 0.0 {
                    continue;
                }
                let x = x0 + lx;
                let dx = ox + (x as f64 + 0.5) * inv_d;
                let grain = match u_rows {
                    Some((r0, r1, r2)) => {
                        let xm1 = x.saturating_sub(1);
                        let xp1 = (x + 1).min(w - 1);
                        let u_avg =
                            (r0[xm1] + r0[x] + r0[xp1] + r1[xm1] + 2.0 * r1[x] + r1[xp1] + r2[xm1] + r2[x] + r2[xp1])
                                * 0.1;
                        smooth((u_avg - u_lo) * inv_2std)
                    }
                    None => smooth((0.5 + 0.9 * n_grain.as_ref().unwrap().sample(dx, dy) - 0.45) * 2.2),
                };
                let np = n_patch.sample(dx, dy);
                let patch = (0.5 + 0.95 * np).clamp(0.0, 1.0);
                // Edge flakes: discrete localized chips near the boundary, concentrated on high paper grain.
                let sd_mm = (sd_row[lx] * inv_mm_px).max(0.0);
                let edge_w = (-sd_mm * inv_decay).exp();
                let edge_miss = if edge_w > 0.05 {
                    let f = (0.5 + 0.95 * (0.52 * np + 0.48 * n_flake.sample(dx, dy))).clamp(0.0, 1.0);
                    smooth((edge_w * (0.76 * f + 0.42 * grain) - edge_thr) * 18.0)
                } else {
                    0.0
                };
                // Interior pinholes & grain-crest flakes: crisp small voids clustered in weak patches over high grain.
                let p_raw = (0.5 + 1.0 * (0.76 * n_pin1.sample(dx, dy) + 0.24 * n_pin2.sample(dx, dy))).clamp(0.0, 1.0);
                let pin_score = p_raw * p_raw.sqrt() * (0.54 + 0.46 * patch) * (0.56 + 0.72 * grain);
                let pin_miss = smooth((pin_score - pin_thr) * 20.0);
                *a *= (1.0 - edge_miss) * (1.0 - pin_miss);
            }
        });
    }

    // Height: the die's dent (reaching a little past the foil edge) plus texture on held foil.
    let tex = foil.texture.max(0.0);
    let t1 = (tex > 0.0).then(|| FastFbm::new(foil.seed ^ 0x13, 0.9 * foil.mm, density, 3.0));
    let t2 = (tex > 0.0).then(|| FastFbm::new(foil.seed ^ 0x29, 0.16 * foil.mm, density, 2.0));
    let b_noise =
        (brush > 0.0 && tex > 0.0).then(|| FastFbm::new_crisp(foil.seed ^ 0x77, 0.14 * foil.mm, density, 2.0));
    let (bsa, bca) = ((foil.surface.sheen_angle + 0.55) as f64).sin_cos();
    let depth = foil.deboss as f32;
    let a1 = tex * 0.008 * 0.9 * foil.mm as f32;
    let a2 = tex * 0.007 * 0.16 * foil.mm as f32;
    let a_brush = brush * tex.min(1.5) * 0.016 * foil.mm as f32;
    let a3 = tex * tooth_boost * PAPER_TOOTH_MM * foil.mm as f32;
    let inv_die_w = 1.0 / die_w;
    let inv_d = 1.0 / density;
    let ox = layer.origin.0;
    let oy = layer.origin.1;

    let mut hf = Field::new(bw, bh, sub_extent(layer, x0, y0, bw, bh));
    let mut brush_buf = (b_noise.is_some()).then(|| vec![0.0f32; bw * bh]);
    par::rows_mut(&mut hf.data, bw, |ly, row| {
        let y = y0 + ly;
        let dy = oy + (y as f64 + 0.5) * inv_d;
        let sd_row = &sd_buf[ly * bw..(ly + 1) * bw];
        let h_row = &held[ly * bw..(ly + 1) * bw];
        let u_row = under.as_ref().map(|u| &u.data[y * w + x0..y * w + x0 + bw]);
        for lx in 0..bw {
            let mut v = -depth * Profile::Flat.eval((sd_row[lx] + spread) * inv_die_w);
            let hval = h_row[lx];
            if tex > 0.0 && hval > 0.0 {
                let dx = ox + ((x0 + lx) as f64 + 0.5) * inv_d;
                let mut tv = a1 * t1.as_ref().unwrap().sample(dx, dy) + a2 * t2.as_ref().unwrap().sample(dx, dy);
                if let Some(bn) = &b_noise {
                    tv += a_brush * bn.sample_aniso(dx, dy, bca, bsa, 0.08);
                }
                if let Some(ur) = u_row {
                    tv += a3 * (ur[lx] - 0.5);
                }
                v += hval * tv;
            }
            row[lx] = v;
        }
    });
    if let (Some(bn), Some(bb)) = (&b_noise, &mut brush_buf) {
        par::rows_mut(bb, bw, |ly, row| {
            let y = y0 + ly;
            let dy = oy + (y as f64 + 0.5) * inv_d;
            let h_row = &held[ly * bw..(ly + 1) * bw];
            for lx in 0..bw {
                if h_row[lx] > 0.0 {
                    let dx = ox + ((x0 + lx) as f64 + 0.5) * inv_d;
                    row[lx] = (bn.sample_aniso(dx, dy, bca, bsa, 0.08) * 1.8).clamp(-1.0, 1.0);
                }
            }
        });
    }
    fast_blur_1ch(&mut hf.data, bw, bh, 0.5);

    let terms = light::terms_on_grid(&hf, density, light, &foil.paper);
    to_linear_sub(layer, x0, y0, bw, bh);
    light::apply_terms_linear_sub(layer, x0, y0, &hf, &terms, light, &foil.paper);
    shade_surface_sub(
        layer,
        x0,
        y0,
        bw,
        bh,
        &held,
        &terms,
        light,
        &foil.surface,
        &view,
        brush_buf.as_deref(),
        foil.film.as_ref(),
    );
    to_srgb_sub(layer, x0, y0, bw, bh);
}

/// How a clear spot gloss is laid. Lengths are in document units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Gloss {
    /// The clear coat's surface.
    pub surface: Surface,
    /// Thickness of the raised coat.
    pub thickness: f64,
    /// Width of the coat's rounded edge.
    pub edge_width: f64,
    /// How much the coat deepens the colors under it (the wet look), 0..1.
    pub deepen: f32,
    /// Lighting of the raised edge.
    pub shading: ReliefShading,
    /// The whole document (see [`Foil::canvas`]).
    pub canvas: Rect,
}

/// Lays a clear raised gloss over `layer` in the shape of `coverage`.
pub fn spot_gloss(layer: &mut Layer, coverage: &Field, gloss: &Gloss, light: &Light) {
    let (w, h) = (layer.width, layer.height);
    let density = layer.density;
    let cov = on_grid_cow(coverage, layer);
    let spec = HeightSpec {
        profile: Profile::Round,
        width: gloss.edge_width,
        depth: gloss.thickness,
        soften: 0.0,
        offset: 0.0,
    };
    let h_margin = spec_margin_px(&spec, density as f32);
    let l_margin = lighting_margin_px(gloss.thickness, density, light, layer.extent(), &gloss.shading);
    let bd = signed_distance_bounded_px(&cov.data, w, h, h_margin.max(l_margin));
    let full_window = bd.empty || bd.exterior_inside || light.position.is_some();
    if bd.empty && !bd.exterior_inside {
        return;
    }

    let (x0, y0, bw, bh, hf, cov_sub): (usize, usize, usize, usize, Field, Vec<f32>) = if full_window {
        let sd = if bd.empty {
            let far = (w + h) as f32;
            vec![if bd.exterior_inside { far } else { -far }; w * h]
        } else {
            crate::distance::signed_distance_px(&cov.data, w, h)
        };
        let hf = heights_from_px(&sd, &cov, density as f32, &spec);
        (0, 0, w, h, hf, cov.data.clone())
    } else {
        let hf = heights_on_bounded(&bd, layer, &spec);
        let mut sub = vec![0.0f32; bd.bw * bd.bh];
        for ly in 0..bd.bh {
            sub[ly * bd.bw..(ly + 1) * bd.bw]
                .copy_from_slice(&cov.data[(bd.y0 + ly) * w + bd.x0..(bd.y0 + ly) * w + bd.x0 + bd.bw]);
        }
        (bd.x0, bd.y0, bd.bw, bd.bh, hf, sub)
    };

    let terms = light::terms_on_grid(&hf, density, light, &gloss.shading);
    to_linear_sub(layer, x0, y0, bw, bh);
    // The wet look: colors under the coat deepen and saturate slightly.
    let deepen = gloss.deepen.clamp(0.0, 1.0);
    if deepen > 0.0 {
        let lw = layer.width;
        let slice = &mut layer.data[y0 * lw * 4..(y0 + bh) * lw * 4];
        par::rows_mut(slice, lw * 4, |ly, row| {
            let crow = &cov_sub[ly * bw..(ly + 1) * bw];
            for lx in 0..bw {
                let c = crow[lx].clamp(0.0, 1.0) * deepen;
                if c <= 0.0 {
                    continue;
                }
                let p = &mut row[(x0 + lx) * 4..(x0 + lx) * 4 + 4];
                let a = p[3].max(1e-6);
                let inv_a = 1.0 / a;
                let r = p[0] * inv_a;
                let g = p[1] * inv_a;
                let b = p[2] * inv_a;
                let lum = luminance([r, g, b]);
                for (k, v) in [r, g, b].into_iter().enumerate() {
                    let deep = v * (0.6 + 0.4 * v) + (v - lum) * 0.25;
                    p[k] = (v + (deep.max(0.0) - v) * c) * a;
                }
            }
        });
    }
    light::apply_terms_linear_sub(layer, x0, y0, &hf, &terms, light, &gloss.shading);
    let view = View::over(gloss.canvas, layer);
    shade_surface_sub(layer, x0, y0, bw, bh, &cov_sub, &terms, light, &gloss.surface, &view, None, None);
    to_srgb_sub(layer, x0, y0, bw, bh);
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn environments_are_finite_and_bright_on_strips() {
        for name in Environment::NAMES {
            let env = Environment::named(name).unwrap();
            for i in 0..200 {
                let a = i as f32 * 0.37;
                let z = (i as f32 / 200.0) * 2.0 - 1.0;
                let s = (1.0 - z * z).sqrt();
                let c = env.radiance([s * a.cos(), s * a.sin(), z], 0.3, (0.0, 1.0));
                assert!(c.iter().all(|v| v.is_finite() && *v >= 0.0), "{name}");
            }
        }
        // Rougher means dimmer, wider strips. Sample the center of the key strip
        // (inverse stereographic map of its center point).
        let st = STUDIO.strips[0];
        let (px, py) = (st.offset * st.angle.cos(), st.offset * st.angle.sin());
        let q2 = px * px + py * py;
        let r = [2.0 * px / (1.0 + q2), 2.0 * py / (1.0 + q2), (1.0 - q2) / (1.0 + q2)];
        let on = STUDIO.radiance(r, 0.0, (0.0, 1.0));
        let rough = STUDIO.radiance(r, 0.8, (0.0, 1.0));
        assert!(on[0] > 1.0 && on[0] > rough[0], "{on:?} {rough:?}");
    }
}
