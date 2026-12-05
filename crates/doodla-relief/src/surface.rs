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

use crate::distance::signed_distance_px;
use crate::height::Profile;
use crate::light::{self, Light, ReliefShading, ReliefTerms, blinn, luminance};
use doodla_core::blur::{self, Edge};
use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::{Field, Layer, color, par};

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
    /// Color below the horizon (seen by steep slopes).
    pub ground: [f32; 3],
    /// Up to four soft boxes; unused ones have zero intensity.
    pub strips: [Strip; 4],
}

impl Environment {
    /// Names of the built-in environments.
    pub const NAMES: [&'static str; 5] = ["studio", "softbox", "window", "dark", "sky"];

    /// A built-in environment by name.
    pub fn named(name: &str) -> Option<Self> {
        Some(match name {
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
        let (room, lights) = self.radiance_parts(r, roughness, rot);
        [room[0] + lights, room[1] + lights, room[2] + lights]
    }

    /// [`Environment::radiance`] split into the room (the sky-to-floor gradient) and
    /// the light sources (the soft boxes, white). A clear coat reflects only a few
    /// percent, so in it the room all but disappears while the lights still show.
    #[inline]
    pub fn radiance_parts(&self, r: [f32; 3], roughness: f32, rot: (f32, f32)) -> ([f32; 3], f32) {
        let inv = 1.0 / (1.0 + r[2].max(-0.95));
        let (qx, qy) = (r[0] * inv, r[1] * inv);
        let (s, c) = rot;
        let px = qx * c - qy * s;
        let py = qx * s + qy * c;
        let q = (px * px + py * py).sqrt();
        let blur = roughness * 0.6;
        // The sky gradient runs on the square root of the distance from the zenith, so
        // the narrow range of directions a flat stamp reflects still spans part of it.
        let t_sky = smooth((q.sqrt() - blur * 0.5) / (1.0 + blur));
        let t_gnd = smooth((q - 1.0) / (0.25 + blur));
        let mut room = [0.0f32; 3];
        for k in 0..3 {
            let sky = self.zenith[k] + (self.horizon[k] - self.zenith[k]) * t_sky;
            room[k] = sky + (self.ground[k] - sky) * t_gnd;
        }
        let rb = roughness * 0.45;
        let mut lights = 0.0;
        for st in &self.strips {
            if st.intensity <= 0.0 {
                continue;
            }
            let (sa, ca) = st.angle.sin_cos();
            let u = px * ca + py * sa - st.offset;
            let v = -px * sa + py * ca;
            let we2 = st.width * st.width + rb * rb;
            let g = (-u * u / (2.0 * we2)).exp() * st.width / we2.sqrt();
            let soft = 0.06 + rb * 1.5;
            let win =
                smooth((v + st.length + soft) / (2.0 * soft)) * (1.0 - smooth((v - st.length + soft) / (2.0 * soft)));
            lights += st.intensity * g * win;
        }
        (room, lights)
    }
}

#[inline]
fn smooth(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// A photo studio: a key soft box across the middle, a thin rim strip, a far fill,
/// in a dark room.
pub const STUDIO: Environment = Environment {
    zenith: [0.035, 0.035, 0.038],
    horizon: [0.02, 0.02, 0.022],
    ground: [0.012, 0.012, 0.012],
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
    [("mirror", 0.015, 0.0, 0.4), ("bright", 0.07, 0.0, 1.0), ("satin", 0.2, 0.05, 1.3), ("matte", 0.38, 0.15, 1.8)];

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
    /// that a flat surface sweeps across the middle of the studio. Framing on the
    /// shape rather than the canvas keeps a small stamp on a big sheet looking as
    /// rich as a large one.
    pub fn framing(coverage: &[f32], w: usize, h: usize) -> Self {
        let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
        for y in 0..h {
            let row = &coverage[y * w..(y + 1) * w];
            if let Some(a) = row.iter().position(|&c| c > 0.02) {
                let b = row.iter().rposition(|&c| c > 0.02).unwrap_or(a);
                x0 = x0.min(a);
                x1 = x1.max(b);
                y0 = y0.min(y);
                y1 = y1.max(y);
            }
        }
        if x0 > x1 {
            return Self { center: (w as f32 * 0.5, h as f32 * 0.5), distance: 1.25 * w.max(h) as f32 };
        }
        let size = ((x1 - x0 + 1).max(y1 - y0 + 1) as f32).max(16.0);
        Self { center: ((x0 + x1 + 1) as f32 * 0.5, (y0 + y1 + 1) as f32 * 0.5), distance: 1.25 * size }
    }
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
    let w = layer.width;
    let d = view.distance.max(1.0);
    let (cx, cy) = view.center;
    let ext = layer.extent();
    let lref = light.dir_at(ext.x + ext.w * 0.5, ext.y + ext.h * 0.5, 0.0);
    let lcol = light.color.map(|c| c * light.intensity);
    let rough = surface.roughness.clamp(0.0, 1.0);
    let exp = (2.0 / (rough * rough + 1e-4) - 2.0).clamp(6.0, 6000.0);
    let rot = surface.sheen_angle.sin_cos();
    let amb = 0.35f32;
    let ref_l = (amb + (1.0 - amb) * lref[2].max(0.05)).max(1e-3);
    let positioned = light.position.is_some();
    let density = layer.density;
    let origin = layer.origin;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let mut l = lref;
        for x in 0..w {
            let i = y * w + x;
            let cov = coverage[i].clamp(0.0, 1.0);
            if cov <= 0.0 {
                continue;
            }
            if positioned {
                let px = origin.0 + (x as f64 + 0.5) / density;
                let py = origin.1 + (y as f64 + 0.5) / density;
                l = light.dir_at(px, py, 0.0);
            }
            let n = terms.normals[i];
            let lit = terms.lit[i];
            let open = terms.open[i];
            let p = &mut row[x * 4..x * 4 + 4];
            // View vector toward the camera.
            let (vx, vy, vz) = (cx - (x as f32 + 0.5), cy - (y as f32 + 0.5), d);
            let vn = 1.0 / (vx * vx + vy * vy + vz * vz).sqrt();
            let v = [vx * vn, vy * vn, vz * vn];
            let nv = (n[0] * v[0] + n[1] * v[1] + n[2] * v[2]).max(1e-3);
            let r = [2.0 * nv * n[0] - v[0], 2.0 * nv * n[1] - v[1], 2.0 * nv * n[2] - v[2]];
            let fres = (1.0 - nv).powi(5);
            let mut f = [0.0f32; 3];
            for k in 0..3 {
                f[k] = surface.f0[k] + (1.0 - surface.f0[k]) * fres;
            }
            if surface.iridescence > 0.0 {
                let phase = 2.2 * (r[0] * 0.8 + r[1] * 0.45) + 3.0 * nv;
                for (k, fk) in f.iter_mut().enumerate() {
                    let rb = 0.5 + 0.5 * (std::f32::consts::TAU * (phase + k as f32 / 3.0)).cos();
                    *fk *= 1.0 + surface.iridescence * (1.7 * rb - 1.0);
                }
            }
            let env = surface.env.radiance(r, rough, rot);
            let shade = (0.55 + 0.45 * open) * (0.6 + 0.4 * lit);
            let nl = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
            let spec = surface.specular * blinn(n, l, exp) * lit;
            let slope = 1.0 - n[2];
            let hl = (n[0] * l[0] + n[1] * l[1]).max(0.0) / (n[0].hypot(n[1]) + 1e-6) * (l[0].hypot(l[1]));
            let edge = surface.edge * smooth((slope - 0.01) / 0.2) * hl * lit;
            let diffuse_light = (amb * open + (1.0 - amb) * nl * lit) / ref_l;
            let fc = 0.04 + 0.96 * fres;
            let coat = surface.clearcoat * fc;
            // Soft boxes are far brighter than paper white: a 4 % clear reflection
            // of one still reads close to white, so the coat sees the studio boosted.
            let coat_env = if surface.clearcoat > 0.0 {
                let (room, lights) = surface.env.radiance_parts(r, surface.coat_roughness.clamp(0.0, 1.0), rot);
                room.map(|c| c + lights * COAT_GAIN)
            } else {
                [0.0; 3]
            };
            // Dim reflections in a colored metal look more saturated (light that
            // bounces between micro facets is tinted twice), so gold darks read as
            // amber-brown instead of gray-tan.
            let e_lum = luminance(env) * surface.env_strength * shade;
            let deepen = 1.0 + 1.3 * (1.0 - smooth(e_lum / 0.45));
            let a = p[3];
            for k in 0..3 {
                let under = p[k] / a.max(1e-6);
                let albedo = surface.base.map_or(under, |b| b[k]);
                let base = albedo * surface.diffuse * diffuse_light;
                let fk = f[k].clamp(1e-4, 1.0).powf(deepen);
                let refl = fk * env[k] * surface.env_strength * shade + f[k] * (spec + edge) * lcol[k];
                let mut c = base + refl;
                c = c * (1.0 - coat) + coat * (coat_env[k] * surface.env_strength + spec * lcol[k]);
                let c = shoulder(c);
                p[k] = p[k] * (1.0 - cov) + c * cov;
            }
            p[3] = a + (1.0 - a) * cov;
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
}

/// Fine fractal noise in -1..1 for every pixel at feature size `cell` (document
/// units), faded out where the feature drops below about two pixels.
fn noise_field(layer: &Layer, seed: u64, cell: f64, max_oct: f32) -> (Vec<f32>, f32) {
    let (w, h) = (layer.width, layer.height);
    let cell_px = cell * layer.density;
    let fade = smooth(((cell_px - 1.0) / 2.0) as f32);
    let mut out = vec![0.0f32; w * h];
    if fade <= 0.0 {
        return (out, 0.0);
    }
    let oct = octaves_for(cell_px, max_oct);
    let n = Noise::new(seed);
    let inv = 1.0 / cell;
    par::rows_mut(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (dx, dy) = layer.pixel_center(x, y);
            *o = n.fbm2(NoiseKind::Simplex, dx * inv, dy * inv, oct, 0.5);
        }
    });
    (out, fade)
}

/// How deep the tooth of a sheet shows through foil stamped on it, in millimeters
/// for a sheet height of 0 to 1. The die irons most of it flat; what is left is
/// what makes foil on rough stock glitter.
const PAPER_TOOTH_MM: f32 = 0.012;

/// Stamps foil onto `layer` in the shape of `coverage` (0..1, any grid).
///
/// `paper` is the sheet's surface height (0 valleys to 1 peaks, as the paper
/// material returns it); when given, the foil follows the sheet's own tooth.
pub fn stamp_foil(layer: &mut Layer, coverage: &Field, foil: &Foil, light: &Light, paper: Option<&Field>) {
    let (w, h) = (layer.width, layer.height);
    let density = layer.density;
    let cov = coverage.on_grid_of(layer);
    let sd = signed_distance_px(&cov.data, w, h);
    let mm_px = (foil.mm * density) as f32;

    // Where the foil actually holds.
    let mut held = cov.data.clone();
    if foil.wear > 0.0 {
        let (n1, f1) = noise_field(layer, foil.seed ^ 0x51, 0.35 * foil.mm, 3.0);
        let (n2, f2) = noise_field(layer, foil.seed ^ 0xa7, 0.09 * foil.mm, 2.0);
        let wear = foil.wear.clamp(0.0, 1.0);
        let band = (0.45 * mm_px).max(1.0);
        par::rows_mut(&mut held, w, |y, row| {
            for (x, a) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let e = sd[i] / band;
                let thr = wear * (0.55 + 0.45 * n1[i] * f1);
                let keep = smooth((e - thr + 0.12) / 0.24);
                let u = 0.5 + 0.5 * n2[i] * f2;
                let pin = smooth((u - (1.0 - 0.16 * wear)) / 0.04);
                *a *= keep * (1.0 - pin);
            }
        });
    }

    // Height: the die's dent (reaching a little past the foil edge) plus texture.
    let tex = foil.texture.max(0.0);
    let (t1, g1) = if tex > 0.0 { noise_field(layer, foil.seed ^ 0x13, 0.9 * foil.mm, 3.0) } else { (Vec::new(), 0.0) };
    let (t2, g2) =
        if tex > 0.0 { noise_field(layer, foil.seed ^ 0x29, 0.16 * foil.mm, 2.0) } else { (Vec::new(), 0.0) };
    let die_w = (0.22 * mm_px).max(0.75);
    let spread = 0.1 * mm_px;
    let depth = foil.deboss as f32;
    let a1 = tex * g1 * 0.008 * 0.9 * foil.mm as f32;
    let a2 = tex * g2 * 0.007 * 0.16 * foil.mm as f32;
    let under = paper.map(|f| f.on_grid_of(layer));
    let a3 = tex * PAPER_TOOTH_MM * foil.mm as f32;
    let mut hf = Field::new(w, h, layer.extent());
    par::rows_mut(&mut hf.data, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let mut v = -depth * Profile::Flat.eval((sd[i] + spread) / die_w);
            if tex > 0.0 {
                v += held[i] * (a1 * t1[i] + a2 * t2[i]);
                if let Some(u) = &under {
                    v += a3 * (u.data[i] - 0.5);
                }
            }
            *o = v;
        }
    });
    blur::gaussian_field(&mut hf, 0.5, 0.5, Edge::Extend);

    let terms = light::terms_on_grid(&hf, density, light, &foil.paper);
    color::to_linear_premul(&mut layer.data);
    light::apply_terms_linear(layer, &hf, &terms, light, &foil.paper);
    let view = View::framing(&cov.data, w, h);
    shade_surface(layer, &held, &terms, light, &foil.surface, &view);
    color::to_srgb_premul(&mut layer.data);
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
}

/// Lays a clear raised gloss over `layer` in the shape of `coverage`.
pub fn spot_gloss(layer: &mut Layer, coverage: &Field, gloss: &Gloss, light: &Light) {
    let (w, h) = (layer.width, layer.height);
    let density = layer.density;
    let cov = coverage.on_grid_of(layer);
    let sd = signed_distance_px(&cov.data, w, h);
    let spec = crate::height::HeightSpec {
        profile: Profile::Round,
        width: gloss.edge_width,
        depth: gloss.thickness,
        soften: 0.0,
        offset: 0.0,
    };
    let hf = crate::height::heights_from_px(&sd, &cov, density as f32, &spec);
    let terms = light::terms_on_grid(&hf, density, light, &gloss.shading);
    color::to_linear_premul(&mut layer.data);
    // The wet look: colors under the coat deepen and saturate slightly.
    let deepen = gloss.deepen.clamp(0.0, 1.0);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let c = cov.data[y * w + x].clamp(0.0, 1.0) * deepen;
            if c <= 0.0 {
                continue;
            }
            let p = &mut row[x * 4..x * 4 + 4];
            let a = p[3].max(1e-6);
            let lum = luminance([p[0] / a, p[1] / a, p[2] / a]);
            for k in 0..3 {
                let v = p[k] / a;
                let deep = v * (0.6 + 0.4 * v) + (v - lum) * 0.25;
                p[k] = (v + (deep.max(0.0) - v) * c) * a;
            }
        }
    });
    light::apply_terms_linear(layer, &hf, &terms, light, &gloss.shading);
    let view = View::framing(&cov.data, w, h);
    shade_surface(layer, &cov.data, &terms, light, &gloss.surface, &view);
    color::to_srgb_premul(&mut layer.data);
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
