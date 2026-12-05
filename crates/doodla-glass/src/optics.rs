//! The optics every glass op shares.
//!
//! A sheet of glass lies over a layer. Its top surface is a height field; its bottom
//! is flat. A ray from the viewer (straight down) refracts at the top surface by
//! Snell's law and travels `thickness` down to the layer, landing to one side of
//! where it entered: that offset is the whole distortion. Each color channel has its
//! own index of refraction (dispersion), so steep slopes split into color fringes.
//!
//! On top of that: scattering from a rough or frosted face (a blur of what is
//! beneath, and a milky haze), absorption by tinted glass (deeper where the path
//! through the glass is longer), Fresnel reflection of a procedural environment
//! and key-light specular highlights (with normal-derivative antialiasing so rims
//! stay silky smooth at close zoom), subtle edge darkening at steep slopes, and
//! caustics: the same surface focuses the light that falls through it onto the
//! layer beneath.
//!
//! Everything here works in pixels on the layer's grid, in linear light.

use doodla_core::blur::{self, Edge};
use doodla_core::op::{MAX_BYTES, check_alloc};
use doodla_core::{Layer, Result, color, par};
use doodla_relief::surface::Environment;

/// How the glass bends, scatters, tints and reflects light. Lengths are in pixels.
#[derive(Clone, Copy, Debug)]
pub struct Optics {
    /// Distance from the glass surface down to the layer: how far a bent ray travels
    /// before it lands, so how strongly slopes distort.
    pub thickness: f32,
    /// Index of refraction for green light (1.5 for window glass, 1.33 for water).
    pub ior: f32,
    /// Difference of the index of refraction between blue and red light.
    pub dispersion: f32,
    /// Standard deviation of the scattering blur of a frosted face.
    pub frost: f32,
    /// Milky light scattered by a frosted face, 0..1.
    pub haze: f32,
    /// Color of that scattered light (linear).
    pub haze_color: [f32; 3],
    /// Linear transmittance looking straight through; longer paths absorb more.
    pub tint: [f32; 3],
    /// Multiplier of the Fresnel reflection of the environment (1 is physical).
    pub reflection: f32,
    /// What the glass reflects.
    pub env: Environment,
    /// Blur of reflections, 0 mirror to 1 matte.
    pub roughness: f32,
    /// How dark the glass gets where rays cannot leave it (steep slopes), 0..1.
    pub edges: f32,
    /// Strength of the caustics cast onto the layer beneath, 0..1.
    pub caustics: f32,
    /// Distance from the surface to where the caustic light lands.
    pub caustic_distance: f32,
    /// Direction the light comes from in the canvas plane, radians (0 from the right).
    pub light_angle: f32,
    /// Height of the light above the horizon, radians.
    pub light_elevation: f32,
    /// Strength of the key light's highlight on the surface (sun glints on water,
    /// a soft sheen on a glass object), 0 for none.
    pub glints: f32,
    /// Tightness of that highlight: thousands for pinpoint glints, around a hundred
    /// for a soft sheen.
    pub glint_power: f32,
    /// Whether the surface reflects part of the light away (false for hot air,
    /// which bends light without a surface).
    pub fresnel: bool,
    /// Maximum fraction of transmitted light removed at extreme slopes when `edges = 1`.
    pub edge_max: f32,
    /// Gain on environment light strips seen in Fresnel reflections.
    pub env_light_gain: f32,
    /// Crisp key-light specular highlight on curved ribs, dimples, drops and bevels.
    pub key_spec: f32,
    /// Tightness of [`Self::key_spec`]: higher is thinner and sharper.
    pub key_power: f32,
    /// Grazing Fresnel rim highlight for thick sculpted glass objects (letters, panels),
    /// so clear glass reads clearly even over dark pictures.
    pub rim_glow: f32,
    /// Subtle internal-refraction bright crescent on the far inner rim of water droplets.
    pub drop_caustic: f32,
    /// Whether high surface curvature smears the refracted view (false for water so pool
    /// caustics stay razor-sharp).
    pub smear: bool,
    /// Where the layer sits in the whole document, so the reflection camera and other
    /// document-wide geometry are the same in a region render as in a full one.
    pub frame: Frame,
    /// Scattered light takes its color from the blurred scene around each pixel:
    /// `haze color = scene * haze_scene[0] + haze_scene[1]` (linear). `None` uses
    /// [`Self::haze_color`] everywhere.
    pub haze_scene: Option<[f32; 2]>,
    /// Work in linear light (true for every glass; false treats the sRGB values as light).
    pub linear: bool,
    /// Name of the op, for error messages.
    pub op: &'static str,
}

/// The layer's place in the document, in pixels: its offset from the document's
/// top-left corner and the document's size. `cw <= 0` means the layer is the document.
#[derive(Clone, Copy, Debug, Default, PartialEq)]
pub struct Frame {
    /// Offset of the layer's left edge from the document's, pixels.
    pub ox: f64,
    /// Offset of the layer's top edge from the document's, pixels.
    pub oy: f64,
    /// Document width, pixels.
    pub cw: f64,
    /// Document height, pixels.
    pub ch: f64,
}

impl Frame {
    /// The frame of a layer that is the whole document.
    pub fn whole(w: usize, h: usize) -> Self {
        Self { ox: 0.0, oy: 0.0, cw: w as f64, ch: h as f64 }
    }

    /// The document size, falling back to the layer's when unset.
    pub fn size(&self, w: usize, h: usize) -> (f64, f64) {
        if self.cw > 0.0 && self.ch > 0.0 { (self.cw, self.ch) } else { (w as f64, h as f64) }
    }

    /// The whole-pixel offset (`ox`, `oy` rounded): anchors lattices to the document.
    pub fn offset_px(&self) -> (i64, i64) {
        (self.ox.round() as i64, self.oy.round() as i64)
    }
}

impl Default for Optics {
    fn default() -> Self {
        Self {
            thickness: 20.0,
            ior: 1.5,
            dispersion: 0.0,
            frost: 0.0,
            haze: 0.0,
            haze_color: [0.8, 0.8, 0.8],
            tint: [1.0; 3],
            reflection: 1.0,
            env: doodla_relief::surface::WINDOW,
            roughness: 0.05,
            edges: 0.35,
            caustics: 0.0,
            caustic_distance: 20.0,
            light_angle: -2.356,
            light_elevation: 1.0,
            glints: 0.0,
            glint_power: 4000.0,
            fresnel: true,
            edge_max: 0.28,
            env_light_gain: 1.1,
            key_spec: 0.30,
            key_power: 420.0,
            rim_glow: 0.0,
            drop_caustic: 0.0,
            smear: true,
            frame: Frame::default(),
            haze_scene: None,
            linear: true,
            op: "glass",
        }
    }
}

/// The glass over one layer: heights and optional per-pixel maps, all on the layer's
/// grid (row-major, one value per pixel).
#[derive(Clone, Copy, Default)]
pub struct Pane<'a> {
    /// Surface heights in pixels.
    pub height: &'a [f32],
    /// Where there is glass, 0..1; `None` means everywhere.
    pub cover: Option<&'a [f32]>,
    /// Per-pixel share of [`Optics::frost`], 0..1; `None` means all of it everywhere.
    pub frost: Option<&'a [f32]>,
    /// Per-pixel share of [`Optics::haze`], 0..1; `None` means all of it everywhere.
    pub haze: Option<&'a [f32]>,
    /// Optional shadow multiplier (0..1, 1 = unshadowed) applied to the layer beneath
    /// in linear light before refraction.
    pub shadow: Option<&'a [f32]>,
}

/// Soft shoulder for light above 0.8, so hot highlights roll off toward white
/// instead of clipping.
#[inline(always)]
fn shoulder(c: f32) -> f32 {
    if c <= 0.8 {
        c
    } else {
        let d = c - 0.8;
        0.8 + 0.2 * d / (0.2 + d)
    }
}

/// `base` (what shows through) plus added light `add`, rolled off by the shoulder
/// without ever darkening what shows through (white stays white).
#[inline(always)]
fn lighten(base: f32, add: f32) -> f32 {
    shoulder(base + add).max(base.min(1.0))
}

/// Builds one valid premultiplied pixel from color channels that were sampled along
/// different rays (dispersion): `c[k]` came with coverage `a[k]`. The result's
/// coverage is the mean of the rays', and each channel keeps its own ray's color.
#[inline(always)]
fn merge_rays(c: [f32; 4], ar: f32, ab: f32) -> [f32; 4] {
    let ag = c[3];
    let a = (ar + ag + ab) * (1.0 / 3.0);
    let unpre = |v: f32, av: f32| if av > 1e-6 { v * (a / av) } else { 0.0 };
    [unpre(c[0], ar), unpre(c[1], ag), unpre(c[2], ab), a]
}

/// Fast `exp(x)` for `x <= 0.0`; returns `0.0` for `x <= -12.0`.
/// Monotonic and smooth, accurate to `< 3e-4`, avoiding libm calls in the hot loop.
#[inline(always)]
fn fast_exp_neg(x: f32) -> f32 {
    if x <= -12.0 {
        return 0.0;
    }
    if x >= 0.0 {
        return 1.0;
    }
    let t = x * std::f32::consts::LOG2_E;
    let ti = t.floor();
    let f = t - ti;
    let poly = 1.0 + f * (std::f32::consts::LN_2 + f * (0.240_226_5 + f * 0.055_504_1));
    let bits = ((ti as i32 + 127) << 23) as u32;
    f32::from_bits(bits) * poly
}

/// Fast `nh.powf(p)` for Blinn-Phong specular lobes (`nh` in `0..=1`, `p >= 1`).
#[inline(always)]
fn fast_pow_nh(nh: f32, p: f32) -> f32 {
    let u = 1.0 - nh;
    // Since ln(1 - u) <= -u, if p * u >= 12 then nh^p <= exp(-12) < 6e-6.
    if u <= 0.0 {
        return 1.0;
    }
    if p * u >= 12.0 {
        return 0.0;
    }
    let ln_nh = -u * (1.0 + u * (0.5 + u * (0.333_333_34 + u * 0.25)));
    fast_exp_neg(p * ln_nh)
}

#[inline(always)]
pub(crate) fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline(always)]
fn smooth01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Reflects a coordinate back into `0..=n-1` (mirror edges), so rays that land off
/// the canvas see a plausible continuation instead of a smeared edge.
#[inline]
fn mirror(v: f32, n: usize) -> f32 {
    let m = (n - 1) as f32;
    if v >= 0.0 && v <= m {
        return v;
    }
    if m <= 0.0 {
        return 0.0;
    }
    let p = 2.0 * m;
    let mut r = v.rem_euclid(p);
    if r > m {
        r = p - r;
    }
    r
}

/// Precomputed environment strip for fast per-pixel reflection without recomputing `sin_cos`.
#[derive(Clone, Copy, Default)]
struct FastStrip {
    sa: f32,
    ca: f32,
    offset: f32,
    width: f32,
    width2: f32,
    length: f32,
    intensity: f32,
    // Precomputed for the base roughness (fast path when normal variance is small).
    base_inv_2we2: f32,
    base_gain: f32,
    base_soft: f32,
    base_inv_2soft: f32,
}

const ROOM_LUT_N: usize = 128;
const ROOM_Q2_MAX: f32 = 2.25;
const LIGHT_LUT_N: usize = 160;
const LIGHT_ROUGH_N: usize = 64;
const LIGHT_ROUGH_DELTA: f32 = 0.30;
const LIGHT_LIM: f32 = 1.4;

/// Precomputed procedural environment evaluator. Folds studio rotation into strip
/// axes and caches the room gradient (1D) and light strips at two roughness levels
/// (2D Mip 0 sharp + Mip 1 rough) in cache-resident LUTs, falling back to exact
/// analytic widening only at extreme sub-pixel curvature.
struct GlassEnv {
    zenith: [f32; 3],
    horizon_delta: [f32; 3],
    ground: [f32; 3],
    base_rough: f32,
    n_strips: usize,
    strips: [FastStrip; 4],
    room_lut: [[f32; 3]; ROOM_LUT_N],
    light_lut: Vec<f32>,
    light_lut_rough: Vec<f32>,
}

impl GlassEnv {
    fn new(env: &Environment, base_rough: f32, rot: (f32, f32), build_lut: bool) -> Self {
        let base_rough = base_rough.clamp(0.0, 1.0);
        let blur = base_rough * 0.6;
        let rb = base_rough * 0.45;
        let soft = 0.06 + rb * 1.5;
        let inv_2soft = 1.0 / (2.0 * soft);
        let (rot_s, rot_c) = rot;
        let mut strips = [FastStrip::default(); 4];
        let mut n_strips = 0;
        for st in &env.strips {
            if st.intensity <= 0.0 {
                continue;
            }
            let (sa0, ca0) = st.angle.sin_cos();
            // Fold environment rotation `(rot_s, rot_c)` directly into the strip basis so
            // per-pixel evaluation needs no extra 2D rotation.
            let ca = rot_c * ca0 + rot_s * sa0;
            let sa = rot_c * sa0 - rot_s * ca0;
            let width2 = st.width * st.width;
            let we2 = width2 + rb * rb;
            let ratio = st.width / we2.sqrt();
            strips[n_strips] = FastStrip {
                sa,
                ca,
                offset: st.offset,
                width: st.width,
                width2,
                length: st.length,
                intensity: st.intensity,
                base_inv_2we2: 0.5 / we2,
                base_gain: st.intensity * ratio,
                base_soft: soft,
                base_inv_2soft: inv_2soft,
            };
            n_strips += 1;
        }
        let zenith = env.zenith;
        let horizon_delta =
            [env.horizon[0] - env.zenith[0], env.horizon[1] - env.zenith[1], env.horizon[2] - env.zenith[2]];
        let ground = env.ground;
        let base_sky_off = blur * 0.5;
        let base_inv_sky = 1.0 / (1.0 + blur);
        let base_inv_gnd = 1.0 / (0.25 + blur);

        let mut room_lut = [[0.0f32; 3]; ROOM_LUT_N];
        for (i, entry) in room_lut.iter_mut().enumerate() {
            let q2 = (i as f32 / (ROOM_LUT_N - 1) as f32) * ROOM_Q2_MAX;
            let q = q2.sqrt();
            let t_sky = smooth01((q.sqrt() - base_sky_off) * base_inv_sky);
            let mut room = [
                zenith[0] + horizon_delta[0] * t_sky,
                zenith[1] + horizon_delta[1] * t_sky,
                zenith[2] + horizon_delta[2] * t_sky,
            ];
            if q2 > 1.0 {
                let t_gnd = smooth01((q - 1.0) * base_inv_gnd);
                for k in 0..3 {
                    room[k] += (ground[k] - room[k]) * t_gnd;
                }
            }
            *entry = room;
        }

        let (light_lut, light_lut_rough) = if build_lut && n_strips > 0 {
            let mut buf = vec![0.0f32; LIGHT_LUT_N * LIGHT_LUT_N];
            let step = (2.0 * LIGHT_LIM) / (LIGHT_LUT_N - 1) as f32;
            let active = &strips[..n_strips];
            par::rows_mut(&mut buf, LIGHT_LUT_N, |iy, row| {
                let qy = -LIGHT_LIM + iy as f32 * step;
                for (ix, cell) in row.iter_mut().enumerate() {
                    let qx = -LIGHT_LIM + ix as f32 * step;
                    let mut lights = 0.0;
                    for st in active {
                        let u = qx * st.ca + qy * st.sa - st.offset;
                        let arg = u * u * st.base_inv_2we2;
                        if arg >= 11.0 {
                            continue;
                        }
                        let v = -qx * st.sa + qy * st.ca;
                        let av = v.abs();
                        if av >= st.length + st.base_soft {
                            continue;
                        }
                        let g = fast_exp_neg(-arg);
                        let win = smooth01((st.length + st.base_soft - av) * st.base_inv_2soft);
                        lights += st.base_gain * g * win;
                    }
                    *cell = lights;
                }
            });

            let r1 = (base_rough + LIGHT_ROUGH_DELTA).min(1.0);
            let rb1 = r1 * 0.45;
            let rb1_2 = rb1 * rb1;
            let soft1 = 0.06 + rb1 * 1.5;
            let inv_2soft1 = 1.0 / (2.0 * soft1);
            let mut buf1 = vec![0.0f32; LIGHT_ROUGH_N * LIGHT_ROUGH_N];
            let step1 = (2.0 * LIGHT_LIM) / (LIGHT_ROUGH_N - 1) as f32;
            for iy in 0..LIGHT_ROUGH_N {
                let qy = -LIGHT_LIM + iy as f32 * step1;
                let row = &mut buf1[iy * LIGHT_ROUGH_N..(iy + 1) * LIGHT_ROUGH_N];
                for (ix, cell) in row.iter_mut().enumerate() {
                    let qx = -LIGHT_LIM + ix as f32 * step1;
                    let mut lights = 0.0;
                    for st in active {
                        let u = qx * st.ca + qy * st.sa - st.offset;
                        let we2 = st.width2 + rb1_2;
                        let arg = 0.5 * u * u / we2;
                        if arg >= 11.0 {
                            continue;
                        }
                        let v = -qx * st.sa + qy * st.ca;
                        let av = v.abs();
                        if av >= st.length + soft1 {
                            continue;
                        }
                        let g = fast_exp_neg(-arg);
                        let win = smooth01((st.length + soft1 - av) * inv_2soft1);
                        lights += st.intensity * (st.width / we2.sqrt()) * g * win;
                    }
                    *cell = lights;
                }
            }
            (buf, buf1)
        } else {
            (Vec::new(), Vec::new())
        };

        Self { zenith, horizon_delta, ground, base_rough, n_strips, strips, room_lut, light_lut, light_lut_rough }
    }

    #[inline(always)]
    fn base_lights_analytic(&self, qx: f32, qy: f32) -> f32 {
        let mut lights = 0.0;
        for st in &self.strips[..self.n_strips] {
            let u = qx * st.ca + qy * st.sa - st.offset;
            let arg = u * u * st.base_inv_2we2;
            if arg >= 11.0 {
                continue;
            }
            let v = -qx * st.sa + qy * st.ca;
            let av = v.abs();
            if av >= st.length + st.base_soft {
                continue;
            }
            let g = fast_exp_neg(-arg);
            let win = smooth01((st.length + st.base_soft - av) * st.base_inv_2soft);
            lights += st.base_gain * g * win;
        }
        lights
    }

    #[inline(always)]
    fn sample_lut(lut: &[f32], n: usize, qx: f32, qy: f32) -> f32 {
        let scale = (n - 1) as f32 / (2.0 * LIGHT_LIM);
        let fx = (qx + LIGHT_LIM) * scale;
        let fy = (qy + LIGHT_LIM) * scale;
        let x0 = (fx as usize).min(n - 2);
        let y0 = (fy as usize).min(n - 2);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        let r0 = y0 * n + x0;
        let r1 = r0 + n;
        let c00 = lut[r0];
        let c10 = lut[r0 + 1];
        let c01 = lut[r1];
        let c11 = lut[r1 + 1];
        let top = c00 + (c10 - c00) * tx;
        let bot = c01 + (c11 - c01) * tx;
        top + (bot - top) * ty
    }

    #[inline(always)]
    fn room_from_lut(&self, q2: f32) -> [f32; 3] {
        if q2 < ROOM_Q2_MAX {
            let s = q2 * ((ROOM_LUT_N - 1) as f32 / ROOM_Q2_MAX);
            let i = (s as usize).min(ROOM_LUT_N - 2);
            let t = s - i as f32;
            let a = self.room_lut[i];
            let b = self.room_lut[i + 1];
            [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
        } else {
            self.ground
        }
    }

    #[inline(always)]
    fn radiance_parts(&self, r: [f32; 3], extra_rough: f32) -> ([f32; 3], f32) {
        let inv = 1.0 / (1.0 + r[2].max(-0.95));
        let (qx, qy) = (r[0] * inv, r[1] * inv);
        let q2 = qx * qx + qy * qy;

        if extra_rough <= 0.025 {
            let room = self.room_from_lut(q2);
            let lights = if !self.light_lut.is_empty() && qx.abs() < LIGHT_LIM && qy.abs() < LIGHT_LIM {
                Self::sample_lut(&self.light_lut, LIGHT_LUT_N, qx, qy)
            } else {
                self.base_lights_analytic(qx, qy)
            };
            return (room, lights);
        }

        if extra_rough <= LIGHT_ROUGH_DELTA
            && !self.light_lut.is_empty()
            && qx.abs() < LIGHT_LIM
            && qy.abs() < LIGHT_LIM
        {
            let room = self.room_from_lut(q2);
            let l0 = Self::sample_lut(&self.light_lut, LIGHT_LUT_N, qx, qy);
            let l1 = Self::sample_lut(&self.light_lut_rough, LIGHT_ROUGH_N, qx, qy);
            let t = extra_rough * (1.0 / LIGHT_ROUGH_DELTA);
            return (room, l0 + (l1 - l0) * t);
        }

        let q = q2.sqrt();
        let rough = (self.base_rough + extra_rough).min(1.0);
        let blur = rough * 0.6;
        let rb = rough * 0.45;
        let rb2 = rb * rb;
        let soft = 0.06 + rb * 1.5;
        let inv_2soft = 1.0 / (2.0 * soft);
        let t_sky = smooth01((q.sqrt() - blur * 0.5) / (1.0 + blur));
        let mut room = [
            self.zenith[0] + self.horizon_delta[0] * t_sky,
            self.zenith[1] + self.horizon_delta[1] * t_sky,
            self.zenith[2] + self.horizon_delta[2] * t_sky,
        ];
        if q2 > 1.0 {
            let t_gnd = smooth01((q - 1.0) / (0.25 + blur));
            for k in 0..3 {
                room[k] += (self.ground[k] - room[k]) * t_gnd;
            }
        }
        let mut lights = 0.0;
        for st in &self.strips[..self.n_strips] {
            let u = qx * st.ca + qy * st.sa - st.offset;
            let we2 = st.width2 + rb2;
            let arg = 0.5 * u * u / we2;
            if arg >= 11.0 {
                continue;
            }
            let v = -qx * st.sa + qy * st.ca;
            let av = v.abs();
            if av >= st.length + soft {
                continue;
            }
            let inv_we = 1.0 / we2.sqrt();
            let g = fast_exp_neg(-arg);
            let win = smooth01((st.length + soft - av) * inv_2soft);
            lights += st.intensity * (st.width * inv_we) * g * win;
        }
        (room, lights)
    }
}

/// An RGBA buffer possibly at reduced resolution along X and/or Y, sampled in full-grid
/// pixel coordinates without expanding back to full resolution.
struct MipBuf {
    data: Vec<f32>,
    w: usize,
    h: usize,
    inv_fx: f32,
    inv_fy: f32,
    off_x: f32,
    off_y: f32,
}

impl MipBuf {
    /// Builds a Gaussian-blurred copy of `src` (`w x h` RGBA) at reduced resolution when
    /// `sigma` allows it, avoiding full-resolution blur and expansion passes.
    ///
    /// Reduced cells sit on the document's pixel grid: `phase` is the layer's offset in
    /// the document modulo 4 (any reduction factor divides 4).
    fn blurred(src: &[f32], w: usize, h: usize, sigma: f32, phase: (usize, usize)) -> Self {
        let f: usize = if sigma >= 4.5 && w >= 8 && h >= 8 {
            4
        } else if sigma >= 1.45 && w >= 4 && h >= 4 {
            2
        } else {
            1
        };
        if f == 1 {
            let mut data = src.to_vec();
            blur::gaussian_planes::<4>(&mut data, w, h, sigma, sigma, Edge::Extend);
            return Self { data, w, h, inv_fx: 1.0, inv_fy: 1.0, off_x: 0.0, off_y: 0.0 };
        }
        let (sx, sy) = (phase.0 % f, phase.1 % f);
        let (rw, rh) = ((sx + w).div_ceil(f), (sy + h).div_ceil(f));
        let mut data = box_reduce_rgba(src, w, h, f, (sx, sy));
        // Box averaging of width `f` adds variance (f^2 - 1) / 12; bilinear sampling on
        // the reduced grid adds ~f^2 / 12. Subtract both before blurring at reduced scale.
        let f2 = (f * f) as f32;
        let var_rem = (sigma * sigma - (f2 - 1.0) / 12.0 - f2 / 12.0).max(0.0);
        let s_rem = var_rem.sqrt() / f as f32;
        if s_rem > 0.25 {
            blur::gaussian_planes::<4>(&mut data, rw, rh, s_rem, s_rem, Edge::Extend);
        }
        let off = 0.5 * (f - 1) as f32;
        Self {
            data,
            w: rw,
            h: rh,
            inv_fx: 1.0 / f as f32,
            inv_fy: 1.0 / f as f32,
            off_x: off - sx as f32,
            off_y: off - sy as f32,
        }
    }

    /// Fast 2x box reduction of `src`, aligned to the document pixel grid with `phase` in `{0, 1}^2`
    /// and full-grid stride `stride` (2, 4, or 8) and document-grid offset `doc_phase = offset % stride`.
    fn reduce_2x(
        src: &[f32],
        w: usize,
        h: usize,
        phase: (usize, usize),
        stride: usize,
        doc_phase: (usize, usize),
    ) -> Self {
        let (sx, sy) = phase;
        let (rw, rh) = ((sx + w).div_ceil(2), (sy + h).div_ceil(2));
        let data = box_reduce_2x_rgba(src, w, h, (sx, sy));
        let off = 0.5 * (stride - 1) as f32;
        Self {
            data,
            w: rw,
            h: rh,
            inv_fx: 1.0 / stride as f32,
            inv_fy: 1.0 / stride as f32,
            off_x: off - doc_phase.0 as f32,
            off_y: off - doc_phase.1 as f32,
        }
    }

    #[inline]
    fn sample_ch(&self, fx: f32, fy: f32, ch: usize) -> f32 {
        let sx = ((fx - self.off_x) * self.inv_fx).clamp(0.0, (self.w - 1) as f32);
        let sy = ((fy - self.off_y) * self.inv_fy).clamp(0.0, (self.h - 1) as f32);
        let x0 = sx as usize;
        let y0 = sy as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let tx = sx - x0 as f32;
        let ty = sy - y0 as f32;
        let r0 = y0 * self.w;
        let r1 = y1 * self.w;
        let c00 = self.data[(r0 + x0) * 4 + ch];
        let c10 = self.data[(r0 + x1) * 4 + ch];
        let c01 = self.data[(r1 + x0) * 4 + ch];
        let c11 = self.data[(r1 + x1) * 4 + ch];
        let top = c00 + (c10 - c00) * tx;
        let bot = c01 + (c11 - c01) * tx;
        top + (bot - top) * ty
    }

    #[inline]
    fn sample_rgba(&self, fx: f32, fy: f32) -> [f32; 4] {
        let sx = ((fx - self.off_x) * self.inv_fx).clamp(0.0, (self.w - 1) as f32);
        let sy = ((fy - self.off_y) * self.inv_fy).clamp(0.0, (self.h - 1) as f32);
        let x0 = sx as usize;
        let y0 = sy as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let tx = sx - x0 as f32;
        let ty = sy - y0 as f32;
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let i00 = (y0 * self.w + x0) * 4;
        let i10 = (y0 * self.w + x1) * 4;
        let i01 = (y1 * self.w + x0) * 4;
        let i11 = (y1 * self.w + x1) * 4;
        let d = &self.data;
        [
            d[i00] * w00 + d[i10] * w10 + d[i01] * w01 + d[i11] * w11,
            d[i00 + 1] * w00 + d[i10 + 1] * w10 + d[i01 + 1] * w01 + d[i11 + 1] * w11,
            d[i00 + 2] * w00 + d[i10 + 2] * w10 + d[i01 + 2] * w01 + d[i11 + 2] * w11,
            d[i00 + 3] * w00 + d[i10 + 3] * w10 + d[i01 + 3] * w01 + d[i11 + 3] * w11,
        ]
    }

    #[inline(always)]
    fn sample_ga(&self, fx: f32, fy: f32) -> (f32, f32) {
        let sx = ((fx - self.off_x) * self.inv_fx).clamp(0.0, (self.w - 1) as f32);
        let sy = ((fy - self.off_y) * self.inv_fy).clamp(0.0, (self.h - 1) as f32);
        let x0 = sx as usize;
        let y0 = sy as usize;
        let x1 = (x0 + 1).min(self.w - 1);
        let y1 = (y0 + 1).min(self.h - 1);
        let tx = sx - x0 as f32;
        let ty = sy - y0 as f32;
        let w00 = (1.0 - tx) * (1.0 - ty);
        let w10 = tx * (1.0 - ty);
        let w01 = (1.0 - tx) * ty;
        let w11 = tx * ty;
        let i00 = (y0 * self.w + x0) * 4;
        let i10 = (y0 * self.w + x1) * 4;
        let i01 = (y1 * self.w + x0) * 4;
        let i11 = (y1 * self.w + x1) * 4;
        let d = &self.data;
        (
            d[i00 + 1] * w00 + d[i10 + 1] * w10 + d[i01 + 1] * w01 + d[i11 + 1] * w11,
            d[i00 + 3] * w00 + d[i10 + 3] * w10 + d[i01 + 3] * w01 + d[i11 + 3] * w11,
        )
    }
}

/// Box-averages `f x f` cells of RGBA; the first cell starts `phase` pixels before the
/// grid (edge pixels repeat to fill it).
fn box_reduce_rgba(src: &[f32], w: usize, h: usize, f: usize, phase: (usize, usize)) -> Vec<f32> {
    let (sx, sy) = phase;
    let (rw, rh) = ((sx + w).div_ceil(f), (sy + h).div_ceil(f));
    let mut out = vec![0.0f32; rw * rh * 4];
    let norm = 1.0 / (f * f) as f32;
    par::rows_mut(&mut out, rw * 4, |j, row| {
        for b in 0..f {
            let y = (j * f + b).saturating_sub(sy).min(h - 1);
            let srow = &src[y * w * 4..(y + 1) * w * 4];
            // Interior cells need no clamping.
            let first = sx.div_ceil(f);
            let full_end = (sx + w) / f;
            for i in 0..rw {
                let mut acc = [0.0f32; 4];
                if i >= first && i < full_end {
                    let base = (i * f - sx) * 4;
                    for a in 0..f {
                        let p = base + a * 4;
                        for c in 0..4 {
                            acc[c] += srow[p + c];
                        }
                    }
                } else {
                    for a in 0..f {
                        let x = (i * f + a).saturating_sub(sx).min(w - 1) * 4;
                        for c in 0..4 {
                            acc[c] += srow[x + c];
                        }
                    }
                }
                let o = i * 4;
                for c in 0..4 {
                    row[o + c] += acc[c] * norm;
                }
            }
        }
    });
    out
}

/// Fast 2x2 RGBA box reducer with document-grid alignment `phase` in `{0, 1}^2`.
fn box_reduce_2x_rgba(src: &[f32], w: usize, h: usize, phase: (usize, usize)) -> Vec<f32> {
    let (sx, sy) = phase;
    let (rw, rh) = ((sx + w).div_ceil(2), (sy + h).div_ceil(2));
    let mut out = vec![0.0f32; rw * rh * 4];
    let first = sx; // 0 or 1
    let full_end = (sx + w) / 2;
    par::rows_mut(&mut out, rw * 4, |j, row| {
        let y0 = (j * 2).saturating_sub(sy).min(h - 1);
        let y1 = (j * 2 + 1).saturating_sub(sy).min(h - 1);
        let r0 = &src[y0 * w * 4..(y0 + 1) * w * 4];
        let r1 = &src[y1 * w * 4..(y1 + 1) * w * 4];
        for i in 0..rw {
            let o = i * 4;
            let (p0, p1) = if i >= first && i < full_end {
                let x = (i * 2 - sx) * 4;
                (x, x + 4)
            } else {
                ((i * 2).saturating_sub(sx).min(w - 1) * 4, (i * 2 + 1).saturating_sub(sx).min(w - 1) * 4)
            };
            for c in 0..4 {
                row[o + c] = 0.25 * (r0[p0 + c] + r0[p1 + c] + r1[p0 + c] + r1[p1 + c]);
            }
        }
    });
    out
}

/// Document-aligned 2D mipmap pyramid (2x, 4x, 8x) built lazily when high refraction
/// minification needs prefiltered taps to eliminate aliasing without blurring flat areas.
struct MipPyramid {
    mip1: Option<MipBuf>,
    mip2: Option<MipBuf>,
    mip3: Option<MipBuf>,
}

impl MipPyramid {
    fn empty() -> Self {
        Self { mip1: None, mip2: None, mip3: None }
    }

    fn build(src: &[f32], w: usize, h: usize, offset: (i64, i64), max_span: f32) -> Self {
        if max_span <= 2.0 || w < 2 || h < 2 {
            return Self::empty();
        }
        let (ox, oy) = offset;
        let p1 = (ox.rem_euclid(2) as usize, oy.rem_euclid(2) as usize);
        let mip1 = MipBuf::reduce_2x(src, w, h, p1, 2, p1);
        let mip2 = if max_span > 4.5 && mip1.w >= 2 && mip1.h >= 2 {
            let p2 = (ox.div_euclid(2).rem_euclid(2) as usize, oy.div_euclid(2).rem_euclid(2) as usize);
            let d2 = (ox.rem_euclid(4) as usize, oy.rem_euclid(4) as usize);
            Some(MipBuf::reduce_2x(&mip1.data, mip1.w, mip1.h, p2, 4, d2))
        } else {
            None
        };
        let mip3 = if max_span > 9.5 {
            mip2.as_ref().and_then(|m2| {
                (m2.w >= 2 && m2.h >= 2).then(|| {
                    let p3 = (ox.div_euclid(4).rem_euclid(2) as usize, oy.div_euclid(4).rem_euclid(2) as usize);
                    let d3 = (ox.rem_euclid(8) as usize, oy.rem_euclid(8) as usize);
                    MipBuf::reduce_2x(&m2.data, m2.w, m2.h, p3, 8, d3)
                })
            })
        } else {
            None
        };
        Self { mip1: Some(mip1), mip2, mip3 }
    }

    /// Trilinear RGBA lookup at already-mirrored coordinates `(fx, fy)` and mip `lod >= 0`.
    #[inline(always)]
    fn sample_rgba(&self, src: &[f32], w: usize, h: usize, fx: f32, fy: f32, lod: f32) -> [f32; 4] {
        if lod <= 0.0 {
            return sample_rgba_src(src, w, h, fx, fy);
        }
        let Some(m1) = &self.mip1 else {
            return sample_rgba_src(src, w, h, fx, fy);
        };
        if lod < 1.0 {
            let a = sample_rgba_src(src, w, h, fx, fy);
            let b = m1.sample_rgba(fx, fy);
            return [
                a[0] + (b[0] - a[0]) * lod,
                a[1] + (b[1] - a[1]) * lod,
                a[2] + (b[2] - a[2]) * lod,
                a[3] + (b[3] - a[3]) * lod,
            ];
        }
        let Some(m2) = &self.mip2 else {
            return m1.sample_rgba(fx, fy);
        };
        if lod < 2.0 {
            let t = lod - 1.0;
            let a = m1.sample_rgba(fx, fy);
            let b = m2.sample_rgba(fx, fy);
            return [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
                a[3] + (b[3] - a[3]) * t,
            ];
        }
        let Some(m3) = &self.mip3 else {
            return m2.sample_rgba(fx, fy);
        };
        if lod < 3.0 {
            let t = lod - 2.0;
            let a = m2.sample_rgba(fx, fy);
            let b = m3.sample_rgba(fx, fy);
            return [
                a[0] + (b[0] - a[0]) * t,
                a[1] + (b[1] - a[1]) * t,
                a[2] + (b[2] - a[2]) * t,
                a[3] + (b[3] - a[3]) * t,
            ];
        }
        m3.sample_rgba(fx, fy)
    }

    /// Trilinear single-channel lookup at already-mirrored coordinates `(fx, fy)` and mip `lod >= 0`.
    #[inline(always)]
    fn sample_ch(&self, src: &[f32], w: usize, h: usize, fx: f32, fy: f32, ch: usize, lod: f32) -> f32 {
        if lod <= 0.0 {
            return sample_ch_src(src, w, h, fx, fy, ch);
        }
        let Some(m1) = &self.mip1 else {
            return sample_ch_src(src, w, h, fx, fy, ch);
        };
        if lod < 1.0 {
            let a = sample_ch_src(src, w, h, fx, fy, ch);
            let b = m1.sample_ch(fx, fy, ch);
            return a + (b - a) * lod;
        }
        let Some(m2) = &self.mip2 else {
            return m1.sample_ch(fx, fy, ch);
        };
        if lod < 2.0 {
            let a = m1.sample_ch(fx, fy, ch);
            let b = m2.sample_ch(fx, fy, ch);
            return a + (b - a) * (lod - 1.0);
        }
        let Some(m3) = &self.mip3 else {
            return m2.sample_ch(fx, fy, ch);
        };
        if lod < 3.0 {
            let a = m2.sample_ch(fx, fy, ch);
            let b = m3.sample_ch(fx, fy, ch);
            return a + (b - a) * (lod - 2.0);
        }
        m3.sample_ch(fx, fy, ch)
    }

    /// Trilinear green + alpha lookup at already-mirrored coordinates `(fx, fy)` and mip `lod >= 0`.
    #[inline(always)]
    fn sample_ga(&self, src: &[f32], w: usize, h: usize, fx: f32, fy: f32, lod: f32) -> (f32, f32) {
        if lod <= 0.0 {
            return sample_ga_src(src, w, h, fx, fy);
        }
        let Some(m1) = &self.mip1 else {
            return sample_ga_src(src, w, h, fx, fy);
        };
        if lod < 1.0 {
            let (ag, aa) = sample_ga_src(src, w, h, fx, fy);
            let (bg, ba) = m1.sample_ga(fx, fy);
            return (ag + (bg - ag) * lod, aa + (ba - aa) * lod);
        }
        let Some(m2) = &self.mip2 else {
            return m1.sample_ga(fx, fy);
        };
        if lod < 2.0 {
            let t = lod - 1.0;
            let (ag, aa) = m1.sample_ga(fx, fy);
            let (bg, ba) = m2.sample_ga(fx, fy);
            return (ag + (bg - ag) * t, aa + (ba - aa) * t);
        }
        let Some(m3) = &self.mip3 else {
            return m2.sample_ga(fx, fy);
        };
        if lod < 3.0 {
            let t = lod - 2.0;
            let (ag, aa) = m2.sample_ga(fx, fy);
            let (bg, ba) = m3.sample_ga(fx, fy);
            return (ag + (bg - ag) * t, aa + (ba - aa) * t);
        }
        m3.sample_ga(fx, fy)
    }
}

/// 2x2 rotated-grid subpixel offsets (RGSS): 4 distinct X and 4 distinct Y coordinates
/// inside `[-0.5, 0.5]^2`, giving 4x effective antialiasing on near-vertical and
/// near-horizontal edges for only 4 taps.
const RGSS4: [(f32, f32); 4] = [(-0.375, -0.125), (0.125, -0.375), (-0.125, 0.375), (0.375, 0.125)];

/// Continuous piecewise-bilinear interpolation of the refraction shift field inside
/// pixel `(x, y)` at subpixel offset `(ox, oy)` in `[-0.5, 0.5]^2`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn interp_shift(
    s_up: &[[f32; 2]],
    s_mid: &[[f32; 2]],
    s_dn: &[[f32; 2]],
    xm: usize,
    x: usize,
    xp: usize,
    ox: f32,
    oy: f32,
) -> [f32; 2] {
    let (x_nb, tx) = if ox >= 0.0 { (xp, ox) } else { (xm, -ox) };
    let (r_nb, ty) = if oy >= 0.0 { (s_dn, oy) } else { (s_up, -oy) };
    let s00 = s_mid[x];
    let s10 = s_mid[x_nb];
    let s01 = r_nb[x];
    let s11 = r_nb[x_nb];
    let itx = 1.0 - tx;
    let ity = 1.0 - ty;
    let w00 = itx * ity;
    let w10 = tx * ity;
    let w01 = itx * ty;
    let w11 = tx * ty;
    [
        s00[0] * w00 + s10[0] * w10 + s01[0] * w01 + s11[0] * w11,
        s00[1] * w00 + s10[1] * w10 + s01[1] * w01 + s11[1] * w11,
    ]
}

/// Fast bilinear RGBA sample from interleaved `buf` at already-mirrored `(fx, fy)`.
#[inline(always)]
fn sample_rgba_src(buf: &[f32], w: usize, h: usize, fx: f32, fy: f32) -> [f32; 4] {
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = if x0 + 1 < w { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < h { y0 + 1 } else { y0 };
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let i00 = (y0 * w + x0) * 4;
    let i10 = (y0 * w + x1) * 4;
    let i01 = (y1 * w + x0) * 4;
    let i11 = (y1 * w + x1) * 4;
    [
        buf[i00] * w00 + buf[i10] * w10 + buf[i01] * w01 + buf[i11] * w11,
        buf[i00 + 1] * w00 + buf[i10 + 1] * w10 + buf[i01 + 1] * w01 + buf[i11 + 1] * w11,
        buf[i00 + 2] * w00 + buf[i10 + 2] * w10 + buf[i01 + 2] * w01 + buf[i11 + 2] * w11,
        buf[i00 + 3] * w00 + buf[i10 + 3] * w10 + buf[i01 + 3] * w01 + buf[i11 + 3] * w11,
    ]
}

/// Fast bilinear green + alpha sample from interleaved `buf` at already-mirrored `(fx, fy)`.
#[inline(always)]
fn sample_ga_src(buf: &[f32], w: usize, h: usize, fx: f32, fy: f32) -> (f32, f32) {
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = if x0 + 1 < w { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < h { y0 + 1 } else { y0 };
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    let i00 = (y0 * w + x0) * 4;
    let i10 = (y0 * w + x1) * 4;
    let i01 = (y1 * w + x0) * 4;
    let i11 = (y1 * w + x1) * 4;
    (
        buf[i00 + 1] * w00 + buf[i10 + 1] * w10 + buf[i01 + 1] * w01 + buf[i11 + 1] * w11,
        buf[i00 + 3] * w00 + buf[i10 + 3] * w10 + buf[i01 + 3] * w01 + buf[i11 + 3] * w11,
    )
}

/// Fast interior-checked mirror into `0..=n-1`.
#[inline(always)]
fn mirror_coord(v: f32, n: usize) -> f32 {
    let m = (n - 1) as f32;
    if v >= 0.0 && v < m { v } else { mirror(v, n) }
}

/// Fast bilinear sample of a single channel `ch` from an interleaved RGBA buffer `buf`
/// using already-mirrored coordinates `(fx, fy)` in `0..=w-1`, `0..=h-1`.
#[inline(always)]
fn sample_ch_src(buf: &[f32], w: usize, h: usize, fx: f32, fy: f32, ch: usize) -> f32 {
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = if x0 + 1 < w { x0 + 1 } else { x0 };
    let y1 = if y0 + 1 < h { y0 + 1 } else { y0 };
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let r0 = y0 * w;
    let r1 = y1 * w;
    let c00 = buf[(r0 + x0) * 4 + ch];
    let c10 = buf[(r0 + x1) * 4 + ch];
    let c01 = buf[(r1 + x0) * 4 + ch];
    let c11 = buf[(r1 + x1) * 4 + ch];
    let top = c00 + (c10 - c00) * tx;
    let bot = c01 + (c11 - c01) * tx;
    top + (bot - top) * ty
}

/// Softens a scalar grid with a 1-2-1 kernel across and down (a Gaussian of about
/// 0.7 pixels): just enough that steep steps in a height field antialias.
pub fn soften3(data: &mut [f32], w: usize, h: usize) {
    if w < 2 || h < 2 {
        return;
    }
    par::rows_mut(data, w, |_, row| {
        let mut prev = row[0];
        for x in 0..w {
            let cur = row[x];
            let next = row[(x + 1).min(w - 1)];
            row[x] = 0.25 * prev + 0.5 * cur + 0.25 * next;
            prev = cur;
        }
    });
    let src = data.to_vec();
    par::rows_mut(data, w, |y, row| {
        let up = &src[y.saturating_sub(1) * w..][..w];
        let mid = &src[y * w..][..w];
        let dn = &src[(y + 1).min(h - 1) * w..][..w];
        for x in 0..w {
            row[x] = 0.25 * up[x] + 0.5 * mid[x] + 0.25 * dn[x];
        }
    });
}

/// Rotationally isotropic 3x3 Scharr height gradients of a pixel-unit height field.
/// Smooths perpendicular to the gradient so diagonal rims (water droplets, dimples,
/// curved letter bevels) never suffer pixel-grid staircase jitter, while staying
/// exact for axis-aligned reeds.
pub(crate) fn gradients(height: &[f32], w: usize, h: usize) -> Vec<[f32; 2]> {
    let mut g = vec![[0.0f32; 2]; w * h];
    if w < 2 || h < 2 {
        return g;
    }
    const K: f32 = 1.0 / 32.0;
    par::rows_mut(&mut g, w, |y, row| {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let r_up = &height[ym * w..(ym + 1) * w];
        let r_mid = &height[y * w..(y + 1) * w];
        let r_dn = &height[yp * w..(yp + 1) * w];
        let sy = if yp - ym == 2 { K } else { 2.0 * K };
        // Left edge
        {
            let gx = (3.0 * (r_up[1] - r_up[0]) + 10.0 * (r_mid[1] - r_mid[0]) + 3.0 * (r_dn[1] - r_dn[0])) * (2.0 * K);
            let gy = (13.0 * (r_dn[0] - r_up[0]) + 3.0 * (r_dn[1] - r_up[1])) * sy;
            row[0] = [gx, gy];
        }
        // Interior
        for x in 1..w - 1 {
            let xm = x - 1;
            let xp = x + 1;
            let gx = (3.0 * (r_up[xp] - r_up[xm]) + 10.0 * (r_mid[xp] - r_mid[xm]) + 3.0 * (r_dn[xp] - r_dn[xm])) * K;
            let gy = (3.0 * (r_dn[xm] - r_up[xm]) + 10.0 * (r_dn[x] - r_up[x]) + 3.0 * (r_dn[xp] - r_up[xp])) * sy;
            row[x] = [gx, gy];
        }
        // Right edge
        {
            let x = w - 1;
            let xm = x - 1;
            let gx =
                (3.0 * (r_up[x] - r_up[xm]) + 10.0 * (r_mid[x] - r_mid[xm]) + 3.0 * (r_dn[x] - r_dn[xm])) * (2.0 * K);
            let gy = (3.0 * (r_dn[xm] - r_up[xm]) + 13.0 * (r_dn[x] - r_up[x])) * sy;
            row[x] = [gx, gy];
        }
    });
    g
}

/// Refracts the downward ray `d` into glass with surface normal `n` and relative
/// index `eta` (outside over inside). Returns the refracted direction.
#[inline]
fn refract(d: [f32; 3], n: [f32; 3], eta: f32) -> [f32; 3] {
    let cosi = -(d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
    let k = (1.0 - eta * eta * (1.0 - cosi * cosi)).max(0.0);
    let s = eta * cosi - k.sqrt();
    [eta * d[0] + s * n[0], eta * d[1] + s * n[1], eta * d[2] + s * n[2]]
}

#[inline]
fn normal(g: [f32; 2]) -> [f32; 3] {
    let inv = 1.0 / (g[0] * g[0] + g[1] * g[1] + 1.0).sqrt();
    [-g[0] * inv, -g[1] * inv, inv]
}

/// Bilinear splat of weight `wt` at `(lx, ly)` into band buffer `acc` (`rows x w`, starting at `lo`).
#[inline(always)]
fn splat(acc: &mut [f32], w: usize, rows: usize, lo: isize, lx: f32, ly: f32, wt: f32) {
    let x0 = lx.floor();
    let y0 = ly.floor();
    let xi = x0 as isize;
    let yi = y0 as isize - lo;
    let tx = lx - x0;
    let ty = ly - y0;
    let w00 = (1.0 - tx) * (1.0 - ty) * wt;
    let w10 = tx * (1.0 - ty) * wt;
    let w01 = (1.0 - tx) * ty * wt;
    let w11 = tx * ty * wt;
    // Fast interior path: one check instead of four.
    if xi >= 0 && (xi as usize) + 1 < w && yi >= 0 && (yi as usize) + 1 < rows {
        let base = yi as usize * w + xi as usize;
        acc[base] += w00;
        acc[base + 1] += w10;
        acc[base + w] += w01;
        acc[base + w + 1] += w11;
        return;
    }
    let mut put = |xx: isize, yy: isize, v: f32| {
        if xx >= 0 && (xx as usize) < w && yy >= 0 && (yy as usize) < rows {
            acc[yy as usize * w + xx as usize] += v;
        }
    };
    put(xi, yi, w00);
    put(xi + 1, yi, w10);
    put(xi, yi + 1, w01);
    put(xi + 1, yi + 1, w11);
}

/// The light falling through the surface onto the layer beneath, relative to the
/// light without glass (1): bright sharp lines where the surface focuses it, soft
/// dimmer cells where it spreads.
///
/// Computed by refracting light through every surface cell and accumulating where
/// it lands on the floor, using adaptive per-cell sub-sampling from the cell's four
/// landing corners (1x1 where rays converge into sharp caustic lines, 2x2..4x4 where
/// they diverge across smooth cells) with no post-blur so caustic lines stay sharp.
pub fn caustic_map(grad: &[[f32; 2]], cover: Option<&[f32]>, w: usize, h: usize, o: &Optics) -> Result<Vec<f32>> {
    let (sa, ca) = o.light_angle.sin_cos();
    let (se, ce) = o.light_elevation.clamp(0.05, std::f32::consts::FRAC_PI_2).sin_cos();
    let d = [-ca * ce, -sa * ce, -se];
    let eta = 1.0 / o.ior.max(1.0001);
    let flat = refract(d, [0.0, 0.0, 1.0], eta);
    let flat_off = [flat[0] / -flat[2], flat[1] / -flat[2]];
    let dist = o.caustic_distance;

    // Landing offsets per pixel, relative to flat glass.
    let mut off = vec![[0.0f32; 2]; w * h];
    par::rows_mut(&mut off, w, |y, row| {
        let base = y * w;
        for (x, v) in row.iter_mut().enumerate() {
            let i = base + x;
            let t = refract(d, normal(grad[i]), eta);
            let tz = (-t[2]).max(0.05);
            let c = cover.map_or(1.0, |c| c[i].clamp(0.0, 1.0));
            *v = [(t[0] / tz - flat_off[0]) * dist * c, (t[1] / tz - flat_off[1]) * dist * c];
        }
    });

    // Deterministic parallel max reach.
    let chunks = 16usize.min(h.max(1));
    let chunk_rows = h.div_ceil(chunks);
    let reach = par::map(chunks, |c| {
        let y0 = (c * chunk_rows).min(h);
        let y1 = (y0 + chunk_rows).min(h);
        let mut m = 0.0f32;
        for v in &off[y0 * w..y1 * w] {
            m = m.max(v[0].abs()).max(v[1].abs());
        }
        m
    })
    .into_iter()
    .fold(0.0f32, f32::max);

    let margin = (reach.ceil() as usize + 2).min(w.max(h)).min(256);
    const BAND: usize = 128;
    let src_h = h + 2 * margin;
    let bands = src_h.div_ceil(BAND);
    // Every band keeps its own accumulation rows until the reduction: bound the total.
    let band_rows = (BAND + 2 * margin + 4).min(h);
    let total = bands.checked_mul(band_rows).and_then(|n| n.checked_mul(w)).unwrap_or(usize::MAX);
    check_alloc(o.op, "caustic buffers", total, std::mem::size_of::<f32>(), MAX_BYTES)?;
    let wi = w as isize;
    let hi_max = h as isize;
    let mi = margin as isize;

    let parts: Vec<(usize, usize, Vec<f32>)> = par::map(bands, |b| {
        let sy0 = b * BAND;
        let sy1 = ((b + 1) * BAND).min(src_h);
        let lo = (sy0 as isize - 2 * mi - 2).max(0) as usize;
        let hi = ((sy1 + 2) as isize).min(hi_max).max(lo as isize) as usize;
        let rows = hi - lo;
        let mut acc = vec![0.0f32; rows * w];
        if rows == 0 {
            return (lo, hi, acc);
        }
        let loi = lo as isize;
        let lo_f = lo as f32 - 1.0;
        let hi_f = hi as f32;
        let wf = w as f32;

        for sy in sy0..sy1 {
            let py0 = sy as isize - mi;
            let yc0 = py0.clamp(0, hi_max - 1) as usize;
            let yc1 = (py0 + 1).clamp(0, hi_max - 1) as usize;
            let row0 = &off[yc0 * w..(yc0 + 1) * w];
            let row1 = &off[yc1 * w..(yc1 + 1) * w];
            let py0f = py0 as f32;
            let py1f = (py0 + 1) as f32;

            for sx in 0..w + 2 * margin {
                let px0 = sx as isize - mi;
                let (o00, o10, o01, o11) = if px0 >= 0 && px0 + 1 < wi {
                    let x = px0 as usize;
                    (row0[x], row0[x + 1], row1[x], row1[x + 1])
                } else {
                    let xc0 = px0.clamp(0, wi - 1) as usize;
                    let xc1 = (px0 + 1).clamp(0, wi - 1) as usize;
                    (row0[xc0], row0[xc1], row1[xc0], row1[xc1])
                };
                let px0f = px0 as f32;
                let px1f = (px0 + 1) as f32;
                let p00x = px0f + o00[0];
                let p00y = py0f + o00[1];
                let p10x = px1f + o10[0];
                let p10y = py0f + o10[1];
                let p01x = px0f + o01[0];
                let p01y = py1f + o01[1];
                let p11x = px1f + o11[0];
                let p11y = py1f + o11[1];

                // Quick bounding-box cull for cells landing completely outside this band.
                let min_x = p00x.min(p10x).min(p01x).min(p11x);
                let max_x = p00x.max(p10x).max(p01x).max(p11x);
                if max_x < -1.0 || min_x > wf {
                    continue;
                }
                let min_y = p00y.min(p10y).min(p01y).min(p11y);
                let max_y = p00y.max(p10y).max(p01y).max(p11y);
                if max_y < lo_f || min_y > hi_f {
                    continue;
                }

                // Adaptive sub-sampling: bilinear splat has a 2 px tent footprint so cells
                // spanning <= 1.18 px (converging focuses and flat/mild areas) need only 1x1,
                // while diverging troughs step 2x2..4x4 so dim cells stay silky smooth.
                let span_x =
                    (p10x - p00x).abs().max((p10y - p00y).abs()).max((p11x - p01x).abs()).max((p11y - p01y).abs());
                let span_y =
                    (p01x - p00x).abs().max((p01y - p00y).abs()).max((p11x - p10x).abs()).max((p11y - p10y).abs());
                let nx: usize = if span_x <= 1.18 {
                    1
                } else if span_x <= 2.35 {
                    2
                } else if span_x <= 3.5 {
                    3
                } else {
                    4
                };
                let ny: usize = if span_y <= 1.18 {
                    1
                } else if span_y <= 2.35 {
                    2
                } else if span_y <= 3.5 {
                    3
                } else {
                    4
                };

                if nx == 1 && ny == 1 {
                    let lx = 0.25 * (p00x + p10x + p01x + p11x);
                    let ly = 0.25 * (p00y + p10y + p01y + p11y);
                    splat(&mut acc, w, rows, loi, lx, ly, 1.0);
                } else if nx == 2 && ny == 2 {
                    // Unrolled 2x2 at u, v in {0.25, 0.75}.
                    let ax0 = 0.75 * p00x + 0.25 * p10x;
                    let ay0 = 0.75 * p00y + 0.25 * p10y;
                    let ax1 = 0.25 * p00x + 0.75 * p10x;
                    let ay1 = 0.25 * p00y + 0.75 * p10y;
                    let bx0 = 0.75 * p01x + 0.25 * p11x;
                    let by0 = 0.75 * p01y + 0.25 * p11y;
                    let bx1 = 0.25 * p01x + 0.75 * p11x;
                    let by1 = 0.25 * p01y + 0.75 * p11y;
                    splat(&mut acc, w, rows, loi, 0.75 * ax0 + 0.25 * bx0, 0.75 * ay0 + 0.25 * by0, 0.25);
                    splat(&mut acc, w, rows, loi, 0.75 * ax1 + 0.25 * bx1, 0.75 * ay1 + 0.25 * by1, 0.25);
                    splat(&mut acc, w, rows, loi, 0.25 * ax0 + 0.75 * bx0, 0.25 * ay0 + 0.75 * by0, 0.25);
                    splat(&mut acc, w, rows, loi, 0.25 * ax1 + 0.75 * bx1, 0.25 * ay1 + 0.75 * by1, 0.25);
                } else {
                    let wt = 1.0 / (nx * ny) as f32;
                    let inv_nx = 1.0 / nx as f32;
                    let inv_ny = 1.0 / ny as f32;
                    for iy in 0..ny {
                        let v = (iy as f32 + 0.5) * inv_ny;
                        let iv = 1.0 - v;
                        let lx0 = p00x * iv + p01x * v;
                        let ly0 = p00y * iv + p01y * v;
                        let lx1 = p10x * iv + p11x * v;
                        let ly1 = p10y * iv + p11y * v;
                        for ix in 0..nx {
                            let u = (ix as f32 + 0.5) * inv_nx;
                            splat(&mut acc, w, rows, loi, lx0 + (lx1 - lx0) * u, ly0 + (ly1 - ly0) * u, wt);
                        }
                    }
                }
            }
        }
        (lo, hi, acc)
    });

    let mut light = vec![0.0f32; w * h];
    par::rows_mut(&mut light, w, |y, row| {
        for (lo, hi, acc) in &parts {
            if y >= *lo && y < *hi {
                let src = &acc[(y - lo) * w..(y - lo + 1) * w];
                for (o, &s) in row.iter_mut().zip(src) {
                    *o += s;
                }
            }
        }
    });
    Ok(light)
}

/// Scalar refraction factor for a vertical downward ray `[0, 0, -1]` entering a surface
/// with gradient squared `g2`, normal z `nz = 1 / sqrt(1 + g2)`, and `eta = 1 / ior`.
/// Returns `(factor, neg_s_nz, inv_neg_tz)` where landing offset is `thickness * factor * g`.
#[inline(always)]
fn refract_down_factor(sin2: f32, nz: f32, eta: f32) -> (f32, f32, f32) {
    let cos_t = (1.0 - eta * eta * sin2).max(0.0).sqrt();
    let neg_s = cos_t - eta * nz;
    let neg_s_nz = neg_s * nz;
    let neg_tz = (eta * sin2 + nz * cos_t).max(0.02);
    let inv_neg_tz = 1.0 / neg_tz;
    (neg_s_nz * inv_neg_tz, neg_s_nz, inv_neg_tz)
}

/// Share of light that can leave through the flat back of the glass given `sin(theta)`
/// of the refracted ray against vertical.
#[inline(always)]
fn exit_share_sin(s: f32, ior: f32) -> f32 {
    let crit = 1.0 / ior.max(1.0001);
    1.0 - smoothstep(crit * 0.82, crit * 1.05, s)
}

/// Renders the glass over `layer` in place.
pub fn render(layer: &mut Layer, pane: &Pane, o: &Optics) -> Result<()> {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(());
    }
    if o.linear {
        color::to_linear_premul(&mut layer.data);
    }

    // Apply cast shadow onto the layer beneath (in linear light, before refraction).
    if let Some(sh) = pane.shadow {
        par::rows_mut(&mut layer.data, w * 4, |y, row| {
            let srow = &sh[y * w..(y + 1) * w];
            for x in 0..w {
                let f = srow[x];
                if f < 1.0 {
                    let p = &mut row[x * 4..x * 4 + 3];
                    p[0] *= f;
                    p[1] *= f;
                    p[2] *= f;
                }
            }
        });
    }

    let grad = gradients(pane.height, w, h);

    // Caustics change the light on the layer beneath before we look through.
    let light = if o.caustics > 0.0 { Some(caustic_map(&grad, pane.cover, w, h, o)?) } else { None };
    let lit = light.map(|light| {
        let k = o.caustics;
        let mut src = layer.data.clone();
        par::rows_mut(&mut src, w * 4, |y, row| {
            let lrow = &light[y * w..(y + 1) * w];
            for x in 0..w {
                // Keep caustics linear across the focusing range so sharp bright lines
                // stand out crisply against soft dimmer cells; gently roll off extreme peaks.
                let l = lrow[x];
                let l = if l > 1.0 { 1.0 + (l - 1.0) / (1.0 + 0.12 * (l - 1.0)) } else { l };
                let p = &mut row[x * 4..x * 4 + 3];
                if l > 1.0 {
                    // Focused light has passed through the glass, so it carries the tint.
                    for c in 0..3 {
                        p[c] *= 1.0 + k * (l - 1.0) * o.tint[c];
                    }
                } else {
                    let f = (1.0 + k * (l - 1.0)).max(0.0);
                    p[0] *= f;
                    p[1] *= f;
                    p[2] *= f;
                }
            }
        });
        src
    });
    let src: &[f32] = lit.as_deref().unwrap_or(&layer.data);
    // Where everything beneath is opaque, rays of different colors all see full coverage.
    let opaque = {
        let chunks = 16usize.min(h);
        let rows = h.div_ceil(chunks);
        par::map(chunks, |c| {
            let y0 = (c * rows).min(h);
            let y1 = (y0 + rows).min(h);
            src[y0 * w * 4..y1 * w * 4].chunks_exact(4).all(|p| p[3] >= 0.9999)
        })
        .into_iter()
        .all(|b| b)
    };

    // Reduced-resolution buffers line up with the document's pixel grid.
    let phase4 = {
        let (ox, oy) = o.frame.offset_px();
        (ox.rem_euclid(4) as usize, oy.rem_euclid(4) as usize)
    };
    // Frosting: reduced-resolution mip buffers sampled directly (no expand pass).
    let frost = o.frost.max(0.0);
    let (mid, far) = if frost > 0.3 {
        (
            pane.frost.map(|_| MipBuf::blurred(src, w, h, frost * 0.35, phase4)),
            Some(MipBuf::blurred(src, w, h, frost, phase4)),
        )
    } else {
        (None, None)
    };

    let iors = [o.ior - o.dispersion * 0.5, o.ior, o.ior + o.dispersion * 0.5];
    let inv_iors = [1.0 / iors[0].max(1.0001), 1.0 / iors[1].max(1.0001), 1.0 / iors[2].max(1.0001)];
    let disperse = o.dispersion.abs() > 1e-4;
    let (disp_r, disp_b) = if disperse && (1.0 - inv_iors[1]).abs() > 1e-6 {
        ((1.0 - inv_iors[0]) / (1.0 - inv_iors[1]), (1.0 - inv_iors[2]) / (1.0 - inv_iors[1]))
    } else {
        (1.0, 1.0)
    };
    let disp_scale = if disperse { disp_b.max(disp_r).max(1.0) } else { 1.0 };
    let do_aa = o.smear && o.thickness.abs() > 1e-5;

    // Precompute the green-ray landing shift per pixel so curved/steep regions can
    // compute exact local refraction footprints (Jacobian + second-difference kinks)
    // and evaluate continuous subpixel shifts across pixel boundaries.
    let shift: Vec<[f32; 2]> = if do_aa {
        let mut s = vec![[0.0f32; 2]; w * h];
        let thick = o.thickness;
        let eta_g = inv_iors[1];
        par::rows_mut(&mut s, w, |y, row| {
            let grow = &grad[y * w..(y + 1) * w];
            for (o_s, &g) in row.iter_mut().zip(grow) {
                let g2 = g[0] * g[0] + g[1] * g[1];
                if g2 >= 1e-8 {
                    let inv_r2 = 1.0 / (g2 + 1.0);
                    let nz = inv_r2.sqrt();
                    let sin2 = 1.0 - inv_r2;
                    let (fac_g, _, _) = refract_down_factor(sin2, nz, eta_g);
                    *o_s = [thick * fac_g * g[0], thick * fac_g * g[1]];
                }
            }
        });
        s
    } else {
        Vec::new()
    };

    // Build document-aligned 2D mipmap levels lazily only when some pixel's refraction
    // footprint requires prefiltered taps (and is not already uniformly heavily frosted).
    let has_frost = far.is_some();
    let has_mid = mid.is_some();
    let max_span = if do_aa && (frost < 2.2 || has_mid) {
        let chunks = 16usize.min(h);
        let rows = h.div_ceil(chunks);
        par::map(chunks, |c| {
            let mut m2 = 0.0f32;
            for y in (c * rows).min(h)..((c + 1) * rows).min(h) {
                let ym = y.saturating_sub(1);
                let yp = (y + 1).min(h - 1);
                let s_up = &shift[ym * w..(ym + 1) * w];
                let s_mid = &shift[y * w..(y + 1) * w];
                let s_dn = &shift[yp * w..(yp + 1) * w];
                for x in 0..w {
                    let xm = x.saturating_sub(1);
                    let xp = (x + 1).min(w - 1);
                    let s0 = s_mid[x];
                    let sr = s_mid[xp];
                    let sl = s_mid[xm];
                    let sd = s_dn[x];
                    let su = s_up[x];
                    let dx_r = (xp - x) as f32 + (sr[0] - s0[0]);
                    let dy_r = sr[1] - s0[1];
                    let dx_l = (x - xm) as f32 + (s0[0] - sl[0]);
                    let dy_l = s0[1] - sl[1];
                    let dx_d = sd[0] - s0[0];
                    let dy_d = (yp - y) as f32 + (sd[1] - s0[1]);
                    let dx_u = s0[0] - su[0];
                    let dy_u = (y - ym) as f32 + (s0[1] - su[1]);
                    m2 = m2
                        .max(dx_r * dx_r + dy_r * dy_r)
                        .max(dx_l * dx_l + dy_l * dy_l)
                        .max(dx_d * dx_d + dy_d * dy_d)
                        .max(dx_u * dx_u + dy_u * dy_u);
                }
            }
            m2
        })
        .into_iter()
        .fold(0.0f32, f32::max)
        .sqrt()
            * disp_scale
    } else {
        0.0
    };
    let mips = MipPyramid::build(src, w, h, o.frame.offset_px(), max_span);

    let edge_active = o.edges > 0.0 && o.edge_max > 0.0;
    let edge_sin_lo2 = (0.82 * inv_iors[1]).powi(2);
    let f0 = if o.fresnel { ((o.ior - 1.0) / (o.ior + 1.0)).powi(2) } else { 0.0 };
    let reflect = o.reflection > 0.0 && o.fresnel;
    let rot = (o.light_angle + 2.356).sin_cos();
    // Always the same lookup tables, so a small region shades exactly like the full render.
    let env_prep = GlassEnv::new(&o.env, o.roughness, rot, reflect);
    // The viewer looks down on the middle of the document from 1.6 document widths up.
    let (doc_w, doc_h) = o.frame.size(w, h);
    let (cx, cy) = ((doc_w * 0.5 - o.frame.ox) as f32, (doc_h * 0.5 - o.frame.oy) as f32);
    let view_d = (1.6 * doc_w.max(doc_h)) as f32;
    // Interpolation spans start on document columns, so a region sees the same spans.
    let span_phase = o.frame.offset_px().0.rem_euclid(16) as usize;
    let haze_scene = o.haze_scene.filter(|_| o.haze > 0.0);
    let view_d2 = view_d * view_d;
    let (sa, ca) = o.light_angle.sin_cos();
    let (se, ce) = o.light_elevation.sin_cos();
    let sun = [ca * ce, sa * ce, se];
    let tint_log = o.tint.map(|t| t.clamp(1e-4, 1.0).ln());
    let tinted = o.tint.iter().any(|&t| t < 0.999);
    let has_glints = o.glints > 0.0;
    let has_key = reflect && o.key_spec > 0.0;
    let want_hv = has_glints || has_key;
    let has_rim = o.rim_glow > 0.0;
    let has_drop_c = o.drop_caustic > 0.0;
    let need_curv = reflect || want_hv || has_rim || has_drop_c;
    let has_haze = o.haze > 0.0;
    let glint_scale = o.glints * 12.0 * (o.glint_power / 4000.0).sqrt();
    let mut out = vec![0.0f32; w * h * 4];

    // Color of the light a frosted or misted face scatters toward the viewer: the scene
    // seen through that pixel (already blurred by the frost), lightened.
    let haze_color = |col: &[f32; 4], haze: f32| -> [f32; 3] {
        let Some([m, add]) = haze_scene else { return o.haze_color };
        if haze <= 0.0 {
            return o.haze_color;
        }
        let inv = 1.0 / col[3].max(1e-4);
        [0, 1, 2].map(|k| (col[k] * inv).clamp(0.0, 1.0) * m + add)
    };
    const SPAN: usize = 16;
    let eval_vh = |fx: f32, vy: f32, vy2_vd2: f32| -> ([f32; 3], [f32; 3]) {
        let vx = cx - fx;
        let vn = 1.0 / (vx * vx + vy2_vd2).sqrt();
        let v = [vx * vn, vy * vn, view_d * vn];
        let h = if want_hv {
            let hx = sun[0] + v[0];
            let hy = sun[1] + v[1];
            let hz = sun[2] + v[2];
            let hn = 1.0 / (hx * hx + hy * hy + hz * hz).sqrt();
            [hx * hn, hy * hn, hz * hn]
        } else {
            [0.0; 3]
        };
        (v, h)
    };

    // Evaluates one refracted ray at subpixel position `(px, py)` with shift `(sx, sy)`,
    // handling clear/frosted, dispersive/achromatic, opaque/transparent, and mipmap LOD.
    let sample_ray = |px: f32, py: f32, sx: f32, sy: f32, use_frost_here: bool, fs: f32, lod: f32| -> [f32; 4] {
        let gx = mirror_coord(px + sx, w);
        let gy = mirror_coord(py + sy, h);
        if !use_frost_here {
            if !disperse {
                mips.sample_rgba(src, w, h, gx, gy, lod)
            } else {
                let rx = mirror_coord(px + sx * disp_r, w);
                let ry = mirror_coord(py + sy * disp_r, h);
                let bx = mirror_coord(px + sx * disp_b, w);
                let by = mirror_coord(py + sy * disp_b, h);
                let (gv, ag) = mips.sample_ga(src, w, h, gx, gy, lod);
                let c = [mips.sample_ch(src, w, h, rx, ry, 0, lod), gv, mips.sample_ch(src, w, h, bx, by, 2, lod), ag];
                if opaque {
                    c
                } else {
                    let ar = mips.sample_ch(src, w, h, rx, ry, 3, lod);
                    let ab = mips.sample_ch(src, w, h, bx, by, 3, lod);
                    merge_rays(c, ar, ab)
                }
            }
        } else {
            let far_buf = far.as_ref().unwrap();
            let eff_frost = frost * fs;
            let mip_blend =
                if lod > 0.0 && mips.mip1.is_some() { smooth01((lod - eff_frost * 0.5).max(0.0)) } else { 0.0 };
            if !disperse {
                let mut c = if !has_mid {
                    far_buf.sample_rgba(gx, gy)
                } else if fs < 0.35 {
                    let a = sample_rgba_src(src, w, h, gx, gy);
                    let b = mid.as_ref().unwrap().sample_rgba(gx, gy);
                    let t = fs * (1.0 / 0.35);
                    [
                        a[0] + (b[0] - a[0]) * t,
                        a[1] + (b[1] - a[1]) * t,
                        a[2] + (b[2] - a[2]) * t,
                        a[3] + (b[3] - a[3]) * t,
                    ]
                } else {
                    let a = mid.as_ref().unwrap().sample_rgba(gx, gy);
                    let b = far_buf.sample_rgba(gx, gy);
                    let t = (fs - 0.35) * (1.0 / 0.65);
                    [
                        a[0] + (b[0] - a[0]) * t,
                        a[1] + (b[1] - a[1]) * t,
                        a[2] + (b[2] - a[2]) * t,
                        a[3] + (b[3] - a[3]) * t,
                    ]
                };
                if mip_blend > 0.0 {
                    let mv = mips.sample_rgba(src, w, h, gx, gy, lod);
                    for k in 0..4 {
                        c[k] += (mv[k] - c[k]) * mip_blend;
                    }
                }
                c
            } else {
                let fetch_ch = |cfx: f32, cfy: f32, ch: usize| -> f32 {
                    let mut val = if !has_mid {
                        far_buf.sample_ch(cfx, cfy, ch)
                    } else if fs < 0.35 {
                        let a = sample_ch_src(src, w, h, cfx, cfy, ch);
                        let b = mid.as_ref().unwrap().sample_ch(cfx, cfy, ch);
                        a + (b - a) * (fs * (1.0 / 0.35))
                    } else {
                        let a = mid.as_ref().unwrap().sample_ch(cfx, cfy, ch);
                        let b = far_buf.sample_ch(cfx, cfy, ch);
                        a + (b - a) * ((fs - 0.35) * (1.0 / 0.65))
                    };
                    if mip_blend > 0.0 {
                        val += (mips.sample_ch(src, w, h, cfx, cfy, ch, lod) - val) * mip_blend;
                    }
                    val
                };
                let (mut g_v, mut a_v) = if !has_mid {
                    far_buf.sample_ga(gx, gy)
                } else if fs < 0.35 {
                    let (ag, aa) = sample_ga_src(src, w, h, gx, gy);
                    let (bg, ba) = mid.as_ref().unwrap().sample_ga(gx, gy);
                    let t = fs * (1.0 / 0.35);
                    (ag + (bg - ag) * t, aa + (ba - aa) * t)
                } else {
                    let (ag, aa) = mid.as_ref().unwrap().sample_ga(gx, gy);
                    let (bg, ba) = far_buf.sample_ga(gx, gy);
                    let t = (fs - 0.35) * (1.0 / 0.65);
                    (ag + (bg - ag) * t, aa + (ba - aa) * t)
                };
                if mip_blend > 0.0 {
                    let (mg, ma) = mips.sample_ga(src, w, h, gx, gy, lod);
                    g_v += (mg - g_v) * mip_blend;
                    a_v += (ma - a_v) * mip_blend;
                }
                let rx = mirror_coord(px + sx * disp_r, w);
                let ry = mirror_coord(py + sy * disp_r, h);
                let bx = mirror_coord(px + sx * disp_b, w);
                let by = mirror_coord(py + sy * disp_b, h);
                let c = [fetch_ch(rx, ry, 0), g_v, fetch_ch(bx, by, 2), a_v];
                if opaque { c } else { merge_rays(c, fetch_ch(rx, ry, 3), fetch_ch(bx, by, 3)) }
            }
        }
    };

    par::rows_mut(&mut out, w * 4, |y, row| {
        let fy = y as f32;
        let vy = cy - fy;
        let vy2_vd2 = vy * vy + view_d2;
        let row_base = y * w;
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let r_up = &grad[ym * w..(ym + 1) * w];
        let r_mid = &grad[row_base..row_base + w];
        let r_dn = &grad[yp * w..(yp + 1) * w];
        let (s_up, s_mid, s_dn) = if do_aa {
            (&shift[ym * w..(ym + 1) * w], &shift[row_base..row_base + w], &shift[yp * w..(yp + 1) * w])
        } else {
            (&[][..], &[][..], &[][..])
        };

        // View vector and Blinn half-vector vary by < 0.0006/px across the canvas;
        // interpolate linearly across 16-pixel spans (< 1.5e-5 error) to avoid 2 sqrts
        // and 2 divs per pixel.
        let mut x0 = 0;
        let (mut v_cur, mut h_cur) = eval_vh(0.0, vy, vy2_vd2);
        while x0 < w {
            let x1 = if x0 == 0 && span_phase > 0 { SPAN - span_phase } else { x0 + SPAN }.min(w);
            let (v_next, h_next) = eval_vh(x1 as f32, vy, vy2_vd2);
            let inv_span = 1.0 / (x1 - x0) as f32;
            let dv = [
                (v_next[0] - v_cur[0]) * inv_span,
                (v_next[1] - v_cur[1]) * inv_span,
                (v_next[2] - v_cur[2]) * inv_span,
            ];
            let dh = [
                (h_next[0] - h_cur[0]) * inv_span,
                (h_next[1] - h_cur[1]) * inv_span,
                (h_next[2] - h_cur[2]) * inv_span,
            ];
            let mut v = v_cur;
            let mut hv = h_cur;

            for x in x0..x1 {
                let i = row_base + x;
                let p = &mut row[x * 4..x * 4 + 4];
                let cov = pane.cover.map_or(1.0, |c| c[i].clamp(0.0, 1.0));
                if cov <= 0.0 {
                    p.copy_from_slice(&src[i * 4..i * 4 + 4]);
                    v = [v[0] + dv[0], v[1] + dv[1], v[2] + dv[2]];
                    hv = [hv[0] + dh[0], hv[1] + dh[1], hv[2] + dh[2]];
                    continue;
                }
                let g = r_mid[x];
                let g2 = g[0] * g[0] + g[1] * g[1];
                let fx = x as f32;

                // Fast path for flat glass pixels (e.g. between water drops, clear glass, flat
                // panel interiors): no refraction shift, no dispersion, no supersampling.
                if g2 < 1e-8 {
                    let col: [f32; 4] = if !has_frost {
                        let s = &src[i * 4..i * 4 + 4];
                        [s[0], s[1], s[2], s[3]]
                    } else {
                        let fs = pane.frost.map_or(1.0, |f| f[i].clamp(0.0, 1.0));
                        let far_buf = far.as_ref().unwrap();
                        if !has_mid {
                            far_buf.sample_rgba(fx, fy)
                        } else if fs <= 0.001 {
                            let s = &src[i * 4..i * 4 + 4];
                            [s[0], s[1], s[2], s[3]]
                        } else if fs < 0.35 {
                            let s = &src[i * 4..i * 4 + 4];
                            let b = mid.as_ref().unwrap().sample_rgba(fx, fy);
                            let t = fs * (1.0 / 0.35);
                            [
                                s[0] + (b[0] - s[0]) * t,
                                s[1] + (b[1] - s[1]) * t,
                                s[2] + (b[2] - s[2]) * t,
                                s[3] + (b[3] - s[3]) * t,
                            ]
                        } else {
                            let a = mid.as_ref().unwrap().sample_rgba(fx, fy);
                            let b = far_buf.sample_rgba(fx, fy);
                            let t = (fs - 0.35) * (1.0 / 0.65);
                            [
                                a[0] + (b[0] - a[0]) * t,
                                a[1] + (b[1] - a[1]) * t,
                                a[2] + (b[2] - a[2]) * t,
                                a[3] + (b[3] - a[3]) * t,
                            ]
                        }
                    };
                    let nv = v[2].clamp(1e-3, 1.0);
                    let om = 1.0 - nv;
                    let om2 = om * om;
                    let fres = if o.fresnel { f0 + (1.0 - f0) * om2 * om2 * om } else { 0.0 };
                    let trans = if o.fresnel { 1.0 - fres.min(0.22) } else { 1.0 };
                    let haze = if has_haze { o.haze * pane.haze.map_or(1.0, |m| m[i].clamp(0.0, 1.0)) } else { 0.0 };
                    let (room, lights) =
                        if reflect { env_prep.radiance_parts([-v[0], -v[1], nv], 0.0) } else { ([0.0; 3], 0.0) };
                    let mut spec_add = 0.0f32;
                    if has_glints {
                        let nh = hv[2].max(0.0);
                        if nh > 0.5 {
                            spec_add = glint_scale * fast_pow_nh(nh, o.glint_power);
                        }
                    }
                    let a = col[3];
                    let env_l = lights * o.env_light_gain;
                    let refl_base = o.reflection * fres;
                    let hc = haze_color(&col, haze);
                    let mut refl_max = 0.0f32;
                    for k in 0..3 {
                        let through = col[k] * o.tint[k] * trans;
                        let scattered = through * (1.0 - haze) + haze * hc[k] * a.max(0.3);
                        let refl = refl_base * (room[k] + env_l) + spec_add;
                        refl_max = refl_max.max(refl);
                        p[k] = lighten(scattered, refl);
                    }
                    // Reflected light covers what it lights, even over transparency.
                    p[3] = a + (1.0 - a) * refl_max.clamp(0.0, 1.0).max(haze * 0.5);
                    if cov < 1.0 {
                        let q = &src[i * 4..i * 4 + 4];
                        for k in 0..4 {
                            p[k] = q[k] + (p[k] - q[k]) * cov;
                        }
                    }
                    v = [v[0] + dv[0], v[1] + dv[1], v[2] + dv[2]];
                    hv = [hv[0] + dh[0], hv[1] + dh[1], hv[2] + dh[2]];
                    continue;
                }

                // Curved glass pixel: compute normal & Toksvig sigma_n2.
                let inv_r2 = 1.0 / (g2 + 1.0);
                let nz = inv_r2.sqrt();
                let n = [-g[0] * nz, -g[1] * nz, nz];
                let sin2 = 1.0 - inv_r2;
                let xm = x.saturating_sub(1);
                let xp = (x + 1).min(w - 1);

                let sigma_n2 = if need_curv {
                    let hxx = 0.5 * (r_mid[xp][0] - r_mid[xm][0]);
                    let hxy = 0.5 * (r_mid[xp][1] - r_mid[xm][1]);
                    let hyx = 0.5 * (r_dn[x][0] - r_up[x][0]);
                    let hyy = 0.5 * (r_dn[x][1] - r_up[x][1]);
                    let hx2 = hxx * hxx + hxy * hxy;
                    let hy2 = hyx * hyx + hyy * hyy;
                    let dot_x = g[0] * hxx + g[1] * hxy;
                    let dot_y = g[0] * hyx + g[1] * hyy;
                    let dnx2 = (hx2 * inv_r2 - (dot_x * dot_x) * inv_r2 * inv_r2).max(0.0);
                    let dny2 = (hy2 * inv_r2 - (dot_y * dot_y) * inv_r2 * inv_r2).max(0.0);
                    (dnx2 + dny2).min(2.0)
                } else {
                    0.0
                };

                let (fac_g, neg_s_nz_g, path) = refract_down_factor(sin2, nz, inv_iors[1]);
                let shift_x = o.thickness * fac_g * g[0];
                let shift_y = o.thickness * fac_g * g[1];
                let fs = if has_frost { pane.frost.map_or(1.0, |f| f[i].clamp(0.0, 1.0)) } else { 0.0 };
                let use_frost_here = has_frost && (!has_mid || fs > 0.001);

                // Derivative-aware adaptive subpixel refraction sampling:
                // measure local footprint span, non-linear kinks (rib valleys, bevel ridges),
                // and shear from the continuous shift neighborhood.
                let col = if !do_aa {
                    sample_ray(fx, fy, shift_x, shift_y, use_frost_here, fs, 0.0)
                } else {
                    let s0 = s_mid[x];
                    let sl = s_mid[xm];
                    let sr = s_mid[xp];
                    let su = s_up[x];
                    let sd = s_dn[x];
                    let dx_r = (xp - x) as f32 + (sr[0] - s0[0]);
                    let dy_r = sr[1] - s0[1];
                    let dx_l = (x - xm) as f32 + (s0[0] - sl[0]);
                    let dy_l = s0[1] - sl[1];
                    let dx_d = sd[0] - s0[0];
                    let dy_d = (yp - y) as f32 + (sd[1] - s0[1]);
                    let dx_u = s0[0] - su[0];
                    let dy_u = (y - ym) as f32 + (s0[1] - su[1]);

                    let span_x2 = (dx_r * dx_r + dy_r * dy_r).max(dx_l * dx_l + dy_l * dy_l);
                    let span_y2 = (dx_d * dx_d + dy_d * dy_d).max(dx_u * dx_u + dy_u * dy_u);
                    let kink_x2 = (dx_r - dx_l).powi(2) + (dy_r - dy_l).powi(2);
                    let kink_y2 = (dx_d - dx_u).powi(2) + (dy_d - dy_u).powi(2);
                    let shear = dy_r.abs().max(dy_l.abs()).max(dx_d.abs()).max(dx_u.abs());
                    let eff_frost = if use_frost_here { frost * fs } else { 0.0 };
                    let pre_scale = 1.0 / (1.0 + 1.2 * eff_frost);
                    let pre_scale2 = pre_scale * pre_scale;

                    // Tier 0: mild linear footprint -> 1 crisp tap.
                    if span_x2 * pre_scale2 <= 1.25
                        && span_y2 * pre_scale2 <= 1.25
                        && kink_x2 * pre_scale2 <= 0.08
                        && kink_y2 * pre_scale2 <= 0.08
                        && shear * pre_scale <= 0.18
                    {
                        sample_ray(fx, fy, shift_x, shift_y, use_frost_here, fs, 0.0)
                    } else {
                        let span_x = span_x2.sqrt();
                        let span_y = span_y2.sqrt();
                        let kink_x = kink_x2.sqrt();
                        let kink_y = kink_y2.sqrt();
                        let eff_x = span_x.max(kink_x * 1.35) * pre_scale;
                        let eff_y = span_y.max(kink_y * 1.35) * pre_scale;

                        let pure_x = eff_y <= 1.15 && kink_y * pre_scale <= 0.12 && shear * pre_scale <= 0.12;
                        let pure_y = eff_x <= 1.15 && kink_x * pre_scale <= 0.12 && shear * pre_scale <= 0.12;

                        if pure_x {
                            // 1D horizontal stretch (e.g. vertical reeds): sample strictly along X
                            // so horizontal edges never bleed vertically.
                            let nx = (eff_x * 1.4).ceil().clamp(4.0, 16.0) as usize;
                            let inv_n = 1.0 / nx as f32;
                            let mut acc = [0.0f32; 4];
                            for ix in 0..nx {
                                let ox = (ix as f32 + 0.5) * inv_n - 0.5;
                                let sh = interp_shift(s_up, s_mid, s_dn, xm, x, xp, ox, 0.0);
                                let c = sample_ray(fx + ox, fy, sh[0], sh[1], use_frost_here, fs, 0.0);
                                acc[0] += c[0];
                                acc[1] += c[1];
                                acc[2] += c[2];
                                acc[3] += c[3];
                            }
                            [acc[0] * inv_n, acc[1] * inv_n, acc[2] * inv_n, acc[3] * inv_n]
                        } else if pure_y {
                            // 1D vertical stretch (e.g. horizontal reeds): sample strictly along Y
                            // so vertical edges never bleed horizontally.
                            let ny = (eff_y * 1.4).ceil().clamp(4.0, 16.0) as usize;
                            let inv_n = 1.0 / ny as f32;
                            let mut acc = [0.0f32; 4];
                            for iy in 0..ny {
                                let oy = (iy as f32 + 0.5) * inv_n - 0.5;
                                let sh = interp_shift(s_up, s_mid, s_dn, xm, x, xp, 0.0, oy);
                                let c = sample_ray(fx, fy + oy, sh[0], sh[1], use_frost_here, fs, 0.0);
                                acc[0] += c[0];
                                acc[1] += c[1];
                                acc[2] += c[2];
                                acc[3] += c[3];
                            }
                            [acc[0] * inv_n, acc[1] * inv_n, acc[2] * inv_n, acc[3] * inv_n]
                        } else if eff_x <= 2.4 && eff_y <= 2.4 {
                            // Tier 1: moderate 2D minification/shear/curvature -> 2x2 rotated grid (RGSS4).
                            let mut acc = [0.0f32; 4];
                            for &(ox, oy) in &RGSS4 {
                                let sh = interp_shift(s_up, s_mid, s_dn, xm, x, xp, ox, oy);
                                let c = sample_ray(fx + ox, fy + oy, sh[0], sh[1], use_frost_here, fs, 0.0);
                                acc[0] += c[0];
                                acc[1] += c[1];
                                acc[2] += c[2];
                                acc[3] += c[3];
                            }
                            [acc[0] * 0.25, acc[1] * 0.25, acc[2] * 0.25, acc[3] * 0.25]
                        } else {
                            // Tier 2c: 2D steep/curved/sheared footprint -> rotated nx x ny grid + trilinear LOD.
                            let nx: usize = if eff_x <= 2.4 {
                                2
                            } else if eff_x <= 3.6 {
                                3
                            } else {
                                4
                            };
                            let ny: usize = if eff_y <= 2.4 {
                                2
                            } else if eff_y <= 3.6 {
                                3
                            } else {
                                4
                            };
                            let step = (span_x / nx as f32).max(span_y / ny as f32) * disp_scale;
                            let lod = if step > 1.25 { (step / 1.25).log2().min(3.0) } else { 0.0 };
                            let inv_nx = 1.0 / nx as f32;
                            let inv_ny = 1.0 / ny as f32;
                            let inv_n = inv_nx * inv_ny;
                            let skew_x = 0.6 * inv_nx;
                            let skew_y = 0.6 * inv_ny;
                            let mut acc = [0.0f32; 4];
                            for iy in 0..ny {
                                let v_off = (iy as f32 + 0.5) * inv_ny - 0.5;
                                for ix in 0..nx {
                                    let u_off = (ix as f32 + 0.5) * inv_nx - 0.5;
                                    let ox = u_off + v_off * skew_x;
                                    let oy = v_off - u_off * skew_y;
                                    let sh = interp_shift(s_up, s_mid, s_dn, xm, x, xp, ox, oy);
                                    let c = sample_ray(fx + ox, fy + oy, sh[0], sh[1], use_frost_here, fs, lod);
                                    acc[0] += c[0];
                                    acc[1] += c[1];
                                    acc[2] += c[2];
                                    acc[3] += c[3];
                                }
                            }
                            [acc[0] * inv_n, acc[1] * inv_n, acc[2] * inv_n, acc[3] * inv_n]
                        }
                    }
                };

                // Fresnel at the top surface.
                let nv = (n[0] * v[0] + n[1] * v[1] + n[2] * v[2]).clamp(1e-3, 1.0);
                let om = 1.0 - nv;
                let om2 = om * om;
                let fres_pow = om2 * om2 * om;
                let fres = if o.fresnel { f0 + (1.0 - f0) * fres_pow } else { 0.0 };

                // Luminous transmission: glass bends and smears light rather than turning black.
                // Steep edges add only a subtle darkening, never solid black bars or blobs.
                let edge_dark = if edge_active && (g2 > 2.56 || neg_s_nz_g * neg_s_nz_g * g2 > edge_sin_lo2) {
                    let slope = g2.sqrt();
                    let exit = exit_share_sin(neg_s_nz_g * slope, iors[1]);
                    let steep_edge = (1.0 - exit).max(smoothstep(1.6, 4.5, slope));
                    (o.edges * o.edge_max * steep_edge).clamp(0.0, 0.85)
                } else {
                    0.0
                };
                let fres_loss = if o.fresnel { fres.min(0.22) } else { 0.0 };
                let trans = (1.0 - fres_loss) * (1.0 - edge_dark);

                let mut absorb = [1.0f32; 3];
                if tinted {
                    for k in 0..3 {
                        absorb[k] = fast_exp_neg(tint_log[k] * path);
                    }
                }

                let haze = if has_haze { o.haze * pane.haze.map_or(1.0, |m| m[i].clamp(0.0, 1.0)) } else { 0.0 };

                // Specular antialiasing from normal-cone variance sigma_n2: widens narrow
                // reflection bands smoothly across 1-pixel rim transitions, eliminating
                // single-pixel speckle on drop rims at 4x zoom while keeping smooth glass crisp.
                let (room, lights) = if reflect {
                    let r = [2.0 * nv * n[0] - v[0], 2.0 * nv * n[1] - v[1], 2.0 * nv * n[2] - v[2]];
                    let extra_rough = if sigma_n2 > 0.0021 { (sigma_n2.sqrt() * 0.55).min(0.85) } else { 0.0 };
                    env_prep.radiance_parts(r, extra_rough)
                } else {
                    ([0.0; 3], 0.0)
                };

                let mut spec_add = 0.0f32;
                if want_hv {
                    let nh = (n[0] * hv[0] + n[1] * hv[1] + n[2] * hv[2]).max(0.0);
                    if has_glints && nh > 0.5 {
                        let gp = o.glint_power;
                        let eff_p = gp / (1.0 + gp * 0.5 * sigma_n2);
                        let aa_norm = eff_p / gp;
                        spec_add += glint_scale * fast_pow_nh(nh, eff_p) * aa_norm;
                    }
                    if has_key && nh > 0.25 {
                        let kp = o.key_power;
                        let eff_p = kp / (1.0 + kp * 0.65 * sigma_n2);
                        let aa_norm = eff_p / kp;
                        let slope_gate = if g2 >= 0.1225 {
                            1.0
                        } else if g2 <= 0.0036 {
                            0.0
                        } else {
                            smoothstep(0.06, 0.35, g2.sqrt())
                        };
                        spec_add += o.reflection * o.key_spec * slope_gate * fast_pow_nh(nh, eff_p) * aa_norm;
                    }
                }

                // Grazing Fresnel rim highlight for thick sculpted glass objects (letters, panels).
                let mut rim_add = 0.0f32;
                if has_rim && om > 0.05 {
                    let rim = smoothstep(0.06, 0.58, om);
                    let horiz = (n[0] * n[0] + n[1] * n[1]).sqrt();
                    let nl_h = if horiz > 1e-4 { (n[0] * sun[0] + n[1] * sun[1]) / horiz } else { 0.0 };
                    let pos = nl_h.max(0.0);
                    let neg = (-nl_h).max(0.0);
                    let dir_catch = 0.26 + 0.58 * pos * pos.sqrt() + 0.32 * neg * neg;
                    let rim_aa = 1.0 / (1.0 + 0.85 * sigma_n2);
                    rim_add = o.rim_glow * rim * dir_catch * rim_aa;
                }

                // Subtle luminous crescent on the opposite inner rim of water drops so drops
                // stay glassy and bright even over dark backgrounds.
                let mut drop_glow = 0.0f32;
                if has_drop_c && om > 0.12 {
                    let nl_away = (-(n[0] * sun[0] + n[1] * sun[1])).max(0.0);
                    let band = smoothstep(0.14, 0.50, om) * (1.0 - smoothstep(0.62, 0.90, om));
                    let aa = 1.0 / (1.0 + 1.2 * sigma_n2);
                    drop_glow = o.drop_caustic * band * nl_away * aa;
                }

                let a = col[3];
                let env_l = lights * o.env_light_gain;
                let refl_base = o.reflection * fres;
                let hc = haze_color(&col, haze);
                let mut refl_max = 0.0f32;
                for k in 0..3 {
                    let through = col[k] * absorb[k] * trans;
                    let scattered = through * (1.0 - haze) + haze * hc[k] * a.max(0.3);
                    let refl = refl_base * (room[k] + env_l) + spec_add + rim_add + drop_glow * absorb[k];
                    refl_max = refl_max.max(refl);
                    p[k] = lighten(scattered, refl);
                }
                p[3] = a + (1.0 - a) * refl_max.clamp(0.0, 1.0).max(haze * 0.5);
                if cov < 1.0 {
                    let q = &src[i * 4..i * 4 + 4];
                    for k in 0..4 {
                        p[k] = q[k] + (p[k] - q[k]) * cov;
                    }
                }
                v = [v[0] + dv[0], v[1] + dv[1], v[2] + dv[2]];
                hv = [hv[0] + dh[0], hv[1] + dh[1], hv[2] + dh[2]];
            }
            v_cur = v_next;
            h_cur = h_next;
            x0 = x1;
        }
        // Encode to sRGB while the row is still hot in L1 cache.
        if o.linear {
            color::to_srgb_premul(row);
        }
    });
    layer.data = out;
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refraction_bends_toward_the_normal() {
        // A surface tilted to face +x bends a downward ray toward -x.
        let n = normal([-0.0, 0.0]);
        let t = refract([0.0, 0.0, -1.0], n, 1.0 / 1.5);
        assert!(t[0].abs() < 1e-6 && (t[2] + 1.0).abs() < 1e-6);
        let n = normal([-0.5, 0.0]);
        let t = refract([0.0, 0.0, -1.0], n, 1.0 / 1.5);
        assert!(t[0] < 0.0, "{t:?}");
    }

    #[test]
    fn flat_glass_leaves_the_layer_alone() {
        let mut l = Layer::new(16, 16, 1.0);
        for (i, v) in l.data.iter_mut().enumerate() {
            *v = if i % 4 == 3 { 1.0 } else { ((i / 4) % 7) as f32 / 7.0 };
        }
        let orig = l.clone();
        let hgt = vec![0.0; 256];
        let o = Optics { reflection: 0.0, ..Default::default() };
        render(&mut l, &Pane { height: &hgt, ..Default::default() }, &o).unwrap();
        // Only the Fresnel loss (4 %) remains.
        for (a, b) in l.data.iter().zip(&orig.data) {
            assert!((a - b).abs() < 0.05, "{a} {b}");
        }
    }

    #[test]
    fn caustics_conserve_light() {
        let (w, h) = (64, 64);
        let mut hgt = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                hgt[y * w + x] = 3.0 * ((x as f32) * 0.3).sin() * ((y as f32) * 0.25).cos();
            }
        }
        let g = gradients(&hgt, w, h);
        let o = Optics { caustic_distance: 10.0, light_elevation: 1.5, ..Default::default() };
        let m = caustic_map(&g, None, w, h, &o).unwrap();
        let mean = m.iter().sum::<f32>() / m.len() as f32;
        let max = m.iter().fold(0.0f32, |a, &b| a.max(b));
        assert!((mean - 1.0).abs() < 0.1, "{mean}");
        assert!(max > 1.5, "{max}");
    }
}
