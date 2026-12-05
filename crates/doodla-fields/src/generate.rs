//! Field generators: noise, cells, ramps, patterns, and fields read from a layer.
//!
//! Every generator fills the canvas grid (`ctx.new_field()`), works in document units,
//! and band-limits its detail to the pixel size so a preview and a final match.

use crate::util::{fast_floor_i64, field_value, smoothstep};
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, mix64, unit_f32};
use doodla_core::{Error, Field, Result};

/// Fractal noise.
pub const NOISE: OpSpec = OpSpec {
    name: "noise",
    family: "fields",
    kind: OpKind::Field,
    doc: "Fractal noise field with values in 0..1. Scale sets the size of the largest features; finer octaves are added down to the pixel size. Style shapes it (fbm clouds, ridged mountains, billow puffs, turbulence), warp swirls it, stretch and angle make grain.",
    params: &[
        ParamSpec::length("scale", 100.0)
            .range(1e-6, 1e9)
            .sweep(10.0, 400.0)
            .doc("Size of the largest features, in document units."),
        ParamSpec::int("octaves", 5)
            .range(1.0, 16.0)
            .sweep(1.0, 8.0)
            .doc("Most octaves of detail; fewer are used when finer ones would be smaller than a pixel."),
        ParamSpec::float("roughness", 0.5)
            .range(0.0, 1.0)
            .sweep(0.2, 0.8)
            .doc("How much of each octave's strength the next finer octave keeps."),
        ParamSpec::choice("kind", &NoiseKind::NAMES, "gradient")
            .doc("gradient (smooth hills), value (softer, boxier), simplex (smooth, even), or cellular (cells)."),
        ParamSpec::choice("style", &STYLES, "fbm")
            .doc("fbm (soft clouds), ridged (sharp crests), billow (rounded puffs), or turbulence (creases at zero)."),
        ParamSpec::length("warp", 0.0)
            .range(0.0, 1e9)
            .sweep(0.0, 150.0)
            .doc("Domain warp: how far, in document units, the noise is pushed around by more noise. Gives swirls and marbling."),
        ParamSpec::float("stretch", 1.0)
            .range(1.0, 50.0)
            .sweep(1.0, 8.0)
            .doc("How many times longer features are along angle than across it (wood grain, brushed metal)."),
        ParamSpec::angle("angle", 0.0).doc("Direction features are stretched along. With tile=True, stretch follows x or y, whichever is nearer."),
        ParamSpec::float("z", 0.0)
            .optional()
            .doc("A third coordinate in units of scale. Move it slowly (e.g. z=t) to animate; unset means flat 2D noise."),
        ParamSpec::bool("tile", false).doc("Repeat seamlessly across the canvas (scale is adjusted to fit)."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: noise_op,
};

/// Fractal styles.
pub const STYLES: [&str; 4] = ["fbm", "ridged", "billow", "turbulence"];

#[derive(Clone, Copy, PartialEq)]
enum Style {
    Fbm,
    Ridged,
    Billow,
    Turbulence,
}

/// A configured fractal noise, evaluated at cell coordinates.
#[derive(Clone, Copy)]
pub struct Fractal {
    base: Noise,
    kind: NoiseKind,
    style: Style,
    octaves: f32,
    gain: f32,
    /// Per octave: cos, sin of a turn and an offset in cells. Turning and shifting each
    /// octave keeps the lattices of different octaves from lining up, which otherwise
    /// shows as straight creases in ridged, billow and turbulence noise.
    xf: [[f64; 4]; 17],
    /// Each octave's own noise (seed and period), computed once.
    octs: [Noise; 17],
    /// Per octave, the share of its swing a pixel's average keeps (see
    /// [`Fractal::seen_at`]); 1 for every octave until a pixel size is given.
    shares: [f32; 17],
}

/// The share of an octave's swing that survives averaging over pixels when one of its
/// cells spans `px` pixels, as `Noise::fbm2_px` weighs octaves: `exp(-soft / (2 px^2))`,
/// eased to exactly zero below 2% and exactly one from 256 pixels up.
// TODO(consolidate): the core's `noise::pixel_share` is private; use it once exported.
fn pixel_share(px: f64, soft: f32) -> f32 {
    if px >= 256.0 {
        return 1.0;
    }
    if !(px > 0.0) {
        return 0.0;
    }
    let p = px as f32;
    let g = (-soft / (2.0 * p * p)).exp();
    ((g - 0.02) * (1.0 / 0.98)).max(0.0)
}

/// Mean of one octave after the style's own fold (`|n|`, ridges), over the plane:
/// what an octave too fine to draw averages to. Measured once per kind and style.
fn style_mean(kind: NoiseKind, style: Style) -> f32 {
    use std::sync::OnceLock;
    static MEANS: OnceLock<[[f32; 4]; 4]> = OnceLock::new();
    let m = MEANS.get_or_init(|| {
        let kinds = [NoiseKind::Value, NoiseKind::Gradient, NoiseKind::Simplex, NoiseKind::Cellular];
        kinds.map(|kind| {
            let n = Noise::new(0x6d65_616e);
            let (mut abs, mut ridge, mut count) = (0.0f64, 0.0f64, 0.0f64);
            for j in 0..256 {
                for i in 0..256 {
                    let v = n.sample2(kind, i as f64 * 0.173 + 0.11, j as f64 * 0.191 + 0.37);
                    let r = 1.0 - v.abs() as f64;
                    abs += v.abs() as f64;
                    ridge += r * r;
                    count += 1.0;
                }
            }
            let (abs, ridge) = ((abs / count) as f32, (ridge / count) as f32);
            [kind.mean(), 2.0 * abs - 1.0, abs, ridge]
        })
    });
    let k = match kind {
        NoiseKind::Value => 0,
        NoiseKind::Gradient => 1,
        NoiseKind::Simplex => 2,
        NoiseKind::Cellular => 3,
    };
    let st = match style {
        Style::Fbm => 0,
        Style::Billow => 1,
        Style::Turbulence => 2,
        Style::Ridged => 3,
    };
    m[k][st]
}

/// The four corner gradients (or values) of the lattice cell an octave last sampled.
/// Neighboring pixels usually share cells, so a row reuses them instead of hashing.
#[derive(Clone, Copy)]
struct Corners {
    i: i64,
    j: i64,
    g: [[f32; 2]; 4],
}

/// Per-octave corner caches for evaluating a fractal along a row.
#[derive(Clone, Copy)]
pub struct NoiseCache {
    c: [Corners; 17],
}

impl Default for NoiseCache {
    fn default() -> Self {
        Self { c: [Corners { i: i64::MIN, j: i64::MIN, g: [[0.0; 2]; 4] }; 17] }
    }
}

const GRAD2: [[f32; 2]; 8] = [
    [1.0, 0.0],
    [-1.0, 0.0],
    [0.0, 1.0],
    [0.0, -1.0],
    [std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2],
    [-std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2],
    [std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2],
    [-std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2],
];

#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 2D gradient or value noise of `n` at `(x, y)`, matching `Noise::gradient2` and
/// `Noise::value2` exactly, with the cell's corners cached.
#[inline]
fn lattice2(n: &Noise, value: bool, x: f64, y: f64, cache: &mut Corners) -> f32 {
    let (i, j) = (fast_floor_i64(x), fast_floor_i64(y));
    let (fx, fy) = ((x - i as f64) as f32, (y - j as f64) as f32);
    if cache.i != i || cache.j != j {
        let wrap = |v: i64, p: i64| if p > 0 { v.rem_euclid(p) } else { v };
        for (k, (di, dj)) in [(0, 0), (1, 0), (0, 1), (1, 1)].into_iter().enumerate() {
            let h = hash2(n.seed, wrap(i + di, n.period[0]), wrap(j + dj, n.period[1]));
            cache.g[k] = if value { [unit_f32(h) * 2.0 - 1.0, 0.0] } else { GRAD2[(h >> 61) as usize] };
        }
        cache.i = i;
        cache.j = j;
    }
    let (u, w) = (fade(fx), fade(fy));
    let g = &cache.g;
    let lerp = |a: f32, b: f32, t: f32| a + (b - a) * t;
    if value {
        lerp(lerp(g[0][0], g[1][0], u), lerp(g[2][0], g[3][0], u), w)
    } else {
        let d = |k: usize, dx: f32, dy: f32| g[k][0] * dx + g[k][1] * dy;
        let v =
            lerp(lerp(d(0, fx, fy), d(1, fx - 1.0, fy), u), lerp(d(2, fx, fy - 1.0), d(3, fx - 1.0, fy - 1.0), u), w);
        v * std::f32::consts::SQRT_2
    }
}

/// Per-octave turns (golden-angle steps; none when tiling, which needs the lattice
/// axes) and offsets (any offset keeps the period).
fn octave_frames(seed: u64, tiled: bool) -> [[f64; 4]; 17] {
    let mut out = [[1.0, 0.0, 0.0, 0.0]; 17];
    for (o, f) in out.iter_mut().enumerate().skip(1) {
        let h = mix64(seed ^ 0xa5a5 ^ (o as u64).wrapping_mul(0x2545_f491_4f6c_dd1d));
        let a = if tiled { 0.0 } else { o as f64 * 2.399_963_229_728_653 };
        *f = [a.cos(), a.sin(), unit_f32(h) as f64 * 17.0, unit_f32(h.rotate_left(29)) as f64 * 17.0];
    }
    out
}

impl Fractal {
    /// Plain fBm of `kind` over `base`.
    pub fn fbm(base: Noise, kind: NoiseKind, octaves: f32, gain: f32) -> Self {
        Self::new(base, kind, Style::Fbm, octaves, gain)
    }

    fn new(base: Noise, kind: NoiseKind, style: Style, octaves: f32, gain: f32) -> Self {
        let tiled = base.period[0] > 0 || base.period[1] > 0;
        let mut f = Self {
            base,
            kind,
            style,
            octaves,
            gain,
            xf: octave_frames(base.seed, tiled),
            octs: [base; 17],
            shares: [1.0; 17],
        };
        for o in 0..17 {
            f.octs[o] = f.octave(o as u32);
        }
        f
    }

    /// The same fractal as pixels show it when one first-octave cell spans `cell_px`
    /// pixels, as `Noise::fbm2_px` draws it: each octave keeps the share of its swing a
    /// pixel's average keeps, octaves finer than that give way to their mean, and the
    /// sum stays normalized over every octave. A preview then has the mean and variance
    /// of the final averaged down to its pixels.
    pub fn seen_at(mut self, cell_px: f64) -> Self {
        let soft = self.kind.softening();
        for (o, s) in self.shares.iter_mut().enumerate() {
            *s = pixel_share(cell_px / (1u64 << o) as f64, soft);
        }
        self
    }

    fn octave(&self, o: u32) -> Noise {
        let s = 1i64 << o;
        let p = self.base.period;
        Noise {
            seed: mix64(self.base.seed ^ (o as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            period: [p[0] * s, p[1] * s, p[2] * s],
        }
    }

    /// The fractal value in 0..1 at cell coordinates (and an optional third coordinate).
    #[inline]
    pub fn at(&self, x: f64, y: f64, z: Option<f64>) -> f32 {
        self.at_cached(x, y, z, &mut NoiseCache::default())
    }

    /// Like [`Fractal::at`], reusing lattice corners from the previous call; pass the
    /// same cache for neighboring points (e.g. along a row).
    #[inline]
    pub fn at_cached(&self, x: f64, y: f64, z: Option<f64>, cache: &mut NoiseCache) -> f32 {
        let full = self.octaves.floor() as u32;
        let frac = self.octaves - full as f32;
        let (mut sum, mut norm, mut rest, mut amp, mut freq) = (0.0f32, 0.0f32, 0.0f32, 1.0f32, 1.0f64);
        for o in 0..=full {
            let w = if o < full { 1.0 } else { frac };
            if w <= 0.0 {
                break;
            }
            let k = (o as usize).min(16);
            let share = self.shares[k];
            norm += w * amp;
            if share <= 0.0 {
                rest += w * amp;
                amp *= self.gain;
                freq *= 2.0;
                continue;
            }
            rest += w * amp * (1.0 - share);
            let n = &self.octs[k];
            let [c, sn, ox, oy] = self.xf[k];
            let (px, py) = (x * freq, y * freq);
            let (px, py) = (c * px - sn * py + ox, sn * px + c * py + oy);
            let v = match (z, self.kind) {
                (None, NoiseKind::Gradient) => lattice2(n, false, px, py, &mut cache.c[k]),
                (None, NoiseKind::Value) => lattice2(n, true, px, py, &mut cache.c[k]),
                (None, kind) => n.sample2(kind, px, py),
                (Some(z), kind) => n.sample3(kind, px, py, z * freq),
            };
            let v = match self.style {
                Style::Fbm => v,
                Style::Billow => 2.0 * v.abs() - 1.0,
                Style::Turbulence => v.abs(),
                Style::Ridged => {
                    let r = 1.0 - v.abs();
                    r * r
                }
            };
            sum += w * amp * share * v;
            amp *= self.gain;
            freq *= 2.0;
        }
        if rest > 0.0 {
            sum += rest * style_mean(self.kind, self.style);
        }
        let v = if norm > 0.0 { sum / norm } else { 0.0 };
        match self.style {
            Style::Fbm | Style::Billow => v * 0.5 + 0.5,
            // |n| of one octave averages about 0.3; spread it over 0..1.
            Style::Turbulence => (v * 1.9).min(1.0),
            // (1 - |n|)^2 averages about 0.5 with crests at 1.
            Style::Ridged => (v - 0.1) / 0.9,
        }
    }

    /// Returns true if `fill_row_lattice` supports this fractal's noise kind.
    #[inline]
    pub fn supports_fast_row(&self) -> bool {
        matches!(self.kind, NoiseKind::Gradient | NoiseKind::Value)
    }

    /// Evaluates 2D gradient or value fractal noise across an entire row where
    /// `(u, v)` advances linearly: `u(x) = u_start + x * du`, `v(x) = v_start + x * dv`.
    ///
    /// Evaluates octave-outer and groups consecutive pixels within each lattice cell into
    /// branchless `f32` runs so the inner loop auto-vectorizes cleanly.
    pub fn fill_row_lattice(&self, row: &mut [f32], u_start: f64, du: f64, v_start: f64, dv: f64) {
        let w = row.len();
        if w == 0 {
            return;
        }
        let full = self.octaves.floor() as u32;
        let frac = self.octaves - full as f32;
        let mut norm = 0.0f32;
        let mut amp = 1.0f32;
        for o in 0..=full {
            let wt = if o < full { 1.0 } else { frac };
            if wt <= 0.0 {
                break;
            }
            norm += wt * amp;
            amp *= self.gain;
        }
        if norm <= 0.0 {
            let zero_out = match self.style {
                Style::Fbm | Style::Billow => 0.5,
                Style::Turbulence => 0.0,
                Style::Ridged => -0.1 / 0.9,
            };
            row.fill(zero_out);
            return;
        }

        let inv_norm = 1.0 / norm;
        // What the octaves too fine for the pixels leave behind: their mean.
        let mut rest = 0.0f32;
        let mut amp = 1.0f32;
        for o in 0..=full {
            let wt = if o < full { 1.0 } else { frac };
            if wt <= 0.0 {
                break;
            }
            rest += wt * amp * (1.0 - self.shares[(o as usize).min(16)]);
            amp *= self.gain;
        }
        let rest = if rest > 0.0 { rest * style_mean(self.kind, self.style) * inv_norm } else { 0.0 };
        let pre_scale = match self.style {
            Style::Fbm | Style::Billow => {
                row.fill(0.5 + 0.5 * rest);
                0.5 * inv_norm
            }
            Style::Turbulence | Style::Ridged => {
                row.fill(rest);
                inv_norm
            }
        };

        let is_value = self.kind == NoiseKind::Value;
        let style = self.style;
        let mut amp = 1.0f32;
        let mut freq = 1.0f64;
        for o in 0..=full {
            let wt = if o < full { 1.0 } else { frac };
            if wt <= 0.0 {
                break;
            }
            let k = (o as usize).min(16);
            if self.shares[k] <= 0.0 {
                amp *= self.gain;
                freq *= 2.0;
                continue;
            }
            let n = &self.octs[k];
            let [c, sn, ox, oy] = self.xf[k];
            let px0 = (c * u_start - sn * v_start) * freq + ox;
            let dpx = (c * du - sn * dv) * freq;
            let py0 = (sn * u_start + c * v_start) * freq + oy;
            let dpy = (sn * du + c * dv) * freq;
            let oct_scale = wt * amp * self.shares[k] * pre_scale;
            let p0 = n.period[0];
            let p1 = n.period[1];

            let mut x = 0usize;
            while x < w {
                let px = px0 + x as f64 * dpx;
                let py = py0 + x as f64 * dpy;
                let i = fast_floor_i64(px);
                let j = fast_floor_i64(py);

                let mut max_extra = (w - x - 1) as f64;
                if dpx > 1e-15 {
                    let rem = (i + 1) as f64 - px;
                    max_extra = if rem > 0.0 { max_extra.min((rem * (1.0 - 1e-12)) / dpx) } else { 0.0 };
                } else if dpx < -1e-15 {
                    let rem = px - i as f64;
                    max_extra = if rem > 0.0 { max_extra.min((rem * (1.0 - 1e-12)) / (-dpx)) } else { 0.0 };
                }
                if dpy > 1e-15 {
                    let rem = (j + 1) as f64 - py;
                    max_extra = if rem > 0.0 { max_extra.min((rem * (1.0 - 1e-12)) / dpy) } else { 0.0 };
                } else if dpy < -1e-15 {
                    let rem = py - j as f64;
                    max_extra = if rem > 0.0 { max_extra.min((rem * (1.0 - 1e-12)) / (-dpy)) } else { 0.0 };
                }
                let run = (max_extra as usize) + 1;
                let fx0 = (px - i as f64) as f32;
                let fy0 = (py - j as f64) as f32;
                let dfx = dpx as f32;
                let dfy = dpy as f32;

                let wi0 = if p0 > 0 { i.rem_euclid(p0) } else { i };
                let wi1 = if p0 > 0 { (i + 1).rem_euclid(p0) } else { i + 1 };
                let wj0 = if p1 > 0 { j.rem_euclid(p1) } else { j };
                let wj1 = if p1 > 0 { (j + 1).rem_euclid(p1) } else { j + 1 };
                let h00 = hash2(n.seed, wi0, wj0);
                let h10 = hash2(n.seed, wi1, wj0);
                let h01 = hash2(n.seed, wi0, wj1);
                let h11 = hash2(n.seed, wi1, wj1);
                let slice = &mut row[x..x + run];

                if is_value {
                    let v00 = unit_f32(h00) * 2.0 - 1.0;
                    let v10 = unit_f32(h10) * 2.0 - 1.0;
                    let v01 = unit_f32(h01) * 2.0 - 1.0;
                    let v11 = unit_f32(h11) * 2.0 - 1.0;
                    let dv0 = v10 - v00;
                    let dv1 = v11 - v01;
                    match style {
                        Style::Fbm => {
                            for (s, out) in slice.iter_mut().enumerate() {
                                let sf = s as f32;
                                let u = fade(fx0 + sf * dfx);
                                let wf = fade(fy0 + sf * dfy);
                                let a0 = v00 + dv0 * u;
                                let a1 = v01 + dv1 * u;
                                *out += oct_scale * (a0 + (a1 - a0) * wf);
                            }
                        }
                        Style::Billow => {
                            for (s, out) in slice.iter_mut().enumerate() {
                                let sf = s as f32;
                                let u = fade(fx0 + sf * dfx);
                                let wf = fade(fy0 + sf * dfy);
                                let a0 = v00 + dv0 * u;
                                let a1 = v01 + dv1 * u;
                                let v = a0 + (a1 - a0) * wf;
                                *out += oct_scale * (2.0 * v.abs() - 1.0);
                            }
                        }
                        Style::Turbulence => {
                            for (s, out) in slice.iter_mut().enumerate() {
                                let sf = s as f32;
                                let u = fade(fx0 + sf * dfx);
                                let wf = fade(fy0 + sf * dfy);
                                let a0 = v00 + dv0 * u;
                                let a1 = v01 + dv1 * u;
                                *out += oct_scale * (a0 + (a1 - a0) * wf).abs();
                            }
                        }
                        Style::Ridged => {
                            for (s, out) in slice.iter_mut().enumerate() {
                                let sf = s as f32;
                                let u = fade(fx0 + sf * dfx);
                                let wf = fade(fy0 + sf * dfy);
                                let a0 = v00 + dv0 * u;
                                let a1 = v01 + dv1 * u;
                                let r = 1.0 - (a0 + (a1 - a0) * wf).abs();
                                *out += oct_scale * (r * r);
                            }
                        }
                    }
                } else {
                    let g00 = GRAD2[(h00 >> 61) as usize];
                    let g10 = GRAD2[(h10 >> 61) as usize];
                    let g01 = GRAD2[(h01 >> 61) as usize];
                    let g11 = GRAD2[(h11 >> 61) as usize];
                    match style {
                        Style::Fbm => {
                            let sc = oct_scale * std::f32::consts::SQRT_2;
                            for (s, out) in slice.iter_mut().enumerate() {
                                let sf = s as f32;
                                let fx = fx0 + sf * dfx;
                                let fy = fy0 + sf * dfy;
                                let u = fade(fx);
                                let wf = fade(fy);
                                let d0 = g00[0] * fx + g00[1] * fy;
                                let d1 = g10[0] * (fx - 1.0) + g10[1] * fy;
                                let d2 = g01[0] * fx + g01[1] * (fy - 1.0);
                                let d3 = g11[0] * (fx - 1.0) + g11[1] * (fy - 1.0);
                                let a0 = d0 + (d1 - d0) * u;
                                let a1 = d2 + (d3 - d2) * u;
                                *out += sc * (a0 + (a1 - a0) * wf);
                            }
                        }
                        Style::Billow => {
                            for (s, out) in slice.iter_mut().enumerate() {
                                let sf = s as f32;
                                let fx = fx0 + sf * dfx;
                                let fy = fy0 + sf * dfy;
                                let u = fade(fx);
                                let wf = fade(fy);
                                let d0 = g00[0] * fx + g00[1] * fy;
                                let d1 = g10[0] * (fx - 1.0) + g10[1] * fy;
                                let d2 = g01[0] * fx + g01[1] * (fy - 1.0);
                                let d3 = g11[0] * (fx - 1.0) + g11[1] * (fy - 1.0);
                                let a0 = d0 + (d1 - d0) * u;
                                let a1 = d2 + (d3 - d2) * u;
                                let v = (a0 + (a1 - a0) * wf) * std::f32::consts::SQRT_2;
                                *out += oct_scale * (2.0 * v.abs() - 1.0);
                            }
                        }
                        Style::Turbulence => {
                            let sc = oct_scale * std::f32::consts::SQRT_2;
                            for (s, out) in slice.iter_mut().enumerate() {
                                let sf = s as f32;
                                let fx = fx0 + sf * dfx;
                                let fy = fy0 + sf * dfy;
                                let u = fade(fx);
                                let wf = fade(fy);
                                let d0 = g00[0] * fx + g00[1] * fy;
                                let d1 = g10[0] * (fx - 1.0) + g10[1] * fy;
                                let d2 = g01[0] * fx + g01[1] * (fy - 1.0);
                                let d3 = g11[0] * (fx - 1.0) + g11[1] * (fy - 1.0);
                                let a0 = d0 + (d1 - d0) * u;
                                let a1 = d2 + (d3 - d2) * u;
                                *out += sc * (a0 + (a1 - a0) * wf).abs();
                            }
                        }
                        Style::Ridged => {
                            for (s, out) in slice.iter_mut().enumerate() {
                                let sf = s as f32;
                                let fx = fx0 + sf * dfx;
                                let fy = fy0 + sf * dfy;
                                let u = fade(fx);
                                let wf = fade(fy);
                                let d0 = g00[0] * fx + g00[1] * fy;
                                let d1 = g10[0] * (fx - 1.0) + g10[1] * fy;
                                let d2 = g01[0] * fx + g01[1] * (fy - 1.0);
                                let d3 = g11[0] * (fx - 1.0) + g11[1] * (fy - 1.0);
                                let a0 = d0 + (d1 - d0) * u;
                                let a1 = d2 + (d3 - d2) * u;
                                let v = (a0 + (a1 - a0) * wf) * std::f32::consts::SQRT_2;
                                let r = 1.0 - v.abs();
                                *out += oct_scale * (r * r);
                            }
                        }
                    }
                }
                x += run;
            }
            amp *= self.gain;
            freq *= 2.0;
        }

        match style {
            Style::Fbm | Style::Billow => {}
            Style::Turbulence => {
                for o in row.iter_mut() {
                    *o = (*o * 1.9).min(1.0);
                }
            }
            Style::Ridged => {
                const INV_09: f32 = 1.0 / 0.9;
                for o in row.iter_mut() {
                    *o = (*o - 0.1) * INV_09;
                }
            }
        }
    }
}

fn noise_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut field = ctx.new_field();
    let ext = field.extent;
    let scale = p.f("scale");
    let kind = NoiseKind::from_name(p.s("kind")).unwrap_or(NoiseKind::Gradient);
    let style = match p.s("style") {
        "ridged" => Style::Ridged,
        "billow" => Style::Billow,
        "turbulence" => Style::Turbulence,
        _ => Style::Fbm,
    };
    let gain = p.f("roughness") as f32;
    let octaves = p.i("octaves") as f32;
    let seed = p.seed("seed");
    let stretch = p.f("stretch");
    let angle = p.angle("angle");
    let warp = p.f("warp") / scale; // in cells
    let z = p.is_set("z").then(|| p.f("z"));
    let tile = p.b("tile");
    let canvas = ctx.canvas;
    // Map document position to cell coordinates: an affine (a, b, c, d) on the offset
    // from the canvas origin.
    let (m, noise) = if tile {
        let along_x = angle.cos().abs() >= angle.sin().abs();
        let (sx, sy) = if along_x { (stretch, 1.0) } else { (1.0, stretch) };
        let cx = (canvas.w / scale / sx).round().max(1.0);
        let cy = (canvas.h / scale / sy).round().max(1.0);
        ([cx / canvas.w, 0.0, 0.0, cy / canvas.h], Noise::tiled(seed, cx as i64, cy as i64, 0))
    } else {
        let (s, c) = angle.sin_cos();
        // Rotate into the feature frame, shrink the along-axis frequency by stretch.
        ([c / (scale * stretch), s / (scale * stretch), -s / scale, c / scale], Noise::new(seed))
    };
    let (w, h) = (field.width, field.height);
    let (dw, dh) = (ext.w / w as f64, ext.h / h as f64);
    // One first-octave cell in field samples; a pixel average damps each axis apart, so
    // a stretched cell counts as the quadratic mean of its sides.
    let (across, along) = (scale / dw.max(1e-12), scale * stretch / dw.max(1e-12));
    let cell_px = (2.0 / (1.0 / (across * across) + 1.0 / (along * along))).sqrt();
    let main = Fractal::new(noise, kind, style, octaves, gain).seen_at(cell_px);
    // Sample at document positions so a region of the canvas matches the same area of
    // the whole. Tiled noise repeats over the full document canvas.
    let (x0, y0) = if tile { (ext.x - canvas.x, ext.y - canvas.y) } else { (ext.x, ext.y) };
    if warp <= 0.0 && z.is_none() && main.supports_fast_row() {
        let px_start = x0 + 0.5 * dw;
        let du = m[0] * dw;
        let dv = m[2] * dw;
        doodla_core::par::rows_mut(&mut field.data, w, |y, row| {
            let py = y0 + (y as f64 + 0.5) * dh;
            let u_start = m[0] * px_start + m[1] * py;
            let v_start = m[2] * px_start + m[3] * py;
            main.fill_row_lattice(row, u_start, du, v_start, dv);
        });
    } else {
        let warper = |k: u64| {
            Fractal::new(
                Noise { seed: mix64(seed ^ k), period: noise.period },
                NoiseKind::Gradient,
                Style::Fbm,
                octaves.min(4.0),
                0.5,
            )
            .seen_at(cell_px)
        };
        let (wx, wy) = (warper(0x51), warper(0x52));
        doodla_core::par::rows_mut(&mut field.data, w, |y, row| {
            let (mut cm, mut cx_, mut cy_) = (NoiseCache::default(), NoiseCache::default(), NoiseCache::default());
            let py = y0 + (y as f64 + 0.5) * dh;
            for (x, out) in row.iter_mut().enumerate() {
                let px = x0 + (x as f64 + 0.5) * dw;
                let mut u = m[0] * px + m[1] * py;
                let mut v = m[2] * px + m[3] * py;
                if warp > 0.0 {
                    let qx = wx.at_cached(u + 0.31, v + 0.77, z, &mut cx_) * 2.0 - 1.0;
                    let qy = wy.at_cached(u + 0.53, v + 0.19, z, &mut cy_) * 2.0 - 1.0;
                    u += warp * qx as f64;
                    v += warp * qy as f64;
                }
                *out = main.at_cached(u, v, z, &mut cm);
            }
        });
    }
    Ok(field_value(field))
}

/// Cellular fields.
pub const CELLS: OpSpec = OpSpec {
    name: "cells",
    family: "fields",
    kind: OpKind::Field,
    doc: "Cellular (Voronoi) field: random cells about scale across. Measure picks what each point gets: distance to the cell edge, distance to the cell center, a random id per cell, or crackle (thin dark seams).",
    params: &[
        ParamSpec::length("scale", 60.0).range(1e-6, 1e9).sweep(10.0, 200.0).doc("Typical cell size, in document units."),
        ParamSpec::choice("measure", &["edge", "center", "id", "crackle"], "edge")
            .doc("edge: 0 on cell borders rising to 1 inside; center: 0 at cell centers rising outward; id: a random 0..1 per cell; crackle: 1 with thin 0 seams."),
        ParamSpec::float("jitter", 1.0).range(0.0, 1.0).sweep(0.0, 1.0).doc("0 is a regular square grid of cells, 1 fully random."),
        ParamSpec::bool("tile", false).doc("Repeat seamlessly across the canvas (scale is adjusted to fit)."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: cells_op,
};

/// Seeded jittered points, one per lattice cell, optionally wrapping.
#[derive(Clone, Copy)]
pub struct CellPoints {
    /// Seed.
    pub seed: u64,
    /// Cells across and down when wrapping (0 means no wrap).
    pub period: (i64, i64),
    /// 0 regular, 1 random within the cell.
    pub jitter: f64,
}

impl CellPoints {
    /// The canonical cell index (wrapped).
    #[inline]
    pub fn key(&self, i: i64, j: i64) -> (i64, i64) {
        let i = if self.period.0 > 0 { i.rem_euclid(self.period.0) } else { i };
        let j = if self.period.1 > 0 { j.rem_euclid(self.period.1) } else { j };
        (i, j)
    }

    /// The feature point of cell `(i, j)`.
    #[inline]
    pub fn point(&self, i: i64, j: i64) -> [f64; 2] {
        let (a, b) = self.key(i, j);
        let h = hash2(self.seed, a, b);
        let jx = unit_f32(h) as f64 - 0.5;
        let jy = unit_f32(h.rotate_left(24)) as f64 - 0.5;
        [i as f64 + 0.5 + self.jitter * jx, j as f64 + 0.5 + self.jitter * jy]
    }

    /// A random 0..1 value for the cell.
    #[inline]
    pub fn id(&self, i: i64, j: i64) -> f32 {
        let (a, b) = self.key(i, j);
        unit_f32(mix64(hash2(self.seed, a, b) ^ 0x1d))
    }
}

#[derive(Clone, Copy, PartialEq, Eq)]
enum CellMeasure {
    Edge,
    Center,
    Id,
    Crackle,
}

fn cells_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut field = ctx.new_field();
    let ext = field.extent;
    let scale = p.f("scale");
    let measure = match p.s("measure") {
        "center" => CellMeasure::Center,
        "id" => CellMeasure::Id,
        "crackle" => CellMeasure::Crackle,
        _ => CellMeasure::Edge,
    };
    let canvas = ctx.canvas;
    let tile = p.b("tile");
    let (w, h) = (field.width, field.height);
    let (period, sx, sy, u0, v0) = if tile {
        let cx = (canvas.w / scale).round().max(1.0);
        let cy = (canvas.h / scale).round().max(1.0);
        let kx = cx / canvas.w;
        let ky = cy / canvas.h;
        (
            (cx as i64, cy as i64),
            kx * (ext.w / w as f64),
            ky * (ext.h / h as f64),
            (ext.x - canvas.x) * kx,
            (ext.y - canvas.y) * ky,
        )
    } else {
        ((0, 0), (ext.w / scale) / w as f64, (ext.h / scale) / h as f64, ext.x / scale, ext.y / scale)
    };
    let pts = CellPoints { seed: p.seed("seed"), period, jitter: p.f("jitter") };
    // Antialiasing width for the sharp measures, in cells (one pixel).
    let px_cells = sx.max(sy) as f32;
    let jitter = pts.jitter as f32;
    let rel_point = move |ci: i64, cj: i64, di: i32, dj: i32| -> [f32; 2] {
        let (a, b) = pts.key(ci, cj);
        let h = hash2(pts.seed, a, b);
        let jx = unit_f32(h) - 0.5;
        let jy = unit_f32(h.rotate_left(24)) - 0.5;
        [di as f32 + 0.5 + jitter * jx, dj as f32 + 0.5 + jitter * jy]
    };
    doodla_core::par::rows_mut(&mut field.data, w, |y, row| {
        let v = v0 + (y as f64 + 0.5) * sy;
        let j = fast_floor_i64(v);
        let fy = (v - j as f64) as f32;
        // 5 x 5 block of feature points in coordinates relative to cell (i, j).
        let mut cached_i = i64::MIN;
        let mut block = [[0.0f32; 2]; 25];
        // Precomputed normalized bisectors (nx, ny, c) for the active winning site k1,
        // where distance to the bisector is c - (fx * nx + fy * ny).
        let mut bis_k1 = usize::MAX;
        let mut bis_n = 0usize;
        let mut bis = [[0.0f32; 3]; 24];
        for (x, out) in row.iter_mut().enumerate() {
            let u = u0 + (x as f64 + 0.5) * sx;
            let i = fast_floor_i64(u);
            let fx = (u - i as f64) as f32;
            if i != cached_i {
                if cached_i != i64::MIN && i == cached_i + 1 {
                    for dj in 0..5usize {
                        let base = dj * 5;
                        for di in 0..4usize {
                            let q = block[base + di + 1];
                            block[base + di] = [q[0] - 1.0, q[1]];
                        }
                        block[base + 4] = rel_point(i + 2, j + dj as i64 - 2, 2, dj as i32 - 2);
                    }
                } else {
                    for dj in 0..5usize {
                        for di in 0..5usize {
                            block[dj * 5 + di] =
                                rel_point(i + di as i64 - 2, j + dj as i64 - 2, di as i32 - 2, dj as i32 - 2);
                        }
                    }
                }
                cached_i = i;
                bis_k1 = usize::MAX;
            }
            let (mut d1, mut k1) = (f32::MAX, 12usize);
            for (k, q) in block.iter().enumerate() {
                let dx = q[0] - fx;
                let dy = q[1] - fy;
                let d = dx * dx + dy * dy;
                if d < d1 {
                    d1 = d;
                    k1 = k;
                }
            }
            *out = match measure {
                CellMeasure::Center => (d1.sqrt() * (1.0 / 0.75)).min(1.0),
                CellMeasure::Id => pts.id(i + (k1 % 5) as i64 - 2, j + (k1 / 5) as i64 - 2),
                CellMeasure::Crackle | CellMeasure::Edge => {
                    if k1 != bis_k1 {
                        let a = block[k1];
                        let mut n = 0;
                        for (k, b) in block.iter().enumerate() {
                            if k == k1 {
                                continue;
                            }
                            let nx = b[0] - a[0];
                            let ny = b[1] - a[1];
                            let len = (nx * nx + ny * ny).sqrt();
                            if len < 1e-6 {
                                continue;
                            }
                            let inv = 1.0 / len;
                            let ux = nx * inv;
                            let uy = ny * inv;
                            let mx = (a[0] + b[0]) * 0.5;
                            let my = (a[1] + b[1]) * 0.5;
                            bis[n] = [ux, uy, mx * ux + my * uy];
                            n += 1;
                        }
                        bis_n = n;
                        bis_k1 = k1;
                    }
                    let mut e = f32::MAX;
                    for plane in &bis[..bis_n] {
                        e = e.min(plane[2] - (fx * plane[0] + fy * plane[1]));
                    }
                    if measure == CellMeasure::Crackle {
                        smoothstep(0.0, 0.05 + px_cells, e)
                    } else {
                        (e * 2.0).clamp(0.0, 1.0)
                    }
                }
            };
        }
    });
    Ok(field_value(field))
}

/// Ramps.
pub const RAMP: OpSpec = OpSpec {
    name: "ramp",
    family: "fields",
    kind: OpKind::Field,
    doc: "A 0..1 ramp: linear (along angle), radial (out from a center), angular (around a center), square or diamond (out from a center). Repeat makes bands.",
    params: &[
        ParamSpec::choice("kind", &["linear", "radial", "angular", "square", "diamond"], "linear")
            .doc("linear, radial, angular, square or diamond."),
        ParamSpec::angle("angle", 0.0).doc("Direction of a linear ramp (0 runs left to right), or where an angular ramp starts."),
        ParamSpec::length("x", 0.0).optional().doc("Center x in document units; default the canvas center."),
        ParamSpec::length("y", 0.0).optional().doc("Center y in document units; default the canvas center."),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(1e-9, 1e9)
            .doc("Where the ramp reaches 1: radius from the center, or a linear ramp's length. Default reaches the canvas edges."),
        ParamSpec::choice("repeat", &["none", "repeat", "mirror"], "none")
            .doc("Beyond 1: none holds at 1, repeat starts over, mirror goes back down."),
    ],
    run: ramp_op,
};

fn ramp_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut field = ctx.new_field();
    let ext = field.extent;
    let canvas = ctx.canvas;
    let cxd = if p.is_set("x") { p.f("x") } else { canvas.x + canvas.w / 2.0 };
    let cyd = if p.is_set("y") { p.f("y") } else { canvas.y + canvas.h / 2.0 };
    let angle = p.angle("angle");
    let (sa, ca) = angle.sin_cos();
    let kind = p.s("kind").to_string();
    let corners = [
        (canvas.x, canvas.y),
        (canvas.x + canvas.w, canvas.y),
        (canvas.x, canvas.y + canvas.h),
        (canvas.x + canvas.w, canvas.y + canvas.h),
    ];
    let radius = if p.is_set("radius") {
        p.f("radius")
    } else {
        corners
            .iter()
            .map(|&(x, y)| {
                let (dx, dy) = (x - cxd, y - cyd);
                match kind.as_str() {
                    "linear" => (dx * ca + dy * sa).abs() * 2.0,
                    "square" => dx.abs().max(dy.abs()),
                    "diamond" => dx.abs() + dy.abs(),
                    _ => (dx * dx + dy * dy).sqrt(),
                }
            })
            .fold(0.0, f64::max)
            .max(1e-9)
    };
    let repeat = p.s("repeat").to_string();
    let (w, h) = (field.width, field.height);
    doodla_core::par::rows_mut(&mut field.data, w, |y, row| {
        let dy = ext.y + (y as f64 + 0.5) * ext.h / h as f64 - cyd;
        for (x, out) in row.iter_mut().enumerate() {
            let dx = ext.x + (x as f64 + 0.5) * ext.w / w as f64 - cxd;
            let t = match kind.as_str() {
                "linear" => 0.5 + (dx * ca + dy * sa) / radius,
                "radial" => (dx * dx + dy * dy).sqrt() / radius,
                "square" => dx.abs().max(dy.abs()) / radius,
                "diamond" => (dx.abs() + dy.abs()) / radius,
                _ => ((dy.atan2(dx) - angle) / std::f64::consts::TAU).rem_euclid(1.0),
            };
            *out = match repeat.as_str() {
                "repeat" => t.rem_euclid(1.0),
                "mirror" => {
                    let m = t.rem_euclid(2.0);
                    if m > 1.0 { 2.0 - m } else { m }
                }
                _ => t.clamp(0.0, 1.0),
            } as f32;
        }
    });
    Ok(field_value(field))
}

/// Patterns.
pub const PATTERN: OpSpec = OpSpec {
    name: "pattern",
    family: "fields",
    kind: OpKind::Field,
    doc: "A crisp, antialiased 0..1 pattern: stripes, dots, grid, checkers, waves, rings or spiral. 1 on the marks, 0 between.",
    params: &[
        ParamSpec::choice("kind", &["stripes", "dots", "grid", "checkers", "waves", "rings", "spiral"], "stripes")
            .doc("stripes, dots, grid, checkers, waves, rings or spiral."),
        ParamSpec::length("spacing", 40.0)
            .range(1e-6, 1e9)
            .sweep(8.0, 120.0)
            .doc("Distance between repeats, in document units."),
        ParamSpec::float("thickness", 0.0)
            .optional()
            .range(0.0, 1.0)
            .sweep(0.05, 0.9)
            .doc("Mark width as a fraction of spacing (dot diameter for dots). Default 0.5, or 0.1 for grid."),
        ParamSpec::angle("angle", 0.0).doc("Direction the stripes, waves or grid run."),
        ParamSpec::length("x", 0.0).optional().doc("Origin x (center of rings and spiral); default the canvas center."),
        ParamSpec::length("y", 0.0).optional().doc("Origin y; default the canvas center."),
        ParamSpec::float("amplitude", 0.5)
            .range(0.0, 10.0)
            .sweep(0.0, 2.0)
            .doc("Wave height as a fraction of spacing."),
        ParamSpec::length("wavelength", 0.0).optional().range(1e-6, 1e9).doc("Wave length; default 4 times spacing."),
        ParamSpec::int("arms", 1).range(1.0, 64.0).sweep(1.0, 6.0).doc("Number of spiral arms."),
        ParamSpec::length("softness", 0.0)
            .range(0.0, 1e9)
            .sweep(0.0, 20.0)
            .doc("Edge blur in document units; 0 is crisp (antialiased to the pixel)."),
    ],
    run: pattern_op,
};

fn pattern_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut field = ctx.new_field();
    let ext = field.extent;
    let canvas = ctx.canvas;
    let kind = p.s("kind").to_string();
    let sp = p.f("spacing");
    let thick = if p.is_set("thickness") {
        p.f("thickness")
    } else if kind == "grid" {
        0.1
    } else {
        0.5
    };
    let half = thick * sp * 0.5;
    let ox = if p.is_set("x") { p.f("x") } else { canvas.x + canvas.w / 2.0 };
    let oy = if p.is_set("y") { p.f("y") } else { canvas.y + canvas.h / 2.0 };
    let (sa, ca) = p.angle("angle").sin_cos();
    let amp = p.f("amplitude") * sp;
    let wl = if p.is_set("wavelength") { p.f("wavelength") } else { 4.0 * sp };
    let arms = p.i("arms") as f64;
    // Edge width: one pixel at least, more with softness.
    let aa = (1.0 / ctx.density).max(p.f("softness"));
    let (w, h) = (field.width, field.height);
    // Distance from v to the nearest multiple of sp.
    let lattice = move |v: f64| ((v / sp + 0.5).rem_euclid(1.0) - 0.5).abs() * sp;
    // Band limit: as the edge width (a pixel, or the softness) approaches half the
    // spacing, marks fade to the pattern's average cover instead of aliasing.
    let t = thick.clamp(0.0, 1.0);
    let mean = match kind.as_str() {
        "grid" => 1.0 - (1.0 - t) * (1.0 - t),
        "dots" => (std::f64::consts::PI * t * t / 4.0).min(1.0),
        "checkers" => 0.5,
        _ => t,
    } as f32;
    let fade = crate::util::smoothstep(0.25, 0.5, (aa / sp) as f32);
    doodla_core::par::rows_mut(&mut field.data, w, |y, row| {
        let dy = ext.y + (y as f64 + 0.5) * ext.h / h as f64 - oy;
        for (x, out) in row.iter_mut().enumerate() {
            let dx = ext.x + (x as f64 + 0.5) * ext.w / w as f64 - ox;
            // s runs along angle, q across it.
            let s = dx * ca + dy * sa;
            let q = -dx * sa + dy * ca;
            // Signed distance to the mark's edge, negative inside.
            let sd = match kind.as_str() {
                "dots" => {
                    let a = ((s / sp + 0.5).rem_euclid(1.0) - 0.5) * sp;
                    let b = ((q / sp + 0.5).rem_euclid(1.0) - 0.5) * sp;
                    (a * a + b * b).sqrt() - half
                }
                "grid" => lattice(s).min(lattice(q)) - half,
                "checkers" => {
                    let d = lattice(s).min(lattice(q));
                    let parity = ((s / sp).floor() as i64 + (q / sp).floor() as i64).rem_euclid(2);
                    if parity == 0 { -d } else { d }
                }
                "waves" => {
                    let k = std::f64::consts::TAU / wl;
                    let off = amp * (s * k).sin();
                    let slope = amp * k * (s * k).cos();
                    lattice(q - off) / (1.0 + slope * slope).sqrt() - half
                }
                "rings" => lattice((dx * dx + dy * dy).sqrt()) - half,
                "spiral" => {
                    let r = (dx * dx + dy * dy).sqrt();
                    let t = dy.atan2(dx) / std::f64::consts::TAU;
                    let u = r / sp - arms * t;
                    ((u + 0.5).rem_euclid(1.0) - 0.5).abs() * sp - half
                }
                _ => lattice(q) - half,
            };
            let v = (0.5 - sd / aa).clamp(0.0, 1.0) as f32;
            *out = v + (mean - v) * fade;
        }
    });
    Ok(field_value(field))
}

/// A field from a layer channel.
pub const FIELD_FROM_LAYER: OpSpec = OpSpec {
    name: "field_from_layer",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "A field from one channel of a layer (an image or a drawing): luminance, lightness, alpha, red, green or blue, on the layer's grid.",
    params: &[
        ParamSpec::layer("layer").doc("The layer to read (or call it as layer.field())."),
        ParamSpec::choice("channel", &["luminance", "lightness", "alpha", "red", "green", "blue"], "luminance").doc(
            "luminance (physical brightness), lightness (perceived, even steps), alpha, or one color channel. Transparent areas read as 0.",
        ),
    ],
    run: field_from_layer_op,
};

fn field_from_layer_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let layer = p
        .layer("layer")
        .map(|l| l.as_ref())
        .or(ctx.target.as_deref())
        .ok_or_else(|| Error::type_("field_from_layer needs layer="))?;
    let mut f = Field::like_layer(layer);
    let ch = p.s("channel").to_string();
    let w = layer.width;
    doodla_core::par::rows_zip_mut(&mut f.data, w, &layer.data, w * 4, |_, out, row| {
        for (o, px) in out.iter_mut().zip(row.chunks_exact(4)) {
            let a = px[3];
            // Channels are premultiplied, which already reads transparent as 0.
            *o = match ch.as_str() {
                "alpha" => a,
                "red" => px[0],
                "green" => px[1],
                "blue" => px[2],
                "lightness" => {
                    if a <= 1e-6 {
                        0.0
                    } else {
                        let inv_a = 1.0 / a;
                        let lin = |v: f32| crate::facts::srgb_to_linear_unit_fast(v * inv_a);
                        doodla_core::color::linear_to_oklab(lin(px[0]), lin(px[1]), lin(px[2])).l * a
                    }
                }
                _ => {
                    if a <= 1e-6 {
                        0.0
                    } else {
                        let inv_a = 1.0 / a;
                        crate::facts::relative_luminance_fast([px[0] * inv_a, px[1] * inv_a, px[2] * inv_a]) as f32 * a
                    }
                }
            };
        }
    });
    Ok(field_value(f))
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Registry, Target};
    use doodla_core::{Color, Layer, Rect};

    #[test]
    fn cached_lattice_matches_core_noise() {
        for n in [Noise::new(7), Noise::tiled(7, 5, 3, 0)] {
            let mut c = NoiseCache::default();
            for k in 0..500 {
                let (x, y) = (k as f64 * 0.173 - 20.0, (k / 37) as f64 * 0.61 - 3.0);
                assert!((lattice2(&n, false, x, y, &mut c.c[0]) - n.gradient2(x, y)).abs() < 1e-6);
                assert!((lattice2(&n, true, x, y, &mut c.c[1]) - n.value2(x, y)).abs() < 1e-6);
            }
        }
    }

    #[test]
    fn tiled_simplex_with_z_repeats_exactly_and_is_seamless() {
        let n = Noise::tiled(11, 5, 4, 0);
        for k in 0..50 {
            let x = k as f64 * 0.13 - 1.5;
            let y = k as f64 * 0.19 - 0.7;
            let z = 0.42 + (k % 5) as f64 * 0.3;
            let a = n.simplex3(x, y, z);
            let bx = n.simplex3(x + 5.0, y, z);
            let by = n.simplex3(x, y + 4.0, z);
            assert!((a - bx).abs() < 1e-5, "x wrap mismatch: {a} vs {bx}");
            assert!((a - by).abs() < 1e-5, "y wrap mismatch: {a} vs {by}");
        }
        let mut reg = Registry::new();
        crate::register(&mut reg);
        let env = Env { density: 1.0, extent: Rect::new(0.0, 0.0, 128.0, 128.0), seed: 5, ..Default::default() };
        let Value::Field(f) = reg
            .call(
                "noise",
                Target::None,
                vec![
                    ("scale".into(), Value::Float(32.0)),
                    ("kind".into(), Value::Str("simplex".into())),
                    ("z".into(), Value::Float(0.75)),
                    ("tile".into(), Value::Bool(true)),
                ],
                env,
            )
            .unwrap()
        else {
            panic!()
        };
        let err = crate::facts::seam_error_field(&f);
        assert!(err < 1.5, "3D simplex tile seam_error={err}");
        // Moving z changes the slice smoothly while staying seamless.
        let Value::Field(f2) = reg
            .call(
                "noise",
                Target::None,
                vec![
                    ("scale".into(), Value::Float(32.0)),
                    ("kind".into(), Value::Str("simplex".into())),
                    ("z".into(), Value::Float(1.25)),
                    ("tile".into(), Value::Bool(true)),
                ],
                env,
            )
            .unwrap()
        else {
            panic!()
        };
        assert!(f.data.iter().zip(&f2.data).any(|(a, b)| (a - b).abs() > 0.05));
    }

    /// The `noise` field over a 256-unit square at `density`, as numbers.
    fn noise_at(density: f64, style: &str, kind: &str) -> (Vec<f32>, usize) {
        let mut reg = Registry::new();
        crate::register(&mut reg);
        let env = Env { density, extent: Rect::new(0.0, 0.0, 256.0, 256.0), seed: 7, ..Default::default() };
        let args = vec![
            ("scale".into(), Value::Float(48.0)),
            ("octaves".into(), Value::Int(6)),
            ("style".into(), Value::Str(style.into())),
            ("kind".into(), Value::Str(kind.into())),
        ];
        let Value::Field(f) = reg.call("noise", Target::None, args, env).unwrap() else { panic!() };
        (f.data.clone(), f.width)
    }

    #[test]
    fn low_density_noise_matches_the_final_downsampled() {
        // A preview must look like the final averaged down to its pixels: the same mean
        // and about the same variance (dropped octaves are not renormalized).
        let mean_var = |f: &[f32]| {
            let m = f.iter().map(|&v| v as f64).sum::<f64>() / f.len() as f64;
            (m, f.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / f.len() as f64)
        };
        for (style, kind) in
            [("fbm", "gradient"), ("ridged", "gradient"), ("billow", "value"), ("turbulence", "simplex")]
        {
            let (fine, n) = noise_at(4.0, style, kind);
            for density in [1.0, 0.5, 0.25] {
                let k = (4.0 / density) as usize;
                let m = n / k;
                let mut down = vec![0.0f32; m * m];
                for (j, row) in down.chunks_exact_mut(m).enumerate() {
                    for (i, o) in row.iter_mut().enumerate() {
                        let mut acc = 0.0f64;
                        for b in 0..k {
                            for a in 0..k {
                                acc += fine[(j * k + b) * n + i * k + a] as f64;
                            }
                        }
                        *o = (acc / (k * k) as f64) as f32;
                    }
                }
                let (m_want, v_want) = mean_var(&down);
                let (m_got, v_got) = mean_var(&noise_at(density, style, kind).0);
                let sd = v_want.sqrt();
                assert!((m_got - m_want).abs() < 0.05 * sd, "{style} {kind} at {density}: mean {m_got} vs {m_want}");
                // Turbulence clamps its sum after folding, which no per-octave band
                // limit undoes: at a quarter of the density it keeps about 20% more
                // variance (it was 43% when the dropped octaves were renormalized).
                let tol = if style == "turbulence" { 0.25 } else { 0.07 };
                assert!((v_got / v_want - 1.0).abs() < tol, "{style} {kind} at {density}: var {v_got} vs {v_want}");
            }
        }
    }

    #[test]
    fn field_from_layer_works_on_target_layer() {
        let mut l = Layer::filled(16, 16, 1.0, Color::rgb(0.5, 0.5, 0.5));
        let mut reg = Registry::new();
        crate::register(&mut reg);
        let Value::Field(f) = reg.call("field_from_layer", Target::Layer(&mut l), vec![], Default::default()).unwrap()
        else {
            panic!()
        };
        assert_eq!((f.width, f.height), (16, 16));
        assert!(f.data[0] > 0.15 && f.data[0] < 0.3);
    }

    #[test]
    fn fast_row_lattice_matches_scalar() {
        let mut row = vec![0.0f32; 257];
        for noise in [Noise::new(13), Noise::tiled(13, 6, 4, 0)] {
            for kind in [NoiseKind::Gradient, NoiseKind::Value] {
                for style in [Style::Fbm, Style::Billow, Style::Turbulence, Style::Ridged] {
                    let fr = Fractal::new(noise, kind, style, 4.35, 0.55);
                    for (u0, du, v0, dv) in
                        [(-2.3, 0.031, 1.7, 0.0), (0.4, 0.023, -1.2, 0.017), (3.1, -0.019, 0.5, -0.027)]
                    {
                        fr.fill_row_lattice(&mut row, u0, du, v0, dv);
                        let mut cache = NoiseCache::default();
                        for (x, &got) in row.iter().enumerate() {
                            let want = fr.at_cached(u0 + x as f64 * du, v0 + x as f64 * dv, None, &mut cache);
                            assert!((got - want).abs() < 1e-5, "mismatch at x={x}: got={got}, want={want}");
                        }
                    }
                }
            }
        }
    }
}
