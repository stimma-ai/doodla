//! Field generators: noise, cells, ramps, patterns, and fields read from a layer.
//!
//! Every generator fills the canvas grid (`ctx.new_field()`), works in document units,
//! and band-limits its detail to the pixel size so a preview and a final match.

use crate::util::{field_value, smoothstep};
use doodla_core::noise::{Noise, NoiseKind, octaves_for};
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

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

/// 2D gradient or value noise of `n` at `(x, y)`, matching `Noise::gradient2` and
/// `Noise::value2` exactly, with the cell's corners cached.
#[inline]
fn lattice2(n: &Noise, value: bool, x: f64, y: f64, cache: &mut Corners) -> f32 {
    let (fi, fj) = (x.floor(), y.floor());
    let (i, j) = (fi as i64, fj as i64);
    let (fx, fy) = ((x - fi) as f32, (y - fj) as f32);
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
        let mut f = Self { base, kind, style, octaves, gain, xf: octave_frames(base.seed, tiled), octs: [base; 17] };
        for o in 0..17 {
            f.octs[o] = f.octave(o as u32);
        }
        f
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
        let (mut sum, mut norm, mut amp, mut freq) = (0.0f32, 0.0f32, 1.0f32, 1.0f64);
        for o in 0..=full {
            let w = if o < full { 1.0 } else { frac };
            if w <= 0.0 {
                break;
            }
            let k = (o as usize).min(16);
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
            sum += w * amp * v;
            norm += w * amp;
            amp *= self.gain;
            freq *= 2.0;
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
    let octaves = octaves_for(p.len("scale"), p.i("octaves") as f32);
    let seed = p.seed("seed");
    let stretch = p.f("stretch");
    let angle = p.angle("angle");
    let warp = p.f("warp") / scale; // in cells
    let z = p.is_set("z").then(|| p.f("z"));
    let tile = p.b("tile");
    // Map document position to cell coordinates: an affine (a, b, c, d) on the offset
    // from the canvas origin.
    let (mut cx, mut cy) = (ext.w / scale, ext.h / scale);
    let (m, noise) = if tile {
        let along_x = angle.cos().abs() >= angle.sin().abs();
        let (sx, sy) = if along_x { (stretch, 1.0) } else { (1.0, stretch) };
        cx = (cx / sx).round().max(1.0);
        cy = (cy / sy).round().max(1.0);
        ([cx / ext.w, 0.0, 0.0, cy / ext.h], Noise::tiled(seed, cx as i64, cy as i64, 0))
    } else {
        let (s, c) = angle.sin_cos();
        // Rotate into the feature frame, shrink the along-axis frequency by stretch.
        ([c / (scale * stretch), s / (scale * stretch), -s / scale, c / scale], Noise::new(seed))
    };
    let main = Fractal::new(noise, kind, style, octaves, gain);
    let warper = |k: u64| {
        Fractal::new(
            Noise { seed: mix64(seed ^ k), period: noise.period },
            NoiseKind::Gradient,
            Style::Fbm,
            octaves.min(4.0),
            0.5,
        )
    };
    let (wx, wy) = (warper(0x51), warper(0x52));
    let (w, h) = (field.width, field.height);
    let (dw, dh) = (ext.w / w as f64, ext.h / h as f64);
    // Sample at document positions so a region of the canvas matches the same area of
    // the whole. Tiled noise repeats over this field's own extent.
    let (x0, y0) = if tile { (0.0, 0.0) } else { (ext.x, ext.y) };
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

fn cells_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut field = ctx.new_field();
    let ext = field.extent;
    let scale = p.f("scale");
    let measure = p.s("measure").to_string();
    let (mut cx, mut cy) = (ext.w / scale, ext.h / scale);
    let tile = p.b("tile");
    if tile {
        cx = cx.round().max(1.0);
        cy = cy.round().max(1.0);
    }
    let pts = CellPoints {
        seed: p.seed("seed"),
        period: if tile { (cx as i64, cy as i64) } else { (0, 0) },
        jitter: p.f("jitter"),
    };
    let (w, h) = (field.width, field.height);
    let (sx, sy) = (cx / w as f64, cy / h as f64);
    // Document positions in cells (see noise); tiled cells repeat over the extent.
    let (u0, v0) = if tile { (0.0, 0.0) } else { (ext.x / scale, ext.y / scale) };
    // Antialiasing width for the sharp measures, in cells (one pixel).
    let px_cells = sx.max(sy) as f32;
    doodla_core::par::rows_mut(&mut field.data, w, |y, row| {
        let v = v0 + (y as f64 + 0.5) * sy;
        let j = v.floor() as i64;
        // The 5 x 5 block of feature points around this row's cells, refreshed per cell.
        let mut cached_i = i64::MIN;
        let mut block = [[0.0f64; 2]; 25];
        for (x, out) in row.iter_mut().enumerate() {
            let u = u0 + (x as f64 + 0.5) * sx;
            let i = u.floor() as i64;
            if i != cached_i {
                for dj in 0..5 {
                    for di in 0..5 {
                        block[dj * 5 + di] = pts.point(i + di as i64 - 2, j + dj as i64 - 2);
                    }
                }
                cached_i = i;
            }
            // Nearest and second-nearest.
            let (mut d1, mut k1) = (f64::MAX, 12usize);
            for (k, q) in block.iter().enumerate() {
                let d = (q[0] - u).powi(2) + (q[1] - v).powi(2);
                if d < d1 {
                    d1 = d;
                    k1 = k;
                }
            }
            *out = match measure.as_str() {
                "center" => ((d1.sqrt() / 0.75) as f32).min(1.0),
                "id" => pts.id(i + (k1 % 5) as i64 - 2, j + (k1 / 5) as i64 - 2),
                "crackle" | "edge" => {
                    // Exact distance to the cell border: nearest bisector with any other point.
                    let a = block[k1];
                    let mut e = f64::MAX;
                    for (k, b) in block.iter().enumerate() {
                        if k == k1 {
                            continue;
                        }
                        let (nx, ny) = (b[0] - a[0], b[1] - a[1]);
                        let len = (nx * nx + ny * ny).sqrt();
                        if len < 1e-12 {
                            continue;
                        }
                        let (mx, my) = ((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5);
                        e = e.min(((mx - u) * nx + (my - v) * ny) / len);
                    }
                    if measure == "crackle" {
                        // Thin seams of even width, antialiased to the pixel.
                        smoothstep(0.0, 0.05 + px_cells, e as f32)
                    } else {
                        ((e * 2.0) as f32).clamp(0.0, 1.0)
                    }
                }
                _ => 0.0,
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
    let cxd = if p.is_set("x") { p.f("x") } else { ext.x + ext.w / 2.0 };
    let cyd = if p.is_set("y") { p.f("y") } else { ext.y + ext.h / 2.0 };
    let angle = p.angle("angle");
    let (sa, ca) = angle.sin_cos();
    let kind = p.s("kind").to_string();
    let corners = [(ext.x, ext.y), (ext.x + ext.w, ext.y), (ext.x, ext.y + ext.h), (ext.x + ext.w, ext.y + ext.h)];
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
    let ox = if p.is_set("x") { p.f("x") } else { ext.x + ext.w / 2.0 };
    let oy = if p.is_set("y") { p.f("y") } else { ext.y + ext.h / 2.0 };
    let (sa, ca) = p.angle("angle").sin_cos();
    let amp = p.f("amplitude") * sp;
    let wl = if p.is_set("wavelength") { p.f("wavelength") } else { 4.0 * sp };
    let arms = p.i("arms") as f64;
    // Edge width: one pixel at least, more with softness.
    let aa = (1.0 / ctx.density).max(p.f("softness"));
    let (w, h) = (field.width, field.height);
    // Distance from v to the nearest multiple of sp.
    let lattice = move |v: f64| ((v / sp + 0.5).rem_euclid(1.0) - 0.5).abs() * sp;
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
            *out = (0.5 - sd / aa).clamp(0.0, 1.0) as f32;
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
        ParamSpec::layer("layer").required().doc("The layer to read."),
        ParamSpec::choice("channel", &["luminance", "lightness", "alpha", "red", "green", "blue"], "luminance").doc(
            "luminance (physical brightness), lightness (perceived, even steps), alpha, or one color channel. Transparent areas read as 0.",
        ),
    ],
    run: field_from_layer_op,
};

fn field_from_layer_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let layer = p.layer("layer").ok_or_else(|| Error::type_("field_from_layer needs layer="))?;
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
                        let lin = |v: f32| doodla_core::color::srgb_to_linear((v / a).clamp(0.0, 1.0));
                        doodla_core::color::linear_to_oklab(lin(px[0]), lin(px[1]), lin(px[2])).l * a
                    }
                }
                _ => {
                    if a <= 1e-6 {
                        0.0
                    } else {
                        crate::facts::relative_luminance([px[0] / a, px[1] / a, px[2] / a]) as f32 * a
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
}
