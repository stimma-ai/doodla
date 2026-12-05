//! Field generators: noise, cells, ramps, patterns, and fields read from a layer.
//!
//! Every generator fills the canvas grid (`ctx.new_field()`), works in document units,
//! and band-limits its detail to the pixel size so a preview and a final match.

use crate::util::{field_value, smoothstep};
use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, hash3, mix64, unit_f32};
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

// TODO(consolidate): move tiled 3D simplex into doodla_core::noise::Noise::simplex3.
const GRAD3: [[f32; 3]; 16] = [
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [1.0, -1.0, 0.0],
    [-1.0, -1.0, 0.0],
    [1.0, 0.0, 1.0],
    [-1.0, 0.0, 1.0],
    [1.0, 0.0, -1.0],
    [-1.0, 0.0, -1.0],
    [0.0, 1.0, 1.0],
    [0.0, -1.0, 1.0],
    [0.0, 1.0, -1.0],
    [0.0, -1.0, -1.0],
    [1.0, 1.0, 0.0],
    [-1.0, 1.0, 0.0],
    [0.0, -1.0, 1.0],
    [0.0, -1.0, -1.0],
];

/// 3D simplex noise that tiles seamlessly in x and y over `n.period[0]` and `n.period[1]`.
///
/// In unskewed 3D simplex space `U(a) = a - (a1+a2+a3)/6 * (1,1,1)`, the lattice vectors
/// `p = (1, -1, 0)` (length sqrt(2)) and `q = (1, 1, -2)` (length sqrt(6)) are orthogonal
/// to each other and to `(1, 1, 1)` (the z axis). Scaling x onto whole steps of `p` and y
/// onto whole steps of `q`, then reducing lattice corners modulo `m*p` and `ny*q`, gives
/// exact x/y periodicity while remaining isotropic in all three axes.
// TODO(consolidate): move into doodla_core::noise::Noise::simplex3.
fn simplex3_tiled(n: &Noise, x: f64, y: f64, z: f64) -> f32 {
    const F3: f64 = 1.0 / 3.0;
    const G3: f32 = 1.0 / 6.0;
    const SQRT2: f64 = std::f64::consts::SQRT_2;
    const SQRT6: f64 = 2.449_489_742_783_178;
    const INV_SQRT2: f64 = std::f64::consts::FRAC_1_SQRT_2;
    const INV_SQRT6: f64 = 0.408_248_290_463_863_1;
    const INV_SQRT3: f64 = 0.577_350_269_189_625_7;

    let (px, py) = (n.period[0], n.period[1]);
    let m = ((px as f64) / SQRT2).round().max(1.0);
    let ny = ((py as f64) / SQRT6).round().max(1.0);
    let u = x * (m * SQRT2 / px as f64);
    let v = y * (ny * SQRT6 / py as f64);
    let w = z;

    let rx = u * INV_SQRT2 + v * INV_SQRT6 + w * INV_SQRT3;
    let ry = -u * INV_SQRT2 + v * INV_SQRT6 + w * INV_SQRT3;
    let rz = -2.0 * v * INV_SQRT6 + w * INV_SQRT3;

    let s = (rx + ry + rz) * F3;
    let (i, j, k) = ((rx + s).floor(), (ry + s).floor(), (rz + s).floor());
    let t = (i + j + k) * G3 as f64;
    let x0 = (rx - (i - t)) as f32;
    let y0 = (ry - (j - t)) as f32;
    let z0 = (rz - (k - t)) as f32;
    let (o1, o2) = if x0 >= y0 {
        if y0 >= z0 {
            ([1, 0, 0], [1, 1, 0])
        } else if x0 >= z0 {
            ([1, 0, 0], [1, 0, 1])
        } else {
            ([0, 0, 1], [1, 0, 1])
        }
    } else if y0 < z0 {
        ([0, 0, 1], [0, 1, 1])
    } else if x0 < z0 {
        ([0, 1, 0], [0, 1, 1])
    } else {
        ([0, 1, 0], [1, 1, 0])
    };
    let (i, j, k) = (i as i64, j as i64, k as i64);
    let (mi, nyi) = (m as i64, ny as i64);
    let key = |a: i64, b: i64, c: i64| {
        let d = c.div_euclid(2 * nyi);
        let (a1, b1, c1) = (a + nyi * d, b + nyi * d, c - 2 * nyi * d);
        let q = a1.div_euclid(mi);
        hash3(n.seed, a1 - mi * q, b1 + mi * q, c1)
    };
    let corner = |o: [i64; 3], g: f32| {
        let dx = x0 - o[0] as f32 + g;
        let dy = y0 - o[1] as f32 + g;
        let dz = z0 - o[2] as f32 + g;
        let t = 0.6 - dx * dx - dy * dy - dz * dz;
        if t <= 0.0 {
            return 0.0;
        }
        let gr = GRAD3[(key(i + o[0], j + o[1], k + o[2]) >> 60) as usize];
        let t2 = t * t;
        t2 * t2 * (gr[0] * dx + gr[1] * dy + gr[2] * dz)
    };
    let val = corner([0, 0, 0], 0.0) + corner(o1, G3) + corner(o2, 2.0 * G3) + corner([1, 1, 1], 3.0 * G3);
    val * 32.0
}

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
                (Some(z), NoiseKind::Simplex) if n.period[0] > 0 && n.period[1] > 0 => {
                    simplex3_tiled(n, px, py, z * freq)
                }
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
        let j = v.floor() as i64;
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
            let i = u.floor() as i64;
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
        .or_else(|| ctx.target.as_deref())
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
                        let lin = |v: f32| doodla_core::color::srgb_to_linear_fast((v * inv_a).clamp(0.0, 1.0));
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
    fn tiled_3d_simplex_repeats_exactly_and_is_seamless() {
        let n = Noise::tiled(11, 5, 4, 0);
        for k in 0..50 {
            let x = k as f64 * 0.13 - 1.5;
            let y = k as f64 * 0.19 - 0.7;
            let z = 0.42 + (k % 5) as f64 * 0.3;
            let a = simplex3_tiled(&n, x, y, z);
            let bx = simplex3_tiled(&n, x + 5.0, y, z);
            let by = simplex3_tiled(&n, x, y + 4.0, z);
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
}
