//! Patterned glass surfaces as height fields.
//!
//! Each surface is a repeating relief described in units of its `scale` (the reed
//! pitch, the dimple spacing, the block size), so its slopes, and therefore how
//! strongly it distorts, do not change with scale. `depth` sets how pronounced the
//! relief is, and `irregularity` warps the pattern the way hand-rolled glass is
//! never quite regular.

use crate::optics::smoothstep;
use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::rng::{hash2, unit_f32};
use doodla_core::{Field, Rect, par};

/// The patterned glasses.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Kind {
    /// Plain, flat glass (only the optics: tint, frost, reflections).
    Clear,
    /// Acid-etched or sandblasted: a fine matte texture that scatters light.
    Frosted,
    /// Parallel convex reeds (negative depth makes concave flutes).
    Reeded,
    /// A hexagonal array of shallow round dimples.
    Dimpled,
    /// Irregular soft dents, as if beaten with a hammer.
    Hammered,
    /// Small rounded bumps close together, like orange peel.
    Pebbled,
    /// Antique glass with a gentle wave and trapped air bubbles.
    Seeded,
    /// Glass bricks set in mortar, each face pillowed with a wavy pattern.
    Blocks,
    /// A row of prisms (a sawtooth): each strip shifts the view and splits color.
    Prism,
}

impl Kind {
    /// Names used by ops, in a stable order.
    pub const NAMES: [&'static str; 9] =
        ["clear", "frosted", "reeded", "dimpled", "hammered", "pebbled", "seeded", "blocks", "prism"];

    /// Looks up a surface by name.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "clear" => Self::Clear,
            "frosted" => Self::Frosted,
            "reeded" => Self::Reeded,
            "dimpled" => Self::Dimpled,
            "hammered" => Self::Hammered,
            "pebbled" => Self::Pebbled,
            "seeded" => Self::Seeded,
            "blocks" => Self::Blocks,
            "prism" => Self::Prism,
            _ => return None,
        })
    }

    /// The usual feature size in millimeters.
    pub fn default_scale_mm(self) -> f64 {
        match self {
            Kind::Clear => 10.0,
            Kind::Frosted => 0.6,
            Kind::Reeded => 9.0,
            Kind::Dimpled => 12.0,
            Kind::Hammered => 14.0,
            Kind::Pebbled => 3.5,
            Kind::Seeded => 7.0,
            Kind::Blocks => 64.0,
            Kind::Prism => 12.0,
        }
    }

    /// The usual relief depth.
    pub fn default_depth(self) -> f64 {
        match self {
            Kind::Frosted => 0.6,
            Kind::Reeded => 0.85,
            Kind::Dimpled => 0.6,
            Kind::Hammered => 0.45,
            Kind::Pebbled => 0.6,
            Kind::Seeded => 0.6,
            Kind::Blocks => 0.7,
            Kind::Prism => 0.5,
            Kind::Clear => 0.0,
        }
    }

    /// The usual frosting, in millimeters of scattering blur.
    pub fn default_frost_mm(self) -> f64 {
        match self {
            Kind::Frosted => 1.6,
            Kind::Pebbled => 0.25,
            Kind::Blocks => 0.4,
            _ => 0.0,
        }
    }
}

/// A patterned surface. Lengths are in document units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct SurfaceSpec {
    /// The pattern.
    pub kind: Kind,
    /// Feature size: reed pitch, dimple spacing, block size, and so on.
    pub scale: f64,
    /// Rotation of the pattern, radians (reeds run vertically at 0).
    pub angle: f64,
    /// How pronounced the relief is, 0..1 (negative inverts it).
    pub depth: f64,
    /// How far the pattern wanders from regular, 0..1.
    pub irregularity: f64,
    /// Seed for every random choice.
    pub seed: u64,
}

/// A surface rendered onto a grid.
pub struct SurfaceOut {
    /// Heights in document units.
    pub height: Field,
    /// Coverage of opaque parts (the mortar between glass blocks), when there are any.
    pub mortar: Option<Vec<f32>>,
}

/// Renders `spec` onto a `w x h` grid covering `extent`.
pub fn surface_height(spec: &SurfaceSpec, w: usize, h: usize, extent: Rect) -> SurfaceOut {
    let density = w as f64 / extent.w.max(1e-9);
    let scale = spec.scale.max(1e-6);
    let scale_px = scale * density;
    let (s, c) = spec.angle.sin_cos();
    let depth = spec.depth as f32;
    let irr = spec.irregularity.clamp(0.0, 2.0);
    let warp = Noise::new(spec.seed ^ 0x51ed_270b);
    let noise = Noise::new(spec.seed ^ 0x2545_f491);
    // Patterns finer than a few pixels fade out instead of aliasing.
    let fade = smoothstep(1.5, 4.0, scale_px as f32);
    let kind = spec.kind;
    let seed = spec.seed;
    let mut out = Field::new(w, h, extent);
    // Antialiasing width, in pattern units.
    let aa = (1.0 / scale_px) as f32;
    let fine_oct = octaves_for(scale_px, 4.0);
    // The warp is slow (a few pattern cells across), so it is evaluated on a coarse
    // grid of `STEP` pixels and interpolated.
    const STEP: usize = 8;
    let warped = irr > 0.0 && !matches!(kind, Kind::Clear | Kind::Frosted);
    let (gw, gh) = (w / STEP + 2, h / STEP + 2);
    let warp_grid: Vec<[f32; 2]> = if warped {
        par::map(gw * gh, |k| {
            let (gx, gy) = ((k % gw) * STEP, (k / gw) * STEP);
            let dx = extent.x + (gx as f64 + 0.5) / density;
            let dy = extent.y + (gy as f64 + 0.5) / density;
            let u = (dx * c + dy * s) / scale;
            let v = (-dx * s + dy * c) / scale;
            let k = 0.23;
            [
                (irr * 0.3) as f32 * warp.fbm2(NoiseKind::Simplex, u * k, v * k, 2.0, 0.5),
                (irr * 0.3) as f32 * warp.fbm2(NoiseKind::Simplex, u * k + 17.3, v * k - 9.1, 2.0, 0.5),
            ]
        })
    } else {
        Vec::new()
    };
    let coords = |x: usize, y: usize| -> (f64, f64) {
        let dx = extent.x + (x as f64 + 0.5) / density;
        let dy = extent.y + (y as f64 + 0.5) / density;
        let mut u = (dx * c + dy * s) / scale;
        let mut v = (-dx * s + dy * c) / scale;
        if warped {
            let (gx, gy) = (x / STEP, y / STEP);
            let (tx, ty) = ((x % STEP) as f32 / STEP as f32, (y % STEP) as f32 / STEP as f32);
            let at = |i: usize, j: usize| warp_grid[j * gw + i];
            let (a, b, cc, d) = (at(gx, gy), at(gx + 1, gy), at(gx, gy + 1), at(gx + 1, gy + 1));
            for k in 0..2 {
                let top = a[k] + (b[k] - a[k]) * tx;
                let bot = cc[k] + (d[k] - cc[k]) * tx;
                let wv = (top + (bot - top) * ty) as f64;
                if k == 0 {
                    u += wv;
                } else {
                    v += wv;
                }
            }
        }
        (u, v)
    };
    par::rows_mut(&mut out.data, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (u, v) = coords(x, y);
            let hgt = match kind {
                Kind::Clear => 0.0,
                Kind::Frosted => 0.18 * depth * noise.fbm2(NoiseKind::Simplex, u, v, fine_oct, 0.55),
                Kind::Reeded => reed(u, depth),
                Kind::Prism => {
                    let f = u.rem_euclid(1.0) as f32;
                    // Sawtooth with a narrow rounded return, so the steep face antialiases.
                    let ret = 0.06f32.max(aa * 1.5);
                    let ramp = if f < 1.0 - ret { f / (1.0 - ret) } else { (1.0 - f) / ret };
                    1.6 * depth * ramp
                }
                Kind::Dimpled => dimples(u, v, depth, seed, irr as f32),
                Kind::Hammered => depth * 0.9 * smooth_cells(u, v, seed, 0.9, 0.12),
                Kind::Pebbled => {
                    let d2 = smooth_cells(u, v, seed, 1.0, 0.08);
                    let n = noise.fbm2(NoiseKind::Simplex, u * 2.7, v * 2.7, (fine_oct - 1.0).max(1.0), 0.5);
                    depth * (-0.9 * d2 + 0.05 * n)
                }
                Kind::Seeded => seeded(u, v, depth, seed, &noise),
                Kind::Blocks => blocks(u, v, depth, aa).0,
            };
            *o = hgt * fade * scale as f32;
        }
    });
    let mortar = (kind == Kind::Blocks).then(|| {
        let mut m = vec![0.0f32; w * h];
        par::rows_mut(&mut m, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let (u, v) = coords(x, y);
                *o = blocks(u, v, depth, aa).1;
            }
        });
        m
    });
    SurfaceOut { height: out, mortar }
}

/// One reed: an arc of a circle across the pitch, meeting the next in a sharp
/// valley. `depth` 1 is a half cylinder; negative makes concave flutes.
#[inline]
fn reed(u: f64, depth: f32) -> f32 {
    let f = (u.rem_euclid(1.0) - 0.5) as f32;
    let sag = (0.5 * depth.abs()).clamp(0.01, 0.5);
    let r = (0.25 + sag * sag) / (2.0 * sag);
    let h = (r * r - f * f).max(0.0).sqrt() - (r - sag);
    h * depth.signum()
}

/// A hexagonal array of round dimples (concave), radius just under half the spacing.
fn dimples(u: f64, v: f64, depth: f32, seed: u64, irr: f32) -> f32 {
    const ROW: f64 = 0.866_025_403_784_438_6;
    let j0 = (v / ROW).floor() as i64;
    let mut best = f32::MAX;
    for j in j0 - 1..=j0 + 1 {
        let shift = if j.rem_euclid(2) == 1 { 0.5 } else { 0.0 };
        let i0 = (u - shift).round() as i64;
        for i in i0 - 1..=i0 + 1 {
            let hsh = hash2(seed, i, j);
            let jx = (unit_f32(hsh) - 0.5) * 0.25 * irr;
            let jy = (unit_f32(hsh.rotate_left(21)) - 0.5) * 0.25 * irr;
            let px = i as f64 + shift + jx as f64;
            let py = j as f64 * ROW + jy as f64;
            let d = (((u - px).powi(2) + (v - py).powi(2)) as f32).sqrt();
            best = best.min(d);
        }
    }
    // Bowls a little wider than half the spacing overlap, meeting in soft creases.
    let rho = (best / 0.58).min(1.0);
    let bowl = 1.0 - rho * rho;
    -depth * 0.3 * bowl * bowl.sqrt()
}

/// Smoothed squared distance to the nearest of a set of jittered cell points:
/// round-bottomed bowls whose shared rims are softened (smooth minimum of width `k`).
fn smooth_cells(u: f64, v: f64, seed: u64, jitter: f32, k: f32) -> f32 {
    let (i0, j0) = (u.floor() as i64, v.floor() as i64);
    let (fu, fv) = ((u - i0 as f64) as f32, (v - j0 as f64) as f32);
    let mut d2s = [0.0f32; 9];
    let mut m = f32::MAX;
    let mut n = 0;
    for dj in -1..=1i64 {
        for di in -1..=1i64 {
            let hsh = hash2(seed, i0 + di, j0 + dj);
            let px = di as f32 + 0.5 + (unit_f32(hsh) - 0.5) * jitter;
            let py = dj as f32 + 0.5 + (unit_f32(hsh.rotate_left(24)) - 0.5) * jitter;
            let d2 = (px - fu).powi(2) + (py - fv).powi(2);
            d2s[n] = d2;
            m = m.min(d2);
            n += 1;
        }
    }
    let mut sum = 0.0;
    for d in d2s {
        sum += (-(d - m) / k).exp();
    }
    m - k * sum.ln()
}

/// Antique glass: a slow wave, with air bubbles of many sizes, stretched along the
/// pattern direction the way bubbles are drawn out when the glass is rolled.
fn seeded(u: f64, v: f64, depth: f32, seed: u64, noise: &Noise) -> f32 {
    let wave = noise.fbm2(NoiseKind::Simplex, u * 0.15, v * 0.15, 2.0, 0.5) * 0.09;
    let (i0, j0) = (u.floor() as i64, v.floor() as i64);
    let mut bub = 0.0f32;
    for dj in -1..=1i64 {
        for di in -1..=1i64 {
            let hsh = hash2(seed ^ 0xb0bb1e, i0 + di, j0 + dj);
            if unit_f32(hsh.rotate_left(7)) > 0.62 {
                continue;
            }
            let px = (i0 + di) as f64 + unit_f32(hsh) as f64;
            let py = (j0 + dj) as f64 + unit_f32(hsh.rotate_left(24)) as f64;
            let sz = unit_f32(hsh.rotate_left(40));
            let r = 0.03 + 0.19 * sz * sz * sz;
            let stretch = 1.0 + 1.6 * unit_f32(hsh.rotate_left(52));
            let ax = ((u - px) as f32) / r;
            let ay = ((v - py) as f32) / (r * stretch);
            let rho2 = ax * ax + ay * ay;
            if rho2 < 1.0 {
                // A bubble is a sphere of air: a hollow, diverging lens.
                bub = bub.min(-0.5 * r * (1.0 - rho2).sqrt());
            }
        }
    }
    depth * (wave + 1.1 * bub)
}

/// Glass blocks: unit squares in mortar, faces pillowed at the edges and rippled
/// with waves across the middle. Returns the height and the mortar coverage.
fn blocks(u: f64, v: f64, depth: f32, aa: f32) -> (f32, f32) {
    let fu = u.rem_euclid(1.0) as f32;
    let fv = v.rem_euclid(1.0) as f32;
    let joint = 0.03;
    let e = (fu - joint).min(1.0 - joint - fu).min(fv - joint).min(1.0 - joint - fv);
    let mortar = 1.0 - smoothstep(-aa, aa, e);
    let rim = 0.14;
    let t = (e / rim).clamp(0.0, 1.0);
    // Quarter round shoulder up to the face.
    let shoulder = (1.0 - (1.0 - t) * (1.0 - t)).max(0.0).sqrt();
    let cu = fu - 0.5;
    let cv = fv - 0.5;
    let r = (cu * cu + cv * cv).sqrt();
    let waves = (std::f32::consts::TAU * (3.2 * fv + 0.22 * (std::f32::consts::TAU * 1.1 * fu).sin())).sin();
    let face = 0.05 * waves - 0.12 * r * r;
    (depth * (0.16 * shoulder + shoulder * face), mortar)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_surface_renders_and_is_deterministic() {
        for name in Kind::NAMES {
            let kind = Kind::from_name(name).unwrap();
            let spec =
                SurfaceSpec { kind, scale: 10.0, angle: 0.3, depth: kind.default_depth(), irregularity: 0.3, seed: 4 };
            let a = surface_height(&spec, 48, 32, Rect::new(0.0, 0.0, 48.0, 32.0));
            let b =
                doodla_core::par::with_threads(1, || surface_height(&spec, 48, 32, Rect::new(0.0, 0.0, 48.0, 32.0)));
            assert_eq!(a.height.data, b.height.data, "{name}");
            assert!(a.height.data.iter().all(|v| v.is_finite()), "{name}");
            if kind != Kind::Clear {
                let (lo, hi) = a.height.min_max();
                assert!(hi - lo > 0.05, "{name} is flat: {lo} {hi}");
            }
        }
    }

    #[test]
    fn reeds_peak_in_the_middle() {
        assert!(reed(0.5, 1.0) > reed(0.1, 1.0));
        assert!(reed(0.0, 1.0).abs() < 1e-3);
        assert!((reed(0.5, 1.0) - 0.5).abs() < 1e-3);
        assert!(reed(0.5, -1.0) < 0.0);
    }
}
