//! Patterned glass surfaces as height fields.
//!
//! Each surface is a repeating relief described in units of its `scale` (the reed
//! pitch, the dimple spacing, the block size), so its slopes, and therefore how
//! strongly it distorts, do not change with scale. `depth` sets how pronounced the
//! relief is, and `irregularity` warps the pattern the way hand-rolled glass is
//! never quite regular.

use crate::optics::smoothstep;
use doodla_core::noise::{Noise, NoiseKind};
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
            Kind::Reeded => 0.62,
            Kind::Dimpled => 0.40,
            Kind::Hammered => 0.34,
            Kind::Pebbled => 0.32,
            Kind::Seeded => 0.55,
            Kind::Blocks => 0.7,
            Kind::Prism => 0.45,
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
    // The warp is slow (a few pattern cells across), so it is evaluated on a coarse
    // grid of `STEP` pixels and interpolated.
    const STEP: usize = 8;
    const INV_STEP: f32 = 1.0 / STEP as f32;
    let warped = irr > 0.0 && !matches!(kind, Kind::Clear | Kind::Frosted);
    // The lattice sits on document pixels, so a region samples the same nodes; `(sx, sy)`
    // is the grid's first pixel within its cell.
    let (ox, oy) = ((extent.x * density).round() as i64, (extent.y * density).round() as i64);
    let (i0, j0) = (ox.div_euclid(STEP as i64), oy.div_euclid(STEP as i64));
    let (sx, sy) = ((ox - i0 * STEP as i64) as usize, (oy - j0 * STEP as i64) as usize);
    let (gw, gh) = ((sx + w) / STEP + 2, (sy + h) / STEP + 2);
    let inv_d_scale = 1.0 / (density * scale);
    let du_x = c * inv_d_scale;
    let dv_x = -s * inv_d_scale;
    let du_y = s * inv_d_scale;
    let dv_y = c * inv_d_scale;
    let u_origin = (extent.x * c + extent.y * s) / scale + 0.5 * (du_x + du_y);
    let v_origin = (-extent.x * s + extent.y * c) / scale + 0.5 * (dv_x + dv_y);

    let needs_v_warp = !matches!(kind, Kind::Reeded | Kind::Prism);
    let warp_grid: Vec<[f32; 2]> = if warped {
        par::map(gw * gh, |k| {
            // The node's position relative to the grid's first pixel.
            let gx = ((k % gw) * STEP) as f64 - sx as f64;
            let gy = ((k / gw) * STEP) as f64 - sy as f64;
            let u = u_origin + gx * du_x + gy * du_y;
            let v = v_origin + gx * dv_x + gy * dv_y;
            let wf = 0.23;
            let amp = (irr * 0.3) as f32;
            let wu = amp * warp.fbm2(NoiseKind::Simplex, u * wf, v * wf, 2.0, 0.5);
            let wv = if needs_v_warp {
                amp * warp.fbm2(NoiseKind::Simplex, u * wf + 17.3, v * wf - 9.1, 2.0, 0.5)
            } else {
                0.0
            };
            [wu, wv]
        })
    } else {
        Vec::new()
    };

    // Frosting is noise, band-limited by its own octaves rather than faded.
    let height_scale = if kind == Kind::Frosted { 1.0 } else { fade } * scale as f32;

    if kind == Kind::Clear {
        return SurfaceOut { height: out, mortar: None };
    }

    // Specialized fast path for Reeded: hoists arc constants out of the pixel loop
    // and skips unused v-coordinates and per-pixel kind dispatch.
    if kind == Kind::Reeded {
        if depth.abs() < 1e-7 {
            return SurfaceOut { height: out, mortar: None };
        }
        let sag = (0.5 * depth.abs()).clamp(0.01, 0.5);
        let r = (0.25 + sag * sag) / (2.0 * sag);
        let r2 = r * r;
        let r_sub_sag = r - sag;
        let sign_scale = depth.signum() * height_scale;
        let e = 0.045f32.max((1.15 * aa).min(0.22));
        let inv_e = 1.0 / e;
        par::rows_mut(&mut out.data, w, |y, row| {
            let u0 = u_origin + y as f64 * du_y;
            if !warped {
                for (x, o) in row.iter_mut().enumerate() {
                    let u = u0 + x as f64 * du_x;
                    let mut af = ((u - u.floor()) as f32 - 0.5).abs();
                    let t = 0.5 - af;
                    if t < e {
                        let q = t.max(0.0) * inv_e;
                        af = 0.5 - e * q * q * (2.0 - q);
                    }
                    *o = ((r2 - af * af).max(0.0).sqrt() - r_sub_sag) * sign_scale;
                }
            } else {
                let (gy, ty) = ((y + sy) / STEP, ((y + sy) % STEP) as f32 * INV_STEP);
                let ity = 1.0 - ty;
                let wr0 = &warp_grid[gy * gw..(gy + 1) * gw];
                let wr1 = &warp_grid[(gy + 1) * gw..(gy + 2) * gw];
                let mut x = 0;
                while x < w {
                    let gx = (x + sx) / STEP;
                    let x1 = ((gx + 1) * STEP - sx).min(w);
                    let w_left = wr0[gx][0] * ity + wr1[gx][0] * ty;
                    let w_right = wr0[gx + 1][0] * ity + wr1[gx + 1][0] * ty;
                    let dw = (w_right - w_left) * INV_STEP;
                    let mut wu = w_left + dw * ((x + sx) % STEP) as f32;
                    for (xi, o) in row[x..x1].iter_mut().enumerate() {
                        let u = u0 + (x + xi) as f64 * du_x + wu as f64;
                        let mut af = ((u - u.floor()) as f32 - 0.5).abs();
                        let t = 0.5 - af;
                        if t < e {
                            let q = t.max(0.0) * inv_e;
                            af = 0.5 - e * q * q * (2.0 - q);
                        }
                        *o = ((r2 - af * af).max(0.0).sqrt() - r_sub_sag) * sign_scale;
                        wu += dw;
                    }
                    x = x1;
                }
            }
        });
        return SurfaceOut { height: out, mortar: None };
    }

    // Blocks computes height and mortar coverage together in a single pass.
    if kind == Kind::Blocks {
        let mut mortar = vec![0.0f32; w * h];
        let rows: Vec<(Vec<f32>, Vec<f32>)> = par::map(h, |y| {
            let mut hrow = vec![0.0f32; w];
            let mut mrow = vec![0.0f32; w];
            let u0 = u_origin + y as f64 * du_y;
            let v0 = v_origin + y as f64 * dv_y;
            let (gy, ty) = ((y + sy) / STEP, ((y + sy) % STEP) as f32 * INV_STEP);
            let (wr0, wr1) = if warped {
                (&warp_grid[gy * gw..(gy + 1) * gw], &warp_grid[(gy + 1) * gw..(gy + 2) * gw])
            } else {
                (&[][..], &[][..])
            };
            for x in 0..w {
                let mut u = u0 + x as f64 * du_x;
                let mut v = v0 + x as f64 * dv_x;
                if warped {
                    let gx = (x + sx) / STEP;
                    let tx = ((x + sx) % STEP) as f32 * INV_STEP;
                    let (a, b, cc, d) = (wr0[gx], wr0[gx + 1], wr1[gx], wr1[gx + 1]);
                    let wu = (a[0] + (b[0] - a[0]) * tx) * (1.0 - ty) + (cc[0] + (d[0] - cc[0]) * tx) * ty;
                    let wv = (a[1] + (b[1] - a[1]) * tx) * (1.0 - ty) + (cc[1] + (d[1] - cc[1]) * tx) * ty;
                    u += wu as f64;
                    v += wv as f64;
                }
                let (bh, bm) = blocks(u, v, depth, aa);
                hrow[x] = bh * height_scale;
                mrow[x] = bm;
            }
            (hrow, mrow)
        });
        for (y, (hr, mr)) in rows.into_iter().enumerate() {
            out.data[y * w..(y + 1) * w].copy_from_slice(&hr);
            mortar[y * w..(y + 1) * w].copy_from_slice(&mr);
        }
        return SurfaceOut { height: out, mortar: Some(mortar) };
    }

    par::rows_mut(&mut out.data, w, |y, row| {
        let u0 = u_origin + y as f64 * du_y;
        let v0 = v_origin + y as f64 * dv_y;
        let (gy, ty) = ((y + sy) / STEP, ((y + sy) % STEP) as f32 * INV_STEP);
        let (wr0, wr1) = if warped {
            (&warp_grid[gy * gw..(gy + 1) * gw], &warp_grid[(gy + 1) * gw..(gy + 2) * gw])
        } else {
            (&[][..], &[][..])
        };
        for (x, o) in row.iter_mut().enumerate() {
            let mut u = u0 + x as f64 * du_x;
            let mut v = v0 + x as f64 * dv_x;
            if warped {
                let gx = (x + sx) / STEP;
                let tx = ((x + sx) % STEP) as f32 * INV_STEP;
                let (a, b, cc, d) = (wr0[gx], wr0[gx + 1], wr1[gx], wr1[gx + 1]);
                let wu = (a[0] + (b[0] - a[0]) * tx) * (1.0 - ty) + (cc[0] + (d[0] - cc[0]) * tx) * ty;
                let wv = (a[1] + (b[1] - a[1]) * tx) * (1.0 - ty) + (cc[1] + (d[1] - cc[1]) * tx) * ty;
                u += wu as f64;
                v += wv as f64;
            }
            let hgt = match kind {
                Kind::Clear | Kind::Reeded | Kind::Blocks => unreachable!(),
                Kind::Frosted => 0.18 * depth * noise.fbm2_px(NoiseKind::Simplex, u, v, 4.0, scale_px, 0.55),
                Kind::Prism => {
                    let f = u.rem_euclid(1.0) as f32;
                    // Sawtooth with a narrow rounded return, so the steep face antialiases.
                    let ret = 0.08f32.max(aa * 1.5);
                    let ramp = if f < 1.0 - ret { f / (1.0 - ret) } else { (1.0 - f) / ret };
                    1.4 * depth * ramp
                }
                Kind::Dimpled => dimples(u, v, depth, seed, irr as f32),
                Kind::Hammered => depth * 0.85 * smooth_cells(u, v, seed, 0.9, 0.28),
                Kind::Pebbled => {
                    let d2 = smooth_cells(u, v, seed, 1.0, 0.20);
                    let n = noise.fbm2_px(NoiseKind::Simplex, u * 2.7, v * 2.7, 3.0, scale_px / 2.7, 0.5);
                    depth * (-0.80 * d2 + 0.03 * n)
                }
                Kind::Seeded => seeded(u, v, depth, seed, &noise, aa),
            };
            *o = hgt * height_scale;
        }
    });
    SurfaceOut { height: out, mortar: None }
}

/// One reed: an arc of a circle across the pitch, meeting the next in a softly
/// filleted valley. `depth` 1 is a half cylinder; negative makes concave flutes.
#[cfg(test)]
#[inline]
fn reed(u: f64, depth: f32) -> f32 {
    let mut af = (u.rem_euclid(1.0) - 0.5).abs() as f32;
    let t = (0.5 - af).max(0.0);
    const E: f32 = 0.045;
    if t < E {
        let q = t * (1.0 / E);
        af = 0.5 - E * q * q * (2.0 - q);
    }
    let sag = (0.5 * depth.abs()).clamp(0.01, 0.5);
    let r = (0.25 + sag * sag) / (2.0 * sag);
    let h = (r * r - af * af).max(0.0).sqrt() - (r - sag);
    h * depth.signum()
}

/// A hexagonal array of smooth round dimples (concave lenses) that blend gently
/// into the flat glass between them without harsh graphic ridges.
fn dimples(u: f64, v: f64, depth: f32, seed: u64, irr: f32) -> f32 {
    const ROW: f64 = 0.866_025_403_784_438_6;
    let j0 = (v / ROW).floor() as i64;
    let mut best2 = f32::MAX;
    for j in j0 - 1..=j0 + 1 {
        let shift = if j.rem_euclid(2) == 1 { 0.5 } else { 0.0 };
        let i0 = (u - shift).round() as i64;
        for i in i0 - 1..=i0 + 1 {
            let hsh = hash2(seed, i, j);
            let jx = (unit_f32(hsh) - 0.5) * 0.25 * irr;
            let jy = (unit_f32(hsh.rotate_left(21)) - 0.5) * 0.25 * irr;
            let dx = (u - (i as f64 + shift + jx as f64)) as f32;
            let dy = (v - (j as f64 * ROW + jy as f64)) as f32;
            best2 = best2.min(dx * dx + dy * dy);
        }
    }
    // Smooth C2 bowl profile: zero slope at center AND zero slope at the outer rim,
    // so each dimple reads as a continuous soft lens instead of a ringed blob.
    let rho2 = (best2 / (0.56 * 0.56)).min(1.0);
    let bowl = 1.0 - rho2;
    -depth * 0.28 * bowl * bowl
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
    let inv_k = -1.0 / k;
    let mut sum = 0.0;
    for d in d2s {
        sum += ((d - m) * inv_k).exp();
    }
    m - k * sum.ln()
}

/// Antique glass: a slow wave, with air bubbles of many sizes, stretched along the
/// pattern direction the way bubbles are drawn out when the glass is rolled.
fn seeded(u: f64, v: f64, depth: f32, seed: u64, noise: &Noise, aa: f32) -> f32 {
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
                // A bubble is a sphere of air: a hollow, diverging lens with a smooth
                // pixel-scale rim foot so the vertical sphere edge never aliases.
                let rho = rho2.sqrt();
                let foot_w = (1.25 * aa / r).min(0.45);
                let foot = if foot_w > 1e-4 {
                    let t = ((1.0 - rho) / foot_w).clamp(0.0, 1.0);
                    t * t * (3.0 - 2.0 * t)
                } else {
                    1.0
                };
                bub = bub.min(-0.5 * r * (1.0 - rho2).sqrt() * foot);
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
