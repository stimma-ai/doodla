//! Water on a window: drops of many sizes, condensation, and drops that have run
//! down and left trails.
//!
//! Each drop is a spherical cap sitting on the glass at a contact angle of about
//! 70 degrees, so it is a strong little lens: through it the scene beyond shows
//! small and upside down, with a dark rim where light cannot get out. Large drops
//! sag a little at the bottom and have uneven outlines. Drops that touch merge
//! into one body (a smooth union of their caps).
//!
//! Condensation is a mist of drops too small to see one by one: it scatters light
//! (a blur and a milky veil). Around every drop the glass is dry, because the drop
//! has gathered the mist around it, and a running drop wipes a clear path, leaving
//! a thin film and a string of small beads behind it.
//!
//! All lengths are in pixels.

use crate::optics::smoothstep;
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::par;
use doodla_core::rng::{hash2, rng, unit_f32};

/// How a window is wet. Lengths are in pixels.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct WetSpec {
    /// Radius of a typical large drop.
    pub size: f32,
    /// How much of the glass drops cover, 0..1.
    pub drops: f32,
    /// Condensation (fine mist) between the drops, 0..1.
    pub fog: f32,
    /// Share of large drops that have run down, leaving trails, 0..1.
    pub trails: f32,
    /// Seed.
    pub seed: u64,
    /// Time in seconds: running drops move down.
    pub t: f32,
}

/// One drop.
#[derive(Clone, Copy, Debug)]
struct Drop {
    x: f32,
    y: f32,
    r: f32,
    /// How far the lower half sags (1 round, more is longer).
    sag: f32,
    /// Phase of the outline's unevenness.
    phase: f32,
    /// How uneven the outline is.
    wobble: f32,
}

impl Drop {
    fn reach(&self) -> f32 {
        self.r * self.sag * (1.0 + self.wobble) + 1.5
    }
}

/// A drop that has run down the glass.
#[derive(Clone, Copy, Debug)]
struct Runner {
    x: f32,
    /// Where it started and where its head is now.
    y0: f32,
    y1: f32,
    r: f32,
    seed: u64,
}

impl Runner {
    /// Center of the trail at height `y`: the path wanders a little.
    fn x_at(&self, y: f32, noise: &Noise) -> f32 {
        self.x
            + self.r
                * 0.9
                * noise.fbm2(
                    NoiseKind::Simplex,
                    (self.seed % 997) as f64 * 7.31,
                    y as f64 / (self.r as f64 * 9.0),
                    2.0,
                    0.5,
                )
    }
}

/// The wet window rendered onto a grid.
pub struct Wet {
    /// Drop heights in pixels.
    pub height: Vec<f32>,
    /// Where there is a drop, 0..1.
    pub wet: Vec<f32>,
    /// Condensation density, 0..1.
    pub fog: Vec<f32>,
}

/// Lays out the drops and renders heights, drop coverage and condensation.
pub fn wet_window(spec: &WetSpec, w: usize, h: usize) -> Wet {
    let size = spec.size.max(0.5);
    let amount = spec.drops.clamp(0.0, 1.0);
    let noise = Noise::new(spec.seed ^ 0x7a11);
    let mut drops: Vec<Drop> = Vec::new();
    let mut runners: Vec<Runner> = Vec::new();
    let (wf, hf) = (w as f32, h as f32);

    // Tiers of drops from large to small, each on a jittered grid; finer tiers are
    // denser. A drop is kept with a probability set by `drops`.
    let tiers: [(f32, f32, f32, f32); 4] = [
        // cell, radius lo, radius hi, keep probability scale
        (4.2, 0.65, 1.35, 0.9),
        (2.0, 0.3, 0.6, 1.0),
        (0.95, 0.13, 0.28, 1.0),
        (0.5, 0.06, 0.13, 0.85),
    ];
    for (ti, &(cell, rlo, rhi, pk)) in tiers.iter().enumerate() {
        let cell_px = cell * size;
        if rlo * size < 0.6 {
            continue;
        }
        let nx = (wf / cell_px).ceil() as i64 + 1;
        let ny = (hf / cell_px).ceil() as i64 + 1;
        let tseed = spec.seed.wrapping_add(ti as u64 * 0x9e37);
        for j in -1..ny {
            for i in -1..nx {
                let hsh = hash2(tseed, i, j);
                if unit_f32(hsh.rotate_left(5)) > amount * pk {
                    continue;
                }
                let x = (i as f32 + unit_f32(hsh)) * cell_px;
                let y = (j as f32 + unit_f32(hsh.rotate_left(17))) * cell_px;
                let u = unit_f32(hsh.rotate_left(29));
                let r = size * (rlo + (rhi - rlo) * u * u);
                let big = smoothstep(0.4 * size, 1.2 * size, r);
                drops.push(Drop {
                    x,
                    y,
                    r,
                    sag: 1.0 + 0.22 * big * unit_f32(hsh.rotate_left(41)),
                    phase: unit_f32(hsh.rotate_left(53)) * std::f32::consts::TAU,
                    wobble: 0.02 + 0.07 * big,
                });
            }
        }
    }

    // Runners: some large drops have run down from higher up.
    if spec.trails > 0.0 {
        let mut g = rng(spec.seed ^ 0x5eed_7a11, 1);
        let n = ((wf / (size * 7.0)) * spec.trails.clamp(0.0, 1.0) * (0.4 + amount)).round() as usize;
        for k in 0..n {
            let x = (k as f32 + 0.2 + 0.6 * g.f32()) * wf / n.max(1) as f32;
            let len = hf * (0.25 + 0.7 * g.f32());
            let start = -0.15 * hf + g.f32() * (hf - len * 0.6);
            let speed = size * (10.0 + 14.0 * g.f32());
            let end = start + len + speed * spec.t.max(0.0);
            let r = size * (0.8 + 0.5 * g.f32());
            runners.push(Runner { x, y0: start, y1: end, r, seed: g.next_u64() });
        }
    }

    // Big drops gather the drops around them; runners sweep their paths clean.
    drops.sort_by(|a, b| b.r.partial_cmp(&a.r).unwrap_or(std::cmp::Ordering::Equal));
    let mut kept: Vec<Drop> = Vec::with_capacity(drops.len());
    {
        let cell = (size * 3.0).max(4.0);
        let gw = (wf / cell).ceil() as i64 + 4;
        let gh = (hf / cell).ceil() as i64 + 4;
        let mut grid: Vec<Vec<u32>> = vec![Vec::new(); (gw * gh) as usize];
        let key = |x: f32, y: f32| -> (i64, i64) {
            (((x / cell).floor() as i64 + 2).clamp(0, gw - 1), ((y / cell).floor() as i64 + 2).clamp(0, gh - 1))
        };
        'next: for d in drops {
            for rn in &runners {
                if d.y > rn.y0 - rn.r && d.y < rn.y1 + rn.r {
                    let cx = rn.x_at(d.y, &noise);
                    if (d.x - cx).abs() < rn.r * 1.3 + d.r {
                        continue 'next;
                    }
                }
            }
            let (gx, gy) = key(d.x, d.y);
            let span = ((d.r * 2.6) / cell).ceil() as i64 + 1;
            for yy in (gy - span).max(0)..=(gy + span).min(gh - 1) {
                for xx in (gx - span).max(0)..=(gx + span).min(gw - 1) {
                    for &k in &grid[(yy * gw + xx) as usize] {
                        let o = &kept[k as usize];
                        let dd = ((d.x - o.x).powi(2) + (d.y - o.y).powi(2)).sqrt();
                        // Within a larger drop, or close enough that it would have
                        // been swallowed, it is gone; touching ones merge.
                        if dd < o.r * 0.95 + d.r * 0.2 || (dd < o.r + d.r * 1.6 && d.r < o.r * 0.3) {
                            continue 'next;
                        }
                    }
                }
            }
            grid[(gy * gw + gx) as usize].push(kept.len() as u32);
            kept.push(d);
        }
    }

    // Beads left along each trail, and the runner itself at the bottom.
    for rn in &runners {
        let mut g = rng(rn.seed, 2);
        let mut y = rn.y0.max(-rn.r);
        while y < rn.y1 - rn.r * 2.0 {
            y += rn.r * (1.2 + 2.6 * g.f32());
            if y >= rn.y1 - rn.r * 1.5 {
                break;
            }
            let rr = rn.r * (0.12 + 0.28 * g.f32() * g.f32());
            kept.push(Drop {
                x: rn.x_at(y, &noise) + (g.f32() - 0.5) * rn.r * 0.4,
                y,
                r: rr,
                sag: 1.05,
                phase: g.f32() * std::f32::consts::TAU,
                wobble: 0.04,
            });
        }
        kept.push(Drop {
            x: rn.x_at(rn.y1, &noise),
            y: rn.y1,
            r: rn.r,
            sag: 1.45,
            phase: g.f32() * std::f32::consts::TAU,
            wobble: 0.1,
        });
    }

    // Bucket drops by bands of rows so every band renders its drops in a fixed order.
    const BAND: usize = 16;
    let nb = h.div_ceil(BAND);
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for (k, d) in kept.iter().enumerate() {
        let reach = d.reach() + 2.0;
        let b0 = ((d.y - reach).max(0.0) as usize / BAND).min(nb.saturating_sub(1));
        let b1 = ((d.y + reach).max(0.0) as usize / BAND).min(nb.saturating_sub(1));
        if d.y + reach < 0.0 || d.y - reach > hf || d.x + reach < 0.0 || d.x - reach > wf {
            continue;
        }
        for b in buckets.iter_mut().take(b1 + 1).skip(b0) {
            b.push(k as u32);
        }
    }

    // Contact angle of the caps.
    let (sin_c, cos_c) = (70f32.to_radians()).sin_cos();
    let mut height = vec![0.0f32; w * h];
    let mut wet = vec![0.0f32; w * h];
    let mut dry = vec![0.0f32; w * h];
    {
        let parts: Vec<(Vec<f32>, Vec<f32>, Vec<f32>)> = par::map(nb, |b| {
            let y0 = b * BAND;
            let y1 = ((b + 1) * BAND).min(h);
            let n = (y1 - y0) * w;
            let (mut hh, mut ww, mut dd) = (vec![0.0f32; n], vec![0.0f32; n], vec![0.0f32; n]);
            for &k in &buckets[b] {
                let d = &kept[k as usize];
                let reach = d.reach();
                let halo = d.r * 1.9 + 2.0;
                let xa = ((d.x - halo).floor().max(0.0)) as usize;
                let xb = ((d.x + halo).ceil().min(wf - 1.0)).max(0.0) as usize;
                let ya = ((d.y - halo).floor().max(y0 as f32)) as usize;
                let yb = ((d.y + halo).ceil().min(y1 as f32 - 1.0)).max(0.0) as usize;
                if xa > xb || ya > yb || ya >= y1 {
                    continue;
                }
                let sphere = d.r / sin_c;
                let base = sphere * cos_c;
                let top = sphere - base;
                let k_smooth = 0.35 * top;
                for y in ya..=yb {
                    for x in xa..=xb {
                        let px = x as f32 + 0.5 - d.x;
                        let mut py = y as f32 + 0.5 - d.y;
                        if py > 0.0 {
                            py /= d.sag;
                        }
                        let dist = (px * px + py * py).sqrt();
                        let i = (y - y0) * w + x;
                        // The dry ring the drop gathered its mist from.
                        let dr = 1.0 - smoothstep(d.r * 1.05, halo, dist);
                        dd[i] = dd[i].max(dr);
                        if dist > reach {
                            continue;
                        }
                        let ang = py.atan2(px);
                        let edge = d.r
                            * (1.0
                                + d.wobble
                                    * ((2.0 * ang + d.phase).sin() * 0.65 + (3.0 * ang - 1.7 * d.phase).sin() * 0.35));
                        let rho = dist / edge * d.r;
                        let cov = (edge - dist + 0.5).clamp(0.0, 1.0);
                        if cov <= 0.0 {
                            continue;
                        }
                        let cap = ((sphere * sphere - rho * rho).max(0.0).sqrt() - base).max(0.0);
                        // Smooth union with what is there, so touching drops merge.
                        let a = hh[i];
                        let m = (k_smooth - (a - cap).abs()).max(0.0) / k_smooth.max(1e-3);
                        hh[i] = a.max(cap) + m * m * k_smooth * 0.25 * cov.min(if a > 0.0 { 1.0 } else { 0.0 });
                        ww[i] = ww[i].max(cov);
                    }
                }
            }
            (hh, ww, dd)
        });
        for (b, (hh, ww, dd)) in parts.into_iter().enumerate() {
            let o = b * BAND * w;
            height[o..o + hh.len()].copy_from_slice(&hh);
            wet[o..o + ww.len()].copy_from_slice(&ww);
            dry[o..o + dd.len()].copy_from_slice(&dd);
        }
    }

    // Trails: a thin film of water down the middle of each path.
    let film_noise = Noise::new(spec.seed ^ 0xf11);
    let mut trail = vec![0.0f32; w * h];
    if !runners.is_empty() {
        par::rows_mut(&mut trail, w, |y, row| {
            let yf = y as f32 + 0.5;
            for rn in &runners {
                if yf < rn.y0 || yf > rn.y1 {
                    continue;
                }
                let cx = rn.x_at(yf, &noise);
                // The trail starts as a thin streak where the drop first broke away and
                // widens to the drop's width.
                let start = smoothstep(0.0, rn.r * 6.0, yf - rn.y0);
                let start = start.sqrt();
                let half = start
                    * rn.r
                    * (0.55
                        + 0.25 * film_noise.gradient2((rn.seed % 991) as f64 * 5.17, yf as f64 / (rn.r as f64 * 4.0)));
                let clear = rn.r * (0.35 + 0.9 * start);
                let xa = (cx - clear - 2.0).max(0.0) as usize;
                let xb = ((cx + clear + 2.0).min(wf - 1.0)).max(0.0) as usize;
                for (x, o) in row.iter_mut().enumerate().take(xb + 1).skip(xa) {
                    let d = (x as f32 + 0.5 - cx).abs();
                    let film = 1.0 - smoothstep(half * 0.2, half, d);
                    let wiped = (1.0 - smoothstep(clear * 0.6, clear, d)) * smoothstep(0.0, rn.r * 3.0, yf - rn.y0);
                    *o = o.max(wiped + film * 2.0);
                }
            }
        });
    }

    // Film heights, and the condensation that is left.
    let fog_amt = spec.fog.clamp(0.0, 1.0);
    let mut fog = vec![0.0f32; w * h];
    let size_f = size as f64;
    par::rows_mut(&mut fog, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let t = trail[i];
            let wiped = t.min(1.0);
            let mist = 0.8
                + 0.2 * noise.fbm2(NoiseKind::Simplex, x as f64 / (size_f * 6.0), y as f64 / (size_f * 6.0), 3.0, 0.5);
            *o = fog_amt * mist * (1.0 - dry[i]) * (1.0 - wiped) * (1.0 - wet[i]);
        }
    });
    if !runners.is_empty() {
        par::rows_zip_mut(&mut height, w, &trail, w, |_, hrow, trow| {
            for (hh, &t) in hrow.iter_mut().zip(trow) {
                let film = (t - 1.0).clamp(0.0, 1.0);
                *hh = hh.max(film * size * 0.05);
            }
        });
        par::rows_zip_mut(&mut wet, w, &trail, w, |_, wrow, trow| {
            for (ww, &t) in wrow.iter_mut().zip(trow) {
                *ww = ww.max((t - 1.0).clamp(0.0, 1.0) * 0.6);
            }
        });
    }
    Wet { height, wet, fog }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn drops_cover_some_of_the_glass_and_are_deterministic() {
        let spec = WetSpec { size: 6.0, drops: 0.7, fog: 0.6, trails: 0.6, seed: 3, t: 0.0 };
        let a = wet_window(&spec, 96, 80);
        let b = doodla_core::par::with_threads(1, || wet_window(&spec, 96, 80));
        assert_eq!(a.height, b.height);
        assert_eq!(a.fog, b.fog);
        let wet = a.wet.iter().sum::<f32>() / a.wet.len() as f32;
        assert!(wet > 0.1 && wet < 0.9, "{wet}");
        assert!(a.height.iter().all(|v| v.is_finite() && *v >= 0.0));
        let later = wet_window(&WetSpec { t: 2.0, ..spec }, 96, 80);
        assert_ne!(a.height, later.height, "running drops move with t");
    }
}
