//! Traditional marbled patterns, each built from the bath's own operations in the
//! order a marbler would do them. Lengths are physical: `u` below is one inch of
//! the document times the pattern scale, so a pattern looks the same at any render
//! size and a 10-inch sheet gets the number of stones or tines a real one would.

use crate::bath::Bath;
use doodla_core::Rect;
use doodla_core::rng::Rng;
use std::f32::consts::{FRAC_PI_2, PI};

/// Every named pattern.
pub const PATTERNS: &[&str] = &[
    "stone",
    "getgel",
    "nonpareil",
    "chevron",
    "bouquet",
    "peacock",
    "feather",
    "french_curl",
    "spanish_wave",
    "tiger_eye",
    "suminagashi",
];

/// How drops of several colors are sprinkled.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Order {
    /// All drops of one color, then the next: earlier colors end up as veins
    /// squeezed between the later ones, as on a real stone sheet.
    Sequence,
    /// Colors interleaved at random.
    Mixed,
}

/// The area a pattern covers, grown by `margin` on every side.
fn grow(r: Rect, margin: f32) -> Rect {
    let m = margin as f64;
    Rect::new(r.x - m, r.y - m, r.w + 2.0 * m, r.h + 2.0 * m)
}

/// Sprinkles drops of radius about `radius` over `region` until their total area is
/// `coverage` times the region's. `inks` are (ink, weight) pairs; each color's share
/// of the area follows its weight, since drops never overlap.
#[allow(clippy::too_many_arguments)]
pub fn sprinkle(
    b: &mut Bath,
    region: Rect,
    radius: f32,
    variation: f32,
    coverage: f32,
    inks: &[(u16, f32)],
    order: Order,
    veins: f32,
    rng: &mut Rng,
) {
    if inks.is_empty() || radius <= 0.0 || coverage <= 0.0 {
        return;
    }
    let v = variation.clamp(0.0, 0.95);
    let mean_area = PI * radius * radius * (1.0 + v * v / 3.0);
    let area = (region.w * region.h) as f32;
    let total = (coverage * area / mean_area).round().clamp(0.0, 200_000.0) as usize;
    let wsum: f32 = inks.iter().map(|i| i.1).sum::<f32>().max(1e-9);
    let place = |b: &mut Bath, ink: u16, rng: &mut Rng| {
        let x = region.x as f32 + rng.f32() * region.w as f32;
        let y = region.y as f32 + rng.f32() * region.h as f32;
        let r = radius * (1.0 + v * (2.0 * rng.f32() - 1.0));
        b.drop(x, y, r, ink, veins);
    };
    match order {
        Order::Sequence => {
            for &(ink, w) in inks {
                let n = (total as f32 * w / wsum).round() as usize;
                for _ in 0..n {
                    place(b, ink, rng);
                }
            }
        }
        Order::Mixed => {
            for _ in 0..total {
                let t = rng.f32() * wsum;
                let mut acc = 0.0;
                let mut ink = inks[inks.len() - 1].0;
                for &(i, w) in inks {
                    acc += w;
                    if t < acc {
                        ink = i;
                        break;
                    }
                }
                place(b, ink, rng);
            }
        }
    }
}

/// Concentric rings at `(x, y)`: `count` drops at the same spot, cycling through
/// `inks` (use a clear ink for the bare rings of suminagashi).
pub fn rings(b: &mut Bath, x: f32, y: f32, count: usize, radius: f32, variation: f32, inks: &[u16], rng: &mut Rng) {
    if inks.is_empty() {
        return;
    }
    let radii: Vec<f32> =
        (0..count).map(|_| radius * (1.0 + variation.clamp(0.0, 0.95) * (2.0 * rng.f32() - 1.0))).collect();
    b.rings(x, y, &radii, inks, 0.0);
}

/// Gentle air on the surface: a few sine shears in seeded directions.
pub fn blow(b: &mut Bath, strength: f32, scale: f32, rng: &mut Rng) {
    for _ in 0..5 {
        let a = rng.f32() * 2.0 * PI;
        let wl = scale * (0.6 + rng.f32());
        let amp = strength * wl * 0.12 * (0.6 + 0.8 * rng.f32());
        b.shear(a, amp, wl, rng.f32() * 2.0 * PI);
    }
}

/// A back-and-forth rake: tines `spacing` apart drawn one way, then the rake moved
/// over by `spacing` and drawn back.
fn getgel(b: &mut Bath, angle: f32, spacing: f32, shift: f32, width: f32, phase: f32) {
    let n = [-(angle.sin()), angle.cos()];
    let o = |t: f32| [n[0] * t, n[1] * t];
    b.comb(angle, 2.0 * spacing, o(phase), shift, width, 0.0, 0.0, 0.0);
    b.comb(angle, 2.0 * spacing, o(phase + spacing), -shift, width, 0.0, 0.0, 0.0);
}

/// Ink indices and weights from the bath palette, in order.
fn palette(b: &Bath) -> Vec<(u16, f32)> {
    b.palette.iter().copied().filter(|p| p.1 > 0.0).collect()
}

/// Adds the operations of pattern `name` to the bath, over `extent`, with `scale`
/// times true size, the combing turned by `angle`.
pub fn apply(b: &mut Bath, name: &str, extent: Rect, scale: f32, angle: f32, rng: &mut Rng) -> Result<(), String> {
    let u = b.inch as f32 * scale;
    let mut inks = palette(b);
    if inks.is_empty() {
        return Err("the bath has no palette colors to marble with".into());
    }
    // As on a real bath, the first color is floated over the whole surface and the
    // others are sprinkled into it, squeezing it into veins. Its weight sets how much
    // of it survives: drops push the ground out of view as e^(-coverage).
    let mut coverage = 1.3f32;
    if b.ground.is_none() && inks.len() > 1 && name != "suminagashi" {
        let total: f32 = inks.iter().map(|i| i.1).sum();
        let first = inks.remove(0);
        b.ground = Some(first.0);
        coverage = (-(first.1 / total).max(0.03).ln()).clamp(0.4, 3.5);
    }
    let cx = (extent.x + extent.w / 2.0) as f32;
    let cy = (extent.y + extent.h / 2.0) as f32;
    let half_diag = ((extent.w * extent.w + extent.h * extent.h).sqrt() / 2.0) as f32;
    let a = angle;
    let along = a; // the long strokes
    let across = a + FRAC_PI_2;
    // Stones sprinkled over the view plus the margins the later combing pulls ink
    // in from: `m_al` along the long strokes, `m_ac` across them.
    let (ca, sa) = (a.cos().abs(), a.sin().abs());
    let stone = |b: &mut Bath, rng: &mut Rng, r: f32, m_al: f32, m_ac: f32| {
        let mx = (ca * m_al + sa * m_ac + r) as f64;
        let my = (sa * m_al + ca * m_ac + r) as f64;
        let region = Rect::new(extent.x - mx, extent.y - my, extent.w + 2.0 * mx, extent.h + 2.0 * my);
        sprinkle(b, region, r, 0.35, coverage, &inks, Order::Sequence, 0.0, rng);
    };
    // The nonpareil ground: stones raked back and forth both ways, then a fine comb.
    let nonpareil = |b: &mut Bath, rng: &mut Rng, extra: f32| {
        stone(b, rng, 0.42 * u, 1.3 * u + extra, 0.5 * u + extra);
        getgel(b, along, 0.6 * u, 0.7 * u, 0.2 * u, 0.0);
        getgel(b, across, 0.3 * u, 0.45 * u, 0.1 * u, 0.0);
        b.comb(along, 0.13 * u, [cx, cy], 0.55 * u, 0.045 * u, 0.0, 0.0, 0.0);
    };
    match name {
        "stone" => {
            stone(b, rng, 0.26 * u, 0.0, 0.0);
        }
        "getgel" => {
            stone(b, rng, 0.3 * u, 0.0, 0.9 * u);
            getgel(b, across, 0.5 * u, 0.85 * u, 0.2 * u, 0.0);
        }
        "nonpareil" => nonpareil(b, rng, 0.0),
        "chevron" => {
            stone(b, rng, 0.4 * u, 0.7 * u, 0.7 * u);
            getgel(b, across, 0.22 * u, 0.6 * u, 0.08 * u, 0.0);
            getgel(b, along, 0.75 * u, 0.55 * u, 0.9 * u, 0.0);
        }
        "feather" => {
            nonpareil(b, rng, 0.3 * u);
            getgel(b, across, 0.45 * u, 0.4 * u, 0.12 * u, 0.0);
        }
        "bouquet" => {
            // Nonpareil, a gently waving comb drawn down, then a coarse comb drawn back
            // up between its tines: flame-like tufts.
            nonpareil(b, rng, 0.7 * u);
            b.comb(across, 0.5 * u, [cx, cy], 0.6 * u, 0.12 * u, 0.12 * u, 1.0 * u, 0.0);
            let n = [-(across + PI).sin(), (across + PI).cos()];
            let o = [cx + n[0] * 0.25 * u, cy + n[1] * 0.25 * u];
            b.comb(across + PI, 0.5 * u, o, 0.5 * u, 0.06 * u, 0.0, 0.0, 0.0);
        }
        "peacock" => {
            // Nonpareil, a strongly waving comb drawn down, then a fine comb drawn back
            // up through the waves: rows of nested eyes.
            nonpareil(b, rng, 0.6 * u);
            b.comb(across, 0.5 * u, [cx, cy], 0.5 * u, 0.15 * u, 0.25 * u, 0.5 * u, 0.0);
            b.comb(across + PI, 0.25 * u, [cx, cy], 0.3 * u, 0.05 * u, 0.0, 0.0, 0.0);
        }
        "french_curl" => {
            stone(b, rng, 0.4 * u, 1.3 * u, 0.8 * u);
            getgel(b, along, 0.6 * u, 0.7 * u, 0.2 * u, 0.0);
            getgel(b, across, 0.3 * u, 0.45 * u, 0.1 * u, 0.0);
            let step = 1.1 * u;
            let n = (half_diag / step).ceil() as i32 + 1;
            let (s, c) = a.sin_cos();
            for j in -n..=n {
                for i in -n..=n {
                    let lx = (i as f32 + 0.5 * (j & 1) as f32) * step;
                    let ly = j as f32 * step * 0.87;
                    let x = cx + lx * c - ly * s;
                    let y = cy + lx * s + ly * c;
                    if (x - cx).abs() > extent.w as f32 / 2.0 + step || (y - cy).abs() > extent.h as f32 / 2.0 + step {
                        continue;
                    }
                    b.vortex(x, y, 0.32 * u, 0.85 + 0.15 * rng.f32());
                }
            }
        }
        "spanish_wave" => {
            stone(b, rng, 0.3 * u, 0.3 * u, 0.9 * u);
            getgel(b, across, 0.5 * u, 0.5 * u, 0.2 * u, 0.0);
            let n = [-(a + PI / 4.0).sin(), (a + PI / 4.0).cos()];
            b.rocks.push(crate::bath::Rock { n, spacing: 0.55 * u, strength: 0.85 });
        }
        "tiger_eye" => {
            stone(b, rng, 0.3 * u, 0.0, 0.0);
            // A last sprinkle of thin ink with extra gall opens into small eyes with
            // dark rims.
            let light: Vec<(u16, f32)> = lightest(b, &inks, 2);
            sprinkle(b, grow(extent, 0.2 * u), 0.075 * u, 0.5, 0.14, &light, Order::Mixed, 1.4, rng);
        }
        "suminagashi" => {
            let clear = b.ink(doodla_core::Color::TRANSPARENT);
            let mut ring_inks = Vec::new();
            for &(i, _) in &inks {
                ring_inks.push(i);
                ring_inks.push(clear);
            }
            // A few spots, each dropped on many times; the rings fill the sheet.
            let area = (extent.w * extent.h) as f32;
            let sites = (area / (9.0 * u * u)).round().clamp(2.0, 30.0) as usize;
            let r = 0.26 * u;
            let per_site = (1.8 * area / sites as f32 / (PI * r * r * 1.08)).round().clamp(12.0, 400.0) as usize;
            for _ in 0..sites {
                let x = extent.x as f32 + (0.1 + 0.8 * rng.f32()) * extent.w as f32;
                let y = extent.y as f32 + (0.1 + 0.8 * rng.f32()) * extent.h as f32;
                let count = (per_site as f32 * (0.7 + 0.6 * rng.f32())) as usize;
                rings(b, x, y, count, r, 0.5, &ring_inks, rng);
            }
            blow(b, 0.9, 2.6 * u, rng);
            for _ in 0..2 {
                let x = extent.x as f32 + rng.f32() * extent.w as f32;
                let y = extent.y as f32 + rng.f32() * extent.h as f32;
                b.vortex(x, y, 0.9 * u, (rng.f32() - 0.5) * 0.5);
            }
        }
        other => {
            let hint = doodla_core::op::did_you_mean(other, PATTERNS.iter().copied());
            return Err(format!("there is no pattern '{other}'.{hint} Patterns: {}.", PATTERNS.join(", ")));
        }
    }
    Ok(())
}

/// The `n` lightest palette inks (for the last sprinkle of tiger eye).
fn lightest(b: &Bath, inks: &[(u16, f32)], n: usize) -> Vec<(u16, f32)> {
    let mut v: Vec<(u16, f32, f32)> = inks
        .iter()
        .map(|&(i, w)| {
            let c = b.inks[i as usize];
            (i, w, 0.3 * c.r + 0.59 * c.g + 0.11 * c.b)
        })
        .collect();
    v.sort_by(|a, b| b.2.total_cmp(&a.2));
    v.into_iter().take(n.max(1)).map(|(i, _, _)| (i, 1.0)).collect()
}
