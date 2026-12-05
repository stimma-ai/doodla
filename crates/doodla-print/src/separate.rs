//! Separation: splitting an image into ink coverages.
//!
//! Inks are modeled as translucent filters on white stock. Printed as screens with
//! independent overlap, coverages `c_i` of inks with linear transmittance `T_i` reflect
//! `prod_i (1 - c_i (1 - T_i))` per channel. For each color of a 33^3 grid over sRGB
//! the coverages that best match it (least squares on the square root of linear
//! light, which tracks perceived lightness) are solved once by projected Gauss-Newton;
//! pixels then read the table with trilinear interpolation. Colors the inks cannot
//! make land on the nearest color they can, which is the look of a two-color print.

use crate::inks;
use doodla_core::color::{linear_to_oklab, srgb_to_linear};
use doodla_core::{Color, Field, Layer, par};

const MAX_INKS: usize = 6;
const G: usize = 33;
const W: [f32; 3] = [1.0, 1.35, 0.6];
const ECONOMY: f32 = 2e-3;

/// Ink darkness of a layer read as camera-ready art: `alpha * (1 - luminance)`, with
/// luminance in linear light, so a printed black screen reproduces the art's tones.
pub fn darkness(layer: &Layer) -> Field {
    let mut f = Field::like_layer(layer);
    let w = layer.width;
    par::rows_mut(&mut f.data, w, |y, row| {
        let src = layer.row(y);
        for (x, out) in row.iter_mut().enumerate() {
            let p = &src[x * 4..x * 4 + 4];
            let a = p[3];
            if a <= 0.0 {
                *out = 0.0;
                continue;
            }
            let inv = 1.0 / a;
            let lum = 0.2126 * srgb_to_linear(p[0] * inv)
                + 0.7152 * srgb_to_linear(p[1] * inv)
                + 0.0722 * srgb_to_linear(p[2] * inv);
            *out = (a * (1.0 - lum)).clamp(0.0, 1.0);
        }
    });
    f
}

/// Whether a layer holds visible color (rather than grays only).
pub fn has_color(layer: &Layer) -> bool {
    let n = layer.width * layer.height;
    let step = (n / 20000).max(1);
    let mut colored = 0usize;
    let mut seen = 0usize;
    for i in (0..n).step_by(step) {
        let p = &layer.data[i * 4..i * 4 + 4];
        if p[3] < 0.05 {
            continue;
        }
        seen += 1;
        let inv = 1.0 / p[3];
        let (r, g, b) = (p[0] * inv, p[1] * inv, p[2] * inv);
        if r.max(g).max(b) - r.min(g).min(b) > 0.1 {
            colored += 1;
        }
    }
    seen > 0 && colored * 50 > seen
}

/// Linear absorption `1 - T` per channel of each ink.
fn absorption(inks: &[Color]) -> Vec<[f32; 3]> {
    inks.iter()
        .map(|c| {
            [1.0 - srgb_to_linear(c.r), 1.0 - srgb_to_linear(c.g), 1.0 - srgb_to_linear(c.b)]
                .map(|a| a.clamp(0.0, 0.998))
        })
        .collect()
}

/// Least-squares coverages for one target. `target` is the square root of linear
/// light; `fixed` multiplies the reflectance (inks whose coverage is already set).
/// Refines `c` in place and returns the remaining error.
fn solve(abs: &[[f32; 3]], target: [f32; 3], fixed: [f32; 3], c: &mut [f32], iters: usize) -> f32 {
    let n = abs.len();
    let mut err = 0.0;
    for it in 0..=iters {
        let mut refl = fixed;
        for (i, a) in abs.iter().enumerate() {
            for ch in 0..3 {
                refl[ch] *= 1.0 - c[i] * a[ch];
            }
        }
        let sr = refl.map(|r| r.max(1e-6).sqrt());
        let r = [sr[0] - target[0], sr[1] - target[1], sr[2] - target[2]];
        err = (0..3).map(|ch| W[ch] * r[ch] * r[ch]).sum::<f32>() + ECONOMY * c[..n].iter().map(|v| v * v).sum::<f32>();
        if it == iters {
            break;
        }
        let mut jac = [[0.0f32; 3]; MAX_INKS];
        for (i, a) in abs.iter().enumerate() {
            for ch in 0..3 {
                jac[i][ch] = -0.5 * sr[ch] * a[ch] / (1.0 - c[i] * a[ch]).max(1e-4);
            }
        }
        let mut grad = [0.0f32; MAX_INKS];
        for i in 0..n {
            grad[i] = (0..3).map(|ch| W[ch] * jac[i][ch] * r[ch]).sum::<f32>() + ECONOMY * c[i];
        }
        // Active set: inks pinned at a bound and pushed outward stay put.
        let mut free_buf = [0usize; MAX_INKS];
        let mut m = 0;
        for i in 0..n {
            if !((c[i] <= 0.0 && grad[i] > 0.0) || (c[i] >= 1.0 && grad[i] < 0.0)) {
                free_buf[m] = i;
                m += 1;
            }
        }
        if m == 0 {
            break;
        }
        let free = &free_buf[..m];
        let mut h = [[0.0f32; MAX_INKS + 1]; MAX_INKS];
        for (a, &i) in free.iter().enumerate() {
            for (b, &j) in free.iter().enumerate() {
                h[a][b] = (0..3).map(|ch| W[ch] * jac[i][ch] * jac[j][ch]).sum::<f32>();
            }
            h[a][a] += ECONOMY + 1e-5;
            h[a][m] = -grad[i];
        }
        if let Some(step) = gauss(&mut h, m) {
            for (a, &i) in free.iter().enumerate() {
                c[i] = (c[i] + step[a]).clamp(0.0, 1.0);
            }
        } else {
            break;
        }
    }
    err
}

/// Solves an `m x m` system stored with its right-hand side in column `m`.
fn gauss(h: &mut [[f32; MAX_INKS + 1]; MAX_INKS], m: usize) -> Option<[f32; MAX_INKS]> {
    for col in 0..m {
        let piv = (col..m).max_by(|&a, &b| h[a][col].abs().total_cmp(&h[b][col].abs()))?;
        if h[piv][col].abs() < 1e-12 {
            return None;
        }
        h.swap(col, piv);
        for row in col + 1..m {
            let f = h[row][col] / h[col][col];
            for k in col..=m {
                h[row][k] -= f * h[col][k];
            }
        }
    }
    let mut x = [0.0f32; MAX_INKS];
    for row in (0..m).rev() {
        let s: f32 = (row + 1..m).map(|k| h[row][k] * x[k]).sum();
        x[row] = (h[row][m] - s) / h[row][row];
    }
    Some(x)
}

#[inline]
fn target_of(r: f32, g: f32, b: f32) -> [f32; 3] {
    [srgb_to_linear(r).max(0.0).sqrt(), srgb_to_linear(g).max(0.0).sqrt(), srgb_to_linear(b).max(0.0).sqrt()]
}

fn best_start(abs: &[[f32; 3]], target: [f32; 3], fixed: [f32; 3], iters: usize) -> ([f32; MAX_INKS], f32) {
    let n = abs.len();
    let mut best = ([0.0; MAX_INKS], f32::INFINITY);
    for start in [0.25f32, 0.75] {
        let mut c = [start; MAX_INKS];
        let e = solve(abs, target, fixed, &mut c[..n], iters);
        if e < best.1 {
            best = (c, e);
        }
    }
    best
}

/// A table of coverages over a grid of sRGB colors.
struct Table {
    inks: usize,
    data: Vec<f32>,
}

impl Table {
    fn build(inks: usize, f: impl Fn(f32, f32, f32) -> [f32; MAX_INKS] + Sync + Send) -> Self {
        let cells = par::map(G * G * G, |i| {
            let (r, g, b) = (i % G, (i / G) % G, i / (G * G));
            let s = |v: usize| v as f32 / (G - 1) as f32;
            f(s(r), s(g), s(b))
        });
        let mut data = Vec::with_capacity(G * G * G * inks);
        for c in cells {
            data.extend_from_slice(&c[..inks]);
        }
        Self { inks, data }
    }

    #[inline]
    fn lookup(&self, r: f32, g: f32, b: f32, out: &mut [f32; MAX_INKS]) {
        let k = self.inks;
        let pos = |v: f32| {
            let f = v.clamp(0.0, 1.0) * (G - 1) as f32;
            let i = (f as usize).min(G - 2);
            (i, f - i as f32)
        };
        let ((ri, rf), (gi, gf), (bi, bf)) = (pos(r), pos(g), pos(b));
        out[..k].fill(0.0);
        for corner in 0..8 {
            let (dr, dg, db) = (corner & 1, (corner >> 1) & 1, corner >> 2);
            let w = if dr == 1 { rf } else { 1.0 - rf }
                * if dg == 1 { gf } else { 1.0 - gf }
                * if db == 1 { bf } else { 1.0 - bf };
            if w == 0.0 {
                continue;
            }
            let idx = (((bi + db) * G + (gi + dg)) * G + (ri + dr)) * k;
            for i in 0..k {
                out[i] += w * self.data[idx + i];
            }
        }
    }

    /// One coverage field per ink for every pixel of `layer`.
    fn apply(&self, layer: &Layer) -> Vec<Field> {
        let k = self.inks;
        let (w, h) = (layer.width, layer.height);
        let mut planes = vec![0.0f32; w * h * k];
        par::rows_mut(&mut planes, w * k, |y, row| {
            let src = layer.row(y);
            let mut out = [0.0f32; MAX_INKS];
            for x in 0..w {
                let p = &src[x * 4..x * 4 + 4];
                let a = p[3].clamp(0.0, 1.0);
                if a <= 0.0 {
                    continue;
                }
                let inv = 1.0 / p[3];
                self.lookup(p[0] * inv, p[1] * inv, p[2] * inv, &mut out);
                for i in 0..k {
                    row[x * k + i] = (out[i] * a).clamp(0.0, 1.0);
                }
            }
        });
        (0..k)
            .map(|i| {
                let data = planes.iter().skip(i).step_by(k).copied().collect();
                Field::from_data(w, h, layer.extent(), data)
            })
            .collect()
    }
}

/// Coverage fields that reproduce `layer` with the given spot inks (at most six).
pub fn spot(layer: &Layer, inks: &[Color]) -> Vec<Field> {
    let inks = &inks[..inks.len().min(MAX_INKS)];
    let abs = absorption(inks);
    let table = Table::build(inks.len(), |r, g, b| best_start(&abs, target_of(r, g, b), [1.0; 3], 18).0);
    table.apply(layer)
}

/// Coverage fields for cyan, magenta, yellow and black. `black` (0..1) is how much of
/// the shared gray component the black plate takes over from the colored inks.
pub fn cmyk(layer: &Layer, black: f32) -> Vec<Field> {
    let process = inks::process_inks();
    let abs = absorption(&process);
    let cmy = [abs[0], abs[1], abs[2]];
    let ka = abs[3];
    let table = Table::build(4, |r, g, b| {
        let k = black * (1.0 - r.max(g).max(b)).clamp(0.0, 1.0).powf(1.15);
        let fixed = [1.0 - k * ka[0], 1.0 - k * ka[1], 1.0 - k * ka[2]];
        let (c, _) = best_start(&cmy, target_of(r, g, b), fixed, 18);
        [c[0], c[1], c[2], k, 0.0, 0.0]
    });
    table.apply(layer)
}

/// Chooses `count` inks (1 to 4) from `palette` that best reproduce `layer`, ordered
/// lightest first (the order they should print in).
pub fn choose_inks(layer: &Layer, count: usize, palette: &[Color]) -> Vec<Color> {
    let count = count.clamp(1, 4).min(palette.len());
    let long = layer.width.max(layer.height).max(1);
    let k = (40.0 / long as f64).min(1.0);
    let small = doodla_core::resample::resample_layer(
        layer,
        ((layer.width as f64 * k).round() as usize).max(1),
        ((layer.height as f64 * k).round() as usize).max(1),
        true,
    );
    let samples: Vec<([f32; 3], f32)> = small
        .data
        .chunks_exact(4)
        .filter(|p| p[3] > 0.02)
        .map(|p| {
            let inv = 1.0 / p[3];
            (target_of(p[0] * inv, p[1] * inv, p[2] * inv), p[3])
        })
        .collect();
    let mut combos = Vec::new();
    let mut idx: Vec<usize> = (0..count).collect();
    loop {
        combos.push(idx.clone());
        let mut i = count;
        while i > 0 && idx[i - 1] == palette.len() - count + i - 1 {
            i -= 1;
        }
        if i == 0 {
            break;
        }
        idx[i - 1] += 1;
        for j in i..count {
            idx[j] = idx[j - 1] + 1;
        }
    }
    // Each set of inks is scored by how far, perceptually, its best mix lands from
    // every sample: hue errors (a green face) cost what they look like they cost.
    let score = |combo: &[usize], stride: usize| {
        let chosen: Vec<Color> = combo.iter().map(|&i| palette[i]).collect();
        let abs = absorption(&chosen);
        samples
            .iter()
            .step_by(stride)
            .map(|&(t, a)| {
                let (c, _) = best_start(&abs, t, [1.0; 3], 8);
                let mut refl = [1.0f32; 3];
                for (i, ab) in abs.iter().enumerate() {
                    for ch in 0..3 {
                        refl[ch] *= 1.0 - c[i] * ab[ch];
                    }
                }
                let got = linear_to_oklab(refl[0], refl[1], refl[2]);
                let want = linear_to_oklab(t[0] * t[0], t[1] * t[1], t[2] * t[2]);
                let (dl, da, db) = (got.l - want.l, got.a - want.a, got.b - want.b);
                a * (dl * dl + 2.0 * (da * da + db * db))
            })
            .sum::<f32>()
    };
    // Many combinations: rank them all on a quarter of the samples, then score the
    // most promising on every sample.
    let mut shortlist: Vec<usize> = (0..combos.len()).collect();
    if combos.len() > 24 {
        let rough = par::map(combos.len(), |ci| score(&combos[ci], 4));
        shortlist.sort_by(|&a, &b| rough[a].total_cmp(&rough[b]));
        shortlist.truncate(8);
    }
    let scores = par::map(shortlist.len(), |k| score(&combos[shortlist[k]], 1));
    let best = (0..shortlist.len()).min_by(|&a, &b| scores[a].total_cmp(&scores[b])).map_or(0, |k| shortlist[k]);
    let mut chosen: Vec<Color> = combos[best].iter().map(|&i| palette[i]).collect();
    chosen.sort_by(|a, b| luminance(*b).total_cmp(&luminance(*a)));
    chosen
}

/// Linear luminance of a color.
pub fn luminance(c: Color) -> f32 {
    0.2126 * srgb_to_linear(c.r) + 0.7152 * srgb_to_linear(c.g) + 0.0722 * srgb_to_linear(c.b)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn swatch(c: Color) -> Layer {
        Layer::filled(4, 4, 1.0, c)
    }

    #[test]
    fn spot_inks_reproduce_their_own_mix() {
        let pink = inks::named("pink").unwrap();
        let blue = inks::named("blue").unwrap();
        let abs = absorption(&[pink, blue]);
        // Build a target from known coverages, then recover them.
        let (cp, cb) = (0.6f32, 0.3f32);
        let refl: [f32; 3] = std::array::from_fn(|ch| (1.0 - cp * abs[0][ch]) * (1.0 - cb * abs[1][ch]));
        let enc = refl.map(doodla_core::color::linear_to_srgb);
        let f = spot(&swatch(Color::rgb(enc[0], enc[1], enc[2])), &[pink, blue]);
        assert!(
            (f[0].data[5] - cp).abs() < 0.04 && (f[1].data[5] - cb).abs() < 0.04,
            "{} {}",
            f[0].data[5],
            f[1].data[5]
        );
    }

    #[test]
    fn cmyk_of_white_is_empty_and_black_uses_k() {
        let w = cmyk(&swatch(Color::WHITE), 1.0);
        assert!(w.iter().all(|f| f.data[0] < 0.02));
        let b = cmyk(&swatch(Color::BLACK), 1.0);
        assert!(b[3].data[0] > 0.95);
        let red = cmyk(&swatch(Color::rgb(0.9, 0.1, 0.1)), 1.0);
        assert!(red[1].data[0] > 0.7 && red[2].data[0] > 0.7 && red[0].data[0] < 0.2);
    }

    #[test]
    fn chooses_inks_that_match() {
        let mut l = Layer::new(8, 8, 1.0);
        let pink = inks::named("pink").unwrap();
        let teal = inks::named("teal").unwrap();
        for y in 0..8 {
            for x in 0..8 {
                l.set_pixel(x, y, if x < 4 { pink } else { teal }.premultiplied());
            }
        }
        let palette: Vec<Color> = inks::AUTO_PALETTE.iter().map(|n| inks::named(n).unwrap()).collect();
        let got = choose_inks(&l, 2, &palette);
        assert!(got.contains(&pink) && got.contains(&teal), "{got:?}");
    }

    #[test]
    fn darkness_reads_art() {
        let f = darkness(&swatch(Color::BLACK));
        assert!((f.data[0] - 1.0).abs() < 1e-5);
        let f = darkness(&Layer::new(2, 2, 1.0));
        assert_eq!(f.data[0], 0.0);
    }
}
