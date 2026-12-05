//! Separation: splitting an image into ink coverages.
//!
//! Inks are modeled as translucent filters on white stock. Printed as screens with
//! independent overlap, coverages `c_i` of inks with linear transmittance `T_i` reflect
//! `prod_i (1 - c_i (1 - T_i))` per channel. For each color of a 33^3 grid over sRGB
//! the coverages that best match it in OKLab (with chromaticity weighted so out-of-gamut
//! hues hold their character) are solved once by projected Gauss-Newton; pixels then
//! read the table with trilinear interpolation. Colors the inks cannot make land on
//! the nearest perceptual color they can, which is the look of a two-color print.

use crate::inks;
use crate::texture::smoothstep;
use doodla_core::color::{Oklab, linear_to_oklab, srgb_to_linear};
use doodla_core::{Color, Field, Layer, par};
use std::collections::BTreeMap;

const MAX_INKS: usize = 6;
const G: usize = 33;
/// Perceptual OKLab weights `[L, a, b]` for the separation solver.
const OK_W: [f32; 3] = [1.0, 2.0, 2.0];
const ECONOMY: f32 = 2e-4;

/// Linear sRGB -> LMS (matches `doodla_core::color::linear_to_oklab`).
const M1: [[f32; 3]; 3] = [
    [0.412_221_46, 0.536_332_55, 0.051_445_995],
    [0.211_903_5, 0.680_699_5, 0.107_396_96],
    [0.088_302_46, 0.281_718_85, 0.629_978_7],
];

/// LMS^(1/3) -> OKLab (matches `doodla_core::color::linear_to_oklab`).
const M2: [[f32; 3]; 3] = [
    [0.210_454_26, 0.793_617_8, -0.004_072_047],
    [1.977_998_5, -2.428_592_2, 0.450_593_7],
    [0.025_904_037, 0.782_771_77, -0.808_675_77],
];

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

/// Whether a coverage field holds tones (a photograph, a tint, a gradient) rather
/// than line art: a good share of its inked area is smooth and neither paper nor
/// solid. The antialiased edges of type and shapes are steep, so they do not count.
pub fn continuous_tone(f: &Field) -> bool {
    let (w, h) = (f.width, f.height);
    if w < 2 || h < 2 {
        return false;
    }
    let step = ((w * h) as f64 / 65536.0).sqrt().max(1.0) as usize;
    let (mut inked, mut smooth) = (0usize, 0usize);
    for y in (0..h - 1).step_by(step) {
        for x in (0..w - 1).step_by(step) {
            let v = f.data[y * w + x];
            if !(v > 0.06) {
                continue;
            }
            inked += 1;
            let flat = |u: f32| (u - v).abs() < 0.05;
            if v < 0.94 && flat(f.data[y * w + x + 1]) && flat(f.data[(y + 1) * w + x]) {
                smooth += 1;
            }
        }
    }
    inked > 0 && smooth * 8 > inked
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

/// Evaluates OKLab and its Jacobian with respect to linear RGB reflectance.
#[inline]
fn oklab_and_jac(refl: [f32; 3]) -> ([f32; 3], [[f32; 3]; 3]) {
    let mut cbrt_lms = [0.0f32; 3];
    let mut d_cbrt = [0.0f32; 3];
    for j in 0..3 {
        let v = (M1[j][0] * refl[0] + M1[j][1] * refl[1] + M1[j][2] * refl[2]).max(1e-6);
        let c = v.cbrt();
        cbrt_lms[j] = c;
        d_cbrt[j] = 1.0 / (3.0 * c * c);
    }
    let mut ok = [0.0f32; 3];
    let mut j_rgb = [[0.0f32; 3]; 3];
    for k in 0..3 {
        ok[k] = M2[k][0] * cbrt_lms[0] + M2[k][1] * cbrt_lms[1] + M2[k][2] * cbrt_lms[2];
        let s0 = M2[k][0] * d_cbrt[0];
        let s1 = M2[k][1] * d_cbrt[1];
        let s2 = M2[k][2] * d_cbrt[2];
        for ch in 0..3 {
            j_rgb[k][ch] = s0 * M1[0][ch] + s1 * M1[1][ch] + s2 * M1[2][ch];
        }
    }
    (ok, j_rgb)
}

#[inline]
fn eval_err(abs: &[[f32; 3]], target: [f32; 3], fixed: [f32; 3], c: &[f32]) -> f32 {
    let mut refl = fixed;
    for (i, a) in abs.iter().enumerate() {
        for ch in 0..3 {
            refl[ch] *= 1.0 - c[i] * a[ch];
        }
    }
    let ok = linear_to_oklab(refl[0].max(0.0), refl[1].max(0.0), refl[2].max(0.0));
    let r = [ok.l - target[0], ok.a - target[1], ok.b - target[2]];
    (0..3).map(|k| OK_W[k] * r[k] * r[k]).sum::<f32>() + ECONOMY * c.iter().map(|v| v * v).sum::<f32>()
}

/// Least-squares coverages for one target in perceptual OKLab. `fixed` multiplies the
/// reflectance (inks whose coverage is already set). Refines `c` in place and returns
/// the remaining error.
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
        let (ok, j_rgb) = oklab_and_jac(refl);
        let r = [ok[0] - target[0], ok[1] - target[1], ok[2] - target[2]];
        err = (0..3).map(|k| OK_W[k] * r[k] * r[k]).sum::<f32>() + ECONOMY * c[..n].iter().map(|v| v * v).sum::<f32>();
        if it == iters {
            break;
        }
        let mut jac = [[0.0f32; 3]; MAX_INKS];
        for (i, a) in abs.iter().enumerate() {
            let dr = [
                -refl[0] * a[0] / (1.0 - c[i] * a[0]).max(1e-4),
                -refl[1] * a[1] / (1.0 - c[i] * a[1]).max(1e-4),
                -refl[2] * a[2] / (1.0 - c[i] * a[2]).max(1e-4),
            ];
            for k in 0..3 {
                jac[i][k] = j_rgb[k][0] * dr[0] + j_rgb[k][1] * dr[1] + j_rgb[k][2] * dr[2];
            }
        }
        let mut grad = [0.0f32; MAX_INKS];
        for i in 0..n {
            grad[i] = (0..3).map(|k| OK_W[k] * jac[i][k] * r[k]).sum::<f32>() + ECONOMY * c[i];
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
                h[a][b] = (0..3).map(|k| OK_W[k] * jac[i][k] * jac[j][k]).sum::<f32>();
            }
            h[a][a] += ECONOMY + 1e-4;
            h[a][m] = -grad[i];
        }
        if let Some(step) = gauss(&mut h, m) {
            let mut next = [0.0f32; MAX_INKS];
            next[..n].copy_from_slice(&c[..n]);
            let mut max_delta = 0.0f32;
            for (a, &i) in free.iter().enumerate() {
                let nv = (c[i] + step[a]).clamp(0.0, 1.0);
                max_delta = max_delta.max((nv - c[i]).abs());
                next[i] = nv;
            }
            if max_delta < 1e-5 {
                break;
            }
            let next_err = eval_err(abs, target, fixed, &next[..n]);
            if next_err <= err {
                c[..n].copy_from_slice(&next[..n]);
            } else {
                // Damped half-step guards against overshoot near dark shadows where cbrt is steep.
                for (a, &i) in free.iter().enumerate() {
                    next[i] = (c[i] + 0.5 * step[a]).clamp(0.0, 1.0);
                }
                if eval_err(abs, target, fixed, &next[..n]) < err {
                    c[..n].copy_from_slice(&next[..n]);
                } else {
                    break;
                }
            }
        } else {
            break;
        }
    }
    err
}

/// Least-squares coverages for a reflectance `target` in linear light, refining `c`
/// in place: the metric a downsampled render averages in, for pixels that mix a
/// printed color with bare paper.
fn solve_linear(abs: &[[f32; 3]], target: [f32; 3], c: &mut [f32], iters: usize) {
    let n = abs.len();
    for _ in 0..iters {
        let mut refl = [1.0f32; 3];
        for (i, a) in abs.iter().enumerate() {
            for ch in 0..3 {
                refl[ch] *= 1.0 - c[i] * a[ch];
            }
        }
        let r = [refl[0] - target[0], refl[1] - target[1], refl[2] - target[2]];
        let mut jac = [[0.0f32; 3]; MAX_INKS];
        for (i, a) in abs.iter().enumerate() {
            for ch in 0..3 {
                jac[i][ch] = -refl[ch] * a[ch] / (1.0 - c[i] * a[ch]).max(1e-4);
            }
        }
        let mut free_buf = [0usize; MAX_INKS];
        let mut m = 0;
        for i in 0..n {
            let g: f32 = (0..3).map(|ch| jac[i][ch] * r[ch]).sum();
            if !((c[i] <= 0.0 && g > 0.0) || (c[i] >= 1.0 && g < 0.0)) {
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
                h[a][b] = (0..3).map(|ch| jac[i][ch] * jac[j][ch]).sum::<f32>();
            }
            h[a][a] += 1e-6;
            h[a][m] = -(0..3).map(|ch| jac[i][ch] * r[ch]).sum::<f32>();
        }
        let Some(step) = gauss(&mut h, m) else { break };
        let mut moved = 0.0f32;
        for (a, &i) in free.iter().enumerate() {
            let nv = (c[i] + step[a]).clamp(0.0, 1.0);
            moved = moved.max((nv - c[i]).abs());
            c[i] = nv;
        }
        if moved < 1e-5 {
            break;
        }
    }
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
fn target_ok(r: f32, g: f32, b: f32) -> [f32; 3] {
    let ok = linear_to_oklab(srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b));
    [ok.l, ok.a, ok.b]
}

fn best_start(abs: &[[f32; 3]], target: [f32; 3], fixed: [f32; 3], iters: usize) -> ([f32; MAX_INKS], f32) {
    let n = abs.len();
    let mut best = ([0.0; MAX_INKS], f32::INFINITY);
    for start in [0.2f32, 0.7] {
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
    /// Absorption of each ink, for re-solving partly covered pixels.
    abs: Vec<[f32; 3]>,
}

impl Table {
    /// Builds the 33^3 table by solving each `(b, g)` scanline in parallel, warm-starting
    /// each `r` entry from its neighbor for speed and smoothness.
    fn build_scanline(
        abs: Vec<[f32; 3]>,
        f: impl Fn(f32, f32, f32, &mut [f32; MAX_INKS], bool) -> [f32; MAX_INKS] + Sync + Send,
    ) -> Self {
        let inks = abs.len();
        let lines = par::map(G * G, |bg| {
            let (g, b) = (bg % G, bg / G);
            let s = |v: usize| v as f32 / (G - 1) as f32;
            let (gf, bf) = (s(g), s(b));
            let mut state = [0.25f32; MAX_INKS];
            let mut line = Vec::with_capacity(G * inks);
            for r in 0..G {
                let c = f(s(r), gf, bf, &mut state, r == 0);
                line.extend_from_slice(&c[..inks]);
            }
            line
        });
        let mut data = Vec::with_capacity(G * G * G * inks);
        for line in lines {
            data.extend_from_slice(&line);
        }
        Self { inks, data, abs }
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
    fn apply(&self, layer: &Layer, alpha: Alpha) -> Vec<Field> {
        let k = self.inks;
        let (w, h) = (layer.width, layer.height);
        let mut planes = vec![0.0f32; w * h * k];
        par::rows_mut(&mut planes, w * k, |y, row| {
            let src = layer.row(y);
            let mut out = [0.0f32; MAX_INKS];
            for x in 0..w {
                let p = &src[x * 4..x * 4 + 4];
                let a = p[3];
                if !(a > 0.0) {
                    continue;
                }
                let inv = 1.0 / a;
                self.lookup(p[0] * inv, p[1] * inv, p[2] * inv, &mut out);
                if a < 1.0 && alpha == Alpha::Fold {
                    // A partly covered pixel is that much of the printed color beside
                    // bare sheet, mixed as light mixes. Plates scaled by alpha would
                    // overlap less than that and shift the hue, so solve for the mix.
                    let mut refl = [1.0f32; 3];
                    for (i, ab) in self.abs.iter().enumerate() {
                        for ch in 0..3 {
                            refl[ch] *= 1.0 - out[i] * ab[ch];
                        }
                    }
                    let target = refl.map(|r| r * a + 1.0 - a);
                    for v in &mut out[..k] {
                        *v *= a;
                    }
                    solve_linear(&self.abs, target, &mut out[..k], 8);
                }
                for i in 0..k {
                    let v = out[i];
                    row[x * k + i] = if v > 0.0 { v.min(1.0) } else { 0.0 };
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

/// How a separation treats partly covered pixels (the antialiased edge of a placed
/// photograph, a soft mask).
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Alpha {
    /// Fold alpha into the plates: coverages whose print best matches the color
    /// mixed with bare paper. For plates handed out on their own.
    Fold,
    /// Leave it out: each pixel's coverages print its color in full, and the printer
    /// mixes the print with the bare stock by the image's own alpha ([`area`]), so
    /// the inks of one pixel share one patch of it.
    Area,
}

/// The image area of `layer` (its alpha) when some pixels are only partly covered.
pub fn area(layer: &Layer) -> Option<Field> {
    let partial = layer.data.chunks_exact(4).any(|p| p[3] > 0.0 && p[3] < 1.0);
    partial.then(|| {
        let mut f = Field::like_layer(layer);
        for (o, p) in f.data.iter_mut().zip(layer.data.chunks_exact(4)) {
            *o = if p[3] > 0.0 { p[3].min(1.0) } else { 0.0 };
        }
        f
    })
}

/// Coverage fields that reproduce `layer` with the given spot inks (at most six).
pub fn spot(layer: &Layer, inks: &[Color], alpha: Alpha) -> Vec<Field> {
    let inks = &inks[..inks.len().min(MAX_INKS)];
    let n = inks.len();
    let abs = absorption(inks);
    let table = Table::build_scanline(abs.clone(), |r, g, b, state, first| {
        let t = target_ok(r, g, b);
        if first {
            let (c, _) = best_start(&abs, t, [1.0; 3], 12);
            *state = c;
            c
        } else {
            let e = solve(&abs, t, [1.0; 3], &mut state[..n], 8);
            if e > 0.008 {
                let mut alt = [0.35f32; MAX_INKS];
                if solve(&abs, t, [1.0; 3], &mut alt[..n], 10) < e {
                    *state = alt;
                }
            }
            *state
        }
    });
    table.apply(layer, alpha)
}

/// Coverage fields for cyan, magenta, yellow and black. `black` (0..1) is how much of
/// the shared gray component the black plate takes over from the colored inks.
pub fn cmyk(layer: &Layer, black: f32, alpha: Alpha) -> Vec<Field> {
    let process = inks::process_inks();
    let abs = absorption(&process);
    let cmy = [abs[0], abs[1], abs[2]];
    let ka = abs[3];
    let table = Table::build_scanline(abs.clone(), |r, g, b, state, first| {
        let k = black * (1.0 - r.max(g).max(b)).clamp(0.0, 1.0).powf(1.15);
        let fixed = [1.0 - k * ka[0], 1.0 - k * ka[1], 1.0 - k * ka[2]];
        let t = target_ok(r, g, b);
        if first {
            let (c, _) = best_start(&cmy, t, fixed, 12);
            *state = c;
        } else {
            solve(&cmy, t, fixed, &mut state[..3], 8);
        }
        [state[0], state[1], state[2], k, 0.0, 0.0]
    });
    table.apply(layer, alpha)
}

#[inline]
fn band(x: f32, lo: f32, hi: f32, feather: f32) -> f32 {
    smoothstep(lo - feather, lo + feather, x) * (1.0 - smoothstep(hi - feather, hi + feather, x))
}

#[derive(Clone, Copy)]
struct Sample {
    l: f32,
    a: f32,
    b: f32,
    c: f32,
    skin: f32,
    weight: f32,
}

#[derive(Clone, Copy)]
struct GamutPoint {
    l: f32,
    a: f32,
    b: f32,
    c: f32,
    green_dots: f32,
    chroma_dots: f32,
}

/// Builds the translucent-mixing gamut of `abs` inks on a uniform coverage grid of `steps`
/// per ink. Each point records its OKLab color plus green-ink and chromatic-ink dot load.
fn build_gamut(abs: &[[f32; 3]], ink_green: &[f32], ink_chroma: &[f32], steps: usize) -> Vec<GamutPoint> {
    let k = abs.len();
    let total = steps.pow(k as u32);
    let inv = 1.0 / (steps - 1).max(1) as f32;
    let mut pts = Vec::with_capacity(total);
    let mut idx = [0usize; 4];
    for _ in 0..total {
        let mut refl = [1.0f32; 3];
        let mut gd = 0.0f32;
        let mut cd = 0.0f32;
        for i in 0..k {
            let cov = idx[i] as f32 * inv;
            gd += cov * ink_green[i];
            cd += cov * ink_chroma[i];
            for ch in 0..3 {
                refl[ch] *= 1.0 - cov * abs[i][ch];
            }
        }
        let ok = linear_to_oklab(refl[0], refl[1], refl[2]);
        pts.push(GamutPoint {
            l: ok.l,
            a: ok.a,
            b: ok.b,
            c: (ok.a * ok.a + ok.b * ok.b).sqrt(),
            green_dots: gd,
            chroma_dots: cd,
        });
        for i in 0..k {
            idx[i] += 1;
            if idx[i] < steps {
                break;
            }
            idx[i] = 0;
        }
    }
    pts
}

/// Extracts perceptually weighted, hue-balanced OKLab samples from `layer` for ink selection.
/// Uses non-negative box averaging (avoiding Lanczos ringing into OKLab's cube root).
fn image_samples(layer: &Layer) -> Vec<Sample> {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let long = w.max(h);
    let k = (40.0 / long as f64).min(1.0);
    let nw = ((w as f64 * k).round() as usize).max(1);
    let nh = ((h as f64 * k).round() as usize).max(1);

    // First pass: box-average blocks, decode clamped RGB -> OKLab, detect memory colors
    // (skin, sky/blue, foliage/green), and count hue/lightness bins so dominant
    // backgrounds do not drown out subjects.
    struct Raw {
        ok: Oklab,
        c: f32,
        skin: f32,
        blue: f32,
        green: f32,
        alpha: f32,
        bin: usize,
    }
    let mut raw = Vec::with_capacity(nw * nh);
    let mut counts = [0.0f32; 15];
    for j in 0..nh {
        let y0 = j * h / nh;
        let y1 = ((j + 1) * h / nh).max(y0 + 1).min(h);
        for i in 0..nw {
            let x0 = i * w / nw;
            let x1 = ((i + 1) * w / nw).max(x0 + 1).min(w);
            let mut sum = [0.0f32; 4];
            let mut n_px = 0.0f32;
            for y in y0..y1 {
                let row = layer.row(y);
                for x in x0..x1 {
                    let p = &row[x * 4..x * 4 + 4];
                    sum[0] += p[0];
                    sum[1] += p[1];
                    sum[2] += p[2];
                    sum[3] += p[3];
                    n_px += 1.0;
                }
            }
            let a = (sum[3] / n_px).clamp(0.0, 1.0);
            if a <= 0.02 {
                continue;
            }
            let inv = 1.0 / sum[3].max(1e-6);
            let r = (sum[0] * inv).clamp(0.0, 1.0);
            let g = (sum[1] * inv).clamp(0.0, 1.0);
            let b = (sum[2] * inv).clamp(0.0, 1.0);
            let ok = linear_to_oklab(srgb_to_linear(r), srgb_to_linear(g), srgb_to_linear(b));
            let c = (ok.a * ok.a + ok.b * ok.b).sqrt();
            let hue = ok.b.atan2(ok.a).to_degrees().rem_euclid(360.0);
            let skin = band(ok.l, 0.28, 0.88, 0.08) * band(hue, 20.0, 75.0, 14.0) * band(c, 0.025, 0.17, 0.02);
            let blue = band(ok.l, 0.22, 0.88, 0.08) * band(hue, 205.0, 275.0, 18.0) * band(c, 0.025, 0.24, 0.02);
            let green = band(ok.l, 0.20, 0.78, 0.08) * band(hue, 115.0, 165.0, 16.0) * band(c, 0.03, 0.24, 0.02);
            let bin = if c < 0.03 { 12 + ((ok.l * 3.0) as usize).min(2) } else { ((hue / 30.0) as usize).min(11) };
            counts[bin] += a;
            raw.push(Raw { ok, c, skin, blue, green, alpha: a, bin });
        }
    }
    if raw.is_empty() {
        return Vec::new();
    }

    let inv_freqs: Vec<f32> = raw.iter().map(|r| counts[r.bin].max(1.0).powf(-0.65)).collect();
    let mean_if = inv_freqs.iter().sum::<f32>() / inv_freqs.len() as f32;
    let norm = if mean_if > 0.0 { 1.0 / mean_if } else { 1.0 };

    // Quantize into fine OKLab buckets so combo scoring is both fast and exact.
    let mut buckets: BTreeMap<(i32, i32, i32), [f32; 6]> = BTreeMap::new();
    for (r, &inv_f) in raw.iter().zip(&inv_freqs) {
        let dark_bg = (1.0 - smoothstep(0.14, 0.28, r.ok.l)) * (1.0 - smoothstep(0.015, 0.04, r.c));
        let w = r.alpha
            * (inv_f * norm * (1.0 + 14.0 * r.c.min(0.2)) * (1.0 - 0.50 * dark_bg)
                + 4.5 * r.skin
                + 6.5 * r.blue
                + 2.0 * r.green);
        let key = ((r.ok.l * 25.0).round() as i32, (r.ok.a * 40.0).round() as i32, (r.ok.b * 40.0).round() as i32);
        let acc = buckets.entry(key).or_insert([0.0; 6]);
        acc[0] += r.ok.l * w;
        acc[1] += r.ok.a * w;
        acc[2] += r.ok.b * w;
        acc[3] += r.c * w;
        acc[4] += r.skin * w;
        acc[5] += w;
    }
    buckets
        .into_values()
        .map(|acc| {
            let inv = 1.0 / acc[5].max(1e-12);
            Sample {
                l: acc[0] * inv,
                a: acc[1] * inv,
                b: acc[2] * inv,
                c: acc[3] * inv,
                skin: acc[4] * inv,
                weight: acc[5],
            }
        })
        .collect()
}

/// Perceptual score of one ink gamut against weighted image samples.
/// Penalizes green casts on warm/neutral tones, chroma collapse to mud,
/// green/teal ink halftoning across skin, and midtone grays built from vivid complements.
fn score_gamut(samples: &[Sample], gamut: &[GamutPoint]) -> f32 {
    let mut total = 0.0f32;
    for s in samples {
        let mut best = f32::INFINITY;
        let wa_neg = 3.5 + 14.0 * s.skin;
        let wa_pos = 3.5 - 1.5 * s.skin;
        let wb_neg = 3.5 - 1.2 * s.skin;
        let check_green = s.a > -0.015;
        let check_crush = s.c > 0.035;
        let crush_floor = s.c * 0.72;
        let crush_mult = 8.0 + 18.0 * s.skin;
        let check_skin_dots = s.skin > 0.01;
        let mid_neutral = (1.0 - smoothstep(0.01, 0.03, s.c)) * smoothstep(0.20, 0.30, s.l);
        for gp in gamut {
            let dl = gp.l - s.l;
            let da = gp.a - s.a;
            let db = gp.b - s.b;
            let wa = if da < 0.0 { wa_neg } else { wa_pos };
            let wb = if db < 0.0 { wb_neg } else { 3.5 };
            let mut cost = dl * dl + wa * da * da + wb * db * db;
            if check_green && gp.a < -0.010 {
                let g = -0.010 - gp.a;
                cost += 45.0 * g * g;
            }
            if check_crush && gp.c < crush_floor {
                let cr = crush_floor - gp.c;
                cost += crush_mult * cr * cr;
            }
            if check_skin_dots && gp.green_dots > 0.0 {
                cost += 25.0 * s.skin * gp.green_dots * gp.green_dots;
            }
            if mid_neutral > 0.0 && gp.chroma_dots > 0.12 {
                let cd = gp.chroma_dots - 0.12;
                cost += 0.12 * mid_neutral * cd * cd;
            }
            if cost < best {
                best = cost;
            }
        }
        total += s.weight * best;
    }
    total
}

/// Chooses `count` inks (1 to 4) from `palette` that best reproduce `layer`, ordered
/// lightest first (the order they should print in).
pub fn choose_inks(layer: &Layer, count: usize, palette: &[Color]) -> Vec<Color> {
    let count = count.clamp(1, 4).min(palette.len());
    let samples = image_samples(layer);
    if samples.is_empty() {
        let mut chosen: Vec<Color> = palette[..count].to_vec();
        chosen.sort_by(|a, b| luminance(*b).total_cmp(&luminance(*a)));
        return chosen;
    }

    let pal_abs = absorption(palette);
    let pal_ok: Vec<Oklab> = palette.iter().map(|c| c.to_oklab()).collect();
    let pal_green: Vec<f32> = pal_ok.iter().map(|ok| (-0.035 - ok.a).max(0.0)).collect();
    let pal_chroma: Vec<f32> = pal_ok.iter().map(|ok| (ok.a * ok.a + ok.b * ok.b).sqrt()).collect();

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

    let (coarse_steps, fine_steps) = match count {
        1 => (17, 17),
        2 => (11, 13),
        3 => (6, 8),
        _ => (4, 6),
    };
    let eval_combo = |combo: &[usize], steps: usize| {
        let abs: Vec<[f32; 3]> = combo.iter().map(|&i| pal_abs[i]).collect();
        let gd: Vec<f32> = combo.iter().map(|&i| pal_green[i]).collect();
        let cd: Vec<f32> = combo.iter().map(|&i| pal_chroma[i]).collect();
        let gamut = build_gamut(&abs, &gd, &cd, steps);
        score_gamut(&samples, &gamut)
    };

    let mut shortlist: Vec<usize> = (0..combos.len()).collect();
    if combos.len() > 24 && coarse_steps < fine_steps {
        let rough = par::map(combos.len(), |ci| eval_combo(&combos[ci], coarse_steps));
        shortlist.sort_by(|&a, &b| rough[a].total_cmp(&rough[b]));
        shortlist.truncate(16);
    }
    let scores = par::map(shortlist.len(), |k| eval_combo(&combos[shortlist[k]], fine_steps));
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
        let f = spot(&swatch(Color::rgb(enc[0], enc[1], enc[2])), &[pink, blue], Alpha::Fold);
        assert!(
            (f[0].data[5] - cp).abs() < 0.04 && (f[1].data[5] - cb).abs() < 0.04,
            "{} {}",
            f[0].data[5],
            f[1].data[5]
        );
    }

    #[test]
    fn cmyk_of_white_is_empty_and_black_uses_k() {
        let w = cmyk(&swatch(Color::WHITE), 1.0, Alpha::Fold);
        assert!(w.iter().all(|f| f.data[0] < 0.02));
        let b = cmyk(&swatch(Color::BLACK), 1.0, Alpha::Fold);
        assert!(b[3].data[0] > 0.95);
        let red = cmyk(&swatch(Color::rgb(0.9, 0.1, 0.1)), 1.0, Alpha::Fold);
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
