//! Screens: how a continuous tone becomes ink dots.
//!
//! Every screen is a threshold function `s(x, y)` over the plate: ink goes where
//! `s < threshold(tone)`. The threshold comes from the measured distribution of `s`,
//! so the inked area equals the tone exactly for every dot shape. Edges are
//! antialiased analytically from the gradient of `s` (the signed distance to the dot
//! edge in pixels), with 2 x 2 supersampling when cells are small, so screens stay
//! free of aliasing moire at any density. When a cell or grain shrinks toward the
//! pixel size the screen fades into the continuous tone it averages to, which is
//! what a downsampled high-density render looks like.

use doodla_core::rng::{Rng, hash1};
use std::f32::consts::{PI, TAU};
use std::sync::OnceLock;

/// How tones are rendered on a plate.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ScreenKind {
    /// Line art: the art is thresholded at half coverage with clean edges.
    Solid,
    /// Amplitude-modulated dots on a regular grid.
    Halftone,
    /// A line screen: parallel lines whose width carries the tone.
    Lines,
    /// Frequency-modulated grain from a blue-noise threshold.
    Stochastic,
    /// No screen: ink strength follows the tone (dye, toner haze).
    Continuous,
}

/// Names of [`ScreenKind`] for op schemas.
pub const SCREEN_NAMES: &[&str] = &["solid", "halftone", "lines", "stochastic", "continuous"];

impl ScreenKind {
    /// Looks up a screen by name.
    pub fn from_name(s: &str) -> ScreenKind {
        match s {
            "halftone" => ScreenKind::Halftone,
            "lines" => ScreenKind::Lines,
            "stochastic" => ScreenKind::Stochastic,
            "continuous" => ScreenKind::Continuous,
            _ => ScreenKind::Solid,
        }
    }
}

/// Halftone dot shapes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dot {
    /// Round in highlights, a checkerboard at 50%, round holes in shadows.
    Round,
    /// Elongated dots that join into chains in the midtones.
    Ellipse,
    /// Squares that grow to fill the cell.
    Square,
    /// Diamonds that touch at their corners at 50%.
    Diamond,
    /// Parallel lines.
    Line,
}

/// Names of [`Dot`] for op schemas.
pub const DOT_NAMES: &[&str] = &["round", "ellipse", "square", "diamond", "line"];

impl Dot {
    /// Looks up a dot shape by name.
    pub fn from_name(s: &str) -> Dot {
        match s {
            "ellipse" => Dot::Ellipse,
            "square" => Dot::Square,
            "diamond" => Dot::Diamond,
            "line" => Dot::Line,
            _ => Dot::Round,
        }
    }

    fn index(self) -> usize {
        self as usize
    }
}

/// The spot function of a dot shape at cell coordinates `u, v` in `[-0.5, 0.5)`:
/// value in `0..1` (0 at the dot center) and its partial derivatives.
#[inline]
fn spot(dot: Dot, u: f32, v: f32) -> (f32, f32, f32) {
    match dot {
        Dot::Round => {
            let (su, cu) = (TAU * u).sin_cos();
            let (sv, cv) = (TAU * v).sin_cos();
            (0.5 - 0.25 * (cu + cv), 0.5 * PI * su, 0.5 * PI * sv)
        }
        Dot::Ellipse => {
            let (su, cu) = (TAU * u).sin_cos();
            let (sv, cv) = (TAU * v).sin_cos();
            (0.5 - 0.31 * cu - 0.19 * cv, 0.62 * PI * su, 0.38 * PI * sv)
        }
        Dot::Square => {
            if u.abs() >= v.abs() {
                (2.0 * u.abs(), 2.0 * u.signum(), 0.0)
            } else {
                (2.0 * v.abs(), 0.0, 2.0 * v.signum())
            }
        }
        Dot::Diamond => (u.abs() + v.abs(), u.signum(), v.signum()),
        Dot::Line => (2.0 * v.abs(), 0.0, 2.0 * v.signum()),
    }
}

const CAL_N: usize = 128;
const BINS: usize = 1024;

/// Calibrates `thr(tone)` for `tone` in `0..=1` so that the spatial mean of
/// `clamp(0.5 + (thr - s) * sharp / (g_unit * inv_scale).max(1e-6), 0, 1)` over all
/// `(s, g_unit)` samples equals `tone` exactly.
///
/// Each sample contributes a piecewise-linear ramp of slope `alpha = sharp / g`
/// between `a = s - 0.5 / alpha` and `b = s + 0.5 / alpha`. Accumulating breakpoint
/// steps on a fine threshold grid and integrating once gives the exact mean coverage
/// curve in O(N + BINS), which is then inverted into a `CAL_N + 1` table.
fn calibrate_lut(samples: &[(f32, f32)], inv_scale: f32, sharp: f32) -> [f32; CAL_N + 1] {
    const T_MIN: f32 = -1.0;
    const T_MAX: f32 = 2.0;
    const DT: f32 = (T_MAX - T_MIN) / BINS as f32;
    const INV_DT: f32 = BINS as f32 / (T_MAX - T_MIN);

    let mut slope_delta = [0.0f64; BINS + 2];
    let mut val_delta = [0.0f64; BINS + 2];
    let mut init_val = 0.0f64;
    let mut init_slope = 0.0f64;

    for &(s, g_unit) in samples {
        let g = (g_unit * inv_scale).max(1e-6);
        let alpha = (sharp / g) as f64;
        let half = 0.5 / alpha;
        let a = s as f64 - half;
        let b = s as f64 + half;

        if a < T_MIN as f64 {
            if b <= T_MIN as f64 {
                init_val += 1.0;
                continue;
            }
            init_val += (T_MIN as f64 - a) * alpha;
            init_slope += alpha;
        } else if a < T_MAX as f64 {
            let pos = (a - T_MIN as f64) * INV_DT as f64;
            let idx = (pos as usize).min(BINS - 1);
            let next_t = T_MIN as f64 + (idx + 1) as f64 * DT as f64;
            val_delta[idx + 1] += alpha * (next_t - a);
            slope_delta[idx + 1] += alpha;
        }

        if b < T_MAX as f64 {
            let pos = (b - T_MIN as f64) * INV_DT as f64;
            let idx = (pos as usize).min(BINS - 1);
            let next_t = T_MIN as f64 + (idx + 1) as f64 * DT as f64;
            val_delta[idx + 1] -= alpha * (next_t - b);
            slope_delta[idx + 1] -= alpha;
        }
    }

    let inv_n = 1.0 / samples.len().max(1) as f64;
    let mut cdf = [0.0f32; BINS + 1];
    let mut cur_val = init_val;
    let mut cur_slope = init_slope;
    cdf[0] = (cur_val * inv_n).clamp(0.0, 1.0) as f32;
    for j in 1..=BINS {
        cur_val += cur_slope * DT as f64 + val_delta[j];
        cur_slope += slope_delta[j];
        cdf[j] = (cur_val * inv_n).clamp(0.0, 1.0) as f32;
    }

    let mut lut = [0.0f32; CAL_N + 1];
    let mut j = 0usize;
    for (i, slot) in lut.iter_mut().enumerate() {
        let target = i as f32 / CAL_N as f32;
        if i == 0 {
            let mut k = 0;
            while k < BINS && cdf[k + 1] <= 0.0 {
                k += 1;
            }
            *slot = T_MIN + k as f32 * DT;
            continue;
        }
        if i == CAL_N {
            let mut k = BINS;
            while k > 0 && cdf[k - 1] >= 1.0 {
                k -= 1;
            }
            *slot = T_MIN + k as f32 * DT;
            continue;
        }
        while j + 1 < BINS && cdf[j + 1] < target {
            j += 1;
        }
        let c0 = cdf[j];
        let c1 = cdf[j + 1];
        let frac = if c1 > c0 + 1e-9 { ((target - c0) / (c1 - c0)).clamp(0.0, 1.0) } else { 0.0 };
        *slot = T_MIN + (j as f32 + frac) * DT;
    }
    lut
}

#[inline]
fn lut_at(lut: &[f32; CAL_N + 1], t: f32) -> f32 {
    let f = t.clamp(0.0, 1.0) * CAL_N as f32;
    let i = (f as usize).min(CAL_N - 1);
    let fr = f - i as f32;
    lut[i] + (lut[i + 1] - lut[i]) * fr
}

/// Interpolates a calibrated LUT from a sorted size grid without crossing the
/// supersampling split index `split` (`0..split` supersampled, `split..` direct).
fn interp_grid_lut(grid: &[f32], luts: &[[f32; CAL_N + 1]], split: usize, size: f32) -> [f32; CAL_N + 1] {
    let (lo_idx, hi_idx) = if size < grid[split] { (0, split - 1) } else { (split, grid.len() - 1) };
    if size <= grid[lo_idx] {
        return luts[lo_idx];
    }
    if size >= grid[hi_idx] {
        return luts[hi_idx];
    }
    let mut k = lo_idx;
    while k + 1 < hi_idx && grid[k + 1] < size {
        k += 1;
    }
    // Interpolate linearly in 1/size (which is proportional to the AA ramp width).
    let w0 = 1.0 / grid[k];
    let w1 = 1.0 / grid[k + 1];
    let w = 1.0 / size;
    let t = ((w - w0) / (w1 - w0)).clamp(0.0, 1.0);
    std::array::from_fn(|i| luts[k][i] + (luts[k + 1][i] - luts[k][i]) * t)
}

/// Cell-size grid for AM LUT calibration; split at index 7 (`cell = 8.0`).
const AM_CELLS: [f32; 14] = [1.6, 2.0, 2.5, 3.2, 4.0, 5.5, 7.99, 8.0, 10.0, 14.0, 20.0, 32.0, 64.0, 256.0];
const AM_SPLIT: usize = 7;

fn am_luts() -> &'static [[[f32; CAL_N + 1]; AM_CELLS.len()]; 5] {
    static L: OnceLock<[[[f32; CAL_N + 1]; AM_CELLS.len()]; 5]> = OnceLock::new();
    L.get_or_init(|| {
        const S: usize = 64;
        [Dot::Round, Dot::Ellipse, Dot::Square, Dot::Diamond, Dot::Line].map(|dot| {
            let samples: Vec<(f32, f32)> = if dot == Dot::Line {
                (0..256)
                    .map(|j| {
                        let w = (j as f32 + 0.5) / 256.0 - 0.5;
                        let (s, du, dv) = spot(dot, 0.0, w);
                        (s, (du * du + dv * dv).sqrt())
                    })
                    .collect()
            } else {
                let mut v = Vec::with_capacity(S * S);
                for j in 0..S {
                    for i in 0..S {
                        let u = (i as f32 + 0.5) / S as f32 - 0.5;
                        let w = (j as f32 + 0.5) / S as f32 - 0.5;
                        let (s, du, dv) = spot(dot, u, w);
                        v.push((s, (du * du + dv * dv).sqrt()));
                    }
                }
                v
            };
            std::array::from_fn(|ci| {
                let cell = AM_CELLS[ci];
                let sharp = if ci < AM_SPLIT { 2.0 } else { 1.0 };
                calibrate_lut(&samples, 1.0 / cell, sharp)
            })
        })
    })
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// An amplitude-modulated screen: a grid of dots `cell_px` pixels apart, turned by
/// `angle` radians.
#[derive(Clone, Copy, Debug)]
pub struct Am {
    cos: f32,
    sin: f32,
    inv_cell: f32,
    dot: Dot,
    supersample: bool,
    detail: f32,
    lut: [f32; CAL_N + 1],
}

impl Am {
    /// A screen with cells `cell_px` pixels wide at `angle`.
    pub fn new(dot: Dot, cell_px: f64, angle: f64) -> Self {
        let cell = cell_px.max(1e-3) as f32;
        let lut = interp_grid_lut(&AM_CELLS, &am_luts()[dot.index()], AM_SPLIT, cell);
        Self {
            cos: angle.cos() as f32,
            sin: angle.sin() as f32,
            inv_cell: 1.0 / cell,
            dot,
            supersample: cell < AM_CELLS[AM_SPLIT],
            detail: smoothstep(1.6, 3.2, cell),
            lut,
        }
    }

    #[inline]
    fn sample(&self, x: f32, y: f32, thr: f32, sharp: f32) -> f32 {
        let u = (x * self.cos + y * self.sin) * self.inv_cell;
        let v = (y * self.cos - x * self.sin) * self.inv_cell;
        let (s, du, dv) = spot(self.dot, u - u.floor() - 0.5, v - v.floor() - 0.5);
        let g = (du * du + dv * dv).sqrt() * self.inv_cell;
        (0.5 + (thr - s) * sharp / g.max(1e-6)).clamp(0.0, 1.0)
    }

    /// Ink coverage at plate pixel `(x, y)` for a tone in `0..1`.
    #[inline]
    pub fn coverage(&self, x: f32, y: f32, tone: f32) -> f32 {
        if tone <= 0.0 {
            return 0.0;
        }
        if tone >= 1.0 {
            return 1.0;
        }
        if self.detail <= 0.0 {
            return tone;
        }
        let thr = lut_at(&self.lut, tone);
        let c = if self.supersample {
            0.25 * (self.sample(x - 0.25, y - 0.25, thr, 2.0)
                + self.sample(x + 0.25, y - 0.25, thr, 2.0)
                + self.sample(x - 0.25, y + 0.25, thr, 2.0)
                + self.sample(x + 0.25, y + 0.25, thr, 2.0))
        } else {
            self.sample(x, y, thr, 1.0)
        };
        tone + (c - tone) * self.detail
    }
}

const BN: usize = 64;

/// A 64 x 64 tileable blue-noise threshold array (void and cluster), values are ranks
/// mapped to `(0, 1)`.
pub fn blue_noise() -> &'static [f32] {
    static B: OnceLock<Vec<f32>> = OnceLock::new();
    B.get_or_init(make_blue_noise)
}

fn make_blue_noise() -> Vec<f32> {
    const R: isize = 7;
    const SIGMA: f32 = 1.5;
    let n = BN * BN;
    let mut kernel = Vec::new();
    for dy in -R..=R {
        for dx in -R..=R {
            kernel.push((dx, dy, (-((dx * dx + dy * dy) as f32) / (2.0 * SIGMA * SIGMA)).exp()));
        }
    }
    let splat = |energy: &mut [f32], i: usize, sign: f32| {
        let (x, y) = ((i % BN) as isize, (i / BN) as isize);
        for &(dx, dy, w) in &kernel {
            let xx = (x + dx).rem_euclid(BN as isize) as usize;
            let yy = (y + dy).rem_euclid(BN as isize) as usize;
            energy[yy * BN + xx] += sign * w;
        }
    };
    let tightest = |energy: &[f32], on: &[bool]| {
        (0..n).filter(|&i| on[i]).max_by(|&a, &b| energy[a].total_cmp(&energy[b]).then(b.cmp(&a)))
    };
    let loosest = |energy: &[f32], on: &[bool]| {
        (0..n).filter(|&i| !on[i]).min_by(|&a, &b| energy[a].total_cmp(&energy[b]).then(a.cmp(&b)))
    };

    // Initial pattern: 10% of cells, then relaxed until the tightest cluster is the
    // largest void.
    let mut rng = Rng::new(0x5ee_d0d1a, 1);
    let mut on = vec![false; n];
    let mut energy = vec![0.0f32; n];
    let mut count = 0;
    while count < n / 10 {
        let i = rng.below(n as u64) as usize;
        if !on[i] {
            on[i] = true;
            splat(&mut energy, i, 1.0);
            count += 1;
        }
    }
    for _ in 0..n {
        let Some(t) = tightest(&energy, &on) else { break };
        on[t] = false;
        splat(&mut energy, t, -1.0);
        let Some(v) = loosest(&energy, &on) else { break };
        if v == t {
            on[t] = true;
            splat(&mut energy, t, 1.0);
            break;
        }
        on[v] = true;
        splat(&mut energy, v, 1.0);
    }
    let mut rank = vec![0usize; n];
    // Phase one: rank the initial points by removing tightest clusters.
    {
        let mut on1 = on.clone();
        let mut e1 = energy.clone();
        let mut k = count;
        while k > 0 {
            let t = tightest(&e1, &on1).expect("points remain");
            on1[t] = false;
            splat(&mut e1, t, -1.0);
            k -= 1;
            rank[t] = k;
        }
    }
    // Phase two: fill the largest voids.
    let mut k = count;
    while k < n {
        let v = loosest(&energy, &on).expect("voids remain");
        on[v] = true;
        splat(&mut energy, v, 1.0);
        rank[v] = k;
        k += 1;
    }
    rank.into_iter().map(|r| (r as f32 + 0.5) / n as f32).collect()
}

/// Grain-size grid for FM LUT calibration; split at index 6 (`grain = 4.0`).
const FM_GRAINS: [f32; 12] = [0.6, 0.9, 1.3, 1.8, 2.5, 3.99, 4.0, 5.5, 8.0, 12.0, 20.0, 48.0];
const FM_SPLIT: usize = 6;

fn fm_luts() -> &'static [[f32; CAL_N + 1]; FM_GRAINS.len()] {
    static L: OnceLock<[[f32; CAL_N + 1]; FM_GRAINS.len()]> = OnceLock::new();
    L.get_or_init(|| {
        let bn = blue_noise();
        const SUB: usize = 8;
        let mut samples = Vec::with_capacity(BN * BN * SUB * SUB);
        for j in 0..BN * SUB {
            for i in 0..BN * SUB {
                let x = (i as f32 + 0.5) / SUB as f32;
                let y = (j as f32 + 0.5) / SUB as f32;
                let (s, dx, dy) = bilinear(bn, x, y);
                samples.push((s, (dx * dx + dy * dy).sqrt()));
            }
        }
        std::array::from_fn(|gi| {
            let grain = FM_GRAINS[gi];
            let sharp = if gi < FM_SPLIT { 2.0 } else { 1.0 };
            calibrate_lut(&samples, 1.0 / grain, sharp)
        })
    })
}

/// Bilinear sample of the periodic blue-noise array and its gradient.
#[inline]
fn bilinear(bn: &[f32], x: f32, y: f32) -> (f32, f32, f32) {
    let (x0, y0) = (x.floor(), y.floor());
    let (fx, fy) = (x - x0, y - y0);
    let i0 = (x0 as i64).rem_euclid(BN as i64) as usize;
    let j0 = (y0 as i64).rem_euclid(BN as i64) as usize;
    let (i1, j1) = ((i0 + 1) % BN, (j0 + 1) % BN);
    let (a, b) = (bn[j0 * BN + i0], bn[j0 * BN + i1]);
    let (c, d) = (bn[j1 * BN + i0], bn[j1 * BN + i1]);
    let top = a + (b - a) * fx;
    let bot = c + (d - c) * fx;
    let v = top + (bot - top) * fy;
    let dx = (b - a) + ((d - c) - (b - a)) * fy;
    let dy = bot - top;
    (v, dx, dy)
}

/// A stochastic (frequency-modulated) screen: blue-noise grains `grain_px` pixels
/// across, placed by `seed`.
#[derive(Clone, Copy, Debug)]
pub struct Fm {
    inv_grain: f32,
    off: (f32, f32),
    swap: bool,
    supersample: bool,
    detail: f32,
    lut: [f32; CAL_N + 1],
}

impl Fm {
    /// A grain screen; different seeds give independent grain.
    pub fn new(grain_px: f64, seed: u64) -> Self {
        let grain = grain_px.max(1e-3) as f32;
        let lut = interp_grid_lut(&FM_GRAINS, fm_luts(), FM_SPLIT, grain);
        let h = hash1(seed, 0x6a1);
        Self {
            inv_grain: 1.0 / grain,
            off: ((h & 63) as f32, ((h >> 8) & 63) as f32),
            swap: (h >> 16) & 1 == 1,
            supersample: grain < FM_GRAINS[FM_SPLIT],
            detail: smoothstep(0.6, 1.6, grain),
            lut,
        }
    }

    /// Ink coverage at plate pixel `(x, y)` for a tone in `0..1`.
    #[inline]
    pub fn coverage(&self, x: f32, y: f32, tone: f32) -> f32 {
        if tone <= 0.0 {
            return 0.0;
        }
        if tone >= 1.0 {
            return 1.0;
        }
        if self.detail <= 0.0 {
            return tone;
        }
        let thr = lut_at(&self.lut, tone);
        let c = if self.supersample {
            0.25 * (self.sample(x - 0.25, y - 0.25, thr, 2.0)
                + self.sample(x + 0.25, y - 0.25, thr, 2.0)
                + self.sample(x - 0.25, y + 0.25, thr, 2.0)
                + self.sample(x + 0.25, y + 0.25, thr, 2.0))
        } else {
            self.sample(x, y, thr, 1.0)
        };
        tone + (c - tone) * self.detail
    }

    #[inline]
    fn sample(&self, x: f32, y: f32, thr: f32, sharp: f32) -> f32 {
        let (mut u, mut v) = (x * self.inv_grain + self.off.0, y * self.inv_grain + self.off.1);
        if self.swap {
            std::mem::swap(&mut u, &mut v);
        }
        let (s, du, dv) = bilinear(blue_noise(), u, v);
        let g = (du * du + dv * dv).sqrt() * self.inv_grain;
        (0.5 + (thr - s) * sharp / g.max(1e-6)).clamp(0.0, 1.0)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn mean_cover(f: impl Fn(f32, f32) -> f32) -> f32 {
        let mut s = 0.0;
        for y in 0..200 {
            for x in 0..200 {
                s += f(x as f32 + 0.5, y as f32 + 0.5);
            }
        }
        s / 40000.0
    }

    #[test]
    fn halftone_area_matches_tone_for_every_dot() {
        for dot in [Dot::Round, Dot::Ellipse, Dot::Square, Dot::Diamond, Dot::Line] {
            for cell in [3.0, 7.0, 13.0] {
                let am = Am::new(dot, cell, 0.4);
                for t in [0.05f32, 0.1, 0.3, 0.5, 0.8, 0.9, 0.95] {
                    let m = mean_cover(|x, y| am.coverage(x, y, t));
                    assert!((m - t).abs() < 0.004, "{dot:?} cell {cell} tone {t}: {m}");
                }
            }
        }
    }

    #[test]
    fn grain_area_matches_tone_and_is_binary_ish() {
        for grain in [1.8, 3.0, 6.0] {
            let fm = Fm::new(grain, 5);
            for t in [0.05f32, 0.1, 0.5, 0.85, 0.9, 0.95] {
                let m = mean_cover(|x, y| fm.coverage(x, y, t));
                assert!((m - t).abs() < 0.005, "grain {grain} tone {t}: {m}");
            }
        }
        let fm = Fm::new(3.0, 5);
        let mid = mean_cover(|x, y| {
            let c = fm.coverage(x, y, 0.5);
            if c > 0.05 && c < 0.95 { 1.0 } else { 0.0 }
        });
        assert!(mid < 0.5, "too much gray in a grain screen: {mid}");
    }

    #[test]
    fn blue_noise_is_a_permutation() {
        let bn = blue_noise();
        let mut r: Vec<usize> = bn.iter().map(|v| (v * (BN * BN) as f32) as usize).collect();
        r.sort();
        assert!(r.iter().enumerate().all(|(i, &v)| i == v));
    }
}
