//! Shared pieces: the pixel grid in inches, band-limited noise, raking light, and
//! small math helpers used by every paper op.

use doodla_core::Layer;
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::rng::{hash2, mix64, unit_f32};

/// The light's height above the sheet. Low, so the relief rakes.
const ELEVATION_DEG: f64 = 28.0;

/// A layer's pixel grid measured in inches, the unit every physical paper
/// property is written in.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Grid {
    /// Pixels across.
    pub w: usize,
    /// Pixels down.
    pub h: usize,
    /// Pixels per inch.
    pub ppi: f64,
    /// Inch position of the left edge of pixel 0.
    pub ox: f64,
    /// Inch position of the top edge of pixel 0.
    pub oy: f64,
    /// When tiling: the period in inches along x and y.
    pub tile: Option<(f64, f64)>,
}

impl Grid {
    /// The grid of `layer` with `inch` document units per inch. When tiling,
    /// positions are measured from the layer's own corner so the period is exact.
    pub fn of(layer: &Layer, inch: f64, tile: bool) -> Self {
        let ppi = layer.density * inch;
        let (w, h) = (layer.width, layer.height);
        if tile {
            Self { w, h, ppi, ox: 0.0, oy: 0.0, tile: Some((w as f64 / ppi, h as f64 / ppi)) }
        } else {
            Self { w, h, ppi, ox: layer.origin.0 / inch, oy: layer.origin.1 / inch, tile: None }
        }
    }

    /// Inch position of the center of pixel `(x, y)`.
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> (f64, f64) {
        (self.ox + (x as f64 + 0.5) / self.ppi, self.oy + (y as f64 + 0.5) / self.ppi)
    }

    /// Width and height in inches.
    pub fn size_in(&self) -> (f64, f64) {
        (self.w as f64 / self.ppi, self.h as f64 / self.ppi)
    }
}

/// Derives an independent seed for one component of a material.
#[inline]
pub(crate) fn sub_seed(seed: u64, stream: u64) -> u64 {
    mix64(seed ^ mix64(stream.wrapping_mul(0x2545_f491_4f6c_dd1d)))
}

/// Fractal noise with a feature size in inches, band-limited to the grid as pixels
/// would average it, and periodic when the grid tiles.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Nz {
    noise: Noise,
    kind: NoiseKind,
    fx: f64,
    fy: f64,
    octaves: f32,
    /// Pixels spanned by one first-octave cell (the quadratic mean of its two sides).
    cell_px: f64,
    gain: f32,
}

impl Nz {
    /// Noise whose largest features are `cell_x` by `cell_y` inches.
    pub fn new(
        g: &Grid,
        seed: u64,
        stream: u64,
        kind: NoiseKind,
        cell_x: f64,
        cell_y: f64,
        max_octaves: f32,
        gain: f32,
    ) -> Self {
        let s = sub_seed(seed, stream);
        let (fx, fy, noise) = match g.tile {
            Some((pw, ph)) => {
                let cx = (pw / cell_x).round().max(1.0);
                let cy = (ph / cell_y).round().max(1.0);
                (cx / pw, cy / ph, Noise::tiled(s, cx as i64, cy as i64, 0))
            }
            None => (1.0 / cell_x, 1.0 / cell_y, Noise::new(s)),
        };
        // A pixel average damps each axis separately, so an elongated cell loses as
        // much as a round one whose side is the quadratic mean of 1/side.
        let (ax, ay) = (cell_x.abs() * g.ppi, cell_y.abs() * g.ppi);
        let cell_px = (2.0 / (1.0 / (ax * ax).max(1e-12) + 1.0 / (ay * ay).max(1e-12))).sqrt();
        Self { noise, kind, fx, fy, octaves: max_octaves, cell_px, gain }
    }

    /// Value at an inch position, roughly `-1..1`.
    #[inline]
    pub fn at(&self, u: f64, v: f64) -> f32 {
        self.noise.fbm2_px(self.kind, u * self.fx, v * self.fy, self.octaves, self.cell_px, self.gain)
    }

    /// Value at an inch position with every feature `k` times smaller, roughly `-1..1`.
    #[inline]
    pub fn at_finer(&self, u: f64, v: f64, k: f64) -> f32 {
        let (x, y) = (u * k * self.fx, v * k * self.fy);
        self.noise.fbm2_px(self.kind, x, y, self.octaves, self.cell_px / k, self.gain)
    }
}

/// Sparse convolution noise: smooth rounded hills scattered on a jittered lattice,
/// two per cell, each with its own size and height. Periodic when the grid tiles.
/// Returns about `-1..1`, band-limited to the grid as pixels would average it.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Blobs {
    seed: u64,
    fx: f64,
    fy: f64,
    px: i64,
    py: i64,
    /// Share of the hills' swing a pixel keeps (see [`pixel_share`]).
    share: f32,
}

/// Mean of [`Blobs`] over the plane: two hills per cell, heights `0.45..1` and radii
/// `0.5..0.9` cells, each covering `pi r^2 / 3` of profile, less the offset.
const BLOBS_MEAN: f32 = 0.231;

/// How fast a one-pixel box average takes the hills' variance away, measured as for
/// the core noise kinds (`NoiseKind::softening`).
const BLOBS_SOFTENING: f32 = 1.45;

impl Blobs {
    /// Hills about `cell` inches apart.
    pub fn new(g: &Grid, seed: u64, stream: u64, cell: f64) -> Self {
        let seed = sub_seed(seed, stream);
        let share = pixel_share(cell * g.ppi, BLOBS_SOFTENING);
        match g.tile {
            Some((pw, ph)) => {
                let cx = (pw / cell).round().max(1.0);
                let cy = (ph / cell).round().max(1.0);
                Self { seed, fx: cx / pw, fy: cy / ph, px: cx as i64, py: cy as i64, share }
            }
            None => Self { seed, fx: 1.0 / cell, fy: 1.0 / cell, px: 0, py: 0, share },
        }
    }

    /// Height at an inch position, as a pixel there would show it.
    #[inline]
    pub fn at(&self, u: f64, v: f64) -> f32 {
        if self.share <= 0.0 {
            return BLOBS_MEAN;
        }
        let raw = self.raw(u, v);
        if self.share >= 1.0 { raw } else { BLOBS_MEAN + (raw - BLOBS_MEAN) * self.share }
    }

    /// Height at an inch position with every hill drawn.
    #[inline]
    fn raw(&self, u: f64, v: f64) -> f32 {
        let (x, y) = (u * self.fx, v * self.fy);
        let (fi, fj) = (x.floor(), y.floor());
        let (tx, ty) = ((x - fi) as f32, (y - fj) as f32);
        let (i, j) = (fi as i64, fj as i64);
        let mut s = 0.0;
        for dj in -1..=1i64 {
            let mut cj = j + dj;
            if self.py > 0 {
                cj = cj.rem_euclid(self.py);
            }
            let base_oy = dj as f32 - ty;
            for di in -1..=1i64 {
                let mut ci = i + di;
                if self.px > 0 {
                    ci = ci.rem_euclid(self.px);
                }
                let h = hash2(self.seed, ci, cj);
                let base_ox = di as f32 - tx;
                for k in 0..2u64 {
                    let hk = mix64(h ^ k.wrapping_mul(0x9e37_79b9_7f4a_7c15));
                    let ox = base_ox + unit_f32(hk);
                    let oy = base_oy + unit_f32(hk.rotate_left(17));
                    let raw_d2 = ox * ox + oy * oy;
                    if raw_d2 >= 0.81 {
                        continue;
                    }
                    let r = 0.5 + 0.4 * unit_f32(hk.rotate_left(34));
                    let r2 = r * r;
                    if raw_d2 < r2 {
                        let t = 1.0 - raw_d2 / r2;
                        s += (0.45 + 0.55 * unit_f32(hk.rotate_left(51))) * t * t;
                    }
                }
            }
        }
        (s - 0.62) * 1.6
    }
}

/// Jittered cellular lattice (Worley), periodic when the grid tiles.
/// Returns `(d1, d2, h1)`: distances (in cells) to the nearest and second-nearest
/// feature points, and the hash of the nearest feature.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Cells {
    seed: u64,
    fx: f64,
    fy: f64,
    px: i64,
    py: i64,
}

impl Cells {
    /// Cells about `cell_x` by `cell_y` inches.
    pub fn new(g: &Grid, seed: u64, stream: u64, cell_x: f64, cell_y: f64) -> Self {
        let seed = sub_seed(seed, stream);
        match g.tile {
            Some((pw, ph)) => {
                let cx = (pw / cell_x).round().max(1.0);
                let cy = (ph / cell_y).round().max(1.0);
                Self { seed, fx: cx / pw, fy: cy / ph, px: cx as i64, py: cy as i64 }
            }
            None => Self { seed, fx: 1.0 / cell_x, fy: 1.0 / cell_y, px: 0, py: 0 },
        }
    }

    /// Nearest distance, second-nearest distance (in cells), and nearest feature hash.
    #[inline]
    pub fn at(&self, u: f64, v: f64) -> (f32, f32, u64) {
        let (x, y) = (u * self.fx, v * self.fy);
        let (fi, fj) = (x.floor(), y.floor());
        let (tx, ty) = ((x - fi) as f32, (y - fj) as f32);
        let (i, j) = (fi as i64, fj as i64);
        let mut d1 = f32::MAX;
        let mut d2 = f32::MAX;
        let mut h1 = 0u64;
        for dj in -1..=1i64 {
            let mut cj = j + dj;
            if self.py > 0 {
                cj = cj.rem_euclid(self.py);
            }
            let base_oy = dj as f32 - ty;
            for di in -1..=1i64 {
                let mut ci = i + di;
                if self.px > 0 {
                    ci = ci.rem_euclid(self.px);
                }
                let h = hash2(self.seed, ci, cj);
                let ox = base_ox_val(di, tx, h);
                let oy = base_oy + 0.1 + 0.8 * unit_f32(h.rotate_left(23));
                let d = ox * ox + oy * oy;
                if d < d1 {
                    d2 = d1;
                    d1 = d;
                    h1 = h;
                } else if d < d2 {
                    d2 = d;
                }
            }
        }
        (d1.sqrt(), d2.sqrt(), h1)
    }
}

#[inline]
fn base_ox_val(di: i64, tx: f32, h: u64) -> f32 {
    di as f32 - tx + 0.1 + 0.8 * unit_f32(h)
}

/// 0 when a feature `size_px` pixels across is too small to draw, rising to 1 once
/// it is comfortably resolved. Used to fade detail out instead of aliasing.
#[inline]
pub(crate) fn resolve(size_px: f64) -> f32 {
    ((size_px - 1.5) / 2.5).clamp(0.0, 1.0) as f32
}

/// The share of a texture's swing that survives averaging over pixels when one of its
/// cells spans `px` pixels: `exp(-soft / (2 px^2))`, eased to exactly zero below 2% and
/// exactly one from 256 pixels up, as the core noise does it.
// TODO(consolidate): the core's `noise::pixel_share` is private; use it once exported.
pub(crate) fn pixel_share(px: f64, soft: f32) -> f32 {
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

/// A low raking light over a relief.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Light {
    lx: f32,
    ly: f32,
    lz: f32,
    strength: f32,
}

impl Light {
    /// Light coming from direction `angle` (radians, y down, 0 = from the right)
    /// with `strength` 0 (flat) to 1 (full raking contrast) and beyond.
    pub fn new(angle: f64, strength: f64) -> Self {
        let e = ELEVATION_DEG.to_radians();
        Self {
            lx: (angle.cos() * e.cos()) as f32,
            ly: (angle.sin() * e.cos()) as f32,
            lz: e.sin() as f32,
            strength: strength as f32,
        }
    }

    /// Unit vector in the sheet plane pointing toward the light.
    #[allow(dead_code)]
    pub fn dir(&self) -> (f32, f32) {
        let n = (self.lx * self.lx + self.ly * self.ly).sqrt().max(1e-6);
        (self.lx / n, self.ly / n)
    }

    /// Brightness factor of a surface with slopes `gx = dh/dx`, `gy = dh/dy`
    /// (inches of height per inch); 1 on a flat sheet.
    #[inline]
    pub fn shade(&self, gx: f32, gy: f32) -> f32 {
        let inv = 1.0 / (1.0 + gx * gx + gy * gy).sqrt();
        let lambert = ((-gx * self.lx - gy * self.ly + self.lz) * inv).max(0.0) / self.lz;
        // Soften the far side the way a wide light source and paper's own scatter do.
        let s = lambert.min(2.2);
        (1.0 + self.strength * (s - 1.0)).max(0.0)
    }
}

/// Slopes of a height buffer (inches) at pixel `(x, y)`, in inches per inch.
#[inline]
pub(crate) fn slopes(hbuf: &[f32], g: &Grid, x: usize, y: usize) -> (f32, f32) {
    let (w, h) = (g.w, g.h);
    let (xl, xr, dx, yu, yd, dy) = if g.tile.is_some() {
        ((x + w - 1) % w, (x + 1) % w, 2.0, (y + h - 1) % h, (y + 1) % h, 2.0)
    } else {
        let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
        let (yu, yd) = (y.saturating_sub(1), (y + 1).min(h - 1));
        (xl, xr, ((xr - xl) as f32).max(1.0), yu, yd, ((yd - yu) as f32).max(1.0))
    };
    let k = g.ppi as f32;
    let gx = (hbuf[y * w + xr] - hbuf[y * w + xl]) * k / dx;
    let gy = (hbuf[yd * w + x] - hbuf[yu * w + x]) * k / dy;
    (gx, gy)
}

/// sRGB-encoded 0..255 triple to linear 0..1.
pub(crate) fn lin3(c: [u8; 3]) -> [f32; 3] {
    [
        srgb_to_linear_fast(c[0] as f32 / 255.0),
        srgb_to_linear_fast(c[1] as f32 / 255.0),
        srgb_to_linear_fast(c[2] as f32 / 255.0),
    ]
}

/// Straight sRGB-encoded 0..1 triple to linear.
pub(crate) fn lin(c: [f32; 3]) -> [f32; 3] {
    [srgb_to_linear_fast(c[0]), srgb_to_linear_fast(c[1]), srgb_to_linear_fast(c[2])]
}

/// Linear triple to sRGB-encoded.
#[inline]
pub(crate) fn enc(c: [f32; 3]) -> [f32; 3] {
    [linear_to_srgb_fast(c[0]), linear_to_srgb_fast(c[1]), linear_to_srgb_fast(c[2])]
}

/// Smooth Hermite step.
#[inline]
pub(crate) fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Multiplies the straight color of every pixel by a per-pixel factor computed in
/// linear light, keeping alpha. `f(x, y)` returns an RGB factor.
#[allow(dead_code)]
pub(crate) fn multiply_linear(layer: &mut Layer, f: impl Fn(usize, usize) -> [f32; 3] + Sync + Send) {
    let w = layer.width;
    doodla_core::par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let px = &mut row[x * 4..x * 4 + 4];
            let a = px[3];
            if a <= 0.0 {
                continue;
            }
            let k = f(x, y);
            if k == [1.0; 3] {
                continue;
            }
            let inv = 1.0 / a;
            for c in 0..3 {
                // No upper clamp: highlights above 1 from earlier passes survive.
                let v = srgb_to_linear_fast((px[c] * inv).max(0.0)) * k[c];
                px[c] = linear_to_srgb_fast(v.max(0.0)) * a;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;

    fn blob_field(ppi: f64, cells: usize) -> Vec<f32> {
        let n = (cells as f64 * ppi) as usize;
        let g = Grid { w: n, h: n, ppi, ox: 0.0, oy: 0.0, tile: None };
        let b = Blobs::new(&g, 7, 14, 1.0);
        let mut f = vec![0.0f32; n * n];
        doodla_core::par::rows_mut(&mut f, n, |j, row| {
            for (i, o) in row.iter_mut().enumerate() {
                let (u, v) = g.at(i, j);
                *o = b.at(u, v);
            }
        });
        f
    }

    fn mean_var(f: &[f32]) -> (f64, f64) {
        let m = f.iter().map(|&v| v as f64).sum::<f64>() / f.len() as f64;
        (m, f.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / f.len() as f64)
    }

    #[test]
    fn low_density_hills_match_the_final_downsampled() {
        // Hills one inch apart over 48 inches, drawn at 32 pixels per cell; each lighter
        // grid must have the mean and the variance of that field averaged down to it.
        let (cells, top) = (48usize, 32.0);
        let fine = blob_field(top, cells);
        let n = cells * top as usize;
        for ppi in [8.0, 4.0, 2.0, 1.0] {
            let k = (top / ppi) as usize;
            let m = n / k;
            let mut down = vec![0.0f32; m * m];
            for (j, row) in down.chunks_exact_mut(m).enumerate() {
                for (i, o) in row.iter_mut().enumerate() {
                    let mut s = 0.0f64;
                    for b in 0..k {
                        for a in 0..k {
                            s += fine[(j * k + b) * n + i * k + a] as f64;
                        }
                    }
                    *o = (s / (k * k) as f64) as f32;
                }
            }
            let (m_want, v_want) = mean_var(&down);
            let (m_got, v_got) = mean_var(&blob_field(ppi, cells));
            assert!((m_got - m_want).abs() < 0.03 * v_want.sqrt(), "{ppi}: mean {m_got} vs {m_want}");
            // At one pixel per cell every sample falls at the same spot in its cell,
            // so only the mean is comparable there.
            if ppi > 1.0 {
                assert!((v_got / v_want - 1.0).abs() < 0.03, "{ppi}: variance {v_got} vs {v_want}");
            }
        }
    }
}
