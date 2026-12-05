//! Seeded coherent noise: value, gradient, simplex, fBm and cellular (Worley).
//!
//! Coordinates are in lattice cells (one feature per unit). Gradient, value and
//! simplex noise return roughly `-1..1`. A [`Noise`] with a `period` wraps the lattice
//! so value, gradient, cellular and 2D simplex noise tile exactly with that period in
//! cells. Tiled 2D simplex noise is rotated and stretched by a few percent so its
//! triangular lattice repeats; 3D simplex noise ignores `period`.

use crate::rng::{hash2, hash3, unit_f32};

/// The kind of coherent noise.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum NoiseKind {
    /// Interpolated random values at lattice points.
    Value,
    /// Perlin-style interpolated gradients.
    Gradient,
    /// Simplex-lattice gradients (smooth, few directional artifacts).
    Simplex,
    /// Distance to the nearest feature point, remapped to `-1..1`.
    Cellular,
}

impl NoiseKind {
    /// Names used by ops, in a stable order.
    pub const NAMES: [&'static str; 4] = ["gradient", "value", "simplex", "cellular"];

    /// Looks up a kind by name.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "value" => Self::Value,
            "gradient" | "perlin" => Self::Gradient,
            "simplex" => Self::Simplex,
            "cellular" | "worley" => Self::Cellular,
            _ => return None,
        })
    }
}

/// A seeded noise source, optionally periodic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noise {
    /// Seed.
    pub seed: u64,
    /// Period in cells along x, y and z; 0 means no wrap.
    pub period: [i64; 3],
}

#[inline]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    a + (b - a) * t
}

#[inline]
fn split(x: f64) -> (i64, f32) {
    let f = x.floor();
    (f as i64, (x - f) as f32)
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

impl Noise {
    /// Non-periodic noise.
    pub const fn new(seed: u64) -> Self {
        Self { seed, period: [0; 3] }
    }

    /// Noise that repeats every `px` cells in x and `py` in y (and `pz` in z).
    pub const fn tiled(seed: u64, px: i64, py: i64, pz: i64) -> Self {
        Self { seed, period: [px, py, pz] }
    }

    #[inline]
    fn wrap(&self, i: i64, axis: usize) -> i64 {
        let p = self.period[axis];
        if p > 0 { i.rem_euclid(p) } else { i }
    }

    #[inline]
    fn h2(&self, i: i64, j: i64) -> u64 {
        hash2(self.seed, self.wrap(i, 0), self.wrap(j, 1))
    }

    #[inline]
    fn h3(&self, i: i64, j: i64, k: i64) -> u64 {
        hash3(self.seed, self.wrap(i, 0), self.wrap(j, 1), self.wrap(k, 2))
    }

    /// 2D value noise.
    pub fn value2(&self, x: f64, y: f64) -> f32 {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let v = |a, b| unit_f32(self.h2(a, b)) * 2.0 - 1.0;
        let (u, w) = (fade(fx), fade(fy));
        lerp(lerp(v(i, j), v(i + 1, j), u), lerp(v(i, j + 1), v(i + 1, j + 1), u), w)
    }

    /// 3D value noise.
    pub fn value3(&self, x: f64, y: f64, z: f64) -> f32 {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let (k, fz) = split(z);
        let v = |a, b, c| unit_f32(self.h3(a, b, c)) * 2.0 - 1.0;
        let (u, w, t) = (fade(fx), fade(fy), fade(fz));
        let p0 = lerp(lerp(v(i, j, k), v(i + 1, j, k), u), lerp(v(i, j + 1, k), v(i + 1, j + 1, k), u), w);
        let p1 =
            lerp(lerp(v(i, j, k + 1), v(i + 1, j, k + 1), u), lerp(v(i, j + 1, k + 1), v(i + 1, j + 1, k + 1), u), w);
        lerp(p0, p1, t)
    }

    /// 2D gradient (Perlin-style) noise.
    pub fn gradient2(&self, x: f64, y: f64) -> f32 {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let g = |a: i64, b: i64, dx: f32, dy: f32| {
            let gr = GRAD2[(self.h2(a, b) >> 61) as usize];
            gr[0] * dx + gr[1] * dy
        };
        let (u, w) = (fade(fx), fade(fy));
        let n = lerp(
            lerp(g(i, j, fx, fy), g(i + 1, j, fx - 1.0, fy), u),
            lerp(g(i, j + 1, fx, fy - 1.0), g(i + 1, j + 1, fx - 1.0, fy - 1.0), u),
            w,
        );
        n * std::f32::consts::SQRT_2
    }

    /// 3D gradient (Perlin-style) noise.
    pub fn gradient3(&self, x: f64, y: f64, z: f64) -> f32 {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let (k, fz) = split(z);
        let g = |a: i64, b: i64, c: i64, dx: f32, dy: f32, dz: f32| {
            let gr = GRAD3[(self.h3(a, b, c) >> 60) as usize];
            gr[0] * dx + gr[1] * dy + gr[2] * dz
        };
        let (u, w, t) = (fade(fx), fade(fy), fade(fz));
        let z0 = lerp(
            lerp(g(i, j, k, fx, fy, fz), g(i + 1, j, k, fx - 1.0, fy, fz), u),
            lerp(g(i, j + 1, k, fx, fy - 1.0, fz), g(i + 1, j + 1, k, fx - 1.0, fy - 1.0, fz), u),
            w,
        );
        let gz = fz - 1.0;
        let z1 = lerp(
            lerp(g(i, j, k + 1, fx, fy, gz), g(i + 1, j, k + 1, fx - 1.0, fy, gz), u),
            lerp(g(i, j + 1, k + 1, fx, fy - 1.0, gz), g(i + 1, j + 1, k + 1, fx - 1.0, fy - 1.0, gz), u),
            w,
        );
        lerp(z0, z1, t)
    }

    /// 2D simplex noise.
    pub fn simplex2(&self, x: f64, y: f64) -> f32 {
        const F2: f64 = 0.366_025_403_784_438_6; // (sqrt(3) - 1) / 2
        const G2: f64 = 0.211_324_865_405_187_1; // (3 - sqrt(3)) / 6
        // Tiling: the triangular lattice has rows along its edge vector e1 (length
        // sqrt(2/3)) and repeats across them every e1 + 2 e2 (length sqrt(2)), which is
        // perpendicular. Map x onto whole rows of e1 and y onto whole steps of e1 + 2 e2,
        // then reduce lattice indices by those two periods before hashing.
        let (px, py) = (self.period[0], self.period[1]);
        let tiled = px > 0 && py > 0;
        let (m, n) = if tiled {
            (
                ((px as f64) / (2.0f64 / 3.0).sqrt()).round().max(1.0),
                ((py as f64) / std::f64::consts::SQRT_2).round().max(1.0),
            )
        } else {
            (0.0, 0.0)
        };
        let (x, y) = if tiled {
            let u = x * m * (2.0f64 / 3.0).sqrt() / px as f64; // along e1
            let v = y * n * std::f64::consts::SQRT_2 / py as f64; // along e1 + 2 e2
            // Unit vectors of e1 and of e1 + 2 e2 in the unskewed plane.
            let a = (1.0 - G2) / (2.0f64 / 3.0).sqrt();
            let b = -G2 / (2.0f64 / 3.0).sqrt();
            let c = (1.0 - 3.0 * G2) / std::f64::consts::SQRT_2;
            let d = (2.0 - 3.0 * G2) / std::f64::consts::SQRT_2;
            (u * a + v * c, u * b + v * d)
        } else {
            (x, y)
        };
        let (mi, ni) = (m as i64, n as i64);
        let key = |a: i64, b: i64| {
            if tiled {
                let k = b.div_euclid(2 * ni);
                hash2(self.seed, (a - ni * k).rem_euclid(mi), b - 2 * ni * k)
            } else {
                hash2(self.seed, a, b)
            }
        };
        let s = (x + y) * F2;
        let i = (x + s).floor();
        let j = (y + s).floor();
        let t = (i + j) * G2;
        let x0 = (x - (i - t)) as f32;
        let y0 = (y - (j - t)) as f32;
        let (i1, j1) = if x0 > y0 { (1, 0) } else { (0, 1) };
        let x1 = x0 - i1 as f32 + G2 as f32;
        let y1 = y0 - j1 as f32 + G2 as f32;
        let x2 = x0 - 1.0 + 2.0 * G2 as f32;
        let y2 = y0 - 1.0 + 2.0 * G2 as f32;
        let (i, j) = (i as i64, j as i64);
        let corner = |a: i64, b: i64, dx: f32, dy: f32| {
            let t = 0.5 - dx * dx - dy * dy;
            if t <= 0.0 {
                return 0.0;
            }
            let gr = GRAD2[(key(a, b) >> 61) as usize];
            let t2 = t * t;
            t2 * t2 * (gr[0] * dx + gr[1] * dy)
        };
        let n = corner(i, j, x0, y0) + corner(i + i1, j + j1, x1, y1) + corner(i + 1, j + 1, x2, y2);
        n * 99.2
    }

    /// 3D simplex noise.
    pub fn simplex3(&self, x: f64, y: f64, z: f64) -> f32 {
        const F3: f64 = 1.0 / 3.0;
        const G3: f32 = 1.0 / 6.0;
        let s = (x + y + z) * F3;
        let (i, j, k) = ((x + s).floor(), (y + s).floor(), (z + s).floor());
        let t = (i + j + k) * G3 as f64;
        let x0 = (x - (i - t)) as f32;
        let y0 = (y - (j - t)) as f32;
        let z0 = (z - (k - t)) as f32;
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
        let corner = |o: [i64; 3], g: f32| {
            let dx = x0 - o[0] as f32 + g;
            let dy = y0 - o[1] as f32 + g;
            let dz = z0 - o[2] as f32 + g;
            let t = 0.6 - dx * dx - dy * dy - dz * dz;
            if t <= 0.0 {
                return 0.0;
            }
            let gr = GRAD3[(hash3(self.seed, i + o[0], j + o[1], k + o[2]) >> 60) as usize];
            let t2 = t * t;
            t2 * t2 * (gr[0] * dx + gr[1] * dy + gr[2] * dz)
        };
        let n = corner([0, 0, 0], 0.0) + corner(o1, G3) + corner(o2, 2.0 * G3) + corner([1, 1, 1], 3.0 * G3);
        n * 32.0
    }

    /// 2D cellular noise: distances to the nearest and second-nearest feature points,
    /// in cells (one jittered feature per cell).
    pub fn worley2(&self, x: f64, y: f64) -> [f32; 2] {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let mut best = [f32::MAX; 2];
        for dj in -1..=1 {
            for di in -1..=1 {
                let h = self.h2(i + di, j + dj);
                let px = di as f32 + unit_f32(h) - fx;
                let py = dj as f32 + unit_f32(h.rotate_left(24)) - fy;
                let d = px * px + py * py;
                if d < best[0] {
                    best = [d, best[0]];
                } else if d < best[1] {
                    best[1] = d;
                }
            }
        }
        [best[0].sqrt(), best[1].sqrt()]
    }

    /// 3D cellular noise: nearest and second-nearest feature distances in cells.
    pub fn worley3(&self, x: f64, y: f64, z: f64) -> [f32; 2] {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let (k, fz) = split(z);
        let mut best = [f32::MAX; 2];
        for dk in -1..=1 {
            for dj in -1..=1 {
                for di in -1..=1 {
                    let h = self.h3(i + di, j + dj, k + dk);
                    let px = di as f32 + unit_f32(h) - fx;
                    let py = dj as f32 + unit_f32(h.rotate_left(21)) - fy;
                    let pz = dk as f32 + unit_f32(h.rotate_left(42)) - fz;
                    let d = px * px + py * py + pz * pz;
                    if d < best[0] {
                        best = [d, best[0]];
                    } else if d < best[1] {
                        best[1] = d;
                    }
                }
            }
        }
        [best[0].sqrt(), best[1].sqrt()]
    }

    /// One octave of the given kind in 2D, roughly `-1..1`.
    #[inline]
    pub fn sample2(&self, kind: NoiseKind, x: f64, y: f64) -> f32 {
        match kind {
            NoiseKind::Value => self.value2(x, y),
            NoiseKind::Gradient => self.gradient2(x, y),
            NoiseKind::Simplex => self.simplex2(x, y),
            NoiseKind::Cellular => self.worley2(x, y)[0] * 2.0 - 1.0,
        }
    }

    /// One octave of the given kind in 3D, roughly `-1..1`.
    #[inline]
    pub fn sample3(&self, kind: NoiseKind, x: f64, y: f64, z: f64) -> f32 {
        match kind {
            NoiseKind::Value => self.value3(x, y, z),
            NoiseKind::Gradient => self.gradient3(x, y, z),
            NoiseKind::Simplex => self.simplex3(x, y, z),
            NoiseKind::Cellular => self.worley3(x, y, z)[0] * 2.0 - 1.0,
        }
    }

    /// Fractal sum of octaves in 2D, normalized to roughly `-1..1`.
    ///
    /// Octave `o` has frequency `2^o` and amplitude `gain^o`; each octave gets its own
    /// seed and, when tiled, a period scaled with its frequency so the sum still tiles.
    /// `octaves` may be fractional: the last octave fades in, which is how callers
    /// band-limit detail smoothly (see [`octaves_for`]).
    pub fn fbm2(&self, kind: NoiseKind, x: f64, y: f64, octaves: f32, gain: f32) -> f32 {
        let mut sum = 0.0;
        let mut norm = 0.0;
        let mut amp = 1.0;
        let mut freq = 1.0;
        let full = octaves.floor() as u32;
        let frac = octaves - full as f32;
        for o in 0..=full {
            let w = if o < full { 1.0 } else { frac };
            if w <= 0.0 {
                break;
            }
            let n = self.octave(o);
            sum += w * amp * n.sample2(kind, x * freq, y * freq);
            norm += w * amp;
            amp *= gain;
            freq *= 2.0;
        }
        if norm > 0.0 { sum / norm } else { 0.0 }
    }

    /// Fractal sum of octaves in 3D; see [`Noise::fbm2`].
    pub fn fbm3(&self, kind: NoiseKind, x: f64, y: f64, z: f64, octaves: f32, gain: f32) -> f32 {
        let mut sum = 0.0;
        let mut norm = 0.0;
        let mut amp = 1.0;
        let mut freq = 1.0;
        let full = octaves.floor() as u32;
        let frac = octaves - full as f32;
        for o in 0..=full {
            let w = if o < full { 1.0 } else { frac };
            if w <= 0.0 {
                break;
            }
            let n = self.octave(o);
            sum += w * amp * n.sample3(kind, x * freq, y * freq, z * freq);
            norm += w * amp;
            amp *= gain;
            freq *= 2.0;
        }
        if norm > 0.0 { sum / norm } else { 0.0 }
    }

    fn octave(&self, o: u32) -> Noise {
        let s = 1i64 << o;
        Noise {
            seed: crate::rng::mix64(self.seed ^ (o as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)),
            period: [self.period[0] * s, self.period[1] * s, self.period[2] * s],
        }
    }
}

/// How many octaves fit above the pixel frequency for a base feature size of
/// `cell_px` pixels: octaves stop where a cell would be smaller than two pixels.
/// Fractional, so detail fades out smoothly as density drops.
pub fn octaves_for(cell_px: f64, max_octaves: f32) -> f32 {
    let fit = (cell_px / 2.0).max(1.0).log2() as f32 + 1.0;
    fit.min(max_octaves).max(1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn ranges_and_determinism() {
        let n = Noise::new(3);
        for kind in [NoiseKind::Value, NoiseKind::Gradient, NoiseKind::Simplex, NoiseKind::Cellular] {
            let (mut lo, mut hi) = (f32::MAX, f32::MIN);
            for i in 0..20000 {
                let x = (i % 200) as f64 * 0.137;
                let y = (i / 200) as f64 * 0.191;
                let v = n.sample2(kind, x, y);
                let w = n.sample3(kind, x, y, 0.37 * x);
                lo = lo.min(v).min(w);
                hi = hi.max(v).max(w);
            }
            assert!(lo >= -1.2 && hi <= 1.2, "{kind:?} {lo} {hi}");
            assert!(hi - lo > 0.8, "{kind:?} too flat {lo} {hi}");
        }
        assert_eq!(
            n.fbm2(NoiseKind::Gradient, 1.3, 2.7, 4.5, 0.5),
            Noise::new(3).fbm2(NoiseKind::Gradient, 1.3, 2.7, 4.5, 0.5)
        );
        assert_ne!(n.gradient2(1.3, 2.7), Noise::new(4).gradient2(1.3, 2.7));
    }

    #[test]
    fn tiled_noise_repeats() {
        let n = Noise::tiled(9, 4, 3, 0);
        for kind in [NoiseKind::Value, NoiseKind::Gradient, NoiseKind::Cellular, NoiseKind::Simplex] {
            for &(x, y) in &[(0.3, 0.7), (1.9, 2.2), (3.99, 0.01)] {
                let a = n.fbm2(kind, x, y, 3.0, 0.5);
                let b = n.fbm2(kind, x + 4.0, y + 3.0, 3.0, 0.5);
                assert!((a - b).abs() < 1e-5, "{kind:?}");
            }
        }
    }
}
