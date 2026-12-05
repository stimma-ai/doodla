//! Seeded coherent noise: value, gradient, simplex, fBm and cellular (Worley).
//!
//! Coordinates are in lattice cells (one feature per unit). Gradient, value and
//! simplex noise return roughly `-1..1`. A [`Noise`] with a `period` wraps the lattice
//! so value, gradient, cellular and 2D simplex noise tile exactly with that period in
//! cells. Tiled 2D simplex noise is rotated and stretched by a few percent so its
//! triangular lattice repeats; 3D simplex noise ignores `period`.

use crate::rng::{mix64, unit_f32};
use crate::simd::MulAdd;

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
const K_Y: u64 = 0xd6e8_feb8_6659_fd93;
const K_Z: u64 = 0xa076_1d64_78bd_642f;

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

    /// The mean of one octave over the plane: what an octave too fine to draw
    /// averages to. Zero except for cellular noise, whose remapped distance to the
    /// nearest feature leans negative.
    #[inline]
    pub fn mean(self) -> f32 {
        match self {
            Self::Cellular => CELLULAR_MEAN,
            _ => 0.0,
        }
    }

    /// How fast averaging over pixels takes this kind's variance away: a one-pixel box
    /// average keeps about `exp(-softening / px^2)` of an octave's variance when one
    /// of its cells spans `px` pixels. Measured from each kind's own lattice in the
    /// tests (simplex cells are the finest-grained, value noise the smoothest).
    #[inline]
    pub fn softening(self) -> f32 {
        match self {
            Self::Value => 0.56,
            Self::Gradient => 1.34,
            Self::Simplex => 3.38,
            Self::Cellular => 1.87,
        }
    }
}

/// Mean of `2 F1 - 1` for one jittered feature per cell, measured in the tests.
const CELLULAR_MEAN: f32 = -0.141;

/// A seeded noise source, optionally periodic.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Noise {
    /// Seed.
    pub seed: u64,
    /// Period in cells along x, y and z; 0 means no wrap.
    pub period: [i64; 3],
}

#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    (b - a).madd(t, a)
}

#[inline(always)]
fn split(x: f64) -> (i64, f32) {
    let f = crate::simd::fast_floor(x);
    (f as i64, (x - f) as f32)
}

#[inline(always)]
fn wrap_pair(i: i64, p: i64) -> (i64, i64) {
    if p <= 0 {
        (i, i.wrapping_add(1))
    } else {
        let i0 = i.rem_euclid(p);
        let i1 = if i0 + 1 == p { 0 } else { i0 + 1 };
        (i0, i1)
    }
}

#[inline(always)]
fn wrap_triple(i: i64, p: i64) -> [i64; 3] {
    if p <= 0 {
        [i.wrapping_sub(1), i, i.wrapping_add(1)]
    } else if p == 1 {
        [0, 0, 0]
    } else {
        let i0 = i.rem_euclid(p);
        let im1 = if i0 == 0 { p - 1 } else { i0 - 1 };
        let ip1 = if i0 + 1 == p { 0 } else { i0 + 1 };
        [im1, i0, ip1]
    }
}

#[inline(always)]
fn seed_key(seed: u64) -> u64 {
    mix64(seed.wrapping_add(GOLDEN))
}

#[inline(always)]
fn hash_x(skey: u64, x: i64) -> u64 {
    mix64(skey ^ (x as u64).wrapping_mul(GOLDEN))
}

#[inline(always)]
fn hash_xy(hx: u64, ym: u64) -> u64 {
    mix64(hx ^ ym)
}

#[inline(always)]
fn hash_xyz(hxy: u64, zm: u64) -> u64 {
    mix64(hxy ^ zm)
}

#[inline(always)]
fn grad2_dot(h: u64, dx: f32, dy: f32) -> f32 {
    let gr = GRAD2[(h >> 61) as usize];
    gr[0].madd(dx, gr[1] * dy)
}

#[inline(always)]
fn grad3_dot(h: u64, dx: f32, dy: f32, dz: f32) -> f32 {
    let gr = GRAD3[(h >> 60) as usize];
    gr[0].madd(dx, gr[1].madd(dy, gr[2] * dz))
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

    /// 2D value noise.
    #[inline]
    pub fn value2(&self, x: f64, y: f64) -> f32 {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let (i0, i1) = wrap_pair(i, self.period[0]);
        let (j0, j1) = wrap_pair(j, self.period[1]);
        let sk = seed_key(self.seed);
        let hx0 = hash_x(sk, i0);
        let hx1 = hash_x(sk, i1);
        let ym0 = (j0 as u64).wrapping_mul(K_Y);
        let ym1 = (j1 as u64).wrapping_mul(K_Y);
        let v00 = unit_f32(hash_xy(hx0, ym0));
        let v10 = unit_f32(hash_xy(hx1, ym0));
        let v01 = unit_f32(hash_xy(hx0, ym1));
        let v11 = unit_f32(hash_xy(hx1, ym1));
        let (u, w) = (fade(fx), fade(fy));
        lerp(lerp(v00, v10, u), lerp(v01, v11, u), w) * 2.0 - 1.0
    }

    /// 3D value noise.
    #[inline]
    pub fn value3(&self, x: f64, y: f64, z: f64) -> f32 {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let (k, fz) = split(z);
        let (i0, i1) = wrap_pair(i, self.period[0]);
        let (j0, j1) = wrap_pair(j, self.period[1]);
        let (k0, k1) = wrap_pair(k, self.period[2]);
        let sk = seed_key(self.seed);
        let hx0 = hash_x(sk, i0);
        let hx1 = hash_x(sk, i1);
        let ym0 = (j0 as u64).wrapping_mul(K_Y);
        let ym1 = (j1 as u64).wrapping_mul(K_Y);
        let zm0 = (k0 as u64).wrapping_mul(K_Z);
        let zm1 = (k1 as u64).wrapping_mul(K_Z);
        let h00 = hash_xy(hx0, ym0);
        let h10 = hash_xy(hx1, ym0);
        let h01 = hash_xy(hx0, ym1);
        let h11 = hash_xy(hx1, ym1);
        let (u, w, t) = (fade(fx), fade(fy), fade(fz));
        let p0 = lerp(
            lerp(unit_f32(hash_xyz(h00, zm0)), unit_f32(hash_xyz(h10, zm0)), u),
            lerp(unit_f32(hash_xyz(h01, zm0)), unit_f32(hash_xyz(h11, zm0)), u),
            w,
        );
        let p1 = lerp(
            lerp(unit_f32(hash_xyz(h00, zm1)), unit_f32(hash_xyz(h10, zm1)), u),
            lerp(unit_f32(hash_xyz(h01, zm1)), unit_f32(hash_xyz(h11, zm1)), u),
            w,
        );
        lerp(p0, p1, t) * 2.0 - 1.0
    }

    /// 2D gradient (Perlin-style) noise.
    #[inline]
    pub fn gradient2(&self, x: f64, y: f64) -> f32 {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let (i0, i1) = wrap_pair(i, self.period[0]);
        let (j0, j1) = wrap_pair(j, self.period[1]);
        let sk = seed_key(self.seed);
        let hx0 = hash_x(sk, i0);
        let hx1 = hash_x(sk, i1);
        let ym0 = (j0 as u64).wrapping_mul(K_Y);
        let ym1 = (j1 as u64).wrapping_mul(K_Y);
        let fx1 = fx - 1.0;
        let fy1 = fy - 1.0;
        let (u, w) = (fade(fx), fade(fy));
        let n = lerp(
            lerp(grad2_dot(hash_xy(hx0, ym0), fx, fy), grad2_dot(hash_xy(hx1, ym0), fx1, fy), u),
            lerp(grad2_dot(hash_xy(hx0, ym1), fx, fy1), grad2_dot(hash_xy(hx1, ym1), fx1, fy1), u),
            w,
        );
        n * std::f32::consts::SQRT_2
    }

    /// 3D gradient (Perlin-style) noise.
    #[inline]
    pub fn gradient3(&self, x: f64, y: f64, z: f64) -> f32 {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let (k, fz) = split(z);
        let (i0, i1) = wrap_pair(i, self.period[0]);
        let (j0, j1) = wrap_pair(j, self.period[1]);
        let (k0, k1) = wrap_pair(k, self.period[2]);
        let sk = seed_key(self.seed);
        let hx0 = hash_x(sk, i0);
        let hx1 = hash_x(sk, i1);
        let ym0 = (j0 as u64).wrapping_mul(K_Y);
        let ym1 = (j1 as u64).wrapping_mul(K_Y);
        let zm0 = (k0 as u64).wrapping_mul(K_Z);
        let zm1 = (k1 as u64).wrapping_mul(K_Z);
        let h00 = hash_xy(hx0, ym0);
        let h10 = hash_xy(hx1, ym0);
        let h01 = hash_xy(hx0, ym1);
        let h11 = hash_xy(hx1, ym1);
        let (fx1, fy1, fz1) = (fx - 1.0, fy - 1.0, fz - 1.0);
        let (u, w, t) = (fade(fx), fade(fy), fade(fz));
        let z0 = lerp(
            lerp(grad3_dot(hash_xyz(h00, zm0), fx, fy, fz), grad3_dot(hash_xyz(h10, zm0), fx1, fy, fz), u),
            lerp(grad3_dot(hash_xyz(h01, zm0), fx, fy1, fz), grad3_dot(hash_xyz(h11, zm0), fx1, fy1, fz), u),
            w,
        );
        let z1 = lerp(
            lerp(grad3_dot(hash_xyz(h00, zm1), fx, fy, fz1), grad3_dot(hash_xyz(h10, zm1), fx1, fy, fz1), u),
            lerp(grad3_dot(hash_xyz(h01, zm1), fx, fy1, fz1), grad3_dot(hash_xyz(h11, zm1), fx1, fy1, fz1), u),
            w,
        );
        lerp(z0, z1, t)
    }

    /// 2D simplex noise.
    #[inline]
    pub fn simplex2(&self, x: f64, y: f64) -> f32 {
        const F2: f64 = 0.366_025_403_784_438_6; // (sqrt(3) - 1) / 2
        const G2: f64 = 0.211_324_865_405_187_1; // (3 - sqrt(3)) / 6
        const G2_F32: f32 = G2 as f32;
        const INV_SQRT_2_3: f64 = 1.224_744_871_391_589; // 1 / sqrt(2/3)
        const INV_SQRT_2: f64 = std::f64::consts::FRAC_1_SQRT_2;

        let (px, py) = (self.period[0], self.period[1]);
        let sk = seed_key(self.seed);
        if px <= 0 && py <= 0 {
            let s = (x + y) * F2;
            let fi = crate::simd::fast_floor(x + s);
            let fj = crate::simd::fast_floor(y + s);
            let t = (fi + fj) * G2;
            let x0 = (x - (fi - t)) as f32;
            let y0 = (y - (fj - t)) as f32;
            let upper = x0 > y0;
            let (x1, y1) = if upper { (x0 - 1.0 + G2_F32, y0 + G2_F32) } else { (x0 + G2_F32, y0 - 1.0 + G2_F32) };
            let x2 = x0 - 1.0 + 2.0 * G2_F32;
            let y2 = y0 - 1.0 + 2.0 * G2_F32;

            let i = fi as i64;
            let j = fj as i64;
            let t0 = 0.5 - x0 * x0 - y0 * y0;
            let t1 = 0.5 - x1 * x1 - y1 * y1;
            let t2 = 0.5 - x2 * x2 - y2 * y2;

            // Only two unique x coordinates (`i` and `i + 1`) across all three corners.
            let hx0 = hash_x(sk, i);
            let hx1 = hash_x(sk, i.wrapping_add(1));
            let ym0 = (j as u64).wrapping_mul(K_Y);
            let ym1 = (j.wrapping_add(1) as u64).wrapping_mul(K_Y);

            let mut n = 0.0f32;
            if t0 > 0.0 {
                let tt = t0 * t0;
                n += tt * tt * grad2_dot(hash_xy(hx0, ym0), x0, y0);
            }
            if t1 > 0.0 {
                let tt = t1 * t1;
                let h = if upper { hash_xy(hx1, ym0) } else { hash_xy(hx0, ym1) };
                n += tt * tt * grad2_dot(h, x1, y1);
            }
            if t2 > 0.0 {
                let tt = t2 * t2;
                n += tt * tt * grad2_dot(hash_xy(hx1, ym1), x2, y2);
            }
            return n * 99.2;
        }

        // Tiling: the triangular lattice has rows along its edge vector e1 (length
        // sqrt(2/3)) and repeats across them every e1 + 2 e2 (length sqrt(2)), which is
        // perpendicular. Map x onto whole rows of e1 and y onto whole steps of e1 + 2 e2,
        // then reduce lattice indices by those two periods before hashing.
        // An axis without a period keeps the same scale and is not reduced.
        let (m, sx) = if px > 0 {
            let m = (px as f64 * INV_SQRT_2_3).round().max(1.0);
            (m, x * (m / px as f64))
        } else {
            (0.0, x * INV_SQRT_2_3)
        };
        let (n_p, sy) = if py > 0 {
            let n_p = (py as f64 * INV_SQRT_2).round().max(1.0);
            (n_p, y * (n_p / py as f64))
        } else {
            (0.0, y * INV_SQRT_2)
        };
        let tx = sx * (1.0 - G2) + sy * (1.0 - 3.0 * G2);
        let ty = sx * (-G2) + sy * (2.0 - 3.0 * G2);

        let (mi, ni) = (m as i64, n_p as i64);
        let two_ni = 2 * ni;
        let s = (tx + ty) * F2;
        let fi = crate::simd::fast_floor(tx + s);
        let fj = crate::simd::fast_floor(ty + s);
        let t = (fi + fj) * G2;
        let x0 = (tx - (fi - t)) as f32;
        let y0 = (ty - (fj - t)) as f32;
        let (i1, j1) = if x0 > y0 { (1, 0) } else { (0, 1) };
        let x1 = x0 - i1 as f32 + G2_F32;
        let y1 = y0 - j1 as f32 + G2_F32;
        let x2 = x0 - 1.0 + 2.0 * G2_F32;
        let y2 = y0 - 1.0 + 2.0 * G2_F32;
        let (i, j) = (fi as i64, fj as i64);
        let corner = |a: i64, b: i64, dx: f32, dy: f32| {
            let t = 0.5 - dx * dx - dy * dy;
            if t <= 0.0 {
                return 0.0;
            }
            let k = if two_ni > 0 { b.div_euclid(two_ni) } else { 0 };
            let a = a - ni * k;
            let a = if mi > 0 { a.rem_euclid(mi) } else { a };
            let h = hash_xy(hash_x(sk, a), ((b - two_ni * k) as u64).wrapping_mul(K_Y));
            let t2 = t * t;
            t2 * t2 * grad2_dot(h, dx, dy)
        };
        let n = corner(i, j, x0, y0) + corner(i + i1, j + j1, x1, y1) + corner(i + 1, j + 1, x2, y2);
        n * 99.2
    }

    /// 3D simplex noise. The skewed 3D simplex lattice does not repeat on whole cells,
    /// so tiled noise (any period set) uses [`Noise::gradient3`], which tiles exactly.
    #[inline]
    pub fn simplex3(&self, x: f64, y: f64, z: f64) -> f32 {
        if self.period.iter().any(|&p| p > 0) {
            return self.gradient3(x, y, z);
        }
        const F3: f64 = 1.0 / 3.0;
        const G3: f32 = 1.0 / 6.0;
        let s = (x + y + z) * F3;
        let ff = crate::simd::fast_floor;
        let (fi, fj, fk) = (ff(x + s), ff(y + s), ff(z + s));
        let t = (fi + fj + fk) * G3 as f64;
        let x0 = (x - (fi - t)) as f32;
        let y0 = (y - (fj - t)) as f32;
        let z0 = (z - (fk - t)) as f32;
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
        let (i, j, k) = (fi as i64, fj as i64, fk as i64);
        let sk = seed_key(self.seed);
        let hx = [hash_x(sk, i), hash_x(sk, i.wrapping_add(1))];
        let ym = [(j as u64).wrapping_mul(K_Y), (j.wrapping_add(1) as u64).wrapping_mul(K_Y)];
        let zm = [(k as u64).wrapping_mul(K_Z), (k.wrapping_add(1) as u64).wrapping_mul(K_Z)];
        let corner = |o: [usize; 3], g: f32| {
            let dx = x0 - o[0] as f32 + g;
            let dy = y0 - o[1] as f32 + g;
            let dz = z0 - o[2] as f32 + g;
            let t = 0.6 - dx * dx - dy * dy - dz * dz;
            if t <= 0.0 {
                return 0.0;
            }
            let h = hash_xyz(hash_xy(hx[o[0]], ym[o[1]]), zm[o[2]]);
            let t2 = t * t;
            t2 * t2 * grad3_dot(h, dx, dy, dz)
        };
        let n = corner([0, 0, 0], 0.0) + corner(o1, G3) + corner(o2, 2.0 * G3) + corner([1, 1, 1], 3.0 * G3);
        n * 32.0
    }

    /// 2D cellular noise: distances to the nearest and second-nearest feature points,
    /// in cells (one jittered feature per cell).
    #[inline]
    pub fn worley2(&self, x: f64, y: f64) -> [f32; 2] {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let wi = wrap_triple(i, self.period[0]);
        let wj = wrap_triple(j, self.period[1]);
        let sk = seed_key(self.seed);
        let hx = [hash_x(sk, wi[0]), hash_x(sk, wi[1]), hash_x(sk, wi[2])];
        let ym = [(wj[0] as u64).wrapping_mul(K_Y), (wj[1] as u64).wrapping_mul(K_Y), (wj[2] as u64).wrapping_mul(K_Y)];
        let mut best0 = f32::MAX;
        let mut best1 = f32::MAX;
        for dj in 0..3usize {
            let dy_base = (dj as i32 - 1) as f32 - fy;
            let ymj = ym[dj];
            for di in 0..3usize {
                let h = hash_xy(hx[di], ymj);
                let px = (di as i32 - 1) as f32 - fx + unit_f32(h);
                let py = dy_base + unit_f32(h.rotate_left(24));
                let d = px.madd(px, py * py);
                if d < best0 {
                    best1 = best0;
                    best0 = d;
                } else if d < best1 {
                    best1 = d;
                }
            }
        }
        let (b0, b1) = self.worley2_rings(i, j, fx, fy, best0, best1, true);
        [b0.sqrt(), b1.sqrt()]
    }

    /// Widens a 2D cellular search past the 3 x 3 block, ring by ring, until no unvisited
    /// cell can hold a feature nearer than the current nearest (or second nearest, with
    /// `second`). Distances are squared. Almost every sample returns at once.
    #[inline]
    #[allow(clippy::too_many_arguments)]
    fn worley2_rings(&self, i: i64, j: i64, fx: f32, fy: f32, b0: f32, b1: f32, second: bool) -> (f32, f32) {
        let edge = fx.min(1.0 - fx).min(fy).min(1.0 - fy);
        let need = |b0: f32, b1: f32| if second { b1 } else { b0 };
        if need(b0, b1) <= (1.0 + edge) * (1.0 + edge) {
            return (b0, b1);
        }
        self.worley2_rings_slow(i, j, fx, fy, b0, b1, second, edge)
    }

    #[cold]
    #[allow(clippy::too_many_arguments)]
    fn worley2_rings_slow(
        &self,
        i: i64,
        j: i64,
        fx: f32,
        fy: f32,
        mut b0: f32,
        mut b1: f32,
        second: bool,
        edge: f32,
    ) -> (f32, f32) {
        let sk = seed_key(self.seed);
        let wrap = |v: i64, p: i64| if p > 0 { v.rem_euclid(p) } else { v };
        for r in 2i64..=8 {
            for dj in -r..=r {
                for di in -r..=r {
                    if di.abs() != r && dj.abs() != r {
                        continue;
                    }
                    let h = hash_xy(
                        hash_x(sk, wrap(i + di, self.period[0])),
                        (wrap(j + dj, self.period[1]) as u64).wrapping_mul(K_Y),
                    );
                    let px = di as f32 - fx + unit_f32(h);
                    let py = dj as f32 - fy + unit_f32(h.rotate_left(24));
                    let d = px.madd(px, py * py);
                    if d < b0 {
                        b1 = b0;
                        b0 = d;
                    } else if d < b1 {
                        b1 = d;
                    }
                }
            }
            let bound = r as f32 + edge;
            if (if second { b1 } else { b0 }) <= bound * bound {
                break;
            }
        }
        (b0, b1)
    }

    /// Faster nearest-only 2D cellular distance used by `sample2`.
    #[inline]
    fn worley2_f1(&self, x: f64, y: f64) -> f32 {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let wi = wrap_triple(i, self.period[0]);
        let wj = wrap_triple(j, self.period[1]);
        let sk = seed_key(self.seed);
        let hx = [hash_x(sk, wi[0]), hash_x(sk, wi[1]), hash_x(sk, wi[2])];
        let ym = [(wj[0] as u64).wrapping_mul(K_Y), (wj[1] as u64).wrapping_mul(K_Y), (wj[2] as u64).wrapping_mul(K_Y)];
        let mut best0 = f32::MAX;
        for dj in 0..3usize {
            let dy_base = (dj as i32 - 1) as f32 - fy;
            let ymj = ym[dj];
            for di in 0..3usize {
                let h = hash_xy(hx[di], ymj);
                let px = (di as i32 - 1) as f32 - fx + unit_f32(h);
                let py = dy_base + unit_f32(h.rotate_left(24));
                let d = px.madd(px, py * py);
                if d < best0 {
                    best0 = d;
                }
            }
        }
        self.worley2_rings(i, j, fx, fy, best0, f32::MAX, false).0.sqrt()
    }

    /// 3D cellular noise: nearest and second-nearest feature distances in cells.
    #[inline]
    pub fn worley3(&self, x: f64, y: f64, z: f64) -> [f32; 2] {
        let (i, fx) = split(x);
        let (j, fy) = split(y);
        let (k, fz) = split(z);
        let wi = wrap_triple(i, self.period[0]);
        let wj = wrap_triple(j, self.period[1]);
        let wk = wrap_triple(k, self.period[2]);
        let sk = seed_key(self.seed);
        let hx = [hash_x(sk, wi[0]), hash_x(sk, wi[1]), hash_x(sk, wi[2])];
        let ym = [(wj[0] as u64).wrapping_mul(K_Y), (wj[1] as u64).wrapping_mul(K_Y), (wj[2] as u64).wrapping_mul(K_Y)];
        let zm = [(wk[0] as u64).wrapping_mul(K_Z), (wk[1] as u64).wrapping_mul(K_Z), (wk[2] as u64).wrapping_mul(K_Z)];
        let mut best0 = f32::MAX;
        let mut best1 = f32::MAX;
        for dj in 0..3usize {
            let dy_base = (dj as i32 - 1) as f32 - fy;
            let ymj = ym[dj];
            for di in 0..3usize {
                let dx_base = (di as i32 - 1) as f32 - fx;
                let hxy = hash_xy(hx[di], ymj);
                for dk in 0..3usize {
                    let h = hash_xyz(hxy, zm[dk]);
                    let px = dx_base + unit_f32(h);
                    let py = dy_base + unit_f32(h.rotate_left(21));
                    let pz = (dk as i32 - 1) as f32 - fz + unit_f32(h.rotate_left(42));
                    let d = px.madd(px, py.madd(py, pz * pz));
                    if d < best0 {
                        best1 = best0;
                        best0 = d;
                    } else if d < best1 {
                        best1 = d;
                    }
                }
            }
        }
        let edge = fx.min(1.0 - fx).min(fy).min(1.0 - fy).min(fz).min(1.0 - fz);
        if best1 > (1.0 + edge) * (1.0 + edge) {
            (best0, best1) = self.worley3_rings_slow([i, j, k], [fx, fy, fz], best0, best1, edge);
        }
        [best0.sqrt(), best1.sqrt()]
    }

    /// The 3D counterpart of the 2D ring search, for the second-nearest distance.
    #[cold]
    fn worley3_rings_slow(&self, c: [i64; 3], f: [f32; 3], mut b0: f32, mut b1: f32, edge: f32) -> (f32, f32) {
        let sk = seed_key(self.seed);
        let wrap = |v: i64, p: i64| if p > 0 { v.rem_euclid(p) } else { v };
        for r in 2i64..=8 {
            for dj in -r..=r {
                for di in -r..=r {
                    for dk in -r..=r {
                        if di.abs() != r && dj.abs() != r && dk.abs() != r {
                            continue;
                        }
                        let hxy = hash_xy(
                            hash_x(sk, wrap(c[0] + di, self.period[0])),
                            (wrap(c[1] + dj, self.period[1]) as u64).wrapping_mul(K_Y),
                        );
                        let h = hash_xyz(hxy, (wrap(c[2] + dk, self.period[2]) as u64).wrapping_mul(K_Z));
                        let px = di as f32 - f[0] + unit_f32(h);
                        let py = dj as f32 - f[1] + unit_f32(h.rotate_left(21));
                        let pz = dk as f32 - f[2] + unit_f32(h.rotate_left(42));
                        let d = px.madd(px, py.madd(py, pz * pz));
                        if d < b0 {
                            b1 = b0;
                            b0 = d;
                        } else if d < b1 {
                            b1 = d;
                        }
                    }
                }
            }
            let bound = r as f32 + edge;
            if b1 <= bound * bound {
                break;
            }
        }
        (b0, b1)
    }

    /// One octave of the given kind in 2D, roughly `-1..1`.
    #[inline]
    pub fn sample2(&self, kind: NoiseKind, x: f64, y: f64) -> f32 {
        match kind {
            NoiseKind::Value => self.value2(x, y),
            NoiseKind::Gradient => self.gradient2(x, y),
            NoiseKind::Simplex => self.simplex2(x, y),
            NoiseKind::Cellular => self.worley2_f1(x, y) * 2.0 - 1.0,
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
    /// `octaves` may be fractional: the last octave comes in at that fraction of its
    /// amplitude, and the sum is normalized over the octaves given. To draw it on
    /// pixels, use [`Noise::fbm2_px`]: passing fewer octaves here at low density would
    /// renormalize the rest and make the field swing harder as the density drops.
    #[inline]
    pub fn fbm2(&self, kind: NoiseKind, x: f64, y: f64, octaves: f32, gain: f32) -> f32 {
        self.fbm2_px(kind, x, y, octaves, f64::INFINITY, gain)
    }

    /// [`Noise::fbm2`] as seen through pixels on which one cell of the first octave
    /// spans `cell_px` pixels. Each octave keeps the share of its variance a pixel's
    /// average would keep (all of it while its cells are large, fading as they near a
    /// pixel), octaves finer than that are left out, and the sum keeps its
    /// normalization over all `octaves`. So a field drawn at low density has the same
    /// mean as the full field averaged down to those pixels and only loses the variance
    /// that averaging takes away; nothing pops as the density changes.
    #[inline]
    pub fn fbm2_px(&self, kind: NoiseKind, x: f64, y: f64, octaves: f32, cell_px: f64, gain: f32) -> f32 {
        macro_rules! run_fbm2 {
            ($n:ident, $x:ident, $y:ident => $sample:expr) => {{
                let octaves = octaves.clamp(0.0, 32.0);
                let soft = kind.softening();
                let (mut sum, mut norm, mut rest, mut amp) = (0.0f32, 0.0f32, 0.0f32, 1.0f32);
                let (mut fx, mut fy, mut px) = (x, y, cell_px);
                let mut o = 0u32;
                while (o as f32) < octaves {
                    let share = octaves - o as f32;
                    let w = if share >= 1.0 { amp } else { amp * share };
                    norm += w;
                    let k = pixel_share(px, soft);
                    if k > 0.0 {
                        let k = if k >= 1.0 { w } else { w * k };
                        let ($n, $x, $y) = (self.octave(o), fx, fy);
                        sum = ($sample).madd(k, sum);
                        rest += w - k;
                    } else {
                        rest += w;
                    }
                    amp *= gain;
                    fx *= 2.0;
                    fy *= 2.0;
                    px *= 0.5;
                    o += 1;
                }
                if rest > 0.0 {
                    sum = rest.madd(kind.mean(), sum);
                }
                if norm > 0.0 { sum / norm } else { 0.0 }
            }};
        }
        match kind {
            NoiseKind::Value => run_fbm2!(n, x, y => n.value2(x, y)),
            NoiseKind::Gradient => run_fbm2!(n, x, y => n.gradient2(x, y)),
            NoiseKind::Simplex => run_fbm2!(n, x, y => n.simplex2(x, y)),
            NoiseKind::Cellular => run_fbm2!(n, x, y => n.worley2_f1(x, y) * 2.0 - 1.0),
        }
    }

    /// Fractal sum of octaves in 3D; see [`Noise::fbm2`].
    #[inline]
    pub fn fbm3(&self, kind: NoiseKind, x: f64, y: f64, z: f64, octaves: f32, gain: f32) -> f32 {
        self.fbm3_px(kind, x, y, z, octaves, f64::INFINITY, gain)
    }

    /// [`Noise::fbm3`] seen through pixels on which a first-octave cell spans `cell_px`
    /// pixels (in the drawn plane); see [`Noise::fbm2_px`].
    #[inline]
    #[allow(clippy::too_many_arguments)]
    pub fn fbm3_px(&self, kind: NoiseKind, x: f64, y: f64, z: f64, octaves: f32, cell_px: f64, gain: f32) -> f32 {
        let octaves = octaves.clamp(0.0, 32.0);
        let soft = kind.softening();
        let (mut sum, mut norm, mut rest, mut amp) = (0.0f32, 0.0f32, 0.0f32, 1.0f32);
        let (mut fx, mut fy, mut fz, mut px) = (x, y, z, cell_px);
        let mut o = 0u32;
        while (o as f32) < octaves {
            let share = octaves - o as f32;
            let w = if share >= 1.0 { amp } else { amp * share };
            norm += w;
            let k = pixel_share(px, soft);
            if k > 0.0 {
                let k = if k >= 1.0 { w } else { w * k };
                sum = self.octave(o).sample3(kind, fx, fy, fz).madd(k, sum);
                rest += w - k;
            } else {
                rest += w;
            }
            amp *= gain;
            fx *= 2.0;
            fy *= 2.0;
            fz *= 2.0;
            px *= 0.5;
            o += 1;
        }
        if rest > 0.0 {
            sum = rest.madd(kind.mean(), sum);
        }
        if norm > 0.0 { sum / norm } else { 0.0 }
    }

    #[inline(always)]
    fn octave(&self, o: u32) -> Noise {
        let s = 1i64.checked_shl(o).unwrap_or(0);
        Noise {
            seed: mix64(self.seed ^ (o as u64).wrapping_mul(GOLDEN)),
            period: [
                self.period[0].saturating_mul(s),
                self.period[1].saturating_mul(s),
                self.period[2].saturating_mul(s),
            ],
        }
    }
}

/// How many octaves fit above the pixel frequency for a base feature size of
/// `cell_px` pixels: octaves stop where a cell would be smaller than two pixels.
/// Fractional, so detail fades out smoothly as density drops.
///
/// Passing this as the `octaves` of [`Noise::fbm2`] renormalizes what is left, so the
/// field swings harder at low density than the final does; pass the design count and
/// `cell_px` to [`Noise::fbm2_px`] instead.
pub fn octaves_for(cell_px: f64, max_octaves: f32) -> f32 {
    let fit = (cell_px / 2.0).max(1.0).log2() as f32 + 1.0;
    fit.min(max_octaves).max(1.0)
}

/// The share of an octave's amplitude that survives averaging over pixels when one of
/// its cells spans `px` pixels: the square root of the variance a one-pixel box average
/// keeps, `exp(-soft / (2 px^2))`, eased to exactly zero where it would be under 2%
/// (those octaves are not drawn) and exactly one from 256 pixels up.
#[inline(always)]
fn pixel_share(px: f64, soft: f32) -> f32 {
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

    #[test]
    fn tiled_simplex_repeats_on_each_given_axis() {
        let n = Noise::tiled(9, 4, 3, 5);
        let a = n.simplex3(0.3, 0.7, 0.2);
        assert!((a - n.simplex3(4.3, 0.7, 0.2)).abs() < 1e-5);
        assert!((a - n.simplex3(0.3, 3.7, 0.2)).abs() < 1e-5);
        assert!((a - n.simplex3(0.3, 0.7, 5.2)).abs() < 1e-5);
        // A period on one axis only.
        for (px, py) in [(4, 0), (0, 3)] {
            let n = Noise::tiled(9, px, py, 0);
            for (x, y) in [(0.3, 0.7), (2.9, -1.2), (-3.4, 5.5)] {
                let a = n.simplex2(x, y);
                let b = n.simplex2(x + px as f64, y + py as f64);
                assert!((a - b).abs() < 1e-5, "({px}, {py}) at ({x}, {y}): {a} vs {b}");
            }
            assert!(n.simplex2(0.3, 0.7) != n.simplex2(0.3 + 0.37, 0.7 + 0.41));
        }
    }

    #[test]
    fn worley_finds_features_beyond_the_neighbor_cells() {
        // Brute force over a wide neighborhood agrees with the fast search everywhere.
        let n = Noise::new(111);
        let brute = |x: f64, y: f64| {
            let (i, j) = (x.floor() as i64, y.floor() as i64);
            let sk = seed_key(111);
            let mut d: Vec<f32> = Vec::new();
            for dj in -5..=5i64 {
                for di in -5..=5i64 {
                    let h = hash_xy(hash_x(sk, i + di), ((j + dj) as u64).wrapping_mul(K_Y));
                    let px = (i + di) as f64 + unit_f32(h) as f64 - x;
                    let py = (j + dj) as f64 + unit_f32(h.rotate_left(24)) as f64 - y;
                    d.push((px * px + py * py).sqrt() as f32);
                }
            }
            d.sort_by(|a, b| a.partial_cmp(b).unwrap());
            [d[0], d[1]]
        };
        let w = n.worley2(0.99, 0.01);
        let b = brute(0.99, 0.01);
        assert!((w[0] - b[0]).abs() < 1e-4 && (w[1] - b[1]).abs() < 1e-4, "{w:?} vs {b:?}");
        let mut r = crate::rng::rng(5, 0);
        for _ in 0..4000 {
            let (x, y) = (r.f64() * 40.0 - 20.0, r.f64() * 40.0 - 20.0);
            let (w, b) = (n.worley2(x, y), brute(x, y));
            assert!((w[0] - b[0]).abs() < 1e-4 && (w[1] - b[1]).abs() < 1e-4, "({x}, {y}): {w:?} vs {b:?}");
            assert!((n.worley2_f1(x, y) - b[0]).abs() < 1e-4);
        }
    }

    /// A `size` x `size` document-unit square of fractal noise (base cell `cell` units)
    /// drawn at `density` pixels per unit, band-limited to what the pixels can show.
    fn band_field(kind: NoiseKind, density: f64, size: f64, cell: f64, octaves: f32, renormalize: bool) -> Vec<f32> {
        let n = (size * density).round() as usize;
        let nz = Noise::new(21);
        let mut out = vec![0.0f32; n * n];
        crate::par::rows_mut(&mut out, n, |j, row| {
            let v = (j as f64 + 0.5) / density / cell;
            for (i, o) in row.iter_mut().enumerate() {
                let u = (i as f64 + 0.5) / density / cell;
                *o = if renormalize {
                    nz.fbm2(kind, u, v, octaves_for(cell * density, octaves), 0.5)
                } else {
                    nz.fbm2_px(kind, u, v, octaves, cell * density, 0.5)
                };
            }
        });
        out
    }

    fn box_down(f: &[f32], n: usize, k: usize) -> Vec<f32> {
        let m = n / k;
        let mut out = vec![0.0f32; m * m];
        for (j, row) in out.chunks_exact_mut(m).enumerate() {
            for (i, o) in row.iter_mut().enumerate() {
                let mut s = 0.0f64;
                for b in 0..k {
                    for a in 0..k {
                        s += f[(j * k + b) * n + i * k + a] as f64;
                    }
                }
                *o = (s / (k * k) as f64) as f32;
            }
        }
        out
    }

    fn mean_var(f: &[f32]) -> (f64, f64) {
        let m = f.iter().map(|&v| v as f64).sum::<f64>() / f.len() as f64;
        (m, f.iter().map(|&v| (v as f64 - m).powi(2)).sum::<f64>() / f.len() as f64)
    }

    #[test]
    fn low_density_noise_matches_the_final_downsampled() {
        // Six octaves on 32-unit cells over a 256-unit square. At density 4 every octave
        // is drawn; each lower density must look like that field averaged down: the same
        // mean, and only the variance of the detail its pixels cannot hold taken away.
        let (size, cell, octaves, top) = (256.0, 32.0, 6.0f32, 4.0);
        for kind in [NoiseKind::Gradient, NoiseKind::Simplex, NoiseKind::Value, NoiseKind::Cellular] {
            let fine = band_field(kind, top, size, cell, octaves, false);
            let n = (size * top) as usize;
            for density in [2.0, 1.0, 0.5, 0.25] {
                let k = (top / density) as usize;
                let (m_want, v_want) = mean_var(&box_down(&fine, n, k));
                let (m_got, v_got) = mean_var(&band_field(kind, density, size, cell, octaves, false));
                let (_, v_old) = mean_var(&band_field(kind, density, size, cell, octaves, true));
                let sd = v_want.sqrt();
                assert!((m_got - m_want).abs() < 0.02 * sd, "{kind:?} at {density}: mean {m_got} vs {m_want}");
                assert!((v_got / v_want - 1.0).abs() < 0.015, "{kind:?} at {density}: variance {v_got} vs {v_want}");
                // Handing fbm2 only the octaves that fit renormalizes them: the field
                // swings harder as the density drops.
                if density <= 0.5 {
                    assert!(v_old / v_want > 1.05, "{kind:?} at {density}: {v_old} vs {v_want}");
                }
            }
        }
    }

    #[test]
    fn fast_floor_is_exact() {
        let ff = crate::simd::fast_floor;
        for x in [0.0, -0.0, 0.5, -0.5, 1.0, -1.0, 2.999_999_9, -2.000_000_1, 1e15 + 0.5, -1e15 - 0.5, 4.6e15, -1e300] {
            assert_eq!(ff(x), x.floor(), "{x}");
        }
        assert!(ff(f64::NAN).is_nan());
        assert_eq!(ff(f64::NEG_INFINITY), f64::NEG_INFINITY);
    }
}
