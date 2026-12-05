//! Fast fixed-`z` 3D and non-periodic 2D gradient noise matching `doodla_core::noise::Noise`.
//!
//! Evaluating a slice of 3D gradient noise at constant `z` collapses the `z` interpolation
//! into a 2D lattice of linear forms `(Gx, Gy, Gc)` computed once per lattice cell. For a
//! regular grid, the row loop reduces to 5 floating-point operations per cell with zero
//! hashing inside the inner loop.
//!
//! // TODO(consolidate): move fixed-z slice evaluation into `doodla-core::noise` if other
//! // families need fast 2D slices of 3D noise.

use doodla_core::rng::mix64;

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;
const K_Y: u64 = 0xd6e8_feb8_6659_fd93;
const K_Z: u64 = 0xa076_1d64_78bd_642f;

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

#[inline(always)]
fn fade(t: f32) -> f32 {
    t * t * t * (t * (t * 6.0 - 15.0) + 10.0)
}

#[inline(always)]
fn lerp(a: f32, b: f32, t: f32) -> f32 {
    (b - a).mul_add(t, a)
}

#[inline(always)]
pub fn seed_key(seed: u64) -> u64 {
    mix64(seed.wrapping_add(GOLDEN))
}

#[inline(always)]
fn hash_x(sk: u64, x: i64) -> u64 {
    mix64(sk ^ (x as u64).wrapping_mul(GOLDEN))
}

#[inline(always)]
fn hash_xy(hx: u64, ym: u64) -> u64 {
    mix64(hx ^ ym)
}

#[inline(always)]
fn hash_xyz(hxy: u64, zm: u64) -> u64 {
    mix64(hxy ^ zm)
}

/// Fast non-periodic 2D gradient noise matching `Noise::gradient2`.
#[inline]
pub fn grad2(sk: u64, x: f64, y: f64) -> f32 {
    let fi = x.floor();
    let fj = y.floor();
    let (i, fx) = (fi as i64, (x - fi) as f32);
    let (j, fy) = (fj as i64, (y - fj) as f32);
    let hx0 = hash_x(sk, i);
    let hx1 = hash_x(sk, i.wrapping_add(1));
    let ym0 = (j as u64).wrapping_mul(K_Y);
    let ym1 = (j.wrapping_add(1) as u64).wrapping_mul(K_Y);
    let fx1 = fx - 1.0;
    let fy1 = fy - 1.0;
    let (u, w) = (fade(fx), fade(fy));
    let g00 = GRAD2[(hash_xy(hx0, ym0) >> 61) as usize];
    let g10 = GRAD2[(hash_xy(hx1, ym0) >> 61) as usize];
    let g01 = GRAD2[(hash_xy(hx0, ym1) >> 61) as usize];
    let g11 = GRAD2[(hash_xy(hx1, ym1) >> 61) as usize];
    let a = lerp(g00[0].mul_add(fx, g00[1] * fy), g10[0].mul_add(fx1, g10[1] * fy), u);
    let b = lerp(g01[0].mul_add(fx, g01[1] * fy1), g11[0].mul_add(fx1, g11[1] * fy1), u);
    lerp(a, b, w) * std::f32::consts::SQRT_2
}

/// Precomputed `z` parameters for evaluating 3D gradient noise on a fixed `z` plane.
#[derive(Clone, Copy)]
pub struct ZPlane {
    sk: u64,
    zm0: u64,
    zm1: u64,
    fz: f32,
    fz1: f32,
    tz: f32,
}

impl ZPlane {
    /// Creates a fixed-`z` evaluator for `seed` at coordinate `z`.
    #[inline]
    pub fn new(seed: u64, z: f64) -> Self {
        let fk = z.floor();
        let k = fk as i64;
        let fz = (z - fk) as f32;
        Self {
            sk: seed_key(seed),
            zm0: (k as u64).wrapping_mul(K_Z),
            zm1: (k.wrapping_add(1) as u64).wrapping_mul(K_Z),
            fz,
            fz1: fz - 1.0,
            tz: fade(fz),
        }
    }

    /// Computes the `z`-blended gradient linear form `[gx, gy, gc]` at lattice point `(i, j)`.
    #[inline(always)]
    fn corner_from_hx(&self, hx: u64, ym: u64) -> [f32; 3] {
        let hxy = hash_xy(hx, ym);
        let g0 = GRAD3[(hash_xyz(hxy, self.zm0) >> 60) as usize];
        let g1 = GRAD3[(hash_xyz(hxy, self.zm1) >> 60) as usize];
        [lerp(g0[0], g1[0], self.tz), lerp(g0[1], g1[1], self.tz), lerp(g0[2] * self.fz, g1[2] * self.fz1, self.tz)]
    }

    /// Evaluates `gradient3(x, y, z)` at arbitrary `(x, y)` on this plane.
    #[inline]
    pub fn eval(&self, x: f64, y: f64) -> f32 {
        let fi = x.floor();
        let fj = y.floor();
        let (i, fx) = (fi as i64, (x - fi) as f32);
        let (j, fy) = (fj as i64, (y - fj) as f32);
        let hx0 = hash_x(self.sk, i);
        let hx1 = hash_x(self.sk, i.wrapping_add(1));
        let ym0 = (j as u64).wrapping_mul(K_Y);
        let ym1 = (j.wrapping_add(1) as u64).wrapping_mul(K_Y);
        let c00 = self.corner_from_hx(hx0, ym0);
        let c10 = self.corner_from_hx(hx1, ym0);
        let c01 = self.corner_from_hx(hx0, ym1);
        let c11 = self.corner_from_hx(hx1, ym1);
        let fx1 = fx - 1.0;
        let fy1 = fy - 1.0;
        let (u, w) = (fade(fx), fade(fy));
        let d00 = c00[0].mul_add(fx, c00[1].mul_add(fy, c00[2]));
        let d10 = c10[0].mul_add(fx1, c10[1].mul_add(fy, c10[2]));
        let d01 = c01[0].mul_add(fx, c01[1].mul_add(fy1, c01[2]));
        let d11 = c11[0].mul_add(fx1, c11[1].mul_add(fy1, c11[2]));
        lerp(lerp(d00, d10, u), lerp(d01, d11, u), w)
    }

    /// Adds `amp * gradient3(u0 + i * du, v0 + j * dv, z)` onto every cell of an
    /// `nx x ny` row-major buffer `out`. `du` and `dv` must be positive.
    pub fn add_grid(&self, u0: f64, du: f64, nx: usize, v0: f64, dv: f64, ny: usize, amp: f32, out: &mut [f32]) {
        if nx == 0 || ny == 0 {
            return;
        }
        let u_end = u0 + (nx - 1) as f64 * du;
        let v_end = v0 + (ny - 1) as f64 * dv;
        let finite = u0.is_finite() && v0.is_finite() && u_end.is_finite() && v_end.is_finite() && du > 0.0 && dv > 0.0;
        let span_u = (u_end - u0).abs();
        let span_v = (v_end - v0).abs();
        // Fall back to direct per-cell evaluation if the noise lattice would be huge
        // (e.g. extreme scale sweeps where du >> 1).
        const MAX_LATTICE_CELLS: usize = 262_144;
        if !finite || span_u > 8192.0 || span_v > 8192.0 {
            for j in 0..ny {
                let v = v0 + j as f64 * dv;
                let dst = &mut out[j * nx..(j + 1) * nx];
                for (i, o) in dst.iter_mut().enumerate() {
                    *o += amp * self.eval(u0 + i as f64 * du, v);
                }
            }
            return;
        }
        let i_min = u0.floor() as i64;
        let i_max = u_end.floor() as i64;
        let j_min = v0.floor() as i64;
        let j_max = v_end.floor() as i64;
        let lx = (i_max.saturating_sub(i_min).saturating_add(2)).max(0) as usize;
        let ly = (j_max.saturating_sub(j_min).saturating_add(2)).max(0) as usize;
        if lx == 0 || ly == 0 || lx.saturating_mul(ly) > MAX_LATTICE_CELLS {
            for j in 0..ny {
                let v = v0 + j as f64 * dv;
                let dst = &mut out[j * nx..(j + 1) * nx];
                for (i, o) in dst.iter_mut().enumerate() {
                    *o += amp * self.eval(u0 + i as f64 * du, v);
                }
            }
            return;
        }

        // Precompute the 1D x coordinate decompositions.
        let mut ix = Vec::with_capacity(nx);
        let mut fx_v = Vec::with_capacity(nx);
        let mut ux_v = Vec::with_capacity(nx);
        for i in 0..nx {
            let u = u0 + i as f64 * du;
            let fi = u.floor();
            let fx = (u - fi) as f32;
            ix.push((fi as i64 - i_min) as usize);
            fx_v.push(fx);
            ux_v.push(fade(fx));
        }

        // Precompute the x hashes once across the lattice width.
        let hx: Vec<u64> = (0..lx).map(|li| hash_x(self.sk, i_min + li as i64)).collect();

        // Build the 2D lattice of z-blended linear forms, pre-scaled by `amp`.
        let mut lat = vec![[0f32; 3]; lx * ly];
        for lj in 0..ly {
            let ym = ((j_min + lj as i64) as u64).wrapping_mul(K_Y);
            let row = &mut lat[lj * lx..(lj + 1) * lx];
            for li in 0..lx {
                let c = self.corner_from_hx(hx[li], ym);
                row[li] = [c[0] * amp, c[1] * amp, c[2] * amp];
            }
        }

        // Row-by-row evaluation: blend the two lattice rows in `y` first, then run
        // the tight 5-flop inner loop over `i = 0..nx`.
        let mut rx = vec![0f32; lx];
        let mut rc = vec![0f32; lx];
        for j in 0..ny {
            let v = v0 + j as f64 * dv;
            let fj = v.floor();
            let fy = (v - fj) as f32;
            let fy1 = fy - 1.0;
            let wy = fade(fy);
            let lj = (fj as i64 - j_min) as usize;
            let r0 = &lat[lj * lx..(lj + 1) * lx];
            let r1 = &lat[(lj + 1) * lx..(lj + 2) * lx];
            for li in 0..lx {
                let c0 = r0[li];
                let c1 = r1[li];
                rx[li] = lerp(c0[0], c1[0], wy);
                rc[li] = lerp(c0[1].mul_add(fy, c0[2]), c1[1].mul_add(fy1, c1[2]), wy);
            }
            let dst = &mut out[j * nx..(j + 1) * nx];
            for i in 0..nx {
                let li = ix[i];
                let fx = fx_v[i];
                let ux = ux_v[i];
                let v0 = rx[li].mul_add(fx, rc[li]);
                let v1 = rx[li + 1].mul_add(fx - 1.0, rc[li + 1]);
                dst[i] += (v1 - v0).mul_add(ux, v0);
            }
        }
    }
}

/// Cached 2D lattice for evaluating a fixed-`z` 3D gradient noise at arbitrary
/// warped `(x, y)` coordinates inside `[i_min..i_min+lx-1] x [j_min..j_min+ly-1]`.
pub struct ZLattice {
    plane: ZPlane,
    i_min: i64,
    j_min: i64,
    lx: usize,
    ly: usize,
    lat: Vec<[f32; 3]>,
}

impl ZLattice {
    /// Builds a cached lattice covering `[x_lo, x_hi] x [y_lo, y_hi]` if its size is
    /// at most `max_cells`; otherwise stores an empty lattice and falls back to `ZPlane::eval`.
    pub fn new(seed: u64, z: f64, x_lo: f64, x_hi: f64, y_lo: f64, y_hi: f64, max_cells: usize) -> Self {
        let plane = ZPlane::new(seed, z);
        if !x_lo.is_finite()
            || !x_hi.is_finite()
            || !y_lo.is_finite()
            || !y_hi.is_finite()
            || (x_hi - x_lo).abs() > 8192.0
            || (y_hi - y_lo).abs() > 8192.0
        {
            return Self { plane, i_min: 0, j_min: 0, lx: 0, ly: 0, lat: Vec::new() };
        }
        let i_min = x_lo.floor() as i64 - 1;
        let i_max = x_hi.floor() as i64 + 1;
        let j_min = y_lo.floor() as i64 - 1;
        let j_max = y_hi.floor() as i64 + 1;
        let lx = (i_max.saturating_sub(i_min).saturating_add(2)).max(0) as usize;
        let ly = (j_max.saturating_sub(j_min).saturating_add(2)).max(0) as usize;
        if lx == 0 || ly == 0 || lx.saturating_mul(ly) > max_cells {
            return Self { plane, i_min: 0, j_min: 0, lx: 0, ly: 0, lat: Vec::new() };
        }
        let hx: Vec<u64> = (0..lx).map(|li| hash_x(plane.sk, i_min + li as i64)).collect();
        let mut lat = vec![[0f32; 3]; lx * ly];
        for lj in 0..ly {
            let ym = ((j_min + lj as i64) as u64).wrapping_mul(K_Y);
            let row = &mut lat[lj * lx..(lj + 1) * lx];
            for li in 0..lx {
                row[li] = plane.corner_from_hx(hx[li], ym);
            }
        }
        Self { plane, i_min, j_min, lx, ly, lat }
    }

    /// Evaluates `gradient3(x, y, z)` using the cached lattice when in bounds.
    #[inline]
    pub fn eval(&self, x: f64, y: f64) -> f32 {
        if !self.lat.is_empty() {
            let fi = x.floor();
            let fj = y.floor();
            let li = fi as i64 - self.i_min;
            let lj = fj as i64 - self.j_min;
            if li >= 0 && lj >= 0 && (li as usize) + 1 < self.lx && (lj as usize) + 1 < self.ly {
                let (li, lj) = (li as usize, lj as usize);
                let fx = (x - fi) as f32;
                let fy = (y - fj) as f32;
                let fx1 = fx - 1.0;
                let fy1 = fy - 1.0;
                let (u, w) = (fade(fx), fade(fy));
                let idx = lj * self.lx + li;
                let c00 = self.lat[idx];
                let c10 = self.lat[idx + 1];
                let c01 = self.lat[idx + self.lx];
                let c11 = self.lat[idx + self.lx + 1];
                let d00 = c00[0].mul_add(fx, c00[1].mul_add(fy, c00[2]));
                let d10 = c10[0].mul_add(fx1, c10[1].mul_add(fy, c10[2]));
                let d01 = c01[0].mul_add(fx, c01[1].mul_add(fy1, c01[2]));
                let d11 = c11[0].mul_add(fx1, c11[1].mul_add(fy1, c11[2]));
                return lerp(lerp(d00, d10, u), lerp(d01, d11, u), w);
            }
        }
        self.plane.eval(x, y)
    }
}

/// Multi-octave fBm evaluator on a fixed `z` plane (matching `Noise::fbm3(Gradient, ...)`).
/// Share of a gradient-noise octave's variance that survives averaging over pixels
/// on which one of its cells spans `px` pixels.
// TODO(consolidate): mirrors the private `pixel_share` in `doodla_core::noise`.
fn pixel_share(px: f64) -> f32 {
    if px >= 256.0 {
        return 1.0;
    }
    if !(px > 0.0) {
        return 0.0;
    }
    let p = px as f32;
    let g = (-1.34 / (2.0 * p * p)).exp();
    ((g - 0.02) * (1.0 / 0.98)).max(0.0)
}

pub struct Fbm3Plane {
    octaves: Vec<(f64, f32, ZLattice)>,
    norm: f32,
}

impl Fbm3Plane {
    /// Precomputes octaves for `fbm3(Gradient, x, y, z, octaves, gain)` over `[x_lo, x_hi] x [y_lo, y_hi]`.
    pub fn new(seed: u64, z: f64, octaves: f32, gain: f32, x_lo: f64, x_hi: f64, y_lo: f64, y_hi: f64) -> Self {
        Self::new_px(seed, z, octaves, f64::INFINITY, gain, x_lo, x_hi, y_lo, y_hi)
    }

    /// Like [`Fbm3Plane::new`], seen through pixels on which one first-octave cell
    /// spans `cell_px` pixels: the same weighting as `doodla_core::noise::fbm3_px`
    /// (each octave keeps the share of its variance a pixel's average keeps, octaves
    /// finer than a pixel drop out, the normalization stays over all `octaves`), so a
    /// low-density preview matches the final averaged down.
    #[allow(clippy::too_many_arguments)]
    pub fn new_px(
        seed: u64,
        z: f64,
        octaves: f32,
        cell_px: f64,
        gain: f32,
        x_lo: f64,
        x_hi: f64,
        y_lo: f64,
        y_hi: f64,
    ) -> Self {
        let octs = octaves.max(1.0);
        let full = octs.floor() as usize;
        let frac = octs - full as f32;
        let mut list = Vec::with_capacity(full + 1);
        let mut amp = 1.0f32;
        let mut freq = 1.0f64;
        let mut norm = 0.0f32;
        let total = if frac > 1e-4 { full + 1 } else { full };
        for o in 0..total {
            let w = if o < full { amp } else { amp * frac };
            norm += w;
            let k = pixel_share(cell_px / freq);
            if k > 0.0 {
                let oct_seed = mix64(seed ^ (o as u64).wrapping_mul(GOLDEN));
                let lat = ZLattice::new(oct_seed, z * freq, x_lo * freq, x_hi * freq, y_lo * freq, y_hi * freq, 65536);
                list.push((freq, w * k, lat));
            }
            freq *= 2.0;
            amp *= gain;
        }
        Self { octaves: list, norm: 1.0 / norm.max(1e-9) }
    }

    /// Evaluates all octaves at `(x, y)`.
    #[inline]
    pub fn eval(&self, x: f64, y: f64) -> f32 {
        let mut sum = 0.0f32;
        for (freq, w, lat) in &self.octaves {
            sum += w * lat.eval(x * freq, y * freq);
        }
        sum * self.norm
    }

    /// Evaluates the first `split` octaves, returning `(partial_sum, max_possible_rest)`
    /// (both already divided by `norm`) so callers can skip fine octaves in empty space.
    #[inline]
    pub fn eval_prefix(&self, x: f64, y: f64, split: usize) -> (f32, f32) {
        let k = split.min(self.octaves.len());
        let mut sum = 0.0f32;
        for (freq, w, lat) in &self.octaves[..k] {
            sum += w * lat.eval(x * freq, y * freq);
        }
        let mut rest = 0.0f32;
        for (_, w, _) in &self.octaves[k..] {
            // 3D gradient noise stays well within [-1.1, 1.1].
            rest += w * 1.15;
        }
        (sum * self.norm, rest * self.norm)
    }

    /// Finishes an evaluation started by `eval_prefix` from `split` onward.
    #[inline]
    pub fn eval_suffix(&self, x: f64, y: f64, split: usize, prefix_val: f32) -> f32 {
        let k = split.min(self.octaves.len());
        let mut sum = 0.0f32;
        for (freq, w, lat) in &self.octaves[k..] {
            sum += w * lat.eval(x * freq, y * freq);
        }
        prefix_val + sum * self.norm
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::noise::{Noise, NoiseKind};

    #[test]
    fn zplane_matches_core_gradient3() {
        let seed = 42;
        let nz = Noise::new(seed);
        let z = 1.37;
        let plane = ZPlane::new(seed, z);
        let (u0, du, nx) = (-2.3, 0.17, 32);
        let (v0, dv, ny) = (0.4, 0.21, 24);
        let mut grid = vec![0f32; nx * ny];
        plane.add_grid(u0, du, nx, v0, dv, ny, 2.5, &mut grid);
        let lat = ZLattice::new(seed, z, u0, u0 + nx as f64 * du, v0, v0 + ny as f64 * dv, 4096);
        for j in 0..ny {
            let v = v0 + j as f64 * dv;
            for i in 0..nx {
                let u = u0 + i as f64 * du;
                let want = nz.gradient3(u, v, z);
                assert!((plane.eval(u, v) - want).abs() < 1e-5);
                assert!((lat.eval(u, v) - want).abs() < 1e-5);
                assert!((grid[j * nx + i] - 2.5 * want).abs() < 1e-5);
            }
        }
    }

    #[test]
    fn fbm3_plane_matches_core() {
        let seed = 17;
        let nz = Noise::new(seed);
        let fbm = Fbm3Plane::new(seed, 0.43, 4.6, 0.52, -2.0, 4.0, -1.0, 3.0);
        for j in 0..10 {
            for i in 0..10 {
                let (x, y) = (-1.5 + i as f64 * 0.5, -0.5 + j as f64 * 0.35);
                let want = nz.fbm3(NoiseKind::Gradient, x, y, 0.43, 4.6, 0.52);
                let got = fbm.eval(x, y);
                assert!((got - want).abs() < 1e-5, "{got} vs {want}");
                let (pre, rest) = fbm.eval_prefix(x, y, 2);
                let full = fbm.eval_suffix(x, y, 2, pre);
                assert!((full - want).abs() < 1e-5);
                assert!((full - pre).abs() <= rest + 1e-5);
            }
        }
    }

    #[test]
    fn fast_grad2_matches_core() {
        let seed = 99;
        let nz = Noise::new(seed);
        let sk = seed_key(seed);
        for j in -4..6 {
            for i in -4..6 {
                let (x, y) = (i as f64 * 0.37, j as f64 * 0.53);
                assert!((grad2(sk, x, y) - nz.gradient2(x, y)).abs() < 1e-5);
            }
        }
    }
}
