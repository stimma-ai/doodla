//! Seeded randomness with no hidden state.
//!
//! [`Rng`] is counter based: value `n` of stream `s` under seed `k` is a pure function
//! of `(k, s, n)`. [`hash2`] and friends hash integer coordinates directly, which is
//! how per-pixel randomness stays independent of evaluation order and thread count.

const GOLDEN: u64 = 0x9e37_79b9_7f4a_7c15;

/// A strong 64-bit bit mixer (bijective).
#[inline]
pub fn mix64(mut z: u64) -> u64 {
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    z ^ (z >> 31)
}

/// Hashes a seed with any number of integer coordinates.
#[inline]
pub fn hash(seed: u64, coords: &[i64]) -> u64 {
    let mut h = mix64(seed.wrapping_add(GOLDEN));
    for &c in coords {
        h = mix64(h ^ (c as u64).wrapping_mul(GOLDEN).wrapping_add(0x632b_e59b_d9b4_e019));
    }
    h
}

/// Hash of `(seed, x)`.
#[inline]
pub fn hash1(seed: u64, x: i64) -> u64 {
    mix64(mix64(seed.wrapping_add(GOLDEN)) ^ (x as u64).wrapping_mul(GOLDEN))
}

/// Hash of `(seed, x, y)`.
#[inline]
pub fn hash2(seed: u64, x: i64, y: i64) -> u64 {
    mix64(hash1(seed, x) ^ (y as u64).wrapping_mul(0xd6e8_feb8_6659_fd93))
}

/// Hash of `(seed, x, y, z)`.
#[inline]
pub fn hash3(seed: u64, x: i64, y: i64, z: i64) -> u64 {
    mix64(hash2(seed, x, y) ^ (z as u64).wrapping_mul(0xa076_1d64_78bd_642f))
}

/// Maps a hash to a float in `[0, 1)`.
#[inline]
pub fn unit_f32(h: u64) -> f32 {
    (h >> 40) as f32 * (1.0 / (1u64 << 24) as f32)
}

/// Maps a hash to a float in `[0, 1)` with 53 bits.
#[inline]
pub fn unit_f64(h: u64) -> f64 {
    (h >> 11) as f64 * (1.0 / (1u64 << 53) as f64)
}

/// A counter-based generator: stream `stream` of `seed`.
#[derive(Clone, Debug)]
pub struct Rng {
    key: u64,
    counter: u64,
}

/// Stream `stream` of `seed`. Different streams are independent.
pub fn rng(seed: u64, stream: u64) -> Rng {
    Rng::new(seed, stream)
}

impl Rng {
    /// Stream `stream` of `seed`.
    pub fn new(seed: u64, stream: u64) -> Self {
        Self { key: hash(seed, &[stream as i64, 0x5eed]), counter: 0 }
    }

    /// Jumps to position `n` in the stream.
    pub fn seek(&mut self, n: u64) {
        self.counter = n;
    }

    /// The next 64 random bits.
    #[inline]
    pub fn next_u64(&mut self) -> u64 {
        let v = mix64(self.key ^ mix64(self.counter.wrapping_mul(GOLDEN)));
        self.counter = self.counter.wrapping_add(1);
        v
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn f64(&mut self) -> f64 {
        unit_f64(self.next_u64())
    }

    /// Uniform in `[0, 1)`.
    #[inline]
    pub fn f32(&mut self) -> f32 {
        unit_f32(self.next_u64())
    }

    /// Uniform in `[lo, hi)`.
    #[inline]
    pub fn range(&mut self, lo: f64, hi: f64) -> f64 {
        lo + (hi - lo) * self.f64()
    }

    /// Uniform integer in `[0, n)`; 0 when `n` is 0.
    #[inline]
    pub fn below(&mut self, n: u64) -> u64 {
        if n == 0 { 0 } else { ((self.next_u64() as u128 * n as u128) >> 64) as u64 }
    }

    /// Standard normal (mean 0, deviation 1).
    pub fn normal(&mut self) -> f64 {
        let u = 1.0 - self.f64();
        let v = self.f64();
        (-2.0 * u.ln()).sqrt() * (std::f64::consts::TAU * v).cos()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn streams_are_pure_and_distinct() {
        let a: Vec<u64> = (0..4).map(|_| 0).scan(rng(7, 0), |r, _| Some(r.next_u64())).collect();
        let b: Vec<u64> = (0..4).map(|_| 0).scan(rng(7, 0), |r, _| Some(r.next_u64())).collect();
        let c: Vec<u64> = (0..4).map(|_| 0).scan(rng(7, 1), |r, _| Some(r.next_u64())).collect();
        assert_eq!(a, b);
        assert_ne!(a, c);
        let mut r = rng(1, 2);
        let mean = (0..20000).map(|_| r.f64()).sum::<f64>() / 20000.0;
        assert!((mean - 0.5).abs() < 0.01);
        assert_ne!(hash2(1, 2, 3), hash2(1, 3, 2));
    }
}
