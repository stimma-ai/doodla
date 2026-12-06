//! The bath: floating inks and the operations applied to them, each a deformation
//! of the plane with an exact inverse. All but the stylus preserve area exactly.
//!
//! A bath is a list of [`Step`]s in document units. To find the color at a point
//! of the finished pattern we walk the steps backward, undoing each one. The first
//! drop (counting from the end) whose disc contains the point is the ink there; if
//! none does, the point shows the ground. There is no grid, so the result is sharp
//! at any resolution.
//!
//! The maps:
//! - **Drop** of radius `r` at `c`: everything already on the bath moves outward,
//!   `p' = c + (p - c) * sqrt(1 + r²/|p - c|²)`, which keeps every area.
//! - **Tine / comb**: ink moves along the tine direction by `shift * falloff(d)`,
//!   where `d` is the distance to the nearest tine line. `d` does not change, so
//!   the inverse is the same shift backward. Combs sum an exponential falloff over
//!   every tine in closed form.
//! - **Wavy comb**: a comb conjugated by a sine shear, so the tines follow a sine
//!   path and ink slides along it.
//! - **Stir / vortex**: rotation about a center by an angle that depends only on
//!   the radius.
//! - **Stylus**: short straight pushes along a polyline, each inverted exactly in
//!   its own frame. The soft start and end of each push squeeze ink a little, so
//!   these alone only nearly preserve area.
//! - **Blow**: a few gentle sine shears in seeded directions.

use doodla_core::Color;
use doodla_core::Rect;
use doodla_core::rng::rng;
use std::f32::consts::TAU;

/// Index meaning "no step": the ground.
pub const GROUND: u32 = u32::MAX;

/// Most steps a bath may hold (each ring set counts once).
pub const MAX_STEPS: usize = 500_000;

/// Most distinct inks a bath may hold.
pub const MAX_INKS: usize = 4096;

/// Most straight pushes one stylus or spiral stroke may expand into.
pub const MAX_PUSHES: usize = 100_000;

/// A batch width the tests trace with (the renderer's own).
#[cfg(test)]
pub const BATCH_TEST: usize = 64;

/// Points traced together by [`Bath::trace_lanes`].
pub const LANES: usize = 8;

/// Whether wide SIMD paths (AVX2 / FMA / AVX-512 / NEON) can run on this CPU. Detect once per render.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wide {
    #[cfg(target_arch = "x86_64")]
    avx2: bool,
    #[cfg(target_arch = "x86_64")]
    fma: bool,
    #[cfg(target_arch = "x86_64")]
    avx512f: bool,
    #[cfg(target_arch = "aarch64")]
    neon: bool,
}

#[cfg(any(target_arch = "x86_64", target_arch = "aarch64"))]
fn simd_env_enabled() -> bool {
    static ENABLED: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
    *ENABLED.get_or_init(|| std::env::var_os("DOODLA_SIMD").is_none_or(|v| v != "0"))
}

impl Wide {
    /// Checks the CPU.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            if !simd_env_enabled() {
                return Self::off();
            }
            let avx2 = std::arch::is_x86_feature_detected!("avx2");
            let fma = avx2 && std::arch::is_x86_feature_detected!("fma");
            let avx512f = fma && std::arch::is_x86_feature_detected!("avx512f");
            Wide { avx2, fma, avx512f }
        }
        #[cfg(target_arch = "aarch64")]
        {
            Wide { neon: simd_env_enabled() }
        }
        #[cfg(not(any(target_arch = "x86_64", target_arch = "aarch64")))]
        {
            Wide {}
        }
    }

    /// The portable path only.
    pub fn off() -> Self {
        Self::default()
    }
}

/// One drop of ink.
#[derive(Clone, Copy, Debug)]
pub struct Drop {
    /// Center, document units.
    pub c: [f32; 2],
    /// Radius.
    pub r: f32,
    /// Radius squared.
    pub r2: f32,
    /// Ink index into [`Bath::inks`].
    pub ink: u16,
    /// Darkening at the rim, 0..1.
    pub veins: f32,
}

/// A straight comb or single tine, optionally on a sine path.
#[derive(Clone, Copy, Debug)]
pub struct Comb {
    /// Unit direction the tines move in.
    pub m: [f32; 2],
    /// Unit normal (perpendicular to the tines).
    pub n: [f32; 2],
    /// Position of one tine along the normal.
    pub off: f32,
    /// Distance between tines; 0 for a single tine.
    pub spacing: f32,
    /// `1 / spacing`, or 0 for a single tine.
    pub inv_spacing: f32,
    /// How far ink at a tine moves.
    pub shift: f32,
    /// One over the falloff width.
    pub inv_w: f32,
    /// `exp(-spacing / width)`, for the periodic sum.
    pub us: f32,
    /// `1 / (1 + us)`, which makes the weight 1 on a tine.
    pub norm: f32,
    /// `spacing / width`.
    pub sp_inv_w: f32,
    /// `norm * shift`.
    pub norm_shift: f32,
    /// Distance beyond which a single tine moves nothing visible.
    pub reach: f32,
    /// Sine path: amplitude (along the normal), angular frequency along `m`, phase.
    pub wave: [f32; 3],
}

/// A bouquet comb: two staggered rows of tines swept in opposing curls along a
/// periodic brick lattice. Each row's curls have compact support strictly within
/// half the lattice packing distance, so the map is exactly area-preserving, O(1)
/// per point, and invertible in closed form.
#[derive(Clone, Copy, Debug)]
pub struct Bouquet {
    /// Unit direction the comb moves in.
    pub m: [f32; 2],
    /// Unit normal across the comb.
    pub n: [f32; 2],
    /// Anchor point in document units.
    pub origin: [f32; 2],
    /// Distance between tines along `n`.
    pub spacing: f32,
    /// `1 / spacing`.
    pub inv_spacing: f32,
    /// Period of the wavy oscillation along `m`.
    pub wavelength: f32,
    /// `1 / wavelength`.
    pub inv_wavelength: f32,
    /// Half-separation between the two staggered tine rows along `n`.
    pub sep: f32,
    /// Rotation angle at each tine center, radians.
    pub amount: f32,
    /// `1 / (core_radius^2)`.
    pub inv_r0_2: f32,
    /// Compact cutoff radius squared (strictly inside half the packing distance).
    pub reach2: f32,
    /// `1 / reach2`.
    pub inv_reach2: f32,
}

/// A rotation about a center whose angle depends on the radius.
#[derive(Clone, Copy, Debug)]
pub struct Swirl {
    /// Center.
    pub c: [f32; 2],
    /// Ring radius (stir) or core radius (vortex).
    pub radius: f32,
    /// Stir: arc length ink on a ring moves. Vortex: angle at the center, radians.
    pub amount: f32,
    /// One over the falloff width.
    pub inv_w: f32,
    /// Distance between concentric rings; 0 for one ring. Vortex: unused.
    pub spacing: f32,
    /// Radius squared beyond which nothing moves.
    pub reach2: f32,
    /// True for a vortex (angle `amount * exp(-(r/radius)²)`).
    pub vortex: bool,
}

/// One straight push of a stylus.
#[derive(Clone, Copy, Debug)]
pub struct Push {
    /// Start.
    pub a: [f32; 2],
    /// Unit direction.
    pub m: [f32; 2],
    /// Length of the segment.
    pub len: f32,
    /// How far ink on the segment moves.
    pub shift: f32,
    /// One over the falloff width.
    pub inv_w: f32,
    /// Length of the soft start before the segment.
    pub ramp_in: f32,
    /// Length of the soft end after it (always more than `2 * shift`, so the map
    /// never folds).
    pub ramp_out: f32,
    /// Distance from the line beyond which nothing moves.
    pub reach: f32,
    /// World-space AABB `[min_x, max_x, min_y, max_y]` of the support for fast skipping.
    pub bbox: [f32; 4],
}

/// `p += amp * sin(k * (p·m) + phase) * n`.
#[derive(Clone, Copy, Debug)]
pub struct Shear {
    /// Direction whose coordinate sets the phase.
    pub m: [f32; 2],
    /// Direction of the shift.
    pub n: [f32; 2],
    /// Amplitude.
    pub amp: f32,
    /// Angular frequency.
    pub k: f32,
    /// Phase.
    pub phase: f32,
}

/// One operation on the bath.
#[derive(Clone, Debug)]
pub enum Step {
    /// A drop of ink.
    Drop(Drop),
    /// A tine or comb drawn through the bath.
    Comb(Comb),
    /// A two-row staggered bouquet comb drawn in a wavy path.
    Bouquet(Bouquet),
    /// A stir or vortex.
    Swirl(Swirl),
    /// A stylus push.
    Push(Push),
    /// A sine shear (blowing).
    Shear(Shear),
    /// Many drops at one center, composed into one step.
    Rings(Box<RingSet>),
}

/// Drops made one after another at the same center.
#[derive(Clone, Debug)]
pub struct RingSet {
    /// Center.
    pub c: [f32; 2],
    /// `suffix[k]` is the sum of `r²` over drops `k..`; `suffix[len] = 0`.
    pub suffix: Vec<f32>,
    /// Ink and radius of each drop, in the order dropped.
    pub drops: Vec<(u16, f32)>,
    /// Darker rims, 0..1.
    pub veins: f32,
}

impl RingSet {
    /// Undoes the drops at `p`: the point before them, or the drop that holds it
    /// and the point relative to the center when that drop fell.
    #[inline]
    fn undo(&self, p: [f32; 2]) -> Result<[f32; 2], (u32, [f32; 2])> {
        let dx = p[0] - self.c[0];
        let dy = p[1] - self.c[1];
        let d2 = dx * dx + dy * dy;
        let total = self.suffix[0];
        if d2 >= total {
            let f = (1.0 - total / d2).sqrt();
            return Ok([self.c[0] + dx * f, self.c[1] + dy * f]);
        }
        // suffix is decreasing; find k with suffix[k + 1] <= d2 < suffix[k].
        let k = self.suffix[1..].partition_point(|&v| v > d2);
        let f = (1.0 - self.suffix[k + 1] / d2.max(1e-30)).max(0.0).sqrt();
        Err((k as u32, [dx * f, dy * f]))
    }

    fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        let dx = p[0] - self.c[0];
        let dy = p[1] - self.c[1];
        let q2 = dx * dx + dy * dy;
        if q2 == 0.0 {
            return p;
        }
        let f = (1.0 + self.suffix[0] / q2).sqrt();
        [self.c[0] + dx * f, self.c[1] + dy * f]
    }
}

/// Bands left by rocking the paper as it is laid down (the Spanish wave).
#[derive(Clone, Copy, Debug)]
pub struct Rock {
    /// Unit normal of the bands.
    pub n: [f32; 2],
    /// Band spacing.
    pub spacing: f32,
    /// Strength 0..1.
    pub strength: f32,
    /// Wavelength of gentle undulation along the bands (0 for straight bands).
    pub undulate: f32,
}

/// A bath of floating inks.
#[derive(Clone, Debug)]
pub struct Bath {
    /// Every ink used, straight (not premultiplied) sRGB.
    pub inks: Vec<Color>,
    /// Palette: ink index and weight, in order.
    pub palette: Vec<(u16, f32)>,
    /// Operations in the order they were done.
    pub steps: Vec<Step>,
    /// Ink of the bath itself where no drop landed, if any.
    pub ground: Option<u16>,
    /// Default paper color shown beneath bare areas (such as suminagashi) when the
    /// target layer itself is transparent.
    pub paper: Option<Color>,
    /// The area the bath covers, for sprinkles and patterns.
    pub extent: Option<Rect>,
    /// Document units per inch, for physical scale.
    pub inch: f64,
    /// Seed for every random choice.
    pub seed: u64,
    /// Counter so repeated random calls differ.
    pub draws: u64,
    /// Rocking bands applied at transfer.
    pub rocks: Vec<Rock>,
}

/// Where a point of the finished pattern came from.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Hit {
    /// The drop step that holds the point, or [`GROUND`].
    pub step: u32,
    /// Which drop of a [`Step::Rings`] holds it (0 otherwise).
    pub sub: u32,
    /// The point relative to that drop's center when it fell (or its position on
    /// the bath before any step, for the ground).
    pub q: [f32; 2],
}

#[inline(always)]
fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
}

/// Fast `exp(-x)` for `x >= 0`, accurate to ~2e-7 and auto-vectorizable in AVX2.
#[inline(always)]
pub(crate) fn fast_exp_neg(x: f32) -> f32 {
    let x = x.clamp(0.0, 88.0);
    let z = -x * std::f32::consts::LOG2_E;
    let k = z.round();
    let f = z - k;
    let ki = (k as i32 + 127).max(0) as u32;
    let scale = f32::from_bits(ki << 23);
    let p = ((((0.001_333_355_8 * f + 0.009_618_129) * f + 0.055_504_11) * f + 0.240_226_5) * f
        + std::f32::consts::LN_2)
        * f
        + 1.0;
    scale * p
}

/// Fast `sin(x)`, accurate to ~5e-7 and auto-vectorizable in AVX2.
#[inline(always)]
pub(crate) fn fast_sin(x: f32) -> f32 {
    const PI_HI: f32 = 3.141_479_5;
    const PI_LO: f32 = 1.131_614_04e-4;
    let k = (x * std::f32::consts::FRAC_1_PI).round();
    let r = (x - k * PI_HI) - k * PI_LO;
    let r2 = r * r;
    let s = r * (((((2.696_0e-6 * r2 - 1.983_933_5e-4) * r2 + 8.333_319e-3) * r2 - 1.666_666_6e-1) * r2) + 1.0);
    let flip = ((k as i32) & 1) << 31;
    f32::from_bits(s.to_bits() ^ (flip as u32))
}

/// Fast `(sin(x), cos(x))`, accurate to ~2e-6 and auto-vectorizable in AVX2.
#[inline(always)]
pub(crate) fn fast_sin_cos(x: f32) -> (f32, f32) {
    (fast_sin(x), fast_sin(x + std::f32::consts::FRAC_PI_2))
}

/// Whether any of the eight lanes from `g` lies within `sqrt(reach2)` of `c`.
#[inline(always)]
fn group_near<const N: usize>(px: &[f32; N], py: &[f32; N], g: usize, c: [f32; 2], reach2: f32) -> bool {
    let (mut x0, mut x1, mut y0, mut y1) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
    for l in g..g + 8 {
        x0 = x0.min(px[l]);
        x1 = x1.max(px[l]);
        y0 = y0.min(py[l]);
        y1 = y1.max(py[l]);
    }
    let dx = (c[0] - x1).max(x0 - c[0]).max(0.0);
    let dy = (c[1] - y1).max(y0 - c[1]).max(0.0);
    // NaN lanes keep the group in, so they take the same path as a single trace.
    !(dx * dx + dy * dy > reach2)
}

/// A bit per group of eight lanes (at most 64 groups) that has a lane
/// within `sqrt(reach2)` of `c`; every bit when the reach is infinite.
#[inline(always)]
fn groups_near<const N: usize>(px: &[f32; N], py: &[f32; N], c: [f32; 2], reach2: f32) -> u64 {
    let mut m = 0u64;
    for g in (0..N).step_by(8) {
        if !reach2.is_finite() || group_near(px, py, g, c, reach2) {
            m |= 1 << (g / 8);
        }
    }
    m
}

/// Undoes a vortex on all `N` lanes (`live` 0 for lanes that already landed).
#[inline(always)]
fn vortex_n<const N: usize>(px: &mut [f32; N], py: &mut [f32; N], live: &[f32; N], sw: &Swirl, inv_r2: f32) {
    let (cx, cy, reach2, amt) = (sw.c[0], sw.c[1], sw.reach2, sw.amount);
    for l in 0..N {
        let dx = px[l] - cx;
        let dy = py[l] - cy;
        let r2 = dx * dx + dy * dy;
        let active = (r2 <= reach2) && (live[l] > 0.0);
        let th = if active { -(amt * fast_exp_neg(r2 * inv_r2)) } else { 0.0 };
        let (s, c) = fast_sin_cos(th);
        let nx = cx + dx * c - dy * s;
        let ny = cy + dx * s + dy * c;
        px[l] = if active && th != 0.0 { nx } else { px[l] };
        py[l] = if active && th != 0.0 { ny } else { py[l] };
    }
}

/// Eight lanes from `g` as a fixed-size array, so their loops vectorize.
#[inline(always)]
fn lanes8<const N: usize>(a: &mut [f32; N], g: usize) -> &mut [f32; 8] {
    (&mut a[g..g + 8]).try_into().expect("eight lanes")
}

/// Undoes a vortex on eight lanes (`live` 0 for lanes that already landed).
#[inline(always)]
fn vortex8(px: &mut [f32; 8], py: &mut [f32; 8], live: &[f32; 8], sw: &Swirl, inv_r2: f32) {
    let (cx, cy, reach2, amt) = (sw.c[0], sw.c[1], sw.reach2, sw.amount);
    for l in 0..8 {
        let dx = px[l] - cx;
        let dy = py[l] - cy;
        let r2 = dx * dx + dy * dy;
        let active = (r2 <= reach2) && (live[l] > 0.0);
        let th = if active { -(amt * fast_exp_neg(r2 * inv_r2)) } else { 0.0 };
        let (s, c) = fast_sin_cos(th);
        let nx = cx + dx * c - dy * s;
        let ny = cy + dx * s + dy * c;
        px[l] = if active && th != 0.0 { nx } else { px[l] };
        py[l] = if active && th != 0.0 { ny } else { py[l] };
    }
}

/// Whether the box around the eight lanes from `g` meets `bbox` (`[x0, x1, y0, y1]`).
#[inline(always)]
fn group_in_box<const N: usize>(px: &[f32; N], py: &[f32; N], g: usize, bbox: [f32; 4]) -> bool {
    let (mut x0, mut x1, mut y0, mut y1) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
    for l in g..g + 8 {
        x0 = x0.min(px[l]);
        x1 = x1.max(px[l]);
        y0 = y0.min(py[l]);
        y1 = y1.max(py[l]);
    }
    !(x1 < bbox[0] || x0 > bbox[1] || y1 < bbox[2] || y0 > bbox[3])
}

/// Smooth window weight and its slope: 0 before `-ramp_in`, 1 on `[0, len]`, 0 after
/// `len + ramp_out`, smoothstep in between.
#[inline]
fn window(s: f32, len: f32, ramp_in: f32, ramp_out: f32) -> (f32, f32) {
    if s <= -ramp_in || s >= len + ramp_out {
        (0.0, 0.0)
    } else if s < 0.0 {
        let t = (s + ramp_in) / ramp_in;
        (t * t * (3.0 - 2.0 * t), 6.0 * t * (1.0 - t) / ramp_in)
    } else if s <= len {
        (1.0, 0.0)
    } else {
        let t = 1.0 - (s - len) / ramp_out;
        (t * t * (3.0 - 2.0 * t), -6.0 * t * (1.0 - t) / ramp_out)
    }
}

impl Comb {
    /// Weight of the shift at signed distance `d` from the reference tine (1 on a tine).
    #[cfg(test)]
    fn weight(&self, d: f32) -> f32 {
        if self.spacing > 0.0 {
            let u = d * self.inv_spacing;
            let e = fast_exp_neg((u - u.floor()) * self.sp_inv_w);
            (e + self.us / e) * self.norm
        } else {
            let a = d.abs();
            if a > self.reach { 0.0 } else { fast_exp_neg(a * self.inv_w) }
        }
    }

    /// How far ink at signed distance `d` from the reference tine moves. Every
    /// tracer computes it with exactly these operations, so all paths agree bit for bit.
    #[inline(always)]
    fn shift_at(&self, d: f32) -> f32 {
        if self.spacing > 0.0 {
            let u = d * self.inv_spacing;
            let e = fast_exp_neg((u - u.floor()) * self.sp_inv_w);
            (e + self.us / e) * self.norm_shift
        } else {
            let a = d.abs();
            if a > self.reach { 0.0 } else { fast_exp_neg(a * self.inv_w) * self.shift }
        }
    }

    /// Undoes the comb at `p`.
    #[inline(always)]
    fn undo(&self, p: [f32; 2]) -> [f32; 2] {
        let [amp, k, ph] = self.wave;
        let mut x = p[0];
        let mut y = p[1];
        if amp != 0.0 {
            // Straighten the sine path first.
            let s = fast_sin(k * (x * self.m[0] + y * self.m[1]) + ph) * amp;
            x -= s * self.n[0];
            y -= s * self.n[1];
        }
        let w = self.shift_at(x * self.n[0] + y * self.n[1] - self.off);
        x -= w * self.m[0];
        y -= w * self.m[1];
        if amp != 0.0 {
            let s = fast_sin(k * (x * self.m[0] + y * self.m[1]) + ph) * amp;
            x += s * self.n[0];
            y += s * self.n[1];
        }
        [x, y]
    }

    /// Applies the comb at `p` (forward).
    pub fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        let [amp, k, ph] = self.wave;
        let mut x = p[0];
        let mut y = p[1];
        if amp != 0.0 {
            let s = fast_sin(k * (x * self.m[0] + y * self.m[1]) + ph) * amp;
            x -= s * self.n[0];
            y -= s * self.n[1];
        }
        let w = self.shift_at(x * self.n[0] + y * self.n[1] - self.off);
        x += w * self.m[0];
        y += w * self.m[1];
        if amp != 0.0 {
            let s = fast_sin(k * (x * self.m[0] + y * self.m[1]) + ph) * amp;
            x += s * self.n[0];
            y += s * self.n[1];
        }
        [x, y]
    }
}

impl Bouquet {
    /// Applies one staggered row of strictly disjoint compact curls in the right-handed
    /// `(m, n)` frame. Since every curl's support lies strictly inside half the lattice
    /// packing distance and `reach < wavelength`, only the two bracketing `m`-rows `j0`
    /// and `j0 + 1` can ever contain `p`.
    #[inline(always)]
    fn row_rotate(&self, p: [f32; 2], n_shift: f32, amount: f32) -> [f32; 2] {
        let rx = p[0] - self.origin[0];
        let ry = p[1] - self.origin[1];
        let xm = rx * self.m[0] + ry * self.m[1];
        let yn = rx * self.n[0] + ry * self.n[1];
        let j0 = (xm * self.inv_wavelength).floor() as i32;
        for j in [j0, j0 + 1] {
            let cx = j as f32 * self.wavelength;
            let dx = xm - cx;
            let dx2 = dx * dx;
            if dx2 >= self.reach2 {
                continue;
            }
            let stagger = if (j & 1) != 0 { 0.5 * self.spacing } else { 0.0 };
            let i = ((yn - n_shift - stagger) * self.inv_spacing).round() as i32;
            let cy = i as f32 * self.spacing + stagger + n_shift;
            let dy = yn - cy;
            let r2 = dx2 + dy * dy;
            if r2 < self.reach2 {
                let u = 1.0 - r2 * self.inv_reach2;
                let th = amount * fast_exp_neg(r2 * self.inv_r0_2) * (u * u);
                let (s, c) = fast_sin_cos(th);
                let nx = cx + dx * c - dy * s;
                let ny = cy + dx * s + dy * c;
                return [
                    self.origin[0] + nx * self.m[0] + ny * self.n[0],
                    self.origin[1] + nx * self.m[1] + ny * self.n[1],
                ];
            }
        }
        p
    }

    /// Applies the two-row bouquet comb forward.
    #[inline(always)]
    pub fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        let p = self.row_rotate(p, -self.sep, self.amount);
        self.row_rotate(p, self.sep, -self.amount)
    }

    /// Undoes the two-row bouquet comb (exact inverse).
    #[inline(always)]
    fn undo(&self, p: [f32; 2]) -> [f32; 2] {
        let p = self.row_rotate(p, self.sep, self.amount);
        self.row_rotate(p, -self.sep, -self.amount)
    }
}

impl Swirl {
    /// Rotation angle at squared radius `r2`.
    #[inline]
    fn angle(&self, r2: f32) -> f32 {
        if r2 > self.reach2 {
            return 0.0;
        }
        if self.vortex {
            return self.amount * fast_exp_neg(r2 * (1.0 / (self.radius * self.radius)));
        }
        let r = r2.sqrt();
        let d = r - self.radius;
        let w = if self.spacing > 0.0 {
            let u = d / self.spacing;
            let t = (u - u.floor()) * self.spacing;
            let us = fast_exp_neg(self.spacing * self.inv_w);
            let e = fast_exp_neg(t * self.inv_w);
            (e + us / e) / (1.0 + us)
        } else {
            fast_exp_neg(d.abs() * self.inv_w)
        };
        // On the stirred ring itself the divisor is its radius, so ink there moves the
        // full arc length; the floor only keeps the center of a small ring finite.
        let floor = if self.radius > 0.0 { (0.5 / self.inv_w).min(self.radius) } else { 0.5 / self.inv_w };
        self.amount * w / r.max(floor)
    }

    #[inline]
    fn rotate(&self, p: [f32; 2], sign: f32) -> [f32; 2] {
        let dx = p[0] - self.c[0];
        let dy = p[1] - self.c[1];
        let th = self.angle(dx * dx + dy * dy) * sign;
        if th == 0.0 {
            return p;
        }
        let (s, c) = fast_sin_cos(th);
        [self.c[0] + dx * c - dy * s, self.c[1] + dx * s + dy * c]
    }
}

impl Push {
    #[inline]
    fn k(&self, t: f32) -> f32 {
        let a = t.abs();
        if a > self.reach { 0.0 } else { self.shift * fast_exp_neg(a * self.inv_w) }
    }

    /// Undoes the push at `p`.
    #[inline]
    fn undo(&self, p: [f32; 2]) -> [f32; 2] {
        let rx = p[0] - self.a[0];
        let ry = p[1] - self.a[1];
        let t = -rx * self.m[1] + ry * self.m[0];
        let k = self.k(t);
        if k < 1e-5 {
            return p;
        }
        let s1 = rx * self.m[0] + ry * self.m[1];
        if s1 <= -self.ramp_in || s1 >= self.len + self.ramp_out {
            return p;
        }
        // Solve s + k * window(s) = s1. The map is monotone and moves points by 0..k,
        // so the answer lies in [s1 - k, s1]: Newton steps kept inside that bracket.
        let (mut lo, mut hi) = (s1 - k, s1);
        let mut s = s1 - k;
        for _ in 0..8 {
            let (w, dw) = window(s, self.len, self.ramp_in, self.ramp_out);
            let f = s + k * w - s1;
            if f.abs() < 1e-5 {
                break;
            }
            if f > 0.0 {
                hi = s;
            } else {
                lo = s;
            }
            let next = s - f / (1.0 + k * dw);
            s = if next > lo && next < hi { next } else { 0.5 * (lo + hi) };
        }
        let ds = s - s1;
        [p[0] + ds * self.m[0], p[1] + ds * self.m[1]]
    }

    /// Applies the push at `p` (forward).
    pub fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        let rx = p[0] - self.a[0];
        let ry = p[1] - self.a[1];
        let t = -rx * self.m[1] + ry * self.m[0];
        let s = rx * self.m[0] + ry * self.m[1];
        let k = self.k(t);
        if k < 1e-5 {
            // The inverse treats pushes this small as none; so does the forward map.
            return p;
        }
        let (w, _) = window(s, self.len, self.ramp_in, self.ramp_out);
        let d = k * w;
        [p[0] + d * self.m[0], p[1] + d * self.m[1]]
    }
}

impl Shear {
    #[inline(always)]
    fn shift(&self, p: [f32; 2], sign: f32) -> [f32; 2] {
        let s = fast_sin(self.k * dot(p, self.m) + self.phase) * self.amp * sign;
        [p[0] + s * self.n[0], p[1] + s * self.n[1]]
    }
}

impl Step {
    /// Undoes a step that is not a drop.
    #[inline]
    fn undo(&self, p: [f32; 2]) -> [f32; 2] {
        match self {
            Step::Drop(_) => p,
            Step::Comb(c) => c.undo(p),
            Step::Bouquet(b) => b.undo(p),
            Step::Swirl(s) => s.rotate(p, -1.0),
            Step::Push(u) => u.undo(p),
            Step::Shear(s) => s.shift(p, -1.0),
            Step::Rings(_) => p,
        }
    }

    /// Applies the step to a point already on the bath (forward map). Points inside
    /// a new drop's disc are pushed out too; the disc itself is the new ink.
    pub fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        match self {
            Step::Drop(d) => {
                let dx = p[0] - d.c[0];
                let dy = p[1] - d.c[1];
                let q2 = dx * dx + dy * dy;
                if q2 == 0.0 {
                    return p;
                }
                let f = (1.0 + d.r2 / q2).sqrt();
                [d.c[0] + dx * f, d.c[1] + dy * f]
            }
            Step::Comb(c) => c.apply(p),
            Step::Bouquet(b) => b.apply(p),
            Step::Swirl(s) => s.rotate(p, 1.0),
            Step::Push(u) => u.apply(p),
            Step::Shear(s) => s.shift(p, 1.0),
            Step::Rings(r) => r.apply(p),
        }
    }
}

impl Bath {
    /// An empty bath with a palette.
    pub fn new(palette: Vec<(Color, f32)>, ground: Option<Color>, seed: u64, inch: f64) -> Self {
        let mut b = Bath {
            inks: Vec::new(),
            palette: Vec::new(),
            steps: Vec::new(),
            ground: None,
            paper: None,
            extent: None,
            inch,
            seed,
            draws: 0,
            rocks: Vec::new(),
        };
        // Callers keep palettes well under MAX_INKS (see `ink`), so these always fit.
        for (c, w) in palette {
            let i = b.ink(c).unwrap_or(0);
            b.palette.push((i, w.max(0.0)));
        }
        if let Some(g) = ground {
            b.ground = b.ink(g).ok();
        }
        b
    }

    /// The index of ink `c`, adding it if new. Fails once the bath holds
    /// [`MAX_INKS`] distinct inks.
    pub fn ink(&mut self, c: Color) -> Result<u16, String> {
        if let Some(i) = self.inks.iter().position(|k| *k == c) {
            return Ok(i as u16);
        }
        if self.inks.len() >= MAX_INKS {
            return Err(format!("a bath holds at most {MAX_INKS} different inks"));
        }
        self.inks.push(c);
        Ok((self.inks.len() - 1) as u16)
    }

    /// Checks that `n` more steps fit in the bath (at most [`MAX_STEPS`]).
    pub fn room(&self, n: usize) -> Result<(), String> {
        match self.steps.len().checked_add(n) {
            Some(t) if t <= MAX_STEPS => Ok(()),
            _ => Err(format!("the bath would hold more than {MAX_STEPS} steps; use fewer or larger drops and strokes")),
        }
    }

    /// A fresh random stream for the next random operation.
    pub fn next_rng(&mut self, seed: Option<u64>) -> doodla_core::rng::Rng {
        self.draws += 1;
        rng(seed.unwrap_or(self.seed), 0x6d61_7262 ^ self.draws.wrapping_mul(0x9e37_79b9))
    }

    /// A palette ink chosen by weight with `u` in 0..1.
    pub fn pick(&self, u: f32) -> u16 {
        let total: f32 = self.palette.iter().map(|p| p.1).sum();
        if self.palette.is_empty() {
            return 0;
        }
        let mut acc = 0.0;
        let target = u * total;
        for &(i, w) in &self.palette {
            acc += w;
            if target < acc {
                return i;
            }
        }
        self.palette[self.palette.len() - 1].0
    }

    /// Drops ink `ink` of radius `r` at `(x, y)`.
    pub fn drop(&mut self, x: f32, y: f32, r: f32, ink: u16, veins: f32) {
        if r > 0.0 {
            self.steps.push(Step::Drop(Drop { c: [x, y], r, r2: r * r, ink, veins }));
        }
    }

    /// Draws a comb (or a single tine when `spacing` is 0) in direction `angle`.
    #[allow(clippy::too_many_arguments)]
    pub fn comb(
        &mut self,
        angle: f32,
        spacing: f32,
        offset: [f32; 2],
        shift: f32,
        width: f32,
        wave: f32,
        wavelength: f32,
        phase: f32,
    ) {
        let m = [angle.cos(), angle.sin()];
        let n = [-m[1], m[0]];
        let width = width.max(1e-4);
        let inv_w = 1.0 / width;
        let spacing = spacing.max(0.0);
        let inv_spacing = if spacing > 0.0 { 1.0 / spacing } else { 0.0 };
        let us = if spacing > 0.0 { fast_exp_neg(spacing * inv_w) } else { 0.0 };
        let k = if wavelength > 0.0 { TAU / wavelength } else { 0.0 };
        self.steps.push(Step::Comb(Comb {
            m,
            n,
            off: dot(offset, n),
            spacing,
            inv_spacing,
            shift,
            inv_w,
            us,
            norm: 1.0 / (1.0 + us),
            sp_inv_w: spacing * inv_w,
            norm_shift: shift * (1.0 / (1.0 + us)),
            reach: width * 14.0,
            wave: [if k > 0.0 { wave } else { 0.0 }, k, phase - k * dot(offset, m)],
        }));
    }

    /// Draws a bouquet comb (two staggered rows of tines swept in opposing curls)
    /// across the bath in direction `angle`.
    #[allow(clippy::too_many_arguments)]
    pub fn bouquet_comb(
        &mut self,
        angle: f32,
        origin: [f32; 2],
        spacing: f32,
        wavelength: f32,
        radius: f32,
        sep: f32,
        turns: f32,
    ) {
        let m = [angle.cos(), angle.sin()];
        let n = [-m[1], m[0]];
        let spacing = spacing.max(1e-3);
        let wavelength = wavelength.max(1e-3);
        let radius = radius.max(1e-4);
        let d_diag = (0.25 * spacing * spacing + wavelength * wavelength).sqrt();
        let pack = 0.49 * spacing.min(d_diag);
        let reach = pack.min(0.98 * wavelength).max(1e-4);
        let reach2 = reach * reach;
        self.steps.push(Step::Bouquet(Bouquet {
            m,
            n,
            origin,
            spacing,
            inv_spacing: 1.0 / spacing,
            wavelength,
            inv_wavelength: 1.0 / wavelength,
            sep,
            amount: turns * TAU,
            inv_r0_2: 1.0 / (radius * radius),
            reach2,
            inv_reach2: 1.0 / reach2,
        }));
    }

    /// Stirs in a circle (or concentric circles `spacing` apart) about `(x, y)`.
    pub fn stir(&mut self, x: f32, y: f32, radius: f32, shift: f32, width: f32, spacing: f32) {
        let width = width.max(1e-4);
        let reach = if spacing > 0.0 { f32::INFINITY } else { radius + width * 14.0 };
        self.steps.push(Step::Swirl(Swirl {
            c: [x, y],
            radius,
            amount: shift,
            inv_w: 1.0 / width,
            spacing: spacing.max(0.0),
            reach2: reach * reach,
            vortex: false,
        }));
    }

    /// A vortex: rotation by `turns` full turns at the center, fading by `radius`.
    pub fn vortex(&mut self, x: f32, y: f32, radius: f32, turns: f32) {
        let radius = radius.max(1e-4);
        let reach = radius * 4.5;
        self.steps.push(Step::Swirl(Swirl {
            c: [x, y],
            radius,
            amount: turns * TAU,
            inv_w: 1.0,
            spacing: 0.0,
            reach2: reach * reach,
            vortex: true,
        }));
    }

    /// Drags a stylus along `points`: the path is cut into straight pushes about
    /// 1.5 `width` long, and ink on each moves `carry` of its length. Fails, adding
    /// nothing, when that takes more than [`MAX_PUSHES`] pushes or overfills the bath.
    pub fn stylus(&mut self, points: &[[f32; 2]], width: f32, carry: f32) -> Result<(), String> {
        let width = width.max(1e-4);
        let piece = width * 1.5;
        let mut pushes = 0.0f64;
        for seg in points.windows(2) {
            let len = (seg[1][0] as f64 - seg[0][0] as f64).hypot(seg[1][1] as f64 - seg[0][1] as f64);
            if len > 1e-6 {
                pushes += (len / piece as f64).ceil().max(1.0);
            }
        }
        if !(pushes <= MAX_PUSHES as f64) {
            return Err(format!(
                "the stroke would take {pushes:.0} pushes (at most {MAX_PUSHES}); use a wider stylus or a shorter path"
            ));
        }
        self.room(pushes as usize)?;
        for seg in points.windows(2) {
            let (a, b) = (seg[0], seg[1]);
            let d = [b[0] - a[0], b[1] - a[1]];
            let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
            if len <= 1e-6 {
                continue;
            }
            let m = [d[0] / len, d[1] / len];
            let n_dir = [-m[1], m[0]];
            let n = (len / piece).ceil().max(1.0) as usize;
            let l = len / n as f32;
            for i in 0..n {
                let s = l * i as f32;
                let shift = carry * l;
                let pa = [a[0] + m[0] * s, a[1] + m[1] * s];
                let ramp_in = width;
                let ramp_out = (2.0 * width).max(2.0 * shift);
                let reach = width * 14.0;
                // World-space AABB enclosing s in [-ramp_in, l + ramp_out], t in [-reach, reach].
                let s0 = -ramp_in;
                let s1 = l + ramp_out;
                let corners = [
                    [pa[0] + s0 * m[0] - reach * n_dir[0], pa[1] + s0 * m[1] - reach * n_dir[1]],
                    [pa[0] + s0 * m[0] + reach * n_dir[0], pa[1] + s0 * m[1] + reach * n_dir[1]],
                    [pa[0] + s1 * m[0] - reach * n_dir[0], pa[1] + s1 * m[1] - reach * n_dir[1]],
                    [pa[0] + s1 * m[0] + reach * n_dir[0], pa[1] + s1 * m[1] + reach * n_dir[1]],
                ];
                let mut bbox = [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY];
                for c in corners {
                    bbox[0] = bbox[0].min(c[0]);
                    bbox[1] = bbox[1].max(c[0]);
                    bbox[2] = bbox[2].min(c[1]);
                    bbox[3] = bbox[3].max(c[1]);
                }
                self.steps.push(Step::Push(Push {
                    a: pa,
                    m,
                    len: l,
                    shift,
                    inv_w: 1.0 / width,
                    ramp_in,
                    ramp_out,
                    reach,
                    bbox,
                }));
            }
        }
        Ok(())
    }

    /// A sine shear.
    pub fn shear(&mut self, angle: f32, amp: f32, wavelength: f32, phase: f32) {
        let m = [angle.cos(), angle.sin()];
        self.steps.push(Step::Shear(Shear { m, n: [-m[1], m[0]], amp, k: TAU / wavelength.max(1e-4), phase }));
    }

    /// Drops ink again and again at one spot, cycling through `inks`; earlier drops
    /// spread into concentric rings. Stored as one step: drops at a shared center
    /// compose exactly (each one just shrinks `|p - c|²` by its `r²`).
    pub fn rings(&mut self, x: f32, y: f32, radii: &[f32], inks: &[u16], veins: f32) {
        let drops: Vec<(u16, f32)> =
            radii.iter().enumerate().filter(|(_, r)| **r > 0.0).map(|(i, r)| (inks[i % inks.len()], *r)).collect();
        if drops.is_empty() {
            return;
        }
        let mut suffix = vec![0f32; drops.len() + 1];
        for k in (0..drops.len()).rev() {
            suffix[k] = suffix[k + 1] + drops[k].1 * drops[k].1;
        }
        self.steps.push(Step::Rings(Box::new(RingSet { c: [x, y], suffix, drops, veins })));
    }

    /// Number of contiguous leading [`Step::Drop`] steps.
    pub fn drop_prefix_len(&self) -> usize {
        self.steps.iter().take_while(|s| matches!(s, Step::Drop(_))).count()
    }

    /// Where the point `(x, y)` of the finished pattern came from.
    #[inline]
    pub fn trace(&self, x: f32, y: f32) -> Hit {
        let mut p = [x, y];
        for (i, s) in self.steps.iter().enumerate().rev() {
            match s {
                Step::Drop(d) => {
                    let dx = p[0] - d.c[0];
                    let dy = p[1] - d.c[1];
                    let q2 = dx * dx + dy * dy;
                    if q2 < d.r2 {
                        return Hit { step: i as u32, sub: 0, q: [dx, dy] };
                    }
                    let f = (1.0 - d.r2 / q2).sqrt();
                    p = [d.c[0] + dx * f, d.c[1] + dy * f];
                }
                Step::Rings(r) => match r.undo(p) {
                    Ok(np) => p = np,
                    Err((sub, q)) => return Hit { step: i as u32, sub, q },
                },
                _ => p = s.undo(p),
            }
        }
        Hit { step: GROUND, sub: 0, q: p }
    }

    /// [`Bath::trace`] for `N` points at once (a multiple of 8 keeps every vector
    /// full). Drops, combs and shears run vectorized across all lanes; swirls and
    /// pushes skip the whole batch whenever its bounding box lies outside their
    /// reach. Results are bit-identical to [`Bath::trace`].
    #[inline]
    pub fn trace_lanes<const N: usize>(&self, x: [f32; N], y: [f32; N], wide: Wide) -> [Hit; N] {
        #[cfg(target_arch = "x86_64")]
        if wide.avx2 {
            // SAFETY: `Wide::detect` only sets the flag when the CPU supports AVX2.
            return unsafe { self.trace_lanes_avx2(x, y, 0) };
        }
        let _ = wide;
        self.trace_lanes_body(x, y, 0)
    }

    /// Traces `N` points backward through `steps[drop_end..]` only, leaving them in
    /// the pre-comb plane (or returning a landed [`Hit`] if any non-prefix drop or
    /// ring set captured a lane).
    #[inline]
    pub fn trace_tail_lanes<const N: usize>(&self, x: [f32; N], y: [f32; N], drop_end: usize, wide: Wide) -> [Hit; N] {
        #[cfg(target_arch = "x86_64")]
        if wide.avx2 {
            // SAFETY: `Wide::detect` only sets the flag when the CPU supports AVX2.
            return unsafe { self.trace_lanes_avx2(x, y, drop_end) };
        }
        let _ = wide;
        self.trace_lanes_body(x, y, drop_end)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn trace_lanes_avx2<const N: usize>(&self, x: [f32; N], y: [f32; N], stop_at: usize) -> [Hit; N] {
        self.trace_lanes_body(x, y, stop_at)
    }

    #[inline(always)]
    fn trace_lanes_body<const N: usize>(&self, x: [f32; N], y: [f32; N], stop_at: usize) -> [Hit; N] {
        let (mut px, mut py) = (x, y);
        let mut step = [GROUND; N];
        let mut sub = [0u32; N];
        let mut qx = [0f32; N];
        let mut qy = [0f32; N];
        // 1 while a lane is still walking, 0 once it has landed.
        let mut live = [1f32; N];
        let mut all_live = true;
        for (i, s) in self.steps[stop_at..].iter().enumerate().rev() {
            let step_idx = (stop_at + i) as u32;
            match s {
                Step::Drop(d) => {
                    // An integer OR (not a float sum) so the loop vectorizes.
                    let mut left = 0u32;
                    let mut hit_any = 0u32;
                    for l in 0..N {
                        let dx = px[l] - d.c[0];
                        let dy = py[l] - d.c[1];
                        let q2 = dx * dx + dy * dy;
                        let ins = if q2 < d.r2 { live[l] } else { 0.0 };
                        let f = (1.0 - d.r2 / q2.max(d.r2)).sqrt();
                        let mv = live[l] - ins;
                        let (mx, my) = (d.c[0] + dx * f, d.c[1] + dy * f);
                        px[l] = if mv > 0.0 { mx } else { px[l] };
                        py[l] = if mv > 0.0 { my } else { py[l] };
                        step[l] = if ins > 0.0 { step_idx } else { step[l] };
                        qx[l] = if ins > 0.0 { dx } else { qx[l] };
                        qy[l] = if ins > 0.0 { dy } else { qy[l] };
                        live[l] -= ins;
                        hit_any |= (ins > 0.0) as u32;
                        left |= (live[l] > 0.0) as u32;
                    }
                    if hit_any != 0 {
                        all_live = false;
                    }
                    if left == 0 {
                        break;
                    }
                }
                Step::Comb(c) => {
                    if c.wave[0] == 0.0 && c.spacing > 0.0 {
                        // Straight periodic comb: fully branchless & AVX2-vectorizable.
                        let (m0, m1, n0, n1) = (c.m[0], c.m[1], c.n[0], c.n[1]);
                        let (off, inv_sp, sp_inv_w, us, norm_shift) =
                            (c.off, c.inv_spacing, c.sp_inv_w, c.us, c.norm_shift);
                        if all_live {
                            for l in 0..N {
                                let d = px[l] * n0 + py[l] * n1 - off;
                                let u = d * inv_sp;
                                let e = fast_exp_neg((u - u.floor()) * sp_inv_w);
                                let w = (e + us / e) * norm_shift;
                                px[l] -= w * m0;
                                py[l] -= w * m1;
                            }
                        } else {
                            for l in 0..N {
                                let d = px[l] * n0 + py[l] * n1 - off;
                                let u = d * inv_sp;
                                let e = fast_exp_neg((u - u.floor()) * sp_inv_w);
                                let w = ((e + us / e) * norm_shift) * live[l];
                                px[l] -= w * m0;
                                py[l] -= w * m1;
                            }
                        }
                    } else if c.spacing > 0.0 {
                        // Wavy periodic comb: fully vectorizable.
                        let (m0, m1, n0, n1) = (c.m[0], c.m[1], c.n[0], c.n[1]);
                        let (off, inv_sp, sp_inv_w, us, norm_shift) =
                            (c.off, c.inv_spacing, c.sp_inv_w, c.us, c.norm_shift);
                        let [amp, k, ph] = c.wave;
                        for l in 0..N {
                            let mut lx = px[l];
                            let mut ly = py[l];
                            let s1 = fast_sin(k * (lx * m0 + ly * m1) + ph) * amp;
                            lx -= s1 * n0;
                            ly -= s1 * n1;
                            let d = lx * n0 + ly * n1 - off;
                            let u = d * inv_sp;
                            let e = fast_exp_neg((u - u.floor()) * sp_inv_w);
                            let w = (e + us / e) * norm_shift;
                            lx -= w * m0;
                            ly -= w * m1;
                            let s2 = fast_sin(k * (lx * m0 + ly * m1) + ph) * amp;
                            lx += s2 * n0;
                            ly += s2 * n1;
                            let lv = live[l] > 0.0;
                            px[l] = if lv { lx } else { px[l] };
                            py[l] = if lv { ly } else { py[l] };
                        }
                    } else {
                        // Single tine: skip batch if its AABB is outside reach (when straight).
                        if c.wave[0] == 0.0 {
                            let (n0, n1, off, reach) = (c.n[0], c.n[1], c.off, c.reach);
                            let mut dmin = f32::INFINITY;
                            let mut dmax = f32::NEG_INFINITY;
                            for l in 0..N {
                                let d = px[l] * n0 + py[l] * n1 - off;
                                dmin = dmin.min(d);
                                dmax = dmax.max(d);
                            }
                            if dmin > reach || dmax < -reach {
                                continue;
                            }
                        }
                        for l in 0..N {
                            if live[l] > 0.0 {
                                let p = c.undo([px[l], py[l]]);
                                px[l] = p[0];
                                py[l] = p[1];
                            }
                        }
                    }
                }
                Step::Shear(sh) => {
                    let (m0, m1, n0, n1, k, ph, amp) = (sh.m[0], sh.m[1], sh.n[0], sh.n[1], sh.k, sh.phase, -sh.amp);
                    if all_live {
                        for l in 0..N {
                            let s = fast_sin(k * (px[l] * m0 + py[l] * m1) + ph) * amp;
                            px[l] += s * n0;
                            py[l] += s * n1;
                        }
                    } else {
                        for l in 0..N {
                            let s = fast_sin(k * (px[l] * m0 + py[l] * m1) + ph) * amp * live[l];
                            px[l] += s * n0;
                            py[l] += s * n1;
                        }
                    }
                }
                Step::Swirl(sw) => {
                    // Groups of eight lanes (one pixel's subsamples, or eight neighbors)
                    // out of reach skip the step; that is exact, since the step leaves
                    // every point beyond its reach where it is.
                    let reach2 = sw.reach2;
                    let inv_r2 = 1.0 / (sw.radius * sw.radius);
                    let near = groups_near(&px, &py, sw.c, reach2);
                    if near == 0 {
                        continue;
                    }
                    if sw.vortex && 2 * near.count_ones() as usize >= N / 8 {
                        // Most lanes are in reach: one wide loop keeps eight independent
                        // vector chains in flight.
                        vortex_n(&mut px, &mut py, &live, sw, inv_r2);
                        continue;
                    }
                    for g in (0..N).step_by(8) {
                        if near & (1 << (g / 8)) == 0 {
                            continue;
                        }
                        if sw.vortex {
                            let (gx, gy, gl) = (lanes8(&mut px, g), lanes8(&mut py, g), lanes8(&mut live, g));
                            vortex8(gx, gy, gl, sw, inv_r2);
                        } else {
                            for l in g..g + 8 {
                                if live[l] > 0.0 {
                                    let p = sw.rotate([px[l], py[l]], -1.0);
                                    px[l] = p[0];
                                    py[l] = p[1];
                                }
                            }
                        }
                    }
                }
                Step::Push(u) => {
                    for g in (0..N).step_by(8) {
                        if !group_in_box(&px, &py, g, u.bbox) {
                            continue;
                        }
                        for l in g..g + 8 {
                            if live[l] > 0.0 {
                                let p = u.undo([px[l], py[l]]);
                                px[l] = p[0];
                                py[l] = p[1];
                            }
                        }
                    }
                }
                Step::Bouquet(bq) => {
                    // Branchless vectorized two-row staggered bouquet comb undo.
                    let (ox, oy) = (bq.origin[0], bq.origin[1]);
                    let (m0, m1, n0, n1) = (bq.m[0], bq.m[1], bq.n[0], bq.n[1]);
                    let (sp, inv_sp, wl, inv_wl) = (bq.spacing, bq.inv_spacing, bq.wavelength, bq.inv_wavelength);
                    let (reach2, inv_reach2, inv_r0_2) = (bq.reach2, bq.inv_reach2, bq.inv_r0_2);
                    for (n_shift, amount) in [(bq.sep, bq.amount), (-bq.sep, -bq.amount)] {
                        for l in 0..N {
                            let rx = px[l] - ox;
                            let ry = py[l] - oy;
                            let xm = rx * m0 + ry * m1;
                            let yn = rx * n0 + ry * n1;
                            let jf0 = (xm * inv_wl).floor();
                            let jf1 = jf0 + 1.0;
                            // Candidate row j0
                            let cx0 = jf0 * wl;
                            let dx0 = xm - cx0;
                            let odd0 = jf0 - (jf0 * 0.5).floor() * 2.0;
                            let st0 = odd0 * (0.5 * sp);
                            let cy0 = ((yn - n_shift - st0) * inv_sp).round() * sp + st0 + n_shift;
                            let dy0 = yn - cy0;
                            let r2_0 = dx0 * dx0 + dy0 * dy0;
                            // Candidate row j0 + 1 (disjoint support with j0)
                            let cx1 = jf1 * wl;
                            let dx1 = xm - cx1;
                            let odd1 = 1.0 - odd0;
                            let st1 = odd1 * (0.5 * sp);
                            let cy1 = ((yn - n_shift - st1) * inv_sp).round() * sp + st1 + n_shift;
                            let dy1 = yn - cy1;
                            let r2_1 = dx1 * dx1 + dy1 * dy1;
                            let use0 = r2_0 < reach2;
                            let cx = if use0 { cx0 } else { cx1 };
                            let cy = if use0 { cy0 } else { cy1 };
                            let dx = if use0 { dx0 } else { dx1 };
                            let dy = if use0 { dy0 } else { dy1 };
                            let r2 = if use0 { r2_0 } else { r2_1 };
                            let active = (r2 < reach2) && (live[l] > 0.0);
                            let r2_cl = r2.min(reach2);
                            let u = 1.0 - r2_cl * inv_reach2;
                            let th = if active { amount * fast_exp_neg(r2_cl * inv_r0_2) * (u * u) } else { 0.0 };
                            let (s, c) = fast_sin_cos(th);
                            let nx = cx + dx * c - dy * s;
                            let ny = cy + dx * s + dy * c;
                            let wx = ox + nx * m0 + ny * n0;
                            let wy = oy + nx * m1 + ny * n1;
                            px[l] = if active { wx } else { px[l] };
                            py[l] = if active { wy } else { py[l] };
                        }
                    }
                }
                Step::Rings(r) => {
                    // Vectorized fast path when all lanes lie outside the ring set.
                    let (cx, cy, total) = (r.c[0], r.c[1], r.suffix[0]);
                    let mut any_in = 0u32;
                    for l in 0..N {
                        let dx = px[l] - cx;
                        let dy = py[l] - cy;
                        any_in |= ((dx * dx + dy * dy < total) && (live[l] > 0.0)) as u32;
                    }
                    if any_in == 0 {
                        for l in 0..N {
                            let dx = px[l] - cx;
                            let dy = py[l] - cy;
                            let d2 = (dx * dx + dy * dy).max(total);
                            let f = (1.0 - total / d2).sqrt();
                            let lv = live[l] > 0.0;
                            px[l] = if lv { cx + dx * f } else { px[l] };
                            py[l] = if lv { cy + dy * f } else { py[l] };
                        }
                        continue;
                    }
                    let mut left = 0u32;
                    for l in 0..N {
                        if live[l] > 0.0 {
                            match r.undo([px[l], py[l]]) {
                                Ok(p) => {
                                    px[l] = p[0];
                                    py[l] = p[1];
                                }
                                Err((k, q)) => {
                                    step[l] = step_idx;
                                    sub[l] = k;
                                    qx[l] = q[0];
                                    qy[l] = q[1];
                                    live[l] = 0.0;
                                    all_live = false;
                                }
                            }
                        }
                        left |= (live[l] > 0.0) as u32;
                    }
                    if left == 0 {
                        break;
                    }
                }
            }
        }
        std::array::from_fn(|l| {
            if step[l] == GROUND {
                Hit { step: GROUND, sub: 0, q: [px[l], py[l]] }
            } else {
                Hit { step: step[l], sub: sub[l], q: [qx[l], qy[l]] }
            }
        })
    }

    /// True if `steps[drop_end..]` contains only smooth warps (no drops or ring sets).
    pub fn tail_is_pure_warps(&self, drop_end: usize) -> bool {
        self.steps[drop_end..].iter().all(|s| !matches!(s, Step::Drop(_) | Step::Rings(_)))
    }

    /// Traces `N` points in-place backward through `steps[drop_end..]` when it contains
    /// only smooth warps (no drops or ring sets), avoiding per-lane `Hit` state and copies.
    #[inline]
    pub fn trace_warps_in_place<const N: usize>(
        &self,
        px: &mut [f32; N],
        py: &mut [f32; N],
        drop_end: usize,
        wide: Wide,
    ) {
        #[cfg(target_arch = "x86_64")]
        if wide.avx512f {
            // SAFETY: `Wide::detect` checks AVX-512F.
            unsafe { self.trace_warps_avx512(px, py, drop_end) };
            return;
        } else if wide.avx2 {
            // SAFETY: `Wide::detect` checks AVX2.
            unsafe { self.trace_warps_avx2(px, py, drop_end) };
            return;
        }
        let _ = wide;
        self.trace_warps_body(px, py, drop_end);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx512f")]
    fn trace_warps_avx512<const N: usize>(&self, px: &mut [f32; N], py: &mut [f32; N], drop_end: usize) {
        self.trace_warps_body(px, py, drop_end);
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn trace_warps_avx2<const N: usize>(&self, px: &mut [f32; N], py: &mut [f32; N], drop_end: usize) {
        self.trace_warps_body(px, py, drop_end);
    }

    #[inline(always)]
    fn trace_warps_body<const N: usize>(&self, px: &mut [f32; N], py: &mut [f32; N], drop_end: usize) {
        for s in self.steps[drop_end..].iter().rev() {
            match s {
                Step::Comb(c) => {
                    if c.wave[0] == 0.0 && c.spacing > 0.0 {
                        let (m0, m1, n0, n1) = (c.m[0], c.m[1], c.n[0], c.n[1]);
                        let (off, inv_sp, sp_inv_w, us, norm_shift) =
                            (c.off, c.inv_spacing, c.sp_inv_w, c.us, c.norm_shift);
                        for l in 0..N {
                            let d = px[l] * n0 + py[l] * n1 - off;
                            let u = d * inv_sp;
                            let e = fast_exp_neg((u - u.floor()) * sp_inv_w);
                            let w = (e + us / e) * norm_shift;
                            px[l] -= w * m0;
                            py[l] -= w * m1;
                        }
                    } else if c.spacing > 0.0 {
                        let (m0, m1, n0, n1) = (c.m[0], c.m[1], c.n[0], c.n[1]);
                        let (off, inv_sp, sp_inv_w, us, norm_shift) =
                            (c.off, c.inv_spacing, c.sp_inv_w, c.us, c.norm_shift);
                        let [amp, k, ph] = c.wave;
                        for l in 0..N {
                            let mut lx = px[l];
                            let mut ly = py[l];
                            let s1 = fast_sin(k * (lx * m0 + ly * m1) + ph) * amp;
                            lx -= s1 * n0;
                            ly -= s1 * n1;
                            let d = lx * n0 + ly * n1 - off;
                            let u = d * inv_sp;
                            let e = fast_exp_neg((u - u.floor()) * sp_inv_w);
                            let w = (e + us / e) * norm_shift;
                            lx -= w * m0;
                            ly -= w * m1;
                            let s2 = fast_sin(k * (lx * m0 + ly * m1) + ph) * amp;
                            px[l] = lx + s2 * n0;
                            py[l] = ly + s2 * n1;
                        }
                    } else {
                        if c.wave[0] == 0.0 {
                            let (n0, n1, off, reach) = (c.n[0], c.n[1], c.off, c.reach);
                            let mut dmin = f32::INFINITY;
                            let mut dmax = f32::NEG_INFINITY;
                            for l in 0..N {
                                let d = px[l] * n0 + py[l] * n1 - off;
                                dmin = dmin.min(d);
                                dmax = dmax.max(d);
                            }
                            if dmin > reach || dmax < -reach {
                                continue;
                            }
                        }
                        for l in 0..N {
                            let p = c.undo([px[l], py[l]]);
                            px[l] = p[0];
                            py[l] = p[1];
                        }
                    }
                }
                Step::Shear(sh) => {
                    let (m0, m1, n0, n1, k, ph, amp) = (sh.m[0], sh.m[1], sh.n[0], sh.n[1], sh.k, sh.phase, -sh.amp);
                    for l in 0..N {
                        let s = fast_sin(k * (px[l] * m0 + py[l] * m1) + ph) * amp;
                        px[l] += s * n0;
                        py[l] += s * n1;
                    }
                }
                Step::Swirl(sw) => {
                    // Groups of eight lanes (one pixel's subsamples, or eight neighbors)
                    // out of reach skip the step; that is exact, since the step leaves
                    // every point beyond its reach where it is.
                    let reach2 = sw.reach2;
                    let inv_r2 = 1.0 / (sw.radius * sw.radius);
                    let near = groups_near(px, py, sw.c, reach2);
                    if near == 0 {
                        continue;
                    }
                    if sw.vortex && 2 * near.count_ones() as usize >= N / 8 {
                        vortex_n(px, py, &[1.0; N], sw, inv_r2);
                        continue;
                    }
                    for g in (0..N).step_by(8) {
                        if near & (1 << (g / 8)) == 0 {
                            continue;
                        }
                        if sw.vortex {
                            vortex8(lanes8(px, g), lanes8(py, g), &[1.0; 8], sw, inv_r2);
                        } else {
                            for l in g..g + 8 {
                                {
                                    let p = sw.rotate([px[l], py[l]], -1.0);
                                    px[l] = p[0];
                                    py[l] = p[1];
                                }
                            }
                        }
                    }
                }
                Step::Push(u) => {
                    for g in (0..N).step_by(8) {
                        if !group_in_box(px, py, g, u.bbox) {
                            continue;
                        }
                        for l in g..g + 8 {
                            {
                                let p = u.undo([px[l], py[l]]);
                                px[l] = p[0];
                                py[l] = p[1];
                            }
                        }
                    }
                }
                Step::Bouquet(bq) => {
                    let (ox, oy) = (bq.origin[0], bq.origin[1]);
                    let (m0, m1, n0, n1) = (bq.m[0], bq.m[1], bq.n[0], bq.n[1]);
                    let (sp, inv_sp, wl, inv_wl) = (bq.spacing, bq.inv_spacing, bq.wavelength, bq.inv_wavelength);
                    let (reach2, inv_reach2, inv_r0_2) = (bq.reach2, bq.inv_reach2, bq.inv_r0_2);
                    for (n_shift, amount) in [(bq.sep, bq.amount), (-bq.sep, -bq.amount)] {
                        for l in 0..N {
                            let rx = px[l] - ox;
                            let ry = py[l] - oy;
                            let xm = rx * m0 + ry * m1;
                            let yn = rx * n0 + ry * n1;
                            let jf0 = (xm * inv_wl).floor();
                            let jf1 = jf0 + 1.0;
                            let cx0 = jf0 * wl;
                            let dx0 = xm - cx0;
                            let odd0 = jf0 - (jf0 * 0.5).floor() * 2.0;
                            let st0 = odd0 * (0.5 * sp);
                            let cy0 = ((yn - n_shift - st0) * inv_sp).round() * sp + st0 + n_shift;
                            let dy0 = yn - cy0;
                            let r2_0 = dx0 * dx0 + dy0 * dy0;
                            let cx1 = jf1 * wl;
                            let dx1 = xm - cx1;
                            let odd1 = 1.0 - odd0;
                            let st1 = odd1 * (0.5 * sp);
                            let cy1 = ((yn - n_shift - st1) * inv_sp).round() * sp + st1 + n_shift;
                            let dy1 = yn - cy1;
                            let r2_1 = dx1 * dx1 + dy1 * dy1;
                            let use0 = r2_0 < reach2;
                            let cx = if use0 { cx0 } else { cx1 };
                            let cy = if use0 { cy0 } else { cy1 };
                            let dx = if use0 { dx0 } else { dx1 };
                            let dy = if use0 { dy0 } else { dy1 };
                            let r2 = if use0 { r2_0 } else { r2_1 };
                            let active = r2 < reach2;
                            let r2_cl = r2.min(reach2);
                            let u = 1.0 - r2_cl * inv_reach2;
                            let th = if active { amount * fast_exp_neg(r2_cl * inv_r0_2) * (u * u) } else { 0.0 };
                            let (s, c) = fast_sin_cos(th);
                            let nx = cx + dx * c - dy * s;
                            let ny = cy + dx * s + dy * c;
                            let wx = ox + nx * m0 + ny * n0;
                            let wy = oy + nx * m1 + ny * n1;
                            px[l] = if active { wx } else { px[l] };
                            py[l] = if active { wy } else { py[l] };
                        }
                    }
                }
                Step::Drop(_) | Step::Rings(_) => unreachable!("tail_is_pure_warps guarantees no drops/rings"),
            }
        }
    }

    /// The drop a hit landed in: its ink, radius and rim strength. `None` for the
    /// ground.
    #[inline]
    pub fn drop_of(&self, h: &Hit) -> Option<(u16, f32, f32)> {
        if h.step == GROUND {
            return None;
        }
        match &self.steps[h.step as usize] {
            Step::Drop(d) => Some((d.ink, d.r, d.veins)),
            Step::Rings(r) => r.drops.get(h.sub as usize).map(|&(ink, rad)| (ink, rad, r.veins)),
            _ => None,
        }
    }

    /// The ink index for a hit, or `None` where the ground is bare.
    #[inline]
    pub fn ink_of(&self, h: &Hit) -> Option<u16> {
        if h.step == GROUND { self.ground } else { self.drop_of(h).map(|d| d.0) }
    }

    /// Number of drops (each ring counts).
    pub fn drop_count(&self) -> usize {
        self.steps
            .iter()
            .map(|s| match s {
                Step::Drop(_) => 1,
                Step::Rings(r) => r.drops.len(),
                _ => 0,
            })
            .sum()
    }
}

// ---------------------------------------------------------------------------
// Batched drop tracer: AVX2 / AVX-512 kernels that drop captured lanes as they go

/// Portable fallback drop block runner on `N` lanes (`N` a multiple of 8).
#[inline(always)]
fn drop_block_portable<const N: usize>(
    drops: &[Drop],
    base_idx: usize,
    px: &mut [f32; N],
    py: &mut [f32; N],
    step: &mut [u32; N],
    qx: &mut [f32; N],
    qy: &mut [f32; N],
    n: usize,
) {
    let mut live = [0.0f32; N];
    for l in live.iter_mut().take(n) {
        *l = 1.0;
    }
    for (i, d) in drops.iter().enumerate().rev() {
        let step_idx = (base_idx + i) as u32;
        let mut left = 0u32;
        for l in 0..N {
            let dx = px[l] - d.c[0];
            let dy = py[l] - d.c[1];
            let q2 = dx * dx + dy * dy;
            let ins = if q2 < d.r2 { live[l] } else { 0.0 };
            let f = (1.0 - d.r2 / q2.max(d.r2)).sqrt();
            let mv = live[l] - ins;
            let (mx, my) = (d.c[0] + dx * f, d.c[1] + dy * f);
            px[l] = if mv > 0.0 { mx } else { px[l] };
            py[l] = if mv > 0.0 { my } else { py[l] };
            step[l] = if ins > 0.0 { step_idx } else { step[l] };
            qx[l] = if ins > 0.0 { dx } else { qx[l] };
            qy[l] = if ins > 0.0 { dy } else { qy[l] };
            live[l] -= ins;
            left |= (live[l] > 0.0) as u32;
        }
        if left == 0 {
            break;
        }
    }
}

#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2")]
fn drop_block_avx2_only<const N: usize>(
    drops: &[Drop],
    base_idx: usize,
    px: &mut [f32; N],
    py: &mut [f32; N],
    step: &mut [u32; N],
    qx: &mut [f32; N],
    qy: &mut [f32; N],
    n: usize,
) {
    drop_block_portable(drops, base_idx, px, py, step, qx, qy, n);
}

/// Register-resident AVX2 drop kernel. It uses separate multiplies and adds (never
/// fused), so every lane rounds exactly as the portable path does and the same
/// pixels come out on every CPU for `V` vectors (`V * 8 == N` lanes, `V` in `{1, 2, 4}`).
/// Keeps `vx[V]` and `vy[V]` in YMM registers across the entire drop slice and handles rare
/// drop captures on a cold inline path without spilling.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx2,fma")]
#[allow(clippy::too_many_arguments)]
unsafe fn drop_block_avx2_fma<const N: usize, const V: usize>(
    drops: &[Drop],
    base_idx: usize,
    px_arr: &mut [f32; N],
    py_arr: &mut [f32; N],
    step: &mut [u32; N],
    qx: &mut [f32; N],
    qy: &mut [f32; N],
    n: usize,
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(V * 8, N);
    let one = _mm256_set1_ps(1.0);

    let mut vx = [_mm256_setzero_ps(); V];
    let mut vy = [_mm256_setzero_ps(); V];
    let mut live_bits = [0i32; V];
    for v in 0..V {
        // SAFETY: `v * 8 + 8 <= N`.
        vx[v] = unsafe { _mm256_loadu_ps(px_arr.as_ptr().add(v * 8)) };
        vy[v] = unsafe { _mm256_loadu_ps(py_arr.as_ptr().add(v * 8)) };
        let cnt = n.saturating_sub(v * 8).min(8);
        live_bits[v] = if cnt == 8 { 0xff } else { (1 << cnt) - 1 };
    }

    for (i, d) in drops.iter().enumerate().rev() {
        let cx = _mm256_set1_ps(d.c[0]);
        let cy = _mm256_set1_ps(d.c[1]);
        let r2 = _mm256_set1_ps(d.r2);
        let mut any_hit = false;

        for v in 0..V {
            let dx = _mm256_sub_ps(vx[v], cx);
            let dy = _mm256_sub_ps(vy[v], cy);
            let q2 = _mm256_add_ps(_mm256_mul_ps(dx, dx), _mm256_mul_ps(dy, dy));
            let mut m = _mm256_movemask_ps(_mm256_cmp_ps::<_CMP_LT_OQ>(q2, r2)) & live_bits[v];
            if m != 0 {
                any_hit = true;
                live_bits[v] &= !m;
                let step_idx = (base_idx + i) as u32;
                let mut sdx = [0.0f32; 8];
                let mut sdy = [0.0f32; 8];
                // SAFETY: 8-element stack arrays.
                unsafe {
                    _mm256_storeu_ps(sdx.as_mut_ptr(), dx);
                    _mm256_storeu_ps(sdy.as_mut_ptr(), dy);
                }
                while m != 0 {
                    let k = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let idx = v * 8 + k;
                    step[idx] = step_idx;
                    qx[idx] = sdx[k];
                    qy[idx] = sdy[k];
                }
            }
            let q2_cl = _mm256_max_ps(q2, r2);
            let f = _mm256_sqrt_ps(_mm256_sub_ps(one, _mm256_div_ps(r2, q2_cl)));
            vx[v] = _mm256_add_ps(cx, _mm256_mul_ps(dx, f));
            vy[v] = _mm256_add_ps(cy, _mm256_mul_ps(dy, f));
        }

        if any_hit {
            let mut rem = 0i32;
            for v in 0..V {
                rem |= live_bits[v];
            }
            if rem == 0 {
                break;
            }
        }
    }

    for v in 0..V {
        // SAFETY: `v * 8 + 8 <= N`.
        unsafe {
            _mm256_storeu_ps(px_arr.as_mut_ptr().add(v * 8), vx[v]);
            _mm256_storeu_ps(py_arr.as_mut_ptr().add(v * 8), vy[v]);
        }
    }
}

/// Register-resident AVX-512F drop kernel for `V` 512-bit vectors (`V * 16 == N` lanes,
/// `V` in `{1, 2, 4}` -> 16, 32, or 64 lanes). Uses hardware `__mmask16` masks and keeps all
/// lane coordinates in ZMM registers across the drop slice with zero spills.
#[cfg(target_arch = "x86_64")]
#[target_feature(enable = "avx512f")]
#[allow(clippy::too_many_arguments)]
unsafe fn drop_block_avx512<const N: usize, const V: usize>(
    drops: &[Drop],
    base_idx: usize,
    px_arr: &mut [f32; N],
    py_arr: &mut [f32; N],
    step: &mut [u32; N],
    qx: &mut [f32; N],
    qy: &mut [f32; N],
    n: usize,
) {
    use std::arch::x86_64::*;

    debug_assert_eq!(V * 16, N);
    let one = _mm512_set1_ps(1.0);

    let mut vx = [_mm512_setzero_ps(); V];
    let mut vy = [_mm512_setzero_ps(); V];
    let mut live_bits = [0u16; V];
    for v in 0..V {
        // SAFETY: `v * 16 + 16 <= N`.
        vx[v] = unsafe { _mm512_loadu_ps(px_arr.as_ptr().add(v * 16)) };
        vy[v] = unsafe { _mm512_loadu_ps(py_arr.as_ptr().add(v * 16)) };
        let cnt = n.saturating_sub(v * 16).min(16);
        live_bits[v] = if cnt == 16 { 0xffff } else { (1u16 << cnt) - 1 };
    }

    for (i, d) in drops.iter().enumerate().rev() {
        let cx = _mm512_set1_ps(d.c[0]);
        let cy = _mm512_set1_ps(d.c[1]);
        let r2 = _mm512_set1_ps(d.r2);
        let mut any_hit = false;

        for v in 0..V {
            let dx = _mm512_sub_ps(vx[v], cx);
            let dy = _mm512_sub_ps(vy[v], cy);
            let q2 = _mm512_add_ps(_mm512_mul_ps(dx, dx), _mm512_mul_ps(dy, dy));
            let mut m = _mm512_cmp_ps_mask::<_CMP_LT_OQ>(q2, r2) & live_bits[v];
            if m != 0 {
                any_hit = true;
                live_bits[v] &= !m;
                let step_idx = (base_idx + i) as u32;
                let mut sdx = [0.0f32; 16];
                let mut sdy = [0.0f32; 16];
                // SAFETY: 16-element stack arrays.
                unsafe {
                    _mm512_storeu_ps(sdx.as_mut_ptr(), dx);
                    _mm512_storeu_ps(sdy.as_mut_ptr(), dy);
                }
                while m != 0 {
                    let k = m.trailing_zeros() as usize;
                    m &= m - 1;
                    let idx = v * 16 + k;
                    step[idx] = step_idx;
                    qx[idx] = sdx[k];
                    qy[idx] = sdy[k];
                }
            }
            let q2_cl = _mm512_max_ps(q2, r2);
            let f = _mm512_sqrt_ps(_mm512_sub_ps(one, _mm512_div_ps(r2, q2_cl)));
            vx[v] = _mm512_add_ps(cx, _mm512_mul_ps(dx, f));
            vy[v] = _mm512_add_ps(cy, _mm512_mul_ps(dy, f));
        }

        if any_hit {
            let mut rem = 0u16;
            for v in 0..V {
                rem |= live_bits[v];
            }
            if rem == 0 {
                break;
            }
        }
    }

    for v in 0..V {
        // SAFETY: `v * 16 + 16 <= N`.
        unsafe {
            _mm512_storeu_ps(px_arr.as_mut_ptr().add(v * 16), vx[v]);
            _mm512_storeu_ps(py_arr.as_mut_ptr().add(v * 16), vy[v]);
        }
    }
}

/// Register-resident NEON drop kernel. Uses separate multiplies and adds (never fused),
/// so every lane rounds bit-identically to the portable path for `V` 128-bit vectors
/// (`V * 4 == N` lanes, `V` in `{1, 2, 4}` -> 4, 8, or 16 lanes).
#[cfg(target_arch = "aarch64")]
#[target_feature(enable = "neon")]
#[allow(clippy::too_many_arguments)]
unsafe fn drop_block_neon<const N: usize, const V: usize>(
    drops: &[Drop],
    base_idx: usize,
    px_arr: &mut [f32; N],
    py_arr: &mut [f32; N],
    step: &mut [u32; N],
    qx: &mut [f32; N],
    qy: &mut [f32; N],
    n: usize,
) {
    use std::arch::aarch64::*;

    debug_assert_eq!(V * 4, N);
    let one = vdupq_n_f32(1.0);

    let mut vx = [vdupq_n_f32(0.0); V];
    let mut vy = [vdupq_n_f32(0.0); V];
    let mut live_mask = [vdupq_n_u32(0); V];
    for v in 0..V {
        // SAFETY: `v * 4 + 4 <= N`.
        vx[v] = unsafe { vld1q_f32(px_arr.as_ptr().add(v * 4)) };
        vy[v] = unsafe { vld1q_f32(py_arr.as_ptr().add(v * 4)) };
        let cnt = n.saturating_sub(v * 4).min(4);
        let lanes = [
            if cnt > 0 { u32::MAX } else { 0 },
            if cnt > 1 { u32::MAX } else { 0 },
            if cnt > 2 { u32::MAX } else { 0 },
            if cnt > 3 { u32::MAX } else { 0 },
        ];
        live_mask[v] = unsafe { vld1q_u32(lanes.as_ptr()) };
    }

    for (i, d) in drops.iter().enumerate().rev() {
        let cx = vdupq_n_f32(d.c[0]);
        let cy = vdupq_n_f32(d.c[1]);
        let r2 = vdupq_n_f32(d.r2);
        let mut any_hit_v = vdupq_n_u32(0);
        let mut hits = [vdupq_n_u32(0); V];
        let mut dxs = [vdupq_n_f32(0.0); V];
        let mut dys = [vdupq_n_f32(0.0); V];

        for v in 0..V {
            let dx = vsubq_f32(vx[v], cx);
            let dy = vsubq_f32(vy[v], cy);
            let q2 = vaddq_f32(vmulq_f32(dx, dx), vmulq_f32(dy, dy));
            let hit = vandq_u32(vcltq_f32(q2, r2), live_mask[v]);
            dxs[v] = dx;
            dys[v] = dy;
            hits[v] = hit;
            any_hit_v = vorrq_u32(any_hit_v, hit);
            let q2_cl = vmaxnmq_f32(q2, r2);
            let f = vsqrtq_f32(vsubq_f32(one, vdivq_f32(r2, q2_cl)));
            vx[v] = vaddq_f32(cx, vmulq_f32(dx, f));
            vy[v] = vaddq_f32(cy, vmulq_f32(dy, f));
        }

        if vmaxvq_u32(any_hit_v) != 0 {
            let step_idx = (base_idx + i) as u32;
            let mut rem = vdupq_n_u32(0);
            for v in 0..V {
                if vmaxvq_u32(hits[v]) != 0 {
                    live_mask[v] = vbicq_u32(live_mask[v], hits[v]);
                    let mut shm = [0u32; 4];
                    let mut sdx = [0.0f32; 4];
                    let mut sdy = [0.0f32; 4];
                    // SAFETY: 4-element stack arrays.
                    unsafe {
                        vst1q_u32(shm.as_mut_ptr(), hits[v]);
                        vst1q_f32(sdx.as_mut_ptr(), dxs[v]);
                        vst1q_f32(sdy.as_mut_ptr(), dys[v]);
                    }
                    for k in 0..4 {
                        if shm[k] != 0 {
                            let idx = v * 4 + k;
                            step[idx] = step_idx;
                            qx[idx] = sdx[k];
                            qy[idx] = sdy[k];
                        }
                    }
                }
                rem = vorrq_u32(rem, live_mask[v]);
            }
            if vmaxvq_u32(rem) == 0 {
                break;
            }
        }
    }

    for v in 0..V {
        // SAFETY: `v * 4 + 4 <= N`.
        unsafe {
            vst1q_f32(px_arr.as_mut_ptr().add(v * 4), vx[v]);
            vst1q_f32(py_arr.as_mut_ptr().add(v * 4), vy[v]);
        }
    }
}

/// Runs `slice` on `n <= N` lanes using NEON (`V * 4 == N`) and compacts survivors into
/// `px[..w]`, writing landed hits into `out[off + slot[i]]`.
#[cfg(target_arch = "aarch64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_and_compact_neon<const N: usize, const V: usize>(
    slice: &[Drop],
    b_start: usize,
    px: &mut [f32],
    py: &mut [f32],
    slot: &mut [u16],
    src: usize,
    n: usize,
    w: &mut usize,
    off: usize,
    out: &mut [Hit],
) {
    let mut lx = [0.0f32; N];
    let mut ly = [0.0f32; N];
    let mut lstep = [GROUND; N];
    let mut lqx = [0.0f32; N];
    let mut lqy = [0.0f32; N];
    lx[..n].copy_from_slice(&px[src..src + n]);
    ly[..n].copy_from_slice(&py[src..src + n]);
    // SAFETY: NEON is mandatory on aarch64.
    unsafe { drop_block_neon::<N, V>(slice, b_start, &mut lx, &mut ly, &mut lstep, &mut lqx, &mut lqy, n) };
    let mut dst = *w;
    for i in 0..n {
        if lstep[i] != GROUND {
            out[off + slot[src + i] as usize] = Hit { step: lstep[i], sub: 0, q: [lqx[i], lqy[i]] };
        } else {
            px[dst] = lx[i];
            py[dst] = ly[i];
            slot[dst] = slot[src + i];
            dst += 1;
        }
    }
    *w = dst;
}

/// Runs `slice` on `n <= N` lanes using AVX-512 (`V * 16 == N`) and compacts survivors into
/// `px[..w]`, writing landed hits into `out[off + slot[i]]`.
#[cfg(target_arch = "x86_64")]
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_and_compact_avx512<const N: usize, const V: usize>(
    slice: &[Drop],
    b_start: usize,
    px: &mut [f32],
    py: &mut [f32],
    slot: &mut [u16],
    src: usize,
    n: usize,
    w: &mut usize,
    off: usize,
    out: &mut [Hit],
) {
    let mut lx = [0.0f32; N];
    let mut ly = [0.0f32; N];
    let mut lstep = [GROUND; N];
    let mut lqx = [0.0f32; N];
    let mut lqy = [0.0f32; N];
    lx[..n].copy_from_slice(&px[src..src + n]);
    ly[..n].copy_from_slice(&py[src..src + n]);
    // SAFETY: Caller verified `wide.avx512f`.
    unsafe { drop_block_avx512::<N, V>(slice, b_start, &mut lx, &mut ly, &mut lstep, &mut lqx, &mut lqy, n) };
    let mut dst = *w;
    for i in 0..n {
        if lstep[i] != GROUND {
            out[off + slot[src + i] as usize] = Hit { step: lstep[i], sub: 0, q: [lqx[i], lqy[i]] };
        } else {
            px[dst] = lx[i];
            py[dst] = ly[i];
            slot[dst] = slot[src + i];
            dst += 1;
        }
    }
    *w = dst;
}

/// Runs `slice` on `n <= N` lanes packed at `px[src..src+n]` and compacts survivors into
/// `px[..w]`, writing landed hits into `out[off + slot[i]]`.
#[inline(always)]
#[allow(clippy::too_many_arguments)]
fn run_and_compact<const N: usize, const V: usize>(
    slice: &[Drop],
    b_start: usize,
    px: &mut [f32],
    py: &mut [f32],
    slot: &mut [u16],
    src: usize,
    n: usize,
    w: &mut usize,
    off: usize,
    out: &mut [Hit],
    wide: Wide,
) {
    let mut lx = [0.0f32; N];
    let mut ly = [0.0f32; N];
    let mut lstep = [GROUND; N];
    let mut lqx = [0.0f32; N];
    let mut lqy = [0.0f32; N];
    lx[..n].copy_from_slice(&px[src..src + n]);
    ly[..n].copy_from_slice(&py[src..src + n]);
    #[cfg(target_arch = "x86_64")]
    if wide.fma {
        // SAFETY: `Wide::detect` checks both AVX2 and FMA.
        unsafe { drop_block_avx2_fma::<N, V>(slice, b_start, &mut lx, &mut ly, &mut lstep, &mut lqx, &mut lqy, n) };
    } else if wide.avx2 {
        // SAFETY: `Wide::detect` checks AVX2.
        unsafe { drop_block_avx2_only::<N>(slice, b_start, &mut lx, &mut ly, &mut lstep, &mut lqx, &mut lqy, n) };
    } else {
        drop_block_portable::<N>(slice, b_start, &mut lx, &mut ly, &mut lstep, &mut lqx, &mut lqy, n);
    }
    #[cfg(not(target_arch = "x86_64"))]
    {
        let _ = (wide, V);
        drop_block_portable::<N>(slice, b_start, &mut lx, &mut ly, &mut lstep, &mut lqx, &mut lqy, n);
    }
    let mut dst = *w;
    for i in 0..n {
        if lstep[i] != GROUND {
            out[off + slot[src + i] as usize] = Hit { step: lstep[i], sub: 0, q: [lqx[i], lqy[i]] };
        } else {
            px[dst] = lx[i];
            py[dst] = ly[i];
            slot[dst] = slot[src + i];
            dst += 1;
        }
    }
    *w = dst;
}

/// Traces `pts` backward through `drops` (all drops, oldest first) using
/// register-resident AVX-512 (64/32/16-lane), AVX2 (32/16/8-lane), or NEON
/// (16/8/4-lane) blocks, compacting out already-captured lanes across 256-point
/// chunks every 32 drops. Every lane gets exactly the result of [`Bath::trace`]
/// on the same drops.
pub fn trace_drops_compact(drops: &[Drop], pts: &[[f32; 2]], out: &mut [Hit], wide: Wide) {
    debug_assert_eq!(pts.len(), out.len());
    const CHUNK: usize = 256;
    const BLOCK: usize = 32;
    let mut off = 0usize;
    while off < pts.len() {
        let m = (pts.len() - off).min(CHUNK);
        let mut px = [0.0f32; CHUNK];
        let mut py = [0.0f32; CHUNK];
        let mut slot = [0u16; CHUNK];
        for i in 0..m {
            px[i] = pts[off + i][0];
            py[i] = pts[off + i][1];
            slot[i] = i as u16;
        }
        let mut n = m;
        let mut b_end = drops.len();
        while b_end > 0 && n > 0 {
            let b_start = b_end.saturating_sub(BLOCK);
            let slice = &drops[b_start..b_end];
            let mut w = 0usize;
            let mut src = 0usize;
            #[cfg(target_arch = "x86_64")]
            if wide.avx512f {
                while src < n {
                    let rem = n - src;
                    if rem > 32 {
                        let take = rem.min(64);
                        run_and_compact_avx512::<64, 4>(
                            slice, b_start, &mut px, &mut py, &mut slot, src, take, &mut w, off, out,
                        );
                        src += take;
                    } else if rem > 16 {
                        run_and_compact_avx512::<32, 2>(
                            slice, b_start, &mut px, &mut py, &mut slot, src, rem, &mut w, off, out,
                        );
                        src += rem;
                    } else {
                        run_and_compact_avx512::<16, 1>(
                            slice, b_start, &mut px, &mut py, &mut slot, src, rem, &mut w, off, out,
                        );
                        src += rem;
                    }
                }
                n = w;
                b_end = b_start;
                continue;
            }
            #[cfg(target_arch = "aarch64")]
            if wide.neon {
                while src < n {
                    let rem = n - src;
                    if rem > 8 {
                        let take = rem.min(16);
                        run_and_compact_neon::<16, 4>(
                            slice, b_start, &mut px, &mut py, &mut slot, src, take, &mut w, off, out,
                        );
                        src += take;
                    } else if rem > 4 {
                        run_and_compact_neon::<8, 2>(
                            slice, b_start, &mut px, &mut py, &mut slot, src, rem, &mut w, off, out,
                        );
                        src += rem;
                    } else {
                        run_and_compact_neon::<4, 1>(
                            slice, b_start, &mut px, &mut py, &mut slot, src, rem, &mut w, off, out,
                        );
                        src += rem;
                    }
                }
                n = w;
                b_end = b_start;
                continue;
            }
            while src < n {
                let rem = n - src;
                if rem > 16 {
                    let take = rem.min(32);
                    run_and_compact::<32, 4>(
                        slice, b_start, &mut px, &mut py, &mut slot, src, take, &mut w, off, out, wide,
                    );
                    src += take;
                } else if rem > 8 {
                    run_and_compact::<16, 2>(
                        slice, b_start, &mut px, &mut py, &mut slot, src, rem, &mut w, off, out, wide,
                    );
                    src += rem;
                } else {
                    run_and_compact::<8, 1>(
                        slice, b_start, &mut px, &mut py, &mut slot, src, rem, &mut w, off, out, wide,
                    );
                    src += rem;
                }
            }
            n = w;
            b_end = b_start;
        }
        for i in 0..n {
            out[off + slot[i] as usize] = Hit { step: GROUND, sub: 0, q: [px[i], py[i]] };
        }
        off += m;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn bath() -> Bath {
        Bath::new(vec![(Color::BLACK, 1.0), (Color::WHITE, 1.0)], None, 1, 100.0)
    }

    fn roundtrip(step: Step, pts: &[[f32; 2]]) {
        let mut b = bath();
        b.steps.push(step.clone());
        for &p in pts {
            let f = step.apply(p);
            let back = b.trace(f[0], f[1]).q;
            assert!(
                (back[0] - p[0]).abs() < 2e-3 && (back[1] - p[1]).abs() < 2e-3,
                "{step:?} {p:?} -> {f:?} -> {back:?}"
            );
        }
    }

    fn pts() -> Vec<[f32; 2]> {
        let mut v = Vec::new();
        for i in 0..23 {
            for j in 0..19 {
                v.push([i as f32 * 13.7 - 40.0, j as f32 * 17.1 - 30.0]);
            }
        }
        v
    }

    #[test]
    fn every_step_inverts_exactly() {
        let mut b = bath();
        b.comb(0.3, 20.0, [5.0, 7.0], 15.0, 6.0, 0.0, 0.0, 0.0);
        b.comb(1.2, 0.0, [50.0, 50.0], 30.0, 8.0, 0.0, 0.0, 0.0);
        b.comb(-0.4, 25.0, [0.0, 3.0], 12.0, 5.0, 9.0, 60.0, 0.4);
        b.bouquet_comb(0.4, [10.0, 20.0], 40.0, 38.0, 10.0, 8.5, 0.8);
        b.stir(60.0, 70.0, 40.0, 25.0, 8.0, 0.0);
        b.stir(60.0, 70.0, 40.0, 25.0, 8.0, 15.0);
        b.vortex(80.0, 60.0, 30.0, 1.3);
        b.stylus(&[[0.0, 0.0], [90.0, 40.0], [150.0, 160.0]], 10.0, 0.8).unwrap();
        b.shear(0.7, 6.0, 80.0, 0.3);
        for s in b.steps.clone() {
            roundtrip(s, &pts());
        }
    }

    #[test]
    fn drops_preserve_area_and_capture() {
        let mut b = bath();
        b.drop(0.0, 0.0, 10.0, 0, 0.0);
        b.drop(5.0, 0.0, 10.0, 1, 0.0);
        // The newest drop holds its own disc.
        assert_eq!(b.trace(5.0, 0.0).step, 1);
        // The first drop became a ring around the second; total ink area is the sum of
        // the discs. Count samples on a fine grid.
        let (mut a0, mut a1) = (0u32, 0u32);
        let h = 0.25f32;
        for i in -160..160 {
            for j in -160..160 {
                match b.trace(i as f32 * h, j as f32 * h).step {
                    0 => a0 += 1,
                    1 => a1 += 1,
                    _ => {}
                }
            }
        }
        let area = std::f32::consts::PI * 100.0 / (h * h);
        assert!((a0 as f32 / area - 1.0).abs() < 0.02, "{a0} vs {area}");
        assert!((a1 as f32 / area - 1.0).abs() < 0.02, "{a1} vs {area}");
    }

    #[test]
    fn lanes_match_scalar() {
        let mut b = bath();
        for i in 0..40 {
            b.drop((i * 37 % 200) as f32, (i * 53 % 180) as f32, 9.0 + (i % 5) as f32, (i % 2) as u16, 0.0);
        }
        b.comb(0.4, 20.0, [0.0, 0.0], 12.0, 5.0, 3.0, 40.0, 0.0);
        b.bouquet_comb(0.7, [5.0, 10.0], 35.0, 30.0, 8.0, 7.0, 0.7);
        b.vortex(100.0, 90.0, 30.0, 0.8);
        for wide in [Wide::off(), Wide::detect()] {
            for j in 0..40 {
                let xs: [f32; LANES] = std::array::from_fn(|l| l as f32 * 23.3 + j as f32 * 3.1);
                let ys: [f32; LANES] = std::array::from_fn(|l| j as f32 * 4.7 + l as f32 * 0.7);
                let hits = b.trace_lanes::<LANES>(xs, ys, wide);
                for l in 0..LANES {
                    let one = b.trace(xs[l], ys[l]);
                    // Bit patterns, so a sign of zero or a NaN payload cannot hide a difference.
                    assert_eq!(hits[l].step, one.step);
                    assert_eq!(hits[l].sub, one.sub);
                    assert_eq!(hits[l].q.map(f32::to_bits), one.q.map(f32::to_bits));
                }
            }
        }
    }

    #[test]
    fn rings_match_separate_drops() {
        let radii = [6.0, 4.0, 9.0, 3.0, 5.0];
        let mut a = bath();
        a.rings(10.0, 20.0, &radii, &[0, 1], 0.0);
        let mut b = bath();
        for (i, r) in radii.iter().enumerate() {
            b.drop(10.0, 20.0, *r, (i % 2) as u16, 0.0);
        }
        for p in pts() {
            let (ha, hb) = (a.trace(p[0], p[1]), b.trace(p[0], p[1]));
            assert_eq!(a.ink_of(&ha), b.ink_of(&hb), "{p:?}");
            if hb.step != GROUND {
                assert_eq!(ha.sub, hb.step);
            }
            assert!((ha.q[0] - hb.q[0]).abs() < 1e-3 && (ha.q[1] - hb.q[1]).abs() < 1e-3, "{p:?} {ha:?} {hb:?}");
        }
    }

    #[test]
    fn comb_weight_is_one_on_every_tine() {
        let mut b = bath();
        b.comb(0.0, 10.0, [0.0, 0.0], 4.0, 3.0, 0.0, 0.0, 0.0);
        let Step::Comb(c) = b.steps[0] else { unreachable!() };
        for k in -3..4 {
            assert!((c.weight(k as f32 * 10.0) - 1.0).abs() < 1e-4);
        }
    }

    #[test]
    fn fast_math_is_accurate() {
        for i in 0..=200 {
            let x = i as f32 * 0.1;
            let e = fast_exp_neg(x);
            let ref_e = (-x).exp();
            assert!((e - ref_e).abs() < 2e-6, "exp(-{x}): {e} vs {ref_e}");
        }
        for i in -200..=200 {
            let x = i as f32 * 0.17;
            let s = fast_sin(x);
            let ref_s = x.sin();
            assert!((s - ref_s).abs() < 1e-5, "sin({x}): {s} vs {ref_s}");
        }
    }

    #[test]
    fn stir_moves_its_ring_the_full_arc_and_vortex_turns_clockwise_on_screen() {
        let mut b = bath();
        // A small ring with a wide falloff still moves ink on it one radian.
        b.stir(0.0, 0.0, 1.0, 1.0, 10.0, 0.0);
        let p = b.steps[0].apply([1.0, 0.0]);
        assert!((p[1].atan2(p[0]) - 1.0).abs() < 1e-4, "{p:?}");
        // Positive turns send +x toward +y: clockwise with y pointing down.
        let mut v = bath();
        v.vortex(0.0, 0.0, 1.0, 0.25);
        let q = v.steps[0].apply([1.0, 0.0]);
        assert!(q[1] > 0.1, "{q:?}");
    }

    #[test]
    fn faint_stylus_pushes_invert_exactly() {
        let mut b = bath();
        b.stylus(&[[0.0, 0.0], [1.0, 0.0]], 1.0, 1e-6).unwrap();
        for x in [0.2f32, 0.5, 0.9, 1.7] {
            let mut p = [x, 0.0];
            for s in &b.steps {
                p = s.apply(p);
            }
            let back = b.trace(p[0], p[1]).q;
            assert!((back[0] - x).abs() < 1e-6 && back[1].abs() < 1e-6, "{x}: {back:?}");
        }
    }
}
