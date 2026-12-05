//! The bath: floating inks and the operations applied to them, each an exact,
//! area-preserving deformation of the plane with a closed-form inverse.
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
//! - **Stylus**: short straight pushes along a polyline, each solved exactly in its
//!   own frame.
//! - **Blow**: a few gentle sine shears in seeded directions.

use doodla_core::Color;
use doodla_core::Rect;
use doodla_core::rng::rng;
use std::f32::consts::TAU;

/// Index meaning "no step": the ground.
pub const GROUND: u32 = u32::MAX;

/// Points traced together by [`Bath::trace_lanes`].
pub const LANES: usize = 8;

/// Whether the wide (AVX2) code path can run on this CPU. Detect once per render.
#[derive(Clone, Copy, Debug, Default)]
pub struct Wide(bool);

impl Wide {
    /// Checks the CPU.
    pub fn detect() -> Self {
        #[cfg(target_arch = "x86_64")]
        {
            Wide(std::arch::is_x86_feature_detected!("avx2"))
        }
        #[cfg(not(target_arch = "x86_64"))]
        {
            Wide(false)
        }
    }

    /// The portable path only.
    pub fn off() -> Self {
        Wide(false)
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
    /// How far ink at a tine moves.
    pub shift: f32,
    /// One over the falloff width.
    pub inv_w: f32,
    /// `exp(-spacing / width)`, for the periodic sum.
    pub us: f32,
    /// `1 / (1 + us)`, which makes the weight 1 on a tine.
    pub norm: f32,
    /// Distance beyond which a single tine moves nothing visible.
    pub reach: f32,
    /// Sine path: amplitude (along the normal), angular frequency along `m`, phase.
    pub wave: [f32; 3],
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

#[inline]
fn dot(a: [f32; 2], b: [f32; 2]) -> f32 {
    a[0] * b[0] + a[1] * b[1]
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
    #[inline]
    fn weight(&self, d: f32) -> f32 {
        if self.spacing > 0.0 {
            let t = d.rem_euclid(self.spacing);
            ((-t * self.inv_w).exp() + (-(self.spacing - t) * self.inv_w).exp()) * self.norm
        } else {
            let a = d.abs();
            if a > self.reach { 0.0 } else { (-a * self.inv_w).exp() }
        }
    }

    /// Undoes the comb at `p`.
    #[inline]
    fn undo(&self, p: [f32; 2]) -> [f32; 2] {
        let [amp, k, ph] = self.wave;
        let mut p = p;
        if amp != 0.0 {
            // Straighten the sine path first.
            let s = (k * dot(p, self.m) + ph).sin() * amp;
            p = [p[0] - s * self.n[0], p[1] - s * self.n[1]];
        }
        let w = self.weight(dot(p, self.n) - self.off) * self.shift;
        p = [p[0] - w * self.m[0], p[1] - w * self.m[1]];
        if amp != 0.0 {
            let s = (k * dot(p, self.m) + ph).sin() * amp;
            p = [p[0] + s * self.n[0], p[1] + s * self.n[1]];
        }
        p
    }

    /// Applies the comb at `p` (forward).
    pub fn apply(&self, p: [f32; 2]) -> [f32; 2] {
        let [amp, k, ph] = self.wave;
        let mut p = p;
        if amp != 0.0 {
            let s = (k * dot(p, self.m) + ph).sin() * amp;
            p = [p[0] - s * self.n[0], p[1] - s * self.n[1]];
        }
        let w = self.weight(dot(p, self.n) - self.off) * self.shift;
        p = [p[0] + w * self.m[0], p[1] + w * self.m[1]];
        if amp != 0.0 {
            let s = (k * dot(p, self.m) + ph).sin() * amp;
            p = [p[0] + s * self.n[0], p[1] + s * self.n[1]];
        }
        p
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
            return self.amount * (-r2 / (self.radius * self.radius)).exp();
        }
        let r = r2.sqrt();
        let d = r - self.radius;
        let w = if self.spacing > 0.0 {
            let t = d.rem_euclid(self.spacing);
            let us = (-self.spacing * self.inv_w).exp();
            ((-t * self.inv_w).exp() + (-(self.spacing - t) * self.inv_w).exp()) / (1.0 + us)
        } else {
            (-d.abs() * self.inv_w).exp()
        };
        self.amount * w / r.max(0.5 / self.inv_w)
    }

    #[inline]
    fn rotate(&self, p: [f32; 2], sign: f32) -> [f32; 2] {
        let dx = p[0] - self.c[0];
        let dy = p[1] - self.c[1];
        let th = self.angle(dx * dx + dy * dy) * sign;
        if th == 0.0 {
            return p;
        }
        let (s, c) = th.sin_cos();
        [self.c[0] + dx * c - dy * s, self.c[1] + dx * s + dy * c]
    }
}

impl Push {
    #[inline]
    fn k(&self, t: f32) -> f32 {
        let a = t.abs();
        if a > self.reach { 0.0 } else { self.shift * (-a * self.inv_w).exp() }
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
        let (w, _) = window(s, self.len, self.ramp_in, self.ramp_out);
        let d = self.k(t) * w;
        [p[0] + d * self.m[0], p[1] + d * self.m[1]]
    }
}

impl Shear {
    #[inline]
    fn shift(&self, p: [f32; 2], sign: f32) -> [f32; 2] {
        let s = (self.k * dot(p, self.m) + self.phase).sin() * self.amp * sign;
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
            extent: None,
            inch,
            seed,
            draws: 0,
            rocks: Vec::new(),
        };
        for (c, w) in palette {
            let i = b.ink(c);
            b.palette.push((i, w.max(0.0)));
        }
        if let Some(g) = ground {
            b.ground = Some(b.ink(g));
        }
        b
    }

    /// The index of ink `c`, adding it if new.
    pub fn ink(&mut self, c: Color) -> u16 {
        if let Some(i) = self.inks.iter().position(|k| *k == c) {
            return i as u16;
        }
        self.inks.push(c);
        (self.inks.len() - 1) as u16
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
        let us = if spacing > 0.0 { (-spacing * inv_w).exp() } else { 0.0 };
        let k = if wavelength > 0.0 { TAU / wavelength } else { 0.0 };
        self.steps.push(Step::Comb(Comb {
            m,
            n,
            off: dot(offset, n),
            spacing: spacing.max(0.0),
            shift,
            inv_w,
            us,
            norm: 1.0 / (1.0 + us),
            reach: width * 14.0,
            wave: [if k > 0.0 { wave } else { 0.0 }, k, phase - k * dot(offset, m)],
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

    /// Drags a stylus along `points`; ink at the tip travels `carry` of the way.
    pub fn stylus(&mut self, points: &[[f32; 2]], width: f32, carry: f32) {
        let width = width.max(1e-4);
        let piece = width * 1.5;
        for seg in points.windows(2) {
            let (a, b) = (seg[0], seg[1]);
            let d = [b[0] - a[0], b[1] - a[1]];
            let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
            if len <= 1e-6 {
                continue;
            }
            let m = [d[0] / len, d[1] / len];
            let n = (len / piece).ceil().max(1.0) as usize;
            let l = len / n as f32;
            for i in 0..n {
                let s = l * i as f32;
                let shift = carry * l;
                self.steps.push(Step::Push(Push {
                    a: [a[0] + m[0] * s, a[1] + m[1] * s],
                    m,
                    len: l,
                    shift,
                    inv_w: 1.0 / width,
                    ramp_in: width,
                    ramp_out: (2.0 * width).max(2.0 * shift),
                    reach: width * 14.0,
                }));
            }
        }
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
    /// full). Drops, which are most of the steps, run on all lanes together, and the
    /// lanes are independent chains the CPU overlaps; the walk stops once every lane
    /// has landed. Results are bit-identical to [`Bath::trace`].
    #[inline]
    pub fn trace_lanes<const N: usize>(&self, x: [f32; N], y: [f32; N], wide: Wide) -> [Hit; N] {
        #[cfg(target_arch = "x86_64")]
        if wide.0 {
            // SAFETY: `Wide::detect` only sets the flag when the CPU supports AVX2.
            return unsafe { self.trace_lanes_avx2(x, y) };
        }
        let _ = wide;
        self.trace_lanes_body(x, y)
    }

    #[cfg(target_arch = "x86_64")]
    #[target_feature(enable = "avx2")]
    fn trace_lanes_avx2<const N: usize>(&self, x: [f32; N], y: [f32; N]) -> [Hit; N] {
        self.trace_lanes_body(x, y)
    }

    #[inline(always)]
    fn trace_lanes_body<const N: usize>(&self, x: [f32; N], y: [f32; N]) -> [Hit; N] {
        let (mut px, mut py) = (x, y);
        let mut step = [GROUND; N];
        let mut sub = [0u32; N];
        let mut qx = [0f32; N];
        let mut qy = [0f32; N];
        // 1 while a lane is still walking, 0 once it has landed.
        let mut live = [1f32; N];
        for (i, s) in self.steps.iter().enumerate().rev() {
            match s {
                Step::Drop(d) => {
                    // An integer OR (not a float sum) so the loop vectorizes.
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
                        step[l] = if ins > 0.0 { i as u32 } else { step[l] };
                        qx[l] = if ins > 0.0 { dx } else { qx[l] };
                        qy[l] = if ins > 0.0 { dy } else { qy[l] };
                        live[l] -= ins;
                        left |= (live[l] > 0.0) as u32;
                    }
                    if left == 0 {
                        break;
                    }
                }
                Step::Rings(r) => {
                    let mut left = 0f32;
                    for l in 0..N {
                        if live[l] > 0.0 {
                            match r.undo([px[l], py[l]]) {
                                Ok(p) => {
                                    px[l] = p[0];
                                    py[l] = p[1];
                                }
                                Err((k, q)) => {
                                    step[l] = i as u32;
                                    sub[l] = k;
                                    qx[l] = q[0];
                                    qy[l] = q[1];
                                    live[l] = 0.0;
                                }
                            }
                        }
                        left += live[l];
                    }
                    if left == 0.0 {
                        break;
                    }
                }
                _ => {
                    for l in 0..N {
                        if live[l] > 0.0 {
                            let p = s.undo([px[l], py[l]]);
                            px[l] = p[0];
                            py[l] = p[1];
                        }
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
        b.stir(60.0, 70.0, 40.0, 25.0, 8.0, 0.0);
        b.stir(60.0, 70.0, 40.0, 25.0, 8.0, 15.0);
        b.vortex(80.0, 60.0, 30.0, 1.3);
        b.stylus(&[[0.0, 0.0], [90.0, 40.0], [150.0, 160.0]], 10.0, 0.8);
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
        b.vortex(100.0, 90.0, 30.0, 0.8);
        for wide in [Wide::off(), Wide::detect()] {
            for j in 0..40 {
                let xs: [f32; LANES] = std::array::from_fn(|l| l as f32 * 23.3 + j as f32 * 3.1);
                let ys: [f32; LANES] = std::array::from_fn(|l| j as f32 * 4.7 + l as f32 * 0.7);
                let hits = b.trace_lanes::<LANES>(xs, ys, wide);
                for l in 0..LANES {
                    assert_eq!(hits[l], b.trace(xs[l], ys[l]));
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
}
