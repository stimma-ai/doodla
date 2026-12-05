//! Rendering a bath onto a layer: every output sample is traced back through the
//! bath's steps to the ink that holds it, shaded as a flat ink with density
//! variation carried in the ink's own frame (so it streaks along with the combing)
//! and optional darker rims, then laid onto the paper.
//!
//! Antialiasing: one sample at every pixel center finds which ink each pixel holds;
//! pixels whose neighbors hold different inks are resampled with a fixed set of
//! subpixel offsets and averaged. No simulation grid is involved, so the result is
//! sharp at any density.

use crate::bath::{Bath, GROUND, Hit, Wide};
use doodla_core::Layer;
use doodla_core::noise::Noise;
use doodla_core::op::Scalar;
use doodla_core::par;

/// How the inks look once on paper.
#[derive(Clone, Debug)]
pub struct Look {
    /// Darker rims added to every drop, 0..1 (drops carry their own too).
    pub veins: f32,
    /// Ink density variation, 0 (flat) to 1 (strongly mottled).
    pub variation: f32,
    /// How fully the ink film covers the paper, 0..1.
    pub opacity: f32,
    /// Paper contact: 1 everywhere on smooth paper, lower in the valleys of rough
    /// paper where less ink transfers.
    pub tooth: Scalar,
    /// How readily the paper drinks the ink: higher reads deeper, 0.5 is neutral.
    pub absorbency: Scalar,
}

/// Points traced together: eight vectors of eight, independent chains the CPU
/// overlaps (a single chain would wait on every divide and square root).
const BATCH: usize = 64;

/// Subsamples per edge pixel; with the center that makes 9 samples.
const NSUB: usize = 8;

/// Subpixel offsets for edge pixels: a low-discrepancy set over the pixel.
const SUB: [[f32; 2]; NSUB] = {
    let mut out = [[0.0f32; 2]; NSUB];
    let mut i = 0;
    // R2 sequence (plastic number), centered on the pixel.
    let a1 = 0.754_877_7f32;
    let a2 = 0.569_840_3f32;
    while i < NSUB {
        let x = 0.5 + a1 * (i as f32 + 1.0);
        let y = 0.5 + a2 * (i as f32 + 1.0);
        out[i] = [x - (x as i32) as f32 - 0.5, y - (y as i32) as f32 - 0.5];
        i += 1;
    }
    out
};

/// Per-pixel result of the first pass.
#[derive(Clone, Copy, Default)]
struct Px {
    /// Identity of what the center sample landed in (ink, or drop when veined).
    key: u32,
    /// Premultiplied color of the center sample.
    c: [f32; 4],
    /// The drop the center landed in, and its mottle there.
    step: u32,
    sub: u32,
    mottle: f32,
}

/// Precomputed shading inputs.
struct Shader<'a> {
    bath: &'a Bath,
    inks: Vec<[f32; 4]>,
    noise: Noise,
    veins: f32,
    variation: f32,
    /// Ground mottle cell size in document units.
    ground_cell: f32,
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

impl Shader<'_> {
    /// Identity used to find edges between pixels.
    #[inline]
    fn key(&self, h: &Hit) -> u32 {
        if h.step == GROUND {
            return if self.bath.ground.is_some() { 0xffff_fffe } else { 0xffff_ffff };
        }
        match self.bath.drop_of(h) {
            Some((_, _, v)) if v + self.veins > 0.0 => {
                (h.step.wrapping_mul(2654) ^ h.sub.wrapping_mul(40503)) & 0x7fff_ffff
            }
            Some((ink, _, _)) => 0x8000_0000 | ink as u32,
            None => 0xffff_ffff,
        }
    }

    /// Ink mottle at a sample: a density factor around 1, carried in the ink's own
    /// frame. It was laid down with the drop, so combing stretches it into streaks.
    #[inline]
    fn mottle(&self, h: &Hit) -> f32 {
        if self.variation <= 0.0 {
            return 1.0;
        }
        let (r, salt) = if h.step == GROUND {
            (self.ground_cell * 2.0, 0x47u32)
        } else {
            match self.bath.drop_of(h) {
                Some((_, r, _)) => (r, h.step.wrapping_mul(131).wrapping_add(h.sub)),
                None => return 1.0,
            }
        };
        let cell = (r * 0.55).max(1e-3) as f64;
        let x = h.q[0] as f64 / cell + (salt as f64) * 17.31;
        let y = h.q[1] as f64 / cell + (salt as f64) * 9.87;
        let n = 0.65 * self.noise.gradient2(x, y) + 0.35 * self.noise.gradient2(x * 3.1 + 5.3, y * 3.1 - 2.7);
        1.0 + self.variation * n * 1.1
    }

    /// Premultiplied color of one sample. `boost` scales ink density (absorbency,
    /// rocking bands and mottle).
    #[inline]
    fn shade(&self, h: &Hit, boost: f32) -> [f32; 4] {
        let (ink, r, veins) = if h.step == GROUND {
            match self.bath.ground {
                Some(g) => (g, 1.0, 0.0),
                None => return [0.0; 4],
            }
        } else {
            match self.bath.drop_of(h) {
                Some((ink, r, v)) => (ink, r, (v + self.veins).min(1.5)),
                None => return [0.0; 4],
            }
        };
        let c = self.inks[ink as usize];
        if c[3] <= 0.0 {
            return [0.0; 4];
        }
        let d = boost;
        let mut rgb = [c[0], c[1], c[2]];
        // Denser ink filters more light: c -> c^d, approximated around d = 1.
        let t = d - 1.0;
        for v in &mut rgb {
            *v = (*v + t * (*v * *v - *v) * 1.4).clamp(0.0, 1.0);
        }
        if veins > 0.0 && h.step != GROUND {
            // A thin line of gathered pigment just inside the rim; above 1, the
            // darkening also spreads inward.
            let rho = (h.q[0] * h.q[0] + h.q[1] * h.q[1]).sqrt() / r;
            let rim =
                smoothstep(0.885, 0.915, rho) * veins.min(1.0) + smoothstep(0.5, 1.0, rho) * (veins - 1.0).max(0.0);
            if rim > 0.0 {
                for v in &mut rgb {
                    *v -= rim * (*v - *v * *v * 0.5) * 0.8;
                }
            }
        }
        let a = c[3];
        [rgb[0] * a, rgb[1] * a, rgb[2] * a, a]
    }
}

/// Band coordinate shift and density factor for rocking at document point `p`.
#[inline]
fn rock(bath: &Bath, p: [f32; 2]) -> ([f32; 2], f32) {
    let mut p = p;
    let mut boost = 1.0;
    for r in &bath.rocks {
        let u = (p[0] * r.n[0] + p[1] * r.n[1]) / r.spacing;
        let ph = std::f32::consts::TAU * (u - u.floor());
        // The paper rolls on in stops and starts: the ink film is squeezed into
        // darker ridges and stretched thin between them, and the pattern slips with
        // it. Both are smooth, so the bands have no seams.
        boost *= 1.0 + r.strength * (0.42 * ph.cos() + 0.18 * (2.0 * ph).cos());
        let slip = r.strength * r.spacing * 0.09 * (ph.sin() + 0.25 * (2.0 * ph).sin());
        p = [p[0] - slip * r.n[0], p[1] - slip * r.n[1]];
    }
    (p, boost)
}

/// Renders `bath` onto `layer` (over what is already there).
pub fn render(layer: &mut Layer, bath: &Bath, look: &Look) {
    let w = layer.width;
    let h = layer.height;
    if w == 0 || h == 0 {
        return;
    }
    let inks: Vec<[f32; 4]> = bath.inks.iter().map(|c| [c.r, c.g, c.b, c.a]).collect();
    let shader = Shader {
        bath,
        inks,
        noise: Noise::new(bath.seed ^ 0x6d61_726d),
        veins: look.veins,
        variation: look.variation,
        ground_cell: (bath.inch * 0.35) as f32,
    };
    let density = layer.density;
    let (ox, oy) = layer.origin;
    let inv = (1.0 / density) as f32;
    let doc = |x: f32, y: f32| -> [f32; 2] { [ox as f32 + x * inv, oy as f32 + y * inv] };
    let tooth = look.tooth.constant().map(|v| v as f32);
    let absorb = look.absorbency.constant().map(|v| v as f32);
    let tooth_grid = if tooth.is_none() { look.tooth.on_grid_of(layer) } else { Vec::new() };
    let absorb_grid = if absorb.is_none() { look.absorbency.on_grid_of(layer) } else { Vec::new() };
    let boost_at = |x: usize, y: usize| -> f32 {
        let b = absorb.unwrap_or_else(|| absorb_grid[y * w + x]).clamp(0.0, 1.0);
        0.8 + 0.4 * b
    };
    let has_rocks = !bath.rocks.is_empty();
    let wide = Wide::detect();
    // Traces a batch of document points; returns the hits and density boosts.
    let batch = |xs: [f32; BATCH], ys: [f32; BATCH], base: [f32; BATCH]| -> ([Hit; BATCH], [f32; BATCH]) {
        let (mut xs, mut ys, mut boost) = (xs, ys, base);
        if has_rocks {
            for l in 0..BATCH {
                let (p, b) = rock(bath, [xs[l], ys[l]]);
                xs[l] = p[0];
                ys[l] = p[1];
                boost[l] *= b;
            }
        }
        (bath.trace_lanes(xs, ys, wide), boost)
    };

    // Pass 1: pixel centers, a run of a row at a time.
    let mut first = vec![Px::default(); w * h];
    par::rows_mut(&mut first, w, |y, row| {
        for x0 in (0..w).step_by(BATCH) {
            let xi: [usize; BATCH] = std::array::from_fn(|l| (x0 + l).min(w - 1));
            let xs = std::array::from_fn(|l| doc(xi[l] as f32 + 0.5, 0.0)[0]);
            let ys = [doc(0.0, y as f32 + 0.5)[1]; BATCH];
            let base = std::array::from_fn(|l| boost_at(xi[l], y));
            let (hits, b) = batch(xs, ys, base);
            for l in 0..BATCH.min(w - x0) {
                let h = &hits[l];
                let m = shader.mottle(h);
                row[x0 + l] =
                    Px { key: shader.key(h), c: shader.shade(h, b[l] * m), step: h.step, sub: h.sub, mottle: m };
            }
        }
    });

    // Pass 2: resample pixels on an ink boundary (four pixels per batch), then lay
    // the ink on the paper.
    let opacity = look.opacity.clamp(0.0, 1.0);
    let first = &first;
    // Grain cells of about 1/90 inch, faded out as they shrink toward a pixel.
    let grain = Noise::new(bath.seed ^ 0x6772_6169);
    let grain_cell = bath.inch / 90.0;
    let grain_fade = ((grain_cell * density - 0.9) / 1.2).clamp(0.0, 1.0) as f32;
    let grain_amp = 0.22 * look.variation * grain_fade;
    const HALF: usize = NSUB / 2;
    const PER: usize = BATCH / HALF;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let key = |x: usize, y: usize| first[y * w + x].key;
        let mut color: Vec<[f32; 4]> = (0..w).map(|x| first[y * w + x].c).collect();
        let edges: Vec<usize> = (0..w)
            .filter(|&x| {
                let k = key(x, y);
                (x > 0 && key(x - 1, y) != k)
                    || (x + 1 < w && key(x + 1, y) != k)
                    || (y > 0 && key(x, y - 1) != k)
                    || (y + 1 < h && key(x, y + 1) != k)
            })
            .collect();
        // Four subsamples first; four more only where they disagree with the center.
        let mut mixed: Vec<(usize, [f32; 4])> = Vec::new();
        for stage in 0..2 {
            let todo: Vec<usize> = if stage == 0 { edges.clone() } else { mixed.iter().map(|m| m.0).collect() };
            for (gi, group) in todo.chunks(PER).enumerate() {
                let px = |l: usize| group[(l / HALF).min(group.len() - 1)];
                let off = |l: usize| SUB[stage * HALF + l % HALF];
                let xs = std::array::from_fn(|l| doc(px(l) as f32 + 0.5 + off(l)[0], 0.0)[0]);
                let ys = std::array::from_fn(|l| doc(0.0, y as f32 + 0.5 + off(l)[1])[1]);
                let base = std::array::from_fn(|l| boost_at(px(l), y));
                let (hits, b) = batch(xs, ys, base);
                for (g, &x) in group.iter().enumerate() {
                    let me = first[y * w + x];
                    let mut acc = if stage == 0 { me.c } else { mixed[gi * PER + g].1 };
                    let mut differs = false;
                    for l in g * HALF..(g + 1) * HALF {
                        let h = &hits[l];
                        let same = h.step == me.step && h.sub == me.sub;
                        differs |= shader.key(h) != me.key;
                        // Within the center's own drop the mottle barely changes.
                        let m = if same { me.mottle } else { shader.mottle(h) };
                        let s = shader.shade(h, b[l] * m);
                        for k in 0..4 {
                            acc[k] += s[k];
                        }
                    }
                    if stage == 0 {
                        if differs {
                            mixed.push((x, acc));
                        }
                    } else {
                        let n = 1.0 / (NSUB as f32 + 1.0);
                        color[x] = [acc[0] * n, acc[1] * n, acc[2] * n, acc[3] * n];
                    }
                }
            }
        }
        for (x, mut c) in color.into_iter().enumerate() {
            if c[3] <= 0.0 {
                continue;
            }
            if grain_amp > 0.0 {
                // Pigment grain, fixed to the sheet and finer than the mottle.
                let p = doc(x as f32 + 0.5, y as f32 + 0.5);
                let (gx, gy) = (p[0] as f64 / grain_cell, p[1] as f64 / grain_cell);
                let g = 0.7 * grain.gradient2(gx, gy) + 0.3 * grain.gradient2(gx * 2.3 + 7.1, gy * 2.3 - 3.3);
                let k = 1.0 + grain_amp * g;
                let a = c[3];
                for v in &mut c[..3] {
                    *v = (*v * k).clamp(0.0, a);
                }
            }
            let t = tooth.unwrap_or_else(|| tooth_grid[y * w + x]).clamp(0.0, 1.0);
            // Less ink transfers where the paper does not touch the bath.
            let k = opacity * (1.0 - 0.3 * (1.0 - t));
            let p = &mut row[x * 4..x * 4 + 4];
            let keep = 1.0 - c[3] * k;
            for i in 0..4 {
                p[i] = c[i] * k + p[i] * keep;
            }
        }
    });
}
