//! Rendering a bath onto a layer: every output sample is traced back through the
//! bath's steps to the ink that holds it, shaded as a flat ink with subtle radial
//! density pooling and fine granular pigment speckle, then laid onto the paper.
//!
//! Antialiasing: one sample at every pixel center finds which ink each pixel holds;
//! pixels whose neighbors hold different inks are resampled with a fixed set of
//! subpixel offsets and averaged. No simulation grid is involved, so the result is
//! sharp at any density.

use crate::bath::{Bath, DropGrid, GROUND, Hit, Wide, fast_sin, fast_sin_cos};
use doodla_core::Layer;
use doodla_core::op::Scalar;
use doodla_core::par;
use std::f32::consts::TAU;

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
    /// Optional paper color (straight RGBA) placed beneath transparent pixels of
    /// the layer before ink transfer, leaving any already-opaque layer untouched.
    pub paper: Option<[f32; 4]>,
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
    seed_lo: u32,
    veins: f32,
    variation: f32,
}

#[inline(always)]
fn hash_u32(mut x: u32) -> u32 {
    x ^= x >> 16;
    x = x.wrapping_mul(0x7feb_352d);
    x ^= x >> 15;
    x = x.wrapping_mul(0x846c_a68b);
    x ^= x >> 16;
    x
}

#[inline(always)]
fn hash2(ix: i32, iy: i32, seed: u32) -> f32 {
    let h = hash_u32(
        seed.wrapping_add((ix as u32).wrapping_mul(0x27d4_eb2d)).wrapping_add((iy as u32).wrapping_mul(0x1656_67b1)),
    );
    (h & 0xffff) as f32 * (2.0 / 65535.0) - 1.0
}

/// Fast isotropic 2D value noise in `[-1, 1]` for fine granular pigment speckle.
#[inline(always)]
fn speckle_noise(x: f32, y: f32, seed: u32) -> f32 {
    let fx = x.floor();
    let fy = y.floor();
    let ix = fx as i32;
    let iy = fy as i32;
    let tx = x - fx;
    let ty = y - fy;
    let ux = tx * tx * (3.0 - 2.0 * tx);
    let uy = ty * ty * (3.0 - 2.0 * ty);
    let a = hash2(ix, iy, seed);
    let b = hash2(ix + 1, iy, seed);
    let c = hash2(ix, iy + 1, seed);
    let d = hash2(ix + 1, iy + 1, seed);
    let ab = a + (b - a) * ux;
    let cd = c + (d - c) * ux;
    ab + (cd - ab) * uy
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

    /// Subtle drop-frame ink density factor: very gentle radial pigment pooling
    /// toward each stone's rim and tiny stone-to-stone density variation, with no
    /// directional grain.
    #[inline(always)]
    fn mottle(&self, h: &Hit) -> f32 {
        if self.variation <= 0.0 || h.step == GROUND {
            return 1.0;
        }
        let Some((_, r, _)) = self.bath.drop_of(h) else {
            return 1.0;
        };
        let rho2 = ((h.q[0] * h.q[0] + h.q[1] * h.q[1]) / (r * r)).min(1.0);
        // Gentle radial pooling toward the outer edge of each stone.
        let pool = (rho2 * rho2 - 0.35) * 0.44;
        // Subtle per-drop ink-load variation.
        let h0 = hash_u32(self.seed_lo ^ h.step.wrapping_mul(0x9e37_79b1) ^ h.sub.wrapping_mul(0x85eb_ca77));
        let drop_var = ((h0 & 0xffff) as f32 * (2.0 / 65535.0) - 1.0) * 0.14;
        (1.0 + self.variation * (pool + drop_var)).max(0.25)
    }

    /// Premultiplied color of one sample. `boost` scales optical ink density
    /// (absorbency, rocking bands and radial pooling).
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
        let mut rgb = [c[0], c[1], c[2]];
        let d = boost.max(0.05);
        if (d - 1.0).abs() > 1e-4 {
            // Smooth rational Beer-Lambert approximation: exact at 0, 1, and d = 1 with
            // matching slope at 1, strictly inside [0, 1] (never clips pale pigments to
            // chalky white) and ~20x faster than libm `powf`.
            let om = 1.0 - d;
            for v in &mut rgb {
                let u = *v;
                *v = u / (d + om * u);
            }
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

/// Smooth band coordinate shift and optical density factor for rocking the sheet
/// onto the bath (Spanish wave). Overlapping undulating bands produce soft moire-like
/// light/dark shading and a subtle ripple, never a hard seam.
#[inline]
fn rock(bath: &Bath, p: [f32; 2]) -> ([f32; 2], f32) {
    let mut p = p;
    let mut boost = 1.0f32;
    for r in &bath.rocks {
        let t = [-r.n[1], r.n[0]];
        let s = p[0] * r.n[0] + p[1] * r.n[1];
        let q = p[0] * t[0] + p[1] * t[1];
        let u_len = if r.undulate > 0.0 { r.undulate } else { r.spacing * 4.5 };
        // Gentle organic bow along each band so the wave undulates across the sheet.
        let bow = 0.24 * fast_sin(TAU * q / u_len) + 0.11 * fast_sin(TAU * q / (u_len * 0.57) + 1.3);
        let ph = TAU * (s / r.spacing + bow);
        let (s1, c1) = fast_sin_cos(ph);
        let (_, c2) = fast_sin_cos(2.0 * ph - 0.35);
        // A slightly angled overlapping harmonic yields the soft moire-like breathing
        // of real rocked paper.
        let ph2 = TAU * ((s * 0.89 + q * 0.14) / (r.spacing * 1.18) - 0.18 * fast_sin(TAU * q / (u_len * 1.35) + 0.7));
        let (sb, cb) = fast_sin_cos(ph2);
        let (_, c_env) = fast_sin_cos(TAU * (s * 0.16 - q * 0.11) / u_len);
        let env = 0.78 + 0.22 * c_env;
        let ridge = (0.54 * c1 + 0.15 * c2 + 0.31 * cb) * env;
        // Positive multiplicative density modulation (Beer-Lambert exponent).
        boost *= (r.strength * 1.18 * ridge).exp();
        // Slight smooth displacement along and across the rocking front.
        let slip_n = r.strength * r.spacing * (0.075 * s1 + 0.035 * sb);
        let slip_t = r.strength * r.spacing * 0.035 * c1 * fast_sin(TAU * q / u_len);
        p = [p[0] - slip_n * r.n[0] + slip_t * t[0], p[1] - slip_n * r.n[1] + slip_t * t[1]];
    }
    (p, boost)
}

/// Reusable per-worker buffers for Pass 1 miss batching.
struct Pass1Scratch {
    miss_pts: Vec<[f32; 2]>,
    miss_meta: Vec<(usize, f32)>,
    miss_hits: Vec<Hit>,
}

impl Pass1Scratch {
    fn new(w: usize) -> Self {
        Self {
            miss_pts: Vec::with_capacity(w / 4),
            miss_meta: Vec::with_capacity(w / 4),
            miss_hits: Vec::with_capacity(w / 4),
        }
    }
}

/// Reusable per-worker buffers for Pass 2 antialiasing (avoids per-row heap churn).
struct RowScratch {
    color: Vec<[f32; 4]>,
    edges: Vec<usize>,
    mixed: Vec<(usize, [f32; 4])>,
    todo: Vec<usize>,
    sub_hits: Vec<Hit>,
    sub_boost: Vec<f32>,
    exact_slots: Vec<usize>,
    exact_pts: Vec<[f32; 2]>,
    exact_base: Vec<f32>,
    miss_slots: Vec<usize>,
    miss_pts: Vec<[f32; 2]>,
    miss_hits: Vec<Hit>,
}

impl RowScratch {
    fn new(w: usize) -> Self {
        let cap = w / 4;
        Self {
            color: Vec::with_capacity(w),
            edges: Vec::with_capacity(cap),
            mixed: Vec::with_capacity(cap),
            todo: Vec::with_capacity(cap),
            sub_hits: Vec::with_capacity(cap * 4),
            sub_boost: Vec::with_capacity(cap * 4),
            exact_slots: Vec::with_capacity(cap),
            exact_pts: Vec::with_capacity(cap),
            exact_base: Vec::with_capacity(cap),
            miss_slots: Vec::with_capacity(cap * 2),
            miss_pts: Vec::with_capacity(cap * 2),
            miss_hits: Vec::with_capacity(cap * 2),
        }
    }
}

/// Renders `bath` onto `layer` (over what is already there).
pub fn render(layer: &mut Layer, bath: &Bath, look: &Look) {
    let w = layer.width;
    let h = layer.height;
    if w == 0 || h == 0 {
        return;
    }
    let inks: Vec<[f32; 4]> = bath.inks.iter().map(|c| [c.r, c.g, c.b, c.a]).collect();
    let seed_lo = (bath.seed ^ (bath.seed >> 32)) as u32 ^ 0x6d61_726d;
    let shader = Shader { bath, inks, seed_lo, veins: look.veins, variation: look.variation };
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
    let drop_end = bath.drop_prefix_len();
    let use_grid = drop_end >= 48 && w * h >= 4096;
    let has_tail = drop_end < bath.steps.len() || has_rocks;
    let pure_warps = bath.tail_is_pure_warps(drop_end);

    // Pass 1: pixel centers. When a bath starts with many drops, trace only the
    // post-drop combing/swirls first, build a deterministic 3-level spatial cache
    // over the pre-comb plane, and resolve both Pass 1 and Pass 2 subsamples through
    // O(1) solid lookups + batched AVX-512/AVX2 live-lane-compacted boundary misses.
    let mut first = vec![Px::default(); w * h];
    let mut pre_xy: Vec<[f32; 2]> = Vec::new();
    let mut pre_ok: Vec<u8> = Vec::new();
    let mut pre_rock: Vec<f32> = Vec::new();

    let drop_grid: Option<DropGrid> = if use_grid {
        if !has_tail {
            // Pure stone / drop-only bath: pre-comb coordinates equal document coords.
            let bounds = [ox as f32, ox as f32 + w as f32 * inv, oy as f32, oy as f32 + h as f32 * inv];
            let grid = DropGrid::build(bath, drop_end, bounds, w.max(h), wide);
            let grid_ref = &grid;
            par::rows_mut_init(
                &mut first,
                w,
                || Pass1Scratch::new(w),
                |sc, y, row| {
                    sc.miss_pts.clear();
                    sc.miss_meta.clear();
                    let py = doc(0.0, y as f32 + 0.5)[1];
                    for x in 0..w {
                        let px = doc(x as f32 + 0.5, 0.0)[0];
                        let b = boost_at(x, y);
                        if let Some(hit) = grid_ref.lookup(px, py) {
                            let m = shader.mottle(&hit);
                            row[x] = Px {
                                key: shader.key(&hit),
                                c: shader.shade(&hit, b * m),
                                step: hit.step,
                                sub: hit.sub,
                                mottle: m,
                            };
                        } else {
                            sc.miss_pts.push([px, py]);
                            sc.miss_meta.push((x, b));
                        }
                    }
                    if !sc.miss_pts.is_empty() {
                        sc.miss_hits.resize(sc.miss_pts.len(), Hit { step: GROUND, sub: 0, q: [0.0, 0.0] });
                        grid_ref.trace_misses(&sc.miss_pts, &mut sc.miss_hits, wide);
                        for (i, &(x, b)) in sc.miss_meta.iter().enumerate() {
                            let hit = sc.miss_hits[i];
                            let m = shader.mottle(&hit);
                            row[x] = Px {
                                key: shader.key(&hit),
                                c: shader.shade(&hit, b * m),
                                step: hit.step,
                                sub: hit.sub,
                                mottle: m,
                            };
                        }
                    }
                },
            );
            Some(grid)
        } else if pure_warps && !has_rocks {
            // Fast path for all combed/swirled baths without post-comb drops or rocking:
            // trace warps directly into `pre_xy` in a single pass with zero `first` writes
            // or `pre_ok` tracking.
            pre_xy = vec![[0.0f32; 2]; w * h];
            par::rows_mut(&mut pre_xy, w, |y, row| {
                let row_y = doc(0.0, y as f32 + 0.5)[1];
                for x0 in (0..w).step_by(BATCH) {
                    let mut xs = std::array::from_fn(|l| doc((x0 + l).min(w - 1) as f32 + 0.5, 0.0)[0]);
                    let mut ys = [row_y; BATCH];
                    bath.trace_warps_in_place(&mut xs, &mut ys, drop_end, wide);
                    for l in 0..BATCH.min(w - x0) {
                        row[x0 + l] = [xs[l], ys[l]];
                    }
                }
            });
            let pre_xy_ref = &pre_xy;
            let row_boxes = par::map(h, |y| {
                let mut b = [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY];
                for p in &pre_xy_ref[y * w..(y + 1) * w] {
                    b[0] = b[0].min(p[0]);
                    b[1] = b[1].max(p[0]);
                    b[2] = b[2].min(p[1]);
                    b[3] = b[3].max(p[1]);
                }
                b
            });
            let mut bounds = [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY];
            for b in row_boxes {
                bounds[0] = bounds[0].min(b[0]);
                bounds[1] = bounds[1].max(b[1]);
                bounds[2] = bounds[2].min(b[2]);
                bounds[3] = bounds[3].max(b[3]);
            }
            let grid = if bounds[0] <= bounds[1] && bounds[2] <= bounds[3] {
                Some(DropGrid::build(bath, drop_end, bounds, w.max(h), wide))
            } else {
                None
            };
            let grid_ref = grid.as_ref();
            par::rows_mut_init(
                &mut first,
                w,
                || Pass1Scratch::new(w),
                |sc, y, row| {
                    sc.miss_pts.clear();
                    sc.miss_meta.clear();
                    let row_off = y * w;
                    for (x, px) in row.iter_mut().enumerate() {
                        let p = pre_xy_ref[row_off + x];
                        let boost = boost_at(x, y);
                        if let Some(g) = grid_ref {
                            if let Some(hit) = g.lookup(p[0], p[1]) {
                                let m = shader.mottle(&hit);
                                *px = Px {
                                    key: shader.key(&hit),
                                    c: shader.shade(&hit, boost * m),
                                    step: hit.step,
                                    sub: hit.sub,
                                    mottle: m,
                                };
                            } else {
                                sc.miss_pts.push(p);
                                sc.miss_meta.push((x, boost));
                            }
                        } else {
                            let hit = Hit { step: GROUND, sub: 0, q: p };
                            let m = shader.mottle(&hit);
                            *px = Px {
                                key: shader.key(&hit),
                                c: shader.shade(&hit, boost * m),
                                step: hit.step,
                                sub: hit.sub,
                                mottle: m,
                            };
                        }
                    }
                    if let Some(g) = grid_ref
                        && !sc.miss_pts.is_empty()
                    {
                        sc.miss_hits.resize(sc.miss_pts.len(), Hit { step: GROUND, sub: 0, q: [0.0, 0.0] });
                        g.trace_misses(&sc.miss_pts, &mut sc.miss_hits, wide);
                        for (i, &(x, boost)) in sc.miss_meta.iter().enumerate() {
                            let hit = sc.miss_hits[i];
                            let m = shader.mottle(&hit);
                            row[x] = Px {
                                key: shader.key(&hit),
                                c: shader.shade(&hit, boost * m),
                                step: hit.step,
                                sub: hit.sub,
                                mottle: m,
                            };
                        }
                    }
                },
            );
            grid
        } else {
            // Phase 1a: trace rock + steps[drop_end..] in 64-lane batches, stashing
            // pre-comb coordinates in `first` first so we also keep them for Pass 2
            // Neighbor Jacobian Reuse.
            pre_xy = vec![[0.0f32; 2]; w * h];
            if !pure_warps {
                pre_ok = vec![0u8; w * h];
            }
            if has_rocks {
                pre_rock = vec![1.0f32; w * h];
            }
            par::rows_mut(&mut first, w, |y, row| {
                let row_y = doc(0.0, y as f32 + 0.5)[1];
                for x0 in (0..w).step_by(BATCH) {
                    let xi: [usize; BATCH] = std::array::from_fn(|l| (x0 + l).min(w - 1));
                    let mut xs = std::array::from_fn(|l| doc(xi[l] as f32 + 0.5, 0.0)[0]);
                    let mut ys = [row_y; BATCH];
                    let mut rboost = [1.0f32; BATCH];
                    if has_rocks {
                        for l in 0..BATCH {
                            let (p, b) = rock(bath, [xs[l], ys[l]]);
                            xs[l] = p[0];
                            ys[l] = p[1];
                            rboost[l] = b;
                        }
                    }
                    if pure_warps {
                        if drop_end < bath.steps.len() {
                            bath.trace_warps_in_place(&mut xs, &mut ys, drop_end, wide);
                        }
                        for l in 0..BATCH.min(w - x0) {
                            let boost = boost_at(x0 + l, y) * rboost[l];
                            row[x0 + l] =
                                Px { key: 0, c: [xs[l], ys[l], boost, rboost[l]], step: GROUND, sub: 0, mottle: 1.0 };
                        }
                    } else {
                        let hits = bath.trace_tail_lanes(xs, ys, drop_end, wide);
                        for l in 0..BATCH.min(w - x0) {
                            let hit = hits[l];
                            let boost = boost_at(x0 + l, y) * rboost[l];
                            row[x0 + l] = Px {
                                key: 0,
                                c: [hit.q[0], hit.q[1], boost, rboost[l]],
                                step: hit.step,
                                sub: hit.sub,
                                mottle: 1.0,
                            };
                        }
                    }
                }
            });

            // Copy pre-comb coordinates into compact arrays for Pass 2 Jacobian reuse
            // and compute exact deterministic pre-comb bounding box.
            let first_ref = &first;
            par::rows_mut(&mut pre_xy, w, |y, row| {
                let off = y * w;
                for x in 0..w {
                    let px = first_ref[off + x];
                    row[x] = [px.c[0], px.c[1]];
                }
            });
            if !pure_warps {
                par::rows_mut(&mut pre_ok, w, |y, row| {
                    let off = y * w;
                    for x in 0..w {
                        row[x] = (first_ref[off + x].step == GROUND) as u8;
                    }
                });
            }
            if has_rocks {
                par::rows_mut(&mut pre_rock, w, |y, row| {
                    let off = y * w;
                    for x in 0..w {
                        row[x] = first_ref[off + x].c[3];
                    }
                });
            }

            let row_boxes = par::map(h, |y| {
                let mut b = [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY];
                for px in &first_ref[y * w..(y + 1) * w] {
                    if px.step == GROUND {
                        b[0] = b[0].min(px.c[0]);
                        b[1] = b[1].max(px.c[0]);
                        b[2] = b[2].min(px.c[1]);
                        b[3] = b[3].max(px.c[1]);
                    }
                }
                b
            });
            let mut bounds = [f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY];
            for b in row_boxes {
                bounds[0] = bounds[0].min(b[0]);
                bounds[1] = bounds[1].max(b[1]);
                bounds[2] = bounds[2].min(b[2]);
                bounds[3] = bounds[3].max(b[3]);
            }
            let grid = if bounds[0] <= bounds[1] && bounds[2] <= bounds[3] {
                Some(DropGrid::build(bath, drop_end, bounds, w.max(h), wide))
            } else {
                None
            };

            // Phase 1c: resolve every pixel center against the drop grid (O(1) solid +
            // batched AVX-512/AVX2 misses) and shade.
            let grid_ref = grid.as_ref();
            par::rows_mut_init(
                &mut first,
                w,
                || Pass1Scratch::new(w),
                |sc, _y, row| {
                    sc.miss_pts.clear();
                    sc.miss_meta.clear();
                    for (x, px) in row.iter_mut().enumerate() {
                        let boost = px.c[2];
                        if px.step == GROUND {
                            if let Some(g) = grid_ref {
                                if let Some(hit) = g.lookup(px.c[0], px.c[1]) {
                                    let m = shader.mottle(&hit);
                                    *px = Px {
                                        key: shader.key(&hit),
                                        c: shader.shade(&hit, boost * m),
                                        step: hit.step,
                                        sub: hit.sub,
                                        mottle: m,
                                    };
                                } else {
                                    sc.miss_pts.push([px.c[0], px.c[1]]);
                                    sc.miss_meta.push((x, boost));
                                }
                            } else {
                                let hit = Hit { step: GROUND, sub: 0, q: [px.c[0], px.c[1]] };
                                let m = shader.mottle(&hit);
                                *px = Px {
                                    key: shader.key(&hit),
                                    c: shader.shade(&hit, boost * m),
                                    step: hit.step,
                                    sub: hit.sub,
                                    mottle: m,
                                };
                            }
                        } else {
                            let hit = Hit { step: px.step, sub: px.sub, q: [px.c[0], px.c[1]] };
                            let m = shader.mottle(&hit);
                            *px = Px {
                                key: shader.key(&hit),
                                c: shader.shade(&hit, boost * m),
                                step: hit.step,
                                sub: hit.sub,
                                mottle: m,
                            };
                        }
                    }
                    if let Some(g) = grid_ref
                        && !sc.miss_pts.is_empty()
                    {
                        sc.miss_hits.resize(sc.miss_pts.len(), Hit { step: GROUND, sub: 0, q: [0.0, 0.0] });
                        g.trace_misses(&sc.miss_pts, &mut sc.miss_hits, wide);
                        for (i, &(x, boost)) in sc.miss_meta.iter().enumerate() {
                            let hit = sc.miss_hits[i];
                            let m = shader.mottle(&hit);
                            row[x] = Px {
                                key: shader.key(&hit),
                                c: shader.shade(&hit, boost * m),
                                step: hit.step,
                                sub: hit.sub,
                                mottle: m,
                            };
                        }
                    }
                },
            );
            grid
        }
    } else {
        par::rows_mut(&mut first, w, |y, row| {
            let row_y = doc(0.0, y as f32 + 0.5)[1];
            for x0 in (0..w).step_by(BATCH) {
                let xi: [usize; BATCH] = std::array::from_fn(|l| (x0 + l).min(w - 1));
                let mut xs = std::array::from_fn(|l| doc(xi[l] as f32 + 0.5, 0.0)[0]);
                let mut ys = [row_y; BATCH];
                let mut boost: [f32; BATCH] = std::array::from_fn(|l| boost_at(xi[l], y));
                if has_rocks {
                    for l in 0..BATCH {
                        let (p, b) = rock(bath, [xs[l], ys[l]]);
                        xs[l] = p[0];
                        ys[l] = p[1];
                        boost[l] *= b;
                    }
                }
                let hits = bath.trace_lanes(xs, ys, wide);
                for l in 0..BATCH.min(w - x0) {
                    let hit = &hits[l];
                    let m = shader.mottle(hit);
                    row[x0 + l] = Px {
                        key: shader.key(hit),
                        c: shader.shade(hit, boost[l] * m),
                        step: hit.step,
                        sub: hit.sub,
                        mottle: m,
                    };
                }
            }
        });
        None
    };

    // Pass 2: resample pixels on an ink boundary, apply fine isotropic granular
    // pigment speckle, and composite onto the paper.
    let opacity = look.opacity.clamp(0.0, 1.0);
    let paper_pre =
        look.paper.and_then(|pp| (pp[3] > 0.0).then_some([pp[0] * pp[3], pp[1] * pp[3], pp[2] * pp[3], pp[3]]));
    let first = &first;
    let grid_ref = drop_grid.as_ref();
    let pre_xy_ref = &pre_xy;
    let pre_ok_ref = &pre_ok;
    let pre_rock_ref = &pre_rock;
    let has_pre = !pre_xy_ref.is_empty();
    let inv2 = inv * inv;

    // Two fine isotropic pigment-speckle scales (~1/135 in and ~1/270 in), smoothly
    // faded out as their cells shrink toward a pixel so previews match finals.
    let sp_seed1 = seed_lo ^ 0x6772_6169;
    let sp_seed2 = seed_lo ^ 0x51a7_3c1b;
    let inv_cell1 = (135.0 / bath.inch) as f32;
    let inv_cell2 = (270.0 / bath.inch) as f32;
    let fade1 = ((bath.inch * density / 135.0 - 0.85) / 1.1).clamp(0.0, 1.0) as f32;
    let fade2 = ((bath.inch * density / 270.0 - 0.85) / 1.1).clamp(0.0, 1.0) as f32;
    let sp_amp1 = 0.28 * look.variation * fade1;
    let sp_amp2 = 0.17 * look.variation * fade2;
    let has_speckle = sp_amp1 > 0.0 || sp_amp2 > 0.0;

    const HALF: usize = NSUB / 2;
    const PER: usize = BATCH / HALF;
    par::rows_mut_init(
        &mut layer.data,
        w * 4,
        || RowScratch::new(w),
        |scratch, y, row| {
            let key = |x: usize, y: usize| first[y * w + x].key;
            scratch.color.clear();
            scratch.edges.clear();
            scratch.mixed.clear();
            let row_off = y * w;
            for x in 0..w {
                scratch.color.push(first[row_off + x].c);
                let k = first[row_off + x].key;
                if (x > 0 && key(x - 1, y) != k)
                    || (x + 1 < w && key(x + 1, y) != k)
                    || (y > 0 && key(x, y - 1) != k)
                    || (y + 1 < h && key(x, y + 1) != k)
                {
                    scratch.edges.push(x);
                }
            }
            // Four subsamples first; four more only where they disagree with the center.
            for stage in 0..2 {
                scratch.todo.clear();
                if stage == 0 {
                    scratch.todo.extend_from_slice(&scratch.edges);
                } else {
                    scratch.todo.extend(scratch.mixed.iter().map(|m| m.0));
                }
                if scratch.todo.is_empty() {
                    continue;
                }
                if let Some(grid) = grid_ref {
                    let n_sub = scratch.todo.len() * HALF;
                    scratch.sub_hits.resize(n_sub, Hit { step: GROUND, sub: 0, q: [0.0, 0.0] });
                    scratch.sub_boost.resize(n_sub, 1.0);
                    scratch.exact_slots.clear();
                    scratch.exact_pts.clear();
                    scratch.exact_base.clear();
                    scratch.miss_slots.clear();
                    scratch.miss_pts.clear();

                    if !has_tail {
                        // Drop-only bath: look up all subsamples directly in `DropGrid`.
                        for (ti, &x) in scratch.todo.iter().enumerate() {
                            let b = boost_at(x, y);
                            for s in 0..HALF {
                                let slot = ti * HALF + s;
                                let off = SUB[stage * HALF + s];
                                let sx = doc(x as f32 + 0.5 + off[0], 0.0)[0];
                                let sy = doc(0.0, y as f32 + 0.5 + off[1])[1];
                                scratch.sub_boost[slot] = b;
                                if let Some(hit) = grid.lookup(sx, sy) {
                                    scratch.sub_hits[slot] = hit;
                                } else {
                                    scratch.miss_slots.push(slot);
                                    scratch.miss_pts.push([sx, sy]);
                                }
                            }
                        }
                    } else {
                        // Combed/rocked bath: reuse 2nd-order local Taylor expansion of the
                        // post-drop map from neighboring Pass 1 pixel centers whenever smooth;
                        // pixels near a tine cusp / vortex core / border fall back to exact trace.
                        let inner_y = has_pre && y > 0 && y + 1 < h;
                        let all_pre_ok = pre_ok_ref.is_empty();
                        for (ti, &x) in scratch.todo.iter().enumerate() {
                            let b = boost_at(x, y);
                            let idx = row_off + x;
                            let mut smooth = false;
                            let (mut p0, mut dpx, mut dpy) = ([0.0f32; 2], [0.0f32; 2], [0.0f32; 2]);
                            let (mut hxx, mut hyy, mut hxy) = ([0.0f32; 2], [0.0f32; 2], [0.0f32; 2]);
                            let (mut rb0, mut drbx, mut drby) = (1.0f32, 0.0f32, 0.0f32);
                            if inner_y
                                && x > 0
                                && x + 1 < w
                                && (all_pre_ok
                                    || (pre_ok_ref[idx] != 0
                                        && pre_ok_ref[idx - 1] != 0
                                        && pre_ok_ref[idx + 1] != 0
                                        && pre_ok_ref[idx - w] != 0
                                        && pre_ok_ref[idx + w] != 0
                                        && pre_ok_ref[idx - w - 1] != 0
                                        && pre_ok_ref[idx - w + 1] != 0
                                        && pre_ok_ref[idx + w - 1] != 0
                                        && pre_ok_ref[idx + w + 1] != 0))
                            {
                                p0 = pre_xy_ref[idx];
                                let pl = pre_xy_ref[idx - 1];
                                let pr = pre_xy_ref[idx + 1];
                                let pu = pre_xy_ref[idx - w];
                                let pd = pre_xy_ref[idx + w];
                                let ptl = pre_xy_ref[idx - w - 1];
                                let ptr = pre_xy_ref[idx - w + 1];
                                let pbl = pre_xy_ref[idx + w - 1];
                                let pbr = pre_xy_ref[idx + w + 1];
                                dpx = [0.5 * (pr[0] - pl[0]), 0.5 * (pr[1] - pl[1])];
                                dpy = [0.5 * (pd[0] - pu[0]), 0.5 * (pd[1] - pu[1])];
                                let c2x = pl[0] + pr[0] - 2.0 * p0[0];
                                let c2y = pl[1] + pr[1] - 2.0 * p0[1];
                                let d2x = pu[0] + pd[0] - 2.0 * p0[0];
                                let d2y = pu[1] + pd[1] - 2.0 * p0[1];
                                let crx = 0.25 * (pbr[0] - pbl[0] - ptr[0] + ptl[0]);
                                let cry = 0.25 * (pbr[1] - pbl[1] - ptr[1] + ptl[1]);
                                let sx2 = (dpx[0] * dpx[0] + dpx[1] * dpx[1]).max(inv2);
                                let sy2 = (dpy[0] * dpy[0] + dpy[1] * dpy[1]).max(inv2);
                                if c2x * c2x + c2y * c2y <= 0.20 * sx2
                                    && d2x * d2x + d2y * d2y <= 0.20 * sy2
                                    && crx * crx + cry * cry <= 0.25 * sx2.max(sy2)
                                {
                                    smooth = true;
                                    hxx = [0.5 * c2x, 0.5 * c2y];
                                    hyy = [0.5 * d2x, 0.5 * d2y];
                                    hxy = [crx, cry];
                                    if has_rocks {
                                        rb0 = pre_rock_ref[idx];
                                        drbx = 0.5 * (pre_rock_ref[idx + 1] - pre_rock_ref[idx - 1]);
                                        drby = 0.5 * (pre_rock_ref[idx + w] - pre_rock_ref[idx - w]);
                                    }
                                }
                            }
                            if smooth {
                                for s in 0..HALF {
                                    let slot = ti * HALF + s;
                                    let off = SUB[stage * HALF + s];
                                    let ox = off[0];
                                    let oy = off[1];
                                    let qx = p0[0]
                                        + dpx[0] * ox
                                        + dpy[0] * oy
                                        + hxx[0] * (ox * ox)
                                        + hyy[0] * (oy * oy)
                                        + hxy[0] * (ox * oy);
                                    let qy = p0[1]
                                        + dpx[1] * ox
                                        + dpy[1] * oy
                                        + hxx[1] * (ox * ox)
                                        + hyy[1] * (oy * oy)
                                        + hxy[1] * (ox * oy);
                                    let rb = if has_rocks { (rb0 + drbx * ox + drby * oy).max(0.05) } else { 1.0 };
                                    scratch.sub_boost[slot] = b * rb;
                                    if let Some(hit) = grid.lookup(qx, qy) {
                                        scratch.sub_hits[slot] = hit;
                                    } else {
                                        scratch.miss_slots.push(slot);
                                        scratch.miss_pts.push([qx, qy]);
                                    }
                                }
                            } else {
                                for s in 0..HALF {
                                    let slot = ti * HALF + s;
                                    let off = SUB[stage * HALF + s];
                                    scratch.exact_slots.push(slot);
                                    scratch.exact_pts.push([
                                        doc(x as f32 + 0.5 + off[0], 0.0)[0],
                                        doc(0.0, y as f32 + 0.5 + off[1])[1],
                                    ]);
                                    scratch.exact_base.push(b);
                                }
                            }
                        }

                        // Exact tail trace only for non-smooth edge subsamples, in 64-lane SIMD batches.
                        let n_exact = scratch.exact_slots.len();
                        for start in (0..n_exact).step_by(BATCH) {
                            let m = (n_exact - start).min(BATCH);
                            let mut xs: [f32; BATCH] =
                                std::array::from_fn(|l| scratch.exact_pts[start + l.min(m - 1)][0]);
                            let mut ys: [f32; BATCH] =
                                std::array::from_fn(|l| scratch.exact_pts[start + l.min(m - 1)][1]);
                            let mut boost: [f32; BATCH] =
                                std::array::from_fn(|l| scratch.exact_base[start + l.min(m - 1)]);
                            if has_rocks {
                                for l in 0..m {
                                    let (p, rb) = rock(bath, [xs[l], ys[l]]);
                                    xs[l] = p[0];
                                    ys[l] = p[1];
                                    boost[l] *= rb;
                                }
                            }
                            if pure_warps {
                                if drop_end < bath.steps.len() {
                                    bath.trace_warps_in_place(&mut xs, &mut ys, drop_end, wide);
                                }
                                for l in 0..m {
                                    let slot = scratch.exact_slots[start + l];
                                    scratch.sub_boost[slot] = boost[l];
                                    if let Some(gh) = grid.lookup(xs[l], ys[l]) {
                                        scratch.sub_hits[slot] = gh;
                                    } else {
                                        scratch.miss_slots.push(slot);
                                        scratch.miss_pts.push([xs[l], ys[l]]);
                                    }
                                }
                            } else {
                                let hits = if drop_end < bath.steps.len() {
                                    bath.trace_tail_lanes(xs, ys, drop_end, wide)
                                } else {
                                    std::array::from_fn(|l| Hit { step: GROUND, sub: 0, q: [xs[l], ys[l]] })
                                };
                                for l in 0..m {
                                    let slot = scratch.exact_slots[start + l];
                                    scratch.sub_boost[slot] = boost[l];
                                    let hit = hits[l];
                                    if hit.step == GROUND {
                                        if let Some(gh) = grid.lookup(hit.q[0], hit.q[1]) {
                                            scratch.sub_hits[slot] = gh;
                                        } else {
                                            scratch.miss_slots.push(slot);
                                            scratch.miss_pts.push(hit.q);
                                        }
                                    } else {
                                        scratch.sub_hits[slot] = hit;
                                    }
                                }
                            }
                        }
                    }

                    // Batch-resolve all DropGrid boundary misses for the row/stage via SIMD.
                    if !scratch.miss_pts.is_empty() {
                        scratch.miss_hits.resize(scratch.miss_pts.len(), Hit { step: GROUND, sub: 0, q: [0.0, 0.0] });
                        grid.trace_misses(&scratch.miss_pts, &mut scratch.miss_hits, wide);
                        for (i, &slot) in scratch.miss_slots.iter().enumerate() {
                            scratch.sub_hits[slot] = scratch.miss_hits[i];
                        }
                    }

                    // Accumulate subsample shading per pixel.
                    for (ti, &x) in scratch.todo.iter().enumerate() {
                        let me = first[row_off + x];
                        let reuse_me = !has_rocks && (me.key & 0x8000_0000) != 0;
                        let mut acc = if stage == 0 { me.c } else { scratch.mixed[ti].1 };
                        let mut differs = false;
                        for s in 0..HALF {
                            let slot = ti * HALF + s;
                            let h = &scratch.sub_hits[slot];
                            let same = h.step == me.step && h.sub == me.sub;
                            let sh = if same && reuse_me {
                                me.c
                            } else {
                                if !same {
                                    differs |= shader.key(h) != me.key;
                                }
                                let m = if same { me.mottle } else { shader.mottle(h) };
                                shader.shade(h, scratch.sub_boost[slot] * m)
                            };
                            for k in 0..4 {
                                acc[k] += sh[k];
                            }
                        }
                        if stage == 0 {
                            if differs {
                                scratch.mixed.push((x, acc));
                            }
                        } else {
                            let n = 1.0 / (NSUB as f32 + 1.0);
                            scratch.color[x] = [acc[0] * n, acc[1] * n, acc[2] * n, acc[3] * n];
                        }
                    }
                } else {
                    // Direct batched path (no DropGrid: small canvases or ring-only baths).
                    for (gi, group) in scratch.todo.chunks(PER).enumerate() {
                        let px = |l: usize| group[(l / HALF).min(group.len() - 1)];
                        let off = |l: usize| SUB[stage * HALF + l % HALF];
                        let mut xs: [f32; BATCH] = std::array::from_fn(|l| doc(px(l) as f32 + 0.5 + off(l)[0], 0.0)[0]);
                        let mut ys: [f32; BATCH] = std::array::from_fn(|l| doc(0.0, y as f32 + 0.5 + off(l)[1])[1]);
                        let mut b: [f32; BATCH] = std::array::from_fn(|l| boost_at(px(l), y));
                        if has_rocks {
                            for l in 0..BATCH {
                                let (p, rb) = rock(bath, [xs[l], ys[l]]);
                                xs[l] = p[0];
                                ys[l] = p[1];
                                b[l] *= rb;
                            }
                        }
                        let hits = bath.trace_lanes(xs, ys, wide);
                        for (g, &x) in group.iter().enumerate() {
                            let me = first[row_off + x];
                            let reuse_me = !has_rocks && (me.key & 0x8000_0000) != 0;
                            let mut acc = if stage == 0 { me.c } else { scratch.mixed[gi * PER + g].1 };
                            let mut differs = false;
                            for l in g * HALF..(g + 1) * HALF {
                                let h = &hits[l];
                                let same = h.step == me.step && h.sub == me.sub;
                                let s = if same && reuse_me {
                                    me.c
                                } else {
                                    if !same {
                                        differs |= shader.key(h) != me.key;
                                    }
                                    // Within the center's own drop the radial pooling barely changes.
                                    let m = if same { me.mottle } else { shader.mottle(h) };
                                    shader.shade(h, b[l] * m)
                                };
                                for k in 0..4 {
                                    acc[k] += s[k];
                                }
                            }
                            if stage == 0 {
                                if differs {
                                    scratch.mixed.push((x, acc));
                                }
                            } else {
                                let n = 1.0 / (NSUB as f32 + 1.0);
                                scratch.color[x] = [acc[0] * n, acc[1] * n, acc[2] * n, acc[3] * n];
                            }
                        }
                    }
                }
            }
            let py = doc(0.0, y as f32 + 0.5)[1];
            for x in 0..w {
                let p = &mut row[x * 4..x * 4 + 4];
                if let Some(pp) = paper_pre {
                    let under = 1.0 - p[3];
                    if under > 0.0 {
                        for i in 0..4 {
                            p[i] += pp[i] * under;
                        }
                    }
                }
                let mut c = scratch.color[x];
                if c[3] <= 0.0 {
                    continue;
                }
                if has_speckle {
                    // Fine isotropic granular pigment speckle, fixed to the sheet and
                    // modulated optically so pale colors never clip to chalky white.
                    let px_doc = doc(x as f32 + 0.5, 0.0)[0];
                    let mut g = 0.0f32;
                    if sp_amp1 > 0.0 {
                        g += sp_amp1 * speckle_noise(px_doc * inv_cell1, py * inv_cell1, sp_seed1);
                    }
                    if sp_amp2 > 0.0 {
                        let rx = (0.8 * px_doc - 0.6 * py) * inv_cell2;
                        let ry = (0.6 * px_doc + 0.8 * py) * inv_cell2;
                        g += sp_amp2 * speckle_noise(rx, ry, sp_seed2);
                    }
                    let a = c[3];
                    let inv_a = 1.0 / a;
                    for v in &mut c[..3] {
                        let u = (*v * inv_a).clamp(0.0, 1.0);
                        // Optical density shift: g > 0 deepens pigment, g < 0 lifts softly.
                        let u2 = (u + g * (u * u - u)).clamp(0.0, 1.0);
                        *v = u2 * a;
                    }
                }
                let t = tooth.unwrap_or_else(|| tooth_grid[row_off + x]).clamp(0.0, 1.0);
                // Less ink transfers where the paper does not touch the bath.
                let k = opacity * (1.0 - 0.3 * (1.0 - t));
                let keep = 1.0 - c[3] * k;
                for i in 0..4 {
                    p[i] = c[i] * k + p[i] * keep;
                }
            }
        },
    );
}
