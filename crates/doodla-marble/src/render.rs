//! Rendering a bath onto a layer: every output sample is traced back through the
//! bath's steps to the ink that holds it, shaded as a flat ink with subtle radial
//! density pooling and fine granular pigment speckle, then laid onto the paper.
//!
//! Antialiasing: one sample at every pixel center finds which ink each pixel holds;
//! pixels whose neighbors hold different inks, or whose neighbors trace back far
//! apart on the bath (where combing can draw a thread thinner than a pixel), get
//! eight more samples at fixed subpixel offsets, averaged with the center. No
//! simulation grid is involved, so the result is sharp at any density.

use crate::bath::{Bath, Drop, GROUND, Hit, Step, Wide, fast_exp_neg, fast_sin, fast_sin_cos, trace_drops_compact};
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

/// The two subsamples, nearly opposite across the pixel, that probe a stretched
/// pixel for a thread of another ink.
const PROBES: [usize; 2] = [2, 5];

/// Per-pixel result of the first pass.
#[derive(Clone, Copy, Default)]
struct Px {
    /// Identity of what the center sample landed in (ink, or drop when veined).
    key: u32,
    /// Premultiplied color of the center sample.
    c: [f32; 4],
    /// The drop the center landed in, where in it, and its mottle there.
    step: u32,
    sub: u32,
    q: [f32; 2],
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

/// `exp(x)` for `|x| < 88`, from the fast `exp(-x)`.
#[inline(always)]
fn fast_exp(x: f32) -> f32 {
    let e = fast_exp_neg(x.abs());
    if x < 0.0 { e } else { 1.0 / e }
}

/// Smooth band coordinate shift and optical density factor for rocking the sheet
/// onto the bath (Spanish wave), on `N` points at once. Overlapping undulating bands
/// produce soft moire-like light/dark shading and a subtle ripple, never a hard seam.
#[inline(always)]
fn rock_n<const N: usize>(bath: &Bath, xs: &mut [f32; N], ys: &mut [f32; N], boost: &mut [f32; N]) {
    for r in &bath.rocks {
        let t = [-r.n[1], r.n[0]];
        let u_len = if r.undulate > 0.0 { r.undulate } else { r.spacing * 4.5 };
        let (inv_u, inv_u57, inv_u135) = (TAU / u_len, TAU / (u_len * 0.57), TAU / (u_len * 1.35));
        let (inv_sp, inv_sp2) = (1.0 / r.spacing, 1.0 / (r.spacing * 1.18));
        let (k_env, k_boost) = (TAU / u_len, r.strength * 1.18);
        let (slip_a, slip_b) = (r.strength * r.spacing, r.strength * r.spacing * 0.035);
        for l in 0..N {
            let (px, py) = (xs[l], ys[l]);
            let s = px * r.n[0] + py * r.n[1];
            let q = px * t[0] + py * t[1];
            // Gentle organic bow along each band so the wave undulates across the sheet.
            let bow = 0.24 * fast_sin(q * inv_u) + 0.11 * fast_sin(q * inv_u57 + 1.3);
            let ph = TAU * (s * inv_sp + bow);
            let (s1, c1) = fast_sin_cos(ph);
            let (_, c2) = fast_sin_cos(2.0 * ph - 0.35);
            // A slightly angled overlapping harmonic yields the soft moire-like
            // breathing of real rocked paper.
            let ph2 = TAU * ((s * 0.89 + q * 0.14) * inv_sp2 - 0.18 * fast_sin(q * inv_u135 + 0.7));
            let (sb, cb) = fast_sin_cos(ph2);
            let (_, c_env) = fast_sin_cos((s * 0.16 - q * 0.11) * k_env);
            let env = 0.78 + 0.22 * c_env;
            let ridge = (0.54 * c1 + 0.15 * c2 + 0.31 * cb) * env;
            // Positive multiplicative density modulation (Beer-Lambert exponent).
            boost[l] *= fast_exp(k_boost * ridge);
            // Slight smooth displacement along and across the rocking front.
            let slip_n = slip_a * (0.075 * s1 + 0.035 * sb);
            let slip_t = slip_b * c1 * fast_sin(q * inv_u);
            xs[l] = px - slip_n * r.n[0] + slip_t * t[0];
            ys[l] = py - slip_n * r.n[1] + slip_t * t[1];
        }
    }
}

/// Where one sample of the finished pattern came from, and the rocking density there.
#[derive(Clone, Copy)]
struct Sample {
    hit: Hit,
    rock: f32,
}

const NO_HIT: Hit = Hit { step: GROUND, sub: 0, q: [0.0, 0.0] };
const NO_SAMPLE: Sample = Sample { hit: NO_HIT, rock: 1.0 };

/// Memory for one strip of rows of per-pixel working data; taller images are
/// rendered strip by strip with the same result.
const STRIP_BYTES: usize = 128 << 20;

/// Traces samples back through a bath in two stages: rocking and the steps after the
/// leading run of drops, then those drops with the batched drop tracer. Every path
/// does the same arithmetic as [`Bath::trace`], so each sample lands exactly where a
/// single-point trace puts it, whatever batch it was traced in.
struct Sampler<'a> {
    bath: &'a Bath,
    drop_end: usize,
    /// Steps follow the leading drops.
    tail: bool,
    /// Those steps hold no drops or rings.
    pure_warps: bool,
    has_rocks: bool,
    /// The leading drops, oldest first.
    prefix: Vec<Drop>,
    wide: Wide,
}

/// Per-worker buffers.
#[derive(Default)]
struct Scratch {
    pts: Vec<[f32; 2]>,
    samples: Vec<Sample>,
    edges: Vec<usize>,
    suspects: Vec<usize>,
    promoted: Vec<usize>,
    rest: Vec<Sample>,
    full: Vec<Sample>,
    color: Vec<[f32; 4]>,
    miss_slots: Vec<usize>,
    miss_pts: Vec<[f32; 2]>,
    miss_hits: Vec<Hit>,
}

impl Sampler<'_> {
    /// Stage one: rocking and the steps after the leading drops. A sample still on the
    /// ground afterwards holds its position before those steps in `hit.q`.
    fn tail(&self, pts: &[[f32; 2]], out: &mut [Sample]) {
        for (chunk, o) in pts.chunks(BATCH).zip(out.chunks_mut(BATCH)) {
            let m = chunk.len();
            let mut xs: [f32; BATCH] = std::array::from_fn(|l| chunk[l.min(m - 1)][0]);
            let mut ys: [f32; BATCH] = std::array::from_fn(|l| chunk[l.min(m - 1)][1]);
            let mut rb = [1.0f32; BATCH];
            if self.has_rocks {
                rock_n(self.bath, &mut xs, &mut ys, &mut rb);
            }
            if self.tail && !self.pure_warps {
                let hits = self.bath.trace_tail_lanes(xs, ys, self.drop_end, self.wide);
                for l in 0..m {
                    o[l] = Sample { hit: hits[l], rock: rb[l] };
                }
                continue;
            }
            if self.tail {
                self.bath.trace_warps_in_place(&mut xs, &mut ys, self.drop_end, self.wide);
            }
            for l in 0..m {
                o[l] = Sample { hit: Hit { step: GROUND, sub: 0, q: [xs[l], ys[l]] }, rock: rb[l] };
            }
        }
    }

    /// Stage two: resolves samples still on the ground through the leading drops.
    fn finish(&self, s: &mut [Sample], sc: &mut Scratch) {
        if self.prefix.is_empty() {
            return;
        }
        sc.miss_slots.clear();
        sc.miss_pts.clear();
        for (i, smp) in s.iter_mut().enumerate() {
            if smp.hit.step != GROUND {
                continue;
            }
            sc.miss_slots.push(i);
            sc.miss_pts.push(smp.hit.q);
        }
        if sc.miss_pts.is_empty() {
            return;
        }
        sc.miss_hits.clear();
        sc.miss_hits.resize(sc.miss_pts.len(), NO_HIT);
        trace_drops_compact(&self.prefix, &sc.miss_pts, &mut sc.miss_hits, self.wide);
        for (k, &i) in sc.miss_slots.iter().enumerate() {
            s[i].hit = sc.miss_hits[k];
        }
    }
}

/// Most sub-pixel drops followed forward to their place; beyond this the renderer
/// relies on its usual edge tests alone.
const MAX_TINY: usize = 4096;

/// A mask (empty when there is nothing to mark) of pixels that may hold a drop
/// smaller than a pixel, found by applying every later step to each such drop's
/// center. `origin` is the layer's top-left in document pixels.
fn tiny_drops(bath: &Bath, density: f64, origin: (f64, f64), w: usize, h: usize) -> Vec<u8> {
    let small = 1.5 / density as f32;
    let tiny: Vec<usize> =
        (0..bath.steps.len()).filter(|&i| matches!(&bath.steps[i], Step::Drop(d) if d.r < small)).collect();
    if tiny.is_empty() || tiny.len() > MAX_TINY {
        return Vec::new();
    }
    // Rocking slips the sheet a little at transfer; widen the mark by that much.
    let slip: f32 = bath.rocks.iter().map(|r| r.strength * r.spacing * 0.15).sum();
    let mut mask = vec![0u8; w * h];
    for i in tiny {
        let Step::Drop(d) = &bath.steps[i] else { continue };
        let mut p = d.c;
        for s in &bath.steps[i + 1..] {
            p = s.apply(p);
        }
        let (cx, cy) = (p[0] as f64 * density - origin.0, p[1] as f64 * density - origin.1);
        let rad = (d.r + slip) as f64 * density + 1.5;
        if !(cx.is_finite() && cy.is_finite()) {
            continue;
        }
        let x0 = (cx - rad - 0.5).floor().max(0.0) as usize;
        let y0 = (cy - rad - 0.5).floor().max(0.0) as usize;
        let x1 = ((cx + rad - 0.5).ceil().max(-1.0) + 1.0).min(w as f64) as usize;
        let y1 = ((cy + rad - 0.5).ceil().max(-1.0) + 1.0).min(h as f64) as usize;
        for y in y0..y1 {
            for x in x0..x1 {
                let (dx, dy) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
                if dx * dx + dy * dy <= rad * rad {
                    mask[y * w + x] = 1;
                }
            }
        }
    }
    mask
}

/// Renders `bath` onto `layer` (over what is already there).
///
/// Every sample position is computed from its pixel's index on the document's own
/// pixel grid, so a layer covering part of the document (a region render) gets
/// exactly the pixels a full render has there.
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
    // The layer's first pixel on the document's pixel grid, and any fraction left
    // over when the layer is not aligned to it.
    let (bx, by) = (ox * density, oy * density);
    let (gx0, gy0) = (bx.round(), by.round());
    let (fx, fy) = ((bx - gx0) as f32, (by - gy0) as f32);
    let (gx0, gy0) = (gx0 as i64, gy0 as i64);
    // Document position of the sample at offset `o` from the center of pixel x (or y).
    let sx = move |x: usize, o: f32| -> f32 { ((gx0 + x as i64) as f32 + (0.5 + o) + fx) * inv };
    let sy = move |y: usize, o: f32| -> f32 { ((gy0 + y as i64) as f32 + (0.5 + o) + fy) * inv };
    let tooth = look.tooth.constant().map(|v| v as f32);
    let absorb = look.absorbency.constant().map(|v| v as f32);
    let tooth_grid = if tooth.is_none() { look.tooth.on_grid_of(layer) } else { Vec::new() };
    let absorb_grid = if absorb.is_none() { look.absorbency.on_grid_of(layer) } else { Vec::new() };
    let boost_at = |x: usize, y: usize| -> f32 {
        let b = absorb.unwrap_or_else(|| absorb_grid[y * w + x]).clamp(0.0, 1.0);
        0.8 + 0.4 * b
    };

    let drop_end = bath.drop_prefix_len();
    let has_rocks = !bath.rocks.is_empty();
    let tail = drop_end < bath.steps.len();
    let sampler = Sampler {
        bath,
        drop_end,
        tail,
        pure_warps: bath.tail_is_pure_warps(drop_end),
        has_rocks,
        prefix: bath.steps[..drop_end]
            .iter()
            .map(|s| match s {
                Step::Drop(d) => *d,
                _ => unreachable!("the prefix holds only drops"),
            })
            .collect(),
        wide: Wide::detect(),
    };
    // Where combing stretches the bath, a thread of ink can be thinner than a pixel
    // and slip between pixel centers: pixels whose neighbors' centers trace back
    // farther apart than this are antialiased as if on an edge.
    let warped = tail || has_rocks;
    let stretch2 = (1.5 * inv) * (1.5 * inv);

    // Pass 2 constants.
    let opacity = look.opacity.clamp(0.0, 1.0);
    let paper_pre =
        look.paper.and_then(|pp| (pp[3] > 0.0).then_some([pp[0] * pp[3], pp[1] * pp[3], pp[2] * pp[3], pp[3]]));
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
    let n_avg = 1.0 / (NSUB as f32 + 1.0);

    // Drops smaller than a pixel can fall between every pixel center. Follow each
    // one forward to where it ends up and antialias the pixels around it in full.
    let forced = tiny_drops(bath, density, (bx, by), w, h);

    let per_row = w * (std::mem::size_of::<Px>() + std::mem::size_of::<Sample>());
    let strip = (STRIP_BYTES / per_row.max(1)).clamp(16, h.max(16));
    for y0 in (0..h).step_by(strip) {
        let y1 = (y0 + strip).min(h);
        // One row of apron above and below for the neighbor tests.
        let ya = y0.saturating_sub(1);
        let yb = (y1 + 1).min(h);
        let n = yb - ya;

        // Pass 1a: rocking and the steps after the leading drops, for every center.
        let mut centers = vec![NO_SAMPLE; w * n];
        par::rows_mut_init(&mut centers, w, Vec::new, |pts, yl, row| {
            let py = sy(ya + yl, 0.0);
            pts.clear();
            pts.extend((0..w).map(|x| [sx(x, 0.0), py]));
            sampler.tail(pts, row);
        });

        // Pass 1b: the leading drops, and shading, for every center.
        let mut first = vec![Px::default(); w * n];
        let centers = &centers;
        par::rows_mut_init(&mut first, w, Scratch::default, |sc, yl, row| {
            let y = ya + yl;
            let mut samples = std::mem::take(&mut sc.samples);
            samples.clear();
            samples.extend_from_slice(&centers[yl * w..(yl + 1) * w]);
            sampler.finish(&mut samples, sc);
            for (x, (px, s)) in row.iter_mut().zip(&samples).enumerate() {
                let m = shader.mottle(&s.hit);
                *px = Px {
                    key: shader.key(&s.hit),
                    c: shader.shade(&s.hit, boost_at(x, y) * s.rock * m),
                    step: s.hit.step,
                    sub: s.hit.sub,
                    q: s.hit.q,
                    mottle: m,
                };
            }
            sc.samples = samples;
        });

        // Pass 2: antialias pixels on an ink boundary (or where a thread could hide
        // between centers) with eight more samples each, add the pigment speckle and
        // lay the ink onto the paper.
        let first = &first;
        let forced = &forced;
        par::rows_mut_init(&mut layer.data[y0 * w * 4..y1 * w * 4], w * 4, Scratch::default, |sc, yr, row| {
            let y = y0 + yr;
            let yl = y - ya;
            let at = |yl: usize, x: usize| &first[yl * w + x];
            let far =
                |a: [f32; 2], b: [f32; 2]| (a[0] - b[0]) * (a[0] - b[0]) + (a[1] - b[1]) * (a[1] - b[1]) > stretch2;
            // Whether the bath is stretched between two neighboring centers: compared
            // where both landed when that is the same drop (or the bare ground), else
            // where both were before the combing.
            let stretched = |(ya, xa): (usize, usize), (yb, xb): (usize, usize)| {
                let (a, b) = (at(ya, xa), at(yb, xb));
                if a.step == b.step && a.sub == b.sub {
                    return far(a.q, b.q);
                }
                let (pa, pb) = (&centers[ya * w + xa].hit, &centers[yb * w + xb].hit);
                warped && pa.step == GROUND && pb.step == GROUND && far(pa.q, pb.q)
            };
            sc.edges.clear();
            sc.suspects.clear();
            sc.color.clear();
            for x in 0..w {
                let k = at(yl, x).key;
                sc.color.push(at(yl, x).c);
                let edge = (x > 0 && at(yl, x - 1).key != k)
                    || (x + 1 < w && at(yl, x + 1).key != k)
                    || (y > 0 && at(yl - 1, x).key != k)
                    || (y + 1 < h && at(yl + 1, x).key != k)
                    || forced.get(y * w + x).is_some_and(|f| *f != 0);
                if edge {
                    sc.edges.push(x);
                } else if (x > 0 && stretched((yl, x), (yl, x - 1)))
                    || (x + 1 < w && stretched((yl, x), (yl, x + 1)))
                    || (y > 0 && stretched((yl, x), (yl - 1, x)))
                    || (y + 1 < h && stretched((yl, x), (yl + 1, x)))
                {
                    sc.suspects.push(x);
                }
            }
            if !(sc.edges.is_empty() && sc.suspects.is_empty()) {
                let mut pts = std::mem::take(&mut sc.pts);
                let mut samples = std::mem::take(&mut sc.samples);
                // Edge pixels take all eight subsamples; stretched pixels first take
                // two probes across the pixel, and the rest only if a probe finds
                // another ink.
                pts.clear();
                for &x in &sc.edges {
                    for off in SUB {
                        pts.push([sx(x, off[0]), sy(y, off[1])]);
                    }
                }
                for &x in &sc.suspects {
                    for i in PROBES {
                        pts.push([sx(x, SUB[i][0]), sy(y, SUB[i][1])]);
                    }
                }
                samples.clear();
                samples.resize(pts.len(), NO_SAMPLE);
                sampler.tail(&pts, &mut samples);
                sampler.finish(&mut samples, sc);
                let ne = sc.edges.len() * NSUB;
                sc.promoted.clear();
                for (j, &x) in sc.suspects.iter().enumerate() {
                    let k = at(yl, x).key;
                    let probes = &samples[ne + j * PROBES.len()..ne + (j + 1) * PROBES.len()];
                    if probes.iter().any(|s| shader.key(&s.hit) != k) {
                        sc.promoted.push(j);
                    }
                }
                // The remaining subsamples of the promoted pixels, then all of their
                // nine samples in the order of SUB.
                let mut rest = std::mem::take(&mut sc.rest);
                rest.clear();
                if !sc.promoted.is_empty() {
                    for &j in &sc.promoted {
                        let x = sc.suspects[j];
                        for (i, off) in SUB.iter().enumerate() {
                            if !PROBES.contains(&i) {
                                pts.push([sx(x, off[0]), sy(y, off[1])]);
                            }
                        }
                    }
                    let start = ne + sc.suspects.len() * PROBES.len();
                    rest.resize(pts.len() - start, NO_SAMPLE);
                    sampler.tail(&pts[start..], &mut rest);
                    sampler.finish(&mut rest, sc);
                }
                let mut full = std::mem::take(&mut sc.full);
                let blend = |x: usize, subs: &[Sample]| {
                    let me = at(yl, x);
                    let reuse_me = !has_rocks && (me.key & 0x8000_0000) != 0;
                    let b = boost_at(x, y);
                    let mut acc = me.c;
                    for s in subs {
                        let hh = &s.hit;
                        let same = hh.step == me.step && hh.sub == me.sub;
                        let c = if same && reuse_me {
                            me.c
                        } else {
                            let m = if same { me.mottle } else { shader.mottle(hh) };
                            shader.shade(hh, b * s.rock * m)
                        };
                        for k in 0..4 {
                            acc[k] += c[k];
                        }
                    }
                    acc.map(|v| v * n_avg)
                };
                for (i, &x) in sc.edges.iter().enumerate() {
                    sc.color[x] = blend(x, &samples[i * NSUB..(i + 1) * NSUB]);
                }
                let per_rest = NSUB - PROBES.len();
                for (r, &j) in sc.promoted.iter().enumerate() {
                    let x = sc.suspects[j];
                    full.clear();
                    full.extend_from_slice(&samples[ne + j * PROBES.len()..ne + (j + 1) * PROBES.len()]);
                    full.extend_from_slice(&rest[r * per_rest..(r + 1) * per_rest]);
                    sc.color[x] = blend(x, &full);
                }
                sc.full = full;
                sc.rest = rest;
                sc.pts = pts;
                sc.samples = samples;
            }
            let py = sy(y, 0.0);
            let row_off = y * w;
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
                let mut c = sc.color[x];
                if c[3] <= 0.0 {
                    continue;
                }
                if has_speckle {
                    // Fine isotropic granular pigment speckle, fixed to the sheet and
                    // modulated optically so pale colors never clip to chalky white.
                    let px_doc = sx(x, 0.0);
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
                // Less ink transfers where the paper does not touch the bath, and a thin
                // film lets the paper's color through. Both only reveal paper that is
                // there: where the layer is empty the ink itself is the sheet, laid
                // opaque, so marbling on a transparent layer never shows what is
                // composited beneath it.
                let k = opacity * (1.0 - 0.3 * (1.0 - t));
                let film = 1.0 - p[3].clamp(0.0, 1.0) * (1.0 - k);
                let keep = 1.0 - c[3] * k;
                for i in 0..4 {
                    p[i] = c[i] * film + p[i] * keep;
                }
            }
        });
    }
}
