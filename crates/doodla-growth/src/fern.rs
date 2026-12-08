//! Botanical and IFS fractals: self-similar fern fronds (spleenwort, maidenhair,
//! tree fern) and recursive Fibonacci Romanesco fractal spirals, rendered with
//! crisp anti-aliased vector geometry, organic curl and natural OKLab gradients.

use doodla_core::color::Oklab;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, hash3, unit_f64};
use doodla_core::{Color, Error, Layer, Result};
use doodla_vector::{Affine, Cap, FillRule, Join, Paint, Point, Polyline, StrokeStyle};
use std::f64::consts::{PI, TAU};

/// Golden angle in radians: `pi * (3 - sqrt(5))`.
const GOLDEN_ANGLE: f64 = 2.399_963_229_728_653_3;

/// Hard polygon cap so extreme parameters cannot exhaust memory.
const MAX_POLYS: usize = 60_000;

/// Supported botanical fractal species.
pub const FERN_KINDS: &[&str] = &["spleenwort", "maidenhair", "tree_fern", "romanesco"];

/// Botanical fractal op.
pub const FERN: OpSpec = OpSpec {
    name: "fern",
    family: "growth",
    kind: OpKind::Material,
    doc: "Draws a self-similar botanical fractal directly onto the layer: spleenwort (Barnsley-style \
          curving frond), maidenhair (delicate radiating fan fronds with scalloped leaflets), tree_fern \
          (broad feathery tripinnate frond), or romanesco (recursive golden-angle Fibonacci spiral of \
          sculpted fractal cones). Rendered with crisp anti-aliased vector geometry, two-tone studio \
          shading and smooth OKLab color gradients from base to sunlit tips.",
    params: &[
        ParamSpec::choice("kind", FERN_KINDS, "spleenwort")
            .doc("Botanical fractal form: spleenwort, maidenhair, tree_fern or romanesco."),
        ParamSpec::new("base", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) anchor: stem base for fronds (default bottom center), or center for romanesco."),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(0.0, 1e6)
            .sweep(160.0, 460.0)
            .doc("Overall length (fronds) or diameter (romanesco) in document units. Default: 84% of the canvas's shorter side."),
        ParamSpec::angle("angle", 0.0)
            .optional()
            .doc("Growth direction (default up for fronds, 0 rotation for romanesco)."),
        ParamSpec::float("curl", 0.32)
            .range(-1.0, 1.0)
            .sweep(-0.8, 0.8)
            .doc("Graceful arch of a frond or spiral twist of a romanesco head, -1..1."),
        ParamSpec::int("depth", 3)
            .range(1.0, 5.0)
            .sweep(1.0, 4.0)
            .doc("Self-similar recursion depth (1..5)."),
        ParamSpec::color("color", "#2d5e2e").doc("Deep mature foliage color near the base or recesses."),
        ParamSpec::color("tip_color", "#9bc94d").doc("Sunlit young foliage color toward frond tips and cone peaks."),
        ParamSpec::color("stem_color", "#1c3318").doc("Stem and rachis color."),
        ParamSpec::float("progress", 1.0)
            .range(0.0, 1.0)
            .sweep(0.15, 1.0)
            .doc("Growth progress from 0 (not started) to 1 (fully unfurled)."),
        ParamSpec::seed("seed"),
    ],
    run: fern_op,
};

/// Perceptual OKLab interpolation between two colors (clamped to display sRGB).
pub(crate) fn lerp_oklab(a: Color, b: Color, t: f64) -> Color {
    let t = t.clamp(0.0, 1.0) as f32;
    let oa = a.to_oklab();
    let ob = b.to_oklab();
    let c = Color::from_oklab(
        Oklab { l: oa.l + (ob.l - oa.l) * t, a: oa.a + (ob.a - oa.a) * t, b: oa.b + (ob.b - oa.b) * t },
        a.a + (b.a - a.a) * t,
    );
    Color::rgba(c.r.clamp(0.0, 1.0), c.g.clamp(0.0, 1.0), c.b.clamp(0.0, 1.0), c.a.clamp(0.0, 1.0))
}

/// Shifts lightness (`dl`) and warmth (`dw`) of a color.
#[inline]
pub(crate) fn shift_tone(c: Color, dl: f64, dw: f64) -> Color {
    let scale = (1.0 + dl).max(0.0);
    let lift = if dl > 0.0 { dl * 0.26 } else { 0.0 };
    Color::rgba(
        (c.r as f64 * scale + lift + dw).clamp(0.0, 1.0) as f32,
        (c.g as f64 * scale + lift + dw * 0.3).clamp(0.0, 1.0) as f32,
        (c.b as f64 * scale + lift - dw * 0.85).clamp(0.0, 1.0) as f32,
        c.a,
    )
}

#[inline]
fn poly(pts: &[[f64; 2]]) -> Polyline {
    Polyline::from_points(pts.iter().map(|p| Point::new(p[0], p[1])).collect(), true)
}

fn circle_poly(c: [f64; 2], r: f64, n: usize) -> Polyline {
    let pts: Vec<Point> = (0..n)
        .map(|k| {
            let a = TAU * k as f64 / n as f64;
            Point::new(c[0] + a.cos() * r, c[1] + a.sin() * r)
        })
        .collect();
    Polyline::from_points(pts, true)
}

/// Batched vector collector so hundreds of leaflets paint in a handful of fast passes.
struct FrondScene {
    buckets: Vec<(Vec<Polyline>, Vec<Polyline>)>,
    stems: Vec<(Polyline, Vec<f64>)>,
    count: usize,
}

impl FrondScene {
    fn new(n_buckets: usize) -> Self {
        Self { buckets: (0..n_buckets).map(|_| (Vec::new(), Vec::new())).collect(), stems: Vec::new(), count: 0 }
    }

    fn full(&self) -> bool {
        self.count >= MAX_POLYS
    }

    fn push_leaf(&mut self, shade_t: f64, lit: Polyline, shaded: Polyline) {
        if self.count >= MAX_POLYS {
            return;
        }
        let n = self.buckets.len();
        let idx = ((shade_t.clamp(0.0, 1.0) * (n - 1) as f64).round() as usize).min(n - 1);
        self.buckets[idx].0.push(lit);
        self.buckets[idx].1.push(shaded);
        self.count += 1;
    }

    fn push_stem(&mut self, pts: Vec<Point>, radii: Vec<f64>) {
        if pts.len() >= 2 && self.stems.len() < MAX_POLYS {
            self.stems.push((Polyline::from_points(pts, false), radii));
        }
    }

    fn paint(self, layer: &mut Layer, base_col: Color, tip_col: Color, stem_col: Color) {
        let style = StrokeStyle { cap: Cap::Round, join: Join::Round, ..Default::default() };
        if !self.stems.is_empty() {
            doodla_vector::stroke_with_radii(layer, &self.stems, &Paint::solid(stem_col), &style, Affine::IDENTITY);
        }
        let n = self.buckets.len().max(1);
        for (i, (lit_polys, shade_polys)) in self.buckets.into_iter().enumerate() {
            if lit_polys.is_empty() && shade_polys.is_empty() {
                continue;
            }
            let u = if n == 1 { 0.5 } else { i as f64 / (n - 1) as f64 };
            let mid = lerp_oklab(base_col, tip_col, u);
            let lit = shift_tone(mid, 0.08, 0.025);
            let shade = shift_tone(mid, -0.17, -0.025);
            if !lit_polys.is_empty() {
                doodla_vector::fill_polylines(
                    layer,
                    &lit_polys,
                    &Paint::solid(lit),
                    Affine::IDENTITY,
                    FillRule::NonZero,
                );
            }
            if !shade_polys.is_empty() {
                doodla_vector::fill_polylines(
                    layer,
                    &shade_polys,
                    &Paint::solid(shade),
                    Affine::IDENTITY,
                    FillRule::NonZero,
                );
            }
        }
    }
}

/// Evaluates a curved frond spine sampled into `steps` points with local tangents.
fn sample_spine(
    base: [f64; 2],
    heading: f64,
    len: f64,
    curl: f64,
    unfurl: f64,
    steps: usize,
) -> Vec<([f64; 2], [f64; 2])> {
    let mut out = Vec::with_capacity(steps + 1);
    let mut p = base;
    let ds = (len * unfurl) / steps.max(1) as f64;
    let mut a = heading;
    out.push((p, [a.cos(), a.sin()]));
    let tip_coil = if unfurl < 0.96 { (1.0 - unfurl).powf(0.85) * 3.8 } else { 0.0 };
    for k in 1..=steps {
        let u = k as f64 / steps as f64;
        // Progressive curvature along the frond plus gentle fiddlehead coil while unfurling.
        let bend_rate = curl * (0.55 + 1.15 * u) / steps as f64;
        let coil_rate = if u > 0.72 && tip_coil > 0.0 {
            let cu = (u - 0.72) / 0.28;
            let dir = if curl >= 0.0 { 1.0 } else { -1.0 };
            dir * tip_coil * cu * cu / steps as f64
        } else {
            0.0
        };
        a += bend_rate + coil_rate;
        let d = [a.cos(), a.sin()];
        p = [p[0] + d[0] * ds, p[1] + d[1] * ds];
        out.push((p, d));
    }
    out
}

/// Interpolates position and unit tangent along a sampled spine at `u in 0..1`.
fn spine_at(spine: &[([f64; 2], [f64; 2])], u: f64) -> ([f64; 2], [f64; 2]) {
    let n = spine.len() - 1;
    let f = u.clamp(0.0, 1.0) * n as f64;
    let i = (f.floor() as usize).min(n - 1);
    let t = f - i as f64;
    let (p0, d0) = spine[i];
    let (p1, d1) = spine[i + 1];
    let pos = [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t];
    let dx = d0[0] + (d1[0] - d0[0]) * t;
    let dy = d0[1] + (d1[1] - d0[1]) * t;
    let m = (dx * dx + dy * dy).sqrt().max(1e-12);
    (pos, [dx / m, dy / m])
}

/// Builds a two-tone shaded ovate-lanceolate leaflet polygon pair `(full_lit, shaded_half)`.
fn leaflet_pair(base: [f64; 2], dir: [f64; 2], len: f64, width_ratio: f64, bend: f64) -> (Polyline, Polyline) {
    let light = [-0.58, -0.81];
    let nx = -dir[1];
    let ny = dir[0];
    let shade_side = if nx * light[0] + ny * light[1] >= 0.0 { -1.0 } else { 1.0 };
    let map = |u: f64, v: f64| {
        let curve = bend * u * u;
        [
            base[0] + dir[0] * (u * len) + nx * ((v + curve) * len),
            base[1] + dir[1] * (u * len) + ny * ((v + curve) * len),
        ]
    };
    let segs = 7usize;
    let mut hp = Vec::with_capacity(segs + 1);
    for k in 0..=segs {
        let s = k as f64 / segs as f64;
        // Asymmetric botanical pinna leaflet: fuller on the forward side, crisp tip.
        let v = width_ratio * (PI * s.powf(0.74)).sin().powf(0.78) * (1.0 - 0.14 * s);
        hp.push([s, v]);
    }
    let mut full = Vec::with_capacity(segs * 2 + 1);
    for &[u, v] in &hp {
        full.push(map(u, v));
    }
    for &[u, v] in hp.iter().rev().skip(1) {
        if v > 1e-6 || u > 1e-6 {
            full.push(map(u, -v));
        }
    }
    let mut shaded = Vec::with_capacity(segs + 5);
    for k in 0..=4 {
        let s = k as f64 / 4.0;
        shaded.push(map(s, 0.0));
    }
    for &[u, v] in hp.iter().rev().skip(1) {
        shaded.push(map(u, shade_side * v));
    }
    (poly(&full), poly(&shaded))
}

/// Recursive spleenwort (Barnsley-like) or tree-fern frond builder.
#[allow(clippy::too_many_arguments)]
fn build_pinnate_frond(
    scene: &mut FrondScene,
    base: [f64; 2],
    heading: f64,
    len: f64,
    curl: f64,
    depth: u32,
    max_depth: u32,
    min_sub: f64,
    tone_lo: f64,
    tone_hi: f64,
    unfurl: f64,
    tree_fern: bool,
    seed: u64,
    branch_id: i64,
) {
    if scene.full() || len <= 0.4 || unfurl <= 1e-4 {
        return;
    }
    let is_root = depth == max_depth;
    let steps = if is_root {
        24
    } else if depth >= 2 {
        10
    } else {
        5
    };
    let spine = sample_spine(base, heading, len, curl, unfurl, steps);

    // Tapering curved rachis.
    let r0 = len
        * if is_root {
            0.012
        } else if depth == 2 {
            0.015
        } else {
            0.018
        };
    let stem_pts: Vec<Point> = spine.iter().map(|(p, _)| Point::new(p[0], p[1])).collect();
    let stem_r: Vec<f64> = (0..=steps)
        .map(|k| {
            let f = k as f64 / steps as f64;
            (r0 * (1.0 - 0.85 * f).powf(0.85)).max(0.15)
        })
        .collect();
    scene.push_stem(stem_pts, stem_r);

    let pairs = if is_root {
        if tree_fern { 15 } else { 14 }
    } else if depth >= 2 {
        if tree_fern { 10 } else { 9 }
    } else if tree_fern {
        6
    } else {
        5
    };
    let start_u = if is_root { if tree_fern { 0.11 } else { 0.16 } } else { 0.06 };
    let span_u = 0.96 - start_u;

    for k in 0..pairs {
        let frac = k as f64 / pairs as f64;
        for (si, side) in [-1.0f64, 1.0].iter().copied().enumerate() {
            // Spleenwort staggers alternating pinnae (Barnsley-style); tree fern pairs them nearly opposite.
            let stagger = if tree_fern { 0.08 * si as f64 } else { 0.42 * si as f64 };
            let u_full = start_u + ((k as f64 + stagger) / pairs as f64) * span_u;
            if u_full >= unfurl * 0.99 || u_full >= 0.985 {
                continue;
            }
            let u_spine = (u_full / unfurl).clamp(0.0, 1.0);
            let (pos, tang) = spine_at(&spine, u_spine);
            let local_heading = tang[1].atan2(tang[0]);
            let h = hash3(seed, branch_id, (k * 2 + si) as i64, depth as i64);
            let jit = |shift: u32| (unit_f64(h.rotate_left(shift)) - 0.5) * 2.0;

            // Natural botanical silhouette envelope along the frond.
            let s = ((u_full - start_u) / span_u).clamp(0.0, 1.0);
            let env = if tree_fern {
                // Broad triangular-lanceolate tree-fern outline with wide sweeping lower pinnae.
                (0.55 + 0.45 * (s * 6.0).min(1.0).powf(0.5)) * (1.0 - s).powf(0.95)
            } else {
                // Classic Barnsley spleenwort: wide base tapering smoothly to a fine pointed spire.
                (0.62 + 0.38 * (s * 7.0).min(1.0).powf(0.55)) * (1.0 - s).powf(1.02)
            };
            let width_scale = if is_root {
                if tree_fern { 0.48 } else { 0.42 }
            } else if depth >= 2 {
                if tree_fern { 0.38 } else { 0.34 }
            } else {
                0.32
            };
            let sub_len = len * width_scale * env * (1.0 + 0.06 * jit(5));
            if sub_len < 0.7 {
                continue;
            }
            // Pinnae spread boldly outward (~82 deg at base, sweeping forward to ~56 deg near apex)
            // so negative space reveals the recursive fractal hierarchy clearly.
            let sweep = if is_root { (1.44 - 0.44 * s) + 0.05 * jit(11) } else { (1.30 - 0.38 * s) + 0.05 * jit(11) };
            let pinna_heading = local_heading + side * sweep;
            // Subtle upward sweep toward the apex (classic Barnsley self-similar curl).
            let sub_curl = -side * (0.14 + 0.14 * (1.0 - s)) + curl * 0.14 + 0.05 * jit(19);
            // Color progresses smoothly from deep mature base to bright sunlit apex & tips.
            let local_tone = tone_lo + (tone_hi - tone_lo) * (0.12 + 0.88 * s);
            let child_hi = (local_tone + (tone_hi - tone_lo) * 0.30).min(1.0);
            let pinna_unfurl = ((unfurl - u_full) / (0.18 * (1.0 - 0.5 * s)).max(0.04)).clamp(0.0, 1.0);

            if depth > 1 && sub_len > min_sub {
                build_pinnate_frond(
                    scene,
                    pos,
                    pinna_heading,
                    sub_len,
                    sub_curl,
                    depth - 1,
                    max_depth,
                    min_sub,
                    local_tone,
                    child_hi,
                    pinna_unfurl,
                    tree_fern,
                    seed,
                    branch_id.wrapping_mul(31).wrapping_add((k * 2 + si + 1) as i64),
                );
            } else {
                let d = [pinna_heading.cos(), pinna_heading.sin()];
                let (lit, sh) = leaflet_pair(pos, d, sub_len * (0.55 + 0.45 * pinna_unfurl), 0.34, sub_curl * 0.12);
                let c_tone = (local_tone + 0.05 * jit(27) + 0.06 * frac).clamp(0.0, 1.0);
                scene.push_leaf(c_tone, lit, sh);
            }
        }
    }

    // Delicate tapering terminal tip leaflet (never oversized at root).
    if unfurl > 0.25 {
        let (tip_p, tip_d) = spine_at(&spine, 0.96);
        let tip_len = if is_root { (len * 0.032).max(1.2) } else { (len * 0.085).max(0.9) };
        let (lit, sh) = leaflet_pair(tip_p, tip_d, tip_len, 0.24, curl * 0.04);
        scene.push_leaf(tone_hi, lit, sh);
    }
}

/// Builds a scalloped fan-shaped (flabellate) maidenhair fern leaflet `(lit, shaded)`.
fn maidenhair_leaflet(base: [f64; 2], dir: [f64; 2], len: f64, fan_angle: f64, seed: u64) -> (Polyline, Polyline) {
    let light = [-0.58, -0.81];
    let base_a = dir[1].atan2(dir[0]);
    let nx = -dir[1];
    let ny = dir[0];
    let shade_side = if nx * light[0] + ny * light[1] >= 0.0 { -1.0 } else { 1.0 };
    let lobes = 3 + ((seed & 1) as usize);
    let arc_steps = lobes * 4;
    let mut full = Vec::with_capacity(arc_steps + 3);
    full.push(base);
    for k in 0..=arc_steps {
        let f = k as f64 / arc_steps as f64;
        let a = base_a + (f - 0.5) * fan_angle;
        // Scalloped outer rim with gentle notches between lobes.
        let lobe_phase = (f * lobes as f64 * PI).sin().abs();
        let r = len * (0.78 + 0.22 * lobe_phase.powf(0.45)) * (0.88 + 0.12 * (f * PI).sin());
        full.push([base[0] + a.cos() * r, base[1] + a.sin() * r]);
    }
    // Shaded half covers one side of the fan wedge.
    let mut shaded = Vec::with_capacity(arc_steps / 2 + 4);
    shaded.push(base);
    let mid_k = arc_steps / 2;
    let range = if shade_side > 0.0 { mid_k..=arc_steps } else { 0..=mid_k };
    for k in range {
        let f = k as f64 / arc_steps as f64;
        let a = base_a + (f - 0.5) * fan_angle;
        let lobe_phase = (f * lobes as f64 * PI).sin().abs();
        let r = len * (0.78 + 0.22 * lobe_phase.powf(0.45)) * (0.88 + 0.12 * (f * PI).sin());
        shaded.push([base[0] + a.cos() * r, base[1] + a.sin() * r]);
    }
    (poly(&full), poly(&shaded))
}

/// Recursive maidenhair fern: dark wiry dichotomous/radiating fan stems with scalloped wedge leaflets.
#[allow(clippy::too_many_arguments)]
fn build_maidenhair(
    scene: &mut FrondScene,
    base: [f64; 2],
    heading: f64,
    size: f64,
    curl: f64,
    depth: u32,
    unfurl: f64,
    seed: u64,
) {
    if unfurl <= 1e-4 {
        return;
    }
    // Main glossy stipe rising from base to the crown fork.
    let stipe_len = size * 0.28 * unfurl.min(1.0);
    let stipe = sample_spine(base, heading, stipe_len, curl * 0.35, 1.0, 10);
    let stipe_r: Vec<f64> =
        (0..stipe.len()).map(|k| size * 0.0085 * (1.0 - 0.28 * k as f64 / (stipe.len() - 1) as f64)).collect();
    scene.push_stem(stipe.iter().map(|(p, _)| Point::new(p[0], p[1])).collect(), stipe_r);

    let (fork_p, fork_d) = *stipe.last().unwrap();
    let fork_a = fork_d[1].atan2(fork_d[0]);

    // Radiating fan of arching primary pinnae (more rays with greater depth).
    let rays = (5 + depth as usize * 2).min(11);
    let spread = 1.85;
    for r_idx in 0..rays {
        let frac = if rays == 1 { 0.5 } else { r_idx as f64 / (rays - 1) as f64 };
        let sym = (frac - 0.5) * 2.0; // -1..1
        let h = hash2(seed, r_idx as i64, 41);
        let jit = |s: u32| (unit_f64(h.rotate_left(s)) - 0.5) * 2.0;
        let ray_angle = fork_a + sym * (spread * 0.5) + 0.06 * jit(3);
        // Center rays reach tallest; outer rays arch gracefully sideways.
        let ray_len = size * (0.74 - 0.20 * sym * sym) * (0.94 + 0.12 * jit(9));
        let ray_curl = sym * (0.58 + 0.35 * curl.abs()) + curl * 0.35;
        let ray_unfurl = ((unfurl - 0.12) / 0.88).clamp(0.0, 1.0);
        if ray_unfurl <= 0.0 {
            continue;
        }
        build_maidenhair_branch(
            scene,
            fork_p,
            ray_angle,
            ray_len,
            ray_curl,
            depth.saturating_sub(1).max(1),
            size * 0.0055,
            0.05 + 0.25 * (1.0 - sym.abs()),
            0.96,
            ray_unfurl,
            seed,
            (r_idx + 1) as i64,
        );
    }
}

#[allow(clippy::too_many_arguments)]
fn build_maidenhair_branch(
    scene: &mut FrondScene,
    base: [f64; 2],
    heading: f64,
    len: f64,
    curl: f64,
    depth: u32,
    stem_r0: f64,
    tone_lo: f64,
    tone_hi: f64,
    unfurl: f64,
    seed: u64,
    id: i64,
) {
    if scene.full() || len < 2.0 || unfurl <= 1e-4 {
        return;
    }
    let steps = if depth >= 2 { 14 } else { 8 };
    let spine = sample_spine(base, heading, len, curl, unfurl, steps);
    let sr: Vec<f64> = (0..=steps).map(|k| (stem_r0 * (1.0 - 0.72 * k as f64 / steps as f64)).max(0.25)).collect();
    scene.push_stem(spine.iter().map(|(p, _)| Point::new(p[0], p[1])).collect(), sr);

    let count = if depth >= 2 { 10 } else { 7 };
    for k in 0..count {
        let s = (k as f64 + 0.7) / (count as f64 + 0.4);
        if s >= unfurl * 0.98 {
            continue;
        }
        let u_spine = (s / unfurl).clamp(0.0, 1.0);
        let (pos, tang) = spine_at(&spine, u_spine);
        let la = tang[1].atan2(tang[0]);
        for (si, side) in [-1.0f64, 1.0].iter().copied().enumerate() {
            let h = hash3(seed, id, (k * 2 + si) as i64, depth as i64);
            let jit = |sh: u32| (unit_f64(h.rotate_left(sh)) - 0.5) * 2.0;
            let env = (0.42 + 0.58 * (s * 3.0).min(1.0)) * (1.0 - 0.58 * s);
            let tone = (tone_lo + (tone_hi - tone_lo) * s + 0.07 * jit(17)).clamp(0.0, 1.0);

            if depth >= 3 && k >= 1 && k < count - 2 && (k + si) % 2 == 0 {
                // Recursive dichotomous sub-frond branch!
                let sub_len = len * 0.34 * env;
                let sub_a = la + side * (0.78 - 0.22 * s) + 0.08 * jit(5);
                build_maidenhair_branch(
                    scene,
                    pos,
                    sub_a,
                    sub_len,
                    curl * 0.4 - side * 0.25,
                    depth - 1,
                    stem_r0 * 0.65,
                    tone,
                    (tone + 0.25).min(1.0),
                    ((unfurl - s) / 0.25).clamp(0.0, 1.0),
                    seed,
                    id.wrapping_mul(37).wrapping_add((k * 2 + si + 1) as i64),
                );
            } else {
                // Fine dark petiolule + scalloped fan leaflet.
                let leaf_len = len * 0.145 * env * (0.9 + 0.2 * jit(11));
                let pet_a = la + side * (0.92 - 0.30 * s) + 0.14 * jit(7);
                let pet_len = leaf_len * 0.42;
                let lbase = [pos[0] + pet_a.cos() * pet_len, pos[1] + pet_a.sin() * pet_len];
                scene.push_stem(
                    vec![Point::new(pos[0], pos[1]), Point::new(lbase[0], lbase[1])],
                    vec![(stem_r0 * 0.45).max(0.2), (stem_r0 * 0.35).max(0.18)],
                );
                let (lit, sh) =
                    maidenhair_leaflet(lbase, [pet_a.cos(), pet_a.sin()], leaf_len, 1.25 + 0.2 * jit(23), h);
                scene.push_leaf(tone, lit, sh);
            }
        }
    }
    // Terminal fan leaflet at branch tip.
    if unfurl > 0.2 {
        let (tp, td) = spine_at(&spine, 0.98);
        let (lit, sh) = maidenhair_leaflet(tp, td, len * 0.095, 1.15, hash2(seed, id, 99));
        scene.push_leaf(tone_hi, lit, sh);
    }
}

/// Sculpted faceted Romanesco bud (pointed teardrop diamond with sunlit & shadowed facets).
fn romanesco_bud(c: [f64; 2], angle: f64, r: f64) -> (Polyline, Polyline) {
    let light = [-0.58, -0.81];
    let d = [angle.cos(), angle.sin()];
    let n = [-d[1], d[0]];
    let shade_side = if n[0] * light[0] + n[1] * light[1] >= 0.0 { -1.0 } else { 1.0 };

    // Rounded hexagonal/teardrop conelet pointing outward along `d`.
    let pts: [[f64; 2]; 8] = [
        [c[0] - d[0] * r * 0.82, c[1] - d[1] * r * 0.82],
        [c[0] - d[0] * r * 0.42 + n[0] * r * 0.72, c[1] - d[1] * r * 0.42 + n[1] * r * 0.72],
        [c[0] + d[0] * r * 0.28 + n[0] * r * 0.80, c[1] + d[1] * r * 0.28 + n[1] * r * 0.80],
        [c[0] + d[0] * r * 0.88 + n[0] * r * 0.36, c[1] + d[1] * r * 0.88 + n[1] * r * 0.36],
        [c[0] + d[0] * r * 1.14, c[1] + d[1] * r * 1.14],
        [c[0] + d[0] * r * 0.88 - n[0] * r * 0.36, c[1] + d[1] * r * 0.88 - n[1] * r * 0.36],
        [c[0] + d[0] * r * 0.28 - n[0] * r * 0.80, c[1] + d[1] * r * 0.28 - n[1] * r * 0.80],
        [c[0] - d[0] * r * 0.42 - n[0] * r * 0.72, c[1] - d[1] * r * 0.42 - n[1] * r * 0.72],
    ];
    let shaded: [[f64; 2]; 5] = if shade_side > 0.0 {
        [pts[0], pts[1], pts[2], pts[3], pts[4]]
    } else {
        [pts[0], pts[4], pts[5], pts[6], pts[7]]
    };
    (poly(&pts), poly(&shaded))
}

/// Renders a recursive Fibonacci Romanesco fractal spiral with bold, clearly-bounded
/// sculptural pyramid florets arranged in logarithmic golden-angle parastichies.
#[allow(clippy::too_many_arguments)]
fn draw_romanesco_cone(
    layer: &mut Layer,
    center: [f64; 2],
    radius: f64,
    rot: f64,
    curl: f64,
    depth: u32,
    max_depth: u32,
    min_r: f64,
    elev_lo: f64,
    elev_hi: f64,
    t: f64,
    base_col: Color,
    tip_col: Color,
    stem_col: Color,
    seed: u64,
    node_id: i64,
    budget: &mut usize,
) {
    if *budget >= MAX_POLYS || radius < min_r || t <= 1e-4 {
        return;
    }
    let light = [-0.58, -0.81];

    // Deep shadowed base skirt under every cone so neighboring fractal pyramids read with dramatic 3D separation.
    let ao_col = lerp_oklab(stem_col, shift_tone(base_col, -0.34, -0.02), 0.35);
    let sides = (radius * 0.75).clamp(12.0, 48.0) as usize;
    let skirt = circle_poly(center, radius * 1.03, sides);
    doodla_vector::fill_polylines(layer, &[skirt], &Paint::solid(ao_col), Affine::IDENTITY, FillRule::NonZero);
    *budget += 1;

    // Logarithmic Fibonacci packing: fewer, bolder cones at each level make the 8/13/21 spiral arms unmistakable!
    let total = match depth {
        d if d == max_depth => 34usize,
        2 => 18usize,
        _ => 13usize,
    };
    let visible = ((total as f64 * t).ceil() as usize).min(total);
    if visible == 0 {
        return;
    }

    if depth <= 1 || radius < min_r * 2.8 {
        // Terminal miniature turret: tight spiral of crisp sculpted triangular/diamond scales rising to a point.
        for k in (1..=visible).rev() {
            if *budget >= MAX_POLYS {
                break;
            }
            let f = k as f64 / total as f64;
            let r_pos = radius * 0.74 * f.powf(0.66);
            let theta = rot + k as f64 * GOLDEN_ANGLE + curl * 0.85 * f;
            let pos = [center[0] + theta.cos() * r_pos, center[1] + theta.sin() * r_pos];
            let bud_r = radius * (0.16 + 0.22 * f.powf(0.55));
            let cone_elev = 1.0 - f.powf(0.68);
            let nl = (theta.cos() * light[0] + theta.sin() * light[1]) * 0.16;
            let tone = (elev_lo + (elev_hi - elev_lo) * cone_elev + nl).clamp(0.0, 1.0);
            let c = lerp_oklab(base_col, tip_col, tone);
            let (l, s) = romanesco_bud(pos, theta, bud_r);
            doodla_vector::fill_polylines(
                layer,
                &[l],
                &Paint::solid(shift_tone(c, 0.11, 0.025)),
                Affine::IDENTITY,
                FillRule::NonZero,
            );
            doodla_vector::fill_polylines(
                layer,
                &[s],
                &Paint::solid(shift_tone(c, -0.26, -0.02)),
                Affine::IDENTITY,
                FillRule::NonZero,
            );
            *budget += 1;
        }
    } else {
        // Draw outer/larger florets first, spiraling inward toward the central fractal spire.
        for k in (1..=visible).rev() {
            if *budget >= MAX_POLYS {
                break;
            }
            let f = k as f64 / total as f64;
            // Geometric progression of radius & size creates unmistakable logarithmic Fibonacci spiral arms!
            let r_pos = radius * 0.78 * f.powf(0.72);
            let theta = rot + k as f64 * GOLDEN_ANGLE + curl * 1.45 * f;
            let pos = [center[0] + theta.cos() * r_pos, center[1] + theta.sin() * r_pos];
            let h = hash2(seed, node_id, k as i64);
            let jit = (unit_f64(h) - 0.5) * 0.05;
            let child_r = radius * (0.095 + 0.245 * f.powf(0.62)) * (1.0 + jit);
            let cone_elev = 1.0 - f.powf(0.65);
            let nl = (theta.cos() * light[0] + theta.sin() * light[1]) * 0.14;
            // Each individual cone has its own full contrast range (deep base -> bright peak)
            // so every single spiral turret pops in 3D relief!
            let child_lo = (0.05 + 0.25 * cone_elev + nl * 0.4).clamp(0.0, 0.45);
            let child_hi = (0.68 + 0.32 * cone_elev + nl * 0.6).clamp(0.55, 1.0);
            let child_t =
                if depth == max_depth { ((t * total as f64 - (k as f64 - 1.0)) / 3.0).clamp(0.35, 1.0) } else { 1.0 };

            if child_r > min_r * 2.0 {
                draw_romanesco_cone(
                    layer,
                    pos,
                    child_r,
                    theta + 0.35,
                    curl * 0.8,
                    depth - 1,
                    max_depth,
                    min_r,
                    child_lo,
                    child_hi,
                    child_t,
                    base_col,
                    tip_col,
                    stem_col,
                    seed,
                    node_id.wrapping_mul(67).wrapping_add(k as i64),
                    budget,
                );
            } else {
                let (l, s) = romanesco_bud(pos, theta, child_r * 0.95);
                let c = lerp_oklab(base_col, tip_col, child_hi);
                doodla_vector::fill_polylines(
                    layer,
                    &[l],
                    &Paint::solid(shift_tone(c, 0.11, 0.025)),
                    Affine::IDENTITY,
                    FillRule::NonZero,
                );
                doodla_vector::fill_polylines(
                    layer,
                    &[s],
                    &Paint::solid(shift_tone(c, -0.26, -0.02)),
                    Affine::IDENTITY,
                    FillRule::NonZero,
                );
                *budget += 1;
            }
        }
    }

    // Crisp miniature 5-bud rosette crowning the cone apex (no giant yellow dot!).
    let cap_r = (radius * 0.048).max(0.75);
    let peak = shift_tone(lerp_oklab(base_col, tip_col, elev_hi), 0.14, 0.02);
    let peak_sh = shift_tone(lerp_oklab(base_col, tip_col, elev_hi), -0.18, -0.02);
    for k in 0..5 {
        let a = rot + TAU * k as f64 / 5.0;
        let p = [center[0] + a.cos() * cap_r * 0.55, center[1] + a.sin() * cap_r * 0.55];
        let (l, s) = romanesco_bud(p, a, cap_r * 0.72);
        doodla_vector::fill_polylines(layer, &[l], &Paint::solid(peak), Affine::IDENTITY, FillRule::NonZero);
        doodla_vector::fill_polylines(layer, &[s], &Paint::solid(peak_sh), Affine::IDENTITY, FillRule::NonZero);
    }
    *budget += 1;
}

fn fern_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = ctx.canvas;
    let short = e.w.min(e.h);
    let kind = p.s("kind").to_string();
    let size = if p.is_set("size") { p.f("size") } else { short * 0.84 };
    if size <= 0.0 {
        return Err(Error::value("fern: size must be positive"));
    }
    let t = p.f("progress").clamp(0.0, 1.0);
    if t <= 0.0 {
        return Ok(Value::None);
    }
    let curl = p.f("curl");
    let depth = p.i("depth").clamp(1, 5) as u32;
    let base_col = p.color("color");
    let tip_col = p.color("tip_color");
    let stem_col = p.color("stem_color");
    let seed = p.seed("seed");

    let base = if p.is_set("base") {
        crate::region::point(p.get("base"), "fern: base")?
    } else if kind == "romanesco" {
        [e.x + e.w * 0.5, e.y + e.h * 0.5]
    } else if kind == "maidenhair" {
        [e.x + e.w * 0.5, e.y + e.h * 0.93]
    } else {
        // Offset slightly opposite the curl so an arching frond stays beautifully centered.
        [e.x + e.w * (0.5 - curl * 0.14), e.y + e.h * 0.94]
    };

    let angle = if p.is_set("angle") {
        p.angle("angle")
    } else if kind == "romanesco" {
        0.0
    } else {
        -PI / 2.0 - curl * 0.22
    };

    let layer = ctx.layer()?;

    match kind.as_str() {
        "romanesco" => {
            let mut budget = 0usize;
            let min_r = (size * 0.008).max(1.2);
            draw_romanesco_cone(
                layer,
                base,
                size * 0.48,
                angle,
                curl,
                depth.min(4),
                depth.min(4),
                min_r,
                0.08,
                1.0,
                t,
                base_col,
                tip_col,
                stem_col,
                seed,
                1,
                &mut budget,
            );
        }
        "maidenhair" => {
            let mut scene = FrondScene::new(14);
            build_maidenhair(&mut scene, base, angle, size, curl, depth, t, seed);
            scene.paint(layer, base_col, tip_col, stem_col);
        }
        "tree_fern" => {
            let mut scene = FrondScene::new(16);
            let min_sub = (size * 0.014).max(2.2);
            build_pinnate_frond(&mut scene, base, angle, size, curl, depth, depth, min_sub, 0.0, 1.0, t, true, seed, 1);
            scene.paint(layer, base_col, tip_col, stem_col);
        }
        _ => {
            let mut scene = FrondScene::new(16);
            let min_sub = (size * 0.015).max(2.2);
            build_pinnate_frond(
                &mut scene, base, angle, size, curl, depth, depth, min_sub, 0.0, 1.0, t, false, seed, 1,
            );
            scene.paint(layer, base_col, tip_col, stem_col);
        }
    }

    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Registry, Target};

    #[test]
    fn all_fern_kinds_render_cleanly() {
        let mut reg = Registry::new();
        reg.add(FERN);
        for kind in FERN_KINDS {
            let mut layer = Layer::new(128, 128, 1.0);
            let args = vec![("kind".to_string(), Value::Str((*kind).to_string()))];
            reg.call("fern", Target::Layer(&mut layer), args, Env::default()).unwrap();
            let alpha_sum: f32 = layer.data.chunks_exact(4).map(|p| p[3]).sum();
            assert!(alpha_sum > 200.0, "fern kind '{kind}' drew too little: {alpha_sum}");
        }
    }
}
