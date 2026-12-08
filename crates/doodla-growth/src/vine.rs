//! Vines along a path and forked lightning: two branching structures grown step by
//! step rather than by colonization.

use crate::colonize::{SMOOTH, T, canvas};
use crate::region::point;
use crate::tree::{ROOT, Tree, Widths, lines_value};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value, check_count_f64};
use doodla_core::rng::{Rng, hash2, unit_f64};
use doodla_core::{Error, Rect, Result};

/// Most points [`resample`] makes.
pub const MAX_SAMPLES: usize = 1_000_000;

/// Resamples a polyline at even spacing `step`; returns points and their arc lengths.
/// `op` names the caller in the error for a step that is not positive or that would
/// make more than [`MAX_SAMPLES`] points.
pub fn resample(path: &[[f64; 2]], step: f64, closed: bool, op: &str) -> Result<Vec<([f64; 2], f64)>> {
    let mut pts: Vec<[f64; 2]> = path.to_vec();
    if closed && pts.len() > 2 {
        pts.push(pts[0]);
    }
    let mut out = Vec::new();
    if pts.len() < 2 {
        return Ok(out);
    }
    if !(step.is_finite() && step > 0.0) {
        return Err(Error::value(format!("{op}: the spacing along the path must be positive, got {step}")));
    }
    let length: f64 = pts.windows(2).map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt()).sum();
    let n = check_count_f64(op, "points along the path (length / spacing)", length / step + 1.0, MAX_SAMPLES)?;
    out.reserve(n + 1);
    let mut s = 0.0;
    let mut next = 0.0;
    for w in pts.windows(2) {
        let (a, b) = (w[0], w[1]);
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        while next <= s + len {
            let u = if len > 0.0 { (next - s) / len } else { 0.0 };
            out.push(([a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u], next));
            next += step;
        }
        s += len;
    }
    Ok(out)
}

fn unit(v: [f64; 2]) -> [f64; 2] {
    let m = (v[0] * v[0] + v[1] * v[1]).sqrt().max(1e-12);
    [v[0] / m, v[1] / m]
}

fn rot(v: [f64; 2], a: f64) -> [f64; 2] {
    let (s, c) = a.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

/// Grows a curling shoot from `from`: `n` steps of `step`, turning by `curl` per step
/// (more toward the tip), optional gentle gravity `droop`, and tapering to a point when `taper` is set.
fn shoot(
    t: &mut Tree,
    from: u32,
    dir: [f64; 2],
    n: usize,
    step: f64,
    curl: f64,
    droop: f64,
    birth: f32,
    base_weight: f32,
    taper: bool,
) -> u32 {
    let mut at = from;
    let mut d = dir;
    for k in 0..n {
        let f = k as f64 / n.max(1) as f64;
        d = rot(d, curl * (0.4 + 1.6 * f * f));
        if droop.abs() > 1e-6 {
            d = unit([d[0], d[1] + droop * (0.3 + 0.7 * f)]);
        }
        let p = t.nodes[at as usize].p;
        at = t.push([p[0] + d[0] * step, p[1] + d[1] * step], at, birth + 0.01 * k as f32);
        t.nodes[at as usize].weight = if taper {
            ((1.0 - (k + 1) as f32 / n as f32).max(0.0) * 0.65 * base_weight).max(0.0)
        } else {
            // Subtle organic taper along stalks while preserving a full tip for lush leaves.
            base_weight * (1.06 - 0.08 * f as f32)
        };
    }
    at
}

/// Most nodes in one vine, wreath or garland.
const MAX_VINE_NODES: usize = 2_000_000;

/// Configuration for growing one organic vine strand along a path.
struct StrandOpts {
    /// The op, for errors.
    op: &'static str,
    closed: bool,
    spacing: f64,
    wave: f64,
    phase: f64,
    tendrils: f64,
    shoots: f64,
    droop: f64,
    /// Taper at the ends: `0.0` even (closed loop), `1.0` tapers along open stem, `2.0` fullest at mid-swag.
    taper_mode: u8,
    weight_scale: f32,
    seed: u64,
}

/// Grows one wavy, tapering vine strand with alternating leaf stalks, side shoots and
/// curling tendrils into `t`.
fn grow_vine_strand(t: &mut Tree, path: &[[f64; 2]], opts: &StrandOpts) -> Result<()> {
    let step = (opts.spacing / 6.0).max(0.5);
    let samples = resample(path, step, opts.closed, opts.op)?;
    let n = samples.len();
    if n < 2 {
        return Err(Error::value(format!("{}: path is too short", opts.op)));
    }
    // Side shoots add up to about 30 nodes each, one every `every` samples.
    let every = (opts.spacing / step).round().max(2.0) as usize;
    let budget = MAX_VINE_NODES.saturating_sub(t.nodes.len());
    check_count_f64(opts.op, "vine nodes", n as f64 * (1.0 + 30.0 / every as f64), budget)?;
    let length = samples[n - 1].1.max(1e-9);
    // Lock harmonic wave counts to integers when closed so loops join with zero seam kink.
    let tau = std::f64::consts::TAU;
    let raw_cycles = (length / (opts.spacing * 4.0)).max(1.0);
    let cycles1 = if opts.closed { raw_cycles.round().max(1.0) } else { raw_cycles };
    let cycles2 = if opts.closed { (raw_cycles * 0.31).round().max(1.0) } else { raw_cycles * 0.29 };
    let w_cycles = if opts.closed { (raw_cycles * 0.55).round().max(1.0) } else { raw_cycles * 0.53 };
    let p1 = opts.phase + (opts.seed as f64 * 0.37).rem_euclid(tau);
    let p2 = opts.phase * 1.7 + (opts.seed as f64 * 0.71).rem_euclid(tau);

    let mut stem: Vec<u32> = Vec::with_capacity(n);
    for (k, &(q, s)) in samples.iter().enumerate() {
        let a = if opts.closed && k == 0 { samples[n - 2].0 } else { samples[k.saturating_sub(1)].0 };
        let b = if opts.closed && k + 1 == n { samples[1].0 } else { samples[(k + 1).min(n - 1)].0 };
        let d = unit([b[0] - a[0], b[1] - a[1]]);
        let nrm = [-d[1], d[0]];
        let u = s / length;
        // Two-harmonic wave with gently breathing amplitude for a hand-grown stem curve.
        let amp = opts.wave * (0.72 + 0.28 * (tau * cycles2 * u + p2).sin());
        let off = amp * (0.78 * (tau * cycles1 * u + p1).sin() + 0.22 * (tau * (cycles1 * 2.0) * u + p2).sin());
        let pt = [q[0] + nrm[0] * off, q[1] + nrm[1] * off];
        let parent = stem.last().copied().unwrap_or(ROOT);
        let id = t.push(pt, parent, u as f32);
        // Subtle organic thickness variation + natural end taper.
        let rib_var = 1.0 + 0.12 * (tau * w_cycles * u + p1).sin() + 0.06 * (tau * cycles1 * 1.5 * u + p2).cos();
        let taper = match opts.taper_mode {
            1 => 1.0 - 0.52 * u.powf(1.35),
            2 => 0.52 + 0.48 * (std::f64::consts::PI * u).sin().powf(0.65),
            _ => 0.92 + 0.08 * (tau * cycles2 * u + p1).cos(),
        };
        t.nodes[id as usize].weight = (opts.weight_scale as f64 * rib_var * taper).max(0.25) as f32;
        stem.push(id);
    }

    // Side shoots, alternating sides, with subtle node swell and organic stalk curvature.
    let mut side = if opts.seed & 1 == 0 { 1.0 } else { -1.0 };
    let mut k = every / 2;
    while k + 1 < n {
        let id = stem[k];
        // Slight botanical node thickening where stalks and side shoots emerge.
        t.nodes[id as usize].weight *= 1.08;
        let a = t.nodes[stem[k - 1] as usize].p;
        let b = t.nodes[stem[k + 1] as usize].p;
        let d = unit([b[0] - a[0], b[1] - a[1]]);
        let birth = t.nodes[id as usize].birth;
        let node_w = t.nodes[id as usize].weight;
        let h = hash2(opts.seed, k as i64, 5);
        let roll = unit_f64(h);
        let jitter = (unit_f64(h.rotate_left(19)) - 0.5) * 0.45;
        let size_var = (0.78 + 0.42 * unit_f64(h.rotate_left(47))) as f32;

        if roll < opts.tendrils {
            let dir = rot(d, side * (0.88 + jitter));
            let len = (8.0 + 7.0 * unit_f64(h.rotate_left(31))) as usize;
            shoot(t, id, dir, len, step * 0.9, side * 0.42, opts.droop * 0.25, birth, node_w, true);
        } else if roll < opts.tendrils + opts.shoots {
            // A leafy side branch: gracefully curving shoot with alternating leaf stalks.
            let dir = rot(d, side * (0.68 + jitter));
            let len = 9 + (unit_f64(h.rotate_left(37)) * 9.0) as usize;
            let mut at = id;
            let mut dd = dir;
            let curve_rate = -side * (0.045 + 0.04 * unit_f64(h.rotate_left(53)));
            for j in 0..len {
                let jf = j as f64 / len.max(1) as f64;
                dd = rot(dd, curve_rate);
                if opts.droop.abs() > 1e-6 {
                    dd = unit([dd[0], dd[1] + opts.droop * (0.08 + 0.14 * jf)]);
                }
                let q = t.nodes[at as usize].p;
                at = t.push([q[0] + dd[0] * step, q[1] + dd[1] * step], at, (birth + 0.004 * j as f32).min(1.0));
                t.nodes[at as usize].weight = node_w * (0.72 - 0.32 * jf as f32).max(0.32);
                if j % 3 == 2 && j + 1 < len {
                    let s2 = if (j / 3) % 2 == 0 { 1.0 } else { -1.0 };
                    let stalk_w = t.nodes[at as usize].weight * (0.85 + 0.25 * (1.0 - jf) as f32);
                    shoot(
                        t,
                        at,
                        rot(dd, s2 * (0.82 + 0.15 * jitter)),
                        2,
                        step * 0.85,
                        s2 * 0.14,
                        opts.droop * 0.2,
                        (birth + 0.004 * j as f32).min(1.0),
                        stalk_w,
                        false,
                    );
                }
            }
        } else {
            // A curving leaf stalk with natural variation in length and tip thickness.
            let dir = rot(d, side * (0.78 + jitter));
            let stalk_steps = if unit_f64(h.rotate_left(41)) < 0.35 { 3 } else { 2 };
            shoot(
                t,
                id,
                dir,
                stalk_steps,
                step * (0.82 + 0.3 * unit_f64(h.rotate_left(23))),
                side * (0.12 + 0.10 * unit_f64(h.rotate_left(29))),
                opts.droop * 0.25,
                birth,
                node_w * size_var,
                false,
            );
        }
        side = -side;
        k += every;
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// vine

/// Vine.
pub const VINE: OpSpec = OpSpec {
    name: "vine",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A climbing vine along a path: a wavy, organically tapering stem with alternating leaf stalks, side \
          shoots and curling tendrils, for botanical borders and frames. Draw with draw_branches(leaves=...): \
          tendrils end in a point and carry no leaves. Returns tapered lines, a list of (n, 3) arrays of x, y \
          and width. Example: `p.draw_branches(dd.vine(), leaves=0.9, blossoms=0.15)` is a vine border around \
          the page.",
    params: &[
        ParamSpec::new("path", ParamKind::Any, DefaultValue::None)
            .doc("(n, 2) points or a Path to grow along. Default: a frame just inside the canvas edge."),
        ParamSpec::bool("closed", false).doc("Treat the path as a closed loop (frames)."),
        ParamSpec::length("spacing", 0.0)
            .optional()
            .range(1e-3, 1e6)
            .doc("Distance between leaf stalks along the stem. Default: 1/40 of the path length, at least 12."),
        ParamSpec::length("wave", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("How far the stem waves off the path. Default: 0.4 x spacing."),
        ParamSpec::float("tendrils", 0.25)
            .range(0.0, 1.0)
            .sweep(0.0, 0.8)
            .doc("Share of side shoots that are curling tendrils."),
        ParamSpec::float("shoots", 0.15)
            .range(0.0, 1.0)
            .sweep(0.0, 0.6)
            .doc("Share of side shoots that are leafy branches."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Stem width. Default: spacing / 6."),
        T,
        SMOOTH,
        ParamSpec::seed("seed"),
    ],
    run: vine_op,
};

fn vine_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (paths, closed): (Vec<Vec<[f64; 2]>>, bool) = if p.is_set("path") {
        let lines = crate::draw::parse_wlines(p.get("path"), 0.0, "vine: path")
            .map_err(|_| Error::type_("vine: path expects (n, 2) points, a Path, or a list of them"))?;
        (lines.into_iter().map(|l| l.iter().map(|q| [q[0], q[1]]).collect()).collect(), p.b("closed"))
    } else {
        let e = canvas(ctx, "vine")?;
        let m = e.w.min(e.h) * 0.08;
        let r = Rect::new(e.x + m, e.y + m, e.w - 2.0 * m, e.h - 2.0 * m);
        (vec![vec![[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]]], true)
    };
    let paths: Vec<Vec<[f64; 2]>> = paths.into_iter().filter(|l| l.len() >= 2).collect();
    if paths.is_empty() {
        return Err(Error::value("vine: path needs at least 2 points"));
    }
    let length = |path: &[[f64; 2]]| -> f64 {
        path.windows(2).map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt()).sum()
    };
    let total: f64 = paths.iter().map(|l| length(l)).sum();
    let spacing = if p.is_set("spacing") { p.f("spacing") } else { (total / 40.0).max(12.0) };
    let wave = if p.is_set("wave") { p.f("wave") } else { spacing * 0.4 };
    let seed = p.seed("seed");
    let mut t = Tree::default();
    for (k, path) in paths.iter().enumerate() {
        grow_vine_strand(
            &mut t,
            path,
            &StrandOpts {
                op: "vine",
                closed,
                spacing,
                wave,
                phase: 0.0,
                tendrils: p.f("tendrils"),
                shoots: p.f("shoots"),
                droop: 0.0,
                taper_mode: if closed { 0 } else { 1 },
                weight_scale: 1.0,
                seed: if k == 0 { seed } else { seed ^ 0x2545_f491_4f6c_dd1d_u64.wrapping_mul(k as u64) },
            },
        )?;
    }
    let root = if p.is_set("width") { p.f("width") } else { spacing / 6.0 };
    let w = Widths { root, tip: root * 0.35, exponent: 6.0 };
    lines_value(&t.lines(p.f("progress"), w, p.i("smooth") as u32, 0)?, "vine")
}

// ---------------------------------------------------------------------------
// wreath

/// Botanical wreath built from interwoven climbing vines.
pub const WREATH: OpSpec = OpSpec {
    name: "wreath",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A botanical wreath of interwoven climbing vines around a circle or oval, built on the same vine \
          growth with alternating leaf stalks, shoots and tendrils. Draw with draw_branches(leaves=..., \
          leaf_shape='olive'|'eucalyptus'|'ivy'|'fern', blossoms=..., blossom_shape='rose'|'daisy'|'berry'). \
          Returns tapered lines, a list of (n, 3) arrays of x, y and width. Example: \
          `title = p.text_field('Ada & Lin', 500, 520, font_size=90, align='center'); \
          p.draw_branches(dd.wreath(around=title), leaves=0.9, leaf_shape='olive')` frames the title.",
    params: &[
        ParamSpec::new("center", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) of the wreath's center. Default: the middle of the canvas."),
        ParamSpec::new("around", ParamKind::Any, DefaultValue::None).doc(
            "Something to frame: a Layer (its ink), a Field such as text_field() (above 0.5), a polygon, or an \
             (x, y, w, h) rectangle. Sets the center, radius and aspect so the wreath encircles it.",
        ),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Wreath radius. Default: 36% of the canvas's shorter side."),
        ParamSpec::float("aspect", 1.0)
            .optional()
            .range(0.4, 2.5)
            .sweep(0.7, 1.4)
            .doc("Horizontal to vertical ratio (1 a circle, >1 a wider oval). Default: 1, or to fit around."),
        ParamSpec::int("strands", 2)
            .range(1.0, 5.0)
            .sweep(1.0, 4.0)
            .doc("Number of interwoven vine strands braided around the ring."),
        ParamSpec::length("spacing", 0.0)
            .optional()
            .range(1e-3, 1e6)
            .doc("Distance between leaf stalks along each strand. Default: circumference / 38."),
        ParamSpec::length("wave", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("How far each strand braids off the ring. Default: 0.45 x spacing."),
        ParamSpec::float("tendrils", 0.22)
            .range(0.0, 1.0)
            .sweep(0.0, 0.7)
            .doc("Share of side shoots that are curling tendrils."),
        ParamSpec::float("shoots", 0.25)
            .range(0.0, 1.0)
            .sweep(0.0, 0.6)
            .doc("Share of side shoots that are leafy branches."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Stem width. Default: spacing / 5.5."),
        T,
        SMOOTH,
        ParamSpec::seed("seed"),
    ],
    run: wreath_op,
};

/// The center, radius and aspect of a wreath that encircles `r` with room for leaves.
fn encircle(r: Rect) -> ([f64; 2], f64, f64) {
    let pad = 0.1 * r.w.max(r.h);
    // The ellipse through the rectangle's corners has half-axes sqrt(2) times its halves.
    let (rx, ry) = (r.w * 0.5 * std::f64::consts::SQRT_2 + pad, r.h * 0.5 * std::f64::consts::SQRT_2 + pad);
    let aspect = (rx / ry.max(1e-9)).clamp(0.4, 2.5);
    let radius = (rx / aspect.sqrt()).max(ry * aspect.sqrt());
    ([r.x + r.w * 0.5, r.y + r.h * 0.5], radius, aspect)
}

fn wreath_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "wreath")?;
    let around = if p.is_set("around") {
        let v = p.get("around");
        let rect = match doodla_fields::util::parse_numbers(v, "wreath: around") {
            Ok(n) if n.len() == 4 && !matches!(v, Value::Field(_) | Value::Layer(_)) => {
                Some(Rect::new(n[0].min(n[0] + n[2]), n[1].min(n[1] + n[3]), n[2].abs(), n[3].abs()))
            }
            _ => None,
        };
        let rect = match rect {
            Some(r) => r,
            None => crate::region::Region::from_value(v, "wreath: around")?
                .and_then(|r| r.ink_bounds())
                .ok_or_else(|| Error::value("wreath: around has nothing in it to frame"))?,
        };
        Some(encircle(rect))
    } else {
        None
    };
    let center = if p.is_set("center") {
        point(p.get("center"), "wreath: center")?
    } else if let Some((c, _, _)) = around {
        c
    } else {
        [e.x + e.w * 0.5, e.y + e.h * 0.5]
    };
    let radius = if p.is_set("radius") {
        p.f("radius")
    } else if let Some((_, r, _)) = around {
        r
    } else {
        e.w.min(e.h) * 0.36
    };
    if !(radius > 0.0) {
        return Err(Error::value("wreath: radius must be positive"));
    }
    let aspect = match around {
        _ if p.is_set("aspect") => p.f("aspect"),
        Some((_, _, a)) => a,
        None => 1.0,
    };
    let (rx, ry) = (radius * aspect.sqrt(), radius / aspect.sqrt());
    let strands = p.i("strands").clamp(1, 5) as usize;
    let circ = std::f64::consts::TAU * (0.5 * (rx * rx + ry * ry)).sqrt();
    let spacing = if p.is_set("spacing") { p.f("spacing") } else { (circ / 38.0).max(10.0) };
    let wave = if p.is_set("wave") { p.f("wave") } else { spacing * 0.45 };
    let seed = p.seed("seed");

    let segs = 120usize;
    let mut t = Tree::default();
    for si in 0..strands {
        let phase = std::f64::consts::TAU * si as f64 / strands as f64;
        // Start each strand from a slightly offset angle around the top/bottom so growth progress `t`
        // unfurls gracefully around the circle.
        let a0 = -std::f64::consts::FRAC_PI_2 + phase * 0.5;
        let path: Vec<[f64; 2]> = (0..segs)
            .map(|k| {
                let a = a0 + std::f64::consts::TAU * k as f64 / segs as f64;
                let braid = wave * 0.42 * (3.0 * a + phase).sin();
                [center[0] + (rx + braid) * a.cos(), center[1] + (ry + braid) * a.sin()]
            })
            .collect();
        let w_scale = if si == 0 { 1.0 } else { 0.84 };
        grow_vine_strand(
            &mut t,
            &path,
            &StrandOpts {
                op: "wreath",
                closed: true,
                spacing: spacing * (1.0 + 0.12 * si as f64),
                wave,
                phase,
                tendrils: p.f("tendrils"),
                shoots: p.f("shoots"),
                droop: 0.0,
                taper_mode: 0,
                weight_scale: w_scale,
                seed: seed ^ (0x9e37_79b9_u64.wrapping_mul(si as u64 + 1)),
            },
        )?;
    }
    let root = if p.is_set("width") { p.f("width") } else { spacing / 5.5 };
    let w = Widths { root, tip: root * 0.36, exponent: 5.5 };
    lines_value(&t.lines(p.f("progress"), w, p.i("smooth") as u32, 0)?, "wreath")
}

// ---------------------------------------------------------------------------
// garland

/// Draped botanical garland built from interwoven hanging vines.
pub const GARLAND: OpSpec = OpSpec {
    name: "garland",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A draped botanical garland of interwoven vines hung in one or more catenary swags with graceful \
          trailing ends, built on the same vine growth. Draw with draw_branches(leaves=..., blossoms=...). \
          Returns tapered lines, a list of (n, 3) arrays of x, y and width. Example: \
          `p.draw_branches(dd.garland(swags=2), leaves=0.9, leaf_shape='ivy', blossoms=0.2)` hangs across the top.",
    params: &[
        ParamSpec::new("start", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) where the garland hangs on the left. Default: near top-left."),
        ParamSpec::new("end", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) where the garland hangs on the right. Default: near top-right."),
        ParamSpec::length("sag", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("How far each swag drapes downward. Default: 24% of the span."),
        ParamSpec::int("swags", 1).range(1.0, 6.0).sweep(1.0, 3.0).doc("Number of draped arches across the span."),
        ParamSpec::int("strands", 2)
            .range(1.0, 4.0)
            .sweep(1.0, 3.0)
            .doc("Number of interwoven vine strands along the garland."),
        ParamSpec::float("tails", 0.35)
            .range(0.0, 1.0)
            .sweep(0.0, 0.8)
            .doc("Length of the hanging trailing ends at each anchor, 0..1."),
        ParamSpec::length("spacing", 0.0)
            .optional()
            .range(1e-3, 1e6)
            .doc("Distance between leaf stalks along each strand. Default: swag length / 30."),
        ParamSpec::length("wave", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("How far each strand waves off the swag. Default: 0.38 x spacing."),
        ParamSpec::float("tendrils", 0.25)
            .range(0.0, 1.0)
            .sweep(0.0, 0.7)
            .doc("Share of side shoots that are curling tendrils."),
        ParamSpec::float("shoots", 0.25)
            .range(0.0, 1.0)
            .sweep(0.0, 0.6)
            .doc("Share of side shoots that are leafy hanging branches."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Stem width. Default: spacing / 5.5."),
        T,
        SMOOTH,
        ParamSpec::seed("seed"),
    ],
    run: garland_op,
};

fn garland_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "garland")?;
    let start =
        if p.is_set("start") { point(p.get("start"), "garland: start")? } else { [e.x + e.w * 0.08, e.y + e.h * 0.22] };
    let end = if p.is_set("end") { point(p.get("end"), "garland: end")? } else { [e.x + e.w * 0.92, e.y + e.h * 0.22] };
    let span = ((end[0] - start[0]).powi(2) + (end[1] - start[1]).powi(2)).sqrt();
    if span < 1e-6 {
        return Err(Error::value("garland: start and end must differ"));
    }
    let swags = p.i("swags").clamp(1, 6) as usize;
    let strands = p.i("strands").clamp(1, 4) as usize;
    let sag = if p.is_set("sag") { p.f("sag") } else { span * 0.24 / (swags as f64).powf(0.45) };
    let swag_span = span / swags as f64;
    let approx_swag_len = (swag_span * swag_span + (2.4 * sag).powi(2)).sqrt();
    let spacing = if p.is_set("spacing") { p.f("spacing") } else { (approx_swag_len / 28.0).max(10.0) };
    let wave = if p.is_set("wave") { p.f("wave") } else { spacing * 0.38 };
    let tails = p.f("tails");
    let seed = p.seed("seed");

    let mut t = Tree::default();
    let pts_per_swag = 48usize;
    for sw in 0..swags {
        let u0 = sw as f64 / swags as f64;
        let u1 = (sw + 1) as f64 / swags as f64;
        let p0 = [start[0] + (end[0] - start[0]) * u0, start[1] + (end[1] - start[1]) * u0];
        let p1 = [start[0] + (end[0] - start[0]) * u1, start[1] + (end[1] - start[1]) * u1];
        for si in 0..strands {
            let phase = std::f64::consts::TAU * si as f64 / strands as f64 + sw as f64 * 1.1;
            let sag_s = sag * (0.94 + 0.14 * si as f64 / strands.max(1) as f64);
            let path: Vec<[f64; 2]> = (0..=pts_per_swag)
                .map(|k| {
                    let f = k as f64 / pts_per_swag as f64;
                    // Smooth catenary-like drape peaking at f = 0.5.
                    let x = p0[0] + (p1[0] - p0[0]) * f;
                    let base_y = p0[1] + (p1[1] - p0[1]) * f;
                    let drape = 4.0 * f * (1.0 - f);
                    let cat = drape * (0.88 + 0.12 * drape);
                    [x, base_y + sag_s * cat]
                })
                .collect();
            grow_vine_strand(
                &mut t,
                &path,
                &StrandOpts {
                    op: "garland",
                    closed: false,
                    spacing: spacing * (1.0 + 0.14 * si as f64),
                    wave,
                    phase,
                    tendrils: p.f("tendrils"),
                    shoots: p.f("shoots"),
                    droop: 0.45,
                    taper_mode: 2,
                    weight_scale: if si == 0 { 1.0 } else { 0.82 },
                    seed: seed ^ (0x517c_c1b7_u64.wrapping_mul((sw * 7 + si + 1) as u64)),
                },
            )?;
        }
    }

    // Graceful trailing ends draping downward from the anchor points.
    if tails > 0.02 {
        let tail_len = (sag * 1.35 + span * 0.22) * tails;
        let anchors: Vec<([f64; 2], f64)> = (0..=swags)
            .map(|k| {
                let u = k as f64 / swags as f64;
                let q = [start[0] + (end[0] - start[0]) * u, start[1] + (end[1] - start[1]) * u];
                let scale = if k == 0 || k == swags { 1.0 } else { 0.65 };
                (q, scale)
            })
            .collect();
        for (ai, (anchor, sc)) in anchors.into_iter().enumerate() {
            let l = tail_len * sc;
            if l < spacing * 1.2 {
                continue;
            }
            let sway = if ai == 0 {
                -1.0
            } else if ai == swags {
                1.0
            } else {
                0.0
            };
            let segs = 24usize;
            let path: Vec<[f64; 2]> = (0..=segs)
                .map(|k| {
                    let f = k as f64 / segs as f64;
                    let x = anchor[0] + sway * l * 0.12 * (f * std::f64::consts::PI * 0.85).sin();
                    let y = anchor[1] + l * f;
                    [x, y]
                })
                .collect();
            grow_vine_strand(
                &mut t,
                &path,
                &StrandOpts {
                    op: "garland",
                    closed: false,
                    spacing: spacing * 0.92,
                    wave: wave * 0.75,
                    phase: ai as f64 * 1.7,
                    tendrils: p.f("tendrils") * 0.8,
                    shoots: p.f("shoots") * 0.4,
                    droop: 0.6,
                    taper_mode: 1,
                    weight_scale: 0.82 * sc as f32,
                    seed: seed ^ (0xa5a5_1234_u64.wrapping_mul(ai as u64 + 1)),
                },
            )?;
        }
    }

    let root = if p.is_set("width") { p.f("width") } else { spacing / 5.5 };
    let w = Widths { root, tip: root * 0.34, exponent: 5.5 };
    lines_value(&t.lines(p.f("progress"), w, p.i("smooth") as u32, 0)?, "garland")
}

// ---------------------------------------------------------------------------
// lightning

/// Lightning.
pub const LIGHTNING: OpSpec = OpSpec {
    name: "lightning",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A forked lightning bolt from start to end: a bright, thick jagged main channel with forks that grow \
          progressively thinner and dimmer with each branch generation. Draw bright on dark with \
          draw_branches(fade=0.8) and add glow() or bloom(). Returns tapered lines, a list of (n, 3) arrays of \
          x, y and width. Example: `p.draw_branches(dd.lightning(start=(120, 0), end=(300, 480)), color='white', \
          fade=0.8)` strikes from one point to another.",
    params: &[
        ParamSpec::new("start", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) where the bolt starts. Default: near the top."),
        ParamSpec::new("end", ParamKind::Any, DefaultValue::None).doc("(x, y) where it strikes. Default: the bottom."),
        ParamSpec::float("branches", 0.5).range(0.0, 2.0).sweep(0.0, 1.5).doc("How much it forks."),
        ParamSpec::float("jagged", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("How sharply the channel zigzags."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Main channel width. Default: length / 150."),
        T,
        ParamSpec::seed("seed"),
    ],
    run: lightning_op,
};

fn lightning_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let seed = p.seed("seed");
    let (start, end) = match (p.is_set("start"), p.is_set("end")) {
        (true, true) => (point(p.get("start"), "lightning: start")?, point(p.get("end"), "lightning: end")?),
        _ => {
            let e = canvas(ctx, "lightning")?;
            let mut r = Rng::new(seed, 41);
            let s = if p.is_set("start") {
                point(p.get("start"), "lightning: start")?
            } else {
                [e.x + e.w * r.range(0.3, 0.7), e.y]
            };
            let en = if p.is_set("end") {
                point(p.get("end"), "lightning: end")?
            } else {
                [e.x + e.w * r.range(0.25, 0.75), e.y + e.h]
            };
            (s, en)
        }
    };
    let len = ((end[0] - start[0]).powi(2) + (end[1] - start[1]).powi(2)).sqrt().max(1e-6);
    let step = len / 90.0;
    let jag = p.f("jagged");
    let fork = p.f("branches");
    let mut t = Tree::default();
    let mut rng = Rng::new(seed, 7);
    let root = t.push(start, ROOT, 0.0);
    t.nodes[root as usize].weight = 1.05;
    t.nodes[root as usize].main = true;
    // Main channel: a thick, bright biased walk zigzagging from start to strike point.
    let mut at = root;
    let mut dir = unit([end[0] - start[0], end[1] - start[1]]);
    let mut k = 0;
    // (from_node, initial_dir, strength, birth, generation)
    let mut forks: Vec<(u32, [f64; 2], f64, f32, u32)> = Vec::new();
    loop {
        let q = t.nodes[at as usize].p;
        let to = [end[0] - q[0], end[1] - q[1]];
        let dist = (to[0] * to[0] + to[1] * to[1]).sqrt();
        if dist < step * 1.5 || k > 400 {
            let id = t.push(end, at, 1.0);
            t.nodes[id as usize].weight = 0.88;
            t.nodes[id as usize].main = true;
            break;
        }
        let toward = unit(to);
        let kink = (rng.f64() - 0.5) * 2.0 * (0.25 + 1.1 * jag);
        dir = unit([dir[0] * 0.35 + toward[0] * 0.65, dir[1] * 0.35 + toward[1] * 0.65]);
        dir = rot(dir, kink);
        let s = step * (0.5 + rng.f64());
        let birth = (1.0 - dist / len).clamp(0.0, 1.0) as f32;
        at = t.push([q[0] + dir[0] * s, q[1] + dir[1] * s], at, birth);
        // The channel to the strike point is the first line, drawn brightest and thickest.
        t.nodes[at as usize].main = true;
        // Main channel stays thick and bright with a slight discharge surge along its length.
        t.nodes[at as usize].weight = (1.04 - 0.14 * birth + 0.08 * (rng.f64() - 0.5) as f32).clamp(0.85, 1.1);
        if rng.f64() < 0.17 * fork {
            let side = if rng.f64() < 0.5 { -1.0 } else { 1.0 };
            // First-generation forks start around half the main bolt's intensity/width.
            let strength = rng.range(0.42, 0.58) * (1.05 - 0.25 * birth as f64);
            forks.push((at, rot(toward, side * rng.range(0.32, 0.82)), strength, birth, 1));
        }
        k += 1;
    }
    // Branches: each fork generation grows thinner, shorter, and dimmer toward its tip.
    let axis = unit([end[0] - start[0], end[1] - start[1]]);
    let mut i = 0;
    while i < forks.len() && t.nodes.len() < 50_000 {
        let (from, d0, strength, b0, order) = forks[i];
        i += 1;
        let order_len = 0.78f64.powi((order - 1) as i32);
        let n = (rng.range(24.0, 74.0) * strength * order_len) as usize + 4;
        let mut at = from;
        let mut d = d0;
        for j in 0..n {
            let kink = (rng.f64() - 0.5) * 2.0 * (0.3 + 1.0 * jag);
            d = rot(d, kink * 0.8);
            d = unit([d[0] * 0.9 + d0[0] * 0.1, d[1] * 0.9 + d0[1] * 0.1]);
            let q = t.nodes[at as usize].p;
            let s = step * (0.4 + 0.8 * rng.f64());
            let next_p = [q[0] + d[0] * s, q[1] + d[1] * s];
            let along = (next_p[0] - start[0]) * axis[0] + (next_p[1] - start[1]) * axis[1];
            if along > len * 1.02 || along < -len * 0.02 {
                break;
            }
            let cur_birth = (b0 + 0.004 * (j + 1) as f32).min(1.0);
            at = t.push(next_p, at, cur_birth);
            let f = (1.0 - (j + 1) as f64 / n as f64).max(0.0);
            let cur_w = strength * f.powf(0.85);
            t.nodes[at as usize].weight = cur_w as f32;
            if order < 4 && cur_w > 0.09 && rng.f64() < 0.10 * fork {
                let side = if rng.f64() < 0.5 { -1.0 } else { 1.0 };
                let child_strength = cur_w * rng.range(0.46, 0.62);
                forks.push((at, rot(d, side * rng.range(0.30, 0.85)), child_strength, cur_birth, order + 1));
            }
        }
    }
    let width = if p.is_set("width") { p.f("width") } else { len / 140.0 };
    // Widths come from the weights alone so generation falloff controls both thickness and fade.
    let w = Widths { root: width, tip: width, exponent: 1e9 };
    lines_value(&t.lines(p.f("progress"), w, 0, 0)?, "lightning")
}
