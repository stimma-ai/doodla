//! Vines along a path and forked lightning: two branching structures grown step by
//! step rather than by colonization.

use crate::colonize::{SMOOTH, T, canvas};
use crate::region::point;
use crate::tree::{ROOT, Tree, Widths, lines_value};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{Rng, hash2, unit_f64};
use doodla_core::{Error, Rect, Result};

/// Resamples a polyline at even spacing `step`; returns points and their arc lengths.
pub fn resample(path: &[[f64; 2]], step: f64, closed: bool) -> Vec<([f64; 2], f64)> {
    let mut pts: Vec<[f64; 2]> = path.to_vec();
    if closed && pts.len() > 2 {
        pts.push(pts[0]);
    }
    let mut out = Vec::new();
    if pts.len() < 2 {
        return out;
    }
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
    out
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
/// (more toward the tip), and tapering to a point when `taper` is set.
fn shoot(t: &mut Tree, from: u32, dir: [f64; 2], n: usize, step: f64, curl: f64, birth: f32, taper: bool) -> u32 {
    let mut at = from;
    let mut d = dir;
    for k in 0..n {
        let f = k as f64 / n.max(1) as f64;
        d = rot(d, curl * (0.4 + 1.6 * f * f));
        let p = t.nodes[at as usize].p;
        at = t.push([p[0] + d[0] * step, p[1] + d[1] * step], at, birth + 0.01 * k as f32);
        if taper {
            t.nodes[at as usize].weight = (1.0 - (k + 1) as f32 / n as f32).max(0.0) * 0.6;
        }
    }
    at
}

// ---------------------------------------------------------------------------
// vine

/// Vine.
pub const VINE: OpSpec = OpSpec {
    name: "vine",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A climbing vine along a path: a wavy stem with alternating leaf stalks, side shoots and curling \
          tendrils, for botanical borders and frames. Draw with draw_branches(leaves=...): tendrils end in a \
          point and carry no leaves. Returns tapered lines, a list of (n, 3) arrays of x, y and width.",
    params: &[
        ParamSpec::new("path", ParamKind::Any, DefaultValue::None)
            .doc("(n, 2) points or a Path to grow along. Default: a frame just inside the canvas edge."),
        ParamSpec::bool("closed", false).doc("Treat the path as a closed loop (frames)."),
        ParamSpec::length("spacing", 0.0)
            .optional()
            .range(0.0, 1e6)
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
    let (path, closed) = if p.is_set("path") {
        (doodla_fields::util::parse_line(p.get("path"), "vine: path")?, p.b("closed"))
    } else {
        let e = canvas(ctx, "vine")?;
        let m = e.w.min(e.h) * 0.08;
        let r = Rect::new(e.x + m, e.y + m, e.w - 2.0 * m, e.h - 2.0 * m);
        (vec![[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]], true)
    };
    if path.len() < 2 {
        return Err(Error::value("vine: path needs at least 2 points"));
    }
    let total: f64 = path.windows(2).map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt()).sum();
    let spacing = if p.is_set("spacing") { p.f("spacing") } else { (total / 40.0).max(12.0) };
    let wave = if p.is_set("wave") { p.f("wave") } else { spacing * 0.4 };
    let seed = p.seed("seed");
    let step = spacing / 6.0;
    let samples = resample(&path, step, closed);
    let n = samples.len();
    if n < 2 {
        return Err(Error::value("vine: path is too short"));
    }
    let length = samples[n - 1].1.max(1e-9);
    let mut t = Tree::default();
    // The stem: the path pushed sideways by a gentle wave of varying amplitude.
    let wavelength = spacing * 4.0;
    let mut stem: Vec<u32> = Vec::with_capacity(n);
    for (k, &(q, s)) in samples.iter().enumerate() {
        let a = samples[k.saturating_sub(1)].0;
        let b = samples[(k + 1).min(n - 1)].0;
        let d = unit([b[0] - a[0], b[1] - a[1]]);
        let nrm = [-d[1], d[0]];
        let amp = wave * (0.7 + 0.3 * (s / (wavelength * 3.7) + seed as f64 * 0.37).sin());
        let off = amp * (std::f64::consts::TAU * s / wavelength).sin();
        let pt = [q[0] + nrm[0] * off, q[1] + nrm[1] * off];
        let parent = stem.last().copied().unwrap_or(ROOT);
        stem.push(t.push(pt, parent, (s / length) as f32));
    }
    // Side shoots, alternating sides.
    let every = (spacing / step).round().max(2.0) as usize;
    let (pt, ps) = (p.f("tendrils"), p.f("shoots"));
    let mut side = 1.0;
    let mut k = every / 2;
    while k + 1 < n {
        let id = stem[k];
        let a = t.nodes[stem[k - 1] as usize].p;
        let b = t.nodes[stem[k + 1] as usize].p;
        let d = unit([b[0] - a[0], b[1] - a[1]]);
        let birth = t.nodes[id as usize].birth;
        let h = hash2(seed, k as i64, 5);
        let roll = unit_f64(h);
        let jitter = (unit_f64(h.rotate_left(19)) - 0.5) * 0.4;
        if roll < pt {
            let dir = rot(d, side * (0.9 + jitter));
            let len = (8.0 + 6.0 * unit_f64(h.rotate_left(31))) as usize;
            shoot(&mut t, id, dir, len, step * 0.9, side * 0.42, birth, true);
        } else if roll < pt + ps {
            // A leafy side branch: a short stem with its own stalks.
            let dir = rot(d, side * (0.7 + jitter));
            let len = 10 + (unit_f64(h.rotate_left(37)) * 8.0) as usize;
            let mut at = id;
            let mut dd = dir;
            for j in 0..len {
                dd = rot(dd, -side * 0.06);
                let q = t.nodes[at as usize].p;
                at = t.push([q[0] + dd[0] * step, q[1] + dd[1] * step], at, birth + 0.005 * j as f32);
                if j % 3 == 2 {
                    let s2 = if (j / 3) % 2 == 0 { 1.0 } else { -1.0 };
                    shoot(&mut t, at, rot(dd, s2 * 0.9), 2, step * 0.8, s2 * 0.1, birth + 0.005 * j as f32, false);
                }
            }
        } else {
            // A leaf stalk.
            let dir = rot(d, side * (0.8 + jitter));
            shoot(&mut t, id, dir, 2, step * 0.9, side * 0.15, birth, false);
        }
        side = -side;
        k += every;
    }
    let root = if p.is_set("width") { p.f("width") } else { spacing / 6.0 };
    // Even width along the stem, thinner on the shoots (weights set them to zero at tendril tips).
    let w = Widths { root, tip: root * 0.35, exponent: 6.0 };
    Ok(lines_value(&t.lines(p.f("t"), w, p.i("smooth") as u32, 0)))
}

// ---------------------------------------------------------------------------
// lightning

/// Lightning.
pub const LIGHTNING: OpSpec = OpSpec {
    name: "lightning",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A forked lightning bolt from start to end: a jagged main channel with branches that wander off and \
          fade. Draw bright on dark with draw_branches and add glow() or bloom(). Returns tapered lines, a list \
          of (n, 3) arrays of x, y and width.",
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
    // Main channel: a biased walk that zigzags in short runs.
    let mut at = root;
    let mut dir = unit([end[0] - start[0], end[1] - start[1]]);
    let mut k = 0;
    let mut forks: Vec<(u32, [f64; 2], f64, f32)> = Vec::new();
    loop {
        let q = t.nodes[at as usize].p;
        let to = [end[0] - q[0], end[1] - q[1]];
        let dist = (to[0] * to[0] + to[1] * to[1]).sqrt();
        if dist < step * 1.5 || k > 400 {
            t.push(end, at, 1.0);
            break;
        }
        let toward = unit(to);
        let kink = (rng.f64() - 0.5) * 2.0 * (0.25 + 1.1 * jag);
        dir = unit([dir[0] * 0.35 + toward[0] * 0.65, dir[1] * 0.35 + toward[1] * 0.65]);
        dir = rot(dir, kink);
        let s = step * (0.5 + rng.f64());
        let birth = (1.0 - dist / len).clamp(0.0, 1.0) as f32;
        at = t.push([q[0] + dir[0] * s, q[1] + dir[1] * s], at, birth);
        if rng.f64() < 0.16 * fork {
            let side = if rng.f64() < 0.5 { -1.0 } else { 1.0 };
            forks.push((at, rot(toward, side * rng.range(0.3, 0.8)), 0.4 + 0.35 * rng.f64(), birth));
        }
        k += 1;
    }
    // Branches: weaker walks that drift off, fork again, and fade to nothing.
    let mut i = 0;
    while i < forks.len() && t.nodes.len() < 50_000 {
        let (from, d0, strength, b0) = forks[i];
        i += 1;
        let n = (rng.range(20.0, 70.0) * strength) as usize + 4;
        let mut at = from;
        let mut d = d0;
        for j in 0..n {
            let kink = (rng.f64() - 0.5) * 2.0 * (0.3 + 1.0 * jag);
            d = rot(d, kink * 0.8);
            d = unit([d[0] * 0.9 + d0[0] * 0.1, d[1] * 0.9 + d0[1] * 0.1]);
            let q = t.nodes[at as usize].p;
            let s = step * (0.4 + 0.8 * rng.f64());
            at = t.push([q[0] + d[0] * s, q[1] + d[1] * s], at, (b0 + 0.004 * j as f32).min(1.0));
            let f = 1.0 - (j + 1) as f64 / n as f64;
            t.nodes[at as usize].weight = (strength * f) as f32;
            if strength > 0.15 && rng.f64() < 0.09 * fork {
                let side = if rng.f64() < 0.5 { -1.0 } else { 1.0 };
                forks.push((at, rot(d, side * rng.range(0.3, 0.8)), strength * f * 0.8, b0));
            }
        }
    }
    let width = if p.is_set("width") { p.f("width") } else { len / 150.0 };
    // Widths come from the weights alone: the main channel stays full width.
    let w = Widths { root: width, tip: width, exponent: 1e9 };
    Ok(lines_value(&t.lines(p.f("t"), w, 0, 0)))
}
