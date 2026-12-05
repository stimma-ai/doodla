//! Diffusion-limited aggregation: particles wander at random until they touch the
//! cluster and stick, building dendrites like frost ferns, mineral moss and coral.
//! And L-systems: rewriting rules drawn by a turtle, for plants and fractal branches.

use crate::colonize::{SMOOTH, T, canvas};
use crate::region::{Grid, Region, points};
use crate::tree::{ROOT, Tree, Widths, lines_value};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{Rng, hash2, unit_f64};
use doodla_core::{Error, Result};
use std::f64::consts::{PI, TAU};

// ---------------------------------------------------------------------------
// aggregate

/// Aggregation.
pub const AGGREGATE: OpSpec = OpSpec {
    name: "aggregate",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "Diffusion-limited aggregation: particles drift at random and stick where they touch, growing \
          dendrites like mineral moss, frost ferns or coral from seed points or an edge. Returns tapered lines, a \
          list of (n, 3) arrays of x, y and width.",
    params: &[
        ParamSpec::new("start", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) or a list of seed points. Default: the middle, or the edge given by edge."),
        ParamSpec::choice("edge", &["none", "bottom", "top", "left", "right", "all"], "none")
            .doc("Grow from a whole edge of the canvas instead of points."),
        ParamSpec::int("particles", 6000).range(1.0, 200000.0).sweep(500.0, 15000.0).doc("How many particles stick."),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Particle radius, the finest detail. Default: 1/350 of the canvas's shorter side."),
        ParamSpec::float("stickiness", 1.0)
            .range(0.01, 1.0)
            .sweep(0.1, 1.0)
            .doc("Chance a touching particle sticks: lower grows denser, rounder clusters."),
        ParamSpec::angle("drift_angle", PI / 2.0).doc("Direction particles drift (default down)."),
        ParamSpec::float("drift", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 0.6)
            .doc("Strength of the drift: growth leans into it like coral toward the current."),
        ParamSpec::new("inside", ParamKind::Any, DefaultValue::None)
            .doc("Keeps particles inside a region (a Layer, a Field or a polygon). Default: the canvas."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Width at the thickest. Default: 6 x radius."),
        T,
        SMOOTH,
        ParamSpec::seed("seed"),
    ],
    run: aggregate_op,
};

fn aggregate_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "aggregate")?;
    let region = Region::from_value(p.get("inside"), "aggregate: inside")?.unwrap_or(Region::Rect(e));
    let b = region.bounds();
    let r = if p.is_set("radius") { p.f("radius") } else { b.w.min(b.h) / 350.0 };
    if r <= 0.0 {
        return Err(Error::value("aggregate: radius must be positive"));
    }
    let seed = p.seed("seed");
    let edge = p.s("edge").to_string();
    let mut tree = Tree::default();
    // Seeds.
    let spacing = 2.0 * r;
    let mut seeds: Vec<[f64; 2]> = Vec::new();
    let mut along = |a: [f64; 2], z: [f64; 2]| {
        let len = ((z[0] - a[0]).powi(2) + (z[1] - a[1]).powi(2)).sqrt();
        let n = (len / spacing).ceil() as usize;
        for k in 0..=n {
            let u = k as f64 / n.max(1) as f64;
            seeds.push([a[0] + (z[0] - a[0]) * u, a[1] + (z[1] - a[1]) * u]);
        }
    };
    let (x0, y0, x1, y1) = (b.x + r, b.y + r, b.x + b.w - r, b.y + b.h - r);
    match edge.as_str() {
        "bottom" => along([x0, y1], [x1, y1]),
        "top" => along([x0, y0], [x1, y0]),
        "left" => along([x0, y0], [x0, y1]),
        "right" => along([x1, y0], [x1, y1]),
        "all" => {
            along([x0, y1], [x1, y1]);
            along([x0, y0], [x1, y0]);
            along([x0, y0], [x0, y1]);
            along([x1, y0], [x1, y1]);
        }
        _ => {}
    }
    if p.is_set("start") {
        seeds.extend(points(p.get("start"), "aggregate: start")?);
    }
    if seeds.is_empty() {
        seeds.push([b.x + b.w * 0.5, b.y + b.h * 0.5]);
    }
    let from_edge = edge != "none";
    let mut fine = Grid::new(b, r * 8.0, 2.0 * r);
    let coarse_cell = 16.0 * r;
    let cnx = (b.w / coarse_cell).ceil() as usize + 3;
    let cny = (b.h / coarse_cell).ceil() as usize + 3;
    let mut coarse = vec![0u32; cnx * cny];
    let cidx = |q: [f64; 2]| -> Option<(usize, usize)> {
        let i = ((q[0] - b.x) / coarse_cell).floor() as isize + 1;
        let j = ((q[1] - b.y) / coarse_cell).floor() as isize + 1;
        (i >= 0 && j >= 0 && (i as usize) < cnx && (j as usize) < cny).then_some((i as usize, j as usize))
    };
    let add = |tree: &mut Tree, fine: &mut Grid, coarse: &mut Vec<u32>, q: [f64; 2], parent: u32, birth: f32| {
        let id = tree.push(q, parent, birth);
        fine.insert(q, id);
        if let Some((i, j)) = cidx(q) {
            coarse[j * cnx + i] += 1;
        }
        id
    };
    for s in &seeds {
        add(&mut tree, &mut fine, &mut coarse, *s, ROOT, 0.0);
    }
    let roots = tree.nodes.len();
    let target = p.i("particles").max(1) as usize;
    let stick = p.f("stickiness");
    let da = p.angle("drift_angle");
    let drift = [da.cos() * p.f("drift"), da.sin() * p.f("drift")];
    let center = {
        let (mut sx, mut sy) = (0.0, 0.0);
        for s in &seeds {
            sx += s[0];
            sy += s[1];
        }
        [sx / seeds.len() as f64, sy / seeds.len() as f64]
    };
    let mut extent =
        seeds.iter().map(|s| ((s[0] - center[0]).powi(2) + (s[1] - center[1]).powi(2)).sqrt()).fold(0.0f64, f64::max);
    let mut launched = 0u64;
    let mut stuck = 0usize;
    // Walkers run in fixed-size batches against the cluster as it was, in parallel,
    // then stick in launch order; one that lands on a particle stuck earlier in the
    // same batch is dropped. Batches grow with the cluster.
    while stuck < target && launched < (target as u64) * 4 + 1000 {
        let batch = (stuck / 16).clamp(1, 256);
        let first = launched;
        launched += batch as u64;
        let nodes = &tree.nodes;
        let fine_ref = &fine;
        let coarse_ref = &coarse;
        let results: Vec<Option<([f64; 2], u32)>> = doodla_core::par::map(batch, |k| {
            let mut rng = Rng::new(seed, first + k as u64);
            walk(
                &mut rng,
                &region,
                b,
                r,
                stick,
                drift,
                from_edge,
                center,
                extent,
                nodes,
                fine_ref,
                coarse_ref,
                coarse_cell,
                cnx,
                cny,
            )
        });
        for res in results.into_iter().flatten() {
            let (q, parent) = res;
            let mut clash = false;
            fine.near(q, 2.0 * r, |id| {
                if id as usize >= roots && (id as usize) + batch >= tree.nodes.len() {
                    let o = tree.nodes[id as usize].p;
                    if (o[0] - q[0]).powi(2) + (o[1] - q[1]).powi(2) < (1.4 * r).powi(2) {
                        clash = true;
                    }
                }
            });
            if clash {
                continue;
            }
            add(&mut tree, &mut fine, &mut coarse, q, parent, stuck as f32);
            stuck += 1;
            extent = extent.max(((q[0] - center[0]).powi(2) + (q[1] - center[1]).powi(2)).sqrt());
            if stuck >= target {
                break;
            }
        }
    }
    tree.normalize_births();
    let width = if p.is_set("width") { p.f("width") } else { r * 6.0 };
    let w = Widths { root: width, tip: r * 0.9, exponent: 3.0 };
    Ok(lines_value(&tree.lines(p.f("t"), w, p.i("smooth") as u32, 0)))
}

/// One walker: where it sticks and to which particle, or `None` if it wandered off.
#[allow(clippy::too_many_arguments)]
fn walk(
    rng: &mut Rng,
    region: &Region,
    b: doodla_core::Rect,
    r: f64,
    stick: f64,
    drift: [f64; 2],
    from_edge: bool,
    center: [f64; 2],
    extent: f64,
    nodes: &[crate::tree::Node],
    fine: &Grid,
    coarse: &[u32],
    cc: f64,
    cnx: usize,
    cny: usize,
) -> Option<([f64; 2], u32)> {
    let launch_r = extent + 12.0 * r;
    let mut q = if from_edge {
        [b.x + rng.f64() * b.w, b.y + rng.f64() * b.h]
    } else {
        let a = rng.f64() * TAU;
        [center[0] + a.cos() * launch_r, center[1] + a.sin() * launch_r]
    };
    let far = (launch_r * 2.5).max(b.w.max(b.h) * 0.25);
    for _ in 0..30_000 {
        // Far from everything (all nine coarse cells empty): a long safe jump.
        let ci = ((q[0] - b.x) / cc).floor() as isize + 1;
        let cj = ((q[1] - b.y) / cc).floor() as isize + 1;
        let mut empty = true;
        'outer: for dj in -1..=1 {
            for di in -1..=1 {
                let (i, j) = (ci + di, cj + dj);
                if i >= 0
                    && j >= 0
                    && (i as usize) < cnx
                    && (j as usize) < cny
                    && coarse[j as usize * cnx + i as usize] > 0
                {
                    empty = false;
                    break 'outer;
                }
            }
        }
        let jump = if empty {
            cc * 0.9
        } else {
            // Nearest particle close by.
            let mut best = (f64::INFINITY, u32::MAX);
            fine.near(q, 8.0 * r, |id| {
                let o = nodes[id as usize].p;
                let d = (o[0] - q[0]).powi(2) + (o[1] - q[1]).powi(2);
                if d < best.0 {
                    best = (d, id);
                }
            });
            let d = best.0.sqrt();
            if d <= 2.0 * r * 1.05 {
                if rng.f64() < stick {
                    // Settle exactly touching.
                    let o = nodes[best.1 as usize].p;
                    let (dx, dy) = (q[0] - o[0], q[1] - o[1]);
                    let m = (dx * dx + dy * dy).sqrt().max(1e-12);
                    return Some(([o[0] + dx / m * 2.0 * r, o[1] + dy / m * 2.0 * r], best.1));
                }
                0.5 * r
            } else if d.is_finite() {
                (d - 2.0 * r).max(0.5 * r)
            } else {
                6.0 * r
            }
        };
        let a = rng.f64() * TAU;
        let nq = [q[0] + (a.cos() + drift[0]) * jump, q[1] + (a.sin() + drift[1]) * jump];
        if !region.contains(nq[0], nq[1]) {
            if from_edge {
                continue;
            }
            // Back to the launch circle.
            let a = rng.f64() * TAU;
            q = [center[0] + a.cos() * launch_r, center[1] + a.sin() * launch_r];
            continue;
        }
        q = nq;
        if !from_edge && ((q[0] - center[0]).powi(2) + (q[1] - center[1]).powi(2)).sqrt() > far {
            let a = rng.f64() * TAU;
            q = [center[0] + a.cos() * launch_r, center[1] + a.sin() * launch_r];
        }
    }
    None
}

// ---------------------------------------------------------------------------
// lsystem

/// Built-in plants: (name, axiom, rules, angle in degrees, iterations).
const PLANTS: [(&str, &str, &str, f64, u32); 6] = [
    ("weed", "A", "A=F[+A][-A]FA; F=FF", 24.0, 5),
    ("bush", "A", "A=F[+A]F[-A][A]; F=F", 21.0, 5),
    ("fern", "A", "A=F[+B]F[-B]A; B=F[+C]F[-C]C; C=F[+F]F[-F]F", 38.0, 6),
    ("seaweed", "A", "A=F[+A]F[-A]+A|F[-A]F[+A]-A", 16.0, 5),
    ("herb", "A", "A=F[+B][-B]FA; B=FF[+F][-F]F", 33.0, 5),
    ("twig", "A", "A=F[+A][-A]", 28.0, 8),
];

/// L-system.
pub const LSYSTEM: OpSpec = OpSpec {
    name: "lsystem",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "Branches drawn by rewriting rules (an L-system): F draws forward, f moves, + and - turn, [ and ] \
          start and end a branch, | turns around; other letters only rewrite. Pick a built-in plant or write \
          your own axiom and rules. The result is scaled to height and stands on base. Returns tapered lines, a \
          list of (n, 3) arrays of x, y and width.",
    params: &[
        ParamSpec::choice("plant", &["weed", "bush", "fern", "seaweed", "herb", "twig", "custom"], "weed")
            .doc("A built-in plant, or custom to use axiom and rules."),
        ParamSpec::str("axiom", "").doc("Starting string for custom rules."),
        ParamSpec::new("rules", ParamKind::Any, DefaultValue::None).doc(
            "Rewriting rules: a dict like {'F': 'F[+F]F[-F]F'} or a string 'A=F[+A][-A]; F=FF'. 'X=a|b' picks \
             one at random each time.",
        ),
        ParamSpec::int("iterations", 0).optional().range(0.0, 12.0).doc("Rewriting passes. Default: the plant's own."),
        ParamSpec::angle("angle", 0.0)
            .optional()
            .doc("Turn for + and -, radians or '25deg'. Default: the plant's own."),
        ParamSpec::new("base", ParamKind::Any, DefaultValue::None).doc("(x, y) of the root. Default: bottom center."),
        ParamSpec::length("height", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Height to scale the plant to. Default: 80% of the canvas."),
        ParamSpec::angle("heading", -PI / 2.0).doc("Direction of the first step (default up)."),
        ParamSpec::float("jitter", 0.25)
            .range(0.0, 1.0)
            .sweep(0.0, 0.8)
            .doc("Randomness in the angles and step lengths, 0..1."),
        ParamSpec::float("droop", 0.0)
            .range(-1.0, 1.0)
            .sweep(-0.5, 0.5)
            .doc("Bend toward the ground as the plant grows outward (negative bends up)."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Stem width at the base. Default: height / 40."),
        T,
        SMOOTH,
        ParamSpec::seed("seed"),
    ],
    run: lsystem_op,
};

fn parse_rules(v: &Value) -> Result<Vec<(char, Vec<String>)>> {
    let mut out: Vec<(char, Vec<String>)> = Vec::new();
    let mut add = |k: &str, rhs: &str| -> Result<()> {
        let mut ch = k.trim().chars();
        let (Some(c), None) = (ch.next(), ch.next()) else {
            return Err(Error::value(format!("lsystem: a rule's left side must be one character, got '{k}'")));
        };
        out.push((c, rhs.split('|').map(|s| s.trim().to_string()).collect()));
        Ok(())
    };
    match v {
        Value::None => {}
        Value::Str(s) => {
            for part in s.split([';', '\n']) {
                if part.trim().is_empty() {
                    continue;
                }
                let (k, rhs) = part
                    .split_once('=')
                    .or_else(|| part.split_once("->"))
                    .ok_or_else(|| Error::value(format!("lsystem: rule '{part}' needs '=' (like 'F=FF')")))?;
                add(k, rhs)?;
            }
        }
        Value::Dict(items) => {
            for (k, v) in items {
                match v {
                    Value::Str(rhs) => add(k, rhs)?,
                    Value::List(opts) => {
                        let alts: Vec<String> = opts
                            .iter()
                            .map(|o| match o {
                                Value::Str(s) => Ok(s.clone()),
                                _ => Err(Error::type_("lsystem: rule alternatives must be strings")),
                            })
                            .collect::<Result<_>>()?;
                        add(k, &alts.join("|"))?;
                    }
                    _ => return Err(Error::type_("lsystem: rules map a character to a string")),
                }
            }
        }
        v => return Err(Error::type_(format!("lsystem: rules expects a dict or a string, got {}", v.type_name()))),
    }
    Ok(out)
}

fn lsystem_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let plant = p.s("plant").to_string();
    let seed = p.seed("seed");
    let (axiom, rules, deg, iters) = if plant == "custom" || p.is_set("rules") {
        let ax = if p.s("axiom").is_empty() { "F".to_string() } else { p.s("axiom").to_string() };
        (ax, parse_rules(p.get("rules"))?, 25.0, 4)
    } else {
        let (_, ax, rs, a, n) = PLANTS.iter().copied().find(|x| x.0 == plant).unwrap_or(PLANTS[0]);
        (ax.to_string(), parse_rules(&Value::Str(rs.to_string()))?, a, n)
    };
    let iters = if p.is_set("iterations") { p.i("iterations") as u32 } else { iters };
    let angle = if p.is_set("angle") { p.angle("angle") } else { deg.to_radians() };
    // Rewrite.
    let mut s: Vec<char> = axiom.chars().collect();
    for it in 0..iters {
        let mut next = Vec::with_capacity(s.len() * 3);
        for (k, &c) in s.iter().enumerate() {
            match rules.iter().find(|r| r.0 == c) {
                Some((_, alts)) => {
                    let pick = if alts.len() == 1 {
                        0
                    } else {
                        (unit_f64(hash2(seed, it as i64, k as i64)) * alts.len() as f64) as usize % alts.len()
                    };
                    next.extend(alts[pick].chars());
                }
                None => next.push(c),
            }
            if next.len() > 2_000_000 {
                return Err(Error::value("lsystem: the string grew past two million symbols; use fewer iterations"));
            }
        }
        s = next;
    }
    // Draw with a turtle in unit steps.
    let jitter = p.f("jitter");
    let droop = p.f("droop");
    let mut tree = Tree::default();
    let h0 = p.angle("heading");
    let mut stack: Vec<(u32, [f64; 2], f64, u32)> = Vec::new();
    let mut at = tree.push([0.0, 0.0], ROOT, 0.0);
    let mut pos = [0.0f64, 0.0];
    let mut heading = h0;
    let mut depth = 0u32;
    let mut steps_from_root: Vec<u32> = vec![0];
    for (k, &c) in s.iter().enumerate() {
        let h = hash2(seed ^ 0x15, k as i64, 3);
        let jit = |m: f64| (unit_f64(h.rotate_left(m as u32)) - 0.5) * 2.0 * jitter;
        match c {
            'F' | 'G' => {
                // Steer toward (or away from) straight down as depth grows.
                let down = PI / 2.0;
                let mut diff = (down - heading + PI).rem_euclid(TAU) - PI;
                diff *= droop * 0.03 * depth as f64;
                heading += diff;
                let len = 1.0 + 0.3 * jit(7.0);
                pos = [pos[0] + heading.cos() * len, pos[1] + heading.sin() * len];
                let parent_steps = steps_from_root[at as usize];
                at = tree.push(pos, at, (parent_steps + 1) as f32);
                steps_from_root.push(parent_steps + 1);
            }
            'f' => {
                let len = 1.0;
                pos = [pos[0] + heading.cos() * len, pos[1] + heading.sin() * len];
                at = tree.push(pos, ROOT, 0.0);
                steps_from_root.push(0);
            }
            '+' => heading += angle * (1.0 + 0.4 * jit(13.0)),
            '-' => heading -= angle * (1.0 + 0.4 * jit(19.0)),
            '|' => heading += PI,
            '[' => {
                stack.push((at, pos, heading, depth));
                depth += 1;
            }
            ']' => {
                if let Some((a, q, hd, d)) = stack.pop() {
                    at = a;
                    pos = q;
                    heading = hd;
                    depth = d;
                }
            }
            _ => {}
        }
    }
    if tree.nodes.len() < 2 {
        return Err(Error::value("lsystem: the rules draw nothing (use F to draw)"));
    }
    // Fit: scale to height and stand the root on base.
    let e = ctx.extent;
    let have_canvas = e.w > 0.0 && e.h > 0.0;
    let base = if p.is_set("base") {
        crate::region::point(p.get("base"), "lsystem: base")?
    } else if have_canvas {
        [e.x + e.w * 0.5, e.y + e.h * 0.95]
    } else {
        [0.0, 0.0]
    };
    let height = if p.is_set("height") {
        p.f("height")
    } else if have_canvas {
        e.h * 0.8
    } else {
        100.0
    };
    let pts: Vec<[f64; 2]> = tree.nodes.iter().map(|n| n.p).collect();
    let bb = crate::region::poly_bounds(&pts);
    let mut k = height / bb.h.max(1e-9);
    if have_canvas && !p.is_set("height") {
        // Keep the whole plant on the canvas.
        k = k.min(e.w * 0.9 / bb.w.max(1e-9));
    }
    let root = tree.nodes[0].p;
    for n in tree.nodes.iter_mut() {
        n.p = [base[0] + (n.p[0] - root[0]) * k, base[1] + (n.p[1] - root[1]) * k];
    }
    tree.normalize_births();
    let width = if p.is_set("width") { p.f("width") } else { height / 40.0 };
    let w = Widths { root: width, tip: width * 0.08, exponent: 2.3 };
    Ok(lines_value(&tree.lines(p.f("t"), w, p.i("smooth") as u32, 0)))
}
