//! Diffusion-limited aggregation: particles wander at random until they touch the
//! cluster and stick, building dendrites like frost ferns, mineral moss and coral.
//! And L-systems: rewriting rules drawn by a turtle, for plants and fractal branches.

use crate::colonize::{SMOOTH, T, canvas};
use crate::region::{Grid, Region, points};
use crate::tree::{ROOT, Tree, Widths, lines_value};
use doodla_core::op::{
    DefaultValue, MAX_BYTES, MAX_PIXELS, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value,
};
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
    // The distance grid has a cell of 2 x radius over the region plus a margin.
    let margin = 32.0 * r + 8.0 * r;
    let gx = ctx.check_count_f64(
        "distance grid width (region / radius)",
        (b.w + 2.0 * margin) / (2.0 * r) + 2.0,
        MAX_PIXELS,
    )?;
    let gy = ctx.check_count_f64(
        "distance grid height (region / radius)",
        (b.h + 2.0 * margin) / (2.0 * r) + 2.0,
        MAX_PIXELS,
    )?;
    let cells = ctx.check_grid("distance grid (region / radius, squared)", gx, gy, MAX_AGGREGATE_CELLS)?;
    ctx.check_alloc("distance grid", cells, std::mem::size_of::<f32>(), MAX_BYTES)?;
    let mut tree = Tree::default();
    // Seeds.
    let spacing = 2.0 * r;
    let edge_len = match edge.as_str() {
        "bottom" | "top" => b.w,
        "left" | "right" => b.h,
        "all" => 2.0 * (b.w + b.h),
        _ => 0.0,
    };
    ctx.check_count_f64("seeds along the edge (edge length / radius)", edge_len / spacing + 4.0, MAX_AGGREGATE_SEEDS)?;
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
    ctx.check_count("seed points", seeds.len(), MAX_AGGREGATE_SEEDS)?;
    if seeds.is_empty() {
        seeds.push([b.x + b.w * 0.5, b.y + b.h * 0.5]);
    }
    let from_edge = edge != "none";
    let mut cl = Cluster::new(b, r);
    for s in &seeds {
        cl.add(&mut tree, *s, ROOT, 0.0);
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
    // Walkers that gave up since the last one stuck: many in a row means nothing more
    // can grow (a region with no room, or one the cluster cannot reach).
    let mut misses = 0usize;
    let walk = Walk { region: &region, b, r, stick, drift, from_edge, center };
    // Walkers run in fixed-size batches against the cluster as it was, in parallel,
    // then stick in launch order; one that lands on a particle stuck earlier in the
    // same batch is dropped. Batches grow with the cluster.
    while stuck < target && launched < (target as u64) * 4 + 1000 && misses < MAX_MISSES {
        let batch = (stuck / 16).clamp(1, 256);
        let first = launched;
        launched += batch as u64;
        let nodes = &tree.nodes;
        let cl_ref = &cl;
        let results: Vec<Option<([f64; 2], u32)>> = doodla_core::par::map(batch, |k| {
            let mut rng = Rng::new(seed, first + k as u64);
            walk.run(&mut rng, extent, nodes, cl_ref)
        });
        let before = tree.nodes.len();
        for res in results {
            let Some((q, parent)) = res else {
                misses += 1;
                continue;
            };
            let mut clash = false;
            cl.fine.near(q, 2.0 * r, |id| {
                if id as usize >= roots.max(before) {
                    let o = tree.nodes[id as usize].p;
                    if (o[0] - q[0]).powi(2) + (o[1] - q[1]).powi(2) < (1.4 * r).powi(2) {
                        clash = true;
                    }
                }
            });
            if clash {
                continue;
            }
            // The first particle grows after the seeds, so t = 0 shows nothing.
            cl.add(&mut tree, q, parent, (stuck + 1) as f32);
            stuck += 1;
            misses = 0;
            extent = extent.max(((q[0] - center[0]).powi(2) + (q[1] - center[1]).powi(2)).sqrt());
            if stuck >= target {
                break;
            }
        }
    }
    tree.normalize_births();
    let width = if p.is_set("width") { p.f("width") } else { r * 6.0 };
    let w = Widths { root: width, tip: r * 0.9, exponent: 3.0 };
    lines_value(&tree.lines(p.f("progress"), w, p.i("smooth") as u32, 0)?, "aggregate")
}

/// Most cells in the distance grid.
const MAX_AGGREGATE_CELLS: usize = 16 * 1024 * 1024;
/// Most seed points.
const MAX_AGGREGATE_SEEDS: usize = 200_000;
/// Walkers in a row that may give up before aggregation stops.
const MAX_MISSES: usize = 2048;

/// The aggregate so far, indexed for walkers: particles in a fine grid, a distance
/// grid (to the nearest particle, up to a cap) kept up to date as particles stick,
/// and coarse occupancy for long jumps far away.
struct Cluster {
    fine: Grid,
    x0: f64,
    y0: f64,
    h: f64,
    nx: usize,
    ny: usize,
    cap: f32,
    dist: Vec<f32>,
    cc: f64,
    cnx: usize,
    cny: usize,
    coarse: Vec<u32>,
}

impl Cluster {
    fn new(b: doodla_core::Rect, r: f64) -> Self {
        let h = 2.0 * r;
        let cap = 32.0 * r;
        let margin = cap + 4.0 * h;
        let (x0, y0) = (b.x - margin, b.y - margin);
        let nx = ((b.w + 2.0 * margin) / h).ceil() as usize + 1;
        let ny = ((b.h + 2.0 * margin) / h).ceil() as usize + 1;
        let cc = cap;
        let cnx = ((b.w + 2.0 * margin) / cc).ceil() as usize + 1;
        let cny = ((b.h + 2.0 * margin) / cc).ceil() as usize + 1;
        Cluster {
            fine: Grid::new(b, margin, h),
            x0,
            y0,
            h,
            nx,
            ny,
            cap: cap as f32,
            dist: vec![cap as f32; nx * ny],
            cc,
            cnx,
            cny,
            coarse: vec![0; cnx * cny],
        }
    }

    fn add(&mut self, tree: &mut Tree, q: [f64; 2], parent: u32, birth: f32) -> u32 {
        let id = tree.push(q, parent, birth);
        self.fine.insert(q, id);
        let reach = self.cap as f64;
        let i0 = (((q[0] - reach - self.x0) / self.h).floor().max(0.0)) as usize;
        let j0 = (((q[1] - reach - self.y0) / self.h).floor().max(0.0)) as usize;
        let i1 = ((((q[0] + reach - self.x0) / self.h).ceil()) as usize).min(self.nx - 1);
        let j1 = ((((q[1] + reach - self.y0) / self.h).ceil()) as usize).min(self.ny - 1);
        for j in j0..=j1 {
            let cy = self.y0 + (j as f64 + 0.5) * self.h;
            for i in i0..=i1 {
                let cx = self.x0 + (i as f64 + 0.5) * self.h;
                let d = (((cx - q[0]).powi(2) + (cy - q[1]).powi(2)).sqrt() as f32).min(self.cap);
                let v = &mut self.dist[j * self.nx + i];
                if d < *v {
                    *v = d;
                }
            }
        }
        let ci = (((q[0] - self.x0) / self.cc).floor().max(0.0) as usize).min(self.cnx - 1);
        let cj = (((q[1] - self.y0) / self.cc).floor().max(0.0) as usize).min(self.cny - 1);
        self.coarse[cj * self.cnx + ci] += 1;
        id
    }

    /// A lower bound on the distance from `q` to the nearest particle center, and
    /// whether the bound is capped (nothing within the cap).
    #[inline]
    fn clearance(&self, q: [f64; 2]) -> (f64, bool) {
        let i = ((q[0] - self.x0) / self.h).floor();
        let j = ((q[1] - self.y0) / self.h).floor();
        if i < 0.0 || j < 0.0 || i as usize >= self.nx || j as usize >= self.ny {
            return (self.cap as f64, true);
        }
        let d = self.dist[j as usize * self.nx + i as usize];
        ((d as f64 - self.h * 0.7072).max(0.0), d >= self.cap)
    }

    /// Whether the coarse cells around `q` are all empty (nothing within one coarse cell).
    #[inline]
    fn far_from_all(&self, q: [f64; 2]) -> bool {
        let ci = ((q[0] - self.x0) / self.cc).floor() as isize;
        let cj = ((q[1] - self.y0) / self.cc).floor() as isize;
        for dj in -1..=1 {
            for di in -1..=1 {
                let (i, j) = (ci + di, cj + dj);
                if i >= 0
                    && j >= 0
                    && (i as usize) < self.cnx
                    && (j as usize) < self.cny
                    && self.coarse[j as usize * self.cnx + i as usize] > 0
                {
                    return false;
                }
            }
        }
        true
    }
}

/// The fixed settings of every walker.
struct Walk<'a> {
    region: &'a Region,
    b: doodla_core::Rect,
    r: f64,
    stick: f64,
    drift: [f64; 2],
    from_edge: bool,
    center: [f64; 2],
}

impl Walk<'_> {
    /// One walker: where it sticks and to which particle, or `None` if it gave up.
    fn run(&self, rng: &mut Rng, extent: f64, nodes: &[crate::tree::Node], cl: &Cluster) -> Option<([f64; 2], u32)> {
        let (b, r, center) = (self.b, self.r, self.center);
        let launch_r = extent + 12.0 * r;
        // Launch on a circle around the cluster while it fits in the region, else
        // anywhere in the region clear of the cluster.
        let fits = center[0] - launch_r >= b.x
            && center[0] + launch_r <= b.x + b.w
            && center[1] - launch_r >= b.y
            && center[1] + launch_r <= b.y + b.h;
        let launch = |rng: &mut Rng| {
            if self.from_edge || !fits {
                for _ in 0..64 {
                    let q = [b.x + rng.f64() * b.w, b.y + rng.f64() * b.h];
                    if self.region.contains(q[0], q[1]) && cl.clearance(q).0 > 4.0 * r {
                        return Some(q);
                    }
                }
                // No room found: give up rather than walk outside the region.
                None
            } else {
                let a = rng.f64() * TAU;
                Some([center[0] + a.cos() * launch_r, center[1] + a.sin() * launch_r])
            }
        };
        let mut q = launch(rng)?;
        let far = (launch_r * 2.5).max(b.w.max(b.h) * 0.25);
        let dm = (self.drift[0] * self.drift[0] + self.drift[1] * self.drift[1]).sqrt();
        for _ in 0..20_000 {
            let (clear, capped) = cl.clearance(q);
            let jump = if capped && cl.far_from_all(q) {
                cl.cc * 0.9
            } else if clear > 3.0 * r {
                clear - 2.0 * r
            } else {
                // Close: find the nearest particle exactly.
                let mut best = (f64::INFINITY, u32::MAX);
                cl.fine.near(q, 4.0 * r, |id| {
                    let o = nodes[id as usize].p;
                    let d = (o[0] - q[0]).powi(2) + (o[1] - q[1]).powi(2);
                    if d < best.0 || (d == best.0 && id < best.1) {
                        best = (d, id);
                    }
                });
                let d = best.0.sqrt();
                if d <= 2.0 * r * 1.05 {
                    if rng.f64() < self.stick {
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
                    2.0 * r
                }
            };
            // A random step, leaning with the drift (scaled so it never oversteps).
            let a = rng.f64() * TAU;
            let s = jump / (1.0 + dm);
            let nq = [q[0] + (a.cos() + self.drift[0]) * s, q[1] + (a.sin() + self.drift[1]) * s];
            if !self.region.contains(nq[0], nq[1]) {
                // The edge of the region holds walkers in.
                continue;
            }
            q = nq;
            if fits && !self.from_edge && ((q[0] - center[0]).powi(2) + (q[1] - center[1]).powi(2)).sqrt() > far {
                q = launch(rng)?;
            }
        }
        None
    }
}

// ---------------------------------------------------------------------------
// lsystem

/// Longest rewritten string.
const MAX_SYMBOLS: usize = 2_000_000;

/// Built-in plants: (name, axiom, rules, angle in degrees, iterations).
const PLANTS: [(&str, &str, &str, f64, u32); 6] = [
    ("weed", "A", "A=F[+A][-A]FA; F=FF", 24.0, 5),
    ("bush", "A", "A=F[+A]F[-A][A]; F=F", 21.0, 5),
    (
        "fern",
        "FFFF[+++!>>>>B][---!>>>>C]F(A",
        "A=F[+++!>>>B][---!>>>C]F([+++!>>>B][---!>>>C]>A; B=F)[++!>>D][--!>>D]>>B; C=F([++!>>D][--!>>D]>>C; D=F",
        22.0,
        7,
    ),
    ("seaweed", "A", "A=F[+A]F[-A]+A|F[-A]F[+A]-A", 16.0, 5),
    (
        "herb",
        "FF[(-!>>A][)+!>>A]A",
        "A=F(F[++!>>B][--!>>B]>A|F)F[--!>>B][++!>>B]>A; B=F[+!>>C][-!>>C]>>B; C=F[+!>E][-!>E]F; E=F",
        25.0,
        5,
    ),
    ("twig", "A", "A=F[+A][-A]", 28.0, 8),
];

/// L-system.
pub const LSYSTEM: OpSpec = OpSpec {
    name: "lsystem",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "Branches drawn by rewriting rules (an L-system): F draws forward, f moves, + and - turn, ( and ) \
          bend gently, > and < shorten or lengthen steps, ! thins branches, [ and ] start and end a branch, | \
          turns around; other letters only rewrite. Pick a built-in plant or write your own axiom and rules. The \
          result is scaled to height and stands on base. Returns tapered lines, a list of (n, 3) arrays of x, y \
          and width.",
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
    // Turns wrap to half a revolution either way, so a huge angle cannot overflow the heading.
    let angle = if p.is_set("angle") { p.angle("angle") } else { deg.to_radians() };
    let angle = if angle.abs() > PI { (angle + PI).rem_euclid(TAU) - PI } else { angle };
    // Rewrite.
    let mut s: Vec<char> = axiom.chars().collect();
    let too_long = || Error::value("lsystem: the string grew past two million symbols; use fewer iterations");
    if s.len() > MAX_SYMBOLS {
        return Err(too_long());
    }
    for it in 0..iters {
        let mut next = Vec::with_capacity(s.len().saturating_mul(3).min(MAX_SYMBOLS));
        for (k, &c) in s.iter().enumerate() {
            match rules.iter().find(|r| r.0 == c) {
                Some((_, alts)) => {
                    let pick = if alts.len() == 1 {
                        0
                    } else {
                        (unit_f64(hash2(seed, it as i64, k as i64)) * alts.len() as f64) as usize % alts.len()
                    };
                    if next.len() + alts[pick].len() > MAX_SYMBOLS {
                        return Err(too_long());
                    }
                    next.extend(alts[pick].chars());
                }
                None => next.push(c),
            }
            if next.len() > MAX_SYMBOLS {
                return Err(too_long());
            }
        }
        s = next;
    }
    // Draw with a turtle in unit steps.
    let jitter = p.f("jitter");
    let droop = p.f("droop");
    let mut tree = Tree::default();
    let h0 = p.angle("heading");
    let mut stack: Vec<(u32, [f64; 2], f64, u32, f64, f64)> = Vec::new();
    let mut at = tree.push([0.0, 0.0], ROOT, 0.0);
    let mut pos = [0.0f64, 0.0];
    let mut heading = h0;
    let mut depth = 0u32;
    let mut step_scale = 1.0f64;
    let mut width_scale = 1.0f64;
    let mut steps_from_root: Vec<u32> = vec![0];
    for (k, &c) in s.iter().enumerate() {
        if heading.abs() > 1e6 {
            heading = heading.rem_euclid(TAU);
        }
        let h = hash2(seed ^ 0x15, k as i64, 3);
        let jit = |m: f64| (unit_f64(h.rotate_left(m as u32)) - 0.5) * 2.0 * jitter;
        match c {
            'F' | 'G' => {
                // Steer toward (or away from) straight down as depth grows.
                let down = PI / 2.0;
                let mut diff = (down - heading + PI).rem_euclid(TAU) - PI;
                diff *= droop * 0.03 * depth as f64;
                heading += diff;
                let len = step_scale * (1.0 + 0.3 * jit(7.0));
                pos = [pos[0] + heading.cos() * len, pos[1] + heading.sin() * len];
                let parent_steps = steps_from_root[at as usize];
                at = tree.push(pos, at, (parent_steps + 1) as f32);
                tree.nodes[at as usize].weight = width_scale as f32;
                steps_from_root.push(parent_steps + 1);
            }
            'f' => {
                let len = step_scale;
                pos = [pos[0] + heading.cos() * len, pos[1] + heading.sin() * len];
                at = tree.push(pos, ROOT, 0.0);
                steps_from_root.push(0);
            }
            '+' => heading += angle * (1.0 + 0.4 * jit(13.0)),
            '-' => heading -= angle * (1.0 + 0.4 * jit(19.0)),
            '(' => heading += angle * 0.16 * (1.0 + 0.35 * jit(23.0)),
            ')' => heading -= angle * 0.16 * (1.0 + 0.35 * jit(29.0)),
            '>' => step_scale *= 0.87,
            '<' => step_scale *= 1.15,
            '!' => width_scale *= 0.78,
            '|' => heading += PI,
            '[' => {
                stack.push((at, pos, heading, depth, step_scale, width_scale));
                depth += 1;
            }
            ']' => {
                if let Some((a, q, hd, d, sc, wc)) = stack.pop() {
                    at = a;
                    pos = q;
                    heading = hd;
                    depth = d;
                    step_scale = sc;
                    width_scale = wc;
                }
            }
            _ => {}
        }
    }
    if tree.nodes.len() < 2 {
        return Err(Error::value("lsystem: the rules draw nothing (use F to draw)"));
    }
    // Fit: scale to height and stand the root on base.
    let e = ctx.canvas;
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
    lines_value(&tree.lines(p.f("progress"), w, p.i("smooth") as u32, 0)?, "lsystem")
}
