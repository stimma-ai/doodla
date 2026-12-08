//! Space colonization: branches grow toward scattered attraction points, each point
//! pulling on the nearest branch tip until a branch reaches it. Trees, roots, leaf
//! veins and river networks are this one process with different shapes to fill.

use crate::region::{Grid, MAX_SCATTER, Region, point, points};
use crate::tree::{ROOT, Tree, Widths, lines_value};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value, check_count_f64};
use doodla_core::rng::{hash2, unit_f64};
use doodla_core::{Error, Rect, Result};
use std::f64::consts::PI;

/// Everything one colonization run needs, in document units.
#[derive(Clone, Debug)]
pub struct Colonize {
    /// Start points and their initial directions (unit vectors).
    pub roots: Vec<([f64; 2], [f64; 2])>,
    /// Points the branches grow toward.
    pub attractors: Vec<[f64; 2]>,
    /// Segment length.
    pub step: f64,
    /// How far an attraction point pulls.
    pub reach: f64,
    /// A point is reached (and removed) within this distance.
    pub kill: f64,
    /// A steady pull added to every growth direction (gravity, light), per unit.
    pub tropism: [f64; 2],
    /// Random turn per step, radians.
    pub wander: f64,
    /// Where growth may not go.
    pub avoid: Option<Region>,
    /// Bound on the work.
    pub max_nodes: usize,
    /// Random seed.
    pub seed: u64,
}

#[inline]
fn norm(v: [f64; 2]) -> Option<[f64; 2]> {
    let m = (v[0] * v[0] + v[1] * v[1]).sqrt();
    (m > 1e-12).then(|| [v[0] / m, v[1] / m])
}

#[inline]
fn rotate(v: [f64; 2], a: f64) -> [f64; 2] {
    let (s, c) = a.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

/// Runs space colonization and returns the grown tree (births in growth order, 0..1).
pub fn grow(c: &Colonize) -> Tree {
    let mut tree = Tree::default();
    let mut all = c.attractors.clone();
    all.extend(c.roots.iter().map(|r| r.0));
    let b = crate::region::poly_bounds(&all);
    let mut grid = Grid::new(b, c.reach * 2.0 + c.step * 4.0, c.reach.max(c.step));
    // Trunks: the newest node of each root and its heading, while nothing pulls on it.
    let mut heads: Vec<(u32, [f64; 2])> = Vec::new();
    for r in &c.roots {
        let id = tree.push(r.0, ROOT, 0.0);
        grid.insert(r.0, id);
        heads.push((id, norm(r.1).unwrap_or([0.0, -1.0])));
    }
    let mut live: Vec<[f64; 2]> = c.attractors.clone();
    let reach2 = c.reach * c.reach;
    let kill2 = c.kill * c.kill;
    let min_gap2 = (c.step * 0.45).powi(2);
    let mut iter = 0u32;
    let mut stuck = 0;
    while !live.is_empty() && tree.nodes.len() < c.max_nodes && iter < 100_000 {
        iter += 1;
        // Nearest node to each live attraction point.
        let nodes = &tree.nodes;
        let found: Vec<(u32, f64)> = doodla_core::par::map(live.len(), |k| {
            let a = live[k];
            let mut best = (u32::MAX, f64::INFINITY);
            grid.near(a, c.reach, |id| {
                let p = nodes[id as usize].p;
                let d = (p[0] - a[0]).powi(2) + (p[1] - a[1]).powi(2);
                if d < best.1 || (d == best.1 && id < best.0) {
                    best = (id, d);
                }
            });
            best
        });
        // Pulls, summed per node in a fixed order.
        let mut pulls: Vec<(u32, [f64; 2])> = Vec::new();
        let mut keep = Vec::with_capacity(live.len());
        for (k, &(id, d2)) in found.iter().enumerate() {
            if d2 <= kill2 {
                continue;
            }
            keep.push(live[k]);
            if id != u32::MAX && d2 <= reach2 {
                let p = tree.nodes[id as usize].p;
                if let Some(v) = norm([live[k][0] - p[0], live[k][1] - p[1]]) {
                    pulls.push((id, v));
                }
            }
        }
        live = keep;
        let before = tree.nodes.len();
        if pulls.is_empty() {
            // Nothing in reach yet: trunks keep growing, bending a little toward the
            // nearest remaining point.
            let mut moved = false;
            for h in heads.iter_mut() {
                let p = tree.nodes[h.0 as usize].p;
                let near = live
                    .iter()
                    .min_by(|a, b| {
                        let da = (a[0] - p[0]).powi(2) + (a[1] - p[1]).powi(2);
                        let db = (b[0] - p[0]).powi(2) + (b[1] - p[1]).powi(2);
                        da.total_cmp(&db)
                    })
                    .copied();
                let Some(t) = near else { continue };
                let to = norm([t[0] - p[0], t[1] - p[1]]).unwrap_or(h.1);
                let jitter = (unit_f64(hash2(c.seed, iter as i64, h.0 as i64)) - 0.5) * c.wander;
                let dir = norm([h.1[0] * 0.85 + to[0] * 0.15, h.1[1] * 0.85 + to[1] * 0.15]).unwrap_or(h.1);
                let dir = rotate(dir, jitter * 0.5);
                let q = [p[0] + dir[0] * c.step, p[1] + dir[1] * c.step];
                if c.avoid.as_ref().is_some_and(|r| r.touches_segment(p, q)) {
                    continue;
                }
                let id = tree.push(q, h.0, iter as f32);
                grid.insert(q, id);
                *h = (id, dir);
                moved = true;
            }
            if !moved {
                break;
            }
            continue;
        }
        pulls.sort_by_key(|p| p.0);
        let mut i = 0;
        while i < pulls.len() {
            let id = pulls[i].0;
            let mut sum = [0.0, 0.0];
            while i < pulls.len() && pulls[i].0 == id {
                sum[0] += pulls[i].1[0];
                sum[1] += pulls[i].1[1];
                i += 1;
            }
            let node = tree.nodes[id as usize];
            let mut dir = match norm(sum) {
                Some(d) => d,
                None => continue,
            };
            dir = norm([dir[0] + c.tropism[0], dir[1] + c.tropism[1]]).unwrap_or(dir);
            let jitter = (unit_f64(hash2(c.seed, iter as i64, id as i64)) - 0.5) * c.wander;
            dir = rotate(dir, jitter);
            let q = [node.p[0] + dir[0] * c.step, node.p[1] + dir[1] * c.step];
            if c.avoid.as_ref().is_some_and(|r| r.touches_segment(node.p, q)) {
                continue;
            }
            // Skip a step that lands on an existing node (two pulls cancelling out).
            let mut crowded = false;
            grid.near(q, c.step, |o| {
                let p = tree.nodes[o as usize].p;
                if (p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2) < min_gap2 {
                    crowded = true;
                }
            });
            if crowded {
                continue;
            }
            let nid = tree.push(q, id, iter as f32);
            grid.insert(q, nid);
        }
        if tree.nodes.len() == before {
            stuck += 1;
            if stuck > 3 {
                break;
            }
        } else {
            stuck = 0;
        }
    }
    tree.births_by_rank();
    tree
}

// ---------------------------------------------------------------------------
// Shared parameters

pub(crate) const T: ParamSpec = ParamSpec::float("progress", 1.0)
    .range(0.0, 1.0)
    .sweep(0.1, 1.0)
    .doc("Growth progress: 0 nothing yet, 1 fully grown.");
pub(crate) const SMOOTH: ParamSpec =
    ParamSpec::int("smooth", 2).range(0.0, 5.0).doc("Corner-rounding passes on each branch line.");
pub(crate) const WANDER: ParamSpec = ParamSpec::angle("wander", 0.2)
    .range(0.0, 3.0)
    .sweep(0.0, 1.5)
    .doc("Random turn at each step, radians or '10deg': 0 grows straight toward the points, higher wiggles.");
pub(crate) const AVOID: ParamSpec = ParamSpec::new("avoid", ParamKind::Any, DefaultValue::None)
    .doc("Where branches may not grow: a Layer (its alpha), a Field (above 0.5) or a polygon.");

/// The whole document the generator fills, or an error naming the op when there is
/// none. During a region render this is still the full document (`ctx.canvas`), so
/// the region shows exactly the branches of the full render.
pub(crate) fn canvas(ctx: &OpCtx, op: &str) -> Result<Rect> {
    let e = ctx.canvas;
    if e.w <= 0.0 || e.h <= 0.0 {
        return Err(Error::type_(format!("{op}() needs a canvas: call it inside a program, or pass like=<layer>")));
    }
    Ok(e)
}

fn widths(p: &Params, root: f64, exponent: f64) -> Widths {
    let root = if p.is_set("width") { p.f("width") } else { root };
    let tip = if p.is_set("tip_width") { p.f("tip_width") } else { root * 0.04 };
    Widths { root, tip, exponent }
}

fn avoid(p: &Params, op: &str) -> Result<Option<Region>> {
    Region::from_value(p.get("avoid"), &format!("{op}: avoid"))
}

const MAX_NODES: usize = 400_000;

// ---------------------------------------------------------------------------
// tree

/// A tree.
pub const TREE: OpSpec = OpSpec {
    name: "tree",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A tree grown by space colonization: a trunk rises from base and branches out to fill a crown. \
          Returns tapered branch lines, a list of (n, 3) arrays of x, y and width, for draw_branches() \
          (leaves and blossoms at the tips) or the pen and brush strokes (use the width as pressure). Example: \
          `p.draw_branches(dd.tree(base=(250, 480), height=300), leaves=0.8)` plants a leafy tree there.",
    params: &[
        ParamSpec::new("base", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) where the trunk meets the ground. Default: bottom center of the canvas."),
        ParamSpec::length("height", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Height of the tree. Default: 85% of the space above base."),
        ParamSpec::length("spread", 0.0).optional().range(0.0, 1e6).doc("Crown width. Default: 0.9 x height."),
        ParamSpec::new("crown", ParamKind::Any, DefaultValue::None)
            .doc("The crown's shape instead of an ellipse: a Layer, a Field or a polygon."),
        ParamSpec::float("branches", 1.0)
            .range(0.05, 8.0)
            .sweep(0.3, 3.0)
            .doc("How finely branched: about the number of tips relative to a typical tree."),
        ParamSpec::float("twigs", 0.6)
            .range(0.0, 3.0)
            .sweep(0.0, 1.5)
            .doc("Fine side twigs along the outer branches: 0 none, 1 dense."),
        ParamSpec::float("trunk", 0.35)
            .range(0.0, 0.9)
            .sweep(0.1, 0.6)
            .doc("Share of the height that is bare trunk below the crown."),
        ParamSpec::float("upward", 0.25)
            .range(-1.0, 1.0)
            .sweep(-0.5, 0.8)
            .doc("Pull toward the light: higher grows upright branches, negative weeping ones."),
        WANDER,
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Trunk width. Default: height / 22."),
        ParamSpec::length("tip_width", 0.0).optional().range(0.0, 1e6).doc("Twig width. Default: 4% of width."),
        AVOID,
        T,
        SMOOTH,
        ParamSpec::seed("seed"),
    ],
    run: tree_op,
};

fn tree_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "tree")?;
    let base = if p.is_set("base") { point(p.get("base"), "tree: base")? } else { [e.x + e.w * 0.5, e.y + e.h * 0.97] };
    let height = if p.is_set("height") { p.f("height") } else { (base[1] - e.y) * 0.85 };
    let spread = if p.is_set("spread") { p.f("spread") } else { height * 0.9 };
    let trunk = p.f("trunk");
    let crown = match Region::from_value(p.get("crown"), "tree: crown")? {
        Some(r) => r,
        None => {
            let ch = height * (1.0 - trunk);
            Region::Ellipse([base[0], base[1] - height + ch * 0.5], [spread * 0.5, ch * 0.5])
        }
    };
    let cb = crown.bounds();
    let size = (cb.w * cb.h).sqrt().max(1e-6);
    let spacing = size / (40.0 * p.f("branches").sqrt());
    let seed = p.seed("seed");
    let up = p.f("upward");
    // Clumps of foliage: thin the points out where a coarse noise is low.
    let noise = doodla_core::noise::Noise::new(seed ^ 0xc1u64);
    let clump = cb.w.max(cb.h) / 4.0;
    let attractors = crown
        .scatter(spacing, seed, "tree")?
        .into_iter()
        .filter(|a| a[0] >= e.x && a[0] <= e.x + e.w && a[1] >= e.y && a[1] <= e.y + e.h)
        .filter(|a| {
            let n = noise.value2(a[0] / clump, a[1] / clump) as f64;
            let keep = 0.6 + 0.7 * n;
            unit_f64(hash2(seed ^ 0xf011a6e, (a[0] * 7.0) as i64, (a[1] * 7.0) as i64)) < keep
        })
        .collect();
    let c = Colonize {
        roots: vec![(base, [0.0, -1.0])],
        attractors,
        step: spacing * 0.5,
        reach: spacing * 3.5,
        kill: spacing * 1.0,
        tropism: [0.0, -up * 0.6],
        wander: p.angle("wander"),
        avoid: avoid(p, "tree")?,
        max_nodes: MAX_NODES,
        seed,
    };
    let mut tree = grow(&c);
    let twigs = p.f("twigs");
    if twigs > 0.0 {
        tree.add_twigs(spacing * 1.6 / twigs, spacing * 2.2, 0.75, 6.0, 2, [0.0, -up], seed ^ 0x7419);
    }
    let w = widths(p, height / 22.0, 2.3);
    lines_value(&tree.lines(p.f("progress"), w, p.i("smooth") as u32, 3)?, "tree")
}

// ---------------------------------------------------------------------------
// roots

/// Roots.
pub const ROOTS: OpSpec = OpSpec {
    name: "roots",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "Roots spreading down and out from a point into the ground (or any shape), by space colonization. \
          Returns tapered lines, a list of (n, 3) arrays of x, y and width.",
    params: &[
        ParamSpec::new("base", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) where the roots start. Default: top center of the canvas."),
        ParamSpec::length("depth", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("How deep they reach. Default: 85% of the space below base."),
        ParamSpec::length("spread", 0.0).optional().range(0.0, 1e6).doc("How wide they reach. Default: 1.4 x depth."),
        ParamSpec::new("inside", ParamKind::Any, DefaultValue::None)
            .doc("The soil's shape instead of a half ellipse: a Layer, a Field or a polygon."),
        ParamSpec::float("branches", 1.0).range(0.05, 8.0).sweep(0.3, 3.0).doc("How finely branched."),
        ParamSpec::float("downward", 0.2).range(-1.0, 1.0).sweep(-0.3, 0.8).doc("Pull of gravity on the roots."),
        WANDER,
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Width at the base. Default: depth / 18."),
        ParamSpec::length("tip_width", 0.0).optional().range(0.0, 1e6).doc("Width of the finest roots."),
        AVOID,
        T,
        SMOOTH,
        ParamSpec::seed("seed"),
    ],
    run: roots_op,
};

fn roots_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "roots")?;
    let base =
        if p.is_set("base") { point(p.get("base"), "roots: base")? } else { [e.x + e.w * 0.5, e.y + e.h * 0.03] };
    let depth = if p.is_set("depth") { p.f("depth") } else { (e.y + e.h - base[1]) * 0.85 };
    let spread = if p.is_set("spread") { p.f("spread") } else { depth * 1.4 };
    let region = match Region::from_value(p.get("inside"), "roots: inside")? {
        Some(r) => r,
        None => {
            // The lower half of an ellipse centered on the base.
            let n = 64;
            let poly = (0..=n)
                .map(|k| {
                    let a = PI * k as f64 / n as f64;
                    [base[0] + a.cos() * spread * 0.5, base[1] + a.sin() * depth]
                })
                .collect();
            Region::Polygon(poly)
        }
    };
    let rb = region.bounds();
    let size = (rb.w * rb.h).sqrt().max(1e-6);
    let spacing = size / (24.0 * p.f("branches").sqrt());
    let seed = p.seed("seed");
    let on_canvas = Region::Rect(e);
    let c = Colonize {
        roots: vec![(base, [0.0, 1.0])],
        attractors: region
            .scatter(spacing, seed, "roots")?
            .into_iter()
            .filter(|a| on_canvas.contains(a[0], a[1]))
            .collect(),
        step: spacing * 0.5,
        reach: spacing * 3.5,
        kill: spacing * 1.0,
        tropism: [0.0, p.f("downward") * 0.6],
        wander: p.angle("wander"),
        avoid: avoid(p, "roots")?,
        max_nodes: MAX_NODES,
        seed,
    };
    let tree = grow(&c);
    let w = widths(p, depth / 18.0, 2.2);
    lines_value(&tree.lines(p.f("progress"), w, p.i("smooth") as u32, 3)?, "roots")
}

// ---------------------------------------------------------------------------
// veins

/// The outline of a leaf: a pointed blade from `base` to `tip`, `width` across.
pub fn leaf_outline(base: [f64; 2], tip: [f64; 2], width: f64, n: usize) -> Vec<[f64; 2]> {
    let (dx, dy) = (tip[0] - base[0], tip[1] - base[1]);
    let len = (dx * dx + dy * dy).sqrt().max(1e-9);
    let (ux, uy) = (dx / len, dy / len);
    let (nx, ny) = (-uy, ux);
    let mut out = Vec::with_capacity(2 * n);
    for side in [1.0, -1.0] {
        for k in 0..n {
            let s = if side > 0.0 { k as f64 / n as f64 } else { 1.0 - k as f64 / n as f64 };
            // Widest a little below the middle, rounded at the base, pointed at the tip.
            let half = 0.5 * width * (PI * s.powf(0.8)).sin().powf(0.85) * (1.0 - 0.15 * s);
            let (px, py) = (base[0] + ux * len * s, base[1] + uy * len * s);
            out.push([px + nx * half * side, py + ny * half * side]);
        }
    }
    out
}

/// Leaf veins.
pub const VEINS: OpSpec = OpSpec {
    name: "veins",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "Leaf venation: a midrib from the stem with veins branching out to fill the blade, by space \
          colonization. Give a leaf by base and tip (and width), or any shape. Returns tapered lines, a list of \
          (n, 3) arrays of x, y and width; leaf_outline() gives the matching blade.",
    params: &[
        ParamSpec::new("base", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) where the stem meets the leaf. Default: near the bottom of the canvas."),
        ParamSpec::new("tip", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) of the leaf's tip. Default: near the top."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Blade width. Default: half the length."),
        ParamSpec::new("shape", ParamKind::Any, DefaultValue::None)
            .doc("Any blade shape instead (a Layer, a Field or a polygon); veins start at base."),
        ParamSpec::float("density", 1.0).range(0.1, 8.0).sweep(0.4, 3.0).doc("How many veins: higher is finer."),
        WANDER,
        ParamSpec::length("vein_width", 0.0).optional().range(0.0, 1e6).doc("Midrib width. Default: length / 60."),
        T,
        SMOOTH,
        ParamSpec::seed("seed"),
    ],
    run: veins_op,
};

fn veins_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "veins")?;
    let base =
        if p.is_set("base") { point(p.get("base"), "veins: base")? } else { [e.x + e.w * 0.5, e.y + e.h * 0.92] };
    let tip = if p.is_set("tip") { point(p.get("tip"), "veins: tip")? } else { [e.x + e.w * 0.5, e.y + e.h * 0.06] };
    let len = ((tip[0] - base[0]).powi(2) + (tip[1] - base[1]).powi(2)).sqrt().max(1e-6);
    let width = if p.is_set("width") { p.f("width") } else { len * 0.5 };
    let region = match Region::from_value(p.get("shape"), "veins: shape")? {
        Some(r) => r,
        None => Region::Polygon(leaf_outline(base, tip, width * 0.94, 48)),
    };
    let rb = region.bounds();
    let size = (rb.w * rb.h).sqrt().max(1e-6);
    let spacing = size / (34.0 * p.f("density").sqrt());
    let seed = p.seed("seed");
    let dir = [(tip[0] - base[0]) / len, (tip[1] - base[1]) / len];
    let c = Colonize {
        roots: vec![(base, dir)],
        attractors: region.scatter(spacing, seed, "veins")?,
        step: spacing * 0.45,
        reach: spacing * 2.5,
        kill: spacing * 0.8,
        tropism: [dir[0] * 0.15, dir[1] * 0.15],
        wander: p.angle("wander") * 0.5,
        avoid: None,
        max_nodes: MAX_NODES,
        seed,
    };
    let tree = grow(&c);
    let root = if p.is_set("vein_width") { p.f("vein_width") } else { len / 60.0 };
    let w = Widths { root, tip: root * 0.12, exponent: 1.6 };
    lines_value(&tree.lines(p.f("progress"), w, p.i("smooth") as u32, 3)?, "veins")
}

// ---------------------------------------------------------------------------
// rivers

/// River networks.
pub const RIVERS: OpSpec = OpSpec {
    name: "rivers",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A river network draining a region to its mouths: tributaries join into ever wider rivers. \
          Returns tapered lines (width grows with the area drained), a list of (n, 3) arrays of x, y and width.",
    params: &[
        ParamSpec::new("mouths", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) or a list of points where rivers leave the region. Default: one at the bottom center."),
        ParamSpec::new("inside", ParamKind::Any, DefaultValue::None)
            .doc("The land drained (a Layer, a Field or a polygon). Default: the canvas."),
        ParamSpec::float("density", 1.0).range(0.1, 8.0).sweep(0.3, 3.0).doc("How many streams: higher is finer."),
        ParamSpec::float("meander", 0.5).range(0.0, 3.0).sweep(0.0, 1.5).doc("How much the streams wind."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Width at the mouth. Default: size / 60."),
        ParamSpec::length("tip_width", 0.0).optional().range(0.0, 1e6).doc("Width of the smallest streams."),
        AVOID,
        T,
        SMOOTH,
        ParamSpec::seed("seed"),
    ],
    run: rivers_op,
};

fn rivers_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "rivers")?;
    let region = Region::from_value(p.get("inside"), "rivers: inside")?.unwrap_or(Region::Rect(e));
    let rb = region.bounds();
    let mouths = if p.is_set("mouths") {
        points(p.get("mouths"), "rivers: mouths")?
    } else {
        vec![[rb.x + rb.w * 0.5, rb.y + rb.h]]
    };
    let size = (rb.w * rb.h).sqrt().max(1e-6);
    let spacing = size / (30.0 * p.f("density").sqrt());
    let seed = p.seed("seed");
    let center = [rb.x + rb.w * 0.5, rb.y + rb.h * 0.5];
    let roots =
        mouths.iter().map(|m| (*m, norm([center[0] - m[0], center[1] - m[1]]).unwrap_or([0.0, -1.0]))).collect();
    let c = Colonize {
        roots,
        attractors: region.scatter(spacing, seed, "rivers")?,
        step: spacing * 0.4,
        reach: spacing * 3.0,
        kill: spacing * 0.9,
        tropism: [0.0, 0.0],
        wander: p.f("meander") * 0.8,
        avoid: avoid(p, "rivers")?,
        max_nodes: MAX_NODES,
        seed,
    };
    let tree = grow(&c);
    let w = widths(p, size / 60.0, 2.0);
    let w = Widths { tip: if p.is_set("tip_width") { w.tip } else { w.root * 0.06 }, ..w };
    lines_value(&tree.lines(p.f("progress"), w, p.i("smooth") as u32, 3)?, "rivers")
}

// ---------------------------------------------------------------------------
// colonize (general)

/// General space colonization.
pub const COLONIZE: OpSpec = OpSpec {
    name: "colonize",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "Branches grown by space colonization from start points toward attraction points: given points, or \
          points scattered inside a shape or along a path. The general form of tree(), roots(), veins() and \
          rivers(). Returns tapered lines, a list of (n, 3) arrays of x, y and width.",
    params: &[
        ParamSpec::new("start", ParamKind::Any, DefaultValue::Required).doc("(x, y) or a list of points to grow from."),
        ParamSpec::new("toward", ParamKind::Any, DefaultValue::None).doc("Attraction points as (n, 2), used as given."),
        ParamSpec::new("inside", ParamKind::Any, DefaultValue::None)
            .doc("Scatter attraction points in this shape (a Layer, a Field or a polygon)."),
        ParamSpec::new("along", ParamKind::Any, DefaultValue::None)
            .doc("Scatter attraction points in a band around this path ((n, 2) points)."),
        ParamSpec::length("band", 30.0).range(0.0, 1e6).doc("Width of the band around along."),
        ParamSpec::length("spacing", 20.0).range(0.01, 1e6).sweep(5.0, 60.0).doc("Distance between scattered points."),
        ParamSpec::angle("direction", -PI / 2.0).doc("Initial heading of every start, radians (default up)."),
        ParamSpec::float("reach", 5.0)
            .range(1.0, 50.0)
            .sweep(2.0, 12.0)
            .doc("How far a point pulls, in spacings: larger gives longer, straighter branches."),
        ParamSpec::angle("pull_angle", -PI / 2.0).doc("Direction of a steady pull such as light or gravity."),
        ParamSpec::float("pull", 0.0).range(-2.0, 2.0).sweep(0.0, 1.0).doc("Strength of the steady pull."),
        WANDER,
        ParamSpec::length("width", 6.0).range(0.0, 1e6).doc("Width at the start."),
        ParamSpec::length("tip_width", 0.6).range(0.0, 1e6).doc("Width at the tips."),
        AVOID,
        T,
        SMOOTH,
        ParamSpec::seed("seed"),
    ],
    run: colonize_op,
};

fn colonize_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let seed = p.seed("seed");
    let spacing = p.f("spacing");
    let starts = points(p.get("start"), "colonize: start")?;
    ctx.check_count("start points", starts.len(), MAX_NODES)?;
    let mut attractors = Vec::new();
    if p.is_set("toward") {
        attractors.extend(points(p.get("toward"), "colonize: toward")?);
    }
    if let Some(r) = Region::from_value(p.get("inside"), "colonize: inside")? {
        attractors.extend(r.scatter(spacing, seed, "colonize")?);
    }
    if p.is_set("along") {
        let path = doodla_fields::util::parse_line(p.get("along"), "colonize: along")?;
        attractors.extend(band_points(&path, p.f("band"), spacing, seed)?);
    }
    ctx.check_count("attraction points", attractors.len(), MAX_SCATTER)?;
    if attractors.is_empty() {
        if ctx.canvas.w > 0.0 && ctx.canvas.h > 0.0 {
            attractors = Region::Rect(ctx.canvas).scatter(spacing, seed, "colonize")?;
        } else {
            return Err(Error::type_("colonize() needs toward=, inside= or along= (or a canvas to fill)"));
        }
    }
    let a = p.angle("direction");
    let pa = p.angle("pull_angle");
    let pull = p.f("pull") * 0.6;
    let c = Colonize {
        roots: starts.iter().map(|s| (*s, [a.cos(), a.sin()])).collect(),
        attractors,
        step: spacing * 0.5,
        reach: spacing * p.f("reach"),
        kill: spacing * 1.1,
        tropism: [pa.cos() * pull, pa.sin() * pull],
        wander: p.angle("wander"),
        avoid: avoid(p, "colonize")?,
        max_nodes: MAX_NODES,
        seed,
    };
    let tree = grow(&c);
    let w = Widths { root: p.f("width"), tip: p.f("tip_width"), exponent: 2.2 };
    lines_value(&tree.lines(p.f("progress"), w, p.i("smooth") as u32, 3)?, "colonize")
}

/// Points scattered in a band `band` wide around a path.
pub fn band_points(path: &[[f64; 2]], band: f64, spacing: f64, seed: u64) -> Result<Vec<[f64; 2]>> {
    let mut out = Vec::new();
    let half = band * 0.5;
    let mut k = 0i64;
    let across = (band / spacing).ceil().max(1.0);
    let length: f64 = path.windows(2).map(|s| ((s[1][0] - s[0][0]).powi(2) + (s[1][1] - s[0][1]).powi(2)).sqrt()).sum();
    let along = (length / spacing).ceil() + path.len() as f64;
    check_count_f64("colonize", "points in the band along the path", along * across, MAX_SCATTER)?;
    for s in path.windows(2) {
        let (a, b) = (s[0], s[1]);
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        if len < 1e-9 {
            continue;
        }
        let (ux, uy) = ((b[0] - a[0]) / len, (b[1] - a[1]) / len);
        let n_along = (len / spacing).ceil() as i64;
        let n_across = (band / spacing).ceil().max(1.0) as i64;
        for i in 0..n_along {
            for j in 0..n_across {
                k += 1;
                let h = hash2(seed, k, 91);
                let t = (i as f64 + unit_f64(h)) * spacing;
                let o = -half + (j as f64 + unit_f64(h.rotate_left(27))) * spacing;
                if t > len || o > half {
                    continue;
                }
                out.push([a[0] + ux * t - uy * o, a[1] + uy * t + ux * o]);
            }
        }
    }
    Ok(out)
}
