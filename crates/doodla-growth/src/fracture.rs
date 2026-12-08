//! Frost and cracks: structures that grow step by step until they run into each
//! other or the edge of their region.

use crate::colonize::{T, canvas};
use crate::region::{Grid, Region, point};
use crate::tree::{Line, ROOT, Tree, Widths, lines_value};
use doodla_core::Result;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{Rng, hash2, unit_f64};
use std::f64::consts::{PI, TAU};

fn rot(v: [f64; 2], a: f64) -> [f64; 2] {
    let (s, c) = a.sin_cos();
    [v[0] * c - v[1] * s, v[0] * s + v[1] * c]
}

fn dist2(a: [f64; 2], b: [f64; 2]) -> f64 {
    (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)
}

// ---------------------------------------------------------------------------
// frost

/// Frost.
pub const FROST: OpSpec = OpSpec {
    name: "frost",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "Frost on glass: feathery ice crystals growing in from the edges and from scattered specks, branching \
          at sixty degrees until they meet. Draw white on a dark or blue ground. Returns tapered lines, a list of \
          (n, 3) arrays of x, y and width. Example: `p.draw_branches(dd.frost(corners=True), color='white', \
          fade=0.5)` is frost creeping in from the corners.",
    params: &[
        ParamSpec::new("inside", ParamKind::Any, DefaultValue::None)
            .doc("The pane (a Layer, a Field or a polygon). Default: the canvas."),
        ParamSpec::length("scale", 0.0)
            .optional()
            .range(1e-3, 1e6)
            .doc("Length of a typical crystal. Default: a quarter of the pane's shorter side."),
        ParamSpec::float("from_edges", 0.7)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much grows in from the edges, 0..1."),
        ParamSpec::bool("corners", false)
            .doc("Grow only from the corners, creeping inward and leaving the middle clear."),
        ParamSpec::float("specks", 0.4).optional().range(0.0, 3.0).sweep(0.0, 1.5).doc(
            "How many crystals start from specks in the middle (six-armed stars). Default: 0.4, or 0 with corners.",
        ),
        ParamSpec::float("feathery", 0.6)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How densely the crystals branch: 0 bare needles, 1 dense feathers."),
        ParamSpec::angle("branch_angle", PI / 3.0).doc("Angle of side branches (ice branches at sixty degrees)."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Width at the crystal roots. Default: scale / 60."),
        T,
        ParamSpec::seed("seed"),
    ],
    run: frost_op,
};

/// Most nodes in one frost.
const MAX_FROST_NODES: usize = 130_000;

struct Tip {
    node: u32,
    dir: [f64; 2],
    level: u32,
    max_level: u32,
    total: i32,
    left: i32,
    since: u32,
    period: u32,
    curl: f64,
    side: f64,
    weight: f32,
    paired: bool,
}

fn frost_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "frost")?;
    let region = Region::from_value(p.get("inside"), "frost: inside")?.unwrap_or(Region::Rect(e));
    let b = region.bounds();
    let scale = if p.is_set("scale") { p.f("scale") } else { b.w.min(b.h) * 0.25 };
    if !(scale > 0.0) {
        return Err(doodla_core::Error::value("frost: the pane is empty; give a pane with some area or a scale"));
    }
    // Every seed is at least one node, and growth stops at MAX_FROST_NODES.
    let perim = 2.0 * (b.w + b.h);
    let edge_seeds =
        if p.f("from_edges") > 0.0 && !p.b("corners") { perim / (scale * 0.14 / p.f("from_edges")) * 2.0 } else { 0.0 };
    let corners_only = p.b("corners");
    let specks_param = if p.is_set("specks") {
        p.f("specks")
    } else if corners_only {
        0.0
    } else {
        0.4
    };
    let speck_seeds = b.w * b.h / (scale * scale) * 0.95 * specks_param;
    ctx.check_count_f64("crystal seeds (pane size / scale)", edge_seeds + speck_seeds, MAX_FROST_NODES)?;
    let seed = p.seed("seed");
    let step = (scale / 52.0).max(1e-3);
    let feathery = p.f("feathery");
    let from_edges = p.f("from_edges");
    let angle = p.angle("branch_angle");
    let mut rng = Rng::new(seed, 3);
    let mut t = Tree::default();
    let mut grid = Grid::new(b, step * 4.0, step);
    let mut tips: Vec<Tip> = Vec::new();

    let base_period = (1.5 + 4.5 * (1.0 - feathery)).round().max(1.0) as u32;
    let macro_levels = if feathery > 0.55 {
        3
    } else if feathery > 0.2 {
        2
    } else {
        1
    };
    let med_levels = if feathery > 0.3 { 2 } else { 1 };

    let mut spawn =
        |at: [f64; 2], dir: [f64; 2], len: f64, curl: f64, max_level: u32, period: u32, weight: f32, paired: bool| {
            let id = t.push(at, ROOT, 0.0);
            t.nodes[id as usize].weight = weight;
            grid.insert(at, id);
            let total = (len / step).round().max(2.0) as i32;
            tips.push(Tip {
                node: id,
                dir,
                level: 0,
                max_level,
                total,
                left: total,
                since: 0,
                period,
                curl,
                side: 1.0,
                weight,
                paired,
            });
        };

    // 1. Multi-scale growth from corners and edges:
    //    (a) Macro sweeping corner & edge fern-plumes,
    //    (b) Medium inward edge feathers,
    //    (c) Fine dense rime fringing the glass border.
    if from_edges > 0.0 || corners_only {
        // (a) Corner anchor plumes sweeping gracefully inward from all four cold corners.
        let corners = [
            ([b.x + step, b.y + step], [0.707, 0.707]),
            ([b.x + b.w - step, b.y + step], [-0.707, 0.707]),
            ([b.x + step, b.y + b.h - step], [0.707, -0.707]),
            ([b.x + b.w - step, b.y + b.h - step], [-0.707, -0.707]),
        ];
        for (corner, diag) in corners {
            if !region.contains(corner[0], corner[1]) {
                continue;
            }
            let arms = if corners_only {
                4
            } else if from_edges > 0.6 {
                3
            } else if from_edges > 0.3 {
                2
            } else {
                1
            };
            let fan = if corners_only { 1.3 } else { 0.95 };
            let reach = if corners_only { 1.4 } else { 0.65 + 0.35 * from_edges };
            for a_idx in 0..arms {
                let spread = if arms > 1 { (a_idx as f64 / (arms - 1) as f64 - 0.5) * fan } else { 0.0 };
                if corners_only {
                    // Each arm starts a few steps out along its own heading, so the fan's
                    // arms do not crowd each other out at the corner.
                    let d = rot(diag, spread + rng.range(-0.08, 0.08));
                    let at = [corner[0] + d[0] * step * 3.0, corner[1] + d[1] * step * 3.0];
                    let l = scale * rng.range(1.25, 1.95) * reach;
                    let curl = rng.range(-0.024, 0.024);
                    if region.contains(at[0], at[1]) {
                        spawn(at, d, l, curl, 3, base_period, 1.0, true);
                    }
                    continue;
                }
                let d = rot(diag, spread + rng.range(-0.18, 0.18));
                let l = scale * rng.range(1.25, 1.95) * reach;
                let curl = rng.range(-0.024, 0.024);
                spawn(corner, d, l, curl, macro_levels, base_period, 1.0, true);
            }
        }

        let perim = [
            ([b.x, b.y + b.h], [b.x + b.w, b.y + b.h], [0.0, -1.0]),
            ([b.x, b.y], [b.x + b.w, b.y], [0.0, 1.0]),
            ([b.x, b.y], [b.x, b.y + b.h], [1.0, 0.0]),
            ([b.x + b.w, b.y], [b.x + b.w, b.y + b.h], [-1.0, 0.0]),
        ];
        // With `corners`, edge crystals grow only near the corners, shorter farther out.
        let zone = scale * 1.4;
        let near_corner = |s: f64, len: f64| {
            if corners_only { (1.0 - s.min(len - s) / zone).max(0.0).powf(0.7) } else { 1.0 }
        };
        // (a2) Macro & medium sweeping edge plumes.
        let med_spacing = scale * 0.36 / from_edges.max(1e-3);
        for (a, z, inward) in perim {
            let len = dist2(a, z).sqrt();
            let mut s = rng.f64() * med_spacing * 0.6;
            while s < len {
                let u = s / len;
                let q = [
                    a[0] + (z[0] - a[0]) * u + inward[0] * step * 0.5,
                    a[1] + (z[1] - a[1]) * u + inward[1] * step * 0.5,
                ];
                let k = near_corner(s, len);
                if k > 0.0 && region.contains(q[0], q[1]) {
                    let is_macro = rng.f64() < 0.42;
                    let d = rot(inward, (rng.f64() - 0.5) * 1.05);
                    if is_macro {
                        let l = scale * rng.range(1.05, 1.65) * k;
                        spawn(q, d, l, rng.range(-0.026, 0.026), macro_levels, base_period, 0.96, true);
                    } else {
                        let l = scale * rng.range(0.45, 0.95) * k;
                        spawn(q, d, l, rng.range(-0.032, 0.032), med_levels, base_period, 0.80, feathery > 0.35);
                    }
                }
                s += med_spacing * rng.range(0.55, 1.45);
            }
            // (c) Fine rim rime crystals fringing the edge at smaller scale.
            let fine_spacing = scale * 0.14 / from_edges.max(1e-3);
            let mut sf = rng.f64() * fine_spacing;
            while sf < len {
                let u = sf / len;
                let q = [
                    a[0] + (z[0] - a[0]) * u + inward[0] * step * 0.4,
                    a[1] + (z[1] - a[1]) * u + inward[1] * step * 0.4,
                ];
                let k = near_corner(sf, len);
                if k > 0.0 && region.contains(q[0], q[1]) {
                    let d = rot(inward, (rng.f64() - 0.5) * 1.25);
                    let l = scale * rng.range(0.16, 0.38) * k.sqrt();
                    spawn(q, d, l, rng.range(-0.022, 0.022), 1, (base_period - 1).max(1), 0.62, true);
                }
                sf += fine_spacing * rng.range(0.6, 1.4);
            }
        }
    }

    // 2. Nucleation points across the pane at multiple scales:
    //    large/medium sweeping rosettes, crisp six-armed hexagonal stars, and fine starlets.
    let specks = (b.w * b.h / (scale * scale) * 0.95 * specks_param).round() as usize;
    for _ in 0..specks {
        let q = [b.x + rng.f64() * b.w, b.y + rng.f64() * b.h];
        if !region.contains(q[0], q[1]) {
            continue;
        }
        let a0 = rng.f64() * TAU;
        let id = t.push(q, ROOT, 0.0);
        grid.insert(q, id);
        let kind = rng.f64();
        if kind < 0.36 {
            // Crisp six-armed hexagonal ice dendrite star (medium scale).
            let l = scale * rng.range(0.30, 0.68);
            let total = (l / step).round().max(3.0) as i32;
            t.nodes[id as usize].weight = 0.85;
            for k in 0..6 {
                let d = rot([1.0, 0.0], a0 + k as f64 * PI / 3.0);
                tips.push(Tip {
                    node: id,
                    dir: d,
                    level: 0,
                    max_level: med_levels,
                    total,
                    left: total,
                    since: 0,
                    period: base_period,
                    curl: 0.0,
                    side: 1.0,
                    weight: 0.85,
                    paired: true,
                });
            }
        } else if kind < 0.64 {
            // Sweeping 2..4 armed nucleation frost plume (large/medium scale).
            let arms = 2 + rng.below(3) as usize;
            let base_l = scale * rng.range(0.55, 1.15);
            t.nodes[id as usize].weight = 0.92;
            for k in 0..arms {
                let d = rot([1.0, 0.0], a0 + k as f64 * TAU / arms as f64 + rng.range(-0.35, 0.35));
                let l = base_l * rng.range(0.75, 1.15);
                let total = (l / step).round().max(3.0) as i32;
                let curl = rng.range(-0.028, 0.028);
                tips.push(Tip {
                    node: id,
                    dir: d,
                    level: 0,
                    max_level: macro_levels,
                    total,
                    left: total,
                    since: 0,
                    period: base_period,
                    curl,
                    side: 1.0,
                    weight: 0.92,
                    paired: true,
                });
            }
        } else {
            // Fine-scale delicate 6-armed micro-crystal starlet.
            let l = scale * rng.range(0.14, 0.30);
            let total = (l / step).round().max(2.0) as i32;
            t.nodes[id as usize].weight = 0.60;
            for k in 0..6 {
                let d = rot([1.0, 0.0], a0 + k as f64 * PI / 3.0);
                tips.push(Tip {
                    node: id,
                    dir: d,
                    level: 0,
                    max_level: 1,
                    total,
                    left: total,
                    since: 0,
                    period: (base_period - 1).max(1),
                    curl: 0.0,
                    side: 1.0,
                    weight: 0.60,
                    paired: true,
                });
            }
        }
    }

    // Grow every tip one step per round, so multi-scale crystals compete for glass fairly.
    let mut round = 0u32;
    while !tips.is_empty() && t.nodes.len() < MAX_FROST_NODES {
        round += 1;
        let mut next: Vec<Tip> = Vec::with_capacity(tips.len());
        for mut tip in tips.drain(..) {
            if tip.left <= 0 {
                continue;
            }
            let at = t.nodes[tip.node as usize].p;
            let wob = (unit_f64(hash2(seed, tip.node as i64, round as i64)) - 0.5) * 0.08;
            tip.dir = rot(tip.dir, tip.curl + wob);
            let q = [at[0] + tip.dir[0] * step, at[1] + tip.dir[1] * step];
            if !region.contains(q[0], q[1]) {
                continue;
            }
            let clear_r = step
                * match tip.level {
                    0 => 0.76,
                    1 => 0.56,
                    _ => 0.42,
                };
            let clear2 = clear_r * clear_r;
            let mut blocked = false;
            grid.near(q, clear_r, |o| {
                if o != tip.node && dist2(t.nodes[o as usize].p, q) < clear2 {
                    blocked = true;
                }
            });
            if blocked {
                continue;
            }
            let pos = 1.0 - tip.left as f64 / tip.total.max(1) as f64;
            let id = t.push(q, tip.node, round as f32);
            t.nodes[id as usize].weight = (tip.weight as f64 * (1.0 - 0.35 * pos)).max(0.24) as f32;
            grid.insert(q, id);
            tip.node = id;
            tip.left -= 1;
            tip.since += 1;

            if tip.level < tip.max_level && tip.since >= tip.period && tip.left > 1 {
                tip.since = 0;
                // Plume-shaped feather envelope: fuller in the lower/mid body, tapering gracefully to a spear tip.
                let env = (0.34 + 0.66 * (PI * pos.powf(0.70)).sin().max(0.0)) * (1.0 - 0.22 * pos);
                let base_span = tip.total as f64 * if tip.level == 0 { 0.45 } else { 0.52 };
                let child_len =
                    (base_span * env * (0.78 + 0.44 * rng.f64())).min(tip.left as f64 * 1.15).max(1.0) as i32;
                let jitter = (rng.f64() - 0.5) * 0.11;
                let child_weight = (tip.weight * 0.74).max(0.30);
                let child_period = if tip.level == 0 { (tip.period.saturating_sub(1)).max(1) } else { 1 };
                let sides: &[f64] =
                    if tip.paired || (tip.level == 0 && feathery > 0.35) { &[1.0, -1.0] } else { &[1.0] };
                for &sd in sides {
                    let s = sd * tip.side;
                    next.push(Tip {
                        node: id,
                        dir: rot(tip.dir, s * (angle + jitter)),
                        level: tip.level + 1,
                        max_level: tip.max_level,
                        total: child_len,
                        left: child_len,
                        since: 0,
                        period: child_period,
                        curl: -s * if tip.level == 0 { 0.010 } else { 0.004 },
                        side: -s,
                        weight: child_weight,
                        paired: feathery > 0.55 && tip.level <= 1,
                    });
                }
                tip.side = -tip.side;
            }
            next.push(tip);
        }
        tips = next;
    }
    t.normalize_births();
    let width = if p.is_set("width") { p.f("width") } else { scale / 52.0 };
    let w = Widths { root: width, tip: width * 0.34, exponent: 2.5 };
    lines_value(&t.lines(p.f("progress"), w, 1, 0)?, "frost")
}

// ---------------------------------------------------------------------------
// cracks

/// Cracks.
pub const CRACKS: OpSpec = OpSpec {
    name: "cracks",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A fracture network: cracks run until they meet another crack, splitting the surface into cells. mud: \
          wide, curving cracks around big plates; paint: craquelure of old paintings, small cells squared to the \
          canvas weave; glaze: fine crackle on pottery; shatter: cracks radiating from an impact with rings \
          between. Returns lines, a list of (n, 3) arrays of x, y and width. Example: \
          `p.draw_branches(dd.cracks(style='glaze', inside=photo), color='#3b2a1a')` crackles over a photo.",
    params: &[
        ParamSpec::choice("style", &["mud", "paint", "glaze", "shatter"], "mud").doc("Kind of fracture."),
        ParamSpec::new("inside", ParamKind::Any, DefaultValue::None)
            .doc("The cracked surface (a Layer, a Field or a polygon). Default: the canvas."),
        ParamSpec::length("cell", 0.0)
            .optional()
            .range(1e-3, 1e6)
            .doc("Typical size of the pieces. Default: mud 1/6, paint 1/25, glaze 1/14 of the surface."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Width of the main cracks. Default: by style."),
        ParamSpec::float("wander", 0.5).range(0.0, 2.0).sweep(0.0, 1.5).doc("How much the cracks curve and kink."),
        ParamSpec::angle("angle", 0.0).doc("paint: direction of the weave the cracks follow."),
        ParamSpec::new("impact", ParamKind::Any, DefaultValue::None)
            .doc("shatter: (x, y) of the impact. Default: off center."),
        T,
        ParamSpec::seed("seed"),
    ],
    run: cracks_op,
};

/// One crack being grown: nodes in order, with a generation.
struct Crack {
    pts: Vec<[f64; 2]>,
    births: Vec<f32>,
    generation: u32,
    /// Whether each end stops at another crack (no taper) or is free (tapers).
    joined: [bool; 2],
}

/// Most pieces in one crack network.
const MAX_CRACK_PIECES: usize = 200_000;
/// Most points in all cracks together.
const MAX_CRACK_POINTS: usize = 2_000_000;

struct Net {
    cracks: Vec<Crack>,
    grid: Grid,
    /// For each grid item: (crack, index).
    owner: Vec<(u32, u32)>,
    order: f32,
}

impl Net {
    fn add_point(&mut self, c: u32, q: [f64; 2]) {
        let crack = &mut self.cracks[c as usize];
        crack.pts.push(q);
        crack.births.push(self.order);
        self.order += 1.0;
        let id = self.owner.len() as u32;
        self.owner.push((c, (crack.pts.len() - 1) as u32));
        self.grid.insert(q, id);
    }

    /// Grows crack `c` from its last point along `dir` until it meets another crack,
    /// leaves the region, or runs `max` steps. `steer` bends the heading each step.
    fn grow(
        &mut self,
        c: u32,
        mut dir: [f64; 2],
        step: f64,
        max: usize,
        region: &Region,
        rng: &mut Rng,
        wander: f64,
        steer: &dyn Fn([f64; 2]) -> [f64; 2],
    ) {
        let mut turn = 0.0;
        for _ in 0..max {
            if self.owner.len() >= MAX_CRACK_POINTS {
                return;
            }
            let at = *self.cracks[c as usize].pts.last().unwrap();
            turn = turn * 0.8 + (rng.f64() - 0.5) * 0.35 * wander;
            dir = rot(dir, turn * 0.5);
            let s = steer(dir);
            let m = (s[0] * s[0] + s[1] * s[1]).sqrt().max(1e-12);
            dir = [s[0] / m, s[1] / m];
            let q = [at[0] + dir[0] * step, at[1] + dir[1] * step];
            if !region.contains(q[0], q[1]) {
                // Run out to the edge.
                self.add_point(c, q);
                self.cracks[c as usize].joined[1] = true;
                return;
            }
            // Meeting another crack (or this one, far back) ends this one there.
            let n_own = self.cracks[c as usize].pts.len() as u32;
            let mut hit: Option<(f64, [f64; 2])> = None;
            let reach = step * 1.3;
            self.grid.near(q, reach, |id| {
                let (oc, oi) = self.owner[id as usize];
                if oc == c && oi + 8 > n_own {
                    return;
                }
                let op = self.cracks[oc as usize].pts[oi as usize];
                let d = dist2(op, q);
                // Only cracks ahead count: the one this crack leaves lies beside it.
                let ahead = (op[0] - at[0]) * dir[0] + (op[1] - at[1]) * dir[1];
                if ahead > step * 0.3 && d < reach * reach && hit.is_none_or(|h| d < h.0) {
                    hit = Some((d, op));
                }
            });
            if let Some((_, op)) = hit {
                self.add_point(c, op);
                self.cracks[c as usize].joined[1] = true;
                return;
            }
            self.add_point(c, q);
        }
    }
}

fn cracks_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "cracks")?;
    let region = Region::from_value(p.get("inside"), "cracks: inside")?.unwrap_or(Region::Rect(e));
    let b = region.bounds();
    let style = p.s("style").to_string();
    let side = b.w.min(b.h).max(1e-6);
    let cell = if p.is_set("cell") {
        p.f("cell")
    } else {
        side / match style.as_str() {
            "mud" => 6.0,
            "paint" => 25.0,
            "glaze" => 14.0,
            _ => 8.0,
        }
    };
    let width = if p.is_set("width") {
        p.f("width")
    } else {
        cell * match style.as_str() {
            "mud" => 0.09,
            "paint" => 0.06,
            "glaze" => 0.035,
            _ => 0.03,
        }
    };
    if !(cell > 0.0) {
        return Err(doodla_core::Error::value("cracks: the surface is empty; give a surface with some area or a cell"));
    }
    // Pieces about `cell` across: about 1.6 cracks each, ten points or so per crack.
    let pieces = b.w * b.h / (cell * cell);
    ctx.check_count_f64("pieces (surface size / cell, squared)", pieces, MAX_CRACK_PIECES)?;
    let seed = p.seed("seed");
    let mut rng = Rng::new(seed, 11);
    let wander = p.f("wander");
    let step = cell / 10.0;
    let mut net = Net { cracks: Vec::new(), grid: Grid::new(b, cell, step * 1.5), owner: Vec::new(), order: 0.0 };
    let angle = p.angle("angle");
    let axes = [[angle.cos(), angle.sin()], [-angle.sin(), angle.cos()]];
    let free = |d: [f64; 2]| d;
    let squared = |d: [f64; 2]| {
        // Pull toward the nearer weave axis.
        let mut best = axes[0];
        let mut bd = -1.0;
        for a in axes {
            for s in [1.0, -1.0] {
                let v = [a[0] * s, a[1] * s];
                let dot = v[0] * d[0] + v[1] * d[1];
                if dot > bd {
                    bd = dot;
                    best = v;
                }
            }
        }
        [d[0] * 0.9 + best[0] * 0.1, d[1] * 0.9 + best[1] * 0.1]
    };
    let steer: &dyn Fn([f64; 2]) -> [f64; 2] = if style == "paint" { &squared } else { &free };
    let max_steps = (((b.w + b.h) / step) * 2.0).min(MAX_CRACK_POINTS as f64) as usize;

    if style == "shatter" {
        let c0 = if p.is_set("impact") {
            point(p.get("impact"), "cracks: impact")?
        } else {
            [b.x + b.w * rng.range(0.35, 0.6), b.y + b.h * rng.range(0.35, 0.6)]
        };
        let rays = 9 + (rng.f64() * 6.0) as usize;
        let mut ray_ids = Vec::new();
        for k in 0..rays {
            let a = TAU * (k as f64 + rng.range(-0.3, 0.3)) / rays as f64;
            let id = net.cracks.len() as u32;
            net.cracks.push(Crack { pts: Vec::new(), births: Vec::new(), generation: 0, joined: [true, false] });
            let start = [c0[0] + a.cos() * step * 2.0, c0[1] + a.sin() * step * 2.0];
            net.add_point(id, start);
            net.grow(id, [a.cos(), a.sin()], step, max_steps, &region, &mut rng, wander * 0.3, &free);
            ray_ids.push(id);
        }
        // Rings: short arcs between neighboring rays at growing radii.
        let rings = 3 + (rng.f64() * 3.0) as usize;
        for r in 0..rings {
            let radius = cell * (0.5 + r as f64 * 0.9) * rng.range(0.85, 1.15);
            for k in 0..rays {
                if rng.f64() < 0.25 {
                    continue;
                }
                let ray = &net.cracks[ray_ids[k] as usize].pts;
                let Some(&from) = ray.iter().find(|q| dist2(**q, c0).sqrt() >= radius) else { continue };
                let id = net.cracks.len() as u32;
                net.cracks.push(Crack { pts: Vec::new(), births: Vec::new(), generation: 1, joined: [true, false] });
                net.add_point(id, from);
                let out = [from[0] - c0[0], from[1] - c0[1]];
                let dir = rot(out, PI / 2.0);
                let m = (dir[0] * dir[0] + dir[1] * dir[1]).sqrt().max(1e-12);
                let arc = |d: [f64; 2]| d;
                net.grow(id, [dir[0] / m, dir[1] / m], step, max_steps / 4, &region, &mut rng, wander * 0.4, &arc);
            }
        }
    } else {
        // First the long cracks, then cracks branching off at right angles until the
        // pieces are about `cell` across.
        let first = ((b.w * b.h) / (cell * cell * 12.0)).ceil().max(2.0) as usize;
        for _ in 0..first {
            let q = [b.x + rng.f64() * b.w, b.y + rng.f64() * b.h];
            if !region.contains(q[0], q[1]) {
                continue;
            }
            let a = if style == "paint" { angle + (rng.below(4) as f64) * PI / 2.0 } else { rng.f64() * TAU };
            let d = [a.cos(), a.sin()];
            for s in [1.0, -1.0] {
                let id = net.cracks.len() as u32;
                net.cracks.push(Crack { pts: Vec::new(), births: Vec::new(), generation: 0, joined: [s < 0.0, false] });
                net.add_point(id, q);
                net.grow(id, [d[0] * s, d[1] * s], step, max_steps, &region, &mut rng, wander, steer);
            }
        }
        let target = ((b.w * b.h) / (cell * cell) * 1.6) as usize;
        let mut tries = 0;
        while net.cracks.len() < target && tries < target * 6 && net.owner.len() < MAX_CRACK_POINTS {
            tries += 1;
            // A point on a random existing crack, away from its ends.
            let total = net.owner.len();
            if total == 0 {
                break;
            }
            let pick = net.owner[rng.below(total as u64) as usize];
            let crack = &net.cracks[pick.0 as usize];
            let i = pick.1 as usize;
            if i < 3 || i + 3 >= crack.pts.len() {
                continue;
            }
            let (a, z) = (crack.pts[i - 2], crack.pts[i + 2]);
            let mut d = [z[0] - a[0], z[1] - a[1]];
            let m = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-12);
            d = [d[0] / m, d[1] / m];
            let s = if rng.f64() < 0.5 { 1.0 } else { -1.0 };
            let dir = rot(d, s * (PI / 2.0 + (rng.f64() - 0.5) * 0.5 * wander));
            let from = crack.pts[i];
            // Skip if another crack already leaves nearby on that side.
            let probe = [from[0] + dir[0] * cell * 0.3, from[1] + dir[1] * cell * 0.3];
            let mut crowded = false;
            net.grid.near(probe, cell * 0.25, |id| {
                let (oc, _) = net.owner[id as usize];
                if oc != pick.0
                    && dist2(net.cracks[oc as usize].pts[net.owner[id as usize].1 as usize], probe)
                        < (cell * 0.25).powi(2)
                {
                    crowded = true;
                }
            });
            if crowded {
                continue;
            }
            let generation = crack.generation + 1;
            let id = net.cracks.len() as u32;
            net.cracks.push(Crack { pts: Vec::new(), births: Vec::new(), generation, joined: [true, false] });
            net.add_point(id, from);
            net.grow(id, dir, step, max_steps, &region, &mut rng, wander, steer);
        }
    }
    // Lines with widths: thinner for later generations, tapering at free ends,
    // and a little irregular along their length.
    let t = p.f("progress").clamp(0.0, 1.0) as f32 * net.order.max(1.0);
    let noise = doodla_core::noise::Noise::new(seed ^ 0xc4ac);
    let mut out: Vec<Line> = Vec::new();
    for c in &net.cracks {
        let n = c.births.iter().take_while(|&&b| b <= t).count();
        if n < 2 {
            continue;
        }
        let gw = width * 0.72f64.powi(c.generation.min(4) as i32);
        let len = c.pts.len();
        let line: Line = c.pts[..n]
            .iter()
            .enumerate()
            .map(|(i, q)| {
                let ends = |k: usize, joined: bool| if joined { 1.0 } else { ((k as f64) / 6.0).min(1.0) };
                let taper = ends(i, c.joined[0]).min(ends(len - 1 - i, c.joined[1]));
                let wob = 1.0 + 0.35 * noise.value2(q[0] / (cell * 0.3), q[1] / (cell * 0.3)) as f64;
                [q[0], q[1], gw * taper * wob]
            })
            .collect();
        out.push(line);
    }
    lines_value(&out, "cracks")
}
