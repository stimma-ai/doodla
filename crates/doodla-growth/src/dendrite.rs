//! High-detail shaded dendritic Diffusion-Limited Aggregation (DLA) fractals:
//! Brownian mineral, crystal and coral clusters grown from point, line, ring,
//! geode or crystal-star seeds, with optional rotational crystal anisotropy and
//! smooth OKLab age-and-thickness shading.

use crate::fern::lerp_oklab;
use crate::region::{Grid, Region};
use crate::tree::{ROOT, Tree, Widths};
use doodla_core::op::{MAX_BYTES, MAX_PIXELS, OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::rng::Rng;
use doodla_core::{Color, Error, Layer, Rect, Result};
use doodla_vector::{Affine, Cap, Join, Paint, Point, Polyline, StrokeStyle};
use std::f64::consts::{PI, TAU};

/// Supported seed geometries for `dendrite`.
pub const DENDRITE_SEEDS: &[&str] = &["point", "line", "ring", "geode", "star"];

/// Supported shading modes for `dendrite`.
pub const DENDRITE_SHADING: &[&str] = &["hybrid", "thickness", "age"];

/// Hard distance-grid cell limit.
const MAX_DENDRITE_CELLS: usize = 16 * 1024 * 1024;
/// Hard seed point limit.
const MAX_DENDRITE_SEEDS: usize = 100_000;
/// Walkers in a row that may give up before aggregation stops.
const MAX_MISSES: usize = 2048;

/// Dendritic DLA fractal op.
pub const DENDRITE: OpSpec = OpSpec {
    name: "dendrite",
    family: "growth",
    kind: OpKind::Material,
    doc: "Grows and renders a high-detail Diffusion-Limited Aggregation (DLA) dendritic fractal cluster \
          directly onto the layer from a point, line, ring, inward-growing geode cavity, or 6-fold crystal \
          star seed. Supports optional k-fold rotational crystal symmetry/anisotropy for mineral and frost \
          crystals, and shades branches smoothly in OKLab from color (thick core/oldest veins) to tip_color \
          (delicate outer crystal tips).",
    params: &[
        ParamSpec::choice("seed_shape", DENDRITE_SEEDS, "point")
            .doc("Initial seed geometry: point (radial starburst), line (horizon ridge), ring (outward halo), geode (inward crystal cavity), or star (6-fold crystal nucleus)."),
        ParamSpec::int("particles", 8000)
            .range(10.0, 120000.0)
            .sweep(1500.0, 16000.0)
            .doc("Number of wandering particles that accrete onto the dendrite."),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(0.0, 1e6)
            .sweep(1.2, 8.0)
            .doc("Particle radius (finest branch detail) in document units. Default: 1/400 of the canvas's shorter side."),
        ParamSpec::length("seed_radius", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Radius or half-length of ring, geode, star or line seeds. Default: by seed_shape."),
        ParamSpec::int("symmetry", 0)
            .range(0.0, 12.0)
            .sweep(0.0, 8.0)
            .doc("Rotational crystal lattice symmetry (0 isotropic Brownian DLA, 4 cubic, 6 hexagonal snow/mineral crystal)."),
        ParamSpec::float("anisotropy", 0.72)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Strength of crystal axis alignment when symmetry >= 3."),
        ParamSpec::float("stickiness", 0.85)
            .range(0.05, 1.0)
            .sweep(0.15, 1.0)
            .doc("Sticking probability on contact: lower yields thicker mossier branches, higher yields delicate branching filigree."),
        ParamSpec::angle("rotation", 0.0).doc("Orientation of line/star seeds and crystal axes, in radians."),
        ParamSpec::color("color", "#2b4f73").doc("Core / thickest stem color."),
        ParamSpec::color("tip_color", "#d8f3ff").doc("Fine outer dendrite / young tip color."),
        ParamSpec::choice("shading", DENDRITE_SHADING, "hybrid")
            .doc("How color transitions from color to tip_color: hybrid (age + thickness), thickness, or age."),
        ParamSpec::float("fade", 0.25)
            .range(0.0, 1.0)
            .sweep(0.0, 0.8)
            .doc("How much the finest outer tips soften in opacity (0 crisp uniform ink, 1 luminous delicate fade)."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1e6)
            .sweep(3.0, 18.0)
            .doc("Thickest trunk width in document units. Default: 6.5 x radius."),
        ParamSpec::float("progress", 1.0)
            .range(0.0, 1.0)
            .sweep(0.15, 1.0)
            .doc("Growth progress from 0 (empty) to 1 (full cluster)."),
        ParamSpec::seed("seed"),
    ],
    run: dendrite_op,
};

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
    fn new(b: Rect, r: f64) -> Self {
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

struct Walk<'a> {
    region: &'a Region,
    b: Rect,
    r: f64,
    stick: f64,
    center: [f64; 2],
    geode: bool,
    geode_r: f64,
    sym: u32,
    aniso: f64,
    rot: f64,
}

impl Walk<'_> {
    fn run(&self, rng: &mut Rng, extent: f64, nodes: &[crate::tree::Node], cl: &Cluster) -> Option<([f64; 2], u32)> {
        let (b, r, center) = (self.b, self.r, self.center);
        let launch_r = extent + 12.0 * r;
        let fits = !self.geode
            && center[0] - launch_r >= b.x
            && center[0] + launch_r <= b.x + b.w
            && center[1] - launch_r >= b.y
            && center[1] + launch_r <= b.y + b.h;
        let launch = |rng: &mut Rng| {
            if self.geode {
                // Spawn walkers inside the central cavity so crystal needles grow inward from the rim!
                for _ in 0..64 {
                    let a = rng.f64() * TAU;
                    let rr = self.geode_r * 0.55 * rng.f64().sqrt();
                    let q = [center[0] + a.cos() * rr, center[1] + a.sin() * rr];
                    if self.region.contains(q[0], q[1]) && cl.clearance(q).0 > 3.5 * r {
                        return Some(q);
                    }
                }
                for _ in 0..64 {
                    let a = rng.f64() * TAU;
                    let rr = self.geode_r * 0.92 * rng.f64().sqrt();
                    let q = [center[0] + a.cos() * rr, center[1] + a.sin() * rr];
                    if self.region.contains(q[0], q[1]) && cl.clearance(q).0 > 2.5 * r {
                        return Some(q);
                    }
                }
                None
            } else if !fits {
                for _ in 0..64 {
                    let q = [b.x + rng.f64() * b.w, b.y + rng.f64() * b.h];
                    if self.region.contains(q[0], q[1]) && cl.clearance(q).0 > 4.0 * r {
                        return Some(q);
                    }
                }
                None
            } else {
                let a = rng.f64() * TAU;
                Some([center[0] + a.cos() * launch_r, center[1] + a.sin() * launch_r])
            }
        };

        let mut q = launch(rng)?;
        let far = (launch_r * 2.5).max(b.w.max(b.h) * 0.25);
        for _ in 0..20_000 {
            let (clear, capped) = cl.clearance(q);
            let jump = if capped && cl.far_from_all(q) {
                cl.cc * 0.9
            } else if clear > 3.0 * r {
                clear - 2.0 * r
            } else {
                let mut best = (f64::INFINITY, u32::MAX);
                cl.fine.near(q, 4.0 * r, |id| {
                    let o = nodes[id as usize].p;
                    let d = (o[0] - q[0]).powi(2) + (o[1] - q[1]).powi(2);
                    if d < best.0 || (d == best.0 && id < best.1) {
                        best = (d, id);
                    }
                });
                let d = best.0.sqrt();
                if d <= 2.0 * r * 1.06 {
                    let o = nodes[best.1 as usize].p;
                    let (dx, dy) = (q[0] - o[0], q[1] - o[1]);
                    let theta = dy.atan2(dx);
                    let mut p_stick = self.stick;
                    let mut out_theta = theta;
                    if self.sym >= 3 && self.aniso > 0.0 {
                        let sector = TAU / self.sym as f64;
                        let rel = theta - self.rot;
                        let snapped = (rel / sector).round() * sector + self.rot;
                        // Directional sticking bonus along crystal lattice axes produces crisp dendritic arms.
                        let align = 0.5 + 0.5 * (self.sym as f64 * rel).cos();
                        p_stick *= (1.0 - self.aniso * 0.72) + self.aniso * 0.72 * align.powf(2.4);
                        // Blend attachment angle toward nearest crystal axis.
                        let diff = (snapped - theta + PI).rem_euclid(TAU) - PI;
                        out_theta = theta + diff * self.aniso * 0.65;
                    }
                    if rng.f64() < p_stick {
                        let placed = [o[0] + out_theta.cos() * 2.0 * r, o[1] + out_theta.sin() * 2.0 * r];
                        if self.region.contains(placed[0], placed[1]) {
                            return Some((placed, best.1));
                        }
                    }
                    0.5 * r
                } else if d.is_finite() {
                    (d - 2.0 * r).max(0.5 * r)
                } else {
                    2.0 * r
                }
            };
            let a = rng.f64() * TAU;
            let nq = [q[0] + a.cos() * jump, q[1] + a.sin() * jump];
            if !self.region.contains(nq[0], nq[1]) {
                continue;
            }
            q = nq;
            if fits && ((q[0] - center[0]).powi(2) + (q[1] - center[1]).powi(2)).sqrt() > far {
                q = launch(rng)?;
            }
        }
        None
    }
}

/// Paints a grown dendritic tree in 16 smooth OKLab color buckets shaded by growth age & thickness.
#[allow(clippy::too_many_arguments)]
fn paint_dendrite(
    layer: &mut Layer,
    tree: &Tree,
    t: f64,
    widths: Widths,
    core_col: Color,
    tip_col: Color,
    shading: &str,
    fade: f64,
) -> Result<()> {
    let (grown, last) = tree.grown_lines(widths, 1, 0)?;
    if grown.is_empty() || t <= 0.0 {
        return Ok(());
    }
    let now = if t >= 1.0 { f32::INFINITY } else { (t * last as f64) as f32 };
    let max_w = grown.iter().flat_map(|l| l.pts.iter().map(|p| p[2])).fold(0.0f64, f64::max).max(1e-9);
    let last_f = (last as f64).max(1e-6);

    const BINS: usize = 16;
    let mut bins: Vec<Vec<(Polyline, Vec<f64>)>> = (0..BINS).map(|_| Vec::new()).collect();

    for l in &grown {
        let n = l.births.partition_point(|&b| b <= now);
        if n == 0 {
            continue;
        }
        let mut pts: Vec<[f64; 3]> = l.pts[..n].to_vec();
        let mut births: Vec<f32> = l.births[..n].to_vec();
        if n < l.pts.len() {
            let (b0, b1) = (l.births[n - 1], l.births[n]);
            if now > b0 && b1 > b0 {
                let f = ((now - b0) / (b1 - b0)) as f64;
                let (a, z) = (l.pts[n - 1], l.pts[n]);
                pts.push([a[0] + (z[0] - a[0]) * f, a[1] + (z[1] - a[1]) * f, a[2] + (z[2] - a[2]) * f]);
                births.push(now);
            }
        }
        if pts.len() < 2 {
            continue;
        }

        let seg_u = |k: usize| -> f64 {
            let w_norm = (0.5 * (pts[k][2] + pts[k + 1][2]) / max_w).clamp(0.0, 1.0);
            let age_norm = (0.5 * (births[k] + births[k + 1]) as f64 / last_f).clamp(0.0, 1.0);
            // u = 0 -> thickest / oldest core (`core_col`), u = 1 -> finest / youngest tips (`tip_col`).
            match shading {
                "thickness" => 1.0 - w_norm.powf(0.55),
                "age" => age_norm,
                _ => (0.55 * (1.0 - w_norm.powf(0.55)) + 0.45 * age_norm).clamp(0.0, 1.0),
            }
        };

        let mut run_pts: Vec<Point> = vec![Point::new(pts[0][0], pts[0][1])];
        let mut run_rs: Vec<f64> = vec![pts[0][2] * 0.5];
        let mut cur_bin = ((seg_u(0) * (BINS - 1) as f64).round() as usize).min(BINS - 1);
        for k in 0..pts.len() - 1 {
            let b = ((seg_u(k) * (BINS - 1) as f64).round() as usize).min(BINS - 1);
            if b != cur_bin {
                if run_pts.len() >= 2 {
                    bins[cur_bin].push((Polyline::from_points(run_pts, false), run_rs));
                }
                cur_bin = b;
                run_pts = vec![Point::new(pts[k][0], pts[k][1]), Point::new(pts[k + 1][0], pts[k + 1][1])];
                run_rs = vec![pts[k][2] * 0.5, pts[k + 1][2] * 0.5];
            } else {
                run_pts.push(Point::new(pts[k + 1][0], pts[k + 1][1]));
                run_rs.push(pts[k + 1][2] * 0.5);
            }
        }
        if run_pts.len() >= 2 {
            bins[cur_bin].push((Polyline::from_points(run_pts, false), run_rs));
        }
    }

    let style = StrokeStyle { cap: Cap::Round, join: Join::Round, ..Default::default() };
    // Paint finest outer tips first (b = BINS-1 down to 0) so thick main trunks sit cleanly in front.
    for b in (0..BINS).rev() {
        if bins[b].is_empty() {
            continue;
        }
        let u = b as f64 / (BINS - 1) as f64;
        let col = lerp_oklab(core_col, tip_col, u);
        let mut paint = Paint::solid(col);
        paint.opacity = ((1.0 - fade) + fade * (1.0 - u).powf(0.75)).clamp(0.12, 1.0) as f32;
        doodla_vector::stroke_with_radii(layer, &bins[b], &paint, &style, Affine::IDENTITY);
    }
    Ok(())
}

fn dendrite_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = ctx.canvas;
    let short = e.w.min(e.h);
    let seed_shape = p.s("seed_shape").to_string();
    let r = if p.is_set("radius") { p.f("radius") } else { short / 400.0 };
    if r <= 0.0 {
        return Err(Error::value("dendrite: radius must be positive"));
    }
    let t = p.f("progress").clamp(0.0, 1.0);
    if t <= 0.0 {
        return Ok(Value::None);
    }

    let center = [e.x + e.w * 0.5, e.y + e.h * 0.5];
    let rot = p.angle("rotation");
    let geode = seed_shape == "geode";
    let seed_r = if p.is_set("seed_radius") {
        p.f("seed_radius")
    } else {
        match seed_shape.as_str() {
            "geode" => short * 0.44,
            "ring" => short * 0.14,
            "star" => short * 0.09,
            "line" => short * 0.42,
            _ => 0.0,
        }
    };

    let region = if geode {
        Region::Ellipse(center, [seed_r + 2.5 * r, seed_r + 2.5 * r])
    } else {
        Region::Rect(Rect::new(
            e.x + 2.0 * r,
            e.y + 2.0 * r,
            (e.w - 4.0 * r).max(4.0 * r),
            (e.h - 4.0 * r).max(4.0 * r),
        ))
    };
    let b = region.bounds();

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
    let cells = ctx.check_grid("distance grid", gx, gy, MAX_DENDRITE_CELLS)?;
    ctx.check_alloc("distance grid", cells, std::mem::size_of::<f32>(), MAX_BYTES)?;

    // Build seed points according to `seed_shape`.
    let spacing = 2.0 * r;
    let mut seeds: Vec<[f64; 2]> = Vec::new();
    match seed_shape.as_str() {
        "ring" | "geode" => {
            let circ = TAU * seed_r.max(r);
            let n = ctx.check_count_f64("ring seeds", (circ / spacing).ceil(), MAX_DENDRITE_SEEDS)?.max(8);
            for k in 0..n {
                let a = rot + TAU * k as f64 / n as f64;
                seeds.push([center[0] + a.cos() * seed_r, center[1] + a.sin() * seed_r]);
            }
        }
        "line" => {
            let (sa, ca) = rot.sin_cos();
            let half = seed_r.max(r);
            let n = ctx.check_count_f64("line seeds", (2.0 * half / spacing).ceil(), MAX_DENDRITE_SEEDS)?.max(4);
            for k in 0..=n {
                let s = (k as f64 / n as f64 - 0.5) * 2.0 * half;
                seeds.push([center[0] + ca * s, center[1] + sa * s]);
            }
        }
        "star" => {
            let arms = (p.i("symmetry") as usize).clamp(3, 12);
            let arms = if p.i("symmetry") == 0 { 6 } else { arms };
            let arm_steps =
                ctx.check_count_f64("star arm seeds", (seed_r / spacing).ceil(), MAX_DENDRITE_SEEDS / arms)?.max(2);
            seeds.push(center);
            for arm in 0..arms {
                let a = rot + TAU * arm as f64 / arms as f64;
                for k in 1..=arm_steps {
                    let d = seed_r * k as f64 / arm_steps as f64;
                    seeds.push([center[0] + a.cos() * d, center[1] + a.sin() * d]);
                }
            }
        }
        _ => {
            seeds.push(center);
        }
    }

    let mut tree = Tree::default();
    let mut cl = Cluster::new(b, r);
    for &s in &seeds {
        cl.add(&mut tree, s, ROOT, 0.0);
    }
    let roots = tree.nodes.len();
    let target = p.i("particles").max(1) as usize;
    let seed = p.seed("seed");
    let sym = p.i("symmetry").clamp(0, 12) as u32;
    let aniso = p.f("anisotropy").clamp(0.0, 1.0);
    let stick = p.f("stickiness").clamp(0.05, 1.0);

    let mut extent =
        seeds.iter().map(|s| ((s[0] - center[0]).powi(2) + (s[1] - center[1]).powi(2)).sqrt()).fold(0.0f64, f64::max);
    let mut launched = 0u64;
    let mut stuck = 0usize;
    let mut misses = 0usize;
    let walk = Walk { region: &region, b, r, stick, center, geode, geode_r: seed_r, sym, aniso, rot };

    while stuck < target && launched < (target as u64) * 5 + 1500 && misses < MAX_MISSES {
        let batch = (stuck / 16).clamp(1, 256);
        let first = launched;
        launched += batch as u64;
        let nodes = &tree.nodes;
        let cl_ref = &cl;
        let results: Vec<Option<([f64; 2], u32)>> = doodla_core::par::map(batch, |k| {
            let mut rng = Rng::new(seed ^ 0xD31D, first + k as u64);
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
                    if (o[0] - q[0]).powi(2) + (o[1] - q[1]).powi(2) < (1.38 * r).powi(2) {
                        clash = true;
                    }
                }
            });
            if clash {
                continue;
            }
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
    let width = if p.is_set("width") { p.f("width") } else { r * 6.5 };
    let widths = Widths { root: width, tip: r * 0.85, exponent: 2.8 };
    let core_col = p.color("color");
    let tip_col = p.color("tip_color");
    let shading = p.s("shading").to_string();
    let fade = p.f("fade").clamp(0.0, 1.0);
    let layer = ctx.layer()?;
    paint_dendrite(layer, &tree, t, widths, core_col, tip_col, &shading, fade)?;

    // Crisp seed nucleus geometry so ring, geode, star and line dendrites read as unified structures.
    match seed_shape.as_str() {
        "ring" | "geode" => {
            let n = 64usize;
            let pts: Vec<Point> = (0..n)
                .map(|k| {
                    let a = TAU * k as f64 / n as f64;
                    Point::new(center[0] + a.cos() * seed_r, center[1] + a.sin() * seed_r)
                })
                .collect();
            let style =
                StrokeStyle { width: (r * 1.6).max(0.7), cap: Cap::Round, join: Join::Round, ..Default::default() };
            let mut paint = Paint::solid(core_col);
            paint.opacity = 0.85;
            doodla_vector::stroke_polylines(
                layer,
                &[Polyline::from_points(pts, true)],
                &paint,
                &style,
                Affine::IDENTITY,
            );
        }
        "star" => {
            let arms = if p.i("symmetry") == 0 { 6 } else { (p.i("symmetry") as usize).clamp(3, 12) };
            let mut spokes = Vec::with_capacity(arms);
            for arm in 0..arms {
                let a = rot + TAU * arm as f64 / arms as f64;
                let end = Point::new(center[0] + a.cos() * seed_r, center[1] + a.sin() * seed_r);
                spokes.push((
                    Polyline::from_points(vec![Point::new(center[0], center[1]), end], false),
                    vec![r * 2.2, r * 1.3],
                ));
            }
            let style = StrokeStyle { cap: Cap::Round, join: Join::Round, ..Default::default() };
            doodla_vector::stroke_with_radii(layer, &spokes, &Paint::solid(core_col), &style, Affine::IDENTITY);
        }
        "line" => {
            let (sa, ca) = rot.sin_cos();
            let half = seed_r.max(r);
            let a = Point::new(center[0] - ca * half, center[1] - sa * half);
            let z = Point::new(center[0] + ca * half, center[1] + sa * half);
            let style =
                StrokeStyle { width: (r * 2.0).max(0.8), cap: Cap::Round, join: Join::Round, ..Default::default() };
            doodla_vector::stroke_polylines(
                layer,
                &[Polyline::from_points(vec![a, z], false)],
                &Paint::solid(core_col),
                &style,
                Affine::IDENTITY,
            );
        }
        _ => {}
    }

    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Registry, Target};

    #[test]
    fn all_dendrite_seed_shapes_render() {
        let mut reg = Registry::new();
        reg.add(DENDRITE);
        for shape in DENDRITE_SEEDS {
            let mut layer = Layer::new(128, 128, 1.0);
            let args = vec![
                ("seed_shape".to_string(), Value::Str((*shape).to_string())),
                ("particles".to_string(), Value::Int(500)),
                ("symmetry".to_string(), Value::Int(if *shape == "star" { 6 } else { 0 })),
            ];
            reg.call("dendrite", Target::Layer(&mut layer), args, Env::default()).unwrap();
            let alpha_sum: f32 = layer.data.chunks_exact(4).map(|p| p[3]).sum();
            assert!(alpha_sum > 50.0, "dendrite '{shape}' drew too little: {alpha_sum}");
        }
    }
}
