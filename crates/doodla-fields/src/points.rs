//! Point sets and cells: scatter, circle packing, Voronoi cells and Delaunay triangles.
//!
//! Scatter and packing return `(n, 3)` arrays of `x, y, r` in document units: a point
//! and the radius of the disc it owns, so `for x, y, r in pts: p.circle(x, y, 2 * r)`
//! draws them without overlaps.

use crate::distance::edt;
use crate::util::{Line, lines_value, parse_lines, parse_rect, rows_value};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Scalar, Value};
use doodla_core::rng::rng;
use doodla_core::{Error, Field, Rect, Result};

/// Scatter.
pub const SCATTER: OpSpec = OpSpec {
    name: "scatter",
    family: "fields",
    kind: OpKind::Field,
    doc: "Points spread over the canvas, as an (n, 3) array of x, y and r (half the local spacing). poisson: random but evenly spaced (blue noise); jitter: a grid nudged randomly; grid; hex; sunflower: a golden-angle spiral disc; random: uniform.",
    params: &[
        ParamSpec::choice("kind", &["poisson", "jitter", "grid", "hex", "sunflower", "random"], "poisson").doc("How points are arranged."),
        ParamSpec::length("spacing", 20.0)
            .varying()
            .range(1e-6, 1e9)
            .sweep(6.0, 60.0)
            .doc("Distance between neighbors, in document units; poisson also takes a Field of lengths."),
        ParamSpec::field("density").doc(
            "0..1 Field of where points go. poisson spaces points wider where it is low; grid, hex and sunflower keep points where it is above 0.5; jitter and random keep each point with that probability.",
        ),
        ParamSpec::float("jitter", 0.7).range(0.0, 1.0).sweep(0.0, 1.0).doc("For jitter: how far points wander from their grid spot, as a fraction of spacing."),
        ParamSpec::int("count", 0).optional().range(1.0, 1e7).doc("For random and sunflower: how many points (default fills the area at spacing)."),
        ParamSpec::length("margin", 0.0).doc("Keep points this far inside the region, in document units."),
        ParamSpec::new("region", ParamKind::Any, DefaultValue::None).doc("(x, y, w, h) to fill; default the canvas."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: scatter_op,
};

fn region_of(ctx: &OpCtx, p: &Params, who: &str) -> Result<Rect> {
    let r = parse_rect(p.get("region"), &format!("{who}: region"))?.unwrap_or(ctx.extent);
    if r.w <= 0.0 || r.h <= 0.0 {
        return Err(Error::value(format!("{who}: the region is empty")));
    }
    Ok(r)
}

fn shrink(r: Rect, m: f64) -> Rect {
    Rect::new(r.x + m, r.y + m, (r.w - 2.0 * m).max(0.0), (r.h - 2.0 * m).max(0.0))
}

fn scatter_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let region = shrink(region_of(ctx, p, "scatter")?, p.f("margin"));
    let spacing = p.scalar("spacing");
    let density = p.field("density").cloned();
    let dens = |x: f64, y: f64| density.as_ref().map_or(1.0, |f| f.sample(x, y).clamp(0.0, 1.0) as f64);
    let base = spacing.at(region.x + region.w / 2.0, region.y + region.h / 2.0).max(1e-6);
    let seed = p.seed("seed");
    let mut r = rng(seed, 0x5ca7);
    let budget = 5_000_000.0;
    let inside =
        |x: f64, y: f64| x >= region.x && y >= region.y && x <= region.x + region.w && y <= region.y + region.h;
    let mut out: Vec<[f64; 3]> = Vec::new();
    let check = |n: f64| -> Result<()> {
        if n > budget {
            Err(Error::value(format!("scatter: about {n:.0} points is too many; use a larger spacing")))
        } else {
            Ok(())
        }
    };
    match p.s("kind") {
        "grid" => {
            let (nx, ny) = ((region.w / base).floor() as usize + 1, (region.h / base).floor() as usize + 1);
            check((nx * ny) as f64)?;
            // Centered in the region.
            let ox = region.x + (region.w - (nx - 1) as f64 * base) / 2.0;
            let oy = region.y + (region.h - (ny - 1) as f64 * base) / 2.0;
            for j in 0..ny {
                for i in 0..nx {
                    let (x, y) = (ox + i as f64 * base, oy + j as f64 * base);
                    if dens(x, y) >= 0.5 {
                        out.push([x, y, base / 2.0]);
                    }
                }
            }
        }
        "hex" => {
            let dy = base * 3f64.sqrt() / 2.0;
            let (nx, ny) = ((region.w / base).floor() as usize + 1, (region.h / dy).floor() as usize + 1);
            check((nx * ny) as f64)?;
            let ox = region.x + (region.w - (nx - 1) as f64 * base) / 2.0;
            let oy = region.y + (region.h - (ny - 1) as f64 * dy) / 2.0;
            for j in 0..ny {
                let shift = if j % 2 == 1 { base / 2.0 } else { 0.0 };
                for i in 0..nx {
                    let (x, y) = (ox + i as f64 * base + shift - base / 4.0, oy + j as f64 * dy);
                    if inside(x, y) && dens(x, y) >= 0.5 {
                        out.push([x, y, base / 2.0]);
                    }
                }
            }
        }
        "jitter" => {
            let (nx, ny) = ((region.w / base).round().max(1.0) as usize, (region.h / base).round().max(1.0) as usize);
            check((nx * ny) as f64)?;
            let (cw, ch) = (region.w / nx as f64, region.h / ny as f64);
            let j = p.f("jitter");
            for gy in 0..ny {
                for gx in 0..nx {
                    let x = region.x + (gx as f64 + 0.5 + j * (r.f64() - 0.5)) * cw;
                    let y = region.y + (gy as f64 + 0.5 + j * (r.f64() - 0.5)) * ch;
                    let keep = r.f64();
                    if keep < dens(x, y) {
                        out.push([x, y, cw.min(ch) / 2.0]);
                    }
                }
            }
        }
        "random" => {
            let n = if p.is_set("count") { p.i("count") as f64 } else { (region.w * region.h / (base * base)).round() };
            check(n)?;
            for _ in 0..n as usize {
                let (x, y) = (region.x + r.f64() * region.w, region.y + r.f64() * region.h);
                if r.f64() < dens(x, y) {
                    out.push([x, y, base / 2.0]);
                }
            }
        }
        "sunflower" => {
            let rad = region.w.min(region.h) / 2.0;
            let (cx, cy) = (region.x + region.w / 2.0, region.y + region.h / 2.0);
            // Each point owns about spacing^2 * sqrt(3)/2 of area, as in a hex packing.
            let n = if p.is_set("count") {
                p.i("count") as f64
            } else {
                (std::f64::consts::PI * rad * rad / (base * base * 3f64.sqrt() / 2.0)).round().max(1.0)
            };
            check(n)?;
            let golden = std::f64::consts::PI * (3.0 - 5f64.sqrt());
            let own = (std::f64::consts::PI * rad * rad / n / (3f64.sqrt() / 2.0)).sqrt() / 2.0;
            for k in 0..n as usize {
                let t = ((k as f64 + 0.5) / n).sqrt() * rad;
                let a = k as f64 * golden;
                let (x, y) = (cx + t * a.cos(), cy + t * a.sin());
                if dens(x, y) >= 0.5 {
                    out.push([x, y, own]);
                }
            }
        }
        _ => {
            let (lo, _) = spacing.bounds();
            check(region.w * region.h / (lo.max(1e-6) * lo.max(1e-6)) * 1.2)?;
            out = poisson(region, &spacing, &dens, seed);
        }
    }
    Ok(rows_value(&out))
}

/// Poisson-disk sampling with a local spacing (Bridson's method, variable radius).
/// Two points with spacings `sa` and `sb` keep at least `(sa + sb) / 2` apart.
fn poisson(region: Rect, spacing: &Scalar, dens: &dyn Fn(f64, f64) -> f64, seed: u64) -> Vec<[f64; 3]> {
    const FLOOR: f64 = 0.02;
    let (smin, smax) = spacing.bounds();
    let smin = smin.max(1e-6);
    let smax = smax.max(smin);
    // Local spacing grows as density drops; never more than 1/sqrt(FLOOR) times wider.
    let local = |x: f64, y: f64| -> Option<f64> {
        let d = dens(x, y);
        (d >= FLOOR).then(|| spacing.at(x, y).clamp(smin, smax) / d.sqrt())
    };
    let cell = smin / std::f64::consts::SQRT_2;
    let nx = ((region.w / cell).ceil() as usize).max(1);
    let ny = ((region.h / cell).ceil() as usize).max(1);
    let mut s = Poisson {
        region,
        cell,
        nx,
        ny,
        grid: vec![u32::MAX; nx * ny],
        pts: Vec::new(),
        active: Vec::new(),
        widest: 0.0,
    };
    let mut r = rng(seed, 0xb1d5);
    let mut order: Vec<usize> = (0..nx * ny).collect();
    for i in (1..order.len()).rev() {
        let k = r.below(i as u64 + 1) as usize;
        order.swap(i, k);
    }
    let mut cursor = 0;
    loop {
        while !s.active.is_empty() {
            let k = r.below(s.active.len() as u64) as usize;
            let a = s.pts[s.active[k]];
            let sa = a[2] * 2.0;
            let mut placed = false;
            for _ in 0..24 {
                let ang = r.f64() * std::f64::consts::TAU;
                let rad = sa * (1.0 + r.f64());
                let (x, y) = (a[0] + rad * ang.cos(), a[1] + rad * ang.sin());
                if !s.contains(x, y) {
                    continue;
                }
                let Some(sp) = local(x, y) else { continue };
                if s.try_add(x, y, sp) {
                    placed = true;
                    break;
                }
            }
            if !placed {
                s.active.swap_remove(k);
            }
        }
        // Start again in any empty, eligible cell (islands of density, the first point).
        let mut restarted = false;
        while cursor < order.len() {
            let c = order[cursor];
            cursor += 1;
            if s.grid[c] != u32::MAX {
                continue;
            }
            let (x, y) = (region.x + ((c % nx) as f64 + r.f64()) * cell, region.y + ((c / nx) as f64 + r.f64()) * cell);
            if !s.contains(x, y) {
                continue;
            }
            if let Some(sp) = local(x, y) {
                if s.try_add(x, y, sp) {
                    restarted = true;
                    break;
                }
            }
        }
        if !restarted {
            break;
        }
    }
    s.pts
}

struct Poisson {
    region: Rect,
    cell: f64,
    nx: usize,
    ny: usize,
    grid: Vec<u32>,
    pts: Vec<[f64; 3]>,
    active: Vec<usize>,
    widest: f64,
}

impl Poisson {
    fn contains(&self, x: f64, y: f64) -> bool {
        let r = self.region;
        x >= r.x && y >= r.y && x <= r.x + r.w && y <= r.y + r.h
    }

    fn cell_of(&self, x: f64, y: f64) -> (usize, usize) {
        (
            (((x - self.region.x) / self.cell) as usize).min(self.nx - 1),
            (((y - self.region.y) / self.cell) as usize).min(self.ny - 1),
        )
    }

    /// Adds the point if it keeps its distance from every other; returns whether it did.
    fn try_add(&mut self, x: f64, y: f64, sp: f64) -> bool {
        let (ci, cj) = self.cell_of(x, y);
        if self.grid[cj * self.nx + ci] != u32::MAX {
            return false;
        }
        let reach = ((sp + self.widest) / 2.0 / self.cell).ceil() as isize;
        for j in (cj as isize - reach).max(0)..=(cj as isize + reach).min(self.ny as isize - 1) {
            for i in (ci as isize - reach).max(0)..=(ci as isize + reach).min(self.nx as isize - 1) {
                let id = self.grid[j as usize * self.nx + i as usize];
                if id != u32::MAX {
                    let q = self.pts[id as usize];
                    let need = (sp + q[2] * 2.0) / 2.0;
                    if (q[0] - x).powi(2) + (q[1] - y).powi(2) < need * need {
                        return false;
                    }
                }
            }
        }
        self.grid[cj * self.nx + ci] = self.pts.len() as u32;
        self.active.push(self.pts.len());
        self.pts.push([x, y, sp / 2.0]);
        self.widest = self.widest.max(sp);
        true
    }
}

/// Circle packing.
pub const PACK_CIRCLES: OpSpec = OpSpec {
    name: "pack_circles",
    family: "fields",
    kind: OpKind::Field,
    doc: "Packs non-overlapping circles into the canvas, largest first, as an (n, 3) array of x, y, r. A size Field picks each circle's target radius (0 smallest, 1 largest); a mask keeps circles inside a shape.",
    params: &[
        ParamSpec::length("min_radius", 3.0)
            .range(1e-6, 1e9)
            .sweep(1.0, 20.0)
            .doc("Smallest circle radius, in document units."),
        ParamSpec::length("max_radius", 40.0).range(1e-6, 1e9).sweep(10.0, 120.0).doc("Largest circle radius."),
        ParamSpec::field("size").doc("0..1 Field: target radius from min (0) to max (1). Default: as large as fits."),
        ParamSpec::field("mask").doc("Circles stay where this Field is above 0.5 (e.g. a shape's alpha)."),
        ParamSpec::length("padding", 1.0)
            .range(0.0, 1e9)
            .sweep(0.0, 10.0)
            .doc("Gap between circles, in document units."),
        ParamSpec::bool("inside", true).doc("Keep circles entirely inside the region."),
        ParamSpec::int("attempts", 0)
            .optional()
            .range(1.0, 1e7)
            .doc("Random tries; default scales with how many small circles fit."),
        ParamSpec::new("region", ParamKind::Any, DefaultValue::None).doc("(x, y, w, h) to fill; default the canvas."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: pack_op,
};

fn pack_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let region = region_of(ctx, p, "pack_circles")?;
    let (rmin, rmax) = (p.f("min_radius"), p.f("max_radius").max(p.f("min_radius")));
    let pad = p.f("padding");
    let size = p.field("size").cloned();
    let mask = p.field("mask").cloned();
    let inside = p.b("inside");
    let mut r = rng(p.seed("seed"), 0xc1c1);
    let attempts = if p.is_set("attempts") {
        p.i("attempts") as usize
    } else {
        ((4.0 * region.w * region.h / (std::f64::consts::PI * rmin * rmin)) as usize).clamp(4000, 400_000)
    };
    // Distance to the outside of the mask, on a coarse raster.
    let mask_dist: Option<Field> = mask.as_ref().map(|m| {
        let cell = (rmin / 2.0).max(region.w.max(region.h) / 1024.0);
        let (w, h) = ((region.w / cell).ceil().max(1.0) as usize, (region.h / cell).ceil().max(1.0) as usize);
        let mut f = Field::new(w, h, region);
        let outside: Vec<bool> = (0..w * h)
            .map(|i| {
                let (x, y) = crate::util::sample_pos(&f, i % w, i / w);
                m.sample(x, y) <= 0.5
            })
            .collect();
        let (d2, _) = edt(&outside, w, h);
        f.data = d2.iter().zip(&outside).map(|(d, o)| if *o { -1.0 } else { (d.sqrt() - 0.5) * cell as f32 }).collect();
        f
    });
    // Circles are registered in every hash cell their disc touches.
    let cell = (2.0 * rmin + pad).max(region.w.max(region.h) / 2048.0);
    let nx = ((region.w / cell).ceil() as usize).max(1);
    let ny = ((region.h / cell).ceil() as usize).max(1);
    let mut cells: Vec<Vec<u32>> = vec![Vec::new(); nx * ny];
    let mut circles: Vec<[f64; 3]> = Vec::new();
    let ci = |v: f64, o: f64, n: usize| (((v - o) / cell).floor() as isize).clamp(0, n as isize - 1);
    // Candidates with their target radius, largest targets first so a size field's
    // big circles claim their space before small ones crowd it.
    let mut cands: Vec<(f64, f64, f64)> = (0..attempts)
        .map(|_| {
            let (x, y) = (region.x + r.f64() * region.w, region.y + r.f64() * region.h);
            let target = match &size {
                Some(s) => rmin + (rmax - rmin) * s.sample(x, y).clamp(0.0, 1.0) as f64,
                None => rmax,
            };
            (x, y, target)
        })
        .collect();
    // With a size field: first the candidates sorted by target, accepted only when they
    // reach most of their target size; then the same candidates in random order fill
    // the gaps with whatever fits.
    let mut order: Vec<(f64, f64, f64, f64)> = Vec::with_capacity(cands.len() * 2);
    if size.is_some() {
        let mut sorted = cands.clone();
        sorted.sort_by(|a, b| b.2.total_cmp(&a.2));
        order.extend(sorted.into_iter().map(|(x, y, t)| (x, y, t, (0.6 * t).max(rmin))));
    }
    order.extend(cands.into_iter().map(|(x, y, t)| (x, y, t, rmin)));
    for (x, y, target, floor) in order {
        let mut best = target;
        if inside {
            best = best.min(x - region.x).min(y - region.y).min(region.x + region.w - x).min(region.y + region.h - y);
        }
        if let Some(md) = &mask_dist {
            let d = md.sample(x, y) as f64;
            if d < 0.0 {
                continue;
            }
            if inside {
                best = best.min(d);
            }
        }
        if best < floor {
            continue;
        }
        // Ring search outward while a closer circle could still exist.
        let (cx, cy) = (ci(x, region.x, nx), ci(y, region.y, ny));
        let mut k: isize = 0;
        loop {
            if (k - 1).max(0) as f64 * cell > best + pad {
                break;
            }
            for j in (cy - k).max(0)..=(cy + k).min(ny as isize - 1) {
                let edge_row = j == cy - k || j == cy + k;
                let step = if edge_row || k == 0 { 1 } else { 2 * k as usize };
                let mut i = (cx - k).max(0);
                while i <= (cx + k).min(nx as isize - 1) {
                    for &id in &cells[j as usize * nx + i as usize] {
                        let c = circles[id as usize];
                        let d = ((c[0] - x).powi(2) + (c[1] - y).powi(2)).sqrt() - c[2] - pad;
                        if d < best {
                            best = d;
                        }
                    }
                    if !edge_row && i == cx - k && step > 1 {
                        i = cx + k;
                    } else {
                        i += 1;
                    }
                }
            }
            if best < floor {
                break;
            }
            k += 1;
        }
        if best < floor {
            continue;
        }
        let rad = best.min(target);
        let id = circles.len() as u32;
        circles.push([x, y, rad]);
        let (x0, x1) = (ci(x - rad, region.x, nx), ci(x + rad, region.x, nx));
        let (y0, y1) = (ci(y - rad, region.y, ny), ci(y + rad, region.y, ny));
        for j in y0..=y1 {
            for i in x0..=x1 {
                cells[j as usize * nx + i as usize].push(id);
            }
        }
    }
    Ok(rows_value(&circles))
}

/// Voronoi.
pub const VORONOI: OpSpec = OpSpec {
    name: "voronoi",
    family: "fields",
    kind: OpKind::Field,
    doc: "Voronoi cells of points, clipped to the canvas: a list of polygons ((n, 2) arrays), one per point, in the points' order. relax evens out the cells (Lloyd's method).",
    params: &[
        ParamSpec::new("points", ParamKind::Any, DefaultValue::Required)
            .doc("(n, 2) or (n, 3) array of points (e.g. from scatter)."),
        ParamSpec::int("relax", 0)
            .range(0.0, 50.0)
            .sweep(0.0, 5.0)
            .doc("Times to move each point to its cell's center and recompute."),
        ParamSpec::new("region", ParamKind::Any, DefaultValue::None)
            .doc("(x, y, w, h) to clip to; default the canvas."),
    ],
    run: voronoi_op,
};

/// Reads points from an `(n, 2)` or `(n, 3)` array or a list of pairs.
pub fn parse_points(v: &Value, what: &str) -> Result<Vec<[f64; 2]>> {
    if let Value::Array(a) = v {
        if a.shape.len() == 2 && a.shape[1] >= 2 {
            let k = a.shape[1];
            return Ok(a.data.chunks_exact(k).map(|c| [c[0] as f64, c[1] as f64]).collect());
        }
    }
    Ok(parse_lines(v, what)?.concat())
}

fn neighbors(pts: &[[f64; 2]]) -> Vec<Vec<usize>> {
    let n = pts.len();
    let dp: Vec<delaunator::Point> = pts.iter().map(|p| delaunator::Point { x: p[0], y: p[1] }).collect();
    let t = delaunator::triangulate(&dp);
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); n];
    if t.triangles.is_empty() {
        for (i, v) in nb.iter_mut().enumerate() {
            *v = (0..n).filter(|&j| j != i).collect();
        }
        return nb;
    }
    for tri in t.triangles.chunks_exact(3) {
        for k in 0..3 {
            let (a, b) = (tri[k], tri[(k + 1) % 3]);
            nb[a].push(b);
            nb[b].push(a);
        }
    }
    for v in &mut nb {
        v.sort_unstable();
        v.dedup();
    }
    nb
}

/// Keeps the part of `poly` where `(q - m) . d <= 0`.
fn clip(poly: &[[f64; 2]], m: [f64; 2], d: [f64; 2]) -> Vec<[f64; 2]> {
    let side = |q: [f64; 2]| (q[0] - m[0]) * d[0] + (q[1] - m[1]) * d[1];
    let mut out = Vec::with_capacity(poly.len() + 1);
    for k in 0..poly.len() {
        let (a, b) = (poly[k], poly[(k + 1) % poly.len()]);
        let (sa, sb) = (side(a), side(b));
        if sa <= 0.0 {
            out.push(a);
        }
        if (sa <= 0.0) != (sb <= 0.0) {
            let t = sa / (sa - sb);
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    out
}

/// Voronoi cells of `pts` clipped to `region`, one polygon per point.
pub fn voronoi_cells(pts: &[[f64; 2]], region: Rect) -> Vec<Line> {
    let nb = neighbors(pts);
    let rect = vec![
        [region.x, region.y],
        [region.x + region.w, region.y],
        [region.x + region.w, region.y + region.h],
        [region.x, region.y + region.h],
    ];
    doodla_core::par::map(pts.len(), |i| {
        let mut poly = rect.clone();
        let a = pts[i];
        for &j in &nb[i] {
            let b = pts[j];
            let d = [b[0] - a[0], b[1] - a[1]];
            if d[0] == 0.0 && d[1] == 0.0 {
                continue;
            }
            poly = clip(&poly, [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0], d);
            if poly.is_empty() {
                break;
            }
        }
        poly
    })
}

fn centroid(poly: &[[f64; 2]]) -> Option<[f64; 2]> {
    let (mut a, mut cx, mut cy) = (0.0, 0.0, 0.0);
    for k in 0..poly.len() {
        let (p, q) = (poly[k], poly[(k + 1) % poly.len()]);
        let c = p[0] * q[1] - q[0] * p[1];
        a += c;
        cx += (p[0] + q[0]) * c;
        cy += (p[1] + q[1]) * c;
    }
    (a.abs() > 1e-12).then(|| [cx / (3.0 * a), cy / (3.0 * a)])
}

fn voronoi_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let region = region_of(ctx, p, "voronoi")?;
    let mut pts = parse_points(p.get("points"), "voronoi: points")?;
    if pts.is_empty() {
        return Ok(Value::List(Vec::new()));
    }
    let mut cells = voronoi_cells(&pts, region);
    for _ in 0..p.i("relax") {
        for (pt, c) in pts.iter_mut().zip(&cells) {
            if let Some(m) = centroid(c) {
                *pt = m;
            }
        }
        cells = voronoi_cells(&pts, region);
    }
    Ok(lines_value(&cells))
}

/// Delaunay.
pub const DELAUNAY: OpSpec = OpSpec {
    name: "delaunay",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Delaunay triangulation of points: a list of triangles, each a (3, 2) array. The triangles avoid slivers as far as the points allow.",
    params: &[ParamSpec::new("points", ParamKind::Any, DefaultValue::Required).doc("(n, 2) or (n, 3) array of points.")],
    run: |_, p| {
        let pts = parse_points(p.get("points"), "delaunay: points")?;
        let dp: Vec<delaunator::Point> = pts.iter().map(|p| delaunator::Point { x: p[0], y: p[1] }).collect();
        let t = delaunator::triangulate(&dp);
        let tris: Vec<Line> = t.triangles.chunks_exact(3).map(|c| vec![pts[c[0]], pts[c[1]], pts[c[2]]]).collect();
        Ok(lines_value(&tris))
    },
};

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Registry, Target};

    fn call(name: &str, args: Vec<(&str, Value)>) -> Vec<[f32; 3]> {
        let mut reg = Registry::new();
        crate::register(&mut reg);
        let env = Env { density: 1.0, extent: Rect::new(0.0, 0.0, 300.0, 200.0), seed: 9, ..Default::default() };
        match reg.call(name, Target::None, args.into_iter().map(|(k, v)| (k.to_string(), v)).collect(), env).unwrap() {
            Value::Array(a) => a.data.chunks_exact(3).map(|c| [c[0], c[1], c[2]]).collect(),
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn poisson_points_keep_their_distance_and_fill() {
        let pts = call("scatter", vec![("spacing", Value::Float(10.0))]);
        let mut closest = f32::MAX;
        for (i, a) in pts.iter().enumerate() {
            for b in &pts[i + 1..] {
                closest = closest.min(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt());
            }
        }
        assert!(closest >= 9.99, "{closest}");
        // Maximal: about one point per 1.5 to 2.5 spacing^2.
        let per = 300.0 * 200.0 / pts.len() as f32 / 100.0;
        assert!(per > 1.2 && per < 2.6, "{per} ({} points)", pts.len());
    }

    #[test]
    fn packed_circles_do_not_overlap() {
        let c = call("pack_circles", vec![("min_radius", Value::Float(3.0)), ("max_radius", Value::Float(30.0))]);
        assert!(c.len() > 50);
        for (i, a) in c.iter().enumerate() {
            assert!(a[0] - a[2] >= -1e-3 && a[0] + a[2] <= 300.001 && a[1] - a[2] >= -1e-3);
            for b in &c[i + 1..] {
                let d = ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt();
                assert!(d >= a[2] + b[2] + 1.0 - 1e-3, "overlap");
            }
        }
        let area: f32 = c.iter().map(|a| std::f32::consts::PI * a[2] * a[2]).sum();
        assert!(area / (300.0 * 200.0) > 0.6, "{}", area / 60000.0);
    }

    #[test]
    fn voronoi_cells_tile_the_region() {
        let pts = vec![[50.0, 50.0], [150.0, 60.0], [250.0, 150.0], [80.0, 160.0], [200.0, 30.0]];
        let cells = voronoi_cells(&pts, Rect::new(0.0, 0.0, 300.0, 200.0));
        let area: f64 = cells
            .iter()
            .map(|c| {
                (0..c.len())
                    .map(|k| c[k][0] * c[(k + 1) % c.len()][1] - c[(k + 1) % c.len()][0] * c[k][1])
                    .sum::<f64>()
                    .abs()
                    / 2.0
            })
            .sum();
        assert!((area - 60000.0).abs() < 1e-6, "{area}");
    }
}
