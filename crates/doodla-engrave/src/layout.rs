//! Where lines run: parallel rules, concentric rings, a spiral, and evenly spaced
//! lines that follow an orientation field.
//!
//! Parallel lines, rings and the spiral are anchored in document coordinates, so a
//! region render (a close-up) draws exactly the lines of the full render. Lines are
//! returned as points about `step` apart, running a little past `region` so caps
//! and waves never stop short of its edge.

use crate::geom::{Pt, clip_line, dist, grow, inside};
use crate::tone::Orient;
use doodla_core::rng::rng;
use doodla_core::{Rect, Result};
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

/// The most points any layout produces; beyond it the spacing is too fine to draw.
pub const MAX_POINTS: usize = 12_000_000;

/// One traced streamline, with flags noting whether each end stopped internally
/// (crowding a neighbor or hitting a sharp bend) rather than leaving the canvas.
#[derive(Clone, Debug)]
pub struct Streamline {
    /// Points along the line in document units.
    pub pts: Vec<Pt>,
    /// True if the start ended inside the canvas (should taper gracefully).
    pub clip_start: bool,
    /// True if the end stopped inside the canvas (should taper gracefully).
    pub clip_end: bool,
}

/// Straight parallel lines at `angle`, `spacing` apart, with one line through
/// document position `through`. Each line is `(points, offset index)`.
pub fn parallel(region: Rect, angle: f64, spacing: f64, through: Pt, step: f64) -> Vec<(Vec<Pt>, i64)> {
    let r = grow(region, spacing);
    let u = [angle.cos(), angle.sin()];
    let n = [-u[1], u[0]];
    let proj = |p: Pt| (p[0] - through[0]) * n[0] + (p[1] - through[1]) * n[1];
    let corners = [[r.x, r.y], [r.x + r.w, r.y], [r.x, r.y + r.h], [r.x + r.w, r.y + r.h]];
    let lo = corners.iter().map(|&c| proj(c)).fold(f64::INFINITY, f64::min);
    let hi = corners.iter().map(|&c| proj(c)).fold(f64::NEG_INFINITY, f64::max);
    let (k0, k1) = ((lo / spacing).floor() as i64, (hi / spacing).ceil() as i64);
    let mut out = Vec::new();
    for k in k0..=k1 {
        let o = [through[0] + n[0] * k as f64 * spacing, through[1] + n[1] * k as f64 * spacing];
        // Points at global multiples of step along the line (stable under cropping).
        let base = o[0] * u[0] + o[1] * u[1];
        let o0 = [o[0] - u[0] * base, o[1] - u[1] * base];
        let Some((t0, t1)) = clip_line(o0, u, r) else { continue };
        let (i0, i1) = ((t0 / step).floor() as i64, (t1 / step).ceil() as i64);
        let pts: Vec<Pt> = (i0..=i1)
            .map(|i| {
                let t = i as f64 * step;
                [o0[0] + u[0] * t, o0[1] + u[1] * t]
            })
            .collect();
        if pts.len() >= 2 {
            out.push((pts, k));
        }
    }
    out
}

/// Splits `(point, arc_length)` pairs into the runs that lie inside `r`, keeping
/// each point's true unclipped arc length so wave phases stay region-consistent.
fn clip_runs_arc(pts: impl Iterator<Item = (Pt, f64)>, r: Rect, out: &mut Vec<(Vec<Pt>, Vec<f64>)>) {
    let mut cur_p: Vec<Pt> = Vec::new();
    let mut cur_s: Vec<f64> = Vec::new();
    for (p, s) in pts {
        if inside(r, p) {
            cur_p.push(p);
            cur_s.push(s);
        } else if !cur_p.is_empty() {
            if cur_p.len() >= 2 {
                out.push((std::mem::take(&mut cur_p), std::mem::take(&mut cur_s)));
            } else {
                cur_p.clear();
                cur_s.clear();
            }
        }
    }
    if cur_p.len() >= 2 {
        out.push((cur_p, cur_s));
    }
}

fn radius_range(r: Rect, c: Pt) -> (f64, f64) {
    let nx = c[0].clamp(r.x, r.x + r.w);
    let ny = c[1].clamp(r.y, r.y + r.h);
    let near = dist(c, [nx, ny]);
    let far = [[r.x, r.y], [r.x + r.w, r.y], [r.x, r.y + r.h], [r.x + r.w, r.y + r.h]]
        .iter()
        .map(|&q| dist(c, q))
        .fold(0.0, f64::max);
    (near, far)
}

/// The angular interval `[a0, a1]` (radians) of the directions from `c` that can
/// meet `r`: the whole turn when `c` lies inside `r`.
fn angle_span(r: Rect, c: Pt) -> (f64, f64) {
    if inside(r, c) {
        return (0.0, TAU);
    }
    let mid = [r.x + r.w / 2.0, r.y + r.h / 2.0];
    let am = (mid[1] - c[1]).atan2(mid[0] - c[0]);
    let (mut lo, mut hi) = (0.0f64, 0.0f64);
    for q in [[r.x, r.y], [r.x + r.w, r.y], [r.x, r.y + r.h], [r.x + r.w, r.y + r.h]] {
        let a = (q[1] - c[1]).atan2(q[0] - c[0]) - am;
        let a = (a + PI).rem_euclid(TAU) - PI;
        lo = lo.min(a);
        hi = hi.max(a);
    }
    // A little margin so the arcs run past the corners.
    (am + lo - 1e-9, am + hi + 1e-9)
}

/// Refuses layouts that would need more than [`MAX_POINTS`] points.
fn check_points(who: &str, what: &str, n: f64) -> Result<()> {
    doodla_core::op::check_count_f64(who, what, n, MAX_POINTS)?;
    Ok(())
}

/// Concentric circles around `center`, `spacing` apart, returning `(points,
/// unclipped_arc_lengths)`. Only the arcs that can reach `region` are traced, at
/// sample positions fixed on each whole circle, so a close-up draws the same points.
pub fn concentric_arc(
    region: Rect,
    center: Pt,
    spacing: f64,
    step: f64,
    who: &str,
) -> Result<Vec<(Vec<Pt>, Vec<f64>)>> {
    let r = grow(region, spacing);
    let (near, far) = radius_range(r, center);
    let (a0, a1) = angle_span(r, center);
    let k0 = ((near / spacing).floor()).max(1.0);
    let k1 = (far / spacing).ceil();
    check_points(who, "rings", k1 - k0 + 1.0)?;
    // Points over the visible arcs of every ring.
    let frac = ((a1 - a0) / TAU).min(1.0);
    check_points(who, "points along the rings", (k1 - k0 + 1.0) * (TAU * far / step * frac + 14.0))?;
    let (k0, k1) = (k0 as i64, k1 as i64);
    let mut out = Vec::new();
    for k in k0..=k1 {
        let rad = k as f64 * spacing;
        let n = ((TAU * rad / step).ceil() as usize).max(12);
        let at = |i: usize| {
            let a = TAU * i as f64 / n as f64;
            ([center[0] + rad * a.cos(), center[1] + rad * a.sin()], a * rad)
        };
        if near <= 0.0 && rad + spacing < far.min(r.w.min(r.h) / 2.0) {
            let (ps, ss) = (0..=n).map(at).unzip();
            out.push((ps, ss));
        } else if a1 - a0 >= TAU {
            clip_runs_arc((0..=n).map(at), r, &mut out);
        } else {
            // Sample indices over [a0, a1], split where the circle's own start is.
            let per = TAU / n as f64;
            let (i0, i1) = ((a0 / per).floor() as i64, (a1 / per).ceil() as i64);
            let wrap = |i: i64| i.rem_euclid(n as i64) as usize;
            let (b0, b1) = (i0.div_euclid(n as i64), i1.div_euclid(n as i64));
            if b0 == b1 {
                clip_runs_arc((wrap(i0)..=wrap(i1)).map(at), r, &mut out);
            } else {
                clip_runs_arc((wrap(i0)..=n).map(at), r, &mut out);
                clip_runs_arc((0..=wrap(i1)).map(at), r, &mut out);
            }
        }
    }
    Ok(out)
}

/// Concentric circles around `center`, `spacing` apart.
pub fn concentric(region: Rect, center: Pt, spacing: f64, step: f64) -> Vec<Vec<Pt>> {
    concentric_arc(region, center, spacing, step, "concentric")
        .unwrap_or_default()
        .into_iter()
        .map(|(p, _)| p)
        .collect()
}

/// Arc length of the Archimedean spiral `r = b * theta` from its center to `theta`.
#[inline]
fn spiral_len(b: f64, th: f64) -> f64 {
    0.5 * b * (th * (1.0 + th * th).sqrt() + th.asinh())
}

/// The angle at which the spiral `r = b * theta` has run `s` from its center.
fn spiral_theta(b: f64, s: f64) -> f64 {
    if s <= 0.0 {
        return 0.0;
    }
    let mut th = (2.0 * s / b).sqrt();
    for _ in 0..30 {
        let f = spiral_len(b, th) - s;
        let df = b * (1.0 + th * th).sqrt();
        let next = (th - f / df).max(0.0);
        if (next - th).abs() <= 1e-12 * th.max(1.0) {
            return next;
        }
        th = next;
    }
    th
}

/// One Archimedean spiral around `center`, `spacing` between turns, returning
/// `(points, unclipped_arc_lengths)` clipped to `region`. Points sit at whole
/// multiples of `step` of arc length from the center, and only the stretches that
/// can reach `region` are traced, so the work follows what is visible and a
/// close-up draws the same points as the full render.
pub fn spiral_arc(region: Rect, center: Pt, spacing: f64, step: f64, who: &str) -> Result<Vec<(Vec<Pt>, Vec<f64>)>> {
    let r = grow(region, spacing);
    let (near, far) = radius_range(r, center);
    let (a0, a1) = angle_span(r, center);
    let b = spacing / TAU;
    let (t_near, t_far) = ((near - spacing).max(0.0) / b, (far + spacing) / b);
    let k0 = (t_near / TAU).floor();
    let k1 = (t_far / TAU).ceil();
    check_points(who, "spiral turns", k1 - k0 + 1.0)?;
    // The theta intervals worth tracing: each turn's visible directions.
    let mut spans: Vec<(f64, f64)> = Vec::new();
    for k in k0 as i64 - 1..=k1 as i64 {
        let base = TAU * k as f64;
        let (lo, hi) = if a1 - a0 >= TAU {
            (base, base + TAU)
        } else {
            // Shift [a0, a1] into this turn (it may straddle the turn's start).
            let s0 = a0.rem_euclid(TAU);
            (base + s0, base + s0 + (a1 - a0))
        };
        let (lo, hi) = (lo.max(t_near), hi.min(t_far));
        if hi > lo {
            match spans.last_mut() {
                Some(last) if lo <= last.1 + 1e-12 => last.1 = last.1.max(hi),
                _ => spans.push((lo, hi)),
            }
        }
    }
    let total: f64 = spans.iter().map(|&(lo, hi)| (spiral_len(b, hi) - spiral_len(b, lo)) / step + 2.0).sum();
    check_points(who, "points along the spiral", total)?;
    let mut out = Vec::new();
    for (lo, hi) in spans {
        let (i0, i1) = ((spiral_len(b, lo) / step).floor() as i64, (spiral_len(b, hi) / step).ceil() as i64);
        let pts = (i0.max(0)..=i1).map(|i| {
            let s = i as f64 * step;
            let th = spiral_theta(b, s);
            let rad = b * th;
            ([center[0] + rad * th.cos(), center[1] + rad * th.sin()], s)
        });
        clip_runs_arc(pts, r, &mut out);
    }
    Ok(out)
}

/// One Archimedean spiral around `center`, `spacing` between turns, out past every
/// corner of `region`.
pub fn spiral(region: Rect, center: Pt, spacing: f64, step: f64) -> Vec<Vec<Pt>> {
    spiral_arc(region, center, spacing, step, "spiral").unwrap_or_default().into_iter().map(|(p, _)| p).collect()
}

/// A compact spatial-hash entry: position in `f32`, line ID, step index, and next link.
#[derive(Clone, Copy)]
struct GridPt {
    x: f32,
    y: f32,
    line: u32,
    idx: i32,
    next: u32,
}

/// Flat linked-list uniform grid for fast neighbor queries (zero per-cell allocations).
struct Grid {
    inv_cell: f64,
    x0: f64,
    y0: f64,
    nx: usize,
    ny: usize,
    head: Vec<u32>,
    pts: Vec<GridPt>,
    dead: Vec<bool>,
}

impl Grid {
    fn new(r: Rect, cell: f64) -> Grid {
        let cell = cell.max(r.w.max(r.h) / 4096.0);
        let nx = ((r.w / cell).ceil() as usize).max(1);
        let ny = ((r.h / cell).ceil() as usize).max(1);
        Grid {
            inv_cell: 1.0 / cell,
            x0: r.x,
            y0: r.y,
            nx,
            ny,
            head: vec![u32::MAX; nx * ny],
            pts: Vec::with_capacity((nx * ny).min(65536) * 2),
            dead: Vec::new(),
        }
    }

    #[inline]
    fn key(&self, p: Pt) -> (isize, isize) {
        (((p[0] - self.x0) * self.inv_cell).floor() as isize, ((p[1] - self.y0) * self.inv_cell).floor() as isize)
    }

    #[inline]
    fn insert(&mut self, p: Pt, line: u32, idx: i32) {
        let (i, j) = self.key(p);
        let i = i.clamp(0, self.nx as isize - 1) as usize;
        let j = j.clamp(0, self.ny as isize - 1) as usize;
        let cell = j * self.nx + i;
        let pi = self.pts.len() as u32;
        let next = self.head[cell];
        self.pts.push(GridPt { x: p[0] as f32, y: p[1] as f32, line, idx, next });
        self.head[cell] = pi;
    }

    /// Whether a point of another live line, or of `line` itself more than `lag`
    /// steps from `idx`, lies within `r` of `p` (assumes `r <= cell` so 3x3 suffices).
    #[inline]
    fn near(&self, p: Pt, r: f64, line: u32, idx: i32, lag: i32) -> bool {
        let (ci, cj) = self.key(p);
        let k = (r * self.inv_cell).ceil() as isize;
        let px = p[0] as f32;
        let py = p[1] as f32;
        let r2 = (r * r) as f32;
        let j0 = (cj - k).max(0) as usize;
        let j1 = (cj + k).min(self.ny as isize - 1) as usize;
        let i0 = (ci - k).max(0) as usize;
        let i1 = (ci + k).min(self.nx as isize - 1) as usize;
        for j in j0..=j1 {
            let row = j * self.nx;
            for i in i0..=i1 {
                let mut cur = self.head[row + i];
                while cur != u32::MAX {
                    let q = self.pts[cur as usize];
                    let dx = q.x - px;
                    let dy = q.y - py;
                    if dx * dx + dy * dy < r2 {
                        if q.line == line {
                            if (q.idx - idx).abs() > lag {
                                return true;
                            }
                        } else if !self.dead[q.line as usize] {
                            return true;
                        }
                    }
                    cur = q.next;
                }
            }
        }
        false
    }
}

/// Aligns a unit vector with a heading (orientations have no sign).
#[inline]
fn align(v: Pt, h: Pt) -> Pt {
    if v[0] * h[0] + v[1] * h[1] < 0.0 { [-v[0], -v[1]] } else { v }
}

/// Evenly spaced lines following `orient` over `region`: each line keeps at least
/// `separation * spacing` from every other, stops gracefully before crowding or
/// sharp kinks, and records whether each end terminated internally.
pub fn streamlines_ex(
    orient: &Orient,
    region: Rect,
    spacing: f64,
    separation: f64,
    step: f64,
    seed: u64,
) -> Vec<Streamline> {
    let bounds = grow(region, spacing * 0.5);
    let dtest = separation * spacing;
    // Cell size = spacing keeps both dtest (<= spacing) and seed checks (0.95*spacing)
    // inside a single 3x3 cell neighborhood.
    let mut grid = Grid::new(bounds, spacing);
    let sampler = orient.sampler();
    let mut lines: Vec<Streamline> = Vec::new();
    let mut total = 0usize;
    let max_half = ((2.2 * (bounds.w + bounds.h) / step) as usize).max(64) as i32;
    let lag = ((2.2 * dtest / step).ceil() as i32).max(2);
    // Stop cleanly if a single step turns more than ~41 deg (a sharp remaining defect)
    // or if a line winds more than 1.75 full turns.
    const MIN_STEP_COS: f64 = 0.75;
    const MAX_TURN: f64 = 3.5 * PI;

    let mut queue: VecDeque<Pt> = VecDeque::new();
    // Flat areas are seeded first, one seed per stretch of each line of the
    // document-anchored parallel grid that crosses them: there the field is
    // straight, so these lines come out as one calm, even system that bends into
    // the form of the subject instead of colliding with lines spawned from it.
    if let Some((flat, angle)) = orient.calm() {
        for (pts, _) in parallel(bounds, angle, spacing, [0.0, 0.0], spacing) {
            let mut run: Vec<Pt> = Vec::new();
            for q in pts.into_iter().chain(std::iter::once([f64::NAN, f64::NAN])) {
                if q[0].is_finite() && inside(bounds, q) && flat.sample(q[0], q[1]) > 0.75 {
                    run.push(q);
                } else if !run.is_empty() {
                    if run.len() >= 3 {
                        queue.push_back(run[run.len() / 2]);
                    }
                    run.clear();
                }
            }
        }
    }
    queue.push_back([region.x + region.w * 0.5, region.y + region.h * 0.5]);
    let mut r = rng(seed, 0xe9a7);
    let mut fallback: Vec<Pt> = Vec::new();
    {
        let s = spacing * 1.0;
        let nx = ((bounds.w / s).ceil() as usize).clamp(1, 4096);
        let ny = ((bounds.h / s).ceil() as usize).clamp(1, 4096);
        fallback.reserve(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                fallback.push([
                    bounds.x + (i as f64 + r.f64()) * bounds.w / nx as f64,
                    bounds.y + (j as f64 + r.f64()) * bounds.h / ny as f64,
                ]);
            }
        }
        for i in (1..fallback.len()).rev() {
            let k = r.below(i as u64 + 1) as usize;
            fallback.swap(i, k);
        }
    }
    let seed_every = ((spacing * 1.5 / step).round() as usize).max(1);
    let mut fb = 0usize;
    let mut halves: [Vec<Pt>; 2] = [Vec::new(), Vec::new()];
    let mut clipped: [bool; 2] = [false, false];

    loop {
        let (s, seed_clear) = if let Some(s) = queue.pop_front() {
            (s, spacing * 0.94)
        } else if fb < fallback.len() {
            fb += 1;
            (fallback[fb - 1], spacing * 0.84)
        } else {
            break;
        };
        let id = grid.dead.len() as u32;
        if !inside(bounds, s) || grid.near(s, seed_clear, u32::MAX, 0, 0) {
            continue;
        }
        grid.dead.push(false);
        grid.insert(s, id, 0);
        let d0 = sampler.dir(s[0], s[1]);
        let mut closed = false;
        for (side, sgn) in [1.0f64, -1.0].into_iter().enumerate() {
            halves[side].clear();
            clipped[side] = false;
            if side == 1 && closed {
                break;
            }
            let mut heading = [d0[0] * sgn, d0[1] * sgn];
            let mut q = s;
            let mut turn = 0.0;
            for k in 1..=max_half {
                let k1 = align(sampler.dir(q[0], q[1]), heading);
                let mid = [q[0] + k1[0] * step * 0.5, q[1] + k1[1] * step * 0.5];
                let k2 = align(sampler.dir(mid[0], mid[1]), k1);
                let dot = heading[0] * k2[0] + heading[1] * k2[1];
                if dot < MIN_STEP_COS {
                    clipped[side] = true;
                    break;
                }
                turn += dot.clamp(-1.0, 1.0).acos();
                if turn > MAX_TURN {
                    clipped[side] = true;
                    break;
                }
                let nq = [q[0] + k2[0] * step, q[1] + k2[1] * step];
                if !inside(bounds, nq) {
                    clipped[side] = false;
                    break;
                }
                let idx = if side == 0 { k } else { -k };
                // Detect a contour streamline returning cleanly to its own seed `s`
                // and close the loop without tapering.
                if side == 0 && k > lag {
                    let prev_ds = dist(q, s);
                    let ds = dist(nq, s);
                    let aligned_start = k2[0] * d0[0] + k2[1] * d0[1] > 0.35;
                    if aligned_start && ds <= dtest + 0.5 * step && !grid.near(nq, dtest, id, 0, i32::MAX) {
                        if ds <= 1.25 * step || ds >= prev_ds {
                            if prev_ds.min(ds) <= 0.55 * spacing {
                                if ds < prev_ds && ds > 0.25 * step {
                                    grid.insert(nq, id, idx);
                                    halves[0].push(nq);
                                }
                                if halves[0].last().is_none_or(|&last| dist(last, s) > 0.15 * step) {
                                    halves[0].push(s);
                                } else if let Some(last) = halves[0].last_mut() {
                                    *last = s;
                                }
                                closed = true;
                                clipped[0] = false;
                                break;
                            }
                        } else {
                            // Still closing in on `s`: allow stepping past `s`'s dtest disk.
                            grid.insert(nq, id, idx);
                            halves[0].push(nq);
                            heading = k2;
                            q = nq;
                            continue;
                        }
                    }
                }
                if grid.near(nq, dtest, id, idx, lag) {
                    clipped[side] = true;
                    break;
                }
                grid.insert(nq, id, idx);
                halves[side].push(nq);
                heading = k2;
                q = nq;
            }
        }
        let n = halves[0].len() + halves[1].len() + 1;
        let len = n as f64 * step;
        if n < 3 || len < 1.1 * spacing {
            grid.dead[id as usize] = true;
            continue;
        }
        let mut line: Vec<Pt> = Vec::with_capacity(n);
        line.extend(halves[1].iter().rev());
        line.push(s);
        line.extend(halves[0].iter());
        let ns = crate::geom::normals(&line);
        for k in (0..line.len()).step_by(seed_every) {
            let (p, nv) = (line[k], ns[k]);
            queue.push_back([p[0] + nv[0] * spacing, p[1] + nv[1] * spacing]);
            queue.push_back([p[0] - nv[0] * spacing, p[1] - nv[1] * spacing]);
        }
        total += line.len();
        lines.push(Streamline { pts: line, clip_start: clipped[1], clip_end: clipped[0] });
        if total > MAX_POINTS {
            break;
        }
    }
    lines
}

/// Evenly spaced lines following `orient` over `region`.
pub fn streamlines(orient: &Orient, region: Rect, spacing: f64, separation: f64, step: f64, seed: u64) -> Vec<Vec<Pt>> {
    streamlines_ex(orient, region, spacing, separation, step, seed).into_iter().map(|s| s.pts).collect()
}

/// Centroid of the subject region (`mask >= 0.5`), or the center of `region` if
/// no mask is given or the mask has no foreground pixels.
fn mask_centroid(mask: Option<&doodla_core::Field>, region: Rect) -> Pt {
    let Some(m) = mask else {
        return [region.x + region.w * 0.5, region.y + region.h * 0.5];
    };
    let (w, h) = (m.width, m.height);
    let ext = m.extent;
    let cw = ext.w / w as f64;
    let ch = ext.h / h as f64;
    let (mut sx, mut sy, mut sw) = (0.0f64, 0.0f64, 0.0f64);
    for j in 0..h {
        let y = ext.y + (j as f64 + 0.5) * ch;
        let row = j * w;
        for i in 0..w {
            let v = m.data[row + i] as f64;
            if v >= 0.5 {
                let x = ext.x + (i as f64 + 0.5) * cw;
                sx += x * v;
                sy += y * v;
                sw += v;
            }
        }
    }
    if sw > 1e-6 { [sx / sw, sy / sw] } else { [region.x + region.w * 0.5, region.y + region.h * 0.5] }
}

/// Singularity-free coherent streamlines for a prevailing direction `base_angle`:
/// seeds ONE continuous perpendicular spine through the subject centroid at exact
/// multiples of `spacing` (ordered center-outward so the core of the subject never
/// breaks or collides), traces smoothly both ways, then inserts graceful tapered
/// interlines where adjacent curves spread apart inside `mask`.
#[allow(clippy::too_many_arguments)]
pub fn coherent_streamlines(
    orient: &Orient,
    region: Rect,
    base_angle: f64,
    mask: Option<&doodla_core::Field>,
    spacing: f64,
    separation: f64,
    step: f64,
    seed: u64,
) -> Vec<Streamline> {
    let bounds = grow(region, spacing * 0.5);
    let dtest = separation * spacing;
    let mut grid = Grid::new(bounds, spacing);
    let sampler = orient.sampler();
    let mut lines: Vec<Streamline> = Vec::new();
    let mut total = 0usize;
    let max_half = ((2.2 * (bounds.w + bounds.h) / step) as usize).max(64) as i32;
    let lag = ((2.2 * dtest / step).ceil() as i32).max(2);
    const MIN_STEP_COS: f64 = 0.78;
    const MAX_TURN: f64 = 3.5 * PI;

    let center = mask_centroid(mask, region);
    let u = [base_angle.cos(), base_angle.sin()];
    let nv = [-u[1], u[0]];

    // Build primary spine seeds perpendicular to u through `center`, ordered from
    // center outward (0, +1, -1, +2, -2, ...) so lines through the center of the
    // face or globe stay unbroken across the whole subject.
    let corners = [
        [bounds.x, bounds.y],
        [bounds.x + bounds.w, bounds.y],
        [bounds.x, bounds.y + bounds.h],
        [bounds.x + bounds.w, bounds.y + bounds.h],
    ];
    let proj_n = |p: Pt| (p[0] - center[0]) * nv[0] + (p[1] - center[1]) * nv[1];
    let lo_n = corners.iter().map(|&c| proj_n(c)).fold(f64::INFINITY, f64::min);
    let hi_n = corners.iter().map(|&c| proj_n(c)).fold(f64::NEG_INFINITY, f64::max);
    let k_lo = (lo_n / spacing).floor() as i64;
    let k_hi = (hi_n / spacing).ceil() as i64;
    let max_k = k_lo.abs().max(k_hi.abs());

    let mut primary: Vec<Pt> = Vec::with_capacity((k_hi - k_lo + 1).max(0) as usize);
    for r in 0..=max_k {
        let candidates = if r == 0 { [Some(0i64), None] } else { [Some(r), Some(-r)] };
        for k in candidates.into_iter().flatten() {
            if k < k_lo || k > k_hi {
                continue;
            }
            let p = [center[0] + nv[0] * k as f64 * spacing, center[1] + nv[1] * k as f64 * spacing];
            if inside(bounds, p) {
                primary.push(p);
            } else if let Some((t0, t1)) = clip_line(p, u, bounds) {
                let tm = 0.5 * (t0 + t1);
                let q = [p[0] + u[0] * tm, p[1] + u[1] * tm];
                if inside(bounds, q) {
                    primary.push(q);
                }
            }
        }
    }

    let mut queue: VecDeque<Pt> = VecDeque::new();
    let mut r_gen = rng(seed, 0xc04e);
    let mut fallback: Vec<Pt> = Vec::new();
    {
        let s = spacing * 1.1;
        let nx = ((bounds.w / s).ceil() as usize).clamp(1, 4096);
        let ny = ((bounds.h / s).ceil() as usize).clamp(1, 4096);
        for j in 0..ny {
            for i in 0..nx {
                let q = [
                    bounds.x + (i as f64 + r_gen.f64()) * bounds.w / nx as f64,
                    bounds.y + (j as f64 + r_gen.f64()) * bounds.h / ny as f64,
                ];
                if mask.is_none_or(|m| m.sample(q[0], q[1]) > 0.25) {
                    fallback.push(q);
                }
            }
        }
        for i in (1..fallback.len()).rev() {
            let k = r_gen.below(i as u64 + 1) as usize;
            fallback.swap(i, k);
        }
    }

    let seed_every = ((spacing * 1.8 / step).round() as usize).max(1);
    let mut pi = 0usize;
    let mut fb = 0usize;
    let mut halves: [Vec<Pt>; 2] = [Vec::new(), Vec::new()];
    let mut clipped: [bool; 2] = [false, false];

    loop {
        let (s, seed_clear, is_primary) = if pi < primary.len() {
            pi += 1;
            (primary[pi - 1], spacing * 0.72, true)
        } else if let Some(s) = queue.pop_front() {
            (s, spacing * 0.82, false)
        } else if fb < fallback.len() {
            fb += 1;
            (fallback[fb - 1], spacing * 0.74, false)
        } else {
            break;
        };
        if !inside(bounds, s) {
            continue;
        }
        if !is_primary && mask.is_some_and(|m| m.sample(s[0], s[1]) < 0.20) {
            continue;
        }
        if grid.near(s, seed_clear, u32::MAX, 0, 0) {
            continue;
        }
        let line_dtest = if is_primary { dtest.min(0.46 * spacing) } else { dtest };
        let id = grid.dead.len() as u32;
        grid.dead.push(false);
        grid.insert(s, id, 0);
        let d0 = align(sampler.dir(s[0], s[1]), u);
        for (side, sgn) in [1.0f64, -1.0].into_iter().enumerate() {
            halves[side].clear();
            clipped[side] = false;
            let mut heading = [d0[0] * sgn, d0[1] * sgn];
            let mut q = s;
            let mut turn = 0.0;
            for k in 1..=max_half {
                let k1 = align(sampler.dir(q[0], q[1]), heading);
                let mid = [q[0] + k1[0] * step * 0.5, q[1] + k1[1] * step * 0.5];
                let k2 = align(sampler.dir(mid[0], mid[1]), k1);
                let dot = heading[0] * k2[0] + heading[1] * k2[1];
                if dot < MIN_STEP_COS {
                    clipped[side] = true;
                    break;
                }
                turn += dot.clamp(-1.0, 1.0).acos();
                if turn > MAX_TURN {
                    clipped[side] = true;
                    break;
                }
                let nq = [q[0] + k2[0] * step, q[1] + k2[1] * step];
                if !inside(bounds, nq) {
                    clipped[side] = false;
                    break;
                }
                let idx = if side == 0 { k } else { -k };
                if grid.near(nq, line_dtest, id, idx, lag) {
                    clipped[side] = true;
                    break;
                }
                grid.insert(nq, id, idx);
                halves[side].push(nq);
                heading = k2;
                q = nq;
            }
        }
        let n = halves[0].len() + halves[1].len() + 1;
        let len = n as f64 * step;
        if n < 3 || len < 1.2 * spacing {
            grid.dead[id as usize] = true;
            continue;
        }
        let mut line: Vec<Pt> = Vec::with_capacity(n);
        line.extend(halves[1].iter().rev());
        line.push(s);
        line.extend(halves[0].iter());
        let ns = crate::geom::normals(&line);
        for k in (0..line.len()).step_by(seed_every) {
            let (p, nvec) = (line[k], ns[k]);
            let a = [p[0] + nvec[0] * spacing, p[1] + nvec[1] * spacing];
            let b = [p[0] - nvec[0] * spacing, p[1] - nvec[1] * spacing];
            if mask.is_none_or(|m| m.sample(a[0], a[1]) > 0.25) {
                queue.push_back(a);
            }
            if mask.is_none_or(|m| m.sample(b[0], b[1]) > 0.25) {
                queue.push_back(b);
            }
        }
        total += line.len();
        lines.push(Streamline { pts: line, clip_start: clipped[1], clip_end: clipped[0] });
        if total > MAX_POINTS {
            break;
        }
    }
    lines
}

/// Clips a polyline `(pts, s, clip_start, clip_end)` to either the subject (`keep_subject = true`,
/// `mask >= 0.5`) or background (`keep_subject = false`, `mask <= 0.5`) with exact linear
/// interpolation at the `0.5` crossing. Ends cut by the subject/background silhouette have
/// `clip_start`/`clip_end = false` so the two systems meet cleanly along the boundary.
pub fn clip_by_mask(
    pts: &[Pt],
    s: &[f64],
    clip_start: bool,
    clip_end: bool,
    mask: &doodla_core::Field,
    keep_subject: bool,
) -> Vec<(Vec<Pt>, Vec<f64>, bool, bool)> {
    let n = pts.len().min(s.len());
    if n < 2 {
        return Vec::new();
    }
    let val = |p: Pt| -> f64 {
        let m = mask.sample(p[0], p[1]) as f64;
        if keep_subject { m - 0.5 } else { 0.5 - m }
    };
    let mut out = Vec::new();
    let mut cur_p: Vec<Pt> = Vec::new();
    let mut cur_s: Vec<f64> = Vec::new();
    let mut cur_cs = false;

    let mut v_prev = val(pts[0]);
    if v_prev >= 0.0 {
        cur_p.push(pts[0]);
        cur_s.push(s[0]);
        cur_cs = clip_start;
    }

    for i in 1..n {
        let v_cur = val(pts[i]);
        let p0 = pts[i - 1];
        let p1 = pts[i];
        let s0 = s[i - 1];
        let s1 = s[i];
        if v_prev >= 0.0 && v_cur >= 0.0 {
            cur_p.push(p1);
            cur_s.push(s1);
        } else if v_prev >= 0.0 && v_cur < 0.0 {
            let denom = (v_prev - v_cur).max(1e-12);
            let t = (v_prev / denom).clamp(0.0, 1.0);
            if t > 1e-6 {
                cur_p.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
                cur_s.push(s0 + (s1 - s0) * t);
            }
            if cur_p.len() >= 2 {
                out.push((std::mem::take(&mut cur_p), std::mem::take(&mut cur_s), cur_cs, false));
            } else {
                cur_p.clear();
                cur_s.clear();
            }
        } else if v_prev < 0.0 && v_cur >= 0.0 {
            let denom = (v_cur - v_prev).max(1e-12);
            let t = (-v_prev / denom).clamp(0.0, 1.0);
            cur_p.clear();
            cur_s.clear();
            cur_cs = false;
            if t < 1.0 - 1e-6 {
                cur_p.push([p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t]);
                cur_s.push(s0 + (s1 - s0) * t);
            }
            cur_p.push(p1);
            cur_s.push(s1);
        }
        v_prev = v_cur;
    }
    if cur_p.len() >= 2 {
        out.push((cur_p, cur_s, cur_cs, clip_end));
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parallel_lines_cover_the_region_at_spacing() {
        let r = Rect::new(0.0, 0.0, 100.0, 50.0);
        let lines = parallel(r, 0.0, 5.0, [0.0, 0.0], 1.0);
        // Rows from y = -5 to 55 (one spacing past each edge).
        assert_eq!(lines.len(), 13);
        assert!(lines.iter().all(|(l, _)| (l[1][1] - l[0][1]).abs() < 1e-9));
    }

    #[test]
    fn parallel_lines_are_stable_under_cropping() {
        let full = parallel(Rect::new(0.0, 0.0, 100.0, 100.0), 0.4, 3.0, [50.0, 50.0], 1.0);
        let crop = parallel(Rect::new(40.0, 40.0, 20.0, 20.0), 0.4, 3.0, [50.0, 50.0], 1.0);
        for (l, k) in &crop {
            let (f, _) = full.iter().find(|(_, kk)| kk == k).unwrap();
            let p = l[l.len() / 2];
            assert!(f.iter().any(|q| dist(*q, p) < 1e-6));
        }
    }

    #[test]
    fn streamlines_keep_their_distance() {
        let r = Rect::new(0.0, 0.0, 100.0, 100.0);
        let o = Orient::constant(0.3, r);
        let lines = streamlines(&o, r, 5.0, 0.72, 1.5, 1);
        assert!(lines.len() > 15, "{}", lines.len());
        let a = &lines[0];
        for b in &lines[1..] {
            for p in a.iter().step_by(4) {
                for q in b.iter().step_by(4) {
                    assert!(dist(*p, *q) > 0.72 * 5.0 - 0.3);
                }
            }
        }
    }

    #[test]
    fn spiral_turns_are_spacing_apart() {
        let lines = spiral(Rect::new(0.0, 0.0, 100.0, 100.0), [50.0, 50.0], 4.0, 1.0);
        assert!(!lines.is_empty());
        let total: f64 = lines.iter().map(|l| crate::geom::length(l)).sum();
        // About pi * R^2 / spacing of line over the covered disc.
        assert!(total > 2000.0, "{total}");
    }
}
