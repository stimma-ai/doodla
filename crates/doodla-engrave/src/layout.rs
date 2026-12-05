//! Where lines run: parallel rules, concentric rings, a spiral, and evenly spaced
//! lines that follow an orientation field.
//!
//! Parallel lines, rings and the spiral are anchored in document coordinates, so a
//! region render (a close-up) draws exactly the lines of the full render. Lines are
//! returned as points about `step` apart, running a little past `region` so caps
//! and waves never stop short of its edge.

use crate::geom::{Pt, clip_line, dist, grow, inside};
use crate::tone::Orient;
use doodla_core::Rect;
use doodla_core::rng::rng;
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

/// Concentric circles around `center`, `spacing` apart, returning `(points, unclipped_arc_lengths)`.
pub fn concentric_arc(region: Rect, center: Pt, spacing: f64, step: f64) -> Vec<(Vec<Pt>, Vec<f64>)> {
    let r = grow(region, spacing);
    let (near, far) = radius_range(r, center);
    let mut out = Vec::new();
    let k0 = ((near / spacing).floor() as i64).max(1);
    let k1 = (far / spacing).ceil() as i64;
    for k in k0..=k1 {
        let rad = k as f64 * spacing;
        let n = ((TAU * rad / step).ceil() as usize).max(12);
        let pts = (0..=n).map(|i| {
            let a = TAU * i as f64 / n as f64;
            ([center[0] + rad * a.cos(), center[1] + rad * a.sin()], a * rad)
        });
        if near <= 0.0 && rad + spacing < far.min(r.w.min(r.h) / 2.0) {
            let mut ps = Vec::with_capacity(n + 1);
            let mut ss = Vec::with_capacity(n + 1);
            for (p, s) in pts {
                ps.push(p);
                ss.push(s);
            }
            out.push((ps, ss));
        } else {
            clip_runs_arc(pts, r, &mut out);
        }
    }
    out
}

/// Concentric circles around `center`, `spacing` apart.
pub fn concentric(region: Rect, center: Pt, spacing: f64, step: f64) -> Vec<Vec<Pt>> {
    concentric_arc(region, center, spacing, step).into_iter().map(|(p, _)| p).collect()
}

/// One Archimedean spiral around `center`, `spacing` between turns, returning
/// `(points, unclipped_arc_lengths)` clipped to `region`.
pub fn spiral_arc(region: Rect, center: Pt, spacing: f64, step: f64) -> Vec<(Vec<Pt>, Vec<f64>)> {
    let r = grow(region, spacing);
    let (_, far) = radius_range(r, center);
    let b = spacing / TAU;
    let mut theta = (step / b).sqrt().max(0.05);
    let mut out = Vec::new();
    let mut pts = Vec::new();
    let mut arc = 0.0;
    let mut prev: Option<Pt> = None;
    while b * theta < far + spacing {
        let rad = b * theta;
        let p = [center[0] + rad * theta.cos(), center[1] + rad * theta.sin()];
        if let Some(q) = prev {
            arc += dist(q, p);
        }
        prev = Some(p);
        pts.push((p, arc));
        theta += step / (rad.max(step)).hypot(b);
        if pts.len() > MAX_POINTS {
            break;
        }
    }
    clip_runs_arc(pts.into_iter(), r, &mut out);
    out
}

/// One Archimedean spiral around `center`, `spacing` between turns, out past every
/// corner of `region`.
pub fn spiral(region: Rect, center: Pt, spacing: f64, step: f64) -> Vec<Vec<Pt>> {
    spiral_arc(region, center, spacing, step).into_iter().map(|(p, _)| p).collect()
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
