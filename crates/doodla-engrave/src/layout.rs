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
use std::f64::consts::TAU;

/// The most points any layout produces; beyond it the spacing is too fine to draw.
pub const MAX_POINTS: usize = 12_000_000;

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

/// Splits points into the runs that lie inside `r`.
fn clip_runs(pts: impl Iterator<Item = Pt>, r: Rect, out: &mut Vec<Vec<Pt>>) {
    let mut cur: Vec<Pt> = Vec::new();
    for p in pts {
        if inside(r, p) {
            cur.push(p);
        } else if !cur.is_empty() {
            if cur.len() >= 2 {
                out.push(std::mem::take(&mut cur));
            } else {
                cur.clear();
            }
        }
    }
    if cur.len() >= 2 {
        out.push(cur);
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

/// Concentric circles around `center`, `spacing` apart.
pub fn concentric(region: Rect, center: Pt, spacing: f64, step: f64) -> Vec<Vec<Pt>> {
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
            [center[0] + rad * a.cos(), center[1] + rad * a.sin()]
        });
        if near <= 0.0 && rad + spacing < far.min(r.w.min(r.h) / 2.0) {
            out.push(pts.collect());
        } else {
            clip_runs(pts, r, &mut out);
        }
    }
    out
}

/// One Archimedean spiral around `center`, `spacing` between turns, out past every
/// corner of `region`.
pub fn spiral(region: Rect, center: Pt, spacing: f64, step: f64) -> Vec<Vec<Pt>> {
    let r = grow(region, spacing);
    let (_, far) = radius_range(r, center);
    let b = spacing / TAU;
    let mut theta = (step / b).sqrt().max(0.05);
    let mut out = Vec::new();
    let mut pts = Vec::new();
    while b * theta < far + spacing {
        let rad = b * theta;
        pts.push([center[0] + rad * theta.cos(), center[1] + rad * theta.sin()]);
        theta += step / (rad.max(step)).hypot(b);
        if pts.len() > MAX_POINTS {
            break;
        }
    }
    clip_runs(pts.into_iter(), r, &mut out);
    out
}

/// A grid point: position, the line it belongs to and its index along that line.
#[derive(Clone, Copy)]
struct GridPt {
    x: f64,
    y: f64,
    line: u32,
    idx: i32,
}

/// A uniform grid of line points for neighbor queries.
struct Grid {
    cell: f64,
    x0: f64,
    y0: f64,
    nx: usize,
    ny: usize,
    cells: Vec<Vec<GridPt>>,
    dead: Vec<bool>,
}

impl Grid {
    fn new(r: Rect, cell: f64) -> Grid {
        let cell = cell.max(r.w.max(r.h) / 4096.0);
        let nx = ((r.w / cell).ceil() as usize).max(1);
        let ny = ((r.h / cell).ceil() as usize).max(1);
        Grid { cell, x0: r.x, y0: r.y, nx, ny, cells: vec![Vec::new(); nx * ny], dead: Vec::new() }
    }
    #[inline]
    fn key(&self, p: Pt) -> (isize, isize) {
        (((p[0] - self.x0) / self.cell).floor() as isize, ((p[1] - self.y0) / self.cell).floor() as isize)
    }
    fn insert(&mut self, p: Pt, line: u32, idx: i32) {
        let (i, j) = self.key(p);
        let i = i.clamp(0, self.nx as isize - 1) as usize;
        let j = j.clamp(0, self.ny as isize - 1) as usize;
        self.cells[j * self.nx + i].push(GridPt { x: p[0], y: p[1], line, idx });
    }
    /// Whether a point of another live line, or of `line` itself more than `lag`
    /// steps from `idx`, lies within `r` of `p`.
    #[inline]
    fn near(&self, p: Pt, r: f64, line: u32, idx: i32, lag: i32) -> bool {
        let (ci, cj) = self.key(p);
        let k = (r / self.cell).ceil() as isize;
        let r2 = r * r;
        for j in (cj - k).max(0)..=(cj + k).min(self.ny as isize - 1) {
            for i in (ci - k).max(0)..=(ci + k).min(self.nx as isize - 1) {
                for q in &self.cells[j as usize * self.nx + i as usize] {
                    if (q.x - p[0]).powi(2) + (q.y - p[1]).powi(2) < r2 {
                        if q.line == line {
                            if (q.idx - idx).abs() > lag {
                                return true;
                            }
                        } else if !self.dead[q.line as usize] {
                            return true;
                        }
                    }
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
/// `separation * spacing` from every other and ends where it would crowd one.
/// Lines start in the middle and spread outward from each other, so neighbors run
/// parallel the way a hand-cut line follows the one before it.
pub fn streamlines(orient: &Orient, region: Rect, spacing: f64, separation: f64, step: f64, seed: u64) -> Vec<Vec<Pt>> {
    let bounds = grow(region, spacing * 0.5);
    let dtest = separation * spacing;
    let mut grid = Grid::new(bounds, dtest);
    let mut lines: Vec<Vec<Pt>> = Vec::new();
    let mut total = 0usize;
    let max_half = ((2.5 * (bounds.w + bounds.h) / step) as usize).max(64) as i32;
    let lag = ((2.0 * dtest / step).ceil() as i32).max(2);

    let mut queue: VecDeque<Pt> = VecDeque::new();
    queue.push_back([region.x + region.w * 0.5, region.y + region.h * 0.5]);
    let mut r = rng(seed, 0xe9a7);
    let mut fallback: Vec<Pt> = Vec::new();
    {
        let s = spacing * 2.0;
        let nx = ((bounds.w / s).ceil() as usize).clamp(1, 4096);
        let ny = ((bounds.h / s).ceil() as usize).clamp(1, 4096);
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
    let seed_every = ((spacing / step).round() as usize).max(1);
    let mut fb = 0usize;
    let mut halves: [Vec<Pt>; 2] = [Vec::new(), Vec::new()];
    loop {
        let s = if let Some(s) = queue.pop_front() {
            s
        } else if fb < fallback.len() {
            fb += 1;
            fallback[fb - 1]
        } else {
            break;
        };
        let id = grid.dead.len() as u32;
        if !inside(bounds, s) || grid.near(s, spacing * 0.95, u32::MAX, 0, 0) {
            continue;
        }
        grid.dead.push(false);
        grid.insert(s, id, 0);
        let d0 = orient.dir(s[0], s[1]);
        for (side, sgn) in [1.0f64, -1.0].into_iter().enumerate() {
            halves[side].clear();
            let mut heading = [d0[0] * sgn, d0[1] * sgn];
            let mut q = s;
            for k in 1..=max_half {
                let k1 = align(orient.dir(q[0], q[1]), heading);
                let mid = [q[0] + k1[0] * step * 0.5, q[1] + k1[1] * step * 0.5];
                let k2 = align(orient.dir(mid[0], mid[1]), k1);
                let nq = [q[0] + k2[0] * step, q[1] + k2[1] * step];
                let idx = if side == 0 { k } else { -k };
                if !inside(bounds, nq) || grid.near(nq, dtest, id, idx, lag) {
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
        if n < 3 || len < 1.5 * spacing {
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
        lines.push(line);
        if total > MAX_POINTS {
            break;
        }
    }
    lines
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
        let lines = streamlines(&o, r, 5.0, 0.6, 1.25, 1);
        assert!(lines.len() > 15, "{}", lines.len());
        let a = &lines[0];
        for b in &lines[1..] {
            for p in a.iter().step_by(4) {
                for q in b.iter().step_by(4) {
                    assert!(dist(*p, *q) > 0.6 * 5.0 - 0.3);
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
