//! Islamic star patterns by the polygons-in-contact method.
//!
//! Start from a tiling of regular polygons. From the middle of every edge send two
//! rays into each tile, at the same angle to the edge, one leaning each way. In
//! each tile the ray leaning toward a corner meets the ray from the next edge
//! leaning toward the same corner, and the lines between edge midpoints and those
//! meeting points draw a star in every tile. Across an edge the rays of the two
//! tiles line up, so the lines run on straight from tile to tile, crossing at the
//! edge midpoints, which is what lets them be interlaced. The contact angle sets
//! how sharp the stars are.

use crate::common::P;
use doodla_core::Rect;
use std::collections::HashMap;
use std::f64::consts::{PI, SQRT_2, TAU};

/// The tilings, by name.
pub const PATTERNS: [&str; 5] = ["octagon", "hexagon", "dodecagon", "girih", "square"];

/// A tile of a tiling and its kind (which of the cell's polygons it is).
pub struct Tile {
    /// Corners, counterclockwise on the page (y down).
    pub pts: Vec<P>,
    /// Kind, for coloring.
    pub kind: usize,
}

fn regular(c: P, r: f64, n: usize, a0: f64) -> Vec<P> {
    (0..n)
        .map(|i| {
            let a = a0 + TAU * i as f64 / n as f64;
            [c[0] + r * a.cos(), c[1] + r * a.sin()]
        })
        .collect()
}

/// The unit cell of a tiling with edge length 1: two lattice vectors and polygons
/// (center, sides, start angle, kind).
/// One polygon of a unit cell: center, sides, start angle, kind.
type Poly = (P, usize, f64, usize);

fn cell(pattern: &str) -> ([P; 2], Vec<Poly>) {
    match pattern {
        "hexagon" => {
            let a = [3f64.sqrt(), 0.0];
            let b = [3f64.sqrt() / 2.0, 1.5];
            ([a, b], vec![([0.0, 0.0], 6, PI / 6.0, 0)])
        }
        "dodecagon" => {
            let r12 = 1.0 / (2.0 * (PI / 12.0).tan());
            let a = [2.0 * r12, 0.0];
            let b = [r12, r12 * 3f64.sqrt()];
            let c1 = [(a[0] + b[0]) / 3.0, (a[1] + b[1]) / 3.0];
            let c2 = [2.0 * c1[0], 2.0 * c1[1]];
            ([a, b], vec![([0.0, 0.0], 12, PI / 12.0, 0), (c1, 3, PI / 6.0, 1), (c2, 3, PI / 2.0, 1)])
        }
        "square" => ([[1.0, 0.0], [0.0, 1.0]], vec![([0.5, 0.5], 4, PI / 4.0, 0)]),
        _ => {
            // Octagons and squares (4.8.8).
            let w = 1.0 + SQRT_2;
            ([[w, 0.0], [0.0, w]], vec![([0.0, 0.0], 8, PI / 8.0, 0), ([w / 2.0, w / 2.0], 4, 0.0, 1)])
        }
    }
}

/// Circumradius of a regular `n`-gon with edge length 1.
fn circumradius(n: usize) -> f64 {
    1.0 / (2.0 * (PI / n as f64).sin())
}

/// The tiles covering `r` (plus a margin), scaled so one lattice step is `size`,
/// turned by `angle` about the middle of `r`.
pub fn tiles(pattern: &str, r: Rect, size: f64, angle: f64) -> Vec<Tile> {
    if pattern == "girih" {
        return girih(r, size, angle);
    }
    let ([a, b], polys) = cell(pattern);
    let unit = (a[0] * a[0] + a[1] * a[1]).sqrt();
    let k = size / unit;
    let (sa, ca) = angle.sin_cos();
    let (cx, cy) = (r.x + r.w * 0.5, r.y + r.h * 0.5);
    let rot = |p: P| -> P { [cx + (p[0] * ca - p[1] * sa) * k, cy + (p[0] * sa + p[1] * ca) * k] };
    let reach = ((r.w * r.w + r.h * r.h).sqrt() * 0.5 / size + 2.0).ceil() as i64;
    let det = a[0] * b[1] - a[1] * b[0];
    let mut out = Vec::new();
    // Lattice points whose cell can touch the rectangle.
    let span = (reach as f64 * unit / det.abs().sqrt()).ceil() as i64 * 2 + 2;
    for i in -span..=span {
        for j in -span..=span {
            let o = [a[0] * i as f64 + b[0] * j as f64, a[1] * i as f64 + b[1] * j as f64];
            if (o[0] * o[0] + o[1] * o[1]).sqrt() > reach as f64 * unit + unit * 2.0 {
                continue;
            }
            for &(c, n, a0, kind) in &polys {
                let pts: Vec<P> =
                    regular([o[0] + c[0], o[1] + c[1]], circumradius(n), n, a0).into_iter().map(rot).collect();
                out.push(Tile { pts, kind });
            }
        }
    }
    out
}

/// The periodic ten-fold girih tiling: regular decagons sharing edges on a rhombic
/// lattice whose sides meet at 72 degrees, and between every four decagons one
/// bow tie (a hexagon with angles 72, 72, 216, 72, 72, 216).
fn girih(r: Rect, size: f64, angle: f64) -> Vec<Tile> {
    let rd = circumradius(10);
    let d = 2.0 * rd * (PI / 10.0).cos();
    let a = [d, 0.0];
    let b = [d * (2.0 * PI / 5.0).cos(), d * (2.0 * PI / 5.0).sin()];
    let k = size / d;
    let (sa, ca) = angle.sin_cos();
    let (cx, cy) = (r.x + r.w * 0.5, r.y + r.h * 0.5);
    let rot = |p: P| -> P { [cx + (p[0] * ca - p[1] * sa) * k, cy + (p[0] * sa + p[1] * ca) * k] };
    let reach = (r.w * r.w + r.h * r.h).sqrt() * 0.5 / k + d * 2.0;
    let span = (reach / (d * 0.5)).ceil() as i64 + 2;
    let at = |c: P, deg: f64| -> P {
        let t = deg.to_radians();
        [c[0] + rd * t.cos(), c[1] + rd * t.sin()]
    };
    let mut out = Vec::new();
    for i in -span..=span {
        for j in -span..=span {
            let o = [a[0] * i as f64 + b[0] * j as f64, a[1] * i as f64 + b[1] * j as f64];
            if (o[0] * o[0] + o[1] * o[1]).sqrt() > reach {
                continue;
            }
            out.push(Tile { pts: regular(o, rd, 10, PI / 10.0).into_iter().map(rot).collect(), kind: 0 });
            let oa = [o[0] + a[0], o[1] + a[1]];
            let ob = [o[0] + b[0], o[1] + b[1]];
            let bowtie = [at(o, 18.0), at(oa, 126.0), at(oa, 90.0), at(ob, 342.0), at(ob, 306.0), at(o, 54.0)];
            out.push(Tile { pts: bowtie.into_iter().map(rot).collect(), kind: 1 });
        }
    }
    out
}

/// The pattern lines (one star per tile) and each tile's star polygon.
pub struct Stars {
    /// Line segments, each as (start, end).
    pub segs: Vec<(P, P)>,
    /// The star outline of each tile, with the tile's kind.
    pub stars: Vec<(Vec<P>, usize)>,
}

/// Sends the contact rays at angle `theta` (radians from the edge) into every tile.
/// Each ray is paired with the ray it meets soonest (shortest combined length, each
/// ray used once): in a regular polygon that is its neighbor leaning toward the same
/// corner, and the tile gets a star; in a tile with a reflex corner (the bow tie)
/// the rays reach across to the far side.
pub fn hankin(tiles: &[Tile], theta: f64) -> Stars {
    let (st, ct) = theta.sin_cos();
    let mut segs = Vec::new();
    let mut stars = Vec::new();
    for t in tiles {
        let n = t.pts.len();
        if n < 3 {
            continue;
        }
        let area: f64 = (0..n).map(|i| t.pts[i][0] * t.pts[(i + 1) % n][1] - t.pts[(i + 1) % n][0] * t.pts[i][1]).sum();
        let sgn = if area > 0.0 { 1.0 } else { -1.0 };
        // Rays: 2i leans back toward corner i, 2i+1 forward toward corner i+1.
        let mut rays: Vec<(P, P)> = Vec::with_capacity(2 * n);
        for i in 0..n {
            let (a, b) = (t.pts[i], t.pts[(i + 1) % n]);
            let m = [(a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5];
            let l = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt().max(1e-12);
            let e = [(b[0] - a[0]) / l, (b[1] - a[1]) / l];
            let nrm = [-e[1] * sgn, e[0] * sgn];
            rays.push((m, [-e[0] * ct + nrm[0] * st, -e[1] * ct + nrm[1] * st]));
            rays.push((m, [e[0] * ct + nrm[0] * st, e[1] * ct + nrm[1] * st]));
        }
        let mut cands: Vec<(f64, usize, usize, P)> = Vec::new();
        for i in 0..rays.len() {
            for j in i + 1..rays.len() {
                if i / 2 == j / 2 {
                    continue;
                }
                let ((p0, f), (p1, g)) = (rays[i], rays[j]);
                let den = f[0] * g[1] - f[1] * g[0];
                if den.abs() < 1e-12 {
                    continue;
                }
                let q = [p1[0] - p0[0], p1[1] - p0[1]];
                let s = (q[0] * g[1] - q[1] * g[0]) / den;
                let u = (q[0] * f[1] - q[1] * f[0]) / den;
                if s > 1e-9 && u > 1e-9 {
                    cands.push((s + u, i, j, [p0[0] + f[0] * s, p0[1] + f[1] * s]));
                }
            }
        }
        cands.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap().then(x.1.cmp(&y.1)).then(x.2.cmp(&y.2)));
        let mut used = vec![false; rays.len()];
        let mut meet: Vec<Option<P>> = vec![None; rays.len()];
        let mut adjacent = true;
        for (_, i, j, p) in cands {
            if used[i] || used[j] {
                continue;
            }
            used[i] = true;
            used[j] = true;
            segs.push((rays[i].0, p));
            segs.push((p, rays[j].0));
            meet[i] = Some(p);
            meet[j] = Some(p);
            // Neighbors leaning toward the same corner: forward of edge k, back of k+1.
            let (lo, hi) = (i.min(j), i.max(j));
            let ok = (lo % 2 == 1 && hi == lo + 1) || (lo == 0 && hi == 2 * n - 1);
            adjacent &= ok;
        }
        if adjacent && used.iter().all(|&u| u) {
            let mut star = Vec::with_capacity(2 * n);
            for i in 0..n {
                star.push(rays[2 * i].0);
                if let Some(p) = meet[2 * i + 1] {
                    star.push(p);
                }
            }
            stars.push((star, t.kind));
        }
    }
    Stars { segs, stars }
}

/// Joins segments into long lines: through every meeting of two segments, and
/// straight on through every edge midpoint where four meet.
pub fn lines(segs: &[(P, P)], tol: f64) -> Vec<(Vec<P>, bool)> {
    let key = |p: P| ((p[0] / tol).round() as i64, (p[1] / tol).round() as i64);
    let mut ids: HashMap<(i64, i64), usize> = HashMap::new();
    let mut pos: Vec<P> = Vec::new();
    let mut id = |p: P, pos: &mut Vec<P>| -> usize {
        let k = key(p);
        *ids.entry(k).or_insert_with(|| {
            pos.push(p);
            pos.len() - 1
        })
    };
    let mut edges: Vec<(usize, usize)> = Vec::with_capacity(segs.len());
    for &(a, b) in segs {
        let (i, j) = (id(a, &mut pos), id(b, &mut pos));
        if i != j && !edges.contains(&(i, j)) && !edges.contains(&(j, i)) {
            edges.push((i, j));
        }
    }
    let mut at: Vec<Vec<usize>> = vec![Vec::new(); pos.len()];
    for (e, &(i, j)) in edges.iter().enumerate() {
        at[i].push(e);
        at[j].push(e);
    }
    let dir = |from: usize, e: usize| -> [f64; 2] {
        let (i, j) = edges[e];
        let to = if i == from { j } else { i };
        let d = [pos[to][0] - pos[from][0], pos[to][1] - pos[from][1]];
        let l = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-12);
        [d[0] / l, d[1] / l]
    };
    // At a node, which edge continues a line arriving along `e`.
    let next = |node: usize, e: usize| -> Option<usize> {
        let others: Vec<usize> = at[node].iter().copied().filter(|&o| o != e).collect();
        match others.len() {
            0 => None,
            1 => Some(others[0]),
            _ => {
                let back = dir(node, e);
                // Straightest continuation: most opposite to where we came from.
                others.into_iter().min_by(|&x, &y| {
                    let dx = dir(node, x);
                    let dy = dir(node, y);
                    (dx[0] * back[0] + dx[1] * back[1]).partial_cmp(&(dy[0] * back[0] + dy[1] * back[1])).unwrap()
                })
            }
        }
    };
    let mut used = vec![false; edges.len()];
    let mut out = Vec::new();
    for e0 in 0..edges.len() {
        if used[e0] {
            continue;
        }
        // Walk forward from edge e0's second node, and backward from its first.
        let walk = |start_node: usize, start_edge: usize, used: &mut Vec<bool>| -> (Vec<usize>, bool) {
            let mut nodes = Vec::new();
            let (mut node, mut e) = (start_node, start_edge);
            loop {
                nodes.push(node);
                match next(node, e) {
                    Some(n2) if !used[n2] => {
                        used[n2] = true;
                        let (i, j) = edges[n2];
                        node = if i == node { j } else { i };
                        e = n2;
                    }
                    Some(n2) if n2 == e0 => return (nodes, true),
                    _ => return (nodes, false),
                }
            }
        };
        used[e0] = true;
        let (i0, j0) = edges[e0];
        let (fwd, closed) = walk(j0, e0, &mut used);
        let mut line: Vec<usize> = vec![i0];
        if closed {
            line.extend(fwd);
            line.pop();
        } else {
            let (back, _) = walk(i0, e0, &mut used);
            line = back.into_iter().rev().collect();
            line.extend(fwd);
        }
        // Drop points where the line runs straight on (edge midpoints), so crossings
        // fall inside segments.
        let pts: Vec<P> = line.iter().map(|&n| pos[n]).collect();
        out.push((straighten(&pts, closed), closed));
    }
    out
}

/// Removes points that lie on the straight line through their neighbors.
fn straighten(pts: &[P], closed: bool) -> Vec<P> {
    let n = pts.len();
    if n < 3 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(n);
    for i in 0..n {
        if !closed && (i == 0 || i == n - 1) {
            out.push(pts[i]);
            continue;
        }
        let a = pts[(i + n - 1) % n];
        let b = pts[i];
        let c = pts[(i + 1) % n];
        let cross = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]);
        let l = ((c[0] - a[0]).powi(2) + (c[1] - a[1]).powi(2)).sqrt().max(1e-12);
        if (cross / l).abs() > 1e-7 * l {
            out.push(b);
        }
    }
    out
}

/// The default contact angle for a pattern, radians from the edge.
pub fn default_angle(pattern: &str) -> f64 {
    match pattern {
        "hexagon" => 60f64.to_radians(),
        "dodecagon" => 60f64.to_radians(),
        "square" => 60f64.to_radians(),
        "girih" => 72f64.to_radians(),
        _ => 67.5f64.to_radians(),
    }
}
