//! Text as a field: exact Euclidean signed distance from glyph outlines.
//!
//! Computes exact distance to the true boundary of the NonZero-filled outline:
//! overlapping contours (common in variable fonts and cursive scripts) are split
//! at intersections and internal edges are discarded so no spurious zero-distance
//! seams appear inside letters. Evaluation uses a 2D BVH with triangle-inequality
//! tile pruning and SIMD-friendly inner loops, keeping 1024 x 1024 well under
//! target while eliminating pixel-grid quantization error.

use doodla_core::par;

/// Distance returned when there are no outline segments.
const FAR_DIST: f32 = 1e6;

/// One directed raw segment from a flattened closed contour, in pixel coordinates.
#[derive(Clone, Copy)]
struct RawSeg {
    x0: f64,
    y0: f64,
    x1: f64,
    y1: f64,
    min_x: f64,
    max_x: f64,
    min_y: f64,
    max_y: f64,
}

impl RawSeg {
    fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Self {
        Self { x0, y0, x1, y1, min_x: x0.min(x1), max_x: x0.max(x1), min_y: y0.min(y1), max_y: y0.max(y1) }
    }
}

/// Compact boundary segment optimized for fast `f32` point-to-segment distance.
#[derive(Clone, Copy)]
struct Seg {
    x0: f32,
    y0: f32,
    dx: f32,
    dy: f32,
    inv_len2: f32,
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
}

impl Seg {
    fn new(x0: f64, y0: f64, x1: f64, y1: f64) -> Option<Self> {
        let dx = (x1 - x0) as f32;
        let dy = (y1 - y0) as f32;
        let len2 = dx * dx + dy * dy;
        if len2 <= 1e-12 {
            return None;
        }
        let x0f = x0 as f32;
        let y0f = y0 as f32;
        let x1f = x1 as f32;
        let y1f = y1 as f32;
        Some(Self {
            x0: x0f,
            y0: y0f,
            dx,
            dy,
            inv_len2: 1.0 / len2,
            min_x: x0f.min(x1f),
            min_y: y0f.min(y1f),
            max_x: x0f.max(x1f),
            max_y: y0f.max(y1f),
        })
    }

    #[inline]
    fn dist2(&self, px: f32, py: f32) -> f32 {
        let vx = px - self.x0;
        let vy = py - self.y0;
        let t = ((vx * self.dx + vy * self.dy) * self.inv_len2).clamp(0.0, 1.0);
        let ex = vx - self.dx * t;
        let ey = vy - self.dy * t;
        ex * ex + ey * ey
    }
}

/// Flat 2D bounding volume hierarchy over boundary segments.
#[derive(Clone, Copy)]
struct BvhNode {
    min_x: f32,
    min_y: f32,
    max_x: f32,
    max_y: f32,
    first: u32,
    right: u32,
    count: u32,
}

struct Bvh {
    nodes: Vec<BvhNode>,
    segs: Vec<Seg>,
}

const LEAF_CAP: usize = 4;

impl Bvh {
    fn build(mut segs: Vec<Seg>) -> Self {
        let mut nodes = Vec::with_capacity(segs.len());
        if !segs.is_empty() {
            let n = segs.len();
            build_node(&mut segs, 0, n, &mut nodes);
        }
        Self { nodes, segs }
    }

    #[inline]
    fn root_bbox(&self) -> [f32; 4] {
        let r = &self.nodes[0];
        [r.min_x, r.min_y, r.max_x, r.max_y]
    }

    /// Exact nearest segment and squared distance from `(px, py)`.
    fn nearest(&self, px: f32, py: f32) -> (f32, Seg) {
        let mut best_d2 = f32::INFINITY;
        let mut best_seg = self.segs[0];
        let mut stack = [(0u32, 0.0f32); 64];
        let mut sp = 1usize;
        let r = &self.nodes[0];
        stack[0] = (0, dist2_pt_box(px, py, r.min_x, r.min_y, r.max_x, r.max_y));
        while sp > 0 {
            sp -= 1;
            let (ni, lb) = stack[sp];
            if lb >= best_d2 {
                continue;
            }
            let node = &self.nodes[ni as usize];
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for seg in &self.segs[start..end] {
                    let d2 = seg.dist2(px, py);
                    if d2 < best_d2 {
                        best_d2 = d2;
                        best_seg = *seg;
                    }
                }
            } else {
                let li = node.first;
                let ri = node.right;
                let l = &self.nodes[li as usize];
                let r = &self.nodes[ri as usize];
                let dl = dist2_pt_box(px, py, l.min_x, l.min_y, l.max_x, l.max_y);
                let dr = dist2_pt_box(px, py, r.min_x, r.min_y, r.max_x, r.max_y);
                // Push farther child first so the closer child is visited first.
                if dl <= dr {
                    if dr < best_d2 && sp < stack.len() {
                        stack[sp] = (ri, dr);
                        sp += 1;
                    }
                    if dl < best_d2 && sp < stack.len() {
                        stack[sp] = (li, dl);
                        sp += 1;
                    }
                } else {
                    if dl < best_d2 && sp < stack.len() {
                        stack[sp] = (li, dl);
                        sp += 1;
                    }
                    if dr < best_d2 && sp < stack.len() {
                        stack[sp] = (ri, dr);
                        sp += 1;
                    }
                }
            }
        }
        (best_d2, best_seg)
    }

    /// Collects every segment whose bounding box is within squared distance `max_d2` of `tile`.
    fn collect_box(&self, tx0: f32, ty0: f32, tx1: f32, ty1: f32, max_d2: f32, out: &mut Vec<Seg>) {
        out.clear();
        let mut stack = [0u32; 64];
        let mut sp = 1usize;
        stack[0] = 0;
        while sp > 0 {
            sp -= 1;
            let node = &self.nodes[stack[sp] as usize];
            if dist2_box_box(tx0, ty0, tx1, ty1, node.min_x, node.min_y, node.max_x, node.max_y) > max_d2 {
                continue;
            }
            if node.count > 0 {
                let start = node.first as usize;
                let end = start + node.count as usize;
                for seg in &self.segs[start..end] {
                    if dist2_box_box(tx0, ty0, tx1, ty1, seg.min_x, seg.min_y, seg.max_x, seg.max_y) <= max_d2 {
                        out.push(*seg);
                    }
                }
            } else {
                if sp + 2 <= stack.len() {
                    stack[sp] = node.right;
                    stack[sp + 1] = node.first;
                    sp += 2;
                }
            }
        }
    }
}

fn build_node(segs: &mut [Seg], start: usize, end: usize, nodes: &mut Vec<BvhNode>) -> u32 {
    let mut min_x = f32::INFINITY;
    let mut min_y = f32::INFINITY;
    let mut max_x = f32::NEG_INFINITY;
    let mut max_y = f32::NEG_INFINITY;
    for s in &segs[start..end] {
        min_x = min_x.min(s.min_x);
        min_y = min_y.min(s.min_y);
        max_x = max_x.max(s.max_x);
        max_y = max_y.max(s.max_y);
    }
    let idx = nodes.len() as u32;
    let count = end - start;
    if count <= LEAF_CAP {
        nodes.push(BvhNode { min_x, min_y, max_x, max_y, first: start as u32, right: 0, count: count as u32 });
        return idx;
    }
    nodes.push(BvhNode { min_x, min_y, max_x, max_y, first: 0, right: 0, count: 0 });
    let mid = start + count / 2;
    let split_x = (max_x - min_x) >= (max_y - min_y);
    segs[start..end].select_nth_unstable_by(mid - start, |a, b| {
        let ca = if split_x { a.min_x + a.max_x } else { a.min_y + a.max_y };
        let cb = if split_x { b.min_x + b.max_x } else { b.min_y + b.max_y };
        ca.total_cmp(&cb)
    });
    let left = build_node(segs, start, mid, nodes);
    let right = build_node(segs, mid, end, nodes);
    nodes[idx as usize].first = left;
    nodes[idx as usize].right = right;
    idx
}

#[inline]
fn dist2_pt_box(px: f32, py: f32, min_x: f32, min_y: f32, max_x: f32, max_y: f32) -> f32 {
    let dx = (min_x - px).max(0.0).max(px - max_x);
    let dy = (min_y - py).max(0.0).max(py - max_y);
    dx * dx + dy * dy
}

#[inline]
fn dist2_box_box(ax0: f32, ay0: f32, ax1: f32, ay1: f32, bx0: f32, by0: f32, bx1: f32, by1: f32) -> f32 {
    let dx = (ax0 - bx1).max(0.0).max(bx0 - ax1);
    let dy = (ay0 - by1).max(0.0).max(by0 - ay1);
    dx * dx + dy * dy
}

/// Extracts raw closed-contour segments in pixel coordinates.
fn collect_raw_segments(contours: &[Vec<[f64; 2]>]) -> Vec<RawSeg> {
    let cap: usize = contours.iter().map(|c| c.len()).sum();
    let mut raw = Vec::with_capacity(cap);
    for c in contours {
        if c.len() < 2 {
            continue;
        }
        let n = c.len();
        for i in 0..n {
            let a = c[i];
            let b = c[(i + 1) % n];
            let dx = b[0] - a[0];
            let dy = b[1] - a[1];
            if dx * dx + dy * dy > 1e-18 {
                raw.push(RawSeg::new(a[0], a[1], b[0], b[1]));
            }
        }
    }
    raw
}

/// Exact NonZero inside/outside mask at pixel centers `(x + 0.5, y + 0.5)`.
fn scanline_inside(raw: &[RawSeg], w: usize, h: usize) -> Vec<u8> {
    let mut inside = vec![0u8; w * h];
    if raw.is_empty() || w == 0 || h == 0 {
        return inside;
    }
    let mut buckets: Vec<Vec<u32>> = vec![Vec::new(); h];
    for (idx, s) in raw.iter().enumerate() {
        if s.y0 == s.y1 {
            continue;
        }
        // Pixel center y + 0.5 is in [min_y, max_y).
        let y0 = (s.min_y - 0.5).ceil().max(0.0) as usize;
        let y1_f = s.max_y - 0.5;
        if y1_f <= 0.0 {
            continue;
        }
        // Strictly less than max_y: if max_y - 0.5 is an integer k, row k has center == max_y (excluded).
        let y1 = ((y1_f.ceil() as isize) - 1).min(h as isize - 1);
        if y0 as isize <= y1 {
            for y in y0..=(y1 as usize) {
                buckets[y].push(idx as u32);
            }
        }
    }
    par::rows_mut(&mut inside, w, |y, row| {
        let list = &buckets[y];
        if list.is_empty() {
            return;
        }
        let yc = y as f64 + 0.5;
        let mut crossings: Vec<(f64, i32)> = Vec::with_capacity(list.len());
        for &idx in list {
            let s = &raw[idx as usize];
            let up = s.y0 <= yc && s.y1 > yc;
            let dn = s.y1 <= yc && s.y0 > yc;
            if up || dn {
                let xc = s.x0 + (yc - s.y0) / (s.y1 - s.y0) * (s.x1 - s.x0);
                crossings.push((xc, if up { 1 } else { -1 }));
            }
        }
        crossings.sort_unstable_by(|a, b| a.0.total_cmp(&b.0));
        let mut winding = 0i32;
        let mut i = 0;
        let nc = crossings.len();
        while i < nc {
            let x_start = crossings[i].0;
            while i < nc && crossings[i].0 == x_start {
                winding += crossings[i].1;
                i += 1;
            }
            if winding != 0 && i < nc {
                let x_end = crossings[i].0;
                // Fill pixel centers x + 0.5 in [x_start, x_end).
                let ix0 = (x_start - 0.5).ceil().max(0.0) as usize;
                let ix1_f = (x_end - 0.5).ceil();
                let ix1 = if ix1_f <= 0.0 { 0 } else { (ix1_f as usize).min(w) };
                if ix0 < ix1 {
                    row[ix0..ix1].fill(1);
                }
            }
        }
    });
    inside
}

/// Splits raw segments at pairwise intersections and keeps only true boundary edges
/// (those separating NonZero winding == 0 from winding != 0).
fn extract_true_boundary(raw: &[RawSeg]) -> Vec<Seg> {
    true_pieces(raw).into_iter().filter_map(|[x0, y0, x1, y1]| Seg::new(x0, y0, x1, y1)).collect()
}

/// The pieces `[x0, y0, x1, y1]` of closed contours that lie on the boundary of their
/// NonZero-filled union, in contour order and direction (overlaps removed).
pub(crate) fn boundary_pieces(contours: &[Vec<[f64; 2]>]) -> Vec<[f64; 4]> {
    true_pieces(&collect_raw_segments(contours))
}

fn true_pieces(raw: &[RawSeg]) -> Vec<[f64; 4]> {
    if raw.is_empty() {
        return Vec::new();
    }
    let n = raw.len();
    let mut splits: Vec<Vec<f64>> = vec![Vec::new(); n];

    // Sweep along y to find all intersecting segment pairs in O(M * active).
    let mut order: Vec<usize> = (0..n).collect();
    order.sort_unstable_by(|&a, &b| raw[a].min_y.total_cmp(&raw[b].min_y));
    let mut active: Vec<usize> = Vec::with_capacity(64);
    for &i in &order {
        let a = &raw[i];
        let cut_y = a.min_y - 1e-7;
        active.retain(|&j| raw[j].max_y >= cut_y);
        for &j in &active {
            let b = &raw[j];
            if a.max_x < b.min_x - 1e-7 || b.max_x < a.min_x - 1e-7 {
                continue;
            }
            intersect_segments(a, b, i, j, &mut splits);
        }
        active.push(i);
    }

    // Build a y-bucket index over the original raw segments for fast winding queries.
    let mut gy0 = f64::INFINITY;
    let mut gy1 = f64::NEG_INFINITY;
    for s in raw {
        gy0 = gy0.min(s.min_y);
        gy1 = gy1.max(s.max_y);
    }
    let nbuckets = (n / 8).clamp(32, 512);
    let span_y = (gy1 - gy0).max(1e-6);
    let inv_bin = nbuckets as f64 / span_y;
    let mut ybins: Vec<Vec<u32>> = vec![Vec::new(); nbuckets];
    for (idx, s) in raw.iter().enumerate() {
        if s.y0 == s.y1 {
            continue;
        }
        let b0 = (((s.min_y - gy0) * inv_bin).floor() as isize).clamp(0, nbuckets as isize - 1) as usize;
        let b1 = (((s.max_y - gy0) * inv_bin).floor() as isize).clamp(0, nbuckets as isize - 1) as usize;
        for b in b0..=b1 {
            ybins[b].push(idx as u32);
        }
    }

    let winding_at = |x: f64, y: f64| -> i32 {
        if y < gy0 || y > gy1 {
            return 0;
        }
        let bi = (((y - gy0) * inv_bin).floor() as isize).clamp(0, nbuckets as isize - 1) as usize;
        let mut w = 0i32;
        for &idx in &ybins[bi] {
            let s = &raw[idx as usize];
            if s.max_x < x {
                continue;
            }
            if s.y0 <= y && s.y1 > y {
                let xc = s.x0 + (y - s.y0) / (s.y1 - s.y0) * (s.x1 - s.x0);
                if x < xc {
                    w += 1;
                }
            } else if s.y1 <= y && s.y0 > y {
                let xc = s.x0 + (y - s.y0) / (s.y1 - s.y0) * (s.x1 - s.x0);
                if x < xc {
                    w -= 1;
                }
            }
        }
        w
    };

    let mut out = Vec::with_capacity(n);
    for (i, s) in raw.iter().enumerate() {
        let sp = &mut splits[i];
        if sp.is_empty() {
            if is_true_boundary(s.x0, s.y0, s.x1, s.y1, &winding_at) {
                out.push([s.x0, s.y0, s.x1, s.y1]);
            }
            continue;
        }
        sp.sort_unstable_by(|a, b| a.total_cmp(b));
        let mut prev_t = 0.0;
        for &t in sp.iter().chain(std::iter::once(&1.0)) {
            if t - prev_t > 1e-7 {
                let ax = s.x0 + (s.x1 - s.x0) * prev_t;
                let ay = s.y0 + (s.y1 - s.y0) * prev_t;
                let bx = s.x0 + (s.x1 - s.x0) * t;
                let by = s.y0 + (s.y1 - s.y0) * t;
                if is_true_boundary(ax, ay, bx, by, &winding_at) {
                    out.push([ax, ay, bx, by]);
                }
                prev_t = t;
            }
        }
    }
    out
}

#[inline]
fn is_true_boundary(x0: f64, y0: f64, x1: f64, y1: f64, winding_at: &impl Fn(f64, f64) -> i32) -> bool {
    let dx = x1 - x0;
    let dy = y1 - y0;
    let len = dx.hypot(dy);
    if len <= 1e-7 {
        return false;
    }
    let mx = 0.5 * (x0 + x1);
    let my = 0.5 * (y0 + y1);
    let nx = -dy / len;
    let ny = dx / len;
    let eps = (len * 0.01).clamp(1e-6, 1e-4);
    let wp = winding_at(mx + eps * nx, my + eps * ny);
    let wm = winding_at(mx - eps * nx, my - eps * ny);
    (wp == 0) != (wm == 0)
}

fn intersect_segments(a: &RawSeg, b: &RawSeg, ia: usize, ib: usize, splits: &mut [Vec<f64>]) {
    let rx = a.x1 - a.x0;
    let ry = a.y1 - a.y0;
    let sx = b.x1 - b.x0;
    let sy = b.y1 - b.y0;
    let qpx = b.x0 - a.x0;
    let qpy = b.y0 - a.y0;
    let denom = rx * sy - ry * sx;
    let scale = (rx * rx + ry * ry).sqrt() * (sx * sx + sy * sy).sqrt();
    if denom.abs() > 1e-11 * scale.max(1e-12) {
        let t = (qpx * sy - qpy * sx) / denom;
        let u = (qpx * ry - qpy * rx) / denom;
        if (-1e-7..=1.0 + 1e-7).contains(&t) && (-1e-7..=1.0 + 1e-7).contains(&u) {
            if t > 1e-7 && t < 1.0 - 1e-7 {
                splits[ia].push(t);
            }
            if u > 1e-7 && u < 1.0 - 1e-7 {
                splits[ib].push(u);
            }
        }
    } else if scale > 1e-12 {
        // Nearly collinear: check perpendicular distance and project endpoints.
        let alen = (rx * rx + ry * ry).sqrt();
        let perp = (qpx * ry - qpy * rx).abs() / alen;
        if perp < 1e-6 {
            let inv_a = 1.0 / (rx * rx + ry * ry);
            let t0 = ((b.x0 - a.x0) * rx + (b.y0 - a.y0) * ry) * inv_a;
            let t1 = ((b.x1 - a.x0) * rx + (b.y1 - a.y0) * ry) * inv_a;
            if t0 > 1e-7 && t0 < 1.0 - 1e-7 {
                splits[ia].push(t0);
            }
            if t1 > 1e-7 && t1 < 1.0 - 1e-7 {
                splits[ia].push(t1);
            }
            let inv_b = 1.0 / (sx * sx + sy * sy);
            let u0 = ((a.x0 - b.x0) * sx + (a.y0 - b.y0) * sy) * inv_b;
            let u1 = ((a.x1 - b.x0) * sx + (a.y1 - b.y0) * sy) * inv_b;
            if u0 > 1e-7 && u0 < 1.0 - 1e-7 {
                splits[ib].push(u0);
            }
            if u1 > 1e-7 && u1 < 1.0 - 1e-7 {
                splits[ib].push(u1);
            }
        }
    }
}

/// Evaluates exact signed distance for a tile `[x0..x1] x [y0..y1]` within a band
/// starting at `band_y0`, subdividing if the candidate list is large.
#[allow(clippy::too_many_arguments)]
fn eval_tile(
    cands: &[Seg],
    x0: usize,
    y0: usize,
    x1: usize,
    y1: usize,
    band_y0: usize,
    w: usize,
    inside: &[u8],
    band: &mut [f32],
    max_dist: Option<f32>,
    scratch: &mut Vec<Seg>,
) {
    let tw = x1 - x0;
    let th = y1 - y0;
    if tw == 0 || th == 0 {
        return;
    }
    if cands.is_empty() {
        let far = max_dist.map(|m| m + 1.0).unwrap_or(FAR_DIST);
        for y in y0..y1 {
            let row = &mut band[(y - band_y0) * w + x0..(y - band_y0) * w + x1];
            let ins = &inside[y * w + x0..y * w + x1];
            for (o, &i) in row.iter_mut().zip(ins) {
                *o = if i != 0 { -far } else { far };
            }
        }
        return;
    }
    if cands.len() > 12 && (tw > 4 || th > 4) {
        let xm = x0 + tw / 2;
        let ym = y0 + th / 2;
        let sub_rects = [(x0, y0, xm, ym), (xm, y0, x1, ym), (x0, ym, xm, y1), (xm, ym, x1, y1)];
        let base_len = scratch.len();
        for (sx0, sy0, sx1, sy1) in sub_rects {
            if sx0 >= sx1 || sy0 >= sy1 {
                continue;
            }
            let tx0 = sx0 as f32 + 0.5;
            let ty0 = sy0 as f32 + 0.5;
            let tx1 = (sx1 - 1) as f32 + 0.5;
            let ty1 = (sy1 - 1) as f32 + 0.5;
            let cx = 0.5 * (tx0 + tx1);
            let cy = 0.5 * (ty0 + ty1);
            let mut best_d2 = f32::INFINITY;
            let mut best_s = cands[0];
            for s in cands {
                let d2 = s.dist2(cx, cy);
                if d2 < best_d2 {
                    best_d2 = d2;
                    best_s = *s;
                }
            }
            let mut u2 = corner_max_d2(tx0, ty0, tx1, ty1, &best_s) * 1.0002 + 1e-4;
            if let Some(md) = max_dist {
                u2 = u2.min((md + 0.05) * (md + 0.05));
            }
            scratch.truncate(base_len);
            for s in cands {
                if dist2_box_box(tx0, ty0, tx1, ty1, s.min_x, s.min_y, s.max_x, s.max_y) <= u2 {
                    scratch.push(*s);
                }
            }
            let sub_cands: Vec<Seg> = scratch[base_len..].to_vec();
            eval_tile(&sub_cands, sx0, sy0, sx1, sy1, band_y0, w, inside, band, max_dist, scratch);
        }
        scratch.truncate(base_len);
        return;
    }

    // Leaf tile: contiguous SIMD-friendly inner loop over pixels in each row.
    debug_assert!(tw <= 16);
    let mut best = [0.0f32; 16];
    let px0 = x0 as f32 + 0.5;
    let clamp_far = max_dist.map(|m| m + 1.0);
    for y in y0..y1 {
        let py = y as f32 + 0.5;
        best[..tw].fill(f32::INFINITY);
        for seg in cands {
            let sx0 = seg.x0;
            let dx = seg.dx;
            let dy = seg.dy;
            let inv = seg.inv_len2;
            let vy = py - seg.y0;
            for i in 0..tw {
                let vx = px0 + i as f32 - sx0;
                let t = ((vx * dx + vy * dy) * inv).clamp(0.0, 1.0);
                let ex = vx - dx * t;
                let ey = vy - dy * t;
                let d2 = ex * ex + ey * ey;
                if d2 < best[i] {
                    best[i] = d2;
                }
            }
        }
        let row = &mut band[(y - band_y0) * w + x0..(y - band_y0) * w + x1];
        let ins = &inside[y * w + x0..y * w + x1];
        for i in 0..tw {
            let d = if best[i].is_finite() { best[i].sqrt() } else { clamp_far.unwrap_or(FAR_DIST) };
            row[i] = if ins[i] != 0 { -d } else { d };
        }
    }
}

#[inline]
fn corner_max_d2(tx0: f32, ty0: f32, tx1: f32, ty1: f32, s: &Seg) -> f32 {
    s.dist2(tx0, ty0).max(s.dist2(tx1, ty0)).max(s.dist2(tx0, ty1)).max(s.dist2(tx1, ty1))
}

/// Exact Euclidean signed distance in pixels from closed contours (in pixel
/// coordinates): negative inside the NonZero-filled shape, positive outside, zero on
/// the outline.
///
/// When `max_dist` is `Some(d)`, distances are exact everywhere within `d` pixels of
/// the boundary and guaranteed to have magnitude `>= d` beyond it (used by bevel, halo
/// and stroke clip to skip distant tiles).
pub fn signed_distance_from_contours(
    contours: &[Vec<[f64; 2]>],
    w: usize,
    h: usize,
    max_dist: Option<f32>,
) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let raw = collect_raw_segments(contours);
    if raw.is_empty() {
        return vec![FAR_DIST; w * h];
    }
    let (inside, true_segs) = par::join(|| scanline_inside(&raw, w, h), || extract_true_boundary(&raw));
    if true_segs.is_empty() {
        return vec![FAR_DIST; w * h];
    }
    let bvh = Bvh::build(true_segs);
    let root = bvh.root_bbox();
    let mut out = vec![0.0f32; w * h];
    const TILE: usize = 16;
    let md_limit = max_dist.map(|m| m + 0.05);
    let md_limit2 = md_limit.map(|m| m * m);

    par::bands_mut(&mut out, w, TILE, |y0, band| {
        let th = (band.len() / w).min(h - y0);
        let y1 = y0 + th;
        let ty0 = y0 as f32 + 0.5;
        let ty1 = (y1 - 1) as f32 + 0.5;
        let cy = 0.5 * (ty0 + ty1);
        let mut cands: Vec<Seg> = Vec::with_capacity(32);
        let mut scratch: Vec<Seg> = Vec::with_capacity(64);
        let mut x0 = 0;
        while x0 < w {
            let x1 = (x0 + TILE).min(w);
            let tx0 = x0 as f32 + 0.5;
            let tx1 = (x1 - 1) as f32 + 0.5;
            let cx = 0.5 * (tx0 + tx1);
            let far_skip =
                md_limit2.is_some_and(|m2| dist2_box_box(tx0, ty0, tx1, ty1, root[0], root[1], root[2], root[3]) > m2);
            if far_skip {
                eval_tile(&[], x0, y0, x1, y1, y0, w, &inside, band, max_dist, &mut scratch);
                x0 = x1;
                continue;
            }
            let (d0_sq, s0) = bvh.nearest(cx, cy);
            if let Some(md) = md_limit {
                let half_diag = 0.5 * ((tx1 - tx0).hypot(ty1 - ty0));
                if d0_sq.sqrt() - half_diag > md {
                    eval_tile(&[], x0, y0, x1, y1, y0, w, &inside, band, max_dist, &mut scratch);
                    x0 = x1;
                    continue;
                }
            }
            let mut u2 = corner_max_d2(tx0, ty0, tx1, ty1, &s0) * 1.0002 + 1e-4;
            if let Some(m2) = md_limit2 {
                u2 = u2.min(m2);
            }
            bvh.collect_box(tx0, ty0, tx1, ty1, u2, &mut cands);
            eval_tile(&cands, x0, y0, x1, y1, y0, w, &inside, band, max_dist, &mut scratch);
            x0 = x1;
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn exact_distance_of_a_rectangle() {
        let (w, h) = (20, 10);
        // Rectangle [5, 15] x [2, 8] in pixel coordinates.
        let rect = vec![vec![[5.0, 2.0], [15.0, 2.0], [15.0, 8.0], [5.0, 8.0]]];
        let d = signed_distance_from_contours(&rect, w, h, None);
        // Pixel (10, 5) has center (10.5, 5.5): distance to bottom edge y=8 is 2.5 (inside -> -2.5).
        assert!((d[5 * w + 10] + 2.5).abs() < 1e-4, "{}", d[5 * w + 10]);
        // Pixel (3, 5) has center (3.5, 5.5): distance to left edge x=5 is 1.5 (outside -> +1.5).
        assert!((d[5 * w + 3] - 1.5).abs() < 1e-4, "{}", d[5 * w + 3]);
        // Corner pixel (2, 0) has center (2.5, 0.5): distance to corner (5, 2) is hypot(2.5, 1.5).
        let expect = 2.5f32.hypot(1.5);
        assert!((d[2] - expect).abs() < 1e-4, "{} vs {}", d[2], expect);
    }

    #[test]
    fn exact_distance_of_a_tilted_edge_and_circle() {
        // Circle of radius 20 centered at (32.3, 32.7), flattened to 512 segments.
        let (cx, cy, r) = (32.3, 32.7, 20.0);
        let n = 512;
        let circle: Vec<[f64; 2]> = (0..n)
            .map(|i| {
                let a = i as f64 / n as f64 * std::f64::consts::TAU;
                [cx + r * a.cos(), cy + r * a.sin()]
            })
            .collect();
        let (w, h) = (64, 64);
        let d = signed_distance_from_contours(&[circle], w, h, None);
        let mut max_err = 0.0f32;
        for y in 0..h {
            for x in 0..w {
                let exact = ((x as f64 + 0.5 - cx).hypot(y as f64 + 0.5 - cy) - r) as f32;
                let err = (d[y * w + x] - exact).abs();
                max_err = max_err.max(err);
            }
        }
        assert!(max_err < 0.01, "max circle SDF error was {max_err}");
    }

    #[test]
    fn overlapping_contours_leave_no_internal_seam() {
        // Two overlapping squares: [10, 30] x [10, 30] and [20, 40] x [10, 30].
        // Their union is [10, 40] x [10, 30]; the internal edges at x=20 and x=30 must vanish.
        let a = vec![[10.0, 10.0], [30.0, 10.0], [30.0, 30.0], [10.0, 30.0]];
        let b = vec![[20.0, 10.0], [40.0, 10.0], [40.0, 30.0], [20.0, 30.0]];
        let (w, h) = (50, 40);
        let d = signed_distance_from_contours(&[a, b], w, h, None);
        // At pixel (20, 20), center is (20.5, 20.5) right next to the old internal edge x=20.
        // True distance to union boundary is 9.5 (to y=30).
        let v = d[20 * w + 20];
        assert!((v + 9.5).abs() < 1e-3, "internal overlap leaked into SDF: {v}");
    }
}
