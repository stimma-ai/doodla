//! Merged outlines: the boundary of the NonZero-filled union of overlapping contours.
//!
//! Variable fonts keep the overlapping contours their masters were drawn with, and
//! script fonts overlap neighboring letters where they join. Stroking such outlines
//! as they are draws lines inside the letters; stroking the merged outline draws only
//! the visible edge.

use crate::field::boundary_pieces;
use std::collections::HashMap;

/// A polyline: points, and whether it closes back on its first point.
pub type Loop = (Vec<[f64; 2]>, bool);

/// The boundary of the NonZero union of `contours`, chained into loops (closed where
/// the boundary closes, open runs otherwise).
pub fn merge_contours(contours: &[Vec<[f64; 2]>]) -> Vec<Loop> {
    chain(&boundary_pieces(contours))
}

/// A grid cell of an endpoint.
type Cell = (i64, i64);

/// Joins boundary pieces head to tail into loops.
fn chain(pieces: &[[f64; 4]]) -> Vec<Loop> {
    let n = pieces.len();
    if n == 0 {
        return Vec::new();
    }
    let ext = pieces.iter().flat_map(|p| p.iter()).fold(1.0f64, |m, v| m.max(v.abs()));
    let eps = ext * 1e-9;
    let cell = eps * 8.0;
    let key = |x: f64, y: f64| ((x / cell).floor() as i64, (y / cell).floor() as i64);
    let near = |a: [f64; 2], b: [f64; 2]| (a[0] - b[0]).abs() <= eps * 4.0 && (a[1] - b[1]).abs() <= eps * 4.0;
    // Two contours running along the same straight edge both report it; keep one.
    let mut used = vec![false; n];
    let mut seen: HashMap<(Cell, Cell), usize> = HashMap::with_capacity(n);
    for (i, p) in pieces.iter().enumerate() {
        let k = (key(p[0], p[1]), key(p[2], p[3]));
        let rk = (k.1, k.0);
        if let Some(&j) = seen.get(&k).or_else(|| seen.get(&rk)) {
            let q = pieces[j];
            let same = near([p[0], p[1]], [q[0], q[1]]) && near([p[2], p[3]], [q[2], q[3]]);
            let flipped = near([p[0], p[1]], [q[2], q[3]]) && near([p[2], p[3]], [q[0], q[1]]);
            if same || flipped {
                used[i] = true;
                continue;
            }
        }
        seen.insert(k, i);
    }
    let mut starts: HashMap<(i64, i64), Vec<usize>> = HashMap::with_capacity(n);
    for (i, p) in pieces.iter().enumerate() {
        if !used[i] {
            starts.entry(key(p[0], p[1])).or_default().push(i);
        }
    }
    let mut out = Vec::new();
    for s in 0..n {
        if used[s] {
            continue;
        }
        used[s] = true;
        let first = [pieces[s][0], pieces[s][1]];
        let mut pts = vec![first, [pieces[s][2], pieces[s][3]]];
        let mut cur = s;
        let mut closed = false;
        loop {
            let end = pts[pts.len() - 1];
            if pts.len() > 2 && near(end, first) {
                pts.pop();
                closed = true;
                break;
            }
            // The next piece of the same contour first, then any piece starting here.
            let mut next = None;
            if cur + 1 < n && !used[cur + 1] && near([pieces[cur + 1][0], pieces[cur + 1][1]], end) {
                next = Some(cur + 1);
            } else {
                let (kx, ky) = key(end[0], end[1]);
                'search: for dx in -1..=1 {
                    for dy in -1..=1 {
                        if let Some(list) = starts.get(&(kx + dx, ky + dy)) {
                            for &k in list {
                                if !used[k] && near([pieces[k][0], pieces[k][1]], end) {
                                    next = Some(k);
                                    break 'search;
                                }
                            }
                        }
                    }
                }
            }
            let Some(k) = next else { break };
            used[k] = true;
            pts.push([pieces[k][2], pieces[k][3]]);
            cur = k;
        }
        if pts.len() >= 2 {
            out.push((pts, closed));
        }
    }
    out
}

/// Bounds `(x0, y0, x1, y1)` of contours.
fn bounds(contours: &[Vec<[f64; 2]>]) -> Option<[f64; 4]> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for c in contours {
        for p in c {
            b[0] = b[0].min(p[0]);
            b[1] = b[1].min(p[1]);
            b[2] = b[2].max(p[0]);
            b[3] = b[3].max(p[1]);
        }
    }
    (b[0] <= b[2]).then_some(b)
}

/// Merged outlines of placed glyphs (each a list of contours, in page units). Glyphs
/// whose bounds overlap are merged together (joined script letters, kerned pairs);
/// a glyph on its own is merged alone through `alone`, which may answer from a cache.
pub fn merge_glyphs(glyphs: &[Vec<Vec<[f64; 2]>>], alone: &mut dyn FnMut(usize) -> Vec<Loop>) -> Vec<Loop> {
    let boxes: Vec<Option<[f64; 4]>> = glyphs.iter().map(|g| bounds(g)).collect();
    let mut order: Vec<usize> = (0..glyphs.len()).filter(|&i| boxes[i].is_some()).collect();
    order.sort_by(|&a, &b| boxes[a].map(|x| x[0]).unwrap_or(0.0).total_cmp(&boxes[b].map(|x| x[0]).unwrap_or(0.0)));
    // Union-find over overlapping boxes, swept along x.
    let mut parent: Vec<usize> = (0..glyphs.len()).collect();
    fn root(p: &mut [usize], mut i: usize) -> usize {
        while p[i] != i {
            p[i] = p[p[i]];
            i = p[i];
        }
        i
    }
    let mut active: Vec<usize> = Vec::new();
    for &i in &order {
        let bi = boxes[i].unwrap_or_default();
        active.retain(|&j| boxes[j].is_some_and(|bj| bj[2] > bi[0]));
        for &j in &active {
            let bj = boxes[j].unwrap_or_default();
            if bj[1] < bi[3] && bi[1] < bj[3] && bj[0] < bi[2] && bi[0] < bj[2] {
                let (ri, rj) = (root(&mut parent, i), root(&mut parent, j));
                if ri != rj {
                    parent[ri] = rj;
                }
            }
        }
        active.push(i);
    }
    let mut groups: HashMap<usize, Vec<usize>> = HashMap::new();
    for &i in &order {
        let r = root(&mut parent, i);
        groups.entry(r).or_default().push(i);
    }
    let mut keys: Vec<usize> = groups.keys().copied().collect();
    keys.sort_unstable();
    let mut out = Vec::new();
    for k in keys {
        let members = &groups[&k];
        if members.len() == 1 {
            out.extend(alone(members[0]));
        } else {
            let all: Vec<Vec<[f64; 2]>> = members.iter().flat_map(|&i| glyphs[i].iter().cloned()).collect();
            out.extend(merge_contours(&all));
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn overlapping_squares_merge_into_one_loop() {
        let a = vec![[0.0, 0.0], [2.0, 0.0], [2.0, 2.0], [0.0, 2.0]];
        let b = vec![[1.0, 0.0], [3.0, 0.0], [3.0, 2.0], [1.0, 2.0]];
        let loops = merge_contours(&[a, b]);
        assert_eq!(loops.len(), 1, "{loops:?}");
        assert!(loops[0].1);
        // No point of the merged loop lies strictly inside the union.
        for p in &loops[0].0 {
            let inside = p[0] > 1e-9 && p[0] < 3.0 - 1e-9 && p[1] > 1e-9 && p[1] < 2.0 - 1e-9;
            assert!(!inside, "{p:?}");
        }
    }

    #[test]
    fn a_hole_stays_a_separate_loop() {
        let outer = vec![[0.0, 0.0], [4.0, 0.0], [4.0, 4.0], [0.0, 4.0]];
        let hole = vec![[1.0, 1.0], [1.0, 3.0], [3.0, 3.0], [3.0, 1.0]];
        let loops = merge_contours(&[outer, hole]);
        assert_eq!(loops.len(), 2);
        assert!(loops.iter().all(|l| l.1));
    }
}
