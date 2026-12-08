//! Interlace: any set of lines drawn as bands that pass alternately over and under
//! each other wherever they cross.
//!
//! Crossings are found geometrically. Each crossing has two passes (one per line);
//! along every line the passes alternate over, under, over, and at each crossing
//! exactly one pass is over. That is a two-coloring of the passes, solved by a
//! breadth-first walk (for the planar line sets ornament uses it always succeeds;
//! a line closing on an odd count keeps one double pass). The bands are drawn whole,
//! then each crossing's upper pass is drawn again over a short stretch, its outline
//! cutting the gap in the band beneath.

use doodla_core::{Color, Layer};
use doodla_vector::{Affine, Cap, Join, Paint, Point, Polyline, StrokeStyle};
use std::collections::VecDeque;

/// One line to interlace.
#[derive(Clone, Debug)]
pub struct Strand {
    /// Points in document units.
    pub pts: Vec<[f64; 2]>,
    /// Whether the last point joins the first.
    pub closed: bool,
    /// Band color.
    pub color: Color,
}

/// How bands are drawn.
#[derive(Clone, Debug)]
pub struct Band {
    /// Width of the band's face.
    pub width: f64,
    /// Width of the outline on each side (0 for none).
    pub outline: f64,
    /// Outline color (also the color of the gaps at crossings).
    pub outline_color: Color,
    /// A line along the middle of the band (a double-line strap), as (width, color).
    pub center: Option<(f64, Color)>,
    /// 0 flat, 1 rounded like a cord.
    pub shading: f32,
    /// Whether crossings pass over and under (false: just overlap in order).
    pub interlace: bool,
    /// Caps on open lines.
    pub cap: Cap,
}

/// A crossing between pass `a` (strand, arc length) and pass `b`.
#[derive(Clone, Copy, Debug)]
struct Crossing {
    a: (usize, f64),
    b: (usize, f64),
}

/// Points no farther than `step` apart.
pub fn densify(pts: &[[f64; 2]], closed: bool, step: f64) -> Vec<[f64; 2]> {
    let n = pts.len();
    if n < 2 || step <= 0.0 {
        return pts.to_vec();
    }
    let mut out = Vec::with_capacity(n * 2);
    let segs = if closed { n } else { n - 1 };
    for i in 0..segs {
        let a = pts[i];
        let b = pts[(i + 1) % n];
        let d = (b[0] - a[0]).hypot(b[1] - a[1]);
        let k = (d / step).ceil().max(1.0) as usize;
        for j in 0..k {
            let t = j as f64 / k as f64;
            out.push([a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]);
        }
    }
    if !closed {
        out.push(pts[n - 1]);
    }
    out
}

/// Cumulative arc length at each point (for a closed strand, one more entry: the
/// whole length back to the start).
fn cumulative(pts: &[[f64; 2]], closed: bool) -> Vec<f64> {
    let mut c = Vec::with_capacity(pts.len() + 1);
    let mut s = 0.0;
    c.push(0.0);
    for w in pts.windows(2) {
        s += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        c.push(s);
    }
    if closed && pts.len() > 1 {
        let (a, b) = (pts[pts.len() - 1], pts[0]);
        c.push(s + (b[0] - a[0]).hypot(b[1] - a[1]));
    }
    c
}

/// Segment `i` of a strand (wrapping for closed ones).
#[inline]
fn seg(pts: &[[f64; 2]], i: usize) -> ([f64; 2], [f64; 2]) {
    (pts[i], pts[(i + 1) % pts.len()])
}

fn seg_count(pts: &[[f64; 2]], closed: bool) -> usize {
    if closed { pts.len() } else { pts.len().saturating_sub(1) }
}

/// Every crossing between the strands, with arc lengths along both.
fn crossings(
    strands: &[(Vec<[f64; 2]>, bool)],
    cums: &[Vec<f64>],
    cell: f64,
    limit: usize,
) -> Result<Vec<Crossing>, String> {
    // Bucket segments by the grid cells their bounding boxes touch.
    let mut buckets: std::collections::HashMap<(i64, i64), Vec<(u32, u32)>> = std::collections::HashMap::new();
    for (si, (pts, closed)) in strands.iter().enumerate() {
        for i in 0..seg_count(pts, *closed) {
            let (a, b) = seg(pts, i);
            let (x0, x1) = (a[0].min(b[0]), a[0].max(b[0]));
            let (y0, y1) = (a[1].min(b[1]), a[1].max(b[1]));
            for cx in (x0 / cell).floor() as i64..=(x1 / cell).floor() as i64 {
                for cy in (y0 / cell).floor() as i64..=(y1 / cell).floor() as i64 {
                    buckets.entry((cx, cy)).or_default().push((si as u32, i as u32));
                }
            }
        }
    }
    let mut keys: Vec<(i64, i64)> = buckets.keys().copied().collect();
    keys.sort_unstable();
    let mut seen = std::collections::HashSet::new();
    let mut out = Vec::new();
    for k in keys {
        let list = &buckets[&k];
        for p in 0..list.len() {
            for q in p + 1..list.len() {
                let (sa, ia) = (list[p].0 as usize, list[p].1 as usize);
                let (sb, ib) = (list[q].0 as usize, list[q].1 as usize);
                if sa == sb {
                    let n = seg_count(&strands[sa].0, strands[sa].1);
                    let d = ia.abs_diff(ib);
                    if d <= 1 || (strands[sa].1 && d == n - 1) {
                        continue;
                    }
                }
                let key = if (sa, ia) < (sb, ib) { (sa, ia, sb, ib) } else { (sb, ib, sa, ia) };
                if seen.contains(&key) {
                    continue;
                }
                let (a0, a1) = seg(&strands[sa].0, ia);
                let (b0, b1) = seg(&strands[sb].0, ib);
                let r = [a1[0] - a0[0], a1[1] - a0[1]];
                let s = [b1[0] - b0[0], b1[1] - b0[1]];
                let den = r[0] * s[1] - r[1] * s[0];
                if den.abs() < 1e-14 {
                    continue;
                }
                let qp = [b0[0] - a0[0], b0[1] - a0[1]];
                let t = (qp[0] * s[1] - qp[1] * s[0]) / den;
                let u = (qp[0] * r[1] - qp[1] * r[0]) / den;
                if (0.0..1.0).contains(&t) && (0.0..1.0).contains(&u) {
                    seen.insert(key);
                    let la = cums[sa][ia] + t * (cums[sa][ia + 1] - cums[sa][ia]);
                    let lb = cums[sb][ib] + u * (cums[sb][ib + 1] - cums[sb][ib]);
                    out.push(Crossing { a: (sa, la), b: (sb, lb) });
                    if out.len() > limit {
                        return Err(format!("more than {limit} crossings"));
                    }
                }
            }
        }
    }
    // A stable order, whatever the hash map did.
    out.sort_by(|x, y| (x.a.0, x.a.1, x.b.0, x.b.1).partial_cmp(&(y.a.0, y.a.1, y.b.0, y.b.1)).unwrap());
    Ok(out)
}

/// For each crossing, whether pass `a` is the upper one.
fn alternate(cr: &[Crossing], nstrands: usize, closed: &[bool]) -> Vec<bool> {
    // Passes: 2 per crossing. Along each strand, its passes in order.
    let mut along: Vec<Vec<(f64, usize)>> = vec![Vec::new(); nstrands];
    for (i, c) in cr.iter().enumerate() {
        along[c.a.0].push((c.a.1, 2 * i));
        along[c.b.0].push((c.b.1, 2 * i + 1));
    }
    let np = cr.len() * 2;
    let mut nb: Vec<Vec<usize>> = vec![Vec::new(); np];
    for i in 0..cr.len() {
        nb[2 * i].push(2 * i + 1);
        nb[2 * i + 1].push(2 * i);
    }
    for (s, list) in along.iter_mut().enumerate() {
        list.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
        for w in list.windows(2) {
            nb[w[0].1].push(w[1].1);
            nb[w[1].1].push(w[0].1);
        }
        if closed[s] && list.len() > 2 {
            let (f, l) = (list[0].1, list[list.len() - 1].1);
            nb[f].push(l);
            nb[l].push(f);
        }
    }
    let mut over: Vec<Option<bool>> = vec![None; np];
    let mut q = VecDeque::new();
    for start in 0..np {
        if over[start].is_some() {
            continue;
        }
        over[start] = Some(true);
        q.push_back(start);
        while let Some(p) = q.pop_front() {
            let v = over[p].unwrap();
            for &n in &nb[p] {
                if over[n].is_none() {
                    over[n] = Some(!v);
                    q.push_back(n);
                }
            }
        }
    }
    (0..cr.len()).map(|i| over[2 * i].unwrap_or(true)).collect()
}

/// The stretch of a strand from arc length `s0` to `s1` (wrapping on closed ones).
fn stretch(pts: &[[f64; 2]], cum: &[f64], closed: bool, s0: f64, s1: f64) -> Vec<[f64; 2]> {
    let total = *cum.last().unwrap();
    let at = |s: f64| -> [f64; 2] {
        let s = if closed { s.rem_euclid(total) } else { s.clamp(0.0, total) };
        let i = cum.partition_point(|&c| c <= s).clamp(1, cum.len() - 1) - 1;
        let (a, b) = seg(pts, i.min(seg_count(pts, closed) - 1));
        let len = (cum[i + 1] - cum[i]).max(1e-12);
        let t = ((s - cum[i]) / len).clamp(0.0, 1.0);
        [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
    };
    let (s0, s1) = if closed { (s0, s1) } else { (s0.max(0.0), s1.min(total)) };
    if s1 <= s0 {
        return Vec::new();
    }
    let mut out = vec![at(s0)];
    // Interior points: walk the cumulative list, unrolling closed strands.
    let n = seg_count(pts, closed);
    let laps = if closed { [-1.0, 0.0, 1.0] } else { [0.0, 0.0, 0.0] };
    let mut inner: Vec<(f64, [f64; 2])> = Vec::new();
    for (li, lap) in laps.iter().enumerate() {
        if !closed && li > 0 {
            break;
        }
        for i in 0..=n.min(pts.len() - 1) {
            let s = cum[i] + lap * total;
            if s > s0 && s < s1 {
                inner.push((s, pts[i % pts.len()]));
            }
        }
    }
    inner.sort_by(|a, b| a.0.partial_cmp(&b.0).unwrap());
    out.extend(inner.into_iter().map(|p| p.1));
    out.push(at(s1));
    out
}

fn polylines(lines: &[(Vec<[f64; 2]>, bool)]) -> Vec<Polyline> {
    lines
        .iter()
        .filter(|(p, _)| p.len() >= 2)
        .map(|(p, c)| Polyline::from_points(p.iter().map(|q| Point::new(q[0], q[1])).collect(), *c))
        .collect()
}

fn stroke(layer: &mut Layer, lines: &[(Vec<[f64; 2]>, bool)], width: f64, color: Color, cap: Cap) {
    if width <= 0.0 || lines.is_empty() || color.a <= 0.0 {
        return;
    }
    let pls = polylines(lines);
    let style = StrokeStyle { width, cap, join: Join::Round, ..Default::default() };
    doodla_vector::stroke_polylines(layer, &pls, &Paint::solid(color), &style, Affine::IDENTITY);
}

fn mix(c: Color, to: f32, k: f32) -> Color {
    Color::rgba(c.r + (to - c.r) * k, c.g + (to - c.g) * k, c.b + (to - c.b) * k, c.a)
}

/// Draws the face of bands (everything inside the outline), grouped by color.
fn faces(layer: &mut Layer, lines: &[(Vec<[f64; 2]>, bool, Color)], band: &Band, cap: Cap) {
    let mut colors: Vec<Color> = Vec::new();
    for l in lines {
        if !colors.contains(&l.2) {
            colors.push(l.2);
        }
    }
    let w = band.width;
    for c in colors {
        let group: Vec<(Vec<[f64; 2]>, bool)> = lines.iter().filter(|l| l.2 == c).map(|l| (l.0.clone(), l.1)).collect();
        if band.shading > 0.0 {
            // A round cord: darker toward its edges, a highlight along the top.
            let k = band.shading;
            let steps = 7;
            for i in 0..steps {
                let t = i as f32 / (steps - 1) as f32;
                let across = 1.0 - t * 0.88;
                let tone = -0.42 * k * (1.0 - t).powf(1.4) + 0.42 * k * t.powi(3);
                stroke(layer, &group, w * across as f64, mix(c, if tone > 0.0 { 1.0 } else { 0.0 }, tone.abs()), cap);
            }
        } else {
            stroke(layer, &group, w, c, cap);
        }
        if let Some((cw, cc)) = band.center {
            stroke(layer, &group, cw, cc, cap);
        }
    }
}

/// Draws `strands` as interlaced bands onto `layer`. Fails only when there are far
/// too many crossings to draw.
pub fn draw(layer: &mut Layer, strands: &[Strand], band: &Band) -> Result<usize, String> {
    let step = (band.width * 0.35).max(1e-6);
    let dense: Vec<(Vec<[f64; 2]>, bool)> =
        strands.iter().filter(|s| s.pts.len() >= 2).map(|s| (densify(&s.pts, s.closed, step), s.closed)).collect();
    let colors: Vec<Color> = strands.iter().filter(|s| s.pts.len() >= 2).map(|s| s.color).collect();
    let cums: Vec<Vec<f64>> = dense.iter().map(|(p, c)| cumulative(p, *c)).collect();
    let outer = band.width + 2.0 * band.outline;
    // Whole bands: outlines, then faces.
    stroke(layer, &dense, outer, band.outline_color, band.cap);
    let whole: Vec<(Vec<[f64; 2]>, bool, Color)> =
        dense.iter().zip(&colors).map(|((p, c), col)| (p.clone(), *c, *col)).collect();
    faces(layer, &whole, band, band.cap);
    if !band.interlace {
        return Ok(0);
    }
    let cr = crossings(&dense, &cums, (outer * 2.0).max(1e-9), 2_000_000)?;
    if cr.is_empty() {
        return Ok(0);
    }
    let up = alternate(&cr, dense.len(), &dense.iter().map(|d| d.1).collect::<Vec<_>>());
    // Each strand's crossings in order, for how far a redraw may reach.
    let mut along: Vec<Vec<f64>> = vec![Vec::new(); dense.len()];
    for c in &cr {
        along[c.a.0].push(c.a.1);
        along[c.b.0].push(c.b.1);
    }
    for l in along.iter_mut() {
        l.sort_by(|a, b| a.partial_cmp(b).unwrap());
    }
    let mut outlines: Vec<(Vec<[f64; 2]>, bool)> = Vec::new();
    let mut tops: Vec<(Vec<[f64; 2]>, bool, Color)> = Vec::new();
    let want = band.width * 0.5 + band.outline * 2.0 + band.width * 0.6;
    for (i, c) in cr.iter().enumerate() {
        let (s, at) = if up[i] { c.a } else { c.b };
        let total = *cums[s].last().unwrap();
        let closed = dense[s].1;
        // Room to the neighboring crossings along this strand.
        let list = &along[s];
        let k = list.partition_point(|&v| v < at - 1e-12);
        let prev = if k > 0 {
            at - list[k - 1]
        } else if closed && list.len() > 1 {
            at + total - list[list.len() - 1]
        } else {
            f64::INFINITY
        };
        let next = if k + 1 < list.len() {
            list[k + 1] - at
        } else if closed && list.len() > 1 {
            list[0] + total - at
        } else {
            f64::INFINITY
        };
        let room = prev.min(next) * 0.5;
        let l = want.min(room * 0.95);
        let e = (band.outline * 1.5 + band.width * 0.1).min((room - l).max(0.0));
        outlines.push((stretch(&dense[s].0, &cums[s], closed, at - l, at + l), false));
        tops.push((stretch(&dense[s].0, &cums[s], closed, at - l - e, at + l + e), false, colors[s]));
    }
    stroke(layer, &outlines, outer, band.outline_color, Cap::Butt);
    faces(layer, &tops, band, Cap::Butt);
    Ok(cr.len())
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn two_crossing_lines_alternate() {
        let s = [(vec![[0.0, 0.0], [10.0, 10.0]], false), (vec![[0.0, 10.0], [10.0, 0.0]], false)];
        let cums: Vec<Vec<f64>> = s.iter().map(|(p, c)| cumulative(p, *c)).collect();
        let cr = crossings(&s, &cums, 4.0, 100).unwrap();
        assert_eq!(cr.len(), 1);
        assert!((cr[0].a.1 - 50f64.sqrt()).abs() < 1e-9);
    }

    #[test]
    fn a_three_crossing_braid_alternates_along_each_strand() {
        let mut a = Vec::new();
        let mut b = Vec::new();
        for i in 0..=60 {
            let x = i as f64;
            a.push([x, (x * 0.2).sin() * 3.0]);
            b.push([x, -(x * 0.2).sin() * 3.0]);
        }
        let s = [(a, false), (b, false)];
        let cums: Vec<Vec<f64>> = s.iter().map(|(p, c)| cumulative(p, *c)).collect();
        let cr = crossings(&s, &cums, 4.0, 100).unwrap();
        assert!(cr.len() >= 3);
        let up = alternate(&cr, 2, &[false, false]);
        let mut seq: Vec<(f64, bool)> = cr
            .iter()
            .zip(&up)
            .map(|(c, &u)| (if c.a.0 == 0 { c.a.1 } else { c.b.1 }, if c.a.0 == 0 { u } else { !u }))
            .collect();
        seq.sort_by(|x, y| x.0.partial_cmp(&y.0).unwrap());
        for w in seq.windows(2) {
            assert_ne!(w[0].1, w[1].1);
        }
    }
}
