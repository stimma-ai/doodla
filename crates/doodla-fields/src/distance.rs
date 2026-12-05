//! Exact Euclidean distance fields from a layer's alpha, a field, or polylines.
//!
//! The raster transform is the separable lower-envelope algorithm (Felzenszwalb and
//! Huttenlocher), extended to remember which site is nearest. Distances to polylines
//! are then measured exactly to the nearest site's segment, and distances to an
//! antialiased edge are corrected by the coverage of the nearest site.

use crate::util::{Line, field_value, parse_lines};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Field, Layer, Result};

/// Distance field.
pub const DISTANCE: OpSpec = OpSpec {
    name: "distance",
    family: "fields",
    kind: OpKind::Field,
    doc: "Exact distance field in document units: how far each point is from a shape. The shape is a Layer (its alpha), a Field (above threshold), or polylines. Signed makes it negative inside. The basis of outlines, glows, offsets and bevels.",
    params: &[
        ParamSpec::new("source", ParamKind::Any, DefaultValue::Required)
            .doc("A Layer, a Field, an (n, 2) polyline, or a list of polylines."),
        ParamSpec::bool("signed", false)
            .doc("Negative inside the shape, positive outside. Polylines need closed=True."),
        ParamSpec::bool("closed", false)
            .optional()
            .doc("Treat polylines as closed shapes (default: closed when the first and last points meet)."),
        ParamSpec::float("threshold", 0.5).range(0.0, 1.0).doc("For a Field source, values above this are inside."),
    ],
    run: distance_op,
};

const INF: f32 = 1e20;

/// The 1D lower envelope of parabolas `f(q) + (x - q)^2` for one row, with the argmin.
fn envelope(f: &[f32], out_d: &mut [f32], out_q: &mut [u32], v: &mut Vec<usize>, z: &mut Vec<f32>) {
    let n = f.len();
    v.clear();
    z.clear();
    for q in 0..n {
        if f[q] >= INF {
            continue;
        }
        let fq = f[q] + (q * q) as f32;
        loop {
            match v.last() {
                None => {
                    v.push(q);
                    z.push(f32::NEG_INFINITY);
                    break;
                }
                Some(&p) => {
                    let s = (fq - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
                    if s <= *z.last().unwrap_or(&f32::NEG_INFINITY) {
                        v.pop();
                        z.pop();
                    } else {
                        v.push(q);
                        z.push(s);
                        break;
                    }
                }
            }
        }
    }
    if v.is_empty() {
        out_d.iter_mut().for_each(|d| *d = INF);
        out_q.iter_mut().for_each(|q| *q = u32::MAX);
        return;
    }
    let mut k = 0;
    for x in 0..n {
        while k + 1 < v.len() && z[k + 1] < x as f32 {
            k += 1;
        }
        let q = v[k];
        let dx = x as f32 - q as f32;
        out_d[x] = dx * dx + f[q];
        out_q[x] = q as u32;
    }
}

/// Squared distance (pixels) to the nearest site and that site's index, for every pixel.
pub fn edt(site: &[bool], w: usize, h: usize) -> (Vec<f32>, Vec<u32>) {
    // Columns: distance to the nearest site in the same column (column-major output).
    let mut cg = vec![INF; w * h];
    let mut cr = vec![u32::MAX; w * h];
    {
        let cols: Vec<(Vec<f32>, Vec<u32>)> = doodla_core::par::map(w, |x| {
            let mut g = vec![INF; h];
            let mut r = vec![u32::MAX; h];
            let mut last: Option<usize> = None;
            for y in 0..h {
                if site[y * w + x] {
                    last = Some(y);
                }
                if let Some(l) = last {
                    g[y] = ((y - l) * (y - l)) as f32;
                    r[y] = l as u32;
                }
            }
            let mut next: Option<usize> = None;
            for y in (0..h).rev() {
                if site[y * w + x] {
                    next = Some(y);
                }
                if let Some(nx) = next {
                    let d = ((nx - y) * (nx - y)) as f32;
                    if d < g[y] {
                        g[y] = d;
                        r[y] = nx as u32;
                    }
                }
            }
            (g, r)
        });
        for (x, (g, r)) in cols.into_iter().enumerate() {
            cg[x * h..(x + 1) * h].copy_from_slice(&g);
            cr[x * h..(x + 1) * h].copy_from_slice(&r);
        }
    }
    // Rows: lower envelope across columns.
    let rows: Vec<(Vec<f32>, Vec<u32>)> = doodla_core::par::map(h, |y| {
        let f: Vec<f32> = (0..w).map(|x| cg[x * h + y]).collect();
        let mut d = vec![0.0; w];
        let mut q = vec![0u32; w];
        let (mut v, mut z) = (Vec::with_capacity(w), Vec::with_capacity(w + 1));
        envelope(&f, &mut d, &mut q, &mut v, &mut z);
        let idx: Vec<u32> = q
            .iter()
            .map(|&qx| if qx == u32::MAX { u32::MAX } else { cr[qx as usize * h + y] * w as u32 + qx })
            .collect();
        (d, idx)
    });
    let mut d2 = Vec::with_capacity(w * h);
    let mut idx = Vec::with_capacity(w * h);
    for (d, i) in rows {
        d2.extend(d);
        idx.extend(i);
    }
    (d2, idx)
}

/// Coverage (0..1) of the source on the target grid.
fn coverage_on(field: &Field, src: &Value, threshold: f32) -> Result<Vec<f32>> {
    let (w, h) = (field.width, field.height);
    let grid = |sample: &(dyn Fn(f64, f64) -> f32 + Sync)| -> Vec<f32> {
        let mut out = vec![0.0f32; w * h];
        doodla_core::par::rows_mut(&mut out, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let (dx, dy) = crate::util::sample_pos(field, x, y);
                *o = sample(dx, dy);
            }
        });
        out
    };
    match src {
        Value::Layer(l) => {
            let same = l.width == w && l.height == h && l.extent() == field.extent;
            if same {
                Ok(l.data.chunks_exact(4).map(|p| p[3].clamp(0.0, 1.0)).collect())
            } else {
                let a = Field::from_alpha(l);
                Ok(grid(&|x, y| a.sample(x, y).clamp(0.0, 1.0)))
            }
        }
        Value::Field(f) => {
            let inside = |v: f32| if v > threshold { 1.0 } else { 0.0 };
            let same = f.width == w && f.height == h && f.extent == field.extent;
            if same {
                Ok(f.data.iter().map(|&v| inside(v)).collect())
            } else {
                Ok(grid(&|x, y| inside(f.sample(x, y))))
            }
        }
        _ => Err(Error::type_("distance: source must be a Layer, a Field or polylines")),
    }
}

/// Signed distance in pixels from coverage: negative inside (coverage at least 0.5).
fn from_coverage(cov: &[f32], w: usize, h: usize, signed: bool) -> Vec<f32> {
    let inside: Vec<bool> = cov.iter().map(|&a| a >= 0.5).collect();
    let (dout, iout) = edt(&inside, w, h);
    let need_in = signed;
    let (din, iin) = if need_in {
        let outside: Vec<bool> = inside.iter().map(|&b| !b).collect();
        edt(&outside, w, h)
    } else {
        (Vec::new(), Vec::new())
    };
    let mut out = vec![0.0f32; w * h];
    doodla_core::par::rows_mut(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let i = y * w + x;
            if !inside[i] {
                let s = iout[i];
                *o = if s == u32::MAX { INF.sqrt() } else { (dout[i].sqrt() - (cov[s as usize] - 0.5)).max(0.0) };
            } else if need_in {
                let s = iin[i];
                *o = if s == u32::MAX { -INF.sqrt() } else { -(din[i].sqrt() - (0.5 - cov[s as usize])).max(0.0) };
            } else {
                *o = 0.0;
            }
        }
    });
    out
}

#[inline]
fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    ((p[0] - a[0] - t * dx).powi(2) + (p[1] - a[1] - t * dy).powi(2)).sqrt()
}

/// Distance in pixels to polylines (given in pixel coordinates), and an inside mask
/// (even-odd) for the closed ones.
fn from_lines(lines: &[Line], closed: &[bool], w: usize, h: usize, signed: bool) -> Vec<f32> {
    // Segments with their neighbors in the same line.
    let mut segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    let mut prev: Vec<u32> = Vec::new();
    let mut next: Vec<u32> = Vec::new();
    for (l, &c) in lines.iter().zip(closed) {
        let n = l.len();
        if n == 0 {
            continue;
        }
        let first = segs.len();
        let count = if n == 1 {
            1
        } else if c {
            n
        } else {
            n - 1
        };
        for k in 0..count {
            let a = l[k];
            let b = if n == 1 { l[0] } else { l[(k + 1) % n] };
            segs.push((a, b));
            let id = (first + k) as u32;
            prev.push(if k > 0 {
                id - 1
            } else if c {
                (first + count - 1) as u32
            } else {
                id
            });
            next.push(if k + 1 < count {
                id + 1
            } else if c {
                first as u32
            } else {
                id
            });
        }
    }
    let mut owner = vec![u32::MAX; w * h];
    let mut site = vec![false; w * h];
    for (s, &(a, b)) in segs.iter().enumerate() {
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let steps = (len * 2.0).ceil().max(1.0) as usize;
        for k in 0..=steps {
            let t = k as f64 / steps as f64;
            let (x, y) = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
            let (i, j) = (x.floor(), y.floor());
            if i < 0.0 || j < 0.0 || i >= w as f64 || j >= h as f64 {
                continue;
            }
            let idx = j as usize * w + i as usize;
            if !site[idx] {
                site[idx] = true;
                owner[idx] = s as u32;
            }
        }
    }
    let mut out = vec![0.0f32; w * h];
    if segs.is_empty() {
        out.iter_mut().for_each(|v| *v = INF.sqrt());
        return out;
    }
    let any_site = site.iter().any(|&b| b);
    let (_, near) = if any_site { edt(&site, w, h) } else { (Vec::new(), Vec::new()) };
    doodla_core::par::rows_mut(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let p = [x as f64 + 0.5, y as f64 + 0.5];
            let d = if any_site {
                // The nearest site's segment and its neighbors, plus the same for the
                // four neighboring pixels: sites sit up to half a pixel off their line,
                // so near a tie the other segment shows up next door.
                let mut d = f64::MAX;
                let mut seen = [u32::MAX; 15];
                let mut n = 0;
                for (dx, dy) in [(0isize, 0isize), (-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let (qx, qy) = (x as isize + dx, y as isize + dy);
                    if qx < 0 || qy < 0 || qx >= w as isize || qy >= h as isize {
                        continue;
                    }
                    let s = owner[near[qy as usize * w + qx as usize] as usize];
                    for t in [s, prev[s as usize], next[s as usize]] {
                        if !seen[..n].contains(&t) {
                            seen[n] = t;
                            n += 1;
                            d = d.min(seg_dist(p, segs[t as usize].0, segs[t as usize].1));
                        }
                    }
                }
                d
            } else {
                // Every line lies off the grid: measure all segments directly.
                segs.iter().map(|s| seg_dist(p, s.0, s.1)).fold(f64::MAX, f64::min)
            };
            *o = d as f32;
        }
    });
    if signed {
        // Even-odd inside test per row from edge crossings of the closed lines.
        let rows: Vec<Vec<f64>> = doodla_core::par::map(h, |y| {
            let yc = y as f64 + 0.5;
            let mut xs = Vec::new();
            for (l, &c) in lines.iter().zip(closed) {
                if !c || l.len() < 3 {
                    continue;
                }
                for k in 0..l.len() {
                    let (a, b) = (l[k], l[(k + 1) % l.len()]);
                    if (a[1] <= yc) != (b[1] <= yc) {
                        xs.push(a[0] + (yc - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
                    }
                }
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            xs
        });
        doodla_core::par::rows_mut(&mut out, w, |y, row| {
            let xs = &rows[y];
            for pair in xs.chunks_exact(2) {
                let x0 = (pair[0] - 0.5).ceil().max(0.0) as usize;
                let x1 = ((pair[1] - 0.5).floor() + 1.0).clamp(0.0, w as f64) as usize;
                for v in row.iter_mut().take(x1).skip(x0) {
                    *v = -*v;
                }
            }
        });
    }
    out
}

fn distance_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut field = ctx.new_field();
    let (w, h) = (field.width, field.height);
    let signed = p.b("signed");
    let src = p.get("source");
    let px_to_doc = 1.0 / field.density_x();
    let d = match src {
        Value::Layer(_) | Value::Field(_) => {
            let cov = coverage_on(&field, src, p.f("threshold") as f32)?;
            from_coverage(&cov, w, h, signed)
        }
        Value::None => return Err(Error::type_("distance needs source=")),
        v => {
            let lines = parse_lines(v, "distance: source")?;
            let auto = |l: &Line| {
                l.len() > 2 && (l[0][0] - l[l.len() - 1][0]).abs() + (l[0][1] - l[l.len() - 1][1]).abs() < 1e-9
            };
            let closed: Vec<bool> =
                lines.iter().map(|l| if p.is_set("closed") { p.b("closed") } else { auto(l) }).collect();
            let (ex, ey, kx, ky) = (field.extent.x, field.extent.y, field.density_x(), field.density_y());
            let px: Vec<Line> =
                lines.iter().map(|l| l.iter().map(|q| [(q[0] - ex) * kx, (q[1] - ey) * ky]).collect()).collect();
            from_lines(&px, &closed, w, h, signed)
        }
    };
    field.data = d.into_iter().map(|v| v * px_to_doc as f32).collect();
    Ok(field_value(field))
}

/// Distance in document units from a layer's alpha (exposed for other families).
pub fn layer_distance(layer: &Layer, signed: bool) -> Field {
    let cov: Vec<f32> = layer.data.chunks_exact(4).map(|p| p[3].clamp(0.0, 1.0)).collect();
    let d = from_coverage(&cov, layer.width, layer.height, signed);
    let mut f = Field::like_layer(layer);
    f.data = d.into_iter().map(|v| v / layer.density as f32).collect();
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edt_matches_brute_force() {
        let (w, h) = (37, 29);
        let mut site = vec![false; w * h];
        for &(x, y) in &[(3usize, 4usize), (30, 20), (12, 27), (20, 2)] {
            site[y * w + x] = true;
        }
        let (d2, idx) = edt(&site, w, h);
        for y in 0..h {
            for x in 0..w {
                let best = site
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| **s)
                    .map(|(i, _)| ((i % w) as f32 - x as f32).powi(2) + ((i / w) as f32 - y as f32).powi(2))
                    .fold(f32::MAX, f32::min);
                assert_eq!(d2[y * w + x], best);
                let s = idx[y * w + x] as usize;
                assert!(site[s]);
            }
        }
    }

    #[test]
    fn polyline_distance_is_exact() {
        let sq: Line = vec![[10.0, 10.0], [40.0, 10.0], [40.0, 30.0], [10.0, 30.0]];
        let d = from_lines(&[sq], &[true], 50, 40, true);
        // Inside, near the center: negative, distance to the nearest side.
        assert!((d[20 * 50 + 25] + 9.5).abs() < 1e-4, "{}", d[20 * 50 + 25]);
        // Outside a corner: Euclidean to the corner.
        let v = d[(3) * 50 + 3];
        let e = ((10.0f32 - 3.5).powi(2) * 2.0).sqrt();
        assert!((v - e).abs() < 1e-4, "{v} {e}");
    }

    #[test]
    fn coverage_distance_is_subpixel() {
        // A half-plane with an antialiased edge at x = 10.25.
        let (w, h) = (32, 4);
        let mut cov = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                cov[y * w + x] = (10.25 - x as f32).clamp(0.0, 1.0);
            }
        }
        let d = from_coverage(&cov, w, h, true);
        for x in 12..20 {
            let want = x as f32 + 0.5 - 10.25;
            assert!((d[x] - want).abs() < 0.3, "{x} {} {want}", d[x]);
        }
        assert!(d[5] < -4.0);
    }
}
