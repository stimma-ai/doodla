//! Exact Euclidean distance fields from a layer's alpha, a field, or polylines.
//!
//! Rasters go through [`doodla_core::distance`]: sub-pixel edge pieces and an exact
//! feature transform. The transform runs on a grid that covers the whole source (and
//! the target), so a crop of the canvas measures the same distances as the whole.
//! Polylines are measured exactly to every segment through a bounding-box tree, in
//! document units.

use crate::util::{Line, field_value, parse_lines};
use doodla_core::distance::{Edge, signed_distance};
use doodla_core::op::{DefaultValue, MAX_PIXELS, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Field, Layer, Rect, Result};

/// Distance field.
pub const DISTANCE: OpSpec = OpSpec {
    name: "distance",
    family: "fields",
    kind: OpKind::Field,
    doc: "Exact distance field in document units: how far each point is from a shape. The shape is a Layer (its alpha; transparent beyond the layer), a Field (above threshold), or polylines. Signed makes it negative inside. The basis of outlines, glows, offsets and bevels.",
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

/// Distance reported where there is no shape at all (or no outside), in document units.
const FAR: f32 = 1.0e10;

/// A raster shape and how to read it at a document position.
pub(crate) enum Raster<'a> {
    /// A layer's alpha, transparent beyond the layer.
    Alpha(&'a Layer),
    /// A field against a level, extended by its edge values beyond its extent.
    Level(&'a Field, f32),
}

impl Raster<'_> {
    fn extent(&self) -> Rect {
        match self {
            Raster::Alpha(l) => l.extent(),
            Raster::Level(f, _) => f.extent,
        }
    }

    fn edge(&self) -> Edge {
        match self {
            Raster::Alpha(_) => Edge::Coverage,
            Raster::Level(_, t) => Edge::Level(*t),
        }
    }

    /// Source sample grid: origin, samples per document unit in x and y, and size.
    fn grid(&self) -> (f64, f64, f64, f64, usize, usize) {
        match self {
            Raster::Alpha(l) => (l.origin.0, l.origin.1, l.density, l.density, l.width, l.height),
            Raster::Level(f, _) => (f.extent.x, f.extent.y, f.density_x(), f.density_y(), f.width, f.height),
        }
    }

    #[inline]
    fn value(&self, i: isize, j: isize) -> f32 {
        match self {
            Raster::Alpha(l) => {
                if i < 0 || j < 0 || i >= l.width as isize || j >= l.height as isize {
                    0.0
                } else {
                    l.data[(j as usize * l.width + i as usize) * 4 + 3].clamp(0.0, 1.0)
                }
            }
            Raster::Level(f, _) => f.at(i, j),
        }
    }
}

/// Signed (or unsigned) distance from a raster shape onto `field`'s grid, in document units.
pub(crate) fn raster_distance(ctx: &OpCtx, field: &mut Field, src: &Raster<'_>, signed: bool) -> Result<()> {
    let (w, ext) = (field.width, field.extent);
    let (kx, ky) = (field.density_x(), field.density_y());
    // Square pixels at the finer of the target's two densities, on the target's lattice,
    // covering the target and the source (plus a transparent border around a layer).
    let k = kx.max(ky);
    let s = src.extent();
    let pad = if matches!(src, Raster::Alpha(_)) { 1.0 } else { 0.0 };
    let c0 = ((s.x - ext.x) * k).floor().min(0.0) - pad;
    let r0 = ((s.y - ext.y) * k).floor().min(0.0) - pad;
    let c1 = ((s.x + s.w - ext.x) * k).ceil().max(ext.w * k).ceil() + pad;
    let r1 = ((s.y + s.h - ext.y) * k).ceil().max(ext.h * k).ceil() + pad;
    let ww = ctx.check_count_f64("grid width", c1 - c0, MAX_PIXELS)?;
    let wh = ctx.check_count_f64("grid height", r1 - r0, MAX_PIXELS)?;
    ctx.check_grid("grid", ww, wh, MAX_PIXELS)?;
    let (ox, oy) = (ext.x + c0 / k, ext.y + r0 / k);

    // The source on the work grid: copied where the lattices line up, else bilinear.
    let (sx, sy, skx, sky, _, _) = src.grid();
    let (fx, fy) = ((ox - sx) * skx, (oy - sy) * sky);
    let aligned = (skx - k).abs() < 1e-9 * k
        && (sky - k).abs() < 1e-9 * k
        && (fx - fx.round()).abs() < 1e-6
        && (fy - fy.round()).abs() < 1e-6;
    let mut v = vec![0.0f32; ww * wh];
    doodla_core::par::rows_mut(&mut v, ww, |j, row| {
        if aligned {
            let (di, dj) = (fx.round() as isize, fy.round() as isize + j as isize);
            for (i, o) in row.iter_mut().enumerate() {
                *o = src.value(di + i as isize, dj);
            }
        } else {
            let gy = (j as f64 + 0.5) * sky / k + fy - 0.5;
            let (j0, ty) = (gy.floor(), (gy - gy.floor()) as f32);
            for (i, o) in row.iter_mut().enumerate() {
                let gx = (i as f64 + 0.5) * skx / k + fx - 0.5;
                let (i0, tx) = (gx.floor(), (gx - gx.floor()) as f32);
                let (i0, j0) = (i0 as isize, j0 as isize);
                let a = src.value(i0, j0) + (src.value(i0 + 1, j0) - src.value(i0, j0)) * tx;
                let b = src.value(i0, j0 + 1) + (src.value(i0 + 1, j0 + 1) - src.value(i0, j0 + 1)) * tx;
                *o = a + (b - a) * ty;
            }
        }
    });
    let sd = signed_distance(&v, ww, wh, src.edge());
    drop(v);
    let scale = (1.0 / k) as f32;
    let finish = move |d: f32| {
        let d = if d.is_finite() { d * scale } else { FAR.copysign(d) };
        if signed { d } else { d.max(0.0) }
    };
    let (cx, cy) = (-c0 as usize, -r0 as usize);
    if (kx - ky).abs() <= 1e-9 * k {
        doodla_core::par::rows_mut(&mut field.data, w, |y, row| {
            let srow = &sd[(y + cy) * ww + cx..][..w];
            for (o, &d) in row.iter_mut().zip(srow) {
                *o = finish(d);
            }
        });
    } else {
        // Anisotropic target: sample the square grid at the target's sample centers.
        let at = |i: isize, j: isize| {
            let (i, j) = (i.clamp(0, ww as isize - 1) as usize, j.clamp(0, wh as isize - 1) as usize);
            finish(sd[j * ww + i])
        };
        doodla_core::par::rows_mut(&mut field.data, w, |y, row| {
            let gy = (y as f64 + 0.5) * k / ky + cy as f64 - 0.5;
            let (j0, ty) = (gy.floor() as isize, (gy - gy.floor()) as f32);
            for (x, o) in row.iter_mut().enumerate() {
                let gx = (x as f64 + 0.5) * k / kx + cx as f64 - 0.5;
                let (i0, tx) = (gx.floor() as isize, (gx - gx.floor()) as f32);
                let a = at(i0, j0) + (at(i0 + 1, j0) - at(i0, j0)) * tx;
                let b = at(i0, j0 + 1) + (at(i0 + 1, j0 + 1) - at(i0, j0 + 1)) * tx;
                *o = a + (b - a) * ty;
            }
        });
    }
    Ok(())
}

/// A segment of a polyline, in document units.
type Seg = ([f64; 2], [f64; 2]);

#[inline]
fn seg_dist2(p: [f64; 2], s: &Seg) -> f64 {
    let (a, b) = *s;
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    (p[0] - a[0] - t * dx).powi(2) + (p[1] - a[1] - t * dy).powi(2)
}

/// A bounding-box tree over segments, for exact nearest-segment queries.
struct SegTree {
    segs: Vec<Seg>,
    /// Nodes: box `[x0, y0, x1, y1]`, and either children `(left, right)` or a leaf
    /// range of `segs` (`first`, `count` with the high bit set).
    nodes: Vec<([f64; 4], u32, u32)>,
}

const LEAF: u32 = 1 << 31;
const LEAF_SIZE: usize = 4;

impl SegTree {
    fn new(mut segs: Vec<Seg>) -> Self {
        let mut nodes = Vec::with_capacity(2 * segs.len().div_ceil(LEAF_SIZE).max(1));
        if !segs.is_empty() {
            nodes.push(([0.0; 4], 0, 0));
            let mut stack = vec![(0usize, 0usize, segs.len())];
            while let Some((node, lo, hi)) = stack.pop() {
                let bb = segs[lo..hi].iter().fold([f64::MAX, f64::MAX, f64::MIN, f64::MIN], |b, s| {
                    [
                        b[0].min(s.0[0]).min(s.1[0]),
                        b[1].min(s.0[1]).min(s.1[1]),
                        b[2].max(s.0[0]).max(s.1[0]),
                        b[3].max(s.0[1]).max(s.1[1]),
                    ]
                });
                if hi - lo <= LEAF_SIZE {
                    nodes[node] = (bb, lo as u32, LEAF | (hi - lo) as u32);
                    continue;
                }
                let axis = usize::from(bb[3] - bb[1] > bb[2] - bb[0]);
                let mid = (lo + hi) / 2;
                segs[lo..hi].select_nth_unstable_by(mid - lo, |a, b| {
                    (a.0[axis] + a.1[axis]).total_cmp(&(b.0[axis] + b.1[axis]))
                });
                let (l, r) = (nodes.len(), nodes.len() + 1);
                nodes.push(([0.0; 4], 0, 0));
                nodes.push(([0.0; 4], 0, 0));
                nodes[node] = (bb, l as u32, r as u32);
                stack.push((l, lo, mid));
                stack.push((r, mid, hi));
            }
        }
        Self { segs, nodes }
    }

    #[inline]
    fn box_dist2(b: &[f64; 4], p: [f64; 2]) -> f64 {
        let dx = (b[0] - p[0]).max(p[0] - b[2]).max(0.0);
        let dy = (b[1] - p[1]).max(p[1] - b[3]).max(0.0);
        dx * dx + dy * dy
    }

    /// Squared distance from `p` to the nearest segment, starting from `hint`'s segment
    /// (a good guess makes the search prune early); returns it and that segment.
    fn nearest(&self, p: [f64; 2], hint: usize, stack: &mut Vec<u32>) -> (f64, usize) {
        let mut best = (seg_dist2(p, &self.segs[hint]), hint);
        stack.clear();
        stack.push(0);
        while let Some(n) = stack.pop() {
            let (bb, a, b) = self.nodes[n as usize];
            if Self::box_dist2(&bb, p) >= best.0 {
                continue;
            }
            if b & LEAF != 0 {
                for i in a as usize..a as usize + (b & !LEAF) as usize {
                    let d = seg_dist2(p, &self.segs[i]);
                    if d < best.0 {
                        best = (d, i);
                    }
                }
            } else {
                // Visit the nearer child first.
                let (da, db) =
                    (Self::box_dist2(&self.nodes[a as usize].0, p), Self::box_dist2(&self.nodes[b as usize].0, p));
                if da <= db {
                    stack.push(b);
                    stack.push(a);
                } else {
                    stack.push(a);
                    stack.push(b);
                }
            }
        }
        best
    }
}

/// The segments of polylines; a single point is a zero-length segment.
fn segments(lines: &[Line], closed: &[bool]) -> Vec<Seg> {
    let mut segs = Vec::new();
    for (l, &c) in lines.iter().zip(closed) {
        match l.len() {
            0 => {}
            1 => segs.push((l[0], l[0])),
            n => {
                for k in 0..if c { n } else { n - 1 } {
                    segs.push((l[k], l[(k + 1) % n]));
                }
            }
        }
    }
    segs
}

/// Exact distance to polylines on `field`'s grid, in document units; negative inside the
/// closed ones (even-odd) when signed.
fn line_distance(field: &mut Field, lines: &[Line], closed: &[bool], signed: bool) {
    let (w, ext) = (field.width, field.extent);
    let (kx, ky) = (field.density_x(), field.density_y());
    let tree = SegTree::new(segments(lines, closed));
    if tree.segs.is_empty() {
        field.data.fill(FAR);
        return;
    }
    doodla_core::par::rows_mut_init(&mut field.data, w, Vec::new, |stack, y, row| {
        let py = ext.y + (y as f64 + 0.5) / ky;
        let mut hint = 0;
        for (x, o) in row.iter_mut().enumerate() {
            let (d2, s) = tree.nearest([ext.x + (x as f64 + 0.5) / kx, py], hint, stack);
            hint = s;
            *o = d2.sqrt() as f32;
        }
    });
    if !signed {
        return;
    }
    // Even-odd inside test per row from the crossings of the closed lines.
    doodla_core::par::rows_mut_init(&mut field.data, w, Vec::new, |xs: &mut Vec<f64>, y, row| {
        let yc = ext.y + (y as f64 + 0.5) / ky;
        xs.clear();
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
        for pair in xs.chunks_exact(2) {
            // Samples whose centers lie between the two crossings.
            let x0 = ((pair[0] - ext.x) * kx - 0.5).ceil().clamp(0.0, w as f64) as usize;
            let x1 = ((pair[1] - ext.x) * kx - 0.5).ceil().clamp(0.0, w as f64) as usize;
            for v in &mut row[x0..x1.max(x0)] {
                *v = -*v;
            }
        }
    });
}

fn distance_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut field = ctx.new_field();
    let signed = p.b("signed");
    match p.get("source") {
        Value::Layer(l) => raster_distance(ctx, &mut field, &Raster::Alpha(l), signed)?,
        Value::Field(f) => raster_distance(ctx, &mut field, &Raster::Level(f, p.f("threshold") as f32), signed)?,
        Value::None => return Err(Error::type_("distance needs source=")),
        v => {
            let lines = parse_lines(v, "distance: source")?;
            let auto = |l: &Line| {
                l.len() > 2 && (l[0][0] - l[l.len() - 1][0]).abs() + (l[0][1] - l[l.len() - 1][1]).abs() < 1e-9
            };
            let closed: Vec<bool> =
                lines.iter().map(|l| if p.is_set("closed") { p.b("closed") } else { auto(l) }).collect();
            line_distance(&mut field, &lines, &closed, signed);
        }
    }
    Ok(field_value(field))
}

/// Distance in document units from a layer's alpha, on the layer's grid (exposed for
/// other families): negative inside when signed, zero inside otherwise.
pub fn layer_distance(layer: &Layer, signed: bool) -> Field {
    let mut f = Field::like_layer(layer);
    let alpha: Vec<f32> = layer.data.chunks_exact(4).map(|p| p[3].clamp(0.0, 1.0)).collect();
    let sd = signed_distance(&alpha, layer.width, layer.height, Edge::Coverage);
    let scale = (1.0 / layer.density) as f32;
    for (o, d) in f.data.iter_mut().zip(sd) {
        let d = if d.is_finite() { d * scale } else { FAR.copysign(d) };
        *o = if signed { d } else { d.max(0.0) };
    }
    f
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Registry, Target};

    fn call(args: Vec<(&str, Value)>, env: Env) -> Field {
        let mut reg = Registry::new();
        crate::register(&mut reg);
        match reg.call("distance", Target::None, args.into_iter().map(|(k, v)| (k.to_string(), v)).collect(), env) {
            Ok(Value::Field(f)) => (*f).clone(),
            other => panic!("{other:?}"),
        }
    }

    fn env(x: f64, y: f64, w: f64, h: f64) -> Env {
        Env { density: 1.0, extent: Rect::new(x, y, w, h), canvas: Rect::new(x, y, w, h), ..Default::default() }
    }

    fn lines(ls: &[&[[f64; 2]]]) -> Value {
        Value::List(ls.iter().map(|l| Value::Points(l.to_vec())).collect())
    }

    #[test]
    fn polyline_distance_is_exact() {
        let sq: &[[f64; 2]] = &[[10.0, 10.0], [40.0, 10.0], [40.0, 30.0], [10.0, 30.0]];
        let f = call(
            vec![("source", lines(&[sq])), ("signed", Value::Bool(true)), ("closed", Value::Bool(true))],
            env(0.0, 0.0, 50.0, 40.0),
        );
        assert!((f.data[20 * 50 + 25] + 9.5).abs() < 1e-4, "{}", f.data[20 * 50 + 25]);
        let e = ((10.0f32 - 3.5).powi(2) * 2.0).sqrt();
        assert!((f.data[3 * 50 + 3] - e).abs() < 1e-4);
    }

    #[test]
    fn segments_sharing_a_pixel_and_off_grid_segments_count() {
        // Two segments through one 3 x 3 grid: the center sample lies on the second.
        let f = call(
            vec![("source", lines(&[&[[0.1, 0.1], [0.2, 0.1]], &[[0.4, 0.5], [0.6, 0.5]]]))],
            env(0.0, 0.0, 3.0, 3.0),
        );
        assert!(f.data[0] < 0.11, "{}", f.data[0]);
        let f = call(
            vec![("source", lines(&[&[[0.1, 0.1], [0.2, 0.1]], &[[0.4, 0.5], [0.6, 0.5]]]))],
            env(0.0, 0.0, 1.0, 1.0),
        );
        assert!(f.data[0] < 1e-6, "{}", f.data[0]);
        // Vertical lines at x = 4 and 8: a crop starting at x = 5 measures like the whole.
        let ls = lines(&[&[[4.0, 0.0], [4.0, 3.0]], &[[8.0, 0.0], [8.0, 3.0]]]);
        let whole = call(vec![("source", ls.clone())], env(0.0, 0.0, 10.0, 3.0));
        let part = call(vec![("source", ls)], env(5.0, 0.0, 4.0, 3.0));
        for y in 0..3 {
            for x in 0..4 {
                assert_eq!(part.data[y * 4 + x], whole.data[y * 10 + x + 5]);
            }
        }
        assert_eq!(part.data[4], 1.5);
    }

    #[test]
    fn huge_off_canvas_segment_is_fast() {
        let f = call(vec![("source", lines(&[&[[-1e12, -1.0], [1e12, -1.0]]]))], env(0.0, 0.0, 1.0, 1.0));
        assert!((f.data[0] - 1.5).abs() < 1e-6);
    }

    #[test]
    fn polyline_distance_matches_brute_force() {
        let mut r = doodla_core::rng::rng(3, 1);
        let pts: Vec<[f64; 2]> = (0..300).map(|_| [r.f64() * 90.0 - 10.0, r.f64() * 70.0 - 5.0]).collect();
        let ls: Vec<&[[f64; 2]]> = pts.chunks(7).collect();
        let f = call(vec![("source", lines(&ls))], env(0.0, 0.0, 80.0, 60.0));
        for y in (0..60).step_by(3) {
            for x in (0..80).step_by(3) {
                let p = [x as f64 + 0.5, y as f64 + 0.5];
                let want = ls
                    .iter()
                    .flat_map(|l| l.windows(2).map(|s| seg_dist2(p, &(s[0], s[1]))))
                    .fold(f64::MAX, f64::min)
                    .sqrt();
                assert!((f.data[y * 80 + x] as f64 - want).abs() < 1e-4, "{x},{y}");
            }
        }
    }

    fn square_layer(n: usize, a: usize, b: usize) -> Layer {
        let mut l = Layer::new(n, n, 1.0);
        for y in a..b {
            for x in a..b {
                l.data[(y * n + x) * 4 + 3] = 1.0;
            }
        }
        l
    }

    #[test]
    fn raster_crop_matches_the_whole() {
        let l = std::sync::Arc::new(square_layer(100, 35, 65));
        let src = || vec![("source", Value::Layer(l.clone())), ("signed", Value::Bool(true))];
        let whole = call(src(), env(0.0, 0.0, 100.0, 100.0));
        let part = call(src(), env(40.0, 40.0, 20.0, 20.0));
        assert!((whole.data[50 * 100 + 50] + 14.5).abs() < 1e-4, "{}", whole.data[50 * 100 + 50]);
        for y in 0..20 {
            for x in 0..20 {
                assert!((part.data[y * 20 + x] - whole.data[(y + 40) * 100 + x + 40]).abs() < 1e-5);
            }
        }
        // A target larger than the layer: transparent beyond it.
        let big = call(src(), env(-50.0, -50.0, 200.0, 200.0));
        assert!((big.data[100 * 200 + 100] - whole.data[50 * 100 + 50]).abs() < 1e-5);
        assert!((big.data[100 * 200 + 10] - 74.5).abs() < 1e-4, "{}", big.data[100 * 200 + 10]);
    }

    #[test]
    fn full_layer_measures_to_its_border() {
        let l = std::sync::Arc::new(square_layer(8, 0, 8));
        let f = call(vec![("source", Value::Layer(l)), ("signed", Value::Bool(true))], env(0.0, 0.0, 8.0, 8.0));
        assert!((f.data[0] + 0.5).abs() < 1e-4 && (f.data[3 * 8 + 3] + 3.5).abs() < 1e-4, "{:?}", &f.data[..9]);
    }

    #[test]
    fn field_threshold_crossing_is_interpolated() {
        // A linear ramp crossing 0.5 at x = 10.25.
        let mut src = Field::new(32, 4, Rect::new(0.0, 0.0, 32.0, 4.0));
        for y in 0..4 {
            for x in 0..32 {
                src.data[y * 32 + x] = 0.5 + 0.1 * (10.25 - (x as f32 + 0.5));
            }
        }
        let f = call(
            vec![("source", Value::Field(std::sync::Arc::new(src))), ("signed", Value::Bool(true))],
            env(0.0, 0.0, 32.0, 4.0),
        );
        for x in 0..32 {
            let want = x as f32 + 0.5 - 10.25;
            assert!((f.data[x] - want).abs() < 1e-3, "{x} {} {want}", f.data[x]);
        }
    }
}
