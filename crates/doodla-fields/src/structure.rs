//! Structure helpers: motifs along paths (borders), symmetry groups as transform lists,
//! and placing polyline motifs by transforms.
//!
//! Transforms are `(n, 6)` arrays of `[a, b, c, d, e, f]`, the order of p5's
//! `apply_matrix(a, b, c, d, e, f)`: a point `(x, y)` of the motif lands at
//! `(a x + c y + e, b x + d y + f)`. Draw a motif around `(0, 0)` and repeat it with
//! `push(); apply_matrix(*t); ...; pop()`, or transform polylines with `place`.

use crate::util::{
    Affine, IDENTITY, Line, apply, compose, dict, lines_value, parse_line, parse_lines, parse_rect, rows_value,
};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Result};
use std::f64::consts::{PI, TAU};

/// Motif along a path.
pub const ALONG_PATH: OpSpec = OpSpec {
    name: "along_path",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Places a motif evenly along a path, the way borders are built: returns {'edges': (n, 6) transforms, 'corners': (m, 6) transforms}. Each side between corners gets a whole number of motifs, centered, so corners stay symmetric. Corner transforms sit on the corner with x along the side arriving there.",
    params: &[
        ParamSpec::new("path", ParamKind::Any, DefaultValue::Required)
            .doc("The path: an (n, 2) array or list of (x, y). For a rectangle border: its four corners clockwise."),
        ParamSpec::length("spacing", 20.0)
            .range(1e-6, 1e9)
            .sweep(5.0, 80.0)
            .doc("Distance between motifs, in document units (adjusted per side to fit)."),
        ParamSpec::bool("closed", true)
            .optional()
            .doc("Join the last point to the first (default: closed unless open ends are far apart)."),
        ParamSpec::angle("corner_angle", 0.5)
            .range(0.0, PI)
            .doc("A turn sharper than this (radians or '30deg') is a corner."),
        ParamSpec::bool("align", true).doc("Rotate motifs to follow the path; False keeps them upright."),
        ParamSpec::bool("stretch", false)
            .doc("Scale each motif along the path so neighbors meet exactly (for chains and links)."),
        ParamSpec::length("offset", 0.0).doc(
            "Shift motifs sideways, in document units; positive is to the right of travel (inside a clockwise shape).",
        ),
    ],
    run: along_path_op,
};

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
}

fn along_path_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut pts = parse_line(p.get("path"), "along_path: path")?;
    pts.dedup_by(|a, b| dist(*a, *b) < 1e-9);
    if pts.len() < 2 {
        return Err(Error::value("along_path: the path needs at least two distinct points"));
    }
    let closes = dist(pts[0], pts[pts.len() - 1]) < 1e-9;
    if closes {
        pts.pop();
    }
    let closed = if p.is_set("closed") { p.b("closed") } else { pts.len() > 2 };
    let spacing = p.f("spacing");
    let corner_angle = p.angle("corner_angle");
    let (align, stretch, offset) = (p.b("align"), p.b("stretch"), p.f("offset"));
    let n = pts.len();
    let seg_count = if closed { n } else { n - 1 };
    let seg = |k: usize| (pts[k % n], pts[(k + 1) % n]);
    let dir = |k: usize| {
        let (a, b) = seg(k);
        let l = dist(a, b).max(1e-12);
        [(b[0] - a[0]) / l, (b[1] - a[1]) / l]
    };
    // Corner vertices.
    let turn = |v: usize| {
        let (a, b) = (dir((v + seg_count - 1) % seg_count), dir(v % seg_count));
        (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1])
    };
    let corners: Vec<usize> =
        (0..n).filter(|&v| (closed || (v > 0 && v < n - 1)) && turn(v).abs() > corner_angle).collect();
    // Runs of segments between corners: (first segment, segment count).
    let mut runs: Vec<(usize, usize)> = Vec::new();
    if corners.is_empty() {
        runs.push((0, seg_count));
    } else if closed {
        for (i, &c) in corners.iter().enumerate() {
            let next = corners[(i + 1) % corners.len()];
            let count = (next + n - c) % n;
            runs.push((c, if count == 0 { n } else { count }));
        }
    } else {
        let mut start = 0;
        for &c in &corners {
            runs.push((start, c - start));
            start = c;
        }
        runs.push((start, seg_count - start));
    }
    let normal = |d: [f64; 2]| [-d[1], d[0]];
    let mut edges: Vec<[f64; 6]> = Vec::new();
    for &(first, count) in &runs {
        let lens: Vec<f64> = (0..count)
            .map(|k| {
                let (a, b) = seg(first + k);
                dist(a, b)
            })
            .collect();
        let total: f64 = lens.iter().sum();
        if total <= 1e-12 {
            continue;
        }
        let m = ((total / spacing).round() as usize).max(1);
        let slot = total / m as f64;
        // A closed loop with no corners starts at its first point; runs center motifs in slots.
        let start = if corners.is_empty() && closed { 0.0 } else { 0.5 * slot };
        let mut k = 0usize;
        let mut acc = 0.0;
        for i in 0..m {
            let s = start + i as f64 * slot;
            while k + 1 < count && acc + lens[k] < s {
                acc += lens[k];
                k += 1;
            }
            let (a, _) = seg(first + k);
            let d = dir(first + k);
            let t = (s - acc).clamp(0.0, lens[k]);
            let nn = normal(d);
            let (x, y) = (a[0] + d[0] * t + nn[0] * offset, a[1] + d[1] * t + nn[1] * offset);
            let sx = if stretch { slot / spacing } else { 1.0 };
            let ang = if align { d[1].atan2(d[0]) } else { 0.0 };
            let (s_, c_) = ang.sin_cos();
            edges.push([c_ * sx, s_ * sx, -s_, c_, x, y]);
        }
    }
    let mut corner_ts: Vec<[f64; 6]> = Vec::new();
    for &v in &corners {
        let (din, dout) = (dir((v + seg_count - 1) % seg_count), dir(v % seg_count));
        let (ni, no) = (normal(din), normal(dout));
        // Miter offset so an inset border's corner lands on the inset corner.
        let k = offset / (1.0 + ni[0] * no[0] + ni[1] * no[1]).max(0.05);
        let pos = [pts[v][0] + (ni[0] + no[0]) * k, pts[v][1] + (ni[1] + no[1]) * k];
        let ang = if align { din[1].atan2(din[0]) } else { 0.0 };
        let (s_, c_) = ang.sin_cos();
        corner_ts.push([c_, s_, -s_, c_, pos[0], pos[1]]);
    }
    Ok(dict(vec![("edges", rows_value(&edges)), ("corners", rows_value(&corner_ts))]))
}

/// Place polylines by transforms.
pub const PLACE: OpSpec = OpSpec {
    name: "place",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Copies a polyline motif by each transform (from along_path, symmetry or your own (n, 6) array) and returns all the copies as a list of (n, 2) arrays, ready to draw.",
    params: &[
        ParamSpec::new("motif", ParamKind::Any, DefaultValue::Required)
            .doc("A polyline or a list of polylines, drawn around (0, 0)."),
        ParamSpec::new("transforms", ParamKind::Any, DefaultValue::Required)
            .doc("(n, 6) transforms [a, b, c, d, e, f]."),
    ],
    run: place_op,
};

/// Reads transforms: an `(n, 6)` array, a list of 6-number rows, or one row.
pub fn parse_transforms(v: &Value) -> Result<Vec<Affine>> {
    let rows: Vec<Vec<f64>> = match v {
        Value::Array(a) if a.shape.len() == 2 && a.shape[1] == 6 => {
            a.data.chunks_exact(6).map(|c| c.iter().map(|&x| x as f64).collect()).collect()
        }
        Value::Array(a) if a.shape == [6] => vec![a.data.iter().map(|&x| x as f64).collect()],
        Value::List(items) => {
            items.iter().map(|it| crate::util::parse_numbers(it, "transforms")).collect::<Result<_>>()?
        }
        v => return Err(Error::type_(format!("transforms expects an (n, 6) array, got {}", v.type_name()))),
    };
    rows.into_iter()
        .map(|r| {
            <[f64; 6]>::try_from(r.as_slice())
                .map_err(|_| Error::value("each transform needs 6 numbers [a, b, c, d, e, f]"))
        })
        .collect()
}

fn place_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let motif = parse_lines(p.get("motif"), "place: motif")?;
    let ts = parse_transforms(p.get("transforms"))?;
    let mut out: Vec<Line> = Vec::with_capacity(motif.len() * ts.len());
    for t in &ts {
        for l in &motif {
            out.push(l.iter().map(|&q| apply(t, q)).collect());
        }
    }
    Ok(lines_value(&out))
}

/// The symmetry group names, rosettes first.
pub const GROUPS: [&str; 27] = [
    "rotate",
    "mirror",
    "kaleidoscope", // rosettes
    "p1_frieze",
    "p11g",
    "p1m1",
    "p2_frieze",
    "p2mg",
    "p11m",
    "p2mm", // the seven frieze groups
    "p1",
    "p2",
    "pm",
    "pg",
    "cm",
    "pmm",
    "pmg",
    "pgg",
    "cmm",
    "p4",
    "p4m",
    "p4g",
    "p3",
    "p3m1",
    "p31m",
    "p6",
    "p6m",
];

/// Symmetry.
pub const SYMMETRY: OpSpec = OpSpec {
    name: "symmetry",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Transforms that repeat a motif with a symmetry: rotate (n-fold), mirror, kaleidoscope (n mirrors), the seven frieze groups (a strip along x) or the seventeen wallpaper groups (a plane). Returns (n, 6) transforms; draw the motif around (0, 0), off-center, and repeat it.",
    params: &[
        ParamSpec::choice("group", &GROUPS, "kaleidoscope").doc(
            "rotate, mirror, kaleidoscope; friezes p1_frieze, p11g, p1m1, p2_frieze, p2mg, p11m, p2mm; wallpapers p1, p2, pm, pg, cm, pmm, pmg, pgg, cmm, p4, p4m, p4g, p3, p3m1, p31m, p6, p6m.",
        ),
        ParamSpec::int("n", 6).range(1.0, 360.0).sweep(2.0, 12.0).doc("Copies around the center for rotate and kaleidoscope."),
        ParamSpec::length("x", 0.0).doc("Center of a rosette, or origin of the lattice, in document units."),
        ParamSpec::length("y", 0.0).doc("Center y."),
        ParamSpec::length("cell", 100.0).range(1e-6, 1e9).sweep(20.0, 200.0).doc("Repeat distance of friezes and wallpapers, in document units."),
        ParamSpec::float("ratio", 1.0).range(0.05, 20.0).doc("Height of a cell relative to its width, for groups with rectangular or oblique cells."),
        ParamSpec::angle("skew", 1.309).range(0.1, 3.05).doc("Angle between the cell sides of the oblique groups p1 and p2."),
        ParamSpec::angle("angle", 0.0).doc("Rotates the whole arrangement about the center."),
        ParamSpec::new("region", ParamKind::Any, DefaultValue::None)
            .doc("(x, y, w, h) to cover with friezes and wallpapers; required for them."),
    ],
    run: symmetry_op,
};

/// A fractional-coordinate operation: `u' = r0 u + r1 v + tu`, `v' = r2 u + r3 v + tv`.
type FracOp = [f64; 6];

const H: f64 = 0.5;

fn wallpaper_ops(g: &str) -> Vec<FracOp> {
    let e = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let i = [-1.0, 0.0, 0.0, -1.0, 0.0, 0.0];
    let mx = |tu: f64, tv: f64| [-1.0, 0.0, 0.0, 1.0, tu, tv]; // (-x + tu, y + tv)
    let my = |tu: f64, tv: f64| [1.0, 0.0, 0.0, -1.0, tu, tv]; // (x + tu, -y + tv)
    let p4 = vec![e, i, [0.0, -1.0, 1.0, 0.0, 0.0, 0.0], [0.0, 1.0, -1.0, 0.0, 0.0, 0.0]];
    let p3 = vec![e, [0.0, -1.0, 1.0, -1.0, 0.0, 0.0], [-1.0, 1.0, -1.0, 0.0, 0.0, 0.0]];
    let p6 = {
        let mut v = p3.clone();
        v.extend([i, [0.0, 1.0, -1.0, 1.0, 0.0, 0.0], [1.0, -1.0, 1.0, 0.0, 0.0, 0.0]]);
        v
    };
    let centered = |ops: Vec<FracOp>| {
        let mut v = ops.clone();
        v.extend(ops.iter().map(|o| [o[0], o[1], o[2], o[3], o[4] + H, o[5] + H]));
        v
    };
    match g {
        "p2" => vec![e, i],
        "pm" => vec![e, mx(0.0, 0.0)],
        "pg" => vec![e, mx(0.0, H)],
        "cm" => centered(vec![e, mx(0.0, 0.0)]),
        "pmm" => vec![e, i, mx(0.0, 0.0), my(0.0, 0.0)],
        "pmg" => vec![e, i, mx(H, 0.0), my(H, 0.0)],
        "pgg" => vec![e, i, mx(H, H), my(H, H)],
        "cmm" => centered(vec![e, i, mx(0.0, 0.0), my(0.0, 0.0)]),
        "p4" => p4,
        "p4m" => {
            let mut v = p4;
            v.extend([mx(0.0, 0.0), my(0.0, 0.0), [0.0, 1.0, 1.0, 0.0, 0.0, 0.0], [0.0, -1.0, -1.0, 0.0, 0.0, 0.0]]);
            v
        }
        "p4g" => {
            let mut v = p4;
            v.extend([mx(H, H), my(H, H), [0.0, 1.0, 1.0, 0.0, H, H], [0.0, -1.0, -1.0, 0.0, H, H]]);
            v
        }
        "p3" => p3,
        "p3m1" => {
            let mut v = p3;
            v.extend([
                [0.0, -1.0, -1.0, 0.0, 0.0, 0.0],
                [-1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, -1.0, 0.0, 0.0],
            ]);
            v
        }
        "p31m" => {
            let mut v = p3;
            v.extend([
                [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, -1.0, 0.0, -1.0, 0.0, 0.0],
                [-1.0, 0.0, -1.0, 1.0, 0.0, 0.0],
            ]);
            v
        }
        "p6" => p6,
        "p6m" => {
            let mut v = p6;
            v.extend([
                [0.0, -1.0, -1.0, 0.0, 0.0, 0.0],
                [-1.0, 1.0, 0.0, 1.0, 0.0, 0.0],
                [1.0, 0.0, 1.0, -1.0, 0.0, 0.0],
                [0.0, 1.0, 1.0, 0.0, 0.0, 0.0],
                [1.0, -1.0, 0.0, -1.0, 0.0, 0.0],
                [-1.0, 0.0, -1.0, 1.0, 0.0, 0.0],
            ]);
            v
        }
        _ => vec![e],
    }
}

fn frieze_ops(g: &str) -> Vec<FracOp> {
    // Strip along x with period 1; y measured from the center line (not periodic).
    let e = [1.0, 0.0, 0.0, 1.0, 0.0, 0.0];
    let rot = [-1.0, 0.0, 0.0, -1.0, 0.0, 0.0];
    let vm = |t: f64| [-1.0, 0.0, 0.0, 1.0, t, 0.0];
    let hm = |t: f64| [1.0, 0.0, 0.0, -1.0, t, 0.0];
    match g {
        "p11g" => vec![e, hm(H)],
        "p1m1" => vec![e, vm(0.0)],
        "p2_frieze" => vec![e, rot],
        "p2mg" => vec![e, rot, vm(H), hm(H)],
        "p11m" => vec![e, hm(0.0)],
        "p2mm" => vec![e, rot, vm(0.0), hm(0.0)],
        _ => vec![e],
    }
}

fn symmetry_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let group = p.s("group").to_string();
    let (cx, cy) = (p.f("x"), p.f("y"));
    let angle = p.angle("angle");
    let place = compose(&crate::util::rotate_translate(angle, cx, cy), &IDENTITY);
    let mut out: Vec<Affine> = Vec::new();
    match group.as_str() {
        "rotate" | "mirror" | "kaleidoscope" => {
            let n = if group == "mirror" { 1 } else { p.i("n").max(1) as usize };
            for k in 0..n {
                let (s, c) = (TAU * k as f64 / n as f64).sin_cos();
                out.push(compose(&place, &[c, s, -s, c, 0.0, 0.0]));
                if group != "rotate" {
                    // Reflection across the line at angle pi k / n: x mirrored, then rotated.
                    out.push(compose(&place, &[-c, -s, -s, c, 0.0, 0.0]));
                }
            }
        }
        _ => {
            let region = match parse_rect(p.get("region"), "symmetry: region")? {
                Some(r) => r,
                None if ctx.extent.w > 0.0 => ctx.extent,
                None => {
                    return Err(Error::type_(format!(
                        "symmetry('{group}') repeats across a region: pass region=(x, y, width, height)"
                    )));
                }
            };
            let a = p.f("cell");
            let frieze =
                matches!(group.as_str(), "p1_frieze" | "p11g" | "p1m1" | "p2_frieze" | "p2mg" | "p11m" | "p2mm");
            let b = a * p.f("ratio");
            let (t1, t2) = if frieze {
                ([a, 0.0], [0.0, 1.0])
            } else {
                match group.as_str() {
                    "p1" | "p2" => {
                        let g = p.angle("skew");
                        ([a, 0.0], [b * g.cos(), b * g.sin()])
                    }
                    "p4" | "p4m" | "p4g" => ([a, 0.0], [0.0, a]),
                    "p3" | "p3m1" | "p31m" | "p6" | "p6m" => ([a, 0.0], [-a / 2.0, a * 3f64.sqrt() / 2.0]),
                    _ => ([a, 0.0], [0.0, b]),
                }
            };
            let ops = if frieze { frieze_ops(&group) } else { wallpaper_ops(&group) };
            // Fractional to document: M = [t1 t2]; an op becomes M R M^-1 x + M t.
            let det = t1[0] * t2[1] - t2[0] * t1[1];
            let minv = [t2[1] / det, -t1[1] / det, -t2[0] / det, t1[0] / det]; // [m00 m01; m10 m11] inverse, row-major
            let to_doc = |op: &FracOp, i: f64, j: f64| -> Affine {
                // R in fractional coords (row-major [r0 r1; r2 r3]).
                let (r0, r1, r2, r3) = (op[0], op[1], op[2], op[3]);
                // M R
                let mr = [
                    t1[0] * r0 + t2[0] * r2,
                    t1[0] * r1 + t2[0] * r3,
                    t1[1] * r0 + t2[1] * r2,
                    t1[1] * r1 + t2[1] * r3,
                ];
                // (M R) M^-1, row-major: [q00 q01; q10 q11]
                let q00 = mr[0] * minv[0] + mr[1] * minv[2];
                let q01 = mr[0] * minv[1] + mr[1] * minv[3];
                let q10 = mr[2] * minv[0] + mr[3] * minv[2];
                let q11 = mr[2] * minv[1] + mr[3] * minv[3];
                let (tu, tv) = (op[4] + i, op[5] + j);
                let e = t1[0] * tu + t2[0] * tv;
                let f = t1[1] * tu + t2[1] * tv;
                // As [a, b, c, d, e, f] with x' = a x + c y + e.
                [q00, q10, q01, q11, e, f]
            };
            // Lattice range covering the region, in the arrangement's own frame.
            let inv_place = |x: f64, y: f64| {
                let (dx, dy) = (x - cx, y - cy);
                let (s, c) = angle.sin_cos();
                (dx * c + dy * s, -dx * s + dy * c)
            };
            let corners = [
                inv_place(region.x, region.y),
                inv_place(region.x + region.w, region.y),
                inv_place(region.x, region.y + region.h),
                inv_place(region.x + region.w, region.y + region.h),
            ];
            let frac = |x: f64, y: f64| (minv[0] * x + minv[1] * y, minv[2] * x + minv[3] * y);
            let (mut ulo, mut uhi, mut vlo, mut vhi) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for (x, y) in corners {
                let (u, v) = frac(x, y);
                ulo = ulo.min(u);
                uhi = uhi.max(u);
                vlo = vlo.min(v);
                vhi = vhi.max(v);
            }
            let (i0, i1) = (ulo.floor() as i64 - 1, uhi.ceil() as i64 + 1);
            let (j0, j1) = if frieze { (0, 0) } else { (vlo.floor() as i64 - 1, vhi.ceil() as i64 + 1) };
            let count = ((i1 - i0 + 1) * (j1 - j0 + 1)) as usize * ops.len();
            if count > 2_000_000 {
                return Err(Error::value(format!("symmetry: {count} copies is too many; use a larger cell")));
            }
            for j in j0..=j1 {
                for i in i0..=i1 {
                    for op in &ops {
                        out.push(compose(&place, &to_doc(op, i as f64, j as f64)));
                    }
                }
            }
        }
    }
    Ok(rows_value(&out))
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Registry, Target};

    fn call(name: &str, args: Vec<(&str, Value)>) -> Value {
        let mut reg = Registry::new();
        crate::register(&mut reg);
        reg.call(name, Target::None, args.into_iter().map(|(k, v)| (k.to_string(), v)).collect(), Env::default())
            .unwrap()
    }

    fn rows(v: &Value) -> Vec<[f64; 6]> {
        match v {
            Value::Array(a) => a.data.chunks_exact(6).map(|c| std::array::from_fn(|k| c[k] as f64)).collect(),
            _ => panic!("{v:?}"),
        }
    }

    #[test]
    fn rectangle_border_has_symmetric_sides_and_four_corners() {
        let rect = Value::Points(vec![[0.0, 0.0], [200.0, 0.0], [200.0, 100.0], [0.0, 100.0]]);
        let out = call("along_path", vec![("path", rect), ("spacing", Value::Float(20.0))]);
        let Value::Dict(items) = out else { panic!() };
        let edges = rows(&items[0].1);
        let corners = rows(&items[1].1);
        assert_eq!(corners.len(), 4);
        assert_eq!(edges.len(), 10 + 5 + 10 + 5);
        // First motif on the top side is half a slot from the corner, pointing right.
        assert!((edges[0][4] - 10.0).abs() < 1e-9 && edges[0][5].abs() < 1e-9 && (edges[0][0] - 1.0).abs() < 1e-9);
        // The top-right corner transform points along +x (arriving direction).
        assert!((corners[1][4] - 200.0).abs() < 1e-9 && (corners[1][0] - 1.0).abs() < 1e-9);
    }

    #[test]
    fn wallpaper_groups_are_closed_under_composition() {
        // Every op of each group, composed with every other, is again an op of the group
        // up to a lattice translation.
        for g in &GROUPS[10..] {
            let ops = wallpaper_ops(g);
            let expected = match *g {
                "p1" => 1,
                "p2" | "pm" | "pg" => 2,
                "cm" | "p3" => {
                    if *g == "cm" {
                        4
                    } else {
                        3
                    }
                }
                "pmm" | "pmg" | "pgg" | "p4" => 4,
                "cmm" | "p4m" | "p4g" => 8,
                "p3m1" | "p31m" | "p6" => 6,
                "p6m" => 12,
                _ => 0,
            };
            assert_eq!(ops.len(), expected, "{g}");
            for a in &ops {
                for b in &ops {
                    // a after b, in fractional coordinates.
                    let r = [
                        a[0] * b[0] + a[1] * b[2],
                        a[0] * b[1] + a[1] * b[3],
                        a[2] * b[0] + a[3] * b[2],
                        a[2] * b[1] + a[3] * b[3],
                    ];
                    let t = [a[0] * b[4] + a[1] * b[5] + a[4], a[2] * b[4] + a[3] * b[5] + a[5]];
                    let found = ops.iter().any(|c| {
                        (0..4).all(|k| (c[k] - r[k]).abs() < 1e-9)
                            && ((c[4] - t[0]).rem_euclid(1.0) < 1e-9 || (c[4] - t[0]).rem_euclid(1.0) > 1.0 - 1e-9)
                            && ((c[5] - t[1]).rem_euclid(1.0) < 1e-9 || (c[5] - t[1]).rem_euclid(1.0) > 1.0 - 1e-9)
                    });
                    assert!(found, "{g} not closed");
                }
            }
        }
    }

    #[test]
    fn kaleidoscope_has_2n_copies() {
        let out = call("symmetry", vec![("group", Value::Str("kaleidoscope".into())), ("n", Value::Int(5))]);
        assert_eq!(rows(&out).len(), 10);
        let wall = call(
            "symmetry",
            vec![
                ("group", Value::Str("p4m".into())),
                ("cell", Value::Float(50.0)),
                ("region", Value::List(vec![Value::Float(100.0), Value::Float(100.0)])),
            ],
        );
        assert_eq!(rows(&wall).len() % 8, 0);
    }
}
