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
use doodla_core::{Error, Rect, Result};
use std::f64::consts::{PI, TAU};

/// Motif along a path.
pub const ALONG_PATH: OpSpec = OpSpec {
    name: "along_path",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Places a motif evenly along a path, the way borders are built: returns {'transforms': (n, 6) along the sides, 'corners': (m, 6), 'even': (n0, 6), 'odd': (n1, 6)}, the same keys symmetry() and place() use. Each side between corners gets a whole number of motifs, centered and inset by corner_margin, closing cleanly on closed paths.",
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
            "Shift the path sideways by mitered offset, in document units; positive is to the right of travel (inside a clockwise shape).",
        ),
        ParamSpec::length("corner_margin", 0.0)
            .range(0.0, 1e9)
            .doc("Clearance left empty on each side of a sharp corner, in document units, so corner pieces do not collide with edge motifs."),
        ParamSpec::choice("corner_mode", &["rotate", "bisect", "miter"], "rotate").doc(
            "How corner transforms are oriented: 'rotate' aligns x with the arriving side; 'bisect' points x along the inward corner bisector; 'miter' maps +x to the leaving side and +y to the arriving side (exact mitered L-frame at any turn angle).",
        ),
        ParamSpec::float("corner_scale", 1.0)
            .range(1e-6, 1e6)
            .doc("Uniform scale applied to corner transforms."),
        ParamSpec::choice("alternate", &["none", "flip_y", "flip_x", "turn"], "none").doc(
            "Alternates every second edge motif: 'flip_y' mirrors across the path, 'flip_x' mirrors along the path, 'turn' rotates 180 degrees. On cornerless closed loops, forces an even motif count so alternation closes cleanly.",
        ),
        ParamSpec::bool("mirror", false).doc("Mirror edge motifs across the path (flips outside and inside)."),
        ParamSpec::bool("mirror_sides", false)
            .doc("Mirror the second half of each side so motifs run symmetrically from both corners toward the midpoint."),
        ParamSpec::scalar("scale", 1.0)
            .doc("Motif scale along the path: a number or a Field sampled at each motif position."),
        ParamSpec::float("taper", 1.0)
            .range(0.05, 4.0)
            .doc("Scales edge motifs smoothly from taper at the ends of each side to 1.0 at the center of the side."),
    ],
    run: along_path_op,
};

fn dist(a: [f64; 2], b: [f64; 2]) -> f64 {
    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
}

fn norm2(v: [f64; 2]) -> [f64; 2] {
    let l = (v[0] * v[0] + v[1] * v[1]).sqrt();
    if l > 1e-12 { [v[0] / l, v[1] / l] } else { [1.0, 0.0] }
}

fn along_path_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut pts = parse_line(p.get("path"), "along_path: path")?;
    pts.dedup_by(|a, b| dist(*a, *b) < 1e-9);
    if pts.len() < 2 {
        return Err(Error::value("along_path: the path needs at least two distinct points"));
    }
    // A path that returns to its start is closed unless closed=False says otherwise; an
    // open one keeps its last segment back to the start.
    let explicit = p.is_set("closed").then(|| p.b("closed"));
    if dist(pts[0], pts[pts.len() - 1]) < 1e-9 && explicit != Some(false) {
        pts.pop();
    }
    let closed = explicit.unwrap_or(pts.len() > 2);
    let spacing = p.f("spacing");
    let corner_angle = p.angle("corner_angle");
    let (align, stretch, offset) = (p.b("align"), p.b("stretch"), p.f("offset"));
    let corner_margin = p.f("corner_margin");
    let corner_mode = p.s("corner_mode");
    let corner_scale = p.f("corner_scale");
    let alternate = p.s("alternate");
    let mirror = p.b("mirror");
    let mirror_sides = p.b("mirror_sides");
    let scale = p.scalar("scale");
    let taper = p.f("taper");

    let n = pts.len();
    let seg_count = if closed { n } else { n - 1 };
    let orig_seg = |k: usize| (pts[k % n], pts[(k + 1) % n]);
    let orig_dir = |k: usize| {
        let (a, b) = orig_seg(k);
        let l = dist(a, b).max(1e-12);
        [(b[0] - a[0]) / l, (b[1] - a[1]) / l]
    };
    let normal = |d: [f64; 2]| [-d[1], d[0]];

    // Corner vertices on the original path.
    let turn = |v: usize| {
        let (a, b) = (orig_dir((v + seg_count - 1) % seg_count), orig_dir(v % seg_count));
        (a[0] * b[1] - a[1] * b[0]).atan2(a[0] * b[0] + a[1] * b[1])
    };
    let mut is_corner = vec![false; n];
    let mut corners: Vec<usize> = Vec::new();
    for v in 0..n {
        if (closed || (v > 0 && v < n - 1)) && turn(v).abs() > corner_angle {
            is_corner[v] = true;
            corners.push(v);
        }
    }

    // Miter-offset all vertices first so inset/outset side lengths and corners match exactly.
    let opts: Vec<[f64; 2]> = if offset.abs() <= 1e-12 {
        pts.clone()
    } else {
        (0..n)
            .map(|v| {
                if !closed && v == 0 {
                    let nn = normal(orig_dir(0));
                    [pts[0][0] + nn[0] * offset, pts[0][1] + nn[1] * offset]
                } else if !closed && v == n - 1 {
                    let nn = normal(orig_dir(seg_count - 1));
                    [pts[v][0] + nn[0] * offset, pts[v][1] + nn[1] * offset]
                } else {
                    let (din, dout) = (orig_dir((v + seg_count - 1) % seg_count), orig_dir(v % seg_count));
                    let (ni, no) = (normal(din), normal(dout));
                    let k = offset / (1.0 + ni[0] * no[0] + ni[1] * no[1]).max(0.08);
                    [pts[v][0] + (ni[0] + no[0]) * k, pts[v][1] + (ni[1] + no[1]) * k]
                }
            })
            .collect()
    };

    // Runs of segments between corners: (first segment, segment count, has_start_corner, has_end_corner).
    let mut runs: Vec<(usize, usize, bool, bool)> = Vec::new();
    if corners.is_empty() {
        runs.push((0, seg_count, false, false));
    } else if closed {
        for (i, &c) in corners.iter().enumerate() {
            let next = corners[(i + 1) % corners.len()];
            let count = (next + n - c) % n;
            runs.push((c, if count == 0 { n } else { count }, true, true));
        }
    } else {
        let mut start = 0;
        for (i, &c) in corners.iter().enumerate() {
            runs.push((start, c - start, i > 0, true));
            start = c;
        }
        runs.push((start, seg_count - start, true, false));
    }

    let mut edges: Vec<[f64; 6]> = Vec::new();
    let mut even_edges: Vec<[f64; 6]> = Vec::new();
    let mut odd_edges: Vec<[f64; 6]> = Vec::new();

    for &(first, count, has_start_c, has_end_c) in &runs {
        let mut lens: Vec<f64> = Vec::with_capacity(count);
        let mut sdirs: Vec<[f64; 2]> = Vec::with_capacity(count);
        for k in 0..count {
            let sidx = (first + k) % seg_count;
            let a = opts[sidx % n];
            let b = opts[(sidx + 1) % n];
            let od = orig_dir(sidx);
            let vx = b[0] - a[0];
            let vy = b[1] - a[1];
            let proj = vx * od[0] + vy * od[1];
            if proj <= 1e-9 {
                lens.push(0.0);
                sdirs.push(od);
            } else {
                let l = (vx * vx + vy * vy).sqrt();
                lens.push(l);
                sdirs.push([vx / l, vy / l]);
            }
        }
        let total: f64 = lens.iter().sum();
        let m_start = if has_start_c { corner_margin } else { 0.0 };
        let m_end = if has_end_c { corner_margin } else { 0.0 };
        let usable = total - m_start - m_end;
        if usable <= 1e-9 {
            continue;
        }

        let is_smooth_loop = corners.is_empty() && closed;
        let m = if is_smooth_loop && alternate != "none" {
            // Even count so alternating motifs never clash across the loop closure.
            ((usable / (2.0 * spacing)).round() as usize).max(1) * 2
        } else {
            ((usable / spacing).round() as usize).max(1)
        };
        let slot = usable / m as f64;
        // A closed loop with no corners starts at its first point; runs center motifs in slots.
        let start = if is_smooth_loop { 0.0 } else { m_start + 0.5 * slot };

        // Smooth vertex tangents for non-corner interior vertices along curved runs.
        let v_tangents: Vec<[f64; 2]> = (0..=count)
            .map(|k| {
                let v = (first + k) % n;
                if is_corner[v] || (!closed && (k == 0 && !has_start_c || k == count && !has_end_c)) {
                    let s = if k < count { k } else { count - 1 };
                    sdirs[s]
                } else {
                    let prev = if k > 0 { sdirs[k - 1] } else { sdirs[count - 1] };
                    let next = if k < count { sdirs[k] } else { sdirs[0] };
                    norm2([prev[0] + next[0], prev[1] + next[1]])
                }
            })
            .collect();

        let mut k = 0usize;
        let mut acc = 0.0;
        for i in 0..m {
            let s = start + i as f64 * slot;
            while k + 1 < count && acc + lens[k] < s {
                acc += lens[k];
                k += 1;
            }
            let sidx = (first + k) % seg_count;
            let a = opts[sidx % n];
            let l = lens[k];
            let sd = sdirs[k];
            let t = (s - acc).clamp(0.0, l);
            let (x, y) = (a[0] + sd[0] * t, a[1] + sd[1] * t);
            let d = if l > 1e-12 && count > 1 {
                let u = t / l;
                let d0 = v_tangents[k];
                let d1 = v_tangents[k + 1];
                norm2([d0[0] * (1.0 - u) + d1[0] * u, d0[1] * (1.0 - u) + d1[1] * u])
            } else {
                sd
            };

            let taper_mul = if is_smooth_loop || (taper - 1.0).abs() <= 1e-12 {
                1.0
            } else {
                let u = if m > 1 { i as f64 / (m - 1) as f64 } else { 0.5 };
                taper + (1.0 - taper) * (PI * u).sin()
            };
            let base_s = scale.at(x, y) * taper_mul;

            let second_half = mirror_sides && !is_smooth_loop && 2 * i > m - 1;
            let alt_idx = if second_half { m - 1 - i } else { i };
            let is_odd = alt_idx % 2 == 1;

            let mut flip_x = if second_half { -1.0 } else { 1.0 };
            let mut flip_y = if mirror { -1.0 } else { 1.0 };
            if is_odd {
                match alternate {
                    "flip_y" => flip_y = -flip_y,
                    "flip_x" => flip_x = -flip_x,
                    "turn" => {
                        flip_x = -flip_x;
                        flip_y = -flip_y;
                    }
                    _ => {}
                }
            }

            let sx = (if stretch { slot / spacing } else { 1.0 }) * base_s * flip_x;
            let sy = base_s * flip_y;
            let ang = if align { d[1].atan2(d[0]) } else { 0.0 };
            let (s_, c_) = ang.sin_cos();
            let tr = [c_ * sx, s_ * sx, -s_ * sy, c_ * sy, x, y];
            edges.push(tr);
            if is_odd {
                odd_edges.push(tr);
            } else {
                even_edges.push(tr);
            }
        }
    }

    let mut corner_ts: Vec<[f64; 6]> = Vec::with_capacity(corners.len());
    for &v in &corners {
        let pos = opts[v];
        let (din, dout) = (orig_dir((v + seg_count - 1) % seg_count), orig_dir(v % seg_count));
        let cs = corner_scale * scale.at(pos[0], pos[1]);
        let tr = if !align {
            [cs, 0.0, 0.0, cs, pos[0], pos[1]]
        } else {
            match corner_mode {
                "bisect" => {
                    let (ni, no) = (normal(din), normal(dout));
                    let sum = [ni[0] + no[0], ni[1] + no[1]];
                    let mut bx = if sum[0] * sum[0] + sum[1] * sum[1] > 1e-12 { norm2(sum) } else { ni };
                    if mirror {
                        bx = [-bx[0], -bx[1]];
                    }
                    let by = normal(bx);
                    [bx[0] * cs, bx[1] * cs, by[0] * cs, by[1] * cs, pos[0], pos[1]]
                }
                "miter" => {
                    // Maps local +x along the leaving side (dout) and local +y along the arriving side (-din).
                    let det = dout[0] * (-din[1]) - dout[1] * (-din[0]);
                    if det.abs() > 0.05 {
                        let (ax, ay) =
                            if mirror { ([-dout[0], -dout[1]], [din[0], din[1]]) } else { (dout, [-din[0], -din[1]]) };
                        [ax[0] * cs, ax[1] * cs, ay[0] * cs, ay[1] * cs, pos[0], pos[1]]
                    } else {
                        let (ni, no) = (normal(din), normal(dout));
                        let bx = norm2([ni[0] + no[0], ni[1] + no[1]]);
                        let by = normal(bx);
                        [bx[0] * cs, bx[1] * cs, by[0] * cs, by[1] * cs, pos[0], pos[1]]
                    }
                }
                _ => {
                    let ang = din[1].atan2(din[0]);
                    let (s_, c_) = ang.sin_cos();
                    let sy = if mirror { -cs } else { cs };
                    [c_ * cs, s_ * cs, -s_ * sy, c_ * sy, pos[0], pos[1]]
                }
            }
        };
        corner_ts.push(tr);
    }

    Ok(dict(vec![
        ("transforms", rows_value(&edges)),
        ("corners", rows_value(&corner_ts)),
        ("even", rows_value(&even_edges)),
        ("odd", rows_value(&odd_edges)),
    ]))
}

/// Place polylines by transforms.
pub const PLACE: OpSpec = OpSpec {
    name: "place",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Copies a polyline motif by each transform (the dict symmetry() or along_path() returns, or an (n, 6) array of transforms) and returns all copies as a list of (n, 2) arrays. Pass alt= for an alternating edge motif and corner= for a corner motif when given an along_path dict.",
    params: &[
        ParamSpec::new("motif", ParamKind::Any, DefaultValue::Required)
            .doc("A polyline or a list of polylines, drawn around (0, 0)."),
        ParamSpec::new("transforms", ParamKind::Any, DefaultValue::Required)
            .doc("The dict symmetry() or along_path() returns, or (n, 6) transforms [a, b, c, d, e, f]."),
        ParamSpec::new("corner", ParamKind::Any, DefaultValue::None)
            .doc("Optional polyline or list of polylines placed at corners when transforms is an along_path dict."),
        ParamSpec::new("alt", ParamKind::Any, DefaultValue::None)
            .doc("Optional second motif placed on odd slots (using transforms['odd'] or every odd row)."),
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

fn dict_field<'a>(items: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
    items.iter().find(|(k, _)| k == key).map(|(_, v)| v)
}

fn place_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let motif = parse_lines(p.get("motif"), "place: motif")?;
    let alt = match p.get("alt") {
        Value::None => None,
        v => Some(parse_lines(v, "place: alt")?),
    };
    let corner = match p.get("corner") {
        Value::None => None,
        v => Some(parse_lines(v, "place: corner")?),
    };

    let mut out: Vec<Line> = Vec::new();
    let emit = |out: &mut Vec<Line>, m: &[Line], ts: &[Affine]| {
        for t in ts {
            for l in m {
                out.push(l.iter().map(|&q| apply(t, q)).collect());
            }
        }
    };

    match p.get("transforms") {
        Value::Dict(items) => {
            if let Some(alt_m) = &alt {
                if let (Some(ev), Some(od)) = (dict_field(items, "even"), dict_field(items, "odd")) {
                    let ev_ts = parse_transforms(ev)?;
                    let od_ts = parse_transforms(od)?;
                    out.reserve(motif.len() * ev_ts.len() + alt_m.len() * od_ts.len());
                    emit(&mut out, &motif, &ev_ts);
                    emit(&mut out, alt_m, &od_ts);
                } else if let Some(ed) = dict_field(items, "transforms") {
                    let ts = parse_transforms(ed)?;
                    for (i, t) in ts.iter().enumerate() {
                        let m = if i % 2 == 1 { alt_m } else { &motif };
                        for l in m {
                            out.push(l.iter().map(|&q| apply(t, q)).collect());
                        }
                    }
                }
            } else if let Some(ed) = dict_field(items, "transforms") {
                let ts = parse_transforms(ed)?;
                out.reserve(motif.len() * ts.len());
                emit(&mut out, &motif, &ts);
            } else {
                return Err(Error::type_(
                    "place: a dict of transforms needs a 'transforms' key, as symmetry() and along_path() return",
                ));
            }
            if let Some(corner_m) = &corner
                && let Some(cval) = dict_field(items, "corners")
            {
                let cts = parse_transforms(cval)?;
                emit(&mut out, corner_m, &cts);
            }
        }
        v => {
            let ts = parse_transforms(v)?;
            out.reserve(motif.len() * ts.len());
            if let Some(alt_m) = &alt {
                for (i, t) in ts.iter().enumerate() {
                    let m = if i % 2 == 1 { alt_m } else { &motif };
                    for l in m {
                        out.push(l.iter().map(|&q| apply(t, q)).collect());
                    }
                }
            } else {
                emit(&mut out, &motif, &ts);
            }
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
    doc: "Transforms that repeat a motif with a symmetry: rotate (n-fold), mirror, kaleidoscope (n mirrors), the seven frieze groups (a strip along x) or the seventeen wallpaper groups (a plane). Returns {'transforms': (n, 6)} for place(); draw the motif around (0, 0), off-center, and repeat it.",
    params: &[
        ParamSpec::choice("group", &GROUPS, "kaleidoscope").doc(
            "rotate, mirror, kaleidoscope; friezes p1_frieze, p11g, p1m1, p2_frieze, p2mg, p11m, p2mm; wallpapers p1, p2, pm, pg, cm, pmm, pmg, pgg, cmm, p4, p4m, p4g, p3, p3m1, p31m, p6, p6m.",
        ),
        ParamSpec::int("n", 6).range(1.0, 360.0).sweep(2.0, 12.0).doc("Copies around the center for rotate and kaleidoscope."),
        ParamSpec::point("center")
            .geo(doodla_core::op::Geo::None)
            .doc("Center of a rosette, or origin of the lattice, (x, y) in document units; default (0, 0)."),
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

/// The lattice and placement of a frieze or wallpaper group.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Tiling {
    /// Repeat distance along the first lattice vector.
    pub cell: f64,
    /// Second lattice vector's length relative to the first (rectangular and oblique groups).
    pub ratio: f64,
    /// Angle between the lattice vectors of the oblique groups.
    pub skew: f64,
    /// Rotation of the whole arrangement.
    pub angle: f64,
    /// Lattice origin.
    pub x: f64,
    /// Lattice origin y.
    pub y: f64,
}

/// Most copies a frieze or wallpaper may return.
const MAX_COPIES: usize = 2_000_000;

/// Whether `group` is one of the seven frieze groups.
fn is_frieze(group: &str) -> bool {
    matches!(group, "p1_frieze" | "p11g" | "p1m1" | "p2_frieze" | "p2mg" | "p11m" | "p2mm")
}

/// The transforms of a frieze or wallpaper group that cover `region`: every operation of
/// the group's point group, at every lattice translation whose cell can reach the region.
pub(crate) fn tiling_transforms(group: &str, t: Tiling, region: Rect) -> Result<Vec<Affine>> {
    let a = t.cell;
    let b = a * t.ratio;
    let frieze = is_frieze(group);
    // Lattice vectors as columns of M.
    let (t1, t2) = if frieze {
        ([a, 0.0], [0.0, 1.0])
    } else {
        match group {
            "p1" | "p2" => ([a, 0.0], [b * t.skew.cos(), b * t.skew.sin()]),
            "p4" | "p4m" | "p4g" => ([a, 0.0], [0.0, a]),
            "p3" | "p3m1" | "p31m" | "p6" | "p6m" => ([a, 0.0], [-a / 2.0, a * 3f64.sqrt() / 2.0]),
            _ => ([a, 0.0], [0.0, b]),
        }
    };
    let ops = if frieze { frieze_ops(group) } else { wallpaper_ops(group) };
    // M^-1, row-major.
    let det = t1[0] * t2[1] - t2[0] * t1[1];
    let minv = [t2[1] / det, -t2[0] / det, -t1[1] / det, t1[0] / det];
    // An operation R + t in fractional coordinates becomes M R M^-1 x + M t.
    let to_doc = |op: &FracOp, i: f64, j: f64| -> Affine {
        let (r0, r1, r2, r3) = (op[0], op[1], op[2], op[3]);
        let mr = [t1[0] * r0 + t2[0] * r2, t1[0] * r1 + t2[0] * r3, t1[1] * r0 + t2[1] * r2, t1[1] * r1 + t2[1] * r3];
        let q00 = mr[0] * minv[0] + mr[1] * minv[2];
        let q01 = mr[0] * minv[1] + mr[1] * minv[3];
        let q10 = mr[2] * minv[0] + mr[3] * minv[2];
        let q11 = mr[2] * minv[1] + mr[3] * minv[3];
        let (tu, tv) = (op[4] + i, op[5] + j);
        [q00, q10, q01, q11, t1[0] * tu + t2[0] * tv, t1[1] * tu + t2[1] * tv]
    };
    // Lattice range covering the region, in the arrangement's own frame.
    let (s, c) = t.angle.sin_cos();
    let frac = |x: f64, y: f64| {
        let (dx, dy) = (x - t.x, y - t.y);
        let (lx, ly) = (dx * c + dy * s, -dx * s + dy * c);
        (minv[0] * lx + minv[1] * ly, minv[2] * lx + minv[3] * ly)
    };
    let (mut ulo, mut uhi, mut vlo, mut vhi) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
    for (x, y) in [
        (region.x, region.y),
        (region.x + region.w, region.y),
        (region.x, region.y + region.h),
        (region.x + region.w, region.y + region.h),
    ] {
        let (u, v) = frac(x, y);
        ulo = ulo.min(u);
        uhi = uhi.max(u);
        vlo = vlo.min(v);
        vhi = vhi.max(v);
    }
    let (i0, i1) = (ulo.floor() - 1.0, uhi.ceil() + 1.0);
    let (j0, j1) = if frieze { (0.0, 0.0) } else { (vlo.floor() - 1.0, vhi.ceil() + 1.0) };
    // Count in floating point before any integer conversion, so huge regions are refused.
    let count = (i1 - i0 + 1.0) * (j1 - j0 + 1.0) * ops.len() as f64;
    doodla_core::op::check_count_f64("symmetry", "copies (use a larger cell or a smaller region)", count, MAX_COPIES)?;
    let place = crate::util::rotate_translate(t.angle, t.x, t.y);
    let mut out = Vec::with_capacity(count as usize);
    for j in j0 as i64..=j1 as i64 {
        for i in i0 as i64..=i1 as i64 {
            for op in &ops {
                out.push(compose(&place, &to_doc(op, i as f64, j as f64)));
            }
        }
    }
    Ok(out)
}

fn symmetry_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let group = p.s("group").to_string();
    let [cx, cy] = p.point_doc("center").unwrap_or([0.0, 0.0]);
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
                None if ctx.canvas.w > 0.0 => ctx.canvas,
                None => {
                    return Err(Error::type_(format!(
                        "symmetry('{group}') repeats across a region: pass region=(x, y, width, height)"
                    )));
                }
            };
            let tiling = Tiling { cell: p.f("cell"), ratio: p.f("ratio"), skew: p.angle("skew"), angle, x: cx, y: cy };
            out = tiling_transforms(&group, tiling, region)?;
        }
    }
    Ok(Value::Dict(vec![("transforms".into(), rows_value(&out))]))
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
            // symmetry's {'transforms': ...}
            Value::Dict(items) if items.len() == 1 => rows(&items[0].1),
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

    /// What distinguishes each plane group: the order of its point group, its largest
    /// rotation, and for each mirror direction whether it has true mirrors and whether
    /// it has glides that are not lattice translations along a mirror; and whether every
    /// center of its largest rotation lies on a mirror.
    struct Expect {
        order: usize,
        rot: usize,
        /// (mirrors, essential glides) per reflection direction, sorted.
        dirs: &'static [(bool, bool)],
        centers_on_mirrors: Option<bool>,
    }

    fn expect(g: &str) -> Expect {
        let e = |order, rot, dirs, c| Expect { order, rot, dirs, centers_on_mirrors: c };
        const M: (bool, bool) = (true, false);
        const G: (bool, bool) = (false, true);
        const MG: (bool, bool) = (true, true);
        match g {
            "p1" => e(1, 1, &[], None),
            "p2" => e(2, 2, &[], None),
            "pm" => e(2, 1, &[M], None),
            "pg" => e(2, 1, &[G], None),
            "cm" => e(2, 1, &[MG], None),
            "pmm" => e(4, 2, &[M, M], Some(true)),
            "pmg" => e(4, 2, &[G, M], Some(false)),
            "pgg" => e(4, 2, &[G, G], Some(false)),
            "cmm" => e(4, 2, &[MG, MG], Some(false)),
            "p4" => e(4, 4, &[], None),
            "p4m" => e(8, 4, &[M, M, MG, MG], Some(true)),
            "p4g" => e(8, 4, &[G, G, MG, MG], Some(false)),
            "p3" => e(3, 3, &[], None),
            "p3m1" => e(6, 3, &[MG, MG, MG], Some(true)),
            "p31m" => e(6, 3, &[MG, MG, MG], Some(false)),
            "p6" => e(6, 6, &[], None),
            "p6m" => e(12, 6, &[MG, MG, MG, MG, MG, MG], Some(true)),
            "p1_frieze" => e(1, 1, &[], None),
            "p11g" => e(2, 1, &[G], None),
            "p1m1" => e(2, 1, &[M], None),
            "p2_frieze" => e(2, 2, &[], None),
            "p2mg" => e(4, 2, &[G, M], Some(false)),
            "p11m" => e(2, 1, &[M], None),
            "p2mm" => e(4, 2, &[M, M], Some(true)),
            _ => panic!("{g}"),
        }
    }

    const TOL: f64 = 1e-6;

    fn lin_eq(a: &Affine, b: &Affine) -> bool {
        (0..4).all(|k| (a[k] - b[k]).abs() < TOL)
    }

    #[test]
    fn every_frieze_and_wallpaper_group_matches_its_definition() {
        let t = Tiling { cell: 10.0, ratio: 1.37, skew: 1.2, angle: 0.4, x: 3.3, y: -2.1 };
        for g in &GROUPS[3..] {
            let frieze = is_frieze(g);
            let ex = expect(g);
            let region = Rect::new(-40.0, -40.0, 80.0, 80.0);
            let ts = tiling_transforms(g, t, region).unwrap();
            // Isometries only: motifs are never sheared or scaled.
            for m in &ts {
                assert!((m[0] * m[0] + m[1] * m[1] - 1.0).abs() < TOL, "{g} scales");
                assert!((m[2] * m[2] + m[3] * m[3] - 1.0).abs() < TOL, "{g} scales");
                assert!((m[0] * m[2] + m[1] * m[3]).abs() < TOL, "{g} shears");
            }
            // Analyze in the lattice's own frame: undo the placement.
            let (sa, ca) = t.angle.sin_cos();
            let inv = [ca, -sa, sa, ca, -(ca * t.x + sa * t.y), -(-sa * t.x + ca * t.y)];
            let raw = ts;
            let ts: Vec<Affine> = raw.iter().map(|m| compose(&inv, m)).collect();
            // Point group: distinct linear parts.
            let mut lin: Vec<Affine> = Vec::new();
            for m in &ts {
                if !lin.iter().any(|l| lin_eq(l, m)) {
                    lin.push(*m);
                }
            }
            assert_eq!(lin.len(), ex.order, "{g} point group");
            let rot_order = lin
                .iter()
                .filter(|m| m[0] * m[3] - m[1] * m[2] > 0.0)
                .map(|m| {
                    let a = m[1].atan2(m[0]).abs();
                    if a < 1e-6 { 1 } else { (std::f64::consts::TAU / a).round() as usize }
                })
                .max()
                .unwrap();
            assert_eq!(rot_order, ex.rot, "{g} rotation order");

            // Translations: the lattice, with the expected vectors.
            let tr: Vec<[f64; 2]> = ts.iter().filter(|m| lin_eq(m, &IDENTITY)).map(|m| [m[4], m[5]]).collect();
            let has = |v: [f64; 2]| tr.iter().any(|p| (p[0] - v[0]).abs() < TOL && (p[1] - v[1]).abs() < TOL);
            let (a, b) = (t.cell, t.cell * t.ratio);
            let expected_vecs: Vec<[f64; 2]> = match *g {
                _ if frieze => vec![[a, 0.0]],
                "p1" | "p2" => vec![[a, 0.0], [b * t.skew.cos(), b * t.skew.sin()]],
                "p4" | "p4m" | "p4g" => vec![[a, 0.0], [0.0, a]],
                "p3" | "p3m1" | "p31m" | "p6" | "p6m" => vec![[a, 0.0], [a / 2.0, a * 3f64.sqrt() / 2.0]],
                "cm" | "cmm" => vec![[a, 0.0], [0.0, b], [a / 2.0, b / 2.0]],
                _ => vec![[a, 0.0], [0.0, b]],
            };
            for v in &expected_vecs {
                assert!(has(*v), "{g} lacks translation {v:?}");
            }
            // No translations beyond that lattice: the shortest one is as long as expected.
            let shortest =
                tr.iter().map(|p| (p[0] * p[0] + p[1] * p[1]).sqrt()).filter(|&l| l > TOL).fold(f64::MAX, f64::min);
            let want = expected_vecs.iter().map(|v| (v[0] * v[0] + v[1] * v[1]).sqrt()).fold(f64::MAX, f64::min);
            let want = if *g == "p1" || *g == "p2" {
                let (p, q) = (expected_vecs[0], expected_vecs[1]);
                want.min(((p[0] - q[0]).powi(2) + (p[1] - q[1]).powi(2)).sqrt())
            } else {
                want
            };
            assert!((shortest - want).abs() < TOL, "{g}: shortest translation {shortest}, want {want}");
            if frieze {
                assert!(tr.iter().all(|p| p[1].abs() < TOL), "{g} leaves its strip");
            }

            // Mirrors and glides per reflection direction. A reflection x -> Mx + t glides
            // by g = (t + Mt) / 2 along its axis; g = 0 is a true mirror, and g outside
            // the lattice is an essential glide.
            let in_lattice = |v: [f64; 2]| {
                v[0].abs() < TOL && v[1].abs() < TOL
                    || tr.iter().any(|p| (p[0] - v[0]).abs() < 1e-5 && (p[1] - v[1]).abs() < 1e-5)
            };
            let mut dirs: Vec<(f64, bool, bool)> = Vec::new();
            let mut mirrors: Vec<(f64, [f64; 2])> = Vec::new();
            for m in ts.iter().filter(|m| m[0] * m[3] - m[1] * m[2] < 0.0) {
                let (tx, ty) = (m[4], m[5]);
                let mt = [m[0] * tx + m[2] * ty, m[1] * tx + m[3] * ty];
                let gl = [(tx + mt[0]) / 2.0, (ty + mt[1]) / 2.0];
                // Axis direction: the eigenvector with eigenvalue 1, angle in [0, pi).
                let dir = (m[1].atan2(m[0]) / 2.0).rem_euclid(std::f64::consts::PI);
                let mirror = gl[0].abs() < TOL && gl[1].abs() < TOL;
                if mirror {
                    // A point on the axis: half the translation.
                    mirrors.push((dir, [tx / 2.0, ty / 2.0]));
                }
                let essential = !in_lattice(gl);
                match dirs.iter_mut().find(|d| {
                    let x = (d.0 - dir).rem_euclid(std::f64::consts::PI);
                    x < 1e-6 || x > std::f64::consts::PI - 1e-6
                }) {
                    Some(d) => {
                        d.1 |= mirror;
                        d.2 |= essential;
                    }
                    None => dirs.push((dir, mirror, essential)),
                }
            }
            let mut got: Vec<(bool, bool)> = dirs.iter().map(|d| (d.1, d.2)).collect();
            got.sort();
            let mut want: Vec<(bool, bool)> = ex.dirs.to_vec();
            want.sort();
            assert_eq!(got, want, "{g}: (mirror, glide) per direction");

            // Centers of the largest rotation: on a mirror or not.
            if let Some(on) = ex.centers_on_mirrors {
                let turn = std::f64::consts::TAU / ex.rot as f64;
                let mut all_on = true;
                let mut centers = 0;
                for m in ts.iter().filter(|m| (m[1].atan2(m[0]) - turn).abs() < 1e-6 && m[0] * m[3] - m[1] * m[2] > 0.0)
                {
                    // Fixed point of x -> Rx + t.
                    let (a, b, c, d) = (1.0 - m[0], -m[2], -m[1], 1.0 - m[3]);
                    let det = a * d - b * c;
                    let p = [(d * m[4] - b * m[5]) / det, (-c * m[4] + a * m[5]) / det];
                    if p[0].abs() > 30.0 || p[1].abs() > 30.0 {
                        continue;
                    }
                    centers += 1;
                    let on_mirror = mirrors.iter().any(|(dir, q)| {
                        let (s, c) = dir.sin_cos();
                        ((p[0] - q[0]) * -s + (p[1] - q[1]) * c).abs() < 1e-6
                    });
                    all_on &= on_mirror;
                }
                assert!(centers > 0, "{g} has no rotation centers in view");
                assert_eq!(all_on, on, "{g}: rotation centers on mirrors");
            }

            // Closed in document space: every transform maps the orbit of a point into it.
            let p0 = [t.x + 0.123 * a, t.y + 0.0371 * a];
            let orbit: Vec<[f64; 2]> = raw.iter().map(|m| apply(m, p0)).collect();
            let near = |q: [f64; 2]| orbit.iter().any(|o| (o[0] - q[0]).abs() < 1e-6 && (o[1] - q[1]).abs() < 1e-6);
            let inner = |q: [f64; 2]| q[0].abs() < 25.0 && q[1].abs() < 25.0;
            // The group's elements in document space are T o T0^-1, T0 the identity copy.
            let group: Vec<Affine> = raw.iter().map(|m| compose(m, &inv)).collect();
            for m in group.iter().filter(|m| inner([m[4], m[5]])) {
                for q in orbit.iter().filter(|q| inner(**q)) {
                    let r = apply(m, *q);
                    if inner(r) {
                        assert!(near(r), "{g} is not closed");
                    }
                }
            }
        }
    }

    #[test]
    fn far_regions_are_covered() {
        // Copies land in and around the requested region, wherever it is.
        for g in &GROUPS[3..] {
            for (region, angle) in
                [(Rect::new(1000.0, 0.0, 20.0, 20.0), 0.0), (Rect::new(-731.0, 512.0, 30.0, 12.0), 0.7)]
            {
                let t = Tiling { cell: 100.0, ratio: 1.0, skew: 1.309, angle, x: 0.0, y: 0.0 };
                let ts = tiling_transforms(g, t, region).unwrap();
                let (cx, cy) = (region.x + region.w / 2.0, region.y + region.h / 2.0);
                let p0 = [3.0, 7.0];
                let best = ts
                    .iter()
                    .map(|m| {
                        let q = apply(m, p0);
                        ((q[0] - cx).powi(2) + (q[1] - cy).powi(2)).sqrt()
                    })
                    .fold(f64::MAX, f64::min);
                let reach = if is_frieze(g) {
                    // A frieze runs along its strip: measure along it only.
                    let (s, c) = angle.sin_cos();
                    let along = cx * c + cy * s;
                    ts.iter()
                        .map(|m| (apply(m, p0)[0] * c + apply(m, p0)[1] * s - along).abs())
                        .fold(f64::MAX, f64::min)
                } else {
                    best
                };
                assert!(reach < 100.0, "{g} {region:?}: nearest copy {reach}");
            }
        }
    }

    #[test]
    fn absurd_copy_counts_are_refused_not_overflowed() {
        let t = Tiling { cell: 1.0, ratio: 1.0, skew: 1.3, angle: 0.0, x: 0.0, y: 0.0 };
        let r = Rect::new(0.0, 0.0, 4294967293.0, 4294967293.0);
        assert!(tiling_transforms("pm", t, r).is_err());
        assert!(tiling_transforms("p1_frieze", t, Rect::new(0.0, 0.0, 1e300, 1.0)).is_err());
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

    #[test]
    fn offset_insets_side_lengths_and_corner_margin_clears_corners() {
        let rect = Value::Points(vec![[0.0, 0.0], [200.0, 0.0], [200.0, 200.0], [0.0, 200.0]]);
        let out = call(
            "along_path",
            vec![
                ("path", rect),
                ("spacing", Value::Float(20.0)),
                ("offset", Value::Float(20.0)),
                ("corner_margin", Value::Float(30.0)),
            ],
        );
        let Value::Dict(items) = out else { panic!() };
        let edges = rows(&items[0].1);
        let corners = rows(&items[1].1);
        // Inset square is [20, 180]^2 (side 160); minus 2*30 margin = 100 -> 5 motifs per side.
        assert_eq!(edges.len(), 20);
        assert!((corners[0][4] - 20.0).abs() < 1e-6 && (corners[0][5] - 20.0).abs() < 1e-6);
        // Top side runs from x=20 to x=180 at y=20; with margin=30, first motif center is at x=20+30+10=60.
        assert!((edges[0][4] - 60.0).abs() < 1e-6 && (edges[0][5] - 20.0).abs() < 1e-6);
        assert!((edges[4][4] - 140.0).abs() < 1e-6 && (edges[4][5] - 20.0).abs() < 1e-6);
    }

    #[test]
    fn corner_modes_bisect_and_miter_align_on_rectangle_and_hexagon() {
        let rect = Value::Points(vec![[0.0, 0.0], [200.0, 0.0], [200.0, 200.0], [0.0, 200.0]]);
        let Value::Dict(bi) =
            call("along_path", vec![("path", rect.clone()), ("corner_mode", Value::Str("bisect".into()))])
        else {
            panic!()
        };
        let bc = rows(&bi[1].1);
        // Top-left corner (0,0) inward bisector points along (+1/sqrt2, +1/sqrt2).
        let s = std::f64::consts::FRAC_1_SQRT_2;
        assert!((bc[0][0] - s).abs() < 1e-6 && (bc[0][1] - s).abs() < 1e-6);

        // Regular hexagon: miter corner maps +x to outgoing edge and +y to incoming edge (-din).
        let hex: Vec<[f64; 2]> = (0..6)
            .map(|k| {
                let a = TAU * k as f64 / 6.0;
                [100.0 + 100.0 * a.cos(), 100.0 + 100.0 * a.sin()]
            })
            .collect();
        let Value::Dict(mi) =
            call("along_path", vec![("path", Value::Points(hex.clone())), ("corner_mode", Value::Str("miter".into()))])
        else {
            panic!()
        };
        let mc = rows(&mi[1].1);
        assert_eq!(mc.len(), 6);
        let p_out = apply(&mc[0], [10.0, 0.0]);
        let p_in = apply(&mc[0], [0.0, 10.0]);
        // Must lie directly on the outgoing and incoming hexagon edges from vertex 0.
        let dout = norm2([hex[1][0] - hex[0][0], hex[1][1] - hex[0][1]]);
        let din_back = norm2([hex[5][0] - hex[0][0], hex[5][1] - hex[0][1]]);
        assert!((p_out[0] - (hex[0][0] + 10.0 * dout[0])).abs() < 1e-5);
        assert!((p_out[1] - (hex[0][1] + 10.0 * dout[1])).abs() < 1e-5);
        assert!((p_in[0] - (hex[0][0] + 10.0 * din_back[0])).abs() < 1e-5);
        assert!((p_in[1] - (hex[0][1] + 10.0 * din_back[1])).abs() < 1e-5);
    }

    #[test]
    fn alternating_closed_loop_forces_even_count_and_place_supports_dict() {
        let ring: Vec<[f64; 2]> = (0..120)
            .map(|k| {
                let a = TAU * k as f64 / 120.0;
                [100.0 * a.cos(), 100.0 * a.sin()]
            })
            .collect();
        let out = call(
            "along_path",
            vec![
                ("path", Value::Points(ring)),
                ("spacing", Value::Float(23.0)),
                ("alternate", Value::Str("flip_y".into())),
            ],
        );
        let Value::Dict(items) = &out else { panic!() };
        let edges = rows(&items[0].1);
        let even = rows(&items[2].1);
        let odd = rows(&items[3].1);
        assert_eq!(edges.len() % 2, 0);
        assert_eq!(even.len(), odd.len());
        // Last to first spacing matches step spacing cleanly across the closure.
        let step0 = dist([edges[0][4], edges[0][5]], [edges[1][4], edges[1][5]]);
        let step_wrap = dist([edges[edges.len() - 1][4], edges[edges.len() - 1][5]], [edges[0][4], edges[0][5]]);
        assert!((step0 - step_wrap).abs() < 0.2);

        // place accepts an along_path dict with alt= and corner= motifs.
        let rect = Value::Points(vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]);
        let border = call(
            "along_path",
            vec![
                ("path", rect),
                ("spacing", Value::Float(25.0)),
                ("mirror_sides", Value::Bool(true)),
                ("taper", Value::Float(0.5)),
            ],
        );
        let placed = call(
            "place",
            vec![
                ("motif", Value::Points(vec![[-4.0, 0.0], [4.0, 0.0]])),
                ("transforms", border),
                ("alt", Value::Points(vec![[0.0, -3.0], [0.0, 3.0]])),
                ("corner", Value::Points(vec![[0.0, 0.0], [8.0, 0.0], [8.0, 8.0]])),
            ],
        );
        let Value::List(lines) = placed else { panic!() };
        // 4 sides * 4 motifs = 16 edges + 4 corners = 20 polylines.
        assert_eq!(lines.len(), 20);
    }
}
