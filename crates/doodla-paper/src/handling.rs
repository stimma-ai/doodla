//! What handling does to a sheet: folds, soft creases, crumpling, wrinkles, and an
//! edge curling up off the table.
//!
//! Each op builds the sheet's deformed height as a `Field` in document units and
//! lights it through the shared `doodla-relief` shading API.

use crate::common::{Grid, Light, Nz, resolve, smoothstep, sub_seed};
use crate::sheet::LIGHT_ANGLE;
use doodla_core::blur::{Edge, gaussian_field};
use doodla_core::noise::NoiseKind;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, mix64, unit_f32};
use doodla_core::{Error, Field, Layer, par};
use doodla_relief::{Light as ReliefLight, ReliefShading, shade_relief};

/// Elevation of the soft raking light used across handling ops.
const HANDLING_ELEVATION_DEG: f64 = 28.0;

/// The sheet's bounding box in inches (where alpha is at least half), or the
/// layer's extent when nothing is that opaque.
pub(crate) fn sheet_box(layer: &Layer, g: &Grid) -> [f64; 4] {
    let (w, h) = (layer.width, layer.height);
    let rows: Vec<Option<(usize, usize)>> = par::map(h, |y| {
        let r = &layer.data[y * w * 4..(y + 1) * w * 4];
        let first = (0..w).find(|&x| r[x * 4 + 3] >= 0.5)?;
        let last = (0..w).rev().find(|&x| r[x * 4 + 3] >= 0.5)?;
        Some((first, last))
    });
    let (mut x0, mut x1, mut y0, mut y1) = (usize::MAX, 0, usize::MAX, 0);
    for (y, r) in rows.iter().enumerate() {
        if let Some((a, b)) = r {
            x0 = x0.min(*a);
            x1 = x1.max(*b);
            y0 = y0.min(y);
            y1 = y1.max(y);
        }
    }
    if x0 == usize::MAX {
        let (wi, hi) = g.size_in();
        return [g.ox, g.oy, g.ox + wi, g.oy + hi];
    }
    let k = 1.0 / g.ppi;
    [g.ox + x0 as f64 * k, g.oy + y0 as f64 * k, g.ox + (x1 + 1) as f64 * k, g.oy + (y1 + 1) as f64 * k]
}

/// Shades `layer` in place from a height field in document units via `doodla-relief`.
fn shade_sheet(
    layer: &mut Layer,
    height: &Field,
    light_angle: f64,
    light_strength: f64,
    occlusion: f32,
    occlusion_radius: f64,
    specular: f32,
    linear: bool,
) {
    if light_strength <= 0.0 {
        return;
    }
    let ls = light_strength as f32;
    let light = ReliefLight::directional(light_angle, HANDLING_ELEVATION_DEG.to_radians());
    let shading = ReliefShading {
        strength: ls.sqrt(),
        ambient: (1.0 - 0.58 * ls.min(1.5)).clamp(0.14, 1.0),
        specular: specular * ls.min(1.5),
        gloss: 0.14,
        shadow: 0.0,
        shadow_softness: 0.0,
        occlusion: occlusion * ls.min(1.5),
        occlusion_radius,
        keep_flat: true,
        linear,
        ..Default::default()
    };
    shade_relief(layer, height, &light, &shading);
}

#[inline]
fn smoothstep_f64(e0: f64, e1: f64, x: f64) -> f64 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

// ---------------------------------------------------------------------------
// Folds

/// The `fold` op.
pub const FOLD: OpSpec = OpSpec {
    name: "fold",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Shows the sheet folded and opened flat again: flat panels tilted slightly toward and away from the \
          light, meeting at a crisp crease (a fine ridge or groove) or a soft bend at every fold. Folds are \
          placed on the sheet's bounding box.",
    params: &[
        ParamSpec::choice("pattern", &["letter", "half", "gate", "map", "quarter", "lines"], "letter").doc(
            "letter (in thirds), half, gate (two side panels folded to the middle), map (accordion folds then \
             in half), quarter (in half both ways), or lines (the folds given in points).",
        ),
        ParamSpec::float("strength", 1.0)
            .range(0.0, 5.0)
            .sweep(0.0, 2.0)
            .doc("How much the panels still tilt, 1 for a sheet that was folded flat once."),
        ParamSpec::float("sharpness", 1.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("1 for a crisp creased fold, 0 for a soft rounded bend."),
        ParamSpec::new("points", ParamKind::Points, DefaultValue::None).doc(
            "For pattern 'lines': pairs of (x, y) points, each pair one fold line, alternating valley and mountain.",
        ),
        ParamSpec::float("light_strength", 1.0).range(0.0, 3.0).sweep(0.0, 2.0).doc("Strength of the raking light."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE).doc("Direction the light comes from."),
        ParamSpec::bool("linear", true).doc("Light the relief in linear light (true) or on the encoded values."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: fold_op,
};

/// One fold line: a point on it, its unit direction, and +1 (mountain) or -1 (valley).
#[derive(Clone, Copy)]
struct FoldLine {
    p: (f64, f64),
    d: (f64, f64),
    sign: f64,
    /// For a fold made through a folded stack (the map's and quarter fold's cross
    /// fold): the crease flips between mountain and valley every this many inches.
    alternate: Option<f64>,
}

fn fold_lines(pattern: &str, b: [f64; 4], pts: &[[f64; 2]], inch: f64) -> doodla_core::Result<Vec<FoldLine>> {
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    let hline = |t: f64, sign: f64| FoldLine { p: (b[0], b[1] + h * t), d: (1.0, 0.0), sign, alternate: None };
    let vline = |t: f64, sign: f64| FoldLine { p: (b[0] + w * t, b[1]), d: (0.0, 1.0), sign, alternate: None };
    Ok(match pattern {
        "half" => vec![hline(0.5, -1.0)],
        "gate" => vec![vline(0.25, -1.0), vline(0.75, -1.0)],
        // Folded in half, then in half again through both layers: the second crease
        // is a mountain on one half and a valley on the other.
        "quarter" => vec![hline(0.5, -1.0), FoldLine { alternate: Some(h / 2.0), ..vline(0.5, 1.0) }],
        "map" => {
            let mut v: Vec<FoldLine> =
                (1..4).map(|i| vline(i as f64 / 4.0, if i % 2 == 1 { -1.0 } else { 1.0 })).collect();
            v.push(FoldLine { alternate: Some(w / 4.0), ..hline(0.5, -1.0) });
            v
        }
        "lines" => {
            if pts.len() < 2 {
                return Err(Error::value("fold: pattern 'lines' needs points: pairs of (x, y), one pair per fold"));
            }
            pts.chunks_exact(2)
                .enumerate()
                .map(|(i, c)| {
                    let (a, e) = ((c[0][0] / inch, c[0][1] / inch), (c[1][0] / inch, c[1][1] / inch));
                    let l = ((e.0 - a.0).powi(2) + (e.1 - a.1).powi(2)).sqrt().max(1e-9);
                    FoldLine {
                        p: a,
                        d: ((e.0 - a.0) / l, (e.1 - a.1) / l),
                        sign: if i % 2 == 0 { -1.0 } else { 1.0 },
                        alternate: None,
                    }
                })
                .collect()
        }
        _ => vec![hline(1.0 / 3.0, -1.0), hline(2.0 / 3.0, -1.0)],
    })
}

fn fold_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let linear = p.b("linear");
    let strength = p.f("strength");
    let sharp = p.f("sharpness");
    let light_strength = p.f("light_strength");
    let light_angle = p.angle("light_angle");
    let seed = p.seed("seed");
    let pts = match p.get("points") {
        Value::Points(v) => v.clone(),
        _ => Vec::new(),
    };
    let pattern = p.s("pattern").to_string();
    let layer = ctx.layer()?;
    let g = Grid::of(layer, inch, false);
    let b = sheet_box(layer, &g);
    let lines = fold_lines(&pattern, b, &pts, inch)?;
    if strength <= 0.0 || light_strength <= 0.0 {
        return Ok(Value::None);
    }

    // A sheet folded and opened flat again: each panel stays a nearly flat plane, the
    // panels meeting at a small angle at every fold (the slight tonal step between
    // neighbors), and the crease itself is a narrow ridge (mountain) or groove
    // (valley) of crushed fibers that reads as a fine highlight-and-shadow pair.
    let px = 1.0 / g.ppi;
    let tilt = 0.03 * strength;
    // Where the panels meet: a sharp kink, or a rounded bend when soft.
    let bend = ((1.0 - sharp) * 0.22 + 0.003).max(px * 0.6);
    // The crease profile: its true width, drawn no narrower than about a pixel and
    // then proportionally fainter, so previews keep the same line.
    let crease_w = 0.006 + (1.0 - sharp) * 0.12;
    let crease_px = crease_w.max(px * 0.9);
    let crease_h = crease_w * (0.15 + 0.3 * sharp) * strength.min(2.0);
    let gr = NoiseKind::Gradient;
    let wav = Nz::new(&g, seed, 60, gr, 2.2, 2.2, 2.0, 0.5);
    // Fibers crush unevenly along a crease.
    let along_var = Nz::new(&g, seed, 61, gr, 0.35, 0.35, 2.0, 0.55);
    let (w, h) = (g.w, g.h);
    let mut height = Field::new(w, h, layer.extent());

    par::rows_mut(&mut height.data, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let (u, v) = g.at(x, y);
            let wv = wav.at(u, v) as f64;
            let mut hgt = 0.018 * strength * wv;
            for (li, l) in lines.iter().enumerate() {
                let (rx, ry) = (u - l.p.0, v - l.p.1);
                let d = rx * l.d.1 - ry * l.d.0;
                let along = rx * l.d.0 + ry * l.d.1;
                // Panels: planes tilted away from (mountain) or toward (valley) the fold.
                let ad = (d * d + bend * bend).sqrt() - bend;
                let k = if l.alternate.is_some() { 0.8 } else { 1.0 };
                hgt -= l.sign * tilt * k * (1.0 + 0.1 * wv) * ad;
                // The crease, flipping along a fold made through a folded stack.
                let mut sign = l.sign;
                if let Some(pw) = l.alternate {
                    let phase = along / pw;
                    let cell = phase.floor();
                    let edge = (phase - cell).min(1.0 - (phase - cell)) * pw;
                    let flip = if (cell as i64).rem_euclid(2) == 0 { 1.0 } else { -1.0 };
                    sign *= flip * smoothstep_f64(0.0, (crease_px * 4.0).max(0.03), edge);
                }
                let t = d / crease_px;
                let var = 0.75 + 0.3 * along_var.at(along + li as f64 * 7.3, li as f64 * 3.1) as f64;
                hgt += sign * crease_h * var * (-t * t).exp();
            }
            *out = (hgt * inch) as f32;
        }
    });

    shade_sheet(layer, &height, light_angle, light_strength, 0.03 * (sharp as f32), 0.04 * inch, 0.02, linear);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Crumple

/// The `crumple` op.
pub const CRUMPLE: OpSpec = OpSpec {
    name: "crumple",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Shows the sheet crumpled into a ball and smoothed out again: a network of sharp creases between \
          softly shaded facets at several sizes, lit from the side.",
    params: &[
        ParamSpec::float("strength", 1.0).range(0.0, 5.0).sweep(0.0, 2.0).doc("How hard the sheet was crumpled."),
        ParamSpec::length("scale", 0.0).optional().range(0.0, 1e9).doc("Size of the largest facets; default 1 inch."),
        ParamSpec::float("light_strength", 1.0).range(0.0, 3.0).sweep(0.0, 2.0).doc("Strength of the raking light."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE).doc("Direction the light comes from."),
        ParamSpec::bool("linear", true).doc("Light the relief in linear light (true) or on the encoded values."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: crumple_op,
};

#[inline]
fn crease_vertex(seed: u64, i: i64, j: i64) -> (f32, f32, f32) {
    let h = hash2(seed, i, j);
    let vx = i as f32 + 0.16 + 0.68 * unit_f32(h);
    let vy = j as f32 + 0.16 + 0.68 * unit_f32(h.rotate_left(21));
    let r = unit_f32(h.rotate_left(43)) * 2.0 - 1.0;
    // Slight emphasis toward +/-1 peaks without a transcendental powf.
    let vz = r * (1.25 - 0.25 * r * r);
    (vx, vy, vz)
}

#[inline]
fn cross2(a: (f32, f32, f32), b: (f32, f32, f32), c: (f32, f32, f32)) -> f32 {
    (b.0 - a.0) * (c.1 - a.1) - (b.1 - a.1) * (c.0 - a.0)
}

#[inline]
fn eval_crease_tri(
    px: f32,
    py: f32,
    a: (f32, f32, f32),
    b: (f32, f32, f32),
    c: (f32, f32, f32),
    bow: f32,
) -> Option<f32> {
    let area = cross2(a, b, c);
    if area <= 1e-7 {
        return None;
    }
    let inv = 1.0 / area;
    let w0 = ((b.0 - px) * (c.1 - py) - (b.1 - py) * (c.0 - px)) * inv;
    if w0 < -1e-5 {
        return None;
    }
    let w1 = ((c.0 - px) * (a.1 - py) - (c.1 - py) * (a.0 - px)) * inv;
    if w1 < -1e-5 {
        return None;
    }
    let w2 = 1.0 - w0 - w1;
    if w2 < -1e-5 {
        return None;
    }
    let w0 = w0.clamp(0.0, 1.0);
    let w1 = w1.clamp(0.0, 1.0);
    let w2 = w2.clamp(0.0, 1.0);
    let z_lin = w0 * a.2 + w1 * b.2 + w2 * c.2;
    // Soft elastic facet bowing that vanishes identically on every crease edge.
    let bubble = 27.0 * w0 * w1 * w2;
    Some(z_lin + bow * bubble)
}

#[inline]
fn quad_params(
    seed: u64,
    qi: i64,
    qj: i64,
    a: (f32, f32, f32),
    b: (f32, f32, f32),
    c: (f32, f32, f32),
    d: (f32, f32, f32),
) -> (bool, f32, f32) {
    let ac_ok = cross2(a, b, c) > 1e-6 && cross2(a, c, d) > 1e-6;
    let bd_ok = cross2(a, b, d) > 1e-6 && cross2(b, c, d) > 1e-6;
    let qh = hash2(seed ^ 0x9e37_79b9_7f4a_7c15, qi, qj);
    let use_ac = if ac_ok && bd_ok { (qh & 1) == 0 } else { ac_ok };
    let bow0 = (unit_f32(mix64(qh)) * 2.0 - 1.0) * 0.26;
    let bow1 = (unit_f32(mix64(qh ^ 1)) * 2.0 - 1.0) * 0.26;
    (use_ac, bow0, bow1)
}

/// Continuous piecewise-smooth triangulated crease height at `(x, y)` (in cell units).
///
/// Every jittered quad of vertices (jitter confined to `[0.16, 0.84]`) is strictly simple
/// and split along a valid internal diagonal into two triangles. Triangle edges form sharp
/// mountain/valley creases, while a zero-on-boundary cubic bubble gives each facet gentle
/// elastic curvature so facets shade softly instead of reading as flat-shaded polygons.
#[cfg(test)]
#[inline]
pub(crate) fn tri_crease(seed: u64, x: f64, y: f64) -> f32 {
    let fi = x.floor() as i64;
    let fj = y.floor() as i64;
    let px = x as f32;
    let py = y as f32;

    let mut v = [(0.0f32, 0.0f32, 0.0f32); 9];
    for dj in 0..3 {
        let j = fj - 1 + dj as i64;
        for di in 0..3 {
            let i = fi - 1 + di as i64;
            v[dj * 3 + di] = crease_vertex(seed, i, j);
        }
    }

    for qj in 0..2 {
        for qi in 0..2 {
            let a = v[qj * 3 + qi];
            let b = v[qj * 3 + qi + 1];
            let c = v[(qj + 1) * 3 + qi + 1];
            let d = v[(qj + 1) * 3 + qi];
            let (use_ac, bow0, bow1) = quad_params(seed, fi - 1 + qi as i64, fj - 1 + qj as i64, a, b, c, d);
            if use_ac {
                if let Some(z) = eval_crease_tri(px, py, a, b, c, bow0) {
                    return z;
                }
                if let Some(z) = eval_crease_tri(px, py, a, c, d, bow1) {
                    return z;
                }
            } else {
                if let Some(z) = eval_crease_tri(px, py, a, b, d, bow0) {
                    return z;
                }
                if let Some(z) = eval_crease_tri(px, py, b, c, d, bow1) {
                    return z;
                }
            }
        }
    }
    0.0
}

/// Precomputed coarse vertex and quad table for fast evaluation of `tri_crease` over a sheet.
struct CreaseMesh {
    i0: i64,
    j0: i64,
    vnx: usize,
    qnx: usize,
    verts: Vec<(f32, f32, f32)>,
    quads: Vec<(bool, f32, f32)>,
}

impl CreaseMesh {
    fn new(seed: u64, min_x: f64, max_x: f64, min_y: f64, max_y: f64) -> Self {
        let i0 = min_x.floor() as i64 - 2;
        let j0 = min_y.floor() as i64 - 2;
        let i1 = max_x.floor() as i64 + 3;
        let j1 = max_y.floor() as i64 + 3;
        let vnx = (i1 - i0 + 1).max(3) as usize;
        let vny = (j1 - j0 + 1).max(3) as usize;
        let mut verts = Vec::with_capacity(vnx * vny);
        for gj in 0..vny {
            let j = j0 + gj as i64;
            for gi in 0..vnx {
                verts.push(crease_vertex(seed, i0 + gi as i64, j));
            }
        }
        let qnx = vnx - 1;
        let qny = vny - 1;
        let mut quads = Vec::with_capacity(qnx * qny);
        for gj in 0..qny {
            let j = j0 + gj as i64;
            for gi in 0..qnx {
                let a = verts[gj * vnx + gi];
                let b = verts[gj * vnx + gi + 1];
                let c = verts[(gj + 1) * vnx + gi + 1];
                let d = verts[(gj + 1) * vnx + gi];
                quads.push(quad_params(seed, i0 + gi as i64, j, a, b, c, d));
            }
        }
        Self { i0, j0, vnx, qnx, verts, quads }
    }

    #[inline]
    fn at(&self, x: f64, y: f64) -> f32 {
        let gi0 = (x.floor() as i64 - 1 - self.i0) as usize;
        let gj0 = (y.floor() as i64 - 1 - self.j0) as usize;
        let px = x as f32;
        let py = y as f32;
        for qj in 0..2 {
            let vj = gj0 + qj;
            let vrow = vj * self.vnx;
            let vrow1 = (vj + 1) * self.vnx;
            let qrow = vj * self.qnx;
            for qi in 0..2 {
                let vi = gi0 + qi;
                let a = self.verts[vrow + vi];
                let b = self.verts[vrow + vi + 1];
                let c = self.verts[vrow1 + vi + 1];
                let d = self.verts[vrow1 + vi];
                let (use_ac, bow0, bow1) = self.quads[qrow + vi];
                if use_ac {
                    if let Some(z) = eval_crease_tri(px, py, a, b, c, bow0) {
                        return z;
                    }
                    if let Some(z) = eval_crease_tri(px, py, a, c, d, bow1) {
                        return z;
                    }
                } else {
                    if let Some(z) = eval_crease_tri(px, py, a, b, d, bow0) {
                        return z;
                    }
                    if let Some(z) = eval_crease_tri(px, py, b, c, d, bow1) {
                        return z;
                    }
                }
            }
        }
        0.0
    }
}

fn crumple_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let linear = p.b("linear");
    let strength = p.f("strength") as f32;
    let scale = if p.is_set("scale") && p.f("scale") > 0.0 { p.f("scale") / inch } else { 1.0 };
    let light_strength = p.f("light_strength");
    let light_angle = p.angle("light_angle");
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    if strength <= 0.0 || light_strength <= 0.0 {
        return Ok(Value::None);
    }
    let g = Grid::of(layer, inch, false);
    let (wi, hi) = g.size_in();
    let warp_amp = scale * 0.09;
    let pad = warp_amp * 2.0;
    let corners = [
        (g.ox - pad, g.oy - pad),
        (g.ox + wi + pad, g.oy - pad),
        (g.ox - pad, g.oy + hi + pad),
        (g.ox + wi + pad, g.oy + hi + pad),
    ];

    // Three rotated scales of continuous triangulated creases + broad sheet undulation.
    let levels: [(f64, f32, f64, u64); 3] = [
        (1.15, 0.056, 0.21, sub_seed(seed, 71)),
        (0.54, 0.028, 1.18, sub_seed(seed, 72)),
        (0.24, 0.011, 2.31, sub_seed(seed, 73)),
    ];
    let pre: Vec<(f64, f64, f64, f32, CreaseMesh)> = levels
        .iter()
        .filter_map(|&(sz, amp, ang, s)| {
            let cell = scale * sz;
            let fade = resolve(cell * g.ppi * 0.35);
            let a = amp * fade;
            if a <= 0.0 {
                return None;
            }
            let (sa, ca) = ang.sin_cos();
            let inv_c = 1.0 / cell;
            let (mut min_x, mut max_x, mut min_y, mut max_y) = (f64::MAX, f64::MIN, f64::MAX, f64::MIN);
            for (u, v) in corners {
                let rx = (u * ca - v * sa) * inv_c;
                let ry = (u * sa + v * ca) * inv_c;
                min_x = min_x.min(rx);
                max_x = max_x.max(rx);
                min_y = min_y.min(ry);
                max_y = max_y.max(ry);
            }
            Some((inv_c, ca, sa, a, CreaseMesh::new(s, min_x, max_x, min_y, max_y)))
        })
        .collect();
    let warp = Nz::new(&g, seed, 61, NoiseKind::Gradient, scale * 0.85, scale * 0.85, 2.0, 0.5);
    let swell = Nz::new(&g, seed, 62, NoiseKind::Gradient, scale * 2.2, scale * 2.2, 2.0, 0.5);
    let (w, h) = (g.w, g.h);
    let mut height = Field::new(w, h, layer.extent());
    let inch32 = inch as f32;

    par::rows_mut(&mut height.data, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let (u, v) = g.at(x, y);
            let wu = u + warp.at(u, v) as f64 * warp_amp;
            let wv = v + warp.at(u + 7.1, v - 3.4) as f64 * warp_amp;
            let mut hgt = swell.at(u, v) * 0.045;
            for (inv_c, ca, sa, amp, mesh) in &pre {
                let rx = (wu * ca - wv * sa) * inv_c;
                let ry = (wu * sa + wv * ca) * inv_c;
                hgt += mesh.at(rx, ry) * *amp;
            }
            *out = hgt * strength * inch32;
        }
    });

    shade_sheet(layer, &height, light_angle, light_strength, 0.24, 0.07 * scale * inch, 0.035, linear);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Wrinkles

/// The `wrinkle` op.
pub const WRINKLE: OpSpec = OpSpec {
    name: "wrinkle",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Adds soft wrinkles and gentle creases, as in a sheet that was damp or handled, running mostly \
          along one direction.",
    params: &[
        ParamSpec::float("strength", 1.0).range(0.0, 5.0).sweep(0.0, 2.0).doc("How pronounced the wrinkles are."),
        ParamSpec::length("scale", 0.0).optional().range(0.0, 1e9).doc("Spacing of the wrinkles; default 0.8 inch."),
        ParamSpec::angle("angle", 1.2).doc("Direction the wrinkles run."),
        ParamSpec::float("light_strength", 1.0).range(0.0, 3.0).sweep(0.0, 2.0).doc("Strength of the raking light."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE).doc("Direction the light comes from."),
        ParamSpec::bool("linear", true).doc("Light the relief in linear light (true) or on the encoded values."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: wrinkle_op,
};

fn wrinkle_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let linear = p.b("linear");
    let strength = p.f("strength") as f32;
    let scale = if p.is_set("scale") && p.f("scale") > 0.0 { p.f("scale") / inch } else { 0.8 };
    let ang = p.angle("angle");
    let light_strength = p.f("light_strength");
    let light_angle = p.angle("light_angle");
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    if strength <= 0.0 || light_strength <= 0.0 {
        return Ok(Value::None);
    }
    let g = Grid::of(layer, inch, false);
    let (sa, ca) = ang.sin_cos();
    let gr = NoiseKind::Gradient;
    // Long along the wrinkle direction, narrow across it.
    let ridge = Nz::new(&g, seed, 80, gr, scale * 3.0, scale, 3.0, 0.5);
    let ridge2 = Nz::new(&g, seed, 81, gr, scale * 1.5, scale * 0.45, 2.0, 0.5);
    let swell = Nz::new(&g, seed, 82, gr, scale * 2.5, scale * 2.5, 2.0, 0.5);
    let warp = Nz::new(&g, seed, 83, gr, scale * 2.0, scale * 2.0, 2.0, 0.5);
    let (w, h) = (g.w, g.h);
    let mut height = Field::new(w, h, layer.extent());
    let amp = (0.034 * strength) * inch as f32;
    par::rows_mut(&mut height.data, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let (u, v) = g.at(x, y);
            let wv = warp.at(u, v) as f64 * scale * 0.55;
            let a = u * ca + v * sa + wv;
            let b = -u * sa + v * ca;
            let r1 = ridge.at(a, b);
            let r2 = ridge2.at(a + 3.3, b);
            let soft = r1 + r2 * 0.35;
            // Occasional gently pinched buckle along the wrinkle trough.
            let c0 = (1.0 - r2.abs()).max(0.0);
            let c2 = c0 * c0;
            let crease = c2 * c2 * c2;
            let hgt = soft + crease * 0.14 + swell.at(u, v) * 0.45;
            *out = hgt * amp;
        }
    });
    shade_sheet(layer, &height, light_angle, light_strength, 0.14, 0.08 * scale * inch, 0.02, linear);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Curl

/// The `curl` op.
pub const CURL: OpSpec = OpSpec {
    name: "curl",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Lifts an edge or a corner of the sheet off the table: the surface bends away from the light, and a \
          soft shadow falls beside it where the layer is transparent.",
    params: &[
        ParamSpec::choice(
            "side",
            &["bottom_right", "bottom_left", "top_right", "top_left", "bottom", "top", "left", "right"],
            "bottom_right",
        )
        .doc("The corner or side that lifts."),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(0.0, 1e9)
            .doc("How far into the sheet the lift reaches; default 1.5 inches."),
        ParamSpec::float("strength", 1.0).range(0.0, 5.0).sweep(0.0, 2.0).doc("How high it lifts."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE).doc("Direction the light comes from."),
        ParamSpec::bool("linear", true).doc("Light the relief in linear light (true) or on the encoded values."),
    ],
    run: curl_op,
};

fn curl_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let linear = p.b("linear");
    let size = if p.is_set("size") && p.f("size") > 0.0 { p.f("size") / inch } else { 1.5 };
    let strength = p.f("strength");
    let light_angle = p.angle("light_angle");
    let side = p.s("side").to_string();
    let layer = ctx.layer()?;
    if strength <= 0.0 {
        return Ok(Value::None);
    }
    let g = Grid::of(layer, inch, false);
    let b = sheet_box(layer, &g);
    let (wx, wy) = (b[2] - b[0], b[3] - b[1]);
    let dist = move |u: f64, v: f64| -> f64 {
        match side.as_str() {
            "bottom" => b[3] - v,
            "top" => v - b[1],
            "left" => u - b[0],
            "right" => b[2] - u,
            corner => {
                let (cx, cy, sx, sy) = match corner {
                    "bottom_left" => (b[0], b[3], 1.0, -1.0),
                    "top_right" => (b[2], b[1], -1.0, 1.0),
                    "top_left" => (b[0], b[1], 1.0, 1.0),
                    _ => (b[2], b[3], -1.0, -1.0),
                };
                ((u - cx) * sx + (v - cy) * sy) * std::f64::consts::FRAC_1_SQRT_2
            }
        }
    };
    let size = size.min(wx.max(wy));
    let lift = 0.16 * size * strength;
    let (w, h) = (g.w, g.h);
    let mut height = Field::new(w, h, layer.extent());
    let inch_f = inch;
    par::rows_mut(&mut height.data, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let (u, v) = g.at(x, y);
            let t = (1.0 - dist(u, v) / size).max(0.0);
            *out = (lift * t * t * (3.0 - 2.0 * t) * t * inch_f) as f32;
        }
    });

    // Shadow under the lifted part, on transparent surroundings (exact no-op if layer is fully opaque).
    let lift_doc = (lift * inch_f).max(1e-9) as f32;
    let has_transparent = layer.data.chunks_exact(4).any(|p| p[3] < 0.9999);
    let shadow = if has_transparent {
        let mut sh = Field::new(w, h, layer.extent());
        let (ldx, ldy) = Light::new(light_angle, 1.0).dir();
        let off = (size * 0.06 * strength) * g.ppi;
        par::rows_mut(&mut sh.data, w, |y, row| {
            for (x, out) in row.iter_mut().enumerate() {
                let sx = (x as f64 + off * ldx as f64).round() as isize;
                let sy = (y as f64 + off * ldy as f64).round() as isize;
                if sx < 0 || sy < 0 || sx >= w as isize || sy >= h as isize {
                    continue;
                }
                let i = sy as usize * w + sx as usize;
                *out = layer.data[i * 4 + 3] * (height.data[i] / lift_doc).min(1.0);
            }
        });
        let sigma = (size * 0.08 * strength.max(0.2) * g.ppi) as f32;
        gaussian_field(&mut sh, sigma, sigma, Edge::Transparent);
        Some(sh)
    } else {
        None
    };

    // Shade the lifted surface through the shared relief pipeline.
    shade_sheet(layer, &height, light_angle, 0.5, 0.0, 0.0, 0.02, linear);

    // Subtle falloff as the corner lifts away from the flat table, plus the drop shadow beneath.
    let k_sh = (0.55 * strength.min(1.5)) as f32;
    let fall_k = 0.14 * (strength as f32).min(2.0);
    let sh_data = shadow.as_ref().map(|f| f.data.as_slice());
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let px = &mut row[x * 4..x * 4 + 4];
            let a = px[3];
            if a > 0.0 {
                let t = (height.data[i] / lift_doc).clamp(0.0, 1.0);
                let dim = 1.0 - fall_k * smoothstep(0.0, 1.0, t);
                px[0] *= dim;
                px[1] *= dim;
                px[2] *= dim;
            }
            if let Some(sh) = sh_data {
                let s = sh[i] * k_sh;
                px[3] += (1.0 - px[3]) * s.clamp(0.0, 1.0);
            }
        }
    });
    Ok(Value::None)
}
