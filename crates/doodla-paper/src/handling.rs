//! What handling does to a sheet: folds, soft creases, crumpling, wrinkles, and an
//! edge curling up off the table.
//!
//! Each op builds the sheet's new shape as a height or slope per pixel and lights
//! it with the same low raking light the paper uses.
// TODO(consolidate): relief lighting overlaps the relief crate; share once it lands.

use crate::common::{Grid, Light, Nz, multiply_linear, slopes, smoothstep, sub_seed};
use crate::sheet::LIGHT_ANGLE;
use doodla_core::blur::{Edge, gaussian_field};
use doodla_core::noise::NoiseKind;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, mix64, unit_f32};
use doodla_core::{Error, Field, Layer, par};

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

/// Lights a height buffer (inches) and multiplies it into the layer, with an extra
/// per-pixel darkening `ink(i)` (0..1) for creases.
fn light_height(layer: &mut Layer, g: &Grid, hbuf: &[f32], light: Light, ink: impl Fn(usize) -> f32 + Sync + Send) {
    let w = g.w;
    multiply_linear(layer, |x, y| {
        let (gx, gy) = slopes(hbuf, g, x, y);
        let k = light.shade(gx, gy) * (1.0 - ink(y * w + x));
        [k; 3]
    });
}

// ---------------------------------------------------------------------------
// Folds

/// The `fold` op.
pub const FOLD: OpSpec = OpSpec {
    name: "fold",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Shows the sheet folded and opened flat again: panels tilted slightly toward and away from the light, \
          with a crisp crease (or a soft one) at every fold. Folds are placed on the sheet's bounding box.",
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
        ParamSpec::float("light", 1.0).range(0.0, 3.0).sweep(0.0, 2.0).doc("Strength of the raking light."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE).doc("Direction the light comes from."),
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
    /// For map folds: the cross fold changes direction in each accordion panel.
    alternate: Option<f64>,
}

fn fold_lines(pattern: &str, b: [f64; 4], pts: &[[f64; 2]], inch: f64) -> doodla_core::Result<Vec<FoldLine>> {
    let (w, h) = (b[2] - b[0], b[3] - b[1]);
    let hline = |t: f64, sign: f64| FoldLine { p: (b[0], b[1] + h * t), d: (1.0, 0.0), sign, alternate: None };
    let vline = |t: f64, sign: f64| FoldLine { p: (b[0] + w * t, b[1]), d: (0.0, 1.0), sign, alternate: None };
    Ok(match pattern {
        "half" => vec![hline(0.5, -1.0)],
        "gate" => vec![vline(0.25, -1.0), vline(0.75, -1.0)],
        "quarter" => vec![hline(0.5, -1.0), vline(0.5, 1.0)],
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
    let strength = p.f("strength");
    let sharp = p.f("sharpness");
    let light = Light::new(p.angle("light_angle"), p.f("light"));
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
    // Unfolded paper keeps a shallow angle near each fold and relaxes away from it.
    let tilt = 0.03 * strength;
    let relax = 0.8;
    let soft = (1.0 - sharp) * 0.3 + 0.004;
    let wav = Nz::new(&g, seed, 60, NoiseKind::Gradient, 2.0, 2.0, 3.0, 0.5);
    let crease_w = 0.006 + soft * 0.05;
    let (w, h) = (g.w, g.h);
    let mut hbuf = vec![0f32; w * h];
    let mut ink = vec![0f32; w * h];
    par::rows_mut(&mut hbuf, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let (u, v) = g.at(x, y);
            let mut hgt = 0.0;
            for l in &lines {
                let (rx, ry) = (u - l.p.0, v - l.p.1);
                let d = rx * l.d.1 - ry * l.d.0;
                let mut sign = l.sign;
                if let Some(pw) = l.alternate {
                    let along = rx * l.d.0 + ry * l.d.1;
                    if (along / pw).floor() as i64 % 2 != 0 {
                        sign = -sign;
                    }
                }
                let ad = (d * d + soft * soft).sqrt() - soft;
                // Each crease is a little uneven along its length.
                let var = 1.0 + 0.25 * wav.at(u * 0.5 + l.p.0, v * 0.5 + l.p.1) as f64;
                hgt += sign * tilt * var * relax * (ad / relax).tanh();
                // The crease itself stands as a narrow ridge (mountain) or groove (valley).
                let rw = 0.008 + soft * 0.3;
                hgt += sign * 0.002 * strength * sharp * (-(d / rw).powi(2)).exp();
            }
            hgt += 0.025 * strength * wav.at(u, v) as f64;
            *out = hgt as f32;
        }
    });
    par::rows_mut(&mut ink, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let (u, v) = g.at(x, y);
            let mut k = 0.0f32;
            for l in &lines {
                let d = (u - l.p.0) * l.d.1 - (v - l.p.1) * l.d.0;
                let t = (-(d / crease_w).powi(2)).exp() as f32;
                k = k.max(t);
            }
            *out = k * 0.08 * (sharp as f32) * (strength as f32).min(2.0);
        }
    });
    light_height(layer, &g, &hbuf, light, |i| ink[i]);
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
          flat facets at several sizes, lit from the side.",
    params: &[
        ParamSpec::float("strength", 1.0).range(0.0, 5.0).sweep(0.0, 2.0).doc("How hard the sheet was crumpled."),
        ParamSpec::length("scale", 0.0).optional().range(0.0, 1e9).doc("Size of the largest facets; default 1 inch."),
        ParamSpec::float("light", 1.0).range(0.0, 3.0).sweep(0.0, 2.0).doc("Strength of the raking light."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE).doc("Direction the light comes from."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: crumple_op,
};

/// Nearest two jittered lattice points: their distances (cells) and hashes.
#[inline]
fn two_nearest(seed: u64, x: f64, y: f64) -> (f32, f32, u64, u64) {
    let (fi, fj) = (x.floor(), y.floor());
    let (tx, ty) = ((x - fi) as f32, (y - fj) as f32);
    let (i, j) = (fi as i64, fj as i64);
    let mut best = (f32::MAX, f32::MAX, 0u64, 0u64);
    for dj in -1..=1i64 {
        for di in -1..=1i64 {
            let h = hash2(seed, i + di, j + dj);
            let px = di as f32 + 0.1 + 0.8 * unit_f32(h) - tx;
            let py = dj as f32 + 0.1 + 0.8 * unit_f32(h.rotate_left(23)) - ty;
            let d = (px * px + py * py).sqrt();
            if d < best.0 {
                best = (d, best.0, h, best.2);
            } else if d < best.1 {
                best.1 = d;
                best.3 = h;
            }
        }
    }
    best
}

/// A random facet slope for a cell hash, about unit size.
#[inline]
fn facet(h: u64) -> (f32, f32) {
    let a = unit_f32(mix64(h)) * std::f32::consts::TAU;
    let m = 0.3 + 0.7 * unit_f32(mix64(h ^ 0x5bd1));
    (a.cos() * m, a.sin() * m)
}

fn crumple_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let strength = p.f("strength") as f32;
    let scale = if p.is_set("scale") && p.f("scale") > 0.0 { p.f("scale") / inch } else { 1.0 };
    let light = Light::new(p.angle("light_angle"), p.f("light"));
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let g = Grid::of(layer, inch, false);
    // Facet sizes and how steeply each level tilts.
    let levels: [(f64, f32, u64); 5] =
        [(1.0, 0.06, 1), (0.5, 0.075, 2), (0.25, 0.07, 3), (0.12, 0.05, 4), (0.06, 0.03, 5)];
    let warp = Nz::new(&g, seed, 61, NoiseKind::Gradient, scale * 0.8, scale * 0.8, 3.0, 0.5);
    let px_in = 1.0 / g.ppi;
    multiply_linear(layer, |x, y| {
        let (u, v) = g.at(x, y);
        let (wu, wv) = (warp.at(u, v) as f64 * scale * 0.15, warp.at(v + 7.1, u) as f64 * scale * 0.15);
        let (mut gx, mut gy, mut crease) = (0f32, 0f32, 0f32);
        for (k, (size, amp, s)) in levels.iter().enumerate() {
            let cell = scale * size;
            let (d1, d2, h1, h2) = two_nearest(sub_seed(seed, 70 + s), (u + wu) / cell, (v + wv) / cell);
            // Blend the two facets over about a pixel at their shared edge.
            let edge = ((px_in / cell) as f32 * 1.2).max(1e-4);
            let t = smoothstep(0.0, edge, d2 - d1) * 0.5 + 0.5;
            let (a, b) = (facet(h1), facet(h2));
            let fade = crate::common::resolve(cell * g.ppi * 0.5);
            gx += (a.0 * t + b.0 * (1.0 - t)) * amp * fade;
            gy += (a.1 * t + b.1 * (1.0 - t)) * amp * fade;
            if k < 3 {
                let line = 1.0 - smoothstep(0.0, edge * 1.5, d2 - d1);
                crease = crease.max(line * [1.0, 0.8, 0.5][k] * fade);
            }
        }
        let s = light.shade(gx * strength, gy * strength) * (1.0 - crease * 0.06 * strength.min(2.0));
        [s; 3]
    });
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
        ParamSpec::float("light", 1.0).range(0.0, 3.0).sweep(0.0, 2.0).doc("Strength of the raking light."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE).doc("Direction the light comes from."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: wrinkle_op,
};

fn wrinkle_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let strength = p.f("strength") as f32;
    let scale = if p.is_set("scale") && p.f("scale") > 0.0 { p.f("scale") / inch } else { 0.8 };
    let ang = p.angle("angle");
    let light = Light::new(p.angle("light_angle"), p.f("light"));
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let g = Grid::of(layer, inch, false);
    let (ca, sa) = (ang.cos(), ang.sin());
    let gr = NoiseKind::Gradient;
    // Long along the wrinkle direction, narrow across it.
    let ridge = Nz::new(&g, seed, 80, gr, scale * 3.0, scale, 4.0, 0.5);
    let ridge2 = Nz::new(&g, seed, 81, gr, scale * 1.6, scale * 0.45, 3.0, 0.5);
    let swell = Nz::new(&g, seed, 82, gr, scale * 2.5, scale * 2.5, 3.0, 0.5);
    let warp = Nz::new(&g, seed, 83, gr, scale * 2.0, scale * 2.0, 2.0, 0.5);
    let (w, h) = (g.w, g.h);
    let mut hbuf = vec![0f32; w * h];
    let amp = 0.04 * strength;
    par::rows_mut(&mut hbuf, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let (u, v) = g.at(x, y);
            let wv = warp.at(u, v) as f64 * scale * 0.6;
            // Rotate into the wrinkle frame.
            let a = u * ca + v * sa + wv;
            let b = -u * sa + v * ca;
            // Long soft folds, with a few sharper creases where the paper buckled.
            let soft = ridge.at(a, b) * 1.0 + ridge2.at(a + 3.3, b) * 0.35;
            let crease = (1.0 - ridge2.at(a * 0.7 + 9.1, b * 1.3).abs()).powi(16);
            let hgt = soft + crease * 0.12 + swell.at(u, v) * 0.5;
            *out = hgt * amp;
        }
    });
    light_height(layer, &g, &hbuf, light, |_| 0.0);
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
    ],
    run: curl_op,
};

fn curl_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let size = if p.is_set("size") && p.f("size") > 0.0 { p.f("size") / inch } else { 1.5 };
    let strength = p.f("strength");
    let light_angle = p.angle("light_angle");
    let light = Light::new(light_angle, 1.0);
    let side = p.s("side").to_string();
    let layer = ctx.layer()?;
    let g = Grid::of(layer, inch, false);
    let b = sheet_box(layer, &g);
    // The lifted region: distance from the lifted side or corner along its inward direction.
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
    let mut hbuf = vec![0f32; w * h];
    par::rows_mut(&mut hbuf, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let (u, v) = g.at(x, y);
            let t = (1.0 - dist(u, v) / size).max(0.0);
            *out = (lift * t * t * (3.0 - 2.0 * t) * t) as f32;
        }
    });
    // Shadow under the lifted part, on transparent surroundings.
    let mut shadow = Field::new(w, h, layer.extent());
    let (ldx, ldy) = light.dir();
    let off = (size * 0.06 * strength) * g.ppi;
    par::rows_mut(&mut shadow.data, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let sx = (x as f64 + off * ldx as f64).round() as isize;
            let sy = (y as f64 + off * ldy as f64).round() as isize;
            if sx < 0 || sy < 0 || sx >= w as isize || sy >= h as isize {
                continue;
            }
            let i = sy as usize * w + sx as usize;
            *out = layer.data[i * 4 + 3] * (hbuf[i] / lift.max(1e-9) as f32).min(1.0);
        }
    });
    let sigma = (size * 0.08 * strength.max(0.2) * g.ppi) as f32;
    gaussian_field(&mut shadow, sigma, sigma, Edge::Transparent);
    let soft_light = Light::new(light_angle, 0.35);
    let lift_n = lift.max(1e-9) as f32;
    light_height(layer, &g, &hbuf, soft_light, |i| {
        // Turning up and away from the table, the surface gets less light.
        let t = (hbuf[i] / lift_n).min(1.0);
        0.2 * (strength as f32).min(2.0) * t
    });
    let k = (0.55 * strength.min(1.5)) as f32;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let px = &mut row[x * 4..x * 4 + 4];
            let s = shadow.data[y * w + x] * k;
            // Shadow goes under what is there: alpha grows, color stays (black adds nothing).
            px[3] += (1.0 - px[3]) * s.clamp(0.0, 1.0);
        }
    });
    Ok(Value::None)
}
