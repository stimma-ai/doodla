//! Sheet edges (deckled, torn, cut, rounded) and holes (perforations, punches).

use crate::common::{Grid, Light, Nz, enc, lin, smoothstep};
use crate::scatter::{Amounts, FiberSet, scatter};
use crate::sheet::LIGHT_ANGLE;
use doodla_core::noise::NoiseKind;
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::{Error, Layer, par};

/// The `paper_edge` op.
pub const PAPER_EDGE: OpSpec = OpSpec {
    name: "paper_edge",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Cuts the layer to a sheet with real edges: 'deckle' (the soft, wavy, feathered edge of handmade \
          paper), 'torn' (ragged, with loose fibers and a pale torn core) or 'cut' (clean, with a hint of \
          the sheet's thickness). Corners can be rounded. Everything outside the sheet becomes transparent, so \
          draw the sheet on its own layer (p.layer('card')) over a background or table color: a viewer \
          shows bare transparency as black or a checkerboard.",
    params: &[
        ParamSpec::choice("style", &["deckle", "torn", "cut"], "deckle").doc("Kind of edge."),
        ParamSpec::str("sides", "all").doc(
            "Which sides get the style: 'all', or any of 'top', 'bottom', 'left', 'right' (e.g. 'right bottom'); \
             the other sides are cut clean.",
        ),
        ParamSpec::length("margin", 0.0)
            .range(0.0, 1e9)
            .sweep(0.0, 40.0)
            .doc("Distance from the layer's edge to the sheet's edge, in document units."),
        ParamSpec::length("radius", 0.0).range(0.0, 1e9).sweep(0.0, 60.0).doc("Corner radius, in document units."),
        ParamSpec::float("roughness", 1.0)
            .range(0.0, 5.0)
            .sweep(0.0, 2.5)
            .doc("How far the edge wanders, 1 as is typical for the style."),
        ParamSpec::float("fringe", 1.0)
            .range(0.0, 5.0)
            .sweep(0.0, 3.0)
            .doc("Amount of loose fibers and feathering along the edge, 1 as is typical."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE).doc("Direction the light comes from, for the edge's thickness."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: edge_op,
};

#[derive(Clone, Copy, PartialEq)]
enum Style {
    Deckle,
    Torn,
    Cut,
}

fn parse_sides(s: &str) -> doodla_core::Result<[bool; 4]> {
    let mut out = [false; 4];
    for w in s.split(|c: char| c == ',' || c.is_whitespace()).filter(|w| !w.is_empty()) {
        match w.to_ascii_lowercase().as_str() {
            "all" => out = [true; 4],
            "left" => out[0] = true,
            "top" => out[1] = true,
            "right" => out[2] = true,
            "bottom" => out[3] = true,
            other => {
                return Err(Error::value(format!(
                    "paper_edge: sides must be 'all' or names from 'top', 'bottom', 'left', 'right', got '{other}'"
                )));
            }
        }
    }
    Ok(out)
}

/// Inside distance (inches, positive inside) to a rectangle with rounded corners.
#[inline]
fn rounded_rect(u: f64, v: f64, r: [f64; 4], rad: f64) -> f64 {
    let (cx, cy) = ((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5);
    let (hx, hy) = ((r[2] - r[0]) * 0.5, (r[3] - r[1]) * 0.5);
    let rad = rad.min(hx).min(hy).max(0.0);
    let qx = (u - cx).abs() - (hx - rad);
    let qy = (v - cy).abs() - (hy - rad);
    let out = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt() + qx.max(qy).min(0.0) - rad;
    -out
}

fn edge_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let style = match p.s("style") {
        "torn" => Style::Torn,
        "cut" => Style::Cut,
        _ => Style::Deckle,
    };
    let sides = parse_sides(p.s("sides"))?;
    let inch = ctx.inch;
    let margin = p.f("margin") / inch;
    let radius = p.f("radius") / inch;
    let rough = p.f("roughness");
    let fringe = p.f("fringe") as f32;
    let light = Light::new(p.angle("light_angle"), 1.0);
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    apply_edge(layer, inch, style, sides, margin, radius, rough, fringe, light, seed);
    Ok(Value::None)
}

#[allow(clippy::too_many_arguments)]
fn apply_edge(
    layer: &mut Layer,
    inch: f64,
    style: Style,
    sides: [bool; 4],
    margin: f64,
    radius: f64,
    rough: f64,
    fringe: f32,
    light: Light,
    seed: u64,
) {
    let g = Grid::of(layer, inch, false);
    let (wi, hi) = g.size_in();
    let rect = [g.ox + margin, g.oy + margin, g.ox + wi - margin, g.oy + hi - margin];
    let gr = NoiseKind::Gradient;
    // How far each style's edge wanders inward, and over what lengths.
    let (amp, big, small, fine) = match style {
        Style::Deckle => (0.09 * rough, 0.5, 0.12, 0.03),
        Style::Torn => (0.17 * rough, 1.0, 0.2, 0.035),
        Style::Cut => (0.0, 1.0, 1.0, 1.0),
    };
    let n1 = Nz::new(&g, seed, 40, gr, big, big, 3.0, 0.5);
    let n2 = Nz::new(&g, seed, 41, gr, small, small, 3.0, 0.55);
    let n3 = Nz::new(&g, seed, 42, gr, fine, fine, 3.0, 0.6);
    let feather = Nz::new(&g, seed, 43, gr, 0.012, 0.012, 3.0, 0.6);
    let corew = Nz::new(&g, seed, 44, gr, 0.3, 0.3, 2.0, 0.5);
    // Width of the soft feathered zone, of the torn core, and of the cut's visible thickness.
    let px = 1.0 / g.ppi;
    let feather_w = match style {
        Style::Deckle => 0.05 * fringe as f64,
        Style::Torn => 0.006 * fringe as f64,
        Style::Cut => 0.0,
    }
    .max(px * 0.75);
    let core_w = if style == Style::Torn { 0.045 * rough.max(0.3) } else { 0.0 };
    let rim_w = (0.004f64).max(px * 0.8);
    let reach = match style {
        Style::Deckle => 0.035,
        Style::Torn => 0.05,
        Style::Cut => 0.0,
    } * fringe as f64;

    // Loose fibers along the edge.
    let fibers = if reach > 0.0 && fringe > 0.0 {
        let set = FiberSet {
            per_in2: if style == Style::Torn { 500.0 } else { 220.0 },
            len: reach,
            width: 0.0012,
            curl: 0.5,
            align: 0.0,
            light: 1.0,
            height: 0.0,
            alpha: 0.0,
            palette: &[],
            opacity: 0.0,
        };
        Some(scatter(
            &g,
            crate::common::sub_seed(seed, 45),
            &[set],
            &[],
            Amounts { fibers: 1.0, flecks: 0.0, scale: 1.0 },
        ))
    } else {
        None
    };

    let (ldx, ldy) = light.dir();
    let w = g.w;
    let fiber_color_lift = 0.7f32;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let (u, v) = g.at(x, y);
            let mut d = rounded_rect(u, v, rect, radius);
            // Each styled side wanders inward along its own length.
            let mut lifted = 0.0f64;
            for s in 0..4 {
                // A styled side is soft and fringed even when it does not wander (roughness 0).
                if !sides[s] || style == Style::Cut {
                    continue;
                }
                let (ds, t) = match s {
                    0 => (u - rect[0], v),
                    1 => (v - rect[1], u),
                    2 => (rect[2] - u, v),
                    _ => (rect[3] - v, u),
                };
                if ds > amp * 1.6 + feather_w + reach + core_w {
                    continue;
                }
                let k = s as f64 * 17.3;
                let wv = 0.5 + 0.5 * n1.at(t, k) as f64;
                let jag = n2.at(t, k + ds * 0.5) as f64;
                let fine_j = n3.at(t, k + ds * 2.0) as f64;
                let wander = amp * (0.15 + 0.85 * wv) + amp * 0.35 * (0.5 + 0.5 * jag) + amp * 0.12 * fine_j;
                let e = ds - wander;
                if e <= d {
                    d = e;
                    lifted = 1.0;
                }
            }
            let p = &mut row[x * 4..x * 4 + 4];
            let a0 = p[3];
            if a0 <= 0.0 {
                continue;
            }
            // Coverage of the sheet at this pixel.
            let cover = match style {
                Style::Cut => ((d + px * 0.5) / px).clamp(0.0, 1.0) as f32,
                _ if lifted == 0.0 => ((d + px * 0.5) / px).clamp(0.0, 1.0) as f32,
                Style::Deckle => {
                    let f = feather.at(u, v) * 0.35;
                    smoothstep(-0.15, 1.0, (d / feather_w) as f32 + f)
                }
                Style::Torn => {
                    let f = feather.at(u, v) * 0.5;
                    smoothstep(-0.3, 1.0, (d / feather_w) as f32 + f)
                }
            };
            // Loose fibers reach out past the edge.
            let fib = match &fibers {
                Some(m) if !m.is_empty() && lifted > 0.0 && d > -reach && d < feather_w * 2.0 => {
                    let k = (1.0 + d / reach).clamp(0.0, 1.0) as f32;
                    (m[y * w + x].light * 0.7 * k).min(1.0)
                }
                _ => 0.0,
            };
            let a = cover.max(fib);
            if a >= 1.0 && d > core_w.max(rim_w) * 1.5 {
                continue;
            }
            // Straight color, adjusted in linear light.
            let inv = 1.0 / a0;
            let mut c = lin([p[0] * inv, p[1] * inv, p[2] * inv]);
            if style == Style::Torn && lifted > 0.0 {
                // The torn bevel shows the paler fibers inside the sheet.
                let cw = core_w * (0.45 + 0.55 * (0.5 + 0.5 * corew.at(u, v) as f64));
                let core = (1.0 - smoothstep(0.0, cw as f32, d as f32)) * 0.85;
                let lift = core.max(if cover < 1.0 { fib * fiber_color_lift } else { 0.0 });
                for ch in &mut c {
                    *ch += (0.86 - *ch) * lift * if *ch < 0.86 { 1.0 } else { 0.3 };
                }
            } else if fib > cover {
                for ch in &mut c {
                    *ch += (0.88 - *ch).max(0.0) * 0.15;
                }
            }
            if style == Style::Cut || lifted == 0.0 {
                // The cut face catches or misses the light.
                let rim = 1.0 - smoothstep(0.0, rim_w as f32, d as f32);
                if rim > 0.0 {
                    let (nx, ny) = edge_normal(u, v, rect, radius);
                    let facing = nx as f32 * ldx + ny as f32 * ldy;
                    let k = 1.0 + rim * 0.28 * facing;
                    for ch in &mut c {
                        *ch *= k;
                    }
                }
            }
            let e = enc(c);
            let na = a0 * a;
            p[0] = e[0] * na;
            p[1] = e[1] * na;
            p[2] = e[2] * na;
            p[3] = na;
        }
    });
}

/// Outward unit normal of the nearest side or corner of a rounded rectangle.
fn edge_normal(u: f64, v: f64, r: [f64; 4], rad: f64) -> (f64, f64) {
    let (cx, cy) = ((r[0] + r[2]) * 0.5, (r[1] + r[3]) * 0.5);
    let (hx, hy) = ((r[2] - r[0]) * 0.5, (r[3] - r[1]) * 0.5);
    let rad = rad.min(hx).min(hy).max(0.0);
    let (qx, qy) = ((u - cx).abs() - (hx - rad), (v - cy).abs() - (hy - rad));
    let (sx, sy) = ((u - cx).signum(), (v - cy).signum());
    if qx > 0.0 && qy > 0.0 {
        let l = (qx * qx + qy * qy).sqrt().max(1e-9);
        (sx * qx / l, sy * qy / l)
    } else if qx > qy {
        (sx, 0.0)
    } else {
        (0.0, sy)
    }
}

/// The `perforate` op.
pub const PERFORATE: OpSpec = OpSpec {
    name: "perforate",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Punches a line of small perforation holes along a path, as on a tear-off stub or a stamp sheet.",
    params: &[
        ParamSpec::new("points", doodla_core::op::ParamKind::Points, doodla_core::op::DefaultValue::Required)
            .placed()
            .doc("The path the holes follow: two or more (x, y) points in document units."),
        ParamSpec::length("pitch", 0.0)
            .optional()
            .range(0.0, 1e9)
            .doc("Distance between hole centers; default 0.1 inch."),
        ParamSpec::length("size", 0.0).optional().range(0.0, 1e9).doc("Hole diameter; default 0.04 inch."),
        ParamSpec::choice("shape", &["round", "slot"], "round").doc("Round holes, or short slots along the path."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE).doc("Direction the light comes from, for the holes' walls."),
    ],
    run: perforate_op,
};

/// The `punch` op.
pub const PUNCH: OpSpec = OpSpec {
    name: "punch",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Punches clean round holes through the sheet, as for a binder.",
    params: &[
        ParamSpec::new("points", doodla_core::op::ParamKind::Points, doodla_core::op::DefaultValue::Required)
            .placed()
            .doc("Hole centers, (x, y) in document units."),
        ParamSpec::length("size", 0.0).optional().range(0.0, 1e9).doc("Hole diameter; default 0.25 inch."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE).doc("Direction the light comes from, for the holes' walls."),
    ],
    run: punch_op,
};

/// Most holes one `perforate` call may cut. A pitch far below the hole size along a
/// long path would otherwise ask for billions of holes.
// TODO(consolidate): use the core's shared count guard once it lands.
const MAX_HOLES: f64 = 200_000.0;

/// The `points` argument, refusing coordinates that are not finite numbers.
fn points(op: &str, p: &Params) -> doodla_core::Result<Vec<[f64; 2]>> {
    let pts = match p.get("points") {
        Value::Points(v) => v.clone(),
        _ => Vec::new(),
    };
    if let Some(bad) = pts.iter().find(|q| !(q[0].is_finite() && q[1].is_finite())) {
        return Err(Error::value(format!("{op}: points must be finite numbers, got ({}, {})", bad[0], bad[1])));
    }
    Ok(pts)
}

fn perforate_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let mut pts = points("perforate", p)?;
    if pts.len() < 2 {
        return Err(Error::value("perforate: points needs at least two (x, y) points"));
    }
    // Repeated points add nothing to the path and have no direction.
    pts.dedup_by(|b, a| (b[0] - a[0]).hypot(b[1] - a[1]) <= 1e-9 * inch);
    if pts.len() < 2 {
        return Err(Error::value("perforate: the path has no length; give two or more distinct points"));
    }
    let pitch = if p.is_set("pitch") && p.f("pitch") > 0.0 { p.f("pitch") } else { 0.1 * inch };
    let size = if p.is_set("size") && p.f("size") > 0.0 { p.f("size") } else { 0.04 * inch };
    let slot = p.s("shape") == "slot";
    let light = Light::new(p.angle("light_angle"), 1.0);
    let seg_len = |i: usize| (pts[i + 1][0] - pts[i][0]).hypot(pts[i + 1][1] - pts[i][1]);
    let total: f64 = (0..pts.len() - 1).map(seg_len).sum();
    let count = (total / pitch).floor().max(1.0);
    if count > MAX_HOLES {
        return Err(Error::value(format!(
            "perforate: a pitch of {pitch} along a path {total:.4} long gives {count:.0} holes; at most {MAX_HOLES:.0}. \
             Use a larger pitch."
        )));
    }
    let n = count as usize;
    let layer = ctx.layer()?;
    // Hole centers at even spacing along the path, centered on it.
    let start = (total - (n as f64 - 1.0) * pitch) * 0.5;
    let (rx, ry) = if slot { (size * 0.9, size * 0.28) } else { (size * 0.5, size * 0.5) };
    let mut seg = 0;
    let mut seg_start = 0.0;
    for i in 0..n {
        let s = start + i as f64 * pitch;
        while seg + 2 < pts.len() && s > seg_start + seg_len(seg) {
            seg_start += seg_len(seg);
            seg += 1;
        }
        let (a, b) = (pts[seg], pts[seg + 1]);
        let l = seg_len(seg);
        let t = ((s - seg_start) / l).clamp(0.0, 1.0);
        let dir = ((b[0] - a[0]) / l, (b[1] - a[1]) / l);
        hole(layer, [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t], dir, rx, ry, inch, light);
    }
    Ok(Value::None)
}

fn punch_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let pts = points("punch", p)?;
    let size = if p.is_set("size") && p.f("size") > 0.0 { p.f("size") } else { 0.25 * inch };
    let light = Light::new(p.angle("light_angle"), 1.0);
    let layer = ctx.layer()?;
    for c in pts {
        hole(layer, c, (1.0, 0.0), size * 0.5, size * 0.5, inch, light);
    }
    Ok(Value::None)
}

/// Cuts one elliptical hole (radii in document units, `dir` its long axis) with a
/// thin wall that catches the light on the far side and a faint crushed rim.
fn hole(layer: &mut Layer, c: [f64; 2], dir: (f64, f64), rx: f64, ry: f64, inch: f64, light: Light) {
    let d = layer.density;
    let (ox, oy) = layer.origin;
    let cx = (c[0] - ox) * d;
    let cy = (c[1] - oy) * d;
    // A hole narrower than a pixel is drawn half a pixel wide and correspondingly
    // fainter, so it removes its true area instead of a whole pixel.
    let (rxp, ryp) = (rx * d, ry * d);
    let (ex, ey) = (rxp.max(0.5), ryp.max(0.5));
    let depth = ((rxp * ryp) / (ex * ey)).min(1.0) as f32;
    if !(depth > 0.0) {
        return;
    }
    let wall = (0.004 * inch * d).max(0.8);
    let rim = 0.012 * inch * d;
    let reach = ex.max(ey) + rim + 2.0;
    let (w, h) = (layer.width as isize, layer.height as isize);
    let x0 = ((cx - reach).floor() as isize).max(0);
    let x1 = ((cx + reach).ceil() as isize).min(w - 1);
    let y0 = ((cy - reach).floor() as isize).max(0);
    let y1 = ((cy + reach).ceil() as isize).min(h - 1);
    let (ldx, ldy) = light.dir();
    for y in y0..=y1 {
        for x in x0..=x1 {
            let (px, py) = (x as f64 + 0.5 - cx, y as f64 + 0.5 - cy);
            let lx = px * dir.0 + py * dir.1;
            let ly = -px * dir.1 + py * dir.0;
            // Distance outside the ellipse, roughly in pixels.
            let q = ((lx / ex).powi(2) + (ly / ey).powi(2)).sqrt();
            let dist = (q - 1.0) * ex.min(ey);
            if dist > rim + 1.0 {
                continue;
            }
            let i = (y as usize * layer.width + x as usize) * 4;
            let pxl = &mut layer.data[i..i + 4];
            let a = pxl[3];
            if a <= 0.0 {
                continue;
            }
            let cover = 1.0 - depth * (1.0 - (dist + 0.5).clamp(0.0, 1.0) as f32);
            let len = (px * px + py * py).sqrt().max(1e-9);
            // The wall opposite the light is lit; the near wall is in shadow.
            let facing = -((px / len) as f32 * ldx + (py / len) as f32 * ldy);
            let wall_k = (1.0 - smoothstep(0.0, wall as f32, dist as f32)) * cover * depth;
            let rim_k = (1.0 - smoothstep(0.0, rim as f32, dist as f32)) * 0.04 * depth;
            let k = (1.0 - rim_k) * (1.0 + 0.3 * wall_k * facing);
            // Light acts on linear color.
            let inv = 1.0 / a;
            let c = lin([pxl[0] * inv, pxl[1] * inv, pxl[2] * inv]);
            let e = enc([c[0] * k, c[1] * k, c[2] * k]);
            let na = a * cover;
            pxl[0] = e[0] * na;
            pxl[1] = e[1] * na;
            pxl[2] = e[2] * na;
            pxl[3] = na;
        }
    }
}
