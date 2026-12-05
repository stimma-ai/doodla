//! Fixings drawn onto a page: tape strips, photo corners, a paper clip and a push pin,
//! each with its own shadow.

use crate::util::{LIGHT, Patch, cover, edit, fbm, mix3, over, paint, premul, rgb, seg_dist, smoothstep};
use doodla_core::noise::{Noise, octaves_for};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::{Color, Layer, Result, rng};

/// Tape styles.
pub const TAPE_STYLES: [&str; 3] = ["masking", "washi", "clear"];
/// Washi patterns.
pub const PATTERNS: [&str; 4] = ["plain", "stripes", "dots", "grid"];
/// Photo corner styles.
pub const CORNER_STYLES: [&str; 2] = ["paper", "clear"];

/// A document position in layer pixels.
fn pos(layer: &Layer, p: &Params, x: &str, y: &str) -> (f32, f32) {
    ((p.len(x) - layer.origin.0 * layer.density) as f32, (p.len(y) - layer.origin.1 * layer.density) as f32)
}

/// The tape op.
pub const TAPE: OpSpec = OpSpec {
    name: "tape",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Sticks a strip of tape onto the layer, centered at (x, y): masking (creped, cream), washi \
          (translucent printed paper) or clear (glossy). It has torn ends, a few wrinkles and a faint shadow, \
          and what is under it shows through. To tape a photo to the page in one call, use \
          `p.place_photo(photo, fix='tape')`.",
    params: &[
        ParamSpec::length("x", 0.0).required().geo(doodla_core::op::Geo::X).doc("Center x in document units."),
        ParamSpec::length("y", 0.0).required().geo(doodla_core::op::Geo::Y).doc("Center y in document units."),
        ParamSpec::length("length", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Length in document units. Default: 3.6 widths."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Width in document units. Default: real tape (masking 24mm, washi 15mm, clear 19mm)."),
        ParamSpec::angle("angle", 0.0)
            .geo(doodla_core::op::Geo::Angle)
            .doc("Rotation, clockwise, in radians or e.g. '-20deg'."),
        ParamSpec::choice("style", &TAPE_STYLES, "masking").doc("masking, washi or clear."),
        ParamSpec::color("color", "white").optional().doc("Tape color. Default depends on the style."),
        ParamSpec::choice("pattern", &PATTERNS, "plain").doc("Printed pattern: plain, stripes, dots or grid."),
        ParamSpec::seed("seed"),
    ],
    run: tape_op,
};

fn tape_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch_px = (ctx.inch * ctx.density) as f32;
    let layer = ctx.layer()?;
    let (cx, cy) = pos(layer, p, "x", "y");
    let style = p.s("style");
    let mm = inch_px / 25.4;
    let width = if p.is_set("width") {
        p.len("width") as f32
    } else {
        mm * match style {
            "washi" => 15.0,
            "clear" => 19.0,
            _ => 24.0,
        }
    };
    let width = width.max(1.0);
    let length = if p.is_set("length") { p.len("length") as f32 } else { 3.6 * width };
    let angle = p.angle("angle") as f32;
    let seed = p.seed("seed");
    let default = match style {
        "washi" => "#e79ea6",
        "clear" => "#ffffff",
        _ => "#e8dcb6",
    };
    let base =
        if p.is_set("color") { rgb(p.color("color")) } else { rgb(Color::parse(default).unwrap_or(Color::WHITE)) };
    let pattern = p.s("pattern").to_string();
    draw_tape(layer, cx, cy, length, width, angle, style, base, &pattern, seed)?;
    Ok(Value::None)
}

/// Draws one tape strip in layer pixels.
pub fn draw_tape(
    layer: &mut Layer,
    cx: f32,
    cy: f32,
    length: f32,
    width: f32,
    angle: f32,
    style: &str,
    base: [f32; 3],
    pattern: &str,
    seed: u64,
) -> Result<()> {
    let (ca, sa) = (angle.cos(), angle.sin());
    let (hl, hw) = (0.5 * length, 0.5 * width);
    let clear = style == "clear";
    let washi = style == "washi";
    let n_end = Noise::new(rng::hash1(seed, 51));
    let n_tex = Noise::new(rng::hash1(seed, 52));
    let n_fib = Noise::new(rng::hash1(seed, 53));
    let amp = if clear { 0.035 * width } else { 0.055 * width };
    let tooth = if clear { 0.07 * width } else { 0.05 * width };
    // A few creases across the tape.
    let mut r = rng::rng(seed, 0x7a9e);
    let n_creases = 1 + (length / width).floor().min(3.0) as usize;
    let creases: Vec<(f32, f32, f32, f32, f32)> = (0..n_creases)
        .map(|_| {
            let u0 = (r.f32() - 0.5) * 1.5 * hl;
            let tilt = (r.f32() - 0.5) * 0.9;
            let v0 = -hw + r.f32() * 0.4 * width;
            let v1 = hw - r.f32() * 0.4 * width;
            let s = (0.5 + 0.5 * r.f32()) * if r.f32() < 0.5 { -1.0 } else { 1.0 };
            (u0, tilt, v0, v1, s)
        })
        .collect();
    // Torn by hand, each end runs a little diagonal.
    let slant = [(r.f32() - 0.5) * 0.3, (r.f32() - 0.5) * 0.3];
    let end_off = move |v: f32, end: f32| -> f32 {
        if clear {
            // Cut on a dispenser's teeth: an even zigzag.
            let zig = 1.0 - (2.0 * ((v / tooth + end * 0.37).rem_euclid(1.0)) - 1.0).abs();
            return amp * zig;
        }
        // Torn paper: teeth of uneven size and spacing, a wandering line, and a fine
        // fibrous fringe.
        let e = end as f64 * 9.1;
        let warp = fbm(&n_end, (v / (0.2 * width)) as f64, e + 3.3, 2.0);
        let ph = v / tooth + end * 0.37 + 0.9 * warp;
        let zig = 1.0 - (2.0 * ph.rem_euclid(1.0) - 1.0).abs();
        let tooth_h = 0.55 + 0.45 * fbm(&n_end, (v / (1.3 * tooth)) as f64, e + 7.7, 1.0);
        let n = 0.5 + 0.5 * fbm(&n_end, (v / (0.12 * width)) as f64, e, 3.0);
        let fringe = fbm(&n_end, (v / (0.012 * width)) as f64, e + 1.9, 2.0);
        // Always inward, so the strip never grows past its length.
        let sl = slant[if end > 0.0 { 1 } else { 0 }];
        let tilt = sl.abs() * if sl > 0.0 { v + hw } else { hw - v };
        amp * (0.4 * zig * tooth_h + 1.0 * n + 0.18 * fringe) + tilt
    };
    // The ends cut in at most this far (plus the clear tape's frosted zone), so the
    // costly end profile is only evaluated near them; elsewhere the ends are farther
    // than any coverage or glint can see.
    let end_zone = amp * 1.6 + 0.15 * width + 0.14 * width + 3.0;
    let end_dist = move |u: f32, v: f32| -> f32 {
        if u.abs() < hl - end_zone {
            return hl - u.abs();
        }
        (hl - end_off(v, 1.0) - u).min(u + hl - end_off(v, -1.0))
    };
    let shape = move |x: f32, y: f32| -> (f32, f32, f32) {
        let (dx, dy) = (x - cx, y - cy);
        let u = dx * ca + dy * sa;
        let v = -dx * sa + dy * ca;
        let sd = (hw - v.abs()).min(end_dist(u, v));
        (sd, u, v)
    };
    let hx = hl * ca.abs() + hw * sa.abs() + 6.0;
    let hy = hl * sa.abs() + hw * ca.abs() + 6.0;
    let rect = [cx - hx, cy - hy, cx + hx, cy + hy];
    // Shadow: tape is thin, so its shadow is a tight halo below and right.
    let sig = if clear { 0.024 * width + 0.35 } else { 0.03 * width + 0.4 };
    let patch = Patch::within("tape", layer.width, layer.height, rect, 3.0 * sig + 0.04 * width + 4.0, |x, y| {
        cover(shape(x, y).0)
    })?;
    patch.blurred(sig).shade(
        layer,
        if clear { 0.015 * width } else { 0.012 * width },
        if clear { 0.038 * width } else { 0.03 * width },
        if clear { 0.16 } else { 0.22 },
        Color::BLACK,
    );
    let ink = {
        let l = 0.3 * base[0] + 0.59 * base[1] + 0.11 * base[2];
        if l > 0.62 { mix3(base, [0.15, 0.12, 0.12], 0.45) } else { mix3(base, [1.0, 1.0, 1.0], 0.75) }
    };
    let c_crepe_u = (0.012 * width).max(0.5) as f64;
    let c_tex = (0.05 * width).max(0.6) as f64;
    let o_tex = octaves_for(c_tex, 3.0);
    let c_fib = (0.02 * width).max(0.5) as f64;
    // Cellophane folds into broad, soft ridges; paper tape into tight creases.
    let crease_w = if clear { 0.075 } else { 0.032 };
    // Sign of +v axis facing the top-left light, for directional glossy rim on clear tape.
    let v_light = -sa * LIGHT[0] + ca * LIGHT[1];
    let u_light = ca * LIGHT[0] + sa * LIGHT[1];
    edit(layer, rect, |x, y, px| {
        let (sd, u, v) = shape(x, y);
        let cov = cover(sd);
        if cov <= 0.0 {
            return;
        }
        // Crease shading: a light side and a dark side.
        let mut crease = 0.0f32;
        for &(u0, tilt, v0, v1, s) in &creases {
            if v < v0 || v > v1 {
                continue;
            }
            let fade = smoothstep(v0, v0 + 0.15 * width, v) * smoothstep(v1, v1 - 0.15 * width, v);
            let d = (u - u0 - tilt * v) / (crease_w * width);
            crease += s * fade * d * (-d * d).exp() * 1.6;
        }
        if clear {
            // Clear cellophane tape: barely affects dark contrast, catches crisp specular bands,
            // directional bright/dark refractive edges, serrated end glints, and directional creases.
            let hv = v / hw;
            let hu = u / hl;
            // Gently angled diagonal glossy sweep along the tape surface.
            let sheen_u = hv + 0.22 * hu;
            let spec_main = 0.23 * (-((sheen_u + 0.34) / 0.14).powi(2)).exp();
            let spec_sharp = 0.22 * (-((sheen_u - 0.50) / 0.045).powi(2)).exp();
            let spec_fade = 0.65 + 0.35 * smoothstep(1.0, -0.7, hu * u_light.signum());
            let spec = (spec_main + spec_sharp) * spec_fade;

            // Long edges: bright specular catch on light-facing side, crisp dark refractive line opposite.
            let dv_edge = hw - v.abs();
            let on_long = smoothstep(2.2, 0.0, dv_edge);
            let side_facing = v.signum() * v_light;
            let rim_hi = on_long * (0.34 * side_facing.max(0.0) + 0.08);
            let rim_lo = on_long * (0.14 * (-side_facing).max(0.0));

            // Serrated torn ends catch crisp specular light on the cut teeth + faint frosted scatter.
            let end_dist = end_dist(u, v);
            let end_rim = smoothstep(2.4, 0.0, end_dist);
            let end_frost = smoothstep(0.14 * width, 0.0, end_dist) * 0.08;
            let end_glint = 0.32 * end_rim + end_frost;

            // Directional crease: bright highlight on light-facing ridge, faint shadow trough opposite.
            let crease_hi = crease.max(0.0) * 0.26;
            let crease_lo = (-crease).max(0.0) * 0.14;

            // Subtle refractive darkening + cool translucent tint so the strip reads even on white paper.
            let body_darken = 1.0 - (0.045 + rim_lo + crease_lo) * cov;
            let add_spec = ((spec + rim_hi + end_glint + crease_hi) * cov).clamp(0.0, 0.72);
            let body_tint = 0.032 * cov;
            let dst_a = px[3];
            for c in 0..3 {
                let base_under = px[c] * body_darken;
                // Screen-like specular highlight so whites do not blow out and darks catch clean sheen.
                let hi = add_spec * (dst_a.max(cov) - base_under * 0.75).max(0.0);
                px[c] = (base_under + base[c] * body_tint * dst_a.max(cov) + hi).min(1.0);
            }
            px[3] = (dst_a + (1.0 - dst_a) * (0.12 + 0.45 * (rim_hi + end_glint + spec)).min(0.65) * cov).min(1.0);
            // Highlights are light the tape reflects: they must stay valid premultiplied
            // color (no channel above alpha) or they clip when the layer is exported.
            px[3] = px[3].max(px[0]).max(px[1]).max(px[2]).min(1.0);
            return;
        }
        let tex = if washi {
            // Texture lives on the tape (its own u, v), so it moves and turns with it.
            let f = fbm(&n_fib, (u as f64) / c_fib, (v as f64) / c_fib * 0.6, 2.0);
            1.0 + 0.05 * fbm(&n_tex, u as f64 / c_tex, v as f64 / c_tex, o_tex) + 0.04 * f
        } else {
            // Crepe: fine ridges across the width of the tape.
            let n = fbm(&n_tex, u as f64 / c_crepe_u, v as f64 / (0.4 * width as f64), 2.0);
            1.0 + 0.07 * n + 0.03 * fbm(&n_fib, u as f64 / c_tex, v as f64 / c_tex, o_tex)
        };
        let mut col = base;
        if washi && pattern != "plain" {
            let s = width;
            let on = match pattern {
                "stripes" => {
                    let t = ((u + v) / (0.28 * s)).rem_euclid(1.0);
                    smoothstep(0.02, 0.0, (t - 0.25).abs() - 0.12)
                }
                "dots" => {
                    let gx = u / (0.3 * s);
                    let row = (v / (0.26 * s)).round();
                    let gx = gx + 0.5 * row.rem_euclid(2.0);
                    let du = (gx - gx.round()) * 0.3 * s;
                    let dv = v - row * 0.26 * s;
                    cover(0.07 * s - du.hypot(dv))
                }
                _ => {
                    let a = ((u / (0.2 * s)).rem_euclid(1.0) - 0.5).abs();
                    let b = ((v / (0.2 * s)).rem_euclid(1.0) - 0.5).abs();
                    cover(0.025 * s - (0.5 - a.max(b)) * 0.2 * s)
                }
            };
            col = mix3(col, ink, on * 0.9);
        }
        let k = tex * (1.0 + 0.12 * crease);
        let alpha = if washi { 0.72 } else { 0.86 } * cov;
        over(px, premul([col[0] * k, col[1] * k, col[2] * k], alpha));
    });
    Ok(())
}

/// The photo corners op.
pub const PHOTO_CORNERS: OpSpec = OpSpec {
    name: "photo_corners",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Draws four mounting corners holding a photo whose top-left corner is at (x, y), with the given size \
          and rotation about its center (match what you passed to paste()). Paper or clear, with shadows.",
    params: &[
        ParamSpec::length("x", 0.0)
            .required()
            .geo(doodla_core::op::Geo::X)
            .doc("Photo left edge in document units (before rotation)."),
        ParamSpec::length("y", 0.0)
            .required()
            .geo(doodla_core::op::Geo::Y)
            .doc("Photo top edge in document units (before rotation)."),
        ParamSpec::length("width", 0.0).required().range(0.0, 1.0e6).doc("Photo width in document units."),
        ParamSpec::length("height", 0.0).required().range(0.0, 1.0e6).doc("Photo height in document units."),
        ParamSpec::angle("angle", 0.0)
            .geo(doodla_core::op::Geo::Angle)
            .doc("Photo rotation about its center, clockwise."),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Leg length of each corner. Default: 16% of the photo's shorter side."),
        ParamSpec::color("color", "#1d1b1a").doc("Corner color."),
        ParamSpec::choice("style", &CORNER_STYLES, "paper").doc("paper or clear."),
    ],
    run: photo_corners_op,
};

fn photo_corners_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let layer = ctx.layer()?;
    let (x0, y0) = pos(layer, p, "x", "y");
    let (w, h) = (p.len("width") as f32, p.len("height") as f32);
    let size = if p.is_set("size") { p.len("size") as f32 } else { 0.16 * w.min(h) };
    if !(size > 1e-3) {
        // A corner with no legs draws nothing (and its zero-area triangle would divide by zero).
        return Ok(Value::None);
    }
    let angle = p.angle("angle") as f32;
    let col = rgb(p.color("color"));
    let clear = p.s("style") == "clear";
    let (cx, cy) = (x0 + w / 2.0, y0 + h / 2.0);
    let (ca, sa) = (angle.cos(), angle.sin());
    let m = 0.07 * size;
    // Each corner in photo-local coordinates: (corner x, corner y, inward x sign, inward y sign).
    let corners = [
        (-w / 2.0, -h / 2.0, 1.0f32, 1.0f32),
        (w / 2.0, -h / 2.0, -1.0, 1.0),
        (w / 2.0, h / 2.0, -1.0, -1.0),
        (-w / 2.0, h / 2.0, 1.0, -1.0),
    ];
    for &(lx, ly, ix, iy) in &corners {
        let wx = cx + lx * ca - ly * sa;
        let wy = cy + lx * sa + ly * ca;
        let tri = move |x: f32, y: f32| -> (f32, f32, f32) {
            let (dx, dy) = (x - wx, y - wy);
            let a = (dx * ca + dy * sa) * ix;
            let b = (-dx * sa + dy * ca) * iy;
            let sd = (a + m).min(b + m).min((size - m - a - b) * std::f32::consts::FRAC_1_SQRT_2);
            (sd, a, b)
        };
        let rect = [wx - size - 4.0, wy - size - 4.0, wx + size + 4.0, wy + size + 4.0];
        let sig = 0.035 * size + 0.4;
        let patch =
            Patch::within("photo_corners", layer.width, layer.height, rect, 3.0 * sig + 0.07 * size + 4.0, |x, y| {
                cover(tri(x, y).0)
            })?;
        patch.blurred(sig).shade(layer, 0.03 * size, 0.06 * size, if clear { 0.15 } else { 0.4 }, Color::BLACK);
        paint(layer, rect, |x, y| {
            let (sd, a, b) = tri(x, y);
            let c = cover(sd);
            if c <= 0.0 {
                return [0.0; 4];
            }
            // The paper bulges where it wraps over the photo's edges; the cut edge catches light.
            let ridge = 0.08 * ((-(a / (0.05 * size)).powi(2)).exp() + (-(b / (0.05 * size)).powi(2)).exp());
            let hyp = (size - m - a - b) * std::f32::consts::FRAC_1_SQRT_2;
            let edge = smoothstep(0.05 * size + 1.0, 0.0, hyp);
            if clear {
                let k = 0.12 + 0.35 * edge + ridge;
                premul([1.0, 1.0, 1.0], (k * c).min(1.0))
            } else {
                let grad = 1.0 + 0.06 * ((a + b) / size - 0.5);
                let k = grad + ridge + 0.22 * edge;
                premul([col[0] * k + 0.03 * edge, col[1] * k + 0.03 * edge, col[2] * k + 0.03 * edge], c)
            }
        });
    }
    Ok(Value::None)
}

/// The paper clip op.
pub const PAPER_CLIP: OpSpec = OpSpec {
    name: "paper_clip",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Draws a wire paper clip centered at (x, y), shaded like metal (or plastic-coated in any color), with \
          a tight shadow. Rotate it so it grips the edge of a photo.",
    params: &[
        ParamSpec::length("x", 0.0).required().geo(doodla_core::op::Geo::X).doc("Center x in document units."),
        ParamSpec::length("y", 0.0).required().geo(doodla_core::op::Geo::Y).doc("Center y in document units."),
        ParamSpec::angle("angle", 0.0)
            .geo(doodla_core::op::Geo::Angle)
            .doc("Rotation of the clip's long axis, clockwise from +x."),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .doc("Length of the clip. Default: a real clip, 33mm."),
        ParamSpec::color("color", "#c9ccd2")
            .doc("Wire color: silver by default; try gold or any bright plastic color."),
    ],
    run: paper_clip_op,
};

enum Prim {
    Seg([f32; 2], [f32; 2]),
    /// Center, radius, and which side of the center it covers (+1 right, -1 left).
    Arc([f32; 2], f32, f32),
}

fn paper_clip_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch_px = (ctx.inch * ctx.density) as f32;
    let layer = ctx.layer()?;
    let (cx, cy) = pos(layer, p, "x", "y");
    let len = if p.is_set("size") { p.len("size") as f32 } else { 33.0 * inch_px / 25.4 };
    let angle = p.angle("angle") as f32;
    let base = rgb(p.color("color"));
    let wd = len / 3.6;
    let rw = 0.064 * wd;
    let s = |u: f32, v: f32| [(u - 1.8) * wd, v * wd];
    let prims = [
        Prim::Seg(s(1.08, -0.5), s(3.1, -0.5)),
        Prim::Arc(s(3.1, 0.0), 0.5 * wd, 1.0),
        Prim::Seg(s(3.1, 0.5), s(0.38, 0.5)),
        Prim::Arc(s(0.38, 0.12), 0.38 * wd, -1.0),
        Prim::Seg(s(0.38, -0.26), s(2.85, -0.26)),
        Prim::Arc(s(2.85, 0.0), 0.26 * wd, 1.0),
        Prim::Seg(s(2.85, 0.26), s(1.5, 0.26)),
    ];
    let (ca, sa) = (angle.cos(), angle.sin());
    // Distance to the wire's center line and the direction from it, in local coordinates.
    let nearest = move |x: f32, y: f32| -> (f32, f32, f32) {
        let (dx, dy) = (x - cx, y - cy);
        let (u, v) = (dx * ca + dy * sa, -dx * sa + dy * ca);
        let mut best = (f32::MAX, 0.0, 0.0);
        for pr in &prims {
            let (d, qx, qy) = match *pr {
                Prim::Seg(a, b) => {
                    let (d, t) = seg_dist(u, v, a[0], a[1], b[0], b[1]);
                    (d, a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t)
                }
                Prim::Arc(c, r, side) => {
                    let (ex, ey) = (u - c[0], v - c[1]);
                    if ex * side >= 0.0 {
                        let l = ex.hypot(ey).max(1e-6);
                        ((l - r).abs(), c[0] + ex / l * r, c[1] + ey / l * r)
                    } else {
                        let top = (c[0], c[1] - r);
                        let bot = (c[0], c[1] + r);
                        let dt = (u - top.0).hypot(v - top.1);
                        let db = (u - bot.0).hypot(v - bot.1);
                        if dt < db { (dt, top.0, top.1) } else { (db, bot.0, bot.1) }
                    }
                }
            };
            if d < best.0 {
                best = (d, u - qx, v - qy);
            }
        }
        best
    };
    let hl = 0.5 * len + rw + 4.0;
    let hw = 0.56 * wd + rw + 4.0;
    let hx = hl * ca.abs() + hw * sa.abs() + 0.12 * wd;
    let hy = hl * sa.abs() + hw * ca.abs() + 0.16 * wd;
    let rect = [cx - hx, cy - hy, cx + hx, cy + hy];
    let patch = Patch::within("paper_clip", layer.width, layer.height, rect, 0.4 * wd + 4.0, |x, y| {
        cover(rw - nearest(x, y).0)
    })?;
    // Two-layer shadow: a tight dark contact shadow grounding the wire + a softer lifted shadow.
    patch.blurred(0.018 * wd + 0.35).shade(layer, 0.032 * wd, 0.062 * wd, 0.62, Color::BLACK);
    patch.blurred(0.055 * wd + 0.55).shade(layer, 0.085 * wd, 0.145 * wd, 0.38, Color::BLACK);
    let l3 = {
        let (lx, ly, lz) = (LIGHT[0], LIGHT[1], 1.05f32);
        let n = (lx * lx + ly * ly + lz * lz).sqrt();
        [lx / n, ly / n, lz / n]
    };
    let h3 = {
        let (hx_, hy_, hz_) = (l3[0], l3[1], l3[2] + 1.0);
        let n = (hx_ * hx_ + hy_ * hy_ + hz_ * hz_).sqrt();
        [hx_ / n, hy_ / n, hz_ / n]
    };
    // Low-saturation or bright-gold wire reads as polished metal; vivid colors read as glossy plastic coating.
    let cmax = base[0].max(base[1]).max(base[2]);
    let cmin = base[0].min(base[1]).min(base[2]);
    let sat = if cmax > 1e-4 { (cmax - cmin) / cmax } else { 0.0 };
    let metal = if sat < 0.25 {
        1.0
    } else if base[0] > 0.6 && base[1] > 0.45 && base[2] < 0.4 {
        0.85
    } else {
        0.25
    };
    paint(layer, rect, |x, y| {
        let (d, du, dv) = nearest(x, y);
        let c = cover(rw - d);
        if c <= 0.0 {
            return [0.0; 4];
        }
        let s = (d / rw).min(1.0);
        let l = d.max(1e-6);
        // Cylindrical wire normal in page coordinates.
        let (nx, ny) = ((du * ca - dv * sa) / l * s, (du * sa + dv * ca) / l * s);
        let nz = (1.0 - s * s).max(0.0).sqrt();
        let ndl = nx * l3[0] + ny * l3[1] + nz * l3[2];
        let ndh = (nx * h3[0] + ny * h3[1] + nz * h3[2]).max(0.0);
        // Reflection vector for view (0, 0, 1).
        let (rx, ry) = (2.0 * nz * nx, 2.0 * nz * ny);
        let r_light = rx * LIGHT[0] + ry * LIGHT[1];
        // Chrome environment bands: bright sky gleam, deep dark horizon band, warm paper bounce on far rim.
        let env_sky = 0.65 * smoothstep(-0.05, 0.75, r_light);
        let env_dark = 0.58 * (-((r_light + 0.28) / 0.22).powi(2)).exp();
        let env_bounce = 0.34 * smoothstep(0.35, 0.92, s) * smoothstep(-0.15, -0.75, r_light);
        let env = (0.38 + env_sky - env_dark + env_bounce).max(0.14);
        // Crisp cylindrical specular ribbon + broader metallic sheen.
        let spec_sharp = ndh.powi(54);
        let spec_broad = ndh.powi(12);
        let rim_dark = 1.0 - 0.22 * smoothstep(0.72, 1.0, s);
        let diffuse = 0.28 + 0.72 * ndl.max(0.0);
        let k = (diffuse * (1.0 - metal * 0.65) + env * (metal * 0.95 + 0.15)) * rim_dark;
        let sp_tinted = 0.55 * metal * spec_broad;
        let sp_white = (0.85 + 0.35 * metal) * spec_sharp + 0.18 * (1.0 - metal) * spec_broad;
        let col = [
            (base[0] * (k + sp_tinted) + sp_white).clamp(0.0, 1.0),
            (base[1] * (k + sp_tinted) + sp_white).clamp(0.0, 1.0),
            (base[2] * (k + sp_tinted) + sp_white).clamp(0.0, 1.0),
        ];
        premul(col, c)
    });
    Ok(Value::None)
}

/// The push pin op.
pub const PUSH_PIN: OpSpec = OpSpec {
    name: "push_pin",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Draws a glossy plastic push pin stuck in at (x, y), seen from above, with the long shadow of its head \
          and needle.",
    params: &[
        ParamSpec::length("x", 0.0)
            .required()
            .geo(doodla_core::op::Geo::X)
            .doc("Where the pin goes in, x, in document units."),
        ParamSpec::length("y", 0.0)
            .required()
            .geo(doodla_core::op::Geo::Y)
            .doc("Where the pin goes in, y, in document units."),
        ParamSpec::length("size", 0.0).optional().range(0.0, 1.0e5).doc("Head diameter. Default: a real pin, 11mm."),
        ParamSpec::color("color", "#d62828").doc("Plastic color."),
    ],
    run: push_pin_op,
};

fn push_pin_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch_px = (ctx.inch * ctx.density) as f32;
    let layer = ctx.layer()?;
    let (cx, cy) = pos(layer, p, "x", "y");
    let size = if p.is_set("size") { p.len("size") as f32 } else { 11.0 * inch_px / 25.4 };
    let rr = 0.5 * size;
    let base = rgb(p.color("color"));
    // The head stands off the page on its needle, so its shadow lands down and right.
    let off = [0.65 * rr, 1.05 * rr];
    let ext = 2.5 * rr;
    let rect = [cx - ext, cy - ext, cx + ext + off[0], cy + ext + off[1]];
    let (lw, lh) = (layer.width, layer.height);
    let reach = 1.2 * rr + 4.0;
    let needle = Patch::within("push_pin", lw, lh, rect, reach, |x, y| {
        cover(0.06 * rr - seg_dist(x, y, cx, cy, cx + off[0], cy + off[1]).0)
    })?;
    needle.blurred(0.05 * rr + 0.4).shade(layer, 0.0, 0.0, 0.45, Color::BLACK);
    let head = Patch::within("push_pin", lw, lh, rect, reach + 1.2 * off[1], |x, y| {
        cover(0.92 * rr - (x - cx).hypot(y - cy))
    })?;
    head.blurred(0.3 * rr).shade(layer, 1.1 * off[0], 1.1 * off[1], 0.42, Color::BLACK);
    head.blurred(0.08 * rr + 0.4).shade(layer, 0.25 * off[0], 0.25 * off[1], 0.25, Color::BLACK);
    let l3 = {
        let (lx, ly, lz) = (LIGHT[0], LIGHT[1], 1.2f32);
        let n = (lx * lx + ly * ly + lz * lz).sqrt();
        [lx / n, ly / n, lz / n]
    };
    let shade = move |nx: f32, ny: f32, nz: f32, gloss: f32| -> [f32; 3] {
        let ndl = (nx * l3[0] + ny * l3[1] + nz * l3[2]).max(0.0);
        let rz = 2.0 * (nx * l3[0] + ny * l3[1] + nz * l3[2]) * nz - l3[2];
        let spec = gloss * rz.max(0.0).powi(40);
        let k = 0.35 + 0.75 * ndl;
        [base[0] * k + spec, base[1] * k + spec, base[2] * k + spec]
    };
    // Grip leans toward the viewer, so its far side shows as a short cylinder.
    let tilt = [-0.16 * rr, -0.3 * rr];
    let top = [cx + tilt[0], cy + tilt[1]];
    let gr = 0.52 * rr;
    paint(layer, rect, |x, y| {
        let mut out = [0.0f32; 4];
        // Flange: a shallow dome.
        let d = (x - cx).hypot(y - cy);
        let cf = cover(rr - d);
        if cf > 0.0 {
            let t = (d / rr).min(1.0);
            let (nx, ny) = ((x - cx) / rr * 0.75, (y - cy) / rr * 0.75);
            let nz = (1.0 - (0.75 * t).powi(2)).max(0.0).sqrt();
            let mut c = shade(nx, ny, nz, 0.9);
            let rim = 1.0 - 0.25 * smoothstep(0.8, 1.0, t);
            c = [c[0] * rim, c[1] * rim, c[2] * rim];
            over(&mut out, premul(c, cf));
        }
        // Grip side.
        let (ds, ts) = seg_dist(x, y, cx, cy, top[0], top[1]);
        let cs = cover(gr - ds);
        if cs > 0.0 {
            let (ax, ay) = (x - (cx + tilt[0] * ts), y - (cy + tilt[1] * ts));
            let al = ax.hypot(ay).max(1e-6);
            let c = shade(ax / al * 0.9, ay / al * 0.9, 0.3, 0.6);
            let k = 0.85;
            over(&mut out, premul([c[0] * k, c[1] * k, c[2] * k], cs));
        }
        // Grip top: a gently domed cap.
        let dt = (x - top[0]).hypot(y - top[1]);
        let ct = cover(gr - dt);
        if ct > 0.0 {
            let t = (dt / gr).min(1.0);
            let (nx, ny) = ((x - top[0]) / gr * 0.55, (y - top[1]) / gr * 0.55);
            let nz = (1.0 - (0.55 * t).powi(2)).max(0.0).sqrt();
            let mut c = shade(nx, ny, nz, 1.2);
            let rim = 1.0 - 0.18 * smoothstep(0.75, 1.0, t);
            c = [c[0] * rim, c[1] * rim, c[2] * rim];
            over(&mut out, premul(c, ct));
        }
        out
    });
    Ok(Value::None)
}
