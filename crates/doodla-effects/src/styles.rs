//! Layer styles: effects driven by a layer's alpha, the finishing touches that make
//! type and shapes look designed. Each style changes the layer in place, combining
//! the effect with the layer the way it would sit in a real design (shadows and outer
//! glows beneath, inner effects clipped to the shape, outlines around it). With
//! `effect_only=True` the layer is replaced by the effect alone on transparency.
//!
//! Styles stack by chaining: `layer.bevel().outline(3).drop_shadow()`. Each one
//! reads the alpha the layer has at that point.

use crate::sdf::{Sdf, cover};
use crate::util::{alpha_of, smoothstep, unpremul};
use crate::warp::{Edges, Sampler};
use doodla_core::blend::composite_pixel;
use doodla_core::blur::{self, Edge};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Registry, Value, to_color};
use doodla_core::{BlendMode, Color, Error, Layer, Result, color, par, rng};

/// Adds the layer-style ops.
pub fn register(reg: &mut Registry) {
    for op in [
        DROP_SHADOW,
        INNER_SHADOW,
        OUTER_GLOW,
        INNER_GLOW,
        OUTLINE,
        BEVEL,
        COLOR_OVERLAY,
        GRADIENT_OVERLAY,
        PATTERN_OVERLAY,
        LONG_SHADOW,
        NEON,
    ] {
        reg.add(op);
    }
}

const EFFECT_ONLY: ParamSpec = ParamSpec::bool("effect_only", false)
    .doc("Return only the effect, on a transparent layer, instead of combining it with the layer.");
const OPACITY: ParamSpec =
    ParamSpec::float("opacity", 1.0).range(0.0, 1.0).sweep(0.0, 1.0).doc("Opacity of the effect.");

const fn blend(default: &'static str) -> ParamSpec {
    ParamSpec::choice("blend", &BlendMode::NAMES, default).doc("How the effect mixes with the layer's own colors.")
}

// ---------------------------------------------------------------------------
// Helpers

fn blur1(v: &mut [f32], w: usize, h: usize, sigma: f32) {
    if sigma > 0.0 {
        blur::gaussian_planes::<1>(v, w, h, sigma, sigma, Edge::Extend);
    }
}

/// `a` moved by `(dx, dy)` pixels, bilinear; `outside` beyond the edges.
fn shifted(a: &[f32], w: usize, h: usize, dx: f32, dy: f32, outside: f32) -> Vec<f32> {
    if dx == 0.0 && dy == 0.0 {
        return a.to_vec();
    }
    let at = |i: isize, j: isize| -> f32 {
        if i < 0 || j < 0 || i >= w as isize || j >= h as isize { outside } else { a[j as usize * w + i as usize] }
    };
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let gy = y as f32 - dy;
        let j = gy.floor();
        let ty = gy - j;
        for (x, o) in row.iter_mut().enumerate() {
            let gx = x as f32 - dx;
            let i = gx.floor();
            let tx = gx - i;
            let (i, j) = (i as isize, j as isize);
            let top = at(i, j) + (at(i + 1, j) - at(i, j)) * tx;
            let bot = at(i, j + 1) + (at(i + 1, j + 1) - at(i, j + 1)) * tx;
            *o = top + (bot - top) * ty;
        }
    });
    out
}

/// Puts an effect of strength `e` and color `c` beneath the layer (or alone).
fn under(layer: &mut Layer, e: &[f32], c: Color, effect_only: bool) {
    let cp = c.premultiplied();
    let stride = layer.width * 4;
    par::rows_mut(&mut layer.data, stride, |y, row| {
        let w = row.len() / 4;
        for x in 0..w {
            let k = e[y * w + x].clamp(0.0, 1.0);
            let px = &mut row[x * 4..x * 4 + 4];
            if effect_only {
                for ch in 0..4 {
                    px[ch] = cp[ch] * k;
                }
            } else {
                let t = 1.0 - px[3];
                for ch in 0..4 {
                    px[ch] += cp[ch] * k * t;
                }
            }
        }
    });
}

/// Puts a premultiplied effect layer beneath the layer (or replaces it).
fn under_rgba(layer: &mut Layer, eff: &[f32], effect_only: bool) {
    let w = layer.width;
    par::rows_zip_mut(&mut layer.data, w * 4, eff, w * 4, |_, row, er| {
        for (px, ep) in row.chunks_exact_mut(4).zip(er.chunks_exact(4)) {
            if effect_only {
                px.copy_from_slice(ep);
            } else {
                let t = 1.0 - px[3];
                for ch in 0..4 {
                    px[ch] += ep[ch] * t;
                }
            }
        }
    });
}

/// Paints inside the shape: `f(x, y)` gives a straight color and a strength for each
/// pixel; the result is blended with `mode` and clipped to the layer's alpha. With
/// `effect_only`, the layer becomes the effect's color at strength times alpha.
fn atop(layer: &mut Layer, mode: BlendMode, effect_only: bool, f: impl Fn(usize, usize) -> ([f32; 3], f32) + Sync) {
    let w = layer.width;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let px = &mut row[x * 4..x * 4 + 4];
            let ba = px[3];
            let (cs, e) = f(x, y);
            let e = e.clamp(0.0, 1.0);
            if effect_only {
                let a = e * ba;
                px.copy_from_slice(&[cs[0] * a, cs[1] * a, cs[2] * a, a]);
                continue;
            }
            if ba <= 0.0 || e <= 0.0 {
                continue;
            }
            let cb = unpremul(px);
            let mut tmp = [cb[0], cb[1], cb[2], 1.0];
            composite_pixel(mode, &mut tmp, &[cs[0] * e, cs[1] * e, cs[2] * e, e], 1.0);
            px[0] = tmp[0] * ba;
            px[1] = tmp[1] * ba;
            px[2] = tmp[2] * ba;
        }
    });
}

fn rgb(c: Color) -> [f32; 3] {
    [c.r, c.g, c.b]
}

fn mode(p: &Params) -> BlendMode {
    BlendMode::parse(p.s("blend")).unwrap_or(BlendMode::Normal)
}

/// The alpha grown by `r` pixels (shrunk when negative), antialiased.
fn grown(a: &[f32], w: usize, h: usize, r: f32) -> Vec<f32> {
    if r == 0.0 {
        return a.to_vec();
    }
    let f = Sdf::new(a, w, h, r.abs() + 2.0);
    if r > 0.0 {
        f.d.iter().zip(a).map(|(&d, &al)| cover(d, r).max(al)).collect()
    } else {
        f.d.iter().zip(a).map(|(&d, &al)| cover(d, r).min(al)).collect()
    }
}

// ---------------------------------------------------------------------------
// Shadows and glows

/// Drop shadow.
pub const DROP_SHADOW: OpSpec = OpSpec {
    name: "drop_shadow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "A soft shadow of the layer's shape cast beneath it, offset by (dx, dy).",
    params: &[
        ParamSpec::length("dx", 6.0)
            .range(-1e6, 1e6)
            .sweep(-30.0, 30.0)
            .doc("Shadow offset to the right, in document units."),
        ParamSpec::length("dy", 8.0).range(-1e6, 1e6).sweep(-30.0, 30.0).doc("Shadow offset down, in document units."),
        ParamSpec::length("blur", 8.0)
            .range(0.0, 1e6)
            .sweep(0.0, 40.0)
            .doc("Softness (Gaussian deviation), in document units."),
        ParamSpec::length("spread", 0.0)
            .range(0.0, 1e6)
            .sweep(0.0, 20.0)
            .doc("Grows the shape before blurring, in document units."),
        ParamSpec::color("color", "black").doc("Shadow color."),
        ParamSpec::float("opacity", 0.6).range(0.0, 1.0).sweep(0.0, 1.0).doc("Opacity of the shadow."),
        EFFECT_ONLY,
    ],
    run: drop_shadow,
};

fn drop_shadow(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (dx, dy) = (p.len("dx") as f32, p.len("dy") as f32);
    let sigma = p.len("blur") as f32;
    let spread = p.len("spread") as f32;
    let c = p.color("color");
    let op = p.f("opacity") as f32;
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let a = grown(&alpha_of(layer), w, h, spread);
    let mut s = shifted(&a, w, h, dx, dy, 0.0);
    blur1(&mut s, w, h, sigma);
    s.iter_mut().for_each(|v| *v *= op);
    under(layer, &s, c, eo);
    Ok(Value::None)
}

/// Inner shadow.
pub const INNER_SHADOW: OpSpec = OpSpec {
    name: "inner_shadow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "A shadow inside the shape along the edges facing away from the offset, so the shape looks cut into the surface.",
    params: &[
        ParamSpec::length("dx", 4.0).range(-1e6, 1e6).sweep(-20.0, 20.0).doc("Offset to the right, in document units."),
        ParamSpec::length("dy", 5.0).range(-1e6, 1e6).sweep(-20.0, 20.0).doc("Offset down, in document units."),
        ParamSpec::length("blur", 6.0).range(0.0, 1e6).sweep(0.0, 30.0).doc("Softness, in document units."),
        ParamSpec::length("choke", 0.0)
            .range(0.0, 1e6)
            .sweep(0.0, 10.0)
            .doc("Thickens the shadow's edge before blurring, in document units."),
        ParamSpec::color("color", "black").doc("Shadow color."),
        ParamSpec::float("opacity", 0.7).range(0.0, 1.0).sweep(0.0, 1.0).doc("Opacity of the shadow."),
        blend("multiply"),
        EFFECT_ONLY,
    ],
    run: inner_shadow,
};

fn inner_shadow(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (dx, dy) = (p.len("dx") as f32, p.len("dy") as f32);
    let sigma = p.len("blur") as f32;
    let choke = p.len("choke") as f32;
    let c = rgb(p.color("color"));
    let op = p.f("opacity") as f32 * p.color("color").a;
    let m = mode(p);
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let a = grown(&alpha_of(layer), w, h, -choke);
    let inv: Vec<f32> = a.iter().map(|v| 1.0 - v).collect();
    let mut s = shifted(&inv, w, h, dx, dy, 1.0);
    blur1(&mut s, w, h, sigma);
    atop(layer, m, eo, |x, y| (c, s[y * w + x] * op));
    Ok(Value::None)
}

/// Outer glow.
pub const OUTER_GLOW: OpSpec = OpSpec {
    name: "outer_glow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Light radiating outward from the shape's edges, beneath it.",
    params: &[
        ParamSpec::length("radius", 14.0)
            .range(0.0, 1e6)
            .sweep(2.0, 60.0)
            .doc("How far the glow reaches, in document units."),
        ParamSpec::length("spread", 0.0)
            .range(0.0, 1e6)
            .sweep(0.0, 20.0)
            .doc("Grows the shape before the glow fades, in document units."),
        ParamSpec::color("color", "#ffd76a").doc("Glow color."),
        ParamSpec::float("opacity", 0.9).range(0.0, 1.0).sweep(0.0, 1.0).doc("Opacity of the glow."),
        EFFECT_ONLY,
    ],
    run: outer_glow,
};

/// A two-scale blur of a coverage map, scaled so a straight edge glows at full
/// strength right next to it: a bright rim with a long soft tail.
fn glow_map(a: &[f32], w: usize, h: usize, r: f32) -> Vec<f32> {
    let mut near = a.to_vec();
    let mut far = a.to_vec();
    blur1(&mut near, w, h, r * 0.25);
    blur1(&mut far, w, h, r * 0.6);
    near.iter().zip(&far).map(|(n, f)| (1.25 * n + 0.9 * f).min(1.0)).collect()
}

fn outer_glow(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let r = p.len("radius") as f32;
    let spread = p.len("spread") as f32;
    let c = p.color("color");
    let op = p.f("opacity") as f32;
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let a = grown(&alpha_of(layer), w, h, spread);
    let mut g = glow_map(&a, w, h, r);
    g.iter_mut().for_each(|v| *v *= op);
    under(layer, &g, c, eo);
    Ok(Value::None)
}

/// Inner glow.
pub const INNER_GLOW: OpSpec = OpSpec {
    name: "inner_glow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Light glowing inward from the shape's edges (or outward from its center), clipped to the shape.",
    params: &[
        ParamSpec::length("radius", 10.0)
            .range(0.0, 1e6)
            .sweep(2.0, 40.0)
            .doc("How far the glow reaches, in document units."),
        ParamSpec::length("choke", 0.0)
            .range(0.0, 1e6)
            .sweep(0.0, 10.0)
            .doc("Thickens the glow's edge before it fades, in document units."),
        ParamSpec::choice("source", &["edge", "center"], "edge")
            .doc("Glow from the edges inward, or from the center outward."),
        ParamSpec::color("color", "#fff3c4").doc("Glow color."),
        ParamSpec::float("opacity", 0.8).range(0.0, 1.0).sweep(0.0, 1.0).doc("Opacity of the glow."),
        blend("screen"),
        EFFECT_ONLY,
    ],
    run: inner_glow,
};

fn inner_glow(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let r = p.len("radius") as f32;
    let choke = p.len("choke") as f32;
    let center = p.s("source") == "center";
    let c = rgb(p.color("color"));
    let op = p.f("opacity") as f32 * p.color("color").a;
    let m = mode(p);
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let a = grown(&alpha_of(layer), w, h, -choke);
    let inv: Vec<f32> = a.iter().map(|v| 1.0 - v).collect();
    let g = glow_map(&inv, w, h, r);
    atop(layer, m, eo, |x, y| {
        let v = g[y * w + x];
        (c, if center { 1.0 - v } else { v } * op)
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Outline

/// Outline (stroke) around the shape.
pub const OUTLINE: OpSpec = OpSpec {
    name: "outline",
    family: "effects",
    kind: OpKind::Filter,
    doc: "A crisp outline around the layer's shape at any width, outside, inside or centered on the edge, with round or sharp corners.",
    params: &[
        ParamSpec::length("width", 4.0).range(0.0, 1e6).sweep(1.0, 30.0).doc("Outline width, in document units."),
        ParamSpec::color("color", "black").doc("Outline color."),
        ParamSpec::choice("position", &["outside", "inside", "center"], "outside")
            .doc("Where the outline sits relative to the edge."),
        ParamSpec::choice("corners", &["round", "sharp"], "round").doc("round, or sharp (mitered) at convex corners."),
        OPACITY,
        EFFECT_ONLY,
    ],
    run: outline,
};

fn outline(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let wd = p.len("width") as f32;
    let c = p.color("color");
    let pos = p.s("position").to_string();
    let sharp = p.s("corners") == "sharp";
    let op = p.f("opacity") as f32;
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let a = alpha_of(layer);
    let f = Sdf::new(&a, w, h, wd + 2.0);
    let d = if sharp { f.sharp(2.0) } else { f.d };
    let (hi, lo) = match pos.as_str() {
        "inside" => (0.0, -wd),
        "center" => (wd / 2.0, -wd / 2.0),
        _ => (wd, 0.0),
    };
    // Outer part: the shape grown to `hi`, beneath the layer (seamless at the edge).
    let outer: Vec<f32> =
        d.iter().zip(&a).map(|(&dd, &al)| if hi > 0.0 { cover(dd, hi).max(al) } else { al }).collect();
    let inner_band: Vec<f32> = d.iter().map(|&dd| if lo < 0.0 { 1.0 - cover(dd, lo) } else { 0.0 }).collect();
    if eo {
        let ring: Vec<f32> = (0..w * h)
            .map(|i| {
                let outside = if hi > 0.0 { (outer[i] - a[i]).max(0.0) } else { 0.0 };
                (outside + inner_band[i] * a[i]).min(1.0) * op
            })
            .collect();
        under(layer, &ring, c, true);
        return Ok(Value::None);
    }
    if lo < 0.0 {
        let cs = rgb(c);
        let k = op * c.a;
        atop(layer, BlendMode::Normal, false, |x, y| (cs, inner_band[y * w + x] * k));
    }
    if hi > 0.0 {
        let e: Vec<f32> = outer.iter().map(|v| v * op).collect();
        under(layer, &e, c, false);
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Bevel and emboss

/// Bevel and emboss.
pub const BEVEL: OpSpec = OpSpec {
    name: "bevel",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Makes the shape look raised by lighting a beveled edge: smooth (rounded) or chisel (hard, faceted). side='inside' bevels the shape's own edge, 'outside' raises it from the surface around, 'both' embosses across the edge.",
    params: &[
        ParamSpec::length("size", 8.0).range(0.0, 1e6).sweep(2.0, 30.0).doc("Width of the bevel, in document units."),
        ParamSpec::float("depth", 1.0)
            .range(0.0, 20.0)
            .sweep(0.2, 3.0)
            .doc("Steepness of the bevel: higher gives stronger light and shade."),
        ParamSpec::choice("style", &["smooth", "chisel"], "smooth").doc("smooth (rounded) or chisel (hard facets)."),
        ParamSpec::choice("side", &["inside", "outside", "both"], "inside").doc("inside, outside, or both (emboss)."),
        ParamSpec::choice("direction", &["up", "down"], "up").doc("up (raised) or down (pressed in)."),
        ParamSpec::angle("angle", -2.356).doc("Direction the light comes from, in radians (default: top left)."),
        ParamSpec::angle("altitude", 0.6)
            .range(0.0, std::f64::consts::FRAC_PI_2)
            .doc("Height of the light above the surface, in radians (0: grazing, 1.57: overhead)."),
        ParamSpec::float("gloss", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Adds a sharp specular shine, like polished metal or enamel."),
        ParamSpec::length("soften", 0.0)
            .range(0.0, 1e6)
            .sweep(0.0, 10.0)
            .doc("Blurs the bevel's shape, in document units."),
        ParamSpec::color("highlight", "white").doc("Color of the lit faces."),
        ParamSpec::float("highlight_opacity", 0.75).range(0.0, 1.0).doc("Opacity of the highlights."),
        ParamSpec::color("shadow", "black").doc("Color of the shaded faces."),
        ParamSpec::float("shadow_opacity", 0.6).range(0.0, 1.0).doc("Opacity of the shading."),
        EFFECT_ONLY,
    ],
    run: bevel,
};

fn bevel(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let size = (p.len("size") as f32).max(0.5);
    let depth = p.f("depth") as f32 * if p.s("direction") == "down" { -1.0 } else { 1.0 };
    let chisel = p.s("style") == "chisel";
    let side = p.s("side").to_string();
    let az = p.angle("angle") as f32;
    let alt = p.angle("altitude") as f32;
    let gloss = p.f("gloss") as f32;
    let soften = p.len("soften") as f32;
    let hc = p.color("highlight");
    let ho = p.f("highlight_opacity") as f32 * hc.a;
    let sc = p.color("shadow");
    let so = p.f("shadow_opacity") as f32 * sc.a;
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let a = alpha_of(layer);
    let f = Sdf::new(&a, w, h, size + 2.0);
    // Height profile across the edge, 0 on the surface, `size * depth` at the top.
    let profile = |t: f32| -> f32 {
        let t = t.clamp(0.0, 1.0);
        if chisel { t } else { 1.0 - (1.0 - t) * (1.0 - t) }
    };
    let mut hf: Vec<f32> =
        f.d.iter()
            .map(|&d| {
                let t = match side.as_str() {
                    "outside" => 1.0 - d / size,
                    "both" => 0.5 - d / (2.0 * size),
                    _ => -d / size,
                };
                let d = if d.is_finite() {
                    t
                } else if d < 0.0 {
                    1.0
                } else {
                    0.0
                };
                profile(d) * size * depth
            })
            .collect();
    let soft = soften + if chisel { 0.0 } else { size * 0.08 };
    blur1(&mut hf, w, h, soft);
    let l = [az.cos() * alt.cos(), az.sin() * alt.cos(), alt.sin()];
    let half = [l[0], l[1], l[2] + 1.0];
    let hl_len = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
    let half = [half[0] / hl_len, half[1] / hl_len, half[2] / hl_len];
    let flat_spec = half[2].powf(40.0);
    // Light and shade per pixel: (highlight, shadow) strengths.
    let mut shade = vec![[0.0f32; 2]; w * h];
    par::rows_mut(&mut shade, w, |y, row| {
        let yu = y.saturating_sub(1);
        let yd = (y + 1).min(h - 1);
        for (x, out) in row.iter_mut().enumerate() {
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(w - 1);
            let gx = (hf[y * w + xr] - hf[y * w + xl]) / (xr - xl).max(1) as f32;
            let gy = (hf[yd * w + x] - hf[yu * w + x]) / (yd - yu).max(1) as f32;
            if gx == 0.0 && gy == 0.0 {
                continue;
            }
            let n = [-gx, -gy, 1.0];
            let nl = (n[0] * n[0] + n[1] * n[1] + 1.0).sqrt();
            let n = [n[0] / nl, n[1] / nl, n[2] / nl];
            let lit = n[0] * l[0] + n[1] * l[1] + n[2] * l[2] - l[2];
            let spec = (n[0] * half[0] + n[1] * half[1] + n[2] * half[2]).max(0.0).powf(40.0) - flat_spec;
            let hi = (lit / (1.0 - l[2]).max(0.05)).max(0.0) + gloss * spec.max(0.0) * 1.5;
            let lo = (-lit / l[2].max(0.2)).max(0.0) * 1.2;
            *out = [hi.min(1.0), lo.min(1.0)];
        }
    });
    let inside_part = side != "outside";
    let outside_part = side != "inside";
    let original = layer.clone();
    if eo {
        layer.data.iter_mut().for_each(|v| *v = 0.0);
    }
    if inside_part && !eo {
        let (hcs, scs) = (rgb(hc), rgb(sc));
        atop(layer, BlendMode::Multiply, false, |x, y| (scs, shade[y * w + x][1] * so));
        atop(layer, BlendMode::Screen, false, |x, y| (hcs, shade[y * w + x][0] * ho));
    }
    // Effect alone, or the part of the bevel outside the shape: shading as paint.
    if eo || outside_part {
        let hp = hc.premultiplied();
        let sp = sc.premultiplied();
        let mut eff = vec![0.0f32; w * h * 4];
        par::rows_mut(&mut eff, w * 4, |y, row| {
            for x in 0..w {
                let i = y * w + x;
                let region = if eo {
                    let inner = if inside_part { a[i] } else { 0.0 };
                    let outer = if outside_part { (1.0 - a[i]) * cover(f.d[i], size) } else { 0.0 };
                    inner + outer
                } else {
                    (1.0 - a[i]) * cover(f.d[i], size)
                };
                let s = shade[i][1] * so * region;
                let hh = shade[i][0] * ho * region;
                let px = &mut row[x * 4..x * 4 + 4];
                for c in 0..4 {
                    px[c] = sp[c] * s;
                }
                for c in 0..4 {
                    px[c] = hp[c] * hh + px[c] * (1.0 - hp[3] * hh);
                }
            }
        });
        under_rgba(layer, &eff, eo);
    }
    let _ = original;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Overlays

/// Solid color overlay.
pub const COLOR_OVERLAY: OpSpec = OpSpec {
    name: "color_overlay",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Fills the shape with a color, keeping its alpha (recolors type, icons and cutouts).",
    params: &[ParamSpec::color("color", "#e8473b").doc("Overlay color."), OPACITY, blend("normal"), EFFECT_ONLY],
    run: color_overlay,
};

fn color_overlay(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let c = p.color("color");
    let k = p.f("opacity") as f32 * c.a;
    let m = mode(p);
    let eo = p.b("effect_only");
    let cs = rgb(c);
    atop(ctx.layer()?, m, eo, |_, _| (cs, k));
    Ok(Value::None)
}

/// Bounding box `(x0, y0, x1, y1)` of pixels with alpha above a small threshold.
fn ink_box(a: &[f32], w: usize, h: usize) -> (f32, f32, f32, f32) {
    let rows = par::map(h, |y| {
        let r = &a[y * w..(y + 1) * w];
        let first = r.iter().position(|&v| v > 0.02);
        let last = r.iter().rposition(|&v| v > 0.02);
        (first, last)
    });
    let (mut x0, mut x1, mut y0, mut y1) = (usize::MAX, 0, usize::MAX, 0);
    for (y, (f, l)) in rows.into_iter().enumerate() {
        if let (Some(f), Some(l)) = (f, l) {
            x0 = x0.min(f);
            x1 = x1.max(l + 1);
            y0 = y0.min(y);
            y1 = y1.max(y + 1);
        }
    }
    if x0 == usize::MAX { (0.0, 0.0, w as f32, h as f32) } else { (x0 as f32, y0 as f32, x1 as f32, y1 as f32) }
}

/// Gradient overlay.
pub const GRADIENT_OVERLAY: OpSpec = OpSpec {
    name: "gradient_overlay",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Fills the shape with a gradient through `colors`, spanning the shape's own bounds by default.",
    params: &[
        ParamSpec::new("colors", ParamKind::Any, DefaultValue::None)
            .doc("Two or more colors, first to last, e.g. ['#ffe08a', '#c86b12']; default white to black."),
        ParamSpec::angle("angle", std::f64::consts::FRAC_PI_2)
            .doc("Direction from the first color to the last, in radians (default: top to bottom)."),
        ParamSpec::choice("kind", &["linear", "radial"], "linear")
            .doc("linear, or radial (first color at the center)."),
        ParamSpec::choice("fit", &["shape", "layer"], "shape").doc("Span the shape's bounds or the whole layer."),
        ParamSpec::choice("space", &["oklab", "srgb", "linear"], "oklab")
            .doc("Interpolation space: oklab (even, vivid), srgb, or linear light."),
        OPACITY,
        blend("normal"),
        EFFECT_ONLY,
    ],
    run: gradient_overlay,
};

/// Parses a list of colors from a parameter value.
pub fn color_list(v: &Value, op: &str) -> Result<Vec<Color>> {
    match v {
        Value::None => Ok(vec![Color::WHITE, Color::BLACK]),
        Value::List(items) => {
            let cs: Result<Vec<Color>> = items.iter().map(to_color).collect();
            let cs = cs.map_err(|e| Error::value(format!("{op}: {}", e.message)))?;
            if cs.len() < 2 {
                return Err(Error::value(format!("{op}: colors needs at least two colors")));
            }
            Ok(cs)
        }
        v => Err(Error::type_(format!("{op}: colors expects a list of colors, got {}", v.type_name()))),
    }
}

/// A 1024-entry lookup table of straight sRGB colors along a gradient.
fn gradient_lut(cs: &[Color], space: &str) -> Vec<[f32; 4]> {
    let n = 1024;
    (0..n)
        .map(|i| {
            let t = i as f32 / (n - 1) as f32 * (cs.len() - 1) as f32;
            let k = (t.floor() as usize).min(cs.len() - 2);
            let f = t - k as f32;
            let (a, b) = (cs[k], cs[k + 1]);
            let al = a.a + (b.a - a.a) * f;
            match space {
                "srgb" => [a.r + (b.r - a.r) * f, a.g + (b.g - a.g) * f, a.b + (b.b - a.b) * f, al],
                "linear" => {
                    let la = crate::util::linear_rgb(a);
                    let lb = crate::util::linear_rgb(b);
                    let m = |c: usize| color::linear_to_srgb(la[c] + (lb[c] - la[c]) * f);
                    [m(0), m(1), m(2), al]
                }
                _ => {
                    let (oa, ob) = (a.to_oklab(), b.to_oklab());
                    let o = color::Oklab {
                        l: oa.l + (ob.l - oa.l) * f,
                        a: oa.a + (ob.a - oa.a) * f,
                        b: oa.b + (ob.b - oa.b) * f,
                    };
                    let c = Color::from_oklab(o, al);
                    [c.r, c.g, c.b, al]
                }
            }
        })
        .collect()
}

fn gradient_overlay(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let cs = color_list(p.get("colors"), "gradient_overlay")?;
    let ang = p.angle("angle") as f32;
    let radial = p.s("kind") == "radial";
    let fit_shape = p.s("fit") == "shape";
    let lut = gradient_lut(&cs, p.s("space"));
    let op = p.f("opacity") as f32;
    let m = mode(p);
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let (x0, y0, x1, y1) = if fit_shape { ink_box(&alpha_of(layer), w, h) } else { (0.0, 0.0, w as f32, h as f32) };
    let (cx, cy) = ((x0 + x1) / 2.0, (y0 + y1) / 2.0);
    let (bw, bh) = ((x1 - x0).max(1.0), (y1 - y0).max(1.0));
    let (ca, sa) = (ang.cos(), ang.sin());
    let span = (bw * ca).abs() + (bh * sa).abs();
    let rad = 0.5 * (bw * bw + bh * bh).sqrt();
    let n = lut.len() - 1;
    atop(layer, m, eo, |x, y| {
        let (px, py) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
        let t = if radial { (px * px + py * py).sqrt() / rad } else { (px * ca + py * sa) / span + 0.5 };
        let c = lut[((t.clamp(0.0, 1.0)) * n as f32).round() as usize];
        ([c[0], c[1], c[2]], c[3] * op)
    });
    Ok(Value::None)
}

/// Pattern overlay.
pub const PATTERN_OVERLAY: OpSpec = OpSpec {
    name: "pattern_overlay",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Fills the shape with a repeating pattern: a built-in one (stripes, dots, checks, grid, grain) in `color`, or any Layer tiled.",
    params: &[
        ParamSpec::choice("pattern", &["stripes", "dots", "checks", "grid", "grain"], "stripes")
            .doc("Built-in pattern, used when no tile is given."),
        ParamSpec::layer("tile").doc("A Layer to repeat instead of a built-in pattern."),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .doc("Repeat size in document units; default 16 for built-ins and the tile's own width for a Layer."),
        ParamSpec::angle("angle", 0.785).doc("Rotation of the pattern, in radians."),
        ParamSpec::color("color", "black").doc("Color of a built-in pattern."),
        ParamSpec::float("opacity", 0.35).range(0.0, 1.0).sweep(0.0, 1.0).doc("Opacity of the pattern."),
        blend("normal"),
        EFFECT_ONLY,
    ],
    run: pattern_overlay,
};

#[inline]
fn square_wave(u: f32, sharp: f32) -> f32 {
    let tri = 1.0 - 4.0 * (u.rem_euclid(1.0) - 0.5).abs();
    (tri * sharp).clamp(-1.0, 1.0)
}

fn pattern_overlay(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let kind = p.s("pattern").to_string();
    let tile = p.layer("tile").cloned();
    let ang = p.angle("angle") as f32;
    let c = p.color("color");
    let op = p.f("opacity") as f32;
    let m = mode(p);
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let density = layer.density as f32;
    let (ca, sa) = (ang.cos(), ang.sin());
    let w = layer.width;
    if let Some(t) = tile {
        let tw_doc = t.width as f64 / t.density;
        let size = if p.is_set("size") { p.f("size") } else { tw_doc } as f32;
        let scale = t.width as f32 / (size * density);
        let sampler = Sampler::new(t.data.clone(), t.width, t.height, Edges::Wrap, Edges::Wrap, 12);
        let foot = scale.max(1e-6);
        atop(layer, m, eo, |x, y| {
            let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
            let (u, v) = ((px * ca + py * sa) * scale, (-px * sa + py * ca) * scale);
            let s = sampler.footprint(u, v, foot * ca, -foot * sa, foot * sa, foot * ca);
            (unpremul(&s), s[3] * op)
        });
        return Ok(Value::None);
    }
    let size_px = if p.is_set("size") { p.len("size") as f32 } else { 16.0 * density };
    let sharp = size_px / 4.0;
    let cs = rgb(c);
    let k = op * c.a;
    let seed = 0x9e37u64;
    atop(layer, m, eo, |x, y| {
        let (px, py) = (x as f32 + 0.5, y as f32 + 0.5);
        let (u, v) = ((px * ca + py * sa) / size_px, (-px * sa + py * ca) / size_px);
        let e = match kind.as_str() {
            "dots" => {
                let (fu, fv) = (u.rem_euclid(1.0) - 0.5, v.rem_euclid(1.0) - 0.5);
                cover((fu * fu + fv * fv).sqrt() * size_px, 0.3 * size_px)
            }
            "checks" => 0.5 + 0.5 * square_wave(u, sharp) * square_wave(v, sharp),
            "grid" => {
                let du = (u.rem_euclid(1.0)).min(1.0 - u.rem_euclid(1.0)) * size_px;
                let dv = (v.rem_euclid(1.0)).min(1.0 - v.rem_euclid(1.0)) * size_px;
                cover(du.min(dv), 0.06 * size_px)
            }
            "grain" => {
                let g = size_px / 8.0;
                let (gx, gy) = ((px / g).floor() as i64, (py / g).floor() as i64);
                rng::unit_f32(rng::hash2(seed, gx, gy))
            }
            _ => 0.5 + 0.5 * square_wave(u + 0.25, sharp),
        };
        (cs, e * k)
    });
    let _ = w;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Long shadow

/// Long (extruded) shadow.
pub const LONG_SHADOW: OpSpec = OpSpec {
    name: "long_shadow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "A flat shadow extruded from the shape far in one direction, the classic flat-design long shadow.",
    params: &[
        ParamSpec::angle("angle", 0.785)
            .doc("Direction the shadow falls, in radians (default: down and to the right)."),
        ParamSpec::length("length", 200.0)
            .range(0.0, 1e6)
            .sweep(20.0, 600.0)
            .doc("How far it extends, in document units."),
        ParamSpec::color("color", "#00000066").doc("Shadow color (with alpha for a translucent shadow)."),
        ParamSpec::float("fade", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much the shadow fades toward its end (1: to nothing)."),
        EFFECT_ONLY,
    ],
    run: long_shadow,
};

fn long_shadow(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let ang = p.angle("angle") as f32;
    let len = p.len("length") as f32;
    let c = p.color("color");
    let fade = p.f("fade") as f32;
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let a = alpha_of(layer);
    // Steps of one pixel along the major axis keep most shifts whole-pixel.
    let (dx, dy) = (ang.cos(), ang.sin());
    let m = dx.abs().max(dy.abs()).max(1e-6);
    let (sx, sy) = (dx / m, dy / m);
    let n = (len * m).round().max(0.0) as usize;
    let q = (1.0 - fade).max(1e-3).powf(1.0 / n.max(1) as f32);
    // max over s in 0..=n of a(p - s * step) * q^s, by doubling.
    let total = n + 1;
    let mut v = a.clone();
    let mut r: Option<Vec<f32>> = None;
    let mut block = 1usize;
    let mut b = 0;
    while block <= total {
        if total & block != 0 {
            r = Some(match r {
                None => v.clone(),
                Some(prev) => {
                    let sh = shifted(&prev, w, h, sx * block as f32, sy * block as f32, 0.0);
                    let k = q.powi(block as i32);
                    v.iter().zip(&sh).map(|(&x, &y)| x.max(y * k)).collect()
                }
            });
        }
        if block * 2 <= total {
            let sh = shifted(&v, w, h, sx * block as f32, sy * block as f32, 0.0);
            let k = q.powi(block as i32);
            v = v.iter().zip(&sh).map(|(&x, &y)| x.max(y * k)).collect();
        }
        block *= 2;
        b += 1;
        if b > 40 {
            break;
        }
    }
    let r = r.unwrap_or(a);
    under(layer, &r, c, eo);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Neon

/// Neon tube.
pub const NEON: OpSpec = OpSpec {
    name: "neon",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Turns the shape into a glowing neon sign: a bright tube along its outline (or the whole shape lit) with a white-hot core and a wide colored glow. Best over a dark background.",
    params: &[
        ParamSpec::color("color", "#ff2fd0").doc("Color of the gas glow."),
        ParamSpec::length("width", 4.0).range(0.0, 1e6).sweep(1.0, 12.0).doc("Tube width, in document units."),
        ParamSpec::length("glow", 24.0).range(0.0, 1e6).sweep(4.0, 80.0).doc("Reach of the glow, in document units."),
        ParamSpec::float("intensity", 1.0).range(0.0, 10.0).sweep(0.2, 2.0).doc("Brightness of the glow."),
        ParamSpec::bool("tube", true).doc("Light a tube along the outline (true) or the whole shape (false)."),
        ParamSpec::float("fill", 0.0).range(0.0, 1.0).doc("Opacity of the original shape kept beneath the light."),
    ],
    run: neon,
};

fn neon(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let col = crate::util::linear_rgb(p.color("color"));
    let wd = (p.len("width") as f32).max(0.5);
    let g = p.len("glow") as f32;
    let k = p.f("intensity") as f32;
    let tube = p.b("tube");
    let fill = p.f("fill") as f32;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let a = alpha_of(layer);
    let f = Sdf::new(&a, w, h, wd + 2.0);
    let (body, core): (Vec<f32>, Vec<f32>) = if tube {
        f.d.iter()
            .map(|&d| (cover(d.abs(), wd / 2.0), cover(d.abs(), wd / 7.0) * smoothstep(0.0, 1.0, wd / 2.0)))
            .unzip()
    } else {
        f.d.iter().zip(&a).map(|(&d, &al)| (al, cover(d, -wd / 2.0) * al)).unzip()
    };
    let mut near = body.clone();
    let mut far = body.clone();
    blur1(&mut near, w, h, g * 0.3);
    blur1(&mut far, w, h, g);
    // A thin tube holds little light; scale the glow so it reads at any width.
    let gain = if tube { (g / wd).sqrt().clamp(1.0, 6.0) * 0.9 } else { 1.0 };
    let hot = [col[0] * 0.3 + 0.7, col[1] * 0.3 + 0.7, col[2] * 0.3 + 0.7];
    let mut out = vec![0.0f32; w * h * 4];
    par::rows_mut(&mut out, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let glow = (near[i] * 1.1 + far[i] * 0.7) * k * gain;
            let mut l = [0.0f32; 3];
            for c in 0..3 {
                l[c] = col[c] * (body[i] * 1.2 + glow) + hot[c] * core[i] * 1.5;
            }
            let a_out = l[0].max(l[1]).max(l[2]).min(1.0).max(body[i]);
            let px = &mut row[x * 4..x * 4 + 4];
            if a_out <= 1e-6 {
                continue;
            }
            for c in 0..3 {
                px[c] = color::linear_to_srgb((l[c] / a_out).min(1.0)) * a_out;
            }
            px[3] = a_out;
        }
    });
    if fill > 0.0 {
        let base: Vec<f32> = layer.data.iter().map(|v| v * fill).collect();
        par::rows_zip_mut(&mut out, w * 4, &base, w * 4, |_, o, b| {
            for (op, bp) in o.chunks_exact_mut(4).zip(b.chunks_exact(4)) {
                let t = 1.0 - op[3];
                for c in 0..4 {
                    op[c] += bp[c] * t;
                }
            }
        });
    }
    layer.data = out;
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target};

    fn square() -> Layer {
        let mut l = Layer::new(64, 64, 1.0);
        for y in 20..44 {
            for x in 20..44 {
                l.set_pixel(x, y, [1.0, 1.0, 1.0, 1.0]);
            }
        }
        l
    }

    fn call(name: &str, l: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call(name, Target::Layer(l), args, Env::default()).unwrap();
    }

    #[test]
    fn every_style_runs() {
        let mut reg = Registry::new();
        register(&mut reg);
        for op in reg.ops().to_vec() {
            for eo in [false, true] {
                let mut l = square();
                let args = if op.name == "neon" { vec![] } else { vec![("effect_only".to_string(), Value::Bool(eo))] };
                reg.call(op.name, Target::Layer(&mut l), args, Env::default()).unwrap();
                assert!(l.data.iter().all(|v| v.is_finite()), "{}", op.name);
                assert!(l.data.chunks_exact(4).all(|p| (-1e-5..=1.0 + 1e-5).contains(&p[3])), "{}", op.name);
            }
        }
    }

    #[test]
    fn outline_outside_is_crisp_and_seamless() {
        let mut l = square();
        call("outline", &mut l, vec![("width", Value::Float(5.0)), ("color", Value::Str("red".into()))]);
        // Inside untouched, ring solid red, beyond transparent.
        assert_eq!(l.pixel(30, 30), [1.0, 1.0, 1.0, 1.0]);
        let ring = l.pixel(17, 30);
        assert!((ring[3] - 1.0).abs() < 1e-5 && ring[0] > 0.99 && ring[1] < 0.01);
        assert!(l.pixel(13, 30)[3] < 0.01);
        assert!((l.pixel(15, 30)[3] - 1.0).abs() < 1e-3);
    }

    #[test]
    fn drop_shadow_sits_beneath_and_offsets() {
        let mut l = square();
        call(
            "drop_shadow",
            &mut l,
            vec![("dx", Value::Float(6.0)), ("dy", Value::Float(6.0)), ("blur", Value::Float(1.0))],
        );
        assert_eq!(l.pixel(30, 30), [1.0, 1.0, 1.0, 1.0]);
        assert!(l.pixel(47, 47)[3] > 0.3);
        assert!(l.pixel(17, 17)[3] < 0.05);
    }

    #[test]
    fn color_overlay_keeps_alpha() {
        let mut l = square();
        l.set_pixel(19, 30, [0.5, 0.5, 0.5, 0.5]);
        call("color_overlay", &mut l, vec![("color", Value::Str("#ff0000".into()))]);
        assert_eq!(l.pixel(30, 30), [1.0, 0.0, 0.0, 1.0]);
        let e = l.pixel(19, 30);
        assert!((e[3] - 0.5).abs() < 1e-6 && (e[0] - 0.5).abs() < 1e-6 && e[1].abs() < 1e-6);
    }

    #[test]
    fn long_shadow_reaches_its_length() {
        let mut l = square();
        call(
            "long_shadow",
            &mut l,
            vec![("angle", Value::Float(0.0)), ("length", Value::Float(10.0)), ("color", Value::Str("black".into()))],
        );
        assert!(l.pixel(53, 30)[3] > 0.99);
        assert!(l.pixel(55, 30)[3] < 0.01);
    }
}
