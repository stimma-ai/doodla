//! Layer styles: effects driven by a layer's alpha, the finishing touches that make
//! type and shapes look designed. Each style changes the layer in place, combining
//! the effect with the layer the way it would sit in a real design (shadows and outer
//! glows beneath, inner effects clipped to the shape, outlines around it). With
//! `effect_only=True` the layer is replaced by the effect alone on transparency.
//!
//! Styles stack by chaining: `layer.bevel().outline(3).drop_shadow()`. Each one
//! reads the alpha the layer has at that point.

use crate::sdf::{Sdf, cover};
use crate::util::{alpha_of, doc_px_origin, frame_px, smoothstep, unpremul};
use crate::warp::{Edges, Sampler};
use doodla_core::blend::composite_pixel;
use doodla_core::blur::{self, Edge};
use doodla_core::op::{
    DefaultValue, MAX_PIXELS, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Registry, Value, check_grid,
    to_color,
};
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

/// Gaussian blur of a `w x h` coverage map whose pixel 0 is the document pixel `org`.
fn blur1(v: &mut [f32], w: usize, h: usize, sigma: f32, org: (i64, i64)) {
    if sigma > 0.0 {
        blur::gaussian_planes_at::<1>(v, w, h, (org.0 as f64, org.1 as f64), sigma, sigma, Edge::Transparent);
    }
}

/// Padding in pixels beyond a shape's non-transparent bounds so a Gaussian blur of
/// `sigma` (including the reduced-grid tent when `sigma >= 8`) reaches zero cleanly
/// inside the sub-window.
fn blur_pad(sigma: f32) -> f32 {
    if !(sigma > 0.0) {
        return 0.0;
    }
    let mut f = 1usize;
    while sigma / f as f32 >= 8.0 {
        f *= 2;
    }
    let extra = if f > 1 { 2.0 * f as f32 + 2.0 } else { 2.0 };
    (3.5 * sigma).ceil() + extra
}

/// Active pixel window `[wx0, wy0, wx1, wy1]` around `bounds` grown by `pad`
/// (`[left, top, right, bottom]`) and clamped to `w x h`.
fn window_around(bounds: [usize; 4], w: usize, h: usize, pad: [f32; 4]) -> [usize; 4] {
    let p = |v: f32| v.max(0.0).ceil().min(1e9) as usize;
    [
        bounds[0].saturating_sub(p(pad[0])),
        bounds[1].saturating_sub(p(pad[1])),
        bounds[2].saturating_add(p(pad[2])).min(w),
        bounds[3].saturating_add(p(pad[3])).min(h),
    ]
}

/// Extracts the alpha channel of `layer` inside `win = [wx0, wy0, wx1, wy1]`.
fn alpha_window(layer: &Layer, win: [usize; 4]) -> Vec<f32> {
    let [wx0, wy0, wx1, wy1] = win;
    let ww = wx1 - wx0;
    let wh = wy1 - wy0;
    let w = layer.width;
    let mut out = vec![0.0f32; ww * wh];
    par::rows_mut(&mut out, ww, |ry, row| {
        let srow = &layer.data[(wy0 + ry) * w * 4 + wx0 * 4..(wy0 + ry) * w * 4 + wx1 * 4];
        for (dst, px) in row.iter_mut().zip(srow.chunks_exact(4)) {
            *dst = px[3];
        }
    });
    out
}

/// Pixel bounding box `[x0, y0, x1, y1]` of pixels with `alpha > 0.0`, or `None` if empty.
fn alpha_bounds(layer: &Layer) -> Option<[usize; 4]> {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return None;
    }
    let (dy0, dy1) = layer.dirty_row_range();
    if dy0 >= dy1 {
        return None;
    }
    let rows = par::map(dy1 - dy0, |ry| {
        let y = dy0 + ry;
        let row = &layer.data[y * w * 4..(y + 1) * w * 4];
        let mut lo = 0usize;
        while lo + 4 <= w
            && !(row[lo * 4 + 3] > 0.0 || row[lo * 4 + 7] > 0.0 || row[lo * 4 + 11] > 0.0 || row[lo * 4 + 15] > 0.0)
        {
            lo += 4;
        }
        while lo < w && !(row[lo * 4 + 3] > 0.0) {
            lo += 1;
        }
        if lo == w {
            return None;
        }
        let mut hi = w;
        while hi >= lo + 4
            && !(row[(hi - 1) * 4 + 3] > 0.0
                || row[(hi - 2) * 4 + 3] > 0.0
                || row[(hi - 3) * 4 + 3] > 0.0
                || row[(hi - 4) * 4 + 3] > 0.0)
        {
            hi -= 4;
        }
        while hi > lo && !(row[(hi - 1) * 4 + 3] > 0.0) {
            hi -= 1;
        }
        Some((lo, hi))
    });
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for (ry, r) in rows.into_iter().enumerate() {
        if let Some((lo, hi)) = r {
            let y = dy0 + ry;
            x0 = x0.min(lo);
            y0 = y0.min(y);
            x1 = x1.max(hi);
            y1 = y + 1;
        }
    }
    (x0 != usize::MAX).then_some([x0, y0, x1, y1])
}

/// Adds transparent pixels around `layer`: `add` is `[left, top, right, bottom]`.
/// Shifts `layer.origin` so existing pixels keep their document position.
fn pad_layer(layer: &mut Layer, add: [usize; 4]) {
    if add == [0; 4] {
        return;
    }
    let (ow, oh) = (layer.width, layer.height);
    let nw = ow + add[0] + add[2];
    let nh = oh + add[1] + add[3];
    let prev_dirty = layer.dirty_rows;
    let mut out = if prev_dirty.is_some() {
        Layer::new_tracked(nw, nh, layer.density)
    } else {
        Layer::new(nw, nh, layer.density)
    };
    out.origin = (layer.origin.0 - add[0] as f64 / layer.density, layer.origin.1 - add[1] as f64 / layer.density);
    let src = &layer.data;
    par::rows_mut(&mut out.data, nw * 4, |y, row| {
        if y < add[1] || y >= add[1] + oh {
            return;
        }
        let sy = y - add[1];
        row[add[0] * 4..(add[0] + ow) * 4].copy_from_slice(&src[sy * ow * 4..(sy + 1) * ow * 4]);
    });
    if let Some((a, b)) = prev_dirty {
        out.set_dirty_rows(a + add[1], b + add[1]);
    }
    *layer = out;
}

/// Grows `layer` just enough that `need` pixels (`[left, top, right, bottom]`) of empty
/// space surround its non-transparent content. Returns the updated alpha bounds and the
/// pixels added on each side, or `None` when the layer is completely transparent.
fn ensure_margin_bounds(layer: &mut Layer, need: [f32; 4], op: &str) -> Result<Option<([usize; 4], [usize; 4])>> {
    let Some([x0, y0, x1, y1]) = alpha_bounds(layer) else {
        return Ok(None);
    };
    let have = [x0, y0, layer.width - x1, layer.height - y1];
    let add: [usize; 4] = std::array::from_fn(|i| {
        let n = need[i].max(0.0).ceil().min(1e15) as usize;
        n.saturating_sub(have[i])
    });
    let nw = layer.width.saturating_add(add[0]).saturating_add(add[2]);
    let nh = layer.height.saturating_add(add[1]).saturating_add(add[3]);
    check_grid(op, "grown layer", nw, nh, MAX_PIXELS)?;
    pad_layer(layer, add);
    Ok(Some(([x0 + add[0], y0 + add[1], x1 + add[0], y1 + add[1]], add)))
}

/// Grows `layer` just enough that `need` pixels (`[left, top, right, bottom]`) of empty
/// space surround its non-transparent content. Returns the pixels added on each side.
/// Refuses (naming `op`) a growth that would not fit in memory.
fn ensure_margin(layer: &mut Layer, need: [f32; 4], op: &str) -> Result<[usize; 4]> {
    Ok(ensure_margin_bounds(layer, need, op)?.map(|(_, add)| add).unwrap_or([0; 4]))
}

/// The shape's silhouette: its alpha scaled so the peak is 1, and that peak. A
/// translucent shape (a 40% fill, say) then has an edge where its alpha falls to half
/// of its own peak, so outlines, bevels and neon follow it like an opaque one.
fn silhouette(a: &[f32]) -> (Vec<f32>, f32) {
    let peak = a.iter().fold(0.0f32, |m, &v| m.max(v));
    if peak >= 1.0 || peak <= 1e-4 {
        return (a.to_vec(), peak.min(1.0));
    }
    let inv = 1.0 / peak;
    (a.iter().map(|&v| (v * inv).min(1.0)).collect(), peak)
}

/// Trims unused transparent pixels from `added` margins (never shrinking inside the
/// original layer bounds).
fn trim_added_margin(layer: &mut Layer, added: [usize; 4]) {
    if added == [0; 4] {
        return;
    }
    let Some([x0, y0, x1, y1]) = alpha_bounds(layer) else {
        return;
    };
    let have = [x0, y0, layer.width - x1, layer.height - y1];
    let trim: [usize; 4] = std::array::from_fn(|i| have[i].saturating_sub(1).min(added[i]));
    if trim == [0; 4] {
        return;
    }
    let (ow, oh) = (layer.width, layer.height);
    let nw = ow - trim[0] - trim[2];
    let nh = oh - trim[1] - trim[3];
    let mut out = Layer::new(nw, nh, layer.density);
    out.origin = (layer.origin.0 + trim[0] as f64 / layer.density, layer.origin.1 + trim[1] as f64 / layer.density);
    let src = &layer.data;
    par::rows_mut(&mut out.data, nw * 4, |y, row| {
        let sy = y + trim[1];
        row.copy_from_slice(&src[(sy * ow + trim[0]) * 4..(sy * ow + trim[0] + nw) * 4]);
    });
    *layer = out;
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

/// Puts an effect of strength `e * op` and color `c` beneath `layer` inside `win`
/// (or alone when `effect_only`). Pixels outside `win` must already be transparent.
fn under_window(layer: &mut Layer, win: [usize; 4], e: &[f32], c: Color, op: f32, effect_only: bool) {
    let [wx0, wy0, wx1, wy1] = win;
    let ww = wx1 - wx0;
    let w = layer.width;
    let cp = c.premultiplied();
    let black = cp[0] == 0.0 && cp[1] == 0.0 && cp[2] == 0.0;
    let stride = w * 4;
    par::rows_mut(&mut layer.data[wy0 * stride..wy1 * stride], stride, |ry, row| {
        let erow = &e[ry * ww..(ry + 1) * ww];
        let drow = &mut row[wx0 * 4..wx1 * 4];
        if effect_only {
            for (px, &ev) in drow.chunks_exact_mut(4).zip(erow) {
                let k = (ev * op).clamp(0.0, 1.0);
                px[0] = cp[0] * k;
                px[1] = cp[1] * k;
                px[2] = cp[2] * k;
                px[3] = cp[3] * k;
            }
        } else {
            if erow.iter().all(|&v| v <= 0.0) {
                return;
            }
            if black {
                let ca = cp[3];
                for (px, &ev) in drow.chunks_exact_mut(4).zip(erow) {
                    if ev <= 0.0 {
                        continue;
                    }
                    let t = 1.0 - px[3];
                    if t <= 0.0 {
                        continue;
                    }
                    px[3] += ca * (ev * op).min(1.0) * t;
                }
                return;
            }
            for (px, &ev) in drow.chunks_exact_mut(4).zip(erow) {
                let k = (ev * op).clamp(0.0, 1.0);
                if k <= 0.0 {
                    continue;
                }
                let t = 1.0 - px[3];
                if t <= 0.0 {
                    continue;
                }
                let kt = k * t;
                px[0] += cp[0] * kt;
                px[1] += cp[1] * kt;
                px[2] += cp[2] * kt;
                px[3] += cp[3] * kt;
            }
        }
    });
}

/// Puts an effect of strength `e` and color `c` beneath the layer (or alone).
fn under(layer: &mut Layer, e: &[f32], c: Color, effect_only: bool) {
    let (w, h) = (layer.width, layer.height);
    under_window(layer, [0, 0, w, h], e, c, 1.0, effect_only);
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

/// The alpha grown by `r` pixels (shrunk when negative), antialiased. A translucent
/// shape grows at its own opacity.
fn grown(a: &[f32], w: usize, h: usize, r: f32) -> Vec<f32> {
    if r == 0.0 {
        return a.to_vec();
    }
    let (s, peak) = silhouette(a);
    let f = Sdf::new(&s, w, h, r.abs() + 2.0);
    let mut out = vec![0.0f32; w * h];
    par::rows_zip_mut(&mut out, w, &s, w, |y, orow, srow| {
        let drow = &f.d[y * w..(y + 1) * w];
        if r > 0.0 {
            for x in 0..w {
                orow[x] = cover(drow[x], r).max(srow[x]) * peak;
            }
        } else {
            for x in 0..w {
                orow[x] = cover(drow[x], r).min(srow[x]) * peak;
            }
        }
    });
    out
}

#[inline]
fn pow40(x: f32) -> f32 {
    let x2 = x * x;
    let x4 = x2 * x2;
    let x8 = x4 * x4;
    let x16 = x8 * x8;
    let x32 = x16 * x16;
    x32 * x8
}

// ---------------------------------------------------------------------------
// Shadows and glows

/// Drop shadow.
pub const DROP_SHADOW: OpSpec = OpSpec {
    name: "drop_shadow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "A soft shadow of the layer's shape cast beneath it, moved by shadow_offset. Grows the layer's extent if the shadow reaches past its edge. (outer_glow lights the same edge without moving it; shadow in imagekit lifts a photo off the page.)",
    params: &[
        ParamSpec::point("shadow_offset")
            .geo(doodla_core::op::Geo::None)
            .doc("(dx, dy): how far the shadow falls right and down, in document units; default (6, 8)."),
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

/// The `shadow_offset` parameter in pixels, or `(dx, dy)` document units by default.
pub(crate) fn shadow_offset(p: &Params, dx: f64, dy: f64) -> [f32; 2] {
    let [x, y] = p.point("shadow_offset").unwrap_or([dx * p.density(), dy * p.density()]);
    [x as f32, y as f32]
}

/// Extracts `layer`'s alpha inside `win` shifted by integer pixels `(idx, idy)`,
/// reading only pixels inside `bounds` (pixels outside `bounds` are guaranteed 0).
fn alpha_window_shifted(layer: &Layer, win: [usize; 4], bounds: [usize; 4], idx: isize, idy: isize) -> Vec<f32> {
    let [wx0, wy0, wx1, wy1] = win;
    let [bx0, by0, bx1, by1] = bounds;
    let ww = wx1 - wx0;
    let wh = wy1 - wy0;
    let mut out = vec![0.0f32; ww * wh];
    let dst_y0 = (by0 as isize + idy).clamp(wy0 as isize, wy1 as isize) as usize;
    let dst_y1 = (by1 as isize + idy).clamp(wy0 as isize, wy1 as isize) as usize;
    let dst_x0 = (bx0 as isize + idx).clamp(wx0 as isize, wx1 as isize) as usize;
    let dst_x1 = (bx1 as isize + idx).clamp(wx0 as isize, wx1 as isize) as usize;
    if dst_y0 >= dst_y1 || dst_x0 >= dst_x1 {
        return out;
    }
    let ry_off = dst_y0 - wy0;
    let rx0 = dst_x0 - wx0;
    let rx1 = dst_x1 - wx0;
    let sx0 = (dst_x0 as isize - idx) as usize;
    par::rows_mut(&mut out[ry_off * ww..(dst_y1 - wy0) * ww], ww, |ry, row| {
        let sy = ((dst_y0 + ry) as isize - idy) as usize;
        let srow = &layer.data[sy * layer.width * 4 + sx0 * 4..sy * layer.width * 4 + (sx0 + (rx1 - rx0)) * 4];
        for (dst, px) in row[rx0..rx1].iter_mut().zip(srow.chunks_exact(4)) {
            *dst = px[3];
        }
    });
    out
}

fn drop_shadow(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let [dx, dy] = shadow_offset(p, 6.0, 8.0);
    let sigma = p.len("blur") as f32;
    let spread = p.len("spread") as f32;
    let c = p.color("color");
    let op = p.f("opacity") as f32;
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let pad = spread.max(0.0) + 3.5 * sigma + 1.0;
    let Some((bounds, _)) = ensure_margin_bounds(
        layer,
        [(-dx).max(0.0) + pad, (-dy).max(0.0) + pad, dx.max(0.0) + pad, dy.max(0.0) + pad],
        "drop_shadow",
    )?
    else {
        return Ok(Value::None);
    };
    let wpad = spread.max(0.0) + blur_pad(sigma) + 1.0;
    let win = window_around(
        bounds,
        layer.width,
        layer.height,
        [(-dx).max(0.0) + wpad, (-dy).max(0.0) + wpad, dx.max(0.0) + wpad, dy.max(0.0) + wpad],
    );
    let (ww, wh) = (win[2] - win[0], win[3] - win[1]);
    let org = doc_px_origin(layer);
    let worg = (org.0 + win[0] as i64, org.1 + win[1] as i64);
    let mut s = if spread == 0.0 && dx.fract() == 0.0 && dy.fract() == 0.0 {
        alpha_window_shifted(layer, win, bounds, dx as isize, dy as isize)
    } else {
        let a0 = alpha_window(layer, win);
        let a = if spread != 0.0 { grown(&a0, ww, wh, spread) } else { a0 };
        if dx != 0.0 || dy != 0.0 { shifted(&a, ww, wh, dx, dy, 0.0) } else { a }
    };
    blur1(&mut s, ww, wh, sigma, worg);
    under_window(layer, win, &s, c, op, eo);
    layer.set_dirty_rows(win[1], win[3]);
    Ok(Value::None)
}

/// Inner shadow.
pub const INNER_SHADOW: OpSpec = OpSpec {
    name: "inner_shadow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "A shadow inside the shape along the edges facing away from the offset, so the shape looks cut into the surface.",
    params: &[
        ParamSpec::point("shadow_offset")
            .geo(doodla_core::op::Geo::None)
            .doc("(dx, dy): where the light pushes the shadow, right and down, in document units; default (4, 5)."),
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
    let [dx, dy] = shadow_offset(p, 4.0, 5.0);
    let sigma = p.len("blur") as f32;
    let choke = p.len("choke") as f32;
    let c = rgb(p.color("color"));
    let op = p.f("opacity") as f32 * p.color("color").a;
    let m = mode(p);
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let org = doc_px_origin(layer);
    let a = grown(&alpha_of(layer), w, h, -choke);
    // Blurring `a` with transparent outside and taking `1 - blur(a)` is identical to
    // blurring `1 - a` with outside = 1, so shapes touching the layer edge still shadow.
    let mut s = shifted(&a, w, h, dx, dy, 0.0);
    blur1(&mut s, w, h, sigma, org);
    atop(layer, m, eo, |x, y| (c, (1.0 - s[y * w + x]) * op));
    Ok(Value::None)
}

/// Outer glow.
pub const OUTER_GLOW: OpSpec = OpSpec {
    name: "outer_glow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Light radiating outward from the shape's edges (its alpha), beneath it. Grows the layer's extent if the glow reaches past its edge. (glow and bloom light up bright pixels instead; neon draws a lit tube along the outline.)",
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
fn glow_map(a: &[f32], w: usize, h: usize, r: f32, org: (i64, i64)) -> Vec<f32> {
    let mut near = a.to_vec();
    let mut far = a.to_vec();
    blur1(&mut near, w, h, r * 0.25, org);
    blur1(&mut far, w, h, r * 0.6, org);
    par::rows_zip_mut(&mut near, w, &far, w, |_, nr, fr| {
        for (n, &f) in nr.iter_mut().zip(fr) {
            *n = (1.25 * *n + 0.9 * f).min(1.0);
        }
    });
    near
}

fn outer_glow(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let r = p.len("radius") as f32;
    let spread = p.len("spread") as f32;
    let c = p.color("color");
    let op = p.f("opacity") as f32;
    let eo = p.b("effect_only");
    let layer = ctx.layer()?;
    let need = spread.max(0.0) + 2.2 * r + 1.0;
    let Some((bounds, _)) = ensure_margin_bounds(layer, [need; 4], "outer_glow")? else {
        return Ok(Value::None);
    };
    let wpad = spread.max(0.0) + blur_pad(r * 0.6) + 1.0;
    let win = window_around(bounds, layer.width, layer.height, [wpad; 4]);
    let (ww, wh) = (win[2] - win[0], win[3] - win[1]);
    let org = doc_px_origin(layer);
    let worg = (org.0 + win[0] as i64, org.1 + win[1] as i64);
    let a0 = alpha_window(layer, win);
    let a = if spread != 0.0 { grown(&a0, ww, wh, spread) } else { a0 };
    let g = glow_map(&a, ww, wh, r, worg);
    under_window(layer, win, &g, c, op, eo);
    layer.set_dirty_rows(win[1], win[3]);
    Ok(Value::None)
}

/// Inner glow.
pub const INNER_GLOW: OpSpec = OpSpec {
    name: "inner_glow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Light glowing inward from the shape's edges (or outward from its center), clipped to the shape.",
    params: &[
        ParamSpec::length("radius", 20.0)
            .range(0.0, 1e6)
            .sweep(4.0, 60.0)
            .doc("How far the glow reaches, in document units."),
        ParamSpec::length("choke", 0.0)
            .range(0.0, 1e6)
            .sweep(0.0, 10.0)
            .doc("Thickens the glow's edge before it fades, in document units."),
        ParamSpec::choice("source", &["edge", "center"], "edge")
            .doc("Glow from the edges inward, or from the center outward."),
        ParamSpec::color("color", "#fff3c4").doc("Glow color."),
        ParamSpec::float("opacity", 0.9).range(0.0, 1.0).sweep(0.0, 1.0).doc("Opacity of the glow."),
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
    let org = doc_px_origin(layer);
    let a = grown(&alpha_of(layer), w, h, -choke);
    // Two-scale blur of `a` with transparent outside; `1 - blur(a)` is the exact blur
    // of `1 - a` with outside = 1, giving a full luminous rim even at touching edges.
    let mut near = a.clone();
    let mut far = a;
    blur1(&mut near, w, h, r * 0.35, org);
    blur1(&mut far, w, h, r * 0.85, org);
    par::rows_zip_mut(&mut near, w, &far, w, |_, nr, fr| {
        for (n, &f) in nr.iter_mut().zip(fr) {
            let inv_n = (1.0 - *n).clamp(0.0, 1.0);
            let inv_f = (1.0 - f).clamp(0.0, 1.0);
            *n = (1.4 * inv_n + 1.15 * inv_f).min(1.0);
        }
    });
    atop(layer, m, eo, |x, y| {
        let v = near[y * w + x];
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
    doc: "A crisp outline around the layer's shape at any width, outside, inside or centered on the edge, with round or sharp corners. Grows the layer's extent if the outline reaches past its edge.",
    params: &[
        ParamSpec::length("width", 4.0).range(0.0, 1e6).sweep(1.0, 30.0).doc("Outline width, in document units."),
        ParamSpec::color("color", "black").doc("Outline color."),
        ParamSpec::choice("position", &["outside", "inside", "center"], "outside")
            .doc("Where the outline sits relative to the edge."),
        ParamSpec::choice("corners", &["round", "sharp"], "round").doc("round, or sharp (mitered) at convex corners."),
        OPACITY,
        EFFECT_ONLY,
        ParamSpec::float("miter_limit", 6.0)
            .range(1.0, 50.0)
            .sweep(1.5, 12.0)
            .doc("Maximum sharp-corner reach as a multiple of the outline width."),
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
    let miter = p.f("miter_limit") as f32;
    let (hi, lo) = match pos.as_str() {
        "inside" => (0.0, -wd),
        "center" => (wd / 2.0, -wd / 2.0),
        _ => (wd, 0.0),
    };
    let layer = ctx.layer()?;
    let added = if hi > 0.0 {
        let reach = if sharp { hi * miter + 2.0 } else { hi + 2.0 };
        ensure_margin(layer, [reach; 4], "outline")?
    } else {
        [0; 4]
    };
    let (w, h) = (layer.width, layer.height);
    // The silhouette `s` (alpha scaled to peak 1) places the edge, so a translucent
    // shape is outlined like an opaque one.
    let (s, _) = silhouette(&alpha_of(layer));
    let reach = if sharp { hi.max(-lo) * miter + 2.0 } else { wd + 2.0 };
    let f = Sdf::new(&s, w, h, reach);
    let d = if sharp { f.sharp_within(miter, reach) } else { f.d };
    // Each pixel splits into the part the shape covers (`s`) and the rest. The outer
    // ring paints the uncovered part out to `hi`; the inner ring paints over the
    // covered part in from `lo`. Both meet the edge without a seam.
    let cp = c.premultiplied();
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let srow = &s[y * w..(y + 1) * w];
        let drow = &d[y * w..(y + 1) * w];
        for x in 0..w {
            let (sv, dd) = (srow[x], drow[x]);
            let outer = if hi > 0.0 { (cover(dd, hi) - sv).max(0.0) * op } else { 0.0 };
            let inner = if lo < 0.0 { (1.0 - cover(dd, lo)) * op } else { 0.0 };
            let px = &mut row[x * 4..x * 4 + 4];
            if eo {
                let k = (outer + inner * sv).min(1.0);
                for ch in 0..4 {
                    px[ch] = cp[ch] * k;
                }
            } else {
                // Inner: the outline over the shape's covered part (alpha kept for an
                // opaque shape). Outer: the outline beside it.
                let keep = 1.0 - c.a * inner;
                for ch in 0..4 {
                    px[ch] = px[ch] * keep + cp[ch] * (inner * sv + outer);
                }
            }
        }
    });
    if sharp {
        trim_added_margin(layer, added);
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
        ParamSpec::angle("light_angle", -2.356).doc("Direction the light comes from, in radians (default: top left)."),
        ParamSpec::angle("light_elevation", 0.6)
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
        ParamSpec::color("highlight_color", "white").doc("Color of the lit faces."),
        ParamSpec::float("highlight_opacity", 0.75).range(0.0, 1.0).doc("Opacity of the highlights."),
        ParamSpec::color("shadow_color", "black").doc("Color of the shaded faces."),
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
    let az = p.angle("light_angle") as f32;
    let alt = p.angle("light_elevation") as f32;
    let gloss = p.f("gloss") as f32;
    let soften = p.len("soften") as f32;
    let hc = p.color("highlight_color");
    let ho = p.f("highlight_opacity") as f32 * hc.a;
    let sc = p.color("shadow_color");
    let so = p.f("shadow_opacity") as f32 * sc.a;
    let eo = p.b("effect_only");
    let soft = soften + if chisel { 0.0 } else { size * 0.08 };
    let inside_part = side != "outside";
    let outside_part = side != "inside";
    let layer = ctx.layer()?;
    if outside_part {
        let need = size + 3.5 * soft + 2.0;
        ensure_margin(layer, [need; 4], "bevel")?;
    }
    let (w, h) = (layer.width, layer.height);
    let org = doc_px_origin(layer);
    let (a, _) = silhouette(&alpha_of(layer));
    let f = Sdf::new(&a, w, h, size + 2.0);
    // Height profile across the edge, 0 on the surface, `size * depth` at the top.
    let mut hf = vec![0.0f32; w * h];
    let scale = size * depth;
    let mode_id: u8 = match side.as_str() {
        "outside" => 1,
        "both" => 2,
        _ => 0,
    };
    par::rows_zip_mut(&mut hf, w, &f.d, w, |_, hrow, drow| {
        for (out, &d) in hrow.iter_mut().zip(drow) {
            let t = if d.is_finite() {
                match mode_id {
                    1 => 1.0 - d / size,
                    2 => 0.5 - d / (2.0 * size),
                    _ => -d / size,
                }
            } else if d < 0.0 {
                1.0
            } else {
                0.0
            }
            .clamp(0.0, 1.0);
            *out = (if chisel { t } else { 1.0 - (1.0 - t) * (1.0 - t) }) * scale;
        }
    });
    blur1(&mut hf, w, h, soft, org);
    let l = [az.cos() * alt.cos(), az.sin() * alt.cos(), alt.sin()];
    let half = [l[0], l[1], l[2] + 1.0];
    let hl_len = (half[0] * half[0] + half[1] * half[1] + half[2] * half[2]).sqrt();
    let half = [half[0] / hl_len, half[1] / hl_len, half[2] / hl_len];
    let flat_spec = pow40(half[2]);
    let inv_hi = 1.0 / (1.0 - l[2]).max(0.05);
    let inv_lo = 1.2 / l[2].max(0.2);
    // Light and shade per pixel: (highlight, shadow) strengths.
    let mut shade = vec![[0.0f32; 2]; w * h];
    par::rows_mut(&mut shade, w, |y, row| {
        let yu = y.saturating_sub(1);
        let yd = (y + 1).min(h - 1);
        let inv_dy = 1.0 / (yd - yu).max(1) as f32;
        let row_c = &hf[y * w..(y + 1) * w];
        let row_u = &hf[yu * w..(yu + 1) * w];
        let row_d = &hf[yd * w..(yd + 1) * w];
        for (x, out) in row.iter_mut().enumerate() {
            let xl = x.saturating_sub(1);
            let xr = (x + 1).min(w - 1);
            let gx = (row_c[xr] - row_c[xl]) / (xr - xl).max(1) as f32;
            let gy = (row_d[x] - row_u[x]) * inv_dy;
            if gx == 0.0 && gy == 0.0 {
                continue;
            }
            let inv_nl = 1.0 / (gx * gx + gy * gy + 1.0).sqrt();
            let (nx, ny, nz) = (-gx * inv_nl, -gy * inv_nl, inv_nl);
            let lit = nx * l[0] + ny * l[1] + nz * l[2] - l[2];
            let spec = if gloss > 0.0 {
                (pow40((nx * half[0] + ny * half[1] + nz * half[2]).max(0.0)) - flat_spec).max(0.0) * gloss * 1.5
            } else {
                0.0
            };
            let hi = (lit * inv_hi).max(0.0) + spec;
            let lo = (-lit * inv_lo).max(0.0);
            *out = [hi.min(1.0), lo.min(1.0)];
        }
    });
    if eo {
        layer.data.fill(0.0);
    }
    if inside_part && !eo {
        let (hcs, scs) = (rgb(hc), rgb(sc));
        atop(layer, BlendMode::Multiply, false, |x, y| (scs, shade[y * w + x][1] * so));
        atop(layer, BlendMode::Screen, false, |x, y| (hcs, shade[y * w + x][0] * ho));
    }
    // Effect alone, or the part of the bevel outside the shape: shading as paint. The
    // shape covers `a` of each pixel; the outside bevel paints the rest, out to `size`.
    // `so` and `ho` already hold the colors' own alpha, so the paint is opaque color.
    if eo || outside_part {
        let hp = [hc.r, hc.g, hc.b, 1.0];
        let sp = [sc.r, sc.g, sc.b, 1.0];
        par::rows_mut(&mut layer.data, w * 4, |y, row| {
            for x in 0..w {
                let i = y * w + x;
                let outer = if outside_part { (cover(f.d[i], size) - a[i]).max(0.0) } else { 0.0 };
                let region = if eo && inside_part { a[i] + outer } else { outer };
                let s = shade[i][1] * so * region;
                let hh = shade[i][0] * ho * region;
                let px = &mut row[x * 4..x * 4 + 4];
                let mut e = [0.0f32; 4];
                for c in 0..4 {
                    e[c] = hp[c] * hh + sp[c] * s * (1.0 - hh);
                }
                if eo {
                    px.copy_from_slice(&e);
                } else {
                    for c in 0..4 {
                        px[c] += e[c];
                    }
                }
            }
        });
    }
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
        ParamSpec::choice("fit", &["shape", "layer"], "shape")
            .doc("Span the shape's bounds, or the whole document (layer)."),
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
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let (x0, y0, x1, y1) = if fit_shape {
        ink_box(&alpha_of(layer), w, h)
    } else {
        let (fx, fy, fw, fh) = frame_px(layer, frame);
        (fx, fy, fx + fw, fy + fh)
    };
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
        ParamSpec::bool("linear", true)
            .doc("Average a scaled-down tile in linear light (true), like real light, or on the encoded values."),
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
    // Patterns are laid out in document pixels, so they line up across layers and
    // between a full render and a region render.
    let (ox, oy) = doc_px_origin(layer);
    let (ox, oy) = (ox as f32, oy as f32);
    if let Some(t) = tile {
        if t.width == 0 || t.height == 0 {
            return Err(Error::value("pattern_overlay: the tile layer is empty"));
        }
        let linear = p.b("linear");
        let tw_doc = t.width as f64 / t.density;
        let size = if p.is_set("size") { p.f("size") } else { tw_doc } as f32;
        let scale = t.width as f32 / (size * density);
        let mut data = t.data.clone();
        if linear {
            color::to_linear_premul(&mut data);
        }
        let sampler = Sampler::new(data, t.width, t.height, Edges::Wrap, Edges::Wrap, 12);
        let foot = scale.max(1e-6);
        atop(layer, m, eo, |x, y| {
            let (px, py) = (x as f32 + 0.5 + ox, y as f32 + 0.5 + oy);
            let (u, v) = ((px * ca + py * sa) * scale, (-px * sa + py * ca) * scale);
            let s = sampler.footprint(u, v, foot * ca, -foot * sa, foot * sa, foot * ca);
            let a = s[3].clamp(0.0, 1.0);
            let mut c = unpremul(&[s[0].max(0.0), s[1].max(0.0), s[2].max(0.0), a]);
            if linear {
                c = c.map(color::linear_to_srgb);
            }
            (c, a * op)
        });
        return Ok(Value::None);
    }
    let size_px = if p.is_set("size") { p.len("size") as f32 } else { 16.0 * density };
    let sharp = size_px / 4.0;
    let cs = rgb(c);
    let k = op * c.a;
    let seed = 0x9e37u64;
    atop(layer, m, eo, |x, y| {
        let (px, py) = (x as f32 + 0.5 + ox, y as f32 + 0.5 + oy);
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
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Long shadow

/// Long (extruded) shadow.
pub const LONG_SHADOW: OpSpec = OpSpec {
    name: "long_shadow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "A flat shadow extruded from the shape far in one direction, the classic flat-design long shadow. Grows the layer's extent if the shadow reaches past its edge.",
    params: &[
        ParamSpec::angle("shadow_angle", 0.785)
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
    let ang = p.angle("shadow_angle") as f32;
    let len = p.len("length") as f32;
    let c = p.color("color");
    let fade = p.f("fade") as f32;
    let eo = p.b("effect_only");
    let (dx, dy) = (ang.cos(), ang.sin());
    let layer = ctx.layer()?;
    ensure_margin(
        layer,
        [(-dx * len).max(0.0) + 1.0, (-dy * len).max(0.0) + 1.0, (dx * len).max(0.0) + 1.0, (dy * len).max(0.0) + 1.0],
        "long_shadow",
    )?;
    let (w, h) = (layer.width, layer.height);
    let a = alpha_of(layer);
    // Steps of one pixel along the major axis keep most shifts whole-pixel.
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
                    let mut next = v.clone();
                    par::rows_zip_mut(&mut next, w, &sh, w, |_, nr, sr| {
                        for (x, &y) in nr.iter_mut().zip(sr) {
                            *x = x.max(y * k);
                        }
                    });
                    next
                }
            });
        }
        if block * 2 <= total {
            let sh = shifted(&v, w, h, sx * block as f32, sy * block as f32, 0.0);
            let k = q.powi(block as i32);
            par::rows_zip_mut(&mut v, w, &sh, w, |_, vr, sr| {
                for (x, &y) in vr.iter_mut().zip(sr) {
                    *x = x.max(y * k);
                }
            });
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
    doc: "Turns the shape into a glowing neon sign: a bright tube along its outline (or the whole shape lit) with a white-hot core and a wide colored glow. Best over a dark background. Grows the layer's extent if the glow reaches past its edge. (To bend a glass tube along your own paths or text, use neon_tube in the glow family.)",
    params: &[
        ParamSpec::color("color", "#ff2fd0").doc("Color of the gas glow."),
        ParamSpec::length("width", 4.0).range(0.0, 1e6).sweep(1.0, 12.0).doc("Tube width, in document units."),
        ParamSpec::length("glow", 24.0).range(0.0, 1e6).sweep(4.0, 80.0).doc("Reach of the glow, in document units."),
        ParamSpec::float("strength", 1.0).range(0.0, 10.0).sweep(0.2, 2.0).doc("Brightness of the glow."),
        ParamSpec::bool("tube", true).doc("Light a tube along the outline (true) or the whole shape (false)."),
        ParamSpec::float("fill", 0.0).range(0.0, 1.0).doc("Opacity of the original shape kept beneath the light."),
        ParamSpec::bool("effect_only", false).doc("Return only the light, on a transparent layer, ignoring `fill`."),
    ],
    run: neon,
};

fn neon(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let col = crate::util::linear_rgb(p.color("color"));
    let wd = (p.len("width") as f32).max(0.5);
    let g = p.len("glow") as f32;
    let k = p.f("strength") as f32;
    let tube = p.b("tube");
    let fill = if p.b("effect_only") { 0.0 } else { p.f("fill") as f32 };
    let layer = ctx.layer()?;
    let need = wd * 0.5 + 3.5 * g + 2.0;
    let Some((bounds, _)) = ensure_margin_bounds(layer, [need; 4], "neon")? else {
        return Ok(Value::None);
    };
    let wpad = wd * 0.5 + blur_pad(g).max(1.0) + 2.0;
    let win = window_around(bounds, layer.width, layer.height, [wpad; 4]);
    let [wx0, wy0, wx1, wy1] = win;
    let (ww, wh) = (wx1 - wx0, wy1 - wy0);
    let org = doc_px_origin(layer);
    let worg = (org.0 + wx0 as i64, org.1 + wy0 as i64);

    // Run SDF, body, and core only on a tight window around the shape itself.
    let half_wd = wd * 0.5;
    let tight_pad = half_wd + 3.0;
    let t_raw = window_around(bounds, layer.width, layer.height, [tight_pad; 4]);
    let tight_win = [t_raw[0].max(wx0), t_raw[1].max(wy0), t_raw[2].min(wx1), t_raw[3].min(wy1)];
    let [tx0, ty0, tx1, ty1] = tight_win;
    let (tw, th) = (tx1 - tx0, ty1 - ty0);
    let (a_tight, _) = silhouette(&alpha_window(layer, tight_win));
    let sdf_margin = half_wd + 0.75;
    let f = doodla_core::distance::signed_distance_bounded(
        &a_tight,
        tw,
        th,
        doodla_core::distance::Edge::Coverage,
        sdf_margin,
    );
    let mut body_tight = vec![0.0f32; tw * th];
    let mut core_tight = vec![0.0f32; tw * th];
    let core_k = smoothstep(0.0, 1.0, wd / 2.0);
    let core_wd = wd / 7.0;
    if tube {
        if !f.empty {
            let (fx0, fy0, fbw, fbh) = (f.x0, f.y0, f.bw, f.bh);
            par::rows_mut(&mut body_tight[fy0 * tw..(fy0 + fbh) * tw], tw, |ry, brow| {
                let drow = &f.data[ry * fbw..(ry + 1) * fbw];
                for lx in 0..fbw {
                    brow[fx0 + lx] = cover(drow[lx].abs(), half_wd);
                }
            });
            par::rows_mut(&mut core_tight[fy0 * tw..(fy0 + fbh) * tw], tw, |ry, crow| {
                let drow = &f.data[ry * fbw..(ry + 1) * fbw];
                for lx in 0..fbw {
                    crow[fx0 + lx] = cover(drow[lx].abs(), core_wd) * core_k;
                }
            });
        }
    } else {
        body_tight.copy_from_slice(&a_tight);
        par::rows_mut(&mut core_tight, tw, |y, crow| {
            let arow = &a_tight[y * tw..(y + 1) * tw];
            for x in 0..tw {
                let av = arow[x];
                if av > 0.0 {
                    crow[x] = cover(f.at(x, y), -half_wd) * av;
                }
            }
        });
    }

    // Blur the tight near-glow only on its own smaller window, and the wide far-glow on `win`.
    let n_pad = half_wd + blur_pad(g * 0.3).max(1.0) + 2.0;
    let n_raw = window_around(bounds, layer.width, layer.height, [n_pad; 4]);
    let near_win = [n_raw[0].max(wx0), n_raw[1].max(wy0), n_raw[2].min(wx1), n_raw[3].min(wy1)];
    let [nx0, ny0, nx1, ny1] = near_win;
    let (nw, nh) = (nx1 - nx0, ny1 - ny0);
    let (near, far) = if g > 0.0 {
        let mut near = vec![0.0f32; nw * nh];
        let ox_n = tx0 - nx0;
        let oy_n = ty0 - ny0;
        for ry in 0..th {
            near[(oy_n + ry) * nw + ox_n..(oy_n + ry) * nw + ox_n + tw]
                .copy_from_slice(&body_tight[ry * tw..(ry + 1) * tw]);
        }
        blur1(&mut near, nw, nh, g * 0.3, (org.0 + nx0 as i64, org.1 + ny0 as i64));

        let mut far = vec![0.0f32; ww * wh];
        let ox_f = tx0 - wx0;
        let oy_f = ty0 - wy0;
        for ry in 0..th {
            far[(oy_f + ry) * ww + ox_f..(oy_f + ry) * ww + ox_f + tw]
                .copy_from_slice(&body_tight[ry * tw..(ry + 1) * tw]);
        }
        blur1(&mut far, ww, wh, g, worg);
        (near, far)
    } else {
        (Vec::new(), Vec::new())
    };

    // A thin tube holds little light; scale the glow so it reads at any width.
    let gain = if tube { (g / wd).sqrt().clamp(1.0, 6.0) * 0.9 } else { 1.0 };
    let kg = k * gain;
    let hot = [col[0] * 0.3 + 0.7, col[1] * 0.3 + 0.7, col[2] * 0.3 + 0.7];
    let max_col = col[0].max(col[1]).max(col[2]);
    let glow_srgb = if max_col > 1e-6 {
        let inv = 1.0 / max_col;
        [
            color::linear_to_srgb_fast((col[0] * inv).min(1.0)),
            color::linear_to_srgb_fast((col[1] * inv).min(1.0)),
            color::linear_to_srgb_fast((col[2] * inv).min(1.0)),
        ]
    } else {
        [0.0; 3]
    };
    let stride = layer.width * 4;
    let has_glow = g > 0.0;
    par::rows_mut(&mut layer.data[wy0 * stride..wy1 * stride], stride, |ry, row| {
        let y = wy0 + ry;
        let in_tight_y = y >= ty0 && y < ty1;
        let in_near_y = has_glow && y >= ny0 && y < ny1;
        let drow = &mut row[wx0 * 4..wx1 * 4];
        let frow = if has_glow { &far[ry * ww..(ry + 1) * ww] } else { &[] };
        let nrow = if in_near_y { &near[(y - ny0) * nw..(y - ny0 + 1) * nw] } else { &[] };
        for rx in 0..ww {
            let x = wx0 + rx;
            let in_tight = in_tight_y && x >= tx0 && x < tx1;
            if !in_tight {
                if !has_glow {
                    continue;
                }
                let nv = if in_near_y && x >= nx0 && x < nx1 { nrow[x - nx0] } else { 0.0 };
                let glow = (nv * 1.1 + frow[rx] * 0.7) * kg;
                let a_lin = max_col * glow;
                if a_lin <= 1e-6 {
                    // Outside `tight_win` (which encloses `bounds`), original pixels are already 0.
                    continue;
                }
                let px = &mut drow[rx * 4..rx * 4 + 4];
                if a_lin <= 1.0 {
                    px[0] = glow_srgb[0] * a_lin;
                    px[1] = glow_srgb[1] * a_lin;
                    px[2] = glow_srgb[2] * a_lin;
                    px[3] = a_lin;
                } else {
                    px[0] = color::linear_to_srgb_fast((col[0] * glow).min(1.0));
                    px[1] = color::linear_to_srgb_fast((col[1] * glow).min(1.0));
                    px[2] = color::linear_to_srgb_fast((col[2] * glow).min(1.0));
                    px[3] = 1.0;
                }
                continue;
            }
            let ti = (y - ty0) * tw + (x - tx0);
            let b = body_tight[ti];
            let glow = if has_glow {
                let nv = if in_near_y && x >= nx0 && x < nx1 { nrow[x - nx0] } else { 0.0 };
                (nv * 1.1 + frow[rx] * 0.7) * kg
            } else {
                b * 1.8 * kg
            };
            let c0 = core_tight[ti] * 1.5;
            let bm = b * 1.2 + glow;
            let l0 = col[0] * bm + hot[0] * c0;
            let l1 = col[1] * bm + hot[1] * c0;
            let l2 = col[2] * bm + hot[2] * c0;
            let a_out = l0.max(l1).max(l2).min(1.0).max(b);
            let px = &mut drow[rx * 4..rx * 4 + 4];
            let mut op = [0.0f32; 4];
            if a_out > 1e-6 {
                let inv = 1.0 / a_out;
                op[0] = color::linear_to_srgb_fast((l0 * inv).min(1.0)) * a_out;
                op[1] = color::linear_to_srgb_fast((l1 * inv).min(1.0)) * a_out;
                op[2] = color::linear_to_srgb_fast((l2 * inv).min(1.0)) * a_out;
                op[3] = a_out;
            }
            if fill > 0.0 {
                let t = (1.0 - op[3]) * fill;
                op[0] += px[0] * t;
                op[1] += px[1] * t;
                op[2] += px[2] * t;
                op[3] += px[3] * t;
            }
            px.copy_from_slice(&op);
        }
    });
    layer.set_dirty_rows(wy0, wy1);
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

    fn tight_square() -> Layer {
        let mut l = Layer::new(24, 24, 1.0);
        l.origin = (100.0, 200.0);
        for y in 0..24 {
            for x in 0..24 {
                l.set_pixel(x, y, [1.0, 1.0, 1.0, 1.0]);
            }
        }
        l
    }

    fn pair(x: f64, y: f64) -> Value {
        Value::List(vec![Value::Float(x), Value::Float(y)])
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
                let args = vec![("effect_only".to_string(), Value::Bool(eo))];
                reg.call(op.name, Target::Layer(&mut l), args, Env::default()).unwrap();
                assert!(l.data.iter().all(|v| v.is_finite()), "{}", op.name);
                assert!(l.data.chunks_exact(4).all(|p| (-1e-5..=1.0 + 1e-5).contains(&p[3])), "{}", op.name);
            }
        }
    }

    #[test]
    fn an_empty_pattern_tile_is_an_error() {
        let mut reg = Registry::new();
        register(&mut reg);
        let mut l = square();
        let tile = std::sync::Arc::new(Layer::new(0, 2, 1.0));
        let args = vec![("tile".to_string(), Value::Layer(tile))];
        let err = reg.call("pattern_overlay", Target::Layer(&mut l), args, Env::default()).unwrap_err();
        assert!(err.message.contains("empty"), "{}", err.message);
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
        call("drop_shadow", &mut l, vec![("shadow_offset", pair(6.0, 6.0)), ("blur", Value::Float(1.0))]);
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
            vec![
                ("shadow_angle", Value::Float(0.0)),
                ("length", Value::Float(10.0)),
                ("color", Value::Str("black".into())),
            ],
        );
        assert!(l.pixel(53, 30)[3] > 0.99);
        assert!(l.pixel(55, 30)[3] < 0.01);
    }

    #[test]
    fn tightly_cropped_styles_grow_extent_and_keep_alignment() {
        // Drop shadow on a zero-margin 24x24 square at (100, 200).
        let mut l = tight_square();
        call("drop_shadow", &mut l, vec![("shadow_offset", pair(10.0, 12.0)), ("blur", Value::Float(4.0))]);
        assert!(l.width > 24 && l.height > 24);
        assert!(l.origin.0 < 100.0 && l.origin.1 < 200.0);
        // Original square center at doc (112, 212) stays solid white.
        let cx = (112.0 - l.origin.0).floor() as usize;
        let cy = (212.0 - l.origin.1).floor() as usize;
        assert_eq!(l.pixel(cx, cy), [1.0, 1.0, 1.0, 1.0]);
        // Shadow extends past the original right/bottom edge (doc 124, 224) cleanly.
        let sx = (130.0 - l.origin.0).floor() as usize;
        let sy = (230.0 - l.origin.1).floor() as usize;
        assert!(l.pixel(sx, sy)[3] > 0.3, "shadow alpha at (130,230) = {}", l.pixel(sx, sy)[3]);
        // Outer edge of the grown layer fades all the way down to near zero (not clipped).
        assert!(l.pixel(l.width - 1, cy)[3] < 0.02);

        // Outer glow, outline, bevel(outside), long_shadow, neon all grow past 24x24.
        for (name, args) in [
            ("outer_glow", vec![("radius", Value::Float(10.0))]),
            ("outline", vec![("width", Value::Float(6.0)), ("color", Value::Str("red".into()))]),
            ("bevel", vec![("size", Value::Float(6.0)), ("side", Value::Str("outside".into()))]),
            ("long_shadow", vec![("shadow_angle", Value::Float(0.0)), ("length", Value::Float(20.0))]),
            ("neon", vec![("glow", Value::Float(8.0))]),
        ] {
            let mut g = tight_square();
            call(name, &mut g, args);
            assert!(g.width > 24, "{name} did not grow width");
            assert!(g.origin.0 <= 100.0 && g.origin.1 <= 200.0, "{name} bad origin {:?}", g.origin);
        }

        // Inner glow on a zero-margin square still lights the touching edges.
        let mut ig = tight_square();
        call("inner_glow", &mut ig, vec![("radius", Value::Float(6.0)), ("effect_only", Value::Bool(true))]);
        assert_eq!((ig.width, ig.height), (24, 24));
        assert!(ig.pixel(0, 12)[3] > 0.5, "inner_glow missed touching edge");
    }

    #[test]
    fn outline_sharp_respects_miter_limit() {
        // 30-degree wedge pointing left from x = 90 toward tip at (64, 64).
        let half = 15.0f32.to_radians().tan();
        let make = || {
            let mut l = Layer::new(128, 128, 1.0);
            for y in 0..128 {
                for x in 0..128 {
                    let dx = x as f32 + 0.5 - 64.0;
                    let dy = (y as f32 + 0.5 - 64.0).abs();
                    if (0.0..=40.0).contains(&dx) && dy <= dx * half {
                        l.set_pixel(x, y, [1.0, 1.0, 1.0, 1.0]);
                    }
                }
            }
            l
        };
        let mut l2 = make();
        call(
            "outline",
            &mut l2,
            vec![
                ("width", Value::Float(8.0)),
                ("corners", Value::Str("sharp".into())),
                ("color", Value::Str("red".into())),
                ("miter_limit", Value::Float(2.0)),
            ],
        );
        let mut l6 = make();
        call(
            "outline",
            &mut l6,
            vec![
                ("width", Value::Float(8.0)),
                ("corners", Value::Str("sharp".into())),
                ("color", Value::Str("red".into())),
                ("miter_limit", Value::Float(6.0)),
            ],
        );
        // 24 px left of the tip: miter=2 clips at 16 px; miter=6 reaches ~30.9 px.
        assert!(l2.pixel(40, 64)[3] < 0.05, "miter=2 should clip before 24 px");
        assert!(l6.pixel(40, 64)[3] > 0.95, "miter=6 should reach 24 px");
    }
}
