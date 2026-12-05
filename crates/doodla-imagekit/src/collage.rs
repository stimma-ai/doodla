//! Putting pictures on a page: `place` drops one picture onto a layer, rotated and
//! scaled, with a shadow; `collage` lays several out as a scatter, a stack, a jittered
//! grid or a fan.

use crate::shadow::{Shadow, Style};
use crate::util::{Bounds, blur_mask, rgb, sample, sample_mask};
use doodla_core::blend::{Composite, composite};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::{Color, Error, Layer, Result, par, rng};
use std::borrow::Cow;
use std::f64::consts::PI;

/// Shadow choices for placed pictures.
pub const SHADOWS: [&str; 4] = ["none", "drop", "contact", "lifted"];

/// Collage layouts.
pub const LAYOUTS: [&str; 4] = ["scatter", "stack", "grid", "fan"];

/// Where and how to put one picture, in the destination's document units.
#[derive(Clone, Copy, Debug)]
pub struct Placement {
    /// Center of the picture.
    pub cx: f64,
    /// Center of the picture.
    pub cy: f64,
    /// Document units on the page per document unit of the picture.
    pub scale: f64,
    /// Rotation, radians clockwise.
    pub angle: f64,
}

/// Half the width and height of a `w x h` box rotated by `angle`.
fn rotated_half(w: f64, h: f64, angle: f64) -> (f64, f64) {
    let (s, c) = angle.sin_cos();
    (0.5 * (c.abs() * w + s.abs() * h), 0.5 * (s.abs() * w + c.abs() * h))
}

/// Precomputed exact 1D box-area shrink span for one output coordinate.
struct AreaSpan {
    i0: usize,
    i1: usize,
    w0: f32,
    w1: f32,
    inv_len: f32,
}

fn area_spans(src: usize, dst: usize) -> Vec<AreaSpan> {
    let ratio = src as f64 / dst as f64;
    let inv_len = (1.0 / ratio) as f32;
    (0..dst)
        .map(|o| {
            let a = o as f64 * ratio;
            let b = (o as f64 + 1.0) * ratio;
            let i0 = (a.floor() as usize).min(src - 1);
            let i1 = ((b - 1e-12).floor() as usize).clamp(i0, src - 1);
            if i0 == i1 {
                AreaSpan { i0, i1, w0: 1.0, w1: 0.0, inv_len: 1.0 }
            } else {
                let w0 = ((i0 + 1) as f64 - a) as f32;
                let w1 = (b - i1 as f64) as f32;
                AreaSpan { i0, i1, w0, w1, inv_len }
            }
        })
        .collect()
}

/// Fast, zero-transpose separable area-average shrink for premultiplied RGBA layers.
fn shrink_area(img: &Layer, nw: usize, nh: usize) -> Layer {
    let (w, h) = (img.width, img.height);
    let xspans = area_spans(w, nw);
    let mut mid = vec![0.0f32; nw * h * 4];
    let src = &img.data;
    par::rows_mut(&mut mid, nw * 4, |y, row| {
        let srow = &src[y * w * 4..(y + 1) * w * 4];
        for (ox, sp) in xspans.iter().enumerate() {
            let p0 = sp.i0 * 4;
            if sp.i0 == sp.i1 {
                row[ox * 4..ox * 4 + 4].copy_from_slice(&srow[p0..p0 + 4]);
            } else {
                let mut acc = [srow[p0] * sp.w0, srow[p0 + 1] * sp.w0, srow[p0 + 2] * sp.w0, srow[p0 + 3] * sp.w0];
                for sx in (sp.i0 + 1)..sp.i1 {
                    let p = sx * 4;
                    acc[0] += srow[p];
                    acc[1] += srow[p + 1];
                    acc[2] += srow[p + 2];
                    acc[3] += srow[p + 3];
                }
                let p1 = sp.i1 * 4;
                acc[0] = (acc[0] + srow[p1] * sp.w1) * sp.inv_len;
                acc[1] = (acc[1] + srow[p1 + 1] * sp.w1) * sp.inv_len;
                acc[2] = (acc[2] + srow[p1 + 2] * sp.w1) * sp.inv_len;
                acc[3] = (acc[3] + srow[p1 + 3] * sp.w1) * sp.inv_len;
                row[ox * 4..ox * 4 + 4].copy_from_slice(&acc);
            }
        }
    });
    let yspans = area_spans(h, nh);
    let mut out = vec![0.0f32; nw * nh * 4];
    let stride = nw * 4;
    par::rows_mut(&mut out, stride, |oy, row| {
        let sp = &yspans[oy];
        if sp.i0 == sp.i1 {
            row.copy_from_slice(&mid[sp.i0 * stride..(sp.i0 + 1) * stride]);
        } else {
            let r0 = &mid[sp.i0 * stride..(sp.i0 + 1) * stride];
            let w0 = sp.w0;
            for i in 0..stride {
                row[i] = r0[i] * w0;
            }
            for sy in (sp.i0 + 1)..sp.i1 {
                let r = &mid[sy * stride..(sy + 1) * stride];
                for i in 0..stride {
                    row[i] += r[i];
                }
            }
            let r1 = &mid[sp.i1 * stride..(sp.i1 + 1) * stride];
            let w1 = sp.w1;
            let inv = sp.inv_len;
            for i in 0..stride {
                row[i] = (row[i] + r1[i] * w1) * inv;
            }
        }
    });
    let mut l = Layer::from_data(nw, nh, img.density * nw as f64 / w as f64, out);
    l.origin = img.origin;
    l
}

/// Bilinear sample of `l`'s alpha channel alone (zero outside).
#[inline]
fn sample_alpha(l: &Layer, x: f32, y: f32) -> f32 {
    let u = x - 0.5;
    let v = y - 0.5;
    let (w, h) = (l.width, l.height);
    if u <= -1.0 || v <= -1.0 || u >= w as f32 || v >= h as f32 {
        return 0.0;
    }
    let d = &l.data;
    if u >= 0.0 && v >= 0.0 && u < (w - 1) as f32 && v < (h - 1) as f32 {
        let xi = u as usize;
        let yi = v as usize;
        let tx = u - xi as f32;
        let ty = v - yi as f32;
        let i00 = (yi * w + xi) * 4 + 3;
        let i10 = i00 + 4;
        let i01 = i00 + w * 4;
        let i11 = i01 + 4;
        let a = d[i00] + (d[i10] - d[i00]) * tx;
        let b = d[i01] + (d[i11] - d[i01]) * tx;
        return a + (b - a) * ty;
    }
    let xi = u.floor() as isize;
    let yi = v.floor() as isize;
    let tx = u - xi as f32;
    let ty = v - yi as f32;
    let at = |ix: isize, iy: isize| -> f32 {
        if ix < 0 || iy < 0 || ix >= w as isize || iy >= h as isize {
            0.0
        } else {
            d[(iy as usize * w + ix as usize) * 4 + 3]
        }
    };
    let a = at(xi, yi) + (at(xi + 1, yi) - at(xi, yi)) * tx;
    let b = at(xi, yi + 1) + (at(xi + 1, yi + 1) - at(xi, yi + 1)) * tx;
    a + (b - a) * ty
}

/// Bounds of a 1-channel mask where values exceed `thr`.
fn mask_bounds(m: &[f32], w: usize, h: usize, thr: f32) -> Option<Bounds> {
    let rows: Vec<Option<(usize, usize)>> = par::map(h, |y| {
        let r = &m[y * w..(y + 1) * w];
        let lo = (0..w).find(|&x| r[x] > thr)?;
        let hi = (0..w).rev().find(|&x| r[x] > thr)? + 1;
        Some((lo, hi))
    });
    let mut b: Option<Bounds> = None;
    for (y, r) in rows.iter().enumerate() {
        if let Some((lo, hi)) = *r {
            b = Some(match b {
                None => Bounds { x0: lo, y0: y, x1: hi, y1: y + 1 },
                Some(b) => Bounds { x0: b.x0.min(lo), y0: b.y0, x1: b.x1.max(hi), y1: y + 1 },
            });
        }
    }
    b
}

/// Tight conservative integer range `[a, b)` within `[x_min, x_max)` where `base + step * x`
/// falls in `[lo, hi]`.
#[inline]
fn clip_interval(base: f32, step: f32, lo: f32, hi: f32, x_min: usize, x_max: usize) -> (usize, usize) {
    if x_min >= x_max {
        return (x_min, x_min);
    }
    if step.abs() < 1e-8 {
        if base >= lo && base <= hi { (x_min, x_max) } else { (x_min, x_min) }
    } else {
        let mut t0 = (lo - base) / step;
        let mut t1 = (hi - base) / step;
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        if t1 < x_min as f32 || t0 > x_max as f32 {
            return (x_min, x_min);
        }
        let a = (t0.floor().max(x_min as f32) as usize).min(x_max);
        let b = ((t1.ceil() + 1.0).min(x_max as f32).max(a as f32) as usize).min(x_max);
        (a, b)
    }
}

/// Draws `img` onto `dst` at `pl`, with an optional shadow underneath. The picture is
/// resampled once (area-averaged first when it shrinks a lot), so edges stay smooth.
pub fn place(dst: &mut Layer, img: &Layer, pl: &Placement, shadow: Option<(Style, Color)>) {
    let d = dst.density;
    let k = pl.scale * d / img.density;
    if !(k > 0.0) || img.width == 0 || img.height == 0 {
        return;
    }
    let src: Cow<Layer> = if k < 0.8 {
        let nw = ((img.width as f64 * k).round() as usize).max(1);
        let nh = ((img.height as f64 * k).round() as usize).max(1);
        Cow::Owned(shrink_area(img, nw, nh))
    } else {
        Cow::Borrowed(img)
    };
    // Remaining scale from `src` pixels to destination pixels, per axis.
    let ex = img.width as f64 * k;
    let ey = img.height as f64 * k;
    let kx = (ex / src.width as f64) as f32;
    let ky = (ey / src.height as f64) as f32;
    let (hx, hy) = rotated_half(ex, ey, pl.angle);
    let sh = shadow.map(|(st, c)| (Shadow::defaults(st, ex.min(ey) as f32), c));
    let m = sh.map(|(s, _)| s.margins()).unwrap_or([0.0; 4]);
    let tx = (pl.cx - dst.origin.0) * d;
    let ty = (pl.cy - dst.origin.1) * d;
    let x0 = (tx - hx - m[0] as f64 - 2.0).floor();
    let y0 = (ty - hy - m[1] as f64 - 2.0).floor();
    let x1 = (tx + hx + m[2] as f64 + 2.0).ceil();
    let y1 = (ty + hy + m[3] as f64 + 2.0).ceil();
    // Skip pictures entirely off the page.
    if x1 <= 0.0 || y1 <= 0.0 || x0 >= dst.width as f64 || y0 >= dst.height as f64 {
        return;
    }

    let (s, c) = (pl.angle.sin() as f32, pl.angle.cos() as f32);
    let inv_kx = 1.0 / kx;
    let inv_ky = 1.0 / ky;
    let dxx = c * inv_kx;
    let dyx = s * inv_kx;
    let dxy = -s * inv_ky;
    let dyy = c * inv_ky;
    let (scx, scy) = (src.width as f32 * 0.5, src.height as f32 * 0.5);
    let (sw_hi, sh_hi) = (src.width as f32 + 0.5, src.height as f32 + 0.5);
    let src_ref: &Layer = &src;

    let dx0 = (x0.max(0.0) as usize).min(dst.width);
    let dy0 = (y0.max(0.0) as usize).min(dst.height);
    let dx1 = (x1.min(dst.width as f64) as usize).max(dx0);
    let dy1 = (y1.min(dst.height as f64) as usize).max(dy0);
    let dw = dst.width;
    let (txf, tyf) = (tx as f32, ty as f32);

    // Fast direct-to-destination path when there is no shadow.
    let Some((sh_spec, color)) = sh else {
        if pl.angle.abs() < 1e-9 && (kx - 1.0).abs() < 1e-5 && (ky - 1.0).abs() < 1e-5 {
            let ox = tx - 0.5 * ex;
            let oy = ty - 0.5 * ey;
            if (ox - ox.round()).abs() < 1e-4 && (oy - oy.round()).abs() < 1e-4 {
                composite(
                    dst,
                    src_ref,
                    &Composite { offset: (ox.round() as i64, oy.round() as i64), ..Composite::default() },
                );
                return;
            }
        }
        par::rows_mut(&mut dst.data[dy0 * dw * 4..dy1 * dw * 4], dw * 4, |ry, row| {
            let vy = (dy0 + ry) as f32 + 0.5 - tyf;
            let base_sx = dxx * (0.5 - txf) + dyx * vy + scx;
            let base_sy = dxy * (0.5 - txf) + dyy * vy + scy;
            let (ax0, ax1) = clip_interval(base_sx, dxx, -0.5, sw_hi, dx0, dx1);
            let (rx0, rx1) = clip_interval(base_sy, dxy, -0.5, sh_hi, ax0, ax1);
            for x in rx0..rx1 {
                let xf = x as f32;
                let px = sample(src_ref, base_sx + dxx * xf, base_sy + dxy * xf);
                if px[3] > 0.0 {
                    let o = &mut row[x * 4..x * 4 + 4];
                    let k = 1.0 - px[3];
                    o[0] = px[0] + o[0] * k;
                    o[1] = px[1] + o[1] * k;
                    o[2] = px[2] + o[2] * k;
                    o[3] = px[3] + o[3] * k;
                }
            }
        });
        return;
    };

    // Because source-over is associative, `(img OVER shadow) OVER dst` equals
    // `img OVER (shadow OVER dst)`. Compute a 1-channel shadow mask (avoiding a 4-channel
    // tile allocation) and fuse both composites directly onto `dst` in one pass.
    let sc = rgb(color);
    let ca = color.a;
    if sh_spec.style == Style::Drop {
        let pad = (3.0 * sh_spec.blur + 2.0) as f64;
        let ax0 = (tx - hx - pad).floor();
        let ay0 = (ty - hy - pad).floor();
        let ax1 = (tx + hx + pad).ceil();
        let ay1 = (ty + hy + pad).ceil();
        let (aw, ah) = ((ax1 - ax0) as usize, (ay1 - ay0) as usize);
        let mut alpha = vec![0.0f32; aw * ah];
        let (cxa, cya) = ((tx - ax0) as f32, (ty - ay0) as f32);
        par::rows_mut(&mut alpha, aw, |y, row| {
            let vy = y as f32 + 0.5 - cya;
            let base_sx = dxx * (0.5 - cxa) + dyx * vy + scx;
            let base_sy = dxy * (0.5 - cxa) + dyy * vy + scy;
            let (sx0, sx1) = clip_interval(base_sx, dxx, -0.5, sw_hi, 0, aw);
            let (rx0, rx1) = clip_interval(base_sy, dxy, -0.5, sh_hi, sx0, sx1);
            for x in rx0..rx1 {
                let xf = x as f32;
                row[x] = sample_alpha(src_ref, base_sx + dxx * xf, base_sy + dxy * xf);
            }
        });
        blur_mask(&mut alpha, aw, ah, sh_spec.blur);
        let (sdx, sdy) = sh_spec.offset();
        let op = sh_spec.opacity;
        let (ax0f, ay0f) = (ax0 as f32, ay0 as f32);
        par::rows_mut(&mut dst.data[dy0 * dw * 4..dy1 * dw * 4], dw * 4, |ry, row| {
            let y = dy0 + ry;
            let yf = y as f32 + 0.5;
            let vy = yf - tyf;
            let base_sx = dxx * (0.5 - txf) + dyx * vy + scx;
            let base_sy = dxy * (0.5 - txf) + dyy * vy + scy;
            let (ix0, ix1) = clip_interval(base_sx, dxx, -0.5, sw_hi, dx0, dx1);
            let (rx0, rx1) = clip_interval(base_sy, dxy, -0.5, sh_hi, ix0, ix1);
            let my = yf - ay0f - sdy;
            for x in dx0..dx1 {
                let o = &mut row[x * 4..x * 4 + 4];
                if x >= rx0 && x < rx1 {
                    let xf = x as f32;
                    let px = sample(src_ref, base_sx + dxx * xf, base_sy + dxy * xf);
                    if px[3] >= 1.0 {
                        o.copy_from_slice(&px);
                        continue;
                    }
                    let sm = (sample_mask(&alpha, aw, ah, xf + 0.5 - ax0f - sdx, my) * op).clamp(0.0, 1.0) * ca;
                    if sm > 0.0 {
                        let ks = 1.0 - sm;
                        let s0 = sc[0] * sm + o[0] * ks;
                        let s1 = sc[1] * sm + o[1] * ks;
                        let s2 = sc[2] * sm + o[2] * ks;
                        let s3 = sm + o[3] * ks;
                        let ki = 1.0 - px[3];
                        o[0] = px[0] + s0 * ki;
                        o[1] = px[1] + s1 * ki;
                        o[2] = px[2] + s2 * ki;
                        o[3] = px[3] + s3 * ki;
                    } else if px[3] > 0.0 {
                        let ki = 1.0 - px[3];
                        o[0] = px[0] + o[0] * ki;
                        o[1] = px[1] + o[1] * ki;
                        o[2] = px[2] + o[2] * ki;
                        o[3] = px[3] + o[3] * ki;
                    }
                } else {
                    let sm = (sample_mask(&alpha, aw, ah, x as f32 + 0.5 - ax0f - sdx, my) * op).clamp(0.0, 1.0) * ca;
                    if sm > 0.0 {
                        let ks = 1.0 - sm;
                        o[0] = sc[0] * sm + o[0] * ks;
                        o[1] = sc[1] * sm + o[1] * ks;
                        o[2] = sc[2] * sm + o[2] * ks;
                        o[3] = sm + o[3] * ks;
                    }
                }
            }
        });
        return;
    }

    let (tw, th) = ((x1 - x0) as usize, (y1 - y0) as usize);
    let mut alpha = vec![0.0f32; tw * th];
    let (cxt, cyt) = ((tx - x0) as f32, (ty - y0) as f32);
    par::rows_mut(&mut alpha, tw, |y, row| {
        let vy = y as f32 + 0.5 - cyt;
        let base_sx = dxx * (0.5 - cxt) + dyx * vy + scx;
        let base_sy = dxy * (0.5 - cxt) + dyy * vy + scy;
        let (sx0, sx1) = clip_interval(base_sx, dxx, -0.5, sw_hi, 0, tw);
        let (rx0, rx1) = clip_interval(base_sy, dxy, -0.5, sh_hi, sx0, sx1);
        for x in rx0..rx1 {
            let xf = x as f32;
            row[x] = sample_alpha(src_ref, base_sx + dxx * xf, base_sy + dxy * xf);
        }
    });
    let mask = if sh_spec.style == Style::Lifted {
        mask_bounds(&alpha, tw, th, 0.02).map(|b| sh_spec.mask(&alpha, tw, th, b))
    } else {
        Some(sh_spec.mask(&alpha, tw, th, Bounds { x0: 0, y0: 0, x1: tw, y1: th }))
    };
    let (x0i, y0i) = (x0 as isize, y0 as isize);
    let mref = mask.as_deref();
    par::rows_mut(&mut dst.data[dy0 * dw * 4..dy1 * dw * 4], dw * 4, |ry, row| {
        let y = dy0 + ry;
        let vy = y as f32 + 0.5 - tyf;
        let base_sx = dxx * (0.5 - txf) + dyx * vy + scx;
        let base_sy = dxy * (0.5 - txf) + dyy * vy + scy;
        let (ix0, ix1) = clip_interval(base_sx, dxx, -0.5, sw_hi, dx0, dx1);
        let (rx0, rx1) = clip_interval(base_sy, dxy, -0.5, sh_hi, ix0, ix1);
        let mrow = mref.map(|m| {
            let my = (y as isize - y0i) as usize;
            &m[my * tw..(my + 1) * tw]
        });
        for x in dx0..dx1 {
            let o = &mut row[x * 4..x * 4 + 4];
            if x >= rx0 && x < rx1 {
                let xf = x as f32;
                let px = sample(src_ref, base_sx + dxx * xf, base_sy + dxy * xf);
                if px[3] >= 1.0 {
                    o.copy_from_slice(&px);
                    continue;
                }
                let sm = mrow.map(|r| r[(x as isize - x0i) as usize] * ca).unwrap_or(0.0);
                if sm > 0.0 {
                    let ks = 1.0 - sm;
                    let s0 = sc[0] * sm + o[0] * ks;
                    let s1 = sc[1] * sm + o[1] * ks;
                    let s2 = sc[2] * sm + o[2] * ks;
                    let s3 = sm + o[3] * ks;
                    let ki = 1.0 - px[3];
                    o[0] = px[0] + s0 * ki;
                    o[1] = px[1] + s1 * ki;
                    o[2] = px[2] + s2 * ki;
                    o[3] = px[3] + s3 * ki;
                } else if px[3] > 0.0 {
                    let ki = 1.0 - px[3];
                    o[0] = px[0] + o[0] * ki;
                    o[1] = px[1] + o[1] * ki;
                    o[2] = px[2] + o[2] * ki;
                    o[3] = px[3] + o[3] * ki;
                }
            } else if let Some(mr) = mrow {
                let sm = mr[(x as isize - x0i) as usize] * ca;
                if sm > 0.0 {
                    let ks = 1.0 - sm;
                    o[0] = sc[0] * sm + o[0] * ks;
                    o[1] = sc[1] * sm + o[1] * ks;
                    o[2] = sc[2] * sm + o[2] * ks;
                    o[3] = sm + o[3] * ks;
                }
            }
        }
    });
}

fn shadow_choice(p: &Params, name: &str, color: Color) -> Option<(Style, Color)> {
    Style::from_name(p.s(name)).map(|s| (s, color))
}

/// Drops one picture onto a layer.
pub const PASTE: OpSpec = OpSpec {
    name: "paste",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Draws another picture onto this layer, centered at (x, y) or where it already sits in the document, \
          rotated and scaled, with an optional shadow. The layer keeps its size.",
    params: &[
        ParamSpec::layer("image").required().doc("The picture to place."),
        ParamSpec::length("x", 0.0)
            .optional()
            .doc("Center of the picture, in document units. Default: where the picture already sits in the document."),
        ParamSpec::length("y", 0.0)
            .optional()
            .doc("Center of the picture, in document units. Default: where the picture already sits in the document."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Width on the page in document units. Default: the picture's own width times scale."),
        ParamSpec::float("scale", 1.0)
            .range(0.0, 100.0)
            .sweep(0.1, 2.0)
            .doc("Size relative to the picture's own size."),
        ParamSpec::angle("angle", 0.0).sweep(-0.5, 0.5).doc("Rotation, clockwise."),
        ParamSpec::choice("shadow", &SHADOWS, "none").doc("none, drop, contact or lifted."),
        ParamSpec::color("shadow_color", "black").doc("Shadow color."),
    ],
    run: paste_op,
};

fn paste_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let img = p.layer("image").cloned().ok_or_else(|| Error::type_("paste: image must be a Layer"))?;
    let own_w = img.width as f64 / img.density;
    let scale = if p.is_set("width") { p.f("width") / own_w } else { p.f("scale") };
    let e = img.extent();
    let cx = if p.is_set("x") { p.f("x") } else { e.x + 0.5 * e.w };
    let cy = if p.is_set("y") { p.f("y") } else { e.y + 0.5 * e.h };
    let pl = Placement { cx, cy, scale, angle: p.angle("angle") };
    let sh = shadow_choice(p, "shadow", p.color("shadow_color"));
    place(ctx.layer()?, &img, &pl, sh);
    Ok(Value::None)
}

/// Lays several pictures out on one page.
pub const COLLAGE: OpSpec = OpSpec {
    name: "collage",
    family: "imagekit",
    kind: OpKind::Constructor,
    doc: "Lays pictures out on a new layer: scatter (loose overlapping pile), stack (squared-up pile), grid \
          (jittered contact sheet) or fan (spread like a hand of cards). Seeded rotation, offsets and sizes; the \
          page is sized to fit unless size= or like= gives one.",
    params: &[
        ParamSpec::new("images", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::Required)
            .doc("A list of Layers, drawn in order (the last on top)."),
        ParamSpec::choice("layout", &LAYOUTS, "scatter").doc("scatter, stack, grid or fan."),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Longer side of each picture in document units. Default: the first picture's longer side."),
        ParamSpec::length("gap", 0.0).optional().range(0.0, 1.0e6).doc("Space between grid cells. Default: size / 8."),
        ParamSpec::int("columns", 0).range(0.0, 1000.0).doc("Grid columns; 0 picks a near-square grid."),
        ParamSpec::angle("rotation", 0.0)
            .optional()
            .range(0.0, PI)
            .doc("Largest tilt (for fan: the step between pictures). Default depends on the layout."),
        ParamSpec::float("jitter", 0.3).range(0.0, 1.0).sweep(0.0, 1.0).doc("How loose the layout is, 0..1."),
        ParamSpec::float("overlap", 0.25).range(0.0, 0.9).sweep(0.0, 0.6).doc("How much scattered pictures overlap."),
        ParamSpec::choice("shadow", &SHADOWS, "drop").doc("Shadow under each picture: none, drop, contact or lifted."),
        ParamSpec::color("background", "transparent").doc("Page color."),
        ParamSpec::seed("seed"),
    ],
    run: collage_op,
};

fn images_of(v: &Value) -> Result<Vec<std::sync::Arc<Layer>>> {
    let Value::List(items) = v else {
        return Err(Error::type_(format!("collage: images expects a list of Layers, got {}", v.type_name())));
    };
    if items.is_empty() {
        return Err(Error::value("collage: images is empty"));
    }
    items
        .iter()
        .enumerate()
        .map(|(i, it)| match it {
            Value::Layer(l) if l.width > 0 && l.height > 0 => Ok(l.clone()),
            Value::Layer(_) => Err(Error::value(format!("collage: images[{i}] is empty"))),
            v => Err(Error::type_(format!("collage: images[{i}] is {}, not a Layer", v.type_name()))),
        })
        .collect()
}

/// The layout knobs, resolved.
struct Knobs {
    layout: usize,
    size: f64,
    gap: f64,
    columns: usize,
    rotation: f64,
    jitter: f64,
    overlap: f64,
    seed: u64,
}

/// Picture placements for `dims` (document width and height of each picture),
/// relative to an arbitrary origin.
fn arrange(dims: &[(f64, f64)], k: &Knobs) -> Vec<Placement> {
    let n = dims.len();
    let mut r = rng::rng(k.seed, 0xc011a6e);
    let sym = |r: &mut rng::Rng, a: f64| a * (2.0 * r.f64() - 1.0);
    let fit = |i: usize, f: f64| k.size * f / dims_long(dims, i);
    let (j, rot) = (k.jitter, k.rotation);
    match LAYOUTS[k.layout] {
        "grid" => {
            let cols = if k.columns > 0 { k.columns } else { (n as f64).sqrt().ceil() as usize };
            let pitch = k.size + k.gap;
            let nudge = j * 0.16 * k.size;
            let scale_jit = (0.20 * j).min(0.18);
            (0..n)
                .map(|i| Placement {
                    cx: (i % cols) as f64 * pitch + sym(&mut r, nudge),
                    cy: (i / cols) as f64 * pitch + sym(&mut r, nudge),
                    scale: fit(i, 1.0 + sym(&mut r, scale_jit)),
                    angle: sym(&mut r, rot),
                })
                .collect()
        }
        "stack" => {
            // Loose hand-gathered stack: lower prints peek out from under the top one,
            // with varied sizes and angles so it reads as real prints rather than cloned cards.
            let nudge = (0.30 * j).min(0.24) * k.size;
            let scale_jit = (0.30 * j).min(0.22);
            (0..n)
                .map(|i| {
                    let top = i + 1 == n;
                    let spread = if top { 0.4 } else { 1.0 };
                    Placement {
                        cx: sym(&mut r, nudge * spread),
                        cy: sym(&mut r, nudge * spread),
                        scale: fit(i, 1.0 + sym(&mut r, scale_jit)),
                        // The top picture sits nearly square.
                        angle: sym(&mut r, rot) * if top { 0.32 } else { 1.0 },
                    }
                })
                .collect()
        }
        "fan" => {
            let step = rot.min(2.6 / (n.max(2) - 1) as f64);
            // Cards pivot about a point below the hand, with hand-fanned radial slip,
            // angular wobble and scale variation.
            let radius = 0.85 * k.size;
            let slip_amp = (0.22 * j).min(0.16) * k.size;
            let scale_jit = (0.28 * j).min(0.20);
            (0..n)
                .map(|i| {
                    let t = (i as f64 - 0.5 * (n - 1) as f64) * step + sym(&mut r, 0.45 * j * step);
                    let rr = radius + sym(&mut r, slip_amp);
                    let drift = sym(&mut r, 0.05 * j * k.size);
                    Placement {
                        cx: rr * t.sin() + drift,
                        cy: radius - rr * t.cos() + sym(&mut r, 0.05 * j * k.size),
                        scale: fit(i, 1.0 + sym(&mut r, scale_jit)),
                        angle: t,
                    }
                })
                .collect()
        }
        _ => {
            // Scatter: one spot per cell of a staggered grid whose pitch shrinks with
            // overlap; the spots are nudged, scaled and shuffled so no grid shows through.
            let cols = (n as f64 * 1.3).sqrt().ceil().max(1.0) as usize;
            let pitch = k.size * (1.0 - k.overlap) * 1.05;
            let nudge = (0.95 * j).min(0.55) * pitch;
            let scale_jit = (0.55 * j).min(0.32);
            let mut spots: Vec<(f64, f64)> = (0..n)
                .map(|i| {
                    let row = i / cols;
                    let stagger = if row % 2 == 1 { 0.5 * pitch } else { 0.0 };
                    (
                        (i % cols) as f64 * pitch + stagger + sym(&mut r, nudge),
                        row as f64 * pitch * 0.9 + sym(&mut r, nudge),
                    )
                })
                .collect();
            for i in (1..n).rev() {
                let s = r.below(i as u64 + 1) as usize;
                spots.swap(i, s);
            }
            spots
                .into_iter()
                .enumerate()
                .map(|(i, (cx, cy))| Placement {
                    cx,
                    cy,
                    scale: fit(i, 1.0 + sym(&mut r, scale_jit)),
                    angle: sym(&mut r, rot),
                })
                .collect()
        }
    }
}

fn dims_long(dims: &[(f64, f64)], i: usize) -> f64 {
    dims[i].0.max(dims[i].1)
}

fn collage_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let imgs = images_of(p.get("images"))?;
    let dims: Vec<(f64, f64)> =
        imgs.iter().map(|l| (l.width as f64 / l.density, l.height as f64 / l.density)).collect();
    let layout = LAYOUTS.iter().position(|l| *l == p.s("layout")).unwrap_or(0);
    let size = if p.is_set("size") { p.f("size") } else { dims_long(&dims, 0) };
    if !(size > 0.0) {
        return Err(Error::value("collage: size must be positive"));
    }
    let default_rot = [22.0f64, 15.0, 5.0, 14.0][layout].to_radians();
    let knobs = Knobs {
        layout,
        size,
        gap: if p.is_set("gap") { p.f("gap") } else { size / 8.0 },
        columns: p.i("columns").max(0) as usize,
        rotation: if p.is_set("rotation") { p.angle("rotation") } else { default_rot },
        jitter: p.f("jitter"),
        overlap: p.f("overlap"),
        seed: p.seed("seed"),
    };
    let places = arrange(&dims, &knobs);
    // Bounds of every rotated picture.
    let (mut bx0, mut by0, mut bx1, mut by1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (pl, &(w, h)) in places.iter().zip(&dims) {
        let (hx, hy) = rotated_half(w * pl.scale, h * pl.scale, pl.angle);
        bx0 = bx0.min(pl.cx - hx);
        by0 = by0.min(pl.cy - hy);
        bx1 = bx1.max(pl.cx + hx);
        by1 = by1.max(pl.cy + hy);
    }
    let given = ctx.extent.w > 0.0 && ctx.extent.h > 0.0;
    let density = if given { ctx.density } else { imgs[0].density };
    let margin = 0.14 * size;
    let (pw, ph) =
        if given { (ctx.extent.w, ctx.extent.h) } else { (bx1 - bx0 + 2.0 * margin, by1 - by0 + 2.0 * margin) };
    // Center the arrangement on the page.
    let (ox, oy) = (0.5 * pw - 0.5 * (bx0 + bx1), 0.5 * ph - 0.5 * (by0 + by1));
    let w = ((pw * density).round() as usize).max(1);
    let h = ((ph * density).round() as usize).max(1);
    if w.saturating_mul(h) > 400_000_000 {
        return Err(Error::value(format!("collage: the page would be {w} x {h} pixels; pass a smaller size")));
    }
    let mut page = Layer::filled(w, h, density, p.color("background"));
    if given {
        page.origin = (ctx.extent.x, ctx.extent.y);
    }
    let sh = shadow_choice(p, "shadow", Color::parse("black")?);
    for (pl, img) in places.iter().zip(&imgs) {
        let at = Placement { cx: pl.cx + ox + page.origin.0, cy: pl.cy + oy + page.origin.1, ..*pl };
        place(&mut page, img, &at, sh);
    }
    Ok(Value::Layer(std::sync::Arc::new(page)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::alpha_bounds;

    #[test]
    fn place_centers_the_picture() {
        let mut dst = Layer::new(100, 100, 1.0);
        let img = Layer::filled(20, 10, 1.0, Color::parse("red").unwrap());
        place(&mut dst, &img, &Placement { cx: 50.0, cy: 50.0, scale: 1.0, angle: 0.0 }, None);
        let b = alpha_bounds(&dst, 0.5).unwrap();
        assert_eq!((b.x0, b.y0, b.x1, b.y1), (40, 45, 60, 55));
    }
}
