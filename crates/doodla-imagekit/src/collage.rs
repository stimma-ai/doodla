//! Putting pictures on a page: `place` drops one picture onto a layer, rotated and
//! scaled, with a shadow; `collage` lays several out as a scatter, a stack, a jittered
//! grid or a fan.

use crate::shadow::{Shadow, Style};
use crate::util::{Bounds, blur_mask, rgb, sample, sample_mask};
use doodla_core::blend::{Composite, composite};
use doodla_core::color::{linear_to_srgb_fast, to_linear_premul};
use doodla_core::op::{Env, OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Target, Value};
use doodla_core::{Color, Error, Layer, Result, par, rng};
use std::borrow::Cow;
use std::f64::consts::PI;

/// Shadow choices for placed pictures.
pub const SHADOWS: [&str; 4] = ["none", "drop", "contact", "lifted"];

/// Collage layouts.
pub const LAYOUTS: [&str; 5] = ["scatter", "stack", "grid", "fan", "scrapbook"];
/// Shadow choices for collages: auto is lifted for a scrapbook, drop otherwise.
pub const COLLAGE_SHADOWS: [&str; 5] = ["auto", "none", "drop", "contact", "lifted"];
/// Ways to hold a placed photo down.
pub const FIXES: [&str; 6] = ["none", "tape", "tapes", "corners", "pin", "clip"];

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

/// A copy of `img` in premultiplied linear light, copied and converted in one parallel pass.
fn linear_copy(img: &Layer) -> Layer {
    const CHUNK: usize = 4 * 8192;
    let mut data = vec![0.0f32; img.data.len()];
    let src = &img.data;
    par::chunks_mut(&mut data, CHUNK, |i, c| {
        c.copy_from_slice(&src[i * CHUNK..i * CHUNK + c.len()]);
        to_linear_premul(c);
    });
    let mut out = Layer::from_data(img.width, img.height, img.density, data);
    out.origin = img.origin;
    out
}

/// Premultiplied linear-light pixel back to premultiplied sRGB.
#[inline]
fn encode(px: [f32; 4]) -> [f32; 4] {
    let a = px[3];
    if a <= 0.0 {
        return [0.0; 4];
    }
    let inv = 1.0 / a;
    [
        linear_to_srgb_fast((px[0] * inv).max(0.0)) * a,
        linear_to_srgb_fast((px[1] * inv).max(0.0)) * a,
        linear_to_srgb_fast((px[2] * inv).max(0.0)) * a,
        a,
    ]
}

/// Draws `img` onto `dst` at `pl`, with an optional shadow underneath. The picture is
/// resampled once (area-averaged first when it shrinks a lot), so edges stay smooth.
/// With `linear`, the resampling averages light (linear RGB) and the result is
/// composited in sRGB like everything else. Refuses a shadow tile that would be
/// absurdly large.
pub fn place(dst: &mut Layer, img: &Layer, pl: &Placement, shadow: Option<(Style, Color)>, linear: bool) -> Result<()> {
    let d = dst.density;
    let k = pl.scale * d / img.density;
    if !(k > 0.0) || img.width == 0 || img.height == 0 {
        return Ok(());
    }
    // An unrotated, unscaled picture on whole pixels is copied, not resampled.
    let whole = shadow.is_none() && pl.angle.abs() < 1e-9 && ((k - 1.0).abs() < 1e-5) && {
        let ox = (pl.cx - dst.origin.0) * d - 0.5 * img.width as f64;
        let oy = (pl.cy - dst.origin.1) * d - 0.5 * img.height as f64;
        (ox - ox.round()).abs() < 1e-4 && (oy - oy.round()).abs() < 1e-4
    };
    let linear = linear && !whole;
    let src: Cow<Layer> = if k < 0.8 {
        let nw = ((img.width as f64 * k).round() as usize).max(1);
        let nh = ((img.height as f64 * k).round() as usize).max(1);
        if linear { Cow::Owned(shrink_area(&linear_copy(img), nw, nh)) } else { Cow::Owned(shrink_area(img, nw, nh)) }
    } else if linear {
        Cow::Owned(linear_copy(img))
    } else {
        Cow::Borrowed(img)
    };
    let enc = move |px: [f32; 4]| if linear { encode(px) } else { px };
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
        return Ok(());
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
                return Ok(());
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
                let px = enc(sample(src_ref, base_sx + dxx * xf, base_sy + dxy * xf));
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
        return Ok(());
    };

    // Because source-over is associative, `(img OVER shadow) OVER dst` equals
    // `img OVER (shadow OVER dst)`. Compute a 1-channel shadow mask (avoiding a 4-channel
    // tile allocation) and fuse both composites directly onto `dst` in one pass.
    let sc = rgb(color);
    let ca = color.a;
    if sh_spec.style == Style::Drop {
        let pad = (3.0 * sh_spec.blur + 2.0) as f64;
        let (sdx, sdy) = sh_spec.offset();
        // The tile only needs to cover what its blur and offset can carry onto `dst`.
        let (cx_lo, cy_lo) = (-(sdx.abs() as f64) - pad, -(sdy.abs() as f64) - pad);
        let (cx_hi, cy_hi) = (dst.width as f64 - cx_lo, dst.height as f64 - cy_lo);
        let ax0 = (tx - hx - pad).floor().max(cx_lo.floor());
        let ay0 = (ty - hy - pad).floor().max(cy_lo.floor());
        let ax1 = (tx + hx + pad).ceil().min(cx_hi.ceil()).max(ax0 + 1.0);
        let ay1 = (ty + hy + pad).ceil().min(cy_hi.ceil()).max(ay0 + 1.0);
        let (aw, ah) = ((ax1 - ax0) as usize, (ay1 - ay0) as usize);
        crate::util::check_raster("paste", "shadow tile", aw, ah)?;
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
                    let px = enc(sample(src_ref, base_sx + dxx * xf, base_sy + dxy * xf));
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
        return Ok(());
    }

    // Contact shadows are blurs, so the tile only needs to reach what they can carry onto
    // `dst`. A lifted shadow's corners depend on the whole picture, so it is clipped only
    // when the picture is far larger than the page.
    let reach = (m.iter().fold(0.0f32, |a, &v| a.max(v)) as f64 + 2.0).ceil();
    let whole_ok = crate::util::check_raster("paste", "shadow tile", (x1 - x0) as usize, (y1 - y0) as usize).is_ok();
    let (x0, y0, x1, y1) = if sh_spec.style == Style::Lifted && whole_ok {
        (x0, y0, x1, y1)
    } else {
        let (cx0, cy0) = (x0.max(-reach), y0.max(-reach));
        (cx0, cy0, x1.min(dst.width as f64 + reach).max(cx0 + 1.0), y1.min(dst.height as f64 + reach).max(cy0 + 1.0))
    };
    let (tw, th) = ((x1 - x0) as usize, (y1 - y0) as usize);
    crate::util::check_raster("paste", "shadow tile", tw, th)?;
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
                let px = enc(sample(src_ref, base_sx + dxx * xf, base_sy + dxy * xf));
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
    Ok(())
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
            .geo(doodla_core::op::Geo::X)
            .doc("Center of the picture, in document units. Default: where the picture already sits in the document."),
        ParamSpec::length("y", 0.0)
            .optional()
            .geo(doodla_core::op::Geo::Y)
            .doc("Center of the picture, in document units. Default: where the picture already sits in the document."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Width on the page in document units. Default: the picture's own width times scale."),
        ParamSpec::float("scale", 1.0)
            .range(0.0, 100.0)
            .sweep(0.1, 2.0)
            .doc("Size relative to the picture's own size."),
        ParamSpec::angle("angle", 0.0).sweep(-0.5, 0.5).geo(doodla_core::op::Geo::Angle).doc("Rotation, clockwise."),
        ParamSpec::choice("shadow", &SHADOWS, "none").doc("none, drop, contact or lifted."),
        ParamSpec::color("shadow_color", "black").doc("Shadow color."),
        ParamSpec::bool("linear", true).doc("Resample in linear light (true), so fine detail keeps its brightness."),
        ParamSpec::choice("blend", &doodla_core::BlendMode::NAMES, "normal")
            .doc("How the picture combines with the layer: normal, multiply (grime, shadows, ink), screen (light), overlay, and the other standard modes."),
        ParamSpec::float("opacity", 1.0).range(0.0, 1.0).sweep(0.0, 1.0).doc("Opacity of the pasted picture, 0..1."),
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
    let mode = doodla_core::BlendMode::parse(p.s("blend"))?;
    let opacity = p.f("opacity") as f32;
    let dst = ctx.layer()?;
    if mode == doodla_core::BlendMode::Normal && opacity >= 1.0 {
        place(dst, &img, &pl, sh, p.b("linear"))?;
        return Ok(Value::None);
    }
    // Place on a clear copy of the grid, then blend that onto the layer.
    let mut tmp = Layer::new(dst.width, dst.height, dst.density);
    tmp.origin = dst.origin;
    place(&mut tmp, &img, &pl, sh, p.b("linear"))?;
    let opts = doodla_core::blend::Composite { mode, opacity, ..Default::default() };
    doodla_core::blend::composite(dst, &tmp, &opts);
    Ok(Value::None)
}

/// The page footprint of a placed photo, in document units.
pub struct PhotoGeom {
    /// Center.
    pub cx: f64,
    /// Center.
    pub cy: f64,
    /// Width and height on the page, before rotation.
    pub w: f64,
    /// Height on the page.
    pub h: f64,
    /// Rotation, radians clockwise.
    pub angle: f64,
}

impl PhotoGeom {
    /// The footprint of `img` placed at `pl`.
    pub fn of(img: &Layer, pl: &Placement) -> Self {
        let (w, h) = (img.width as f64 / img.density * pl.scale, img.height as f64 / img.density * pl.scale);
        Self { cx: pl.cx, cy: pl.cy, w, h, angle: pl.angle }
    }
    /// A point given in the photo's own frame (origin at its center) on the page.
    fn at(&self, u: f64, v: f64) -> (f64, f64) {
        let (s, c) = self.angle.sin_cos();
        (self.cx + u * c - v * s, self.cy + u * s + v * c)
    }
}

fn arg(name: &str, v: Value) -> (String, Value) {
    (name.to_string(), v)
}

fn deg(a: f64) -> Value {
    Value::Str(format!("{}deg", a.to_degrees()))
}

/// Holds a placed photo down: `fix` is one of [`FIXES`].
pub fn fix_photo(dst: &mut Layer, g: &PhotoGeom, fix: &str, seed: u64, env: Env) -> Result<()> {
    let mut reg = Registry::new();
    crate::register(&mut reg);
    let mut r = rng::rng(seed, 0xf1c5);
    let mut sym = |a: f64| a * (2.0 * r.f64() - 1.0);
    let short = g.w.min(g.h);
    let env = Env { density: dst.density, ..env };
    let mut call = |op: &str, args: Vec<(String, Value)>| reg.call(op, Target::Layer(&mut *dst), args, env).map(|_| ());
    match fix {
        "tape" => {
            // Real masking tape, narrower on a small photo; a strip a few widths long.
            let tw = (24.0 / 25.4 * env.inch).min(0.2 * g.w);
            let (x, y) = g.at(sym(0.08 * g.w), -0.5 * g.h + sym(0.02 * g.h));
            call(
                "tape",
                vec![
                    arg("x", Value::Float(x)),
                    arg("y", Value::Float(y)),
                    arg("angle", deg(g.angle + sym(0.12))),
                    arg("width", Value::Float(tw)),
                    arg("length", Value::Float((3.4 + sym(0.5)) * tw)),
                    arg("seed", Value::Int((seed & 0xffff) as i64)),
                ],
            )
        }
        "tapes" => {
            let tw = (19.0 / 25.4 * env.inch).min(0.15 * short);
            for (k, side) in [-1.0f64, 1.0].into_iter().enumerate() {
                let (x, y) = g.at(side * (0.5 * g.w - 0.25 * tw), -0.5 * g.h + 0.25 * tw);
                let a = g.angle + side * std::f64::consts::FRAC_PI_4 + sym(0.14);
                call(
                    "tape",
                    vec![
                        arg("x", Value::Float(x)),
                        arg("y", Value::Float(y)),
                        arg("angle", deg(a)),
                        arg("width", Value::Float(tw)),
                        arg("length", Value::Float((2.8 + sym(0.4)) * tw)),
                        arg("seed", Value::Int(((seed >> (8 * k)) & 0xffff) as i64)),
                    ],
                )?;
            }
            Ok(())
        }
        "corners" => call(
            "photo_corners",
            vec![
                arg("x", Value::Float(g.cx - 0.5 * g.w)),
                arg("y", Value::Float(g.cy - 0.5 * g.h)),
                arg("width", Value::Float(g.w)),
                arg("height", Value::Float(g.h)),
                arg("angle", deg(g.angle)),
            ],
        ),
        "pin" => {
            let (x, y) = g.at(sym(0.06 * g.w), -0.5 * g.h + 0.07 * g.h);
            let mut a = vec![arg("x", Value::Float(x)), arg("y", Value::Float(y))];
            // A real pin, unless the photo is tiny.
            let real = 11.0 / 25.4 * env.inch;
            if real > 0.2 * short {
                a.push(arg("size", Value::Float(0.2 * short)));
            }
            call("push_pin", a)
        }
        "clip" => {
            let (x, y) = g.at(-0.22 * g.w + sym(0.05 * g.w), -0.5 * g.h + 0.06 * short);
            let mut a = vec![
                arg("x", Value::Float(x)),
                arg("y", Value::Float(y)),
                arg("angle", deg(g.angle + std::f64::consts::FRAC_PI_2 + sym(0.08))),
            ];
            let real = 33.0 / 25.4 * env.inch;
            if real > 0.45 * short {
                a.push(arg("size", Value::Float(0.45 * short)));
            }
            call("paper_clip", a)
        }
        _ => Ok(()),
    }
}

/// The fixing for picture `i` of a scrapbook.
fn scrap_fix(seed: u64, i: usize) -> &'static str {
    let h = rng::hash1(seed ^ 0x5c4a_f1c5, i as i64);
    ["tape", "corners", "tapes", "pin", "tape", "clip"][(h % 6) as usize]
}

/// Turns picture `i` of a scrapbook into a keepsake: a white-border print, an instant
/// photo, a torn scrap or a deckle-edged snapshot.
fn scrap_treat(img: &Layer, i: usize, seed: u64, env: Env) -> Result<Layer> {
    let mut reg = Registry::new();
    crate::register(&mut reg);
    let mut l = img.clone();
    let h = rng::hash1(seed ^ 0x7e47, i as i64);
    let s = Value::Int((h & 0xffff) as i64);
    let env = Env { density: l.density, ..env };
    let call =
        |l: &mut Layer, op: &str, args: Vec<(String, Value)>| reg.call(op, Target::Layer(l), args, env).map(|_| ());
    match h % 4 {
        0 => call(&mut l, "frame", vec![arg("style", Value::Str("print".into())), arg("seed", s)])?,
        1 => call(&mut l, "frame", vec![arg("style", Value::Str("instant".into())), arg("seed", s)])?,
        2 => call(&mut l, "trim", vec![arg("style", Value::Str("torn".into())), arg("seed", s)])?,
        _ => {
            // A vintage snapshot: an aged white border with a deckled outer edge.
            call(
                &mut l,
                "frame",
                vec![arg("style", Value::Str("print".into())), arg("age", Value::Float(0.45)), arg("seed", s.clone())],
            )?;
            call(&mut l, "trim", vec![arg("style", Value::Str("deckle".into())), arg("seed", s)])?;
        }
    }
    Ok(l)
}

/// Lays a photo on a page like a print on a desk.
pub const PLACE_PHOTO: OpSpec = OpSpec {
    name: "place_photo",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Lays a photo on this layer the way a print lies on a desk: turned a little (seeded), with the shadow of \
          a print whose corners lift off the surface, and optionally held down with tape, photo corners, a push \
          pin or a paper clip. Examples: `p.place_photo(photo, x=300, y=200)`; tape it to the page with \
          `p.place_photo(photo, x=300, y=200, fix='tape')`.",
    params: &[
        ParamSpec::layer("image").required().doc("The photo (frame or trim it first for a print, instant photo or torn scrap)."),
        ParamSpec::length("x", 0.0)
            .optional()
            .geo(doodla_core::op::Geo::X)
            .doc("Center of the photo, in document units. Default: where the photo already sits in the document."),
        ParamSpec::length("y", 0.0)
            .optional()
            .geo(doodla_core::op::Geo::Y)
            .doc("Center of the photo, in document units. Default: where the photo already sits in the document."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Width on the page in document units. Default: the photo's own width."),
        ParamSpec::angle("angle", 0.0)
            .optional()
            .geo(doodla_core::op::Geo::Angle)
            .doc("Rotation, clockwise. Default: a seeded 1.5 to 5 degrees either way."),
        ParamSpec::choice("shadow", &COLLAGE_SHADOWS, "auto")
            .doc("auto (contact when held by photo corners, lifted otherwise), none, drop, contact or lifted."),
        ParamSpec::choice("fix", &FIXES, "none")
            .doc("What holds it down: none, tape (a strip across the top), tapes (one over each top corner), corners, pin or clip."),
        ParamSpec::bool("linear", true).doc("Resample in linear light (true), so fine detail keeps its brightness."),
        ParamSpec::seed("seed"),
    ],
    run: place_photo_op,
};

fn place_photo_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let img = p.layer("image").cloned().ok_or_else(|| Error::type_("place_photo: image must be a Layer"))?;
    let seed = p.seed("seed");
    let own_w = img.width as f64 / img.density;
    let scale = if p.is_set("width") { p.f("width") / own_w } else { 1.0 };
    let e = img.extent();
    let cx = if p.is_set("x") { p.f("x") } else { e.x + 0.5 * e.w };
    let cy = if p.is_set("y") { p.f("y") } else { e.y + 0.5 * e.h };
    let angle = if p.is_set("angle") {
        p.angle("angle")
    } else {
        let mut r = rng::rng(seed, 0x9a7e);
        let m = (1.5 + 3.5 * r.f64()).to_radians();
        if r.f64() < 0.5 { -m } else { m }
    };
    let fix = p.s("fix").to_string();
    let sh = match p.s("shadow") {
        "auto" if fix == "corners" => Some((Style::Contact, Color::BLACK)),
        "auto" => Some((Style::Lifted, Color::BLACK)),
        s => Style::from_name(s).map(|st| (st, Color::BLACK)),
    };
    let pl = Placement { cx, cy, scale, angle };
    let env = Env { density: ctx.density, inch: ctx.inch, seed, ..Env::default() };
    let dst = ctx.layer()?;
    place(dst, &img, &pl, sh, p.b("linear"))?;
    fix_photo(dst, &PhotoGeom::of(&img, &pl), &fix, seed, env)?;
    Ok(Value::None)
}

/// Lays several pictures out on one page.
pub const COLLAGE: OpSpec = OpSpec {
    name: "collage",
    family: "imagekit",
    kind: OpKind::Constructor,
    doc: "Lays pictures out on a new layer: scatter (loose overlapping pile), stack (squared-up pile), grid \
          (jittered contact sheet), fan (spread like a hand of cards) or scrapbook (prints, instant photos and \
          torn scraps, taped, cornered and pinned). Seeded rotation, offsets and sizes. The page is centered on \
          like= when given, on the document inside a program, and otherwise sized to fit the pictures and their \
          shadows. Example: `p.paper('kraft'); p.paste(dd.collage([photo, photo, photo], layout='scrapbook'))`.",
    params: &[
        ParamSpec::new("images", doodla_core::op::ParamKind::Any, doodla_core::op::DefaultValue::Required)
            .doc("A list of Layers, drawn in order (the last on top)."),
        ParamSpec::choice("layout", &LAYOUTS, "scatter").doc(
            "scatter, stack, grid, fan, or scrapbook (each picture made a print, instant photo or torn \
             scrap and held down with tape, corners or a pin).",
        ),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(0.0, 1.0e6)
            .doc("Longer side of each picture in document units. Default: the first picture's longer side."),
        ParamSpec::length("gap", 0.0).optional().range(0.0, 1.0e6).doc("Space between grid cells. Default: size / 8."),
        ParamSpec::int("columns", 0)
            .range(0.0, 1000.0)
            .sweep(0.0, 4.0)
            .doc("Grid columns; 0 picks a near-square grid."),
        ParamSpec::angle("rotation", 0.0)
            .optional()
            .range(0.0, PI)
            .doc("Largest tilt (for fan: the step between pictures). Default depends on the layout."),
        ParamSpec::float("jitter", 0.3).range(0.0, 1.0).sweep(0.0, 1.0).doc("How loose the layout is, 0..1."),
        ParamSpec::float("overlap", 0.25).range(0.0, 0.9).sweep(0.0, 0.6).doc("How much scattered pictures overlap."),
        ParamSpec::choice("shadow", &COLLAGE_SHADOWS, "auto").doc(
            "Shadow under each picture: auto (lifted for scrapbook, drop otherwise), none, drop, contact or lifted.",
        ),
        ParamSpec::color("background", "transparent").doc("Page color."),
        ParamSpec::layer("like").optional().doc("A Layer whose size, position and density the page takes."),
        ParamSpec::bool("linear", true).doc("Resample in linear light (true), so fine detail keeps its brightness."),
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
    /// Width over height of the page the layout is for.
    aspect: f64,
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
        "scrapbook" => {
            // Rows as even as the count allows, shaped to the page, each keepsake nudged,
            // turned and shuffled so no grid shows; a little overlap, so each still shows.
            let pic_aspect = dims.iter().map(|&(w, h)| w / h.max(1e-9)).sum::<f64>() / n as f64;
            // `size` is the longer side; space rows and columns by the typical footprint.
            let (fw, fh) = if pic_aspect >= 1.0 { (1.0, 1.0 / pic_aspect) } else { (pic_aspect, 1.0) };
            let px = k.size * fw * (1.12 - 0.5 * k.overlap);
            let py = k.size * fh * (1.12 - 0.5 * k.overlap);
            // The row count whose block is shaped most like the page.
            let rows = (1..=n)
                .min_by(|&a, &b| {
                    let shape =
                        |r: usize| ((n.div_ceil(r) as f64 * px) / (r as f64 * py) / k.aspect.max(0.1)).ln().abs();
                    shape(a).total_cmp(&shape(b))
                })
                .unwrap_or(1);
            let (base, extra) = (n / rows, n % rows);
            let nudge = (0.5 * j).min(0.3) * 0.25 * k.size;
            let scale_jit = (0.4 * j).min(0.22);
            let mut spots = Vec::with_capacity(n);
            for row in 0..rows {
                let c = base + usize::from(row < extra);
                let shift = if row % 2 == 1 { 0.18 * px } else { -0.18 * px };
                for col in 0..c {
                    spots.push((
                        (col as f64 - 0.5 * (c as f64 - 1.0)) * px + shift + sym(&mut r, nudge),
                        row as f64 * py + sym(&mut r, nudge),
                    ));
                }
            }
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
            // Scatter (and scrapbook, with less overlap so each keepsake can be seen): one
            // spot per cell of a staggered grid whose pitch shrinks with
            // overlap; the spots are nudged, scaled and shuffled so no grid shows through.
            let cols = (n as f64 * 1.3).sqrt().ceil().max(1.0) as usize;
            let overlap = if LAYOUTS[k.layout] == "scrapbook" { 0.5 * k.overlap } else { k.overlap };
            let pitch = k.size * (1.0 - overlap) * 1.05;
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
    let default_rot = [22.0f64, 15.0, 5.0, 14.0, 9.0][layout].to_radians();
    let knobs = Knobs {
        layout,
        size,
        gap: if p.is_set("gap") { p.f("gap") } else { size / 8.0 },
        columns: p.i("columns").max(0) as usize,
        rotation: if p.is_set("rotation") { p.angle("rotation") } else { default_rot },
        jitter: p.f("jitter"),
        overlap: p.f("overlap"),
        seed: p.seed("seed"),
        aspect: 1.3,
    };
    let scrap = LAYOUTS[layout] == "scrapbook";
    let sh = match p.s("shadow") {
        "auto" if scrap => Some((Style::Lifted, Color::BLACK)),
        "auto" => Some((Style::Drop, Color::BLACK)),
        s => Style::from_name(s).map(|st| (st, Color::BLACK)),
    };
    // A scrapbook first turns each picture into a print, an instant photo or a torn scrap.
    let env = Env { density: ctx.density, inch: ctx.inch, seed: knobs.seed, ..Env::default() };
    let imgs: Vec<std::sync::Arc<Layer>> = if scrap {
        imgs.iter()
            .enumerate()
            .map(|(i, l)| scrap_treat(l, i, knobs.seed, env).map(std::sync::Arc::new))
            .collect::<Result<_>>()?
    } else {
        imgs
    };
    let dims: Vec<(f64, f64)> =
        imgs.iter().map(|l| (l.width as f64 / l.density, l.height as f64 / l.density)).collect();
    let like = p.layer("like").cloned();
    let mut knobs = knobs;
    // A scrapbook on a given page (like=, or the document) fills it unless size= is given.
    let page_given =
        like.as_ref().map(|l| l.extent()).or_else(|| (ctx.extent.w > 0.0 && ctx.extent.h > 0.0).then_some(ctx.canvas));
    if let Some(pg) = page_given {
        knobs.aspect = pg.w / pg.h;
    }
    let mut places = arrange(&dims, &knobs);
    if let (true, false, Some(pg)) = (scrap, p.is_set("size"), page_given) {
        let (mut x0, mut y0, mut x1, mut y1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
        for (pl, &(w, h)) in places.iter().zip(&dims) {
            let (hx, hy) = rotated_half(w * pl.scale, h * pl.scale, pl.angle);
            x0 = x0.min(pl.cx - hx);
            y0 = y0.min(pl.cy - hy);
            x1 = x1.max(pl.cx + hx);
            y1 = y1.max(pl.cy + hy);
        }
        // Positions and sizes both scale with `size`, so one ratio fits the page.
        let k = (0.84 * pg.w / (x1 - x0)).min(0.84 * pg.h / (y1 - y0));
        if k.is_finite() && k > 0.0 {
            knobs.size *= k;
            knobs.gap *= k;
            places = arrange(&dims, &knobs);
        }
    }
    let size = knobs.size;
    // The page: like=, else the document (inside a program), else sized to fit.
    let in_program = ctx.extent.w > 0.0 && ctx.extent.h > 0.0;
    let density = match &like {
        Some(l) => l.density,
        None if in_program => ctx.density,
        None => imgs[0].density,
    };
    // Bounds of every rotated picture, and of its shadow.
    let (mut bx0, mut by0, mut bx1, mut by1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    let (mut sx0, mut sy0, mut sx1, mut sy1) = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    for (pl, &(w, h)) in places.iter().zip(&dims) {
        let (hx, hy) = rotated_half(w * pl.scale, h * pl.scale, pl.angle);
        bx0 = bx0.min(pl.cx - hx);
        by0 = by0.min(pl.cy - hy);
        bx1 = bx1.max(pl.cx + hx);
        by1 = by1.max(pl.cy + hy);
        // The same margins `place` reserves, in document units.
        let m = sh.map_or([0.0; 4], |(st, _)| {
            let px = (w.min(h) * pl.scale * density) as f32;
            Shadow::defaults(st, px).margins().map(|v| (v as f64 + 2.0) / density)
        });
        sx0 = sx0.min(pl.cx - hx - m[0]);
        sy0 = sy0.min(pl.cy - hy - m[1]);
        sx1 = sx1.max(pl.cx + hx + m[2]);
        sy1 = sy1.max(pl.cy + hy + m[3]);
    }
    let (page, alloc) = if let Some(l) = &like {
        (l.extent(), l.extent())
    } else if in_program {
        // Centered on the whole document; only the part being rendered is allocated, so a
        // region render shows exactly what the full render has there.
        (ctx.canvas, ctx.extent)
    } else {
        let margin = 0.14 * size;
        let x0 = (bx0 - margin).min(sx0);
        let y0 = (by0 - margin).min(sy0);
        let x1 = (bx1 + margin).max(sx1);
        let y1 = (by1 + margin).max(sy1);
        // Keep the pictures centered: grow the tighter side to match the looser one.
        let (cx, cy) = (0.5 * (bx0 + bx1), 0.5 * (by0 + by1));
        let hw = (cx - x0).max(x1 - cx);
        let hh = (cy - y0).max(y1 - cy);
        let r = doodla_core::Rect::new(0.0, 0.0, 2.0 * hw, 2.0 * hh);
        (r, r)
    };
    // Center the arrangement on the page.
    let (ox, oy) = (page.x + 0.5 * page.w - 0.5 * (bx0 + bx1), page.y + 0.5 * page.h - 0.5 * (by0 + by1));
    let w = (alloc.w * density).round().clamp(1.0, 1.0e12) as usize;
    let h = (alloc.h * density).round().clamp(1.0, 1.0e12) as usize;
    crate::util::check_raster("collage", "page", w, h)?;
    let mut page_layer = Layer::filled(w, h, density, p.color("background"));
    page_layer.origin = (alloc.x, alloc.y);
    let linear = p.b("linear");
    let env = Env { density, inch: ctx.inch, seed: knobs.seed, ..Env::default() };
    for (i, (pl, img)) in places.iter().zip(&imgs).enumerate() {
        let at = Placement { cx: pl.cx + ox, cy: pl.cy + oy, ..*pl };
        place(&mut page_layer, img, &at, sh, linear)?;
        if scrap {
            let fix = scrap_fix(knobs.seed, i);
            let geom = PhotoGeom::of(img, &at);
            fix_photo(&mut page_layer, &geom, fix, rng::hash1(knobs.seed, 0x5c4a + i as i64), env)?;
        }
    }
    Ok(Value::Layer(std::sync::Arc::new(page_layer)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::util::alpha_bounds;

    #[test]
    fn place_centers_the_picture() {
        let mut dst = Layer::new(100, 100, 1.0);
        let img = Layer::filled(20, 10, 1.0, Color::parse("red").unwrap());
        place(&mut dst, &img, &Placement { cx: 50.0, cy: 50.0, scale: 1.0, angle: 0.0 }, None, true).unwrap();
        let b = alpha_bounds(&dst, 0.5).unwrap();
        assert_eq!((b.x0, b.y0, b.x1, b.y1), (40, 45, 60, 55));
    }
}
