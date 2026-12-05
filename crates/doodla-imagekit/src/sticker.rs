//! Die-cut stickers: a border that follows the picture's outline, with a shadow,
//! gloss and a peeling corner.

use crate::dist::edt_sq;
use crate::shadow::{Shadow, Style};
use crate::util::{
    LIGHT, alpha_bounds, alpha_of, blur_mask, cast, cover, ensure_margin, mix3, premul, rgb, sample_mask, screen_into,
};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::{Result, par, rng};

/// Corner names for the peel.
pub const CORNERS: [&str; 4] = ["top_left", "top_right", "bottom_left", "bottom_right"];

/// The sticker op.
pub const STICKER: OpSpec = OpSpec {
    name: "sticker",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Turns the picture into a die-cut sticker: a border that follows its outline with smooth, rounded \
          contours, a soft shadow, and optionally a glossy sheen and a peeling corner. Works best on a cutout \
          with transparency around it. The layer grows if the border needs room.",
    params: &[
        ParamSpec::length("border", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .sweep(0.0, 40.0)
            .doc("Border width in document units. Default: 4.5% of the picture's shorter side."),
        ParamSpec::color("color", "white").doc("Border color."),
        ParamSpec::length("smooth", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .sweep(0.0, 60.0)
            .doc("How far notches in the outline are filled in, in document units. Default: 1.5 times the border."),
        ParamSpec::float("shadow", 0.6).range(0.0, 1.0).sweep(0.0, 1.0).doc("Shadow strength; 0 for none."),
        ParamSpec::float("gloss", 0.0).range(0.0, 1.0).sweep(0.0, 1.0).doc("Strength of a glossy sheen."),
        ParamSpec::float("peel", 0.0)
            .range(0.0, 0.6)
            .sweep(0.0, 0.4)
            .doc("How much of a corner peels up, as a fraction of the sticker's diagonal."),
        ParamSpec::choice("corner", &CORNERS, "bottom_right").doc("Which corner peels."),
        ParamSpec::seed("seed"),
    ],
    run: sticker_op,
};

/// Signed distance (pixels, positive inside) to the sticker outline: the subject grown
/// by `bw`, then closed by `sm` so notches fill in with round fillets.
pub fn outline(alpha: &[f32], w: usize, h: usize, bw: f32, sm: f32) -> Vec<f32> {
    let inside: Vec<bool> = alpha.iter().map(|&a| a >= 0.5).collect();
    let d1 = edt_sq(&inside, w, h);
    let e1: Vec<f32> = d1
        .iter()
        .zip(alpha)
        .map(|(&d, &a)| if a >= 0.5 || (a > 0.0 && d <= 2.0) { 0.5 - a } else { d.sqrt() - 0.5 })
        .collect();
    let smooth_sigma = 0.6 + 0.03 * bw;
    let mut s: Vec<f32> = if sm <= 0.0 {
        e1.iter().map(|&e| bw - e).collect()
    } else {
        let r = bw + sm;
        let beyond: Vec<bool> = e1.iter().map(|&e| e > r).collect();
        let d2 = edt_sq(&beyond, w, h);
        d2.iter().zip(&e1).map(|(&d, &e)| if e > r { r - e - sm } else { d.sqrt() - 0.5 - sm }).collect()
    };
    blur_mask(&mut s, w, h, smooth_sigma);
    s
}

fn sticker_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let layer = ctx.layer()?;
    let Some(b) = alpha_bounds(layer, 0.02) else { return Ok(Value::None) };
    let size = b.min_side();
    let bw = if p.is_set("border") { p.len("border") as f32 } else { 0.045 * size };
    let sm = if p.is_set("smooth") { p.len("smooth") as f32 } else { 1.5 * bw };
    let strength = p.f("shadow") as f32;
    let gloss = p.f("gloss") as f32;
    let peel = p.f("peel") as f32;
    let border = p.color("color");
    let seed = p.seed("seed");

    let drop = Shadow {
        style: Style::Drop,
        angle: 1.2,
        distance: 0.15 * bw + 0.006 * size,
        blur: 0.3 * bw + 0.01 * size + 0.5,
        opacity: 0.5 * strength,
    };
    let reach = drop.margins();
    let need: [f32; 4] = std::array::from_fn(|i| bw + 2.0 + reach[i] * 2.0);
    ensure_margin(layer, need);
    let (w, h) = (layer.width, layer.height);
    let alpha = alpha_of(layer);
    let sd = outline(&alpha, w, h, bw, sm);
    let cov: Vec<f32> = sd.iter().zip(&alpha).map(|(&s, &a)| cover(s).max(a)).collect();

    // Extent of the sticker, for gloss and peel.
    let (mut x0, mut y0, mut x1, mut y1) = (w as f32, h as f32, 0.0f32, 0.0f32);
    for y in 0..h {
        for x in 0..w {
            if cov[y * w + x] > 0.5 {
                x0 = x0.min(x as f32);
                y0 = y0.min(y as f32);
                x1 = x1.max(x as f32 + 1.0);
                y1 = y1.max(y as f32 + 1.0);
            }
        }
    }
    if x1 <= x0 {
        return Ok(Value::None);
    }
    let diag = (x1 - x0).hypot(y1 - y0);
    let (cx, cy) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));

    // The fold line n.q = cf: everything beyond it lifts and folds back over the sticker.
    let corner = p.s("corner");
    let (sx, sy) = match corner {
        "top_left" => (-1.0f32, -1.0f32),
        "top_right" => (1.0, -1.0),
        "bottom_left" => (-1.0, 1.0),
        _ => (1.0, 1.0),
    };
    let mut r = rng::rng(seed, 0x57_1c);
    let theta = sy.atan2(sx) + (r.f32() - 0.5) * 0.35;
    let n = [theta.cos(), theta.sin()];
    let flap_w = peel * diag;
    let cf = if peel > 0.0 {
        let mut c = f32::MIN;
        for y in 0..h {
            for x in 0..w {
                if cov[y * w + x] > 0.5 {
                    c = c.max(n[0] * (x as f32 + 0.5) + n[1] * (y as f32 + 0.5));
                }
            }
        }
        c - flap_w
    } else {
        f32::MAX
    };

    let mut kept = vec![0.0f32; w * h];
    let mut flap = vec![0.0f32; w * h];
    let mut fold_t = vec![0.0f32; w * h];
    par::rows_mut(&mut kept, w, |y, row| {
        for (x, k) in row.iter_mut().enumerate() {
            let q = [x as f32 + 0.5, y as f32 + 0.5];
            let t = if peel > 0.0 { cf - (n[0] * q[0] + n[1] * q[1]) } else { 1.0e9 };
            *k = cov[y * w + x] * (t + 0.5).clamp(0.0, 1.0);
        }
    });
    if peel > 0.0 {
        par::rows_zip_mut(&mut flap, w, &kept, w, |y, row, _| {
            for (x, f) in row.iter_mut().enumerate() {
                let q = [x as f32 + 0.5, y as f32 + 0.5];
                let t = cf - (n[0] * q[0] + n[1] * q[1]);
                if t < -0.5 {
                    continue;
                }
                let tt = t.max(0.0);
                let m = sample_mask(&cov, w, h, q[0] + 2.0 * tt * n[0], q[1] + 2.0 * tt * n[1]);
                *f = m * (t + 0.5).clamp(0.0, 1.0);
            }
        });
        par::rows_mut(&mut fold_t, w, |y, row| {
            for (x, t) in row.iter_mut().enumerate() {
                *t = cf - (n[0] * (x as f32 + 0.5) + n[1] * (y as f32 + 0.5));
            }
        });
    }

    // Shadows: the sticker lies flat; the flap is lifted, so its shadow is wider and softer.
    let (dx, dy) = drop.offset();
    let mut under = drop.mask(&kept, w, h, crate::util::Bounds::of(layer));
    screen_into(&mut under, &cast(&kept, w, h, 0.2 * dx, 0.2 * dy, 0.25 * drop.blur, 0.35 * strength));
    let flap_shadow = if peel > 0.0 {
        let fd = 0.05 * flap_w + drop.distance;
        cast(&flap, w, h, fd * 0.5, fd, 0.12 * flap_w + drop.blur, 0.45 * strength.max(0.4))
    } else {
        Vec::new()
    };
    if peel > 0.0 {
        screen_into(&mut under, &flap_shadow);
    }

    let border_rgb = rgb(border);
    let back_rgb = mix3(border_rgb, [0.86, 0.86, 0.85], 0.45);
    let rim_w = (0.05 * bw).max(1.0);
    let gdir = {
        let (gx, gy) = (1.0f32, 0.8f32);
        let l = gx.hypot(gy);
        [gx / l, gy / l]
    };
    let src = layer.data.clone();
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let px = &mut row[x * 4..x * 4 + 4];
            let mut out = [0.0, 0.0, 0.0, under[i].clamp(0.0, 1.0)];
            let k = kept[i];
            if k > 0.0 {
                let s = &src[i * 4..i * 4 + 4];
                let ia = s[3].clamp(0.0, 1.0);
                let mut fc = [
                    s[0] + border_rgb[0] * (1.0 - ia),
                    s[1] + border_rgb[1] * (1.0 - ia),
                    s[2] + border_rgb[2] * (1.0 - ia),
                ];
                let d = sd[i];
                if d < 2.0 * rim_w && ia < 0.5 {
                    let gx = sd[y * w + (x + 1).min(w - 1)] - sd[y * w + x.saturating_sub(1)];
                    let gy = sd[(y + 1).min(h - 1) * w + x] - sd[y.saturating_sub(1) * w + x];
                    let gl = gx.hypot(gy).max(1e-6);
                    let facing = -(gx * LIGHT[0] + gy * LIGHT[1]) / gl;
                    let rim = (1.0 - d / (2.0 * rim_w)).clamp(0.0, 1.0);
                    let kk = 1.0 + rim * (0.08 * facing - 0.06);
                    fc = [fc[0] * kk, fc[1] * kk, fc[2] * kk];
                }
                if gloss > 0.0 {
                    let u = ((x as f32 + 0.5 - cx) * gdir[0] + (y as f32 + 0.5 - cy) * gdir[1]) / diag;
                    let g = gloss
                        * (0.5 * (-((u + 0.16) / 0.11).powi(2)).exp()
                            + 0.35 * (-((u - 0.03) / 0.022).powi(2)).exp()
                            + 0.15 * (0.25 - u).clamp(0.0, 0.6));
                    let g = g.clamp(0.0, 0.9);
                    fc = [fc[0] + (1.0 - fc[0]) * g, fc[1] + (1.0 - fc[1]) * g, fc[2] + (1.0 - fc[2]) * g];
                }
                crate::util::over(&mut out, premul(fc, k));
            }
            if peel > 0.0 {
                let fs = flap_shadow[i] * 0.6 * k;
                if fs > 0.0 {
                    crate::util::over(&mut out, [0.0, 0.0, 0.0, fs]);
                }
                let f = flap[i];
                if f > 0.0 {
                    let u = (fold_t[i] / flap_w.max(1.0)).clamp(0.0, 1.0);
                    let shade =
                        0.78 + 0.17 * (1.0 - (1.0 - u) * (1.0 - u)) + 0.06 * (-((u - 0.3) / 0.12).powi(2)).exp();
                    crate::util::over(
                        &mut out,
                        premul([back_rgb[0] * shade, back_rgb[1] * shade, back_rgb[2] * shade], f),
                    );
                }
            }
            px.copy_from_slice(&out);
        }
    });
    Ok(Value::None)
}
