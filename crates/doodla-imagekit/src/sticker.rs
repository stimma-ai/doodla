//! Die-cut stickers: a border that follows the picture's outline, with a shadow,
//! gloss and a peeling corner.

use crate::shadow::{Shadow, Style};
use crate::util::{
    LIGHT, alpha_bounds_dual, alpha_of, blur_mask, cover, ensure_margin_with_bounds, mix3, premul, rgb, sample_mask,
    smoothstep,
};
use doodla_core::distance::edt_sq;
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
          with transparency around it. The layer grows if the border needs room. Example: `photo.sticker()`, \
          or a rounded, glossy one peeling at a corner: `photo.trim(style='rounded').sticker(gloss=0.6, peel=0.2)`.",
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
            .doc("How much of a corner peels up, as a fraction of the sticker's diagonal: 0.08 to 0.12 on a small sticker with text, 0.2 on a large plain one."),
        ParamSpec::choice("corner", &CORNERS, "bottom_right").doc("Which corner peels."),
        ParamSpec::seed("seed"),
    ],
    run: sticker_op,
};

/// Signed distance (pixels, positive inside) to the sticker outline: the subject grown
/// by `bw`, then closed by `sm` so notches fill in with round fillets.
pub fn outline(alpha: &[f32], w: usize, h: usize, bw: f32, sm: f32) -> Vec<f32> {
    let d1 = edt_sq(w, h, |x, y| alpha[y * w + x] >= 0.5);
    let smooth_sigma = 0.6 + 0.03 * bw;
    let mut s = vec![0.0f32; w * h];
    if sm <= 0.0 {
        par::rows_mut(&mut s, w, |y, row| {
            let base = y * w;
            for (x, out) in row.iter_mut().enumerate() {
                let i = base + x;
                let a = alpha[i];
                let d = d1[i];
                let e = if a >= 0.5 || (a > 0.0 && d <= 2.0) { 0.5 - a } else { d.sqrt() - 0.5 };
                *out = bw - e;
            }
        });
    } else {
        let r = bw + sm;
        let r_plus = r + 0.5;
        let r_sq = r_plus * r_plus;
        let d2 = edt_sq(w, h, |x, y| {
            let i = y * w + x;
            let a = alpha[i];
            if a >= 0.5 {
                false
            } else if a > 0.0 && d1[i] <= 2.0 {
                (0.5 - a) > r
            } else {
                d1[i] > r_sq
            }
        });
        par::rows_mut(&mut s, w, |y, row| {
            let base = y * w;
            for (x, out) in row.iter_mut().enumerate() {
                let i = base + x;
                let a = alpha[i];
                let d = d1[i];
                let is_beyond = if a >= 0.5 {
                    false
                } else if a > 0.0 && d <= 2.0 {
                    (0.5 - a) > r
                } else {
                    d > r_sq
                };
                *out = if is_beyond {
                    let e = if a > 0.0 && d <= 2.0 { 0.5 - a } else { d.sqrt() - 0.5 };
                    r - e - sm
                } else {
                    d2[i].sqrt() - 0.5 - sm
                };
            }
        });
    }
    blur_mask(&mut s, w, h, smooth_sigma);
    s
}

fn sticker_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let layer = ctx.layer()?;
    let (Some(b), b0) = alpha_bounds_dual(layer, 0.02) else { return Ok(Value::None) };
    let size = b.min_side();
    let bw = if p.is_set("border") { p.len("border") as f32 } else { 0.045 * size };
    let sm = if p.is_set("smooth") { p.len("smooth") as f32 } else { 1.5 * bw };
    let strength = p.f("shadow") as f32;
    let gloss = p.f("gloss") as f32;
    let peel = p.f("peel") as f32;
    let border = p.color("color");
    let seed = p.seed("seed");

    // Lit from the top left: the soft shadow falls mostly down and right (hardly any
    // shows above the sticker), over a tight dark line where the edge meets the page.
    let drop = Shadow {
        style: Style::Drop,
        angle: 1.15,
        distance: 0.24 * bw + 0.008 * size,
        blur: 0.22 * bw + 0.007 * size + 0.5,
        opacity: 0.44 * strength,
    };
    let reach = drop.margins();
    // Closing the outline by `sm` needs empty space beyond the grown border, or the
    // second distance transform has no outside to measure from. Past the picture's
    // diagonal a bigger radius changes nothing, so it is capped there.
    let sm = sm.min((b.w() as f32).hypot(b.h() as f32) + bw);
    // A peeled corner folds back across the fold line: the flap lands up to two flap
    // widths inward from its corner, which can carry it past the opposite sides of a
    // long, thin sticker. Its shadow is also wider than the drop shadow.
    let mut need: [f32; 4] = std::array::from_fn(|i| (bw + 2.0 + reach[i] * 2.0).max(bw + sm + 2.0));
    if peel > 0.0 {
        let (sw, sh) = (b.w() as f32 + 2.0 * bw, b.h() as f32 + 2.0 * bw);
        let flap_w = peel * sw.hypot(sh);
        // The fold normal is within about 10 degrees of the diagonal.
        let throw = 2.05 * flap_w * 0.82;
        let shadow = 3.0 * (0.11 * flap_w + 0.9 * drop.blur) + 1.05 * (0.075 * flap_w + drop.distance) + 2.0;
        let (sx_pos, sy_pos) = match p.s("corner") {
            "top_left" => (false, false),
            "top_right" => (true, false),
            "bottom_left" => (false, true),
            _ => (true, true),
        };
        let mut extra = [shadow; 4];
        extra[if sx_pos { 0 } else { 2 }] += (throw - sw).max(0.0);
        extra[if sy_pos { 1 } else { 3 }] += (throw - sh).max(0.0);
        for i in 0..4 {
            need[i] = need[i].max(bw + 2.0 + extra[i]);
        }
    }
    ensure_margin_with_bounds("sticker", layer, b0.unwrap_or(b), need)?;
    let (w, h) = (layer.width, layer.height);
    let alpha = alpha_of(layer);
    let sd = outline(&alpha, w, h, bw, sm);
    let mut cov = vec![0.0f32; w * h];
    par::rows_mut(&mut cov, w, |y, row| {
        let base = y * w;
        for (x, out) in row.iter_mut().enumerate() {
            let i = base + x;
            *out = cover(sd[i]).max(alpha[i]);
        }
    });

    // Extent of the sticker (parallel per row), for gloss and peel.
    let row_ext: Vec<(usize, usize)> = par::map(h, |y| {
        let r = &cov[y * w..(y + 1) * w];
        let lo = (0..w).find(|&x| r[x] > 0.5);
        match lo {
            Some(l) => {
                let hi = (l..w).rev().find(|&x| r[x] > 0.5).unwrap_or(l) + 1;
                (l, hi)
            }
            None => (w, 0),
        }
    });
    let (mut ix0, mut iy0, mut ix1, mut iy1) = (w, h, 0usize, 0usize);
    for (y, &(lo, hi)) in row_ext.iter().enumerate() {
        if lo < hi {
            ix0 = ix0.min(lo);
            iy0 = iy0.min(y);
            ix1 = ix1.max(hi);
            iy1 = iy1.max(y + 1);
        }
    }
    if ix1 <= ix0 {
        return Ok(Value::None);
    }
    let (x0, y0, x1, y1) = (ix0 as f32, iy0 as f32, ix1 as f32, iy1 as f32);
    let (sw, sh) = ((x1 - x0).max(1.0), (y1 - y0).max(1.0));
    let diag = sw.hypot(sh);

    // Fold line n.q = cf: everything beyond it lifts and curls back over the sticker.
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
        let row_max: Vec<f32> = par::map(iy1 - iy0, |j| {
            let y = iy0 + j;
            let py = y as f32 + 0.5;
            let row = &cov[y * w..(y + 1) * w];
            let mut c = f32::MIN;
            for x in ix0..ix1 {
                if row[x] > 0.5 {
                    c = c.max(n[0] * (x as f32 + 0.5) + n[1] * py);
                }
            }
            c
        });
        let c = row_max.into_iter().fold(f32::MIN, f32::max);
        c - flap_w
    } else {
        f32::MAX
    };

    let (kept_owned, flap, flap_shadow_wide, flap_shadow_tight, fs_off_w, fs_off_t) = if peel > 0.0 {
        let mut kbuf = vec![0.0f32; w * h];
        let mut fbuf = vec![0.0f32; w * h];
        let inv_fw = 1.0 / flap_w.max(1.0);
        par::rows_zip_mut(&mut kbuf, w, &cov, w, |y, row, crow| {
            let qy = y as f32 + 0.5;
            for (x, k) in row.iter_mut().enumerate() {
                let t = cf - (n[0] * (x as f32 + 0.5) + n[1] * qy);
                *k = crow[x] * (t + 0.5).clamp(0.0, 1.0);
            }
        });
        par::rows_mut(&mut fbuf, w, |y, row| {
            let qy = y as f32 + 0.5;
            for (x, f) in row.iter_mut().enumerate() {
                let qx = x as f32 + 0.5;
                let t = cf - (n[0] * qx + n[1] * qy);
                if t < -0.5 {
                    continue;
                }
                let tt = t.max(0.0);
                let u = (tt * inv_fw).min(1.0);
                // Slight parabolic foreshortening so the folded flap reads as curved vinyl.
                let ref_d = 2.0 * tt + 0.05 * flap_w * u * u;
                let m = sample_mask(&cov, w, h, qx + ref_d * n[0], qy + ref_d * n[1]);
                *f = m * (t + 0.5).clamp(0.0, 1.0);
            }
        });
        // Two-layer flap shadow: tight dark contact shadow near the bend + softer lifted shadow.
        let fd = 0.075 * flap_w + drop.distance;
        let off_w = (-LIGHT[0] * fd * 0.9, -LIGHT[1] * fd * 1.05);
        let off_t = (-LIGHT[0] * fd * 0.2, -LIGHT[1] * fd * 0.25);
        let mut fsw = fbuf.clone();
        blur_mask(&mut fsw, w, h, 0.11 * flap_w + drop.blur * 0.9);
        let mut fst = fbuf.clone();
        blur_mask(&mut fst, w, h, 0.025 * flap_w + 1.1);
        (Some(kbuf), fbuf, fsw, fst, off_w, off_t)
    } else {
        (None, Vec::new(), Vec::new(), Vec::new(), (0.0, 0.0), (0.0, 0.0))
    };
    let kept: &[f32] = kept_owned.as_deref().unwrap_or(&cov);

    // Blurs for drop + contact shadow (shifted on the fly during compositing to avoid extra buffers).
    let (dx, dy) = drop.offset();
    let (m_drop, m_tight) = if strength > 0.0 {
        let mut md = kept.to_vec();
        let mut mt = kept.to_vec();
        blur_mask(&mut md, w, h, drop.blur);
        blur_mask(&mut mt, w, h, 0.12 * drop.blur + 0.5);
        (md, mt)
    } else {
        (Vec::new(), Vec::new())
    };

    let border_rgb = rgb(border);
    let border_a = border.a.clamp(0.0, 1.0);
    // Clean white sticker backing (very slightly warm/tinted if border is colored).
    let back_rgb = mix3(border_rgb, [0.99, 0.99, 0.985], 0.72);
    let rim_w = (0.055 * bw).max(1.0);
    let inv_sw = 1.0 / sw;
    let inv_sh = 1.0 / sh;
    let inv_fw = 1.0 / flap_w.max(1.0);
    let has_shadow = strength > 0.0;
    let has_peel = peel > 0.0;
    let drop_op = drop.opacity;
    let tight_op = 0.42 * strength;
    // The flap's shadow on the sticker face is part of the fold's shading; the shadow it
    // throws past the sticker onto the page follows `shadow`, so 0 leaves none.
    let flap_op_w = 0.48 * strength.max(0.5);
    let flap_op_t = 0.52 * strength.max(0.55);
    let flap_op_out = 0.48 * strength;

    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let qy = y as f32 + 0.5;
        let ny_n = (qy - y0) * inv_sh;
        let base = y * w;
        for x in 0..w {
            let i = base + x;
            let qx = x as f32 + 0.5;
            let k = kept[i];
            let f = if has_peel { flap[i] } else { 0.0 };

            // Shadow under the sticker (only needed where sticker does not fully occlude).
            let mut under_a = 0.0f32;
            if k < 1.0 {
                if has_shadow {
                    let s1 = (sample_mask(&m_drop, w, h, qx - dx, qy - dy) * drop_op).clamp(0.0, 1.0);
                    let s2 = (sample_mask(&m_tight, w, h, qx - 0.12 * dx, qy - 0.12 * dy) * tight_op).clamp(0.0, 1.0);
                    under_a = 1.0 - (1.0 - s1) * (1.0 - s2);
                }
                if has_peel && flap_op_out > 0.0 {
                    let sw_v = (sample_mask(&flap_shadow_wide, w, h, qx - fs_off_w.0, qy - fs_off_w.1) * flap_op_out)
                        .clamp(0.0, 1.0);
                    under_a = 1.0 - (1.0 - under_a) * (1.0 - sw_v * 0.85);
                }
            }

            let px = &mut row[x * 4..x * 4 + 4];
            let mut out = [0.0, 0.0, 0.0, under_a];

            if k > 0.0 {
                let ia = px[3].clamp(0.0, 1.0);
                // The picture over the border material; a translucent border color lets
                // the page show through the border.
                let bk = border_a * (1.0 - ia);
                let face_a = ia + bk;
                let inv_fa = if face_a > 0.0 { 1.0 / face_a } else { 0.0 };
                let mut fc = [
                    (px[0] + border_rgb[0] * bk) * inv_fa,
                    (px[1] + border_rgb[1] * bk) * inv_fa,
                    (px[2] + border_rgb[2] * bk) * inv_fa,
                ];
                let d = sd[i];
                if d < 2.0 * rim_w && ia < 0.5 {
                    let gx = sd[base + (x + 1).min(w - 1)] - sd[base + x.saturating_sub(1)];
                    let gy = sd[(y + 1).min(h - 1) * w + x] - sd[y.saturating_sub(1) * w + x];
                    let gl = gx.hypot(gy).max(1e-6);
                    let facing = -(gx * LIGHT[0] + gy * LIGHT[1]) / gl;
                    let rim = (1.0 - d / (2.0 * rim_w)).clamp(0.0, 1.0);
                    let kk = 1.0 + rim * (0.08 * facing - 0.055);
                    fc = [fc[0] * kk, fc[1] * kk, fc[2] * kk];
                    if gloss > 0.0 && facing > 0.15 {
                        let edge_glint = gloss * 0.22 * rim * facing;
                        fc = [
                            fc[0] + (1.0 - fc[0]) * edge_glint,
                            fc[1] + (1.0 - fc[1]) * edge_glint,
                            fc[2] + (1.0 - fc[2]) * edge_glint,
                        ];
                    }
                }
                if gloss > 0.0 {
                    // Crisp, mostly transparent specular sweep strongest near the top-left corner,
                    // leaving dark areas outside the reflection untouched.
                    let nx_n = (qx - x0) * inv_sw;
                    let ax = nx_n - 0.5;
                    let ay = ny_n - 0.5;
                    let u = ax * 0.64 + ay * 0.77;
                    let v = -ax * 0.77 + ay * 0.64;
                    let uc = u + 0.26 * v * v;
                    // Strongest near the top-left light corner, fading smoothly across the sticker.
                    let corner_d = (nx_n * 0.92).hypot(ny_n * 0.95);
                    let corner_w = smoothstep(0.95, 0.02, corner_d);
                    // Crisp curved specular sweep with a soft feathered edge and subtle highlight peak.
                    let sweep = smoothstep(-0.19, -0.29, uc);
                    let crest = 0.55 + 0.45 * smoothstep(-0.56, -0.29, uc);
                    // Subtle thin bright glint tracing just inside the curved edge.
                    let glint = (-((uc + 0.295) / 0.028).powi(2)).exp() * 0.35;
                    let g = (gloss * corner_w * (0.30 * sweep * crest + 0.22 * glint)).clamp(0.0, 0.48);
                    if g > 1e-4 {
                        fc = [fc[0] + (1.0 - fc[0]) * g, fc[1] + (1.0 - fc[1]) * g, fc[2] + (1.0 - fc[2]) * g];
                    }
                }
                // The light falls off a little across the sticker, away from the top left.
                let fall = 1.0 + 0.03 * (0.5 - (0.55 * (qx - x0) * inv_sw + 0.45 * ny_n));
                fc = [fc[0] * fall, fc[1] * fall, fc[2] * fall];
                crate::util::over(&mut out, premul(fc, k * face_a));
            }

            if has_peel {
                let t = cf - (n[0] * qx + n[1] * qy);
                // Shadow cast by the curled flap onto the sticker face.
                if k > 0.0 && t > -flap_w * 0.35 {
                    let sw_v = (sample_mask(&flap_shadow_wide, w, h, qx - fs_off_w.0, qy - fs_off_w.1) * flap_op_w)
                        .clamp(0.0, 1.0);
                    let st_v = (sample_mask(&flap_shadow_tight, w, h, qx - fs_off_t.0, qy - fs_off_t.1) * flap_op_t)
                        .clamp(0.0, 1.0);
                    // Tight crease occlusion where the flap curls directly over the sticker.
                    let crease = if t > 0.0 {
                        smoothstep(0.24 * flap_w, 0.0, t) * 0.36 * sample_mask(&flap, w, h, qx, qy)
                    } else {
                        0.0
                    };
                    let fs = (1.0 - (1.0 - sw_v) * (1.0 - st_v) * (1.0 - crease)) * k;
                    if fs > 0.0 {
                        crate::util::over(&mut out, [0.0, 0.0, 0.0, fs.clamp(0.0, 0.85)]);
                    }
                }
                if f > 0.0 {
                    let u = (t * inv_fw).clamp(0.0, 1.0);
                    // White underside: darkens slightly right in the tight bend, catches a bright
                    // cylindrical curl highlight along the crest, stays crisp white toward the tip.
                    let bend_ao = 0.83 + 0.14 * smoothstep(0.0, 0.34, u);
                    let tip_grad = 1.0 - 0.04 * smoothstep(0.55, 1.0, u);
                    let curl_hi = 0.16 * (-((u - 0.24) / 0.11).powi(2)).exp();
                    let shade = bend_ao * tip_grad;
                    // Subtle edge definition where the white underside meets a light background.
                    let edge_def = 1.0 - 0.07 * smoothstep(0.95, 0.2, f);
                    let s = shade * edge_def;
                    let fc = [
                        (back_rgb[0] * s + curl_hi * (1.0 - back_rgb[0] * s)).clamp(0.0, 1.0),
                        (back_rgb[1] * s + curl_hi * (1.0 - back_rgb[1] * s)).clamp(0.0, 1.0),
                        (back_rgb[2] * s + curl_hi * (1.0 - back_rgb[2] * s)).clamp(0.0, 1.0),
                    ];
                    crate::util::over(&mut out, premul(fc, f));
                }
            }

            px.copy_from_slice(&out);
        }
    });
    Ok(Value::None)
}
