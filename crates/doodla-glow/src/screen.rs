//! The glass face of a display tube, laid over what is drawn on it.

use crate::beam::color3;
use crate::input;
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Result, par};

/// The face of a display tube.
pub const TUBE_FACE: OpSpec = OpSpec {
    name: "tube_face",
    family: "glow",
    kind: OpKind::Filter,
    doc: "Turns what is drawn into the picture on a display tube: a rounded, slightly curved glass face \
          darkening toward its edges, the faint glow of its phosphor, a window reflected in the glass, \
          optional scanlines, shadow mask or aperture grille, an oscilloscope graticule, and a bezel.",
    params: &[
        ParamSpec::new("region", ParamKind::Any, doodla_core::op::DefaultValue::None)
            .doc("(x, y, width, height) of the tube, bezel included; default the whole document."),
        ParamSpec::length("bezel", 0.0).range(0.0, 1e6).sweep(0.0, 80.0).doc("Width of the frame around the glass."),
        ParamSpec::color("bezel_color", "#161616").doc("Color of the frame (and of the corners outside the glass)."),
        ParamSpec::length("corner", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Corner radius of the glass; default a gentle rounding."),
        ParamSpec::float("curvature", 0.5)
            .range(0.0, 2.0)
            .sweep(0.0, 1.5)
            .doc("How strongly the bulging glass darkens toward its edges."),
        ParamSpec::color("phosphor", "#0c1611").doc("Dim glow of the phosphor and glass where nothing is drawn."),
        ParamSpec::float("reflection", 0.25)
            .range(0.0, 3.0)
            .sweep(0.0, 1.0)
            .doc("Strength of the window reflected in the glass."),
        ParamSpec::choice("raster", &["none", "scanlines", "shadow_mask", "aperture_grille"], "none")
            .doc("Fine structure of a raster tube."),
        ParamSpec::length("pitch", 4.0)
            .range(1e-3, 1e6)
            .sweep(2.0, 12.0)
            .doc("Spacing of the scanlines or phosphor dots."),
        ParamSpec::float("raster_strength", 0.6)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How visible the raster structure is."),
        ParamSpec::int("graticule", 0)
            .range(0.0, 100.0)
            .sweep(0.0, 12.0)
            .doc("Divisions across an oscilloscope grid; 0 for none."),
        ParamSpec::color("graticule_color", "#8fc9ab").doc("Color of the lit graticule lines."),
        crate::beam::LINEAR,
    ],
    run: tube_face,
};

#[inline]
fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Signed distance to a rounded rectangle with half-size `hx, hy` and corner `r`.
#[inline]
fn round_rect(x: f32, y: f32, hx: f32, hy: f32, r: f32) -> f32 {
    let qx = x.abs() - hx + r;
    let qy = y.abs() - hy + r;
    let ox = qx.max(0.0);
    let oy = qy.max(0.0);
    (ox * ox + oy * oy).sqrt() + qx.max(qy).min(0.0) - r
}

/// Light above 0.8 rolls off softly instead of clipping.
#[inline]
fn soft(v: f32) -> f32 {
    if v < 0.8 { v } else { 0.8 + 0.2 * (1.0 - (-(v - 0.8) / 0.2).exp()) }
}

fn tube_face(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let region = input::rect(p.get("region"), "tube_face: region")?;
    let canvas = ctx.canvas;
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let r = input::rect_px(region, canvas, layer);
    let [rx, ry, rw, rh] = r.map(|v| v as f32);
    // The raster is laid on the document's pixel grid, so it lines up across regions.
    let [org_x, org_y] = input::origin_px(layer);
    let bez = (p.len("bezel") as f32).min(0.45 * rw.min(rh));
    let (fx, fy, fw, fh) = (rx + bez, ry + bez, rw - 2.0 * bez, rh - 2.0 * bez);
    let (cx, cy) = (fx + 0.5 * fw, fy + 0.5 * fh);
    let corner = if p.is_set("corner") { p.len("corner") as f32 } else { 0.07 * fw.min(fh) };
    let corner = corner.min(0.5 * fw.min(fh));
    let curv = p.f("curvature") as f32;
    let phos = color3(p.color("phosphor"), linear);
    let refl = p.f("reflection") as f32;
    let bezel_c = color3(p.color("bezel_color"), linear);
    let raster = p.s("raster");
    let pitch = p.len("pitch") as f32;
    // Structure finer than a couple of pixels cannot be shown; fade it out instead of aliasing.
    let rs = p.f("raster_strength") as f32 * smooth(1.6, 3.0, pitch);
    let grat = p.i("graticule").max(0) as usize;
    let gcol = color3(p.color("graticule_color"), linear);
    let gcell = if grat > 0 { fw * 0.86 / grat as f32 } else { 0.0 };
    let gcols = grat as f32;
    let grows = if grat > 0 { (fh * 0.86 / gcell).floor().max(1.0) } else { 0.0 };
    let (gx0, gy0) = (cx - 0.5 * gcols * gcell, cy - 0.5 * grows * gcell);
    let gline = (0.0016 * fw).max(0.9);
    let outer_r = corner + bez;
    let x0 = r[0].floor().clamp(0.0, w as f64) as usize;
    let x1 = (r[0] + r[2]).ceil().clamp(0.0, w as f64) as usize;
    let y0 = r[1].floor().clamp(0.0, h as f64) as usize;
    let y1 = (r[1] + r[3]).ceil().clamp(0.0, h as f64) as usize;

    let inv_hfw = 2.0 / fw.max(1e-6);
    let inv_hfh = 2.0 / fh.max(1e-6);
    let hfw = 0.5 * fw;
    let hfh = 0.5 * fh;
    let hrw = 0.5 * rw;
    let hrh = 0.5 * rh;
    let rcx = rx + hrw;
    let rcy = ry + hrh;
    let rim_band = 0.05 * fw.min(fh);
    let inv_pitch = 1.0 / pitch.max(1e-6);
    let inv_gcell = if grat > 0 { 1.0 / gcell.max(1e-6) } else { 0.0 };
    let inv_bez = if bez > 0.0 { 1.0 / bez } else { 0.0 };
    let raster_mode: u8 = if rs <= 0.0 {
        0
    } else {
        match raster {
            "scanlines" => 1,
            "aperture_grille" => 2,
            "shadow_mask" => 3,
            _ => 0,
        }
    };

    if y0 < y1 && x0 < x1 {
        let slice = &mut layer.data[y0 * w * 4..y1 * w * 4];
        par::rows_mut(slice, w * 4, |rel_y, row| {
            let y = y0 + rel_y;
            let py = y as f32 + 0.5;
            let dy = py - cy;
            let v = dy * inv_hfh;
            let v2 = v * v;
            let v4 = v2 * v2;
            let wy = (v + 0.52) * (1.0 / 0.24);
            let wy2 = wy * wy;
            let wy4 = wy2 * wy2;
            let win_y = 0.4 + 0.6 * smooth(0.8, -1.0, wy);
            let glint_y = smooth(0.05 * fh, 0.0, (py - (fy + 0.03 * fh)).abs());
            let sheen_y = 0.25 * (1.0 - v);
            let pyd = ((y as f64 + org_y) + 0.5) as f32;
            let scan_m = if raster_mode == 1 {
                let s = (pyd * inv_pitch).rem_euclid(1.0) - 0.5;
                let prof = (-(s * s) * (1.0 / (2.0 * 0.2 * 0.2))).exp() * (1.0 / 0.501);
                1.0 - rs + rs * prof
            } else {
                1.0
            };
            let (sm_off, sm_sy2) = if raster_mode == 3 {
                let rhgt = pitch * 0.5;
                let j = (pyd / rhgt).floor();
                let sy = (pyd / rhgt - j - 0.5) * 0.5;
                let off = if (j as i64).rem_euclid(2) == 1 { 0.5 } else { 0.0 };
                (off, sy * sy)
            } else {
                (0.0, 0.0)
            };
            let (gy, gy_in, ly_line, my_tick, ty_line) = if grat > 0 {
                let gy = (py - gy0) * inv_gcell;
                let in_y = gy >= -0.02 && gy <= grows + 0.02;
                let ly = (gy - gy.round()).abs() * gcell;
                let ly_l = (0.5 + 0.5 * gline - ly).clamp(0.0, 1.0) * 0.9;
                let my = (gy - 0.5 * grows).abs() * gcell;
                let ty = ((gy * 5.0) - (gy * 5.0).round()).abs() * gcell * 0.2;
                let ty_l = (0.5 + 0.5 * gline - ty).clamp(0.0, 1.0);
                (gy, in_y, ly_l, my < 0.06 * gcell, ty_l)
            } else {
                (0.0, false, 0.0, false, 0.0)
            };
            let _ = gy;
            let active = &mut row[x0 * 4..x1 * 4];
            if linear {
                doodla_core::color::to_linear_premul(active);
            }
            for (idx, pix) in active.chunks_exact_mut(4).enumerate() {
                let x = x0 + idx;
                let px = x as f32 + 0.5;
                let outer = round_rect(px - rcx, py - rcy, hrw, hrh, outer_r);
                let outer_cov = (0.5 - outer).clamp(0.0, 1.0);
                if outer_cov <= 0.0 {
                    continue;
                }
                let dx = px - cx;
                let sd = round_rect(dx, dy, hfw, hfh, corner);
                let face = (0.5 - sd).clamp(0.0, 1.0);
                let a = pix[3].clamp(0.0, 1.0);
                let under = [pix[0], pix[1], pix[2]];
                let mut c = under;
                let u = dx * inv_hfw;
                if face > 0.0 {
                    c[0] += phos[0];
                    c[1] += phos[1];
                    c[2] += phos[2];
                    match raster_mode {
                        1 => {
                            c[0] *= scan_m;
                            c[1] *= scan_m;
                            c[2] *= scan_m;
                        }
                        2 => {
                            let base = ((x as f64 + org_x + 0.5) as f32) * inv_pitch;
                            for (k, ch) in c.iter_mut().enumerate() {
                                let s = (base - k as f32 * (1.0 / 3.0)).rem_euclid(1.0) - (1.0 / 6.0);
                                let prof = (-(s * s) * (1.0 / (2.0 * 0.07 * 0.07))).exp() * (1.0 / 0.1755);
                                *ch *= 1.0 - rs + rs * prof;
                            }
                        }
                        3 => {
                            let base = ((x as f64 + org_x + 0.5) as f32) * inv_pitch - sm_off;
                            for (k, ch) in c.iter_mut().enumerate() {
                                let s = (base - k as f32 * (1.0 / 3.0)).rem_euclid(1.0) - (1.0 / 6.0);
                                let r2 = s * s + sm_sy2;
                                let prof = (-r2 * (1.0 / (2.0 * 0.075 * 0.075))).exp() * (1.0 / 0.0707);
                                *ch *= 1.0 - rs + rs * prof;
                            }
                        }
                        _ => {}
                    }
                    if gy_in {
                        let gx = (px - gx0) * inv_gcell;
                        if gx >= -0.02 && gx <= gcols + 0.02 {
                            let lx = (gx - gx.round()).abs() * gcell;
                            let lx_l = (0.5 + 0.5 * gline - lx).clamp(0.0, 1.0) * 0.9;
                            let mut g = lx_l.max(ly_line);
                            if my_tick {
                                let tx = ((gx * 5.0) - (gx * 5.0).round()).abs() * gcell * 0.2;
                                g = g.max((0.5 + 0.5 * gline - tx).clamp(0.0, 1.0));
                            }
                            if (gx - 0.5 * gcols).abs() * gcell < 0.06 * gcell {
                                g = g.max(ty_line);
                            }
                            if g > 0.0 {
                                let gg = 0.22 * g;
                                c[0] += gg * gcol[0];
                                c[1] += gg * gcol[1];
                                c[2] += gg * gcol[2];
                            }
                        }
                    }
                    let u2 = u * u;
                    let q = (u2 * u2 + v4).sqrt().sqrt();
                    let vig = (1.0 - curv * 0.5 * q * q * q).max(0.0);
                    let rim = if -sd < rim_band { 1.0 - curv * 0.45 * (1.0 - smooth(0.0, rim_band, -sd)) } else { 1.0 };
                    let k = vig * rim;
                    c[0] = soft(c[0] * k);
                    c[1] = soft(c[1] * k);
                    c[2] = soft(c[2] * k);
                    if refl > 0.0 {
                        let wx = (u + 0.42) * (1.0 / 0.36);
                        let wx2 = wx * wx;
                        let w4 = wx2 * wx2 + wy4;
                        let win = if w4 < 5.0625 { (1.0 - smooth(0.3, 1.5, w4.sqrt().sqrt())) * win_y } else { 0.0 };
                        let glint = if glint_y > 0.0 { glint_y * (1.0 - smooth(0.3, 0.75, u.abs())) } else { 0.0 };
                        let r = refl * (0.02 * win + 0.06 * glint + 0.012 * sheen_y);
                        c[0] += r * 0.92 * (1.0 - c[0]).max(0.0);
                        c[1] += r * 0.96 * (1.0 - c[1]).max(0.0);
                        c[2] += r * (1.0 - c[2]).max(0.0);
                    }
                }
                let t = if bez > 0.0 { (sd * inv_bez).clamp(0.0, 1.0) } else { 1.0 };
                let lip = 1.0 - smooth(0.0, 0.03, (t - 0.97).abs());
                let shade = 0.45 + 0.55 * smooth(0.0, 0.35, t) + 0.6 * lip * (0.5 - 0.5 * (u + v).clamp(-1.0, 1.0));
                let na = outer_cov + a * (1.0 - outer_cov);
                let inv_face = 1.0 - face;
                let inv_oc = 1.0 - outer_cov;
                for k in 0..3 {
                    let inner = c[k] * face + bezel_c[k] * shade * inv_face;
                    pix[k] = (inner * outer_cov + under[k] * inv_oc).clamp(0.0, na);
                }
                pix[3] = na;
            }
            if linear {
                doodla_core::color::to_srgb_premul(active);
            }
        });
    }
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use crate::register;
    use doodla_core::op::{Env, Registry, Target, Value};
    use doodla_core::{Color, Layer};

    fn call(l: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call("tube_face", Target::Layer(l), args, Env::default()).unwrap();
    }

    #[test]
    fn the_face_darkens_toward_its_edges_and_the_bezel_is_dark() {
        let mut l = Layer::filled(200, 160, 1.0, Color::rgb(0.5, 0.5, 0.5));
        call(&mut l, vec![("bezel", Value::Float(16.0)), ("reflection", Value::Float(0.0))]);
        let mid = l.pixel(100, 80)[1];
        let edge = l.pixel(20, 80)[1];
        let bezel = l.pixel(4, 80)[1];
        assert!(mid > edge && edge > bezel, "{mid} {edge} {bezel}");
        assert!(bezel < 0.2);
    }

    #[test]
    fn scanlines_alternate() {
        let mut l = Layer::filled(64, 64, 1.0, Color::rgb(0.4, 0.4, 0.4));
        call(
            &mut l,
            vec![
                ("raster", Value::Str("scanlines".into())),
                ("pitch", Value::Float(6.0)),
                ("curvature", Value::Float(0.0)),
                ("reflection", Value::Float(0.0)),
                ("phosphor", Value::Str("black".into())),
                ("raster_strength", Value::Float(1.0)),
                ("corner", Value::Float(0.0)),
            ],
        );
        let col: Vec<f32> = (0..64).map(|y| l.pixel(32, y)[0]).collect();
        let (lo, hi) = col.iter().fold((1.0f32, 0.0f32), |(a, b), &v| (a.min(v), b.max(v)));
        assert!(hi - lo > 0.3, "{lo} {hi}");
    }
}
