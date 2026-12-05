//! The glass face of a display tube, laid over what is drawn on it.

use crate::input;
use crate::light::lin;
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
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
            .doc("(x, y, width, height) of the tube, bezel included; default the whole layer."),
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
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let [rx, ry, rw, rh] = input::rect_px(region, layer);
    let bez = (p.len("bezel") as f32).min(0.45 * rw.min(rh));
    let (fx, fy, fw, fh) = (rx + bez, ry + bez, rw - 2.0 * bez, rh - 2.0 * bez);
    let (cx, cy) = (fx + 0.5 * fw, fy + 0.5 * fh);
    let corner = if p.is_set("corner") { p.len("corner") as f32 } else { 0.07 * fw.min(fh) };
    let corner = corner.min(0.5 * fw.min(fh));
    let curv = p.f("curvature") as f32;
    let phos = lin(p.color("phosphor"));
    let refl = p.f("reflection") as f32;
    let bezel_c = lin(p.color("bezel_color"));
    let raster = p.s("raster");
    let pitch = p.len("pitch") as f32;
    // Structure finer than a couple of pixels cannot be shown; fade it out instead of aliasing.
    let rs = p.f("raster_strength") as f32 * smooth(1.6, 3.0, pitch);
    let grat = p.i("graticule").max(0) as usize;
    let gcol = lin(p.color("graticule_color"));
    let gcell = if grat > 0 { fw * 0.86 / grat as f32 } else { 0.0 };
    let gcols = grat as f32;
    let grows = if grat > 0 { (fh * 0.86 / gcell).floor().max(1.0) } else { 0.0 };
    let (gx0, gy0) = (cx - 0.5 * gcols * gcell, cy - 0.5 * grows * gcell);
    let gline = (0.0016 * fw).max(0.9);
    let outer_r = corner + bez;
    let x0 = rx.floor().max(0.0) as usize;
    let x1 = ((rx + rw).ceil().max(0.0) as usize).min(w);
    let y0 = ry.floor().max(0.0) as usize;
    let y1 = ((ry + rh).ceil().max(0.0) as usize).min(h);

    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        if y < y0 || y >= y1 {
            return;
        }
        let py = y as f32 + 0.5;
        for x in x0..x1 {
            let px = x as f32 + 0.5;
            let (dx, dy) = (px - cx, py - cy);
            let outer = round_rect(px - (rx + 0.5 * rw), py - (ry + 0.5 * rh), 0.5 * rw, 0.5 * rh, outer_r);
            let outer_cov = (0.5 - outer).clamp(0.0, 1.0);
            if outer_cov <= 0.0 {
                continue;
            }
            let sd = round_rect(dx, dy, 0.5 * fw, 0.5 * fh, corner);
            let face = (0.5 - sd).clamp(0.0, 1.0);
            let pix = &mut row[x * 4..x * 4 + 4];
            let a = pix[3].clamp(0.0, 1.0);
            let mut c = [0.0f32; 3];
            if a > 0.0 {
                for k in 0..3 {
                    c[k] = srgb_to_linear_fast((pix[k] / a).clamp(0.0, 1.0)) * a;
                }
            }
            let under = c;
            let u = dx / (0.5 * fw);
            let v = dy / (0.5 * fh);
            if face > 0.0 {
                // Phosphor and the glass's own faint glow.
                for k in 0..3 {
                    c[k] += phos[k];
                }
                // Raster structure, normalized so the average brightness stays.
                match raster {
                    "scanlines" if rs > 0.0 => {
                        let s = (py / pitch).fract() - 0.5;
                        let prof = (-(s * s) / (2.0 * 0.2 * 0.2)).exp() / 0.501;
                        let m = 1.0 - rs + rs * prof;
                        c.iter_mut().for_each(|v| *v *= m);
                    }
                    "aperture_grille" if rs > 0.0 => {
                        for (k, ch) in c.iter_mut().enumerate() {
                            let s = (px / pitch - k as f32 / 3.0).rem_euclid(1.0) - 1.0 / 6.0;
                            let prof = (-(s * s) / (2.0 * 0.07 * 0.07)).exp() / 0.1755;
                            *ch *= 1.0 - rs + rs * prof;
                        }
                    }
                    "shadow_mask" if rs > 0.0 => {
                        let rhgt = pitch * 0.5;
                        let j = (py / rhgt).floor();
                        let sy = py / rhgt - j - 0.5;
                        let off = if (j as i64).rem_euclid(2) == 1 { 0.5 } else { 0.0 };
                        for (k, ch) in c.iter_mut().enumerate() {
                            let s = (px / pitch - off - k as f32 / 3.0).rem_euclid(1.0) - 1.0 / 6.0;
                            // Distances in pitch units; the row is half a pitch tall.
                            let r2 = s * s + (sy * 0.5) * (sy * 0.5);
                            let prof = (-r2 / (2.0 * 0.075 * 0.075)).exp() / 0.0707;
                            *ch *= 1.0 - rs + rs * prof;
                        }
                    }
                    _ => {}
                }
                // An etched graticule lit from its edge.
                if grat > 0 {
                    let gx = (px - gx0) / gcell;
                    let gy = (py - gy0) / gcell;
                    if gx >= -0.02 && gy >= -0.02 && gx <= gcols + 0.02 && gy <= grows + 0.02 {
                        let lx = (gx - gx.round()).abs() * gcell;
                        let ly = (gy - gy.round()).abs() * gcell;
                        let line = |d: f32| (0.5 + 0.5 * gline - d).clamp(0.0, 1.0);
                        let mut g = line(lx).max(line(ly)) * 0.9;
                        // Fine ticks along the center lines.
                        let mx = (gx - 0.5 * gcols).abs() * gcell;
                        let my = (gy - 0.5 * grows).abs() * gcell;
                        let tx = ((gx * 5.0) - (gx * 5.0).round()).abs() * gcell / 5.0;
                        let ty = ((gy * 5.0) - (gy * 5.0).round()).abs() * gcell / 5.0;
                        if my < 0.06 * gcell {
                            g = g.max(line(tx));
                        }
                        if mx < 0.06 * gcell {
                            g = g.max(line(ty));
                        }
                        for k in 0..3 {
                            c[k] += 0.22 * g * gcol[k];
                        }
                    }
                }
                // Curved glass: darker toward the edges, darkest right at the rim.
                let q = (u.powi(4) + v.powi(4)).sqrt().sqrt();
                let vig = (1.0 - curv * 0.5 * q.powi(3)).max(0.0);
                let rim = 1.0 - curv * 0.45 * (1.0 - smooth(0.0, 0.05 * fw.min(fh), -sd));
                let k = vig * rim;
                c.iter_mut().for_each(|v| *v = soft(*v * k));
                // A window reflected in the glass, and a sheen that fades downward.
                if refl > 0.0 {
                    let wx = (u + 0.42) / 0.36;
                    let wy = (v + 0.52) / 0.24;
                    // A soft-edged window, brighter toward its top.
                    let win = 1.0 - smooth(0.3, 1.5, (wx.powi(4) + wy.powi(4)).sqrt().sqrt());
                    let win = win * (0.4 + 0.6 * smooth(0.8, -1.0, wy));
                    // A thin glint where the glass curves over at the top.
                    let glint =
                        smooth(0.05 * fh, 0.0, (py - (fy + 0.03 * fh)).abs()) * (1.0 - smooth(0.3, 0.75, u.abs()));
                    let sheen = 0.25 * (1.0 - v);
                    let r = refl * (0.02 * win + 0.06 * glint + 0.012 * sheen);
                    let tint = [0.92, 0.96, 1.0];
                    for k in 0..3 {
                        c[k] += r * tint[k] * (1.0 - c[k]).max(0.0);
                    }
                }
            }
            // The bezel, recessed toward the glass, mixed in at the glass edge.
            let t = if bez > 0.0 { (sd / bez).clamp(0.0, 1.0) } else { 1.0 };
            let lip = 1.0 - smooth(0.0, 0.03, (t - 0.97).abs());
            let shade = 0.45 + 0.55 * smooth(0.0, 0.35, t) + 0.6 * lip * (0.5 - 0.5 * (u + v).clamp(-1.0, 1.0));
            let na = outer_cov + a * (1.0 - outer_cov);
            for k in 0..3 {
                let inner = c[k] * face + bezel_c[k] * shade * (1.0 - face);
                // At the tube's outer edge, blend with what was there before.
                let v = (inner * outer_cov + under[k] * (1.0 - outer_cov)) / na.max(1e-6);
                pix[k] = linear_to_srgb_fast(v.clamp(0.0, 1.0)) * na;
            }
            pix[3] = na;
        }
    });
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
