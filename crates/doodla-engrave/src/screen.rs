//! Line screens: one family of lines (rows, rings or a single spiral) that carries
//! a picture by its width, by waving, or by being pushed aside.

use crate::geom::{Stroke, normals, split_runs};
use crate::layout;
use crate::tone::Tone;
use crate::{doc_len, finish, middle, point_arg, take_source};
use doodla_core::Result;
use doodla_core::op::{OpCtx, Params, Value};
use std::f64::consts::TAU;

/// `line_screen`.
pub fn line_screen_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (inch, canvas) = (ctx.inch, ctx.canvas);
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let d = doc_len(p, "spacing", inch / 24.0);
    let modulate = p.s("modulate");
    let wavelength = doc_len(p, "wavelength", 0.5 * d);
    // Waves are sampled against their own length in document units.
    let step = if modulate == "wave" { (wavelength / 8.0).min(d / 3.0) } else { d / 3.0 };
    crate::engrave::check_budget(ext, d, step, 1, "line_screen")?;
    let (src, is_self) = take_source(layer, p);
    let mut tone = Tone::from_value(&src, canvas, canvas, is_self, d / 4.0, "line_screen")?;
    tone.blur(0.3 * d);
    tone.shape(p.f("gamma"), p.f("contrast"));
    let weight = p.f("weight");
    let amp = p.f("amplitude");
    let center = point_arg(p.get("center"), middle(canvas), "line_screen: center")?;
    let angle = p.angle("angle");
    // Lines are laid out as far past the work as they can be pushed, so lines
    // swinging in from outside are kept.
    let ext = match modulate {
        "wave" => crate::geom::grow(ext, 0.5 * amp * d),
        "displace" => crate::geom::grow(ext, amp * d),
        _ => ext,
    };
    // Centerlines with the unclipped document-space coordinate waves are phased by.
    let lines: Vec<(Vec<[f64; 2]>, Vec<f64>)> = match p.s("layout") {
        "spiral" => layout::spiral_arc(ext, center, d, step, "line_screen")?,
        "circles" => layout::concentric_arc(ext, center, d, step, "line_screen")?,
        _ => {
            let u = [angle.cos(), angle.sin()];
            layout::parallel(ext, angle, d, [0.0, 0.0], step)
                .into_iter()
                .map(|(l, _)| {
                    let s = l.iter().map(|q| q[0] * u[0] + q[1] * u[1]).collect();
                    (l, s)
                })
                .collect()
        }
    };
    let thin = (weight * 0.25 * d).max(1e-6);
    let mut strokes = Vec::new();
    for (pts, s) in lines {
        let t: Vec<f64> = pts.iter().map(|q| tone.at(q[0], q[1])).collect();
        match modulate {
            "wave" | "displace" => {
                let ns = normals(&pts);
                let mut moved = Vec::with_capacity(pts.len());
                for i in 0..pts.len() {
                    let o = if modulate == "wave" {
                        amp * 0.5 * d * t[i] * (TAU * s[i] / wavelength).sin()
                    } else {
                        -amp * d * t[i]
                    };
                    moved.push([pts[i][0] + ns[i][0] * o, pts[i][1] + ns[i][1] * o]);
                }
                // Displaced lines also swell a little in the dark, so the relief reads.
                let w = if modulate == "displace" {
                    t.iter().map(|x| thin * (0.6 + 1.2 * x)).collect()
                } else {
                    vec![thin; moved.len()]
                };
                strokes.push(Stroke { pts: moved, w });
            }
            _ => {
                let w: Vec<f64> = t.iter().map(|&x| x.min(weight) * d).collect();
                split_runs(&pts, &w, 0.04 * d, &mut strokes);
            }
        }
    }
    // A wiggle is drawn as geometry until it nears the pixel Nyquist limit.
    let pitch = if modulate == "wave" { d.min(1.5 * wavelength) } else { d };
    let ink = p.color("color");
    finish(layer, p, &strokes, ink, pitch)
}
