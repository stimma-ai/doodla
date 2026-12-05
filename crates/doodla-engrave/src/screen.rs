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
    let inch = ctx.inch;
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let d = doc_len(p, "spacing", inch / 24.0);
    crate::engrave::check_budget(ext, d, 1, "line_screen")?;
    let src = take_source(layer, p);
    let mut tone = Tone::from_value(&src, ext, d / 4.0, "line_screen")?;
    tone.blur(0.3 * d);
    tone.shape(p.f("gamma"), p.f("contrast"));
    let modulate = p.s("modulate");
    let weight = p.f("weight");
    let amp = p.f("amplitude");
    let wavelength = doc_len(p, "wavelength", 0.5 * d);
    let step = if modulate == "wave" { (wavelength / 8.0).min(d / 3.0) } else { d / 3.0 };
    let center = point_arg(p.get("center"), middle(ext), "line_screen: center")?;
    let angle = p.angle("angle");
    // Centerlines with the coordinate waves are phased by.
    let lines: Vec<(Vec<[f64; 2]>, Vec<f64>)> = match p.s("layout") {
        "spiral" => layout::spiral(ext, center, d, step)
            .into_iter()
            .map(|l| {
                let s = crate::geom::arc_lengths(&l);
                (l, s)
            })
            .collect(),
        "circles" => layout::concentric(ext, center, d, step)
            .into_iter()
            .map(|l| {
                let s = crate::geom::arc_lengths(&l);
                (l, s)
            })
            .collect(),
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
    let pitch = if modulate == "wave" { d.min(wavelength) } else { d };
    let ink = p.color("color");
    Ok(finish(layer, p, &strokes, ink, pitch))
}
