//! Pen and ink: hand-drawn hatching, contour hatching, scribble, and outlines.
//!
//! A hatching hand builds tone in steps: one layer of strokes in the light tones,
//! a crossing layer where it gets darker, and so on, each stroke a short, slightly
//! bowed pull of the pen that starts firm and lifts away. Within a layer the pen
//! presses a little harder in the darker part of its range, which smooths the steps.

use crate::engrave::{Center, Lines, centerlines};
use crate::geom::{Pt, Stroke, chaikin, noise1, normals, resample, smoothstep};
use crate::tone::{Orient, Tone};
use crate::{doc_len, finish_groups, take_source};
use doodla_core::blur::{Edge, gaussian_field};
use doodla_core::op::{OpCtx, Params, Value};
use doodla_core::rng::{hash, unit_f64};
use doodla_core::{Rect, Result};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Outlines around the main shapes of `tone`: where the tone, softened over `scale`,
/// crosses its middle with a clear edge. Lines are `width` wide where the edge is
/// strong and fade out where it is not; `wobble` (0..1) shakes them like a hand.
pub fn outlines(tone: &Tone, scale: f64, width: f64, wobble: f64, seed: u64) -> Vec<Stroke> {
    let mut f = tone.f.clone();
    let cell = tone.cell();
    let s = (0.5 * scale / cell) as f32;
    gaussian_field(&mut f, s, s, Edge::Extend);
    let (gx, gy) = doodla_fields::flow::gradient(&f);
    let (lo, hi) = f.min_max();
    let mut out = Vec::new();
    // Edge strength, as tone change per scale length.
    let strength = |q: Pt| {
        let x = gx.sample(q[0], q[1]) as f64;
        let y = gy.sample(q[0], q[1]) as f64;
        (x * x + y * y).sqrt() * scale
    };
    let levels: Vec<f32> = [0.5f32, 0.78].iter().map(|k| lo + (hi - lo) * k).collect();
    for (li, level) in levels.into_iter().enumerate() {
        for (n, line) in doodla_fields::contour::contour(&f, level).into_iter().enumerate() {
            if crate::geom::length(&line) < 4.0 * scale {
                continue;
            }
            let pts = chaikin(&resample(&line, scale / 3.0), false, 1);
            let ns = normals(&pts);
            let arc = crate::geom::arc_lengths(&pts);
            let stream = (li * 100_003 + n) as u64;
            let mut moved = Vec::with_capacity(pts.len());
            let mut w = Vec::with_capacity(pts.len());
            for i in 0..pts.len() {
                let o = wobble * 0.25 * scale * noise1(seed ^ 0x0071, stream, arc[i] / (3.0 * scale));
                moved.push([pts[i][0] + ns[i][0] * o, pts[i][1] + ns[i][1] * o]);
                let e = smoothstep(0.12, 0.3, strength(pts[i]));
                let k = if li == 0 { 1.0 } else { 0.7 };
                w.push(width * k * e * (0.85 + 0.3 * (0.5 + 0.5 * noise1(seed ^ 0x0072, stream, arc[i] / scale))));
            }
            let mut runs = Vec::new();
            crate::geom::split_runs(&moved, &w, width * 0.5, &mut runs);
            for mut r in runs {
                if r.length() < 2.0 * scale {
                    continue;
                }
                lift(&mut r, scale * 0.8, scale * 1.6);
                out.push(r);
            }
        }
    }
    out
}

/// Tapers the start over `a` and the end over `b`: the pen lands and lifts.
fn lift(s: &mut Stroke, a: f64, b: f64) {
    let arc = crate::geom::arc_lengths(&s.pts);
    let total = *arc.last().unwrap_or(&0.0);
    for (i, w) in s.w.iter_mut().enumerate() {
        let k = smoothstep(0.0, a.min(total * 0.4), arc[i]) * smoothstep(0.0, b.min(total * 0.5), total - arc[i]);
        *w *= 0.25 + 0.75 * k;
    }
}

fn rand(seed: u64, a: u64, b: u64) -> f64 {
    unit_f64(hash(seed, &[a as i64, b as i64]))
}

/// Cuts a centerline into hand-drawn strokes where `on(t)` says the tone wants
/// ink, each a few spacings long, bowed, slightly turned and tapered.
fn hand_strokes(
    c: &Center,
    tone: &Tone,
    soft: &Tone,
    tau: f64,
    d: f64,
    pen: f64,
    jitter: f64,
    seed: u64,
    stream: u64,
    out: &mut Vec<Stroke>,
) {
    let n = c.pts.len();
    if n < 2 {
        return;
    }
    let ns = normals(&c.pts);
    let s = &c.s;
    // Where this layer inks: the tone is past the threshold (with a wandering edge).
    let on: Vec<bool> = (0..n)
        .map(|i| {
            let q = c.pts[i];
            let edge = tau + jitter * 0.05 * noise1(seed ^ 0xed9e, stream, s[i] / (3.0 * d));
            soft.at(q[0], q[1]) > edge
        })
        .collect();
    let mut i = 0;
    let mut piece = 0u64;
    while i < n {
        if !on[i] {
            i += 1;
            continue;
        }
        // One pull of the pen: a random length, cut short where the tone ends.
        piece += 1;
        let r = |k: u64| rand(seed, stream * 8191 + piece, k);
        let want = d * (4.0 + 8.0 * r(1));
        let start_s = s[i];
        let mut j = i;
        while j + 1 < n && on[j + 1] && s[j + 1] - start_s < want {
            j += 1;
        }
        if j > i {
            let len = (s[j] - start_s).max(1e-9);
            let bow = jitter * 0.3 * d * (r(2) * 2.0 - 1.0);
            let (a0, a1) = (jitter * 0.25 * d * (r(3) * 2.0 - 1.0), jitter * 0.25 * d * (r(4) * 2.0 - 1.0));
            let press = 0.85 + 0.3 * r(5);
            let mut st = Stroke::default();
            for k in i..=j {
                let u = (s[k] - start_s) / len;
                let o = a0 + (a1 - a0) * u + bow * (PI * u).sin();
                let q = c.pts[k];
                st.pts.push([q[0] + ns[k][0] * o, q[1] + ns[k][1] * o]);
                let t = tone.at(q[0], q[1]);
                st.w.push(pen * press * (0.7 + 0.6 * smoothstep(tau, tau + 0.25, t)));
            }
            lift(&mut st, d * 0.6, d * 1.5);
            out.push(st);
        }
        // A small gap before the next pull, sometimes none; the hand closes up in the dark.
        let q = c.pts[j];
        let gap = d * jitter * 0.8 * r(6) * (1.0 - soft.at(q[0], q[1])).powi(2);
        let next_s = s[j] + gap;
        i = j + 1;
        while i < n && s[i] < next_s {
            i += 1;
        }
    }
}

/// A looping scribble along rows: tight overlapping loops in the dark, stretched
/// ones in the light, lifted off the paper where it is white.
fn scribble(tone: &Tone, ext: Rect, angle: f64, d: f64, pen: f64, jitter: f64, seed: u64) -> Vec<Stroke> {
    let u = [angle.cos(), angle.sin()];
    let nrm = [-u[1], u[0]];
    let mut out = Vec::new();
    for (pts, k) in crate::layout::parallel(ext, angle, d, [0.0, 0.0], d) {
        let a = pts[0];
        let b = pts[pts.len() - 1];
        let total = crate::geom::dist(a, b);
        let stream = (k as u64).wrapping_mul(2654435761);
        let mut cur = Stroke::default();
        let mut x = 0.0;
        let mut phi = rand(seed, stream, 1) * TAU;
        while x < total {
            let base = [a[0] + u[0] * x, a[1] + u[1] * x];
            let t = tone.at(base[0], base[1]);
            let rad = d * (0.6 + 0.4 * jitter * noise1(seed, stream, x / (1.7 * d)));
            // Ink per loop ~ pen * 2 pi r; spread over the advance A and the row pitch d.
            let cover = t.max(1e-3);
            let adv = (pen * TAU * rad / (d * cover) * 0.8).clamp(0.12 * rad, 4.0 * rad);
            if t < 0.05 {
                if cur.pts.len() > 1 {
                    out.push(std::mem::take(&mut cur));
                } else {
                    cur = Stroke::default();
                }
                x += d * 0.5;
                continue;
            }
            // The hand drifts across the row and the loops lean and squash as it goes.
            let wob = jitter * 0.45 * d * noise1(seed ^ 0x51, stream, x / (3.0 * d));
            let (cx, cy) = (base[0] + nrm[0] * wob, base[1] + nrm[1] * wob);
            let squash = 0.8 + 0.2 * noise1(seed ^ 0x52, stream, x / (2.0 * d));
            let lean = jitter * 0.6 * noise1(seed ^ 0x53, stream, x / (4.0 * d));
            let (ex, ey) = (rad * phi.cos(), rad * squash * phi.sin());
            let (lx, ly) = (ex * lean.cos() - ey * lean.sin(), ex * lean.sin() + ey * lean.cos());
            cur.pts.push([cx + u[0] * lx + nrm[0] * ly, cy + u[1] * lx + nrm[1] * ly]);
            cur.w.push(pen * (0.85 + 0.3 * smoothstep(0.2, 0.9, t)));
            // About five points per spacing of pen travel.
            let dphi = (d * 0.2 / rad).min(0.6);
            phi += dphi;
            x += adv * dphi / TAU;
        }
        if cur.pts.len() > 1 {
            out.push(cur);
        }
    }
    out
}

/// `pen_ink`.
pub fn pen_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let d = doc_len(p, "spacing", inch / 20.0);
    crate::engrave::check_budget(ext, d, 4, "pen_ink")?;
    let src = take_source(layer, p);
    let mut tone = Tone::from_value(&src, ext, d / 4.0, "pen_ink")?;
    tone.blur(0.4 * d);
    let raw = tone.clone();
    let angle = p.angle("angle");
    let style = p.s("style");
    let weight = p.f("weight");
    let pen = weight * d;
    let jitter = p.f("jitter");
    let orient = if style == "contour" {
        Some(match Orient::from_value(p.get("flow"), "pen_ink: flow")? {
            Some(o) => o,
            None => Orient::from_tone(&tone, doc_len(p, "smooth", 8.0 * d), angle),
        })
    } else {
        None
    };
    tone.shape(p.f("gamma"), p.f("contrast"));
    let mut soft = tone.clone();
    soft.blur(0.9 * d);
    let groups: Vec<Vec<Stroke>> = if style == "scribble" {
        vec![scribble(&tone, ext, angle, d, pen, jitter, seed)]
    } else {
        // Each layer comes in once the layers before it have laid down their share.
        let tau = |k: usize| if k == 0 { 0.07 } else { 1.0 - (1.0 - weight.min(0.9)).powi(k as i32) * 0.95 };
        let sets: Vec<(Lines, f64, f64)> = match (style, &orient) {
            ("hatch", _) => vec![
                (Lines::Parallel(angle), 0.0, tau(0)),
                (Lines::Parallel(angle), 0.5, tau(1)),
                (Lines::Parallel(angle + 0.2), 0.25, tau(2)),
                (Lines::Parallel(angle - 0.2), 0.75, tau(3)),
            ],
            ("contour", Some(o)) => vec![
                (Lines::Form(o.clone()), 0.0, tau(0)),
                (Lines::Form(o.rotated(FRAC_PI_2)), 0.0, tau(1)),
                (Lines::Form(o.rotated(FRAC_PI_4)), 0.0, tau(2)),
                (Lines::Form(o.rotated(-FRAC_PI_4)), 0.0, tau(3)),
            ],
            // A hand adds a crossing layer, then layers a little off the first two,
            // never a full star of four directions.
            _ => vec![
                (Lines::Parallel(angle), 0.0, tau(0)),
                (Lines::Parallel(angle + FRAC_PI_2), 0.0, tau(1)),
                (Lines::Parallel(angle + 0.4), 0.5, tau(2)),
                (Lines::Parallel(angle + FRAC_PI_2 + 0.4), 0.5, tau(3)),
            ],
        };
        let per_set: Vec<Vec<Stroke>> = doodla_core::par::map(sets.len(), |k| {
            let (kind, shift, th) = &sets[k];
            let set_seed = seed.wrapping_add(k as u64 * 7919);
            let mut lines = centerlines(kind, ext, d, set_seed);
            if *shift != 0.0 {
                if let Lines::Parallel(a) = kind {
                    let n = [-a.sin(), a.cos()];
                    for c in &mut lines {
                        for q in &mut c.pts {
                            q[0] += n[0] * shift * d;
                            q[1] += n[1] * shift * d;
                        }
                    }
                }
            }
            let mut out = Vec::new();
            for (li, c) in lines.iter().enumerate() {
                hand_strokes(c, &tone, &soft, *th, d, pen, jitter, set_seed, li as u64, &mut out);
            }
            out
        });
        per_set
    };
    let outline = p.f("outline");
    let edges =
        if outline > 0.0 { outlines(&raw, d * 1.2, pen * (1.0 + 1.6 * outline), jitter, seed) } else { Vec::new() };
    let mut all: Vec<&[Stroke]> = groups.iter().map(|g| g.as_slice()).collect();
    all.push(&edges);
    let ink = p.color("color");
    Ok(finish_groups(layer, p, &all, ink, d))
}
