//! Engraving and block cutting: lines whose width carries the tone.
//!
//! Tone is reproduced by area: at darkness `t` the line sets together cover `t` of
//! the paper (crossing sets combine like overlapping ink, `1 - (1 - a)(1 - b)`).
//! Each extra set fades in above its own threshold and the sets already present
//! thin a little to make room, so cross-hatching appears in the shadows without a
//! step in tone.

use crate::geom::{Pt, Stroke, inside, noise1, normals, smoothstep, split_runs};
use crate::layout::{self, MAX_POINTS};
use crate::tone::{Orient, Tone};
use crate::{doc_len, finish_groups, middle, pen, point_arg, take_source};
use doodla_core::op::{OpCtx, Params, Value};
use doodla_core::{Error, Rect, Result};
use std::f64::consts::{FRAC_PI_2, TAU};

/// Thresholds at which each set of lines comes in, by number of sets.
const THRESHOLDS: [[f64; 4]; 4] =
    [[0.0, 2.0, 2.0, 2.0], [0.0, 0.5, 2.0, 2.0], [0.0, 0.45, 0.68, 2.0], [0.0, 0.4, 0.6, 0.78]];

/// Width of each line set (as a fraction of the spacing) by tone.
pub struct Widths {
    lut: Vec<[f32; 4]>,
}

impl Widths {
    /// `n` sets (1..4), none wider than `cap` spacings.
    pub fn new(n: usize, cap: f64) -> Widths {
        let n = n.clamp(1, 4);
        let tau = THRESHOLDS[n - 1];
        let lut = (0..=256)
            .map(|i| {
                let t = i as f64 / 256.0;
                let r: Vec<f64> =
                    (0..4).map(|k| if k == 0 { 1.0 } else { smoothstep(tau[k], tau[k] + 0.15, t) }).collect();
                let cover = |f: f64| 1.0 - r.iter().map(|rk| 1.0 - (rk * f).min(1.0)).product::<f64>();
                let f = if cover(cap) <= t {
                    cap
                } else {
                    let (mut lo, mut hi) = (0.0, cap);
                    for _ in 0..40 {
                        let m = 0.5 * (lo + hi);
                        if cover(m) < t { lo = m } else { hi = m }
                    }
                    0.5 * (lo + hi)
                };
                [0, 1, 2, 3].map(|k| (r[k] * f) as f32)
            })
            .collect();
        Widths { lut }
    }

    /// Widths of the sets at darkness `t`.
    #[inline]
    pub fn at(&self, t: f64) -> [f64; 4] {
        let x = t.clamp(0.0, 1.0) * 256.0;
        let i = (x as usize).min(255);
        let f = (x - i as f64) as f32;
        let (a, b) = (self.lut[i], self.lut[i + 1]);
        [0, 1, 2, 3].map(|k| (a[k] + (b[k] - a[k]) * f) as f64)
    }
}

/// A centerline with a coordinate along it that waves are phased by.
pub struct Center {
    /// Points.
    pub pts: Vec<Pt>,
    /// Wave phase coordinate at each point (document units).
    pub s: Vec<f64>,
}

fn with_arc(pts: Vec<Pt>) -> Center {
    let s = crate::geom::arc_lengths(&pts);
    Center { pts, s }
}

/// How lines are laid out.
pub enum Lines {
    /// Straight rules at an angle.
    Parallel(f64),
    /// Rings around a center.
    Rings(Pt),
    /// Following an orientation field.
    Form(Orient),
}

/// Centerlines of one set over `ext`.
pub fn centerlines(lines: &Lines, ext: Rect, d: f64, seed: u64) -> Vec<Center> {
    match lines {
        Lines::Parallel(a) => {
            let u = [a.cos(), a.sin()];
            layout::parallel(ext, *a, d, [0.0, 0.0], d / 3.0)
                .into_iter()
                .map(|(pts, _)| {
                    let s = pts.iter().map(|p| p[0] * u[0] + p[1] * u[1]).collect();
                    Center { pts, s }
                })
                .collect()
        }
        Lines::Rings(c) => layout::concentric(ext, *c, d, d / 3.0).into_iter().map(with_arc).collect(),
        Lines::Form(o) => layout::streamlines(o, ext, d, 0.55, d / 4.0, seed).into_iter().map(with_arc).collect(),
    }
}

/// Offsets lines sideways by `amp * sin(2 pi s / len)`.
pub fn apply_wave(c: &mut Center, amp: f64, len: f64) {
    if amp <= 0.0 || c.pts.len() < 2 {
        return;
    }
    let ns = normals(&c.pts);
    for ((p, n), s) in c.pts.iter_mut().zip(ns).zip(&c.s) {
        let o = amp * (TAU * s / len).sin();
        p[0] += n[0] * o;
        p[1] += n[1] * o;
    }
}

/// Fails early when the spacing would need more points than any picture is worth.
pub fn check_budget(ext: Rect, d: f64, sets: usize, who: &str) -> Result<()> {
    let pts = ext.w * ext.h / (d * d / 3.0).max(1e-12) * sets as f64;
    if pts > MAX_POINTS as f64 * 2.0 {
        return Err(Error::value(format!(
            "{who}: a spacing of {d:.3} units is too fine for a {:.0} x {:.0} area; use a larger spacing",
            ext.w, ext.h
        )));
    }
    Ok(())
}

fn source_orient(p: &Params, tone: &Tone, d: f64, angle: f64, smooth: f64, who: &str) -> Result<Orient> {
    Ok(match Orient::from_value(p.get("flow"), &format!("{who}: flow"))? {
        Some(o) => o,
        None => Orient::from_tone(tone, doc_len(p, "smooth", smooth * d), angle),
    })
}

fn line_kind(p: &Params, tone: &Tone, d: f64, angle: f64, ext: Rect, who: &str) -> Result<Lines> {
    let mode = if p.is_set("flow") { "form" } else { p.s("lines") };
    Ok(match mode {
        "parallel" => Lines::Parallel(angle),
        "concentric" => Lines::Rings(point_arg(p.get("center"), middle(ext), &format!("{who}: center"))?),
        "across" => Lines::Form(source_orient(p, tone, d, angle + FRAC_PI_2, 8.0, who)?.rotated(FRAC_PI_2)),
        _ => Lines::Form(source_orient(p, tone, d, angle, 8.0, who)?),
    })
}

/// `engrave`.
pub fn engrave_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let d = doc_len(p, "spacing", inch / 24.0);
    let sets = p.i("layers").clamp(1, 4) as usize;
    check_budget(ext, d, sets, "engrave")?;
    let src = take_source(layer, p);
    let mut tone = Tone::from_value(&src, ext, d / 4.0, "engrave")?;
    tone.blur(0.3 * d);
    let angle = p.angle("angle");
    let first = line_kind(p, &tone, d, angle, ext, "engrave")?;
    tone.shape(p.f("gamma"), p.f("contrast"));
    // Crossing sets read a softer tone, so they come in as whole patches of long
    // lines rather than flickering in and out along the way.
    let mut soft = tone.clone();
    soft.blur(1.2 * d);
    let cross = p.angle("cross");
    let offsets = [0.0, cross, -cross, FRAC_PI_2];
    let widths = Widths::new(sets, p.f("weight"));
    let wave = p.f("wave") * d;
    let wave_len = doc_len(p, "wavelength", 8.0 * d);
    let min_w = 0.04 * d;

    // Each set is laid out independently, so the sets run in parallel.
    let per_set: Vec<Vec<Stroke>> = doodla_core::par::map(sets, |k| {
        let kind = match (&first, k) {
            (_, 0) => None,
            (Lines::Form(o), _) => Some(Lines::Form(o.rotated(offsets[k]))),
            _ => Some(Lines::Parallel(angle + offsets[k])),
        };
        let mut out = Vec::new();
        let mut lines = centerlines(kind.as_ref().unwrap_or(&first), ext, d, seed.wrapping_add(k as u64));
        for c in &mut lines {
            apply_wave(c, wave, wave_len);
            let t = if k == 0 { &tone } else { &soft };
            let w: Vec<f64> = c.pts.iter().map(|q| widths.at(t.at(q[0], q[1]))[k] * d).collect();
            split_runs(&c.pts, &w, min_w, &mut out);
        }
        out
    });
    let mut dot_strokes: Vec<Stroke> = Vec::new();
    let dots = p.f("dots");
    if dots > 0.0 {
        let spots = match &first {
            Lines::Parallel(a) if sets >= 2 => lozenge_centers(ext, *a, *a + cross, d),
            _ => between_lines(&centerlines(&first, ext, d, seed), d),
        };
        for q in spots {
            let t = tone.at(q[0], q[1]);
            let g = dots * smoothstep(0.06, 0.45, t) * (1.0 - smoothstep(0.55, 0.78, t));
            let dia = 0.62 * d * g.sqrt();
            if dia >= min_w {
                dot_strokes.push(Stroke::dot(q[0], q[1], dia));
            }
        }
    }
    let ink = p.color("color");
    let mut groups: Vec<&[Stroke]> = per_set.iter().map(|g| g.as_slice()).collect();
    groups.push(&dot_strokes);
    Ok(finish_groups(layer, p, &groups, ink, d))
}

/// Centers of the lozenges between two families of parallel lines (through the
/// document origin) at angles `a` and `b`.
fn lozenge_centers(ext: Rect, a: f64, b: f64, d: f64) -> Vec<Pt> {
    let n0 = [-a.sin(), a.cos()];
    let n1 = [-b.sin(), b.cos()];
    let det = n0[0] * n1[1] - n0[1] * n1[0];
    if det.abs() < 0.2 {
        return Vec::new();
    }
    let r = crate::geom::grow(ext, d);
    let corners = [[r.x, r.y], [r.x + r.w, r.y], [r.x, r.y + r.h], [r.x + r.w, r.y + r.h]];
    let range = |n: Pt| {
        let v: Vec<f64> = corners.iter().map(|c| c[0] * n[0] + c[1] * n[1]).collect();
        let lo = v.iter().copied().fold(f64::INFINITY, f64::min);
        let hi = v.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        ((lo / d).floor() as i64 - 1, (hi / d).ceil() as i64)
    };
    let (i0, i1) = range(n0);
    let (j0, j1) = range(n1);
    let mut out = Vec::new();
    for i in i0..=i1 {
        for j in j0..=j1 {
            let (p, q) = ((i as f64 + 0.5) * d, (j as f64 + 0.5) * d);
            // Solve n0 . x = p, n1 . x = q.
            let x = [(p * n1[1] - q * n0[1]) / det, (n0[0] * q - n1[0] * p) / det];
            if crate::geom::inside(r, x) {
                out.push(x);
            }
        }
    }
    out
}

/// Points halfway between neighboring lines, about `d` apart along them.
fn between_lines(lines: &[Center], d: f64) -> Vec<Pt> {
    let mut out = Vec::new();
    for c in lines {
        if c.pts.len() < 2 {
            continue;
        }
        let ns = normals(&c.pts);
        let mut next = (c.s[0] / d).ceil() * d;
        for i in 0..c.pts.len() {
            if c.s[i] >= next {
                out.push([c.pts[i][0] + ns[i][0] * d * 0.5, c.pts[i][1] + ns[i][1] * d * 0.5]);
                next += d;
            }
        }
    }
    out
}

/// `carve`.
pub fn carve_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let seed = p.seed("seed");
    let lino = p.s("style") == "linocut";
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let d = doc_len(p, "spacing", inch / if lino { 7.5 } else { 10.0 });
    check_budget(ext, d, 1, "carve")?;
    let src = take_source(layer, p);
    let mut tone = Tone::from_value(&src, ext, d / 4.0, "carve")?;
    tone.blur(if lino { 0.5 } else { 0.35 } * d);
    let angle = p.angle("angle");
    let mode = if p.is_set("flow") { "form" } else { p.s("lines") };
    let kind = match mode {
        "parallel" => Lines::Parallel(angle),
        "concentric" => Lines::Rings(point_arg(p.get("center"), middle(ext), "carve: center")?),
        _ => Lines::Form(source_orient(p, &tone, d, angle, 3.0, "carve")?),
    };
    let outline_tone = tone.clone();
    tone.shape(p.f("gamma"), p.f("contrast"));
    let rough = p.f("roughness");
    let taper_len = if lino { 0.7 * d } else { 2.2 * d };
    let min_w = 0.06 * d;
    let mut strokes: Vec<Stroke> = Vec::new();
    for (li, mut c) in centerlines(&kind, ext, d, seed).into_iter().enumerate() {
        let stream = li as u64;
        if lino && rough > 0.0 {
            // A hand-pushed gouge wanders.
            let ns = normals(&c.pts);
            for (i, q) in c.pts.iter_mut().enumerate() {
                let o = rough * 0.4 * d * noise1(seed, stream, c.s[i] / (3.0 * d));
                q[0] += ns[i][0] * o;
                q[1] += ns[i][1] * o;
            }
        }
        let w: Vec<f64> = c
            .pts
            .iter()
            .zip(&c.s)
            .map(|(q, s)| {
                let mut t = tone.at(q[0], q[1]);
                if lino {
                    // A linocut keeps its blacks and whites broad: cuts live in the midtones.
                    t = smoothstep(0.18, 0.82, t);
                }
                let knife =
                    1.0 + rough * (if lino { 0.18 } else { 0.3 }) * noise1(seed ^ 0x5eed, stream, s / (0.9 * d));
                (1.22 * t * knife).min(1.3) * d
            })
            .collect();
        let mut runs = Vec::new();
        split_runs(&c.pts, &w, min_w, &mut runs);
        for mut r in runs {
            // Cuts that run off the block keep their full width there.
            let ends = (r.pts.first().is_some_and(|&q| inside(ext, q)), r.pts.last().is_some_and(|&q| inside(ext, q)));
            taper(&mut r, taper_len, lino, ends);
            strokes.push(r);
        }
    }
    let outline = p.f("outline");
    let edges = if outline > 0.0 {
        let width = outline * if lino { 0.75 } else { 0.55 } * d;
        pen::outlines(&outline_tone, d * 1.4, width, rough * 0.5, seed)
    } else {
        Vec::new()
    };
    let ink = p.color("color");
    Ok(finish_groups(layer, p, &[&strokes, &edges], ink, d))
}

/// Narrows a cut toward its ends: a gouge enters and leaves the block in a point.
fn taper(s: &mut Stroke, len: f64, round: bool, ends: (bool, bool)) {
    let n = s.pts.len();
    if n < 2 {
        return;
    }
    let arc = crate::geom::arc_lengths(&s.pts);
    let total = arc[n - 1];
    let l = len.min(total * 0.5).max(1e-9);
    for i in 0..n {
        let from_start = if ends.0 { arc[i] } else { f64::INFINITY };
        let from_end = if ends.1 { total - arc[i] } else { f64::INFINITY };
        let e = from_start.min(from_end) / l;
        let k = if round { (e.min(1.0) * (2.0 - e.min(1.0))).sqrt() } else { e.min(1.0).powf(0.8) };
        s.w[i] *= k;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn widths_reproduce_tone() {
        for n in 1..=4 {
            let w = Widths::new(n, 1.0);
            for i in 1..20 {
                let t = i as f64 / 20.0;
                let f = w.at(t);
                let cover = 1.0 - f.iter().map(|x| 1.0 - x.min(1.0)).product::<f64>();
                assert!((cover - t).abs() < 0.01, "{n} sets at {t}: {cover}");
            }
        }
    }

    #[test]
    fn lozenges_sit_between_lines() {
        let pts = lozenge_centers(Rect::new(0.0, 0.0, 50.0, 50.0), 0.0, 1.0, 5.0);
        assert!(pts.len() > 50);
        for q in pts {
            // Half a spacing from the nearest horizontal line.
            let m = (q[1] / 5.0).rem_euclid(1.0);
            assert!((m - 0.5).abs() < 1e-6, "{q:?}");
        }
    }
}
