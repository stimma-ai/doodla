//! Engraving and block cutting: lines whose width carries the tone.
//!
//! Tone is reproduced by area: at darkness `t` the line sets together cover `t` of
//! the paper (crossing sets combine like overlapping ink, `1 - (1 - a)(1 - b)`).
//! Each extra set fades in above its own threshold and the sets already present
//! thin a little to make room, so cross-hatching appears in the shadows without a
//! step in tone.

use crate::geom::{Pt, Stroke, grow, inside, noise1, normals, smoothstep, split_runs};
use crate::layout::{self, MAX_POINTS};
use crate::tone::{Orient, Tone};
use crate::{doc_len, finish_groups, middle, pen, point_arg, take_source};
use doodla_core::op::{OpCtx, Params, Value};
use doodla_core::{Error, Field, Rect, Result};
use std::f64::consts::{FRAC_PI_2, FRAC_PI_4, PI, TAU};

/// Thresholds at which each set of lines comes in, by number of sets.
/// For 2 layers, cross-hatching enters only in the genuine darks (>= 0.56).
const THRESHOLDS: [[f64; 4]; 4] =
    [[0.0, 2.0, 2.0, 2.0], [0.0, 0.56, 2.0, 2.0], [0.0, 0.46, 0.70, 2.0], [0.0, 0.40, 0.60, 0.78]];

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
                    (0..4).map(|k| if k == 0 { 1.0 } else { smoothstep(tau[k], tau[k] + 0.16, t) }).collect();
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

/// A centerline with a coordinate along it that waves are phased by, plus flags for
/// graceful internal-end tapering.
pub struct Center {
    /// Points.
    pub pts: Vec<Pt>,
    /// Wave phase coordinate at each point (document units).
    pub s: Vec<f64>,
    /// True if the start stopped internally (crowding/bend) rather than leaving canvas.
    pub clip_start: bool,
    /// True if the end stopped internally (crowding/bend) rather than leaving canvas.
    pub clip_end: bool,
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

/// Centerlines of one set, with points about `step` apart: analytic layouts
/// (`Parallel`, `Rings`) are clipped to `ext` in global document coordinates; `Form`
/// streamlines are laid out over `canvas` so region renders match the full render
/// line for line.
pub fn centerlines(lines: &Lines, ext: Rect, canvas: Rect, d: f64, step: f64, seed: u64) -> Result<Vec<Center>> {
    let step = step.min(d / 3.0);
    Ok(match lines {
        Lines::Parallel(a) => {
            let u = [a.cos(), a.sin()];
            layout::parallel(ext, *a, d, [0.0, 0.0], step)
                .into_iter()
                .map(|(pts, _)| {
                    let s = pts.iter().map(|p| p[0] * u[0] + p[1] * u[1]).collect();
                    Center { pts, s, clip_start: false, clip_end: false }
                })
                .collect()
        }
        Lines::Rings(c) => layout::concentric_arc(ext, *c, d, step, "engrave")?
            .into_iter()
            .map(|(pts, s)| Center { pts, s, clip_start: false, clip_end: false })
            .collect(),
        Lines::Form(o) => layout::streamlines_ex(o, canvas, d, 0.64, d / 3.0, seed)
            .into_iter()
            .map(|sl| {
                // Streamlines are traced at a third of the spacing; finer detail
                // along them (short waves) needs more points.
                let pts = if step < d / 3.0 - 1e-12 { crate::geom::resample(&sl.pts, step) } else { sl.pts };
                let s = crate::geom::arc_lengths(&pts);
                Center { pts, s, clip_start: sl.clip_start, clip_end: sl.clip_end }
            })
            .collect(),
    })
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

/// Gracefully tapers widths at internally-terminated ends of a streamline so
/// converging lines thin to needle-fine points in lights/midtones while keeping
/// a smooth floor in deep darks (avoiding white wedge notches in solid shadows).
fn taper_clipped_ends(c: &Center, w: &mut [f64], d: f64, taper_len: f64) {
    if (!c.clip_start && !c.clip_end) || c.s.len() < 2 {
        return;
    }
    let s0 = c.s[0];
    let s1 = *c.s.last().unwrap();
    let total = (s1 - s0).max(1e-9);
    let len = taper_len.min(total * 0.45);
    if len <= 1e-9 {
        return;
    }
    for i in 0..w.len() {
        let mut k = 1.0f64;
        if c.clip_start {
            let d0 = c.s[i] - s0;
            if d0 < len {
                k = k.min(smoothstep(0.0, len, d0));
            }
        }
        if c.clip_end {
            let d1 = s1 - c.s[i];
            if d1 < len {
                k = k.min(smoothstep(0.0, len, d1));
            }
        }
        if k < 1.0 {
            let floor = 0.72 * smoothstep(0.55 * d, 0.82 * d, w[i]);
            w[i] *= floor + (1.0 - floor) * k;
        }
    }
}

/// Fails early when lines `d` apart, sampled every `step`, would need more points
/// than any picture is worth over `area` (the canvas, which form lines always cover).
pub fn check_budget(area: Rect, d: f64, step: f64, sets: usize, who: &str) -> Result<()> {
    let pts = (area.w + 2.0 * d) * (area.h + 2.0 * d) / (d * step.min(d)).max(1e-300) * sets as f64;
    if !(pts <= MAX_POINTS as f64 * 2.0) {
        return Err(Error::value(format!(
            "{who}: a spacing of {d:.3} units (sampled every {step:.3}) is too fine for a {:.0} x {:.0} area; use a larger spacing or wavelength",
            area.w, area.h
        )));
    }
    Ok(())
}

/// Angles of the line sets relative to the first, for `layers` sets crossing at `cross`.
pub fn set_offsets(cross: f64, layers: i64) -> Vec<f64> {
    [0.0, cross, -cross, FRAC_PI_2][..layers.clamp(1, 4) as usize].to_vec()
}

/// Distinct crossing offsets: sets whose lines would run the same way (a crossing
/// angle of 0 or a half turn) are dropped, since they would only redraw the first set.
pub fn distinct_offsets(offsets: &[f64]) -> Vec<f64> {
    let mut out: Vec<f64> = Vec::new();
    for &o in offsets {
        let same = out.iter().any(|&q| {
            let a = (o - q).rem_euclid(PI);
            a.min(PI - a) < 0.02
        });
        if !same {
            out.push(o);
        }
    }
    out
}

fn source_orient(p: &Params, tone: &Tone, d: f64, angle: f64, smooth: f64, who: &str) -> Result<Orient> {
    Ok(match Orient::from_value(p.get("flow"), &format!("{who}: flow"))? {
        Some(o) => o,
        None => Orient::from_tone(tone, doc_len(p, "smooth", smooth * d), angle),
    })
}

fn line_kind(
    p: &Params,
    mode: &str,
    tone: &Tone,
    d: f64,
    angle: f64,
    canvas: Rect,
    smooth: f64,
    who: &str,
) -> Result<Lines> {
    let mode = if p.is_set("flow") { "form" } else { mode };
    Ok(match mode {
        "parallel" => Lines::Parallel(angle),
        "concentric" => Lines::Rings(point_arg(p.get("center"), middle(canvas), &format!("{who}: center"))?),
        "across" => Lines::Form(source_orient(p, tone, d, angle + FRAC_PI_2, smooth, who)?.rotated(FRAC_PI_2)),
        _ => Lines::Form(source_orient(p, tone, d, angle, smooth, who)?),
    })
}

/// The settings of an engraving style: anything the caller sets explicitly wins.
pub struct Style {
    /// True for `style="banknote"`.
    pub banknote: bool,
    /// `lines`.
    pub lines: &'static str,
    /// `angle`, radians.
    pub angle: f64,
    /// `cross`, radians.
    pub cross: f64,
    /// `dots`.
    pub dots: f64,
    /// `gamma`.
    pub gamma: f64,
    /// `contrast`.
    pub contrast: f64,
    /// Default smoothing of form lines, in spacings.
    pub smooth: f64,
    /// Default lines per inch.
    pub per_inch: f64,
}

impl Style {
    /// The style `p` asks for, with its explicit arguments applied.
    pub fn of(p: &Params) -> Style {
        let banknote = p.s("style") == "banknote";
        let base = if banknote {
            // Banknote portraiture: fine horizontal/globe-latitude modeling lines across
            // the broad form, a calm separate straight background, a second set crossing
            // in the shadows, fine burin dashes/dots in the lightest skin tones, and
            // crisp intaglio tone contrast.
            Style {
                banknote: true,
                lines: "across",
                angle: 0.0,
                cross: 55f64.to_radians(),
                dots: 0.35,
                gamma: 1.15,
                contrast: 0.14,
                smooth: 18.0,
                per_inch: 48.0,
            }
        } else {
            Style {
                banknote: false,
                lines: "form",
                angle: -std::f64::consts::FRAC_PI_6,
                cross: FRAC_PI_4,
                dots: 0.0,
                gamma: 1.0,
                contrast: 0.0,
                smooth: 11.0,
                per_inch: 24.0,
            }
        };
        // These parameters are optional so a style can tell what the caller gave.
        let lines = match if p.is_set("lines") { p.s("lines") } else { base.lines } {
            "across" => "across",
            "parallel" => "parallel",
            "concentric" => "concentric",
            _ => "form",
        };
        Style {
            banknote,
            lines,
            angle: if p.is_set("angle") { p.angle("angle") } else { base.angle },
            cross: if p.is_set("cross") { p.angle("cross") } else { base.cross },
            dots: if p.is_set("dots") { p.f("dots") } else { base.dots },
            gamma: if p.is_set("gamma") { p.f("gamma") } else { base.gamma },
            contrast: if p.is_set("contrast") { p.f("contrast") } else { base.contrast },
            smooth: base.smooth,
            per_inch: base.per_inch,
        }
    }
}

/// Applies subtle local micro-contrast (unsharp detail) to `tone` so fine portrait
/// features (eyes, eyelids, nostrils, lips, highlights) carry crisp engraving bite
/// through line weight alone. Has zero effect on flat regions.
fn sharpen_tone(tone: &mut Tone, sigma: f64, gain: f32) {
    let mut low = tone.clone();
    low.blur(sigma);
    for (v, &l) in tone.f.data.iter_mut().zip(&low.f.data) {
        let diff = *v - l;
        *v = (*v + gain * diff).clamp(0.0, 1.0);
    }
}

/// Fast deterministic 64-bit mix returning a uniform float in `[0, 1)`.
#[inline]
fn hash_u01(mut x: u64) -> f64 {
    x = x.wrapping_add(0x9e37_79b9_7f4a_7c15);
    x = (x ^ (x >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
    x = (x ^ (x >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
    x ^= x >> 31;
    ((x >> 11) as f64) * (1.0 / ((1u64 << 53) as f64))
}

/// Emits a primary banknote modeling centerline, breaking the lightest skin tones
/// (`t < 0.23`) into a unified progression of fine pinpoint burin dots -> micro-flicks
/// -> tapered short dashes -> continuous swelling modeling lines along shared cell
/// centers with hashed per-line phase (zero diagonal moire lattice).
#[allow(clippy::too_many_arguments)]
fn emit_banknote_line(
    c: &Center,
    line_idx: usize,
    seed: u64,
    tone_s: &crate::tone::ToneSampler<'_>,
    widths: &Widths,
    d: f64,
    weight: f64,
    merge: bool,
    min_w: f64,
    dots: f64,
    out_lines: &mut Vec<Stroke>,
    out_dots: &mut Vec<Stroke>,
) {
    let n = c.pts.len();
    if n < 2 {
        return;
    }
    let dash_strength = (dots / 0.35).clamp(0.0, 1.0);
    let period = 1.85 * d;
    let line_key = seed ^ ((line_idx as u64).wrapping_mul(0xd1b5_4a32_d192_ed03));
    let phase = hash_u01(line_key) * period;

    let mut w = Vec::with_capacity(n);
    for i in 0..n {
        let q = c.pts[i];
        let t = tone_s.at(q[0], q[1]);
        let mut wk = widths.at(t)[0] * d;
        if merge {
            wk = wk.max(weight * d * (1.0 + 0.35 * smoothstep(0.93, 1.0, t)) * smoothstep(0.91, 0.98, t));
        }
        if dash_strength > 0.0 && t < 0.23 {
            if t < 0.09 {
                // Lightest skin tones are carried by exact pinpoint burin dots below.
                wk *= 1.0 - dash_strength;
            } else {
                // Light-to-mid transition: fine tapered short dashes growing out of
                // the exact dot centers and merging smoothly into the continuous line.
                let blend = smoothstep(0.09, 0.23, t);
                let duty = 1.0 - dash_strength * (1.0 - blend) * 0.64;
                let pos = (c.s[i] + phase) / period;
                let m = (pos - 0.5).round() as i64;
                let jit =
                    (hash_u01(line_key ^ (m as u64).wrapping_mul(0x94d0_49bb_1331_11eb)) - 0.5) * 0.24 * (1.0 - blend);
                let u = pos - (m as f64 + 0.5 + jit);
                let dist = (u.abs() * 2.0).min(1.0);
                if dist < duty {
                    let tip = 1.0 - smoothstep(duty * 0.48, duty, dist);
                    let w_comp = (wk / duty.max(0.36)).min(0.24 * d);
                    let shaped = w_comp * (0.30 + 0.70 * tip);
                    wk = wk + (shaped - wk) * dash_strength * (1.0 - blend);
                } else {
                    wk *= 1.0 - dash_strength * (1.0 - blend);
                }
            }
        }
        w.push(wk);
    }
    taper_clipped_ends(c, &mut w, d, 1.2 * d);
    split_runs(&c.pts, &w, min_w, out_lines);

    // Place exact, non-aliased pinpoint burin dots at the exact same cell centers
    // in the lightest skin tones, fading out smoothly as the dashes take over.
    if dash_strength > 0.0 {
        let s0 = c.s[0];
        let s1 = c.s[n - 1];
        let m0 = ((s0 + phase) / period - 0.5).floor() as i64 - 1;
        let m1 = ((s1 + phase) / period - 0.5).ceil() as i64 + 1;
        let mut seg = 0usize;
        for m in m0..=m1 {
            let jit = (hash_u01(line_key ^ (m as u64).wrapping_mul(0x94d0_49bb_1331_11eb)) - 0.5) * 0.24;
            let st = (m as f64 + 0.5 + jit) * period - phase;
            if st < s0 || st > s1 {
                continue;
            }
            while seg + 1 < n - 1 && c.s[seg + 1] < st {
                seg += 1;
            }
            let ds = (c.s[seg + 1] - c.s[seg]).max(1e-12);
            let frac = ((st - c.s[seg]) / ds).clamp(0.0, 1.0);
            let px = c.pts[seg][0] + (c.pts[seg + 1][0] - c.pts[seg][0]) * frac;
            let py = c.pts[seg][1] + (c.pts[seg + 1][1] - c.pts[seg][1]) * frac;
            let t = tone_s.at(px, py);
            if (0.015..0.11).contains(&t) {
                let fade_hi = 1.0 - smoothstep(0.078, 0.11, t);
                let fade_lo = smoothstep(0.015, 0.032, t);
                let area = t * period * d * dash_strength * fade_hi * fade_lo;
                let dia = (4.0 * area / PI).sqrt().min(0.24 * d);
                if dia >= min_w * 1.4 {
                    out_dots.push(Stroke::dot(px, py, dia));
                }
            }
        }
    }
}

/// Evaluates widths and emits strokes for one centerline `c` of set `k`.
/// For crossing sets (`k >= 1`), `sharp_gate` caps the blurred tone at the sharp
/// local tone so cross-hatching never bleeds teeth across bright silhouettes or
/// slashes across bright highlights, while remaining exact on flat tones.
#[allow(clippy::too_many_arguments)]
fn emit_standard_line(
    c: &Center,
    k: usize,
    ts: &crate::tone::ToneSampler<'_>,
    sharp_gate: Option<&crate::tone::ToneSampler<'_>>,
    widths: &Widths,
    line_t: impl Fn(f64) -> f64,
    d: f64,
    weight: f64,
    merge: bool,
    banknote: bool,
    min_w: f64,
    out: &mut Vec<Stroke>,
) {
    let mut w: Vec<f64> = c
        .pts
        .iter()
        .map(|q| {
            let mut t = ts.at(q[0], q[1]);
            if let Some(gate) = sharp_gate {
                t = t.min(gate.at(q[0], q[1]));
            }
            let mut wk = widths.at(line_t(t))[k] * d;
            // Where lines may merge, the deepest shadows close up solid: the
            // first set swells a little past the spacing, so lines a touch
            // farther apart leave no white seam. In banknote mode, keep open
            // intaglio texture deeper into the darks before closing solid.
            if k == 0 && merge {
                let (m0, m1) = if banknote { (0.92, 0.98) } else { (0.88, 0.96) };
                wk = wk.max(weight * d * (1.0 + 0.38 * smoothstep(m0, 1.0, t)) * smoothstep(m0, m1, t));
            }
            wk
        })
        .collect();
    taper_clipped_ends(c, &mut w, d, 1.2 * d);
    split_runs(&c.pts, &w, min_w, out);
}

/// `engrave`.
pub fn engrave_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (inch, seed, canvas) = (ctx.inch, p.seed("seed"), ctx.canvas);
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let style = Style::of(p);
    let d = doc_len(p, "spacing", inch / style.per_inch);
    let angle = style.angle;
    let cross = style.cross;
    let offsets = distinct_offsets(&set_offsets(cross, p.i("layers")));
    let sets = offsets.len();
    let wave = p.f("wave") * d;
    let wave_len = doc_len(p, "wavelength", 8.0 * d);
    // Waves are sampled against their own length in document units (never the
    // pixel grid), so a short wave is drawn the same at every density.
    let step = if wave > 0.0 { (wave_len / 12.0).min(d / 3.0) } else { d / 3.0 };
    check_budget(canvas, d, step, sets, "engrave")?;
    let (src, is_self) = take_source(layer, p);
    // Sample tone on canvas so orientation, streamlines and blurring are identical
    // between full renders and cropped region renders.
    let mut tone = Tone::from_value(&src, canvas, canvas, is_self, d / 4.0, "engrave")?;
    tone.blur(if style.banknote { 0.18 * d } else { 0.30 * d });

    let use_separated = !p.is_set("flow") && matches!(style.lines, "form" | "across");
    let smooth_len = doc_len(p, "smooth", style.smooth * d);

    let (first, sep_mask, has_bg, has_subj, is_sculpt) = if use_separated {
        let mask = crate::tone::subject_mask(&tone);
        let n = mask.data.len().max(1);
        let fg_count = mask.data.iter().filter(|&&v| v >= 0.5).count();
        let fg_frac = fg_count as f64 / n as f64;
        let has_subj = fg_frac > 0.005;
        let has_bg = fg_frac < 0.995;
        if !has_subj {
            // Entire image is a flat field: one perfectly even parallel system.
            (Lines::Parallel(angle), None, true, false, false)
        } else if style.lines == "across" {
            let orient = Orient::from_sculpt(&tone, &mask, smooth_len, angle);
            (Lines::Form(orient), Some(mask), has_bg, true, true)
        } else {
            let orient = Orient::from_form(&tone, &mask, smooth_len, angle);
            (Lines::Form(orient), Some(mask), has_bg, true, false)
        }
    } else {
        let kind = line_kind(p, style.lines, &tone, d, angle, canvas, style.smooth, "engrave")?;
        (kind, None, false, true, false)
    };

    if style.banknote {
        // Gentle local micro-contrast gives eyes, lids, lips and highlights crisp
        // engraving bite through line weight alone (no effect on flat regions).
        sharpen_tone(&mut tone, 2.2 * d, 0.35);
    }
    tone.shape(style.gamma, style.contrast);
    // Crossing sets read a softer tone, so they come in as whole patches of long
    // lines rather than flickering in and out along the way.
    let mut soft = tone.clone();
    soft.blur(if style.banknote { 2.4 * d } else { 1.2 * d });
    let tone_s = tone.sampler();
    let soft_s = soft.sampler();
    let weight = p.f("weight");
    let widths = Widths::new(sets, weight);
    let merge = weight >= 0.95;
    // Lines thinner than this break off: only the faintest highlights go bare.
    let min_w = 0.012 * d;
    let dots = style.dots;
    let lozenge = matches!(&first, Lines::Parallel(_) if sets >= 2);
    // In banknote mode, `dots` drives along-line burin dashes & pinpoint dots in the
    // light skin tones rather than robbing midtone lines with inter-line polka-dots.
    let banknote_dashes = style.banknote && dots > 0.0 && matches!(&first, Lines::Form(_));
    let inter_dots = if banknote_dashes { (dots - 0.55).max(0.0) / 0.45 } else { dots };
    let dot_cell = if lozenge { 1.0 / offsets[1].sin().abs().max(0.2) } else { 1.0 };
    let line_t = |t: f64| if inter_dots > 0.0 { (t - dot_cover(inter_dots, t) / dot_cell).max(0.0) } else { t };
    let need_base_centers = inter_dots > 0.0 && !lozenge;
    let clip = grow(ext, d * 2.5 + wave);

    // Each set is laid out independently, so the sets run in parallel.
    type SetOut = (Vec<Stroke>, Vec<Stroke>, Option<Vec<Center>>);
    let per_set_with_base: Vec<Result<SetOut>> = doodla_core::par::map(sets, |k| {
        let mut out = Vec::new();
        let mut inline_dots = Vec::new();
        let ts = if k == 0 { &tone_s } else { &soft_s };
        let sharp_gate = if k > 0 { Some(&tone_s) } else { None };

        if let Some(mask) = sep_mask.as_ref() {
            let mut saved_centers: Vec<Center> = Vec::new();
            // 1. Subject system: calm singularity-free curves clipped cleanly to mask >= 0.5.
            if has_subj {
                let subj_orient = match &first {
                    Lines::Form(o) => {
                        if k == 0 {
                            o.clone()
                        } else {
                            o.rotated(offsets[k])
                        }
                    }
                    _ => unreachable!(),
                };
                let set_angle = angle + offsets[k];
                let raw_sls = if is_sculpt {
                    layout::coherent_streamlines(
                        &subj_orient,
                        canvas,
                        set_angle,
                        Some(mask),
                        d,
                        0.62,
                        d / 3.0,
                        seed.wrapping_add(k as u64),
                    )
                } else {
                    layout::streamlines_ex(&subj_orient, canvas, d, 0.66, d / 3.0, seed.wrapping_add(k as u64))
                };
                let mut line_idx = 0usize;
                for sl in raw_sls {
                    let pts = if step < d / 3.0 - 1e-12 { crate::geom::resample(&sl.pts, step) } else { sl.pts };
                    let s = crate::geom::arc_lengths(&pts);
                    let pieces: Vec<Center> = if has_bg {
                        layout::clip_by_mask(&pts, &s, sl.clip_start, sl.clip_end, mask, true)
                            .into_iter()
                            .map(|(p, sc, cs, ce)| Center { pts: p, s: sc, clip_start: cs, clip_end: ce })
                            .collect()
                    } else {
                        vec![Center { pts, s, clip_start: sl.clip_start, clip_end: sl.clip_end }]
                    };
                    for mut c in pieces {
                        let cur_idx = line_idx;
                        line_idx += 1;
                        apply_wave(&mut c, wave, wave_len);
                        if !c.pts.iter().any(|&q| inside(clip, q)) {
                            continue;
                        }
                        if k == 0 && banknote_dashes {
                            emit_banknote_line(
                                &c,
                                cur_idx,
                                seed,
                                ts,
                                &widths,
                                d,
                                weight,
                                merge,
                                min_w,
                                dots,
                                &mut out,
                                &mut inline_dots,
                            );
                        } else {
                            emit_standard_line(
                                &c,
                                k,
                                ts,
                                sharp_gate,
                                &widths,
                                line_t,
                                d,
                                weight,
                                merge,
                                style.banknote,
                                min_w,
                                &mut out,
                            );
                        }
                        if k == 0 && need_base_centers {
                            saved_centers.push(c);
                        }
                    }
                }
            }

            // 2. Background system: one perfectly even parallel ruling clipped cleanly to mask <= 0.5.
            if has_bg {
                let bg_angle = angle + offsets[k];
                let u = [bg_angle.cos(), bg_angle.sin()];
                let bg_raw = layout::parallel(grow(ext, wave), bg_angle, d, [0.0, 0.0], step);
                for (pts, _) in bg_raw {
                    let s: Vec<f64> = pts.iter().map(|p| p[0] * u[0] + p[1] * u[1]).collect();
                    for (cp, cs, _, _) in layout::clip_by_mask(&pts, &s, false, false, mask, false) {
                        let mut c = Center { pts: cp, s: cs, clip_start: false, clip_end: false };
                        apply_wave(&mut c, wave, wave_len);
                        if !c.pts.iter().any(|&q| inside(clip, q)) {
                            continue;
                        }
                        emit_standard_line(
                            &c,
                            k,
                            ts,
                            sharp_gate,
                            &widths,
                            line_t,
                            d,
                            weight,
                            merge,
                            style.banknote,
                            min_w,
                            &mut out,
                        );
                        if k == 0 && need_base_centers {
                            saved_centers.push(c);
                        }
                    }
                }
            }

            let saved = if k == 0 && need_base_centers { Some(saved_centers) } else { None };
            return Ok((out, inline_dots, saved));
        }

        // Standard unseparated path (`parallel`, `concentric`, or explicit `flow=`).
        let kind = match (&first, k) {
            (_, 0) => None,
            (Lines::Form(o), _) => Some(Lines::Form(o.rotated(offsets[k]))),
            _ => Some(Lines::Parallel(angle + offsets[k])),
        };
        let mut lines = centerlines(
            kind.as_ref().unwrap_or(&first),
            grow(ext, wave),
            canvas,
            d,
            step,
            seed.wrapping_add(k as u64),
        )?;
        for c in &mut lines {
            apply_wave(c, wave, wave_len);
            if !c.pts.iter().any(|&q| inside(clip, q)) {
                continue;
            }
            emit_standard_line(
                c,
                k,
                ts,
                sharp_gate,
                &widths,
                line_t,
                d,
                weight,
                merge,
                style.banknote,
                min_w,
                &mut out,
            );
        }
        let saved = if k == 0 && need_base_centers { Some(lines) } else { None };
        Ok((out, inline_dots, saved))
    });

    let mut per_set: Vec<Vec<Stroke>> = Vec::with_capacity(sets);
    let mut dot_strokes: Vec<Stroke> = Vec::new();
    let mut base_centers: Option<Vec<Center>> = None;
    for r in per_set_with_base {
        let (strokes, inline_dots, saved) = r?;
        per_set.push(strokes);
        dot_strokes.extend(inline_dots);
        if saved.is_some() {
            base_centers = saved;
        }
    }

    if inter_dots > 0.0 {
        let spots = match &first {
            Lines::Parallel(a) if lozenge => lozenge_centers(ext, *a, *a + offsets[1], d)?,
            _ => {
                let centers = base_centers.as_deref().unwrap_or(&[]);
                between_lines_clean(centers, canvas, ext, d)
            }
        };
        for q in spots {
            let t = tone_s.at(q[0], q[1]);
            let dia = DOT_DIA * d * dot_strength(inter_dots, t).sqrt();
            if dia >= min_w {
                dot_strokes.push(Stroke::dot(q[0], q[1], dia));
            }
        }
    }
    let ink = p.color("color");
    let mut groups: Vec<&[Stroke]> = per_set.iter().map(|g| g.as_slice()).collect();
    groups.push(&dot_strokes);
    finish_groups(layer, p, &groups, ink, d)
}

/// Diameter of a full-strength dot, as a fraction of the spacing.
const DOT_DIA: f64 = 0.56;

/// Strength 0..1 of the dots between the lines at darkness `t` (they live in the midtones).
#[inline]
fn dot_strength(dots: f64, t: f64) -> f64 {
    dots * smoothstep(0.08, 0.45, t) * (1.0 - smoothstep(0.54, 0.76, t))
}

/// Paper the dots cover at darkness `t`, with one dot per spacing squared.
#[inline]
fn dot_cover(dots: f64, t: f64) -> f64 {
    0.25 * PI * DOT_DIA * DOT_DIA * dot_strength(dots, t)
}

/// Centers of the lozenges between two families of parallel lines (through the
/// document origin) at angles `a` and `b`, over `ext`.
fn lozenge_centers(ext: Rect, a: f64, b: f64, d: f64) -> Result<Vec<Pt>> {
    let n0 = [-a.sin(), a.cos()];
    let n1 = [-b.sin(), b.cos()];
    let det = n0[0] * n1[1] - n0[1] * n1[0];
    if det.abs() < 0.2 {
        return Ok(Vec::new());
    }
    let r = grow(ext, d);
    // One lozenge per d^2 / |det| of area: refuse before enumerating.
    doodla_core::op::check_count_f64("engrave", "dots", r.w * r.h * det.abs() / (d * d), MAX_POINTS)?;
    let corners = [[r.x, r.y], [r.x + r.w, r.y], [r.x, r.y + r.h], [r.x + r.w, r.y + r.h]];
    let span = |n: Pt| {
        let v = corners.map(|c| c[0] * n[0] + c[1] * n[1]);
        (v.iter().copied().fold(f64::INFINITY, f64::min), v.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    };
    let (lo, hi) = span(n0);
    let (i0, i1) = ((lo / d).floor() as i64 - 1, (hi / d).ceil() as i64);
    let u0 = [n0[1], -n0[0]];
    let mut out = Vec::new();
    for i in i0..=i1 {
        // Walk only the stretch of line i (n0 . x = p) that crosses the area.
        let p = (i as f64 + 0.5) * d;
        let Some((t0, t1)) = crate::geom::clip_line([n0[0] * p, n0[1] * p], u0, r) else { continue };
        let at = |t: f64| [n0[0] * p + u0[0] * t, n0[1] * p + u0[1] * t];
        let (qa, qb) = (at(t0), at(t1));
        let (sa, sb) = (qa[0] * n1[0] + qa[1] * n1[1], qb[0] * n1[0] + qb[1] * n1[1]);
        let (j0, j1) = ((sa.min(sb) / d).floor() as i64 - 1, (sa.max(sb) / d).ceil() as i64);
        for j in j0..=j1 {
            let q = (j as f64 + 0.5) * d;
            // Solve n0 . x = p, n1 . x = q.
            let x = [(p * n1[1] - q * n0[1]) / det, (n0[0] * q - n1[0] * p) / det];
            if inside(r, x) {
                out.push(x);
            }
        }
    }
    Ok(out)
}

/// Points cleanly centered in the open channels between curved lines: rejects any
/// candidate closer than `0.36 * d` to any line or closer than `0.85 * d` to another dot.
fn between_lines_clean(lines: &[Center], canvas: Rect, ext: Rect, d: f64) -> Vec<Pt> {
    let bounds = grow(canvas, d);
    let cell = d.max(bounds.w.max(bounds.h) / 4096.0);
    let inv = 1.0 / cell;
    let nx = ((bounds.w * inv).ceil() as usize).max(1);
    let ny = ((bounds.h * inv).ceil() as usize).max(1);
    let key = |p: Pt| -> (isize, isize) {
        (((p[0] - bounds.x) * inv).floor() as isize, ((p[1] - bounds.y) * inv).floor() as isize)
    };

    // Index line points in a flat linked-list grid.
    let total_pts: usize = lines.iter().map(|c| c.pts.len()).sum();
    let mut l_head = vec![u32::MAX; nx * ny];
    let mut l_pts: Vec<[f32; 2]> = Vec::with_capacity(total_pts);
    let mut l_next: Vec<u32> = Vec::with_capacity(total_pts);
    for c in lines {
        for &p in &c.pts {
            let (i, j) = key(p);
            let i = i.clamp(0, nx as isize - 1) as usize;
            let j = j.clamp(0, ny as isize - 1) as usize;
            let cell_idx = j * nx + i;
            let id = l_pts.len() as u32;
            l_pts.push([p[0] as f32, p[1] as f32]);
            l_next.push(l_head[cell_idx]);
            l_head[cell_idx] = id;
        }
    }

    // Index accepted dots so neighboring lines never double-dot the same channel.
    let mut d_head = vec![u32::MAX; nx * ny];
    let mut d_pts: Vec<[f32; 2]> = Vec::new();
    let mut d_next: Vec<u32> = Vec::new();

    let near_grid = |head: &[u32], pts: &[[f32; 2]], next: &[u32], p: Pt, r2: f32| -> bool {
        let (ci, cj) = key(p);
        let px = p[0] as f32;
        let py = p[1] as f32;
        let j0 = (cj - 1).max(0) as usize;
        let j1 = (cj + 1).min(ny as isize - 1) as usize;
        let i0 = (ci - 1).max(0) as usize;
        let i1 = (ci + 1).min(nx as isize - 1) as usize;
        for j in j0..=j1 {
            let row = j * nx;
            for i in i0..=i1 {
                let mut cur = head[row + i];
                while cur != u32::MAX {
                    let q = pts[cur as usize];
                    let dx = q[0] - px;
                    let dy = q[1] - py;
                    if dx * dx + dy * dy < r2 {
                        return true;
                    }
                    cur = next[cur as usize];
                }
            }
        }
        false
    };

    let min_line_r2 = (0.36 * d * 0.36 * d) as f32;
    let min_dot_r2 = (0.85 * d * 0.85 * d) as f32;
    let clip = grow(ext, d);
    let mut out = Vec::new();
    for c in lines {
        if c.pts.len() < 2 {
            continue;
        }
        let ns = normals(&c.pts);
        let mut next_s = (c.s[0] / d).ceil() * d;
        for i in 0..c.pts.len() {
            if c.s[i] >= next_s {
                for sgn in [0.5f64, -0.5] {
                    let cand = [c.pts[i][0] + ns[i][0] * d * sgn, c.pts[i][1] + ns[i][1] * d * sgn];
                    if !inside(bounds, cand) {
                        continue;
                    }
                    if near_grid(&l_head, &l_pts, &l_next, cand, min_line_r2) {
                        continue;
                    }
                    if near_grid(&d_head, &d_pts, &d_next, cand, min_dot_r2) {
                        continue;
                    }
                    let (ci, cj) = key(cand);
                    let cell_idx = cj.clamp(0, ny as isize - 1) as usize * nx + ci.clamp(0, nx as isize - 1) as usize;
                    let id = d_pts.len() as u32;
                    d_pts.push([cand[0] as f32, cand[1] as f32]);
                    d_next.push(d_head[cell_idx]);
                    d_head[cell_idx] = id;
                    if inside(clip, cand) {
                        out.push(cand);
                    }
                }
                next_s += d;
            }
        }
    }
    out
}

/// Smooth deterministic 2D value noise in `[-1, 1]` for knife-cut block edges.
#[inline]
fn val_noise2(seed: u64, x: f64, y: f64) -> f64 {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let fx = x - ix as f64;
    let fy = y - iy as f64;
    let ux = fx * fx * (3.0 - 2.0 * fx);
    let uy = fy * fy * (3.0 - 2.0 * fy);
    let h = |a: i64, b: i64| doodla_core::rng::unit_f64(doodla_core::rng::hash(seed, &[a, b])) * 2.0 - 1.0;
    let a = h(ix, iy) + (h(ix + 1, iy) - h(ix, iy)) * ux;
    let b = h(ix, iy + 1) + (h(ix + 1, iy + 1) - h(ix, iy + 1)) * ux;
    a + (b - a) * uy
}

/// `carve`: woodcut and linocut block cutting.
///
/// Uses edge-aware tonal simplification plus local dark-feature extraction so key
/// subject features (eyes, nose, mouth, jaw edge) stay bold, razor-sharp black
/// carved shapes, with subtractive white gouges biting into shadow transitions,
/// form-following ink ridges across the lights/midtones, and clearing chatter
/// marks left in open cleared areas.
pub fn carve_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (inch, seed, canvas) = (ctx.inch, p.seed("seed"), ctx.canvas);
    let lino = p.s("style") == "linocut";
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let d = doc_len(p, "spacing", inch / if lino { 7.5 } else { 10.0 });
    check_budget(canvas, d, d / 3.0, 1, "carve")?;
    let (src, is_self) = take_source(layer, p);

    // Sample finely enough that eyes, lips and jaw edges stay razor-sharp.
    let raw = Tone::from_value(&src, canvas, canvas, is_self, d / 5.0, "carve")?;

    // Edge-aware tonal simplification: flattens smooth skin/clouds into graphic
    // planes while preserving sharp tonal boundaries.
    let simp = raw.guided_simplify(if lino { 1.35 } else { 0.85 } * d, if lino { 0.024 } else { 0.013 });

    // Local dark features (eyes, eyebrows, nostrils, mouth, jaw shadow): valleys
    // darker than their local neighborhood stay bold black even inside bright skin.
    let mut broad = simp.clone();
    broad.blur(1.8 * d);
    let n = simp.f.data.len();
    let mut valley_data = vec![0.0f32; n];
    for i in 0..n {
        valley_data[i] = (simp.f.data[i] - broad.f.data[i]).max(0.0);
    }
    let valley = Tone { f: Field::from_data(simp.f.width, simp.f.height, canvas, valley_data) };

    // Carving tone: gamma on simplified tone + local dark-valley boost before contrast.
    let gamma = p.f("gamma").max(1e-3) as f32;
    let contrast = p.f("contrast");
    let v_boost = if lino { 2.0f32 } else { 1.65f32 };
    let mut carve_data = vec![0.0f32; n];
    for i in 0..n {
        let base = simp.f.data[i].clamp(0.0, 1.0).powf(gamma);
        let v = if simp.f.data[i] > 0.14 { valley.f.data[i] * v_boost } else { 0.0 };
        carve_data[i] = (base + v).clamp(0.0, 1.0);
    }
    let mut tone = Tone { f: Field::from_data(simp.f.width, simp.f.height, canvas, carve_data) };
    tone.shape(1.0, contrast);

    let angle = p.angle("angle");
    // Linocut uses slightly broader gouge rhythm than woodcut at the same nominal spacing.
    let gd = if lino { d * 1.15 } else { d * 0.92 };
    let kind = line_kind(p, p.s("lines"), &simp, gd, angle, canvas, 6.0, "carve")?;
    let rough = p.f("roughness");
    let taper_len = if lino { 0.85 * gd } else { 2.1 * gd };
    let min_w = 0.06 * gd;
    let clip = grow(ext, gd * 2.5);
    let want_paths = p.b("paths");

    let tone_s = tone.sampler();
    let simp_s = simp.sampler();
    let valley_s = valley.sampler();

    // Single pass of calm form-following streamlines drives both:
    // - raised ink ridges & clearing marks in lights/midtones (`add_strokes`), and
    // - subtractive white gouge cuts biting into dark transition edges (`sub_strokes`).
    let mut add_strokes: Vec<Stroke> = Vec::new();
    let mut sub_strokes: Vec<Stroke> = Vec::new();
    let base_lines = centerlines(&kind, ext, canvas, gd, gd / 3.0, seed)?;
    for (li, mut c) in base_lines.into_iter().enumerate() {
        if !c.pts.iter().any(|&q| inside(clip, q)) {
            continue;
        }
        let stream = li as u64;
        let ns = normals(&c.pts);
        if rough > 0.0 {
            let wander = if lino { 0.30 } else { 0.11 } * rough * gd;
            for (i, q) in c.pts.iter_mut().enumerate() {
                let o = wander * noise1(seed, stream, c.s[i] / (2.8 * gd));
                q[0] += ns[i][0] * o;
                q[1] += ns[i][1] * o;
            }
        }
        let ns = normals(&c.pts);

        // Raised black form-following ridges in lights/midtones + clearing chatter marks.
        let mut add_w = Vec::with_capacity(c.pts.len());
        let mut sub_pts = Vec::with_capacity(c.pts.len());
        let mut sub_w = Vec::with_capacity(c.pts.len());
        for (i, (&q, &s)) in c.pts.iter().zip(&c.s).enumerate() {
            let t = tone_s.at(q[0], q[1]);
            let raw_t = simp_s.at(q[0], q[1]);
            let v = valley_s.at(q[0], q[1]);
            let knife = 1.0 + rough * (if lino { 0.24 } else { 0.28 }) * noise1(seed ^ 0x5eed, stream, s / (0.9 * gd));

            let mut rib = if lino {
                // Linocut: crisp white highlights on face, bold cuts entering in midtones.
                0.96 * smoothstep(0.24, 0.72, t)
            } else {
                // Woodcut: expressive V-gouge modeling across lights and midtones.
                1.02 * smoothstep(0.11, 0.74, t).powf(0.92)
            };
            if want_paths && t > 0.55 {
                rib = rib.max(1.32 * smoothstep(0.50, 0.85, t));
            }
            if want_paths && v > 0.10 && raw_t > 0.18 {
                rib = rib.max(1.15 * smoothstep(0.08, 0.24, v));
            }
            // Clearing / chatter marks left by the gouge in open cleared light areas.
            if rib < 0.12 && raw_t > 0.015 {
                let chatter = noise1(seed ^ 0xc4a7, stream.wrapping_mul(31), s / (1.7 * gd));
                let thr = if lino { 0.54 } else { 0.66 };
                if chatter > thr {
                    let c_amp = smoothstep(thr, 0.90, chatter) * (0.45 + 0.55 * rough);
                    rib = rib.max((if lino { 0.24 } else { 0.16 }) * c_amp);
                }
            }
            add_w.push((rib * knife).min(1.36) * gd);

            // Subtractive white gouge channel halfway between ridges, biting into the
            // edges of dark masses while protecting sharp local facial features (`v`).
            let gq = [q[0] + ns[i][0] * 0.5 * gd, q[1] + ns[i][1] * 0.5 * gd];
            sub_pts.push(gq);
            let gt = tone_s.at(gq[0], gq[1]);
            let gv = valley_s.at(gq[0], gq[1]);
            let protect = 1.0 - smoothstep(0.07, 0.16, gv);
            let cut = if lino {
                // Bold U-gouges carving into the transition edge (0.42..0.82).
                let in_band = smoothstep(0.38, 0.52, gt) * (1.0 - smoothstep(0.68, 0.84, gt));
                0.72 * in_band * protect
            } else {
                // Crisp woodcut V-gouges biting deeper into shadows (0.45..0.90).
                let in_band = smoothstep(0.42, 0.58, gt) * (1.0 - smoothstep(0.76, 0.92, gt));
                0.66 * in_band * protect
            };
            sub_w.push((cut * knife).min(0.82) * gd);
        }

        let mut runs = Vec::new();
        split_runs(&c.pts, &add_w, min_w, &mut runs);
        for mut r in runs {
            let min_len = if lino { 0.75 * gd } else { 0.85 * gd };
            if r.length() < min_len {
                continue;
            }
            let ends =
                (r.pts.first().is_some_and(|&q| inside(canvas, q)), r.pts.last().is_some_and(|&q| inside(canvas, q)));
            taper(&mut r, taper_len, lino, ends);
            add_strokes.push(r);
        }

        if !want_paths {
            let mut sruns = Vec::new();
            split_runs(&sub_pts, &sub_w, 0.08 * gd, &mut sruns);
            for mut r in sruns {
                if r.length() < 0.7 * gd {
                    continue;
                }
                let ends = (
                    r.pts.first().is_some_and(|&q| inside(canvas, q)),
                    r.pts.last().is_some_and(|&q| inside(canvas, q)),
                );
                taper(&mut r, taper_len * 0.85, lino, ends);
                sub_strokes.push(r);
            }
        }
    }

    // Bold carved outlines around the main shapes and facial features.
    let outline = p.f("outline");
    let edges = if outline > 0.0 {
        let width = outline * if lino { 0.58 } else { 0.40 } * d;
        let hi = (0.28 - 0.12 * outline).max(0.12) as f32;
        let lo = (hi * 0.45).max(0.06);
        pen::outlines_tuned(&simp, d * 0.90, width, rough * 0.55, hi, lo, seed)
    } else {
        Vec::new()
    };

    let ink = p.color("color");
    if want_paths {
        return finish_groups(layer, p, &[&add_strokes, &edges], ink, gd);
    }

    // Crisp antialiased bold black carved shapes (shadows + eyes/nose/mouth/jaw features)
    // combined with subtractive white gouges, raised ink ridges, and carved outlines.
    // Precompute the smooth mass signal on the tone grid (d/5 resolution), then apply
    // the crisp threshold after bilinear sampling so edges stay sharp at any zoom.
    let mass_th = if lino { 0.52 } else { 0.62 };
    let feat_gain = if lino { 2.5 } else { 2.1 };
    let kn_amp = rough * if lino { 0.045 } else { 0.032 };
    let kn_inv = 1.0 / (0.65 * d).max(1e-6);
    let kn_seed = seed ^ 0x4b4e_1fe1;
    let (gw, gh) = (simp.f.width, simp.f.height);
    let cw = canvas.w / gw as f64;
    let ch = canvas.h / gh as f64;
    let mut sig_data = vec![0.0f32; gw * gh];
    doodla_core::par::rows_mut(&mut sig_data, gw, |y, row| {
        let dy = canvas.y + (y as f64 + 0.5) * ch;
        let base = y * gw;
        for (x, out) in row.iter_mut().enumerate() {
            let idx = base + x;
            let t = tone.f.data[idx] as f64;
            let raw_t = simp.f.data[idx] as f64;
            let v = valley.f.data[idx] as f64;
            let feat = if raw_t > 0.17 && v > 0.08 { 0.43 + v * feat_gain } else { 0.0 };
            let kn = if kn_amp > 0.0 {
                let dx = canvas.x + (x as f64 + 0.5) * cw;
                kn_amp * val_noise2(kn_seed, dx * kn_inv, dy * kn_inv)
            } else {
                0.0
            };
            *out = (t.max(feat) + kn).clamp(0.0, 1.0) as f32;
        }
    });
    let sig_tone = Tone { f: Field::from_data(gw, gh, canvas, sig_data) };
    let sig_s = sig_tone.sampler();
    let mass_fn = |x: f64, y: f64| -> f32 {
        let sig = sig_s.at(x, y);
        smoothstep(mass_th - 0.032, mass_th + 0.032, sig) as f32
    };
    crate::render::draw_carve(layer, mass_fn, &sub_strokes, &add_strokes, &edges, ink)?;
    Ok(Value::None)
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
        let pts = lozenge_centers(Rect::new(0.0, 0.0, 50.0, 50.0), 0.0, 1.0, 5.0).unwrap();
        assert!(pts.len() > 50);
        for q in pts {
            // Half a spacing from the nearest horizontal line.
            let m = (q[1] / 5.0).rem_euclid(1.0);
            assert!((m - 0.5).abs() < 1e-6, "{q:?}");
        }
    }
}
