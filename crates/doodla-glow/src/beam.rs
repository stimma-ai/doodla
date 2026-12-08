//! Beams: a spot of light traced along paths, as on a vector display, an
//! oscilloscope or a laser projector, and a light carried through a long exposure.
//!
//! The spot deposits light in proportion to the time it spends at each place, so
//! slow parts, corners and ends are brighter and fast strokes dimmer. Each place
//! then fades with the phosphor's persistence from the moment the spot passed.

use crate::geom::{P2, dist, lerp2, turn};
use crate::input::{self, Line};
use crate::light::{self, Finish, LightBuf, Prim, mix3, scale3};
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value, check_count};
use doodla_core::{Color, Layer, Result, rng};

// ---------------------------------------------------------------------------
// Shared parameters

pub(crate) const POINTS: ParamSpec =
    ParamSpec::new("points", ParamKind::Any, doodla_core::op::DefaultValue::Required).placed().doc(
        "The paths in document units: an (N, 2) array of x, y, a list of them, a Path, an SVG path string, \
         or letter outlines from text_paths() or vector_text(). A third column sets brightness per point.",
    );
pub(crate) const T: ParamSpec = ParamSpec::float("t", 0.0)
    .optional()
    .range(-1e9, 1e9)
    .sweep(0.0, 1.0)
    .doc("Time in seconds; drives persistence, flicker and jitter.");
pub(crate) const GLOW: ParamSpec =
    ParamSpec::float("glow", 1.0).range(0.0, 20.0).sweep(0.0, 3.0).doc("Strength of the halo around bright light.");
pub(crate) const WHITEN: ParamSpec = ParamSpec::float("whiten", 0.6)
    .range(0.0, 8.0)
    .sweep(0.0, 2.0)
    .doc("How fast very bright cores run to white while their halo keeps its color.");
pub(crate) const FLICKER: ParamSpec = ParamSpec::float("flicker", 0.0)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("Unsteadiness of the light from frame to frame.");
pub(crate) const SEED: ParamSpec = ParamSpec::seed("seed").doc("Seed for jitter and flicker.");
pub(crate) const LINEAR: ParamSpec = ParamSpec::bool("linear", true)
    .doc("Add the light in linear light, as light adds (true); false adds it to the stored colors directly.");

/// Frames per second at which flicker and jitter pick new random values; between
/// frames they blend smoothly, so closely spaced times never jump.
pub(crate) const FPS: f64 = 60.0;

/// Largest glow radius, in pixels.
pub(crate) const MAX_GLOW_PX: usize = 1 << 20;

/// Most light primitives one call may build (about 56 bytes each).
pub(crate) const MAX_PRIMS: usize = 4_000_000;

/// The frame before time `t` and how far (smoothstepped, 0..1) `t` is toward the next.
pub(crate) fn frame_blend(t: f64) -> (i64, f32) {
    let x = t * FPS;
    let f0 = x.floor();
    let fr = ((x - f0) as f32).clamp(0.0, 1.0);
    (f0 as i64, fr * fr * (3.0 - 2.0 * fr))
}

fn flicker_frame(seed: u64, id: i64, f: i64, amount: f32) -> f32 {
    let u = rng::unit_f32(rng::hash3(seed ^ 0xF11C, id, f, 1));
    let v = rng::unit_f32(rng::hash3(seed ^ 0xF11C, id, f.div_euclid(4), 2));
    // Small ripple every frame, and occasional deep dropouts on slower beats.
    let ripple = 1.0 - 0.25 * amount * u;
    let drop = if v < 0.18 * amount * amount { 0.15 + 0.5 * u } else { 1.0 };
    ripple * drop
}

/// A flicker multiplier for item `id` at time `t`: one when `amount` is zero, dipping
/// toward zero now and then as `amount` grows. New values arrive every frame and
/// blend into each other in between.
pub(crate) fn flicker_gain(seed: u64, id: i64, t: f64, amount: f32) -> f32 {
    if amount <= 0.0 {
        return 1.0;
    }
    let (f, s) = frame_blend(t);
    let a = flicker_frame(seed, id, f, amount);
    if s <= 0.0 { a } else { a + (flicker_frame(seed, id, f + 1, amount) - a) * s }
}

/// Spot deviation in pixels for a beam `width` (document units, about the width at
/// half the peak) at `density`.
pub(crate) fn spot_sigma(width_px: f32) -> f32 {
    width_px / 2.355
}

/// A color as linear light (or as stored, when the op works on stored colors), scaled
/// by its alpha.
pub(crate) fn color3(c: Color, linear: bool) -> [f32; 3] {
    if linear { light::lin(c) } else { [c.r * c.a, c.g * c.a, c.b * c.a] }
}

/// The glow, haze and exposure settings of a light op: `glow`, `glow_radius` (checked
/// against [`MAX_GLOW_PX`]), `whiten`, `linear`, and `haze` as given. The haze is capped
/// by the document's size, not the layer's, so a region render matches the full one.
pub(crate) fn finish_args(ctx: &OpCtx, p: &Params, haze: f32) -> Result<Finish> {
    let r = p.len("glow_radius");
    ctx.check_count_f64("glow_radius in pixels", r, MAX_GLOW_PX)?;
    let c = ctx.canvas;
    Ok(Finish {
        glow: p.f("glow") as f32,
        radius: r as f32,
        haze,
        haze_cap: (c.w.max(c.h) * ctx.density * 0.35) as f32,
        whiten: p.f("whiten") as f32,
        linear: p.b("linear"),
    })
}

/// The reach of an op that glows with `glow` and `glow_radius` and no haze.
pub(crate) fn glow_reach(p: &Params) -> f64 {
    Finish::reach(p.f("glow") as f32, p.len("glow_radius") as f32, 0.0)
}

fn beam_reach(p: &Params) -> f64 {
    Finish::reach(p.f("glow") as f32, p.len("glow_radius") as f32, p.f("haze") as f32)
}

/// Spreads and exposes the light of `buf` onto `layer`.
pub(crate) fn finish(layer: &mut Layer, buf: LightBuf, f: &Finish) {
    light::finish_glow(layer, buf, f);
}

/// Pixels of `layer` (expanded by `margin`) as `[x0, y0, x1, y1]`: light built outside
/// it cannot reach the layer.
fn view(layer: &Layer, margin: f32) -> [f32; 4] {
    [-margin, -margin, layer.width as f32 + margin, layer.height as f32 + margin]
}

/// The part `[u0, u1]` of segment `a -> b` inside rectangle `r`, if any.
pub(crate) fn clip(a: P2, b: P2, r: [f32; 4]) -> Option<(f64, f64)> {
    let (mut u0, mut u1) = (0.0f64, 1.0f64);
    let d = [(b[0] - a[0]) as f64, (b[1] - a[1]) as f64];
    for k in 0..2 {
        let (lo, hi, p) = (r[k] as f64, r[k + 2] as f64, a[k] as f64);
        if d[k].abs() < 1e-12 {
            if p < lo || p > hi {
                return None;
            }
            continue;
        }
        let (mut t0, mut t1) = ((lo - p) / d[k], (hi - p) / d[k]);
        if t0 > t1 {
            std::mem::swap(&mut t0, &mut t1);
        }
        u0 = u0.max(t0);
        u1 = u1.min(t1);
        if u0 > u1 {
            return None;
        }
    }
    Some((u0, u1))
}

// ---------------------------------------------------------------------------
// Tracing

/// When the spot passes each place, and how bright the place still is.
#[derive(Clone, Copy, Debug)]
struct Clock {
    /// Where the spot is now, in trace time.
    now: f64,
    /// Length of one full trace, in trace time.
    total: f64,
    /// Persistence in trace time (0 keeps everything drawn so far at full strength).
    tau: f64,
    /// Whether the trace repeats.
    repeat: bool,
}

impl Clock {
    /// Age of a place the spot passed at trace time `at`, or `None` if it has not yet.
    fn age(&self, at: f64) -> Option<f64> {
        if self.repeat {
            Some((self.now - at).rem_euclid(self.total))
        } else if at <= self.now {
            Some(self.now - at)
        } else {
            None
        }
    }

    /// Where the head is, in trace time.
    fn head(&self) -> f64 {
        if self.repeat { self.now.rem_euclid(self.total) } else { self.now }
    }
}

/// How a trace looks: colors (linear), spot size, and how energy follows time.
struct Look {
    fresh: [f32; 3],
    after: [f32; 3],
    sigma_nom: f32,
    sigma: f32,
    dwell_px: f32,
    /// Energy of the moving spot (in units of `k_line` pixels of fresh light).
    head_px: f32,
    /// Each segment takes the same time (points were sampled at equal times).
    per_segment: bool,
}

impl Look {
    /// Color still glowing at `age` (trace time) with persistence `tau`.
    fn at_age(&self, age: Option<f64>, tau: f64) -> [f32; 3] {
        let Some(age) = age else { return [0.0; 3] };
        if tau <= 0.0 {
            return self.fresh;
        }
        let slow = (-age / tau).exp() as f32;
        let fast = (-age / (0.3 * tau)).exp() as f32;
        // Fresh light is the beam color; what lingers is the afterglow color.
        let f = scale3(self.fresh, fast);
        let a = scale3(self.after, (slow - fast).max(0.0));
        [f[0] + a[0], f[1] + a[1], f[2] + a[2]]
    }
}

/// Marks repeating along a stroke every `period` pixels of distance, at the fractions
/// `fracs` of each period: dash edges, color changes.
struct Periodic {
    period: f64,
    fracs: Vec<f64>,
}

/// Where the moving spot is: position, brightness level, stroke gain, distance along.
type Head = (P2, f32, f32, usize, f64);

/// Builds the light primitives for strokes `strokes` (pixels, with a level per point).
/// `color_at(stroke, dist)` gives an extra color multiplier along each stroke (for
/// color-cycling lights); `marks` are where that color changes; `gaps` is an optional
/// `(period, duty)` blinking of the light along the path. Only pieces within `view`
/// are built, so very long paths cost what their visible part costs.
#[allow(clippy::too_many_arguments)]
fn trace(
    op: &str,
    strokes: &[(Vec<P2>, Vec<f32>)],
    look: &Look,
    clock: Option<Clock>,
    gains: &[f32],
    color_at: &dyn Fn(usize, f64) -> [f32; 3],
    marks: &[Periodic],
    gaps: Option<(f64, f64)>,
    view: [f32; 4],
) -> Result<Vec<Prim>> {
    let k_line = (2.0 * std::f32::consts::PI).sqrt() * look.sigma_nom;
    let mut prims = Vec::new();
    let mut marks: Vec<&Periodic> = marks.iter().collect();
    let gap_marks = gaps.map(|(period, duty)| Periodic { period, fracs: vec![0.0, duty] });
    if let Some(g) = &gap_marks {
        marks.push(g);
    }
    // Average segment length, for equal-time pacing.
    let (mut sum, mut cnt) = (0.0f64, 0usize);
    for (p, _) in strokes {
        for w in p.windows(2) {
            sum += dist(w[0], w[1]) as f64;
            cnt += 1;
        }
    }
    let mean = if cnt > 0 { (sum / cnt as f64).max(1e-3) } else { 1.0 };
    // Trace times: every segment and every vertex dwell, in order, plus blanked jumps.
    let seg_time = |len: f64| -> f64 { if look.per_segment { mean } else { len } };
    let dwell_time = |tr: f32| (look.dwell_px * tr) as f64;
    let mut starts = Vec::with_capacity(strokes.len());
    let mut tcur = 0.0f64;
    let mut prev_end: Option<P2> = None;
    for (p, _) in strokes {
        if let Some(e) = prev_end {
            tcur += 0.25 * dist(e, p[0]) as f64;
        }
        starts.push(tcur);
        tcur += dwell_time(1.0);
        for i in 0..p.len() - 1 {
            tcur += seg_time(dist(p[i], p[i + 1]) as f64);
            if i + 2 < p.len() {
                tcur += dwell_time(turn(p[i], p[i + 1], p[i + 2]));
            }
        }
        tcur += dwell_time(0.6);
        prev_end = p.last().copied();
    }
    let clock = clock.map(|c| Clock { total: tcur.max(1e-9), now: c.now * tcur, tau: c.tau * tcur, repeat: c.repeat });
    let tau = clock.map_or(0.0, |c| c.tau);
    let age = |at: f64| clock.map_or(Some(0.0), |c| c.age(at));
    let mut head: Option<Head> = None;
    let in_view =
        |c: P2, r: f32| c[0] + r >= view[0] && c[0] - r <= view[2] && c[1] + r >= view[1] && c[1] - r <= view[3];
    let push = |prims: &mut Vec<Prim>, p: Prim| -> Result<()> {
        check_count(op, "light pieces", prims.len() + 1, MAX_PRIMS)?;
        prims.push(p);
        Ok(())
    };

    for (si, (p, lv)) in strokes.iter().enumerate() {
        let g = gains.get(si).copied().unwrap_or(1.0);
        let mut tt = starts[si];
        let mut s_along = 0.0f64;
        // The spot settles at the ends and corners: extra bright dots.
        let dot = |c: P2, at: f64, tr: f32, lvl: f32, s: f64, prims: &mut Vec<Prim>| -> Result<()> {
            let k = k_line * look.dwell_px * tr * lvl * g;
            if !(k > 0.0) || !in_view(c, 4.0 * look.sigma) {
                return Ok(());
            }
            let col = look.at_age(age(at), tau);
            let tint = color_at(si, s);
            let e = [col[0] * tint[0], col[1] * tint[1], col[2] * tint[2]];
            if e.iter().any(|&v| v > 0.0) {
                push(prims, Prim::Dot { c, e: scale3(e, k), sigma: look.sigma })?;
            }
            Ok(())
        };
        if gaps.is_none() {
            dot(p[0], tt, 1.0, lv[0], 0.0, &mut prims)?;
        }
        tt += dwell_time(1.0);
        for i in 0..p.len() - 1 {
            let (a, b) = (p[i], p[i + 1]);
            let len = dist(a, b) as f64;
            let dt = seg_time(len);
            let gain = if look.per_segment { (mean / len.max(1e-3)).clamp(0.05, 12.0) as f32 } else { 1.0 };
            let (t_seg, s_seg) = (tt, s_along);
            tt += dt;
            s_along += len;
            let mut cuts: Vec<f64> = vec![0.0, 1.0];
            if let Some(c) = clock {
                let rel = c.head();
                let head_in = rel > t_seg && rel < t_seg + dt;
                if head_in {
                    let u = (rel - t_seg) / dt;
                    cuts.push(u);
                    let lvl = lv[i] + (lv[i + 1] - lv[i]) * u as f32;
                    head = Some((lerp2(a, b, u as f32), lvl, g, si, s_seg + u * len));
                }
                // The youngest light on this segment; long-faded light needs no detail.
                let youngest = if head_in {
                    Some(0.0)
                } else if c.repeat {
                    c.age(t_seg + dt)
                } else if t_seg >= c.now {
                    None
                } else {
                    Some(c.now - (t_seg + dt).min(c.now))
                };
                let Some(youngest) = youngest else { continue };
                let n = if c.tau > 0.0 && youngest < 12.0 * c.tau {
                    ((dt / (0.15 * c.tau)).ceil() as usize).clamp(1, 96)
                } else {
                    1
                };
                cuts.extend((1..n).map(|k| k as f64 / n as f64));
            }
            // Only the part that can light the layer is built.
            let Some((v0, v1)) = clip(
                a,
                b,
                [
                    view[0] - 4.0 * look.sigma,
                    view[1] - 4.0 * look.sigma,
                    view[2] + 4.0 * look.sigma,
                    view[3] + 4.0 * look.sigma,
                ],
            ) else {
                continue;
            };
            if len > 0.0 {
                let (lo, hi) = (s_seg + v0 * len, s_seg + v1 * len);
                for m in &marks {
                    // One mark beyond each end of the visible part, so the pieces are the
                    // same ones a larger view would build.
                    let k0 = (lo / m.period).floor() as i64 - 1;
                    let k1 = (hi / m.period).ceil() as i64 + 1;
                    for k in k0..=k1 {
                        for &fr in &m.fracs {
                            let u = ((k as f64 + fr) * m.period - s_seg) / len;
                            if u > 0.0 && u < 1.0 {
                                cuts.push(u);
                            }
                        }
                    }
                    check_count(op, "light pieces", prims.len() + cuts.len(), MAX_PRIMS)?;
                }
            }
            cuts.sort_by(f64::total_cmp);
            cuts.dedup_by(|x, y| (*x - *y).abs() < 1e-12);
            for w in cuts.windows(2) {
                let (u0, u1) = (w[0], w[1]);
                if u1 <= v0 || u0 >= v1 {
                    continue;
                }
                let (s0, s1) = (s_seg + u0 * len, s_seg + u1 * len);
                if let Some((period, duty)) = gaps {
                    let mid = 0.5 * (s0 + s1);
                    if (mid / period).rem_euclid(1.0) >= duty {
                        continue;
                    }
                }
                let (t0, t1) = (t_seg + u0 * dt, t_seg + u1 * dt);
                // A piece never contains the head, so its age runs linearly from end to
                // end; taking it from the middle keeps the head's own side of each cut.
                let (ca, cb) = match clock {
                    None => (look.fresh, look.fresh),
                    Some(c) => {
                        let mid = 0.5 * (t0 + t1);
                        let Some(am) = c.age(mid) else { continue };
                        let a0 = am + (mid - t0);
                        let a1 = (am - (t1 - mid)).max(0.0);
                        (look.at_age(Some(a0), tau), look.at_age(Some(a1), tau))
                    }
                };
                let (ta, tb) = (color_at(si, s0), color_at(si, s1));
                let la = lv[i] + (lv[i + 1] - lv[i]) * u0 as f32;
                let lb = lv[i] + (lv[i + 1] - lv[i]) * u1 as f32;
                let ka = gain * g * la;
                let kb = gain * g * lb;
                let ea = [ca[0] * ta[0] * ka, ca[1] * ta[1] * ka, ca[2] * ta[2] * ka];
                let eb = [cb[0] * tb[0] * kb, cb[1] * tb[1] * kb, cb[2] * tb[2] * kb];
                if ea.iter().chain(&eb).all(|&v| !(v > 0.0)) {
                    continue;
                }
                let prim =
                    Prim::line(lerp2(a, b, u0 as f32), lerp2(a, b, u1 as f32), ea, eb, look.sigma_nom, look.sigma);
                push(&mut prims, prim)?;
            }
            if i + 2 < p.len() {
                let tr = turn(a, b, p[i + 2]);
                if gaps.is_none() && tr > 0.02 {
                    dot(b, tt, tr, lv[i + 1], s_along, &mut prims)?;
                }
                tt += dwell_time(tr);
            }
        }
        if gaps.is_none() {
            let last = p.len() - 1;
            dot(p[last], tt, 0.6, lv[last], s_along, &mut prims)?;
        }
    }
    // The moving spot itself, as bright as the path and its flicker where it is.
    if let Some((h, lvl, g, si, s)) = head {
        if let Some((period, duty)) = gaps {
            if (s / period).rem_euclid(1.0) >= duty {
                return Ok(prims);
            }
        }
        let tint = color_at(si, s);
        let k = k_line * look.head_px * lvl * g;
        let e = [look.fresh[0] * tint[0] * k, look.fresh[1] * tint[1] * k, look.fresh[2] * tint[2] * k];
        if k > 0.0 {
            push(&mut prims, Prim::Dot { c: h, e, sigma: look.sigma })?;
        }
    }
    Ok(prims)
}

/// Strokes in pixels with a brightness per point, jittered: every point wanders by a
/// random offset that changes every frame and blends smoothly between frames.
fn prepare(lines: &[Line], layer: &Layer, jitter_px: f32, seed: u64, t: f64) -> Vec<(Vec<P2>, Vec<f32>)> {
    let (f, s) = frame_blend(t);
    lines
        .iter()
        .enumerate()
        .map(|(si, l)| {
            let mut p = l.to_px(layer);
            let closed = input::is_closed(&p);
            if jitter_px > 0.0 {
                let n = p.len();
                let offset = |id: usize, f: i64| {
                    let mut r = rng::rng(seed ^ 0x717E, ((si as u64) << 32) ^ (id as u64) ^ ((f as u64) << 48));
                    [r.normal() as f32, r.normal() as f32]
                };
                for (i, q) in p.iter_mut().enumerate() {
                    // A closed line's last point is its first: move them together.
                    let id = if closed && i == n - 1 { 0 } else { i };
                    let (o0, o1) = (offset(id, f), offset(id, f + 1));
                    q[0] += jitter_px * (o0[0] + (o1[0] - o0[0]) * s);
                    q[1] += jitter_px * (o0[1] + (o1[1] - o0[1]) * s);
                }
            }
            let lv = (0..l.pts.len()).map(|i| l.level_at(i)).collect();
            (p, lv)
        })
        .collect()
}

// ---------------------------------------------------------------------------
// beam

/// A vector-display or oscilloscope beam.
pub const BEAM: OpSpec = OpSpec {
    name: "beam",
    family: "glow",
    kind: OpKind::Material,
    doc: "Traces paths with a glowing spot, as on a vector display, an oscilloscope or a laser projector. \
          Slow corners and ends glow brighter, overlaps add up and burn to white, and with period= the trace \
          is drawn over time and fades with the phosphor's persistence. text= writes in single-stroke \
          lettering centered on the document.\n\n\
          Examples:\n\
          p.background(0); p.beam(text=\"READY\")  # green vector-display text\n\
          p.beam(dd.vector_text(\"HI\", 100, 300, font_size=120), color=\"#ffb000\")  # amber, placed\n\
          p.beam([[(300, 300), (700, 300), (700, 700), (300, 700), (300, 300)], [(300, 300), (700, 700)]], \
          color=\"white\", width=2)  # a wireframe: a list of (N, 2) point lists",
    params: &[
        ParamSpec::new("points", ParamKind::Any, doodla_core::op::DefaultValue::None).placed().doc(
            "The paths in document units: an (N, 2) array of x, y, a list of them, a Path, an SVG path string, \
             or letter outlines from text_paths() or vector_text(). A third column sets brightness per point.",
        ),
        ParamSpec::str("text", "")
            .doc("Text to write in vector lettering, fitted and centered on the document (instead of points)."),
        ParamSpec::color("color", "#46ff7e")
            .doc("Color of the fresh light (green, amber and white phosphors are typical)."),
        ParamSpec::new("afterglow", ParamKind::Color, doodla_core::op::DefaultValue::None)
            .doc("Color the light fades to as it persists; default the beam color."),
        ParamSpec::length("width", 2.5).range(0.0, 1e5).sweep(0.8, 10.0).doc("Width of the spot."),
        ParamSpec::float("brightness", 1.0).range(0.0, 100.0).sweep(0.2, 4.0).doc("Brightness of the beam."),
        ParamSpec::float("focus", 1.0)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("1 is a sharp spot; lower spreads it softer and wider."),
        ParamSpec::float("dwell", 1.0)
            .range(0.0, 20.0)
            .sweep(0.0, 4.0)
            .doc("How much brighter the beam is where it slows: corners and the ends of strokes."),
        ParamSpec::choice("pacing", &["even", "per_segment"], "even").doc(
            "even: the spot moves at one speed. per_segment: every segment takes the same time, so short ones \
             are brighter, as on vector arcade hardware.",
        ),
        ParamSpec::length("jitter", 0.0)
            .range(0.0, 1e4)
            .sweep(0.0, 3.0)
            .doc("Random wander of the spot from frame to frame."),
        FLICKER,
        ParamSpec::float("period", 0.0)
            .range(0.0, 1e6)
            .sweep(0.0, 2.0)
            .doc("Seconds to trace every path once. 0 is a steady, fully refreshed picture."),
        ParamSpec::float("persistence", 0.3)
            .range(0.0, 1e6)
            .sweep(0.05, 1.0)
            .doc("Seconds for the phosphor to fade (to about a third)."),
        ParamSpec::bool("repeat", true).doc("Retrace forever (true), or draw once and fade (false)."),
        T,
        GLOW,
        ParamSpec::length("glow_radius", 40.0).range(0.0, 1e6).sweep(4.0, 120.0).doc("Reach of the halo."),
        ParamSpec::float("haze", 0.2)
            .range(0.0, 10.0)
            .sweep(0.0, 1.0)
            .doc("Faint wide glow of light scattered in the glass."),
        WHITEN,
        SEED,
        LINEAR,
    ],
    run: beam,
};

/// Paths from `points`, or from `text` laid out in `style` lettering fitted to the
/// document: at most `fit` of its width, and `fit_h` of its height.
pub(crate) fn paths_or_text(ctx: &OpCtx, p: &Params, who: &str, style: &str, fit_h: f64) -> Result<Vec<Line>> {
    let text = p.s("text");
    match (p.is_set("points"), text.is_empty()) {
        (true, true) => input::lines(p.get("points"), who),
        (false, false) => Ok(crate::font::fitted(text, style, ctx.canvas, 0.8, fit_h)?
            .into_iter()
            .map(|pts| Line { pts, level: None })
            .collect()),
        (true, false) => Err(doodla_core::Error::type_(format!("{who}: give points or text, not both"))),
        (false, true) => Err(doodla_core::Error::type_(format!("{who}: give the paths to draw, or text="))),
    }
}

fn beam(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let lines = paths_or_text(ctx, p, "beam: points", "block", 0.35)?;
    let fin = finish_args(ctx, p, p.f("haze") as f32)?;
    let seed = p.seed("seed");
    let t = p.f_or("t", 0.0);
    let layer = ctx.layer()?;
    let color = color3(p.color("color"), fin.linear);
    let after = if p.is_set("afterglow") { color3(p.color("afterglow"), fin.linear) } else { color };
    let intensity = p.f("brightness") as f32;
    let width = p.len("width") as f32;
    let focus = p.f("focus") as f32;
    let sigma_nom = spot_sigma(width).max(0.05);
    let sigma = (sigma_nom * (1.0 + 3.0 * (1.0 - focus))).max(0.5);
    let jitter = p.len("jitter") as f32;
    let strokes = prepare(&lines, layer, jitter, seed, t);
    let flick = p.f("flicker") as f32;
    let global = flicker_gain(seed, -1, t, flick * 0.6);
    let gains: Vec<f32> = (0..strokes.len()).map(|i| global * flicker_gain(seed, i as i64, t, flick * 0.5)).collect();
    let period = p.f("period");
    let clock = (period > 0.0).then(|| {
        let ph = t / period;
        Clock {
            now: if p.b("repeat") { ph.rem_euclid(1.0) } else { ph },
            total: 1.0,
            tau: p.f("persistence") / period,
            repeat: p.b("repeat"),
        }
    });
    let dwell_px = 1.6 * width * p.f("dwell") as f32;
    let look = Look {
        fresh: scale3(color, intensity),
        after: scale3(after, intensity),
        sigma_nom,
        sigma,
        dwell_px,
        head_px: 1.5 * dwell_px,
        per_segment: p.s("pacing") == "per_segment",
    };
    let prims = trace("beam", &strokes, &look, clock, &gains, &|_, _| [1.0; 3], &[], None, view(layer, jitter * 4.0))?;
    let mut buf = LightBuf::try_like(layer, "beam")?;
    light::splat(&mut buf, &prims);
    finish(layer, buf, &fin);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// light_trail

/// A light carried through a long exposure.
pub const LIGHT_TRAIL: OpSpec = OpSpec {
    name: "light_trail",
    family: "glow",
    kind: OpKind::Material,
    doc: "A streak of light from a lamp moved through a long-exposure photograph. Points are where the light \
          was at equal moments, so where they bunch up the light lingered and the streak is brighter. Colors \
          can cycle along it, a blinking light leaves dashes, a wavering hand wobbles it, and burning steel \
          wool throws sparks. With period= the streak is drawn over time: at t the lamp has reached \
          t / period of the way along.",
    params: &[
        POINTS,
        ParamSpec::new("colors", ParamKind::Any, doodla_core::op::DefaultValue::Str("#ffb347"))
            .doc("One color, or a list the light cycles through along its path."),
        ParamSpec::length("cycle", 300.0)
            .range(1e-3, 1e9)
            .sweep(40.0, 600.0)
            .doc("Distance over which the colors run once."),
        ParamSpec::length("width", 6.0).range(0.0, 1e5).sweep(1.0, 20.0).doc("Width of the streak."),
        ParamSpec::float("brightness", 1.0).range(0.0, 100.0).sweep(0.2, 4.0).doc("Brightness."),
        ParamSpec::length("strobe", 0.0)
            .range(0.0, 1e9)
            .sweep(0.0, 60.0)
            .doc("Length of one on-and-off blink; 0 is steady."),
        ParamSpec::float("duty", 0.5).range(0.01, 1.0).doc("Fraction of each blink the light is on."),
        ParamSpec::length("wobble", 0.0)
            .range(0.0, 1e5)
            .sweep(0.0, 20.0)
            .doc("Sideways waver of the hand holding the light."),
        ParamSpec::int("sparks", 0)
            .range(0.0, 100000.0)
            .sweep(0.0, 400.0)
            .doc("Sparks thrown off along the path (burning steel wool)."),
        ParamSpec::color("spark_color", "#ffa040").doc("Color of the sparks."),
        ParamSpec::float("period", 0.0)
            .range(0.0, 1e6)
            .sweep(0.0, 4.0)
            .doc("Seconds the lamp takes along the whole path; 0 shows the finished exposure."),
        ParamSpec::float("t", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .sweep(0.0, 1.0)
            .doc("Time in seconds since the exposure began (with period=)."),
        GLOW,
        ParamSpec::length("glow_radius", 40.0).range(0.0, 1e6).sweep(4.0, 160.0).doc("Reach of the halo."),
        WHITEN,
        SEED,
        LINEAR,
    ],
    run: light_trail,
};

/// Seconds a spark flies, per unit of its random life.
const SPARK_SECONDS: f64 = 0.5;

fn light_trail(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let lines = input::lines(p.get("points"), "light_trail: points")?;
    let fin = finish_args(ctx, p, 0.0)?;
    let mut cols = input::colors(p.get("colors"), "light_trail: colors")?;
    if cols.is_empty() {
        cols.push(doodla_core::Color::WHITE);
    }
    let cols: Vec<[f32; 3]> = cols.into_iter().map(|c| color3(c, fin.linear)).collect();
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let width = p.len("width") as f32;
    let mut intensity = p.f("brightness") as f32;
    let sigma_nom = spot_sigma(width).max(0.05);
    let sigma = sigma_nom.max(0.5);
    let mut strokes = prepare(&lines, layer, 0.0, seed, 0.0);
    let wobble = p.len("wobble") as f32;
    if wobble > 0.0 {
        let n = Noise { seed: seed ^ 0x0B0B, period: [0; 3] };
        let scale = (wobble * 12.0).max(4.0);
        for (si, (pts, _)) in strokes.iter_mut().enumerate() {
            let src = pts.clone();
            let mut s = 0.0f32;
            for i in 0..src.len() {
                if i > 0 {
                    s += dist(src[i - 1], src[i]);
                }
                let (a, b) = (src[i.saturating_sub(1)], src[(i + 1).min(src.len() - 1)]);
                let (tx, ty) = (b[0] - a[0], b[1] - a[1]);
                let l = (tx * tx + ty * ty).sqrt().max(1e-6);
                let o = n.fbm2(NoiseKind::Gradient, (s / scale) as f64, si as f64 * 17.3, 3.0, 0.5) * wobble;
                pts[i][0] += -ty / l * o;
                pts[i][1] += tx / l * o;
            }
        }
    }
    // Colors hold, then turn quickly to the next, like a stepped LED wand. A cycle
    // finer than a few pixels cannot be seen: the streak shows the colors' mean.
    let cycle = p.len("cycle");
    let slot = cycle / cols.len() as f64;
    let mut marks = Vec::new();
    let cols: Vec<[f32; 3]> = if cols.len() > 1 && slot < 3.0 {
        let n = cols.len() as f32;
        vec![cols.iter().fold([0.0; 3], |a, c| [a[0] + c[0] / n, a[1] + c[1] / n, a[2] + c[2] / n])]
    } else {
        if cols.len() > 1 {
            marks.push(Periodic { period: slot, fracs: vec![0.7, 0.775, 0.85, 0.925] });
        }
        cols
    };
    let color_at = |_: usize, s: f64| -> [f32; 3] {
        if cols.len() == 1 {
            return cols[0];
        }
        let u = (s / cycle).rem_euclid(1.0) * cols.len() as f64;
        let i = (u.floor() as usize).min(cols.len() - 1);
        let j = (i + 1) % cols.len();
        let fr = (u - u.floor()) as f32;
        let e = ((fr - 0.7) / 0.3).clamp(0.0, 1.0);
        mix3(cols[i], cols[j], e * e * (3.0 - 2.0 * e))
    };
    // Blinks finer than a couple of pixels show as a steady, dimmer streak.
    let strobe = p.len("strobe");
    let duty = p.f("duty");
    let gaps = if strobe > 0.0 && strobe < 2.0 {
        intensity *= duty as f32;
        None
    } else {
        (strobe > 0.0).then_some((strobe, duty))
    };
    let look = Look {
        fresh: [intensity; 3],
        after: [intensity; 3],
        sigma_nom,
        sigma,
        dwell_px: 0.0,
        head_px: 1.2 * width,
        per_segment: true,
    };
    let period = p.f("period");
    let now = (period > 0.0).then(|| p.f_or("t", 0.0) / period);
    let clock = now.map(|now| Clock { now, total: 1.0, tau: 0.0, repeat: false });
    let reach = 40.0 * width.max(0.5) + 4.0 * sigma;
    let mut prims = trace("light_trail", &strokes, &look, clock, &[], &color_at, &marks, gaps, view(layer, 0.0))?;
    let sparks = p.i("sparks").max(0) as usize;
    if sparks > 0 {
        let spark = Sparks {
            n: sparks,
            color: color3(p.color("spark_color"), fin.linear),
            width,
            intensity: p.f("brightness") as f32,
            seed,
            now: now.map(|n| (n, period)),
            view: view(layer, reach),
        };
        spark.add(&mut prims, &strokes)?;
    }
    let mut buf = LightBuf::try_like(layer, "light_trail")?;
    light::splat(&mut buf, &prims);
    finish(layer, buf, &fin);
    Ok(Value::None)
}

/// Sparks thrown from burning steel wool: short ballistic arcs that start hot and
/// thin out, launched outward from points along the path.
struct Sparks {
    n: usize,
    color: [f32; 3],
    width: f32,
    intensity: f32,
    seed: u64,
    /// With a drawing time: how far the lamp has come (0..1) and the seconds it takes.
    now: Option<(f64, f64)>,
    view: [f32; 4],
}

impl Sparks {
    fn add(&self, prims: &mut Vec<Prim>, strokes: &[(Vec<P2>, Vec<f32>)]) -> Result<()> {
        let pts: Vec<P2> = strokes.iter().flat_map(|(p, _)| p.iter().copied()).collect();
        if pts.is_empty() {
            return Ok(());
        }
        check_count("light_trail", "light pieces", prims.len() + self.n * 10, MAX_PRIMS)?;
        let mut r = rng::rng(self.seed ^ 0x5BA4, 7);
        let reach = (self.width * 40.0).max(20.0);
        let sigma_nom = (spot_sigma(self.width) * 0.35).max(0.05);
        let sigma = sigma_nom.max(0.5);
        let k = (2.0 * std::f32::consts::PI).sqrt() * sigma_nom;
        let last = (pts.len() - 1).max(1) as f64;
        for _ in 0..self.n {
            let oi = r.below(pts.len() as u64) as usize;
            let o = pts[oi];
            let ang = r.range(0.0, std::f64::consts::TAU) as f32;
            let speed = reach * (0.3 + 0.7 * r.f32().powf(0.6));
            let (mut vx, mut vy) = (ang.cos() * speed, ang.sin() * speed);
            let grav = reach * 0.9;
            let life = 0.4 + 0.6 * r.f32();
            let hot = self.intensity * (0.6 + 1.2 * r.f32());
            let steps = 10;
            // How much of its flight a spark has made by now (all of it when not drawing over time).
            let shown = match self.now {
                None => steps as f64,
                Some((now, period)) => {
                    let elapsed = (now - oi as f64 / last) * period;
                    (elapsed / (life as f64 * SPARK_SECONDS)).clamp(0.0, 1.0) * steps as f64
                }
            };
            if shown <= 0.0
                || !(o[0] + reach >= self.view[0] && o[0] - reach <= self.view[2])
                || !(o[1] + reach * 2.0 >= self.view[1] && o[1] - reach <= self.view[3])
            {
                continue;
            }
            let dt = life / steps as f32;
            let (mut x, mut y) = (o[0], o[1]);
            for s in 0..steps {
                let part = (shown - s as f64).clamp(0.0, 1.0) as f32;
                if part <= 0.0 {
                    break;
                }
                let (nx, ny) = (x + vx * dt, y + vy * dt);
                vy += grav * dt;
                vx *= 0.97;
                let f0 = 1.0 - s as f32 / steps as f32;
                let f1 = 1.0 - (s as f32 + part) / steps as f32;
                let ca = scale3(self.color, hot * f0.powf(0.7) * k);
                let cb = scale3(self.color, hot * f1.max(0.0).powf(0.7) * k);
                let end = [x + (nx - x) * part, y + (ny - y) * part];
                prims.push(Prim::Seg { a: [x, y], b: end, ca, cb, sigma });
                x = nx;
                y = ny;
            }
        }
        Ok(())
    }
}

/// Declares how far each op of this module reads around a pixel.
pub(crate) fn set_reach(reg: &mut doodla_core::op::Registry) {
    use doodla_core::op::Reach;
    reg.set_reach("beam", Reach::Fn(beam_reach));
    reg.set_reach("light_trail", Reach::Fn(glow_reach));
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::register;
    use doodla_core::op::{Array, Env, Registry, Target};
    use doodla_core::{Color, Layer};

    fn line(x0: f32, y0: f32, x1: f32, y1: f32) -> Value {
        Value::Array(Array { shape: vec![2, 2], data: vec![x0, y0, x1, y1] })
    }

    fn run(op: &str, l: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call(op, Target::Layer(l), args, Env::default()).unwrap();
    }

    #[test]
    fn a_beam_lights_its_path_and_not_elsewhere() {
        let mut l = Layer::filled(100, 60, 1.0, Color::BLACK);
        run(
            "beam",
            &mut l,
            vec![("points", line(10.0, 30.0, 90.0, 30.0)), ("glow", Value::Float(0.0)), ("haze", Value::Float(0.0))],
        );
        let on = l.pixel(50, 30);
        let off = l.pixel(50, 5);
        assert!(on[1] > 0.5 && on[1] > on[0], "{on:?}");
        assert!(off[1] < 0.01, "{off:?}");
    }

    #[test]
    fn ends_are_brighter_than_the_middle() {
        let mut l = Layer::filled(120, 40, 1.0, Color::BLACK);
        run(
            "beam",
            &mut l,
            vec![
                ("points", line(10.0, 20.0, 110.0, 20.0)),
                ("glow", Value::Float(0.0)),
                ("haze", Value::Float(0.0)),
                ("brightness", Value::Float(0.3)),
            ],
        );
        assert!(l.pixel(10, 20)[1] > l.pixel(60, 20)[1]);
    }

    #[test]
    fn a_trace_fades_behind_the_spot() {
        let mut l = Layer::filled(120, 40, 1.0, Color::BLACK);
        run(
            "beam",
            &mut l,
            vec![
                ("points", line(10.0, 20.0, 110.0, 20.0)),
                ("glow", Value::Float(0.0)),
                ("haze", Value::Float(0.0)),
                ("period", Value::Float(1.0)),
                ("persistence", Value::Float(0.2)),
                ("repeat", Value::Bool(false)),
                ("t", Value::Float(0.7)),
                ("brightness", Value::Float(0.4)),
            ],
        );
        // The spot is about 70% along: just behind it is bright, far behind dim, ahead dark.
        let near = l.pixel(70, 20)[1];
        let far = l.pixel(25, 20)[1];
        let ahead = l.pixel(100, 20)[1];
        assert!(near > far && far > ahead, "{near} {far} {ahead}");
        assert!(ahead < 0.02);
    }

    #[test]
    fn a_trail_draws_dashes_with_a_strobe() {
        let mut l = Layer::filled(200, 40, 1.0, Color::BLACK);
        run(
            "light_trail",
            &mut l,
            vec![
                ("points", line(10.0, 20.0, 190.0, 20.0)),
                ("strobe", Value::Float(40.0)),
                ("glow", Value::Float(0.0)),
                ("width", Value::Float(3.0)),
            ],
        );
        let row: Vec<f32> = (10..190).map(|x| l.pixel(x, 20)[0]).collect();
        let lit = row.iter().filter(|&&v| v > 0.3).count();
        assert!(lit > 60 && lit < 120, "lit {lit}");
    }
}
