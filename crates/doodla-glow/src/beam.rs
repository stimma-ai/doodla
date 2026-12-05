//! Beams: a spot of light traced along paths, as on a vector display, an
//! oscilloscope or a laser projector, and a light carried through a long exposure.
//!
//! The spot deposits light in proportion to the time it spends at each place, so
//! slow parts, corners and ends are brighter and fast strokes dimmer. Each place
//! then fades with the phosphor's persistence from the moment the spot passed.

use crate::geom::{P2, dist, lerp2, turn};
use crate::input::{self, Line};
use crate::light::{self, LightBuf, Prim, lin, mix3, scale3};
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Layer, Result, rng};

// ---------------------------------------------------------------------------
// Shared parameters

pub(crate) const POINTS: ParamSpec = ParamSpec::new("points", ParamKind::Any, doodla_core::op::DefaultValue::Required)
    .doc(
        "The paths in document units: an (N, 2) array of x, y, a list of them, a Path, or letter outlines \
         from text_paths() or vector_text(). A third column sets brightness per point.",
    );
pub(crate) const T: ParamSpec = ParamSpec::float("t", 0.0)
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

/// Frames per second used to step flicker and jitter with `t`.
pub(crate) const FPS: f64 = 60.0;

/// The frame number for time `t`.
pub(crate) fn frame(t: f64) -> i64 {
    (t * FPS).floor() as i64
}

/// A flicker multiplier for item `id` at frame `f`: one when `amount` is zero, dipping
/// toward zero now and then as `amount` grows.
pub(crate) fn flicker_gain(seed: u64, id: i64, f: i64, amount: f32) -> f32 {
    if amount <= 0.0 {
        return 1.0;
    }
    let u = rng::unit_f32(rng::hash3(seed ^ 0xF11C, id, f, 1));
    let v = rng::unit_f32(rng::hash3(seed ^ 0xF11C, id, f / 4, 2));
    // Small ripple every frame, and occasional deep dropouts on slower beats.
    let ripple = 1.0 - 0.25 * amount * u;
    let drop = if v < 0.18 * amount * amount { 0.15 + 0.5 * u } else { 1.0 };
    ripple * drop
}

/// Spot deviation in pixels for a beam `width` (document units, about the width at
/// half the peak) at `density`.
pub(crate) fn spot_sigma(width_px: f32) -> f32 {
    width_px / 2.355
}

/// Halo and haze shared by all emitters: a glow out to `radius` pixels, then a very
/// wide, faint haze.
pub(crate) fn finish(layer: &mut Layer, mut buf: LightBuf, glow: f32, radius: f32, haze: f32, whiten: f32) {
    light::glow(&mut buf, radius, glow);
    if haze > 0.0 {
        let s = (radius * 5.0).min(layer.width.max(layer.height) as f32 * 0.35);
        light::scatter(&mut buf, &[s], &[haze * 0.6]);
    }
    light::expose(layer, &buf, 1.0, whiten);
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
    /// Persistence in trace time.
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
}

/// How a trace looks: colors (linear), spot size, and how energy follows time.
struct Look {
    fresh: [f32; 3],
    after: [f32; 3],
    sigma_nom: f32,
    sigma: f32,
    dwell_px: f32,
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

/// Builds the light primitives for strokes `strokes` (pixels, with a level per point).
/// `color_at(stroke, dist)` gives an extra color multiplier along each stroke (for
/// color-cycling lights); `on(stroke, dist)` says whether the light is on there.
#[allow(clippy::too_many_arguments)]
fn trace(
    strokes: &[(Vec<P2>, Vec<f32>)],
    look: &Look,
    clock: Option<Clock>,
    gains: &[f32],
    color_at: &dyn Fn(usize, f32) -> [f32; 3],
    gaps: Option<(f32, f32)>,
) -> Vec<Prim> {
    let k_line = (2.0 * std::f32::consts::PI).sqrt() * look.sigma_nom;
    let mut prims = Vec::new();
    // Average segment length, for equal-time pacing.
    let (mut sum, mut cnt) = (0.0f32, 0usize);
    for (p, _) in strokes {
        for w in p.windows(2) {
            sum += dist(w[0], w[1]);
            cnt += 1;
        }
    }
    let mean = if cnt > 0 { (sum / cnt as f32).max(1e-3) } else { 1.0 };
    // Trace times: every segment and every vertex dwell, in order, plus blanked jumps.
    let seg_time = |len: f32| -> f32 { if look.per_segment { mean } else { len } };
    let dwell_time = |tr: f32| look.dwell_px * tr;
    let mut starts = Vec::with_capacity(strokes.len());
    let mut tcur = 0.0f64;
    let mut prev_end: Option<P2> = None;
    for (p, _) in strokes {
        if let Some(e) = prev_end {
            tcur += (0.25 * dist(e, p[0])) as f64;
        }
        starts.push(tcur);
        tcur += dwell_time(1.0) as f64;
        for i in 0..p.len() - 1 {
            tcur += seg_time(dist(p[i], p[i + 1])) as f64;
            if i + 2 < p.len() {
                tcur += dwell_time(turn(p[i], p[i + 1], p[i + 2])) as f64;
            }
        }
        tcur += dwell_time(0.6) as f64;
        prev_end = p.last().copied();
    }
    let clock = clock.map(|c| Clock { total: tcur.max(1e-9), now: c.now * tcur, tau: c.tau * tcur, repeat: c.repeat });
    let tau = clock.map_or(0.0, |c| c.tau);
    let age = |at: f64| clock.map_or(Some(0.0), |c| c.age(at));
    let mut head: Option<P2> = None;

    for (si, (p, lv)) in strokes.iter().enumerate() {
        let g = gains.get(si).copied().unwrap_or(1.0);
        let mut tt = starts[si];
        let mut s_along = 0.0f32;
        // The spot settles at the start: an extra bright dot.
        let dot = |c: P2, at: f64, tr: f32, lvl: f32, s: f32, prims: &mut Vec<Prim>| {
            let col = look.at_age(age(at), tau);
            let tint = color_at(si, s);
            let e = [col[0] * tint[0], col[1] * tint[1], col[2] * tint[2]];
            let k = k_line * look.dwell_px * tr * lvl * g;
            if k > 0.0 {
                prims.push(Prim::Dot { c, e: scale3(e, k), sigma: look.sigma });
            }
        };
        if gaps.is_none() {
            dot(p[0], tt, 1.0, lv[0], 0.0, &mut prims);
        }
        tt += dwell_time(1.0) as f64;
        for i in 0..p.len() - 1 {
            let (a, b) = (p[i], p[i + 1]);
            let len = dist(a, b);
            let dt = seg_time(len) as f64;
            let gain = if look.per_segment { (mean / len.max(1e-3)).clamp(0.05, 12.0) } else { 1.0 };
            // Pieces short enough that brightness and color change little along each.
            let mut cuts: Vec<f32> = vec![0.0, 1.0];
            if let Some(c) = clock {
                let n = ((dt / (0.15 * c.tau.max(1e-12))).ceil() as usize).clamp(1, 96);
                cuts = (0..=n).map(|k| k as f32 / n as f32).collect();
                // Split exactly where the spot is now, so new and old light do not blend.
                let rel = if c.repeat { c.now.rem_euclid(c.total) } else { c.now };
                if rel > tt && rel < tt + dt {
                    let u = ((rel - tt) / dt) as f32;
                    cuts.push(u);
                    head = Some(lerp2(a, b, u));
                }
            }
            if let Some((period, duty)) = gaps {
                // Dashes: the light blinks on and off along the path.
                let mut d = (s_along / period).floor() * period;
                while d < s_along + len {
                    for edge in [d, d + duty * period] {
                        let u = (edge - s_along) / len.max(1e-6);
                        if u > 0.0 && u < 1.0 {
                            cuts.push(u);
                        }
                    }
                    d += period;
                }
            }
            cuts.sort_by(f32::total_cmp);
            cuts.dedup_by(|x, y| (*x - *y).abs() < 1e-6);
            for w in cuts.windows(2) {
                let (u0, u1) = (w[0], w[1]);
                let (s0, s1) = (s_along + u0 * len, s_along + u1 * len);
                if let Some((period, duty)) = gaps {
                    let mid = 0.5 * (s0 + s1);
                    if (mid / period).rem_euclid(1.0) >= duty {
                        continue;
                    }
                }
                let (t0, t1) = (tt + u0 as f64 * dt, tt + u1 as f64 * dt);
                // Just behind the head the light is newest; just ahead it is oldest.
                let eps = 1e-9 * dt.max(1e-9);
                let ca = look.at_age(age(t0 + eps), tau);
                let cb = look.at_age(age(t1 - eps), tau);
                let (ta, tb) = (color_at(si, s0), color_at(si, s1));
                let la = lv[i] + (lv[i + 1] - lv[i]) * u0;
                let lb = lv[i] + (lv[i + 1] - lv[i]) * u1;
                let ka = gain * g * la;
                let kb = gain * g * lb;
                let ea = [ca[0] * ta[0] * ka, ca[1] * ta[1] * ka, ca[2] * ta[2] * ka];
                let eb = [cb[0] * tb[0] * kb, cb[1] * tb[1] * kb, cb[2] * tb[2] * kb];
                prims.push(Prim::line(lerp2(a, b, u0), lerp2(a, b, u1), ea, eb, look.sigma_nom, look.sigma));
            }
            tt += dt;
            s_along += len;
            if i + 2 < p.len() {
                let tr = turn(a, b, p[i + 2]);
                if gaps.is_none() && tr > 0.02 {
                    dot(b, tt, tr, lv[i + 1], s_along, &mut prims);
                }
                tt += dwell_time(tr) as f64;
            }
        }
        if gaps.is_none() {
            let last = p.len() - 1;
            dot(p[last], tt, 0.6, lv[last], s_along, &mut prims);
        }
    }
    // The moving spot itself.
    if let Some(h) = head {
        let e = scale3(look.fresh, k_line * look.dwell_px * 1.5);
        prims.push(Prim::Dot { c: h, e, sigma: look.sigma });
    }
    prims
}

/// Strokes in pixels with a brightness per point, jittered per frame.
fn prepare(lines: &[Line], layer: &Layer, jitter_px: f32, seed: u64, f: i64) -> Vec<(Vec<P2>, Vec<f32>)> {
    lines
        .iter()
        .enumerate()
        .map(|(si, l)| {
            let mut p = l.to_px(layer);
            let closed = input::is_closed(&p);
            if jitter_px > 0.0 {
                let n = p.len();
                for (i, q) in p.iter_mut().enumerate() {
                    // A closed line's last point is its first: move them together.
                    let id = if closed && i == n - 1 { 0 } else { i };
                    let mut r = rng::rng(seed ^ 0x717E, ((si as u64) << 32) ^ (id as u64) ^ ((f as u64) << 48));
                    q[0] += jitter_px * r.normal() as f32;
                    q[1] += jitter_px * r.normal() as f32;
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
          is drawn over time and fades with the phosphor's persistence.",
    params: &[
        POINTS,
        ParamSpec::color("color", "#46ff7e")
            .doc("Color of the fresh light (green, amber and white phosphors are typical)."),
        ParamSpec::new("afterglow", ParamKind::Color, doodla_core::op::DefaultValue::None)
            .doc("Color the light fades to as it persists; default the beam color."),
        ParamSpec::length("width", 2.5).range(0.0, 1e5).sweep(0.8, 10.0).doc("Width of the spot."),
        ParamSpec::float("intensity", 1.0).range(0.0, 100.0).sweep(0.2, 4.0).doc("Brightness of the beam."),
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
    ],
    run: beam,
};

fn beam(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let lines = input::lines(p.get("points"), "beam: points")?;
    let seed = p.seed("seed");
    let t = p.f("t");
    let f = frame(t);
    let layer = ctx.layer()?;
    let color = lin(p.color("color"));
    let after = if p.is_set("afterglow") { lin(p.color("afterglow")) } else { color };
    let intensity = p.f("intensity") as f32;
    let width = p.len("width") as f32;
    let focus = p.f("focus") as f32;
    let sigma_nom = spot_sigma(width).max(0.05);
    let sigma = (sigma_nom * (1.0 + 3.0 * (1.0 - focus))).max(0.5);
    let strokes = prepare(&lines, layer, p.len("jitter") as f32, seed, f);
    let flick = p.f("flicker") as f32;
    let global = flicker_gain(seed, -1, f, flick * 0.6);
    let gains: Vec<f32> = (0..strokes.len()).map(|i| global * flicker_gain(seed, i as i64, f, flick * 0.5)).collect();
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
    let look = Look {
        fresh: scale3(color, intensity),
        after: scale3(after, intensity),
        sigma_nom,
        sigma,
        dwell_px: (1.6 * width).max(0.5) * p.f("dwell") as f32,
        per_segment: p.s("pacing") == "per_segment",
    };
    let prims = trace(&strokes, &look, clock, &gains, &|_, _| [1.0; 3], None);
    let mut buf = LightBuf::like(layer);
    light::splat(&mut buf, &prims);
    let radius = p.len("glow_radius") as f32;
    finish(layer, buf, p.f("glow") as f32, radius, p.f("haze") as f32, p.f("whiten") as f32);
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
          wool throws sparks.",
    params: &[
        POINTS,
        ParamSpec::new("colors", ParamKind::Any, doodla_core::op::DefaultValue::Str("#ffb347"))
            .doc("One color, or a list the light cycles through along its path."),
        ParamSpec::length("cycle", 300.0)
            .range(1e-3, 1e9)
            .sweep(40.0, 600.0)
            .doc("Distance over which the colors run once."),
        ParamSpec::length("width", 6.0).range(0.0, 1e5).sweep(1.0, 20.0).doc("Width of the streak."),
        ParamSpec::float("intensity", 1.0).range(0.0, 100.0).sweep(0.2, 4.0).doc("Brightness."),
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
        T,
        GLOW,
        ParamSpec::length("glow_radius", 40.0).range(0.0, 1e6).sweep(4.0, 160.0).doc("Reach of the halo."),
        WHITEN,
        SEED,
    ],
    run: light_trail,
};

fn light_trail(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let lines = input::lines(p.get("points"), "light_trail: points")?;
    let mut cols = input::colors(p.get("colors"), "light_trail: colors")?;
    if cols.is_empty() {
        cols.push(doodla_core::Color::WHITE);
    }
    let cols: Vec<[f32; 3]> = cols.into_iter().map(lin).collect();
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let width = p.len("width") as f32;
    let intensity = p.f("intensity") as f32;
    let sigma = spot_sigma(width).max(0.5);
    let mut strokes = prepare(&lines, layer, 0.0, seed, 0);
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
    let cycle = p.len("cycle") as f32;
    let color_at = |_: usize, s: f32| -> [f32; 3] {
        if cols.len() == 1 {
            return cols[0];
        }
        let u = (s / cycle).rem_euclid(1.0) * cols.len() as f32;
        let i = u.floor() as usize % cols.len();
        let j = (i + 1) % cols.len();
        let fr = u - u.floor();
        // Hold each color, then turn quickly to the next, like a stepped LED wand.
        let e = ((fr - 0.7) / 0.3).clamp(0.0, 1.0);
        mix3(cols[i], cols[j], e * e * (3.0 - 2.0 * e))
    };
    let look = Look {
        fresh: [intensity; 3],
        after: [intensity; 3],
        sigma_nom: sigma,
        sigma,
        dwell_px: 0.0,
        per_segment: true,
    };
    let strobe = p.len("strobe") as f32;
    let gaps = (strobe > 0.0).then(|| (strobe, p.f("duty") as f32));
    let mut prims = trace(&strokes, &look, None, &[], &color_at, gaps);
    let sparks = p.i("sparks").max(0) as usize;
    if sparks > 0 {
        add_sparks(&mut prims, &strokes, sparks, lin(p.color("spark_color")), width, intensity, seed);
    }
    let mut buf = LightBuf::like(layer);
    light::splat(&mut buf, &prims);
    finish(layer, buf, p.f("glow") as f32, p.len("glow_radius") as f32, 0.0, p.f("whiten") as f32);
    Ok(Value::None)
}

/// Sparks thrown from burning steel wool: short ballistic arcs that start hot and
/// thin out, launched outward from points along the path.
fn add_sparks(
    prims: &mut Vec<Prim>,
    strokes: &[(Vec<P2>, Vec<f32>)],
    n: usize,
    color: [f32; 3],
    width: f32,
    intensity: f32,
    seed: u64,
) {
    let pts: Vec<P2> = strokes.iter().flat_map(|(p, _)| p.iter().copied()).collect();
    if pts.is_empty() {
        return;
    }
    let mut r = rng::rng(seed ^ 0x5BA4, 7);
    let reach = (width * 40.0).max(20.0);
    let sigma = (spot_sigma(width) * 0.35).max(0.5);
    let k = (2.0 * std::f32::consts::PI).sqrt() * sigma;
    for _ in 0..n {
        let o = pts[r.below(pts.len() as u64) as usize];
        let ang = r.range(0.0, std::f64::consts::TAU) as f32;
        let speed = reach * (0.3 + 0.7 * r.f32().powf(0.6));
        let (mut vx, mut vy) = (ang.cos() * speed, ang.sin() * speed);
        let grav = reach * 0.9;
        let life = 0.4 + 0.6 * r.f32();
        let steps = 10;
        let dt = life / steps as f32;
        let (mut x, mut y) = (o[0], o[1]);
        let hot = intensity * (0.6 + 1.2 * r.f32());
        for s in 0..steps {
            let (nx, ny) = (x + vx * dt, y + vy * dt);
            vy += grav * dt;
            vx *= 0.97;
            let f0 = 1.0 - s as f32 / steps as f32;
            let f1 = 1.0 - (s + 1) as f32 / steps as f32;
            let ca = scale3(color, hot * f0.powf(0.7) * k);
            let cb = scale3(color, hot * f1.powf(0.7) * k);
            prims.push(Prim::Seg { a: [x, y], b: [nx, ny], ca, cb, sigma });
            x = nx;
            y = ny;
        }
    }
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
                ("intensity", Value::Float(0.3)),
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
                ("intensity", Value::Float(0.4)),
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
