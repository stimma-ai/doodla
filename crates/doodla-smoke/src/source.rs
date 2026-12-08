//! Smoke sources: points, segments, rings, polylines and emitting fields, read from op
//! arguments, and the closed-form emission each one contributes along a traced step.

use crate::fast_noise::{grad2, seed_key};
use doodla_core::op::{MAX_PIXELS, Value, check_count, check_field, check_layer};
use doodla_core::{Error, Field, Layer, Result};
use std::f32::consts::{PI, SQRT_2};
use std::sync::Arc;

/// What a source is shaped like, in document units.
#[derive(Clone, Debug)]
pub enum Shape {
    /// A point.
    Point { x: f64, y: f64 },
    /// A polyline (two points for a line; a closed polyline for a ring).
    Polyline { pts: Vec<[f64; 2]>, closed: bool },
    /// Emission spread over a field's values (0..1).
    Area { field: Arc<Field> },
}

/// One source as given by the caller.
#[derive(Clone, Debug)]
pub struct Source {
    /// Shape.
    pub shape: Shape,
    /// Smoke per second, as the column density it makes right at the source (1 is the
    /// kind's normal amount).
    pub amount: f64,
    /// Heat: scales the buoyant rise near this source (0 drifts, negative sinks).
    pub temperature: f64,
    /// Width of the source in document units; `None` uses the op's `size`.
    pub size: Option<f64>,
    /// Time emission starts (seconds); `None` means it has always been on.
    pub start: Option<f64>,
    /// Time emission stops (seconds); `None` means it never stops.
    pub stop: Option<f64>,
    /// Vortex-ring rolling and radial widening strength (0 static emitter, 1 rolling ring/puff).
    pub roll: f64,
    /// Original `[rx, ry]` radii when this source was created with `smoke_ring`.
    pub ring_radii: Option<[f64; 2]>,
}

fn num(v: &Value) -> Option<f64> {
    v.as_f64()
}

fn pair(v: &Value) -> Option<[f64; 2]> {
    match v {
        Value::List(items) if items.len() == 2 => Some([num(&items[0])?, num(&items[1])?]),
        Value::Array(a) if a.data.len() == 2 && a.shape.len() == 1 => Some([a.data[0] as f64, a.data[1] as f64]),
        _ => None,
    }
}

/// The most sources one smoke call takes.
pub const MAX_SOURCES: usize = 10_000;
/// The most points one polyline source takes.
pub const MAX_POINTS: usize = 50_000;
/// Positions beyond this many document units from the origin are rejected.
pub const MAX_COORD: f64 = 1e9;

/// A Field argument, checked so it can be sampled.
pub fn checked_field(f: &Arc<Field>, who: &str) -> Result<Arc<Field>> {
    check_field(f, true).map_err(|e| Error::value(format!("{who}: {e}")))?;
    Ok(f.clone())
}

/// A Layer's alpha as a Field, checked so it can be sampled.
pub fn alpha_field(l: &Layer, who: &str) -> Result<Arc<Field>> {
    check_layer(l).map_err(|e| Error::value(format!("{who}: {e}")))?;
    checked_field(&Arc::new(Field::from_alpha(l)), who)
}

/// Points of a polyline from a list of pairs or an `(n, 2)` array.
pub fn polyline(v: &Value, who: &str) -> Result<Vec<[f64; 2]>> {
    let n = match v {
        Value::Points(p) => p.len(),
        Value::Array(a) => a.shape.first().copied().unwrap_or(0),
        Value::List(items) => items.len(),
        _ => 0,
    };
    check_count(who, "points", n, MAX_POINTS)?;
    let pts: Option<Vec<[f64; 2]>> = match v {
        Value::Points(p) => Some(p.clone()),
        Value::Array(a) if a.shape.len() == 2 && a.shape[1] >= 2 => {
            let c = a.shape[1];
            Some(a.data.chunks_exact(c).map(|r| [r[0] as f64, r[1] as f64]).collect())
        }
        Value::List(items) => items.iter().map(pair).collect(),
        _ => None,
    };
    match pts {
        Some(p) if p.len() >= 2 && p.iter().all(|q| q[0].abs() <= MAX_COORD && q[1].abs() <= MAX_COORD) => Ok(p),
        Some(_) => Err(Error::value(format!(
            "{who}: needs at least two finite (x, y) points within {MAX_COORD:e} of the origin"
        ))),
        None => Err(Error::type_(format!("{who}: points must be a list of (x, y) pairs or an (n, 2) array"))),
    }
}

fn dict_get<'a>(d: &'a [(String, Value)], key: &str) -> Option<&'a Value> {
    d.iter().find(|(k, _)| k == key).map(|(_, v)| v).filter(|v| !matches!(v, Value::None))
}

/// Hard limits on the numbers a source dict may hold (the same as the constructors').
fn limits(key: &str) -> (f64, f64) {
    match key {
        "emission" => (0.0, 1e6),
        "temperature" => (-10.0, 10.0),
        "size" | "radius" | "radius_y" => (0.0, 1e7),
        "roll" => (0.0, 4.0),
        "start" | "stop" => (-1e7, 1e7),
        _ => (-MAX_COORD, MAX_COORD),
    }
}

/// The `center` of a point or ring source dict.
fn center(d: &[(String, Value)], kind: &str) -> Result<[f64; 2]> {
    let pt = match dict_get(d, "center") {
        Some(Value::List(xy)) if xy.len() == 2 => xy[0].as_f64().zip(xy[1].as_f64()),
        Some(Value::Array(a)) if a.data.len() == 2 => Some((a.data[0] as f64, a.data[1] as f64)),
        _ => None,
    };
    let (x, y) = pt.ok_or_else(|| Error::value(format!("smoke source '{kind}' needs a 'center' (x, y)")))?;
    if !(x.is_finite() && y.is_finite() && x.abs() <= MAX_COORD && y.abs() <= MAX_COORD) {
        return Err(Error::value(format!("smoke source '{kind}': center ({x}, {y}) is out of range")));
    }
    Ok([x, y])
}

fn from_dict(d: &[(String, Value)]) -> Result<Source> {
    let kind = match dict_get(d, "type") {
        Some(Value::Str(s)) => s.as_str(),
        _ => return Err(Error::value("smoke source: a dict source needs a 'type' (use smoke_point, smoke_line, ...)")),
    };
    for (k, v) in d {
        if let Some(x) = num(v) {
            let (lo, hi) = limits(k);
            if !(lo..=hi).contains(&x) {
                return Err(Error::value(format!("smoke source '{kind}': {k}={x} is outside {lo} to {hi}")));
            }
        }
    }
    let f = |k: &str| dict_get(d, k).and_then(num);
    let need = |k: &str| f(k).ok_or_else(|| Error::value(format!("smoke source '{kind}' needs '{k}'")));
    let mut ring_radii = None;
    let shape = match kind {
        "point" => {
            let [x, y] = center(d, kind)?;
            Shape::Point { x, y }
        }
        "line" => {
            let pts = polyline(dict_get(d, "points").unwrap_or(&Value::None), "smoke_line")?;
            Shape::Polyline { pts, closed: false }
        }
        "ring" => {
            let [cx, cy] = center(d, kind)?;
            let r = need("radius")?.abs().max(1e-6);
            let ry = f("radius_y").map(f64::abs).unwrap_or(r).max(1e-6);
            ring_radii = Some([r, ry]);
            let n = 72;
            let pts = (0..n)
                .map(|i| {
                    let a = i as f64 / n as f64 * std::f64::consts::TAU;
                    [cx + r * a.cos(), cy + ry * a.sin()]
                })
                .collect();
            Shape::Polyline { pts, closed: true }
        }
        "path" => {
            let pts = polyline(dict_get(d, "points").unwrap_or(&Value::None), "smoke_path")?;
            let closed = matches!(dict_get(d, "closed"), Some(Value::Bool(true)));
            Shape::Polyline { pts, closed }
        }
        "area" => match dict_get(d, "field") {
            Some(Value::Field(field)) => Shape::Area { field: checked_field(field, "smoke_area")? },
            Some(Value::Layer(l)) => Shape::Area { field: alpha_field(l, "smoke_area")? },
            _ => return Err(Error::value("smoke_area: needs a Field (or a Layer, whose alpha is used)")),
        },
        other => return Err(Error::value(format!("smoke source: unknown type '{other}'"))),
    };
    Ok(Source {
        shape,
        amount: f("emission").unwrap_or(1.0),
        temperature: f("temperature").unwrap_or(1.0),
        size: f("size").filter(|s| *s > 0.0),
        start: f("start"),
        stop: f("stop"),
        roll: f("roll").unwrap_or(0.0).max(0.0),
        ring_radii,
    })
}

fn plain(shape: Shape) -> Source {
    Source { shape, amount: 1.0, temperature: 1.0, size: None, start: None, stop: None, roll: 0.0, ring_radii: None }
}

/// Reads `sources=`: a source made by `smoke_point` and friends, an `(x, y)` pair (a
/// point), a Field or Layer (an emitting area), or a list of any of these.
pub fn parse(v: &Value) -> Result<Vec<Source>> {
    let mut out = Vec::new();
    collect(v, &mut out, 0)?;
    // Emitting fields are copied and blurred at several widths; bound their total size.
    let samples: usize = out
        .iter()
        .map(|s| match &s.shape {
            Shape::Area { field } => field.width.saturating_mul(field.height),
            _ => 0,
        })
        .fold(0, usize::saturating_add);
    check_count("smoke", "samples of emitting fields", samples, MAX_PIXELS / 2)?;
    if out.is_empty() {
        return Err(Error::value("smoke: sources= is empty; give a point (x, y), a smoke_point(...), or a list"));
    }
    Ok(out)
}

fn collect(v: &Value, out: &mut Vec<Source>, depth: usize) -> Result<()> {
    check_count("smoke", "sources", out.len(), MAX_SOURCES)?;
    if let Some([x, y]) = pair(v) {
        if x.abs() > MAX_COORD || y.abs() > MAX_COORD {
            return Err(Error::value(format!("smoke: source ({x}, {y}) is more than {MAX_COORD:e} from the origin")));
        }
        out.push(plain(Shape::Point { x, y }));
        return Ok(());
    }
    match v {
        Value::Dict(d) => out.push(from_dict(d)?),
        Value::Field(f) => out.push(plain(Shape::Area { field: checked_field(f, "smoke")? })),
        Value::Layer(l) => out.push(plain(Shape::Area { field: alpha_field(l, "smoke")? })),
        Value::List(items) if depth < 2 => {
            check_count("smoke", "sources", out.len().saturating_add(items.len()), MAX_SOURCES)?;
            for it in items {
                collect(it, out, depth + 1)?;
            }
        }
        Value::Points(p) => {
            check_count("smoke", "sources", out.len().saturating_add(p.len()), MAX_SOURCES)?;
            for &[x, y] in p {
                collect(&Value::List(vec![Value::Float(x), Value::Float(y)]), out, depth)?;
            }
        }
        Value::Array(a) if a.shape.len() == 2 && a.shape[1] == 2 => {
            check_count("smoke", "sources", out.len().saturating_add(a.shape[0]), MAX_SOURCES)?;
            for r in a.data.chunks_exact(2) {
                collect(&Value::List(vec![Value::Float(r[0] as f64), Value::Float(r[1] as f64)]), out, depth)?;
            }
        }
        other => {
            return Err(Error::type_(format!(
                "smoke: cannot use a {} as a source; give (x, y), a Field, or smoke_point/line/ring/path/area(...)",
                other.type_name()
            )));
        }
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// Primitives for the trace

/// A flattened emitter the tracer evaluates: everything in document units, `f32`.
#[derive(Clone, Debug)]
pub struct Prim {
    /// Geometry.
    pub geo: Geo,
    /// Source width (sigma of the emission profile) in document units.
    pub sigma0: f32,
    /// Emission scale (already normalized so the column density at the source is `amount`).
    pub q: f32,
    /// Emission window start, in seconds relative to the image time `t` (so that
    /// large timestamps keep their precision in `f32`).
    pub start: f32,
    /// Emission window end, relative to `t`.
    pub stop: f32,
    /// For periodic pulses: the image time modulo the period, so a relative emission
    /// time `te` is at phase `te + phase` of the pulse train.
    pub phase: f32,
    /// Repeat period for periodic rolling puffs (0 when non-periodic).
    pub period: f32,
    /// Duration of each periodic pulse, seconds.
    pub pulse_dur: f32,
    /// Bounding box (x0, y0, x1, y1) of the geometry, without the kernel.
    pub bbox: [f32; 4],
    /// Which source this came from (for puffing phase).
    pub id: u32,
    /// Uneven emission along lines: amount, 1 / length of the patches, seed key.
    pub patch: Option<(f32, f32, u64)>,
}

/// The shape of one primitive.
#[derive(Clone, Debug)]
pub enum Geo {
    /// A point.
    Point { c: [f32; 2] },
    /// A segment with its unit direction and length.
    Seg { a: [f32; 2], e: [f32; 2], len: f32, u0: f32 },
    /// A field read at the trace position: copies blurred ever wider (widths
    /// `sigma0 * 2^k`) so it can spread like any source, each sampled `spacing`
    /// apart along a step.
    Area { levels: Vec<AreaLevel> },
}

/// One blur level of an emitting field.
#[derive(Clone, Debug)]
pub struct AreaLevel {
    /// The field blurred to this level's width.
    pub field: Arc<Field>,
    /// Sample spacing along a step, document units.
    pub spacing: f32,
}

impl AreaLevel {
    fn along(&self, p0: [f32; 2], p1: [f32; 2]) -> (f32, f32) {
        let d = [p1[0] - p0[0], p1[1] - p0[1]];
        let len = (d[0] * d[0] + d[1] * d[1]).sqrt();
        let n = ((len / self.spacing.max(1e-4)).ceil() as usize).clamp(1, 48);
        let (mut acc, mut at) = (0.0, 0.0);
        for i in 0..n {
            let s = (i as f32 + 0.5) / n as f32;
            let v = self.field.sample((p0[0] + d[0] * s) as f64, (p0[1] + d[1] * s) as f64).max(0.0);
            acc += v;
            at += v * s;
        }
        (acc / n as f32, if acc > 0.0 { at / acc } else { 0.5 })
    }
}

/// Gaussian CDF.
#[inline]
fn phi(x: f32) -> f32 {
    0.5 * (1.0 + erf(x / SQRT_2))
}

/// Error function (Abramowitz and Stegun 7.1.26, max error 1.5e-7).
#[inline]
pub fn erf(x: f32) -> f32 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0
        - (((((1.061_405_4 * t - 1.453_152_1) * t) + 1.421_413_8) * t - 0.284_496_74) * t + 0.254_829_6)
            * t
            * (-x * x).exp();
    y.copysign(x)
}

/// `∫₀¹ exp(-h(s)² / 2σ²) ds` for `h` linear from `h0` to `h1`.
#[inline]
fn gauss_line_integral(h0: f32, h1: f32, sigma: f32) -> f32 {
    let dh = h1 - h0;
    let k = 1.0 / (sigma * SQRT_2);
    if dh.abs() * k < 1e-3 {
        let hm = 0.5 * (h0 + h1);
        return (-hm * hm * k * k).exp();
    }
    // σ√(π/2)/|dh| · (erf(h1 k) − erf(h0 k)) with signs folded.
    (sigma * (PI / 2.0).sqrt() / dh) * (erf(h1 * k) - erf(h0 * k))
}

/// Closed-form integral of an elliptical 2D Gaussian centered at `c` with variance
/// `sigma0^2 I + cov` along the segment `p0 -> p1`. Returns `(integral, s_peak)`.
#[inline]
pub(crate) fn point_gauss_integral(c: [f32; 2], sigma0: f32, p0: [f32; 2], p1: [f32; 2], cov: [f32; 3]) -> (f32, f32) {
    let s0 = sigma0 * sigma0;
    let (cxx, cxy, cyy) = (s0 + cov[0], cov[1], s0 + cov[2]);
    let det = (cxx * cyy - cxy * cxy).max(1e-20);
    let m = [cyy / det, -cxy / det, cxx / det];
    let d = [p1[0] - p0[0], p1[1] - p0[1]];
    let r = [p0[0] - c[0], p0[1] - c[1]];
    let quad = |u: [f32; 2], v: [f32; 2]| u[0] * (m[0] * v[0] + m[1] * v[1]) + u[1] * (m[1] * v[0] + m[2] * v[1]);
    let a = quad(d, d);
    let b = quad(d, r);
    let c0 = quad(r, r);
    let norm = 1.0 / (2.0 * PI * det.sqrt());
    if a < 1e-9 {
        return (norm * (-0.5 * c0).exp(), 0.5);
    }
    let base = (c0 - b * b / a).max(0.0);
    let lateral = (-0.5 * base).exp();
    if lateral < 1e-7 {
        return (0.0, 0.5);
    }
    let k = (0.5 * a).sqrt();
    let sstar = -b / a;
    let s = (PI / (2.0 * a)).sqrt() * (erf(k * (1.0 - sstar)) - erf(-k * sstar));
    (norm * lateral * s, sstar.clamp(0.0, 1.0))
}

impl Prim {
    /// Fraction `[s_lo, s_hi]` of a backward step (emission time from `te1` down to `te0`,
    /// both relative to the image time) during which this primitive was emitting.
    #[inline]
    pub fn window(&self, te0: f32, te1: f32, dtf: f32) -> (f32, f32) {
        if self.period <= 0.0 {
            let s_lo = ((te1 - self.stop) / dtf).clamp(0.0, 1.0);
            let s_hi = ((te1 - self.start) / dtf).clamp(0.0, 1.0);
            return (s_lo, s_hi);
        }
        // Periodic pulses: each pulse runs from `k * period` to `k * period + pulse_dur`.
        let (te0, te1) = (te0 + self.phase, te1 + self.phase);
        let k = (te1 / self.period).floor();
        let mut p_start = k * self.period;
        let mut p_stop = p_start + self.pulse_dur;
        if te0 > p_stop {
            return (0.0, 0.0);
        }
        if te1 < p_start {
            p_start -= self.period;
            p_stop = p_start + self.pulse_dur;
        }
        let s_lo = ((te1 - p_stop) / dtf).clamp(0.0, 1.0);
        let s_hi = ((te1 - p_start) / dtf).clamp(0.0, 1.0);
        (s_lo, s_hi)
    }

    /// Smooth temporal fade-in/fade-out factor averaged over the active emission
    /// interval `[te_a, te_b]` (`te_a <= te_b`, relative to image time `t`). Keeps
    /// `t < start` and `t > stop` strictly zero while feathering emission
    /// starts/stops into soft air instead of knife-sharp boxcar cutoffs.
    #[inline]
    pub fn emission_envelope(&self, te_a: f32, te_b: f32) -> f32 {
        let smoothstep = |e0: f32, e1: f32, x: f32| -> f32 {
            let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
            t * t * (3.0 - 2.0 * t)
        };
        let eval = |te: f32| -> f32 {
            if self.period <= 0.0 {
                let has_start = self.start.is_finite();
                let has_stop = self.stop.is_finite();
                if !has_start && !has_stop {
                    return 1.0;
                }
                let ramp = if has_start && has_stop {
                    let dur = (self.stop - self.start).max(1e-4);
                    (0.38 * (dur - 0.04).max(0.0)).min(0.48)
                } else {
                    0.24
                };
                if ramp <= 1e-5 {
                    return 1.0;
                }
                let fade_in = if has_start { smoothstep(self.start, self.start + ramp, te) } else { 1.0 };
                let fade_out = if has_stop { smoothstep(self.stop, self.stop - ramp, te) } else { 1.0 };
                return fade_in * fade_out;
            }
            let te_p = te + self.phase;
            let frac = te_p.rem_euclid(self.period) / self.pulse_dur.max(1e-4);
            if frac <= 0.0 || frac >= 1.0 {
                return 0.0;
            }
            smoothstep(0.0, 0.28, frac) * smoothstep(1.0, 0.72, frac)
        };
        let mid = 0.5 * (te_a + te_b);
        (eval(te_a) + 4.0 * eval(mid) + eval(te_b)) * (1.0 / 6.0)
    }

    /// Emission integrated along the trace step from `p0` to `p1`, per unit of
    /// emission rate and time. The source profile is widened by the covariance
    /// `cov` (`[xx, xy, yy]`, document units squared). The caller multiplies by `q`,
    /// the time step and the age weight. Also returns where along the step (0..1)
    /// the emission was met, so the caller can age it exactly.
    #[inline]
    pub fn integral(&self, p0: [f32; 2], p1: [f32; 2], cov: [f32; 3]) -> (f32, f32) {
        let s0 = self.sigma0 * self.sigma0;
        let (cxx, cxy, cyy) = (s0 + cov[0], cov[1], s0 + cov[2]);
        match &self.geo {
            Geo::Point { c } => point_gauss_integral(*c, self.sigma0, p0, p1, cov),
            Geo::Seg { a, e, len, u0: arc0 } => {
                let n = [-e[1], e[0]];
                let sig_n = (n[0] * n[0] * cxx + 2.0 * n[0] * n[1] * cxy + n[1] * n[1] * cyy).max(1e-12).sqrt();
                let sig_e = (e[0] * e[0] * cxx + 2.0 * e[0] * e[1] * cxy + e[1] * e[1] * cyy).max(1e-12).sqrt();
                let r0 = [p0[0] - a[0], p0[1] - a[1]];
                let r1 = [p1[0] - a[0], p1[1] - a[1]];
                let h0 = r0[0] * n[0] + r0[1] * n[1];
                let h1 = r1[0] * n[0] + r1[1] * n[1];
                let lim = 5.0 * sig_n;
                if (h0 > lim && h1 > lim) || (h0 < -lim && h1 < -lim) {
                    return (0.0, 0.5);
                }
                let u0 = r0[0] * e[0] + r0[1] * e[1];
                let u1 = r1[0] * e[0] + r1[1] * e[1];
                // Where along the step the trace is closest to the line.
                let dh = h1 - h0;
                let sm = if dh.abs() > 1e-9 { (-h0 / dh).clamp(0.0, 1.0) } else { 0.5 };
                let um = u0 + sm * (u1 - u0);
                let cap = phi(um / sig_e) - phi((um - len) / sig_e);
                if cap < 1e-6 {
                    return (0.0, 0.5);
                }
                let norm = 1.0 / ((2.0 * PI).sqrt() * sig_n);
                let mut patch = 1.0;
                if let Some((amt, inv_len, sk)) = self.patch {
                    // Diffuse along-line unevenness analytically as the smoke spreads
                    // so broad lines soften naturally while narrow wisps break into soft clouds.
                    let q1 = sig_e * inv_len;
                    let atten1 = (-3.0 * q1 * q1).exp();
                    if atten1 > 1e-3 {
                        let coord = ((arc0 + um) * inv_len) as f64;
                        let row = self.id as f64 * 3.7;
                        let v1 = grad2(sk, coord, row);
                        let atten2 = (-3.0 * (q1 * 2.27).powi(2)).exp();
                        let v2 = if atten2 > 1e-3 { grad2(sk, coord * 2.27 + 11.7, row + 5.3) * atten2 } else { 0.0 };
                        let atten3 = (-3.0 * (q1 * 4.7).powi(2)).exp();
                        let v3 = if atten3 > 1e-3 { grad2(sk, coord * 4.7 - 6.1, row + 13.9) * atten3 } else { 0.0 };
                        let v = 0.62 * v1 * atten1 + 0.26 * v2 + 0.12 * v3;
                        patch = (1.0 + amt * 0.72 * v).clamp(0.28, 1.65);
                    }
                }
                (norm * cap * patch * gauss_line_integral(h0, h1, sig_n), sm)
            }
            Geo::Area { levels } => {
                // Pick the blur level matching how far the smoke has spread: the
                // geometric mean width, which stretching by the flow leaves alone.
                let eff_sig = (cxx * cyy - cxy * cxy).max(0.0).sqrt().sqrt();
                let want = eff_sig / self.sigma0.max(1e-6);
                let k = want.max(1.0).log2().min((levels.len() - 1) as f32);
                let k0 = k.floor() as usize;
                let f = k - k0 as f32;
                let (v0, a0) = levels[k0].along(p0, p1);
                let (val, at) = if f < 1e-3 || k0 + 1 >= levels.len() {
                    (v0, a0)
                } else {
                    let (v1, a1) = levels[k0 + 1].along(p0, p1);
                    (v0 + (v1 - v0) * f, a0 + (a1 - a0) * f)
                };
                (val, at)
            }
        }
    }

    /// Whether the step from `p0` to `p1` (with box `lo..hi`) comes within `margin`
    /// of this primitive: exact for points, by boxes otherwise.
    #[inline]
    pub fn within(&self, p0: [f32; 2], p1: [f32; 2], lo: [f32; 2], hi: [f32; 2], margin: f32) -> bool {
        if !self.near(lo, hi, margin) {
            return false;
        }
        if let Geo::Point { c } = &self.geo {
            let d = [p1[0] - p0[0], p1[1] - p0[1]];
            let r = [c[0] - p0[0], c[1] - p0[1]];
            let dd = d[0] * d[0] + d[1] * d[1];
            let u = if dd > 1e-12 { ((r[0] * d[0] + r[1] * d[1]) / dd).clamp(0.0, 1.0) } else { 0.0 };
            let (ex, ey) = (r[0] - d[0] * u, r[1] - d[1] * u);
            return ex * ex + ey * ey <= margin * margin;
        }
        true
    }

    /// Whether the step's box, grown by `margin`, can touch this primitive.
    #[inline]
    pub fn near(&self, lo: [f32; 2], hi: [f32; 2], margin: f32) -> bool {
        !(hi[0] + margin < self.bbox[0]
            || lo[0] - margin > self.bbox[2]
            || hi[1] + margin < self.bbox[1]
            || lo[1] - margin > self.bbox[3])
    }
}

/// Flattens sources into primitives. `speed_at(x, y, temperature)` gives the
/// local plume speed used to normalize each source's emission, so `amount` reads as
/// the column density made right at the source. Emission times are stored relative
/// to the image time `t`.
pub fn prims(
    sources: &[Source],
    t: f64,
    default_size: f64,
    patchy: (f64, f64, u64),
    ring_period: f64,
    speed_at: impl Fn(f64, f64, f64) -> f64,
) -> Vec<Prim> {
    let patch = (patchy.0 > 1e-4).then(|| (patchy.0 as f32, (1.0 / patchy.1.max(1e-6)) as f32, seed_key(patchy.2)));
    let mut out = Vec::new();
    let sqrt_tau = (2.0 * std::f64::consts::PI).sqrt();
    for (id, s) in sources.iter().enumerate() {
        let sigma0 = s.size.unwrap_or(default_size).max(1e-6) * 0.5;
        let rel = |v: Option<f64>, none: f64| v.map_or(none, |v| v - t) as f32;
        let (start, stop, period, pulse_dur) = if s.roll > 0.0 {
            if let Some(st) = s.start {
                let sp = s.stop.unwrap_or(st + 0.28);
                ((st - t) as f32, (sp - t) as f32, 0.0f32, 0.0f32)
            } else if s.stop.is_some() {
                (f32::NEG_INFINITY, rel(s.stop, f64::INFINITY), 0.0f32, 0.0f32)
            } else {
                (f32::NEG_INFINITY, f32::INFINITY, ring_period.max(0.8) as f32, 0.26f32)
            }
        } else {
            (rel(s.start, f64::NEG_INFINITY), rel(s.stop, f64::INFINITY), 0.0f32, 0.0f32)
        };
        let phase = if period > 0.0 { t.rem_euclid(period as f64) as f32 } else { 0.0 };
        let mk = |geo: Geo, q: f64, bbox: [f32; 4]| Prim {
            geo,
            sigma0: sigma0 as f32,
            q: q as f32,
            start,
            stop,
            phase,
            period,
            pulse_dur,
            bbox,
            id: id as u32,
            patch: if s.roll > 0.0 { None } else { patch },
        };
        match &s.shape {
            Shape::Point { x, y } => {
                let v = speed_at(*x, *y, s.temperature);
                // Peak column density amount: Q / (σ v √(2π)) = amount.
                let q = s.amount * v * sigma0 * sqrt_tau;
                let (xf, yf) = (*x as f32, *y as f32);
                out.push(mk(Geo::Point { c: [xf, yf] }, q, [xf, yf, xf, yf]));
            }
            Shape::Polyline { pts, closed } => {
                let n = pts.len();
                let segs = if *closed { n } else { n - 1 };
                let mut arc = 0.0f64;
                for i in 0..segs {
                    let a = pts[i];
                    let b = pts[(i + 1) % n];
                    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                    let len = (dx * dx + dy * dy).sqrt();
                    if len < 1e-9 {
                        continue;
                    }
                    let v = speed_at(0.5 * (a[0] + b[0]), 0.5 * (a[1] + b[1]), s.temperature);
                    // A line crossed by the flow: Q_l / v = amount.
                    let q = s.amount * v;
                    let bbox =
                        [a[0].min(b[0]) as f32, a[1].min(b[1]) as f32, a[0].max(b[0]) as f32, a[1].max(b[1]) as f32];
                    out.push(mk(
                        Geo::Seg {
                            a: [a[0] as f32, a[1] as f32],
                            e: [(dx / len) as f32, (dy / len) as f32],
                            len: len as f32,
                            u0: arc as f32,
                        },
                        q,
                        bbox,
                    ));
                    arc += len;
                }
            }
            Shape::Area { field } => {
                let e = field.extent;
                let v = speed_at(e.x + e.w * 0.5, e.y + e.h * 0.5, s.temperature);
                // The source's size softens the field, which also lets the tracer
                // sample it at that spacing without aliasing.
                // A blur wider than the field itself only flattens it; capping it keeps a
                // very narrow extent from asking the kernel for absurd work.
                let cap = |n: usize| 4.0 * (n as f64 + 8.0);
                let (sx, sy) = (
                    (sigma0 * field.density_x()).min(cap(field.width)) as f32,
                    (sigma0 * field.density_y()).min(cap(field.height)) as f32,
                );
                let field = if sx.max(sy) > 0.5 {
                    let mut f = (**field).clone();
                    doodla_core::blur::gaussian_field(&mut f, sx, sy, doodla_core::blur::Edge::Transparent);
                    Arc::new(f)
                } else {
                    field.clone()
                };
                // The box of where the field actually emits (a text field covers the
                // whole canvas but emits only inside the letters), plus the mean
                // active chord length so tall filled shapes stay airy rather than
                // saturating to solid white.
                let (mut i0, mut j0, mut i1, mut j1) = (usize::MAX, usize::MAX, 0usize, 0usize);
                let mut sum_val = 0.0f64;
                let mut col_active = vec![false; field.width];
                for j in 0..field.height {
                    let row = &field.data[j * field.width..(j + 1) * field.width];
                    for (i, &val) in row.iter().enumerate() {
                        if val > 1e-3 {
                            i0 = i0.min(i);
                            i1 = i1.max(i);
                            j0 = j0.min(j);
                            j1 = j1.max(j);
                            sum_val += val as f64;
                            col_active[i] = true;
                        }
                    }
                }
                if i0 == usize::MAX {
                    continue;
                }
                let (cw, chh) = (e.w / field.width as f64, e.h / field.height as f64);
                let active_cols = col_active.iter().filter(|&&b| b).count().max(1) as f64;
                let mean_chord = (sum_val / active_cols) * chh;
                let eff_thick = (2.0 * sigma0).max(mean_chord * 0.55).max(1e-6);
                let q = s.amount * v / eff_thick;
                let bbox = [
                    (e.x + i0 as f64 * cw) as f32,
                    (e.y + j0 as f64 * chh) as f32,
                    (e.x + (i1 + 1) as f64 * cw) as f32,
                    (e.y + (j1 + 1) as f64 * chh) as f32,
                ];
                out.push(mk(Geo::Area { levels: area_levels(field, sigma0) }, q, bbox));
            }
        }
    }
    out
}

/// Blur levels of an emitting field: widths `sigma0 * 2^k`, each kept at about
/// three samples per width so wide levels are small.
fn area_levels(field: Arc<Field>, sigma0: f64) -> Vec<AreaLevel> {
    let e = field.extent;
    let cell = |f: &Field| (e.w / f.width as f64).max(e.h / f.height as f64);
    let mut out = vec![AreaLevel { spacing: (0.45 * sigma0.max(cell(&field))) as f32, field: field.clone() }];
    let mut cur = field;
    let mut sig = sigma0;
    for _ in 0..7 {
        let target = sig * 2.0;
        let mut f = (*cur).clone();
        // Shrink while cells stay under a third of the width.
        if cell(&f) * 2.0 < target / 3.0 && f.width > 8 && f.height > 8 {
            f = doodla_core::resample::resample_field(&f, f.width.div_ceil(2), f.height.div_ceil(2));
        }
        // Add the blur that takes the width from `sig` to `target`.
        let add = (target * target - sig * sig).sqrt();
        let cap = |n: usize| 4.0 * (n as f64 + 8.0);
        let (sx, sy) = (
            (add * f.width as f64 / e.w).min(cap(f.width)) as f32,
            (add * f.height as f64 / e.h).min(cap(f.height)) as f32,
        );
        doodla_core::blur::gaussian_field(&mut f, sx, sy, doodla_core::blur::Edge::Transparent);
        let c = cell(&f);
        let f = Arc::new(f);
        out.push(AreaLevel { spacing: (0.45 * target.max(c)) as f32, field: f.clone() });
        cur = f;
        sig = target;
        if f_too_small(&cur) {
            break;
        }
    }
    out
}

fn f_too_small(f: &Field) -> bool {
    f.width <= 8 || f.height <= 8
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn point_integral_matches_sampling() {
        let p = Prim {
            geo: Geo::Point { c: [0.0, 0.0] },
            sigma0: 1.0,
            q: 1.0,
            start: f32::NEG_INFINITY,
            stop: f32::INFINITY,
            phase: 0.0,
            period: 0.0,
            pulse_dur: 0.0,
            bbox: [0.0; 4],
            id: 0,
            patch: None,
        };
        let (p0, p1, s) = ([-3.0f32, 0.7], [4.0f32, 1.1], 1.3f32);
        let n = 20000;
        let mut acc = 0.0f64;
        for i in 0..n {
            let t = (i as f32 + 0.5) / n as f32;
            let q = [p0[0] + (p1[0] - p0[0]) * t, p0[1] + (p1[1] - p0[1]) * t];
            let r2 = q[0] * q[0] + q[1] * q[1];
            acc += ((-r2 / (2.0 * s * s)).exp() / (2.0 * PI * s * s)) as f64;
        }
        let want = acc / n as f64;
        let e = s * s - 1.0;
        let got = p.integral(p0, p1, [e, 0.0, e]).0 as f64;
        assert!((got - want).abs() < 1e-4 * want.max(1e-3), "{got} vs {want}");
    }

    #[test]
    fn segment_integral_matches_sampling() {
        let p = Prim {
            geo: Geo::Seg { a: [0.0, 0.0], e: [1.0, 0.0], len: 10.0, u0: 0.0 },
            sigma0: 1.0,
            q: 1.0,
            start: f32::NEG_INFINITY,
            stop: f32::INFINITY,
            phase: 0.0,
            period: 0.0,
            pulse_dur: 0.0,
            bbox: [0.0, 0.0, 10.0, 0.0],
            id: 0,
            patch: None,
        };
        let (p0, p1, s) = ([5.0f32, -3.0], [5.5f32, 2.0], 0.9f32);
        let n = 20000;
        let mut acc = 0.0f64;
        for i in 0..n {
            let t = (i as f32 + 0.5) / n as f32;
            let y = p0[1] + (p1[1] - p0[1]) * t;
            acc += ((-y * y / (2.0 * s * s)).exp() / ((2.0 * PI).sqrt() * s)) as f64;
        }
        let want = acc / n as f64;
        let e = s * s - 1.0;
        let got = p.integral(p0, p1, [e, 0.0, e]).0 as f64;
        assert!((got - want).abs() < 2e-3 * want, "{got} vs {want}");
    }

    #[test]
    fn parses_pairs_dicts_and_lists() {
        let v = Value::List(vec![
            Value::List(vec![Value::Float(1.0), Value::Float(2.0)]),
            Value::Dict(vec![
                ("type".into(), Value::Str("ring".into())),
                ("center".into(), Value::List(vec![Value::Float(5.0), Value::Float(5.0)])),
                ("radius".into(), Value::Float(3.0)),
                ("emission".into(), Value::Float(2.0)),
            ]),
        ]);
        let s = parse(&v).unwrap();
        assert_eq!(s.len(), 2);
        assert!(matches!(s[0].shape, Shape::Point { .. }));
        assert_eq!(s[1].amount, 2.0);
        assert!(parse(&Value::Str("x".into())).is_err());
    }
}
