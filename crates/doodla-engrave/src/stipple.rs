//! Stippling: tone as dots.
//!
//! Dots are placed by the fields family's Poisson-disk `scatter` (blue noise: random
//! but never clumped), crowding in the dark. Each dot's size follows the tone by
//! `variation`; where even touching dots cannot carry the tone they grow until
//! they merge, so the darkest areas still go solid.

use crate::geom::Stroke;
use crate::tone::Tone;
use crate::{doc_len, finish, take_source};
use doodla_core::op::{Env, OpCtx, Params, Registry, Target, Value};
use doodla_core::{Error, Result};
use std::sync::{Arc, OnceLock};

/// Coverage of Poisson-disk dots by diameter in spacings, measured: below one
/// spacing dots do not touch (about 0.63 dots per spacing squared, so coverage is
/// `0.494 x^2`); above it they overlap until they close up near two spacings.
const COVER: [(f64, f64); 11] = [
    (0.0, 0.0),
    (1.0, 0.494),
    (1.1, 0.584),
    (1.2, 0.675),
    (1.3, 0.758),
    (1.4, 0.829),
    (1.5, 0.885),
    (1.6, 0.930),
    (1.8, 0.981),
    (2.0, 0.997),
    (2.2, 1.0),
];

/// Coverage of dots `x` spacings across.
pub fn cover(x: f64) -> f64 {
    if x <= 1.0 {
        return 0.494 * x * x;
    }
    for w in COVER.windows(2) {
        let ((x0, c0), (x1, c1)) = (w[0], w[1]);
        if x <= x1 {
            return c0 + (c1 - c0) * (x - x0) / (x1 - x0);
        }
    }
    1.0
}

/// The dot size (in spacings) whose dots, touching or not, cover `t`.
pub fn cover_inv(t: f64) -> f64 {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.494 {
        return (t / 0.494).sqrt();
    }
    for w in COVER.windows(2) {
        let ((x0, c0), (x1, c1)) = (w[0], w[1]);
        if t <= c1 {
            return x0 + (x1 - x0) * (t - c0) / (c1 - c0).max(1e-12);
        }
    }
    2.2
}

fn fields() -> &'static Registry {
    static REG: OnceLock<Registry> = OnceLock::new();
    REG.get_or_init(|| {
        let mut r = Registry::new();
        doodla_fields::register(&mut r);
        r
    })
}

/// Dot diameter (in spacings) and placement density (0..1) at darkness `t`.
#[inline]
pub fn dot_at(t: f64, size: f64, variation: f64) -> (f64, f64) {
    let base = size * (1.0 - variation + variation * t.sqrt());
    // Dots of `base` at density `k` cover like dots of `base * sqrt(k)` at full density.
    let x = cover_inv(t);
    if x <= base { (base, (x / base).powi(2)) } else { (x, 1.0) }
}

/// `stipple`.
pub fn stipple_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (inch, seed) = (ctx.inch, p.seed("seed"));
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let d = doc_len(p, "spacing", inch / 32.0);
    if ext.w * ext.h / (d * d) > 4.0e6 {
        return Err(Error::value(format!(
            "stipple: a spacing of {d:.3} units is too fine for this area; use a larger spacing"
        )));
    }
    let src = take_source(layer, p);
    let mut tone = Tone::from_value(&src, ext, d / 2.0, "stipple")?;
    tone.blur(0.5 * d);
    tone.shape(p.f("gamma"), p.f("contrast"));
    let (size, var) = (p.f("size"), p.f("variation"));
    let mut dens = tone.f.clone();
    for v in &mut dens.data {
        let t = *v as f64;
        *v = if t < 0.012 { 0.0 } else { dot_at(t, size, var).1 as f32 };
    }
    let env = Env { density: layer.density, inch, extent: ext, seed, ..Default::default() };
    let args = vec![
        ("kind".to_string(), Value::Str("poisson".into())),
        ("spacing".to_string(), Value::Float(d)),
        ("density".to_string(), Value::Field(Arc::new(dens))),
        ("seed".to_string(), Value::Int(seed as i64)),
    ];
    let pts = match fields().call("scatter", Target::None, args, env)? {
        Value::Array(a) => a,
        other => return Err(Error::runtime(format!("stipple: scatter returned {}", other.type_name()))),
    };
    let mut strokes = Vec::with_capacity(pts.shape[0]);
    for row in pts.data.chunks_exact(3) {
        let (x, y) = (row[0] as f64, row[1] as f64);
        let t = tone.at(x, y);
        let (dia, _) = dot_at(t, size, var);
        if t >= 0.012 {
            strokes.push(Stroke::dot(x, y, dia * d));
        }
    }
    let ink = p.color("color");
    Ok(finish(layer, p, &strokes, ink, d))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dots_carry_the_tone() {
        for &t in &[0.05, 0.3, 0.6, 0.95] {
            for &v in &[0.0, 0.6, 1.0] {
                let (dia, dens) = dot_at(t, 0.8, v);
                let c = cover(dia * dens.sqrt());
                assert!((c - t).abs() < 1e-6, "{t} {v}: {c}");
            }
        }
    }
}
