//! The `fields` family: field generators and field math, structure helpers, facts.
//!
//! Field ops return a [`Field`] on the canvas grid (`ctx.new_field()`), in document
//! units, band-limited to the pixel size so previews and finals agree.

use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use std::sync::Arc;

pub mod facts;
pub mod util;

pub use facts::measure;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    reg.add(NOISE);
    reg.add(facts::FACTS);
    reg.add(facts::CONTRAST);
    reg.add(facts::SEAM_ERROR);
}

/// Fractal noise field.
pub const NOISE: OpSpec = OpSpec {
    name: "noise",
    family: "fields",
    kind: OpKind::Field,
    doc: "Fractal noise field with values in 0..1. Scale sets the size of the largest features; finer octaves are added down to the pixel size.",
    params: &[
        ParamSpec::length("scale", 100.0)
            .range(1e-6, 1e9)
            .sweep(10.0, 400.0)
            .doc("Size of the largest features, in document units."),
        ParamSpec::int("octaves", 5)
            .range(1.0, 16.0)
            .sweep(1.0, 8.0)
            .doc("Most octaves of detail; fewer are used when finer ones would be smaller than a pixel."),
        ParamSpec::float("roughness", 0.5)
            .range(0.0, 1.0)
            .sweep(0.2, 0.8)
            .doc("How much of each octave's strength the next finer octave keeps."),
        ParamSpec::choice("kind", &NoiseKind::NAMES, "gradient")
            .doc("gradient (smooth hills), value (softer, boxier), simplex (smooth, even), or cellular (cells)."),
        ParamSpec::bool("tile", false).doc("Repeat seamlessly across the canvas (scale is adjusted to fit)."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: noise_op,
};

fn noise_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let mut field = ctx.new_field();
    let ext = field.extent;
    let scale = p.f("scale");
    let kind = NoiseKind::from_name(p.s("kind")).unwrap_or(NoiseKind::Gradient);
    let gain = p.f("roughness") as f32;
    let octaves = octaves_for(p.len("scale"), p.i("octaves") as f32);
    let seed = p.seed("seed");
    // Cells across the canvas; when tiling, a whole number so the edges meet.
    let (mut cx, mut cy) = (ext.w / scale, ext.h / scale);
    let noise = if p.b("tile") {
        cx = cx.round().max(1.0);
        cy = cy.round().max(1.0);
        Noise::tiled(seed, cx as i64, cy as i64, 0)
    } else {
        Noise::new(seed)
    };
    let (w, h) = (field.width, field.height);
    doodla_core::par::rows_mut(&mut field.data, w, |y, row| {
        let v = (y as f64 + 0.5) / h as f64 * cy;
        for (x, out) in row.iter_mut().enumerate() {
            let u = (x as f64 + 0.5) / w as f64 * cx;
            *out = noise.fbm2(kind, u, v, octaves, gain) * 0.5 + 0.5;
        }
    });
    Ok(Value::Field(Arc::new(field)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target};
    use doodla_core::{Field, Rect};

    fn run(args: Vec<(&str, Value)>, density: f64) -> Arc<Field> {
        let mut reg = Registry::new();
        register(&mut reg);
        let env = Env { density, extent: Rect::new(0.0, 0.0, 64.0, 32.0), ..Default::default() };
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        match reg.call("noise", Target::None, args, env).unwrap() {
            Value::Field(f) => f,
            v => panic!("{v:?}"),
        }
    }

    #[test]
    fn seeded_in_range_and_tileable() {
        let a = run(vec![("scale", Value::Float(16.0)), ("seed", Value::Int(4))], 1.0);
        let b = run(vec![("scale", Value::Float(16.0)), ("seed", Value::Int(4))], 1.0);
        let c = run(vec![("scale", Value::Float(16.0)), ("seed", Value::Int(5))], 1.0);
        assert_eq!((a.width, a.height), (64, 32));
        assert_eq!(a.data, b.data);
        assert_ne!(a.data, c.data);
        let (lo, hi) = a.min_max();
        assert!(lo >= -0.1 && hi <= 1.1 && hi - lo > 0.3);
        let t = run(
            vec![("scale", Value::Float(16.0)), ("tile", Value::Bool(true)), ("kind", Value::Str("cellular".into()))],
            1.0,
        );
        // Opposite edges continue each other: the jump across the seam is like any step.
        let seam: f32 = (0..32).map(|y| (t.data[y * 64] - t.data[y * 64 + 63]).abs()).sum::<f32>() / 32.0;
        let step: f32 = (0..32).map(|y| (t.data[y * 64 + 10] - t.data[y * 64 + 11]).abs()).sum::<f32>() / 32.0;
        assert!(seam < step * 4.0 + 0.02, "seam {seam} step {step}");
    }

    #[test]
    fn preview_matches_final() {
        let lo = run(vec![("scale", Value::Float(20.0)), ("seed", Value::Int(1))], 1.0);
        let hi = run(vec![("scale", Value::Float(20.0)), ("seed", Value::Int(1))], 4.0);
        let diff: f32 = (0..32)
            .flat_map(|y| (0..64).map(move |x| (x, y)))
            .map(|(x, y)| (lo.sample(x as f64 + 0.5, y as f64 + 0.5) - hi.sample(x as f64 + 0.5, y as f64 + 0.5)).abs())
            .sum::<f32>()
            / (64.0 * 32.0);
        assert!(diff < 0.05, "mean difference {diff}");
    }
}
