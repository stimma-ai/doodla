//! The `fields` family: field generators and field math, structure helpers, facts.
//!
//! Field ops return a [`doodla_core::Field`] on the canvas grid (`ctx.new_field()`), in document
//! units, band-limited to the pixel size so previews and finals agree.

use doodla_core::op::Registry;

pub mod contour;
pub mod distance;
pub mod facts;
pub mod flow;
pub mod generate;
pub mod math;
pub mod points;
pub mod structure;
pub mod util;

pub use facts::measure;
pub use flow::Flow;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [
        // Generators.
        generate::NOISE,
        generate::CELLS,
        generate::RAMP,
        generate::PATTERN,
        generate::FIELD_FROM_LAYER,
        distance::DISTANCE,
        // Field math.
        math::COMBINE,
        math::MIX,
        math::CLAMP,
        math::REMAP,
        math::NORMALIZE,
        math::LEVELS,
        math::CURVE,
        math::SMOOTHSTEP,
        math::THRESHOLD,
        math::INVERT,
        math::BLUR,
        math::SHARPEN,
        math::WARP,
        math::SLOPE,
        math::SEAMLESS,
        math::COLORIZE,
        contour::CONTOURS,
        // Structure.
        structure::ALONG_PATH,
        structure::PLACE,
        structure::SYMMETRY,
        points::SCATTER,
        points::PACK_CIRCLES,
        points::VORONOI,
        points::DELAUNAY,
        // Measurement.
        facts::FACTS,
        facts::CONTRAST,
        facts::SEAM_ERROR,
    ] {
        reg.add(op);
    }
    flow::register(reg);
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target, Value};
    use doodla_core::{Field, Rect};
    use std::sync::Arc;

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
