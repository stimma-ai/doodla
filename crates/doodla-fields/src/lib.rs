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
    declare_reach(reg);
}

/// How far each op reads around a point, so region renders draw just enough margin.
fn declare_reach(reg: &mut Registry) {
    use doodla_core::op::{Params, Reach, Value};
    // Computed from document coordinates (and the whole canvas through `ctx.canvas`),
    // or sample by sample.
    for name in [
        "noise",
        "cells",
        "ramp",
        "pattern",
        "field_from_layer",
        "field_combine",
        "field_mix",
        "field_clamp",
        "field_remap",
        "field_levels",
        "field_curve",
        "field_smoothstep",
        "field_threshold",
        "field_invert",
        "colorize",
        "along_path",
        "place",
        "symmetry",
        "voronoi",
        "delaunay",
        "curl_flow",
        "direction_flow",
        "flow_from_fields",
        "flow.add",
        "flow.rotate",
        "flow.scale",
        "flow.normalize",
        "flow.magnitude",
        "flow.angle",
        "flow.fields",
    ] {
        reg.set_reach(name, Reach::Local);
    }
    // Neighboring samples: a difference or a marching-squares cell.
    for name in ["field_slope", "field_gradient"] {
        reg.set_reach(name, Reach::Lengths(&[], 2.0));
    }
    // A count of levels spreads them between the field's extremes.
    fn contours_reach(p: &Params) -> f64 {
        if matches!(p.get("levels"), Value::Int(_)) { f64::INFINITY } else { 2.0 }
    }
    reg.set_reach("field_contours", Reach::Fn(contours_reach));
    // Gaussian radius is one standard deviation; the kernel reaches a few of them.
    fn blur_reach(p: &Params) -> f64 {
        if p.s("edges") == "wrap" { f64::INFINITY } else { 3.5 * p.len("radius") + 2.0 }
    }
    reg.set_reach("field_blur", Reach::Fn(blur_reach));
    reg.set_reach("field_sharpen", Reach::Lengths(&[("radius", 3.5)], 2.0));
    // Up to distance times the longest vector of the flow, upstream.
    fn warp_reach(p: &Params) -> f64 {
        let Value::Object(o) = p.get("flow") else { return f64::INFINITY };
        let Ok(flow) = Flow::from_object(o) else { return f64::INFINITY };
        let longest = flow.x.data.iter().zip(&flow.y.data).map(|(x, y)| x * x + y * y).fold(0.0f32, f32::max).sqrt();
        let (lo, hi) = p.scalar("distance").bounds();
        lo.abs().max(hi.abs()) * longest as f64 * p.density() + 2.0
    }
    reg.set_reach("field_warp", Reach::Fn(warp_reach));
    // Polylines are measured exactly from anywhere; a raster shape may lie anywhere.
    fn distance_reach(p: &Params) -> f64 {
        match p.get("source") {
            Value::Layer(_) | Value::Field(_) => f64::INFINITY,
            _ => 0.0,
        }
    }
    reg.set_reach("distance", Reach::Fn(distance_reach));
    // Driven by fields that a region render only has near the region.
    fn scatter_reach(p: &Params) -> f64 {
        let field = |n: &str| matches!(p.get(n), Value::Field(_));
        if field("density_field") || field("spacing") { f64::INFINITY } else { 0.0 }
    }
    reg.set_reach("scatter", Reach::Fn(scatter_reach));
    fn pack_reach(p: &Params) -> f64 {
        if matches!(p.get("radius_field"), Value::Field(_)) || matches!(p.get("mask"), Value::Field(_)) {
            f64::INFINITY
        } else {
            0.0
        }
    }
    reg.set_reach("pack_circles", Reach::Fn(pack_reach));
    // The whole field, flow or layer: extremes, wrapping, lines that travel, measurements.
    fn whole(_: &Params) -> f64 {
        f64::INFINITY
    }
    for name in
        ["field_normalize", "field_seamless", "flow.streamlines", "flow.trace", "facts", "contrast", "seam_error"]
    {
        reg.set_reach(name, Reach::Fn(whole));
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Reach, Target, Value};
    use doodla_core::{Field, Rect};
    use std::sync::Arc;

    #[test]
    fn every_op_declares_its_reach() {
        let mut reg = Registry::new();
        register(&mut reg);
        for spec in reg.ops() {
            assert!(!matches!(reg.reach(spec), Reach::Unknown), "{} has no reach", spec.name);
        }
    }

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
