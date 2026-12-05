//! The `filters` family: blur, sharpen, noise, color and tone, alpha, convolution.
//!
//! Each filter is a const [`OpSpec`] plus a function, added in [`register`]. The
//! dispatcher handles `mask=`, `amount=`, argument checking and units, so a filter
//! only reads its parameters and changes `ctx.layer()`.

use doodla_core::Layer;
use doodla_core::blur::{self, Edge};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Scalar, Value};

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    reg.add(BLUR);
}

/// Gaussian blur.
pub const BLUR: OpSpec = OpSpec {
    name: "blur",
    family: "filters",
    kind: OpKind::Filter,
    doc: "Gaussian blur. The radius is the standard deviation, as in CSS blur(); pass a Field to blur some places more than others.",
    params: &[
        ParamSpec::length("radius", 4.0)
            .varying()
            .range(0.0, 1.0e5)
            .sweep(0.0, 40.0)
            .doc("Blur radius (Gaussian standard deviation) in document units, or a Field of radii."),
        ParamSpec::bool("linear", true).doc("Blur in linear light, like real defocus. False blurs the encoded values."),
        ParamSpec::choice("edges", &Edge::NAMES, "transparent")
            .doc("What lies beyond the layer edge: transparent, extend (repeat the edge) or wrap (for tiles)."),
    ],
    run: blur_op,
};

fn blur_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let radius = p.len_scalar("radius");
    let linear = p.b("linear");
    let edge = Edge::from_name(p.s("edges")).unwrap_or_default();
    let layer = ctx.layer()?;
    match radius.constant() {
        Some(r) => blur::gaussian_layer(layer, r as f32, r as f32, edge, linear),
        None => blur_varying(layer, &radius, edge, linear),
    }
    Ok(Value::None)
}

/// Blur whose radius varies per pixel: a ladder of Gaussian levels, each blurred from
/// the previous one (Gaussians compose), with each pixel interpolated between the two
/// levels that bracket its radius.
fn blur_varying(layer: &mut Layer, radius: &Scalar, edge: Edge, linear: bool) {
    let (w, h) = (layer.width, layer.height);
    let r = radius.on_grid_of(layer);
    let hi = r.iter().fold(0.0f32, |a, &b| a.max(b));
    if hi <= 0.0 {
        return;
    }
    if linear {
        doodla_core::color::to_linear_premul(&mut layer.data);
    }
    let mut prev = layer.data.clone();
    let mut prev_s = 0.0f32;
    let mut next_s = 0.5f32;
    loop {
        let cur_s = next_s.min(hi);
        let mut cur = prev.clone();
        let inc = (cur_s * cur_s - prev_s * prev_s).max(0.0).sqrt();
        blur::gaussian_planes::<4>(&mut cur, w, h, inc, inc, edge);
        let (lo_s, span) = (prev_s, (cur_s - prev_s).max(1e-6));
        let (pv, cv, rr) = (&prev, &cur, &r);
        doodla_core::par::rows_mut(&mut layer.data, w * 4, |y, row| {
            for x in 0..w {
                let rad = rr[y * w + x];
                if rad > lo_s && rad <= cur_s {
                    let t = (rad - lo_s) / span;
                    let i = (y * w + x) * 4;
                    for c in 0..4 {
                        row[x * 4 + c] = pv[i + c] + (cv[i + c] - pv[i + c]) * t;
                    }
                }
            }
        });
        if cur_s >= hi {
            break;
        }
        prev = cur;
        prev_s = cur_s;
        next_s = cur_s * 1.5;
    }
    if linear {
        doodla_core::color::to_srgb_premul(&mut layer.data);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Field;
    use doodla_core::op::{Env, Target};
    use std::sync::Arc;

    fn edge_layer() -> Layer {
        let mut l = Layer::new(64, 8, 1.0);
        for y in 0..8 {
            for x in 0..64 {
                let v = if x >= 32 { 1.0 } else { 0.0 };
                l.set_pixel(x, y, [v, v, v, 1.0]);
            }
        }
        l
    }

    fn call(l: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call("blur", Target::Layer(l), args, Env::default()).unwrap();
    }

    #[test]
    fn blurs_an_edge_in_linear_light() {
        let mut l = edge_layer();
        call(&mut l, vec![("radius", Value::Float(3.0)), ("edges", Value::Str("extend".into()))]);
        let left = l.pixel(31, 4)[0];
        let right = l.pixel(32, 4)[0];
        // Linear-light blur of black/white puts the encoded midpoint well above 0.5.
        assert!(left > 0.5 && left < 0.8 && right > 0.75 && right < 0.95, "{left} {right}");
        assert_eq!(l.pixel(0, 4)[0], 0.0);
        let mut g = edge_layer();
        call(
            &mut g,
            vec![("radius", Value::Float(3.0)), ("linear", Value::Bool(false)), ("edges", Value::Str("extend".into()))],
        );
        assert!((g.pixel(31, 4)[0] + g.pixel(32, 4)[0] - 1.0).abs() < 1e-4);
    }

    #[test]
    fn radius_field_varies_the_blur() {
        let mut l = edge_layer();
        let mut f = Field::like_layer(&l);
        // No blur on the top rows, strong blur on the bottom rows.
        for y in 0..8 {
            for x in 0..64 {
                f.data[y * 64 + x] = if y < 4 { 0.0 } else { 6.0 };
            }
        }
        call(&mut l, vec![("radius", Value::Field(Arc::new(f))), ("edges", Value::Str("extend".into()))]);
        assert_eq!(l.pixel(31, 1)[0], 0.0);
        assert!(l.pixel(31, 6)[0] > 0.3);
    }
}
