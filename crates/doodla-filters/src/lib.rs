//! The `filters` family: blur, sharpen, noise, color and tone, alpha, convolution.
//!
//! Each filter is a const [`OpSpec`](doodla_core::op::OpSpec) plus a function, added
//! in [`register`]. The dispatcher handles `mask=`, `amount=`, argument checking and
//! units, so a filter only reads its parameters and changes `ctx.layer()`.
//!
//! Modules by kind: [`blur`] (Gaussian, box, motion, spin, zoom, variable radius),
//! [`lens`] (lens blur with bokeh), [`smooth`] (surface blur, median, denoise, dust
//! removal), [`sharpen`], [`grain`] (film grain, noise, dust), [`tone`] (color and
//! tone), [`lut`] (`.cube` lookup tables), [`alpha`] and [`morph`] (convolution and
//! morphology).

pub mod alpha;
pub mod blur;
pub mod grain;
pub mod lens;
pub mod lut;
pub mod morph;
pub mod sep;
pub mod sharpen;
pub mod simd;
pub mod smooth;
pub mod tone;
pub mod util;

use doodla_core::op::Registry;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    blur::register(reg);
    lens::register(reg);
    smooth::register(reg);
    sharpen::register(reg);
    grain::register(reg);
    tone::register(reg);
    lut::register(reg);
    alpha::register(reg);
    morph::register(reg);
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target, Value};
    use doodla_core::{Field, Layer};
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
