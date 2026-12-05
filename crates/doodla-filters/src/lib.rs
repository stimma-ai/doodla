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

use doodla_core::op::{Params, Reach, Registry};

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
    declare_reach(reg);
}

/// How far each filter reads around a pixel, so a region render draws just enough
/// margin (see `Reach`). Ops whose result depends on the whole layer (statistics of
/// the image, a layout or noise pattern laid out over the layer, a frame-relative
/// center, wrapped edges) are declared global.
fn declare_reach(reg: &mut Registry) {
    const LOCAL: [&str; 25] = [
        "levels",
        "curves",
        "exposure",
        "brightness_contrast",
        "hue_saturation",
        "vibrance",
        "color_balance",
        "temperature",
        "channel_mixer",
        "black_and_white",
        "invert",
        "threshold",
        "posterize",
        "sepia",
        "duotone",
        "tritone",
        "gradient_map",
        "selective_color",
        "tone_map",
        "lut",
        "alpha_from_luminance",
        "threshold_alpha",
        "invert_alpha",
        "add_noise",
        "salt_and_pepper",
    ];
    for n in LOCAL {
        reg.set_reach(n, Reach::Local);
    }
    const GLOBAL: [&str; 12] = [
        "spin_blur",
        "zoom_blur",
        "surface_blur",
        "median",
        "denoise",
        "remove_dust",
        "match_color",
        "grain",
        "dust",
        "fill_transparent",
        "clarity",
        "smart_sharpen",
    ];
    for n in GLOBAL {
        reg.set_reach(n, Reach::Fn(|_| f64::INFINITY));
    }
    reg.set_reach("blur", Reach::Fn(|p| edged(p, 3.5 * p.len_scalar("radius").bounds().1.max(0.0) + 4.0)));
    reg.set_reach("box_blur", Reach::Fn(|p| edged(p, p.len("radius").max(0.0) * p.i("passes").max(1) as f64 + 3.0)));
    reg.set_reach("motion_blur", Reach::Fn(|p| edged(p, 0.5 * p.len("distance").abs() + 3.0)));
    reg.set_reach("lens_blur", Reach::Fn(lens_reach));
    reg.set_reach("sharpen", Reach::Lengths(&[("radius", 3.5)], 4.0));
    reg.set_reach("high_pass", Reach::Lengths(&[("radius", 3.5)], 4.0));
    reg.set_reach("grow", Reach::Lengths(&[("distance", 1.0)], 5.0));
    reg.set_reach("shrink", Reach::Lengths(&[("distance", 2.0)], 5.0));
    reg.set_reach("feather", Reach::Lengths(&[("radius", 3.5)], 4.0));
    reg.set_reach("defringe", Reach::Lengths(&[("width", 1.0)], 5.0));
    reg.set_reach("convolve", Reach::Fn(convolve_reach));
    reg.set_reach("dilate", Reach::Lengths(&[("radius", 1.0)], 2.0));
    reg.set_reach("erode", Reach::Lengths(&[("radius", 1.0)], 2.0));
    reg.set_reach("opening", Reach::Lengths(&[("radius", 2.0)], 3.0));
    reg.set_reach("closing", Reach::Lengths(&[("radius", 2.0)], 3.0));
}

/// A reach in pixels, or the whole layer when the edges wrap.
fn edged(p: &Params, px: f64) -> f64 {
    if p.s("edges") == "wrap" { f64::INFINITY } else { px }
}

fn lens_reach(p: &Params) -> f64 {
    if p.f("cats_eye") > 0.0 {
        // The cat's-eye shape depends on where the pixel sits in the frame.
        return f64::INFINITY;
    }
    let r = p.len_scalar("radius").bounds().1.max(0.0);
    // The disc itself, plus the highlight test's neighborhood blur around it.
    edged(p, r + 3.5 * (0.3 * r).max(2.0) + 4.0)
}

fn convolve_reach(p: &Params) -> f64 {
    let half = match morph::parse_kernel(p.get("kernel")) {
        Ok((_, kw, kh)) => (kw.max(kh) / 2) as f64,
        Err(_) => return f64::INFINITY,
    };
    edged(p, half + 1.0)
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
