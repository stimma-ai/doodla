//! Every filter's vector (AVX2) paths against its scalar paths, on random inputs with
//! awkward widths, one-pixel layers and transparent layers.

use doodla_core::Layer;
use doodla_core::op::{Env, Registry, Target, Value};
use doodla_filters::{register, simd};

fn f(v: f64) -> Value {
    Value::Float(v)
}

fn s(v: &str) -> Value {
    Value::Str(v.into())
}

/// Arguments for ops that need them or whose defaults would skip the work.
fn args(op: &str) -> Vec<(&'static str, Value)> {
    match op {
        "blur" => vec![("radius", f(2.5))],
        "lens_blur" => vec![("radius", f(3.0)), ("blades", Value::Int(6))],
        "motion_blur" => vec![("distance", f(9.0)), ("angle", f(0.4))],
        "spin_blur" => vec![("angle", f(0.5))],
        "zoom_blur" => vec![("strength", f(0.3))],
        "surface_blur" => vec![("radius", f(3.0))],
        "median" => vec![("radius", f(3.0))],
        "sharpen" => vec![("radius", f(2.0))],
        "high_pass" => vec![("radius", f(2.0))],
        "clarity" => vec![("radius", f(4.0))],
        "smart_sharpen" => vec![("radius", f(1.5))],
        "grain" => vec![("seed", Value::Int(3)), ("chroma", f(0.5))],
        "add_noise" => vec![("seed", Value::Int(3))],
        "salt_and_pepper" => vec![("seed", Value::Int(3)), ("density", f(0.2))],
        "dust" => vec![("seed", Value::Int(3)), ("density", f(1000.0))],
        "levels" => vec![("black", f(0.1)), ("white", f(0.9)), ("gamma", f(1.3))],
        "curves" => vec![(
            "points",
            Value::List(vec![
                Value::List(vec![f(0.0), f(0.05)]),
                Value::List(vec![f(0.4), f(0.3)]),
                Value::List(vec![f(1.0), f(0.95)]),
            ]),
        )],
        "exposure" => vec![("stops", f(0.7)), ("gamma", f(1.2))],
        "brightness_contrast" => vec![("brightness", f(0.1)), ("contrast", f(0.4))],
        "hue_saturation" => vec![("hue", f(0.6)), ("saturation", f(0.4)), ("lightness", f(0.1))],
        "vibrance" => vec![("strength", f(0.8))],
        "color_balance" => vec![("shadows", Value::List(vec![f(0.2), f(0.0), f(-0.2)]))],
        "channel_mixer" => vec![("red", Value::List(vec![f(0.5), f(0.3), f(0.2)]))],
        "gradient_map" => vec![("colors", Value::List(vec![s("#102030"), s("#e05030"), s("#f0e0a0")]))],
        "selective_color" => vec![("colors", s("reds")), ("cyan", f(0.4))],
        "match_color" => vec![("palette", Value::List(vec![s("#264653"), s("#e9c46a"), s("#e76f51")]))],
        "tone_map" => vec![("stops", f(1.5))],
        "lut" => vec![("look", s("teal_orange"))],
        "grow" => vec![("distance", f(1.5))],
        "shrink" => vec![("distance", f(1.0))],
        "feather" => vec![("radius", f(2.0))],
        "fill_transparent" => vec![("distance", f(3.0))],
        "convolve" => vec![(
            "kernel",
            Value::List(vec![
                Value::List(vec![f(-1.0), f(-1.0), f(0.0)]),
                Value::List(vec![f(-1.0), f(1.0), f(1.0)]),
                Value::List(vec![f(0.0), f(1.0), f(1.0)]),
            ]),
        )],
        "dilate" | "erode" | "opening" | "closing" => vec![("radius", f(2.5))],
        _ => vec![],
    }
}

fn random_layer(w: usize, h: usize, seed: u64, alpha: u32) -> Layer {
    let mut r = doodla_core::rng::rng(seed, 0);
    let mut d = vec![0.0f32; w * h * 4];
    for px in d.chunks_exact_mut(4) {
        let a = match alpha {
            0 => 1.0,
            1 => {
                // Opaque, partly covered and empty pixels mixed.
                match r.f32() {
                    v if v < 0.3 => 0.0,
                    v if v < 0.6 => r.f32(),
                    _ => 1.0,
                }
            }
            _ => 0.0,
        };
        for c in 0..3 {
            px[c] = r.f32() * a;
        }
        px[3] = a;
    }
    Layer::from_data(w, h, 1.0, d)
}

fn run(reg: &Registry, op: &str, l: &Layer, scalar: bool) -> Vec<f32> {
    simd::force_scalar(scalar);
    let mut out = l.clone();
    let a = args(op).into_iter().map(|(k, v)| (k.to_string(), v)).collect();
    let r = reg.call(op, Target::Layer(&mut out), a, Env::default());
    simd::force_scalar(false);
    r.unwrap_or_else(|e| panic!("{op}: {}", e.message));
    std::mem::take(&mut out.data)
}

#[test]
fn vector_paths_match_scalar_paths() {
    let mut reg = Registry::new();
    register(&mut reg);
    let names: Vec<&str> = reg.ops().iter().map(|s| s.name).collect();
    let mut report = Vec::new();
    let mut worst = Vec::new();
    for op in names {
        // Noise drawn through vectorized log and cosine, and tone curves evaluated with
        // vector pow, log and cube-root polynomials (where the scalar path reads a
        // table), agree to well under a tenth of an 8-bit step. Everything else, from
        // blurs to morphology, must agree to float rounding.
        let tol = match op {
            "grain" | "add_noise" => 2e-3,
            "levels"
            | "exposure"
            | "hue_saturation"
            | "vibrance"
            | "match_color"
            | "tone_map"
            | "temperature"
            | "channel_mixer"
            | "smart_sharpen"
            | "brightness_contrast"
            | "black_and_white" => 6e-4,
            _ => 3e-5,
        };
        let mut max_err = 0.0f32;
        for (k, &(w, h)) in [(1usize, 1usize), (7, 5), (8, 3), (9, 4), (13, 11), (33, 17), (37, 2)].iter().enumerate() {
            for alpha in 0..3 {
                let l = random_layer(w, h, (k * 3 + alpha as usize) as u64 + 1, alpha);
                let v = run(&reg, op, &l, false);
                let sc = run(&reg, op, &l, true);
                assert_eq!(v.len(), sc.len());
                for (i, (a, b)) in v.iter().zip(&sc).enumerate() {
                    assert!(a.is_finite() == b.is_finite(), "{op} {w}x{h} alpha {alpha} at {i}: {a} vs {b}");
                    let e = (a - b).abs();
                    if e > max_err {
                        max_err = e;
                    }
                    if e > tol {
                        worst.push(format!("{op} {w}x{h} alpha mode {alpha} at px {} ch {}: {a} vs {b}", i / 4, i % 4));
                    }
                }
            }
        }
        report.push(format!("{op}: {max_err:.2e}"));
    }
    eprintln!("{}", report.join("\n"));
    assert!(worst.is_empty(), "{} mismatches, first: {:?}", worst.len(), &worst[..worst.len().min(12)]);
    check_posterize_and_threshold_boundaries(&reg);
}

fn check_posterize_and_threshold_boundaries(reg: &Registry) {
    let run_with = |op: &str, l: &Layer, params: Vec<(&str, Value)>, scalar: bool| -> Vec<f32> {
        simd::force_scalar(scalar);
        let mut out = l.clone();
        let a = params.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        let r = reg.call(op, Target::Layer(&mut out), a, Env::default());
        simd::force_scalar(false);
        r.unwrap_or_else(|e| panic!("{op}: {}", e.message));
        std::mem::take(&mut out.data)
    };

    let bits = |v: &[f32]| -> Vec<u32> { v.iter().map(|x| x.to_bits()).collect() };
    let solid = |w: usize, v: f32| Layer::from_data(w, 1, 1.0, [v, v, v, 1.0].repeat(w));

    for w in [4usize, 8] {
        // S1: largest f32 strictly below 0.5 must round down to +0.0, and -0.0 must stay -0.0.
        for &(val, expected_bits) in &[(f32::from_bits(0x3eff_ffff), 0.0f32.to_bits()), (-0.0f32, (-0.0f32).to_bits())]
        {
            let layer = solid(w, val);
            let pv = run_with("posterize", &layer, vec![("levels", Value::Int(2))], false);
            let ps = run_with("posterize", &layer, vec![("levels", Value::Int(2))], true);
            assert_eq!(bits(&pv), bits(&ps), "posterize boundary mismatch at width {w}, input {val:#?}");
            assert_eq!(pv[0].to_bits(), expected_bits);
        }

        // S2: #353535 at level=53/255 must match scalar luma evaluation order.
        let gray53 = solid(w, 53.0 / 255.0);
        let tv = run_with("threshold", &gray53, vec![("level", f(53.0 / 255.0)), ("softness", f(0.0))], false);
        let ts = run_with("threshold", &gray53, vec![("level", f(53.0 / 255.0)), ("softness", f(0.0))], true);
        assert_eq!(bits(&tv), bits(&ts), "hard threshold boundary mismatch at width {w}");

        // S4: tiny softness where lv - s == lv + s in f32 must match scalar step rule.
        let mid = solid(w, 0.5);
        let sv = run_with("threshold", &mid, vec![("level", f(0.5)), ("softness", f(1e-9))], false);
        let ss = run_with("threshold", &mid, vec![("level", f(0.5)), ("softness", f(1e-9))], true);
        assert_eq!(bits(&sv), bits(&ss), "degenerate soft threshold mismatch at width {w}");
        assert_eq!(sv[0].to_bits(), 1.0f32.to_bits());
    }
}
