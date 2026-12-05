//! Registry-level tests: the ops as Python calls them.

use super::*;
use doodla_core::Layer;
use doodla_core::op::{Env, Target};

fn reg() -> Registry {
    let mut r = Registry::new();
    register(&mut r);
    r
}

fn args(a: &[(&str, Value)]) -> Vec<(String, Value)> {
    a.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

fn env(w: f64, h: f64) -> Env {
    Env { density: 1.0, inch: 100.0, extent: Rect::new(0.0, 0.0, w, h), seed: 3, ..Default::default() }
}

fn render_pattern(r: &Registry, name: &str, px: usize, size: f64) -> Layer {
    let mut l = Layer::with_doc_size(size, size, px as f64 / size);
    let e = Env { inch: 100.0, seed: 5, ..Default::default() };
    r.call("marble", Target::Layer(&mut l), args(&[("pattern", Value::Str(name.into()))]), e).unwrap();
    l
}

#[test]
fn every_pattern_renders_and_covers() {
    let r = reg();
    for name in PATTERNS {
        let l = render_pattern(&r, name, 48, 300.0);
        let alpha: f32 = l.data.chunks_exact(4).map(|p| p[3]).sum::<f32>() / (48.0 * 48.0);
        let min_cover = if *name == "suminagashi" { 0.05 } else { 0.8 };
        assert!(alpha > min_cover, "{name}: coverage {alpha}");
        assert!(l.data.iter().all(|v| v.is_finite()), "{name}");
    }
}

#[test]
fn bath_methods_chain_and_render() {
    let r = reg();
    let bath = r
        .call(
            "marble_bath",
            Target::None,
            args(&[
                ("colors", Value::List(vec![Value::Str("navy".into()), Value::Str("gold".into())])),
                ("ground", Value::Str("ivory".into())),
            ]),
            env(200.0, 200.0),
        )
        .unwrap();
    let Value::Object(o) = bath else { panic!("not an object") };
    let call = |name: &str, a: &[(&str, Value)]| r.call(name, Target::Object(&o), args(a), env(200.0, 200.0)).unwrap();
    call("bath.sprinkle", &[("radius", Value::Float(15.0))]);
    call("bath.comb", &[("angle", Value::Str("90deg".into())), ("spacing", Value::Float(30.0))]);
    call("bath.bouquet_comb", &[("angle", Value::Str("90deg".into())), ("spacing", Value::Float(40.0))]);
    call("bath.drop", &[("x", Value::Float(100.0)), ("y", Value::Float(100.0)), ("radius", Value::Float(20.0))]);
    call("bath.stylus", &[("points", Value::Points(vec![[10.0, 10.0], [190.0, 150.0]])), ("width", Value::Float(5.0))]);
    call("bath.spiral", &[("x", Value::Float(60.0)), ("y", Value::Float(60.0)), ("radius", Value::Float(40.0))]);
    call("bath.stir", &[("x", Value::Float(140.0)), ("y", Value::Float(60.0)), ("radius", Value::Float(30.0))]);
    call("bath.vortex", &[("x", Value::Float(60.0)), ("y", Value::Float(140.0)), ("radius", Value::Float(20.0))]);
    call("bath.blow", &[]);
    call("bath.rings", &[("x", Value::Float(150.0)), ("y", Value::Float(150.0))]);
    call("bath.rock", &[]);
    let out = call("bath.pattern", &[("style", Value::Str("chevron".into()))]);
    assert!(matches!(out, Value::Object(_)));
    let mut l = Layer::with_doc_size(200.0, 200.0, 0.3);
    r.call("marble", Target::Layer(&mut l), args(&[("bath", Value::Object(o.clone()))]), env(200.0, 200.0)).unwrap();
    // Everything is inked except the bare rings of the clear drops.
    let mean = l.data.chunks_exact(4).map(|p| p[3]).sum::<f32>() / (l.width * l.height) as f32;
    assert!(mean > 0.85, "{mean}");
}

#[test]
fn bad_arguments_are_explained() {
    let r = reg();
    let mut l = Layer::new(8, 8, 1.0);
    let e = r
        .call("marble", Target::Layer(&mut l), args(&[("pattern", Value::Str("nonparel".into()))]), env(8.0, 8.0))
        .unwrap_err();
    assert!(e.message.contains("nonpareil"), "{}", e.message);
    let e =
        r.call("marble", Target::Layer(&mut l), args(&[("colors", Value::List(vec![]))]), env(8.0, 8.0)).unwrap_err();
    assert!(e.message.contains("empty"), "{}", e.message);
    // A bath made outside a program has no size until given one.
    let b = r.call("marble_bath", Target::None, vec![], Env::default()).unwrap();
    let Value::Object(o) = b else { panic!() };
    let e = r.call("bath.sprinkle", Target::Object(&o), vec![], Env::default()).unwrap_err();
    assert!(e.message.contains("width="), "{}", e.message);
}

#[test]
fn same_pixels_on_any_thread_count() {
    let r = reg();
    for name in ["nonpareil", "peacock", "spanish_wave", "stone"] {
        // 128x128 exercises DropGrid, SIMD drop tracing, and warp-only fast paths.
        let a = doodla_core::par::with_threads(1, || render_pattern(&r, name, 128, 300.0));
        let b = doodla_core::par::with_threads(7, || render_pattern(&r, name, 128, 300.0));
        assert_eq!(a.data, b.data, "{name} differed across thread counts");
    }
}

#[test]
fn suminagashi_defaults_to_paper_and_supports_transparency() {
    let r = reg();
    let e = Env { inch: 100.0, seed: 5, ..Default::default() };

    // Default bare layer gets opaque warm paper beneath un-inked water.
    let mut bare = Layer::with_doc_size(300.0, 300.0, 64.0 / 300.0);
    r.call("marble", Target::Layer(&mut bare), args(&[("pattern", Value::Str("suminagashi".into()))]), e).unwrap();
    let min_a = bare.data.chunks_exact(4).map(|p| p[3]).fold(1.0f32, f32::min);
    assert!(min_a > 0.99, "bare suminagashi should be opaque on paper, min alpha={min_a}");

    // transparent=true keeps un-inked areas transparent.
    let mut trans = Layer::with_doc_size(300.0, 300.0, 64.0 / 300.0);
    r.call(
        "marble",
        Target::Layer(&mut trans),
        args(&[("pattern", Value::Str("suminagashi".into())), ("transparent", Value::Bool(true))]),
        e,
    )
    .unwrap();
    let min_a = trans.data.chunks_exact(4).map(|p| p[3]).fold(1.0f32, f32::min);
    assert!(min_a < 0.01, "transparent=true should leave clear gaps, min alpha={min_a}");

    // paper="clear" also keeps transparency.
    let mut clear_paper = Layer::with_doc_size(300.0, 300.0, 64.0 / 300.0);
    r.call(
        "marble",
        Target::Layer(&mut clear_paper),
        args(&[("pattern", Value::Str("suminagashi".into())), ("paper", Value::Str("clear".into()))]),
        e,
    )
    .unwrap();
    let min_a = clear_paper.data.chunks_exact(4).map(|p| p[3]).fold(1.0f32, f32::min);
    assert!(min_a < 0.01, "paper='clear' should leave clear gaps, min alpha={min_a}");

    // An already-opaque underlying layer is preserved beneath un-inked water.
    let mut under = Layer::with_doc_size(300.0, 300.0, 64.0 / 300.0);
    for px in under.data.chunks_exact_mut(4) {
        px.copy_from_slice(&[0.125, 0.25, 0.375, 1.0]);
    }
    r.call("marble", Target::Layer(&mut under), args(&[("pattern", Value::Str("suminagashi".into()))]), e).unwrap();
    let preserved = under
        .data
        .chunks_exact(4)
        .filter(|p| (p[0] - 0.125).abs() < 1e-4 && (p[1] - 0.25).abs() < 1e-4 && (p[2] - 0.375).abs() < 1e-4)
        .count();
    assert!(preserved > 500, "underlying opaque layer should show through un-inked gaps, preserved={preserved}");
}

#[test]
fn spanish_wave_rock_modulates_smoothly() {
    let r = reg();
    // Uniform ground with a single rock pass should show smooth light/dark bands with no hard seams.
    let bath = r
        .call("marble_bath", Target::None, args(&[("ground", Value::Str("#4a7890".into()))]), env(200.0, 200.0))
        .unwrap();
    let Value::Object(o) = bath else { panic!("not an object") };
    r.call("bath.rock", Target::Object(&o), args(&[("spacing", Value::Float(50.0))]), env(200.0, 200.0)).unwrap();
    let mut l = Layer::with_doc_size(200.0, 200.0, 0.64);
    r.call(
        "marble",
        Target::Layer(&mut l),
        args(&[("bath", Value::Object(o)), ("variation", Value::Float(0.0))]),
        env(200.0, 200.0),
    )
    .unwrap();
    let mut min_g = 1.0f32;
    let mut max_g = 0.0f32;
    let mut max_jump = 0.0f32;
    for y in 0..l.height {
        for x in 0..l.width {
            let g = l.data[(y * l.width + x) * 4 + 1];
            min_g = min_g.min(g);
            max_g = max_g.max(g);
            if x + 1 < l.width {
                let g2 = l.data[(y * l.width + x + 1) * 4 + 1];
                max_jump = max_jump.max((g2 - g).abs());
            }
        }
    }
    assert!(max_g - min_g > 0.15, "rock bands should modulate ink density, range={}", max_g - min_g);
    assert!(max_jump < 0.06, "rock bands should be smooth with no hard seams, max_jump={max_jump}");
}

#[test]
fn preview_matches_final() {
    // A 96 px render and a 384 px render box-filtered down to 96 px agree closely.
    let r = reg();
    const LO: usize = 96;
    for name in ["stone", "getgel", "suminagashi"] {
        let lo = render_pattern(&r, name, LO, 400.0);
        let hi = render_pattern(&r, name, LO * 4, 400.0);
        let mut err = 0.0f64;
        for y in 0..LO {
            for x in 0..LO {
                for c in 0..4 {
                    let mut s = 0.0;
                    for j in 0..4 {
                        for i in 0..4 {
                            s += hi.data[((y * 4 + j) * LO * 4 + x * 4 + i) * 4 + c];
                        }
                    }
                    err += (s / 16.0 - lo.data[(y * LO + x) * 4 + c]).abs() as f64;
                }
            }
        }
        let mean = err / (LO * LO * 4) as f64;
        assert!(mean < 0.05, "{name}: mean difference {mean}");
    }
}
