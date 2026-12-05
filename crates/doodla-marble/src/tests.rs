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

/// A random bath: a few hundred drops of varied size, then a random mix of every
/// kind of step, so the fast renderer's shortcuts meet every case.
fn random_bath(seed: u64, size: f32) -> bath::Bath {
    use doodla_core::rng::rng;
    let pal = vec![
        (Color::parse("#1c2a4a").unwrap(), 1.0),
        (Color::parse("#a5402d").unwrap(), 1.0),
        (Color::parse("#ece2c8").unwrap(), 1.0),
        (Color::parse("#d2a04a").unwrap(), 1.0),
    ];
    let mut b = bath::Bath::new(pal, Some(Color::parse("#2f5a52").unwrap()), seed, 100.0);
    b.extent = Some(Rect::new(0.0, 0.0, size as f64, size as f64));
    let mut g = rng(seed, 99);
    let n = 60 + (g.f32() * 300.0) as usize;
    for _ in 0..n {
        let r = size * (0.01 + 0.08 * g.f32() * g.f32());
        let x = g.f32() * size * 1.2 - 0.1 * size;
        let y = g.f32() * size * 1.2 - 0.1 * size;
        let ink = (g.f32() * 4.0) as u16;
        let veins = if g.f32() < 0.3 { g.f32() } else { 0.0 };
        b.drop(x, y, r, ink, veins);
    }
    let kinds = (seed % 5) as usize;
    for k in 0..kinds + 1 {
        let a = g.f32() * std::f32::consts::TAU;
        match (k + seed as usize) % 7 {
            0 => b.comb(a, size * (0.05 + 0.1 * g.f32()), [0.0, 0.0], size * 0.1, size * 0.02, 0.0, 0.0, 0.0),
            1 => b.comb(a, size * 0.08, [3.0, 1.0], size * 0.06, size * 0.03, size * 0.03, size * 0.3, 0.4),
            2 => b.vortex(size * g.f32(), size * g.f32(), size * 0.15, 0.8),
            3 => b
                .stylus(
                    &[[0.1 * size, 0.2 * size], [0.6 * size, 0.7 * size], [0.9 * size, 0.3 * size]],
                    size * 0.03,
                    0.7,
                )
                .unwrap(),
            4 => b.bouquet_comb(a, [size / 2.0, size / 2.0], size * 0.2, size * 0.2, size * 0.05, size * 0.04, 0.9),
            5 => {
                let ink = b.palette[0].0;
                b.rings(size * 0.4, size * 0.5, &[size * 0.03, size * 0.05, size * 0.02], &[ink, 2], 0.5);
                b.drop(size * 0.7, size * 0.2, size * 0.05, 1, 0.0);
            }
            _ => b.shear(a, size * 0.02, size * 0.4, 0.3),
        }
    }
    if seed.is_multiple_of(6) {
        b.rocks.push(bath::Rock { n: [0.6, 0.8], spacing: size * 0.1, strength: 0.7, undulate: size * 0.5 });
    }
    b
}

fn look(variation: f32, veins: f32) -> render::Look {
    render::Look {
        veins,
        variation,
        opacity: 1.0,
        tooth: doodla_core::op::Scalar::Const(1.0),
        absorbency: doodla_core::op::Scalar::Const(0.5),
        paper: None,
    }
}

/// The drop cache and every batch shortcut against plain exact tracing of every
/// sample. Inks never change. Where shading reads the position inside a drop (ink
/// pooling, veins) the cache interpolates it, which moves a channel by far less
/// than one 8-bit step; without pooling or veins the pixels are bit-identical.
#[test]
fn fast_renderer_matches_exact_tracing() {
    let mut worst = 0.0f32;
    for seed in 0..24u64 {
        let mut b = random_bath(seed, 300.0);
        let plain = seed % 4 == 1;
        if plain {
            for s in &mut b.steps {
                if let bath::Step::Drop(d) = s {
                    d.veins = 0.0;
                }
            }
        }
        let lk = if plain {
            look(0.0, 0.0)
        } else {
            look(if seed % 2 == 0 { 0.25 } else { 0.0 }, if seed % 3 == 0 { 0.6 } else { 0.0 })
        };
        let px = 96 + (seed as usize % 3) * 40;
        let mut fast = Layer::with_doc_size(300.0, 300.0, px as f64 / 300.0);
        let mut slow = fast.clone();
        render::render_in(&mut fast, &b, &lk, &render::Frame { canvas: None, accel: true });
        render::render_in(&mut slow, &b, &lk, &render::Frame { canvas: None, accel: false });
        let err = fast.data.iter().zip(&slow.data).map(|(a, c)| (a - c).abs()).fold(0.0f32, f32::max);
        if plain {
            assert!(err == 0.0, "seed {seed}: plain inks differ by {err}");
        }
        worst = worst.max(err);
    }
    assert!(worst < 1e-3, "worst difference {worst}");
}
