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
    call(
        "bath.drop",
        &[("center", Value::List(vec![Value::Float(100.0), Value::Float(100.0)])), ("radius", Value::Float(20.0))],
    );
    call("bath.stylus", &[("points", Value::Points(vec![[10.0, 10.0], [190.0, 150.0]])), ("width", Value::Float(5.0))]);
    call(
        "bath.spiral",
        &[("center", Value::List(vec![Value::Float(60.0), Value::Float(60.0)])), ("radius", Value::Float(40.0))],
    );
    call(
        "bath.stir",
        &[("center", Value::List(vec![Value::Float(140.0), Value::Float(60.0)])), ("radius", Value::Float(30.0))],
    );
    call(
        "bath.vortex",
        &[("center", Value::List(vec![Value::Float(60.0), Value::Float(140.0)])), ("radius", Value::Float(20.0))],
    );
    call("bath.blow", &[]);
    call("bath.rings", &[("center", Value::List(vec![Value::Float(150.0), Value::Float(150.0)]))]);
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
    assert!(e.message.contains("extent="), "{}", e.message);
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
        args(&[("pattern", Value::Str("suminagashi".into())), ("paper_color", Value::Str("clear".into()))]),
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

/// Every batched path the renderer traces samples with (skipping steps a whole batch
/// is out of reach of, the pure-warp tracer, the compacting drop kernels on every
/// SIMD width) against the plain single-point trace, bit for bit, on random baths.
/// Since a pixel is a function of its samples alone, no shortcut changes a pixel.
#[test]
fn batched_tracing_matches_single_points_bit_for_bit() {
    use bath::{BATCH_TEST as N, GROUND, Hit, Wide};
    use doodla_core::rng::rng;
    let same = |a: &Hit, b: &Hit| a.step == b.step && a.sub == b.sub && a.q.map(f32::to_bits) == b.q.map(f32::to_bits);
    for seed in 0..24u64 {
        let b = random_bath(seed, 300.0);
        let drop_end = b.drop_prefix_len();
        let prefix: Vec<bath::Drop> = b.steps[..drop_end]
            .iter()
            .map(|s| match s {
                bath::Step::Drop(d) => *d,
                _ => unreachable!(),
            })
            .collect();
        let mut g = rng(seed, 7);
        for batch in 0..60 {
            // Alternately a run of neighboring pixels and points scattered widely.
            let (x0, y0) = (g.f32() * 300.0, g.f32() * 300.0);
            let pts: Vec<[f32; 2]> = (0..N)
                .map(|l| {
                    if batch % 2 == 0 {
                        [x0 + l as f32 * 0.37, y0]
                    } else {
                        [g.f32() * 360.0 - 30.0, g.f32() * 360.0 - 30.0]
                    }
                })
                .collect();
            let want: Vec<Hit> = pts.iter().map(|p| b.trace(p[0], p[1])).collect();
            for wide in [Wide::off(), Wide::detect()] {
                let xs: [f32; N] = std::array::from_fn(|l| pts[l][0]);
                let ys: [f32; N] = std::array::from_fn(|l| pts[l][1]);
                let mut tail = b.trace_tail_lanes(xs, ys, drop_end, wide);
                if drop_end < b.steps.len() && b.tail_is_pure_warps(drop_end) {
                    let (mut wx, mut wy) = (xs, ys);
                    b.trace_warps_in_place(&mut wx, &mut wy, drop_end, wide);
                    for l in 0..N {
                        assert!(same(&tail[l], &Hit { step: GROUND, sub: 0, q: [wx[l], wy[l]] }), "seed {seed}");
                    }
                }
                let ground: Vec<usize> = (0..N).filter(|&l| tail[l].step == GROUND).collect();
                let gpts: Vec<[f32; 2]> = ground.iter().map(|&l| tail[l].q).collect();
                let mut ghits = vec![Hit { step: GROUND, sub: 0, q: [0.0; 2] }; gpts.len()];
                bath::trace_drops_compact(&prefix, &gpts, &mut ghits, wide);
                for (k, &l) in ground.iter().enumerate() {
                    tail[l] = ghits[k];
                }
                let full = b.trace_lanes(xs, ys, wide);
                for l in 0..N {
                    assert!(same(&tail[l], &want[l]), "seed {seed} batch {batch}: {:?} vs {:?}", tail[l], want[l]);
                    assert!(same(&full[l], &want[l]), "seed {seed} batch {batch}: {:?} vs {:?}", full[l], want[l]);
                }
            }
        }
    }
}

fn one_ink_bath(color: &str) -> bath::Bath {
    bath::Bath::new(vec![(Color::parse(color).unwrap(), 1.0)], None, 1, 100.0)
}

fn alpha(l: &Layer) -> Vec<f32> {
    l.data.chunks_exact(4).map(|p| p[3]).collect()
}

#[test]
fn a_drop_smaller_than_a_pixel_still_shows() {
    // Radius 0.4 at a pixel corner: no pixel center lands in it.
    let mut b = one_ink_bath("black");
    b.drop(1.0, 1.0, 0.4, 0, 0.0);
    let mut l = Layer::with_doc_size(2.0, 2.0, 1.0);
    render::render(&mut l, &b, &look(0.0, 0.0));
    let a = alpha(&l);
    let mean = a.iter().sum::<f32>() / 4.0;
    // Its area is 0.126 of the four pixels.
    assert!((mean - 0.126).abs() < 0.06, "{a:?}");
}

#[test]
fn edge_pixels_take_every_subsample() {
    // The first pixel's center and first four subsamples are inside the drop, a
    // later one is not: its coverage is 8/9, not 1.
    let mut b = one_ink_bath("white");
    b.drop(0.1, 0.1, 0.8, 0, 0.0);
    let mut l = Layer::with_doc_size(2.0, 1.0, 1.0);
    render::render(&mut l, &b, &look(0.0, 0.0));
    let a = alpha(&l);
    assert!(a[0] < 0.95 && a[0] > 0.7, "{a:?}");
}

#[test]
fn a_combed_thread_thinner_than_a_pixel_has_no_gaps() {
    // One drop drawn out by a tine into a thread about a quarter pixel wide.
    let mut b = one_ink_bath("black");
    b.drop(20.0, 32.3, 4.0, 0, 0.0);
    b.comb(0.0, 0.0, [0.0, 32.3], 90.0, 1.5, 0.0, 0.0, 0.0);
    let mut l = Layer::with_doc_size(128.0, 64.0, 1.0);
    render::render(&mut l, &b, &look(0.0, 0.0));
    let a = alpha(&l);
    // It tapers to nothing at its far end; along its body every column holds ink.
    let cols: Vec<f32> = (40..80).map(|x| (0..64).map(|y| a[y * 128 + x]).sum()).collect();
    let mean = cols.iter().sum::<f32>() / cols.len() as f32;
    let min = cols.iter().copied().fold(f32::INFINITY, f32::min);
    assert!(mean > 0.3 && min > 0.1, "mean {mean}, min {min}: {cols:?}");
}

fn render_stone_layer(r: &Registry, variety: &str, px: usize, size: f64, extra: &[(&str, Value)]) -> Layer {
    let mut l = Layer::with_doc_size(size, size, px as f64 / size);
    let e = Env { inch: 100.0, seed: 5, ..Default::default() };
    let mut a = vec![("variety".to_string(), Value::Str(variety.into()))];
    for (k, v) in extra {
        a.push(((*k).to_string(), v.clone()));
    }
    r.call("marble_stone", Target::Layer(&mut l), a, e).unwrap();
    l
}

#[test]
fn stone_every_variety_renders_opaque_and_finite() {
    let r = reg();
    for variety in stone::VARIETIES {
        let l = render_stone_layer(&r, variety, 64, 800.0, &[]);
        assert!(l.data.iter().all(|v| v.is_finite()), "{variety}");
        let min_a = l.data.chunks_exact(4).map(|p| p[3]).fold(1.0f32, f32::min);
        assert!(min_a > 0.999, "{variety}: min alpha {min_a}");
    }
}

#[test]
fn stone_polished_and_honed_differ_and_tile_wraps_smoothly() {
    let r = reg();
    let pol = render_stone_layer(&r, "calacatta_gold", 64, 800.0, &[("finish", Value::Str("polished".into()))]);
    let hon = render_stone_layer(&r, "calacatta_gold", 64, 800.0, &[("finish", Value::Str("honed".into()))]);
    let diff: f32 = pol
        .data
        .chunks_exact(4)
        .zip(hon.data.chunks_exact(4))
        .map(|(a, b)| (a[0] - b[0]).abs() + (a[1] - b[1]).abs() + (a[2] - b[2]).abs())
        .sum::<f32>()
        / (64.0 * 64.0 * 3.0);
    assert!(diff > 0.008, "polished vs honed diff too small: {diff}");

    let tiled = render_stone_layer(&r, "calacatta_gold", 96, 1000.0, &[("tile", Value::Bool(true))]);
    let mut seam_x = 0.0f32;
    let mut seam_y = 0.0f32;
    for i in 0..96 {
        let l0 = (i * 96) * 4;
        let l1 = (i * 96 + 95) * 4;
        let t0 = i * 4;
        let t1 = (95 * 96 + i) * 4;
        for c in 0..3 {
            seam_x += (tiled.data[l0 + c] - tiled.data[l1 + c]).abs();
            seam_y += (tiled.data[t0 + c] - tiled.data[t1 + c]).abs();
        }
    }
    seam_x /= 96.0 * 3.0;
    seam_y /= 96.0 * 3.0;
    assert!(seam_x < 0.025 && seam_y < 0.025, "tile seam too high: x={seam_x} y={seam_y}");
}

#[test]
fn stone_deterministic_across_threads_and_preview_matches_final() {
    let r = reg();
    for variety in ["calacatta_gold", "verde_alpi"] {
        let a = doodla_core::par::with_threads(1, || render_stone_layer(&r, variety, 96, 800.0, &[]));
        let b = doodla_core::par::with_threads(7, || render_stone_layer(&r, variety, 96, 800.0, &[]));
        assert_eq!(a.data, b.data, "{variety} differed across thread counts");
    }

    const LO: usize = 64;
    let lo = render_stone_layer(&r, "calacatta_gold", LO, 800.0, &[]);
    let hi = render_stone_layer(&r, "calacatta_gold", LO * 4, 800.0, &[]);
    let mut err = 0.0f64;
    for y in 0..LO {
        for x in 0..LO {
            for c in 0..3 {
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
    let mean = err / (LO * LO * 3) as f64;
    assert!(mean < 0.045, "stone preview vs hi-res diff {mean}");
}

#[test]
fn stone_bad_variety_is_explained() {
    let r = reg();
    let mut l = Layer::new(16, 16, 1.0);
    let e = r
        .call("marble_stone", Target::Layer(&mut l), args(&[("variety", Value::Str("carara".into()))]), env(16.0, 16.0))
        .unwrap_err();
    assert!(e.message.contains("carrara"), "{}", e.message);
}
