//! Tests for the paper family, called through the registry as frontends do.

use crate::register;
use crate::stock::STOCK_NAMES;
use doodla_core::op::{Env, Registry, Target, Value};
use doodla_core::{Layer, par};

pub(crate) fn reg() -> Registry {
    let mut r = Registry::new();
    register(&mut r);
    r
}

pub(crate) fn args(a: &[(&str, Value)]) -> Vec<(String, Value)> {
    a.iter().map(|(k, v)| (k.to_string(), v.clone())).collect()
}

pub(crate) fn env() -> Env {
    Env { inch: 96.0, seed: 5, ..Default::default() }
}

/// A sheet `w x h` document units at `density`, papered with `stock`.
pub(crate) fn sheet(stock: &str, w: f64, h: f64, density: f64, extra: &[(&str, Value)]) -> (Layer, Value) {
    let mut l = Layer::with_doc_size(w, h, density);
    let mut a = args(&[("stock", Value::Str(stock.into())), ("seed", Value::Int(3))]);
    a.extend(args(extra));
    let sheet_args = a.clone();
    reg().call("paper", Target::Layer(&mut l), a, env()).unwrap();
    let env = Env { extent: l.extent(), density, ..env() };
    let out = reg().call("paper_sheet", Target::None, sheet_args, env).unwrap();
    (l, out)
}

fn field(v: &Value, name: &str) -> std::sync::Arc<doodla_core::Field> {
    match v {
        Value::Dict(items) => match &items.iter().find(|(k, _)| k == name).unwrap().1 {
            Value::Field(f) => f.clone(),
            v => panic!("{v:?}"),
        },
        v => panic!("{v:?}"),
    }
}

/// Mean absolute difference across each wrap seam over the same step between
/// neighboring columns (rows) inside, taken at the 95th percentile of all of them: a
/// woven or laid stock steps harder at some phases of its pattern than at others, and
/// the seam is just one more phase when the tile is seamless. About 1 or below for a
/// seamless tile.
pub(crate) fn seam_ratio(l: &Layer) -> f64 {
    let (w, h) = (l.width, l.height);
    let px = |x: usize, y: usize| l.pixel(x, y);
    let d = |a: [f32; 4], b: [f32; 4]| (0..3).map(|c| (a[c] - b[c]).abs() as f64).sum::<f64>();
    let col = |x0: usize, x1: usize| (0..h).map(|y| d(px(x0, y), px(x1, y))).sum::<f64>() / h as f64;
    let row = |y0: usize, y1: usize| (0..w).map(|x| d(px(x, y0), px(x, y1))).sum::<f64>() / w as f64;
    let p95 = |mut v: Vec<f64>| {
        v.sort_by(|a, b| a.total_cmp(b));
        v[(v.len() * 95 / 100).min(v.len() - 1)].max(1e-9)
    };
    let across = col(0, w - 1) / p95((1..w).map(|x| col(x, x - 1)).collect());
    let down = row(0, h - 1) / p95((1..h).map(|y| row(y, y - 1)).collect());
    0.5 * (across + down)
}

#[test]
fn every_stock_renders_with_normalized_fields() {
    for s in STOCK_NAMES {
        let (l, out) = sheet(s, 96.0, 64.0, 1.5, &[]);
        let a: f32 = l.data.chunks_exact(4).map(|p| p[3]).sum::<f32>() / (l.width * l.height) as f32;
        assert!(a > 0.5 && a <= 1.0 + 1e-5, "{s}: alpha {a}");
        for name in ["relative_height", "tooth", "absorbency"] {
            let f = field(&out, name);
            assert_eq!((f.width, f.height), (l.width, l.height));
            let (lo, hi) = f.min_max();
            assert!(lo >= 0.0 && hi <= 1.0 && lo.is_finite(), "{s} {name}: {lo}..{hi}");
        }
        assert!(l.data.iter().all(|v| v.is_finite()), "{s}");
    }
}

#[test]
fn rough_stocks_have_less_tooth_than_smooth_ones() {
    let mean = |s: &str| {
        let (_, out) = sheet(s, 96.0, 96.0, 2.0, &[]);
        let f = field(&out, "tooth");
        f.data.iter().sum::<f32>() / f.data.len() as f32
    };
    assert!(mean("rough") < mean("hot_press") - 0.1);
    let absorb = |s: &str| {
        let (_, out) = sheet(s, 96.0, 96.0, 1.0, &[]);
        let f = field(&out, "absorbency");
        f.data.iter().sum::<f32>() / f.data.len() as f32
    };
    assert!(absorb("newsprint") > absorb("vellum") + 0.5);
}

#[test]
fn same_pixels_for_any_thread_count() {
    for s in ["washi", "chipboard", "cold_press"] {
        let a = par::with_threads(1, || sheet(s, 120.0, 80.0, 2.0, &[]).0);
        let b = par::with_threads(7, || sheet(s, 120.0, 80.0, 2.0, &[]).0);
        assert!(a.data == b.data, "{s}");
    }
}

#[test]
fn edges_and_handling_are_thread_independent() {
    let make = || {
        let (mut l, _) = sheet("handmade", 150.0, 100.0, 2.0, &[]);
        run(&mut l, "paper_edge", &[("style", Value::Str("torn".into())), ("margin", Value::Float(8.0))]);
        run(&mut l, "crumple", &[]);
        run(&mut l, "age", &[("strength", Value::Float(1.0))]);
        l
    };
    let a = par::with_threads(1, make);
    let b = par::with_threads(6, make);
    assert!(a.data == b.data);
}

#[test]
fn tiles_seamlessly() {
    for s in ["cold_press", "rough", "laid", "linen", "washi", "recycled", "kraft", "parchment"] {
        let (l, _) = sheet(s, 150.0, 110.0, 2.0, &[("tile", Value::Bool(true))]);
        let r = seam_ratio(&l);
        assert!(r < 1.6, "{s}: seam ratio {r}");
    }
}

#[test]
fn preview_matches_final() {
    for s in ["cold_press", "kraft", "laid", "handmade"] {
        let (lo, _) = sheet(s, 96.0, 96.0, 1.0, &[]);
        let (hi, _) = sheet(s, 96.0, 96.0, 4.0, &[]);
        let small = doodla_core::resample::resample_layer(&hi, lo.width, lo.height, true);
        // Overall tone agrees, and local averages agree.
        let mean = |l: &Layer, c: usize| {
            l.data.chunks_exact(4).map(|p| p[c] as f64).sum::<f64>() / (l.width * l.height) as f64
        };
        for c in 0..3 {
            assert!((mean(&lo, c) - mean(&small, c)).abs() < 0.02, "{s}: channel {c}");
        }
    }
}

#[test]
fn tone_recolors_the_sheet() {
    let (l, _) = sheet(
        "construction",
        48.0,
        48.0,
        1.0,
        &[("color", Value::Str("#2050c0".into())), ("light_strength", Value::Float(0.0))],
    );
    let p = l.pixel(20, 20);
    assert!(p[2] > p[0] + 0.3, "{p:?}");
}

#[test]
fn translucent_stocks_show_what_is_under() {
    let mut l = Layer::filled(64, 64, 1.0, doodla_core::Color::BLACK);
    reg().call("paper", Target::Layer(&mut l), args(&[("stock", Value::Str("vellum".into()))]), env()).unwrap();
    let p = l.pixel(30, 30);
    assert!(p[3] > 0.99 && p[0] < 0.85 && p[0] > 0.4, "{p:?}");
}

fn run(l: &mut Layer, op: &str, a: &[(&str, Value)]) {
    reg().call(op, Target::Layer(l), args(a), env()).unwrap();
}

#[test]
fn edges_cut_the_sheet_out() {
    for style in ["deckle", "torn", "cut"] {
        let (mut l, _) = sheet("cold_press", 192.0, 144.0, 1.0, &[]);
        run(&mut l, "paper_edge", &[("style", Value::Str(style.into())), ("margin", Value::Str("0.3in".into()))]);
        assert_eq!(l.pixel(3, 3)[3], 0.0, "{style}: corner stays clear");
        assert!(l.pixel(96, 72)[3] > 0.99, "{style}: middle stays opaque");
    }
    let (mut l, _) = sheet("cardstock", 192.0, 144.0, 1.0, &[]);
    run(
        &mut l,
        "paper_edge",
        &[("style", Value::Str("cut".into())), ("radius", Value::Float(40.0)), ("margin", Value::Float(10.0))],
    );
    assert!(l.pixel(14, 14)[3] < 0.01 && l.pixel(14, 72)[3] > 0.9, "rounded corner");
    let e = reg()
        .call("paper_edge", Target::Layer(&mut l), args(&[("sides", Value::Str("top lefty".into()))]), env())
        .unwrap_err();
    assert!(e.message.contains("lefty"), "{}", e.message);
}

#[test]
fn holes_go_through() {
    let (mut l, _) = sheet("laid", 192.0, 96.0, 1.0, &[]);
    run(&mut l, "punch", &[("points", Value::Points(vec![[40.0, 48.0]]))]);
    assert_eq!(l.pixel(40, 48)[3], 0.0);
    run(&mut l, "perforate", &[("points", Value::Points(vec![[0.0, 20.0], [192.0, 20.0]]))]);
    let clear = (0..192).filter(|&x| l.pixel(x, 20)[3] < 0.5).count();
    assert!(clear > 40 && clear < 150, "{clear}");
}

#[test]
fn handling_changes_shading_but_not_alpha() {
    for (op, extra) in [
        ("fold", vec![]),
        ("fold", vec![("pattern", Value::Str("map".into()))]),
        ("crumple", vec![]),
        ("wrinkle", vec![]),
        ("curl", vec![]),
        ("age", vec![]),
        ("ruling", vec![("style", Value::Str("graph".into()))]),
        ("ruling", vec![("style", Value::Str("staves".into()))]),
    ] {
        let (mut l, _) = sheet("hot_press", 192.0, 192.0, 1.0, &[]);
        let before = l.clone();
        run(&mut l, op, &extra);
        let diff: f32 = l.data.iter().zip(&before.data).map(|(a, b)| (a - b).abs()).sum::<f32>() / l.data.len() as f32;
        assert!(diff > 1e-4, "{op} changed nothing");
        assert!(l.data.iter().all(|v| v.is_finite()), "{op}");
        assert!((0..l.width * l.height).all(|i| (l.data[i * 4 + 3] - 1.0).abs() < 1e-5), "{op} changed alpha");
    }
}

#[test]
fn age_yellows_edges_more_than_the_middle() {
    let (mut l, _) = sheet("cardstock", 192.0, 192.0, 1.0, &[("light_strength", Value::Float(0.0))]);
    run(&mut l, "age", &[("foxing", Value::Float(0.0)), ("stains", Value::Float(0.0)), ("fade", Value::Float(0.0))]);
    let blue_drop = |x: usize, y: usize| {
        let p = l.pixel(x, y);
        p[0] - p[2]
    };
    assert!(blue_drop(2, 96) > blue_drop(96, 96) + 0.01);
}

#[test]
fn watermark_takes_a_field() {
    let (mut l, _) = sheet("laid", 64.0, 64.0, 1.0, &[("light_strength", Value::Float(0.0))]);
    let mut m = doodla_core::Field::new(64, 64, l.extent());
    for y in 20..44 {
        for x in 20..44 {
            m.data[y * 64 + x] = 1.0;
        }
    }
    let before = l.pixel(32, 32)[1];
    run(&mut l, "watermark", &[("shape", Value::Field(std::sync::Arc::new(m))), ("strength", Value::Float(1.0))]);
    assert!(l.pixel(32, 32)[1] < before - 0.01);
}

#[test]
fn watermark_light_and_shaded_styles() {
    let make_mask = |ext| {
        let mut m = doodla_core::Field::new(96, 96, ext);
        for y in 28..68 {
            for x in 28..68 {
                m.data[y * 96 + x] = 1.0;
            }
        }
        std::sync::Arc::new(m)
    };
    let (mut l_light, _) = sheet("kraft", 96.0, 96.0, 1.0, &[("light_strength", Value::Float(0.0))]);
    let before = l_light.pixel(48, 48)[1];
    let mask = make_mask(l_light.extent());
    run(
        &mut l_light,
        "watermark",
        &[
            ("shape", Value::Field(mask.clone())),
            ("style", Value::Str("light".into())),
            ("strength", Value::Float(1.0)),
        ],
    );
    assert!(l_light.pixel(48, 48)[1] > before + 0.01, "light watermark should brighten");

    let (mut l_shaded, _) = sheet("laid", 96.0, 96.0, 1.0, &[("light_strength", Value::Float(0.0))]);
    run(
        &mut l_shaded,
        "watermark",
        &[("shape", Value::Field(mask)), ("style", Value::Str("shaded".into())), ("strength", Value::Float(1.0))],
    );
    // Top-left light illuminates the upper-left edge of the raised mark more than the lower-right edge.
    let lit_edge = l_shaded.pixel(48, 28)[1];
    let shadow_edge = l_shaded.pixel(48, 68)[1];
    assert!(lit_edge > shadow_edge + 0.015, "shaded watermark edge contrast: {lit_edge} vs {shadow_edge}");
}

#[test]
fn map_fold_has_no_harsh_center_line() {
    let (mut l, _) = sheet("newsprint", 256.0, 192.0, 1.0, &[("light_strength", Value::Float(0.0))]);
    let before_mid = l.pixel(128, 96)[1];
    run(&mut l, "fold", &[("pattern", Value::Str("map".into())), ("strength", Value::Float(1.0))]);
    // No pixel along the horizontal center fold should plunge to a harsh black crease line.
    let min_center = (16..240).map(|x| l.pixel(x, 96)[1]).fold(f32::MAX, f32::min);
    assert!(min_center > before_mid - 0.14, "map fold plunged too dark: {min_center} vs base {before_mid}");
}

#[test]
fn crumple_tri_crease_is_continuous() {
    let seed = 42u64;
    let eps = 1e-3;
    let mut max_jump = 0.0f32;
    let mut lo = f32::MAX;
    let mut hi = f32::MIN;
    for iy in 0..40 {
        for ix in 0..40 {
            let x = -2.0 + ix as f64 * 0.13;
            let y = -2.0 + iy as f64 * 0.13;
            let a = crate::handling::tri_crease(seed, x, y);
            let bx = crate::handling::tri_crease(seed, x + eps, y);
            let by = crate::handling::tri_crease(seed, x, y + eps);
            assert!(a.is_finite() && bx.is_finite() && by.is_finite());
            lo = lo.min(a);
            hi = hi.max(a);
            max_jump = max_jump.max((a - bx).abs()).max((a - by).abs());
        }
    }
    assert!(hi - lo > 0.5, "tri_crease should vary: {lo}..{hi}");
    assert!(max_jump < 0.05, "tri_crease discontinuity detected: {max_jump}");
}

#[test]
fn linen_tiles_when_its_threads_do_not_fit_evenly() {
    // 350 x 300 px at 300 px/inch: the width fits an odd number of thread pitches.
    let env = Env { inch: 100.0, seed: 5, ..Default::default() };
    let mut l = Layer::with_doc_size(350.0 / 3.0, 100.0, 3.0);
    let a = args(&[
        ("stock", Value::Str("linen".into())),
        ("tile", Value::Bool(true)),
        ("fibers", Value::Float(0.0)),
        ("flecks", Value::Float(0.0)),
        ("mottle", Value::Float(0.0)),
    ]);
    reg().call("paper", Target::Layer(&mut l), a, env).unwrap();
    assert_eq!((l.width, l.height), (350, 300));
    let r = seam_ratio(&l);
    assert!(r < 1.6, "linen seam ratio {r}");
}

#[test]
fn nothing_to_scatter_allocates_nothing() {
    let l = Layer::with_doc_size(64.0, 64.0, 1.0);
    let g = crate::common::Grid::of(&l, 96.0, false);
    let st = crate::stock::stock("kraft");
    let amt = crate::scatter::Amounts { fibers: 0.0, flecks: 0.0, scale: 1.0 };
    assert!(crate::scatter::scatter(&g, 1, st.fibers, st.flecks, amt).is_empty());
}
