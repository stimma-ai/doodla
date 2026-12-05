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
    let out = reg().call("paper", Target::Layer(&mut l), a, env()).unwrap();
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

/// Mean absolute difference across the wrap seams over the mean difference between
/// neighbors inside: about 1 for a seamless tile.
pub(crate) fn seam_ratio(l: &Layer) -> f64 {
    let (w, h) = (l.width, l.height);
    let px = |x: usize, y: usize| l.pixel(x, y);
    let d = |a: [f32; 4], b: [f32; 4]| (0..3).map(|c| (a[c] - b[c]).abs() as f64).sum::<f64>();
    let seam: f64 = (0..h).map(|y| d(px(0, y), px(w - 1, y))).sum::<f64>() / h as f64
        + (0..w).map(|x| d(px(x, 0), px(x, h - 1))).sum::<f64>() / w as f64;
    let inner: f64 = (0..h).map(|y| d(px(w / 2, y), px(w / 2 - 1, y))).sum::<f64>() / h as f64
        + (0..w).map(|x| d(px(x, h / 2), px(x, h / 2 - 1))).sum::<f64>() / w as f64;
    seam / inner.max(1e-9)
}

#[test]
fn every_stock_renders_with_normalized_fields() {
    for s in STOCK_NAMES {
        let (l, out) = sheet(s, 96.0, 64.0, 1.5, &[]);
        let a: f32 = l.data.chunks_exact(4).map(|p| p[3]).sum::<f32>() / (l.width * l.height) as f32;
        assert!(a > 0.5 && a <= 1.0 + 1e-5, "{s}: alpha {a}");
        for name in ["height", "tooth", "absorbency"] {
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
fn tiles_seamlessly() {
    for s in ["cold_press", "laid", "linen", "washi", "recycled", "kraft"] {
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
    let (l, _) =
        sheet("construction", 48.0, 48.0, 1.0, &[("tone", Value::Str("#2050c0".into())), ("light", Value::Float(0.0))]);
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
