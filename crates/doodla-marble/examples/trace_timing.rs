//! Times the bath trace: scalar against batches of lanes, portable and wide.
//! `cargo run --release -p doodla-marble --example trace_timing`

use doodla_core::Color;
use doodla_marble::bath::{Bath, Wide};
use std::time::Instant;

fn main() {
    let mut b = Bath::new(vec![(Color::BLACK, 1.0), (Color::WHITE, 1.0)], None, 1, 100.0);
    let mut r = doodla_core::rng::rng(3, 0);
    for i in 0..3000 {
        b.drop(r.f32() * 1000.0, r.f32() * 1000.0, 8.0, (i % 2) as u16, 0.0);
    }
    let n = 1 << 14;
    let pts: Vec<[f32; 2]> = (0..n).map(|i| [(i % 128) as f32 * 7.8, (i / 128) as f32 * 7.8]).collect();
    let t = Instant::now();
    let mut acc = 0u64;
    for p in &pts {
        acc += b.trace(p[0], p[1]).step as u64;
    }
    report("scalar", t, n, b.steps.len(), acc);
    for wide in [Wide::off(), Wide::detect()] {
        let t = Instant::now();
        let mut acc = 0u64;
        for c in pts.chunks_exact(8) {
            let h = b.trace_lanes::<8>(std::array::from_fn(|l| c[l][0]), std::array::from_fn(|l| c[l][1]), wide);
            acc += h.iter().map(|h| h.step as u64).sum::<u64>();
        }
        report(&format!("lanes 8 {wide:?}"), t, n, b.steps.len(), acc);
        let t = Instant::now();
        let mut acc = 0u64;
        for c in pts.chunks_exact(64) {
            let h = b.trace_lanes::<64>(std::array::from_fn(|l| c[l][0]), std::array::from_fn(|l| c[l][1]), wide);
            acc += h.iter().map(|h| h.step as u64).sum::<u64>();
        }
        report(&format!("lanes 64 {wide:?}"), t, n, b.steps.len(), acc);
    }
}

fn report(name: &str, t: Instant, n: usize, steps: usize, acc: u64) {
    let s = t.elapsed().as_secs_f64();
    println!("{name:22} {:8.2} ms  {:6.2} ns per point-step  (check {acc})", s * 1e3, s * 1e9 / (n * steps) as f64);
}
