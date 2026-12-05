//! Times Gaussian blur of a 2048 x 2048 layer: `cargo run --release --example blur_timing`.

use doodla_core::{Layer, blur, rng};
use std::time::Instant;

fn main() {
    let mut base = Layer::new(2048, 2048, 1.0);
    let mut r = rng::rng(1, 0);
    base.data.iter_mut().for_each(|v| *v = r.f32());
    for sigma in [2.0f32, 8.0, 20.0, 60.0] {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let mut l = base.clone();
            let t = Instant::now();
            blur::gaussian_layer(&mut l, sigma, sigma, blur::Edge::Transparent, true);
            best = best.min(t.elapsed().as_secs_f64() * 1000.0);
        }
        println!("gaussian 2048x2048 sigma {sigma:>4}: {best:6.1} ms (linear light)");
    }
}
