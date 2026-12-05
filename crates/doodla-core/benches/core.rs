//! Benchmarks for `doodla-core` kernels at 1024 x 1024 and 2048 x 2048.
//!
//! Run with:
//!   cargo bench -p doodla-core --bench core
//!   cargo bench -p doodla-core --bench core -- --write   # writes bench/core.json
//!   cargo bench -p doodla-core --bench core -- <filter>  # substring filter

use doodla_core::blend::{self, BlendMode, Composite};
use doodla_core::blur::{self, Edge};
use doodla_core::color::{self, Color};
use doodla_core::image::{self, JpegOptions, PngOptions};
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::normals;
use doodla_core::par;
use doodla_core::resample;
use doodla_core::{Field, Layer, Rect};
use std::collections::BTreeMap;
use std::time::{Duration, Instant};

const SIZES: [usize; 2] = [1024, 2048];

struct BenchEntry {
    name: String,
    kind: &'static str,
    target_ms: f64,
    ms: BTreeMap<usize, f64>,
}

fn time_best<T>(runs: usize, mut prepare: impl FnMut() -> T, mut f: impl FnMut(T)) -> f64 {
    // Warm-up run.
    let w = prepare();
    f(w);
    let mut best = Duration::MAX;
    let start = Instant::now();
    for i in 0..runs {
        let arg = prepare();
        let t0 = Instant::now();
        f(arg);
        let dt = t0.elapsed();
        if dt < best {
            best = dt;
        }
        if i >= 1 && start.elapsed() > Duration::from_secs(3) {
            break;
        }
    }
    (best.as_secs_f64() * 1000.0 * 100.0).round() / 100.0
}

fn make_layer(w: usize, h: usize, semi_alpha: bool) -> Layer {
    let mut l = Layer::new(w, h, 1.0);
    par::rows_mut(&mut l.data, w * 4, |y, row| {
        let fy = y as f32 / h as f32;
        for x in 0..w {
            let fx = x as f32 / w as f32;
            let a = if semi_alpha && ((x + y) & 3) != 0 { 0.35 + 0.55 * fx } else { 1.0 };
            let r = (0.1 + 0.8 * fx) * a;
            let g = (0.15 + 0.7 * fy) * a;
            let b = (0.2 + 0.6 * ((fx * 7.0).sin() * 0.5 + 0.5)) * a;
            row[x * 4] = r;
            row[x * 4 + 1] = g;
            row[x * 4 + 2] = b;
            row[x * 4 + 3] = a;
        }
    });
    l
}

fn make_field(w: usize, h: usize) -> Field {
    let mut f = Field::new(w, h, Rect::new(0.0, 0.0, w as f64, h as f64));
    par::rows_mut(&mut f.data, w, |y, row| {
        let fy = y as f32 / h as f32;
        for (x, v) in row.iter_mut().enumerate() {
            let fx = x as f32 / w as f32;
            *v = (0.5 + 0.4 * (fx * 13.0).sin() * (fy * 11.0).cos()).clamp(0.0, 1.0);
        }
    });
    f
}

fn bench_noise_grid(w: usize, h: usize, f: impl Fn(f64, f64) -> f32 + Sync + Send) -> Field {
    let mut out = Field::new(w, h, Rect::new(0.0, 0.0, w as f64, h as f64));
    let inv = 1.0 / 64.0;
    par::rows_mut(&mut out.data, w, |y, row| {
        let py = (y as f64 + 0.5) * inv;
        for (x, v) in row.iter_mut().enumerate() {
            *v = f((x as f64 + 0.5) * inv, py);
        }
    });
    out
}

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let write_json = args.iter().any(|a| a == "--write");
    let filter: Option<&str> = args.iter().find(|a| !a.starts_with("--")).map(String::as_str);

    let mut entries: Vec<BenchEntry> = Vec::new();
    let mut add = |name: &str, kind: &'static str, target_ms: f64, f: &mut dyn FnMut(usize) -> f64| {
        if let Some(flt) = filter {
            if !name.contains(flt) {
                return;
            }
        }
        let mut ms = BTreeMap::new();
        for &sz in &SIZES {
            ms.insert(sz, f(sz));
        }
        entries.push(BenchEntry { name: name.to_string(), kind, target_ms, ms });
    };

    // Pre-build reusable inputs per size.
    let opaque: BTreeMap<usize, Layer> = SIZES.iter().map(|&s| (s, make_layer(s, s, false))).collect();
    let mixed: BTreeMap<usize, Layer> = SIZES.iter().map(|&s| (s, make_layer(s, s, true))).collect();
    let src_layer: BTreeMap<usize, Layer> = SIZES.iter().map(|&s| (s, make_layer(s, s, true))).collect();
    let fields: BTreeMap<usize, Field> = SIZES.iter().map(|&s| (s, make_field(s, s))).collect();
    let half_layers: BTreeMap<usize, Layer> = SIZES.iter().map(|&s| (s, make_layer(s / 2, s / 2, true))).collect();

    // 1. sRGB <-> linear
    add("srgb_to_linear_opaque", "kernel", 5.0, &mut |sz| {
        let base = &opaque[&sz];
        time_best(
            7,
            || base.data.clone(),
            |mut d| {
                color::to_linear_premul(&mut d);
                std::hint::black_box(d);
            },
        )
    });
    add("srgb_to_linear_mixed", "kernel", 5.0, &mut |sz| {
        let base = &mixed[&sz];
        time_best(
            7,
            || base.data.clone(),
            |mut d| {
                color::to_linear_premul(&mut d);
                std::hint::black_box(d);
            },
        )
    });
    add("linear_to_srgb_opaque", "kernel", 5.0, &mut |sz| {
        let mut base = opaque[&sz].data.clone();
        color::to_linear_premul(&mut base);
        time_best(
            7,
            || base.clone(),
            |mut d| {
                color::to_srgb_premul(&mut d);
                std::hint::black_box(d);
            },
        )
    });
    add("linear_to_srgb_mixed", "kernel", 5.0, &mut |sz| {
        let mut base = mixed[&sz].data.clone();
        color::to_linear_premul(&mut base);
        time_best(
            7,
            || base.clone(),
            |mut d| {
                color::to_srgb_premul(&mut d);
                std::hint::black_box(d);
            },
        )
    });

    // 2. Blend modes & compositing
    for &(bname, mode) in &BlendMode::ALL {
        let label = format!("composite_{bname}");
        add(&label, "kernel", 10.0, &mut |sz| {
            let base = &mixed[&sz];
            let src = &src_layer[&sz];
            let opts = Composite { mode, opacity: 1.0, offset: (0, 0), mask: None };
            time_best(
                5,
                || base.clone(),
                |mut dst| {
                    blend::composite(&mut dst, src, &opts);
                    std::hint::black_box(dst);
                },
            )
        });
    }
    add("composite_offset_opacity_mask", "kernel", 10.0, &mut |sz| {
        let base = &mixed[&sz];
        let src = &src_layer[&sz];
        let mask = &fields[&sz];
        let opts = Composite { mode: BlendMode::Normal, opacity: 0.7, offset: (13, -7), mask: Some(mask) };
        time_best(
            5,
            || base.clone(),
            |mut dst| {
                blend::composite(&mut dst, src, &opts);
                std::hint::black_box(dst);
            },
        )
    });

    // 3. Gaussian blur (small and large radii)
    for &(label, sigma) in
        &[("gaussian_r2", 2.0f32), ("gaussian_r6", 6.0f32), ("gaussian_r20", 20.0f32), ("gaussian_r60", 60.0f32)]
    {
        add(label, "kernel", 15.0, &mut |sz| {
            let base = &opaque[&sz];
            time_best(
                5,
                || base.clone(),
                |mut l| {
                    blur::gaussian_layer(&mut l, sigma, sigma, Edge::Extend, true);
                    std::hint::black_box(l);
                },
            )
        });
    }
    add("gaussian_field_r4", "kernel", 10.0, &mut |sz| {
        let base = &fields[&sz];
        time_best(
            5,
            || base.clone(),
            |mut f| {
                blur::gaussian_field(&mut f, 4.0, 4.0, Edge::Extend);
                std::hint::black_box(f);
            },
        )
    });

    // 4. Box blur
    add("box_blur_r8_p3", "kernel", 15.0, &mut |sz| {
        let base = &opaque[&sz];
        time_best(
            5,
            || base.clone(),
            |mut l| {
                blur::box_layer(&mut l, 8.0, 8.0, 3, Edge::Extend, true);
                std::hint::black_box(l);
            },
        )
    });
    add("box_blur_r25_p1", "kernel", 10.0, &mut |sz| {
        let base = &opaque[&sz];
        time_best(
            5,
            || base.clone(),
            |mut l| {
                blur::box_layer(&mut l, 25.0, 25.0, 1, Edge::Extend, false);
                std::hint::black_box(l);
            },
        )
    });

    // 5. Resampling up and down
    add("resample_down_2x", "kernel", 15.0, &mut |sz| {
        let base = &mixed[&sz];
        time_best(
            5,
            || (),
            |_| {
                std::hint::black_box(resample::resample_layer(base, sz / 2, sz / 2, true));
            },
        )
    });
    add("resample_up_2x", "kernel", 15.0, &mut |sz| {
        let base = &half_layers[&sz];
        time_best(
            5,
            || (),
            |_| {
                std::hint::black_box(resample::resample_layer(base, sz, sz, true));
            },
        )
    });

    // 6. Noise and fBm
    let noise = Noise::new(7);
    let tiled_noise = Noise::tiled(7, 16, 16, 0);
    for &(label, kind) in &[
        ("noise_value2", NoiseKind::Value),
        ("noise_gradient2", NoiseKind::Gradient),
        ("noise_simplex2", NoiseKind::Simplex),
        ("noise_cellular2", NoiseKind::Cellular),
    ] {
        add(label, "kernel", 15.0, &mut |sz| {
            time_best(
                5,
                || (),
                |_| {
                    std::hint::black_box(bench_noise_grid(sz, sz, |x, y| noise.sample2(kind, x, y)));
                },
            )
        });
    }
    add("noise_simplex2_tiled", "kernel", 15.0, &mut |sz| {
        time_best(
            5,
            || (),
            |_| {
                std::hint::black_box(bench_noise_grid(sz, sz, |x, y| tiled_noise.simplex2(x, y)));
            },
        )
    });
    add("noise_fbm2_gradient_5", "kernel", 30.0, &mut |sz| {
        time_best(
            5,
            || (),
            |_| {
                std::hint::black_box(bench_noise_grid(sz, sz, |x, y| noise.fbm2(NoiseKind::Gradient, x, y, 5.0, 0.5)));
            },
        )
    });
    add("noise_fbm2_simplex_5", "kernel", 30.0, &mut |sz| {
        time_best(
            5,
            || (),
            |_| {
                std::hint::black_box(bench_noise_grid(sz, sz, |x, y| noise.fbm2(NoiseKind::Simplex, x, y, 5.0, 0.5)));
            },
        )
    });

    // 7. Normals from height
    add("normals_from_height", "kernel", 10.0, &mut |sz| {
        let f = &fields[&sz];
        time_best(
            7,
            || (),
            |_| {
                std::hint::black_box(normals::normals_from_height(f, 10.0));
            },
        )
    });

    // 8. PNG & JPEG encode/decode
    let png8_bytes: BTreeMap<usize, Vec<u8>> = SIZES
        .iter()
        .map(|&s| (s, image::encode_png(&mixed[&s], PngOptions { bits: 8, dither: true, dpi: None }).unwrap()))
        .collect();
    let png16_bytes: BTreeMap<usize, Vec<u8>> = SIZES
        .iter()
        .map(|&s| (s, image::encode_png(&mixed[&s], PngOptions { bits: 16, dither: false, dpi: None }).unwrap()))
        .collect();
    let jpg_bytes: BTreeMap<usize, Vec<u8>> =
        SIZES.iter().map(|&s| (s, image::encode_jpeg(&opaque[&s], JpegOptions::default()).unwrap())).collect();

    add("png_encode_8_dither", "codec", 80.0, &mut |sz| {
        let base = &mixed[&sz];
        time_best(
            3,
            || (),
            |_| {
                std::hint::black_box(image::encode_png(base, PngOptions { bits: 8, dither: true, dpi: None }).unwrap());
            },
        )
    });
    add("png_encode_8_nodither", "codec", 80.0, &mut |sz| {
        let base = &mixed[&sz];
        time_best(
            3,
            || (),
            |_| {
                std::hint::black_box(
                    image::encode_png(base, PngOptions { bits: 8, dither: false, dpi: None }).unwrap(),
                );
            },
        )
    });
    add("png_encode_16", "codec", 120.0, &mut |sz| {
        let base = &mixed[&sz];
        time_best(
            3,
            || (),
            |_| {
                std::hint::black_box(
                    image::encode_png(base, PngOptions { bits: 16, dither: false, dpi: None }).unwrap(),
                );
            },
        )
    });
    add("png_decode_8", "codec", 40.0, &mut |sz| {
        let bytes = &png8_bytes[&sz];
        time_best(
            5,
            || (),
            |_| {
                std::hint::black_box(image::decode_png(bytes, 1.0).unwrap());
            },
        )
    });
    add("png_decode_16", "codec", 60.0, &mut |sz| {
        let bytes = &png16_bytes[&sz];
        time_best(
            5,
            || (),
            |_| {
                std::hint::black_box(image::decode_png(bytes, 1.0).unwrap());
            },
        )
    });
    add("jpeg_encode_92", "codec", 40.0, &mut |sz| {
        let base = &opaque[&sz];
        time_best(
            5,
            || (),
            |_| {
                std::hint::black_box(
                    image::encode_jpeg(
                        base,
                        JpegOptions { quality: 92, background: Color::WHITE, dither: true, dpi: None },
                    )
                    .unwrap(),
                );
            },
        )
    });
    add("jpeg_encode_80", "codec", 40.0, &mut |sz| {
        let base = &opaque[&sz];
        time_best(
            5,
            || (),
            |_| {
                std::hint::black_box(
                    image::encode_jpeg(
                        base,
                        JpegOptions { quality: 80, background: Color::WHITE, dither: true, dpi: None },
                    )
                    .unwrap(),
                );
            },
        )
    });
    add("jpeg_decode", "codec", 30.0, &mut |sz| {
        let bytes = &jpg_bytes[&sz];
        time_best(
            5,
            || (),
            |_| {
                std::hint::black_box(image::decode_jpeg(bytes, 1.0).unwrap());
            },
        )
    });

    // Print table.
    let threads = std::env::var("RAYON_NUM_THREADS")
        .ok()
        .and_then(|s| s.parse::<usize>().ok())
        .or_else(|| std::thread::available_parallelism().ok().map(|n| n.get()))
        .unwrap_or(1);
    println!("\ncore  ({threads} threads)");
    println!("{:<32} {:<8} {:>9} {:>9} {:>7}", "kernel", "kind", "1024 ms", "2048 ms", "target");
    println!("{:-<32} {:-<8} {:->9} {:->9} {:->7}", "", "", "", "", "");
    for e in &entries {
        println!(
            "{:<32} {:<8} {:>9.2} {:>9.2} {:>7.0}",
            e.name,
            e.kind,
            e.ms.get(&1024).copied().unwrap_or(0.0),
            e.ms.get(&2048).copied().unwrap_or(0.0),
            e.target_ms
        );
    }

    if write_json && filter.is_none() {
        let mut json = String::new();
        json.push_str("{\n  \"family\": \"core\",\n  \"ops\": {\n");
        for (i, e) in entries.iter().enumerate() {
            let comma = if i + 1 < entries.len() { "," } else { "" };
            json.push_str(&format!(
                "    \"{}\": {{\n      \"kind\": \"{}\",\n      \"ms\": {{\n        \"1024\": {:.2},\n        \"2048\": {:.2}\n      }},\n      \"target_ms\": {:.1}\n    }}{}\n",
                e.name,
                e.kind,
                e.ms[&1024],
                e.ms[&2048],
                e.target_ms,
                comma
            ));
        }
        json.push_str(&format!(
            "  }},\n  \"programs\": {{}},\n  \"sizes\": [\n    1024,\n    2048\n  ],\n  \"threads\": {threads}\n}}\n"
        ));
        let path = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../bench/core.json");
        if let Some(parent) = path.parent() {
            let _ = std::fs::create_dir_all(parent);
        }
        std::fs::write(&path, json).expect("write bench/core.json");
        println!("\nwrote bench/core.json");
    }
}
