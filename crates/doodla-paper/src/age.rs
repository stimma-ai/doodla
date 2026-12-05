//! Age: yellowing toward the edges, foxing, water stains with tide lines, sun fade.

use crate::common::{Grid, Nz, smoothstep, sub_seed};
use crate::handling::sheet_box;
use doodla_core::blur::{Edge, gaussian_field};
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::noise::NoiseKind;
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::rng::{Rng, hash2, unit_f32};
use doodla_core::{Field, par};

/// The `age` op.
pub const AGE: OpSpec = OpSpec {
    name: "age",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Ages the sheet and everything on it: yellowing that deepens toward the edges, foxing (small \
          rust-brown spots in clusters), water stains with dark tide lines, and sun fade that bleaches color \
          on one side. Restrained by default; each part has its own strength.",
    params: &[
        ParamSpec::float("strength", 0.5).range(0.0, 3.0).sweep(0.0, 1.5).doc("Overall age, scaling every part."),
        ParamSpec::float("yellowing", 1.0).range(0.0, 4.0).sweep(0.0, 2.0).doc("Yellowing, strongest at the edges."),
        ParamSpec::float("foxing", 1.0).range(0.0, 6.0).sweep(0.0, 3.0).doc("Rust-brown spots."),
        ParamSpec::float("stains", 1.0).range(0.0, 6.0).sweep(0.0, 3.0).doc("Water stains with tide lines."),
        ParamSpec::float("fade", 1.0).range(0.0, 4.0).sweep(0.0, 2.0).doc("Sun fade of colors and ink."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: age_op,
};

struct Stain {
    c: (f64, f64),
    r: f64,
    max_d2: f64,
    strength: f32,
    ring2: f64,
}

#[derive(Clone, Copy)]
struct FoxSpot {
    px: f64,
    py: f64,
    inv_rad: f64,
    max_d2: f64,
    core_amp: f32,
}

fn age_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let amount = p.f("strength") as f32;
    let yellowing = p.f("yellowing") as f32 * amount;
    let foxing = p.f("foxing") as f32 * amount;
    let stains_k = p.f("stains") as f32 * amount;
    let fade = p.f("fade") as f32 * amount;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    if yellowing <= 0.0 && foxing <= 0.0 && stains_k <= 0.0 && fade <= 0.0 {
        return Ok(Value::None);
    }
    let g = Grid::of(layer, inch, false);
    let b = sheet_box(layer, &g);
    let w = g.w;
    let gr = NoiseKind::Gradient;

    // Edge nearness from the blurred alpha: the edges of the sheet age first.
    let near = if yellowing > 0.0 {
        let mut f = Field::from_alpha(layer);
        let sigma = (0.45 * g.ppi) as f32;
        gaussian_field(&mut f, sigma, sigma, Edge::Transparent);
        Some(f)
    } else {
        None
    };
    let blotch = Nz::new(&g, seed, 100, gr, 1.2, 1.2, 4.0, 0.55);
    let cluster = Nz::new(&g, seed, 101, gr, 1.0, 1.0, 3.0, 0.5);
    let wobble = Nz::new(&g, seed, 102, gr, 0.45, 0.45, 4.0, 0.55);

    // Water stains: a few blobs placed on the sheet, each with a tide line.
    let mut r = Rng::new(sub_seed(seed, 103), 0);
    let n_stains = (stains_k * 1.2 + r.f32() * 0.9).floor().max(0.0) as usize;
    let (bw, bh) = (b[2] - b[0], b[3] - b[1]);
    let stains: Vec<Stain> = (0..n_stains)
        .map(|_| {
            let rad = bw.min(bh) * (0.1 + 0.15 * r.f64());
            Stain {
                c: (b[0] + bw * (0.1 + 0.8 * r.f64()), b[1] + bh * (0.1 + 0.8 * r.f64())),
                r: rad,
                max_d2: (rad * 1.6).powi(2),
                strength: (0.6 + 0.4 * r.f32()) * stains_k.min(2.5),
                ring2: if r.f32() < 0.6 { 0.75 + 0.15 * r.f64() } else { 0.0 },
            }
        })
        .collect();

    // Sun fade: one side of the sheet got the light.
    let fang = r.f64() * std::f64::consts::TAU;
    let (fx, fy) = (fang.cos(), fang.sin());
    let fox_seed = sub_seed(seed, 104);
    let fox_cell = 0.22;
    let inv_fox_cell = 1.0 / fox_cell;

    // Precompute active foxing spots on the coarse cell grid once (thousands of cells
    // instead of 9 cluster-FBM evaluations per pixel).
    let (wi, hi) = g.size_in();
    let fox_ci0 = (g.ox * inv_fox_cell).floor() as i64 - 1;
    let fox_cj0 = (g.oy * inv_fox_cell).floor() as i64 - 1;
    let fox_ci1 = ((g.ox + wi) * inv_fox_cell).floor() as i64 + 1;
    let fox_cj1 = ((g.oy + hi) * inv_fox_cell).floor() as i64 + 1;
    let fox_nx = (fox_ci1 - fox_ci0 + 1).max(0) as usize;
    let fox_ny = (fox_cj1 - fox_cj0 + 1).max(0) as usize;
    let fox_grid: Vec<Option<FoxSpot>> = if foxing > 0.0 {
        let mut grid = vec![None; fox_nx * fox_ny];
        for gj in 0..fox_ny {
            let cj = fox_cj0 + gj as i64;
            let sy = (cj as f64 + 0.5) * fox_cell;
            for gi in 0..fox_nx {
                let ci = fox_ci0 + gi as i64;
                let hh = hash2(fox_seed, ci, cj);
                let sx = (ci as f64 + 0.5) * fox_cell;
                let dens = smoothstep(0.1, 0.6, cluster.at(sx, sy)) * foxing * 0.7;
                if unit_f32(hh) > dens {
                    continue;
                }
                let px = ci as f64 + unit_f32(hh.rotate_left(13)) as f64;
                let py = cj as f64 + unit_f32(hh.rotate_left(29)) as f64;
                let rad = (0.008 + 0.035 * unit_f32(hh.rotate_left(41)).powi(3) as f64) * inv_fox_cell;
                grid[gj * fox_nx + gi] = Some(FoxSpot {
                    px,
                    py,
                    inv_rad: 1.0 / rad,
                    max_d2: (4.8 * rad).powi(2),
                    core_amp: 0.45 + 0.4 * unit_f32(hh.rotate_left(53)),
                });
            }
        }
        grid
    } else {
        Vec::new()
    };

    let yellow = [1.0f32, 0.83, 0.56];
    let stain_col = [0.84f32, 0.72, 0.55];
    let fox_col = [0.74f32, 0.55, 0.38];
    let nd = near.as_ref().map(|f| f.data.as_slice());

    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let pxl = &mut row[x * 4..x * 4 + 4];
            let a = pxl[3];
            if a <= 0.0 {
                continue;
            }
            let (u, v) = g.at(x, y);
            let mut k = [1f32; 3];
            // Yellowing.
            if let Some(nd) = nd {
                let edge = 1.0 - smoothstep(0.45, 0.97, nd[y * w + x]);
                let bl = 0.75 + 0.5 * blotch.at(u, v);
                let ky = (yellowing * (0.14 + 0.55 * edge * bl) * bl).clamp(0.0, 0.9);
                for c in 0..3 {
                    k[c] *= 1.0 + (yellow[c] - 1.0) * ky;
                }
            }
            // Foxing: spots in clusters, each a dark core in a faint halo.
            if !fox_grid.is_empty() {
                let (cu, cv) = (u * inv_fox_cell, v * inv_fox_cell);
                let gi = (cu.floor() as i64 - fox_ci0) as usize;
                let gj = (cv.floor() as i64 - fox_cj0) as usize;
                let mut spot = 0f32;
                let mut wob_cached: Option<f64> = None;
                for dj in 0..3usize {
                    let row_off = (gj + dj - 1) * fox_nx;
                    for di in 0..3usize {
                        let Some(fs) = fox_grid[row_off + gi + di - 1] else {
                            continue;
                        };
                        let dx = cu - fs.px;
                        let dy = cv - fs.py;
                        let d2 = dx * dx + dy * dy;
                        if d2 >= fs.max_d2 {
                            continue;
                        }
                        let wob = *wob_cached.get_or_insert_with(|| 1.0 + 0.3 * wobble.at(u * 3.0, v * 3.0) as f64);
                        let d = (d2.sqrt() * fs.inv_rad * wob) as f32;
                        if d < 3.0 {
                            let core = 1.0 - smoothstep(0.6, 1.0, d);
                            let halo = (1.0 - smoothstep(1.0, 3.0, d)) * 0.25;
                            spot = spot.max(core * fs.core_amp + halo);
                        }
                    }
                }
                if spot > 0.0 {
                    let sp = spot.min(1.0);
                    for c in 0..3 {
                        k[c] *= 1.0 + (fox_col[c] - 1.0) * sp;
                    }
                }
            }
            // Water stains.
            for s in &stains {
                let dx = u - s.c.0;
                let dy = v - s.c.1;
                let d2 = dx * dx + dy * dy;
                if d2 > s.max_d2 {
                    continue;
                }
                let d = d2.sqrt();
                let dd = d / s.r + 0.22 * wobble.at(u + s.c.0, v + s.c.1) as f64;
                let sd = (dd - 1.0) * s.r;
                let inside = (1.0 - smoothstep(-0.2, 0.0, sd as f32)) * 0.22;
                let tide = if sd < 0.0 { (-(sd / 0.025).powi(2)).exp() } else { (-(sd / 0.004).powi(2)).exp() } as f32;
                let mut t = inside + tide * 0.75;
                if s.ring2 > 0.0 {
                    let sd2 = (dd - s.ring2) * s.r;
                    t += if sd2 < 0.0 { (-(sd2 / 0.02).powi(2)).exp() } else { (-(sd2 / 0.004).powi(2)).exp() } as f32
                        * 0.35;
                }
                let t = (t * s.strength * 0.5).min(0.9);
                for c in 0..3 {
                    k[c] *= 1.0 + (stain_col[c] - 1.0) * t;
                }
            }
            // Color in linear light.
            let inv = 1.0 / a;
            let mut c = [0f32; 3];
            for ch in 0..3 {
                c[ch] = srgb_to_linear_fast((pxl[ch] * inv).max(0.0)) * k[ch];
            }
            if fade > 0.0 {
                let t = ((u - b[0] - bw * 0.5) * fx + (v - b[1] - bh * 0.5) * fy) / (bw.max(bh) * 0.5);
                let f = (fade * (0.25 + 0.5 * smoothstep(-0.6, 1.0, t as f32))).min(1.0);
                let lum = 0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2];
                for ch in &mut c {
                    *ch += (lum - *ch) * f * 0.55;
                    *ch += (1.0 - *ch) * f * 0.06;
                }
            }
            for ch in 0..3 {
                pxl[ch] = linear_to_srgb_fast(c[ch].max(0.0)) * a;
            }
        }
    });
    Ok(Value::None)
}
