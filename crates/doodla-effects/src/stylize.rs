//! Stylize: filters that turn an image into a deliberate look — dithered, tiled,
//! painted, drawn, or broadcast through old equipment.

use crate::sdf::cover;
use crate::util::{doc_to_px, linear_rgb, luma, smoothstep, unpremul};
use crate::warp::{Edges, Sampler};
use doodla_core::blur::{self, Edge};
use doodla_core::color::{self, Oklab, linear_to_oklab, linear_to_srgb, oklab_to_linear, srgb_to_linear};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Registry, Value};
use doodla_core::resample::resample_layer;
use doodla_core::{Color, Layer, Result, par, rng};
use std::sync::OnceLock;

/// Adds the stylize ops.
pub fn register(reg: &mut Registry) {
    for op in [
        DITHER,
        PIXELATE,
        MOSAIC,
        CRYSTALLIZE,
        FIND_EDGES,
        GRAY_EMBOSS,
        OIL_PAINT,
        CARTOON,
        POINTILLIZE,
        SOLARIZE,
        GLITCH,
        CRT,
        VHS,
    ] {
        reg.add(op);
    }
}

const SEED: ParamSpec = ParamSpec::seed("seed").doc("Random seed; defaults to the program seed.");

// ---------------------------------------------------------------------------
// Threshold maps

/// An 8 x 8 ordered (Bayer) threshold in `[0, 1)`.
fn bayer8(x: usize, y: usize) -> f32 {
    // Interleave the bits of (x xor y) and y, most significant last.
    let (xy, yy) = ((x ^ y) as u32 & 7, y as u32 & 7);
    let mut v = 0u32;
    for i in 0..3 {
        v |= ((xy >> i) & 1) << (2 * (2 - i) + 1);
        v |= ((yy >> i) & 1) << (2 * (2 - i));
    }
    (v as f32 + 0.5) / 64.0
}

const BN: usize = 64;

/// A 64 x 64 blue-noise threshold map in `[0, 1)` (void and cluster), made once.
// TODO(consolidate): core has a private blue-noise map for PNG export; share one.
fn blue_noise() -> &'static [f32] {
    static MAP: OnceLock<Vec<f32>> = OnceLock::new();
    MAP.get_or_init(|| {
        let n = BN * BN;
        // Toroidal Gaussian energy kernel.
        let sigma2 = 2.0 * 1.5f32 * 1.5;
        let mut k = vec![0.0f32; n];
        for y in 0..BN {
            for x in 0..BN {
                let dx = x.min(BN - x) as f32;
                let dy = y.min(BN - y) as f32;
                k[y * BN + x] = (-(dx * dx + dy * dy) / sigma2).exp();
            }
        }
        let mut on = vec![false; n];
        let mut energy = vec![0.0f32; n];
        let toggle = |on: &mut Vec<bool>, energy: &mut Vec<f32>, i: usize, add: bool| {
            on[i] = add;
            let (ix, iy) = (i % BN, i / BN);
            let s = if add { 1.0 } else { -1.0 };
            for y in 0..BN {
                for x in 0..BN {
                    let dx = (x + BN - ix) % BN;
                    let dy = (y + BN - iy) % BN;
                    energy[y * BN + x] += s * k[dy * BN + dx];
                }
            }
        };
        let argmax = |on: &[bool], energy: &[f32], want: bool| -> usize {
            let mut best = (f32::NEG_INFINITY, 0);
            for i in 0..n {
                if on[i] == want && energy[i] > best.0 {
                    best = (energy[i], i);
                }
            }
            best.1
        };
        let argmin = |on: &[bool], energy: &[f32], want: bool| -> usize {
            let mut best = (f32::INFINITY, 0);
            for i in 0..n {
                if on[i] == want && energy[i] < best.0 {
                    best = (energy[i], i);
                }
            }
            best.1
        };
        // Initial pattern: a sparse random set, relaxed until stable.
        let mut r = rng::rng(0xb1e5, 1);
        let ones = n / 10;
        let mut placed = 0;
        while placed < ones {
            let i = r.below(n as u64) as usize;
            if !on[i] {
                toggle(&mut on, &mut energy, i, true);
                placed += 1;
            }
        }
        for _ in 0..n {
            let c = argmax(&on, &energy, true);
            toggle(&mut on, &mut energy, c, false);
            let v = argmin(&on, &energy, false);
            toggle(&mut on, &mut energy, v, true);
            if v == c {
                break;
            }
        }
        let mut rank = vec![0usize; n];
        let (init_on, init_e) = (on.clone(), energy.clone());
        // Ranks below the initial count: remove tightest clusters.
        for rnk in (0..ones).rev() {
            let c = argmax(&on, &energy, true);
            toggle(&mut on, &mut energy, c, false);
            rank[c] = rnk;
        }
        // Ranks above: fill the largest voids.
        on = init_on;
        energy = init_e;
        for (rnk, _) in (ones..n).enumerate() {
            let v = argmin(&on, &energy, false);
            toggle(&mut on, &mut energy, v, true);
            rank[v] = ones + rnk;
        }
        rank.iter().map(|&r| (r as f32 + 0.5) / n as f32).collect()
    })
}

// ---------------------------------------------------------------------------
// Dither

/// Dither to few levels or a palette.
pub const DITHER: OpSpec = OpSpec {
    name: "dither",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Reduces the image to a few levels per channel or to a palette, mixing them in a pattern so tones survive: ordered (crosshatched grid), blue_noise (even, grainless), or error diffusion (floyd_steinberg, or atkinson for crisp, high-contrast retro).",
    params: &[
        ParamSpec::choice("method", &["ordered", "blue_noise", "floyd_steinberg", "atkinson"], "blue_noise")
            .doc("How the levels are mixed."),
        ParamSpec::int("levels", 2)
            .range(2.0, 256.0)
            .sweep(2.0, 6.0)
            .doc("Levels per channel when there is no palette."),
        ParamSpec::new("palette", ParamKind::Any, DefaultValue::None).doc(
            "A list of colors to dither to (overrides levels), e.g. ['#0f380f', '#306230', '#8bac0f', '#9bbc0f'].",
        ),
        ParamSpec::bool("mono", false).doc("Convert to gray first."),
        ParamSpec::length("size", 0.0)
            .range(0.0, 1e6)
            .sweep(0.0, 8.0)
            .doc("Size of a dither dot in document units (0: one pixel); larger gives chunky retro pixels."),
        ParamSpec::bool("linear", true)
            .doc("Mix tones in linear light, so dithered grays match the original's brightness."),
    ],
    run: dither,
};

fn dither(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let method = p.s("method").to_string();
    let levels = p.i("levels") as usize;
    let palette = match p.get("palette") {
        Value::None => None,
        v => Some(crate::styles::color_list(v, "dither")?),
    };
    let mono = p.b("mono");
    let linear = p.b("linear");
    let cell = p.len("size") as f32;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let chunky = cell > 1.5;
    let mut work = if chunky {
        resample_layer(
            layer,
            (w as f32 / cell).round().max(1.0) as usize,
            (h as f32 / cell).round().max(1.0) as usize,
            true,
        )
    } else {
        layer.clone()
    };
    let (ww, wh) = (work.width, work.height);
    // Straight colors, in linear light when mixing there.
    let lin = |v: f32| if linear { srgb_to_linear(v.clamp(0.0, 1.0)) } else { v.clamp(0.0, 1.0) };
    let enc = |v: f32| if linear { linear_to_srgb(v) } else { v };
    let mut px: Vec<[f32; 3]> = work
        .data
        .chunks_exact(4)
        .map(|q| {
            let c = unpremul(q);
            let c = [lin(c[0]), lin(c[1]), lin(c[2])];
            if mono {
                let l = if linear { luma(c[0], c[1], c[2]) } else { 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] };
                [l, l, l]
            } else {
                c
            }
        })
        .collect();
    // The set of output colors, in the mixing space.
    let pal: Vec<[f32; 3]> = match &palette {
        Some(cs) => cs.iter().map(|c| [lin(c.r), lin(c.g), lin(c.b)]).collect(),
        None => Vec::new(),
    };
    let pal_lab: Vec<Oklab> = pal
        .iter()
        .map(|c| {
            if linear {
                linear_to_oklab(c[0], c[1], c[2])
            } else {
                linear_to_oklab(srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]))
            }
        })
        .collect();
    let nearest = |c: [f32; 3]| -> usize {
        let l = if linear {
            linear_to_oklab(c[0].max(0.0), c[1].max(0.0), c[2].max(0.0))
        } else {
            linear_to_oklab(srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2]))
        };
        let mut best = (f32::INFINITY, 0);
        for (i, q) in pal_lab.iter().enumerate() {
            let d = (l.l - q.l).powi(2) + (l.a - q.a).powi(2) + (l.b - q.b).powi(2);
            if d < best.0 {
                best = (d, i);
            }
        }
        best.1
    };
    // Level `k` of `levels`, evenly spaced in encoded values, in the mixing space.
    let lv = |k: usize| lin(k as f32 / (levels - 1) as f32);
    let quant = |v: f32, t: f32| -> f32 {
        // Pick between the two levels around v by threshold t on the mixing scale.
        let e = enc(v.clamp(0.0, 1.0));
        let k = ((e * (levels - 1) as f32).floor() as usize).min(levels - 2);
        let (lo, hi) = (lv(k), lv(k + 1));
        let f = if hi > lo { (v - lo) / (hi - lo) } else { 0.0 };
        if f > t { hi } else { lo }
    };
    let spread = if pal.len() > 1 {
        let mut s = 0.0;
        for (i, a) in pal.iter().enumerate() {
            let m = pal
                .iter()
                .enumerate()
                .filter(|(j, _)| *j != i)
                .map(|(_, b)| ((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2)).sqrt())
                .fold(f32::INFINITY, f32::min);
            s += m;
        }
        s / pal.len() as f32
    } else {
        0.0
    };
    match method.as_str() {
        "ordered" | "blue_noise" => {
            let bn = blue_noise();
            let ordered = method == "ordered";
            par::rows_mut(&mut px, ww, |y, row| {
                for (x, c) in row.iter_mut().enumerate() {
                    let t = |ch: usize| {
                        if ordered { bayer8(x, y) } else { bn[((y + ch * 23) % BN) * BN + (x + ch * 41) % BN] }
                    };
                    if pal.is_empty() {
                        let shared = mono || ordered;
                        for ch in 0..3 {
                            c[ch] = quant(c[ch], t(if shared { 0 } else { ch }));
                        }
                    } else {
                        let o = (t(0) - 0.5) * spread;
                        let k = nearest([c[0] + o, c[1] + o, c[2] + o]);
                        *c = pal[k];
                    }
                }
            });
        }
        _ => {
            // Error diffusion, serpentine. Sequential by nature.
            let atk = method == "atkinson";
            let taps: &[(isize, isize, f32)] = if atk {
                &[(1, 0, 0.125), (2, 0, 0.125), (-1, 1, 0.125), (0, 1, 0.125), (1, 1, 0.125), (0, 2, 0.125)]
            } else {
                &[(1, 0, 7.0 / 16.0), (-1, 1, 3.0 / 16.0), (0, 1, 5.0 / 16.0), (1, 1, 1.0 / 16.0)]
            };
            for y in 0..wh {
                let rev = y % 2 == 1;
                for xi in 0..ww {
                    let x = if rev { ww - 1 - xi } else { xi };
                    let i = y * ww + x;
                    let c = px[i];
                    let q = if pal.is_empty() {
                        [quant(c[0], 0.5), quant(c[1], 0.5), quant(c[2], 0.5)]
                    } else {
                        pal[nearest(c)]
                    };
                    let err = [c[0] - q[0], c[1] - q[1], c[2] - q[2]];
                    px[i] = q;
                    for &(dx, dy, wt) in taps {
                        let nx = if rev { x as isize - dx } else { x as isize + dx };
                        let ny = y as isize + dy;
                        if nx < 0 || nx >= ww as isize || ny >= wh as isize {
                            continue;
                        }
                        let j = ny as usize * ww + nx as usize;
                        for ch in 0..3 {
                            px[j][ch] = (px[j][ch] + err[ch] * wt).clamp(-0.5, 1.5);
                        }
                    }
                }
            }
        }
    }
    // Back to encoded values, snapped exactly onto the levels or the palette.
    let pal_enc: Vec<[f32; 3]> =
        palette.as_ref().map(|cs| cs.iter().map(|c| [c.r, c.g, c.b]).collect()).unwrap_or_default();
    for (q, c) in work.data.chunks_exact_mut(4).zip(&px) {
        let a = q[3];
        let out = if pal.is_empty() {
            let n = (levels - 1) as f32;
            [0, 1, 2].map(|ch| (enc(c[ch].clamp(0.0, 1.0)) * n).round() / n)
        } else {
            let k = pal.iter().position(|v| v == c).unwrap_or(0);
            pal_enc[k]
        };
        for ch in 0..3 {
            q[ch] = out[ch] * a;
        }
    }
    if chunky {
        // Nearest-neighbor back up: crisp, chunky dots.
        let mut out = vec![0.0f32; w * h * 4];
        par::rows_mut(&mut out, w * 4, |y, row| {
            let sy = (y * wh / h).min(wh - 1);
            for x in 0..w {
                let sx = (x * ww / w).min(ww - 1);
                row[x * 4..x * 4 + 4].copy_from_slice(&work.data[(sy * ww + sx) * 4..(sy * ww + sx) * 4 + 4]);
            }
        });
        layer.data = out;
    } else {
        layer.data = work.data;
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Cells: pixelate, mosaic, crystallize

/// Averages the layer over cells (`ids` per pixel, `n` cells), in linear light.
fn cell_means(layer: &Layer, ids: &[u32], n: usize) -> Vec<[f32; 4]> {
    let mut lin = layer.data.clone();
    color::to_linear_premul(&mut lin);
    let mut sums = vec![[0.0f64; 5]; n];
    for (i, &id) in ids.iter().enumerate() {
        if id == u32::MAX {
            continue;
        }
        let s = &mut sums[id as usize];
        for c in 0..4 {
            s[c] += lin[i * 4 + c] as f64;
        }
        s[4] += 1.0;
    }
    let mut means: Vec<f32> = Vec::with_capacity(n * 4);
    for s in &sums {
        let k = if s[4] > 0.0 { 1.0 / s[4] } else { 0.0 };
        for c in 0..4 {
            means.push((s[c] * k) as f32);
        }
    }
    color::to_srgb_premul(&mut means);
    means.chunks_exact(4).map(|c| [c[0], c[1], c[2], c[3]]).collect()
}

/// Pixelate.
pub const PIXELATE: OpSpec = OpSpec {
    name: "pixelate",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Big flat blocks, each the average color of what it covers: square pixels or hexagons.",
    params: &[
        ParamSpec::length("size", 16.0).range(1e-6, 1e9).sweep(4.0, 60.0).doc("Block size, in document units."),
        ParamSpec::choice("shape", &["square", "hexagon"], "square").doc("square or hexagon blocks."),
    ],
    run: pixelate,
};

fn pixelate(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let size = p.len("size") as f32;
    let hex = p.s("shape") == "hexagon";
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let (ox, oy) = doc_to_px(layer, 0.0, 0.0);
    let gw = (w as f32 / size).ceil() as i64 + 4;
    let ids: Vec<u32> = par::map(h, |y| {
        (0..w)
            .map(|x| {
                let (px, py) = (x as f32 + 0.5 - ox, y as f32 + 0.5 - oy);
                let (i, j) = if hex {
                    // Pointy-top hexagons of width `size`: axial coordinates, rounded.
                    let r = size / 3f32.sqrt();
                    let q = (3f32.sqrt() / 3.0 * px - py / 3.0) / r;
                    let rr = (2.0 / 3.0 * py) / r;
                    let (cx, cz) = (q, rr);
                    let cy = -cx - cz;
                    let (mut rx, ry, mut rz) = (cx.round(), cy.round(), cz.round());
                    let (dx, dy, dz) = ((rx - cx).abs(), (ry - cy).abs(), (rz - cz).abs());
                    if dx > dy && dx > dz {
                        rx = -ry - rz;
                    } else if dy <= dz {
                        rz = -rx - ry;
                    }
                    (rx as i64 + rz as i64 / 2, rz as i64)
                } else {
                    ((px / size).floor() as i64, (py / size).floor() as i64)
                };
                let (i, j) = (i.rem_euclid(gw), j.rem_euclid(1 << 20));
                (j * gw + i) as u32
            })
            .collect::<Vec<_>>()
    })
    .concat();
    // Compact the ids.
    let mut map = std::collections::HashMap::new();
    let compact: Vec<u32> = ids
        .iter()
        .map(|id| {
            let n = map.len() as u32;
            *map.entry(*id).or_insert(n)
        })
        .collect();
    let means = cell_means(layer, &compact, map.len());
    for (px, &id) in layer.data.chunks_exact_mut(4).zip(&compact) {
        px.copy_from_slice(&means[id as usize]);
    }
    Ok(Value::None)
}

/// A jittered-grid Voronoi diagram: nearest site and distance to the cell's edge.
struct Cells {
    size: f32,
    jitter: f32,
    seed: u64,
    ox: f32,
    oy: f32,
}

impl Cells {
    fn site(&self, i: i64, j: i64) -> [f32; 2] {
        let hsh = rng::hash3(self.seed, i, j, 5);
        let u = rng::unit_f32(hsh) - 0.5;
        let v = rng::unit_f32(rng::mix64(hsh)) - 0.5;
        [
            self.ox + (i as f32 + 0.5 + self.jitter * u) * self.size,
            self.oy + (j as f32 + 0.5 + self.jitter * v) * self.size,
        ]
    }

    /// `(cell i, cell j, site, distance to the cell edge)` for a pixel position.
    fn at(&self, px: f32, py: f32) -> (i64, i64, [f32; 2], f32) {
        let ci = ((px - self.ox) / self.size).floor() as i64;
        let cj = ((py - self.oy) / self.size).floor() as i64;
        let mut best = (f32::INFINITY, 0, 0, [0.0f32; 2]);
        let mut sites = [[0.0f32; 2]; 25];
        let mut k = 0;
        for dj in -2..=2 {
            for di in -2..=2 {
                let s = self.site(ci + di, cj + dj);
                sites[k] = s;
                k += 1;
                let d = (s[0] - px).powi(2) + (s[1] - py).powi(2);
                if d < best.0 {
                    best = (d, ci + di, cj + dj, s);
                }
            }
        }
        let a = best.3;
        let mut edge = f32::INFINITY;
        for b in &sites {
            let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
            let l = (dx * dx + dy * dy).sqrt();
            if l < 1e-6 {
                continue;
            }
            let m = [(a[0] + b[0]) / 2.0, (a[1] + b[1]) / 2.0];
            let d = ((m[0] - px) * dx + (m[1] - py) * dy) / l;
            edge = edge.min(d);
        }
        (best.1, best.2, a, edge)
    }
}

fn cell_layout(p: &Params, layer: &Layer, jitter: f32) -> (Cells, i64) {
    let size = p.len("size") as f32;
    let (ox, oy) = doc_to_px(layer, 0.0, 0.0);
    let gw = (layer.width as f32 / size).ceil() as i64 + 8;
    (Cells { size, jitter, seed: p.seed("seed"), ox, oy }, gw)
}

/// Cell ids for every pixel and the per-pixel edge distances.
fn cell_ids(cells: &Cells, w: usize, h: usize) -> (Vec<u32>, Vec<f32>, usize) {
    let raw: Vec<(i64, i64, f32)> = par::map(h, |y| {
        (0..w)
            .map(|x| {
                let (i, j, _, e) = cells.at(x as f32 + 0.5, y as f32 + 0.5);
                (i, j, e)
            })
            .collect::<Vec<_>>()
    })
    .concat();
    let mut map = std::collections::HashMap::new();
    let ids: Vec<u32> = raw
        .iter()
        .map(|&(i, j, _)| {
            let n = map.len() as u32;
            *map.entry((i, j)).or_insert(n)
        })
        .collect();
    let edges = raw.iter().map(|r| r.2).collect();
    (ids, edges, map.len())
}

/// Crystallize.
pub const CRYSTALLIZE: OpSpec = OpSpec {
    name: "crystallize",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Breaks the image into irregular crystal cells, each filled with the average color beneath it.",
    params: &[
        ParamSpec::length("size", 24.0).range(1e-6, 1e9).sweep(6.0, 80.0).doc("Typical cell size, in document units."),
        ParamSpec::float("jitter", 1.0).range(0.0, 1.0).doc("How irregular the cells are (0: a square grid)."),
        SEED,
    ],
    run: crystallize,
};

fn crystallize(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let jitter = p.f("jitter") as f32;
    let layer = ctx.layer()?;
    let (cells, _) = cell_layout(p, layer, jitter);
    let (ids, _, n) = cell_ids(&cells, layer.width, layer.height);
    let means = cell_means(layer, &ids, n);
    for (px, &id) in layer.data.chunks_exact_mut(4).zip(&ids) {
        px.copy_from_slice(&means[id as usize]);
    }
    Ok(Value::None)
}

/// Mosaic tiles.
pub const MOSAIC: OpSpec = OpSpec {
    name: "mosaic",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Rebuilds the image from small stone or glass tiles set in grout, each tile one color with a slight sheen.",
    params: &[
        ParamSpec::length("size", 20.0).range(1e-6, 1e9).sweep(6.0, 60.0).doc("Tile size, in document units."),
        ParamSpec::length("grout", 2.0)
            .range(0.0, 1e6)
            .sweep(0.0, 6.0)
            .doc("Width of the grout lines, in document units."),
        ParamSpec::color("grout_color", "#d9d3c7").doc("Grout color."),
        ParamSpec::float("jitter", 0.35).range(0.0, 1.0).doc("How irregular the tiles are (0: a square grid)."),
        ParamSpec::float("variation", 0.06).range(0.0, 1.0).doc("Random variation in each tile's color."),
        SEED,
    ],
    run: mosaic,
};

fn mosaic(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let jitter = p.f("jitter") as f32;
    let grout = p.len("grout") as f32;
    let gc = p.color("grout_color").premultiplied();
    let var = p.f("variation") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let w = layer.width;
    let (cells, _) = cell_layout(p, layer, jitter);
    let size = cells.size;
    let (ids, edges, n) = cell_ids(&cells, w, layer.height);
    let mut means = cell_means(layer, &ids, n);
    // Per-tile color variation, in OKLab lightness and hue.
    for (k, m) in means.iter_mut().enumerate() {
        let hsh = rng::hash1(seed ^ 0x7111, k as i64);
        let (a, b, c) =
            (rng::unit_f32(hsh) - 0.5, rng::unit_f32(rng::mix64(hsh)) - 0.5, rng::unit_f32(rng::mix64(hsh ^ 9)) - 0.5);
        let al = m[3];
        if al <= 0.0 {
            continue;
        }
        let s = Color::from_premultiplied(*m);
        let mut o = s.to_oklab();
        o.l += a * var * 1.2;
        o.a += b * var * 0.3;
        o.b += c * var * 0.3;
        *m = Color::from_oklab(o, al).premultiplied();
    }
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let e = edges[i];
            let m = means[ids[i] as usize];
            // Sheen: tiles are slightly domed, lighter in the middle, darker at the rim.
            let rim = smoothstep(0.0, size * 0.35, e - grout / 2.0);
            let shade = 0.88 + 0.16 * rim;
            let t = cover(-e, -grout / 2.0); // 1 inside the tile, 0 in the grout
            let px = &mut row[x * 4..x * 4 + 4];
            for c in 0..4 {
                let tile = if c < 3 { m[c] * shade } else { m[c] };
                px[c] = gc[c] + (tile - gc[c]) * t;
            }
        }
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Edges and emboss

fn luminance_plane(layer: &Layer) -> Vec<f32> {
    layer.data.chunks_exact(4).map(|q| 0.299 * q[0] + 0.587 * q[1] + 0.114 * q[2]).collect()
}

/// Find edges.
pub const FIND_EDGES: OpSpec = OpSpec {
    name: "find_edges",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Keeps only the edges: colored lines on white (or glowing lines on black) where the image changes.",
    params: &[
        ParamSpec::length("width", 1.0)
            .range(0.0, 1e6)
            .sweep(0.5, 6.0)
            .doc("Scale of the edges found, in document units: larger ignores fine texture."),
        ParamSpec::float("strength", 1.0).range(0.0, 20.0).sweep(0.3, 3.0).doc("How dark (or bright) the edges are."),
        ParamSpec::choice("background", &["white", "black"], "white")
            .doc("white (lines drawn in ink) or black (lines glow)."),
    ],
    run: find_edges,
};

fn find_edges(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let sigma = (p.len("width") as f32 * 0.5).max(0.5);
    let k = p.f("strength") as f32 * sigma * 4.0;
    let white = p.s("background") == "white";
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let mut b = layer.data.clone();
    blur::gaussian_planes::<4>(&mut b, w, h, sigma, sigma, Edge::Extend);
    let src = b;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let (yu, yd) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for x in 0..w {
            let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let g = |xx: usize, yy: usize, c: usize| src[(yy * w + xx) * 4 + c];
            let a = row[x * 4 + 3];
            for c in 0..3 {
                let gx = (g(xr, yu, c) + 2.0 * g(xr, y, c) + g(xr, yd, c))
                    - (g(xl, yu, c) + 2.0 * g(xl, y, c) + g(xl, yd, c));
                let gy = (g(xl, yd, c) + 2.0 * g(x, yd, c) + g(xr, yd, c))
                    - (g(xl, yu, c) + 2.0 * g(x, yu, c) + g(xr, yu, c));
                let m = ((gx * gx + gy * gy).sqrt() / 8.0 * k).min(1.0);
                row[x * 4 + c] = if white { (1.0 - m) * a } else { m * a };
            }
        }
    });
    Ok(Value::None)
}

/// Classic gray emboss.
pub const GRAY_EMBOSS: OpSpec = OpSpec {
    name: "gray_emboss",
    family: "effects",
    kind: OpKind::Filter,
    doc: "The classic emboss filter: the image becomes a gray relief lit from one side, as if pressed into metal or clay. (For a raised paper emboss, see emboss.)",
    params: &[
        ParamSpec::angle("angle", -2.356).doc("Direction the light comes from, in radians (default: top left)."),
        ParamSpec::float("height", 3.0).range(0.0, 100.0).sweep(0.5, 8.0).doc("Depth of the relief."),
        ParamSpec::length("distance", 1.5)
            .range(0.0, 1e6)
            .sweep(0.5, 6.0)
            .doc("Scale of the relief, in document units."),
        ParamSpec::bool("keep_color", false).doc("Shade the original colors instead of turning gray."),
    ],
    run: gray_emboss,
};

fn gray_emboss(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let ang = p.angle("angle") as f32;
    let k = p.f("height") as f32;
    let sigma = (p.len("distance") as f32 * 0.5).max(0.4);
    let keep = p.b("keep_color");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let mut l = luminance_plane(layer);
    blur::gaussian_planes::<1>(&mut l, w, h, sigma, sigma, Edge::Extend);
    let (ca, sa) = (ang.cos(), ang.sin());
    let norm = sigma * 2.5;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let (yu, yd) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for x in 0..w {
            let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let gx = (l[y * w + xr] - l[y * w + xl]) / (xr - xl).max(1) as f32;
            let gy = (l[yd * w + x] - l[yu * w + x]) / (yd - yu).max(1) as f32;
            let s = (gx * ca + gy * sa) * k * norm;
            let px = &mut row[x * 4..x * 4 + 4];
            let a = px[3];
            if keep {
                for c in 0..3 {
                    px[c] = (px[c] + s * a).max(0.0);
                }
            } else {
                let v = (0.5 + s).clamp(0.0, 1.0) * a;
                px[0] = v;
                px[1] = v;
                px[2] = v;
            }
        }
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Anisotropic Kuwahara (oil paint and cartoon)

/// Smoothed structure tensor per pixel: `(tangent x, tangent y, anisotropy)`.
fn orientation(data: &[f32], w: usize, h: usize, sigma: f32) -> Vec<[f32; 3]> {
    let mut t = vec![0.0f32; w * h * 3];
    par::rows_mut(&mut t, w * 3, |y, row| {
        let (yu, yd) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for x in 0..w {
            let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let g = |xx: usize, yy: usize, c: usize| data[(yy * w + xx) * 4 + c];
            let (mut e, mut f, mut gg) = (0.0, 0.0, 0.0);
            for c in 0..3 {
                let gx = ((g(xr, yu, c) + 2.0 * g(xr, y, c) + g(xr, yd, c))
                    - (g(xl, yu, c) + 2.0 * g(xl, y, c) + g(xl, yd, c)))
                    / 4.0;
                let gy = ((g(xl, yd, c) + 2.0 * g(x, yd, c) + g(xr, yd, c))
                    - (g(xl, yu, c) + 2.0 * g(x, yu, c) + g(xr, yu, c)))
                    / 4.0;
                e += gx * gx;
                f += gx * gy;
                gg += gy * gy;
            }
            row[x * 3..x * 3 + 3].copy_from_slice(&[e, f, gg]);
        }
    });
    blur::gaussian_planes::<3>(&mut t, w, h, sigma, sigma, Edge::Extend);
    t.chunks_exact(3)
        .map(|s| {
            let (e, f, g) = (s[0], s[1], s[2]);
            let root = ((e - g) * (e - g) + 4.0 * f * f).sqrt();
            let l1 = 0.5 * (e + g + root);
            let l2 = 0.5 * (e + g - root);
            let (tx, ty) = (l1 - e, -f);
            let len = (tx * tx + ty * ty).sqrt();
            let (tx, ty) = if len > 1e-12 { (tx / len, ty / len) } else { (0.0, 1.0) };
            let a = if l1 + l2 > 1e-12 { (l1 - l2) / (l1 + l2) } else { 0.0 };
            [tx, ty, a]
        })
        .collect()
}

/// Anisotropic Kuwahara filter with eight polynomially weighted sectors: smooths
/// within regions, keeps edges, and draws strokes along the image's flow.
fn kuwahara(data: &[f32], w: usize, h: usize, orient: &[[f32; 3]], radius: f32, q: f32) -> Vec<f32> {
    const N: usize = 8;
    let zeta = 0.33f32;
    let s = (std::f32::consts::PI / N as f32).sin();
    let eta = (zeta + (std::f32::consts::PI / N as f32).cos()) / (s * s);
    let mut out = vec![0.0f32; w * h * 4];
    par::rows_mut(&mut out, w * 4, |y, row| {
        for x in 0..w {
            let [tx, ty, an] = orient[y * w + x];
            let a = radius * (1.0 + an).clamp(0.5, 2.0);
            let b = radius / (1.0 + an).clamp(0.5, 2.0);
            // Offset (dx, dy) to unit-disc coordinates along the flow.
            let (m00, m01, m10, m11) = (tx / a, ty / a, -ty / b, tx / b);
            let ex = ((a * tx).powi(2) + (b * ty).powi(2)).sqrt().ceil() as isize;
            let ey = ((a * ty).powi(2) + (b * tx).powi(2)).sqrt().ceil() as isize;
            // One lane per sector, per channel, so the sector loop vectorizes.
            let mut mean = [[0.0f32; N]; 4];
            let mut sq = [0.0f32; N];
            let mut wsum = [0.0f32; N];
            // Each row's span of the ellipse |M d| <= 1, solved exactly.
            let qa = m00 * m00 + m10 * m10;
            let qb = m00 * m01 + m10 * m11;
            let qc = m01 * m01 + m11 * m11;
            for dy in -ey..=ey {
                let yy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                let fy = dy as f32;
                let disc = (qb * fy).powi(2) - qa * (qc * fy * fy - 1.0);
                if disc < 0.0 {
                    continue;
                }
                let root = disc.sqrt();
                let lo = ((-qb * fy - root) / qa).ceil().max(-ex as f32) as isize;
                let hi = ((-qb * fy + root) / qa).floor().min(ex as f32) as isize;
                // Above a small radius, a quincunx lattice (every other pixel,
                // alternating by row) samples the ellipse evenly at half the cost.
                let step = if radius >= 3.0 { 2 } else { 1 };
                let start =
                    if step == 2 && (lo + dy + x as isize + y as isize).rem_euclid(2) != 0 { lo + 1 } else { lo };
                for dx in (start..=hi).step_by(step) {
                    let fx = dx as f32;
                    let vx = m00 * fx + m01 * fy;
                    let vy = m10 * fx + m11 * fy;
                    let r2 = vx * vx + vy * vy;
                    if r2 > 1.0 {
                        continue;
                    }
                    let xx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                    let c = &data[(yy * w + xx) * 4..(yy * w + xx) * 4 + 4];
                    let mut wk = [0.0f32; N];
                    let mut sum = 0.0;
                    let (vxx, vyy) = (zeta - eta * vx * vx, zeta - eta * vy * vy);
                    let z0 = (vy + vxx).max(0.0);
                    let z2 = (-vx + vyy).max(0.0);
                    let z4 = (-vy + vxx).max(0.0);
                    let z6 = (vx + vyy).max(0.0);
                    wk[0] = z0 * z0;
                    wk[2] = z2 * z2;
                    wk[4] = z4 * z4;
                    wk[6] = z6 * z6;
                    let (ux, uy) =
                        (std::f32::consts::FRAC_1_SQRT_2 * (vx - vy), std::f32::consts::FRAC_1_SQRT_2 * (vx + vy));
                    let (uxx, uyy) = (zeta - eta * ux * ux, zeta - eta * uy * uy);
                    let z1 = (uy + uxx).max(0.0);
                    let z3 = (-ux + uyy).max(0.0);
                    let z5 = (-uy + uxx).max(0.0);
                    let z7 = (ux + uyy).max(0.0);
                    wk[1] = z1 * z1;
                    wk[3] = z3 * z3;
                    wk[5] = z5 * z5;
                    wk[7] = z7 * z7;
                    for v in &wk {
                        sum += v;
                    }
                    // (The rare all-zero sample adds nothing; avoid dividing by it.)
                    let sum = sum.max(1e-12);
                    let g = {
                        let u = 1.0 - r2;
                        u * u * u
                    } / sum;
                    let cs = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
                    let (c0, c1, c2, c3) = (c[0], c[1], c[2], c[3]);
                    for k in 0..N {
                        let wt = wk[k] * g;
                        wsum[k] += wt;
                        sq[k] += wt * cs;
                        mean[0][k] += wt * c0;
                        mean[1][k] += wt * c1;
                        mean[2][k] += wt * c2;
                        mean[3][k] += wt * c3;
                    }
                }
            }
            let mut acc = [0.0f32; 4];
            let mut asum = 0.0;
            for k in 0..N {
                if wsum[k] <= 0.0 {
                    continue;
                }
                let inv = 1.0 / wsum[k];
                let m = [mean[0][k] * inv, mean[1][k] * inv, mean[2][k] * inv, mean[3][k] * inv];
                let var = (sq[k] * inv - (m[0] * m[0] + m[1] * m[1] + m[2] * m[2])).max(0.0);
                let alpha = 1.0 / (1.0 + (var.sqrt() * 40.0).powf(q));
                asum += alpha;
                for ch in 0..4 {
                    acc[ch] += alpha * m[ch];
                }
            }
            let px = &mut row[x * 4..x * 4 + 4];
            if asum > 0.0 {
                for ch in 0..4 {
                    px[ch] = acc[ch] / asum;
                }
            } else {
                px.copy_from_slice(&data[(y * w + x) * 4..(y * w + x) * 4 + 4]);
            }
        }
    });
    out
}

/// Oil paint.
pub const OIL_PAINT: OpSpec = OpSpec {
    name: "oil_paint",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Repaints the image in oil: flat strokes that follow its forms, crisp at edges, with raised brush ridges catching the light.",
    params: &[
        ParamSpec::length("brush", 6.0).range(0.5, 1e5).sweep(2.0, 16.0).doc("Brush width, in document units."),
        ParamSpec::float("sharpness", 8.0)
            .range(1.0, 16.0)
            .doc("How firmly strokes keep to edges (higher: crisper, flatter)."),
        ParamSpec::float("relief", 0.35).range(0.0, 3.0).sweep(0.0, 1.5).doc("Height of the paint ridges (impasto)."),
        ParamSpec::float("stroke_length", 3.0).range(0.5, 20.0).doc("Length of the bristle texture, in brush widths."),
        ParamSpec::angle("light", -2.356).doc("Direction the light comes from, for the ridges, in radians."),
        SEED,
    ],
    run: oil_paint,
};

/// Paint height from discrete brush strokes: short straight strokes scattered over
/// the image, each laid along the local flow, with parallel bristle grooves, ridged
/// edges and tapered ends. Later strokes lie on top of earlier ones.
fn stroke_relief(w: usize, h: usize, flow: &[[f32; 3]], brush: f32, length: f32, seed: u64) -> Vec<f32> {
    struct Stroke {
        c: [f32; 2],
        d: [f32; 2],
        hl: f32,
        hw: f32,
        phase: f32,
        order: u64,
    }
    let spacing = brush * 0.9;
    let (gw, gh) = ((w as f32 / spacing).ceil() as i64 + 1, (h as f32 / spacing).ceil() as i64 + 1);
    let strokes: Vec<Stroke> = par::map((gw * gh) as usize, |n| {
        let (i, j) = (n as i64 % gw, n as i64 / gw);
        let hsh = rng::hash3(seed, i, j, 0x0115);
        let u = |m: u64| rng::unit_f32(rng::mix64(hsh ^ m));
        let c = [(i as f32 + u(1)) * spacing, (j as f32 + u(2)) * spacing];
        let xi = (c[0] as usize).min(w - 1);
        let yi = (c[1] as usize).min(h - 1);
        let f = flow[yi * w + xi];
        // A little wobble in angle, so strokes do not align perfectly.
        let a = f[1].atan2(f[0]) + (u(3) - 0.5) * 0.35;
        Stroke {
            c,
            d: [a.cos(), a.sin()],
            hl: length * (0.35 + 0.3 * u(4)),
            hw: brush * (0.5 + 0.25 * u(5)),
            phase: u(6) * 100.0,
            order: rng::mix64(hsh ^ 7),
        }
    });
    let reach = ((length * 0.65 + brush) / spacing).ceil() as i64 + 1;
    let groove = (brush / 5.0).max(0.8);
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let py = y as f32 + 0.5;
        for (x, o) in row.iter_mut().enumerate() {
            let px = x as f32 + 0.5;
            let (ci, cj) = ((px / spacing) as i64, (py / spacing) as i64);
            let mut best: Option<(u64, f32)> = None;
            for j in (cj - reach).max(0)..=(cj + reach).min(gh - 1) {
                for i in (ci - reach).max(0)..=(ci + reach).min(gw - 1) {
                    let st = &strokes[(j * gw + i) as usize];
                    let (rx, ry) = (px - st.c[0], py - st.c[1]);
                    let u = rx * st.d[0] + ry * st.d[1];
                    let v = -rx * st.d[1] + ry * st.d[0];
                    // A capsule with slightly rounded ends.
                    let du = (u.abs() - st.hl).max(0.0);
                    let rr = (du * du + v * v).sqrt() / st.hw;
                    if rr >= 1.0 || best.is_some_and(|b| b.0 > st.order) {
                        continue;
                    }
                    // Bristle grooves across the stroke, ridged edges, thinning tail.
                    let t = v / groove + st.phase;
                    let g = 0.5 + 0.3 * (t * std::f32::consts::PI).sin() + 0.2 * (t * 2.31 + st.phase * 0.7).sin();
                    let edge = 0.55 + 0.45 * rr.powi(4);
                    let tail = 1.0 - 0.5 * smoothstep(-st.hl, st.hl, u);
                    best = Some((st.order, (0.35 + 0.65 * g) * edge * tail));
                }
            }
            *o = best.map(|b| b.1).unwrap_or(0.4);
        }
    });
    blur::gaussian_planes::<1>(&mut out, w, h, 0.6, 0.6, Edge::Extend);
    out
}

fn oil_paint(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let r = (p.len("brush") as f32).max(1.0);
    let q = p.f("sharpness") as f32;
    let relief = p.f("relief") as f32;
    let slen = p.f("stroke_length") as f32;
    let la = p.angle("light") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let orient = orientation(&layer.data, w, h, (r * 0.4).max(1.5));
    let mut out = kuwahara(&layer.data, w, h, &orient, r, q);
    if relief > 0.0 {
        // Strokes follow broad forms: a much smoother flow than the filter's,
        // easing to a steady diagonal where the image has no clear direction.
        let broad = orientation(&layer.data, w, h, (r * 2.0).max(3.0));
        let d0 = [std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2];
        let flow: Vec<[f32; 3]> = broad
            .iter()
            .map(|&[tx, ty, an]| {
                let (tx, ty) = if tx * d0[0] + ty * d0[1] < 0.0 { (-tx, -ty) } else { (tx, ty) };
                let k = smoothstep(0.05, 0.4, an);
                let (vx, vy) = (tx * k + d0[0] * (1.0 - k), ty * k + d0[1] * (1.0 - k));
                let l = (vx * vx + vy * vy).sqrt().max(1e-6);
                [vx / l, vy / l, an]
            })
            .collect();
        let tex = stroke_relief(w, h, &flow, r * 1.6, r * slen, seed);
        let (lx, ly) = (la.cos(), la.sin());
        let k = relief * 2.5;
        par::rows_mut(&mut out, w * 4, |y, row| {
            let (yu, yd) = (y.saturating_sub(1), (y + 1).min(h - 1));
            for x in 0..w {
                let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let gx = (tex[y * w + xr] - tex[y * w + xl]) / (xr - xl).max(1) as f32;
                let gy = (tex[yd * w + x] - tex[yu * w + x]) / (yd - yu).max(1) as f32;
                // Lambert on the ridge slope, relative to flat.
                let s = -(gx * lx + gy * ly) * k;
                let shade = (1.0 + s).clamp(0.6, 1.5);
                let px = &mut row[x * 4..x * 4 + 4];
                let a = px[3];
                for c in 0..3 {
                    let v = px[c] * shade;
                    // Highlights go toward white, not past it.
                    px[c] = if s > 0.0 { v.min(a) + (s * 0.15 * a).min(a - v.min(a)) } else { v };
                }
            }
        });
    }
    layer.data = out;
    Ok(Value::None)
}

/// Cartoon.
pub const CARTOON: OpSpec = OpSpec {
    name: "cartoon",
    family: "effects",
    kind: OpKind::Filter,
    doc: "A cel-shaded cartoon: flat, smoothed color in a few tones with dark ink lines along the edges.",
    params: &[
        ParamSpec::int("levels", 5).range(2.0, 32.0).sweep(3.0, 10.0).doc("Number of tones."),
        ParamSpec::length("smooth", 4.0)
            .range(0.5, 1e5)
            .sweep(1.0, 10.0)
            .doc("How much detail is smoothed away, in document units."),
        ParamSpec::length("line", 1.5)
            .range(0.0, 1e5)
            .sweep(0.5, 5.0)
            .doc("Ink line weight, in document units (0: no lines)."),
        ParamSpec::float("line_strength", 1.0).range(0.0, 5.0).doc("Darkness of the lines."),
        ParamSpec::float("saturation", 1.2).range(0.0, 4.0).doc("Color saturation of the fills."),
        ParamSpec::color("ink", "#1a1614").doc("Line color."),
    ],
    run: cartoon,
};

fn cartoon(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let levels = p.i("levels") as f32;
    let sm = (p.len("smooth") as f32).max(1.0);
    let line = p.len("line") as f32;
    let ls = p.f("line_strength") as f32;
    let sat = p.f("saturation") as f32;
    let ink = linear_rgb(p.color("ink"));
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let orient = orientation(&layer.data, w, h, (sm * 0.5).max(1.5));
    let flat = kuwahara(&layer.data, w, h, &orient, sm, 10.0);
    // Ink lines: difference of Gaussians on luminance.
    let mut lines = vec![0.0f32; w * h];
    if line > 0.0 {
        let l = luminance_plane(&Layer::from_data(w, h, 1.0, flat.clone()));
        let s1 = (line * 0.5).max(0.5);
        let mut a = l.clone();
        let mut b = l;
        blur::gaussian_planes::<1>(&mut a, w, h, s1, s1, Edge::Extend);
        blur::gaussian_planes::<1>(&mut b, w, h, s1 * 1.6, s1 * 1.6, Edge::Extend);
        for i in 0..w * h {
            let d = a[i] - b[i];
            lines[i] = (smoothstep(0.012, 0.045, -d) * ls).min(1.0);
        }
    }
    let n = levels;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let f = &flat[i * 4..i * 4 + 4];
            let a = f[3];
            if a <= 0.0 {
                row[x * 4..x * 4 + 4].copy_from_slice(&[0.0; 4]);
                continue;
            }
            let c = unpremul(f);
            let lin = [srgb_to_linear(c[0]), srgb_to_linear(c[1]), srgb_to_linear(c[2])];
            let mut o = linear_to_oklab(lin[0], lin[1], lin[2]);
            // Soft quantization of lightness: flat bands with narrow ramps.
            let v = o.l * n;
            let base = v.floor();
            let fr = v - base;
            o.l = (base + smoothstep(0.42, 0.58, fr)) / n;
            o.a *= sat;
            o.b *= sat;
            let rgbl = oklab_to_linear(o);
            let k = lines[i];
            let px = &mut row[x * 4..x * 4 + 4];
            for ch in 0..3 {
                let v = rgbl[ch].max(0.0) * (1.0 - k) + ink[ch] * k;
                px[ch] = linear_to_srgb(v).min(1.0) * a;
            }
            px[3] = a;
        }
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Pointillize, solarize

/// Pointillize.
pub const POINTILLIZE: OpSpec = OpSpec {
    name: "pointillize",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Repaints the image in dabs of color on a ground, like pointillist painting; each dot's color varies a little so they shimmer.",
    params: &[
        ParamSpec::length("size", 10.0).range(0.5, 1e5).sweep(3.0, 30.0).doc("Dot size, in document units."),
        ParamSpec::color("background", "")
            .optional()
            .doc("Color of the ground between dots; by default a soft, darkened underpainting of the image."),
        ParamSpec::float("variation", 0.08).range(0.0, 1.0).sweep(0.0, 0.3).doc("How much each dot's color varies."),
        ParamSpec::float("density", 1.6)
            .range(0.2, 4.0)
            .doc("How tightly the dots pack (1: sparse, 2: mostly covered, higher: overlapping)."),
        SEED,
    ],
    run: pointillize,
};

fn pointillize(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let size = (p.len("size") as f32).max(1.0);
    let bg = p.is_set("background").then(|| p.color("background").premultiplied());
    let var = p.f("variation") as f32;
    let dens = p.f("density") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let mut src = layer.data.clone();
    color::to_linear_premul(&mut src);
    blur::gaussian_planes::<4>(&mut src, w, h, size / 3.0, size / 3.0, Edge::Extend);
    let samp = Sampler::new(src, w, h, Edges::Extend, Edges::Extend, 1);
    let cell = size / dens.sqrt();
    const PER: i64 = 2;
    // Dot `k` of cell (i, j): center, radius, color (premultiplied sRGB), priority.
    let dot = |i: i64, j: i64, k: i64| -> ([f32; 2], f32, [f32; 4], u64) {
        let hsh = rng::hash3(seed, i, j, k);
        let u = rng::unit_f32(hsh);
        let v = rng::unit_f32(rng::mix64(hsh ^ 1));
        let c = [(i as f32 + u) * cell, (j as f32 + v) * cell];
        let r = size * (0.42 + 0.16 * rng::unit_f32(rng::mix64(hsh ^ 2)));
        let s = samp.bilinear(0, c[0], c[1]);
        let a = s[3];
        let mut col = [0.0f32; 4];
        if a > 1e-4 {
            let mut o = linear_to_oklab(s[0] / a, s[1] / a, s[2] / a);
            let n = |m: u64| rng::unit_f32(rng::mix64(hsh ^ m)) - 0.5;
            o.l += n(3) * var;
            o.a += n(4) * var * 0.5;
            o.b += n(5) * var * 0.5;
            let l = oklab_to_linear(o);
            for ch in 0..3 {
                col[ch] = linear_to_srgb(l[ch].clamp(0.0, 1.0)) * a;
            }
            col[3] = a;
        }
        (c, r, col, rng::mix64(hsh ^ 6))
    };
    // Every dot, made once, on a grid of cells with a margin.
    let reach = (size * 0.6 / cell).ceil() as i64 + 1;
    let (gi0, gj0) = (-reach, -reach);
    let gw = (w as f32 / cell).ceil() as i64 + 2 * reach + 1;
    let gh = (h as f32 / cell).ceil() as i64 + 2 * reach + 1;
    let dots: Vec<([f32; 2], f32, [f32; 4], u64)> = par::map((gw * gh) as usize, |n| {
        let (i, j) = (gi0 + n as i64 % gw, gj0 + n as i64 / gw);
        (0..PER).map(|k| dot(i, j, k)).collect::<Vec<_>>()
    })
    .concat();
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let py = y as f32 + 0.5;
        let mut cands: Vec<&([f32; 2], f32, [f32; 4], u64)> = Vec::with_capacity(32);
        for x in 0..w {
            let px = x as f32 + 0.5;
            let (ci, cj) = ((px / cell).floor() as i64, (py / cell).floor() as i64);
            cands.clear();
            for j in cj - reach..=cj + reach {
                for i in ci - reach..=ci + reach {
                    let n = ((j - gj0) * gw + (i - gi0)) as usize * PER as usize;
                    for d in &dots[n..n + PER as usize] {
                        let dist2 = (d.0[0] - px).powi(2) + (d.0[1] - py).powi(2);
                        if dist2 < (d.1 + 1.0).powi(2) {
                            cands.push(d);
                        }
                    }
                }
            }
            cands.sort_by_key(|d| d.3);
            let under = samp.bilinear(0, px, py);
            let mut out = match bg {
                Some(b) => [b[0] * under[3], b[1] * under[3], b[2] * under[3], b[3] * under[3]],
                None => {
                    let mut o = [0.0f32; 4];
                    for ch in 0..3 {
                        o[ch] = linear_to_srgb(under[ch] * 0.55 / under[3].max(1e-6)) * under[3];
                    }
                    o[3] = under[3];
                    o
                }
            };
            for d in cands.iter() {
                let dist = ((d.0[0] - px).powi(2) + (d.0[1] - py).powi(2)).sqrt();
                let cov = cover(dist, d.1);
                let t = 1.0 - d.2[3] * cov;
                for ch in 0..4 {
                    out[ch] = d.2[ch] * cov + out[ch] * t;
                }
            }
            row[x * 4..x * 4 + 4].copy_from_slice(&out);
        }
    });
    Ok(Value::None)
}

/// Solarize.
pub const SOLARIZE: OpSpec = OpSpec {
    name: "solarize",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Reverses tones brighter than a threshold, the darkroom effect of flashing a print with light while it develops.",
    params: &[ParamSpec::float("threshold", 0.5)
        .range(0.0, 1.0)
        .sweep(0.2, 0.8)
        .doc("Brightness (0..1) above which tones reverse.")],
    run: solarize,
};

fn solarize(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let t = (p.f("threshold") as f32).clamp(0.001, 0.999);
    let layer = ctx.layer()?;
    for px in layer.data.chunks_exact_mut(4) {
        let a = px[3];
        let c = unpremul(px);
        for ch in 0..3 {
            let v = c[ch].clamp(0.0, 1.0);
            px[ch] = if v <= t { v } else { t * (1.0 - v) / (1.0 - t) } * a;
        }
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Glitch, CRT, VHS

/// Digital glitch.
pub const GLITCH: OpSpec = OpSpec {
    name: "glitch",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Digital corruption: color channels pulled apart, bands and blocks of the image displaced, and scanlines torn sideways.",
    params: &[
        ParamSpec::float("strength", 1.0).range(0.0, 5.0).sweep(0.0, 2.0).doc("Overall intensity."),
        ParamSpec::length("shift", 8.0)
            .range(0.0, 1e6)
            .sweep(0.0, 30.0)
            .doc("How far red and blue are pulled apart, in document units."),
        ParamSpec::float("blocks", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("How many bands and blocks are displaced."),
        ParamSpec::float("tear", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("How many scanline tears."),
        SEED,
    ],
    run: glitch,
};

struct Band {
    y0: f32,
    y1: f32,
    dx: f32,
    mode: u8,
}

fn glitch(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let st = p.f("strength") as f32;
    let shift = p.len("shift") as f32 * st;
    let blocks = p.f("blocks") as f32;
    let tear = p.f("tear") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let d = layer.density as f32;
    let mut r = rng::rng(seed, 0x611c);
    // Horizontal bands in document units, some displaced.
    let mut bands = Vec::new();
    let mut y = 0.0f32;
    let hd = h as f32 / d;
    while y < hd {
        let bh = r.range(3.0, 60.0) as f32;
        let hit = (r.f32()) < blocks * 0.45;
        let dx = if hit { r.range(-0.12, 0.12) as f32 * w as f32 * st } else { 0.0 };
        let mode = if hit { r.below(4) as u8 } else { 0 };
        bands.push(Band { y0: y * d, y1: (y + bh) * d, dx, mode });
        y += bh;
    }
    // Rectangular blocks.
    let nblk = (blocks * 14.0 * st).round() as usize;
    let blks: Vec<[f32; 6]> = (0..nblk)
        .map(|_| {
            let bw = r.range(0.05, 0.35) as f32 * w as f32;
            let bh = r.range(0.01, 0.08) as f32 * h as f32;
            let x0 = r.range(0.0, 1.0) as f32 * w as f32 - bw / 2.0;
            let y0 = r.range(0.0, 1.0) as f32 * h as f32 - bh / 2.0;
            [x0, y0, bw, bh, r.range(-0.2, 0.2) as f32 * w as f32, r.below(3) as f32]
        })
        .collect();
    // Tears: slanted row shifts.
    let ntear = (tear * 6.0 * st).round() as usize;
    let tears: Vec<[f32; 3]> = (0..ntear)
        .map(|_| {
            [r.range(0.0, 1.0) as f32 * h as f32, r.range(2.0, 25.0) as f32 * d, r.range(-0.15, 0.15) as f32 * w as f32]
        })
        .collect();
    let src = layer.data.clone();
    let fetch = |x: f32, y: usize, c: usize| -> f32 {
        let xi = (x.round() as isize).rem_euclid(w as isize) as usize;
        src[(y * w + xi) * 4 + c]
    };
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let fy = y as f32 + 0.5;
        let band = bands.iter().find(|b| fy >= b.y0 && fy < b.y1);
        let mut dx = band.map(|b| b.dx).unwrap_or(0.0);
        let mode = band.map(|b| b.mode).unwrap_or(0);
        for t in &tears {
            if fy >= t[0] && fy < t[0] + t[1] {
                dx += t[2] * (fy - t[0]) / t[1];
            }
        }
        for x in 0..w {
            let fx = x as f32;
            let mut sx = fx - dx;
            let mut sy = y;
            let mut bmode = 0.0;
            for b in &blks {
                if fx >= b[0] && fx < b[0] + b[2] && fy >= b[1] && fy < b[1] + b[3] {
                    sx = fx - b[4];
                    sy = y;
                    bmode = b[5] + 1.0;
                }
            }
            let px = &mut row[x * 4..x * 4 + 4];
            let mut c = [fetch(sx + shift, sy, 0), fetch(sx, sy, 1), fetch(sx - shift, sy, 2), fetch(sx, sy, 3)];
            match (mode, bmode as u8) {
                (1, _) | (_, 1) => c.swap(0, 2),
                (2, _) | (_, 2) => {
                    for v in &mut c[..3] {
                        *v = (*v * 3.0).round() / 3.0;
                    }
                }
                (3, _) | (_, 3) => c[1] = c[3] - c[1],
                _ => {}
            }
            px.copy_from_slice(&c);
        }
    });
    Ok(Value::None)
}

/// CRT monitor.
pub const CRT: OpSpec = OpSpec {
    name: "crt",
    family: "effects",
    kind: OpKind::Filter,
    doc: "The image on an old CRT monitor: curved glass, visible scanlines whose beam widens on bright areas, an RGB phosphor grille, soft glow and darkened corners.",
    params: &[
        ParamSpec::float("curvature", 0.12).range(0.0, 1.0).sweep(0.0, 0.4).doc("How curved the screen glass is."),
        ParamSpec::length("pitch", 5.0).range(0.5, 1e5).sweep(2.0, 12.0).doc("Scanline spacing, in document units."),
        ParamSpec::float("scanlines", 0.7).range(0.0, 1.0).sweep(0.0, 1.0).doc("Strength of the scanline gaps."),
        ParamSpec::float("phosphor", 0.35).range(0.0, 1.0).sweep(0.0, 1.0).doc("Strength of the RGB phosphor stripes."),
        ParamSpec::float("glow", 0.2).range(0.0, 4.0).sweep(0.0, 1.0).doc("Glow of the phosphors."),
        ParamSpec::float("vignette", 0.35).range(0.0, 1.0).doc("Darkening toward the corners."),
        ParamSpec::float("noise", 0.03).range(0.0, 1.0).doc("Faint flicker noise."),
        SEED,
    ],
    run: crt,
};

fn crt(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let curv = p.f("curvature") as f32;
    let pitch = (p.len("pitch") as f32).max(1.0);
    let scan = p.f("scanlines") as f32;
    let mask = p.f("phosphor") as f32;
    let glow = p.f("glow") as f32;
    let vig = p.f("vignette") as f32;
    let noise = p.f("noise") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let mut src = layer.data.clone();
    color::to_linear_premul(&mut src);
    let samp = Sampler::new(src, w, h, Edges::Transparent, Edges::Transparent, 1);
    let (hw, hh) = (w as f32 / 2.0, h as f32 / 2.0);
    let corner = 0.04 * hw.min(hh);
    // Band-limit: scanlines and phosphor stripes fade out where they would be finer
    // than the pixels can show, so a small preview does not moire.
    let scan = scan * smoothstep(1.5, 3.5, pitch);
    let mask = mask * smoothstep(2.5, 5.0, pitch);
    let mut out = vec![0.0f32; w * h * 4];
    par::rows_mut(&mut out, w * 4, |y, row| {
        for x in 0..w {
            // Barrel curvature about the center, filled so the edges meet the frame.
            let (nx, ny) = ((x as f32 + 0.5 - hw) / hw, (y as f32 + 0.5 - hh) / hh);
            let k = 1.0 + curv * 0.25 * (nx * nx + ny * ny);
            let (ux, uy) = (nx * k / (1.0 + curv * 0.25), ny * k / (1.0 + curv * 0.25));
            let (sx, sy) = (hw + ux * hw, hh + uy * hh);
            // Rounded screen corners.
            let (ex, ey) = ((ux.abs() - 1.0) * hw + corner, (uy.abs() - 1.0) * hh + corner);
            let outside = (ex.max(0.0).powi(2) + ey.max(0.0).powi(2)).sqrt() + ex.max(ey).min(0.0) - corner;
            let inside = (0.5 - outside).clamp(0.0, 1.0);
            let px = &mut row[x * 4..x * 4 + 4];
            if inside <= 0.0 {
                px.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]);
                continue;
            }
            // Sample at the center of this scanline, then shape the beam.
            let line = (sy / pitch).floor();
            let phase = sy / pitch - line - 0.5;
            let c = samp.bilinear(0, sx, (line + 0.5) * pitch);
            let lum = luma(c[0], c[1], c[2]).clamp(0.0, 1.0);
            let width = 0.2 + 0.22 * lum.sqrt();
            let beam = (-(phase / width).powi(2) * 0.5).exp() / (width * 2.0);
            let beam = 1.0 + (beam.min(2.2) - 1.0) * scan;
            // Aperture grille: R, G, B stripes a third of the pitch wide.
            let sub = ((((x as f32 + 0.5) / pitch) * 3.0).floor() as i64).rem_euclid(3) as usize;
            let mut v = [0.0f32; 3];
            for ch in 0..3 {
                let m = if ch == sub { 1.0 + mask * 2.0 } else { 1.0 - mask };
                v[ch] = c[ch] * beam * m;
            }
            let r2 = nx * nx + ny * ny;
            let vg = 1.0 - vig * smoothstep(0.4, 2.0, r2);
            let n = 1.0 + noise * (rng::unit_f32(rng::hash3(seed, x as i64, y as i64, 3)) - 0.5) * 2.0;
            for ch in 0..3 {
                px[ch] = v[ch] * vg * n * inside;
            }
            px[3] = 1.0;
        }
    });
    if glow > 0.0 {
        let mut b = out.clone();
        blur::gaussian_planes::<4>(&mut b, w, h, pitch * 1.2, pitch * 1.2, Edge::Extend);
        for (o, g) in out.chunks_exact_mut(4).zip(b.chunks_exact(4)) {
            for ch in 0..3 {
                o[ch] += g[ch] * glow;
            }
        }
    }
    color::to_srgb_premul(&mut out);
    layer.data = out;
    Ok(Value::None)
}

/// VHS tape.
pub const VHS: OpSpec = OpSpec {
    name: "vhs",
    family: "effects",
    kind: OpKind::Filter,
    doc: "The look of a worn VHS tape: color bleeding sideways past edges, soft luma with ringing, wobbling lines, tape noise and a tracking band.",
    params: &[
        ParamSpec::float("bleed", 1.0).range(0.0, 5.0).sweep(0.0, 2.0).doc("How far color smears sideways."),
        ParamSpec::float("noise", 0.4).range(0.0, 2.0).sweep(0.0, 1.0).doc("Tape noise: grain and white streaks."),
        ParamSpec::float("tracking", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Strength of the torn tracking band near the bottom."),
        ParamSpec::float("jitter", 0.5).range(0.0, 3.0).sweep(0.0, 1.5).doc("Sideways wobble of the lines."),
        SEED,
    ],
    run: vhs,
};

fn vhs(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let bleed = p.f("bleed") as f32;
    let noise = p.f("noise") as f32;
    let track = p.f("tracking") as f32;
    let jit = p.f("jitter") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let fw = w as f32;
    // YIQ planes from the encoded values (as the tape stores them).
    let mut yiq = vec![0.0f32; w * h * 4];
    for (o, q) in yiq.chunks_exact_mut(4).zip(layer.data.chunks_exact(4)) {
        let (r, g, b) = (q[0], q[1], q[2]);
        o[0] = 0.299 * r + 0.587 * g + 0.114 * b;
        o[1] = 0.596 * r - 0.274 * g - 0.322 * b;
        o[2] = 0.211 * r - 0.523 * g + 0.312 * b;
        o[3] = q[3];
    }
    // Luma: soft, with a ringing edge boost; chroma: wide horizontal smear.
    let ls = fw / 700.0;
    let mut soft = yiq.clone();
    blur::gaussian_planes::<4>(&mut soft, w, h, ls, 0.3, Edge::Extend);
    let mut wide = yiq.clone();
    blur::gaussian_planes::<4>(&mut wide, w, h, ls * 3.0, 0.3, Edge::Extend);
    let mut chroma = yiq.clone();
    let cs = fw / 160.0 * bleed.max(0.05);
    blur::gaussian_planes::<4>(&mut chroma, w, h, cs, (cs * 0.08).max(0.3), Edge::Extend);
    let cshift = fw / 260.0 * bleed;
    let noise1 = doodla_core::noise::Noise::new(seed);
    let samp = |buf: &[f32], x: f32, y: usize, c: usize| -> f32 {
        let gx = (x - 0.5).clamp(0.0, (w - 1) as f32);
        let i = gx as usize;
        let i1 = (i + 1).min(w - 1);
        let t = gx - i as f32;
        buf[(y * w + i) * 4 + c] * (1.0 - t) + buf[(y * w + i1) * 4 + c] * t
    };
    let band0 = h as f32 * 0.86;
    let band1 = h as f32 * (0.86 + 0.06 * track.max(0.01));
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let fy = y as f32 + 0.5;
        let v = fy / h as f32;
        let mut dx =
            jit * fw / 400.0 * noise1.fbm2(doodla_core::noise::NoiseKind::Gradient, 0.5, v as f64 * 40.0, 3.0, 0.5);
        let in_band = track > 0.0 && fy > band0 && fy < band1;
        if in_band {
            let t = (fy - band0) / (band1 - band0);
            dx += track * fw * 0.04 * (1.0 - t) * (1.0 + rng::unit_f32(rng::hash2(seed, y as i64, 7)));
        }
        for x in 0..w {
            let fx = x as f32 + 0.5 - dx;
            let l = samp(&soft, fx, y, 0);
            let lw = samp(&wide, fx, y, 0);
            let mut yy = l + (l - lw) * 0.6;
            let i = samp(&chroma, fx - cshift, y, 1) * 0.85;
            let q = samp(&chroma, fx - cshift, y, 2) * 0.85;
            let a = samp(&soft, fx, y, 3);
            let hsh = rng::hash3(seed, x as i64 / 2, y as i64, 1);
            yy += noise * 0.06 * (rng::unit_f32(hsh) - 0.5);
            // Occasional white streaks across a line.
            let sh = rng::hash2(seed ^ 0x5717, y as i64, (x as f32 / (fw / 12.0)) as i64);
            if rng::unit_f32(sh) < noise * 0.012 {
                let pos = (x as f32 % (fw / 12.0)) / (fw / 12.0);
                yy += (1.0 - pos) * 0.6;
            }
            if in_band {
                yy = yy * 0.6 + rng::unit_f32(hsh ^ 3) * 0.5 * track;
            }
            let px = &mut row[x * 4..x * 4 + 4];
            let r = yy + 0.956 * i + 0.621 * q;
            let g = yy - 0.272 * i - 0.647 * q;
            let b = yy - 1.106 * i + 1.703 * q;
            let al = a.clamp(0.0, 1.0);
            px[0] = r.clamp(0.0, al.max(1e-6)).min(al);
            px[1] = g.clamp(0.0, 1.0).min(al);
            px[2] = b.clamp(0.0, 1.0).min(al);
            px[3] = al;
        }
    });
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target};

    fn ramp() -> Layer {
        let mut l = Layer::new(64, 48, 1.0);
        for y in 0..48 {
            for x in 0..64 {
                let v = x as f32 / 63.0;
                l.set_pixel(x, y, [v, (y as f32 / 47.0) * 0.5, 1.0 - v, 1.0]);
            }
        }
        l
    }

    #[test]
    fn every_stylize_op_runs() {
        let mut reg = Registry::new();
        register(&mut reg);
        for op in reg.ops().to_vec() {
            let mut l = ramp();
            reg.call(op.name, Target::Layer(&mut l), vec![], Env::default()).unwrap();
            assert!(l.data.iter().all(|v| v.is_finite()), "{}", op.name);
        }
    }

    #[test]
    fn two_level_dither_keeps_mean_brightness() {
        let mut reg = Registry::new();
        register(&mut reg);
        let mut l = Layer::filled(64, 64, 1.0, Color::rgb(0.5, 0.5, 0.5));
        let args = vec![("mono".to_string(), Value::Bool(true))];
        reg.call("dither", Target::Layer(&mut l), args, Env::default()).unwrap();
        let mean = l.data.chunks_exact(4).map(|p| p[0]).sum::<f32>() / 4096.0;
        // Encoded 0.5 is about 0.21 linear: about a fifth of the dots are white.
        assert!((mean - 0.214).abs() < 0.03, "{mean}");
        assert!(l.data.chunks_exact(4).all(|p| p[0] == 0.0 || p[0] == 1.0));
    }

    #[test]
    fn blue_noise_is_a_permutation() {
        let m = blue_noise();
        let mut v: Vec<u32> = m.iter().map(|x| (x * 4096.0) as u32).collect();
        v.sort();
        assert!(v.iter().enumerate().all(|(i, &x)| i as u32 == x));
        assert!((bayer8(0, 0) - 0.5 / 64.0).abs() < 1e-6);
        let mut b: Vec<u32> = (0..64).map(|i| (bayer8(i % 8, i / 8) * 64.0) as u32).collect();
        b.sort();
        assert!(b.iter().enumerate().all(|(i, &x)| i as u32 == x));
    }

    #[test]
    fn solarize_reverses_brights() {
        let mut reg = Registry::new();
        register(&mut reg);
        let mut l = Layer::filled(4, 4, 1.0, Color::rgb(0.9, 0.2, 0.5));
        reg.call("solarize", Target::Layer(&mut l), vec![], Env::default()).unwrap();
        let p = l.pixel(0, 0);
        assert!((p[0] - 0.1).abs() < 1e-5 && (p[1] - 0.2).abs() < 1e-5);
    }
}
