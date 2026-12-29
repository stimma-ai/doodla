//! Stylize: filters that turn an image into a deliberate look — dithered, tiled,
//! painted, drawn, or broadcast through old equipment.

use crate::sdf::cover;
use crate::util::{doc_px_at, doc_px_origin, doc_to_px, linear_rgb, luma, smoothstep, unpremul};
use crate::warp::{Edges, Sampler};
use doodla_core::blur::{self, Edge};
use doodla_core::color::{
    self, Oklab, linear_to_oklab, linear_to_srgb, linear_to_srgb_fast, oklab_to_linear, srgb_to_linear,
    srgb_to_linear_fast,
};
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
        ParamSpec::bool("monochrome", false).doc("Convert to gray first."),
        ParamSpec::length("size", 0.0)
            .range(0.0, 1e6)
            .sweep(0.0, 8.0)
            .doc("Size of a dither dot in document units (0: one pixel); larger gives chunky retro pixels."),
        ParamSpec::bool("linear", true)
            .doc("Mix tones in linear light, so dithered grays match the original's brightness."),
    ],
    run: dither,
};

/// Single-channel serpentine error diffusion (Floyd-Steinberg or Atkinson), returning
/// the quantized level index per pixel. Runs with zero `powf` calls and register-carried
/// same-row error.
fn diffuse_plane(plane: &mut [f32], ww: usize, wh: usize, atk: bool, lv_tab: &[f32], mid_tab: &[f32]) -> Vec<u8> {
    let mut idx = vec![0u8; ww * wh];
    let two_level = lv_tab.len() == 2;
    let quant_idx =
        |v: f32| -> usize { if two_level { usize::from(v > 0.5) } else { mid_tab.partition_point(|&m| v > m) } };
    if !atk {
        const W1: f32 = 7.0 / 16.0;
        const W2: f32 = 3.0 / 16.0;
        const W3: f32 = 5.0 / 16.0;
        const W4: f32 = 1.0 / 16.0;
        for y in 0..wh {
            let (head, tail) = plane.split_at_mut((y + 1) * ww);
            let row0 = &head[y * ww..];
            let mut row1 = if y + 1 < wh { Some(&mut tail[..ww]) } else { None };
            let out_row = &mut idx[y * ww..(y + 1) * ww];
            if y % 2 == 0 {
                let mut carry = 0.0f32;
                for x in 0..ww {
                    let v = (row0[x] + carry).clamp(-0.5, 1.5);
                    let k = quant_idx(v);
                    out_row[x] = k as u8;
                    let err = v - lv_tab[k];
                    carry = err * W1;
                    if let Some(r1) = row1.as_deref_mut() {
                        if x > 0 {
                            r1[x - 1] = (r1[x - 1] + err * W2).clamp(-0.5, 1.5);
                        }
                        r1[x] = (r1[x] + err * W3).clamp(-0.5, 1.5);
                        if x + 1 < ww {
                            r1[x + 1] = (r1[x + 1] + err * W4).clamp(-0.5, 1.5);
                        }
                    }
                }
            } else {
                let mut carry = 0.0f32;
                for x in (0..ww).rev() {
                    let v = (row0[x] + carry).clamp(-0.5, 1.5);
                    let k = quant_idx(v);
                    out_row[x] = k as u8;
                    let err = v - lv_tab[k];
                    carry = err * W1;
                    if let Some(r1) = row1.as_deref_mut() {
                        if x + 1 < ww {
                            r1[x + 1] = (r1[x + 1] + err * W2).clamp(-0.5, 1.5);
                        }
                        r1[x] = (r1[x] + err * W3).clamp(-0.5, 1.5);
                        if x > 0 {
                            r1[x - 1] = (r1[x - 1] + err * W4).clamp(-0.5, 1.5);
                        }
                    }
                }
            }
        }
    } else {
        const W: f32 = 0.125;
        for y in 0..wh {
            let (head, tail) = plane.split_at_mut((y + 1) * ww);
            let row0 = &head[y * ww..];
            let (mut row1, mut row2) = if y + 2 < wh {
                let (r1, rest) = tail.split_at_mut(ww);
                (Some(r1), Some(&mut rest[..ww]))
            } else if y + 1 < wh {
                (Some(&mut tail[..ww]), None)
            } else {
                (None, None)
            };
            let out_row = &mut idx[y * ww..(y + 1) * ww];
            if y % 2 == 0 {
                let (mut c1, mut c2) = (0.0f32, 0.0f32);
                for x in 0..ww {
                    let v = ((row0[x] + c2).clamp(-0.5, 1.5) + c1).clamp(-0.5, 1.5);
                    let k = quant_idx(v);
                    out_row[x] = k as u8;
                    let e = (v - lv_tab[k]) * W;
                    c2 = c1;
                    c1 = e;
                    if let Some(r1) = row1.as_deref_mut() {
                        if x > 0 {
                            r1[x - 1] = (r1[x - 1] + e).clamp(-0.5, 1.5);
                        }
                        r1[x] = (r1[x] + e).clamp(-0.5, 1.5);
                        if x + 1 < ww {
                            r1[x + 1] = (r1[x + 1] + e).clamp(-0.5, 1.5);
                        }
                    }
                    if let Some(r2) = row2.as_deref_mut() {
                        r2[x] = (r2[x] + e).clamp(-0.5, 1.5);
                    }
                }
            } else {
                let (mut c1, mut c2) = (0.0f32, 0.0f32);
                for x in (0..ww).rev() {
                    let v = ((row0[x] + c2).clamp(-0.5, 1.5) + c1).clamp(-0.5, 1.5);
                    let k = quant_idx(v);
                    out_row[x] = k as u8;
                    let e = (v - lv_tab[k]) * W;
                    c2 = c1;
                    c1 = e;
                    if let Some(r1) = row1.as_deref_mut() {
                        if x + 1 < ww {
                            r1[x + 1] = (r1[x + 1] + e).clamp(-0.5, 1.5);
                        }
                        r1[x] = (r1[x] + e).clamp(-0.5, 1.5);
                        if x > 0 {
                            r1[x - 1] = (r1[x - 1] + e).clamp(-0.5, 1.5);
                        }
                    }
                    if let Some(r2) = row2.as_deref_mut() {
                        r2[x] = (r2[x] + e).clamp(-0.5, 1.5);
                    }
                }
            }
        }
    }
    idx
}

fn dither(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let method = p.s("method").to_string();
    let levels = p.i("levels") as usize;
    let palette = match p.get("palette") {
        Value::None => None,
        v => Some(crate::styles::color_list(v, "dither")?),
    };
    let mono = p.b("monochrome");
    let linear = p.b("linear");
    let cell = p.len("size") as f32;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let chunky = cell > 1.5;
    // Threshold tiles are laid in document pixels (so region renders match).
    let (tox, toy) = if chunky { (0, 0) } else { doc_px_origin(layer) };
    let (tox, toy) = (tox.rem_euclid(BN as i64) as usize, toy.rem_euclid(BN as i64) as usize);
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
    let lin = |v: f32| if linear { srgb_to_linear_fast(v.clamp(0.0, 1.0)) } else { v.clamp(0.0, 1.0) };
    let lv_enc: Vec<f32> = (0..levels).map(|k| k as f32 / (levels - 1) as f32).collect();
    let lv_tab: Vec<f32> = lv_enc.iter().map(|&e| lin(e)).collect();
    let mid_tab: Vec<f32> = lv_tab.windows(2).map(|w| 0.5 * (w[0] + w[1])).collect();

    let pal: Vec<[f32; 3]> = match &palette {
        Some(cs) => cs.iter().map(|c| [lin(c.r), lin(c.g), lin(c.b)]).collect(),
        None => Vec::new(),
    };
    let pal_enc: Vec<[f32; 3]> =
        palette.as_ref().map(|cs| cs.iter().map(|c| [c.r, c.g, c.b]).collect()).unwrap_or_default();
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
    let two_level = levels == 2;
    let quant_idx = |v: f32, t: f32| -> usize {
        if two_level {
            usize::from(v > t)
        } else {
            let k = lv_tab.partition_point(|&x| x <= v).saturating_sub(1).min(levels - 2);
            let (lo, hi) = (lv_tab[k], lv_tab[k + 1]);
            if v > lo + (hi - lo) * t { k + 1 } else { k }
        }
    };

    match method.as_str() {
        "ordered" | "blue_noise" => {
            let bn = doodla_core::image::blue_noise();
            let ordered = method == "ordered";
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
            par::rows_mut(&mut work.data, ww * 4, |y, row| {
                for x in 0..ww {
                    let q = &mut row[x * 4..x * 4 + 4];
                    let a = q[3];
                    let u = unpremul(q);
                    let mut c = [lin(u[0]), lin(u[1]), lin(u[2])];
                    if mono {
                        let l =
                            if linear { luma(c[0], c[1], c[2]) } else { 0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2] };
                        c = [l, l, l];
                    }
                    let (tx, ty) = (x + tox, y + toy);
                    let t = |ch: usize| {
                        if ordered { bayer8(tx, ty) } else { bn[((ty + ch * 23) % BN) * BN + (tx + ch * 41) % BN] }
                    };
                    let out = if pal.is_empty() {
                        if mono {
                            let v = lv_enc[quant_idx(c[0], t(0))];
                            [v, v, v]
                        } else if ordered {
                            let th = t(0);
                            [lv_enc[quant_idx(c[0], th)], lv_enc[quant_idx(c[1], th)], lv_enc[quant_idx(c[2], th)]]
                        } else {
                            [
                                lv_enc[quant_idx(c[0], t(0))],
                                lv_enc[quant_idx(c[1], t(1))],
                                lv_enc[quant_idx(c[2], t(2))],
                            ]
                        }
                    } else {
                        let o = (t(0) - 0.5) * spread;
                        pal_enc[nearest([c[0] + o, c[1] + o, c[2] + o])]
                    };
                    q[0] = out[0] * a;
                    q[1] = out[1] * a;
                    q[2] = out[2] * a;
                }
            });
        }
        _ => {
            let atk = method == "atkinson";
            if pal.is_empty() {
                // Independent per-channel serpentine error diffusion: RGB channels run in
                // parallel with bit-for-bit identical output for any thread count.
                let src = &work.data;
                if mono {
                    let mut plane = vec![0.0f32; ww * wh];
                    par::rows_mut(&mut plane, ww, |y, row| {
                        let srow = &src[y * ww * 4..(y + 1) * ww * 4];
                        for x in 0..ww {
                            let u = unpremul(&srow[x * 4..x * 4 + 4]);
                            let c = [lin(u[0]), lin(u[1]), lin(u[2])];
                            row[x] = if linear {
                                luma(c[0], c[1], c[2])
                            } else {
                                0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
                            };
                        }
                    });
                    let idx = diffuse_plane(&mut plane, ww, wh, atk, &lv_tab, &mid_tab);
                    par::rows_mut(&mut work.data, ww * 4, |y, row| {
                        let irow = &idx[y * ww..(y + 1) * ww];
                        for x in 0..ww {
                            let q = &mut row[x * 4..x * 4 + 4];
                            let v = lv_enc[irow[x] as usize] * q[3];
                            q[0] = v;
                            q[1] = v;
                            q[2] = v;
                        }
                    });
                } else {
                    let indices: Vec<Vec<u8>> = par::map(3, |ch| {
                        let mut pl = vec![0.0f32; ww * wh];
                        for (dst, q) in pl.iter_mut().zip(src.chunks_exact(4)) {
                            let a = q[3];
                            let u = if a > 1e-6 { q[ch] / a } else { 0.0 };
                            *dst = lin(u);
                        }
                        diffuse_plane(&mut pl, ww, wh, atk, &lv_tab, &mid_tab)
                    });
                    let (i0, i1, i2) = (&indices[0], &indices[1], &indices[2]);
                    par::rows_mut(&mut work.data, ww * 4, |y, row| {
                        let off = y * ww;
                        for x in 0..ww {
                            let q = &mut row[x * 4..x * 4 + 4];
                            let a = q[3];
                            q[0] = lv_enc[i0[off + x] as usize] * a;
                            q[1] = lv_enc[i1[off + x] as usize] * a;
                            q[2] = lv_enc[i2[off + x] as usize] * a;
                        }
                    });
                }
            } else {
                // Palette error diffusion: channels couple through nearest palette entry.
                let mut px = vec![[0.0f32; 3]; ww * wh];
                let src = &work.data;
                par::rows_mut(&mut px, ww, |y, row| {
                    let srow = &src[y * ww * 4..(y + 1) * ww * 4];
                    for x in 0..ww {
                        let u = unpremul(&srow[x * 4..x * 4 + 4]);
                        let c = [lin(u[0]), lin(u[1]), lin(u[2])];
                        row[x] = if mono {
                            let l = if linear {
                                luma(c[0], c[1], c[2])
                            } else {
                                0.299 * c[0] + 0.587 * c[1] + 0.114 * c[2]
                            };
                            [l, l, l]
                        } else {
                            c
                        };
                    }
                });
                let taps: &[(isize, isize, f32)] = if atk {
                    &[(1, 0, 0.125), (2, 0, 0.125), (-1, 1, 0.125), (0, 1, 0.125), (1, 1, 0.125), (0, 2, 0.125)]
                } else {
                    &[(1, 0, 7.0 / 16.0), (-1, 1, 3.0 / 16.0), (0, 1, 5.0 / 16.0), (1, 1, 1.0 / 16.0)]
                };
                let mut pidx = vec![0usize; ww * wh];
                for y in 0..wh {
                    let rev = y % 2 == 1;
                    for xi in 0..ww {
                        let x = if rev { ww - 1 - xi } else { xi };
                        let i = y * ww + x;
                        let c = px[i];
                        let k = nearest(c);
                        let q = pal[k];
                        pidx[i] = k;
                        let err = [c[0] - q[0], c[1] - q[1], c[2] - q[2]];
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
                par::rows_mut(&mut work.data, ww * 4, |y, row| {
                    let irow = &pidx[y * ww..(y + 1) * ww];
                    for x in 0..ww {
                        let q = &mut row[x * 4..x * 4 + 4];
                        let a = q[3];
                        let out = pal_enc[irow[x]];
                        q[0] = out[0] * a;
                        q[1] = out[1] * a;
                        q[2] = out[2] * a;
                    }
                });
            }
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
        std::mem::swap(&mut layer.data, &mut work.data);
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Cells: pixelate, mosaic, crystallize

/// Averages the layer over cells (`ids` per pixel, `n` cells), in linear light.
/// Uses deterministic fixed row bands so results are identical for any thread count.
fn cell_means(layer: &Layer, ids: &[u32], n: usize) -> Vec<[f32; 4]> {
    let (w, h) = (layer.width, layer.height);
    if n == 0 || w == 0 || h == 0 {
        return vec![[0.0; 4]; n];
    }
    const BAND: usize = 64;
    let nb = h.div_ceil(BAND);
    let data = &layer.data;
    let partials: Vec<(usize, Vec<[f64; 5]>)> = par::map(nb, |b| {
        let y0 = b * BAND;
        let y1 = (y0 + BAND).min(h);
        let start = y0 * w;
        let end = y1 * w;
        let band_ids = &ids[start..end];
        let mut lo = usize::MAX;
        let mut hi = 0usize;
        for &id in band_ids {
            if id != u32::MAX {
                let u = id as usize;
                lo = lo.min(u);
                hi = hi.max(u);
            }
        }
        if lo == usize::MAX {
            return (0, Vec::new());
        }
        let mut local = vec![[0.0f64; 5]; hi - lo + 1];
        for (idx, &id) in band_ids.iter().enumerate() {
            if id == u32::MAX {
                continue;
            }
            let p = &data[(start + idx) * 4..(start + idx) * 4 + 4];
            let a = p[3];
            let (r, g, bl) = if a > 0.0 && a != 1.0 {
                let inv = 1.0 / a;
                (
                    srgb_to_linear_fast(p[0] * inv) * a,
                    srgb_to_linear_fast(p[1] * inv) * a,
                    srgb_to_linear_fast(p[2] * inv) * a,
                )
            } else {
                (srgb_to_linear_fast(p[0]), srgb_to_linear_fast(p[1]), srgb_to_linear_fast(p[2]))
            };
            let s = &mut local[id as usize - lo];
            s[0] += r as f64;
            s[1] += g as f64;
            s[2] += bl as f64;
            s[3] += a as f64;
            s[4] += 1.0;
        }
        (lo, local)
    });
    let mut sums = vec![[0.0f64; 5]; n];
    for (lo, local) in partials {
        for (k, s) in local.into_iter().enumerate() {
            if s[4] > 0.0 {
                let dst = &mut sums[lo + k];
                for c in 0..5 {
                    dst[c] += s[c];
                }
            }
        }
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

#[inline]
fn hex_cell(px: f32, py: f32, inv_r: f32) -> (i64, i64) {
    let q = (0.577_350_26 * px - py * (1.0 / 3.0)) * inv_r;
    let rr = (2.0 / 3.0 * py) * inv_r;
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
}

fn pixelate(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let size = (p.len("size") as f32).max(1.0);
    let hex = p.s("shape") == "hexagon";
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let (ox, oy) = doc_to_px(layer, 0.0, 0.0);
    let inv_size = 1.0 / size;
    let inv_r = 3f32.sqrt() * inv_size;
    let (i0, j0, gw, gh) = if hex {
        let corners = [
            hex_cell(0.5 - ox, 0.5 - oy, inv_r),
            hex_cell(w as f32 - 0.5 - ox, 0.5 - oy, inv_r),
            hex_cell(0.5 - ox, h as f32 - 0.5 - oy, inv_r),
            hex_cell(w as f32 - 0.5 - ox, h as f32 - 0.5 - oy, inv_r),
        ];
        let imin = corners.iter().map(|c| c.0).min().unwrap() - 3;
        let imax = corners.iter().map(|c| c.0).max().unwrap() + 3;
        let jmin = corners.iter().map(|c| c.1).min().unwrap() - 3;
        let jmax = corners.iter().map(|c| c.1).max().unwrap() + 3;
        (imin, jmin, (imax - imin + 1) as usize, (jmax - jmin + 1) as usize)
    } else {
        let imin = ((0.5 - ox) * inv_size).floor() as i64;
        let imax = ((w as f32 - 0.5 - ox) * inv_size).floor() as i64;
        let jmin = ((0.5 - oy) * inv_size).floor() as i64;
        let jmax = ((h as f32 - 0.5 - oy) * inv_size).floor() as i64;
        (imin, jmin, (imax - imin + 1) as usize, (jmax - jmin + 1) as usize)
    };
    let mut ids = vec![0u32; w * h];
    par::rows_mut(&mut ids, w, |y, row| {
        let py = y as f32 + 0.5 - oy;
        if hex {
            for (x, dst) in row.iter_mut().enumerate() {
                let (i, j) = hex_cell(x as f32 + 0.5 - ox, py, inv_r);
                *dst = ((j - j0) as usize * gw + (i - i0) as usize) as u32;
            }
        } else {
            let j = ((py * inv_size).floor() as i64 - j0) as usize * gw;
            for (x, dst) in row.iter_mut().enumerate() {
                let i = ((x as f32 + 0.5 - ox) * inv_size).floor() as i64 - i0;
                *dst = (j + i as usize) as u32;
            }
        }
    });
    let means = cell_means(layer, &ids, gw * gh);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let irow = &ids[y * w..(y + 1) * w];
        for x in 0..w {
            row[x * 4..x * 4 + 4].copy_from_slice(&means[irow[x] as usize]);
        }
    });
    Ok(Value::None)
}

/// Precomputed jittered-grid Voronoi sites over the image bounds plus margin.
struct CellGrid {
    size: f32,
    inv_size: f32,
    jitter: f32,
    ox: f32,
    oy: f32,
    i0: i64,
    j0: i64,
    gw: usize,
    gh: usize,
    sites: Vec<[f32; 2]>,
}

impl CellGrid {
    fn build(size: f32, jitter: f32, seed: u64, ox: f32, oy: f32, w: usize, h: usize) -> Self {
        let inv_size = 1.0 / size;
        let ci_min = ((0.5 - ox) * inv_size).floor() as i64;
        let ci_max = ((w as f32 - 0.5 - ox) * inv_size).floor() as i64;
        let cj_min = ((0.5 - oy) * inv_size).floor() as i64;
        let cj_max = ((h as f32 - 0.5 - oy) * inv_size).floor() as i64;
        // Pad by 3 cells on every side so 5x5 queries around any pixel and 3x3 queries
        // around any winning site stay strictly in bounds.
        let i0 = ci_min - 3;
        let j0 = cj_min - 3;
        let gw = (ci_max - ci_min + 7) as usize;
        let gh = (cj_max - cj_min + 7) as usize;
        let mut sites = vec![[0.0f32; 2]; gw * gh];
        for gj in 0..gh {
            let j = j0 + gj as i64;
            let row = &mut sites[gj * gw..(gj + 1) * gw];
            for (gi, dst) in row.iter_mut().enumerate() {
                let i = i0 + gi as i64;
                let hsh = rng::hash3(seed, i, j, 5);
                let u = rng::unit_f32(hsh) - 0.5;
                let v = rng::unit_f32(rng::mix64(hsh)) - 0.5;
                *dst = [ox + (i as f32 + 0.5 + jitter * u) * size, oy + (j as f32 + 0.5 + jitter * v) * size];
            }
        }
        Self { size, inv_size, jitter, ox, oy, i0, j0, gw, gh, sites }
    }

    #[inline]
    fn nearest(&self, px: f32, py: f32) -> (usize, usize, [f32; 2]) {
        let fx = (px - self.ox) * self.inv_size;
        let fy = (py - self.oy) * self.inv_size;
        let ci = fx.floor();
        let cj = fy.floor();
        let gi = (ci as i64 - self.i0) as usize;
        let gj = (cj as i64 - self.j0) as usize;
        let (x0, x1, y0, y1) = if self.jitter <= 0.5 {
            (gi - 1, gi + 1, gj - 1, gj + 1)
        } else {
            let rx = if fx - ci < 0.5 { (gi - 2, gi + 1) } else { (gi - 1, gi + 2) };
            let ry = if fy - cj < 0.5 { (gj - 2, gj + 1) } else { (gj - 1, gj + 2) };
            (rx.0, rx.1, ry.0, ry.1)
        };
        let mut best_d = f32::INFINITY;
        let mut best_i = gi;
        let mut best_j = gj;
        let mut best_s = [0.0f32; 2];
        for sy in y0..=y1 {
            let base = sy * self.gw;
            for sx in x0..=x1 {
                let s = self.sites[base + sx];
                let dx = s[0] - px;
                let dy = s[1] - py;
                let d = dx * dx + dy * dy;
                if d < best_d {
                    best_d = d;
                    best_i = sx;
                    best_j = sy;
                    best_s = s;
                }
            }
        }
        (best_i, best_j, best_s)
    }

    #[inline]
    fn nearest_and_edge(&self, px: f32, py: f32) -> (u32, f32) {
        let (bi, bj, a) = self.nearest(px, py);
        let id = (bj * self.gw + bi) as u32;
        let (x0, x1, y0, y1) = if self.jitter <= 0.5 {
            (bi - 1, bi + 1, bj - 1, bj + 1)
        } else {
            let gi = (((px - self.ox) * self.inv_size).floor() as i64 - self.i0) as usize;
            let gj = (((py - self.oy) * self.inv_size).floor() as i64 - self.j0) as usize;
            (gi - 2, gi + 2, gj - 2, gj + 2)
        };
        let mut edge = f32::INFINITY;
        for sy in y0..=y1 {
            let base = sy * self.gw;
            for sx in x0..=x1 {
                if sx == bi && sy == bj {
                    continue;
                }
                let b = self.sites[base + sx];
                let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
                let l2 = dx * dx + dy * dy;
                if l2 < 1e-12 {
                    continue;
                }
                let mx = 0.5 * (a[0] + b[0]);
                let my = 0.5 * (a[1] + b[1]);
                let num = (mx - px) * dx + (my - py) * dy;
                // Only divide by sqrt(l2) if this bisector can beat current `edge`.
                if num <= 0.0 {
                    let d = num / l2.sqrt();
                    edge = edge.min(d);
                } else if !edge.is_finite() || (edge > 0.0 && num * num < edge * edge * l2) {
                    edge = num / l2.sqrt();
                }
            }
        }
        (id, edge)
    }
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
    let size = (p.len("size") as f32).max(1.0);
    let jitter = p.f("jitter") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let (ox, oy) = doc_to_px(layer, 0.0, 0.0);
    let grid = CellGrid::build(size, jitter, seed, ox, oy, w, h);
    let mut ids = vec![0u32; w * h];
    par::rows_mut(&mut ids, w, |y, row| {
        let py = y as f32 + 0.5;
        for (x, dst) in row.iter_mut().enumerate() {
            let (bi, bj, _) = grid.nearest(x as f32 + 0.5, py);
            *dst = (bj * grid.gw + bi) as u32;
        }
    });
    let means = cell_means(layer, &ids, grid.gw * grid.gh);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let irow = &ids[y * w..(y + 1) * w];
        for x in 0..w {
            row[x * 4..x * 4 + 4].copy_from_slice(&means[irow[x] as usize]);
        }
    });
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
    let size = (p.len("size") as f32).max(1.0);
    let jitter = p.f("jitter") as f32;
    let grout = p.len("grout") as f32;
    let gc = p.color("grout_color").premultiplied();
    let var = p.f("variation") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    let (ox, oy) = doc_to_px(layer, 0.0, 0.0);
    let grid = CellGrid::build(size, jitter, seed, ox, oy, w, h);
    let mut ids = vec![0u32; w * h];
    let mut edges = vec![0.0f32; w * h];
    let row_data: Vec<(Vec<u32>, Vec<f32>)> = par::map(h, |y| {
        let py = y as f32 + 0.5;
        let mut r_id = vec![0u32; w];
        let mut r_e = vec![0.0f32; w];
        for x in 0..w {
            let (id, e) = grid.nearest_and_edge(x as f32 + 0.5, py);
            r_id[x] = id;
            r_e[x] = e;
        }
        (r_id, r_e)
    });
    for (y, (r_id, r_e)) in row_data.into_iter().enumerate() {
        ids[y * w..(y + 1) * w].copy_from_slice(&r_id);
        edges[y * w..(y + 1) * w].copy_from_slice(&r_e);
    }
    let mut means = cell_means(layer, &ids, grid.gw * grid.gh);
    // Per-tile color variation, in OKLab lightness and hue, keyed on world cell coords.
    for (k, m) in means.iter_mut().enumerate() {
        let al = m[3];
        if al <= 0.0 {
            continue;
        }
        let ci = grid.i0 + (k % grid.gw) as i64;
        let cj = grid.j0 + (k / grid.gw) as i64;
        let hsh = rng::hash3(seed ^ 0x7111, ci, cj, 0);
        let (a, b, c) =
            (rng::unit_f32(hsh) - 0.5, rng::unit_f32(rng::mix64(hsh)) - 0.5, rng::unit_f32(rng::mix64(hsh ^ 9)) - 0.5);
        let s = Color::from_premultiplied(*m);
        let mut o = s.to_oklab();
        o.l += a * var * 1.2;
        o.a += b * var * 0.3;
        o.b += c * var * 0.3;
        *m = Color::from_oklab(o, al).premultiplied();
    }
    let half_grout = grout * 0.5;
    let rim_span = grid.size * 0.35;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let off = y * w;
        for x in 0..w {
            let i = off + x;
            let e = edges[i];
            let m = means[ids[i] as usize];
            // Sheen: tiles are slightly domed, lighter in the middle, darker at the rim.
            let rim = smoothstep(0.0, rim_span, e - half_grout);
            let shade = 0.88 + 0.16 * rim;
            let t = cover(-e, -half_grout); // 1 inside the tile, 0 in the grout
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

fn luminance_plane_slice(data: &[f32], w: usize, h: usize) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let srow = &data[y * w * 4..(y + 1) * w * 4];
        for (x, dst) in row.iter_mut().enumerate() {
            let q = &srow[x * 4..x * 4 + 4];
            *dst = 0.299 * q[0] + 0.587 * q[1] + 0.114 * q[2];
        }
    });
    out
}

fn luminance_plane(layer: &Layer) -> Vec<f32> {
    luminance_plane_slice(&layer.data, layer.width, layer.height)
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
    blur::gaussian_planes_at::<4>(&mut b, w, h, doc_px_at(layer), sigma, sigma, Edge::Extend);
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
        ParamSpec::angle("light_angle", -2.356).doc("Direction the light comes from, in radians (default: top left)."),
        ParamSpec::float("height", 3.0).range(0.0, 100.0).sweep(0.5, 8.0).doc("Depth of the relief."),
        ParamSpec::length("distance", 1.5)
            .range(0.0, 1e6)
            .sweep(0.5, 6.0)
            .doc("Scale of the relief, in document units."),
        ParamSpec::bool("monochrome", true).doc("Turn the relief gray (True) or shade the original colors (False)."),
    ],
    run: gray_emboss,
};

fn gray_emboss(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let ang = p.angle("light_angle") as f32;
    let k = p.f("height") as f32;
    let sigma = (p.len("distance") as f32 * 0.5).max(0.4);
    let keep = !p.b("monochrome");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let mut l = luminance_plane(layer);
    blur::gaussian_planes_at::<1>(&mut l, w, h, doc_px_at(layer), sigma, sigma, Edge::Extend);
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

/// Raw Sobel structure tensor per pixel: `[E, F, G]` interleaved.
fn structure_tensor(data: &[f32], w: usize, h: usize) -> Vec<f32> {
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
                    * 0.25;
                let gy = ((g(xl, yd, c) + 2.0 * g(x, yd, c) + g(xr, yd, c))
                    - (g(xl, yu, c) + 2.0 * g(x, yu, c) + g(xr, yu, c)))
                    * 0.25;
                e += gx * gx;
                f += gx * gy;
                gg += gy * gy;
            }
            row[x * 3..x * 3 + 3].copy_from_slice(&[e, f, gg]);
        }
    });
    t
}

/// Converts a smoothed `[E, F, G]` structure tensor into `(tangent x, tangent y, anisotropy)`.
fn tensor_to_orient(t: &[f32], w: usize, h: usize) -> Vec<[f32; 3]> {
    let mut out = vec![[0.0f32; 3]; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let trow = &t[y * w * 3..(y + 1) * w * 3];
        for (x, dst) in row.iter_mut().enumerate() {
            let s = &trow[x * 3..x * 3 + 3];
            let (e, f, g) = (s[0], s[1], s[2]);
            let root = ((e - g) * (e - g) + 4.0 * f * f).sqrt();
            let l1 = 0.5 * (e + g + root);
            let l2 = 0.5 * (e + g - root);
            let (tx, ty) = (l1 - e, -f);
            let len = (tx * tx + ty * ty).sqrt();
            let (tx, ty) = if len > 1e-12 { (tx / len, ty / len) } else { (0.0, 1.0) };
            let a = if l1 + l2 > 1e-12 { (l1 - l2) / (l1 + l2) } else { 0.0 };
            *dst = [tx, ty, a];
        }
    });
    out
}

/// Smoothed structure tensor per pixel: `(tangent x, tangent y, anisotropy)`.
fn orientation(data: &[f32], w: usize, h: usize, sigma: f32) -> Vec<[f32; 3]> {
    let mut t = structure_tensor(data, w, h);
    blur::gaussian_planes::<3>(&mut t, w, h, sigma, sigma, Edge::Extend);
    tensor_to_orient(&t, w, h)
}

/// One canonical unit-disc sample for the 8-sector polynomial Kuwahara filter, with
/// sparse pre-normalized sector weights (each sector's weights sum to 1 across all taps).
struct KuwTap {
    vx: f32,
    vy: f32,
    n: u8,
    sectors: [u8; 8],
    weights: [f32; 8],
}

fn kuwahara_taps() -> &'static [KuwTap] {
    static TAPS: OnceLock<Vec<KuwTap>> = OnceLock::new();
    TAPS.get_or_init(|| {
        const N: usize = 8;
        let zeta = 0.33f32;
        let s = (std::f32::consts::PI / N as f32).sin();
        let eta = (zeta + (std::f32::consts::PI / N as f32).cos()) / (s * s);
        let pi = std::f32::consts::PI;

        // 17-tap 8-fold symmetric quadrature: center + 8 inner (r=0.42) + 8 outer (r=0.78),
        // weighted by annulus area, paired with a prefiltered moment buffer (sigma ~ 0.24*R).
        let mut pts: Vec<(f32, f32, f32)> = Vec::with_capacity(17);
        pts.push((0.0, 0.0, pi * 0.22 * 0.22));
        let rings: &[(f32, usize, f32, f32, f32)] = &[(0.42, 8, 0.0, 0.22, 0.60), (0.78, 8, 0.0, 0.60, 0.96)];
        for &(r, count, phase, r0, r1) in rings {
            let area = pi * (r1 * r1 - r0 * r0) / count as f32;
            for i in 0..count {
                let a = (i as f32 + phase) * (2.0 * pi / count as f32);
                pts.push((r * a.cos(), r * a.sin(), area));
            }
        }

        let mut raw: Vec<(f32, f32, [f32; N])> = Vec::with_capacity(pts.len());
        let mut sector_sum = [0.0f32; N];
        for &(vx, vy, area) in &pts {
            let r2 = vx * vx + vy * vy;
            let mut wk = [0.0f32; N];
            let (vxx, vyy) = (zeta - eta * vx * vx, zeta - eta * vy * vy);
            let z0 = (vy + vxx).max(0.0);
            let z2 = (-vx + vyy).max(0.0);
            let z4 = (-vy + vxx).max(0.0);
            let z6 = (vx + vyy).max(0.0);
            wk[0] = z0 * z0;
            wk[2] = z2 * z2;
            wk[4] = z4 * z4;
            wk[6] = z6 * z6;
            let (ux, uy) = (std::f32::consts::FRAC_1_SQRT_2 * (vx - vy), std::f32::consts::FRAC_1_SQRT_2 * (vx + vy));
            let (uxx, uyy) = (zeta - eta * ux * ux, zeta - eta * uy * uy);
            let z1 = (uy + uxx).max(0.0);
            let z3 = (-ux + uyy).max(0.0);
            let z5 = (-uy + uxx).max(0.0);
            let z7 = (ux + uyy).max(0.0);
            wk[1] = z1 * z1;
            wk[3] = z3 * z3;
            wk[5] = z5 * z5;
            wk[7] = z7 * z7;
            let sum: f32 = wk.iter().sum();
            let u = 1.0 - r2;
            let g = (u * u * u) * area / sum.max(1e-12);
            for k in 0..N {
                wk[k] *= g;
                sector_sum[k] += wk[k];
            }
            raw.push((vx, vy, wk));
        }

        raw.into_iter()
            .map(|(vx, vy, wk)| {
                let mut sectors = [0u8; 8];
                let mut weights = [0.0f32; 8];
                let mut n = 0usize;
                for k in 0..N {
                    let wt = wk[k] / sector_sum[k].max(1e-12);
                    if wt > 1e-6 {
                        sectors[n] = k as u8;
                        weights[n] = wt;
                        n += 1;
                    }
                }
                KuwTap { vx, vy, n: n as u8, sectors, weights }
            })
            .collect()
    })
}

/// Exact 2x box downsample of an interleaved 4-channel `[r, g, b, r^2+g^2+b^2]` buffer.
fn downsample_moments4(src: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (nw, nh) = (w.div_ceil(2), h.div_ceil(2));
    let mut dst = vec![0.0f32; nw * nh * 4];
    par::rows_mut(&mut dst, nw * 4, |y, row| {
        let y0 = y * 2;
        let y1 = (y0 + 1).min(h - 1);
        let r0 = &src[y0 * w * 4..(y0 + 1) * w * 4];
        let r1 = &src[y1 * w * 4..(y1 + 1) * w * 4];
        for x in 0..nw {
            let x0 = (x * 2) * 4;
            let x1 = ((x * 2 + 1).min(w - 1)) * 4;
            let o = &mut row[x * 4..x * 4 + 4];
            for c in 0..4 {
                o[c] = 0.25 * (r0[x0 + c] + r0[x1 + c] + r1[x0 + c] + r1[x1 + c]);
            }
        }
    });
    (dst, nw, nh)
}

/// Anisotropic Kuwahara filter with eight polynomially weighted sectors: smooths
/// within regions, keeps edges, and draws strokes along the image's flow.
///
/// Cost is O(1) per pixel independent of `radius`: 17 canonical unit-disc taps with
/// pre-normalized sparse sector weights sample a prefiltered 4-lane `[r, g, b, ||rgb||^2]`
/// moment buffer (downsampled when the prefilter sigma is large), preserving exact
/// within-sector variance at every scale.
fn kuwahara(data: &[f32], w: usize, h: usize, orient: &[[f32; 3]], radius: f32, q: f32) -> Vec<f32> {
    const N: usize = 8;
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let taps = kuwahara_taps();
    // 4-lane SIMD-aligned moment buffer [r, g, b, r^2 + g^2 + b^2] preserves exact
    // within-patch variance (E[||c||^2] - ||E[c]||^2) across mip downsampling and blur.
    let mut moments = vec![0.0f32; w * h * 4];
    par::rows_mut(&mut moments, w * 4, |y, row| {
        let srow = &data[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let c = &srow[x * 4..x * 4 + 3];
            let m = &mut row[x * 4..x * 4 + 4];
            m[0] = c[0];
            m[1] = c[1];
            m[2] = c[2];
            m[3] = c[0] * c[0] + c[1] * c[1] + c[2] * c[2];
        }
    });
    let mut mw = w;
    let mut mh = h;
    let mut scale = 1.0f32;
    let mut sigma = 0.24 * radius;
    while sigma >= 1.8 && mw >= 64 && mh >= 64 {
        let (next, nw, nh) = downsample_moments4(&moments, mw, mh);
        moments = next;
        mw = nw;
        mh = nh;
        scale *= 2.0;
        sigma *= 0.5;
    }
    if sigma >= 0.45 {
        blur::gaussian_planes::<4>(&mut moments, mw, mh, sigma, sigma, Edge::Extend);
    }

    let inv_scale = 1.0 / scale;
    let max_x = (mw - 1) as f32;
    let max_y = (mh - 1) as f32;
    let nearest = sigma >= 0.85;
    let half_q = 0.5 * q;
    let fast_q_pow: Option<i32> =
        if (half_q - half_q.round()).abs() < 1e-5 { Some(half_q.round() as i32) } else { None };
    let mut out = vec![0.0f32; w * h * 4];
    par::rows_mut(&mut out, w * 4, |y, row| {
        let cy = (y as f32 + 0.5) * inv_scale - 0.5;
        let orow = &orient[y * w..(y + 1) * w];
        let src_row = &data[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let cx = (x as f32 + 0.5) * inv_scale - 0.5;
            let [tx, ty, an] = orow[x];
            let stretch = (1.0 + an).clamp(0.5, 2.0);
            let a = radius * stretch * inv_scale;
            let b = radius / stretch * inv_scale;
            let (ax, ay) = (a * tx, a * ty);
            let (bx, by) = (-b * ty, b * tx);

            let mut sec = [[0.0f32; 4]; N];
            if nearest {
                for tap in taps {
                    let ix = (cx + ax * tap.vx + bx * tap.vy + 0.5).clamp(0.0, max_x) as usize;
                    let iy = (cy + ay * tap.vx + by * tap.vy + 0.5).clamp(0.0, max_y) as usize;
                    let idx = (iy * mw + ix) * 4;
                    let m0 = moments[idx];
                    let m1 = moments[idx + 1];
                    let m2 = moments[idx + 2];
                    let m3 = moments[idx + 3];
                    let n = tap.n as usize;
                    for j in 0..n {
                        let s = &mut sec[tap.sectors[j] as usize];
                        let wt = tap.weights[j];
                        s[0] += wt * m0;
                        s[1] += wt * m1;
                        s[2] += wt * m2;
                        s[3] += wt * m3;
                    }
                }
            } else {
                for tap in taps {
                    let sx = (cx + ax * tap.vx + bx * tap.vy).clamp(0.0, max_x);
                    let sy = (cy + ay * tap.vx + by * tap.vy).clamp(0.0, max_y);
                    let x0 = sx as usize;
                    let y0 = sy as usize;
                    let x1 = (x0 + 1).min(mw - 1);
                    let y1 = (y0 + 1).min(mh - 1);
                    let fx = sx - x0 as f32;
                    let fy = sy - y0 as f32;
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    let i00 = (y0 * mw + x0) * 4;
                    let i10 = (y0 * mw + x1) * 4;
                    let i01 = (y1 * mw + x0) * 4;
                    let i11 = (y1 * mw + x1) * 4;
                    let m0 = moments[i00] * w00 + moments[i10] * w10 + moments[i01] * w01 + moments[i11] * w11;
                    let m1 = moments[i00 + 1] * w00
                        + moments[i10 + 1] * w10
                        + moments[i01 + 1] * w01
                        + moments[i11 + 1] * w11;
                    let m2 = moments[i00 + 2] * w00
                        + moments[i10 + 2] * w10
                        + moments[i01 + 2] * w01
                        + moments[i11 + 2] * w11;
                    let m3 = moments[i00 + 3] * w00
                        + moments[i10 + 3] * w10
                        + moments[i01 + 3] * w01
                        + moments[i11 + 3] * w11;
                    let n = tap.n as usize;
                    for j in 0..n {
                        let s = &mut sec[tap.sectors[j] as usize];
                        let wt = tap.weights[j];
                        s[0] += wt * m0;
                        s[1] += wt * m1;
                        s[2] += wt * m2;
                        s[3] += wt * m3;
                    }
                }
            }

            let mut acc = [0.0f32; 3];
            let mut asum = 0.0f32;
            let mut best_var = f32::INFINITY;
            let mut best_col = [0.0f32; 3];
            for s in &sec {
                let var = (s[3] - (s[0] * s[0] + s[1] * s[1] + s[2] * s[2])).max(0.0);
                if var < best_var {
                    best_var = var;
                    best_col = [s[0], s[1], s[2]];
                }
                let v = var * 1600.0;
                let p = match fast_q_pow {
                    Some(4) => {
                        let v2 = v * v;
                        v2 * v2
                    }
                    Some(5) => {
                        let v2 = v * v;
                        v2 * v2 * v
                    }
                    Some(e) => v.powi(e),
                    None => v.powf(half_q),
                };
                let alpha = 1.0 / (1.0 + p);
                asum += alpha;
                acc[0] += alpha * s[0];
                acc[1] += alpha * s[1];
                acc[2] += alpha * s[2];
            }
            let px = &mut row[x * 4..x * 4 + 4];
            if asum > 1e-30 && asum.is_finite() {
                let inv = 1.0 / asum;
                px[0] = acc[0] * inv;
                px[1] = acc[1] * inv;
                px[2] = acc[2] * inv;
            } else {
                px[0] = best_col[0];
                px[1] = best_col[1];
                px[2] = best_col[2];
            }
            px[3] = src_row[x * 4 + 3];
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
        ParamSpec::angle("light_angle", -2.356).doc("Direction the light comes from, for the ridges, in radians."),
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
        inv_hw2: f32,
        phase: f32,
        order: u64,
    }
    let spacing = brush * 0.9;
    let inv_spacing = 1.0 / spacing;
    let (gw, gh) = ((w as f32 * inv_spacing).ceil() as i64 + 1, (h as f32 * inv_spacing).ceil() as i64 + 1);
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
        let hw = brush * (0.5 + 0.25 * u(5));
        let (sa, ca) = a.sin_cos();
        Stroke {
            c,
            d: [ca, sa],
            hl: length * (0.35 + 0.3 * u(4)),
            inv_hw2: 1.0 / (hw * hw),
            phase: u(6) * 100.0,
            order: rng::mix64(hsh ^ 7),
        }
    });
    let reach = ((length * 0.65 + brush) * inv_spacing).ceil() as i64 + 1;
    let inv_groove = 1.0 / (brush / 5.0).max(0.8);
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let py = y as f32 + 0.5;
        let cj = (py * inv_spacing) as i64;
        let j0 = (cj - reach).max(0);
        let j1 = (cj + reach).min(gh - 1);
        for (x, o) in row.iter_mut().enumerate() {
            let px = x as f32 + 0.5;
            let ci = (px * inv_spacing) as i64;
            let i0 = (ci - reach).max(0);
            let i1 = (ci + reach).min(gw - 1);
            let mut has_best = false;
            let mut best_order = 0u64;
            let mut best_val = 0.4f32;
            for j in j0..=j1 {
                let base = (j * gw) as usize;
                for i in i0..=i1 {
                    let st = &strokes[base + i as usize];
                    if has_best && best_order > st.order {
                        continue;
                    }
                    let rx = px - st.c[0];
                    let ry = py - st.c[1];
                    let u = rx * st.d[0] + ry * st.d[1];
                    let v = -rx * st.d[1] + ry * st.d[0];
                    // A capsule with slightly rounded ends; test squared radius to skip sqrt.
                    let du = (u.abs() - st.hl).max(0.0);
                    let rr2 = (du * du + v * v) * st.inv_hw2;
                    if rr2 >= 1.0 {
                        continue;
                    }
                    // Bristle grooves across the stroke, ridged edges, thinning tail.
                    let t = v * inv_groove + st.phase;
                    let g = 0.5 + 0.3 * (t * std::f32::consts::PI).sin() + 0.2 * (t * 2.31 + st.phase * 0.7).sin();
                    let edge = 0.55 + 0.45 * rr2 * rr2;
                    let tail = 1.0 - 0.5 * smoothstep(-st.hl, st.hl, u);
                    has_best = true;
                    best_order = st.order;
                    best_val = (0.35 + 0.65 * g) * edge * tail;
                }
            }
            *o = best_val;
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
    let la = p.angle("light_angle") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let s1 = (r * 0.4).max(1.5);
    let mut tensor = structure_tensor(&layer.data, w, h);
    blur::gaussian_planes::<3>(&mut tensor, w, h, s1, s1, Edge::Extend);
    let orient = tensor_to_orient(&tensor, w, h);
    let mut out = kuwahara(&layer.data, w, h, &orient, r, q);
    if relief > 0.0 {
        // Strokes follow broad forms: smooth the same structure tensor further
        // (Gaussian semigroup) and ease to a steady diagonal where direction is weak.
        let s2 = (r * 2.0).max(3.0);
        let ds = (s2 * s2 - s1 * s1).max(0.0).sqrt();
        if ds > 0.25 {
            blur::gaussian_planes::<3>(&mut tensor, w, h, ds, ds, Edge::Extend);
        }
        let mut flow = tensor_to_orient(&tensor, w, h);
        let d0 = [std::f32::consts::FRAC_1_SQRT_2, -std::f32::consts::FRAC_1_SQRT_2];
        par::rows_mut(&mut flow, w, |_, row| {
            for v in row.iter_mut() {
                let [tx, ty, an] = *v;
                let (tx, ty) = if tx * d0[0] + ty * d0[1] < 0.0 { (-tx, -ty) } else { (tx, ty) };
                let k = smoothstep(0.05, 0.4, an);
                let (vx, vy) = (tx * k + d0[0] * (1.0 - k), ty * k + d0[1] * (1.0 - k));
                let l = (vx * vx + vy * vy).sqrt().max(1e-6);
                *v = [vx / l, vy / l, an];
            }
        });
        let tex = stroke_relief(w, h, &flow, r * 1.6, r * slen, seed);
        let (ly, lx) = la.sin_cos();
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
        ParamSpec::color("ink_color", "#1a1614").doc("Line color."),
    ],
    run: cartoon,
};

fn cartoon(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let levels = p.i("levels") as f32;
    let sm = (p.len("smooth") as f32).max(1.0);
    let line = p.len("line") as f32;
    let ls = p.f("line_strength") as f32;
    let sat = p.f("saturation") as f32;
    let ink = linear_rgb(p.color("ink_color"));
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let orient = orientation(&layer.data, w, h, (sm * 0.5).max(1.5));
    let flat = kuwahara(&layer.data, w, h, &orient, sm, 10.0);
    // Ink lines: difference of Gaussians on luminance.
    let mut lines = vec![0.0f32; w * h];
    if line > 0.0 {
        let mut a = luminance_plane_slice(&flat, w, h);
        let s1 = (line * 0.5).max(0.5);
        blur::gaussian_planes::<1>(&mut a, w, h, s1, s1, Edge::Extend);
        let mut b = a.clone();
        // Semigroup: G(s1) * G(sqrt(1.6^2 - 1) * s1) = G(1.6 * s1).
        let ds = (1.6f32 * 1.6 - 1.0).sqrt() * s1;
        blur::gaussian_planes::<1>(&mut b, w, h, ds, ds, Edge::Extend);
        par::rows_mut(&mut lines, w, |y, row| {
            let off = y * w;
            for x in 0..w {
                let d = a[off + x] - b[off + x];
                row[x] = (smoothstep(0.012, 0.045, -d) * ls).min(1.0);
            }
        });
    }
    let n = levels;
    let inv_n = 1.0 / n;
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
            let lin = [srgb_to_linear_fast(c[0]), srgb_to_linear_fast(c[1]), srgb_to_linear_fast(c[2])];
            let mut o = linear_to_oklab(lin[0], lin[1], lin[2]);
            // Soft quantization of lightness: flat bands with narrow ramps.
            let v = o.l * n;
            let base = v.floor();
            let fr = v - base;
            o.l = (base + smoothstep(0.42, 0.58, fr)) * inv_n;
            o.a *= sat;
            o.b *= sat;
            let rgbl = oklab_to_linear(o);
            let k = lines[i];
            let px = &mut row[x * 4..x * 4 + 4];
            for ch in 0..3 {
                let v = rgbl[ch].max(0.0) * (1.0 - k) + ink[ch] * k;
                px[ch] = linear_to_srgb_fast(v).min(1.0) * a;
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
    // Dots sit on a grid of cells in document pixels (`o` is this layer's offset in it).
    let (ox, oy) = doc_px_origin(layer);
    let (ox, oy) = (ox as f32, oy as f32);
    let mut src = layer.data.clone();
    color::to_linear_premul(&mut src);
    blur::gaussian_planes_at::<4>(&mut src, w, h, doc_px_at(layer), size / 3.0, size / 3.0, Edge::Extend);
    let samp = Sampler::new(src, w, h, Edges::Extend, Edges::Extend, 1);
    let cell = size / dens.sqrt();
    const PER: i64 = 2;
    // Dot `k` of cell (i, j): center, radius, color (premultiplied sRGB), priority.
    let dot = |i: i64, j: i64, k: i64| -> ([f32; 2], f32, [f32; 4], u64) {
        let hsh = rng::hash3(seed, i, j, k);
        let u = rng::unit_f32(hsh);
        let v = rng::unit_f32(rng::mix64(hsh ^ 1));
        let c = [(i as f32 + u) * cell - ox, (j as f32 + v) * cell - oy];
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
    let (gi0, gj0) = ((ox / cell).floor() as i64 - reach, (oy / cell).floor() as i64 - reach);
    let gw = (w as f32 / cell).ceil() as i64 + 2 * reach + 2;
    let gh = (h as f32 / cell).ceil() as i64 + 2 * reach + 2;
    type Dot = ([f32; 2], f32, [f32; 4], u64);
    let dots: Vec<Dot> = par::map((gw * gh) as usize, |n| {
        let (i, j) = (gi0 + n as i64 % gw, gj0 + n as i64 / gw);
        (0..PER).map(|k| dot(i, j, k)).collect::<Vec<_>>()
    })
    .concat();
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let py = y as f32 + 0.5;
        let inv_cell = 1.0 / cell;
        let cj = ((py + oy) * inv_cell).floor() as i64;
        let mut cands: Vec<(f32, &Dot)> = Vec::with_capacity(32);
        for x in 0..w {
            let px = x as f32 + 0.5;
            let ci = ((px + ox) * inv_cell).floor() as i64;
            cands.clear();
            for j in cj - reach..=cj + reach {
                let row_off = ((j - gj0) * gw) as usize;
                for i in ci - reach..=ci + reach {
                    let n = (row_off + (i - gi0) as usize) * PER as usize;
                    for d in &dots[n..n + PER as usize] {
                        let dx = d.0[0] - px;
                        let dy = d.0[1] - py;
                        let dist2 = dx * dx + dy * dy;
                        let r1 = d.1 + 1.0;
                        if dist2 < r1 * r1 {
                            cands.push((dist2, d));
                        }
                    }
                }
            }
            if cands.len() > 1 {
                cands.sort_unstable_by_key(|c| c.1.3);
            }
            let under = samp.bilinear(0, px, py);
            let mut out = match bg {
                Some(b) => [b[0] * under[3], b[1] * under[3], b[2] * under[3], b[3] * under[3]],
                None => {
                    let ua = under[3];
                    let inv_a = 0.55 / ua.max(1e-6);
                    [
                        linear_to_srgb_fast(under[0] * inv_a) * ua,
                        linear_to_srgb_fast(under[1] * inv_a) * ua,
                        linear_to_srgb_fast(under[2] * inv_a) * ua,
                        ua,
                    ]
                }
            };
            for &(dist2, d) in &cands {
                let cov = cover(dist2.sqrt(), d.1);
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
    let scale = t / (1.0 - t);
    let layer = ctx.layer()?;
    let w = layer.width;
    par::rows_mut(&mut layer.data, w * 4, |_, row| {
        for px in row.chunks_exact_mut(4) {
            let a = px[3];
            let c = unpremul(px);
            for ch in 0..3 {
                let v = c[ch].clamp(0.0, 1.0);
                px[ch] = if v <= t { v } else { (1.0 - v) * scale } * a;
            }
        }
    });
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
    let inv_curv_scale = 1.0 / (1.0 + curv * 0.25);
    let inv_pitch = 1.0 / pitch;
    // Band-limit: scanlines and phosphor stripes fade out where they would be finer
    // than the pixels can show, so a small preview does not moire.
    let scan = scan * smoothstep(1.5, 3.5, pitch);
    let line_snap = smoothstep(0.0, 0.3, scan);
    let mask = mask * smoothstep(2.5, 5.0, pitch);
    let mut out = vec![0.0f32; w * h * 4];
    par::rows_mut(&mut out, w * 4, |y, row| {
        let ny = (y as f32 + 0.5 - hh) / hh;
        for x in 0..w {
            // Barrel curvature about the center, filled so the edges meet the frame.
            let nx = (x as f32 + 0.5 - hw) / hw;
            let r2 = nx * nx + ny * ny;
            let k = (1.0 + curv * 0.25 * r2) * inv_curv_scale;
            let (ux, uy) = (nx * k, ny * k);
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
            // Sample at the center of this scanline, then shape the beam. Without
            // visible scanlines the picture is not split into lines at all.
            let sp = sy * inv_pitch;
            let line = sp.floor();
            let phase = sp - line - 0.5;
            let c = samp.bilinear(0, sx, sy + ((line + 0.5) * pitch - sy) * line_snap);
            let lum = luma(c[0], c[1], c[2]).clamp(0.0, 1.0);
            let width = 0.2 + 0.22 * lum.sqrt();
            let beam = (-(phase / width).powi(2) * 0.5).exp() / (width * 2.0);
            let beam = 1.0 + (beam.min(2.2) - 1.0) * scan;
            // Aperture grille: R, G, B stripes a third of the pitch wide.
            let sub = (((x as f32 + 0.5) * inv_pitch * 3.0).floor() as i64).rem_euclid(3) as usize;
            let vg = 1.0 - vig * smoothstep(0.4, 2.0, r2);
            let n = 1.0 + noise * (rng::unit_f32(rng::hash3(seed, x as i64, y as i64, 3)) - 0.5) * 2.0;
            let gain = beam * vg * n * inside;
            for ch in 0..3 {
                let m = if ch == sub { 1.0 + mask * 2.0 } else { 1.0 - mask };
                px[ch] = c[ch] * gain * m;
            }
            px[3] = 1.0;
        }
    });
    if glow > 0.0 {
        let sigma = pitch * 1.2;
        if sigma >= 3.0 && w >= 64 && h >= 64 {
            let (gw, gh) = (w.div_ceil(2), h.div_ceil(2));
            let mut small = vec![0.0f32; gw * gh * 3];
            par::rows_mut(&mut small, gw * 3, |y, row| {
                let y0 = y * 2;
                let y1 = (y0 + 1).min(h - 1);
                let r0 = &out[y0 * w * 4..(y0 + 1) * w * 4];
                let r1 = &out[y1 * w * 4..(y1 + 1) * w * 4];
                for x in 0..gw {
                    let x0 = (x * 2) * 4;
                    let x1 = ((x * 2 + 1).min(w - 1)) * 4;
                    let dst = &mut row[x * 3..x * 3 + 3];
                    for ch in 0..3 {
                        dst[ch] = 0.25 * (r0[x0 + ch] + r0[x1 + ch] + r1[x0 + ch] + r1[x1 + ch]);
                    }
                }
            });
            blur::gaussian_planes::<3>(&mut small, gw, gh, sigma * 0.5, sigma * 0.5, Edge::Extend);
            let (mx, my) = ((gw - 1) as f32, (gh - 1) as f32);
            par::rows_mut(&mut out, w * 4, |y, row| {
                let sy = ((y as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, my);
                let y0 = sy as usize;
                let y1 = (y0 + 1).min(gh - 1);
                let fy = sy - y0 as f32;
                for x in 0..w {
                    let sx = ((x as f32 + 0.5) * 0.5 - 0.5).clamp(0.0, mx);
                    let x0 = sx as usize;
                    let x1 = (x0 + 1).min(gw - 1);
                    let fx = sx - x0 as f32;
                    let w00 = (1.0 - fx) * (1.0 - fy);
                    let w10 = fx * (1.0 - fy);
                    let w01 = (1.0 - fx) * fy;
                    let w11 = fx * fy;
                    let i00 = (y0 * gw + x0) * 3;
                    let i10 = (y0 * gw + x1) * 3;
                    let i01 = (y1 * gw + x0) * 3;
                    let i11 = (y1 * gw + x1) * 3;
                    let px = &mut row[x * 4..x * 4 + 4];
                    for ch in 0..3 {
                        let g = small[i00 + ch] * w00
                            + small[i10 + ch] * w10
                            + small[i01 + ch] * w01
                            + small[i11 + ch] * w11;
                        px[ch] += g * glow;
                    }
                }
            });
        } else {
            let mut b = vec![0.0f32; w * h * 3];
            par::rows_mut(&mut b, w * 3, |y, row| {
                let srow = &out[y * w * 4..(y + 1) * w * 4];
                for x in 0..w {
                    row[x * 3..x * 3 + 3].copy_from_slice(&srow[x * 4..x * 4 + 3]);
                }
            });
            blur::gaussian_planes::<3>(&mut b, w, h, sigma, sigma, Edge::Extend);
            par::rows_mut(&mut out, w * 4, |y, row| {
                let brow = &b[y * w * 3..(y + 1) * w * 3];
                for x in 0..w {
                    for ch in 0..3 {
                        row[x * 4 + ch] += brow[x * 3 + ch] * glow;
                    }
                }
            });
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
    // Split directly into only the 5 planes we actually blur:
    // [Y, A] (soft), [Y] (wide luma), [I, Q] (smeared chroma).
    let src = &layer.data;
    let mut soft_ya = vec![0.0f32; w * h * 2];
    let mut wide_y = vec![0.0f32; w * h];
    let mut chroma_iq = vec![0.0f32; w * h * 2];
    par::rows_mut(&mut soft_ya, w * 2, |y, row| {
        let srow = &src[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let q = &srow[x * 4..x * 4 + 4];
            row[x * 2] = 0.299 * q[0] + 0.587 * q[1] + 0.114 * q[2];
            row[x * 2 + 1] = q[3];
        }
    });
    par::rows_mut(&mut wide_y, w, |y, row| {
        let srow = &soft_ya[y * w * 2..(y + 1) * w * 2];
        for x in 0..w {
            row[x] = srow[x * 2];
        }
    });
    par::rows_mut(&mut chroma_iq, w * 2, |y, row| {
        let srow = &src[y * w * 4..(y + 1) * w * 4];
        for x in 0..w {
            let q = &srow[x * 4..x * 4 + 4];
            row[x * 2] = 0.596 * q[0] - 0.274 * q[1] - 0.322 * q[2];
            row[x * 2 + 1] = 0.211 * q[0] - 0.523 * q[1] + 0.312 * q[2];
        }
    });
    // Luma: soft, with a ringing edge boost; chroma: wide horizontal smear.
    let ls = fw / 700.0;
    blur::gaussian_planes::<2>(&mut soft_ya, w, h, ls, 0.3, Edge::Extend);
    blur::gaussian_planes::<1>(&mut wide_y, w, h, ls * 3.0, 0.3, Edge::Extend);
    let cs = fw / 160.0 * bleed.max(0.05);
    blur::gaussian_planes::<2>(&mut chroma_iq, w, h, cs, (cs * 0.08).max(0.3), Edge::Extend);
    let cshift = fw / 260.0 * bleed;
    let noise1 = doodla_core::noise::Noise::new(seed);
    let max_x = (w - 1) as f32;
    let streak_len = (fw / 12.0).max(1.0);
    let inv_streak = 1.0 / streak_len;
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
        let ya_row = &soft_ya[y * w * 2..(y + 1) * w * 2];
        let wy_row = &wide_y[y * w..(y + 1) * w];
        let iq_row = &chroma_iq[y * w * 2..(y + 1) * w * 2];
        for x in 0..w {
            let fx = x as f32 + 0.5 - dx;
            let gx = (fx - 0.5).clamp(0.0, max_x);
            let i0 = gx as usize;
            let i1 = (i0 + 1).min(w - 1);
            let t = gx - i0 as f32;
            let l = ya_row[i0 * 2] + (ya_row[i1 * 2] - ya_row[i0 * 2]) * t;
            let a = ya_row[i0 * 2 + 1] + (ya_row[i1 * 2 + 1] - ya_row[i0 * 2 + 1]) * t;
            let lw = wy_row[i0] + (wy_row[i1] - wy_row[i0]) * t;
            let mut yy = l + (l - lw) * 0.6;

            let cx = (fx - cshift - 0.5).clamp(0.0, max_x);
            let c0 = cx as usize;
            let c1 = (c0 + 1).min(w - 1);
            let ct = cx - c0 as f32;
            let i = (iq_row[c0 * 2] + (iq_row[c1 * 2] - iq_row[c0 * 2]) * ct) * 0.85;
            let q = (iq_row[c0 * 2 + 1] + (iq_row[c1 * 2 + 1] - iq_row[c0 * 2 + 1]) * ct) * 0.85;

            let hsh = rng::hash3(seed, x as i64 / 2, y as i64, 1);
            yy += noise * 0.06 * (rng::unit_f32(hsh) - 0.5);
            // Occasional white streaks across a line.
            let seg = (x as f32 * inv_streak) as i64;
            let sh = rng::hash2(seed ^ 0x5717, y as i64, seg);
            if rng::unit_f32(sh) < noise * 0.012 {
                let pos = (x as f32 - seg as f32 * streak_len) * inv_streak;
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
        for method in ["blue_noise", "ordered", "floyd_steinberg", "atkinson"] {
            let mut l = Layer::filled(64, 64, 1.0, Color::rgb(0.5, 0.5, 0.5));
            let args = vec![
                ("method".to_string(), Value::Str(method.to_string())),
                ("monochrome".to_string(), Value::Bool(true)),
            ];
            reg.call("dither", Target::Layer(&mut l), args, Env::default()).unwrap();
            let mean = l.data.chunks_exact(4).map(|p| p[0]).sum::<f32>() / 4096.0;
            // Encoded 0.5 is about 0.21 linear: about a fifth of the dots are white
            // (Atkinson diffuses 6/8 of the error so mid-tones stay slightly crisper).
            let tol = if method == "atkinson" { 0.08 } else { 0.03 };
            assert!((mean - 0.214).abs() < tol, "{method}: {mean}");
            assert!(l.data.chunks_exact(4).all(|p| p[0] == 0.0 || p[0] == 1.0), "{method}");
        }
    }

    #[test]
    fn blue_noise_is_a_permutation() {
        let m = doodla_core::image::blue_noise();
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
