//! Light: effects that model how lenses, film and air scatter light. All of them work
//! in linear light (with `linear=True`, the default) and add light rather than paint
//! over the image, so they stay plausible on any scene. Where light spills onto
//! transparent parts of a layer it becomes glow paint (its alpha is raised to carry
//! it), so it survives compositing and export and looks the same over black.

use crate::util::{center, doc_px_origin, doc_to_px, frame_px, linear_rgb, luma, smoothstep};
use crate::warp::{Edges, Sampler};
use doodla_core::blur::{self, Edge};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::{Layer, Result, color, par, rng};
use std::f32::consts::{PI, TAU};

/// Adds the light ops.
pub fn register(reg: &mut Registry) {
    for op in [
        BLOOM,
        GLOW,
        HALATION,
        LIGHT_LEAK,
        VIGNETTE,
        CHROMATIC_ABERRATION,
        LIGHT_RAYS,
        ANAMORPHIC_STREAKS,
        SOFT_FOCUS,
        LENS_FLARE,
    ] {
        reg.add(op);
    }
}

const LINEAR: ParamSpec =
    ParamSpec::bool("linear", true).doc("Work in linear light, like real light (true), or on the encoded values.");
const CX: ParamSpec =
    ParamSpec::length("x", 0.0).optional().doc("Center x in document units; defaults to the layer's center.");
const CY: ParamSpec =
    ParamSpec::length("y", 0.0).optional().doc("Center y in document units; defaults to the layer's center.");
const THRESHOLD: ParamSpec = ParamSpec::float("threshold", 0.75)
    .range(0.0, 10.0)
    .sweep(0.3, 1.0)
    .doc("Brightness (0..1, as displayed) above which pixels shed light.");

/// Runs `f` on the layer's pixels in linear light (when `linear`), converting back after.
/// Light that lands where the layer is transparent is then settled into alpha.
fn in_linear(layer: &mut Layer, linear: bool, f: impl FnOnce(&mut [f32], usize, usize)) {
    let (w, h) = (layer.width, layer.height);
    if linear {
        color::to_linear_premul(&mut layer.data);
    }
    f(&mut layer.data, w, h);
    settle_light(&mut layer.data, linear);
    if linear {
        color::to_srgb_premul(&mut layer.data);
    }
}

/// Runs `f` on `d` (`w x h` RGBA) padded with transparent pixels before its first
/// column and row so that its pixel 0 falls on a document pixel that is a multiple
/// of `tile`; `f` also gets that document pixel. Pyramids and half-resolution passes
/// then line up with the document, so a region render matches the full render.
/// `origin` is the document pixel of `d`'s pixel 0 (see `doc_px_origin`).
fn doc_aligned(
    d: &mut [f32],
    w: usize,
    h: usize,
    origin: (i64, i64),
    tile: i64,
    f: impl FnOnce(&mut [f32], usize, usize, (i64, i64)),
) {
    let (px, py) = (origin.0.rem_euclid(tile) as usize, origin.1.rem_euclid(tile) as usize);
    let at = (origin.0 - px as i64, origin.1 - py as i64);
    if (px, py) == (0, 0) {
        f(d, w, h, at);
        return;
    }
    let (pw, ph) = (w + px, h + py);
    let mut buf = vec![0.0f32; pw * ph * 4];
    par::rows_mut(&mut buf, pw * 4, |y, row| {
        if y >= py {
            row[px * 4..].copy_from_slice(&d[(y - py) * w * 4..(y - py + 1) * w * 4]);
        }
    });
    f(&mut buf, pw, ph, at);
    par::rows_mut(d, w * 4, |y, row| {
        row.copy_from_slice(&buf[((y + py) * pw + px) * 4..((y + py) * pw + px + w) * 4]);
    });
}

/// The document alignment [`add_pyramid_scatter_rgb`] needs: its coarsest level (1/32)
/// must start on a whole pixel of that level's grid. The blurs anchor themselves.
const PYRAMID_TILE: i64 = 32;

/// Light cannot ride on zero alpha: compositing and export divide by alpha, so a
/// transparent pixel holding light would drop it. Where a pixel holds more light than
/// its coverage, it becomes glow paint that looks the same over black: its encoded
/// color is the light encoded, and its alpha is that color's brightest channel.
/// `data` is premultiplied, in linear light when `linear`; opaque pixels are untouched.
fn settle_light(data: &mut [f32], linear: bool) {
    par::chunks_mut(data, 4 * 4096, |_, chunk| {
        for px in chunk.chunks_exact_mut(4) {
            let a = px[3];
            if a >= 1.0 {
                continue;
            }
            let m = px[0].max(px[1]).max(px[2]);
            if m <= a + 1e-6 {
                continue;
            }
            let a = a.max(0.0);
            if !linear {
                px[3] = m.min(1.0).max(a);
                continue;
            }
            // Encoded color seen over black, then the linear premultiplied value that
            // encodes back to it under alpha `na`.
            let e = [0, 1, 2].map(|c| color::linear_to_srgb(px[c].max(0.0)));
            let na = e[0].max(e[1]).max(e[2]).min(1.0).max(a);
            for c in 0..3 {
                px[c] = color::srgb_to_linear(e[c] / na) * na;
            }
            px[3] = na;
        }
    });
}

/// A tint color in the working space: linear light when `linear`, else encoded.
fn tint_of(p: &Params, name: &str) -> [f32; 3] {
    let c = p.color(name);
    if p.b("linear") { linear_rgb(c) } else { [c.r, c.g, c.b] }
}

/// The part of each pixel's light above `threshold` (a linear luminance), with a soft
/// knee `knee` (fraction of the threshold) so the cut is not visible.
fn bright_pass(data: &[f32], threshold: f32, knee: f32) -> Vec<f32> {
    let k = (knee * threshold).max(1e-5);
    let mut out = vec![0.0f32; data.len()];
    par::chunks_mut(&mut out, 4 * 4096, |ci, chunk| {
        let base = ci * 4 * 4096;
        for (i, o) in chunk.chunks_exact_mut(4).enumerate() {
            let p = &data[base + i * 4..base + i * 4 + 4];
            let l = luma(p[0], p[1], p[2]);
            if l <= 0.0 {
                continue;
            }
            let c = if l <= threshold - k {
                0.0
            } else if l < threshold + k {
                let d = l - threshold + k;
                d * d / (4.0 * k)
            } else {
                l - threshold
            };
            let s = c / l;
            o[0] = p[0] * s;
            o[1] = p[1] * s;
            o[2] = p[2] * s;
            o[3] = 0.0;
        }
    });
    out
}

/// Smooth physical highlight gate: keeps the full energy of highlights above `threshold`
/// while smoothly extinguishing darker pixels across `knee * threshold`. Returns packed RGB.
fn bright_gate_rgb(data: &[f32], threshold: f32, knee: f32) -> Vec<f32> {
    let k = (knee * threshold).max(1e-5);
    let lo = (threshold - k).max(0.0);
    let hi = threshold + k;
    let n_px = data.len() / 4;
    let mut out = vec![0.0f32; n_px * 3];
    par::chunks_mut(&mut out, 3 * 4096, |ci, chunk| {
        let base_px = ci * 4096;
        for (i, o) in chunk.chunks_exact_mut(3).enumerate() {
            let p = &data[(base_px + i) * 4..(base_px + i) * 4 + 3];
            let l = luma(p[0], p[1], p[2]);
            if l <= lo {
                continue;
            }
            let s = if threshold <= 0.0 { 1.0 } else { smoothstep(lo, hi, l) };
            o[0] = p[0] * s;
            o[1] = p[1] * s;
            o[2] = p[2] * s;
        }
    });
    out
}

/// Extracts packed RGB from an RGBA buffer.
fn extract_rgb(data: &[f32]) -> Vec<f32> {
    let n_px = data.len() / 4;
    let mut out = vec![0.0f32; n_px * 3];
    par::chunks_mut(&mut out, 3 * 4096, |ci, chunk| {
        let base_px = ci * 4096;
        for (i, o) in chunk.chunks_exact_mut(3).enumerate() {
            let p = &data[(base_px + i) * 4..(base_px + i) * 4 + 3];
            o[0] = p[0];
            o[1] = p[1];
            o[2] = p[2];
        }
    });
    out
}

/// Box-halves an RGBA buffer.
fn half(data: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (w2, h2) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = vec![0.0f32; w2 * h2 * 4];
    par::rows_mut(&mut out, w2 * 4, |y, row| {
        let (y0, y1) = (2 * y, (2 * y + 1).min(h - 1));
        for x in 0..w2 {
            let (x0, x1) = (2 * x, (2 * x + 1).min(w - 1));
            for c in 0..4 {
                row[x * 4 + c] = 0.25
                    * (data[(y0 * w + x0) * 4 + c]
                        + data[(y0 * w + x1) * 4 + c]
                        + data[(y1 * w + x0) * 4 + c]
                        + data[(y1 * w + x1) * 4 + c]);
            }
        }
    });
    (out, w2, h2)
}

/// Box-halves a packed RGB buffer.
fn half_rgb(data: &[f32], w: usize, h: usize) -> (Vec<f32>, usize, usize) {
    let (w2, h2) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = vec![0.0f32; w2 * h2 * 3];
    par::rows_mut(&mut out, w2 * 3, |y, row| {
        let (y0, y1) = (2 * y, (2 * y + 1).min(h - 1));
        let r0 = &data[y0 * w * 3..(y0 + 1) * w * 3];
        let r1 = &data[y1 * w * 3..(y1 + 1) * w * 3];
        for x in 0..w2 {
            let (x0, x1) = ((2 * x) * 3, ((2 * x + 1).min(w - 1)) * 3);
            let o = &mut row[x * 3..x * 3 + 3];
            o[0] = 0.25 * (r0[x0] + r0[x1] + r1[x0] + r1[x1]);
            o[1] = 0.25 * (r0[x0 + 1] + r0[x1 + 1] + r1[x0 + 1] + r1[x1 + 1]);
            o[2] = 0.25 * (r0[x0 + 2] + r0[x1 + 2] + r1[x0 + 2] + r1[x1 + 2]);
        }
    });
    (out, w2, h2)
}

/// Adds `gain * tint * src` (a coarser RGBA buffer, upsampled bilinearly) to RGBA `dst`.
fn add_up(dst: &mut [f32], w: usize, h: usize, src: &[f32], w2: usize, h2: usize, gain: f32, tint: [f32; 3]) {
    // `src` is exactly half resolution (its last texel may cover one pixel only).
    let (scale_x, scale_y) = (0.5f32, 0.5f32);
    debug_assert!(w2 * 2 >= w && h2 * 2 >= h);
    par::rows_mut(dst, w * 4, |y, row| {
        let gy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (h2 - 1) as f32);
        let j0 = gy as usize;
        let j1 = (j0 + 1).min(h2 - 1);
        let ty = gy - j0 as f32;
        for x in 0..w {
            let gx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (w2 - 1) as f32);
            let i0 = gx as usize;
            let i1 = (i0 + 1).min(w2 - 1);
            let tx = gx - i0 as f32;
            let r00 = (j0 * w2 + i0) * 4;
            let r01 = (j0 * w2 + i1) * 4;
            let r10 = (j1 * w2 + i0) * 4;
            let r11 = (j1 * w2 + i1) * 4;
            for c in 0..3 {
                let a = src[r00 + c] + (src[r01 + c] - src[r00 + c]) * tx;
                let b = src[r10 + c] + (src[r11 + c] - src[r10 + c]) * tx;
                row[x * 4 + c] += gain * tint[c] * (a + (b - a) * ty);
            }
        }
    });
}

/// Adds a coarser packed-RGB buffer upsampled bilinearly into packed-RGB `dst`.
fn add_up_rgb(dst: &mut [f32], w: usize, h: usize, src: &[f32], w2: usize, h2: usize) {
    // `src` is exactly half resolution (its last texel may cover one pixel only).
    let (scale_x, scale_y) = (0.5f32, 0.5f32);
    debug_assert!(w2 * 2 >= w && h2 * 2 >= h);
    par::rows_mut(dst, w * 3, |y, row| {
        let gy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (h2 - 1) as f32);
        let j0 = gy as usize;
        let j1 = (j0 + 1).min(h2 - 1);
        let ty = gy - j0 as f32;
        let s0 = &src[j0 * w2 * 3..(j0 + 1) * w2 * 3];
        let s1 = &src[j1 * w2 * 3..(j1 + 1) * w2 * 3];
        for x in 0..w {
            let gx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (w2 - 1) as f32);
            let i0 = gx as usize;
            let i1 = (i0 + 1).min(w2 - 1);
            let tx = gx - i0 as f32;
            let (p0, p1) = (i0 * 3, i1 * 3);
            let o = &mut row[x * 3..x * 3 + 3];
            for c in 0..3 {
                let a = s0[p0 + c] + (s0[p1 + c] - s0[p0 + c]) * tx;
                let b = s1[p0 + c] + (s1[p1 + c] - s1[p0 + c]) * tx;
                o[c] += a + (b - a) * ty;
            }
        }
    });
}

/// Adds `gain * tint * src` (a coarser packed-RGB buffer, upsampled bilinearly) to RGBA `dst`.
fn add_up_rgb_to_rgba(
    dst: &mut [f32],
    w: usize,
    h: usize,
    src: &[f32],
    w2: usize,
    h2: usize,
    gain: f32,
    tint: [f32; 3],
) {
    // `src` is exactly half resolution (its last texel may cover one pixel only).
    let (scale_x, scale_y) = (0.5f32, 0.5f32);
    debug_assert!(w2 * 2 >= w && h2 * 2 >= h);
    let gt = [gain * tint[0], gain * tint[1], gain * tint[2]];
    par::rows_mut(dst, w * 4, |y, row| {
        let gy = ((y as f32 + 0.5) * scale_y - 0.5).clamp(0.0, (h2 - 1) as f32);
        let j0 = gy as usize;
        let j1 = (j0 + 1).min(h2 - 1);
        let ty = gy - j0 as f32;
        let s0 = &src[j0 * w2 * 3..(j0 + 1) * w2 * 3];
        let s1 = &src[j1 * w2 * 3..(j1 + 1) * w2 * 3];
        for x in 0..w {
            let gx = ((x as f32 + 0.5) * scale_x - 0.5).clamp(0.0, (w2 - 1) as f32);
            let i0 = gx as usize;
            let i1 = (i0 + 1).min(w2 - 1);
            let tx = gx - i0 as f32;
            let (p0, p1) = (i0 * 3, i1 * 3);
            let o = &mut row[x * 4..x * 4 + 3];
            for c in 0..3 {
                let a = s0[p0 + c] + (s0[p1 + c] - s0[p0 + c]) * tx;
                let b = s1[p0 + c] + (s1[p1 + c] - s1[p0 + c]) * tx;
                o[c] += gt[c] * (a + (b - a) * ty);
            }
        }
    });
}

/// Parallel `acc += wt * src`.
fn add_scaled(acc: &mut [f32], src: &[f32], wt: f32) {
    par::chunks_mut(acc, 4 * 4096, |ci, chunk| {
        let base = ci * 4 * 4096;
        let s = &src[base..base + chunk.len()];
        for (a, &v) in chunk.iter_mut().zip(s) {
            *a += wt * v;
        }
    });
}

/// Sum of Gaussian blurs of `src` at deviations `sigmas` (pixels) with `weights`, for
/// a buffer whose pixel 0 is pixel `at` of its grid over the document.
fn scatter(src: &[f32], w: usize, h: usize, at: (f64, f64), sigmas: &[f32], weights: &[f32]) -> Vec<f32> {
    let mut acc = vec![0.0f32; src.len()];
    for (&s, &wt) in sigmas.iter().zip(weights) {
        let mut b = src.to_vec();
        blur::gaussian_planes_at::<4>(&mut b, w, h, at, s.max(0.3), s.max(0.3), Edge::Transparent);
        add_scaled(&mut acc, &b, wt);
    }
    acc
}

/// Multi-octave optical scatter via a 3-channel RGB mip pyramid: each `(sigma, weight)`
/// blurs at the coarsest level where `sigma` is still at least ~1.3 pixels, then the
/// pyramid collapses upward with bilinear upsampling. Keeps tight cores crisp while wide
/// tails stay fast. Pixel 0 is the document pixel `at`, a multiple of [`PYRAMID_TILE`].
#[allow(clippy::too_many_arguments)]
fn add_pyramid_scatter_rgb(
    dst: &mut [f32],
    src_rgb: &[f32],
    w: usize,
    h: usize,
    at: (i64, i64),
    sigmas: &[f32],
    weights: &[f32],
    gain: f32,
    tint: [f32; 3],
) {
    if gain <= 0.0 || sigmas.is_empty() {
        return;
    }
    let mut max_lvl = 0usize;
    let mut levels = Vec::with_capacity(sigmas.len());
    for &s in sigmas {
        let mut lvl = 0usize;
        let mut s_cur = s.max(0.3);
        let (mut cw, mut ch) = (w, h);
        // By deviation alone (not image size), so a region render picks the same levels.
        while s_cur >= 2.6 && cw >= 2 && ch >= 2 && lvl < 5 {
            s_cur *= 0.5;
            cw = cw.div_ceil(2);
            ch = ch.div_ceil(2);
            lvl += 1;
        }
        max_lvl = max_lvl.max(lvl);
        levels.push((lvl, s_cur));
    }
    let mut mips: Vec<(Vec<f32>, usize, usize)> = Vec::with_capacity(max_lvl + 1);
    mips.push((Vec::new(), w, h));
    let (mut pw, mut ph) = (w, h);
    for k in 1..=max_lvl {
        let prev = if k == 1 { src_rgb } else { &mips[k - 1].0 };
        let (buf, nw, nh) = half_rgb(prev, pw, ph);
        mips.push((buf, nw, nh));
        pw = nw;
        ph = nh;
    }
    let mut accs: Vec<Option<Vec<f32>>> = vec![None; max_lvl + 1];
    for (&(lvl, s_lvl), &wt) in levels.iter().zip(weights) {
        if wt <= 0.0 {
            continue;
        }
        let (mw, mh) = (mips[lvl].1, mips[lvl].2);
        let base = if lvl == 0 { src_rgb } else { &mips[lvl].0 };
        let mut b = base.to_vec();
        let lat = ((at.0 >> lvl) as f64, (at.1 >> lvl) as f64);
        blur::gaussian_planes_at::<3>(&mut b, mw, mh, lat, s_lvl.max(0.3), s_lvl.max(0.3), Edge::Transparent);
        match &mut accs[lvl] {
            Some(a) => add_scaled(a, &b, wt),
            slot => {
                par::chunks_mut(&mut b, 3 * 4096, |_, chunk| chunk.iter_mut().for_each(|v| *v *= wt));
                *slot = Some(b);
            }
        }
    }
    let mut cur: Option<(Vec<f32>, usize, usize)> = None;
    for lvl in (0..=max_lvl).rev() {
        let (mw, mh) = (mips[lvl].1, mips[lvl].2);
        let here = accs[lvl].take();
        cur = match (cur, here) {
            (None, None) => None,
            (None, Some(hbuf)) => Some((hbuf, mw, mh)),
            (Some((cbuf, cw, ch)), None) => {
                if lvl == 0 {
                    add_up_rgb_to_rgba(dst, w, h, &cbuf, cw, ch, gain, tint);
                    return;
                }
                let mut up = vec![0.0f32; mw * mh * 3];
                add_up_rgb(&mut up, mw, mh, &cbuf, cw, ch);
                Some((up, mw, mh))
            }
            (Some((cbuf, cw, ch)), Some(mut hbuf)) => {
                add_up_rgb(&mut hbuf, mw, mh, &cbuf, cw, ch);
                Some((hbuf, mw, mh))
            }
        };
    }
    if let Some((sc, _, _)) = cur {
        let gt = [gain * tint[0], gain * tint[1], gain * tint[2]];
        par::rows_zip_mut(dst, w * 4, &sc, w * 3, |_, d, s| {
            for (dp, sp) in d.chunks_exact_mut(4).zip(s.chunks_exact(3)) {
                dp[0] += gt[0] * sp[0];
                dp[1] += gt[1] * sp[1];
                dp[2] += gt[2] * sp[2];
            }
        });
    }
}

/// Light shed by `src` (full resolution), blurred at `sigmas`, added to `dst`. Small
/// details are kept at full resolution; wide glows run at half resolution. Pixel 0 is
/// the (even) document pixel `at`.
#[allow(clippy::too_many_arguments)]
fn add_scatter(
    dst: &mut [f32],
    src: &[f32],
    w: usize,
    h: usize,
    at: (i64, i64),
    sigmas: &[f32],
    weights: &[f32],
    gain: f32,
    tint: [f32; 3],
) {
    let smallest = sigmas.iter().cloned().fold(f32::INFINITY, f32::min);
    if smallest >= 3.0 && w > 8 && h > 8 {
        let (hb, w2, h2) = half(src, w, h);
        let s2: Vec<f32> = sigmas.iter().map(|s| s * 0.5).collect();
        let sc = scatter(&hb, w2, h2, ((at.0 / 2) as f64, (at.1 / 2) as f64), &s2, weights);
        add_up(dst, w, h, &sc, w2, h2, gain, tint);
    } else {
        let sc = scatter(src, w, h, (at.0 as f64, at.1 as f64), sigmas, weights);
        par::rows_zip_mut(dst, w * 4, &sc, w * 4, |_, d, s| {
            for (dp, sp) in d.chunks_exact_mut(4).zip(s.chunks_exact(4)) {
                for c in 0..3 {
                    dp[c] += gain * tint[c] * sp[c];
                }
            }
        });
    }
}

/// The `threshold` parameter (given as displayed) in the working space.
fn threshold_lin(p: &Params) -> f32 {
    let t = p.f("threshold") as f32;
    if p.b("linear") { color::srgb_to_linear(t) } else { t }
}

// ---------------------------------------------------------------------------
// bloom, glow, halation

/// Thresholded multi-scale bloom.
pub const BLOOM: OpSpec = OpSpec {
    name: "bloom",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Bright parts of the image bleed light into their surroundings, as in a real lens: a tight bright core plus wide, soft atmospheric tails that lift the surrounding darkness.",
    params: &[
        THRESHOLD,
        ParamSpec::float("knee", 0.5).range(0.0, 1.0).doc("Softness of the threshold, as a fraction of it."),
        ParamSpec::float("strength", 0.7).range(0.0, 20.0).sweep(0.0, 2.0).doc("How much light is added."),
        ParamSpec::length("radius", 30.0)
            .range(0.0, 1e6)
            .sweep(5.0, 120.0)
            .doc("Reach of the bloom (from tight core out to wide veil), in document units."),
        ParamSpec::color("color", "white").doc("Tint of the bloomed light."),
        LINEAR,
    ],
    run: bloom,
};

fn bloom(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let t = threshold_lin(p);
    let knee = p.f("knee") as f32;
    let s = p.f("strength") as f32;
    let r = p.len("radius") as f32;
    let tint = tint_of(p, "color");
    let layer = ctx.layer()?;
    let origin = doc_px_origin(layer);
    in_linear(layer, p.b("linear"), |d, w, h| {
        if r <= 0.0 || s <= 0.0 {
            return;
        }
        doc_aligned(d, w, h, origin, PYRAMID_TILE, |d, w, h, at| {
            // Smooth physical gate preserves full highlight radiance while keeping darks clean.
            let b = bright_gate_rgb(d, t, knee);
            // Six-octave optical PSF: tight crisp core through wide soft atmospheric veil.
            let sigmas = [r * 0.05, r * 0.14, r * 0.34, r * 0.75, r * 1.5, r * 2.8];
            let weights = [0.24, 0.28, 0.32, 0.38, 0.42, 0.44];
            add_pyramid_scatter_rgb(d, &b, w, h, at, &sigmas, &weights, s, tint);
        });
    });
    Ok(Value::None)
}

/// Glow from all the light in the image.
pub const GLOW: OpSpec = OpSpec {
    name: "glow",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Everything glows softly, in proportion to its brightness: a dreamy haze over the whole image (bloom glows only from the brightest parts).",
    params: &[
        ParamSpec::float("strength", 0.4).range(0.0, 20.0).sweep(0.0, 1.0).doc("How much light is added."),
        ParamSpec::length("radius", 20.0).range(0.0, 1e6).sweep(2.0, 80.0).doc("Reach of the glow, in document units."),
        ParamSpec::color("color", "white").doc("Tint of the glow."),
        LINEAR,
    ],
    run: glow,
};

fn glow(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let s = p.f("strength") as f32;
    let r = p.len("radius") as f32;
    let tint = tint_of(p, "color");
    let layer = ctx.layer()?;
    let origin = doc_px_origin(layer);
    in_linear(layer, p.b("linear"), |d, w, h| {
        doc_aligned(d, w, h, origin, PYRAMID_TILE, |d, w, h, at| {
            let src = extract_rgb(d);
            add_pyramid_scatter_rgb(d, &src, w, h, at, &[r / 3.0, r], &[0.6, 0.4], s, tint);
        });
    });
    Ok(Value::None)
}

/// Film halation.
pub const HALATION: OpSpec = OpSpec {
    name: "halation",
    family: "effects",
    kind: OpKind::Filter,
    doc: "The red-orange halo film shows around bright highlights, from light bouncing off the back of the film.",
    params: &[
        ParamSpec::float("threshold", 0.6)
            .range(0.0, 10.0)
            .sweep(0.3, 1.0)
            .doc("Brightness (0..1, as displayed) above which highlights halate."),
        ParamSpec::float("strength", 0.7).range(0.0, 20.0).sweep(0.0, 2.0).doc("How strong the halo is."),
        ParamSpec::length("radius", 10.0).range(0.0, 1e6).sweep(2.0, 40.0).doc("Reach of the halo, in document units."),
        ParamSpec::color("color", "#ff4a14").doc("Color of the halo."),
        LINEAR,
    ],
    run: halation,
};

fn halation(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let t = threshold_lin(p);
    let s = p.f("strength") as f32;
    let r = p.len("radius") as f32;
    let tint = tint_of(p, "color");
    let layer = ctx.layer()?;
    let origin = doc_px_origin(layer);
    in_linear(layer, p.b("linear"), |d, w, h| {
        // Half resolution starts on an even document pixel.
        doc_aligned(d, w, h, origin, 2, |d, w, h, at| halation_light(d, w, h, at, t, s, r, tint));
    });
    Ok(Value::None)
}

/// The halo: highlights above `t`, whitened, scattered at two widths around `r`.
#[allow(clippy::too_many_arguments)]
fn halation_light(d: &mut [f32], w: usize, h: usize, at: (i64, i64), t: f32, s: f32, r: f32, tint: [f32; 3]) {
    let mut b = bright_pass(d, t, 0.6);
    par::chunks_mut(&mut b, 4 * 4096, |_, chunk| {
        for px in chunk.chunks_exact_mut(4) {
            let m = px[0].max(px[1]).max(px[2]);
            px[0] = m;
            px[1] = m;
            px[2] = m;
        }
    });
    add_scatter(d, &b, w, h, at, &[r * 0.5, r * 1.5], &[0.6, 0.4], s, tint);
}

// ---------------------------------------------------------------------------
// light leak, vignette

/// Film light leak.
pub const LIGHT_LEAK: OpSpec = OpSpec {
    name: "light_leak",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Smooth, saturated warm light washing in from an edge or corner with soft film-direction banding, shifting from deep red-orange through yellow to white where it burns out.",
    params: &[
        ParamSpec::angle("angle", 0.0).doc(
            "Which edge the light comes from, as a direction from the center in radians (0: right, 1.57: bottom).",
        ),
        ParamSpec::length("size", 450.0)
            .range(1e-6, 1e9)
            .sweep(150.0, 900.0)
            .doc("How far the light reaches in, in document units."),
        ParamSpec::float("strength", 0.8).range(0.0, 4.0).sweep(0.0, 1.5).doc("How bright the leak is."),
        ParamSpec::color("color", "#ff7a1a").doc("Main color of the leak."),
        ParamSpec::color("color2", "#c81d0c").doc("Deeper color in the outer fade."),
        ParamSpec::seed("seed").doc("Random seed for the leak's lobes and bands; defaults to the program seed."),
        LINEAR,
    ],
    run: light_leak,
};

fn light_leak(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let ang = p.angle("angle") as f32;
    let size = p.len("size") as f32;
    let s = p.f("strength") as f32;
    let c1 = tint_of(p, "color");
    let c2 = tint_of(p, "color2");
    let seed = p.seed("seed");
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    // The document's frame, in this layer's pixels: the leak enters at its edge.
    let (fx0, fy0, w, h) = frame_px(layer, frame);
    let (cx, cy) = (fx0 + w / 2.0, fy0 + h / 2.0);
    let (dx, dy) = (ang.cos(), ang.sin());
    // Entry point where the direction meets the frame edge.
    let tx = if dx.abs() > 1e-6 { (w / 2.0) / dx.abs() } else { f32::INFINITY };
    let ty = if dy.abs() > 1e-6 { (h / 2.0) / dy.abs() } else { f32::INFINITY };
    let t_edge = tx.min(ty);
    let (ex, ey) = (cx + dx * t_edge, cy + dy * t_edge);
    let span = (w * dy.abs() + h * dx.abs()).max(1.0);

    // Deterministic optical parameters: smooth lobes and film-direction bands (no blotchy noise).
    let mut r = rng::rng(seed, 313);
    let tilt = r.range(-0.14, 0.14) as f32;
    let curve = r.range(-0.14, 0.18) as f32;
    let a0 = r.range(-0.28, 0.28) as f32;
    let w0 = r.range(0.65, 1.05) as f32;
    let a1 = -a0 * 0.75 + r.range(-0.22, 0.22) as f32;
    let w1 = r.range(0.50, 0.90) as f32;
    let lobe1_amp = r.range(0.40, 0.72) as f32;
    let lobe1_reach = r.range(0.75, 1.25) as f32;
    // Soft parallel bands along the film direction (light grazing past the back door/sprockets).
    let b1_pos = r.range(0.28, 0.56) as f32;
    let b1_w = r.range(0.14, 0.24) as f32;
    let b1_amp = r.range(0.32, 0.58) as f32;
    let b2_pos = r.range(0.68, 1.05) as f32;
    let b2_w = r.range(0.22, 0.36) as f32;
    let b2_amp = r.range(0.14, 0.32) as f32;
    let b_shift = r.range(-0.12, 0.12) as f32;

    in_linear(layer, p.b("linear"), |d, wi, _| {
        if s <= 0.0 {
            return;
        }
        par::rows_mut(d, wi * 4, |y, row| {
            let py = y as f32 + 0.5;
            for x in 0..wi {
                let px = x as f32 + 0.5;
                let (rx, ry) = (px - ex, py - ey);
                let depth_raw = -(rx * dx + ry * dy) / size;
                let across = (-rx * dy + ry * dx) / span; // ~[-0.5, 0.5] along the entry edge

                // Gentle optical warp along the film strip.
                let depth = (depth_raw + tilt * across + curve * across * across).max(0.0);

                // Smooth lateral wash envelope from two broad overlapping optical lobes.
                let da0 = (across - a0) / w0;
                let env0 = (-da0 * da0).exp();
                let da1 = (across - a1) / w1;
                let env1 = (-da1 * da1).exp();

                // Primary edge wash + broad soft outer veil.
                let main_wash = (-depth * 1.95).exp() * 1.15 + (-depth * 0.95).exp() * 0.32;
                let sec_wash = (-(depth / lobe1_reach) * 1.65).exp() * lobe1_amp;

                // Soft parallel film-direction ribbons (slightly shifted by `across`).
                let d_band = depth + b_shift * across;
                let g1 = (d_band - b1_pos) / b1_w;
                let g2 = (d_band - b2_pos) / b2_w;
                let band1 = (-g1 * g1).exp() * b1_amp * (0.45 + 0.55 * env0);
                let band2 = (-g2 * g2).exp() * b2_amp * (0.35 + 0.65 * env1);

                let e = (main_wash * (0.35 + 0.65 * env0) + sec_wash * env1 + band1 + band2) * s;
                if e < 1e-4 {
                    continue;
                }

                // Exposure-driven optical ramp: deep color2 in the outer tail -> saturated color1
                // -> bright golden yellow -> hot creamy white where exposure burns out.
                let t_mid = smoothstep(0.04, 0.62, e);
                let body =
                    [c2[0] + (c1[0] - c2[0]) * t_mid, c2[1] + (c1[1] - c2[1]) * t_mid, c2[2] + (c1[2] - c2[2]) * t_mid];
                let yellow = smoothstep(0.42, 1.20, e) * 0.58;
                let burn = smoothstep(0.85, 1.85, e);
                let light = [
                    body[0] * e * 1.4 + yellow * (0.95 * c1[0] + 0.05) + burn * 1.5,
                    body[1] * e * 1.4 + yellow * (0.68 * c1[0] + 0.32 * c1[1]) + burn * 1.35,
                    body[2] * e * 1.4 + yellow * (0.14 * c1[1] + 0.86 * c1[2]) + burn * 1.15,
                ];
                // Continuous film exposure screen: rich saturation in midtones, silky white burnout.
                let px4 = &mut row[x * 4..x * 4 + 4];
                let a = px4[3];
                if a <= 0.0 {
                    continue;
                }
                for c in 0..3 {
                    let rem = (a - px4[c]).max(0.0);
                    px4[c] += rem * (1.0 - (-light[c].max(0.0)).exp());
                }
            }
        });
    });
    Ok(Value::None)
}

/// Vignette.
pub const VIGNETTE: OpSpec = OpSpec {
    name: "vignette",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Darkens (or tints) the layer toward its edges, like light falling off in a lens.",
    params: &[
        ParamSpec::float("strength", 0.6).range(0.0, 1.0).sweep(0.0, 1.0).doc("How far the edges go toward the color."),
        ParamSpec::float("size", 0.55)
            .range(0.0, 3.0)
            .sweep(0.2, 1.0)
            .doc("Size of the untouched middle, as a fraction of the frame (1 reaches the edges)."),
        ParamSpec::float("feather", 0.8)
            .range(0.001, 3.0)
            .sweep(0.1, 1.5)
            .doc("Width of the fade, as a fraction of the frame."),
        ParamSpec::choice("shape", &["ellipse", "circle", "rectangle"], "ellipse")
            .doc("ellipse (fits the frame), circle, or rectangle (with rounded corners)."),
        ParamSpec::color("color", "black").doc("Color the edges fade to."),
        CX,
        CY,
        LINEAR,
    ],
    run: vignette,
};

fn vignette(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let st = p.f("strength") as f32;
    let size = p.f("size") as f32;
    let feather = p.f("feather") as f32;
    let shape = p.s("shape").to_string();
    let linear = p.b("linear");
    let col = p.color("color");
    let target = if linear { linear_rgb(col) } else { [col.r, col.g, col.b] };
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (cx, cy) = center(p, layer, frame);
    let (_, _, fw, fh) = frame_px(layer, frame);
    let (hw, hh) = ((fw / 2.0).max(1e-3), (fh / 2.0).max(1e-3));
    let r0 = hw.min(hh);
    let shape_id: u8 = match shape.as_str() {
        "circle" => 1,
        "rectangle" => 2,
        _ => 0,
    };
    let (inv_hw, inv_hh, inv_r0) = (1.0 / hw, 1.0 / hh, 1.0 / r0);
    in_linear(layer, linear, |d, w, _| {
        par::rows_mut(d, w * 4, |y, row| {
            let qy = y as f32 + 0.5 - cy;
            let qyn = qy * inv_hh;
            let qyn2 = qyn * qyn;
            for x in 0..w {
                let qx = x as f32 + 0.5 - cx;
                let dist = match shape_id {
                    1 => (qx * qx + qy * qy).sqrt() * inv_r0,
                    2 => {
                        let ax = (qx * inv_hw).abs();
                        let ay = qyn.abs();
                        let ax2 = ax * ax;
                        let ay2 = ay * ay;
                        (ax2 * ax2 * ax2 + ay2 * ay2 * ay2).powf(1.0 / 6.0)
                    }
                    _ => {
                        let qxn = qx * inv_hw;
                        (qxn * qxn + qyn2).sqrt()
                    }
                };
                let m = smoothstep(size, size + feather, dist) * st;
                if m <= 0.0 {
                    continue;
                }
                let px = &mut row[x * 4..x * 4 + 4];
                let a = px[3];
                for c in 0..3 {
                    px[c] += (target[c] * col.a * a + px[c] * (1.0 - col.a) - px[c]) * m;
                }
            }
        });
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// chromatic aberration

/// Color fringing.
pub const CHROMATIC_ABERRATION: OpSpec = OpSpec {
    name: "chromatic_aberration",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Color fringing from a lens that bends each wavelength differently. radial grows toward the edges (the image is scaled per color about the center); lateral shifts colors along one direction. Rendered across the spectrum, so fringes are smooth rainbows, not three ghost copies.",
    params: &[
        ParamSpec::length("strength", 6.0)
            .range(-1e5, 1e5)
            .sweep(0.0, 25.0)
            .doc("Spread between red and blue: at the corners for radial, everywhere for lateral, in document units."),
        ParamSpec::choice("mode", &["radial", "lateral"], "radial")
            .doc("radial (about a center) or lateral (along `angle`)."),
        ParamSpec::angle("angle", 0.0).doc("For lateral: the direction red shifts toward, in radians."),
        CX,
        CY,
        LINEAR,
    ],
    run: chromatic_aberration,
};

/// Spectral weights of `n` samples from blue (0) to red (1), normalized per channel.
fn spectrum(n: usize) -> Vec<(f32, [f32; 3])> {
    let bump = |x: f32, c: f32, wd: f32| (1.0 - ((x - c) / wd).powi(2)).max(0.0).powi(2);
    let mut v: Vec<(f32, [f32; 3])> = (0..n)
        .map(|i| {
            let l = (i as f32 + 0.5) / n as f32;
            (l, [bump(l, 0.85, 0.42), bump(l, 0.5, 0.36), bump(l, 0.15, 0.42)])
        })
        .collect();
    for c in 0..3 {
        let s: f32 = v.iter().map(|e| e.1[c]).sum();
        v.iter_mut().for_each(|e| e.1[c] /= s);
    }
    v
}

fn chromatic_aberration(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let st = p.len("strength") as f32;
    let radial = p.s("mode") == "radial";
    let (ca, sa) = (p.angle("angle").cos() as f32, p.angle("angle").sin() as f32);
    let linear = p.b("linear");
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (cx, cy) = center(p, layer, frame);
    let (w, h) = (layer.width, layer.height);
    let (_, _, fw, fh) = frame_px(layer, frame);
    let r0 = ((fw * fw + fh * fh).sqrt() / 2.0).max(1e-3);
    let n = ((st.abs() / 1.5).ceil() as usize).clamp(3, 9);
    let spec = spectrum(n);
    let inv_n = 1.0 / n as f32;
    let taps: Vec<(f32, f32, [f32; 3])> = spec
        .iter()
        .map(|&(l, wt)| {
            let off = (l - 0.5) * st;
            // Radial: each wavelength is magnified about the center so that it moves by
            // `off` at the corners. The source scale `1 - off / r0` moves no pixel of the
            // frame by more than `off`, and stays positive at any strength.
            if radial { ((1.0 - off / r0).max(0.05), 0.0, wt) } else { (-ca * off, -sa * off, wt) }
        })
        .collect();
    let mut src = std::mem::take(&mut layer.data);
    if linear {
        color::to_linear_premul(&mut src);
    }
    let mut out = vec![0.0f32; w * h * 4];
    if n >= 5 {
        let max_x = (w - 1) as f32;
        let max_y = (h - 1) as f32;
        par::rows_mut(&mut out, w * 4, |y, row| {
            let py = y as f32 + 0.5;
            let dy = py - cy;
            for x in 0..w {
                let px = x as f32 + 0.5;
                let dx = px - cx;
                let mut acc = [0.0f32; 4];
                for &(a, b, wt) in &taps {
                    let (sx, sy) = if radial { (cx + dx * a, cy + dy * a) } else { (px + a, py + b) };
                    let gx = (sx - 0.5).clamp(0.0, max_x);
                    let gy = (sy - 0.5).clamp(0.0, max_y);
                    let i0 = gx as usize;
                    let j0 = gy as usize;
                    let i1 = (i0 + 1).min(w - 1);
                    let j1 = (j0 + 1).min(h - 1);
                    let tx = gx - i0 as f32;
                    let ty = gy - j0 as f32;
                    let w00 = (1.0 - tx) * (1.0 - ty);
                    let w10 = tx * (1.0 - ty);
                    let w01 = (1.0 - tx) * ty;
                    let w11 = tx * ty;
                    let k00 = (j0 * w + i0) * 4;
                    let k10 = (j0 * w + i1) * 4;
                    let k01 = (j1 * w + i0) * 4;
                    let k11 = (j1 * w + i1) * 4;
                    let r = src[k00] * w00 + src[k10] * w10 + src[k01] * w01 + src[k11] * w11;
                    let g = src[k00 + 1] * w00 + src[k10 + 1] * w10 + src[k01 + 1] * w01 + src[k11 + 1] * w11;
                    let bl = src[k00 + 2] * w00 + src[k10 + 2] * w10 + src[k01 + 2] * w01 + src[k11 + 2] * w11;
                    let al = src[k00 + 3] * w00 + src[k10 + 3] * w10 + src[k01 + 3] * w01 + src[k11 + 3] * w11;
                    acc[0] += wt[0] * r;
                    acc[1] += wt[1] * g;
                    acc[2] += wt[2] * bl;
                    acc[3] += al * inv_n;
                }
                acc[3] = acc[3].clamp(0.0, 1.0);
                for c in 0..3 {
                    acc[c] = acc[c].max(0.0);
                }
                row[x * 4..x * 4 + 4].copy_from_slice(&acc);
            }
        });
    } else {
        let sampler = Sampler::new(src, w, h, Edges::Extend, Edges::Extend, 1);
        par::rows_mut(&mut out, w * 4, |y, row| {
            let py = y as f32 + 0.5;
            let dy = py - cy;
            for x in 0..w {
                let px = x as f32 + 0.5;
                let dx = px - cx;
                let mut acc = [0.0f32; 4];
                for &(a, b, wt) in &taps {
                    let (sx, sy) = if radial { (cx + dx * a, cy + dy * a) } else { (px + a, py + b) };
                    let s = sampler.bicubic(sx, sy);
                    acc[0] += wt[0] * s[0];
                    acc[1] += wt[1] * s[1];
                    acc[2] += wt[2] * s[2];
                    acc[3] += s[3] * inv_n;
                }
                acc[3] = acc[3].clamp(0.0, 1.0);
                for c in 0..3 {
                    acc[c] = acc[c].max(0.0);
                }
                row[x * 4..x * 4 + 4].copy_from_slice(&acc);
            }
        });
    }
    if linear {
        color::to_srgb_premul(&mut out);
    }
    layer.data = out;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// light rays, anamorphic streaks, soft focus

/// Rays of light from a point.
pub const LIGHT_RAYS: OpSpec = OpSpec {
    name: "light_rays",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Clean shafts of light streaming from a bright source through the scene, like sun through clouds or trees.",
    params: &[
        ParamSpec::length("x", 0.0)
            .optional()
            .doc("Light source x in document units; defaults to upper center (50% across)."),
        ParamSpec::length("y", 0.0)
            .optional()
            .doc("Light source y in document units; defaults near the top (15% down)."),
        ParamSpec::float("length", 0.65)
            .range(0.0, 0.99)
            .sweep(0.2, 0.95)
            .doc("How far the rays reach, as a fraction of the frame."),
        ParamSpec::float("strength", 1.0).range(0.0, 20.0).sweep(0.0, 2.0).doc("Brightness of the rays."),
        ParamSpec::float("threshold", 0.6)
            .range(0.0, 10.0)
            .sweep(0.2, 1.0)
            .doc("Brightness (0..1, as displayed) above which pixels send out rays."),
        ParamSpec::float("decay", 1.0)
            .range(0.0, 10.0)
            .sweep(0.0, 3.0)
            .doc("How quickly the rays fade with distance (0: slow fade across the full length)."),
        ParamSpec::color("color", "#fff2d8").doc("Tint of the rays."),
        LINEAR,
    ],
    run: light_rays,
};

/// Ray-box intersection `[r_min, r_max]` for ray `(ox, oy) + r * (dx, dy)` (`r >= 0`)
/// against `[0, w] x [0, h]`.
#[inline]
fn ray_box(ox: f32, oy: f32, dx: f32, dy: f32, w: f32, h: f32) -> Option<(f32, f32)> {
    let mut t0 = 0.0f32;
    let mut t1 = f32::INFINITY;
    for (o, d, hi) in [(ox, dx, w), (oy, dy, h)] {
        if d.abs() < 1e-8 {
            if o < 0.0 || o > hi {
                return None;
            }
        } else {
            let inv = 1.0 / d;
            let a = (0.0 - o) * inv;
            let b = (hi - o) * inv;
            let (lo, up) = if a < b { (a, b) } else { (b, a) };
            t0 = t0.max(lo);
            t1 = t1.min(up);
            if t1 < t0 {
                return None;
            }
        }
    }
    Some((t0, t1))
}

/// Bilinear sample of a packed RGB buffer at pixel-center coordinates (0 outside bounds).
#[inline]
fn sample_rgb(src: &[f32], w: usize, h: usize, x: f32, y: f32) -> [f32; 3] {
    let gx = x - 0.5;
    let gy = y - 0.5;
    if gx < -1.0 || gy < -1.0 || gx >= w as f32 || gy >= h as f32 {
        return [0.0; 3];
    }
    let i0 = gx.floor() as isize;
    let j0 = gy.floor() as isize;
    let tx = gx - i0 as f32;
    let ty = gy - j0 as f32;
    let at = |ix: isize, iy: isize| -> [f32; 3] {
        if ix < 0 || iy < 0 || ix >= w as isize || iy >= h as isize {
            [0.0; 3]
        } else {
            let p = (iy as usize * w + ix as usize) * 3;
            [src[p], src[p + 1], src[p + 2]]
        }
    };
    let c00 = at(i0, j0);
    let c10 = at(i0 + 1, j0);
    let c01 = at(i0, j0 + 1);
    let c11 = at(i0 + 1, j0 + 1);
    let w00 = (1.0 - tx) * (1.0 - ty);
    let w10 = tx * (1.0 - ty);
    let w01 = (1.0 - tx) * ty;
    let w11 = tx * ty;
    [
        c00[0] * w00 + c10[0] * w10 + c01[0] * w01 + c11[0] * w11,
        c00[1] * w00 + c10[1] * w10 + c01[1] * w01 + c11[1] * w11,
        c00[2] * w00 + c10[2] * w10 + c01[2] * w01 + c11[2] * w11,
    ]
}

fn light_rays(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let len = p.f("length") as f32;
    let s = p.f("strength") as f32;
    let t = threshold_lin(p);
    let decay = p.f("decay") as f32;
    let tint = tint_of(p, "color");
    let ext = ctx.canvas;
    let layer = ctx.layer()?;
    let lx_doc = if p.is_set("x") { p.f("x") } else { ext.x + ext.w * 0.5 };
    let ly_doc = if p.is_set("y") { p.f("y") } else { ext.y + ext.h * 0.15 };
    let (lx, ly) = doc_to_px(layer, lx_doc, ly_doc);
    in_linear(layer, p.b("linear"), |d, w, h| {
        if s <= 0.0 || len <= 0.0 {
            return;
        }
        let b = bright_gate_rgb(d, t, 0.35);
        let (wf, hf) = (w as f32, h as f32);
        let diag = (wf * wf + hf * hf).sqrt();

        // Angular wedge covering the image from (lx, ly).
        let corners = [(0.0f32, 0.0f32), (wf, 0.0), (0.0, hf), (wf, hf)];
        let r_max = corners
            .iter()
            .map(|&(cx, cy)| ((cx - lx) * (cx - lx) + (cy - ly) * (cy - ly)).sqrt())
            .fold(1.0f32, f32::max);
        let inside = lx >= 0.0 && lx <= wf && ly >= 0.0 && ly <= hf;
        let (a_start, a_span, wrap) = if inside {
            (0.0f32, TAU, true)
        } else {
            // Find the tight angular interval containing all 4 corners.
            let mid = (hf * 0.5 - ly).atan2(wf * 0.5 - lx);
            let mut lo = 0.0f32;
            let mut hi = 0.0f32;
            for &(cx, cy) in &corners {
                let da = ((cy - ly).atan2(cx - lx) - mid + PI).rem_euclid(TAU) - PI;
                lo = lo.min(da);
                hi = hi.max(da);
            }
            let pad = (2.0 / r_max).min(0.05);
            (mid + lo - pad, (hi - lo + 2.0 * pad).min(TAU), false)
        };
        // ~1.1 px tangential spacing at the farthest corner keeps shafts razor sharp.
        let n_ang = ((a_span * r_max / 1.1).ceil() as usize).clamp(64, 12288);
        let d_theta = a_span / if wrap { n_ang as f32 } else { (n_ang - 1).max(1) as f32 };

        // Exact 1D exponential shaft kernel along each ray: smooth falloff, zero stepping.
        let l_px = (len * diag * 0.75).max(1.0);
        let rate = (0.75 + 2.6 * decay) / l_px;
        let alpha = (-rate).exp();
        // Density-invariant normalization anchored to a 10% diagonal opening.
        let step_norm = (1.0 - (-0.10 * diag * rate).exp()).max(1e-5) / rate;
        let gain = s * 1.15 / step_norm;

        let v0 = if inside { sample_rgb(&b, w, h, lx, ly) } else { [0.0; 3] };
        let seed_w = (1.0 / (1.0 - alpha).max(1e-5)).min(step_norm * 2.0);
        let init_acc = [v0[0] * seed_w, v0[1] * seed_w, v0[2] * seed_w];

        // March every ray independently in parallel (1 px radial step).
        let rays: Vec<(f32, Vec<[f32; 3]>)> = par::map(n_ang, |ai| {
            let th = a_start + ai as f32 * d_theta;
            let (ct, st) = (th.cos(), th.sin());
            let Some((r0, r1)) = ray_box(lx, ly, ct, st, wf, hf) else {
                return (0.0, Vec::new());
            };
            let steps = ((r1 - r0).ceil() as usize) + 2;
            let mut buf = Vec::with_capacity(steps);
            let mut acc = if r0 == 0.0 { init_acc } else { [0.0f32; 3] };
            for k in 0..steps {
                let r = r0 + k as f32;
                let v = sample_rgb(&b, w, h, lx + r * ct, ly + r * st);
                // Distance attenuation from the light source so shafts fade naturally outward.
                let fall = 1.0 / (1.0 + (0.35 + 0.45 * decay) * (r / diag));
                for c in 0..3 {
                    acc[c] = acc[c] * alpha + v[c];
                }
                buf.push([acc[0] * fall, acc[1] * fall, acc[2] * fall]);
            }
            (r0, buf)
        });

        let sample_ray = |ai: usize, r: f32| -> [f32; 3] {
            let (r0, ref buf) = rays[ai];
            if buf.is_empty() {
                return [0.0; 3];
            }
            let u = (r - r0).clamp(0.0, (buf.len() - 1) as f32);
            let k0 = u as usize;
            let k1 = (k0 + 1).min(buf.len() - 1);
            let tf = u - k0 as f32;
            let a = buf[k0];
            let c1 = buf[k1];
            [a[0] + (c1[0] - a[0]) * tf, a[1] + (c1[1] - a[1]) * tf, a[2] + (c1[2] - a[2]) * tf]
        };

        // Bilinear polar gather back into the image.
        par::rows_mut(d, w * 4, |y, row| {
            let dy = y as f32 + 0.5 - ly;
            let dy2 = dy * dy;
            for x in 0..w {
                let dx = x as f32 + 0.5 - lx;
                let r = (dx * dx + dy2).sqrt();
                let th = dy.atan2(dx);
                let mut rel = th - a_start;
                if wrap {
                    rel = rel.rem_euclid(TAU);
                } else {
                    rel = ((rel + PI).rem_euclid(TAU)) - PI;
                    if rel < 0.0 || rel > a_span {
                        continue;
                    }
                }
                let af = rel / d_theta;
                let a0 = (af.floor() as usize).min(n_ang - 1);
                let a1 = if wrap { (a0 + 1) % n_ang } else { (a0 + 1).min(n_ang - 1) };
                let ta = (af - a0 as f32).clamp(0.0, 1.0);
                let v0 = sample_ray(a0, r);
                let v1 = sample_ray(a1, r);
                let px = &mut row[x * 4..x * 4 + 4];
                for c in 0..3 {
                    px[c] += gain * tint[c] * (v0[c] + (v1[c] - v0[c]) * ta);
                }
            }
        });
    });
    Ok(Value::None)
}

/// Horizontal lens streaks.
pub const ANAMORPHIC_STREAKS: OpSpec = OpSpec {
    name: "anamorphic_streaks",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Long thin horizontal streaks through bright lights, the signature flare of anamorphic cinema lenses.",
    params: &[
        ParamSpec::float("threshold", 0.8)
            .range(0.0, 10.0)
            .sweep(0.4, 1.0)
            .doc("Brightness (0..1, as displayed) above which lights streak."),
        ParamSpec::length("length", 300.0)
            .range(0.0, 1e6)
            .sweep(50.0, 800.0)
            .doc("How far streaks reach to each side, in document units."),
        ParamSpec::float("strength", 0.8).range(0.0, 20.0).sweep(0.0, 2.0).doc("Brightness of the streaks."),
        ParamSpec::angle("angle", 0.0).doc("Tilt of the streaks in radians (0: horizontal)."),
        ParamSpec::color("color", "#5c9dff").doc("Tint of the streaks."),
        LINEAR,
    ],
    run: anamorphic_streaks,
};

fn anamorphic_streaks(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let t = threshold_lin(p);
    let len = p.len("length") as f32;
    let s = p.f("strength") as f32;
    let ang = p.angle("angle") as f32;
    let tint = tint_of(p, "color");
    let layer = ctx.layer()?;
    let origin = doc_px_origin(layer);
    in_linear(layer, p.b("linear"), |d, w, h| {
        // Half resolution starts on an even document pixel.
        doc_aligned(d, w, h, origin, 2, |d, w, h, at| streaks(d, w, h, at, t, len, s, ang, tint));
    });
    Ok(Value::None)
}

/// The streaks of `anamorphic_streaks` added to `d`, whose pixel 0 is the (even)
/// document pixel `at`.
#[allow(clippy::too_many_arguments)]
fn streaks(d: &mut [f32], w: usize, h: usize, at: (i64, i64), t: f32, len: f32, s: f32, ang: f32, tint: [f32; 3]) {
    let b = bright_pass(d, t, 0.3);
    let (mut hb, w2, h2) = half(&b, w, h);
    if ang.abs() > 1e-4 {
        // Rotate into the streak frame, streak horizontally, rotate back. The
        // rotated frame's pixels lie on a lattice fixed to the document (rotated
        // about its origin), and cover the whole turned image, so no highlight is
        // clipped on the way in and a region render streaks like the full one.
        let (c, sn) = (ang.cos(), ang.sin());
        let (qx0, qy0) = ((at.0 / 2) as f32, (at.1 / 2) as f32);
        let (mut u0, mut u1, mut v0, mut v1) = (f32::INFINITY, f32::NEG_INFINITY, f32::INFINITY, f32::NEG_INFINITY);
        for (qx, qy) in [(qx0, qy0), (qx0 + w2 as f32, qy0), (qx0, qy0 + h2 as f32), (qx0 + w2 as f32, qy0 + h2 as f32)]
        {
            let (u, v) = (qx * c + qy * sn, -qx * sn + qy * c);
            (u0, u1, v0, v1) = (u0.min(u), u1.max(u), v0.min(v), v1.max(v));
        }
        let (i0, j0) = (u0.floor() - 2.0, v0.floor() - 2.0);
        let rw = (u1.ceil() + 2.0 - i0) as usize;
        let rh = (v1.ceil() + 2.0 - j0) as usize;
        let samp = Sampler::new(std::mem::take(&mut hb), w2, h2, Edges::Transparent, Edges::Transparent, 1);
        let mut rot = vec![0.0f32; rw * rh * 4];
        par::rows_mut(&mut rot, rw * 4, |y, row| {
            let v = j0 + y as f32 + 0.5;
            for x in 0..rw {
                let u = i0 + x as f32 + 0.5;
                let p = samp.bilinear(0, u * c - v * sn - qx0, u * sn + v * c - qy0);
                row[x * 4..x * 4 + 4].copy_from_slice(&p);
            }
        });
        let mut streak = vec![0.0f32; rot.len()];
        for (sx, wt) in [(0.04, 0.45), (0.15, 0.3), (0.45, 0.25)] {
            let mut bb = rot.clone();
            let at = (i0 as f64, j0 as f64);
            blur::gaussian_planes_at::<4>(&mut bb, rw, rh, at, len * 0.5 * sx * 2.0, 0.6, Edge::Transparent);
            add_scaled(&mut streak, &bb, wt);
        }
        let samp = Sampler::new(streak, rw, rh, Edges::Transparent, Edges::Transparent, 1);
        hb = vec![0.0f32; w2 * h2 * 4];
        par::rows_mut(&mut hb, w2 * 4, |y, row| {
            let qy = qy0 + y as f32 + 0.5;
            for x in 0..w2 {
                let qx = qx0 + x as f32 + 0.5;
                let p = samp.bilinear(0, qx * c + qy * sn - i0, -qx * sn + qy * c - j0);
                row[x * 4..x * 4 + 4].copy_from_slice(&p);
            }
        });
    } else {
        let mut streak = vec![0.0f32; hb.len()];
        for (sx, wt) in [(0.04, 0.45), (0.15, 0.3), (0.45, 0.25)] {
            let mut bb = hb.clone();
            let at = ((at.0 / 2) as f64, (at.1 / 2) as f64);
            blur::gaussian_planes_at::<4>(&mut bb, w2, h2, at, len * 0.5 * sx * 2.0, 0.6, Edge::Transparent);
            add_scaled(&mut streak, &bb, wt);
        }
        hb = streak;
    }
    // Streaks are dimmer far out but long: scale so a point light reads clearly.
    add_up(d, w, h, &hb, w2, h2, s * 6.0, tint);
}

/// Soft-focus lens.
pub const SOFT_FOCUS: OpSpec = OpSpec {
    name: "soft_focus",
    family: "effects",
    kind: OpKind::Filter,
    doc: "A soft-focus lens: the image stays sharp underneath a glowing halo that lifts the shadows around highlights.",
    params: &[
        ParamSpec::length("radius", 14.0)
            .range(0.0, 1e6)
            .sweep(2.0, 50.0)
            .doc("Spread of the halo, in document units."),
        ParamSpec::float("strength", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("How strong the halo is."),
        LINEAR,
    ],
    run: soft_focus,
};

fn soft_focus(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let r = p.len("radius") as f32;
    let s = p.f("strength") as f32;
    let layer = ctx.layer()?;
    let origin = doc_px_origin(layer);
    in_linear(layer, p.b("linear"), |d, w, h| {
        let mut b = d.to_vec();
        blur::gaussian_planes_at::<4>(&mut b, w, h, (origin.0 as f64, origin.1 as f64), r, r, Edge::Extend);
        par::rows_zip_mut(d, w * 4, &b, w * 4, |_, o, bl| {
            for (px, bp) in o.chunks_exact_mut(4).zip(bl.chunks_exact(4)) {
                for c in 0..3 {
                    let halo = px[c].max(bp[c]) * 0.7 + bp[c] * 0.3;
                    px[c] += (halo - px[c]) * s;
                }
            }
        });
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// lens flare

/// A lens flare.
pub const LENS_FLARE: OpSpec = OpSpec {
    name: "lens_flare",
    family: "effects",
    kind: OpKind::Filter,
    doc: "A restrained lens flare from a light at (x, y): a glow and fine starburst at the light, a faint rainbow ring, and soft aperture-shaped ghosts strung along the line through the image center.",
    params: &[
        ParamSpec::length("x", 0.0).optional().doc("Light x in document units; defaults to a third of the way across."),
        ParamSpec::length("y", 0.0).optional().doc("Light y in document units; defaults to a quarter of the way down."),
        ParamSpec::float("strength", 1.0).range(0.0, 20.0).sweep(0.0, 2.0).doc("Overall brightness."),
        ParamSpec::float("ghosts", 1.0)
            .range(0.0, 5.0)
            .sweep(0.0, 2.0)
            .doc("Brightness of the ghosts and ring relative to the light."),
        ParamSpec::int("blades", 6)
            .range(0.0, 16.0)
            .doc("Aperture blades, which set the ghost shape and starburst (0: round)."),
        ParamSpec::color("color", "#ffd9a8").doc("Color of the light."),
        ParamSpec::seed("seed").doc("Random seed for the ghosts and rays; defaults to the program seed."),
        LINEAR,
    ],
    run: lens_flare,
};

struct Ghost {
    gx: f32,
    gy: f32,
    r: f32,
    bound: f32,
    amp: f32,
    tint: [f32; 3],
}

fn lens_flare(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let st = p.f("strength") as f32;
    let gs = p.f("ghosts") as f32;
    let blades = p.i("blades") as usize;
    let col = tint_of(p, "color");
    let seed = p.seed("seed");
    let ext = ctx.canvas;
    let layer = ctx.layer()?;
    let lx_doc = if p.is_set("x") { p.f("x") } else { ext.x + ext.w / 3.0 };
    let ly_doc = if p.is_set("y") { p.f("y") } else { ext.y + ext.h / 4.0 };
    let (lx, ly) = doc_to_px(layer, lx_doc, ly_doc);
    // Sizes and the axis through the center come from the document's frame.
    let (fx0, fy0, fw, fh) = frame_px(layer, ext);
    let diag = (fw * fw + fh * fh).sqrt().max(1.0);
    let inv_diag = 1.0 / diag;
    let (cx, cy) = (fx0 + fw / 2.0, fy0 + fh / 2.0);
    let (vx, vy) = (cx - lx, cy - ly);
    let mut r = rng::rng(seed, 77);
    let tints = [[1.0, 0.75, 0.55], [0.55, 1.0, 0.75], [0.6, 0.75, 1.0], [1.0, 0.6, 0.9], [0.9, 1.0, 0.6]];
    let ghosts: Vec<Ghost> = (0..7)
        .map(|i| {
            let t = [0.35, 0.62, 0.9, 1.25, 1.5, 1.85, 2.2][i] + r.range(-0.06, 0.06) as f32;
            let gr = diag * r.range(0.008, 0.04) as f32;
            Ghost {
                gx: lx + vx * t,
                gy: ly + vy * t,
                r: gr,
                bound: gr * 1.6,
                amp: r.range(0.008, 0.035) as f32,
                tint: tints[(i + (seed % 5) as usize) % tints.len()],
            }
        })
        .collect();
    // Strong rays from the blades (two per blade), plus many faint fine ones.
    let nb = if blades > 0 { blades * 2 } else { 0 };
    let mut rays: Vec<(f32, f32, f32)> = (0..nb)
        .map(|i| {
            (
                (i as f32 * PI / blades as f32 + r.range(-0.03, 0.03) as f32).rem_euclid(TAU),
                r.range(0.5, 1.0) as f32,
                r.range(0.05, 0.12) as f32,
            )
        })
        .collect();
    for _ in 0..40 {
        rays.push((r.range(0.0, TAU as f64) as f32, r.range(0.1, 0.35) as f32, r.range(0.02, 0.06) as f32));
    }
    // Bucket rays into 64 angular bins so each pixel outside the tight core checks ~2-3 rays.
    const BINS: usize = 64;
    let bin_scale = BINS as f32 / TAU;
    let mut bins: Vec<Vec<(f32, f32, f32)>> = vec![Vec::new(); BINS];
    for &(a, amp, reach) in &rays {
        let b = ((a * bin_scale).floor() as usize) % BINS;
        for d in [BINS - 1, 0, 1] {
            bins[(b + d) % BINS].push((a, amp, reach));
        }
    }
    let rot = r.range(0.0, TAU as f64) as f32;
    let seg = if blades >= 3 { TAU / blades as f32 } else { 0.0 };
    let poly = |qx: f32, qy: f32| -> f32 {
        let rr = (qx * qx + qy * qy).sqrt();
        if blades < 3 {
            return rr;
        }
        let a = qy.atan2(qx) - rot;
        let k = (a / seg).floor() * seg + seg * 0.5;
        rr * (a - k).cos()
    };
    let ring_r = diag * 0.28;
    let inv_ring_w = 1.0 / (diag * 0.012);
    let edge = (1.5f32).max(diag / 900.0);
    let ray_w = diag * 0.001 + 0.5;
    let inv_ray_w = 1.0 / ray_w;
    // Radius beyond which a ray's 3.5*ray_w angular half-width fits inside 1 angular bin.
    let bin_r = 3.5 * ray_w * bin_scale;
    in_linear(layer, p.b("linear"), |d, wi, _| {
        par::rows_mut(d, wi * 4, |y, row| {
            let py = y as f32 + 0.5;
            let dy = py - ly;
            let dy2 = dy * dy;
            for x in 0..wi {
                let px = x as f32 + 0.5;
                let dx = px - lx;
                let rr = (dx * dx + dy2).sqrt();
                let rn = rr * inv_diag;
                // Glow: a hot core and a wide, faint skirt.
                let mut l = [0.0f32; 3];
                let core = (-(rn / 0.012).powi(2)).exp() * 2.0
                    + (-(rn / 0.05).powi(2)).exp() * 0.35
                    + (-rn / 0.18).exp() * 0.08;
                // Starburst: thin rays fading outward.
                let mut burst = 0.0;
                if rn < 0.7 {
                    let th = dy.atan2(dx).rem_euclid(TAU);
                    let list: &[(f32, f32, f32)] =
                        if rr >= bin_r { &bins[((th * bin_scale) as usize) % BINS] } else { &rays };
                    let r_eff = rr.max(1.0) * inv_ray_w;
                    for &(a, amp, reach) in list {
                        let mut dd = (th - a).abs();
                        if dd > PI {
                            dd = TAU - dd;
                        }
                        let perp = dd * r_eff;
                        if perp < 3.5 {
                            burst += amp * (-perp * perp).exp() * (-rn / reach).exp();
                        }
                    }
                }
                burst *= 0.3;
                for c in 0..3 {
                    l[c] += col[c] * (core + burst);
                }
                // Rainbow ring around the light.
                if (rr - ring_r).abs() < diag * 0.06 {
                    for (c, off) in [(0usize, 1.02f32), (1, 1.0), (2, 0.98)] {
                        let dr = (rr - ring_r * off) * inv_ring_w;
                        l[c] += gs * 0.025 * (-dr * dr).exp();
                    }
                }
                // Ghosts along the axis through the center.
                for g in &ghosts {
                    let (qx, qy) = (px - g.gx, py - g.gy);
                    if qx.abs() > g.bound || qy.abs() > g.bound {
                        continue;
                    }
                    let dpoly = poly(qx, qy);
                    let inside = ((g.r - dpoly) / edge).clamp(0.0, 1.0);
                    let rim = (-((dpoly - g.r * 0.92) / (g.r * 0.08)).powi(2)).exp();
                    let fall = (0.55 + 0.45 * (dpoly / g.r).min(1.0)) * inside;
                    let k = gs * g.amp * (fall + rim * 0.8 * inside.max(0.2));
                    for c in 0..3 {
                        l[c] += k * g.tint[c] * col[c];
                    }
                }
                let px4 = &mut row[x * 4..x * 4 + 4];
                for c in 0..3 {
                    px4[c] += l[c] * st;
                }
            }
        });
    });
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Color;
    use doodla_core::op::{Env, Target};

    fn scene() -> Layer {
        let mut l = Layer::filled(96, 64, 1.0, Color::rgb(0.05, 0.05, 0.08));
        for y in 28..36 {
            for x in 44..52 {
                l.set_pixel(x, y, [1.0, 1.0, 1.0, 1.0]);
            }
        }
        l
    }

    #[test]
    fn every_light_op_runs_and_adds_light() {
        let mut reg = Registry::new();
        register(&mut reg);
        for op in reg.ops().to_vec() {
            let mut l = scene();
            let before: f32 = l.data.iter().sum();
            reg.call(op.name, Target::Layer(&mut l), vec![], Env::default()).unwrap();
            assert!(l.data.iter().all(|v| v.is_finite()), "{}", op.name);
            let after: f32 = l.data.iter().sum();
            if op.name != "vignette" && op.name != "chromatic_aberration" {
                assert!(after > before, "{} did not add light", op.name);
            }
        }
    }

    #[test]
    fn bloom_spreads_light_into_the_dark() {
        let mut reg = Registry::new();
        register(&mut reg);
        let mut l = scene();
        reg.call("bloom", Target::Layer(&mut l), vec![("radius".into(), Value::Float(10.0))], Env::default()).unwrap();
        assert!(l.pixel(40, 32)[0] > 0.1);
        assert!(l.pixel(2, 2)[0] < 0.2);
    }
}
