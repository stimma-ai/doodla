//! Light: effects that model how lenses, film and air scatter light. All of them work
//! in linear light (with `linear=True`, the default) and add light rather than paint
//! over the image, so they stay plausible on any scene. On a transparent layer the
//! added light rides on zero-alpha pixels and shows when the layer is composited.

use crate::util::{center, doc_to_px, linear_rgb, luma, smoothstep};
use crate::warp::{Edges, Sampler};
use doodla_core::blur::{self, Edge};
use doodla_core::noise::{Noise, NoiseKind};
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
fn in_linear(layer: &mut Layer, linear: bool, f: impl FnOnce(&mut [f32], usize, usize)) {
    let (w, h) = (layer.width, layer.height);
    if linear {
        color::to_linear_premul(&mut layer.data);
    }
    f(&mut layer.data, w, h);
    if linear {
        color::to_srgb_premul(&mut layer.data);
    }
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

/// Adds `gain * tint * src` (a half-resolution buffer, upsampled bilinearly) to `dst`.
fn add_up(dst: &mut [f32], w: usize, h: usize, src: &[f32], w2: usize, h2: usize, gain: f32, tint: [f32; 3]) {
    let scale_x = w2 as f32 / w as f32;
    let scale_y = h2 as f32 / h as f32;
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
            for c in 0..3 {
                let a = src[(j0 * w2 + i0) * 4 + c] + (src[(j0 * w2 + i1) * 4 + c] - src[(j0 * w2 + i0) * 4 + c]) * tx;
                let b = src[(j1 * w2 + i0) * 4 + c] + (src[(j1 * w2 + i1) * 4 + c] - src[(j1 * w2 + i0) * 4 + c]) * tx;
                row[x * 4 + c] += gain * tint[c] * (a + (b - a) * ty);
            }
        }
    });
}

/// Sum of Gaussian blurs of `src` at deviations `sigmas` (pixels) with `weights`.
fn scatter(src: &[f32], w: usize, h: usize, sigmas: &[f32], weights: &[f32]) -> Vec<f32> {
    let mut acc = vec![0.0f32; src.len()];
    for (&s, &wt) in sigmas.iter().zip(weights) {
        let mut b = src.to_vec();
        blur::gaussian_planes::<4>(&mut b, w, h, s.max(0.3), s.max(0.3), Edge::Transparent);
        acc.iter_mut().zip(&b).for_each(|(a, v)| *a += wt * v);
    }
    acc
}

/// Light shed by `src` (full resolution), blurred at `sigmas`, added to `dst`. Small
/// details are kept at full resolution; wide glows run at half resolution.
fn add_scatter(
    dst: &mut [f32],
    src: &[f32],
    w: usize,
    h: usize,
    sigmas: &[f32],
    weights: &[f32],
    gain: f32,
    tint: [f32; 3],
) {
    let smallest = sigmas.iter().cloned().fold(f32::INFINITY, f32::min);
    if smallest >= 3.0 && w > 8 && h > 8 {
        let (hb, w2, h2) = half(src, w, h);
        let s2: Vec<f32> = sigmas.iter().map(|s| s * 0.5).collect();
        let sc = scatter(&hb, w2, h2, &s2, weights);
        add_up(dst, w, h, &sc, w2, h2, gain, tint);
    } else {
        let sc = scatter(src, w, h, sigmas, weights);
        par::rows_zip_mut(dst, w * 4, &sc, w * 4, |_, d, s| {
            for (dp, sp) in d.chunks_exact_mut(4).zip(s.chunks_exact(4)) {
                for c in 0..3 {
                    dp[c] += gain * tint[c] * sp[c];
                }
            }
        });
    }
}

fn threshold_lin(p: &Params) -> f32 {
    color::srgb_to_linear(p.f("threshold") as f32)
}

// ---------------------------------------------------------------------------
// bloom, glow, halation

/// Thresholded multi-scale bloom.
pub const BLOOM: OpSpec = OpSpec {
    name: "bloom",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Bright parts of the image bleed light into their surroundings, as in a real lens: a tight halo plus a wide, faint skirt.",
    params: &[
        THRESHOLD,
        ParamSpec::float("knee", 0.5).range(0.0, 1.0).doc("Softness of the threshold, as a fraction of it."),
        ParamSpec::float("strength", 1.0).range(0.0, 20.0).sweep(0.0, 2.0).doc("How much light is added."),
        ParamSpec::length("radius", 50.0)
            .range(0.0, 1e6)
            .sweep(5.0, 120.0)
            .doc("Reach of the widest glow (a Gaussian deviation), in document units."),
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
    let tint = linear_rgb(p.color("color"));
    let layer = ctx.layer()?;
    in_linear(layer, p.b("linear"), |d, w, h| {
        let b = bright_pass(d, t, knee);
        add_scatter(d, &b, w, h, &[r / 16.0, r / 6.0, r / 2.5, r], &[0.4, 0.3, 0.2, 0.1], s, tint);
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
    let tint = linear_rgb(p.color("color"));
    let layer = ctx.layer()?;
    in_linear(layer, p.b("linear"), |d, w, h| {
        let src = d.to_vec();
        add_scatter(d, &src, w, h, &[r / 3.0, r], &[0.6, 0.4], s, tint);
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
    let tint = linear_rgb(p.color("color"));
    let layer = ctx.layer()?;
    in_linear(layer, p.b("linear"), |d, w, h| {
        // Halation is driven by the red-sensitive layer: use the highlights' red light.
        let mut b = bright_pass(d, t, 0.6);
        for px in b.chunks_exact_mut(4) {
            let m = px[0].max(px[1]).max(px[2]);
            px[0] = m;
            px[1] = m;
            px[2] = m;
        }
        add_scatter(d, &b, w, h, &[r * 0.5, r * 1.5], &[0.6, 0.4], s, tint);
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// light leak, vignette

/// Film light leak.
pub const LIGHT_LEAK: OpSpec = OpSpec {
    name: "light_leak",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Warm, uneven light spilling in from one edge, as when light gets into a film camera.",
    params: &[
        ParamSpec::angle("angle", 0.0).doc(
            "Which edge the light comes from, as a direction from the center in radians (0: right, 1.57: bottom).",
        ),
        ParamSpec::length("size", 450.0)
            .range(1e-6, 1e9)
            .sweep(150.0, 900.0)
            .doc("How far the light reaches in, in document units."),
        ParamSpec::float("strength", 0.8).range(0.0, 4.0).sweep(0.0, 1.5).doc("How bright the leak is."),
        ParamSpec::color("color", "#ff8a2a").doc("Main color of the leak."),
        ParamSpec::color("color2", "#ff2d6f").doc("Second color it shifts toward."),
        ParamSpec::seed("seed").doc("Random seed for the leak's shape; defaults to the program seed."),
        LINEAR,
    ],
    run: light_leak,
};

/// Screens light `l` (straight, linear) into a premultiplied pixel, keeping its alpha.
#[inline]
fn screen_into(px: &mut [f32], l: [f32; 3]) {
    let a = px[3];
    for c in 0..3 {
        px[c] += l[c].max(0.0) * (a - px[c]).max(0.0);
    }
}

fn light_leak(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let ang = p.angle("angle") as f32;
    let size = p.len("size") as f32;
    let s = p.f("strength") as f32;
    let c1 = linear_rgb(p.color("color"));
    let c2 = linear_rgb(p.color("color2"));
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width as f32, layer.height as f32);
    let (cx, cy) = (w / 2.0, h / 2.0);
    let (dx, dy) = (ang.cos(), ang.sin());
    // Entry point: where the direction leaves the frame.
    let tx = if dx.abs() > 1e-6 { (w / 2.0) / dx.abs() } else { f32::INFINITY };
    let ty = if dy.abs() > 1e-6 { (h / 2.0) / dy.abs() } else { f32::INFINITY };
    let t = tx.min(ty);
    let (ex, ey) = (cx + dx * t, cy + dy * t);
    let density = layer.density as f32;
    let noise = Noise::new(seed);
    let n2 = Noise::new(seed ^ 0xa5a5_1234);
    in_linear(layer, p.b("linear"), |d, wi, _| {
        par::rows_mut(d, wi * 4, |y, row| {
            let py = y as f32 + 0.5;
            for x in 0..wi {
                let px = x as f32 + 0.5;
                let (rx, ry) = (px - ex, py - ey);
                // Along the entry direction (depth) and across it.
                let depth = -(rx * dx + ry * dy) / size;
                let across = (-rx * dy + ry * dx) / size;
                let (u, v) = ((px / density / 300.0) as f64, (py / density / 300.0) as f64);
                let wob = noise.fbm2(NoiseKind::Simplex, u, v, 3.0, 0.5);
                let d2 = (depth.max(0.0) * (1.0 + 0.35 * wob)).powi(2) + (across * 0.55).powi(2);
                let f = (-d2 * 2.2).exp() * (0.75 + 0.5 * wob) * s;
                if f < 1e-4 {
                    continue;
                }
                let m = (0.5 + 0.5 * n2.fbm2(NoiseKind::Simplex, u * 0.7 + 3.1, v * 0.7, 2.0, 0.5) + across * 0.4)
                    .clamp(0.0, 1.0);
                let col = [c1[0] + (c2[0] - c1[0]) * m, c1[1] + (c2[1] - c1[1]) * m, c1[2] + (c2[2] - c1[2]) * m];
                // A hot, nearly white core right at the edge.
                let hot = smoothstep(0.35, 0.0, depth) * f;
                let l = [col[0] * f + hot * 0.3, col[1] * f + hot * 0.25, col[2] * f + hot * 0.15];
                screen_into(&mut row[x * 4..x * 4 + 4], [l[0].min(1.0), l[1].min(1.0), l[2].min(1.0)]);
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
    let layer = ctx.layer()?;
    let (cx, cy) = center(p, layer);
    let (hw, hh) = (layer.width as f32 / 2.0, layer.height as f32 / 2.0);
    let r0 = hw.min(hh);
    in_linear(layer, linear, |d, w, _| {
        par::rows_mut(d, w * 4, |y, row| {
            let qy = y as f32 + 0.5 - cy;
            for x in 0..w {
                let qx = x as f32 + 0.5 - cx;
                let dist = match shape.as_str() {
                    "circle" => (qx * qx + qy * qy).sqrt() / r0,
                    "rectangle" => ((qx / hw).abs().powi(6) + (qy / hh).abs().powi(6)).powf(1.0 / 6.0),
                    _ => ((qx / hw).powi(2) + (qy / hh).powi(2)).sqrt(),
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
    let layer = ctx.layer()?;
    let (cx, cy) = center(p, layer);
    let (w, h) = (layer.width, layer.height);
    let r0 = ((w * w + h * h) as f32).sqrt() / 2.0;
    let n = ((st.abs() / 1.5).ceil() as usize).clamp(3, 15);
    let spec = spectrum(n);
    let mut src = std::mem::take(&mut layer.data);
    if linear {
        color::to_linear_premul(&mut src);
    }
    let sampler = Sampler::new(src, w, h, Edges::Extend, Edges::Extend, 1);
    let mut out = vec![0.0f32; w * h * 4];
    par::rows_mut(&mut out, w * 4, |y, row| {
        let py = y as f32 + 0.5;
        for x in 0..w {
            let px = x as f32 + 0.5;
            let mut acc = [0.0f32; 4];
            for (l, wt) in &spec {
                let off = (l - 0.5) * st;
                let (sx, sy) = if radial {
                    let k = 1.0 / (1.0 + off / r0);
                    (cx + (px - cx) * k, cy + (py - cy) * k)
                } else {
                    (px - ca * off, py - sa * off)
                };
                let s = sampler.bicubic(sx, sy);
                acc[0] += wt[0] * s[0];
                acc[1] += wt[1] * s[1];
                acc[2] += wt[2] * s[2];
                acc[3] += s[3] / n as f32;
            }
            acc[3] = acc[3].clamp(0.0, 1.0);
            for c in 0..3 {
                acc[c] = acc[c].max(0.0);
            }
            row[x * 4..x * 4 + 4].copy_from_slice(&acc);
        }
    });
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
    doc: "Shafts of light streaming from a bright point through the scene, like sun through haze or trees.",
    params: &[
        ParamSpec::length("x", 0.0).optional().doc("Light source x in document units; defaults to the center."),
        ParamSpec::length("y", 0.0).optional().doc("Light source y in document units; defaults to the center."),
        ParamSpec::float("length", 0.7)
            .range(0.0, 0.99)
            .sweep(0.2, 0.95)
            .doc("How far the rays reach, as a fraction of the distance to the source."),
        ParamSpec::float("strength", 1.0).range(0.0, 20.0).sweep(0.0, 2.0).doc("Brightness of the rays."),
        ParamSpec::float("threshold", 0.6)
            .range(0.0, 10.0)
            .sweep(0.2, 1.0)
            .doc("Brightness (0..1, as displayed) above which pixels send out rays."),
        ParamSpec::float("decay", 1.0)
            .range(0.0, 10.0)
            .sweep(0.0, 3.0)
            .doc("How quickly the rays fade with distance (0: not at all)."),
        ParamSpec::color("color", "#fff2d8").doc("Tint of the rays."),
        LINEAR,
    ],
    run: light_rays,
};

fn light_rays(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let len = p.f("length") as f32;
    let s = p.f("strength") as f32;
    let t = threshold_lin(p);
    let decay = p.f("decay") as f32;
    let tint = linear_rgb(p.color("color"));
    let layer = ctx.layer()?;
    let (lx, ly) = center(p, layer);
    in_linear(layer, p.b("linear"), |d, w, h| {
        let b = bright_pass(d, t, 0.5);
        let (mut cur, w2, h2) = half(&b, w, h);
        let (lx2, ly2) = (lx * 0.5, ly * 0.5);
        // Radial blur toward the light as three passes of 8 taps whose scales are
        // powers of each other, so they compose into one 512-tap exponential kernel.
        let dtot = -(1.0 - len).ln();
        for pass in 0..3 {
            let step = dtot / 8f32.powi(3 - pass);
            let taps: Vec<(f32, f32)> = (0..8)
                .map(|i| {
                    let u = i as f32 * step;
                    ((-u).exp(), (-decay * 3.0 * u / dtot.max(1e-6)).exp())
                })
                .collect();
            let norm: f32 = taps.iter().map(|t| t.1).sum();
            let sampler = Sampler::new(cur, w2, h2, Edges::Transparent, Edges::Transparent, 1);
            let mut next = vec![0.0f32; w2 * h2 * 4];
            par::rows_mut(&mut next, w2 * 4, |y, row| {
                let py = y as f32 + 0.5;
                for x in 0..w2 {
                    let px = x as f32 + 0.5;
                    let mut acc = [0.0f32; 4];
                    for (k, wt) in &taps {
                        let v = sampler.bilinear(0, lx2 + (px - lx2) * k, ly2 + (py - ly2) * k);
                        for c in 0..3 {
                            acc[c] += v[c] * wt;
                        }
                    }
                    for c in 0..3 {
                        row[x * 4 + c] = acc[c] / norm;
                    }
                }
            });
            cur = next;
        }
        add_up(d, w, h, &cur, w2, h2, s * 2.0, tint);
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
    let tint = linear_rgb(p.color("color"));
    let layer = ctx.layer()?;
    in_linear(layer, p.b("linear"), |d, w, h| {
        let b = bright_pass(d, t, 0.3);
        let (mut hb, w2, h2) = half(&b, w, h);
        if ang.abs() > 1e-4 {
            // Rotate into the streak frame, streak horizontally, rotate back.
            let (c, sn) = (ang.cos(), ang.sin());
            let (cx, cy) = (w2 as f32 / 2.0, h2 as f32 / 2.0);
            let samp = Sampler::new(std::mem::take(&mut hb), w2, h2, Edges::Transparent, Edges::Transparent, 1);
            let mut rot = vec![0.0f32; w2 * h2 * 4];
            par::rows_mut(&mut rot, w2 * 4, |y, row| {
                for x in 0..w2 {
                    let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                    let v = samp.bilinear(0, cx + dx * c - dy * sn, cy + dx * sn + dy * c);
                    row[x * 4..x * 4 + 4].copy_from_slice(&v);
                }
            });
            let mut streak = vec![0.0f32; rot.len()];
            for (sx, wt) in [(0.04, 0.45), (0.15, 0.3), (0.45, 0.25)] {
                let mut bb = rot.clone();
                blur::gaussian_planes::<4>(&mut bb, w2, h2, len * 0.5 * sx * 2.0, 0.6, Edge::Transparent);
                streak.iter_mut().zip(&bb).for_each(|(a, v)| *a += wt * v);
            }
            let samp = Sampler::new(streak, w2, h2, Edges::Transparent, Edges::Transparent, 1);
            hb = vec![0.0f32; w2 * h2 * 4];
            par::rows_mut(&mut hb, w2 * 4, |y, row| {
                for x in 0..w2 {
                    let (dx, dy) = (x as f32 + 0.5 - cx, y as f32 + 0.5 - cy);
                    let v = samp.bilinear(0, cx + dx * c + dy * sn, cy - dx * sn + dy * c);
                    row[x * 4..x * 4 + 4].copy_from_slice(&v);
                }
            });
        } else {
            let mut streak = vec![0.0f32; hb.len()];
            for (sx, wt) in [(0.04, 0.45), (0.15, 0.3), (0.45, 0.25)] {
                let mut bb = hb.clone();
                blur::gaussian_planes::<4>(&mut bb, w2, h2, len * 0.5 * sx * 2.0, 0.6, Edge::Transparent);
                streak.iter_mut().zip(&bb).for_each(|(a, v)| *a += wt * v);
            }
            hb = streak;
        }
        // Streaks are dimmer far out but long: scale so a point light reads clearly.
        add_up(d, w, h, &hb, w2, h2, s * 6.0, tint);
    });
    Ok(Value::None)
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
    in_linear(layer, p.b("linear"), |d, w, h| {
        let mut b = d.to_vec();
        blur::gaussian_planes::<4>(&mut b, w, h, r, r, Edge::Extend);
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
    t: f32,
    r: f32,
    amp: f32,
    tint: [f32; 3],
}

fn lens_flare(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let st = p.f("strength") as f32;
    let gs = p.f("ghosts") as f32;
    let blades = p.i("blades") as usize;
    let col = linear_rgb(p.color("color"));
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let lx_doc = if p.is_set("x") { p.f("x") } else { ext.x + ext.w / 3.0 };
    let ly_doc = if p.is_set("y") { p.f("y") } else { ext.y + ext.h / 4.0 };
    let (lx, ly) = doc_to_px(layer, lx_doc, ly_doc);
    let (w, h) = (layer.width, layer.height);
    let diag = ((w * w + h * h) as f32).sqrt();
    let (cx, cy) = (w as f32 / 2.0, h as f32 / 2.0);
    let mut r = rng::rng(seed, 77);
    let tints = [[1.0, 0.75, 0.55], [0.55, 1.0, 0.75], [0.6, 0.75, 1.0], [1.0, 0.6, 0.9], [0.9, 1.0, 0.6]];
    let ghosts: Vec<Ghost> = (0..7)
        .map(|i| {
            let t = [0.35, 0.62, 0.9, 1.25, 1.5, 1.85, 2.2][i] + r.range(-0.06, 0.06) as f32;
            Ghost {
                t,
                r: diag * r.range(0.008, 0.04) as f32,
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
                i as f32 * PI / blades as f32 + r.range(-0.03, 0.03) as f32,
                r.range(0.5, 1.0) as f32,
                r.range(0.05, 0.12) as f32,
            )
        })
        .collect();
    for _ in 0..40 {
        rays.push((r.range(0.0, TAU as f64) as f32, r.range(0.1, 0.35) as f32, r.range(0.02, 0.06) as f32));
    }
    let rot = r.range(0.0, TAU as f64) as f32;
    let poly = |qx: f32, qy: f32| -> f32 {
        // Distance-like measure to a regular polygon (or circle) of unit inradius.
        if blades < 3 {
            return (qx * qx + qy * qy).sqrt();
        }
        let a = qy.atan2(qx) - rot;
        let seg = TAU / blades as f32;
        let k = (a / seg).floor() * seg + seg / 2.0;
        let rr = (qx * qx + qy * qy).sqrt();
        rr * (a - k).cos()
    };
    let (vx, vy) = (cx - lx, cy - ly);
    let ring_r = diag * 0.28;
    let edge = (1.5f32).max(diag / 900.0);
    in_linear(layer, p.b("linear"), |d, wi, _| {
        par::rows_mut(d, wi * 4, |y, row| {
            let py = y as f32 + 0.5;
            for x in 0..wi {
                let px = x as f32 + 0.5;
                let (dx, dy) = (px - lx, py - ly);
                let rr = (dx * dx + dy * dy).sqrt();
                let rn = rr / diag;
                // Glow: a hot core and a wide, faint skirt.
                let mut l = [0.0f32; 3];
                let core = (-(rn / 0.012).powi(2)).exp() * 2.0
                    + (-(rn / 0.05).powi(2)).exp() * 0.35
                    + (-rn / 0.18).exp() * 0.08;
                // Starburst: thin rays fading outward.
                let th = dy.atan2(dx);
                let mut burst = 0.0;
                let ray_w = diag * 0.001 + 0.5;
                if rn < 0.7 {
                    for (a, amp, reach) in &rays {
                        let dd = ((th - a + PI).rem_euclid(TAU) - PI).abs();
                        let perp = dd * rr.max(1.0) / ray_w;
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
                for (c, off) in [(0usize, 1.02f32), (1, 1.0), (2, 0.98)] {
                    let dr = (rr - ring_r * off) / (diag * 0.012);
                    l[c] += gs * 0.025 * (-dr * dr).exp();
                }
                // Ghosts along the axis through the center.
                for g in &ghosts {
                    let (gx, gy) = (lx + vx * g.t, ly + vy * g.t);
                    let (qx, qy) = (px - gx, py - gy);
                    if qx.abs() > g.r * 1.6 || qy.abs() > g.r * 1.6 {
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
    let _ = h;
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
