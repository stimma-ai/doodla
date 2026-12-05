//! Sharpening: unsharp mask, high pass, clarity (local contrast) and smart sharpen
//! (deconvolution).

use crate::smooth::guided1;
use crate::util::{self, LUMA, luma, smoothstep, unpremul};
use doodla_core::blur::{self as core_blur, Edge};
use doodla_core::color::{linear_to_srgb, srgb_to_linear_fast};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::{Field, Layer, Rect, par};

/// Adds the sharpening ops.
pub fn register(reg: &mut Registry) {
    for op in [SHARPEN, HIGH_PASS, CLARITY, SMART_SHARPEN] {
        reg.add(op);
    }
}

const F: &str = "filters";

/// Straight encoded luma of every pixel.
fn luma_plane(l: &Layer) -> Vec<f32> {
    let mut out = vec![0.0f32; l.width * l.height];
    let w = l.width;
    par::rows_mut(&mut out, w, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            let (c, _) = unpremul(&l.data[(y * w + x) * 4..]);
            *v = luma(c);
        }
    });
    out
}

fn gauss1(data: Vec<f32>, w: usize, h: usize, sigma: f32) -> Vec<f32> {
    let mut f = Field::from_data(w, h, Rect::new(0.0, 0.0, w as f64, h as f64), data);
    core_blur::gaussian_field(&mut f, sigma, sigma, Edge::Extend);
    f.data
}

/// Adds `delta[i]` to the straight color of each pixel.
fn add_luma(l: &mut Layer, delta: &[f32]) {
    let w = l.width;
    util::map_rgb_xy(l, |x, y, c| {
        let d = delta[y * w + x];
        [c[0] + d, c[1] + d, c[2] + d]
    });
}

/// Unsharp mask.
pub const SHARPEN: OpSpec = OpSpec {
    name: "sharpen",
    family: F,
    kind: OpKind::Filter,
    doc: "Unsharp mask: exaggerates the difference between the image and a blurred copy, crisping detail at the scale of the radius. threshold leaves low-contrast texture (skin, sky noise) alone.",
    params: &[
        ParamSpec::float("strength", 1.0)
            .range(0.0, 20.0)
            .sweep(0.0, 3.0)
            .doc("How much to boost detail; 1 doubles it."),
        ParamSpec::length("radius", 1.0)
            .range(0.0, 1.0e4)
            .sweep(0.3, 6.0)
            .doc("Scale of the detail to sharpen, in document units."),
        ParamSpec::float("threshold", 0.0)
            .range(0.0, 1.0)
            .sweep(0.0, 0.1)
            .doc("Differences smaller than this (0..1) are not sharpened."),
        ParamSpec::bool("luminance", true)
            .doc("Sharpen brightness only (no color fringes); False sharpens each channel."),
    ],
    run: sharpen,
};

fn sharpen(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let s = p.f("strength") as f32;
    let r = p.len("radius") as f32;
    let t = p.f("threshold") as f32;
    let lum = p.b("luminance");
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if r <= 0.0 || s == 0.0 {
        return Ok(Value::None);
    }
    let gate = move |d: f32| if t > 0.0 { d * smoothstep(t * 0.5, t, d.abs()) } else { d };
    if lum {
        let l = luma_plane(layer);
        let b = gauss1(l.clone(), w, h, r);
        let delta: Vec<f32> = l.iter().zip(&b).map(|(a, b)| s * gate(a - b)).collect();
        add_luma(layer, &delta);
    } else {
        let mut b = layer.clone();
        core_blur::gaussian_layer(&mut b, r, r, Edge::Extend, false);
        util::map_rgb_xy(layer, |x, y, c| {
            let (bc, ba) = unpremul(&b.data[(y * w + x) * 4..]);
            if ba <= 0.0 {
                return c;
            }
            [c[0] + s * gate(c[0] - bc[0]), c[1] + s * gate(c[1] - bc[1]), c[2] + s * gate(c[2] - bc[2])]
        });
    }
    Ok(Value::None)
}

/// High pass.
pub const HIGH_PASS: OpSpec = OpSpec {
    name: "high_pass",
    family: F,
    kind: OpKind::Filter,
    doc: "Keeps only detail finer than the radius, on middle gray. Blend the result over the original with overlay or soft light to sharpen, or use it to find edges and texture.",
    params: &[ParamSpec::length("radius", 3.0)
        .range(0.0, 1.0e4)
        .sweep(0.5, 20.0)
        .doc("Detail coarser than this is removed, in document units.")],
    run: high_pass,
};

fn high_pass(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let layer = ctx.layer()?;
    let w = layer.width;
    let mut b = layer.clone();
    core_blur::gaussian_layer(&mut b, r, r, Edge::Extend, false);
    util::map_rgb_xy(layer, |x, y, c| {
        let (bc, ba) = unpremul(&b.data[(y * w + x) * 4..]);
        if ba <= 0.0 {
            return [0.5; 3];
        }
        [0.5 + c[0] - bc[0], 0.5 + c[1] - bc[1], 0.5 + c[2] - bc[2]]
    });
    Ok(Value::None)
}

/// Clarity.
pub const CLARITY: OpSpec = OpSpec {
    name: "clarity",
    family: F,
    kind: OpKind::Filter,
    doc: "Local contrast: deepens the midtone contrast of mid-sized detail (texture, clouds, faces) without halos at strong edges. Negative values soften for a dreamy glow.",
    params: &[
        ParamSpec::float("strength", 0.5)
            .range(-1.0, 3.0)
            .sweep(-1.0, 1.5)
            .doc("-1 softens, 0 does nothing, 1 is strong."),
        ParamSpec::length("radius", 25.0)
            .range(0.0, 1.0e4)
            .sweep(5.0, 60.0)
            .doc("Size of the detail to bring out, in document units."),
    ],
    run: clarity,
};

fn clarity(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let s = p.f("strength") as f32;
    let r = p.len("radius").round().max(1.0) as usize;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let l = luma_plane(layer);
    // Edge-aware base: strong edges belong to the base, so the detail layer (and the
    // boost) carries no halo around them.
    let base = guided1(&l, w, h, r, 0.012);
    let delta: Vec<f32> = l
        .iter()
        .zip(&base)
        .map(|(&v, &b)| {
            let m = 1.0 - (2.0 * v.clamp(0.0, 1.0) - 1.0).powi(2);
            s * 1.5 * (v - b) * (0.25 + 0.75 * m)
        })
        .collect();
    add_luma(layer, &delta);
    Ok(Value::None)
}

/// Smart sharpen.
pub const SMART_SHARPEN: OpSpec = OpSpec {
    name: "smart_sharpen",
    family: F,
    kind: OpKind::Filter,
    doc: "Deconvolution sharpening: estimates the image before a Gaussian blur of the given radius and restores it, recovering soft focus and blurred type with fewer halos than sharpen.",
    params: &[
        ParamSpec::length("radius", 1.5)
            .range(0.0, 50.0)
            .sweep(0.5, 4.0)
            .doc("Radius of the blur to undo, in document units."),
        ParamSpec::float("strength", 1.0)
            .range(0.0, 3.0)
            .sweep(0.0, 2.0)
            .doc("How much of the restored detail to apply."),
        ParamSpec::int("iterations", 10)
            .range(1.0, 100.0)
            .sweep(2.0, 30.0)
            .doc("More iterations restore more detail (and more noise)."),
    ],
    run: smart_sharpen,
};

fn smart_sharpen(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let s = p.f("strength") as f32;
    let n = p.i("iterations") as usize;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if r <= 0.0 || s == 0.0 {
        return Ok(Value::None);
    }
    // Richardson-Lucy on linear luminance.
    let y: Vec<f32> = layer
        .data
        .chunks_exact(4)
        .map(|px| {
            let (c, _) = unpremul(px);
            (LUMA[0] * srgb_to_linear_fast(c[0])
                + LUMA[1] * srgb_to_linear_fast(c[1])
                + LUMA[2] * srgb_to_linear_fast(c[2]))
            .max(0.0)
                + 1e-4
        })
        .collect();
    let mut u = y.clone();
    for _ in 0..n {
        let est = gauss1(u.clone(), w, h, r);
        let ratio: Vec<f32> = y.iter().zip(&est).map(|(a, b)| (a / b.max(1e-5)).clamp(0.2, 5.0)).collect();
        let corr = gauss1(ratio, w, h, r);
        par::chunks_mut(&mut u, 4096, |ci, ch| {
            for (k, v) in ch.iter_mut().enumerate() {
                *v *= corr[ci * 4096 + k];
            }
        });
    }
    let wd = w;
    util::map_rgb_xy(layer, |x, yy, c| {
        let i = yy * wd + x;
        let d = s * (u[i] - y[i]);
        let lin = c.map(|v| srgb_to_linear_fast(v) + d);
        lin.map(linear_to_srgb)
    });
    Ok(Value::None)
}
