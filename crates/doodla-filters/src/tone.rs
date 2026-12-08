//! Color and tone: point operations on the straight, encoded color of each pixel.
//!
//! Tone curves work on sRGB-encoded values (the perceptual working space). Ops that
//! model light (exposure, temperature, channel mixing, tone mapping) work in linear
//! light. Hue-aware ops decide hue families in HSV terms and change color in OKLCH,
//! so a saturation change keeps lightness steady.
//!
//! Every op evaluates its exact per-pixel formula directly (no coarse 3D lookup
//! table), vectorized 8 pixels at a time when AVX2 + FMA is available.

use crate::simd;
use crate::util::{self, LUMA, Lut1, hue_band, hue_sat, hue_weights, luma, map_rgb, smoothstep};
use doodla_core::color::{
    Oklab, linear_to_srgb_fast as linear_to_srgb, oklab_to_linear, srgb_to_linear, srgb_to_linear_fast,
};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Registry, Value};
use doodla_core::{Color, Error, Layer, Result, par};

/// Adds the color and tone ops.
pub fn register(reg: &mut Registry) {
    for op in [
        LEVELS,
        CURVES,
        EXPOSURE,
        BRIGHTNESS_CONTRAST,
        HUE_SATURATION,
        VIBRANCE,
        COLOR_BALANCE,
        TEMPERATURE,
        CHANNEL_MIXER,
        BLACK_AND_WHITE,
        INVERT,
        THRESHOLD,
        POSTERIZE,
        SEPIA,
        DUOTONE,
        TRITONE,
        GRADIENT_MAP,
        SELECTIVE_COLOR,
        MATCH_COLOR,
        TONE_MAP,
    ] {
        reg.add(op);
    }
}

const F: &str = "filters";
const LUT_N: usize = 1024;
const CHUNK_FLOATS: usize = 4 * 4096;

const CHANNELS: [&str; 4] = ["rgb", "red", "green", "blue"];

fn channel_mask(name: &str) -> [bool; 3] {
    match name {
        "red" => [true, false, false],
        "green" => [false, true, false],
        "blue" => [false, false, true],
        _ => [true, true, true],
    }
}

/// Applies a per-channel lookup to the selected channels.
fn apply_lut(ctx: &mut OpCtx, lut: Lut1, chans: [bool; 3]) -> Result<Value> {
    let layer = ctx.layer()?;
    if chans == [true, true, true] {
        map_rgb(layer, |c| [lut.get(c[0]), lut.get(c[1]), lut.get(c[2])]);
    } else {
        map_rgb(layer, |c| {
            [
                if chans[0] { lut.get(c[0]) } else { c[0] },
                if chans[1] { lut.get(c[1]) } else { c[1] },
                if chans[2] { lut.get(c[2]) } else { c[2] },
            ]
        });
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Levels, curves, exposure, brightness, contrast

/// Input and output levels with a midtone gamma.
pub const LEVELS: OpSpec = OpSpec {
    name: "levels",
    family: F,
    kind: OpKind::Filter,
    doc: "Remaps tones: input black and white points become output black and white, with gamma bending the midtones (above 1 brightens).",
    params: &[
        ParamSpec::float("black", 0.0).range(0.0, 1.0).sweep(0.0, 0.4).doc("Input value that becomes out_black."),
        ParamSpec::float("white", 1.0).range(0.0, 1.0).sweep(0.6, 1.0).doc("Input value that becomes out_white."),
        ParamSpec::float("gamma", 1.0)
            .range(0.05, 20.0)
            .sweep(0.4, 2.5)
            .doc("Midtone gamma; above 1 lifts the midtones."),
        ParamSpec::float("out_black", 0.0).range(0.0, 1.0).sweep(0.0, 0.3).doc("Darkest output value."),
        ParamSpec::float("out_white", 1.0).range(0.0, 1.0).sweep(0.7, 1.0).doc("Brightest output value."),
        ParamSpec::choice("channel", &CHANNELS, "rgb").doc("Which channels to change."),
    ],
    run: levels,
};

fn levels(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (b, w, g) = (p.f("black") as f32, p.f("white") as f32, p.f("gamma") as f32);
    let (ob, ow) = (p.f("out_black") as f32, p.f("out_white") as f32);
    let span = (w - b).abs().max(1e-6).copysign(w - b);
    let inv_span = 1.0 / span;
    let out_span = ow - ob;
    let inv_g = 1.0 / g;
    let chans = channel_mask(p.s("channel"));
    let layer = ctx.layer()?;
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::levels_chunk(ch, b, inv_span, inv_g, ob, out_span, chans);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::levels_chunk(ch, b, inv_span, inv_g, ob, out_span, chans);
        });
        return Ok(Value::None);
    }
    let lut = Lut1::new(LUT_N, |x| ob + out_span * ((x - b) * inv_span).clamp(0.0, 1.0).powf(inv_g));
    apply_lut(ctx, lut, chans)
}

/// Monotone cubic interpolation through sorted points (flat beyond the ends).
pub(crate) fn monotone_spline(pts: &[[f64; 2]]) -> impl Fn(f32) -> f32 + use<> {
    let mut p: Vec<[f64; 2]> = pts.to_vec();
    p.sort_by(|a, b| a[0].total_cmp(&b[0]));
    p.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-9);
    let n = p.len();
    let mut m = vec![0.0f64; n];
    if n >= 2 {
        let d: Vec<f64> = (0..n - 1).map(|i| (p[i + 1][1] - p[i][1]) / (p[i + 1][0] - p[i][0])).collect();
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for i in 1..n - 1 {
            m[i] = if d[i - 1] * d[i] <= 0.0 { 0.0 } else { (d[i - 1] + d[i]) / 2.0 };
        }
        // Fritsch-Carlson limiter keeps each piece monotone.
        for i in 0..n - 1 {
            if d[i] == 0.0 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
                continue;
            }
            let (a, b) = (m[i] / d[i], m[i + 1] / d[i]);
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                m[i] = t * a * d[i];
                m[i + 1] = t * b * d[i];
            }
        }
    }
    move |x: f32| {
        let x = x as f64;
        if n == 0 {
            return x as f32;
        }
        if n == 1 || x <= p[0][0] {
            return p[0][1] as f32;
        }
        if x >= p[n - 1][0] {
            return p[n - 1][1] as f32;
        }
        let i = p.partition_point(|q| q[0] <= x) - 1;
        let h = p[i + 1][0] - p[i][0];
        let t = (x - p[i][0]) / h;
        let (t2, t3) = (t * t, t * t * t);
        let v = (2.0 * t3 - 3.0 * t2 + 1.0) * p[i][1]
            + (t3 - 2.0 * t2 + t) * h * m[i]
            + (-2.0 * t3 + 3.0 * t2) * p[i + 1][1]
            + (t3 - t2) * h * m[i + 1];
        v as f32
    }
}

const ANY_NONE: DefaultValue = DefaultValue::None;

/// Tone curves through control points, for all channels and per channel.
pub const CURVES: OpSpec = OpSpec {
    name: "curves",
    family: F,
    kind: OpKind::Filter,
    doc: "Tone curves: smooth monotone curves through (input, output) points in 0..1, e.g. points=[(0, 0), (0.25, 0.18), (0.75, 0.84), (1, 1)] for more contrast. red, green and blue curves apply after the main curve.",
    params: &[
        ParamSpec::new("points", ParamKind::Points, ANY_NONE)
            .doc("Main curve for all channels: (input, output) pairs in 0..1."),
        ParamSpec::new("red", ParamKind::Points, ANY_NONE).doc("Curve for red only."),
        ParamSpec::new("green", ParamKind::Points, ANY_NONE).doc("Curve for green only."),
        ParamSpec::new("blue", ParamKind::Points, ANY_NONE).doc("Curve for blue only."),
    ],
    run: curves,
};

fn curves(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    type CurveFn = Box<dyn Fn(f32) -> f32>;
    let curve = |name: &str| -> Result<Option<CurveFn>> {
        let pts = util::points("curves", name, p.get(name))?;
        if pts.is_empty() {
            return Ok(None);
        }
        if pts.len() < 2 {
            return Err(Error::value(format!("curves: {name} needs at least two points")));
        }
        Ok(Some(Box::new(monotone_spline(&pts))))
    };
    let main = curve("points")?;
    let per = [curve("red")?, curve("green")?, curve("blue")?];
    if main.is_none() && per.iter().all(Option::is_none) {
        return Ok(Value::None);
    }
    let layer = ctx.layer()?;
    if per.iter().all(Option::is_none) {
        let mf = main.unwrap();
        let lut = Lut1::new(LUT_N, mf);
        map_rgb(layer, |c| [lut.get(c[0]), lut.get(c[1]), lut.get(c[2])]);
        return Ok(Value::None);
    }
    // Compose main + per-channel into one LUT per active channel.
    let luts: [Option<Lut1>; 3] = std::array::from_fn(|k| match (&main, &per[k]) {
        (Some(m), Some(pk)) => Some(Lut1::new(LUT_N, |x| pk(m(x)))),
        (Some(m), None) => Some(Lut1::new(LUT_N, m)),
        (None, Some(pk)) => Some(Lut1::new(LUT_N, pk)),
        (None, None) => None,
    });
    map_rgb(layer, |c| {
        [
            luts[0].as_ref().map_or(c[0], |l| l.get(c[0])),
            luts[1].as_ref().map_or(c[1], |l| l.get(c[1])),
            luts[2].as_ref().map_or(c[2], |l| l.get(c[2])),
        ]
    });
    Ok(Value::None)
}

/// Exposure in stops, in linear light.
pub const EXPOSURE: OpSpec = OpSpec {
    name: "exposure",
    family: F,
    kind: OpKind::Filter,
    doc: "Photographic exposure: multiplies light by 2^stops in linear light, then adds offset and applies gamma. With no arguments it changes nothing (a neutral start for animation); exposure(stops=0.5) brightens by half a stop. Values above 1 are kept (see tone_map).",
    params: &[
        ParamSpec::float("stops", 0.0).varying().range(-20.0, 20.0).sweep(-2.0, 2.0).doc(
            "Exposure change in stops; +1 doubles the light. A Field exposes each place differently (dodge and burn).",
        ),
        ParamSpec::float("offset", 0.0)
            .range(-1.0, 1.0)
            .sweep(-0.05, 0.05)
            .doc("Added to linear light after the multiply (lifts or crushes blacks)."),
        ParamSpec::float("gamma", 1.0)
            .range(0.05, 20.0)
            .sweep(0.5, 2.0)
            .doc("Gamma on the result; above 1 lifts midtones."),
    ],
    run: exposure,
};

fn exposure(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let stops = p.scalar("stops");
    let off = p.f("offset") as f32;
    let g = 1.0 / p.f("gamma") as f32;
    let layer = ctx.layer()?;
    let Some(stops) = stops.constant() else {
        // Stops that vary per pixel.
        let f = stops.on_grid_of(layer);
        let w = layer.width;
        util::map_rgb_xy(layer, |x, y, c| {
            let k = 2f32.powf(f[y * w + x].clamp(-20.0, 20.0));
            c.map(|v| {
                let e = linear_to_srgb(srgb_to_linear(v) * k + off);
                if g == 1.0 { e } else { e.max(0.0).powf(g) }
            })
        });
        return Ok(Value::None);
    };
    let k = 2f32.powf(stops as f32);
    if k == 1.0 && off == 0.0 && g == 1.0 {
        return Ok(Value::None);
    }
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::exposure_chunk(ch, k, off, g);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::exposure_chunk(ch, k, off, g);
        });
        return Ok(Value::None);
    }
    let lut = Lut1::new(LUT_N, |x| {
        let v = srgb_to_linear(x) * k + off;
        let e = linear_to_srgb(v);
        if g == 1.0 { e } else { e.max(0.0).powf(g) }
    });
    map_rgb(layer, |c| {
        let mut o = [0.0; 3];
        for i in 0..3 {
            o[i] = if (0.0..=1.0).contains(&c[i]) {
                lut.get(c[i])
            } else {
                let e = linear_to_srgb(srgb_to_linear(c[i]) * k + off);
                if g == 1.0 { e } else { e.max(0.0).powf(g) }
            };
        }
        o
    });
    Ok(Value::None)
}

/// Brightness and contrast.
pub const BRIGHTNESS_CONTRAST: OpSpec = OpSpec {
    name: "brightness_contrast",
    family: F,
    kind: OpKind::Filter,
    doc: "Brightness lifts or lowers the midtones while black stays black and white stays white; contrast steepens tones around the pivot with a smooth S-curve (positive) or flattens them toward it (negative, -1 is flat gray). With no arguments it changes nothing; brightness_contrast(contrast=0.15) adds gentle punch.",
    params: &[
        ParamSpec::float("brightness", 0.0).range(-1.0, 1.0).sweep(-0.8, 0.8).doc("-1 to 1; 0 changes nothing."),
        ParamSpec::float("contrast", 0.0).range(-1.0, 1.0).sweep(-0.8, 0.8).doc("-1 to 1; 0 changes nothing."),
        ParamSpec::float("pivot", 0.5).range(0.01, 0.99).sweep(0.3, 0.7).doc("Tone that contrast leaves fixed."),
    ],
    run: brightness_contrast,
};

fn brightness_contrast(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let g = 2f32.powf(-1.6 * p.f("brightness") as f32);
    let v = p.f("contrast") as f32;
    let pv = p.f("pivot") as f32;
    let k = 1.0 + 3.0 * v.max(0.0);
    let layer = ctx.layer()?;
    if g == 1.0 && v == 0.0 {
        return Ok(Value::None);
    }
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::brightness_contrast_chunk(ch, g, v, pv, k);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::brightness_contrast_chunk(ch, g, v, pv, k);
        });
        return Ok(Value::None);
    }
    let lut = Lut1::new(LUT_N, move |x| {
        let x = if g != 1.0 { x.max(0.0).powf(g) } else { x };
        if v < 0.0 {
            return x + (pv - x) * -v;
        }
        if v == 0.0 {
            return x;
        }
        if x < pv {
            pv * (x / pv).max(0.0).powf(k)
        } else {
            1.0 - (1.0 - pv) * ((1.0 - x) / (1.0 - pv)).max(0.0).powf(k)
        }
    });
    apply_lut(ctx, lut, [true; 3])
}

// ---------------------------------------------------------------------------
// Hue, saturation, vibrance

/// Cube root by bit-level estimate and two Halley steps (relative error ~1e-9).
#[inline]
fn cbrt_fast(x: f32) -> f32 {
    if x == 0.0 {
        return 0.0;
    }
    let a = x.abs();
    let mut y = f32::from_bits(a.to_bits() / 3 + 709_921_077);
    for _ in 0..2 {
        let y3 = y * y * y;
        y *= (y3 + 2.0 * a) / (2.0 * y3 + a);
    }
    y.copysign(x)
}

/// Encoded RGB to OKLab (the standard OKLab matrices, with a fast cube root).
#[inline]
fn to_lab(c: [f32; 3]) -> Oklab {
    let (r, g, b) = (srgb_to_linear_fast(c[0]), srgb_to_linear_fast(c[1]), srgb_to_linear_fast(c[2]));
    let l = cbrt_fast(0.412_221_46 * r + 0.536_332_55 * g + 0.051_445_995 * b);
    let m = cbrt_fast(0.211_903_5 * r + 0.680_699_5 * g + 0.107_396_96 * b);
    let s = cbrt_fast(0.088_302_46 * r + 0.281_718_85 * g + 0.629_978_7 * b);
    Oklab {
        l: 0.210_454_26 * l + 0.793_617_8 * m - 0.004_072_047 * s,
        a: 1.977_998_5 * l - 2.428_592_2 * m + 0.450_593_7 * s,
        b: 0.025_904_037 * l + 0.782_771_77 * m - 0.808_675_77 * s,
    }
}

#[inline]
fn from_lab(o: Oklab) -> [f32; 3] {
    let l = oklab_to_linear(o);
    [linear_to_srgb(l[0]), linear_to_srgb(l[1]), linear_to_srgb(l[2])]
}

/// OKLab to encoded RGB, pulling chroma in (keeping lightness and hue) until the color
/// fits in 0..1, so saturation boosts do not clip into hue shifts.
#[inline]
fn from_lab_gamut(o: Oklab) -> [f32; 3] {
    let fits = |c: &[f32; 3]| c.iter().all(|&v| (-2e-3..=1.002).contains(&v));
    let c = oklab_to_linear(o);
    let in_l = (0.0..=1.0).contains(&o.l);
    if !in_l {
        return [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])];
    }
    if fits(&c) {
        return [
            linear_to_srgb(c[0].clamp(0.0, 1.0)),
            linear_to_srgb(c[1].clamp(0.0, 1.0)),
            linear_to_srgb(c[2].clamp(0.0, 1.0)),
        ];
    }
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..10 {
        let mid = 0.5 * (lo + hi);
        let t = oklab_to_linear(Oklab { l: o.l, a: o.a * mid, b: o.b * mid });
        if fits(&t) {
            lo = mid;
        } else {
            hi = mid;
        }
    }
    let t = oklab_to_linear(Oklab { l: o.l, a: o.a * lo, b: o.b * lo });
    [linear_to_srgb(t[0].clamp(0.0, 1.0)), linear_to_srgb(t[1].clamp(0.0, 1.0)), linear_to_srgb(t[2].clamp(0.0, 1.0))]
}

const HUE_FAMILIES: [&str; 7] = ["all", "reds", "yellows", "greens", "cyans", "blues", "magentas"];

/// Hue, saturation and lightness, for all colors or one hue range.
pub const HUE_SATURATION: OpSpec = OpSpec {
    name: "hue_saturation",
    family: F,
    kind: OpKind::Filter,
    doc: "Shifts hue, scales saturation and lifts or lowers lightness, for every color or only a hue range (colors='blues', or hue_center and hue_width). Changes keep perceived lightness and stay in gamut.",
    params: &[
        ParamSpec::angle("hue", 0.0)
            .range(-7.0, 7.0)
            .sweep(-std::f64::consts::PI, std::f64::consts::PI)
            .doc("Hue rotation in radians (or '30deg')."),
        ParamSpec::float("saturation", 0.0)
            .range(-1.0, 4.0)
            .sweep(-1.0, 1.0)
            .doc("-1 removes color, 0 keeps it, 1 doubles it."),
        ParamSpec::float("lightness", 0.0).range(-1.0, 1.0).sweep(-0.5, 0.5).doc("-1 to 1: toward black or white."),
        ParamSpec::choice("colors", &HUE_FAMILIES, "all").doc("Which colors to change."),
        ParamSpec::angle("hue_center", 0.0)
            .optional()
            .range(-7.0, 7.0)
            .sweep(0.0, std::f64::consts::TAU)
            .doc("Center of a custom hue range (0 red, 2.09 green, 4.19 blue); overrides colors."),
        ParamSpec::angle("hue_width", std::f64::consts::FRAC_PI_3)
            .range(0.0, 6.3)
            .sweep(0.3, 3.0)
            .doc("Width of the custom hue range."),
    ],
    run: hue_saturation,
};

#[derive(Clone, Copy)]
enum HueRange {
    All,
    Band { center: f32, inner: f32, outer: f32 },
}

impl HueRange {
    #[inline]
    fn weight(self, c: [f32; 3]) -> f32 {
        match self {
            HueRange::All => 1.0,
            HueRange::Band { center, inner, outer } => {
                let (h, s) = hue_sat(c);
                smoothstep(0.0, 0.12, s) * hue_band(h, center, inner, outer)
            }
        }
    }
}

fn hue_saturation(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let hue = p.angle("hue") as f32;
    let sat = p.f("saturation") as f32;
    let light = p.f("lightness") as f32;
    let layer = ctx.layer()?;
    if hue == 0.0 && sat == 0.0 && light == 0.0 {
        return Ok(Value::None);
    }
    let range = if p.is_set("hue_center") {
        let cdeg = (p.angle("hue_center") as f32).to_degrees().rem_euclid(360.0);
        let wdeg = (p.angle("hue_width") as f32).to_degrees();
        HueRange::Band { center: cdeg, inner: wdeg * 0.5, outer: wdeg * 0.5 + 30.0 }
    } else if let Some(idx) = util::HUES.iter().position(|(n, _)| *n == p.s("colors")) {
        HueRange::Band { center: util::HUES[idx].1, inner: 20.0, outer: 50.0 }
    } else {
        HueRange::All
    };
    let (ch, sh) = (hue.cos(), hue.sin());
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, chunk| unsafe {
            avx2_ops::hue_saturation_chunk(chunk, hue, ch, sh, sat, light, range);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, chunk| unsafe {
            neon_ops::hue_saturation_chunk(chunk, hue, ch, sh, sat, light, range);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| hue_sat_pixel(c, hue, ch, sh, sat, light, range));
    Ok(Value::None)
}

#[inline]
fn hue_sat_pixel(c: [f32; 3], hue: f32, ch: f32, sh: f32, sat: f32, light: f32, range: HueRange) -> [f32; 3] {
    let w = range.weight(c);
    if w <= 0.0 {
        return c;
    }
    let o = to_lab(c);
    let (cw, sw) = if w >= 1.0 { (ch, sh) } else { ((hue * w).cos(), (hue * w).sin()) };
    let k = (1.0 + sat * w).max(0.0);
    let a = (o.a * cw - o.b * sw) * k;
    let b = (o.a * sw + o.b * cw) * k;
    let lw = light * w;
    let l = if lw >= 0.0 { o.l + (1.0 - o.l) * lw } else { o.l * (1.0 + lw) };
    let fade = 1.0 - lw.abs();
    from_lab_gamut(Oklab { l, a: a * fade, b: b * fade })
}

/// Saturation that favors muted colors and spares skin tones.
pub const VIBRANCE: OpSpec = OpSpec {
    name: "vibrance",
    family: F,
    kind: OpKind::Filter,
    doc: "Smart saturation: boosts muted colors more than vivid ones and treats skin tones gently. Negative values mute the most vivid colors first.",
    params: &[ParamSpec::float("strength", 0.5)
        .range(-1.0, 2.0)
        .sweep(-1.0, 1.0)
        .doc("-1 to 1 (up to 2 for extreme).")],
    run: vibrance,
};

#[inline]
fn vibrance_pixel(c: [f32; 3], s: f32) -> [f32; 3] {
    let o = to_lab(c);
    let chroma = o.a.hypot(o.b);
    let n = (chroma / 0.25).clamp(0.0, 1.0);
    let (sc, ss) = (57f32.to_radians().cos(), 57f32.to_radians().sin());
    let cosang = if chroma > 1e-6 { (o.a * sc + o.b * ss) / chroma } else { 0.0 };
    let skin =
        smoothstep(35f32.to_radians().cos(), 12f32.to_radians().cos(), cosang) * (1.0 - smoothstep(0.08, 0.16, chroma));
    let k = if s >= 0.0 {
        1.0 + s * (1.0 - n) * (1.0 - n) * 1.6 * (1.0 - 0.6 * skin)
    } else {
        (1.0 + s * (0.3 + 0.7 * n)).max(0.0)
    };
    from_lab_gamut(Oklab { l: o.l, a: o.a * k, b: o.b * k })
}

fn vibrance(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let s = p.f("strength") as f32;
    let layer = ctx.layer()?;
    if s == 0.0 {
        return Ok(Value::None);
    }
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::vibrance_chunk(ch, s);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::vibrance_chunk(ch, s);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| vibrance_pixel(c, s));
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Color balance, temperature, channel mixer, black and white

const TRIPLE: ParamKind = ParamKind::Any;

/// Shadows, midtones and highlights color shifts.
pub const COLOR_BALANCE: OpSpec = OpSpec {
    name: "color_balance",
    family: F,
    kind: OpKind::Filter,
    doc: "Shifts the color of shadows, midtones and highlights separately. Each is (red, green, blue) in -1..1: positive pushes toward that color, negative toward its opposite (cyan, magenta, yellow). E.g. shadows=(-0.2, 0, 0.25), highlights=(0.2, 0.05, -0.2) for teal shadows and warm highlights.",
    params: &[
        ParamSpec::new("shadows", TRIPLE, ANY_NONE).doc("(red, green, blue) shift for dark tones."),
        ParamSpec::new("midtones", TRIPLE, ANY_NONE).doc("(red, green, blue) shift for middle tones."),
        ParamSpec::new("highlights", TRIPLE, ANY_NONE).doc("(red, green, blue) shift for bright tones."),
        ParamSpec::bool("preserve_luminosity", true).doc("Keep each pixel's brightness while shifting its color."),
    ],
    run: color_balance,
};

#[inline]
fn color_balance_pixel(c: [f32; 3], s: [f32; 3], m: [f32; 3], h: [f32; 3], keep: bool) -> [f32; 3] {
    let l = luma(c).clamp(0.0, 1.0);
    let ws = 1.0 - smoothstep(0.0, 0.55, l);
    let wh = smoothstep(0.45, 1.0, l);
    let wm = (1.0 - ws - wh).max(0.0);
    let mut o = c;
    for k in 0..3 {
        let d = ws * s[k] + wm * m[k] + wh * h[k];
        o[k] = if d >= 0.0 { c[k] + (1.0 - c[k]).max(0.0) * d * 0.6 } else { c[k] * (1.0 + d * 0.6) };
    }
    if keep {
        let dl = l - luma(o);
        for v in &mut o {
            *v += dl;
        }
    }
    o
}

fn color_balance(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let get = |n: &str| -> Result<[f32; 3]> {
        Ok(util::triple("color_balance", n, p.get(n), 3)?
            .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
            .unwrap_or([0.0; 3]))
    };
    let (s, m, h) = (get("shadows")?, get("midtones")?, get("highlights")?);
    let keep = p.b("preserve_luminosity");
    let layer = ctx.layer()?;
    if s == [0.0; 3] && m == [0.0; 3] && h == [0.0; 3] {
        return Ok(Value::None);
    }
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::color_balance_chunk(ch, s, m, h, keep);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::color_balance_chunk(ch, s, m, h, keep);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| color_balance_pixel(c, s, m, h, keep));
    Ok(Value::None)
}

/// CIE 1931 xy chromaticity of a blackbody at `t` kelvin (cubic fits to the
/// Planckian locus, valid 1667 K to 25000 K).
fn planck_xy(t: f64) -> (f64, f64) {
    let t = t.clamp(1667.0, 25000.0);
    let (t2, t3) = (t * t, t * t * t);
    let x = if t <= 4000.0 {
        -0.266_123_9e9 / t3 - 0.234_358_9e6 / t2 + 0.877_695_6e3 / t + 0.179_910
    } else {
        -3.025_846_9e9 / t3 + 2.107_037_9e6 / t2 + 0.222_634_7e3 / t + 0.240_390
    };
    let (x2, x3) = (x * x, x * x * x);
    let y = if t <= 2222.0 {
        -1.106_381_4 * x3 - 1.348_110_20 * x2 + 2.185_558_32 * x - 0.202_196_83
    } else if t <= 4000.0 {
        -0.954_947_6 * x3 - 1.374_185_93 * x2 + 2.091_370_15 * x - 0.167_488_67
    } else {
        3.081_758_0 * x3 - 5.873_386_70 * x2 + 3.751_129_97 * x - 0.370_014_83
    };
    (x, y)
}

/// Linear sRGB of a blackbody's color, normalized to luminance 1.
fn planck_rgb(t: f64) -> [f64; 3] {
    let (x, y) = planck_xy(t);
    let (xx, zz) = (x / y, (1.0 - x - y) / y);
    [
        3.240_6 * xx - 1.537_2 - 0.498_6 * zz,
        -0.968_9 * xx + 1.875_8 + 0.041_5 * zz,
        0.055_7 * xx - 0.204_0 + 1.057_0 * zz,
    ]
}

/// White balance: warmth and tint.
pub const TEMPERATURE: OpSpec = OpSpec {
    name: "temperature",
    family: F,
    kind: OpKind::Filter,
    doc: "White balance in linear light: warmth tints toward candlelight (positive) or blue sky (negative) along the blackbody colors; tint moves between green (negative) and magenta (positive). Every color keeps its own brightness.",
    params: &[
        ParamSpec::float("warmth", 0.3).range(-1.0, 1.0).sweep(-1.0, 1.0).doc("-1 (cool) to 1 (warm)."),
        ParamSpec::float("tint_shift", 0.0).range(-1.0, 1.0).sweep(-1.0, 1.0).doc("-1 (green) to 1 (magenta)."),
    ],
    run: temperature,
};

/// Linear-light channel gains for a warmth and tint.
pub(crate) fn temperature_gains(warmth: f64, tint: f64) -> [f32; 3] {
    let t = 6500.0 * 2f64.powf(-1.25 * warmth);
    let a = planck_rgb(t);
    let r = planck_rgb(6500.0);
    let mut g = [a[0] / r[0], a[1] / r[1], a[2] / r[2]];
    let m = 2f64.powf(0.4 * tint);
    g[0] *= m.sqrt();
    g[1] /= m;
    g[2] *= m.sqrt();
    let lum = 0.2126 * g[0] + 0.7152 * g[1] + 0.0722 * g[2];
    [(g[0] / lum) as f32, (g[1] / lum) as f32, (g[2] / lum) as f32]
}

fn temperature(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (warmth, tint) = (p.f("warmth"), p.f("tint_shift"));
    let layer = ctx.layer()?;
    if warmth == 0.0 && tint == 0.0 {
        return Ok(Value::None);
    }
    let g = temperature_gains(warmth, tint);
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::temperature_chunk(ch, g);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::temperature_chunk(ch, g);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| temperature_pixel(c, g));
    Ok(Value::None)
}

/// White balance of one encoded color by linear gains `g`, keeping its own luminance.
#[inline]
pub(crate) fn temperature_pixel(c: [f32; 3], g: [f32; 3]) -> [f32; 3] {
    let l = [srgb_to_linear_fast(c[0]), srgb_to_linear_fast(c[1]), srgb_to_linear_fast(c[2])];
    let o = [l[0] * g[0], l[1] * g[1], l[2] * g[2]];
    let yi = 0.2126 * l[0] + 0.7152 * l[1] + 0.0722 * l[2];
    let yo = 0.2126 * o[0] + 0.7152 * o[1] + 0.0722 * o[2];
    let k = if yo > 1e-12 { yi / yo } else { 1.0 };
    [linear_to_srgb(o[0] * k), linear_to_srgb(o[1] * k), linear_to_srgb(o[2] * k)]
}

/// Channel mixer.
pub const CHANNEL_MIXER: OpSpec = OpSpec {
    name: "channel_mixer",
    family: F,
    kind: OpKind::Filter,
    doc: "Rebuilds each output channel from a mix of the input channels: red=(from_red, from_green, from_blue[, constant]). Mixing runs in linear light like real light through filters. monochrome=True uses red's mix for all three.",
    params: &[
        ParamSpec::new("red", TRIPLE, ANY_NONE)
            .doc("Output red as (r, g, b) weights, optionally a fourth constant; default (1, 0, 0)."),
        ParamSpec::new("green", TRIPLE, ANY_NONE).doc("Output green weights; default (0, 1, 0)."),
        ParamSpec::new("blue", TRIPLE, ANY_NONE).doc("Output blue weights; default (0, 0, 1)."),
        ParamSpec::bool("monochrome", false).doc("Use the red mix for every channel (a black-and-white conversion)."),
        ParamSpec::bool("linear", true).doc("Mix in linear light; False mixes encoded values."),
    ],
    run: channel_mixer,
};

fn mix_row(op: &str, name: &str, v: &Value, default: [f32; 4]) -> Result<[f32; 4]> {
    if matches!(v, Value::None) {
        return Ok(default);
    }
    let n = util::numbers(op, name, v)?;
    if !(n.len() == 3 || n.len() == 4) {
        return Err(Error::value(format!("{op}: {name} takes 3 or 4 numbers, got {}", n.len())));
    }
    Ok([n[0] as f32, n[1] as f32, n[2] as f32, n.get(3).copied().unwrap_or(0.0) as f32])
}

#[inline]
fn channel_mixer_pixel(c: [f32; 3], r: [f32; 4], g: [f32; 4], b: [f32; 4], lin: bool) -> [f32; 3] {
    let i = if lin { [srgb_to_linear_fast(c[0]), srgb_to_linear_fast(c[1]), srgb_to_linear_fast(c[2])] } else { c };
    let m = |w: [f32; 4]| w[0] * i[0] + w[1] * i[1] + w[2] * i[2] + w[3];
    let o = [m(r), m(g), m(b)];
    if lin { [linear_to_srgb(o[0]), linear_to_srgb(o[1]), linear_to_srgb(o[2])] } else { o }
}

fn channel_mixer(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let op = "channel_mixer";
    let r = mix_row(op, "red", p.get("red"), [1.0, 0.0, 0.0, 0.0])?;
    let mono = p.b("monochrome");
    let g = if mono { r } else { mix_row(op, "green", p.get("green"), [0.0, 1.0, 0.0, 0.0])? };
    let b = if mono { r } else { mix_row(op, "blue", p.get("blue"), [0.0, 0.0, 1.0, 0.0])? };
    let lin = p.b("linear");
    let layer = ctx.layer()?;
    if r == [1.0, 0.0, 0.0, 0.0] && g == [0.0, 1.0, 0.0, 0.0] && b == [0.0, 0.0, 1.0, 0.0] {
        return Ok(Value::None);
    }
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::channel_mixer_chunk(ch, r, g, b, lin);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::channel_mixer_chunk(ch, r, g, b, lin);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| channel_mixer_pixel(c, r, g, b, lin));
    Ok(Value::None)
}

/// Black and white with per-hue brightness.
pub const BLACK_AND_WHITE: OpSpec = OpSpec {
    name: "black_and_white",
    family: F,
    kind: OpKind::Filter,
    doc: "Converts to black and white from luminance, then brightens (positive) or darkens (negative) the gray of each hue family, like shooting through a colored lens filter: blues=-0.5, reds=0.3 darkens skies and lifts skin.",
    params: &[
        ParamSpec::float("reds", 0.0)
            .range(-1.0, 2.0)
            .sweep(-1.0, 1.0)
            .doc("Gray of red areas: -1 darker to 1 lighter."),
        ParamSpec::float("yellows", 0.0).range(-1.0, 2.0).sweep(-1.0, 1.0).doc("Gray of yellow areas."),
        ParamSpec::float("greens", 0.0).range(-1.0, 2.0).sweep(-1.0, 1.0).doc("Gray of green areas."),
        ParamSpec::float("cyans", 0.0).range(-1.0, 2.0).sweep(-1.0, 1.0).doc("Gray of cyan areas."),
        ParamSpec::float("blues", 0.0).range(-1.0, 2.0).sweep(-1.0, 1.0).doc("Gray of blue areas."),
        ParamSpec::float("magentas", 0.0).range(-1.0, 2.0).sweep(-1.0, 1.0).doc("Gray of magenta areas."),
    ],
    run: black_and_white,
};

#[inline]
fn bw_pixel(c: [f32; 3], k: [f32; 6]) -> [f32; 3] {
    let lin = [srgb_to_linear_fast(c[0]), srgb_to_linear_fast(c[1]), srgb_to_linear_fast(c[2])];
    let y = LUMA[0] * lin[0] + LUMA[1] * lin[1] + LUMA[2] * lin[2];
    let w = hue_weights(c);
    let mut f = 1.0;
    for i in 0..6 {
        f += 1.5 * k[i] * w[i];
    }
    let g = linear_to_srgb((y * f.max(0.0)).max(0.0));
    [g, g, g]
}

fn black_and_white(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let k: [f32; 6] = std::array::from_fn(|i| p.f(util::HUES[i].0) as f32);
    let layer = ctx.layer()?;
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::bw_chunk(ch, k);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::bw_chunk(ch, k);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| bw_pixel(c, k));
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Invert, threshold, posterize

/// Inverts color.
pub const INVERT: OpSpec = OpSpec {
    name: "invert",
    family: F,
    kind: OpKind::Filter,
    doc: "Inverts colors (a photographic negative). Alpha is kept; see invert_alpha for the alpha channel.",
    params: &[],
    run: invert,
};

fn invert(ctx: &mut OpCtx, _p: &Params) -> Result<Value> {
    // For premultiplied RGB: (1 - c/a) * a = a - c, exact for every a > 0!
    let layer = ctx.layer()?;
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::invert_chunk(ch);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::invert_chunk(ch);
        });
        return Ok(Value::None);
    }
    par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| {
        for p in ch.chunks_exact_mut(4) {
            let a = p[3];
            if a > 0.0 {
                p[0] = a - p[0];
                p[1] = a - p[1];
                p[2] = a - p[2];
            }
        }
    });
    Ok(Value::None)
}

/// Threshold to black and white.
pub const THRESHOLD: OpSpec = OpSpec {
    name: "threshold",
    family: F,
    kind: OpKind::Filter,
    doc: "Turns each pixel black or white by its brightness. softness widens the cut into a smooth ramp.",
    params: &[
        ParamSpec::float("level", 0.5).range(0.0, 1.0).sweep(0.2, 0.8).doc("Brightness at the cut."),
        ParamSpec::float("softness", 0.0).range(0.0, 1.0).sweep(0.0, 0.3).doc("Width of the ramp around the cut."),
    ],
    run: threshold,
};

#[inline]
fn threshold_pixel(c: [f32; 3], lv: f32, s: f32) -> [f32; 3] {
    let l = luma(c);
    let v = if s > 0.0 {
        smoothstep(lv - s, lv + s, l)
    } else if l >= lv {
        1.0
    } else {
        0.0
    };
    [v, v, v]
}

fn threshold(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (lv, s) = (p.f("level") as f32, p.f("softness") as f32 * 0.5);
    let layer = ctx.layer()?;
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::threshold_chunk(ch, lv, s);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::threshold_chunk(ch, lv, s);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| threshold_pixel(c, lv, s));
    Ok(Value::None)
}

/// Posterize.
pub const POSTERIZE: OpSpec = OpSpec {
    name: "posterize",
    family: F,
    kind: OpKind::Filter,
    doc: "Reduces each channel to a few evenly spaced levels, for flat poster color.",
    params: &[ParamSpec::int("levels", 4).range(2.0, 256.0).sweep(2.0, 8.0).doc("Levels per channel.")],
    run: posterize,
};

fn posterize(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let n = (p.i("levels") - 1) as f32;
    let inv_n = 1.0 / n;
    let layer = ctx.layer()?;
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::posterize_chunk(ch, n, inv_n);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::posterize_chunk(ch, n, inv_n);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| c.map(|v| (v.clamp(0.0, 1.0) * n).round() * inv_n));
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Gradient maps: sepia, duotone, tritone, gradient_map

const SPACES: [&str; 3] = ["oklab", "srgb", "linear"];

/// A color ramp tabulated over 0..1 (straight encoded RGB plus alpha).
struct Ramp {
    t: Vec<[f32; 4]>,
    opaque: bool,
}

impl Ramp {
    fn new(stops: &[(f32, Color)], space: &str) -> Self {
        const N: usize = 512;
        let opaque = stops.iter().all(|(_, c)| c.a >= 1.0);
        let t = (0..=N)
            .map(|i| {
                let x = i as f32 / N as f32;
                let j = stops.partition_point(|s| s.0 <= x);
                if j == 0 {
                    let c = stops[0].1;
                    return [c.r, c.g, c.b, c.a];
                }
                if j >= stops.len() {
                    let c = stops[stops.len() - 1].1;
                    return [c.r, c.g, c.b, c.a];
                }
                let (a, b) = (stops[j - 1], stops[j]);
                let u = if b.0 > a.0 { (x - a.0) / (b.0 - a.0) } else { 0.0 };
                lerp_color(a.1, b.1, u, space)
            })
            .collect();
        Self { t, opaque }
    }

    #[inline]
    fn get(&self, x: f32) -> [f32; 4] {
        let n = self.t.len() - 1;
        let f = x.clamp(0.0, 1.0) * n as f32;
        let i = (f as usize).min(n - 1);
        let fr = f - i as f32;
        let (a, b) = (self.t[i], self.t[i + 1]);
        [a[0] + (b[0] - a[0]) * fr, a[1] + (b[1] - a[1]) * fr, a[2] + (b[2] - a[2]) * fr, a[3] + (b[3] - a[3]) * fr]
    }
}

fn lerp_color(a: Color, b: Color, u: f32, space: &str) -> [f32; 4] {
    let al = a.a + (b.a - a.a) * u;
    match space {
        "srgb" => [a.r + (b.r - a.r) * u, a.g + (b.g - a.g) * u, a.b + (b.b - a.b) * u, al],
        "linear" => {
            let f = |x: f32, y: f32| linear_to_srgb(srgb_to_linear(x) + (srgb_to_linear(y) - srgb_to_linear(x)) * u);
            [f(a.r, b.r), f(a.g, b.g), f(a.b, b.b), al]
        }
        _ => {
            let (p, q) = (a.to_oklab(), b.to_oklab());
            let c = from_lab(Oklab { l: p.l + (q.l - p.l) * u, a: p.a + (q.a - p.a) * u, b: p.b + (q.b - p.b) * u });
            [c[0], c[1], c[2], al]
        }
    }
}

/// Maps each pixel's tone through a ramp, multiplying alpha by the ramp's alpha.
fn apply_ramp(ctx: &mut OpCtx, ramp: Ramp) -> Result<Value> {
    let layer = ctx.layer()?;
    if ramp.opaque {
        map_rgb(layer, |c| {
            let r = ramp.get(luma(c));
            [r[0], r[1], r[2]]
        });
    } else {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| {
            for p in ch.chunks_exact_mut(4) {
                let a = p[3];
                if a <= 0.0 {
                    continue;
                }
                let c = if a == 1.0 {
                    [p[0], p[1], p[2]]
                } else {
                    let inv = 1.0 / a;
                    [p[0] * inv, p[1] * inv, p[2] * inv]
                };
                let r = ramp.get(luma(c));
                let na = a * r[3];
                p[0] = r[0] * na;
                p[1] = r[1] * na;
                p[2] = r[2] * na;
                p[3] = na;
            }
        });
    }
    Ok(Value::None)
}

/// Sepia toning.
pub const SEPIA: OpSpec = OpSpec {
    name: "sepia",
    family: F,
    kind: OpKind::Filter,
    doc: "Warm brown toning like an aged photographic print. Use amount= to keep some of the original color.",
    params: &[ParamSpec::float("warmth", 0.5)
        .range(0.0, 1.0)
        .sweep(0.0, 1.0)
        .doc("0 is a cool gray-brown, 1 a deep red-brown.")],
    run: sepia,
};

fn sepia(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let w = p.f("warmth") as f32;
    let tone = |l: f32, c: f32, h: f32| Color::from_oklch(doodla_core::color::Oklch { l, c, h }, 1.0);
    let stops = [
        (0.0, tone(0.13, 0.015 + 0.02 * w, 55.0 - 15.0 * w)),
        (0.5, tone(0.58, 0.045 + 0.035 * w, 68.0 - 12.0 * w)),
        (1.0, tone(0.97, 0.018 + 0.012 * w, 88.0 - 8.0 * w)),
    ];
    apply_ramp(ctx, Ramp::new(&stops, "oklab"))
}

/// Duotone.
pub const DUOTONE: OpSpec = OpSpec {
    name: "duotone",
    family: F,
    kind: OpKind::Filter,
    doc: "Maps shadows to one color and highlights to another, blending through OKLab, like a two-ink print.",
    params: &[
        ParamSpec::color("dark_color", "#1c2340").doc("Color for black."),
        ParamSpec::color("light_color", "#f6d7a7").doc("Color for white."),
    ],
    run: duotone,
};

fn duotone(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let stops = [(0.0, p.color("dark_color")), (1.0, p.color("light_color"))];
    apply_ramp(ctx, Ramp::new(&stops, "oklab"))
}

/// Tritone.
pub const TRITONE: OpSpec = OpSpec {
    name: "tritone",
    family: F,
    kind: OpKind::Filter,
    doc: "Maps shadows, midtones and highlights to three colors, blending through OKLab.",
    params: &[
        ParamSpec::color("dark_color", "#16182c").doc("Color for black."),
        ParamSpec::color("mid_color", "#b0485a").doc("Color for middle gray."),
        ParamSpec::color("light_color", "#fbe7c0").doc("Color for white."),
    ],
    run: tritone,
};

fn tritone(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let stops = [(0.0, p.color("dark_color")), (0.5, p.color("mid_color")), (1.0, p.color("light_color"))];
    apply_ramp(ctx, Ramp::new(&stops, "oklab"))
}

/// Gradient map.
pub const GRADIENT_MAP: OpSpec = OpSpec {
    name: "gradient_map",
    family: F,
    kind: OpKind::Filter,
    doc: "Recolors by brightness through a gradient: the darkest tones take the first color, the brightest the last. Colors with alpha make those tones transparent.",
    params: &[
        ParamSpec::new("colors", ParamKind::Any, DefaultValue::Required).doc("Two or more colors, dark to light."),
        ParamSpec::new("positions", ParamKind::Any, ANY_NONE)
            .doc("Optional stop positions in 0..1, one per color (evenly spaced by default)."),
        ParamSpec::choice("space", &SPACES, "oklab").doc("Space the gradient blends in."),
    ],
    run: gradient_map,
};

fn gradient_map(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let cols = util::colors("gradient_map", "colors", p.get("colors"))?;
    if cols.len() < 2 {
        return Err(Error::value("gradient_map: colors needs at least two colors"));
    }
    let pos = match p.get("positions") {
        Value::None => (0..cols.len()).map(|i| i as f32 / (cols.len() - 1) as f32).collect(),
        v => {
            let n = util::numbers("gradient_map", "positions", v)?;
            if n.len() != cols.len() {
                return Err(Error::value(format!(
                    "gradient_map: positions has {} values but colors has {}",
                    n.len(),
                    cols.len()
                )));
            }
            n.into_iter().map(|x| x as f32).collect::<Vec<_>>()
        }
    };
    let mut stops: Vec<(f32, Color)> = pos.into_iter().zip(cols).collect();
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    apply_ramp(ctx, Ramp::new(&stops, p.s("space")))
}

// ---------------------------------------------------------------------------
// Selective color

const SELECTIVE: [&str; 9] =
    ["reds", "yellows", "greens", "cyans", "blues", "magentas", "whites", "neutrals", "blacks"];

/// Selective color.
pub const SELECTIVE_COLOR: OpSpec = OpSpec {
    name: "selective_color",
    family: F,
    kind: OpKind::Filter,
    doc: "Adjusts the cyan, magenta, yellow and black ink in one family of colors only (reds, blues, whites, neutrals, ...), like a printer correcting one color.",
    params: &[
        ParamSpec::choice("colors", &SELECTIVE, "reds").doc("Which family of colors to adjust."),
        ParamSpec::float("cyan", 0.0).range(-1.0, 1.0).sweep(-1.0, 1.0).doc("Add (positive) or remove cyan."),
        ParamSpec::float("magenta", 0.0).range(-1.0, 1.0).sweep(-1.0, 1.0).doc("Add or remove magenta."),
        ParamSpec::float("yellow", 0.0).range(-1.0, 1.0).sweep(-1.0, 1.0).doc("Add or remove yellow."),
        ParamSpec::float("black", 0.0).range(-1.0, 1.0).sweep(-1.0, 1.0).doc("Add or remove black."),
        ParamSpec::bool("relative", true)
            .doc("Scale changes by the ink already there (gentler); False adds absolute amounts."),
    ],
    run: selective_color,
};

#[inline]
fn selective_color_pixel(c: [f32; 3], fam: usize, adj: [f32; 3], k: f32, rel: bool) -> [f32; 3] {
    let max = c[0].max(c[1]).max(c[2]);
    let min = c[0].min(c[1]).min(c[2]);
    let w = match fam {
        0..=5 => {
            let (h, s) = hue_sat(c);
            s * hue_band(h, util::HUES[fam].1, 10.0, 50.0)
        }
        6 => smoothstep(0.5, 1.0, min),
        7 => (1.0 - (max - min)) * (1.0 - smoothstep(0.75, 1.0, min)) * smoothstep(0.0, 0.25, max),
        _ => 1.0 - smoothstep(0.0, 0.5, max),
    };
    if w <= 0.0 {
        return c;
    }
    let mut o = c;
    for i in 0..3 {
        let ink = 1.0 - c[i];
        let d = (adj[i] + k) * w * if rel { ink.max(0.0) } else { 1.0 };
        o[i] = 1.0 - (ink + d).clamp(0.0, 1.0);
    }
    o
}

fn selective_color(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let fam = SELECTIVE.iter().position(|n| *n == p.s("colors")).unwrap_or(0);
    let adj = [p.f("cyan") as f32, p.f("magenta") as f32, p.f("yellow") as f32];
    let k = p.f("black") as f32;
    let rel = p.b("relative");
    let layer = ctx.layer()?;
    if adj == [0.0; 3] && k == 0.0 {
        return Ok(Value::None);
    }
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::selective_color_chunk(ch, fam, adj, k, rel);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::selective_color_chunk(ch, fam, adj, k, rel);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| selective_color_pixel(c, fam, adj, k, rel));
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Match color

/// Mean and covariance of OKLab colors.
#[derive(Clone, Copy, Debug)]
struct Stats {
    mean: [f64; 3],
    cov: [[f64; 3]; 3],
}

fn stats_of(samples: impl Iterator<Item = ([f64; 3], f64)>) -> Option<Stats> {
    let mut sw = 0.0;
    let mut s1 = [0.0f64; 3];
    let mut s2 = [[0.0f64; 3]; 3];
    for (v, w) in samples {
        sw += w;
        for i in 0..3 {
            s1[i] += w * v[i];
            for j in 0..3 {
                s2[i][j] += w * v[i] * v[j];
            }
        }
    }
    stats_from_sums(sw, s1, s2)
}

fn stats_from_sums(sw: f64, s1: [f64; 3], s2: [[f64; 3]; 3]) -> Option<Stats> {
    if sw <= 0.0 {
        return None;
    }
    let mean = s1.map(|v| v / sw);
    let mut cov = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            cov[i][j] = s2[i][j] / sw - mean[i] * mean[j];
        }
    }
    Some(Stats { mean, cov })
}

/// OKLab stats of a layer, alpha weighted, on a sparse deterministic grid of samples;
/// when the grid misses every visible pixel (thin artwork on transparency), all pixels.
fn layer_stats(l: &Layer) -> Option<Stats> {
    let step = ((l.width * l.height) as f64 / 250_000.0).sqrt().max(1.0) as usize;
    layer_stats_step(l, step).or_else(|| if step > 1 { layer_stats_step(l, 1) } else { None })
}

fn layer_stats_step(l: &Layer, step: usize) -> Option<Stats> {
    let ny = l.height.div_ceil(step);
    let partials = par::map(ny, |k| {
        let y = k * step;
        let row = &l.data[y * l.width * 4..(y + 1) * l.width * 4];
        let mut sw = 0.0f64;
        let mut s1 = [0.0f64; 3];
        let mut s2 = [[0.0f64; 3]; 3];
        let mut x = 0usize;
        while x < l.width {
            let p = &row[x * 4..x * 4 + 4];
            let a = p[3];
            if a > 0.0 {
                let c = if a == 1.0 {
                    [p[0], p[1], p[2]]
                } else {
                    let inv = 1.0 / a;
                    [p[0] * inv, p[1] * inv, p[2] * inv]
                };
                let o = to_lab(c);
                let v = [o.l as f64, o.a as f64, o.b as f64];
                let w = a as f64;
                sw += w;
                for i in 0..3 {
                    let wv = w * v[i];
                    s1[i] += wv;
                    for j in 0..3 {
                        s2[i][j] += wv * v[j];
                    }
                }
            }
            x += step;
        }
        (sw, s1, s2)
    });
    let mut sw = 0.0;
    let mut s1 = [0.0; 3];
    let mut s2 = [[0.0; 3]; 3];
    for (pw, p1, p2) in partials {
        sw += pw;
        for i in 0..3 {
            s1[i] += p1[i];
            for j in 0..3 {
                s2[i][j] += p2[i][j];
            }
        }
    }
    stats_from_sums(sw, s1, s2)
}

/// Eigen decomposition of a symmetric 3x3 matrix (Jacobi rotations).
fn eigh(m: [[f64; 3]; 3]) -> ([f64; 3], [[f64; 3]; 3]) {
    let mut a = m;
    let mut v = [[1.0, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]];
    for _ in 0..50 {
        let off = a[0][1].abs() + a[0][2].abs() + a[1][2].abs();
        if off < 1e-18 {
            break;
        }
        for (p, q) in [(0, 1), (0, 2), (1, 2)] {
            if a[p][q].abs() < 1e-30 {
                continue;
            }
            let theta = (a[q][q] - a[p][p]) / (2.0 * a[p][q]);
            let t = theta.signum() / (theta.abs() + (theta * theta + 1.0).sqrt());
            let t = if theta == 0.0 { 1.0 } else { t };
            let c = 1.0 / (t * t + 1.0).sqrt();
            let s = t * c;
            for k in 0..3 {
                let (akp, akq) = (a[k][p], a[k][q]);
                a[k][p] = c * akp - s * akq;
                a[k][q] = s * akp + c * akq;
            }
            for k in 0..3 {
                let (apk, aqk) = (a[p][k], a[q][k]);
                a[p][k] = c * apk - s * aqk;
                a[q][k] = s * apk + c * aqk;
            }
            for k in 0..3 {
                let (vkp, vkq) = (v[k][p], v[k][q]);
                v[k][p] = c * vkp - s * vkq;
                v[k][q] = s * vkp + c * vkq;
            }
        }
    }
    ([a[0][0], a[1][1], a[2][2]], v)
}

/// `f` applied to the eigenvalues of a symmetric matrix.
fn sym_fn(m: [[f64; 3]; 3], f: impl Fn(f64) -> f64) -> [[f64; 3]; 3] {
    let (e, v) = eigh(m);
    let fe = e.map(|x| f(x.max(0.0)));
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = (0..3).map(|k| v[i][k] * fe[k] * v[j][k]).sum();
        }
    }
    o
}

fn matmul(a: [[f64; 3]; 3], b: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let mut o = [[0.0; 3]; 3];
    for i in 0..3 {
        for j in 0..3 {
            o[i][j] = (0..3).map(|k| a[i][k] * b[k][j]).sum();
        }
    }
    o
}

/// The linear map that carries one Gaussian color distribution onto another with the
/// least total color movement.
fn transfer_map(src: [[f64; 3]; 3], dst: [[f64; 3]; 3]) -> [[f64; 3]; 3] {
    let eps = 2e-5;
    let reg = |m: [[f64; 3]; 3]| {
        let mut m = m;
        for i in 0..3 {
            m[i][i] += eps;
        }
        m
    };
    let (s, d) = (reg(src), reg(dst));
    let s_half = sym_fn(s, f64::sqrt);
    let s_inv_half = sym_fn(s, |x| 1.0 / x.max(1e-12).sqrt());
    let mid = sym_fn(matmul(matmul(s_half, d), s_half), f64::sqrt);
    matmul(matmul(s_inv_half, mid), s_inv_half)
}

/// Match color to a reference image or a palette.
pub const MATCH_COLOR: OpSpec = OpSpec {
    name: "match_color",
    family: F,
    kind: OpKind::Filter,
    doc: "Moves this layer's colors toward a reference image's or a palette's: call it as match_color(reference=photo) or match_color(palette=['#1d3557', '#e9c46a']). The mean, spread and correlation of color in OKLab are carried over with the smallest overall change.",
    params: &[
        ParamSpec::layer("reference").doc("An image whose color to take."),
        ParamSpec::new("palette", ParamKind::Any, ANY_NONE).doc(
            "A list of colors whose mix to take when there is no reference image, or the dict palette(image) returns.",
        ),
        ParamSpec::bool("lightness", true).doc("Also match lightness and contrast; False matches color only."),
    ],
    run: match_color,
};

#[inline]
fn match_color_pixel(c: [f32; 3], t32: [[f32; 3]; 3], ms: [f32; 3], md: [f32; 3], keep_l: bool) -> [f32; 3] {
    let o = to_lab(c);
    let d = [o.l - ms[0], o.a - ms[1], o.b - ms[2]];
    let mut n = [
        t32[0][0] * d[0] + t32[0][1] * d[1] + t32[0][2] * d[2] + md[0],
        t32[1][0] * d[0] + t32[1][1] * d[1] + t32[1][2] * d[2] + md[1],
        t32[2][0] * d[0] + t32[2][1] * d[1] + t32[2][2] * d[2] + md[2],
    ];
    if keep_l {
        n[0] = o.l;
    }
    from_lab_gamut(Oklab { l: n[0], a: n[1], b: n[2] })
}

fn match_color(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let target = if let Some(r) = p.layer("reference") {
        layer_stats(r)
    } else {
        // A plain list of colors, or the dict the palette op returns (its colors,
        // weighted by their share of the picture).
        let (colors, weights) = match p.get("palette") {
            Value::Dict(d) => {
                let get = |k: &str| d.iter().find(|(n, _)| n == k).map(|(_, v)| v);
                let Some(c) = get("colors") else {
                    return Err(Error::value("match_color: a palette dict needs a 'colors' entry"));
                };
                let w = match get("weights") {
                    Some(w) => util::numbers("match_color", "palette weights", w)?,
                    None => Vec::new(),
                };
                (c, w)
            }
            v => (v, Vec::new()),
        };
        let pal = util::colors("match_color", "palette", colors)?;
        if pal.is_empty() {
            return Err(Error::value("match_color: give a reference image or a palette"));
        }
        if !weights.is_empty() && weights.len() != pal.len() {
            return Err(Error::value("match_color: the palette has a different number of weights and colors"));
        }
        stats_of(pal.iter().enumerate().map(|(i, c)| {
            let o = c.to_oklab();
            let w = weights.get(i).map_or(1.0, |&w| w.max(0.0));
            ([o.l as f64, o.a as f64, o.b as f64], (c.a as f64 * w).max(1e-6))
        }))
    };
    let keep_l = !p.b("lightness");
    let layer = ctx.layer()?;
    let (Some(src), Some(dst)) = (layer_stats(layer), target) else { return Ok(Value::None) };
    let (mut sc, mut dc) = (src.cov, dst.cov);
    if keep_l {
        for i in 0..3 {
            sc[0][i] = if i == 0 { 1.0 } else { 0.0 };
            sc[i][0] = sc[0][i];
            dc[0][i] = sc[0][i];
            dc[i][0] = sc[0][i];
        }
    }
    let t = transfer_map(sc, dc);
    let ms = src.mean.map(|v| v as f32);
    let md = dst.mean.map(|v| v as f32);
    let t32 = t.map(|r| r.map(|v| v as f32));
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::match_color_chunk(ch, t32, ms, md, keep_l);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::match_color_chunk(ch, t32, ms, md, keep_l);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| match_color_pixel(c, t32, ms, md, keep_l));
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Tone mapping

const TONE_METHODS: [&str; 3] = ["filmic", "soft", "clip"];

/// Tone mapping for values above 1.
pub const TONE_MAP: OpSpec = OpSpec {
    name: "tone_map",
    family: F,
    kind: OpKind::Filter,
    doc: "Compresses bright light (values above 1, from glows, exposure or HDR images) into the displayable range with a film-like shoulder. Hue is kept and the brightest areas fade toward white, as on film.",
    params: &[
        ParamSpec::float("stops", 0.0).range(-20.0, 20.0).sweep(-2.0, 2.0).doc("Exposure before mapping, in stops."),
        ParamSpec::float("white", 4.0)
            .range(1.0, 1000.0)
            .sweep(1.0, 16.0)
            .doc("Linear light value that maps to white."),
        ParamSpec::choice("method", &TONE_METHODS, "filmic")
            .doc("filmic (S-shaped, punchy), soft (gentle shoulder) or clip."),
    ],
    run: tone_map,
};

/// Parameters of the filmic Hill tone curve `x^n / (x^n + kn) * norm`.
fn filmic_params(white: f32) -> (f32, f32) {
    let n = 1.35f32;
    let hill = |x: f32, k: f32| {
        let xn = x.max(0.0).powf(n);
        xn / (xn + k.powf(n))
    };
    let mut lo = 0.01f32;
    let mut hi = 100.0f32;
    for _ in 0..60 {
        let k = (lo * hi).sqrt();
        let v = hill(0.18, k) / hill(white, k);
        if v > 0.18 { lo = k } else { hi = k }
    }
    let k = (lo * hi).sqrt();
    (k.powf(n), 1.0 / hill(white, k))
}

/// Tone curve for linear light `x`, mapping `white` to 1.
#[cfg(test)]
pub(crate) fn tone_curve(method: &str, white: f32) -> impl Fn(f32) -> f32 + Sync + Send + use<> {
    let m = method.to_string();
    let (kn, norm) = filmic_params(white);
    let w2 = white * white;
    move |x: f32| match m.as_str() {
        "clip" => x.min(1.0),
        "soft" => x * (1.0 + x / w2) / (1.0 + x),
        _ => {
            let xn = x.max(0.0).powf(1.35);
            (xn / (xn + kn) * norm).min(1.0)
        }
    }
}

#[derive(Clone, Copy)]
enum ToneMethod {
    Filmic { kn: f32, norm: f32 },
    Soft { inv_w2: f32 },
    Clip,
}

#[inline]
fn tone_map_pixel(c: [f32; 3], k: f32, method: ToneMethod) -> [f32; 3] {
    let lin = [
        srgb_to_linear_fast(c[0]).max(0.0) * k,
        srgb_to_linear_fast(c[1]).max(0.0) * k,
        srgb_to_linear_fast(c[2]).max(0.0) * k,
    ];
    let y = LUMA[0] * lin[0] + LUMA[1] * lin[1] + LUMA[2] * lin[2];
    if y <= 0.0 {
        return [0.0; 3];
    }
    let ty = match method {
        ToneMethod::Clip => y.min(1.0),
        ToneMethod::Soft { inv_w2 } => y * (1.0 + y * inv_w2) / (1.0 + y),
        ToneMethod::Filmic { kn, norm } => {
            let xn = y.powf(1.35);
            (xn / (xn + kn) * norm).min(1.0)
        }
    };
    let r = ty / y;
    let mut o = [lin[0] * r, lin[1] * r, lin[2] * r];
    let mx = o[0].max(o[1]).max(o[2]);
    if mx > 1.0 {
        let t = ((1.0 - ty) / (mx - ty)).clamp(0.0, 1.0);
        o = [ty + (o[0] - ty) * t, ty + (o[1] - ty) * t, ty + (o[2] - ty) * t];
    }
    [linear_to_srgb(o[0].clamp(0.0, 1.0)), linear_to_srgb(o[1].clamp(0.0, 1.0)), linear_to_srgb(o[2].clamp(0.0, 1.0))]
}

fn tone_map(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let k = 2f32.powf(p.f("stops") as f32);
    let white = p.f("white") as f32;
    let method = match p.s("method") {
        "clip" => ToneMethod::Clip,
        "soft" => ToneMethod::Soft { inv_w2: 1.0 / (white * white) },
        _ => {
            let (kn, norm) = filmic_params(white);
            ToneMethod::Filmic { kn, norm }
        }
    };
    let layer = ctx.layer()?;
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_ops::tone_map_chunk(ch, k, method);
        });
        return Ok(Value::None);
    }
    #[cfg(target_arch = "aarch64")]
    if simd::has_neon() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            neon_ops::tone_map_chunk(ch, k, method);
        });
        return Ok(Value::None);
    }
    map_rgb(layer, |c| tone_map_pixel(c, k, method));
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// AVX2 + FMA 8-wide exact kernels

#[cfg(target_arch = "x86_64")]
mod avx2_ops {
    use super::*;
    use crate::simd::avx2::*;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    #[inline]
    unsafe fn pow_pos8(x: __m256, exp: __m256) -> __m256 {
        unsafe {
            let zero = _mm256_setzero_ps();
            let pos = _mm256_cmp_ps(x, zero, _CMP_GT_OQ);
            let safe = _mm256_blendv_ps(_mm256_set1_ps(1.0), x, pos);
            let res = exp2_8(_mm256_mul_ps(exp, log2_8(safe)));
            _mm256_and_ps(pos, res)
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn levels_chunk(
        chunk: &mut [f32],
        b: f32,
        inv_span: f32,
        inv_g: f32,
        ob: f32,
        out_span: f32,
        chans: [bool; 3],
    ) {
        unsafe {
            let vb = _mm256_set1_ps(b);
            let vis = _mm256_set1_ps(inv_span);
            let vig = _mm256_set1_ps(inv_g);
            let vob = _mm256_set1_ps(ob);
            let vos = _mm256_set1_ps(out_span);
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let linear_g = inv_g == 1.0;
            let map1 = |x: __m256| -> __m256 {
                let u = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_mul_ps(_mm256_sub_ps(x, vb), vis)));
                let g = if linear_g { u } else { pow_pos8(u, vig) };
                _mm256_fmadd_ps(vos, g, vob)
            };
            map_rgb_slice_avx2(
                chunk,
                |r, g, b_| {
                    (
                        if chans[0] { map1(r) } else { r },
                        if chans[1] { map1(g) } else { g },
                        if chans[2] { map1(b_) } else { b_ },
                    )
                },
                |c| {
                    let f = |x: f32| ob + out_span * ((x - b) * inv_span).clamp(0.0, 1.0).powf(inv_g);
                    [
                        if chans[0] { f(c[0]) } else { c[0] },
                        if chans[1] { f(c[1]) } else { c[1] },
                        if chans[2] { f(c[2]) } else { c[2] },
                    ]
                },
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn exposure_chunk(chunk: &mut [f32], k: f32, off: f32, g: f32) {
        unsafe {
            let vk = _mm256_set1_ps(k);
            let voff = _mm256_set1_ps(off);
            let vg = _mm256_set1_ps(g);
            let unit_g = g == 1.0;
            let map1 = |x: __m256| -> __m256 {
                let lin = _mm256_fmadd_ps(srgb_to_linear8(x), vk, voff);
                let e = linear_to_srgb8(lin);
                if unit_g { e } else { pow_pos8(e, vg) }
            };
            map_rgb_slice_avx2(
                chunk,
                |r, g_, b| (map1(r), map1(g_), map1(b)),
                |c| {
                    let f = |x: f32| {
                        let e = linear_to_srgb(srgb_to_linear(x) * k + off);
                        if g == 1.0 { e } else { e.max(0.0).powf(g) }
                    };
                    [f(c[0]), f(c[1]), f(c[2])]
                },
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn brightness_contrast_chunk(chunk: &mut [f32], g: f32, v: f32, pv: f32, k: f32) {
        unsafe {
            let vg = _mm256_set1_ps(g);
            let vpv = _mm256_set1_ps(pv);
            let vinv_pv = _mm256_set1_ps(1.0 / pv);
            let v1mpv = _mm256_set1_ps(1.0 - pv);
            let vinv_1mpv = _mm256_set1_ps(1.0 / (1.0 - pv));
            let vk = _mm256_set1_ps(k);
            let vnv = _mm256_set1_ps(-v);
            let one = _mm256_set1_ps(1.0);
            let has_g = g != 1.0;
            let map1 = |x: __m256| -> __m256 {
                let x = if has_g { pow_pos8(x, vg) } else { x };
                if v < 0.0 {
                    _mm256_fmadd_ps(_mm256_sub_ps(vpv, x), vnv, x)
                } else if v == 0.0 {
                    x
                } else {
                    let lo = _mm256_mul_ps(vpv, pow_pos8(_mm256_mul_ps(x, vinv_pv), vk));
                    let hi =
                        _mm256_fnmadd_ps(v1mpv, pow_pos8(_mm256_mul_ps(_mm256_sub_ps(one, x), vinv_1mpv), vk), one);
                    _mm256_blendv_ps(hi, lo, _mm256_cmp_ps(x, vpv, _CMP_LT_OQ))
                }
            };
            map_rgb_slice_avx2(
                chunk,
                |r, g_, b| (map1(r), map1(g_), map1(b)),
                |c| {
                    let f = |x: f32| {
                        let x = if g != 1.0 { x.max(0.0).powf(g) } else { x };
                        if v < 0.0 {
                            x + (pv - x) * -v
                        } else if v == 0.0 {
                            x
                        } else if x < pv {
                            pv * (x / pv).max(0.0).powf(k)
                        } else {
                            1.0 - (1.0 - pv) * ((1.0 - x) / (1.0 - pv)).max(0.0).powf(k)
                        }
                    };
                    [f(c[0]), f(c[1]), f(c[2])]
                },
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn hue_saturation_chunk(
        chunk: &mut [f32],
        hue: f32,
        ch: f32,
        sh: f32,
        sat: f32,
        light: f32,
        range: HueRange,
    ) {
        unsafe {
            let vch = _mm256_set1_ps(ch);
            let vsh = _mm256_set1_ps(sh);
            let vsat = _mm256_set1_ps(sat);
            let vlight = _mm256_set1_ps(light);
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let neg0 = _mm256_set1_ps(-0.0);
            map_rgb_slice_avx2(
                chunk,
                |r, g, b| {
                    let w = match range {
                        HueRange::All => one,
                        HueRange::Band { center, inner, outer } => {
                            let (h, s) = hue_sat8(r, g, b);
                            let sw = smoothstep8(zero, _mm256_set1_ps(0.12), s);
                            _mm256_mul_ps(sw, hue_band8(h, center, inner, outer))
                        }
                    };
                    if matches!(range, HueRange::Band { .. })
                        && _mm256_movemask_ps(_mm256_cmp_ps(w, zero, _CMP_GT_OQ)) == 0
                    {
                        return (r, g, b);
                    }
                    let (ol, oa, ob) = to_oklab8(r, g, b);
                    let (cw, sw) = match range {
                        HueRange::All => (vch, vsh),
                        HueRange::Band { .. } if hue == 0.0 => (one, zero),
                        HueRange::Band { .. } => {
                            let partial =
                                _mm256_and_ps(_mm256_cmp_ps(w, zero, _CMP_GT_OQ), _mm256_cmp_ps(w, one, _CMP_LT_OQ));
                            let pm = _mm256_movemask_ps(partial);
                            if pm == 0 {
                                let is1 = _mm256_cmp_ps(w, one, _CMP_GE_OQ);
                                (_mm256_blendv_ps(one, vch, is1), _mm256_blendv_ps(zero, vsh, is1))
                            } else {
                                let mut wv = [0.0f32; 8];
                                let mut cv = [1.0f32; 8];
                                let mut sv = [0.0f32; 8];
                                _mm256_storeu_ps(wv.as_mut_ptr(), w);
                                for i in 0..8 {
                                    if wv[i] >= 1.0 {
                                        cv[i] = ch;
                                        sv[i] = sh;
                                    } else if wv[i] > 0.0 {
                                        let (si, co) = (hue * wv[i]).sin_cos();
                                        cv[i] = co;
                                        sv[i] = si;
                                    }
                                }
                                (_mm256_loadu_ps(cv.as_ptr()), _mm256_loadu_ps(sv.as_ptr()))
                            }
                        }
                    };
                    let k = _mm256_max_ps(zero, _mm256_fmadd_ps(vsat, w, one));
                    let na = _mm256_mul_ps(_mm256_fmsub_ps(oa, cw, _mm256_mul_ps(ob, sw)), k);
                    let nb = _mm256_mul_ps(_mm256_fmadd_ps(oa, sw, _mm256_mul_ps(ob, cw)), k);
                    let lw = _mm256_mul_ps(vlight, w);
                    let l_pos = _mm256_fmadd_ps(_mm256_sub_ps(one, ol), lw, ol);
                    let l_neg = _mm256_mul_ps(ol, _mm256_add_ps(one, lw));
                    let nl = _mm256_blendv_ps(l_neg, l_pos, _mm256_cmp_ps(lw, zero, _CMP_GE_OQ));
                    let fade = _mm256_sub_ps(one, _mm256_andnot_ps(neg0, lw));
                    let (or, og, ob_) = from_oklab_gamut8(nl, _mm256_mul_ps(na, fade), _mm256_mul_ps(nb, fade));
                    if matches!(range, HueRange::All) {
                        (or, og, ob_)
                    } else {
                        let active = _mm256_cmp_ps(w, zero, _CMP_GT_OQ);
                        (
                            _mm256_blendv_ps(r, or, active),
                            _mm256_blendv_ps(g, og, active),
                            _mm256_blendv_ps(b, ob_, active),
                        )
                    }
                },
                |c| hue_sat_pixel(c, hue, ch, sh, sat, light, range),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn vibrance_chunk(chunk: &mut [f32], s: f32) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let vs = _mm256_set1_ps(s);
            let vsc = _mm256_set1_ps(57f32.to_radians().cos());
            let vss = _mm256_set1_ps(57f32.to_radians().sin());
            let c35 = _mm256_set1_ps(35f32.to_radians().cos());
            let c12 = _mm256_set1_ps(12f32.to_radians().cos());
            let pos_s = s >= 0.0;
            map_rgb_slice_avx2(
                chunk,
                |r, g, b| {
                    let (ol, oa, ob) = to_oklab8(r, g, b);
                    let chroma = _mm256_sqrt_ps(_mm256_fmadd_ps(oa, oa, _mm256_mul_ps(ob, ob)));
                    let n = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_mul_ps(chroma, _mm256_set1_ps(4.0))));
                    let k = if pos_s {
                        let valid = _mm256_cmp_ps(chroma, _mm256_set1_ps(1e-6), _CMP_GT_OQ);
                        let safe_c = _mm256_blendv_ps(one, chroma, valid);
                        let cosang = _mm256_and_ps(
                            valid,
                            _mm256_div_ps(_mm256_fmadd_ps(oa, vsc, _mm256_mul_ps(ob, vss)), safe_c),
                        );
                        let skin = _mm256_mul_ps(
                            smoothstep8(c35, c12, cosang),
                            _mm256_sub_ps(one, smoothstep8(_mm256_set1_ps(0.08), _mm256_set1_ps(0.16), chroma)),
                        );
                        let omt = _mm256_sub_ps(one, n);
                        let boost = _mm256_mul_ps(
                            _mm256_mul_ps(vs, _mm256_mul_ps(omt, omt)),
                            _mm256_mul_ps(_mm256_set1_ps(1.6), _mm256_fnmadd_ps(_mm256_set1_ps(0.6), skin, one)),
                        );
                        _mm256_add_ps(one, boost)
                    } else {
                        let f = _mm256_fmadd_ps(vs, _mm256_fmadd_ps(_mm256_set1_ps(0.7), n, _mm256_set1_ps(0.3)), one);
                        _mm256_max_ps(zero, f)
                    };
                    from_oklab_gamut8(ol, _mm256_mul_ps(oa, k), _mm256_mul_ps(ob, k))
                },
                |c| vibrance_pixel(c, s),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn color_balance_chunk(chunk: &mut [f32], s: [f32; 3], m: [f32; 3], h: [f32; 3], keep: bool) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let lr = _mm256_set1_ps(LUMA[0]);
            let lg = _mm256_set1_ps(LUMA[1]);
            let lb = _mm256_set1_ps(LUMA[2]);
            let vs = [_mm256_set1_ps(s[0]), _mm256_set1_ps(s[1]), _mm256_set1_ps(s[2])];
            let vm = [_mm256_set1_ps(m[0]), _mm256_set1_ps(m[1]), _mm256_set1_ps(m[2])];
            let vh = [_mm256_set1_ps(h[0]), _mm256_set1_ps(h[1]), _mm256_set1_ps(h[2])];
            let c06 = _mm256_set1_ps(0.6);
            map_rgb_slice_avx2(
                chunk,
                |r, g, b| {
                    let l = _mm256_min_ps(
                        one,
                        _mm256_max_ps(zero, _mm256_fmadd_ps(lr, r, _mm256_fmadd_ps(lg, g, _mm256_mul_ps(lb, b)))),
                    );
                    let ws = _mm256_sub_ps(one, smoothstep8(zero, _mm256_set1_ps(0.55), l));
                    let wh = smoothstep8(_mm256_set1_ps(0.45), one, l);
                    let wm = _mm256_max_ps(zero, _mm256_sub_ps(_mm256_sub_ps(one, ws), wh));
                    let shift = |x: __m256, k: usize| -> __m256 {
                        let d = _mm256_fmadd_ps(ws, vs[k], _mm256_fmadd_ps(wm, vm[k], _mm256_mul_ps(wh, vh[k])));
                        let d6 = _mm256_mul_ps(d, c06);
                        let pos = _mm256_fmadd_ps(_mm256_max_ps(zero, _mm256_sub_ps(one, x)), d6, x);
                        let neg = _mm256_mul_ps(x, _mm256_add_ps(one, d6));
                        _mm256_blendv_ps(neg, pos, _mm256_cmp_ps(d, zero, _CMP_GE_OQ))
                    };
                    let mut or = shift(r, 0);
                    let mut og = shift(g, 1);
                    let mut ob = shift(b, 2);
                    if keep {
                        let ol = _mm256_fmadd_ps(lr, or, _mm256_fmadd_ps(lg, og, _mm256_mul_ps(lb, ob)));
                        let dl = _mm256_sub_ps(l, ol);
                        or = _mm256_add_ps(or, dl);
                        og = _mm256_add_ps(og, dl);
                        ob = _mm256_add_ps(ob, dl);
                    }
                    (or, og, ob)
                },
                |c| color_balance_pixel(c, s, m, h, keep),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn temperature_chunk(chunk: &mut [f32], g: [f32; 3]) {
        unsafe {
            let gr = _mm256_set1_ps(g[0]);
            let gg = _mm256_set1_ps(g[1]);
            let gb = _mm256_set1_ps(g[2]);
            let (kr, kg, kb) = (_mm256_set1_ps(0.2126), _mm256_set1_ps(0.7152), _mm256_set1_ps(0.0722));
            let tiny = _mm256_set1_ps(1e-12);
            let one = _mm256_set1_ps(1.0);
            map_rgb_slice_avx2(
                chunk,
                |r, g_, b| {
                    let (lr, lg, lb) = (srgb_to_linear8(r), srgb_to_linear8(g_), srgb_to_linear8(b));
                    let (or, og, ob) = (_mm256_mul_ps(lr, gr), _mm256_mul_ps(lg, gg), _mm256_mul_ps(lb, gb));
                    let yi = _mm256_fmadd_ps(kb, lb, _mm256_fmadd_ps(kg, lg, _mm256_mul_ps(kr, lr)));
                    let yo = _mm256_fmadd_ps(kb, ob, _mm256_fmadd_ps(kg, og, _mm256_mul_ps(kr, or)));
                    let ok = _mm256_cmp_ps::<_CMP_GT_OQ>(yo, tiny);
                    let k = _mm256_blendv_ps(one, _mm256_div_ps(yi, _mm256_max_ps(yo, tiny)), ok);
                    (
                        linear_to_srgb8(_mm256_mul_ps(or, k)),
                        linear_to_srgb8(_mm256_mul_ps(og, k)),
                        linear_to_srgb8(_mm256_mul_ps(ob, k)),
                    )
                },
                |c| super::temperature_pixel(c, g),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn channel_mixer_chunk(chunk: &mut [f32], rw: [f32; 4], gw: [f32; 4], bw: [f32; 4], lin: bool) {
        unsafe {
            let r0 = _mm256_set1_ps(rw[0]);
            let r1 = _mm256_set1_ps(rw[1]);
            let r2 = _mm256_set1_ps(rw[2]);
            let r3 = _mm256_set1_ps(rw[3]);
            let g0 = _mm256_set1_ps(gw[0]);
            let g1 = _mm256_set1_ps(gw[1]);
            let g2 = _mm256_set1_ps(gw[2]);
            let g3 = _mm256_set1_ps(gw[3]);
            let b0 = _mm256_set1_ps(bw[0]);
            let b1 = _mm256_set1_ps(bw[1]);
            let b2 = _mm256_set1_ps(bw[2]);
            let b3 = _mm256_set1_ps(bw[3]);
            map_rgb_slice_avx2(
                chunk,
                |r, g, b| {
                    let (ir, ig, ib) =
                        if lin { (srgb_to_linear8(r), srgb_to_linear8(g), srgb_to_linear8(b)) } else { (r, g, b) };
                    let or = _mm256_fmadd_ps(r0, ir, _mm256_fmadd_ps(r1, ig, _mm256_fmadd_ps(r2, ib, r3)));
                    let og = _mm256_fmadd_ps(g0, ir, _mm256_fmadd_ps(g1, ig, _mm256_fmadd_ps(g2, ib, g3)));
                    let ob = _mm256_fmadd_ps(b0, ir, _mm256_fmadd_ps(b1, ig, _mm256_fmadd_ps(b2, ib, b3)));
                    if lin { (linear_to_srgb8(or), linear_to_srgb8(og), linear_to_srgb8(ob)) } else { (or, og, ob) }
                },
                |c| channel_mixer_pixel(c, rw, gw, bw, lin),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn bw_chunk(chunk: &mut [f32], k: [f32; 6]) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let lr = _mm256_set1_ps(LUMA[0]);
            let lg = _mm256_set1_ps(LUMA[1]);
            let lb = _mm256_set1_ps(LUMA[2]);
            let has_k = k.iter().any(|&v| v != 0.0);
            let kv = [
                _mm256_set1_ps(1.5 * k[0]),
                _mm256_set1_ps(1.5 * k[1]),
                _mm256_set1_ps(1.5 * k[2]),
                _mm256_set1_ps(1.5 * k[3]),
                _mm256_set1_ps(1.5 * k[4]),
                _mm256_set1_ps(1.5 * k[5]),
            ];
            map_rgb_slice_avx2(
                chunk,
                |r, g, b| {
                    let y = _mm256_fmadd_ps(
                        lr,
                        srgb_to_linear8(r),
                        _mm256_fmadd_ps(lg, srgb_to_linear8(g), _mm256_mul_ps(lb, srgb_to_linear8(b))),
                    );
                    let yf = if !has_k {
                        _mm256_max_ps(zero, y)
                    } else {
                        let (h, s) = hue_sat8(r, g, b);
                        let hf = _mm256_mul_ps(h, _mm256_set1_ps(1.0 / 60.0));
                        let fl = _mm256_floor_ps(hf);
                        let t = _mm256_sub_ps(hf, fl);
                        let st = _mm256_mul_ps(
                            _mm256_mul_ps(t, t),
                            _mm256_fnmadd_ps(_mm256_set1_ps(2.0), t, _mm256_set1_ps(3.0)),
                        );
                        let idx = _mm256_cvtps_epi32(fl);
                        // Select kv[i] and kv[(i+1)%6] for i in 0..6 via branchless blends.
                        let mut k0 = kv[0];
                        let mut k1 = kv[1];
                        for j in 1..6 {
                            let eq = _mm256_castsi256_ps(_mm256_cmpeq_epi32(idx, _mm256_set1_epi32(j)));
                            k0 = _mm256_blendv_ps(k0, kv[j as usize], eq);
                            k1 = _mm256_blendv_ps(k1, kv[((j + 1) % 6) as usize], eq);
                        }
                        let kblend = _mm256_fmadd_ps(_mm256_sub_ps(k1, k0), st, k0);
                        let f = _mm256_max_ps(zero, _mm256_fmadd_ps(kblend, s, one));
                        _mm256_max_ps(zero, _mm256_mul_ps(y, f))
                    };
                    let out = linear_to_srgb8(yf);
                    (out, out, out)
                },
                |c| bw_pixel(c, k),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn invert_chunk(chunk: &mut [f32]) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let n_px = chunk.len() / 4;
            let vec_px = n_px & !7;
            let ptr = chunk.as_mut_ptr();
            let mut i = 0usize;
            while i < vec_px {
                let p = ptr.add(i * 4);
                let (r, g, b, a) = load_rgba8(p);
                let pos = _mm256_cmp_ps(a, zero, _CMP_GT_OQ);
                let nr = _mm256_blendv_ps(r, _mm256_sub_ps(a, r), pos);
                let ng = _mm256_blendv_ps(g, _mm256_sub_ps(a, g), pos);
                let nb = _mm256_blendv_ps(b, _mm256_sub_ps(a, b), pos);
                store_rgba8(p, nr, ng, nb, a);
                i += 8;
            }
            while i < n_px {
                let p = &mut chunk[i * 4..i * 4 + 4];
                if p[3] > 0.0 {
                    p[0] = p[3] - p[0];
                    p[1] = p[3] - p[1];
                    p[2] = p[3] - p[2];
                }
                i += 1;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn threshold_chunk(chunk: &mut [f32], lv: f32, s: f32) {
        unsafe {
            let lr = _mm256_set1_ps(LUMA[0]);
            let lg = _mm256_set1_ps(LUMA[1]);
            let lb = _mm256_set1_ps(LUMA[2]);
            let vlv = _mm256_set1_ps(lv);
            let vlo = _mm256_set1_ps(lv - s);
            let vhi = _mm256_set1_ps(lv + s);
            let one = _mm256_set1_ps(1.0);
            let soft = s > 0.0;
            map_rgb_slice_avx2(
                chunk,
                |r, g, b| {
                    let l =
                        _mm256_add_ps(_mm256_add_ps(_mm256_mul_ps(lr, r), _mm256_mul_ps(lg, g)), _mm256_mul_ps(lb, b));
                    let v = if soft {
                        smoothstep8(vlo, vhi, l)
                    } else {
                        _mm256_and_ps(_mm256_cmp_ps(l, vlv, _CMP_GE_OQ), one)
                    };
                    (v, v, v)
                },
                |c| threshold_pixel(c, lv, s),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn posterize_chunk(chunk: &mut [f32], n: f32, inv_n: f32) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let vn = _mm256_set1_ps(n);
            let vin = _mm256_set1_ps(inv_n);
            // Largest f32 strictly below 0.5: for any non-negative finite x < 2^23,
            // floor(x + 0x3effffff) matches f32::round() bit-for-bit without rounding
            // 0.5 - ulp/2 up to 1.0.
            let before_half = _mm256_set1_ps(f32::from_bits(0x3eff_ffff));
            let neg_zero = _mm256_set1_epi32(i32::MIN);
            let post = |x: __m256| -> __m256 {
                let c = _mm256_min_ps(one, _mm256_max_ps(zero, x));
                let r = _mm256_mul_ps(_mm256_floor_ps(_mm256_add_ps(_mm256_mul_ps(c, vn), before_half)), vin);
                let is_nz = _mm256_castsi256_ps(_mm256_cmpeq_epi32(_mm256_castps_si256(x), neg_zero));
                _mm256_blendv_ps(r, x, is_nz)
            };
            map_rgb_slice_avx2(
                chunk,
                |r, g, b| (post(r), post(g), post(b)),
                |c| c.map(|v| (v.clamp(0.0, 1.0) * n).round() * inv_n),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn selective_color_chunk(chunk: &mut [f32], fam: usize, adj: [f32; 3], k: f32, rel: bool) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let d0 = _mm256_set1_ps(adj[0] + k);
            let d1 = _mm256_set1_ps(adj[1] + k);
            let d2 = _mm256_set1_ps(adj[2] + k);
            map_rgb_slice_avx2(
                chunk,
                |r, g, b| {
                    let max = _mm256_max_ps(r, _mm256_max_ps(g, b));
                    let min = _mm256_min_ps(r, _mm256_min_ps(g, b));
                    let w = match fam {
                        0..=5 => {
                            let (h, s) = hue_sat8(r, g, b);
                            _mm256_mul_ps(s, hue_band8(h, util::HUES[fam].1, 10.0, 50.0))
                        }
                        6 => smoothstep8(_mm256_set1_ps(0.5), one, min),
                        7 => {
                            let sat = _mm256_sub_ps(one, _mm256_sub_ps(max, min));
                            let not_w = _mm256_sub_ps(one, smoothstep8(_mm256_set1_ps(0.75), one, min));
                            let not_b = smoothstep8(zero, _mm256_set1_ps(0.25), max);
                            _mm256_mul_ps(_mm256_mul_ps(sat, not_w), not_b)
                        }
                        _ => _mm256_sub_ps(one, smoothstep8(zero, _mm256_set1_ps(0.5), max)),
                    };
                    let active = _mm256_cmp_ps(w, zero, _CMP_GT_OQ);
                    if _mm256_movemask_ps(active) == 0 {
                        return (r, g, b);
                    }
                    let apply1 = |c: __m256, dk: __m256| -> __m256 {
                        let ink = _mm256_sub_ps(one, c);
                        let scale = if rel { _mm256_max_ps(zero, ink) } else { one };
                        let ni =
                            _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_mul_ps(dk, w), scale, ink)));
                        _mm256_blendv_ps(c, _mm256_sub_ps(one, ni), active)
                    };
                    (apply1(r, d0), apply1(g, d1), apply1(b, d2))
                },
                |c| selective_color_pixel(c, fam, adj, k, rel),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn match_color_chunk(chunk: &mut [f32], t32: [[f32; 3]; 3], ms: [f32; 3], md: [f32; 3], keep_l: bool) {
        unsafe {
            let ms0 = _mm256_set1_ps(ms[0]);
            let ms1 = _mm256_set1_ps(ms[1]);
            let ms2 = _mm256_set1_ps(ms[2]);
            let md0 = _mm256_set1_ps(md[0]);
            let md1 = _mm256_set1_ps(md[1]);
            let md2 = _mm256_set1_ps(md[2]);
            let t00 = _mm256_set1_ps(t32[0][0]);
            let t01 = _mm256_set1_ps(t32[0][1]);
            let t02 = _mm256_set1_ps(t32[0][2]);
            let t10 = _mm256_set1_ps(t32[1][0]);
            let t11 = _mm256_set1_ps(t32[1][1]);
            let t12 = _mm256_set1_ps(t32[1][2]);
            let t20 = _mm256_set1_ps(t32[2][0]);
            let t21 = _mm256_set1_ps(t32[2][1]);
            let t22 = _mm256_set1_ps(t32[2][2]);
            map_rgb_slice_avx2(
                chunk,
                |r, g, b| {
                    let (ol, oa, ob) = to_oklab8(r, g, b);
                    let dl = _mm256_sub_ps(ol, ms0);
                    let da = _mm256_sub_ps(oa, ms1);
                    let db = _mm256_sub_ps(ob, ms2);
                    let nl = if keep_l {
                        ol
                    } else {
                        _mm256_fmadd_ps(t00, dl, _mm256_fmadd_ps(t01, da, _mm256_fmadd_ps(t02, db, md0)))
                    };
                    let na = _mm256_fmadd_ps(t10, dl, _mm256_fmadd_ps(t11, da, _mm256_fmadd_ps(t12, db, md1)));
                    let nb = _mm256_fmadd_ps(t20, dl, _mm256_fmadd_ps(t21, da, _mm256_fmadd_ps(t22, db, md2)));
                    from_oklab_gamut8(nl, na, nb)
                },
                |c| match_color_pixel(c, t32, ms, md, keep_l),
            );
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn tone_map_chunk(chunk: &mut [f32], k: f32, method: ToneMethod) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let vk = _mm256_set1_ps(k);
            let lr = _mm256_set1_ps(LUMA[0]);
            let lg = _mm256_set1_ps(LUMA[1]);
            let lb = _mm256_set1_ps(LUMA[2]);
            let v135 = _mm256_set1_ps(1.35);
            map_rgb_slice_avx2(
                chunk,
                |r, g, b| {
                    let rl = _mm256_mul_ps(_mm256_max_ps(zero, srgb_to_linear8(r)), vk);
                    let gl = _mm256_mul_ps(_mm256_max_ps(zero, srgb_to_linear8(g)), vk);
                    let bl = _mm256_mul_ps(_mm256_max_ps(zero, srgb_to_linear8(b)), vk);
                    let y = _mm256_fmadd_ps(lr, rl, _mm256_fmadd_ps(lg, gl, _mm256_mul_ps(lb, bl)));
                    let pos = _mm256_cmp_ps(y, zero, _CMP_GT_OQ);
                    let safe_y = _mm256_blendv_ps(one, y, pos);
                    let ty = match method {
                        ToneMethod::Clip => _mm256_min_ps(safe_y, one),
                        ToneMethod::Soft { inv_w2 } => {
                            let num = _mm256_mul_ps(safe_y, _mm256_fmadd_ps(safe_y, _mm256_set1_ps(inv_w2), one));
                            _mm256_div_ps(num, _mm256_add_ps(one, safe_y))
                        }
                        ToneMethod::Filmic { kn, norm } => {
                            let xn = exp2_8(_mm256_mul_ps(v135, log2_8(safe_y)));
                            _mm256_min_ps(
                                one,
                                _mm256_mul_ps(
                                    _mm256_div_ps(xn, _mm256_add_ps(xn, _mm256_set1_ps(kn))),
                                    _mm256_set1_ps(norm),
                                ),
                            )
                        }
                    };
                    let ratio = _mm256_and_ps(pos, _mm256_div_ps(ty, safe_y));
                    let mut or = _mm256_mul_ps(rl, ratio);
                    let mut og = _mm256_mul_ps(gl, ratio);
                    let mut ob = _mm256_mul_ps(bl, ratio);
                    let mx = _mm256_max_ps(or, _mm256_max_ps(og, ob));
                    let over = _mm256_cmp_ps(mx, one, _CMP_GT_OQ);
                    if _mm256_movemask_ps(over) != 0 {
                        let denom = _mm256_blendv_ps(one, _mm256_sub_ps(mx, ty), over);
                        let t = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_div_ps(_mm256_sub_ps(one, ty), denom)));
                        let t = _mm256_blendv_ps(one, t, over);
                        or = _mm256_fmadd_ps(_mm256_sub_ps(or, ty), t, ty);
                        og = _mm256_fmadd_ps(_mm256_sub_ps(og, ty), t, ty);
                        ob = _mm256_fmadd_ps(_mm256_sub_ps(ob, ty), t, ty);
                    }
                    (
                        linear_to_srgb8(_mm256_min_ps(one, _mm256_max_ps(zero, or))),
                        linear_to_srgb8(_mm256_min_ps(one, _mm256_max_ps(zero, og))),
                        linear_to_srgb8(_mm256_min_ps(one, _mm256_max_ps(zero, ob))),
                    )
                },
                |c| tone_map_pixel(c, k, method),
            );
        }
    }
}

// ---------------------------------------------------------------------------
// NEON + FMA 4-wide exact kernels

#[cfg(target_arch = "aarch64")]
mod neon_ops {
    use super::*;
    use crate::simd::neon::*;
    use std::arch::aarch64::*;

    #[target_feature(enable = "neon")]
    #[inline]
    fn mask_and(mask: uint32x4_t, val: float32x4_t) -> float32x4_t {
        vreinterpretq_f32_u32(vandq_u32(mask, vreinterpretq_u32_f32(val)))
    }

    #[target_feature(enable = "neon")]
    #[inline]
    unsafe fn pow_pos4(x: float32x4_t, exp: float32x4_t) -> float32x4_t {
        let zero = vdupq_n_f32(0.0);
        let pos = vcgtq_f32(x, zero);
        let safe = vbslq_f32(pos, x, vdupq_n_f32(1.0));
        let res = unsafe { exp2_4(vmulq_f32(exp, log2_4(safe))) };
        mask_and(pos, res)
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn levels_chunk(
        chunk: &mut [f32],
        b: f32,
        inv_span: f32,
        inv_g: f32,
        ob: f32,
        out_span: f32,
        chans: [bool; 3],
    ) {
        let vb = vdupq_n_f32(b);
        let vis = vdupq_n_f32(inv_span);
        let vig = vdupq_n_f32(inv_g);
        let vob = vdupq_n_f32(ob);
        let vos = vdupq_n_f32(out_span);
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let linear_g = inv_g == 1.0;
        unsafe {
            let map1 = |x: float32x4_t| -> float32x4_t {
                let u = vminnmq_f32(one, vmaxnmq_f32(zero, vmulq_f32(vsubq_f32(x, vb), vis)));
                let g = if linear_g { u } else { pow_pos4(u, vig) };
                vfmaq_f32(vob, vos, g)
            };
            map_rgb_slice_neon(
                chunk,
                |r, g, b_| {
                    (
                        if chans[0] { map1(r) } else { r },
                        if chans[1] { map1(g) } else { g },
                        if chans[2] { map1(b_) } else { b_ },
                    )
                },
                |c| {
                    let f = |x: f32| ob + out_span * ((x - b) * inv_span).clamp(0.0, 1.0).powf(inv_g);
                    [
                        if chans[0] { f(c[0]) } else { c[0] },
                        if chans[1] { f(c[1]) } else { c[1] },
                        if chans[2] { f(c[2]) } else { c[2] },
                    ]
                },
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn exposure_chunk(chunk: &mut [f32], k: f32, off: f32, g: f32) {
        let vk = vdupq_n_f32(k);
        let voff = vdupq_n_f32(off);
        let vg = vdupq_n_f32(g);
        let unit_g = g == 1.0;
        unsafe {
            let map1 = |x: float32x4_t| -> float32x4_t {
                let lin = vfmaq_f32(voff, srgb_to_linear4(x), vk);
                let e = linear_to_srgb4(lin);
                if unit_g { e } else { pow_pos4(e, vg) }
            };
            map_rgb_slice_neon(
                chunk,
                |r, g_, b| (map1(r), map1(g_), map1(b)),
                |c| {
                    let f = |x: f32| {
                        let e = linear_to_srgb(srgb_to_linear(x) * k + off);
                        if g == 1.0 { e } else { e.max(0.0).powf(g) }
                    };
                    [f(c[0]), f(c[1]), f(c[2])]
                },
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn brightness_contrast_chunk(chunk: &mut [f32], g: f32, v: f32, pv: f32, k: f32) {
        let vg = vdupq_n_f32(g);
        let vpv = vdupq_n_f32(pv);
        let vinv_pv = vdupq_n_f32(1.0 / pv);
        let v1mpv = vdupq_n_f32(1.0 - pv);
        let vinv_1mpv = vdupq_n_f32(1.0 / (1.0 - pv));
        let vk = vdupq_n_f32(k);
        let vnv = vdupq_n_f32(-v);
        let one = vdupq_n_f32(1.0);
        let has_g = g != 1.0;
        unsafe {
            let map1 = |x: float32x4_t| -> float32x4_t {
                let x = if has_g { pow_pos4(x, vg) } else { x };
                if v < 0.0 {
                    vfmaq_f32(x, vsubq_f32(vpv, x), vnv)
                } else if v == 0.0 {
                    x
                } else {
                    let lo = vmulq_f32(vpv, pow_pos4(vmulq_f32(x, vinv_pv), vk));
                    let hi = vfmsq_f32(one, v1mpv, pow_pos4(vmulq_f32(vsubq_f32(one, x), vinv_1mpv), vk));
                    vbslq_f32(vcltq_f32(x, vpv), lo, hi)
                }
            };
            map_rgb_slice_neon(
                chunk,
                |r, g_, b| (map1(r), map1(g_), map1(b)),
                |c| {
                    let f = |x: f32| {
                        let x = if g != 1.0 { x.max(0.0).powf(g) } else { x };
                        if v < 0.0 {
                            x + (pv - x) * -v
                        } else if v == 0.0 {
                            x
                        } else if x < pv {
                            pv * (x / pv).max(0.0).powf(k)
                        } else {
                            1.0 - (1.0 - pv) * ((1.0 - x) / (1.0 - pv)).max(0.0).powf(k)
                        }
                    };
                    [f(c[0]), f(c[1]), f(c[2])]
                },
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn hue_saturation_chunk(
        chunk: &mut [f32],
        hue: f32,
        ch: f32,
        sh: f32,
        sat: f32,
        light: f32,
        range: HueRange,
    ) {
        let vch = vdupq_n_f32(ch);
        let vsh = vdupq_n_f32(sh);
        let vsat = vdupq_n_f32(sat);
        let vlight = vdupq_n_f32(light);
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        unsafe {
            map_rgb_slice_neon(
                chunk,
                |r, g, b| {
                    let w = match range {
                        HueRange::All => one,
                        HueRange::Band { center, inner, outer } => {
                            let (h, s) = hue_sat4(r, g, b);
                            let sw = smoothstep4(zero, vdupq_n_f32(0.12), s);
                            vmulq_f32(sw, hue_band4(h, center, inner, outer))
                        }
                    };
                    if matches!(range, HueRange::Band { .. }) && vmaxvq_u32(vcgtq_f32(w, zero)) == 0 {
                        return (r, g, b);
                    }
                    let (ol, oa, ob) = to_oklab4(r, g, b);
                    let (cw, sw) = match range {
                        HueRange::All => (vch, vsh),
                        HueRange::Band { .. } if hue == 0.0 => (one, zero),
                        HueRange::Band { .. } => {
                            let partial = vandq_u32(vcgtq_f32(w, zero), vcltq_f32(w, one));
                            if vmaxvq_u32(partial) == 0 {
                                let is1 = vcgeq_f32(w, one);
                                (vbslq_f32(is1, vch, one), vbslq_f32(is1, vsh, zero))
                            } else {
                                let mut wv = [0.0f32; 4];
                                let mut cv = [1.0f32; 4];
                                let mut sv = [0.0f32; 4];
                                vst1q_f32(wv.as_mut_ptr(), w);
                                for i in 0..4 {
                                    if wv[i] >= 1.0 {
                                        cv[i] = ch;
                                        sv[i] = sh;
                                    } else if wv[i] > 0.0 {
                                        let (si, co) = (hue * wv[i]).sin_cos();
                                        cv[i] = co;
                                        sv[i] = si;
                                    }
                                }
                                (vld1q_f32(cv.as_ptr()), vld1q_f32(sv.as_ptr()))
                            }
                        }
                    };
                    let k = vmaxnmq_f32(zero, vfmaq_f32(one, vsat, w));
                    let na = vmulq_f32(vfmsq_f32(vmulq_f32(oa, cw), ob, sw), k);
                    let nb = vmulq_f32(vfmaq_f32(vmulq_f32(ob, cw), oa, sw), k);
                    let lw = vmulq_f32(vlight, w);
                    let l_pos = vfmaq_f32(ol, vsubq_f32(one, ol), lw);
                    let l_neg = vmulq_f32(ol, vaddq_f32(one, lw));
                    let nl = vbslq_f32(vcgeq_f32(lw, zero), l_pos, l_neg);
                    let fade = vsubq_f32(one, vabsq_f32(lw));
                    let (or, og, ob_) = from_oklab_gamut4(nl, vmulq_f32(na, fade), vmulq_f32(nb, fade));
                    if matches!(range, HueRange::All) {
                        (or, og, ob_)
                    } else {
                        let active = vcgtq_f32(w, zero);
                        (vbslq_f32(active, or, r), vbslq_f32(active, og, g), vbslq_f32(active, ob_, b))
                    }
                },
                |c| hue_sat_pixel(c, hue, ch, sh, sat, light, range),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn vibrance_chunk(chunk: &mut [f32], s: f32) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let vs = vdupq_n_f32(s);
        let vsc = vdupq_n_f32(57f32.to_radians().cos());
        let vss = vdupq_n_f32(57f32.to_radians().sin());
        let c35 = vdupq_n_f32(35f32.to_radians().cos());
        let c12 = vdupq_n_f32(12f32.to_radians().cos());
        let pos_s = s >= 0.0;
        unsafe {
            map_rgb_slice_neon(
                chunk,
                |r, g, b| {
                    let (ol, oa, ob) = to_oklab4(r, g, b);
                    let chroma = vsqrtq_f32(vfmaq_f32(vmulq_f32(ob, ob), oa, oa));
                    let n = vminnmq_f32(one, vmaxnmq_f32(zero, vmulq_f32(chroma, vdupq_n_f32(4.0))));
                    let k = if pos_s {
                        let valid = vcgtq_f32(chroma, vdupq_n_f32(1e-6));
                        let safe_c = vbslq_f32(valid, chroma, one);
                        let cosang = mask_and(valid, vdivq_f32(vfmaq_f32(vmulq_f32(ob, vss), oa, vsc), safe_c));
                        let skin = vmulq_f32(
                            smoothstep4(c35, c12, cosang),
                            vsubq_f32(one, smoothstep4(vdupq_n_f32(0.08), vdupq_n_f32(0.16), chroma)),
                        );
                        let omt = vsubq_f32(one, n);
                        let boost = vmulq_f32(
                            vmulq_f32(vs, vmulq_f32(omt, omt)),
                            vmulq_f32(vdupq_n_f32(1.6), vfmsq_f32(one, vdupq_n_f32(0.6), skin)),
                        );
                        vaddq_f32(one, boost)
                    } else {
                        let f = vfmaq_f32(one, vs, vfmaq_f32(vdupq_n_f32(0.3), vdupq_n_f32(0.7), n));
                        vmaxnmq_f32(zero, f)
                    };
                    from_oklab_gamut4(ol, vmulq_f32(oa, k), vmulq_f32(ob, k))
                },
                |c| vibrance_pixel(c, s),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn color_balance_chunk(chunk: &mut [f32], s: [f32; 3], m: [f32; 3], h: [f32; 3], keep: bool) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let lr = vdupq_n_f32(LUMA[0]);
        let lg = vdupq_n_f32(LUMA[1]);
        let lb = vdupq_n_f32(LUMA[2]);
        let vs = [vdupq_n_f32(s[0]), vdupq_n_f32(s[1]), vdupq_n_f32(s[2])];
        let vm = [vdupq_n_f32(m[0]), vdupq_n_f32(m[1]), vdupq_n_f32(m[2])];
        let vh = [vdupq_n_f32(h[0]), vdupq_n_f32(h[1]), vdupq_n_f32(h[2])];
        let c06 = vdupq_n_f32(0.6);
        unsafe {
            map_rgb_slice_neon(
                chunk,
                |r, g, b| {
                    let l = vminnmq_f32(one, vmaxnmq_f32(zero, vfmaq_f32(vfmaq_f32(vmulq_f32(lb, b), lg, g), lr, r)));
                    let ws = vsubq_f32(one, smoothstep4(zero, vdupq_n_f32(0.55), l));
                    let wh = smoothstep4(vdupq_n_f32(0.45), one, l);
                    let wm = vmaxnmq_f32(zero, vsubq_f32(vsubq_f32(one, ws), wh));
                    let shift = |x: float32x4_t, k: usize| -> float32x4_t {
                        let d = vfmaq_f32(vfmaq_f32(vmulq_f32(wh, vh[k]), wm, vm[k]), ws, vs[k]);
                        let d6 = vmulq_f32(d, c06);
                        let pos = vfmaq_f32(x, vmaxnmq_f32(zero, vsubq_f32(one, x)), d6);
                        let neg = vmulq_f32(x, vaddq_f32(one, d6));
                        vbslq_f32(vcgeq_f32(d, zero), pos, neg)
                    };
                    let mut or = shift(r, 0);
                    let mut og = shift(g, 1);
                    let mut ob = shift(b, 2);
                    if keep {
                        let ol = vfmaq_f32(vfmaq_f32(vmulq_f32(lb, ob), lg, og), lr, or);
                        let dl = vsubq_f32(l, ol);
                        or = vaddq_f32(or, dl);
                        og = vaddq_f32(og, dl);
                        ob = vaddq_f32(ob, dl);
                    }
                    (or, og, ob)
                },
                |c| color_balance_pixel(c, s, m, h, keep),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn temperature_chunk(chunk: &mut [f32], g: [f32; 3]) {
        let gr = vdupq_n_f32(g[0]);
        let gg = vdupq_n_f32(g[1]);
        let gb = vdupq_n_f32(g[2]);
        let (kr, kg, kb) = (vdupq_n_f32(0.2126), vdupq_n_f32(0.7152), vdupq_n_f32(0.0722));
        let tiny = vdupq_n_f32(1e-12);
        let one = vdupq_n_f32(1.0);
        unsafe {
            map_rgb_slice_neon(
                chunk,
                |r, g_, b| {
                    let (lr, lg, lb) = (srgb_to_linear4(r), srgb_to_linear4(g_), srgb_to_linear4(b));
                    let (or, og, ob) = (vmulq_f32(lr, gr), vmulq_f32(lg, gg), vmulq_f32(lb, gb));
                    let yi = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, lr), kg, lg), kb, lb);
                    let yo = vfmaq_f32(vfmaq_f32(vmulq_f32(kr, or), kg, og), kb, ob);
                    let ok = vcgtq_f32(yo, tiny);
                    let k = vbslq_f32(ok, vdivq_f32(yi, vmaxnmq_f32(yo, tiny)), one);
                    (
                        linear_to_srgb4(vmulq_f32(or, k)),
                        linear_to_srgb4(vmulq_f32(og, k)),
                        linear_to_srgb4(vmulq_f32(ob, k)),
                    )
                },
                |c| super::temperature_pixel(c, g),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn channel_mixer_chunk(chunk: &mut [f32], rw: [f32; 4], gw: [f32; 4], bw: [f32; 4], lin: bool) {
        let r0 = vdupq_n_f32(rw[0]);
        let r1 = vdupq_n_f32(rw[1]);
        let r2 = vdupq_n_f32(rw[2]);
        let r3 = vdupq_n_f32(rw[3]);
        let g0 = vdupq_n_f32(gw[0]);
        let g1 = vdupq_n_f32(gw[1]);
        let g2 = vdupq_n_f32(gw[2]);
        let g3 = vdupq_n_f32(gw[3]);
        let b0 = vdupq_n_f32(bw[0]);
        let b1 = vdupq_n_f32(bw[1]);
        let b2 = vdupq_n_f32(bw[2]);
        let b3 = vdupq_n_f32(bw[3]);
        unsafe {
            map_rgb_slice_neon(
                chunk,
                |r, g, b| {
                    let (ir, ig, ib) =
                        if lin { (srgb_to_linear4(r), srgb_to_linear4(g), srgb_to_linear4(b)) } else { (r, g, b) };
                    let or = vfmaq_f32(vfmaq_f32(vfmaq_f32(r3, r2, ib), r1, ig), r0, ir);
                    let og = vfmaq_f32(vfmaq_f32(vfmaq_f32(g3, g2, ib), g1, ig), g0, ir);
                    let ob = vfmaq_f32(vfmaq_f32(vfmaq_f32(b3, b2, ib), b1, ig), b0, ir);
                    if lin { (linear_to_srgb4(or), linear_to_srgb4(og), linear_to_srgb4(ob)) } else { (or, og, ob) }
                },
                |c| channel_mixer_pixel(c, rw, gw, bw, lin),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn bw_chunk(chunk: &mut [f32], k: [f32; 6]) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let lr = vdupq_n_f32(LUMA[0]);
        let lg = vdupq_n_f32(LUMA[1]);
        let lb = vdupq_n_f32(LUMA[2]);
        let has_k = k.iter().any(|&v| v != 0.0);
        let kv = [
            vdupq_n_f32(1.5 * k[0]),
            vdupq_n_f32(1.5 * k[1]),
            vdupq_n_f32(1.5 * k[2]),
            vdupq_n_f32(1.5 * k[3]),
            vdupq_n_f32(1.5 * k[4]),
            vdupq_n_f32(1.5 * k[5]),
        ];
        unsafe {
            map_rgb_slice_neon(
                chunk,
                |r, g, b| {
                    let y = vfmaq_f32(
                        vfmaq_f32(vmulq_f32(lb, srgb_to_linear4(b)), lg, srgb_to_linear4(g)),
                        lr,
                        srgb_to_linear4(r),
                    );
                    let yf = if !has_k {
                        vmaxnmq_f32(zero, y)
                    } else {
                        let (h, s) = hue_sat4(r, g, b);
                        let hf = vmulq_f32(h, vdupq_n_f32(1.0 / 60.0));
                        let fl = vrndmq_f32(hf);
                        let t = vsubq_f32(hf, fl);
                        let st = vmulq_f32(vmulq_f32(t, t), vfmsq_f32(vdupq_n_f32(3.0), vdupq_n_f32(2.0), t));
                        let idx = vcvtq_s32_f32(fl);
                        let mut k0 = kv[0];
                        let mut k1 = kv[1];
                        for j in 1..6 {
                            let eq = vceqq_s32(idx, vdupq_n_s32(j));
                            k0 = vbslq_f32(eq, kv[j as usize], k0);
                            k1 = vbslq_f32(eq, kv[((j + 1) % 6) as usize], k1);
                        }
                        let kblend = vfmaq_f32(k0, vsubq_f32(k1, k0), st);
                        let f = vmaxnmq_f32(zero, vfmaq_f32(one, kblend, s));
                        vmaxnmq_f32(zero, vmulq_f32(y, f))
                    };
                    let out = linear_to_srgb4(yf);
                    (out, out, out)
                },
                |c| bw_pixel(c, k),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn invert_chunk(chunk: &mut [f32]) {
        let zero = vdupq_n_f32(0.0);
        let n_px = chunk.len() / 4;
        let vec_px = n_px & !3;
        let ptr = chunk.as_mut_ptr();
        let mut i = 0usize;
        while i < vec_px {
            let p = unsafe { ptr.add(i * 4) };
            let (r, g, b, a) = unsafe { load_rgba4(p) };
            let pos = vcgtq_f32(a, zero);
            let nr = vbslq_f32(pos, vsubq_f32(a, r), r);
            let ng = vbslq_f32(pos, vsubq_f32(a, g), g);
            let nb = vbslq_f32(pos, vsubq_f32(a, b), b);
            unsafe { store_rgba4(p, nr, ng, nb, a) };
            i += 4;
        }
        while i < n_px {
            let p = &mut chunk[i * 4..i * 4 + 4];
            if p[3] > 0.0 {
                p[0] = p[3] - p[0];
                p[1] = p[3] - p[1];
                p[2] = p[3] - p[2];
            }
            i += 1;
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn threshold_chunk(chunk: &mut [f32], lv: f32, s: f32) {
        let lr = vdupq_n_f32(LUMA[0]);
        let lg = vdupq_n_f32(LUMA[1]);
        let lb = vdupq_n_f32(LUMA[2]);
        let vlv = vdupq_n_f32(lv);
        let vlo = vdupq_n_f32(lv - s);
        let vhi = vdupq_n_f32(lv + s);
        let one = vdupq_n_f32(1.0);
        let soft = s > 0.0;
        unsafe {
            map_rgb_slice_neon(
                chunk,
                |r, g, b| {
                    let l = vaddq_f32(vaddq_f32(vmulq_f32(lr, r), vmulq_f32(lg, g)), vmulq_f32(lb, b));
                    let v = if soft { smoothstep4(vlo, vhi, l) } else { mask_and(vcgeq_f32(l, vlv), one) };
                    (v, v, v)
                },
                |c| threshold_pixel(c, lv, s),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn posterize_chunk(chunk: &mut [f32], n: f32, inv_n: f32) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let vn = vdupq_n_f32(n);
        let vin = vdupq_n_f32(inv_n);
        let neg_zero = vdupq_n_u32(0x8000_0000);
        unsafe {
            let post = |x: float32x4_t| -> float32x4_t {
                let c = vminnmq_f32(one, vmaxnmq_f32(zero, x));
                let r = vmulq_f32(vrndaq_f32(vmulq_f32(c, vn)), vin);
                let is_nz = vceqq_u32(vreinterpretq_u32_f32(x), neg_zero);
                vbslq_f32(is_nz, x, r)
            };
            map_rgb_slice_neon(
                chunk,
                |r, g, b| (post(r), post(g), post(b)),
                |c| c.map(|v| (v.clamp(0.0, 1.0) * n).round() * inv_n),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn selective_color_chunk(chunk: &mut [f32], fam: usize, adj: [f32; 3], k: f32, rel: bool) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let d0 = vdupq_n_f32(adj[0] + k);
        let d1 = vdupq_n_f32(adj[1] + k);
        let d2 = vdupq_n_f32(adj[2] + k);
        unsafe {
            map_rgb_slice_neon(
                chunk,
                |r, g, b| {
                    let max = vmaxnmq_f32(r, vmaxnmq_f32(g, b));
                    let min = vminnmq_f32(r, vminnmq_f32(g, b));
                    let w = match fam {
                        0..=5 => {
                            let (h, s) = hue_sat4(r, g, b);
                            vmulq_f32(s, hue_band4(h, util::HUES[fam].1, 10.0, 50.0))
                        }
                        6 => smoothstep4(vdupq_n_f32(0.5), one, min),
                        7 => {
                            let sat = vsubq_f32(one, vsubq_f32(max, min));
                            let not_w = vsubq_f32(one, smoothstep4(vdupq_n_f32(0.75), one, min));
                            let not_b = smoothstep4(zero, vdupq_n_f32(0.25), max);
                            vmulq_f32(vmulq_f32(sat, not_w), not_b)
                        }
                        _ => vsubq_f32(one, smoothstep4(zero, vdupq_n_f32(0.5), max)),
                    };
                    let active = vcgtq_f32(w, zero);
                    if vmaxvq_u32(active) == 0 {
                        return (r, g, b);
                    }
                    let apply1 = |c: float32x4_t, dk: float32x4_t| -> float32x4_t {
                        let ink = vsubq_f32(one, c);
                        let scale = if rel { vmaxnmq_f32(zero, ink) } else { one };
                        let ni = vminnmq_f32(one, vmaxnmq_f32(zero, vfmaq_f32(ink, vmulq_f32(dk, w), scale)));
                        vbslq_f32(active, vsubq_f32(one, ni), c)
                    };
                    (apply1(r, d0), apply1(g, d1), apply1(b, d2))
                },
                |c| selective_color_pixel(c, fam, adj, k, rel),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn match_color_chunk(chunk: &mut [f32], t32: [[f32; 3]; 3], ms: [f32; 3], md: [f32; 3], keep_l: bool) {
        let ms0 = vdupq_n_f32(ms[0]);
        let ms1 = vdupq_n_f32(ms[1]);
        let ms2 = vdupq_n_f32(ms[2]);
        let md0 = vdupq_n_f32(md[0]);
        let md1 = vdupq_n_f32(md[1]);
        let md2 = vdupq_n_f32(md[2]);
        let t00 = vdupq_n_f32(t32[0][0]);
        let t01 = vdupq_n_f32(t32[0][1]);
        let t02 = vdupq_n_f32(t32[0][2]);
        let t10 = vdupq_n_f32(t32[1][0]);
        let t11 = vdupq_n_f32(t32[1][1]);
        let t12 = vdupq_n_f32(t32[1][2]);
        let t20 = vdupq_n_f32(t32[2][0]);
        let t21 = vdupq_n_f32(t32[2][1]);
        let t22 = vdupq_n_f32(t32[2][2]);
        unsafe {
            map_rgb_slice_neon(
                chunk,
                |r, g, b| {
                    let (ol, oa, ob) = to_oklab4(r, g, b);
                    let dl = vsubq_f32(ol, ms0);
                    let da = vsubq_f32(oa, ms1);
                    let db = vsubq_f32(ob, ms2);
                    let nl = if keep_l { ol } else { vfmaq_f32(vfmaq_f32(vfmaq_f32(md0, t02, db), t01, da), t00, dl) };
                    let na = vfmaq_f32(vfmaq_f32(vfmaq_f32(md1, t12, db), t11, da), t10, dl);
                    let nb = vfmaq_f32(vfmaq_f32(vfmaq_f32(md2, t22, db), t21, da), t20, dl);
                    from_oklab_gamut4(nl, na, nb)
                },
                |c| match_color_pixel(c, t32, ms, md, keep_l),
            );
        }
    }

    #[target_feature(enable = "neon")]
    pub unsafe fn tone_map_chunk(chunk: &mut [f32], k: f32, method: ToneMethod) {
        let zero = vdupq_n_f32(0.0);
        let one = vdupq_n_f32(1.0);
        let vk = vdupq_n_f32(k);
        let lr = vdupq_n_f32(LUMA[0]);
        let lg = vdupq_n_f32(LUMA[1]);
        let lb = vdupq_n_f32(LUMA[2]);
        let v135 = vdupq_n_f32(1.35);
        unsafe {
            map_rgb_slice_neon(
                chunk,
                |r, g, b| {
                    let rl = vmulq_f32(vmaxnmq_f32(zero, srgb_to_linear4(r)), vk);
                    let gl = vmulq_f32(vmaxnmq_f32(zero, srgb_to_linear4(g)), vk);
                    let bl = vmulq_f32(vmaxnmq_f32(zero, srgb_to_linear4(b)), vk);
                    let y = vfmaq_f32(vfmaq_f32(vmulq_f32(lb, bl), lg, gl), lr, rl);
                    let pos = vcgtq_f32(y, zero);
                    let safe_y = vbslq_f32(pos, y, one);
                    let ty = match method {
                        ToneMethod::Clip => vminnmq_f32(safe_y, one),
                        ToneMethod::Soft { inv_w2 } => {
                            let num = vmulq_f32(safe_y, vfmaq_f32(one, safe_y, vdupq_n_f32(inv_w2)));
                            vdivq_f32(num, vaddq_f32(one, safe_y))
                        }
                        ToneMethod::Filmic { kn, norm } => {
                            let xn = exp2_4(vmulq_f32(v135, log2_4(safe_y)));
                            vminnmq_f32(
                                one,
                                vmulq_f32(vdivq_f32(xn, vaddq_f32(xn, vdupq_n_f32(kn))), vdupq_n_f32(norm)),
                            )
                        }
                    };
                    let ratio = mask_and(pos, vdivq_f32(ty, safe_y));
                    let mut or = vmulq_f32(rl, ratio);
                    let mut og = vmulq_f32(gl, ratio);
                    let mut ob = vmulq_f32(bl, ratio);
                    let mx = vmaxnmq_f32(or, vmaxnmq_f32(og, ob));
                    let over = vcgtq_f32(mx, one);
                    if vmaxvq_u32(over) != 0 {
                        let denom = vbslq_f32(over, vsubq_f32(mx, ty), one);
                        let t = vminnmq_f32(one, vmaxnmq_f32(zero, vdivq_f32(vsubq_f32(one, ty), denom)));
                        let t = vbslq_f32(over, t, one);
                        or = vfmaq_f32(ty, vsubq_f32(or, ty), t);
                        og = vfmaq_f32(ty, vsubq_f32(og, ty), t);
                        ob = vfmaq_f32(ty, vsubq_f32(ob, ty), t);
                    }
                    (
                        linear_to_srgb4(vminnmq_f32(one, vmaxnmq_f32(zero, or))),
                        linear_to_srgb4(vminnmq_f32(one, vmaxnmq_f32(zero, og))),
                        linear_to_srgb4(vminnmq_f32(one, vmaxnmq_f32(zero, ob))),
                    )
                },
                |c| tone_map_pixel(c, k, method),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fast_lab_matches_core() {
        for c in [[0.2f32, 0.5, 0.9], [1.0, 0.0, 0.0], [0.01, 0.02, 0.0], [1.3, 0.4, -0.1]] {
            let a = to_lab(c);
            let b = Color::rgb(c[0], c[1], c[2]).to_oklab();
            assert!((a.l - b.l).abs() < 1e-4 && (a.a - b.a).abs() < 1e-4 && (a.b - b.b).abs() < 1e-4, "{c:?}");
        }
    }

    #[test]
    fn spline_is_monotone_and_passes_points() {
        let f = monotone_spline(&[[0.0, 0.0], [0.25, 0.1], [0.75, 0.9], [1.0, 1.0]]);
        assert!((f(0.25) - 0.1).abs() < 1e-6 && (f(0.75) - 0.9).abs() < 1e-6);
        let mut prev = -1.0;
        for i in 0..=100 {
            let v = f(i as f32 / 100.0);
            assert!(v >= prev - 1e-6);
            prev = v;
        }
    }

    #[test]
    fn temperature_keeps_white_at_zero() {
        let g = temperature_gains(0.0, 0.0);
        for v in g {
            assert!((v - 1.0).abs() < 1e-4, "{g:?}");
        }
        let w = temperature_gains(0.5, 0.0);
        assert!(w[0] > 1.0 && w[2] < 1.0);
    }

    #[test]
    fn transfer_maps_covariance() {
        let s = [[0.04, 0.0, 0.0], [0.0, 0.01, 0.002], [0.0, 0.002, 0.02]];
        let d = [[0.01, 0.001, 0.0], [0.001, 0.03, 0.0], [0.0, 0.0, 0.005]];
        let t = transfer_map(s, d);
        let tt = [[t[0][0], t[1][0], t[2][0]], [t[0][1], t[1][1], t[2][1]], [t[0][2], t[1][2], t[2][2]]];
        let r = matmul(matmul(t, s), tt);
        for i in 0..3 {
            for j in 0..3 {
                assert!((r[i][j] - d[i][j]).abs() < 1e-4, "{r:?}");
            }
        }
    }

    #[test]
    fn filmic_keeps_gray_and_white() {
        let f = tone_curve("filmic", 4.0);
        assert!((f(0.18) - 0.18).abs() < 1e-3);
        assert!((f(4.0) - 1.0).abs() < 1e-4);
        assert!(f(1.0) < 1.0 && f(2.0) > f(1.0));
    }

    #[test]
    fn exact_simd_ops_match_scalar_within_half_step() {
        // Test large-ish sample of colors across gamut + alpha to confirm < 0.1/255 error.
        let mut base = Layer::new(64, 64, 1.0);
        let mut r = doodla_core::rng::rng(42, 0);
        for px in base.data.chunks_exact_mut(4) {
            let a = if r.f32() < 0.2 { r.f32() } else { 1.0 };
            px[0] = r.f32() * a;
            px[1] = r.f32() * a;
            px[2] = r.f32() * a;
            px[3] = a;
        }
        let max_err =
            |a: &[f32], b: &[f32]| -> f32 { a.iter().zip(b).map(|(x, y)| (x - y).abs()).fold(0.0f32, f32::max) };
        // Hue/saturation (blues band)
        let mut simd_l = base.clone();
        let mut ref_l = base.clone();
        let range = HueRange::Band { center: 240.0, inner: 20.0, outer: 50.0 };
        let (hue, sat, light) = (-1.1f32, 0.5f32, 0.15f32);
        let (ch, sh) = (hue.cos(), hue.sin());
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2_fma() {
            unsafe { avx2_ops::hue_saturation_chunk(&mut simd_l.data, hue, ch, sh, sat, light, range) };
        }
        #[cfg(target_arch = "aarch64")]
        if simd::has_neon() {
            unsafe { neon_ops::hue_saturation_chunk(&mut simd_l.data, hue, ch, sh, sat, light, range) };
        }
        map_rgb(&mut ref_l, |c| hue_sat_pixel(c, hue, ch, sh, sat, light, range));
        let err = max_err(&simd_l.data, &ref_l.data);
        assert!(err < 0.5 / 255.0, "hue_saturation err={err}");

        // Channel mixer (linear)
        let mut simd_l = base.clone();
        let mut ref_l = base.clone();
        let (rw, gw, bw) = ([0.2, 0.5, 0.3, 0.02], [0.1, 0.8, 0.1, 0.0], [0.6, 0.2, 0.2, 0.0]);
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2_fma() {
            unsafe { avx2_ops::channel_mixer_chunk(&mut simd_l.data, rw, gw, bw, true) };
        }
        #[cfg(target_arch = "aarch64")]
        if simd::has_neon() {
            unsafe { neon_ops::channel_mixer_chunk(&mut simd_l.data, rw, gw, bw, true) };
        }
        map_rgb(&mut ref_l, |c| channel_mixer_pixel(c, rw, gw, bw, true));
        let err = max_err(&simd_l.data, &ref_l.data);
        assert!(err < 0.5 / 255.0, "channel_mixer err={err}");

        // Black & white
        let mut simd_l = base.clone();
        let mut ref_l = base.clone();
        let k = [0.5, 0.2, -0.3, 0.1, -0.6, 0.4];
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2_fma() {
            unsafe { avx2_ops::bw_chunk(&mut simd_l.data, k) };
        }
        #[cfg(target_arch = "aarch64")]
        if simd::has_neon() {
            unsafe { neon_ops::bw_chunk(&mut simd_l.data, k) };
        }
        map_rgb(&mut ref_l, |c| bw_pixel(c, k));
        let err = max_err(&simd_l.data, &ref_l.data);
        assert!(err < 0.5 / 255.0, "black_and_white err={err}");

        // Selective color
        let mut simd_l = base.clone();
        let mut ref_l = base.clone();
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2_fma() {
            unsafe { avx2_ops::selective_color_chunk(&mut simd_l.data, 1, [0.6, -0.2, -0.4], 0.1, false) };
        }
        #[cfg(target_arch = "aarch64")]
        if simd::has_neon() {
            unsafe { neon_ops::selective_color_chunk(&mut simd_l.data, 1, [0.6, -0.2, -0.4], 0.1, false) };
        }
        map_rgb(&mut ref_l, |c| selective_color_pixel(c, 1, [0.6, -0.2, -0.4], 0.1, false));
        let err = max_err(&simd_l.data, &ref_l.data);
        assert!(err < 0.5 / 255.0, "selective_color err={err}");

        // Vibrance
        let mut simd_l = base.clone();
        let mut ref_l = base.clone();
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2_fma() {
            unsafe { avx2_ops::vibrance_chunk(&mut simd_l.data, 0.8) };
        }
        #[cfg(target_arch = "aarch64")]
        if simd::has_neon() {
            unsafe { neon_ops::vibrance_chunk(&mut simd_l.data, 0.8) };
        }
        map_rgb(&mut ref_l, |c| vibrance_pixel(c, 0.8));
        let err = max_err(&simd_l.data, &ref_l.data);
        assert!(err < 0.5 / 255.0, "vibrance err={err}");

        // Tone map (filmic)
        let mut simd_l = base.clone();
        let mut ref_l = base.clone();
        let (kn, norm) = filmic_params(4.0);
        let method = ToneMethod::Filmic { kn, norm };
        #[cfg(target_arch = "x86_64")]
        if simd::has_avx2_fma() {
            unsafe { avx2_ops::tone_map_chunk(&mut simd_l.data, 2.0, method) };
        }
        #[cfg(target_arch = "aarch64")]
        if simd::has_neon() {
            unsafe { neon_ops::tone_map_chunk(&mut simd_l.data, 2.0, method) };
        }
        map_rgb(&mut ref_l, |c| tone_map_pixel(c, 2.0, method));
        let err = max_err(&simd_l.data, &ref_l.data);
        assert!(err < 0.5 / 255.0, "tone_map err={err}");
    }
}
