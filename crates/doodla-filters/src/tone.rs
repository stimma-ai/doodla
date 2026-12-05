//! Color and tone: point operations on the straight, encoded color of each pixel.
//!
//! Tone curves work on sRGB-encoded values (the perceptual working space). Ops that
//! model light (exposure, temperature, channel mixing, tone mapping) work in linear
//! light. Hue-aware ops decide hue families in HSV terms and change color in OKLCH,
//! so a saturation change keeps lightness steady.

use crate::util::{self, LUMA, Lut1, hue_band, hue_sat, hue_weights, luma, map_rgb, smoothstep};
use doodla_core::color::{
    Oklab, linear_to_srgb_fast as linear_to_srgb, oklab_to_linear, srgb_to_linear, srgb_to_linear_fast,
};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Registry, Value};
use doodla_core::{Color, Error, Result};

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
const LUT_N: usize = 4096;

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
    map_rgb(layer, |c| {
        let mut o = c;
        for k in 0..3 {
            if chans[k] {
                o[k] = lut.get(c[k]);
            }
        }
        o
    });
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
    let lut = Lut1::new(LUT_N, |x| ob + (ow - ob) * ((x - b) / span).clamp(0.0, 1.0).powf(1.0 / g));
    apply_lut(ctx, lut, channel_mask(p.s("channel")))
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
    let curve = |name: &str| -> Result<Option<Lut1>> {
        let pts = util::points("curves", name, p.get(name))?;
        if pts.is_empty() {
            return Ok(None);
        }
        if pts.len() < 2 {
            return Err(Error::value(format!("curves: {name} needs at least two points")));
        }
        let f = monotone_spline(&pts);
        Ok(Some(Lut1::new(LUT_N, f)))
    };
    let main = curve("points")?;
    let per = [curve("red")?, curve("green")?, curve("blue")?];
    let layer = ctx.layer()?;
    map_rgb(layer, |c| {
        let mut o = c;
        for k in 0..3 {
            if let Some(m) = &main {
                o[k] = m.get(o[k]);
            }
            if let Some(l) = &per[k] {
                o[k] = l.get(o[k]);
            }
        }
        o
    });
    Ok(Value::None)
}

/// Exposure in stops, in linear light.
pub const EXPOSURE: OpSpec = OpSpec {
    name: "exposure",
    family: F,
    kind: OpKind::Filter,
    doc: "Photographic exposure: multiplies light by 2^stops in linear light, then adds offset and applies gamma. Values above 1 are kept (see tone_map).",
    params: &[
        ParamSpec::float("stops", 0.0)
            .range(-20.0, 20.0)
            .sweep(-2.0, 2.0)
            .doc("Exposure change in stops; +1 doubles the light."),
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
    let k = 2f32.powf(p.f("stops") as f32);
    let off = p.f("offset") as f32;
    let g = 1.0 / p.f("gamma") as f32;
    let lut = Lut1::new(LUT_N, |x| {
        let v = srgb_to_linear(x) * k + off;
        let e = linear_to_srgb(v);
        if g == 1.0 { e } else { e.max(0.0).powf(g) }
    });
    let layer = ctx.layer()?;
    // Bright values are common after exposure; the table extends linearly, so map
    // values above 1 exactly.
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
    doc: "Brightness lifts or lowers the midtones while black stays black and white stays white; contrast steepens tones around the pivot with a smooth S-curve (positive) or flattens them toward it (negative, -1 is flat gray).",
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
    if fits(&c) || !(0.0..=1.0).contains(&o.l) {
        return [linear_to_srgb(c[0]), linear_to_srgb(c[1]), linear_to_srgb(c[2])];
    }
    let (mut lo, mut hi) = (0.0f32, 1.0f32);
    for _ in 0..8 {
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
            .doc("Center of a custom hue range (0 red, 2.09 green, 4.19 blue); overrides colors."),
        ParamSpec::angle("hue_width", std::f64::consts::FRAC_PI_3)
            .range(0.0, 6.3)
            .doc("Width of the custom hue range."),
    ],
    run: hue_saturation,
};

/// A per-pixel weight for a hue family or a custom band (degrees), zero on grays.
fn hue_selector(family: &str, center: Option<f32>, width: f32) -> impl Fn([f32; 3]) -> f32 + Sync + Send {
    let fam = util::HUES.iter().position(|(n, _)| *n == family);
    move |c: [f32; 3]| {
        if center.is_none() && fam.is_none() {
            return 1.0;
        }
        let (h, s) = hue_sat(c);
        let sw = smoothstep(0.0, 0.12, s);
        match center {
            Some(cdeg) => sw * hue_band(h, cdeg, width * 0.5, width * 0.5 + 30.0),
            None => sw * hue_band(h, util::HUES[fam.unwrap()].1, 20.0, 50.0),
        }
    }
}

fn hue_saturation(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let hue = p.angle("hue") as f32;
    let sat = p.f("saturation") as f32;
    let light = p.f("lightness") as f32;
    let center = p.is_set("hue_center").then(|| (p.angle("hue_center") as f32).to_degrees().rem_euclid(360.0));
    let sel = hue_selector(p.s("colors"), center, (p.angle("hue_width") as f32).to_degrees());
    let (ch, sh) = (hue.cos(), hue.sin());
    let layer = ctx.layer()?;
    util::map_rgb_smooth(layer, |c| {
        let w = sel(c);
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
        // Lightness toward white or black also takes the chroma with it.
        let fade = 1.0 - lw.abs();
        from_lab_gamut(Oklab { l, a: a * fade, b: b * fade })
    });
    Ok(Value::None)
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

fn vibrance(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let s = p.f("strength") as f32;
    let layer = ctx.layer()?;
    map_rgb(layer, |c| {
        let o = to_lab(c);
        let chroma = o.a.hypot(o.b);
        let n = (chroma / 0.25).clamp(0.0, 1.0);
        // Skin sits around 40..75 degrees of OKLCH hue at modest chroma; compare
        // directions by their cosine instead of computing the hue angle.
        let (sc, ss) = (57f32.to_radians().cos(), 57f32.to_radians().sin());
        let cosang = if chroma > 1e-6 { (o.a * sc + o.b * ss) / chroma } else { 0.0 };
        let skin = smoothstep(35f32.to_radians().cos(), 12f32.to_radians().cos(), cosang)
            * (1.0 - smoothstep(0.08, 0.16, chroma));
        let k = if s >= 0.0 {
            1.0 + s * (1.0 - n) * (1.0 - n) * 1.6 * (1.0 - 0.6 * skin)
        } else {
            (1.0 + s * (0.3 + 0.7 * n)).max(0.0)
        };
        from_lab_gamut(Oklab { l: o.l, a: o.a * k, b: o.b * k })
    });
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

fn color_balance(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let get = |n: &str| -> Result<[f32; 3]> {
        Ok(util::triple("color_balance", n, p.get(n), 3)?
            .map(|v| [v[0] as f32, v[1] as f32, v[2] as f32])
            .unwrap_or([0.0; 3]))
    };
    let (s, m, h) = (get("shadows")?, get("midtones")?, get("highlights")?);
    let keep = p.b("preserve_luminosity");
    let layer = ctx.layer()?;
    map_rgb(layer, |c| {
        let l = luma(c).clamp(0.0, 1.0);
        let ws = 1.0 - smoothstep(0.0, 0.55, l);
        let wh = smoothstep(0.45, 1.0, l);
        let wm = (1.0 - ws - wh).max(0.0);
        let mut o = c;
        for k in 0..3 {
            let d = ws * s[k] + wm * m[k] + wh * h[k];
            // Push toward the channel's full value or toward zero, proportionally.
            o[k] = if d >= 0.0 { c[k] + (1.0 - c[k]).max(0.0) * d * 0.6 } else { c[k] * (1.0 + d * 0.6) };
        }
        if keep {
            let dl = l - luma(o);
            for v in &mut o {
                *v += dl;
            }
        }
        o
    });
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
    doc: "White balance in linear light: warmth tints toward candlelight (positive) or blue sky (negative) along the blackbody colors; tint moves between green (negative) and magenta (positive). Brightness is kept.",
    params: &[
        ParamSpec::float("warmth", 0.3).range(-1.0, 1.0).sweep(-1.0, 1.0).doc("-1 (cool) to 1 (warm)."),
        ParamSpec::float("tint", 0.0).range(-1.0, 1.0).sweep(-1.0, 1.0).doc("-1 (green) to 1 (magenta)."),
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
    let g = temperature_gains(p.f("warmth"), p.f("tint"));
    let luts: Vec<Lut1> = (0..3).map(|k| Lut1::new(LUT_N, |x| linear_to_srgb(srgb_to_linear(x) * g[k]))).collect();
    let layer = ctx.layer()?;
    map_rgb(layer, |c| [luts[0].get(c[0]), luts[1].get(c[1]), luts[2].get(c[2])]);
    Ok(Value::None)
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

fn channel_mixer(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let op = "channel_mixer";
    let r = mix_row(op, "red", p.get("red"), [1.0, 0.0, 0.0, 0.0])?;
    let mono = p.b("monochrome");
    let g = if mono { r } else { mix_row(op, "green", p.get("green"), [0.0, 1.0, 0.0, 0.0])? };
    let b = if mono { r } else { mix_row(op, "blue", p.get("blue"), [0.0, 0.0, 1.0, 0.0])? };
    let lin = p.b("linear");
    let layer = ctx.layer()?;
    util::map_rgb_smooth(layer, |c| {
        let i = if lin { [srgb_to_linear_fast(c[0]), srgb_to_linear_fast(c[1]), srgb_to_linear_fast(c[2])] } else { c };
        let m = |w: [f32; 4]| w[0] * i[0] + w[1] * i[1] + w[2] * i[2] + w[3];
        let o = [m(r), m(g), m(b)];
        if lin { [linear_to_srgb(o[0]), linear_to_srgb(o[1]), linear_to_srgb(o[2])] } else { o }
    });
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

fn black_and_white(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let k: [f32; 6] = std::array::from_fn(|i| p.f(util::HUES[i].0) as f32);
    let layer = ctx.layer()?;
    util::map_rgb_smooth(layer, |c| {
        let lin = [srgb_to_linear_fast(c[0]), srgb_to_linear_fast(c[1]), srgb_to_linear_fast(c[2])];
        let y = LUMA[0] * lin[0] + LUMA[1] * lin[1] + LUMA[2] * lin[2];
        let w = hue_weights(c);
        let mut f = 1.0;
        for i in 0..6 {
            f += 1.5 * k[i] * w[i];
        }
        let g = linear_to_srgb((y * f.max(0.0)).max(0.0));
        [g, g, g]
    });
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
    map_rgb(ctx.layer()?, |c| [1.0 - c[0], 1.0 - c[1], 1.0 - c[2]]);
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

fn threshold(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (lv, s) = (p.f("level") as f32, p.f("softness") as f32 * 0.5);
    map_rgb(ctx.layer()?, |c| {
        let l = luma(c);
        let v = if s > 0.0 {
            smoothstep(lv - s, lv + s, l)
        } else if l >= lv {
            1.0
        } else {
            0.0
        };
        [v, v, v]
    });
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
    map_rgb(ctx.layer()?, |c| c.map(|v| (v.clamp(0.0, 1.0) * n).round() / n));
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Gradient maps: sepia, duotone, tritone, gradient_map

const SPACES: [&str; 3] = ["oklab", "srgb", "linear"];

/// A color ramp tabulated over 0..1 (straight encoded RGB plus alpha).
struct Ramp {
    t: Vec<[f32; 4]>,
}

impl Ramp {
    fn new(stops: &[(f32, Color)], space: &str) -> Self {
        const N: usize = 1024;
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
        Self { t }
    }

    #[inline]
    fn get(&self, x: f32) -> [f32; 4] {
        let n = self.t.len() - 1;
        let f = x.clamp(0.0, 1.0) * n as f32;
        let i = (f as usize).min(n - 1);
        let fr = f - i as f32;
        let (a, b) = (self.t[i], self.t[i + 1]);
        std::array::from_fn(|k| a[k] + (b[k] - a[k]) * fr)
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
    util::map_px(layer, |_, _, p| {
        let (c, a) = util::unpremul(p);
        if a <= 0.0 {
            return;
        }
        let r = ramp.get(luma(c));
        let na = a * r[3];
        p[0] = r[0] * na;
        p[1] = r[1] * na;
        p[2] = r[2] * na;
        p[3] = na;
    });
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
        ParamSpec::color("dark", "#1c2340").doc("Color for black."),
        ParamSpec::color("light", "#f6d7a7").doc("Color for white."),
    ],
    run: duotone,
};

fn duotone(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let stops = [(0.0, p.color("dark")), (1.0, p.color("light"))];
    apply_ramp(ctx, Ramp::new(&stops, "oklab"))
}

/// Tritone.
pub const TRITONE: OpSpec = OpSpec {
    name: "tritone",
    family: F,
    kind: OpKind::Filter,
    doc: "Maps shadows, midtones and highlights to three colors, blending through OKLab.",
    params: &[
        ParamSpec::color("dark", "#16182c").doc("Color for black."),
        ParamSpec::color("mid", "#b0485a").doc("Color for middle gray."),
        ParamSpec::color("light", "#fbe7c0").doc("Color for white."),
    ],
    run: tritone,
};

fn tritone(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let stops = [(0.0, p.color("dark")), (0.5, p.color("mid")), (1.0, p.color("light"))];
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

fn selective_color(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let fam = SELECTIVE.iter().position(|n| *n == p.s("colors")).unwrap_or(0);
    let adj = [p.f("cyan") as f32, p.f("magenta") as f32, p.f("yellow") as f32];
    let k = p.f("black") as f32;
    let rel = p.b("relative");
    util::map_rgb_smooth(ctx.layer()?, |c| {
        let max = c[0].max(c[1]).max(c[2]);
        let min = c[0].min(c[1]).min(c[2]);
        let w = match fam {
            0..=5 => {
                // Saturation-scaled share of this hue family.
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
    });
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

/// OKLab stats of a layer, alpha weighted, on a sparse deterministic grid of samples.
fn layer_stats(l: &doodla_core::Layer) -> Option<Stats> {
    let step = ((l.width * l.height) as f64 / 250_000.0).sqrt().max(1.0) as usize;
    let ys: Vec<usize> = (0..l.height).step_by(step).collect();
    let rows = doodla_core::par::map(ys.len(), |k| {
        let y = ys[k];
        let mut v = Vec::new();
        for x in (0..l.width).step_by(step) {
            let (c, a) = util::unpremul(&l.data[(y * l.width + x) * 4..]);
            if a > 0.0 {
                let o = to_lab(c);
                v.push(([o.l as f64, o.a as f64, o.b as f64], a as f64));
            }
        }
        v
    });
    stats_of(rows.into_iter().flatten())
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
    doc: "Moves this layer's colors toward a reference image's or a palette's: the mean, spread and correlation of color in OKLab are carried over with the smallest overall change.",
    params: &[
        ParamSpec::layer("reference").doc("An image whose color to take."),
        ParamSpec::new("palette", ParamKind::Any, ANY_NONE)
            .doc("A list of colors whose mix to take, when there is no reference image."),
        ParamSpec::bool("lightness", true).doc("Also match lightness and contrast; False matches color only."),
    ],
    run: match_color,
};

fn match_color(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let target = if let Some(r) = p.layer("reference") {
        layer_stats(r)
    } else {
        let pal = util::colors("match_color", "palette", p.get("palette"))?;
        if pal.is_empty() {
            return Err(Error::value("match_color: give a reference image or a palette"));
        }
        stats_of(pal.iter().map(|c| {
            let o = c.to_oklab();
            ([o.l as f64, o.a as f64, o.b as f64], c.a.max(1e-3) as f64)
        }))
    };
    let keep_l = !p.b("lightness");
    let layer = ctx.layer()?;
    let (Some(src), Some(dst)) = (layer_stats(layer), target) else { return Ok(Value::None) };
    let (mut sc, mut dc) = (src.cov, dst.cov);
    if keep_l {
        // Match only the chroma plane; lightness stays put.
        for i in 0..3 {
            sc[0][i] = if i == 0 { 1.0 } else { 0.0 };
            sc[i][0] = sc[0][i];
            dc[0][i] = sc[0][i];
            dc[i][0] = sc[0][i];
        }
    }
    let t = transfer_map(sc, dc);
    let (ms, md) = (src.mean, dst.mean);
    let t32 = t.map(|r| r.map(|v| v as f32));
    util::map_rgb_smooth(layer, |c| {
        let o = to_lab(c);
        let d = [o.l - ms[0] as f32, o.a - ms[1] as f32, o.b - ms[2] as f32];
        let mut n = [0.0f32; 3];
        for i in 0..3 {
            n[i] = t32[i][0] * d[0] + t32[i][1] * d[1] + t32[i][2] * d[2] + md[i] as f32;
        }
        if keep_l {
            n[0] = o.l;
        }
        from_lab_gamut(Oklab { l: n[0], a: n[1], b: n[2] })
    });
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

/// Tone curve for linear light `x`, mapping `white` to 1.
pub(crate) fn tone_curve(method: &str, white: f32) -> impl Fn(f32) -> f32 + Sync + Send + use<> {
    let m = method.to_string();
    // filmic: a Hill function x^n / (x^n + k^n) scaled so `white` maps to 1, with k
    // solved so middle gray (0.18) maps to itself.
    let n = 1.35f32;
    let hill = move |x: f32, k: f32| {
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
    let norm = 1.0 / hill(white, k);
    let w2 = white * white;
    move |x: f32| match m.as_str() {
        "clip" => x.min(1.0),
        "soft" => x * (1.0 + x / w2) / (1.0 + x),
        _ => (hill(x, k) * norm).min(1.0),
    }
}

fn tone_map(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let k = 2f32.powf(p.f("stops") as f32);
    let curve = tone_curve(p.s("method"), p.f("white") as f32);
    // Tabulate the curve on a log axis so very bright values stay exact.
    const N: usize = 2048;
    let (lmin, lmax) = (-14f32, 12f32);
    let table: Vec<f32> = (0..=N).map(|i| curve(2f32.powf(lmin + (lmax - lmin) * i as f32 / N as f32))).collect();
    let tab = |x: f32| -> f32 {
        if x <= 0.0 {
            return 0.0;
        }
        let f = ((x.log2() - lmin) / (lmax - lmin) * N as f32).clamp(0.0, N as f32 - 1e-3);
        let i = f as usize;
        table[i] + (table[i + 1] - table[i]) * (f - i as f32)
    };
    let layer = ctx.layer()?;
    map_rgb(layer, |c| {
        let lin = c.map(|v| srgb_to_linear_fast(v).max(0.0) * k);
        let y = LUMA[0] * lin[0] + LUMA[1] * lin[1] + LUMA[2] * lin[2];
        if y <= 0.0 {
            return [0.0; 3];
        }
        let ty = tab(y);
        let r = ty / y;
        let mut o = lin.map(|v| v * r);
        // A channel pushed past 1 means the hue cannot be kept at this brightness:
        // desaturate toward the target luminance instead of clipping.
        let mx = o[0].max(o[1]).max(o[2]);
        if mx > 1.0 {
            let t = ((1.0 - ty) / (mx - ty)).clamp(0.0, 1.0);
            o = o.map(|v| ty + (v - ty) * t);
        }
        o.map(|v| linear_to_srgb(v.clamp(0.0, 1.0)))
    });
    Ok(Value::None)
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
        // T S T^T == D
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
}
