//! Geological stone marble: metamorphic carbonate slabs with irregular
//! tectonic-folded mineral strata, granular dolomite halos, acute-angle
//! branching lightning fissures, sheared multi-scale breccia, band-limited
//! micro-crystalline calcite grain, and polished or honed finishes.

use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{mix64, unit_f32};
use doodla_core::{Color, Layer, Rect, Result, par};

/// Built-in geological marble varieties.
pub const VARIETIES: &[&str] = &["carrara", "calacatta", "calacatta_gold", "nero_marquina", "verde_alpi", "emperador"];

/// Surface finishes for stone marble slabs.
pub const FINISHES: &[&str] = &["polished", "honed"];

/// Default illumination angle: upper left (matches `paper`).
const LIGHT_ANGLE: f64 = 3.0 * std::f64::consts::FRAC_PI_4 + std::f64::consts::FRAC_PI_2;

/// Largest angle accepted in radians.
const ANGLE_LIMIT: f64 = 1e4;

/// `marble_stone`: renders a realistic geological stone marble slab onto the layer.
pub const MARBLE_STONE: OpSpec = OpSpec {
    name: "marble_stone",
    family: "marble",
    kind: OpKind::Material,
    doc: "Lays a geological stone marble slab onto the layer: metamorphic carbonate rock with sweeping mineral \
          strata, smoky dolomite halos, branching tectonic fissures, crystalline grain, and a polished or honed \
          finish (distinct from `marble()`, which models Ebru paper marbling). Varieties: carrara, calacatta, \
          calacatta_gold, nero_marquina, verde_alpi, and emperador.",
    params: &[
        ParamSpec::choice("variety", VARIETIES, "calacatta_gold").doc(
            "Stone marble variety: carrara (cool milky-white, feathery blue-gray veins), calacatta (warm alabaster, \
             dramatic slate-taupe strata), calacatta_gold (alabaster with slate-taupe and honey-gold veining), \
             nero_marquina (jet-black with crisp white/silver lightning fissures), verde_alpi (deep serpentine green \
             with white/pale-jade brecciated veins), or emperador (warm dark espresso with cream/amber web veining).",
        ),
        ParamSpec::choice("finish", FINISHES, "polished").doc(
            "Surface finish: 'polished' for glassy countertop sheen modulated by fissure micro-relief, \
             or 'honed' for matte architectural stone.",
        ),
        ParamSpec::new("base", ParamKind::Color, DefaultValue::None)
            .doc("Optional override for the stone matrix color; defaults to the variety's natural stone tone."),
        ParamSpec::new("vein", ParamKind::Color, DefaultValue::None)
            .doc("Optional override for the primary mineral vein color; defaults to the variety's natural veining."),
        ParamSpec::new("accent", ParamKind::Color, DefaultValue::None).doc(
            "Optional override for secondary mineral accent veining (such as honey-gold, pale jade or amber).",
        ),
        ParamSpec::float("scale", 1.0)
            .range(0.1, 20.0)
            .sweep(0.4, 2.5)
            .doc("Geological feature scale relative to a natural slab; larger values widen veins and open areas."),
        ParamSpec::angle("angle", 0.0)
            .optional()
            .range(-ANGLE_LIMIT, ANGLE_LIMIT)
            .sweep(0.0, std::f64::consts::PI)
            .doc("Strata direction; defaults to the variety's natural diagonal dip."),
        ParamSpec::float("vein_density", 1.0)
            .range(0.0, 3.0)
            .sweep(0.2, 2.2)
            .doc("Amount and coverage of mineral veining; 0 gives pure cloudy stone, 1 is natural, higher is heavily veined."),
        ParamSpec::float("vein_contrast", 1.0)
            .range(0.0, 2.5)
            .sweep(0.3, 2.0)
            .doc("Strength and boldness of veins and smoky halos relative to the stone matrix."),
        ParamSpec::float("grain", 1.0)
            .range(0.0, 3.0)
            .sweep(0.0, 2.0)
            .doc("Strength of micro-crystalline calcite grain and subtle mineral mottling."),
        ParamSpec::float("light_strength", 0.55)
            .range(0.0, 2.0)
            .sweep(0.0, 1.5)
            .doc("Strength of polished surface sheen or honed micro-relief shading; 0 gives flat unlit stone."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE)
            .range(-ANGLE_LIMIT, ANGLE_LIMIT)
            .sweep(0.0, std::f64::consts::TAU)
            .doc("Direction light arrives from; defaults to upper left."),
        ParamSpec::bool("tile", false).doc("Make the stone slab repeat seamlessly across the document."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: marble_stone_op,
};

/// Options passed to the stone marble renderer.
#[derive(Clone, Copy, Debug)]
struct Opts {
    variety: &'static str,
    polished: bool,
    base: Option<Color>,
    vein: Option<Color>,
    accent: Option<Color>,
    scale: f64,
    angle: Option<f64>,
    vein_density: f32,
    vein_contrast: f32,
    grain: f32,
    light: f32,
    light_angle: f64,
    tile: bool,
    seed: u64,
}

fn marble_stone_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let variety = match p.s("variety") {
        "carrara" => "carrara",
        "calacatta" => "calacatta",
        "calacatta_gold" => "calacatta_gold",
        "nero_marquina" => "nero_marquina",
        "verde_alpi" => "verde_alpi",
        "emperador" => "emperador",
        _ => "calacatta_gold",
    };
    let opts = Opts {
        variety,
        polished: p.s("finish") != "honed",
        base: p.is_set("base").then(|| p.color("base")),
        vein: p.is_set("vein").then(|| p.color("vein")),
        accent: p.is_set("accent").then(|| p.color("accent")),
        scale: p.f("scale"),
        angle: p.is_set("angle").then(|| p.angle("angle")),
        vein_density: p.f("vein_density") as f32,
        vein_contrast: p.f("vein_contrast") as f32,
        grain: p.f("grain") as f32,
        light: p.f("light_strength") as f32,
        light_angle: p.angle("light_angle"),
        tile: p.b("tile"),
        seed: p.seed("seed"),
    };
    let canvas = if ctx.canvas.w > 0.0 && ctx.canvas.h > 0.0 { Some(ctx.canvas) } else { None };
    let inch = ctx.inch;
    let layer = ctx.layer()?;
    let doc = canvas.unwrap_or_else(|| layer.extent());
    let n_px = layer.width.saturating_mul(layer.height);
    doodla_core::op::check_alloc(
        "marble_stone",
        "stone sample buffer",
        n_px,
        std::mem::size_of::<Sample>(),
        doodla_core::op::MAX_BYTES,
    )?;
    render_stone(layer, doc, inch, &opts);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Geological variety profiles

#[derive(Clone, Copy, Debug)]
struct Profile {
    base_light: [f32; 3],
    base_mid: [f32; 3],
    base_shadow: [f32; 3],
    halo: [f32; 3],
    vein_body: [f32; 3],
    vein_core: [f32; 3],
    accent: [f32; 3],
    hairline: [f32; 3],
    default_angle: f64,
    /// Primary strata beds per macro unit (4 inches at scale=1).
    bed_freq: f64,
    /// Acute-angle branching tributary beds per macro unit.
    branch_freq: f64,
    /// Crossing fine hairline fissure beds per macro unit.
    hair_freq: f64,
    /// Branching angles (radians) relative to primary strata.
    branch_angle: f64,
    hair_angle: f64,
    /// Tectonic fold & brittle jaggedness amplitudes (in bed units).
    bend_macro: f64,
    bend_mid: f64,
    bend_jag: f64,
    /// Fraction of beds carrying a vein (with balanced cadence so no slab renders blank).
    bed_fill: f32,
    /// Smoky translucent dolomite halo width (in bed units) and opacity.
    halo_width: f32,
    halo_strength: f32,
    /// Primary vein width (in bed units), edge softness, and opacity.
    vein_width: f32,
    vein_soft: f32,
    vein_strength: f32,
    /// Branching tributary vein width & opacity.
    branch_width: f32,
    branch_strength: f32,
    /// Fine crossing hairline fissure width & opacity.
    hair_width: f32,
    hair_strength: f32,
    /// Secondary mineral accent strength (gold in calacatta_gold, pale jade in verde_alpi, amber in emperador).
    accent_strength: f32,
    /// Sheared breccia stone clasts & web network (used for verde_alpi and emperador only).
    breccia_weight: f32,
    breccia_freq: f64,
    breccia_aniso: f64,
    breccia_warp: f64,
    breccia_vein: f32,
    breccia_vein_w: f32,
    /// Subsurface cloudy dolomite depth in the stone matrix.
    cloud_strength: f32,
    /// Micro-crystalline calcite grain amplitude in albedo.
    grain_amp: f32,
    /// Micro-recess relief along fissures.
    fissure_depth: f32,
    /// Linear-light specular sheen scaling when polished.
    spec_strength: f32,
    /// Matte surface scatter veil when honed.
    matte_veil: f32,
    dark_stone: bool,
}

#[inline]
fn hex_lin(hex: u32) -> [f32; 3] {
    let r = ((hex >> 16) & 0xff) as f32 / 255.0;
    let g = ((hex >> 8) & 0xff) as f32 / 255.0;
    let b = (hex & 0xff) as f32 / 255.0;
    [srgb_to_linear_fast(r), srgb_to_linear_fast(g), srgb_to_linear_fast(b)]
}

#[inline]
fn color_lin(c: Color) -> [f32; 3] {
    [srgb_to_linear_fast(c.r), srgb_to_linear_fast(c.g), srgb_to_linear_fast(c.b)]
}

#[inline]
fn mix3(a: [f32; 3], b: [f32; 3], t: f32) -> [f32; 3] {
    let t = t.clamp(0.0, 1.0);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t, a[2] + (b[2] - a[2]) * t]
}

#[inline]
fn scale3(a: [f32; 3], k: f32) -> [f32; 3] {
    [a[0] * k, a[1] * k, a[2] * k]
}

#[inline]
fn luma(c: [f32; 3]) -> f32 {
    0.2126 * c[0] + 0.7152 * c[1] + 0.0722 * c[2]
}

fn profile_for(opts: &Opts) -> Profile {
    let deg = std::f64::consts::PI / 180.0;
    let mut p = match opts.variety {
        // Bianco Carrara: cool milky-white dolomite with soft feathery blue-gray veins
        "carrara" => Profile {
            base_light: hex_lin(0xf3f5f7),
            base_mid: hex_lin(0xe8ecf1),
            base_shadow: hex_lin(0xd3dae3),
            halo: hex_lin(0xb8c1ce),
            vein_body: hex_lin(0x8e98a6),
            vein_core: hex_lin(0x6d7786),
            accent: hex_lin(0xa3acb9),
            hairline: hex_lin(0x848e9d),
            default_angle: -27.0 * deg,
            bed_freq: 2.30,
            branch_freq: 2.10,
            hair_freq: 3.40,
            branch_angle: 20.0 * deg,
            hair_angle: -24.0 * deg,
            bend_macro: 0.78,
            bend_mid: 0.30,
            bend_jag: 0.11,
            bed_fill: 0.78,
            halo_width: 0.36,
            halo_strength: 0.64,
            vein_width: 0.095,
            vein_soft: 0.80,
            vein_strength: 0.56,
            branch_width: 0.052,
            branch_strength: 0.44,
            hair_width: 0.015,
            hair_strength: 0.36,
            accent_strength: 0.14,
            breccia_weight: 0.0,
            breccia_freq: 2.0,
            breccia_aniso: 1.0,
            breccia_warp: 0.4,
            breccia_vein: 0.0,
            breccia_vein_w: 0.02,
            cloud_strength: 0.76,
            grain_amp: 0.022,
            fissure_depth: 0.05,
            spec_strength: 0.90,
            matte_veil: 0.070,
            dark_stone: false,
        },
        // Calacatta: warm bright alabaster with dramatic sweeping diagonal slate-taupe strata
        // veins, wide smoky dolomite halos, and crisp branching tributaries
        "calacatta" => Profile {
            base_light: hex_lin(0xfaf8f4),
            base_mid: hex_lin(0xf3f0ea),
            base_shadow: hex_lin(0xe5e0d7),
            halo: hex_lin(0xc4beb5),
            vein_body: hex_lin(0x6c6862),
            vein_core: hex_lin(0x45423e),
            accent: hex_lin(0x968f85),
            hairline: hex_lin(0x635f5a),
            default_angle: -34.0 * deg,
            bed_freq: 1.65,
            branch_freq: 1.75,
            hair_freq: 3.10,
            branch_angle: 24.0 * deg,
            hair_angle: -28.0 * deg,
            bend_macro: 0.74,
            bend_mid: 0.30,
            bend_jag: 0.14,
            bed_fill: 0.66,
            halo_width: 0.30,
            halo_strength: 0.72,
            vein_width: 0.098,
            vein_soft: 0.48,
            vein_strength: 0.90,
            branch_width: 0.038,
            branch_strength: 0.62,
            hair_width: 0.014,
            hair_strength: 0.50,
            accent_strength: 0.22,
            breccia_weight: 0.0,
            breccia_freq: 2.0,
            breccia_aniso: 1.0,
            breccia_warp: 0.4,
            breccia_vein: 0.0,
            breccia_vein_w: 0.02,
            cloud_strength: 0.44,
            grain_amp: 0.019,
            fissure_depth: 0.075,
            spec_strength: 0.95,
            matte_veil: 0.068,
            dark_stone: false,
        },
        // Nero Marquina: deep jet-black obsidian stone cut by dramatic, crisp white/silver
        // lightning calcite fissures that fork cleanly across the slab
        "nero_marquina" => Profile {
            base_light: hex_lin(0x1b1d22),
            base_mid: hex_lin(0x0f1114),
            base_shadow: hex_lin(0x07080a),
            halo: hex_lin(0x282b32),
            vein_body: hex_lin(0xededeb),
            vein_core: hex_lin(0xfcfcfa),
            accent: hex_lin(0x9ca2ac),
            hairline: hex_lin(0xd5d8dd),
            default_angle: -36.0 * deg,
            bed_freq: 1.75,
            branch_freq: 2.00,
            hair_freq: 3.30,
            branch_angle: 26.0 * deg,
            hair_angle: -22.0 * deg,
            bend_macro: 0.62,
            bend_mid: 0.32,
            bend_jag: 0.22,
            bed_fill: 0.64,
            halo_width: 0.11,
            halo_strength: 0.28,
            vein_width: 0.036,
            vein_soft: 0.15,
            vein_strength: 0.96,
            branch_width: 0.020,
            branch_strength: 0.84,
            hair_width: 0.011,
            hair_strength: 0.72,
            accent_strength: 0.34,
            breccia_weight: 0.0,
            breccia_freq: 2.0,
            breccia_aniso: 1.0,
            breccia_warp: 0.4,
            breccia_vein: 0.0,
            breccia_vein_w: 0.02,
            cloud_strength: 0.48,
            grain_amp: 0.018,
            fissure_depth: 0.11,
            spec_strength: 1.15,
            matte_veil: 0.10,
            dark_stone: true,
        },
        // Verde Alpi: deep serpentine forest green with bright white & pale-jade brecciated veins
        "verde_alpi" => Profile {
            base_light: hex_lin(0x2c5c42),
            base_mid: hex_lin(0x133322),
            base_shadow: hex_lin(0x07170f),
            halo: hex_lin(0x3b7154),
            vein_body: hex_lin(0xecf3ed),
            vein_core: hex_lin(0xf8fbf8),
            accent: hex_lin(0x88bc9d),
            hairline: hex_lin(0xd4e6da),
            default_angle: -26.0 * deg,
            bed_freq: 1.95,
            branch_freq: 2.15,
            hair_freq: 3.80,
            branch_angle: 32.0 * deg,
            hair_angle: -34.0 * deg,
            bend_macro: 0.68,
            bend_mid: 0.34,
            bend_jag: 0.19,
            bed_fill: 0.72,
            halo_width: 0.22,
            halo_strength: 0.56,
            vein_width: 0.044,
            vein_soft: 0.26,
            vein_strength: 0.86,
            branch_width: 0.026,
            branch_strength: 0.74,
            hair_width: 0.014,
            hair_strength: 0.66,
            accent_strength: 0.86,
            breccia_weight: 0.82,
            breccia_freq: 2.1,
            breccia_aniso: 0.48,
            breccia_warp: 0.62,
            breccia_vein: 0.62,
            breccia_vein_w: 0.028,
            cloud_strength: 0.50,
            grain_amp: 0.024,
            fissure_depth: 0.10,
            spec_strength: 1.05,
            matte_veil: 0.085,
            dark_stone: true,
        },
        // Dark Emperador: rich warm dark espresso stone with fine cream & amber web veining
        "emperador" => Profile {
            base_light: hex_lin(0x573c2b),
            base_mid: hex_lin(0x322016),
            base_shadow: hex_lin(0x1b100b),
            halo: hex_lin(0x6d4d38),
            vein_body: hex_lin(0xe8d6bc),
            vein_core: hex_lin(0xf6eddd),
            accent: hex_lin(0xc79255),
            hairline: hex_lin(0xdbc4a2),
            default_angle: -22.0 * deg,
            bed_freq: 2.20,
            branch_freq: 2.55,
            hair_freq: 4.60,
            branch_angle: 34.0 * deg,
            hair_angle: -36.0 * deg,
            bend_macro: 0.62,
            bend_mid: 0.32,
            bend_jag: 0.18,
            bed_fill: 0.70,
            halo_width: 0.22,
            halo_strength: 0.54,
            vein_width: 0.032,
            vein_soft: 0.34,
            vein_strength: 0.64,
            branch_width: 0.020,
            branch_strength: 0.58,
            hair_width: 0.013,
            hair_strength: 0.76,
            accent_strength: 0.84,
            breccia_weight: 0.74,
            breccia_freq: 3.0,
            breccia_aniso: 0.55,
            breccia_warp: 0.64,
            breccia_vein: 0.54,
            breccia_vein_w: 0.022,
            cloud_strength: 0.56,
            grain_amp: 0.036,
            fissure_depth: 0.09,
            spec_strength: 1.02,
            matte_veil: 0.080,
            dark_stone: true,
        },
        // Calacatta Gold (default): warm luminous alabaster with dramatic sweeping slate-taupe strata,
        // smoky dolomite halos, and rich warm honey-gold mineral veining
        _ => Profile {
            base_light: hex_lin(0xfaf7f0),
            base_mid: hex_lin(0xf3eee4),
            base_shadow: hex_lin(0xe5ded1),
            halo: hex_lin(0xc9c2b5),
            vein_body: hex_lin(0x6f6a63),
            vein_core: hex_lin(0x4a4641),
            accent: hex_lin(0xc99138),
            hairline: hex_lin(0x987847),
            default_angle: -33.0 * deg,
            bed_freq: 1.72,
            branch_freq: 1.85,
            hair_freq: 3.10,
            branch_angle: 24.0 * deg,
            hair_angle: -27.0 * deg,
            bend_macro: 0.74,
            bend_mid: 0.30,
            bend_jag: 0.14,
            bed_fill: 0.70,
            halo_width: 0.30,
            halo_strength: 0.70,
            vein_width: 0.092,
            vein_soft: 0.46,
            vein_strength: 0.86,
            branch_width: 0.036,
            branch_strength: 0.62,
            hair_width: 0.014,
            hair_strength: 0.52,
            accent_strength: 0.88,
            breccia_weight: 0.0,
            breccia_freq: 2.0,
            breccia_aniso: 1.0,
            breccia_warp: 0.4,
            breccia_vein: 0.0,
            breccia_vein_w: 0.02,
            cloud_strength: 0.46,
            grain_amp: 0.020,
            fissure_depth: 0.075,
            spec_strength: 0.95,
            matte_veil: 0.068,
            dark_stone: false,
        },
    };

    if let Some(c) = opts.base {
        let m = color_lin(c);
        p.base_mid = m;
        p.base_light = mix3(m, [1.0, 1.0, 1.0], 0.16);
        p.base_shadow = scale3(m, 0.72);
        p.dark_stone = luma(m) < 0.18;
        p.halo = mix3(p.base_mid, p.vein_body, 0.34);
    }
    if let Some(c) = opts.vein {
        let v = color_lin(c);
        p.vein_body = v;
        p.vein_core = if luma(v) > luma(p.base_mid) { mix3(v, [1.0, 1.0, 1.0], 0.25) } else { scale3(v, 0.65) };
        p.hairline = mix3(v, p.base_mid, 0.18);
        p.halo = mix3(p.base_mid, v, 0.34);
    }
    if let Some(c) = opts.accent {
        p.accent = color_lin(c);
        if p.accent_strength < 0.64 {
            p.accent_strength = 0.64;
        }
    }
    p
}

// ---------------------------------------------------------------------------
// Coordinate space, periodic lattice basis, and noise primitives

#[inline]
fn sub_seed(seed: u64, stream: u64) -> u64 {
    mix64(seed ^ mix64(stream.wrapping_mul(0x2545_f491_4f6c_dd1d)))
}

#[inline]
fn smoothstep(edge0: f32, edge1: f32, x: f32) -> f32 {
    if (edge1 - edge0).abs() < 1e-12 {
        return if x < edge0 { 0.0 } else { 1.0 };
    }
    let t = ((x - edge0) / (edge1 - edge0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Picks a small integer wave vector `(nx, ny)` whose physical direction `(nx/tw, ny/th)`
/// best matches `angle`, ensuring exact periodicity on `[0, tw] x [0, th]`.
fn tile_wave_vec(tw: f64, th: f64, angle: f64, forbid: Option<[i64; 2]>) -> [i64; 2] {
    let tx = angle.cos();
    let ty = angle.sin();
    let mut best = [1i64, 0];
    let mut best_score = f64::NEG_INFINITY;
    for ny in -3i64..=3 {
        for nx in -3i64..=3 {
            if nx == 0 && ny == 0 {
                continue;
            }
            if let Some([fx, fy]) = forbid
                && nx * fy - ny * fx == 0
            {
                continue;
            }
            let vx = nx as f64 / tw;
            let vy = ny as f64 / th;
            let len = vx.hypot(vy);
            let dot = (vx * tx + vy * ty) / len;
            let penalty = 0.018 * ((nx * nx + ny * ny) as f64).sqrt();
            let score = dot - penalty;
            if score > best_score {
                best_score = score;
                best = [nx, ny];
            }
        }
    }
    best
}

#[derive(Clone, Copy)]
struct Space {
    in_per_px: f64,
    ppi: f64,
    ox: f64,
    oy: f64,
    doc_ox: f64,
    doc_oy: f64,
    doc_w: f64,
    doc_h: f64,
    macro_in: f64,
    inv_macro: f64,
    tile: bool,
    // Free-space rotation cosines/sines for primary, branching, and hairline frames
    ca: f64,
    sa: f64,
    cb: f64,
    sb: f64,
    ch: f64,
    sh: f64,
    // Tiled integer wave vectors
    tile_u: [i64; 2],
    tile_v: [i64; 2],
    tile_vb: [i64; 2],
    tile_vh: [i64; 2],
    tile_u_cpi: f64,
    tile_v_cpi: f64,
    tile_vb_cpi: f64,
    tile_vh_cpi: f64,
}

impl Space {
    #[allow(clippy::too_many_arguments)]
    fn new(
        layer: &Layer,
        doc: Rect,
        inch: f64,
        scale: f64,
        angle: f64,
        branch_angle: f64,
        hair_angle: f64,
        tile: bool,
    ) -> Self {
        let ppi = layer.density * inch;
        let ox = layer.origin.0 / inch;
        let oy = layer.origin.1 / inch;
        let doc_ox = doc.x / inch;
        let doc_oy = doc.y / inch;
        let doc_w = (doc.w / inch).max(1e-6);
        let doc_h = (doc.h / inch).max(1e-6);
        let macro_in = (4.0 * scale).max(1e-4);

        let ab = angle + branch_angle;
        let ah = angle + hair_angle;
        let (tile_u, tile_v, tile_vb, tile_vh) = if tile {
            let tu = tile_wave_vec(doc_w, doc_h, angle, None);
            let tv = tile_wave_vec(doc_w, doc_h, angle + std::f64::consts::FRAC_PI_2, Some(tu));
            let tvb = tile_wave_vec(doc_w, doc_h, ab + std::f64::consts::FRAC_PI_2, None);
            let tvh = tile_wave_vec(doc_w, doc_h, ah + std::f64::consts::FRAC_PI_2, None);
            (tu, tv, tvb, tvh)
        } else {
            ([1, 0], [0, 1], [0, 1], [0, 1])
        };
        let cpi = |v: [i64; 2]| (v[0] as f64 / doc_w).hypot(v[1] as f64 / doc_h).max(1e-6);
        Self {
            in_per_px: 1.0 / ppi,
            ppi,
            ox,
            oy,
            doc_ox,
            doc_oy,
            doc_w,
            doc_h,
            macro_in,
            inv_macro: 1.0 / macro_in,
            tile,
            ca: angle.cos(),
            sa: angle.sin(),
            cb: ab.cos(),
            sb: ab.sin(),
            ch: ah.cos(),
            sh: ah.sin(),
            tile_u,
            tile_v,
            tile_vb,
            tile_vh,
            tile_u_cpi: cpi(tile_u),
            tile_v_cpi: cpi(tile_v),
            tile_vb_cpi: cpi(tile_vb),
            tile_vh_cpi: cpi(tile_vh),
        }
    }

    #[inline]
    fn inch_at(&self, ix: isize, iy: isize) -> (f64, f64) {
        (self.ox + (ix as f64 + 0.5) * self.in_per_px, self.oy + (iy as f64 + 0.5) * self.in_per_px)
    }

    #[inline]
    fn iso(&self, x_in: f64, y_in: f64) -> (f64, f64) {
        if self.tile { ((x_in - self.doc_ox) / self.doc_w, (y_in - self.doc_oy) / self.doc_h) } else { (x_in, y_in) }
    }

    /// Returns `(u_along, v_primary, v_branch, v_hair)`.
    #[inline]
    fn strata_coords(&self, x_in: f64, y_in: f64) -> (f64, f64, f64, f64) {
        if self.tile {
            let sx = (x_in - self.doc_ox) / self.doc_w;
            let sy = (y_in - self.doc_oy) / self.doc_h;
            (
                sx * self.tile_u[0] as f64 + sy * self.tile_u[1] as f64,
                sx * self.tile_v[0] as f64 + sy * self.tile_v[1] as f64,
                sx * self.tile_vb[0] as f64 + sy * self.tile_vb[1] as f64,
                sx * self.tile_vh[0] as f64 + sy * self.tile_vh[1] as f64,
            )
        } else {
            let rx = x_in * self.inv_macro;
            let ry = y_in * self.inv_macro;
            (
                rx * self.ca + ry * self.sa,
                -rx * self.sa + ry * self.ca,
                -rx * self.sb + ry * self.cb,
                -rx * self.sh + ry * self.ch,
            )
        }
    }
}

#[derive(Clone, Copy)]
struct Channel {
    noise: Noise,
    kind: NoiseKind,
    fx: f64,
    fy: f64,
    octaves: f32,
    cell_px: f64,
    gain: f32,
}

impl Channel {
    #[allow(clippy::too_many_arguments)]
    fn in_strata(
        sp: &Space,
        seed: u64,
        stream: u64,
        kind: NoiseKind,
        freq_u: f64,
        freq_v: f64,
        octaves: f32,
        gain: f32,
    ) -> Self {
        let s = sub_seed(seed, stream);
        let (fx, fy, noise, cu_in, cv_in) = if sp.tile {
            // Evaluate deformation noise in isotropic tile coordinates with period >= 2 so tiled
            // strata bend organically and never repeat identically along diagonal passes.
            let freq = 0.5 * (freq_u + freq_v);
            let px = (sp.doc_w * sp.inv_macro * freq).round().max(2.0);
            let py = (sp.doc_h * sp.inv_macro * freq).round().max(2.0);
            (px, py, Noise::tiled(s, px as i64, py as i64, 0), sp.doc_w / px, sp.doc_h / py)
        } else {
            (freq_u, freq_v, Noise::new(s), sp.macro_in / freq_u.max(1e-6), sp.macro_in / freq_v.max(1e-6))
        };
        let ax = cu_in * sp.ppi;
        let ay = cv_in * sp.ppi;
        let cell_px = (2.0 / (1.0 / (ax * ax).max(1e-12) + 1.0 / (ay * ay).max(1e-12))).sqrt();
        Self { noise, kind, fx, fy, octaves, cell_px, gain }
    }

    fn iso_in(sp: &Space, seed: u64, stream: u64, kind: NoiseKind, cell_in: f64, octaves: f32, gain: f32) -> Self {
        let s = sub_seed(seed, stream);
        let (fx, fy, noise, eff_in) = if sp.tile {
            let px = (sp.doc_w / cell_in).round().max(2.0);
            let py = (sp.doc_h / cell_in).round().max(2.0);
            (px, py, Noise::tiled(s, px as i64, py as i64, 0), ((sp.doc_w / px) * (sp.doc_h / py)).sqrt())
        } else {
            let f = 1.0 / cell_in.max(1e-6);
            (f, f, Noise::new(s), cell_in)
        };
        Self { noise, kind, fx, fy, octaves, cell_px: eff_in * sp.ppi, gain }
    }

    #[inline]
    fn sample(&self, x: f64, y: f64) -> f32 {
        self.noise.fbm2_px(self.kind, x * self.fx, y * self.fy, self.octaves, self.cell_px, self.gain)
    }

    #[inline]
    fn sample_warped(&self, x: f64, y: f64, wx_cells: f64, wy_cells: f64) -> f32 {
        self.noise.fbm2_px(
            self.kind,
            x * self.fx + wx_cells,
            y * self.fy + wy_cells,
            self.octaves,
            self.cell_px,
            self.gain,
        )
    }
}

/// Sheared, periodic-capable Worley breccia evaluator with smooth-weighted clast shading
/// (eliminates hard polygon step artifacts at any zoom!) and continuous `f2 - f1` seams.
#[derive(Clone, Copy)]
struct Breccia {
    seed: u64,
    fu: f64,
    fv: f64,
    pu: i64,
    pv: i64,
    cell_px: f64,
}

impl Breccia {
    fn in_strata(sp: &Space, seed: u64, stream: u64, freq_u: f64, freq_v: f64) -> Self {
        let s = sub_seed(seed, stream);
        let (fu, fv, pu, pv, cu_in, cv_in) = if sp.tile {
            let pu = ((freq_u * sp.inv_macro) / sp.tile_u_cpi).round().max(2.0);
            let pv = ((freq_v * sp.inv_macro) / sp.tile_v_cpi).round().max(2.0);
            (pu, pv, pu as i64, pv as i64, 1.0 / (pu * sp.tile_u_cpi), 1.0 / (pv * sp.tile_v_cpi))
        } else {
            (freq_u, freq_v, 0, 0, sp.macro_in / freq_u.max(1e-6), sp.macro_in / freq_v.max(1e-6))
        };
        let ax = cu_in * sp.ppi;
        let ay = cv_in * sp.ppi;
        let cell_px = (2.0 / (1.0 / (ax * ax).max(1e-12) + 1.0 / (ay * ay).max(1e-12))).sqrt();
        Self { seed: s, fu, fv, pu, pv, cell_px }
    }

    #[inline]
    fn wrap(i: i64, p: i64) -> i64 {
        if p <= 0 { i } else { i.rem_euclid(p) }
    }

    /// Evaluates `(edge_dist, smooth_clast_tone, smooth_clast_warmth)`.
    /// Soft-max weights (`exp(-18 * d)`) blend clast tones smoothly across borders so no
    /// aliased polygon edge ever shows through even at 400+ px/in macro zoom.
    #[inline]
    fn sample(&self, u: f64, v: f64, wu_cells: f64, wv_cells: f64) -> (f32, f32, f32) {
        let x = u * self.fu + wu_cells;
        let y = v * self.fv + wv_cells;
        let xi = x.floor();
        let yi = y.floor();
        let fx = (x - xi) as f32;
        let fy = (y - yi) as f32;
        let i = xi as i64;
        let j = yi as i64;

        let mut d0 = f32::MAX;
        let mut d1 = f32::MAX;
        let mut w_sum = 0.0f32;
        let mut t_sum = 0.0f32;
        let mut m_sum = 0.0f32;

        const KX: u64 = 0x9e37_79b9_7f4a_7c15;
        const KY: u64 = 0xd6e8_feb8_6659_fd93;

        for dj in -1i64..=1 {
            let wj = Self::wrap(j + dj, self.pv);
            let ym = (wj as u64).wrapping_mul(KY);
            let dy_base = dj as f32 - fy;
            for di in -1i64..=1 {
                let wi = Self::wrap(i + di, self.pu);
                let h = mix64(self.seed ^ (wi as u64).wrapping_mul(KX) ^ ym);
                let jx = 0.14 + 0.72 * unit_f32(h);
                let jy = 0.14 + 0.72 * unit_f32(h.rotate_left(23));
                let dx = di as f32 - fx + jx;
                let dy = dy_base + jy;
                let d2 = dx * dx + dy * dy;
                if d2 < d0 {
                    d1 = d0;
                    d0 = d2;
                } else if d2 < d1 {
                    d1 = d2;
                }
                let wt = (-16.0 * d2).exp();
                w_sum += wt;
                t_sum += wt * unit_f32(mix64(h ^ 0xa076_1d64_78bd_642f));
                m_sum += wt * unit_f32(mix64(h.rotate_left(31) ^ 0xe703_7ed1_a0b4_28db));
            }
        }
        let edge = (d1.sqrt() - d0.sqrt()).max(0.0);
        let inv = if w_sum > 1e-12 { 1.0 / w_sum } else { 0.0 };
        (edge, t_sum * inv, m_sum * inv)
    }
}

/// Energy-conserving anti-aliased ridge around `d == 0`.
#[inline]
fn aa_ridge(d: f32, width: f32, softness: f32, px_step: f32) -> f32 {
    if width <= 1e-6 {
        return 0.0;
    }
    let eff_w = width.max(px_step * 0.95);
    let energy = (width / eff_w).min(1.0);
    let aa = (eff_w * softness).max(px_step * 0.90);
    let inner = (eff_w - aa).max(0.0);
    let outer = eff_w + aa;
    (1.0 - smoothstep(inner, outer, d)) * energy
}

#[inline]
fn detail_share(cell_px: f64, soft: f32) -> f32 {
    if cell_px >= 128.0 {
        return 1.0;
    }
    if cell_px <= 0.0 {
        return 0.0;
    }
    let p = cell_px as f32;
    let g = (-soft / (2.0 * p * p)).exp();
    ((g - 0.02) * (1.0 / 0.98)).max(0.0)
}

// ---------------------------------------------------------------------------
// Irregular sedimentary bed stack with balanced geological cadence

/// Evaluates an irregular sedimentary bed stack along warped strata coordinate `s`.
/// Uses a balanced quasi-random occupancy cadence so every seed and every tile
/// gets sweeping primary veins separated by open stone expanses (never a blank slab).
/// Returns `(halo, primary_vein, core, accent_vein)`.
#[inline]
#[allow(clippy::too_many_arguments)]
fn eval_beds(
    s: f64,
    u_pinch: f32,
    w_asym: f32,
    jag: f32,
    mineral: f32,
    bed_seed: u64,
    n_beds_wrap: i64,
    fill_prob: f32,
    halo_w: f32,
    vein_w: f32,
    vein_soft: f32,
    px_step: f32,
    braid_enable: bool,
) -> (f32, f32, f32, f32) {
    let k0 = s.floor() as i64;
    let mut halo = 0.0f32;
    let mut primary = 0.0f32;
    let mut core = 0.0f32;
    let mut accent = 0.0f32;

    for dk in -1i64..=1 {
        let k = k0 + dk;
        let kw = if n_beds_wrap > 0 { k.rem_euclid(n_beds_wrap) } else { k };
        let h = mix64(bed_seed ^ (kw as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15));

        // Balanced cadence: guarantee at least every 2nd bed has a strong chance to be active
        // while keeping spacing and thickness irregular and organic.
        let r_pres = unit_f32(h);
        let anchor = kw.rem_euclid(2) == 0;
        let active = if anchor { r_pres <= (fill_prob * 1.25).min(0.96) } else { r_pres <= fill_prob * 0.78 };
        if !active {
            continue;
        }

        let pos = 0.14 + 0.72 * unit_f32(h.rotate_left(13)) as f64;
        let r_thick = unit_f32(h.rotate_left(27));
        let r_gold = unit_f32(h.rotate_left(41));
        let r_phase = unit_f32(h.rotate_left(53));

        // Organic pinching & swelling along the vein's path (`u_pinch`) + granular mineral breakup
        let pinch_wave = (u_pinch * 0.85 + (r_phase - 0.5) * 0.65).clamp(-1.0, 1.0) * 0.5 + 0.5;
        let min_mod = (0.78 + 0.44 * (mineral * 0.5 + 0.5)).clamp(0.45, 1.25);
        let bed_strength = (0.48 + 0.52 * r_thick) * (0.24 + 0.86 * pinch_wave) * min_mod;
        let width_mul = (0.38 + 1.12 * r_thick * r_thick) * (0.40 + 0.85 * pinch_wave);

        // Micro-jagged edge perturbation driven by high-octave rock/mineral texture
        let rel = (s - (k as f64 + pos)) as f32;
        let d = (rel + mineral * vein_w * 0.22).abs();

        // Granular asymmetric smoky dolomite halo
        let asym_off = w_asym * halo_w * 0.46;
        let d_h = (rel + asym_off + mineral * halo_w * 0.18).abs();
        let hw = (halo_w * (0.72 + 0.55 * r_thick) * (0.65 + 0.45 * pinch_wave)).max(px_step * 2.0);
        let h_val = (-(d_h * d_h) / (hw * hw)).exp() * bed_strength * (0.76 + 0.24 * (mineral * 0.5 + 0.5));
        halo = halo.max(h_val);

        // Primary vein ribbon
        let w = vein_w * width_mul;
        let v_main = aa_ridge(d, w, vein_soft, px_step) * bed_strength;
        let v_core = aa_ridge(d, w * 0.34, 0.32, px_step) * bed_strength;
        primary = primary.max(v_main);
        core = core.max(v_core);

        // Braided companion strand splitting off thick primary veins
        if braid_enable && r_thick > 0.34 {
            let sep = (0.065 + 0.095 * r_thick) * (0.60 + 0.60 * (w_asym * 0.5 + 0.5));
            let sign = if r_phase > 0.5 { 1.0 } else { -1.0 };
            let d_braid = (rel - sign * sep + jag * 0.036 + mineral * w * 0.25).abs();
            let v_braid = aa_ridge(d_braid, w * 0.44, vein_soft * 0.88, px_step) * bed_strength * 0.72;
            primary = primary.max(v_braid);
        }

        // Secondary mineral accent (honey-gold in Calacatta Gold, pale-jade in Verde Alpi):
        // concentrated along margins and fractured cores of primary vein beds (balanced so
        // tiled slabs and every seed show authentic gold/jade interplay with primary veins)
        let gold_active = anchor || r_gold > 0.28;
        if gold_active {
            let gold_w = if anchor { 0.45 + 0.55 * r_gold } else { smoothstep(0.28, 0.82, r_gold) };
            let edge_off = (w * 0.58 + 0.015) * (if r_phase > 0.5 { 1.0 } else { -1.0 });
            let d_acc = (rel + edge_off + jag * 0.030 + mineral * w * 0.22).abs();
            let a_val = aa_ridge(d_acc, w * 0.52 + 0.008, 0.48, px_step) * bed_strength * gold_w;
            let a_halo = (-(d_acc * d_acc) / ((hw * 0.54) * (hw * 0.54))).exp() * bed_strength * gold_w * 0.44;
            accent = accent.max(a_val.max(a_halo));
        }
    }

    (halo.min(1.0), primary.min(1.0), core.min(1.0), accent.min(1.0))
}

// ---------------------------------------------------------------------------
// Stone evaluator & two-pass renderer

struct StoneEval {
    sp: Space,
    prof: Profile,
    vein_density: f32,
    vein_contrast: f32,
    grain: f32,
    bed_seed: u64,
    branch_seed: u64,
    hair_seed: u64,
    bed_scale: f64,
    bed_wrap: i64,
    branch_scale: f64,
    branch_wrap: i64,
    hair_scale: f64,
    hair_wrap: i64,
    // Geological deformation & mineral texture channels
    bend1: Channel,
    bend2: Channel,
    jagged: Channel,
    pinch: Channel,
    cloud: Channel,
    mineral_tex: Channel,
    grain_fine: Channel,
    // Sheared breccia (only active for brecciated varieties like verde_alpi & emperador)
    breccia_main: Breccia,
    breccia_fine: Breccia,
    bed_px: f32,
    branch_px: f32,
    hair_px: f32,
    brec1_px: f32,
    brec2_px: f32,
    grain_share: f32,
}

impl StoneEval {
    fn new(sp: Space, prof: Profile, opts: &Opts) -> Self {
        let seed = opts.seed;
        let nk = if sp.tile { NoiseKind::Gradient } else { NoiseKind::Simplex };

        let (bed_scale, bed_wrap, bed_cell_in) = if sp.tile {
            let n = ((prof.bed_freq * sp.inv_macro) / sp.tile_v_cpi).round().max(2.0);
            (n, n as i64, 1.0 / (n * sp.tile_v_cpi))
        } else {
            (prof.bed_freq, 0, sp.macro_in / prof.bed_freq.max(1e-4))
        };

        let (branch_scale, branch_wrap, branch_cell_in) = if sp.tile {
            let n = ((prof.branch_freq * sp.inv_macro) / sp.tile_vb_cpi).round().max(2.0);
            (n, n as i64, 1.0 / (n * sp.tile_vb_cpi))
        } else {
            (prof.branch_freq, 0, sp.macro_in / prof.branch_freq.max(1e-4))
        };

        let (hair_scale, hair_wrap, hair_cell_in) = if sp.tile {
            let n = ((prof.hair_freq * sp.inv_macro) / sp.tile_vh_cpi).round().max(2.0);
            (n, n as i64, 1.0 / (n * sp.tile_vh_cpi))
        } else {
            (prof.hair_freq, 0, sp.macro_in / prof.hair_freq.max(1e-4))
        };

        // Smooth macro tectonic folds + medium folds + high-octave band-limited brittle jaggedness
        let bend1 = Channel::in_strata(&sp, seed, 1, nk, 0.44, 0.36, 3.0, 0.50);
        let bend2 = Channel::in_strata(&sp, seed, 2, nk, 1.25, 1.05, 3.0, 0.54);
        // 4.5 octaves (band-limited automatically via fbm2_px!): smooth at slab view, crisp rock edges in close-ups!
        let jagged = Channel::in_strata(&sp, seed, 3, nk, 3.4, 3.2, 4.5, 0.58);
        let pinch = Channel::in_strata(&sp, seed, 4, nk, 0.72, 0.90, 2.0, 0.52);

        // Isotropic clouds, granular mineral diffusion texture, and fine crystalline calcite grain
        let cloud_in = (1.5 * opts.scale).max(0.08);
        let mineral_in = (0.16 * opts.scale.sqrt()).max(0.015);
        let grain_in = (0.018 * opts.scale.sqrt()).max(0.004);
        let cloud = Channel::iso_in(&sp, seed, 5, nk, cloud_in, 3.0, 0.55);
        let mineral_tex = Channel::iso_in(&sp, seed, 6, nk, mineral_in, 3.5, 0.56);
        let grain_fine = Channel::iso_in(&sp, seed, 7, NoiseKind::Gradient, grain_in, 2.0, 0.52);

        // Sheared multi-scale breccia in the strata frame (elongated along tectonic flow!)
        let bf = prof.breccia_freq;
        let ba = prof.breccia_aniso;
        let breccia_main = Breccia::in_strata(&sp, seed, 8, bf * ba, bf);
        let breccia_fine = Breccia::in_strata(&sp, seed, 9, bf * ba * 2.3, bf * 2.3);

        let bed_px = (1.15 / (bed_cell_in * sp.ppi).max(0.5)) as f32;
        let branch_px = (1.15 / (branch_cell_in * sp.ppi).max(0.5)) as f32;
        let hair_px = (1.15 / (hair_cell_in * sp.ppi).max(0.5)) as f32;
        let brec1_px = (1.15 / breccia_main.cell_px.max(0.5)) as f32;
        let brec2_px = (1.15 / breccia_fine.cell_px.max(0.5)) as f32;
        let grain_share = detail_share(grain_fine.cell_px, 1.34);

        Self {
            sp,
            prof,
            vein_density: opts.vein_density,
            vein_contrast: opts.vein_contrast,
            grain: opts.grain,
            bed_seed: sub_seed(seed, 101),
            branch_seed: sub_seed(seed, 102),
            hair_seed: sub_seed(seed, 103),
            bed_scale,
            bed_wrap,
            branch_scale,
            branch_wrap,
            hair_scale,
            hair_wrap,
            bend1,
            bend2,
            jagged,
            pinch,
            cloud,
            mineral_tex,
            grain_fine,
            breccia_main,
            breccia_fine,
            bed_px,
            branch_px,
            hair_px,
            brec1_px,
            brec2_px,
            grain_share,
        }
    }

    #[inline]
    fn eval(&self, x_in: f64, y_in: f64) -> ([f32; 3], f32, f32, f32) {
        let p = &self.prof;
        let (ix, iy) = self.sp.iso(x_in, y_in);
        let (u, v, vb, vh) = self.sp.strata_coords(x_in, y_in);

        // 1. Multi-scale tectonic folding + high-octave brittle jagged rock displacement
        let (wu, wv) = if self.sp.tile { (ix, iy) } else { (u, v) };
        let b1 = self.bend1.sample(wu, wv) as f64;
        let dens = self.vein_density;
        let need_warp = dens > 0.0 || p.breccia_weight > 0.0;
        let (b2, jag, pinch) = if need_warp {
            let b2 = self.bend2.sample_warped(wu, wv, b1 * 0.28, b1 * 0.34) as f64;
            let jag = self.jagged.sample_warped(wu, wv, b1 * 0.45 + b2 * 0.30, b1 * 0.50 - b2 * 0.25) as f64;
            let pinch = self.pinch.sample_warped(wu, wv, b1 * 0.35, b1 * 0.35);
            (b2, jag, pinch)
        } else {
            (0.0, 0.0, 0.0)
        };
        let mineral = self.mineral_tex.sample_warped(ix, iy, b2 * 0.35, (pinch as f64) * 0.35);

        let contrast = self.vein_contrast;
        let dens_scale = dens.min(2.5).powf(0.75);
        let fill_main = (p.bed_fill * (0.50 + 0.50 * dens_scale)).clamp(0.0, 1.0);
        let fill_branch = (p.bed_fill * 0.78 * (0.50 + 0.50 * dens_scale)).clamp(0.0, 1.0);
        let fill_hair = (0.68 * (0.50 + 0.50 * dens_scale)).clamp(0.0, 1.0);

        // 2. Primary sweeping diagonal strata
        let macro_bend = if self.sp.tile { p.bend_macro * 1.25 } else { p.bend_macro };
        let s_main = v * self.bed_scale + b1 * macro_bend + b2 * p.bend_mid + jag * p.bend_jag;
        let (halo1, prim1, core1, acc1) = if dens > 0.0 {
            eval_beds(
                s_main,
                pinch,
                b2 as f32,
                jag as f32,
                mineral,
                self.bed_seed,
                self.bed_wrap,
                fill_main,
                p.halo_width * (0.75 + 0.25 * dens_scale),
                p.vein_width * (0.65 + 0.35 * dens_scale),
                p.vein_soft,
                self.bed_px,
                true,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        // 3. Branching acute-angle tributary veins
        let s_branch =
            vb * self.branch_scale + b1 * (p.bend_macro * 0.78) + b2 * (p.bend_mid * 1.10) - jag * (p.bend_jag * 1.25);
        let (halo2, prim2, core2, acc2) = if dens > 0.0 && p.branch_strength > 0.0 {
            eval_beds(
                s_branch,
                (b1 as f32) * 0.55 + pinch * 0.45,
                -(b2 as f32),
                -(jag as f32),
                mineral,
                self.branch_seed,
                self.branch_wrap,
                fill_branch,
                p.halo_width * 0.54,
                p.branch_width * (0.65 + 0.35 * dens_scale),
                p.vein_soft * 0.72,
                self.branch_px,
                false,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        // 4. Crossing fine hairline mineral fissures (continuous fractal cracks, zero Voronoi polygons!)
        let s_hair =
            vh * self.hair_scale + b1 * (p.bend_macro * 0.65) - b2 * (p.bend_mid * 1.15) + jag * (p.bend_jag * 1.45);
        let (_, hair_raw, _, acc3) = if dens > 0.0 && p.hair_strength > 0.0 {
            eval_beds(
                s_hair,
                (b2 as f32) * 0.65 - pinch * 0.35,
                pinch,
                jag as f32,
                mineral,
                self.hair_seed,
                self.hair_wrap,
                fill_hair,
                p.halo_width * 0.25,
                p.hair_width * (0.65 + 0.35 * dens_scale),
                0.28,
                self.hair_px,
                false,
            )
        } else {
            (0.0, 0.0, 0.0, 0.0)
        };

        // Gate tributaries & hairlines smoothly so they cluster naturally near vein corridors in light stone
        let branch_gate = if p.dark_stone { 0.65 + 0.35 * halo1 } else { 0.36 + 0.64 * halo1 };
        let hair_gate = if p.dark_stone {
            0.42 + 0.58 * (halo1 + prim1).min(1.0)
        } else {
            0.22 + 0.78 * (halo1 * 0.9 + prim1 * 0.6 + halo2 * 0.5).min(1.0)
        };

        let halo = ((halo1 + halo2 * 0.45 * branch_gate) * p.halo_strength).clamp(0.0, 1.0);
        let primary = ((prim1 * p.vein_strength).max(prim2 * p.branch_strength * branch_gate)).clamp(0.0, 1.0);
        let core = ((core1 * p.vein_strength).max(core2 * p.branch_strength * 0.85 * branch_gate)).clamp(0.0, 1.0);
        let mut hairline = (hair_raw * p.hair_strength * hair_gate).clamp(0.0, 1.0);

        // 5. Sheared multi-scale breccia clasts & organic web seams (Verde Alpi & Emperador ONLY)
        let (brec_vein, brec_halo, clast_tone, clast_warm) = if p.breccia_weight > 0.0 {
            let bw = p.breccia_warp;
            let wu1 = b1 * bw * 0.55 + b2 * bw * 0.70 + jag * bw * 0.36;
            let wv1 = b1 * bw * 0.45 - b2 * bw * 0.65 - jag * bw * 0.40;
            let (e1, ct1, cw1) = self.breccia_main.sample(u, v, wu1, wv1);
            let (e2, ct2, _) = self.breccia_fine.sample(u, v, wu1 * 1.45 - jag * 0.42, wv1 * 1.45 + jag * 0.42);

            // Smooth noise modulates breccia seam intensity continuously (no hard disconnected sticks!)
            let web_mod = smoothstep(-0.35, 0.55, pinch * 0.65 + mineral * 0.55);
            let w1 = p.breccia_vein_w * (0.55 + 0.80 * web_mod) * (0.65 + 0.35 * dens_scale);
            let bv1 = if dens > 0.0 {
                aa_ridge(e1, w1, 0.40, self.brec1_px) * (0.35 + 0.65 * web_mod) * p.breccia_vein
            } else {
                0.0
            };
            let bh1 = if dens > 0.0 {
                (-(e1 * e1) / ((w1 * 3.6).max(0.025)).powi(2)).exp() * (0.35 + 0.65 * web_mod) * p.breccia_vein
            } else {
                0.0
            };
            // Fine web capillaries inside brecciated stone (especially Emperador)
            let w2 = (p.breccia_vein_w * 0.52).max(0.010) * (0.6 + 0.6 * (mineral * 0.5 + 0.5));
            let bv2 = if dens > 0.0 {
                aa_ridge(e2, w2, 0.36, self.brec2_px) * (0.28 + 0.72 * web_mod) * p.breccia_vein * 0.72
            } else {
                0.0
            };
            hairline = hairline.max(bv2);
            (bv1, bh1, ct1 * 0.68 + ct2 * 0.32, cw1)
        } else {
            (0.0, 0.0, 0.5, 0.5)
        };

        // 6. Secondary mineral accent (honey-gold in calacatta_gold, pale-jade in verde_alpi, amber in emperador)
        let acc_strata = acc1.max(acc2 * 0.78 * branch_gate).max(acc3 * 0.55 * hair_gate);
        let acc_brec = if p.breccia_weight > 0.0 {
            (brec_halo * 0.75 + brec_vein * 0.50) * (0.45 + 0.55 * (mineral * 0.5 + 0.5))
        } else {
            0.0
        };
        let accent_mask = ((acc_strata * 0.94 + acc_brec * 0.72) * p.accent_strength).clamp(0.0, 1.0);

        // 7. Subsurface cloudy dolomite depth & micro-crystalline calcite grain
        let cl_iso = self.cloud.sample(ix, iy);
        let cloud_t = ((b1 as f32 * 0.34 + cl_iso * 0.54 + mineral * 0.16) * 0.5 + 0.5).clamp(0.0, 1.0);

        let g_raw = if self.grain > 0.0 { self.grain_fine.sample(ix, iy) } else { 0.0 };
        // Two-scale crystalline texture (medium calcite clusters + fine crystal sparkle)
        let crystal_val = (mineral * 0.38 + g_raw * 0.62) * self.grain;
        let sparkle = ((g_raw - 0.54).max(0.0) * 2.5 * self.grain_share * self.grain).min(1.0);

        // 8. Compose stone albedo in linear light
        let mut col = if cloud_t < 0.5 {
            mix3(p.base_shadow, p.base_mid, cloud_t * 2.0)
        } else {
            mix3(p.base_mid, p.base_light, (cloud_t - 0.5) * 2.0)
        };
        col = mix3(p.base_mid, col, p.cloud_strength);

        // Smooth-weighted brecciated clasts (Verde Alpi, Emperador) — zero polygon step artifacts!
        if p.breccia_weight > 0.0 {
            let clast_col = if clast_tone < 0.5 {
                mix3(p.base_shadow, p.base_mid, clast_tone * 2.0)
            } else {
                mix3(p.base_mid, p.base_light, (clast_tone - 0.5) * 2.0)
            };
            let clast_tinted = mix3(clast_col, p.halo, (clast_warm - 0.45).max(0.0) * 0.30);
            col = mix3(col, clast_tinted, p.breccia_weight);
        }

        // Micro-crystalline calcite albedo sparkle (keeps polished surface mirror-smooth!)
        let grain_mul = (1.0 + crystal_val * p.grain_amp * 2.4).clamp(0.80, 1.20);
        col = scale3(col, grain_mul);

        // Layer 1: smoky translucent dolomite halo
        let total_halo = ((halo + brec_halo * 0.48 * (1.0 - halo * 0.5)) * contrast).clamp(0.0, 0.90);
        col = mix3(col, p.halo, total_halo);

        // Layer 2 & 3: primary strata veins, secondary mineral accent, and concentrated mineral core.
        // On dark stones (bright calcite veins), draw accent margins UNDER the crisp white calcite core
        // so silver/jade/amber feathering frames the bright white lightning fissure cleanly.
        let prim_w = (primary * contrast).clamp(0.0, 1.0);
        let core_w = (core * contrast * 0.78).clamp(0.0, 1.0);
        let acc_w = (accent_mask * (0.55 + 0.45 * contrast)).clamp(0.0, 0.88);
        if p.dark_stone {
            col = mix3(col, p.accent, acc_w);
            col = mix3(col, p.vein_body, prim_w);
            col = mix3(col, p.vein_core, core_w);
        } else {
            col = mix3(col, p.vein_body, prim_w);
            col = mix3(col, p.vein_core, core_w * 0.85);
            col = mix3(col, p.accent, acc_w);
        }

        // Layer 4: breccia veins and crisp hairline mineral fissures
        if brec_vein > 0.0 {
            let bv_w = (brec_vein * contrast).clamp(0.0, 1.0);
            let bv_col = mix3(p.vein_body, p.accent, 0.30);
            col = mix3(col, bv_col, bv_w);
        }
        let hl_w = (hairline * (0.65 + 0.35 * contrast)).clamp(0.0, 0.95);
        col = mix3(col, p.hairline, hl_w);

        // 9. Surface micro-relief height and roughness modulation
        let vein_recess = -primary * (p.fissure_depth * 0.32)
            - brec_vein * (p.fissure_depth * 0.85)
            - hairline * (p.fissure_depth * 0.65);
        let micro_tooth = g_raw * 0.010 * self.grain;
        let height = vein_recess + micro_tooth;

        let rough = (brec_vein * 0.55 + hairline * 0.48 + primary * 0.22 + accent_mask * 0.14).clamp(0.0, 1.0);

        (col, height, rough, sparkle)
    }
}

#[derive(Clone, Copy, Default)]
struct Sample {
    rgb: [f32; 3],
    height: f32,
    rough: f32,
    sparkle: f32,
}

fn render_stone(layer: &mut Layer, doc: Rect, inch: f64, opts: &Opts) {
    let w = layer.width;
    let h = layer.height;
    if w == 0 || h == 0 {
        return;
    }

    let prof = profile_for(opts);
    let angle = opts.angle.unwrap_or(prof.default_angle);
    let sp = Space::new(layer, doc, inch, opts.scale, angle, prof.branch_angle, prof.hair_angle, opts.tile);
    let eval = StoneEval::new(sp, prof, opts);

    let mut samples = vec![Sample::default(); w * h];

    // Pass 1: evaluate every interior pixel in parallel.
    par::rows_mut(&mut samples, w, |y, row| {
        let iy = y as isize;
        for (x, out) in row.iter_mut().enumerate() {
            let (x_in, y_in) = eval.sp.inch_at(x as isize, iy);
            let (rgb, height, rough, sparkle) = eval.eval(x_in, y_in);
            *out = Sample { rgb, height, rough, sparkle };
        }
    });

    // 1-pixel height border evaluated at exact outside document coordinates so central-difference
    // normals at region edges match a larger full render bit-for-bit.
    let mut top_h = vec![0.0f32; w];
    let mut bot_h = vec![0.0f32; w];
    let mut left_h = vec![0.0f32; h];
    let mut right_h = vec![0.0f32; h];

    let sample_h = |ix: isize, iy: isize| -> f32 {
        let (x_in, y_in) = eval.sp.inch_at(ix, iy);
        eval.eval(x_in, y_in).1
    };
    for x in 0..w {
        top_h[x] = sample_h(x as isize, -1);
        bot_h[x] = sample_h(x as isize, h as isize);
    }
    for y in 0..h {
        left_h[y] = sample_h(-1, y as isize);
        right_h[y] = sample_h(w as isize, y as isize);
    }

    // Pass 2: normals + polished/honed lighting in linear light -> sRGB encode.
    let light_str = opts.light;
    let polished = opts.polished;
    let prof = &eval.prof;

    let elev = if polished { 44.0_f64.to_radians() } else { 28.0_f64.to_radians() };
    let lx = (opts.light_angle.cos() * elev.cos()) as f32;
    let ly = (opts.light_angle.sin() * elev.cos()) as f32;
    let lz = elev.sin() as f32;

    let hx = lx;
    let hy = ly;
    let hz = lz + 1.0;
    let h_inv = 1.0 / (hx * hx + hy * hy + hz * hz).sqrt();
    let (hx, hy, hz) = (hx * h_inv, hy * h_inv, hz * h_inv);

    let relief_gain = if polished { 0.011 } else { 0.024 };
    let slope_scale = (eval.sp.ppi as f32 * 0.5) * relief_gain / (opts.scale.sqrt() as f32).max(0.25);

    let sheen_lx = opts.light_angle.cos() as f32;
    let sheen_ly = opts.light_angle.sin() as f32;

    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let row_off = y * w;
        let y_in = eval.sp.oy + (y as f64 + 0.5) * eval.sp.in_per_px;
        let ny_doc = ((y_in - eval.sp.doc_oy) / eval.sp.doc_h) as f32 - 0.5;

        for x in 0..w {
            let s = samples[row_off + x];
            let hl = if x > 0 { samples[row_off + x - 1].height } else { left_h[y] };
            let hr = if x + 1 < w { samples[row_off + x + 1].height } else { right_h[y] };
            let hu = if y > 0 { samples[row_off - w + x].height } else { top_h[x] };
            let hd = if y + 1 < h { samples[row_off + w + x].height } else { bot_h[x] };

            let gx = (hr - hl) * slope_scale;
            let gy = (hd - hu) * slope_scale;
            let inv_n = 1.0 / (gx * gx + gy * gy + 1.0).sqrt();
            let (nx, ny, nz) = (-gx * inv_n, -gy * inv_n, inv_n);

            let mut rgb = s.rgb;

            if polished {
                // Polished marble: deep glossy wet-look saturation, crisp specular micro-glints along
                // recessed fissures, subtle crystal sparkle, and a physically-scaled studio sheen.
                let ao = 1.0 - s.rough * 0.035 * light_str.min(1.0);
                rgb = scale3(rgb, ao);

                if light_str > 0.0 {
                    let ndotl = (nx * lx + ny * ly + nz * lz).clamp(0.0, 1.0);
                    let relief_diff = 1.0 + light_str * 0.10 * (ndotl - lz);
                    rgb = scale3(rgb, relief_diff);

                    let ndoth = (nx * hx + ny * hy + nz * hz).clamp(0.0, 1.0);
                    let smooth = 1.0 - s.rough * 0.55;
                    let spec_fissure = ndoth.powi(110) * 0.045 * smooth;
                    let crystal_glint = s.sparkle * (0.012 + 0.026 * ndoth.powi(16));

                    // Broad overhead window/studio reflection band on non-tiled slabs.
                    // Scaled carefully in linear light so dark stones keep jet-black depth!
                    let slab_sheen = if opts.tile {
                        0.0
                    } else {
                        let x_in = eval.sp.ox + (x as f64 + 0.5) * eval.sp.in_per_px;
                        let nx_doc = ((x_in - eval.sp.doc_ox) / eval.sp.doc_w) as f32 - 0.5;
                        let along = nx_doc * sheen_lx + ny_doc * sheen_ly + (nx * sheen_lx + ny * sheen_ly) * 0.55;
                        let band = (-(along - 0.16).powi(2) / 0.13).exp();
                        let band_amp = if prof.dark_stone { 0.016 } else { 0.085 };
                        band * band_amp * smooth
                    };

                    let spec_scale = if prof.dark_stone { 0.42 } else { 0.65 };
                    let spec =
                        ((spec_fissure + crystal_glint) * spec_scale + slab_sheen) * light_str * prof.spec_strength;
                    rgb[0] += spec * 0.99;
                    rgb[1] += spec * 0.995;
                    rgb[2] += spec * 1.01;
                }
            } else {
                // Honed marble: velvety matte architectural stone with subtle powdery surface scatter
                // (lifting deep blacks into soft charcoal matte, softening contrast) and raking micro-relief.
                let veil = prof.matte_veil;
                let scatter = if prof.dark_stone { [0.068, 0.070, 0.075] } else { [0.64, 0.63, 0.61] };
                rgb = mix3(rgb, scatter, veil);

                if light_str > 0.0 {
                    let ndotl = (nx * lx + ny * ly + nz * lz).clamp(0.0, 1.0);
                    let raking = 1.0 + light_str * 0.30 * (ndotl - lz);
                    rgb = scale3(rgb, raking);
                }
            }

            let out = &mut row[x * 4..x * 4 + 4];
            out[0] = linear_to_srgb_fast(rgb[0].clamp(0.0, 1.0));
            out[1] = linear_to_srgb_fast(rgb[1].clamp(0.0, 1.0));
            out[2] = linear_to_srgb_fast(rgb[2].clamp(0.0, 1.0));
            out[3] = 1.0;
        }
    });
}
