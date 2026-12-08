//! The `topo` family: topographic maps from any field.
//!
//! - `terrain`: an elevation field that reads like real land, carved by running water
//!   into branching valleys.
//! - `contours`: contour lines at a regular interval, heavier index contours with
//!   their elevations set along them (tops of the numbers facing uphill, the line cut
//!   away beneath).
//! - `hypsometric`: elevation tints, smooth or in bands, with water by depth.
//! - `hillshade`: shaded relief lit from the top left, plain, gray or in the Swiss
//!   manner (cool shadows, warm light, hazy lowlands).
//! - `topo_map`: all of these in one call, in the manner of a survey sheet, a school
//!   atlas, a shaded-relief wall map or bare contour lines.
//!
//! Any field works as the elevation: `terrain()`, `noise()`, a distance field or
//! `field_from_layer(photo)`. Elevations are in whatever unit the field holds; the
//! contour interval and the labels use the same unit.
//!
//! ```python
//! land = dd.terrain(like=p, peak=2400, sea=0.25)
//! p.topo_map(land, style="survey")            # a survey sheet in one call
//! p.hypsometric(land); p.hillshade(land); p.contours(land, interval=50)
//! ```

pub mod contours;
pub mod shade;
pub mod terrain;

use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value};
use doodla_core::{Color, Error, Field, Layer, Result};
use std::borrow::Cow;
use std::f64::consts::PI;
use std::sync::Arc;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [TERRAIN, CONTOURS, HYPSOMETRIC, HILLSHADE, TOPO_MAP] {
        reg.add(op);
    }
    // Terrain is laid out on a grid fixed to the document canvas, so a region sees
    // the same land.
    reg.set_reach("terrain", Reach::Local);
    // Lines, labels and automatic ranges depend on the whole field.
    reg.set_reach("contours", Reach::Fn(|_| f64::INFINITY));
    reg.set_reach("topo_map", Reach::Fn(|_| f64::INFINITY));
    reg.set_reach("hypsometric", Reach::Fn(|p| if p.is_set("low") && p.is_set("high") { 0.0 } else { f64::INFINITY }));
    reg.set_reach("hillshade", Reach::Fn(|p| if p.is_set("z_scale") { 2.0 } else { f64::INFINITY }));
}

const FAMILY: &str = "topo";

const fn height() -> ParamSpec {
    ParamSpec::new("height", ParamKind::Field, DefaultValue::Required)
        .doc("The elevation as a Field, in any unit (meters, feet or plain 0..1): terrain(), noise(), a distance field or field_from_layer(photo).")
}
const fn light_angle() -> ParamSpec {
    ParamSpec::angle("light_angle", -0.75 * PI)
        .sweep(-PI, PI)
        .doc("Where the light comes from in the page plane: '-135deg' (default) is the top left, as maps are lit; 0 is the right, '-90deg' the top.")
}
const fn light_elevation() -> ParamSpec {
    ParamSpec::angle("light_elevation", PI / 4.0)
        .range(0.01, PI / 2.0)
        .sweep(0.2, 1.3)
        .doc("Height of the light above the horizon: low light ('20deg') rakes across the land and deepens shadows.")
}
const fn exaggeration() -> ParamSpec {
    ParamSpec::float("exaggeration", 1.0)
        .range(0.0, 100.0)
        .sweep(0.25, 4.0)
        .doc("Vertical exaggeration of the shaded relief.")
}
const fn z_scale() -> ParamSpec {
    ParamSpec::float("z_scale", 0.0).optional().range(0.0, 1e12).sweep(50.0, 400.0).doc(
        "Rise in document units per unit of the field (before exaggeration). Default: the field's whole range rises a tenth of the canvas's long side.",
    )
}
const fn interval() -> ParamSpec {
    ParamSpec::float("interval", 0.0)
        .optional()
        .range(1e-9, 1e12).sweep(0.02, 0.2)
        .doc("Elevation between contour lines, in the field's unit. Default: a round number giving about 25 lines over the field's range.")
}
const fn index_every() -> ParamSpec {
    ParamSpec::int("index_every", 5)
        .range(0.0, 100.0)
        .sweep(0.0, 10.0)
        .doc("Every n-th line is an index contour, drawn heavier and labeled (0 for none).")
}
const fn sea_level() -> ParamSpec {
    ParamSpec::float("sea_level", 0.0).sweep(0.0, 0.5).doc("Field value of the water line: lower ground is water.")
}

/// `terrain`.
pub const TERRAIN: OpSpec = OpSpec {
    name: "terrain",
    family: FAMILY,
    kind: OpKind::Field,
    doc: "An elevation Field that reads like real land: mountain chains and rolling uplands carved by running water into branching valleys, from 0 at sea level (or the lowest ground) to `peak`, and below 0 under the sea. Feed it to contours(), hypsometric(), hillshade() or topo_map(). Example: `dd.terrain(like=p, peak=2400, sea=0.3)` is an island coast up to 2400 m.",
    params: &[
        ParamSpec::length("scale", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .sweep(150.0, 900.0)
            .doc("Size of the largest landforms, in document units (default: the canvas's long side divided by 2.2)."),
        ParamSpec::float("peak", 1000.0)
            .range(1e-9, 1e12)
            .sweep(100.0, 3000.0)
            .doc("Elevation of the highest point, in any unit: meters, feet or 1 for a 0..1 field."),
        ParamSpec::float("sea", 0.0)
            .range(0.0, 0.95)
            .sweep(0.0, 0.6)
            .doc("Share of the canvas under the sea (below 0): 0 is all land, 0.3 a coast, 0.6 islands."),
        ParamSpec::float("ridges", 0.45)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("0 rolling hills, 1 sharp mountain chains."),
        ParamSpec::float("erosion", 0.8)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How deeply running water has carved branching valleys: 0 raw noise, 1 fully carved."),
        ParamSpec::float("roughness", 0.5).range(0.1, 0.9).sweep(0.3, 0.7).doc("How rugged the small landforms are."),
        ParamSpec::float("warp", 0.25)
            .range(0.0, 3.0)
            .sweep(0.0, 1.0)
            .doc("How much the landforms swirl and bend, in units of scale."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: terrain_op,
};

fn terrain_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let canvas = if ctx.canvas.w > 0.0 { ctx.canvas } else { ctx.extent };
    let long = canvas.w.max(canvas.h);
    let scale = if p.is_set("scale") { p.f("scale") } else { long / 2.2 };
    let t = terrain::Terrain {
        scale,
        peak: p.f("peak"),
        sea: p.f("sea"),
        ridges: p.f("ridges") as f32,
        erosion: p.f("erosion") as f32,
        roughness: p.f("roughness") as f32,
        warp: p.f("warp") as f32,
        seed: p.seed("seed"),
    };
    let coarse = terrain::coarse(&t, canvas);
    let mut f = ctx.new_field();
    terrain::render(&t, &coarse, &mut f);
    Ok(Value::Field(Arc::new(f)))
}

/// `contours`.
pub const CONTOURS: OpSpec = OpSpec {
    name: "contours",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Contour lines of a field, as on a topographic map: a fine line every `interval`, a heavier index contour every `index_every` lines with its elevation set along it (the line cut away under the number, the top of the number facing uphill). Example: `p.contours(dd.terrain(like=p, peak=1500), interval=20)`.",
    params: &[
        height(),
        interval(),
        index_every(),
        ParamSpec::new("levels", ParamKind::Any, DefaultValue::None)
            .doc("Explicit list of levels to draw instead of the regular interval (all drawn as plain contours)."),
        ParamSpec::color("color", "#9b6534").doc("Line and label color (survey brown by default)."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1e7)
            .sweep(0.3, 2.0)
            .doc("Line width, document units (default 1/180 inch)."),
        ParamSpec::length("index_width", 0.0)
            .optional()
            .range(0.0, 1e7)
            .sweep(0.8, 4.0)
            .doc("Index contour width (default 2.2 times width)."),
        ParamSpec::bool("labels", true).doc("Set the elevation along index contours."),
        ParamSpec::length("label_size", 0.0)
            .optional()
            .range(1e-6, 1e7)
            .sweep(4.0, 14.0)
            .doc("Label size, document units (default 1/12 inch)."),
        ParamSpec::length("label_spacing", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .sweep(100.0, 400.0)
            .doc("Distance between labels along a line (default 2.5 inches)."),
        ParamSpec::str("font", "sans").doc("Label font family."),
        ParamSpec::seed("seed").doc("Random seed for where labels start along each line."),
    ],
    run: contours_op,
};

fn field_arg<'a>(p: &'a Params, name: &str) -> Result<&'a Arc<Field>> {
    p.field(name).ok_or_else(|| Error::type_(format!("{name} needs a Field (for example dd.terrain(like=p))")))
}

/// A round contour interval giving about `n` lines over `range`.
pub fn nice_interval(range: f64, n: f64) -> f64 {
    if !(range > 0.0) {
        return 1.0;
    }
    let raw = range / n;
    let mag = 10f64.powf(raw.log10().floor());
    let r = raw / mag;
    let k = if r < 1.5 {
        1.0
    } else if r < 3.5 {
        2.0
    } else if r < 7.5 {
        5.0
    } else {
        10.0
    };
    k * mag
}

fn finite_range(f: &Field) -> (f64, f64) {
    let (lo, hi) = f.min_max();
    (lo as f64, hi as f64)
}

struct ContourStyle {
    interval: f64,
    index_every: i64,
    levels: Option<Vec<f64>>,
    color: Color,
    width: f64,
    index_width: f64,
    labels: bool,
    label: contours::LabelStyle,
}

fn contour_style(ctx: &OpCtx, p: &Params, f: &Field, default_color: Color) -> Result<ContourStyle> {
    let inch = ctx.inch;
    let (lo, hi) = finite_range(f);
    let interval = if p.is_set("interval") { p.f("interval") } else { nice_interval(hi - lo, 25.0) };
    let width = if p.is_set("width") { p.f("width") } else { inch / 180.0 };
    let levels = match p.get("levels") {
        Value::None => None,
        v => Some(doodla_fields::util::parse_numbers(v, "levels")?),
    };
    let color = if p.is_set("color") { p.color("color") } else { default_color };
    Ok(ContourStyle {
        interval,
        index_every: p.i("index_every"),
        levels,
        color,
        width,
        index_width: if p.is_set("index_width") { p.f("index_width") } else { width * 2.2 },
        labels: p.b("labels"),
        label: contours::LabelStyle {
            size: if p.is_set("label_size") { p.f("label_size") } else { inch / 12.0 },
            spacing: if p.is_set("label_spacing") { p.f("label_spacing") } else { inch * 2.5 },
            color,
            font: p.s("font").to_string(),
            pad: if p.is_set("label_size") { p.f("label_size") } else { inch / 12.0 } * 0.3,
            seed: p.seed("seed"),
        },
    })
}

fn draw_contours(ctx: &OpCtx, layer: &mut Layer, f: &Field, s: &ContourStyle, skip_below: Option<f64>) -> Result<()> {
    let (lo, hi) = finite_range(f);
    let lv: Vec<(f64, bool)> = match &s.levels {
        Some(v) => v.iter().map(|&x| (x, false)).collect(),
        None => {
            let n = ((hi - lo) / s.interval).ceil();
            ctx.check_count_f64("contour levels (use a larger interval)", n, 5000)?;
            contours::levels(lo, hi, s.interval, s.index_every)
        }
    };
    let lv: Vec<(f64, bool)> = lv.into_iter().filter(|(v, _)| skip_below.is_none_or(|b| *v > b)).collect();
    let mut traced = contours::trace(f, &lv);
    let total: usize = traced.iter().flat_map(|l| &l.lines).map(|l| l.len()).sum();
    ctx.check_count("contour points (use a larger interval)", total, 50_000_000)?;
    let mut labels = Vec::new();
    if s.labels && s.levels.is_none() {
        let g = |x: f64, y: f64| {
            let e = f.extent.w / f.width as f64;
            let dx = f.sample(x + e, y) as f64 - f.sample(x - e, y) as f64;
            let dy = f.sample(x, y + e) as f64 - f.sample(x, y - e) as f64;
            (dx, dy)
        };
        let bounds = if ctx.canvas.w > 0.0 { ctx.canvas } else { ctx.extent };
        labels = contours::place_labels(&mut traced, &s.label, bounds, &g)?;
    }
    let (plain, index): (Vec<&contours::Level>, Vec<&contours::Level>) = traced.iter().partition(|l| !l.index);
    let plain_lines: Vec<Vec<[f64; 2]>> = plain.iter().flat_map(|l| l.lines.iter().cloned()).collect();
    let index_lines: Vec<Vec<[f64; 2]>> = index.iter().flat_map(|l| l.lines.iter().cloned()).collect();
    contours::stroke(layer, &plain_lines, s.width, s.color);
    contours::stroke(layer, &index_lines, s.index_width, s.color);
    contours::fill(layer, &labels, s.label.color);
    Ok(())
}

fn contours_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let f = field_arg(p, "height")?.clone();
    let s = contour_style(ctx, p, &f, Color::rgb(0.61, 0.40, 0.20))?;
    let layer = ctx.target.take().ok_or_else(|| Error::type_("contours needs a layer"))?;
    draw_contours(ctx, layer, &f, &s, None)?;
    Ok(Value::None)
}

/// `hypsometric`.
pub const HYPSOMETRIC: OpSpec = OpSpec {
    name: "hypsometric",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Elevation tints (hypsometric tints): paints the layer with a color for each elevation, lowland greens through tan and brown to pale summits, and water in blues that deepen offshore. Smooth, or in bands with `interval`. Example: `p.hypsometric(dd.terrain(like=p, sea=0.3), palette=\"alpine\")`.",
    params: &[
        height(),
        ParamSpec::choice("palette", &shade::PALETTES, "atlas").doc(
            "atlas (greens, straw, tan, russet, pale peaks), relief (quiet pale tints for shaded relief), arid (sand, ochre, burnt rock), alpine (meadow, forest, rock, snow) or gray.",
        ),
        ParamSpec::new("colors", ParamKind::Any, DefaultValue::None)
            .doc("Your own land colors from low to high, a list of colors spaced evenly (overrides palette)."),
        sea_level(),
        ParamSpec::bool("water", true).doc("Tint ground below sea_level as water, paler near the shore and deeper blue offshore."),
        ParamSpec::float("low", 0.0).optional().sweep(-1.0, 0.0).doc("Elevation at the deepest water (or the bottom of the land colors); default the field's lowest value."),
        ParamSpec::float("high", 0.0).optional().sweep(0.5, 1.5).doc("Elevation at the top of the land colors; default the field's highest value."),
        ParamSpec::float("interval", 0.0).range(0.0, 1e12).sweep(0.0, 0.2).doc("Height of each band of color, in the field's unit; 0 for a smooth blend."),
    ],
    run: hypsometric_op,
};

fn parse_colors(v: &Value) -> Result<Option<Vec<Color>>> {
    match v {
        Value::None => Ok(None),
        Value::List(items) => {
            let cs = items.iter().map(doodla_core::op::to_color).collect::<Result<Vec<_>>>()?;
            if cs.len() < 2 {
                return Err(Error::value("colors needs at least two colors"));
            }
            Ok(Some(cs))
        }
        v => Err(Error::type_(format!("colors expects a list of colors, got {}", v.type_name()))),
    }
}

fn tint_for(p: &Params, f: &Field, palette: &str, water: bool) -> Result<shade::Tint> {
    let (lo, hi) = finite_range(f);
    let land = match parse_colors(p.get("colors"))? {
        Some(cs) => shade::Ramp::even(&cs),
        None => shade::land_ramp(palette),
    };
    let sea = if p.is_set("sea_level") { p.f("sea_level") } else { 0.0 };
    Ok(shade::Tint {
        land,
        water: (water && lo < sea).then(shade::water_ramp),
        sea_level: sea as f32,
        high: if p.is_set("high") { p.f("high") } else { hi } as f32,
        low: if p.is_set("low") { p.f("low") } else { lo } as f32,
        step: if p.is_set("interval") { p.f("interval") as f32 } else { 0.0 },
    })
}

fn hypsometric_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let f = field_arg(p, "height")?.clone();
    let tint = tint_for(p, &f, p.s("palette"), p.b("water"))?;
    let layer = ctx.layer()?;
    let g = f.on_grid_of_cow(layer);
    shade::tint(layer, &g, &tint);
    Ok(Value::None)
}

/// `hillshade`.
pub const HILLSHADE: OpSpec = OpSpec {
    name: "hillshade",
    family: FAMILY,
    kind: OpKind::Filter,
    doc: "Shaded relief: lights the land of an elevation field from the top left so slopes facing the light brighten and those turned away fall into shadow, over what the layer already shows (multiply), as a gray relief alone (gray), or in the Swiss manner with cool blue-gray shadows, warm light and hazier lowlands (swiss). Example: `p.hillshade(dd.terrain(like=p), style=\"swiss\")`.",
    params: &[
        height(),
        ParamSpec::choice("style", &["multiply", "gray", "swiss"], "multiply")
            .doc("multiply (shade what is there), gray (the shaded relief alone) or swiss (colored shadows and light, hazy lowlands)."),
        ParamSpec::scalar("strength", 0.8).varying().range(0.0, 2.0).sweep(0.0, 1.5).doc("How strong the shading is, a number or a Field."),
        light_angle(),
        light_elevation(),
        exaggeration(),
        z_scale(),
        ParamSpec::color("shadow_color", "#000000").optional().doc("Color shadows are multiplied toward (default black; blue-gray for swiss)."),
        ParamSpec::color("highlight_color", "#ffffff").optional().doc("Color lit slopes are lightened toward (default white; warm cream for swiss)."),
    ],
    run: hillshade_op,
};

fn rgb(c: Color) -> [f32; 3] {
    [c.r, c.g, c.b]
}

fn shade_settings(ctx: &OpCtx, p: &Params, f: &Field, style: shade::ShadeStyle) -> shade::Shade {
    let (lo, hi) = finite_range(f);
    let canvas = if ctx.canvas.w > 0.0 { ctx.canvas } else { ctx.extent };
    let zs = if p.is_set("z_scale") { p.f("z_scale") } else { 0.1 * canvas.w.max(canvas.h) / (hi - lo).max(1e-12) };
    let swiss = style == shade::ShadeStyle::Swiss;
    let shadow = if p.is_set("shadow_color") {
        rgb(p.color("shadow_color"))
    } else if swiss {
        [0.30, 0.36, 0.48]
    } else {
        [0.0, 0.0, 0.0]
    };
    let light = if p.is_set("highlight_color") {
        rgb(p.color("highlight_color"))
    } else if swiss {
        [1.0, 0.97, 0.86]
    } else {
        [1.0, 1.0, 1.0]
    };
    shade::Shade {
        angle: p.angle("light_angle"),
        elevation: p.angle("light_elevation"),
        z_scale: zs * p.f("exaggeration"),
        strength: 1.0,
        style,
        shadow,
        light,
        range: (lo as f32, hi as f32),
    }
}

fn apply_strength(before: &[f32], layer: &mut Layer, strength: &doodla_core::op::Scalar) {
    let k = strength.on_grid_of(layer);
    doodla_core::par::rows_mut(&mut layer.data, layer.width * 4, |y, row| {
        let w = row.len() / 4;
        for x in 0..w {
            let s = k[y * w + x];
            if s == 1.0 {
                continue;
            }
            for c in 0..4 {
                let b = before[(y * w + x) * 4 + c];
                row[x * 4 + c] = b + (row[x * 4 + c] - b) * s;
            }
        }
    });
}

fn hillshade_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let f = field_arg(p, "height")?.clone();
    let style = match p.s("style") {
        "gray" => shade::ShadeStyle::Gray,
        "swiss" => shade::ShadeStyle::Swiss,
        _ => shade::ShadeStyle::Multiply,
    };
    let mut s = shade_settings(ctx, p, &f, style);
    let strength = p.scalar("strength");
    let layer = ctx.layer()?;
    let g = f.on_grid_of_cow(layer);
    match strength.constant() {
        Some(k) => {
            s.strength = k as f32;
            shade::hillshade(layer, &g, &s);
        }
        None => {
            let before = layer.data.clone();
            shade::hillshade(layer, &g, &s);
            apply_strength(&before, layer, &strength);
        }
    }
    Ok(Value::None)
}

/// `topo_map`.
pub const TOPO_MAP: OpSpec = OpSpec {
    name: "topo_map",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "A whole topographic map from an elevation field in one call: survey (a survey sheet: cream paper, green woodland, light relief shading, brown contours with labeled index lines, blue water with a shoreline), atlas (school-atlas elevation tints with shaded relief and fine contours), swiss (a shaded-relief wall map with pale tints and quiet contours) or lines (contour lines alone on paper). Example: `p.topo_map(dd.terrain(like=p, peak=1800, sea=0.3), style=\"survey\")`.",
    params: &[
        height(),
        ParamSpec::choice("style", &["survey", "atlas", "swiss", "lines"], "survey")
            .doc("The kind of map (see above). Arguments you give override the style's."),
        interval(),
        index_every(),
        ParamSpec::bool("labels", true).doc("Set elevations along index contours."),
        sea_level(),
        ParamSpec::color("paper_color", "#f4f0e4").optional().doc("Paper color for survey and lines (default cream)."),
        ParamSpec::color("contour_color", "#9b6534")
            .optional()
            .doc("Contour and label color (default survey brown; a soft gray-brown for swiss)."),
        ParamSpec::color("water_color", "#b9dcef")
            .optional()
            .doc("Water fill for survey and lines (atlas and swiss tint water by depth)."),
        ParamSpec::float("woods", 0.0)
            .optional()
            .range(0.0, 1.0)
            .sweep(0.0, 0.8)
            .doc("Share of the land under green woodland tint (default 0.35 for survey, 0 otherwise)."),
        ParamSpec::scalar("strength", 0.0)
            .optional()
            .varying()
            .range(0.0, 2.0)
            .doc("Relief shading strength, a number or a Field (default per style)."),
        light_angle(),
        light_elevation(),
        exaggeration(),
        ParamSpec::str("font", "sans").doc("Label font family."),
        ParamSpec::seed("seed").doc("Random seed for woodland and label placement."),
    ],
    run: topo_map_op,
};

fn hexc(s: &str) -> Color {
    Color::parse(s).unwrap_or(Color::BLACK)
}

fn topo_map_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let f = field_arg(p, "height")?.clone();
    let style = p.s("style");
    let sea = p.f("sea_level");
    let (lo, hi) = finite_range(&f);
    let canvas = if ctx.canvas.w > 0.0 { ctx.canvas } else { ctx.extent };
    let inch = ctx.inch;
    let seed = p.seed("seed");
    let interval = if p.is_set("interval") { p.f("interval") } else { nice_interval(hi - sea.max(lo), 22.0) };
    let default_strength = match style {
        "survey" => 0.45,
        "atlas" => 0.7,
        "swiss" => 1.0,
        _ => 0.0,
    };
    let strength =
        if p.is_set("strength") { p.scalar("strength") } else { doodla_core::op::Scalar::Const(default_strength) };
    let paper = if p.is_set("paper_color") { p.color("paper_color") } else { hexc("#f4f0e4") };
    let water_c = if p.is_set("water_color") { p.color("water_color") } else { hexc("#bcdcec") };
    let contour_c = if p.is_set("contour_color") {
        p.color("contour_color")
    } else if style == "swiss" {
        hexc("#8a7a66")
    } else {
        hexc("#9b6534")
    };
    let woods = if p.is_set("woods") {
        p.f("woods")
    } else if style == "survey" {
        0.35
    } else {
        0.0
    };
    let layer = ctx.target.take().ok_or_else(|| Error::type_("topo_map needs a layer"))?;
    let g: Cow<Field> = f.on_grid_of_cow(layer);
    let has_water = lo < sea;
    // The ground.
    match style {
        "atlas" | "swiss" => {
            let tint = shade::Tint {
                land: shade::land_ramp(if style == "atlas" { "atlas" } else { "relief" }),
                water: has_water.then(shade::water_ramp),
                sea_level: sea as f32,
                high: hi as f32,
                low: lo as f32,
                step: 0.0,
            };
            shade::tint(layer, &g, &tint);
        }
        _ => {
            layer.fill(paper);
            if woods > 0.0 {
                woodland(layer, &g, sea as f32, hi as f32, woods as f32, seed, inch);
            }
            if has_water {
                water(layer, &g, sea as f32, water_c);
            }
        }
    }
    // Relief shading, flat over the water.
    let k = strength.constant().unwrap_or(1.0);
    if !(strength.constant() == Some(0.0)) {
        let mut land = g.clone().into_owned();
        land.data.iter_mut().for_each(|z| *z = z.max(sea as f32));
        let shade_style = if style == "swiss" { shade::ShadeStyle::Swiss } else { shade::ShadeStyle::Multiply };
        let swiss = style == "swiss";
        let mut s = shade::Shade {
            angle: p.angle("light_angle"),
            elevation: p.angle("light_elevation"),
            z_scale: 0.1 * canvas.w.max(canvas.h) / (hi - sea.max(lo)).max(1e-12) * p.f("exaggeration"),
            strength: 1.0,
            style: shade_style,
            shadow: if swiss {
                [0.30, 0.36, 0.48]
            } else if style == "survey" {
                [0.42, 0.40, 0.36]
            } else {
                [0.0; 3]
            },
            light: if swiss { [1.0, 0.97, 0.86] } else { [1.0; 3] },
            range: (sea.max(lo) as f32, hi as f32),
        };
        let before = (strength.constant().is_none()).then(|| layer.data.clone());
        s.strength = k as f32;
        shade::hillshade(layer, &land, &s);
        if let Some(b) = before {
            apply_strength(&b, layer, &strength);
        }
    }
    // Contours above the water, and the shoreline.
    let width = inch / if style == "swiss" { 240.0 } else { 180.0 };
    let cs = ContourStyle {
        interval,
        index_every: p.i("index_every"),
        levels: None,
        color: if style == "atlas" { contour_c.with_alpha(0.55) } else { contour_c },
        width,
        index_width: width * 2.2,
        labels: p.b("labels") && style != "atlas",
        label: contours::LabelStyle {
            size: inch / 12.0,
            spacing: inch * 2.5,
            color: contour_c,
            font: p.s("font").to_string(),
            pad: inch / 40.0,
            seed,
        },
    };
    draw_contours(ctx, layer, &g, &cs, has_water.then_some(sea + interval * 1e-6))?;
    if has_water {
        let shore = doodla_fields::contour::contour(&g, sea as f32);
        let shore_c = if style == "swiss" || style == "atlas" { hexc("#4f86b5") } else { hexc("#3a7fbf") };
        contours::stroke(layer, &shore, width * 1.6, shore_c);
    }
    Ok(Value::None)
}

/// Green woodland tint over part of the land, as survey maps show forest.
fn woodland(layer: &mut Layer, h: &Field, sea: f32, hi: f32, share: f32, seed: u64, inch: f64) {
    use doodla_core::noise::{Noise, NoiseKind};
    let n = Noise::new(doodla_core::rng::mix64(seed ^ 0x600d));
    let w = layer.width;
    let ext = layer.extent();
    let d = 1.0 / layer.density;
    let scale = inch * 0.9;
    let green = [0.80f32, 0.89, 0.74];
    let cut = 1.0 - 2.0 * share;
    let span = (hi - sea).max(1e-9);
    doodla_core::par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let py = ext.y + (y as f64 + 0.5) * d;
        for x in 0..w {
            let px = ext.x + (x as f64 + 0.5) * d;
            let z = (h.data[y * w + x] - sea) / span;
            if z < 0.0 {
                continue;
            }
            let v = n.fbm2_px(NoiseKind::Simplex, px / scale, py / scale, 5.0, scale / d, 0.55);
            // Woods thin out toward the bare high ground.
            let v = v - (z - 0.55).max(0.0) * 3.0;
            let e = ((v - cut) * 8.0).clamp(0.0, 1.0);
            if e > 0.0 {
                for c in 0..3 {
                    let a = row[x * 4 + 3];
                    let col = row[x * 4 + c] / a.max(1e-9);
                    row[x * 4 + c] = (col + (col * green[c] / 0.96 - col) * e) * a;
                }
            }
        }
    });
}

/// Flat water below sea level.
fn water(layer: &mut Layer, h: &Field, sea: f32, c: Color) {
    let w = layer.width;
    doodla_core::par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let z = h.data[y * w + x];
            // A soft one-pixel edge from the field's own slope.
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let g = ((h.data[y * w + xp] - h.data[y * w + xm]) * 0.5).abs().max(1e-9);
            let e = ((sea - z) / g + 0.5).clamp(0.0, 1.0);
            if e > 0.0 {
                let a = row[x * 4 + 3];
                row[x * 4] += (c.r * a - row[x * 4]) * e;
                row[x * 4 + 1] += (c.g * a - row[x * 4 + 1]) * e;
                row[x * 4 + 2] += (c.b * a - row[x * 4 + 2]) * e;
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Rect;
    use doodla_core::op::{Env, Target};

    fn reg() -> Registry {
        let mut r = Registry::new();
        register(&mut r);
        r
    }

    fn env(n: f64) -> Env {
        let r = Rect::new(0.0, 0.0, n, n);
        Env { density: 1.0, inch: 100.0, extent: r, canvas: r, seed: 3 }
    }

    #[test]
    fn nice_intervals_are_round() {
        assert_eq!(nice_interval(1000.0, 20.0), 50.0);
        assert_eq!(nice_interval(2400.0, 25.0), 100.0);
        assert_eq!(nice_interval(1.0, 25.0), 0.05);
    }

    #[test]
    fn terrain_spans_zero_to_peak() {
        let r = reg();
        let v = r.call("terrain", Target::None, vec![("peak".into(), Value::Float(500.0))], env(128.0)).unwrap();
        let Value::Field(f) = v else { panic!() };
        let (lo, hi) = f.min_max();
        assert!(lo > -30.0 && lo < 40.0, "{lo}");
        assert!(hi > 420.0 && hi < 560.0, "{hi}");
    }

    #[test]
    fn terrain_is_the_same_at_any_density() {
        let r = reg();
        let call = |d: f64| {
            let e = Env { density: d, ..env(200.0) };
            let Value::Field(f) = r.call("terrain", Target::None, vec![], e).unwrap() else { panic!() };
            f
        };
        let (a, b) = (call(1.0), call(2.0));
        let mut err = 0.0f64;
        for (x, y) in [(40.0, 40.0), (100.0, 120.0), (170.0, 30.0)] {
            err = err.max((a.sample(x, y) - b.sample(x, y)).abs() as f64);
        }
        assert!(err < 40.0, "{err}");
    }

    #[test]
    fn levels_mark_index_lines() {
        let l = contours::levels(-5.0, 101.0, 10.0, 5);
        assert_eq!(l.first().unwrap().0, 0.0);
        assert!(l[0].1 && !l[1].1 && l[5].1);
    }

    #[test]
    fn simplify_keeps_corners_and_drops_collinear_points() {
        let line: Vec<[f64; 2]> = (0..=10).map(|i| [i as f64, 0.0]).chain((1..=10).map(|j| [10.0, j as f64])).collect();
        let s = contours::simplify(&line, 0.01);
        assert_eq!(s, vec![[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]]);
    }

    #[test]
    fn labels_format_whole_numbers() {
        assert_eq!(contours::format_level(1500.0), "1500");
        assert_eq!(contours::format_level(0.25), "0.25");
    }
}
