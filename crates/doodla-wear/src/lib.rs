//! The `wear` family: what time and hands do to a printed piece. Every op is a
//! filter, so it works on any layer (art on its own layer, a photo, or the whole
//! canvas) and takes `mask=` and `amount=` like every filter.
//!
//! - `scuffs`: rubbed patches of fine streaks, dark rubber scuffs, or scratches.
//! - `creases`: fold lines (half, thirds, quarters) or crumple creases with the ink
//!   cracked off along the ridge.
//! - `stains`: coffee, tea and wine rings with their dark tide lines, water stains,
//!   grease spots.
//! - `fade`: inks losing color unevenly, each dye at its own rate, paper yellowing.
//! - `foxing`: clusters of rust-brown spots.
//! - `sun_bleach`: hard fading from one side, or everywhere except where something
//!   covered the piece (a mat, a frame, a book lying on it).
//! - `edge_wear`: rounded corners, chipped edges, ink rubbed off along the edges,
//!   grime.
//! - `wear`: several of these at once, as a handled, attic, sunlit or pocket piece.
//!
//! Worn ink shows `paper_color`; with `erase=True` it leaves the layer instead, for
//! art on a layer above the paper.
//!
//! ```python
//! p.wear(style="attic", age=0.7)            # an old piece from the attic, in one call
//! p.stains("coffee", center=(300, 420))     # a coffee ring there
//! art.edge_wear(); art.creases("quarters")  # a pocket-worn card
//! ```

pub mod common;
pub mod creases;
pub mod edges;
pub mod marks;
pub mod tone;

use common::{Fbm, Grid, Reveal, rand, rgb};
use doodla_core::op::{
    DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Scalar, Value,
};
use doodla_core::{Color, Error, Field, Layer, Rect, Result, par};
use std::f64::consts::PI;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [SCUFFS, CREASES, STAINS, FADE, FOXING, SUN_BLEACH, EDGE_WEAR, WEAR] {
        reg.add(op);
    }
    // Marks are placed over the document canvas from the seed, and the noise is in
    // document coordinates, so each pixel depends only on its own point.
    for name in ["scuffs", "creases", "stains", "fade", "foxing", "sun_bleach"] {
        reg.set_reach(name, Reach::Local);
    }
    // Edge wear follows the shape of the whole layer.
    reg.set_reach("edge_wear", Reach::Fn(|_| f64::INFINITY));
    reg.set_reach("wear", Reach::Fn(|_| f64::INFINITY));
}

const FAMILY: &str = "wear";

const fn strength(default: f64) -> ParamSpec {
    ParamSpec::scalar("strength", default)
        .varying()
        .range(0.0, 2.0)
        .sweep(0.0, 1.0)
        .doc("How strong the wear is, 0..1 (a number or a Field, to wear some parts more).")
}
const fn paper_color(default: &'static str) -> ParamSpec {
    ParamSpec::color("paper_color", default).doc("Color of the bare stock that shows where ink is worn away.")
}
const fn erase() -> ParamSpec {
    ParamSpec::bool("erase", false)
        .doc("Worn ink leaves the layer (turns transparent) instead of showing paper_color: for art on a layer above the paper.")
}
const fn seed() -> ParamSpec {
    ParamSpec::seed("seed").doc("Random seed; defaults to the program seed.")
}

fn canvas(ctx: &OpCtx) -> Rect {
    if ctx.canvas.w > 0.0 { ctx.canvas } else { ctx.extent }
}

fn reveal(p: &Params) -> Reveal {
    if p.b("erase") { Reveal::Clear } else { Reveal::Paper(rgb(p.color("paper_color"))) }
}

fn strength_on(p: &Params, layer: &Layer) -> Vec<f32> {
    match p.scalar("strength") {
        Scalar::Const(k) => vec![k as f32; layer.width * layer.height],
        s => s.on_grid_of(layer),
    }
}

fn len_or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

fn scale(buf: &mut [f32], k: &[f32]) {
    for (b, k) in buf.iter_mut().zip(k) {
        *b *= *k;
    }
}

// ---------------------------------------------------------------------------
// scuffs

/// `scuffs`.
pub const SCUFFS: OpSpec = OpSpec {
    name: "scuffs",
    family: FAMILY,
    kind: OpKind::Filter,
    doc: "Scuffs: patches rubbed pale in fine parallel streaks (abrasion), dark rubber scuff marks (dark), or thin scratches (scratches), mostly running one way as a piece slides against things. Example: `p.scuffs(count=8)`; `photo.scuffs(\"scratches\", count=12)`.",
    params: &[
        ParamSpec::choice("kind", &["abrasion", "dark", "scratches"], "abrasion")
            .doc("abrasion (ink rubbed off in streaks), dark (black rubber scuffs) or scratches (fine lines)."),
        ParamSpec::int("count", 6).range(0.0, 10000.0).sweep(1.0, 20.0).doc("How many scuffs (for scratches: groups of a few lines)."),
        ParamSpec::length("size", 0.0).optional().range(1e-6, 1e9).sweep(40.0, 250.0).doc("Typical length of a scuff, document units (default 1.2 inches)."),
        ParamSpec::angle("angle", 0.0).optional().doc("Direction the scuffs run (default: one random direction for the piece, each scuff turned a little from it)."),
        strength(0.7),
        ParamSpec::color("color", "#2b2825").doc("Color of dark scuffs."),
        paper_color("#f2ecdf"),
        erase(),
        seed(),
    ],
    run: scuffs_op,
};

fn scuff_marks(
    g: &Grid,
    r: Rect,
    kind: &str,
    n: usize,
    size: f64,
    angle: Option<f64>,
    inch: f64,
    seed: u64,
) -> ScuffSet {
    let base = angle.unwrap_or_else(|| PI * rand(seed, 0, 99));
    let mut patches = Vec::new();
    let mut lines = Vec::new();
    for i in 0..n as u64 {
        let cx = r.x + r.w * rand(seed, i, 1);
        let cy = r.y + r.h * rand(seed, i, 2);
        let ang = base + 0.7 * (rand(seed, i, 3) - 0.5);
        let (sn, cs) = ang.sin_cos();
        let k = (0.55 + 0.45 * rand(seed, i, 4)) as f32;
        if kind == "scratches" {
            for j in 0..(2 + (rand(seed, i, 5) * 4.0) as u64) {
                let jj = i * 16 + j;
                let a2 = ang + 0.5 * (rand(seed, jj, 6) - 0.5);
                let (s2, c2) = a2.sin_cos();
                let len = size * (0.35 + 0.9 * rand(seed, jj, 7));
                let (ox, oy) =
                    (cx + size * 0.4 * (rand(seed, jj, 8) - 0.5), cy + size * 0.4 * (rand(seed, jj, 9) - 0.5));
                let bow = len * 0.08 * (rand(seed, jj, 10) - 0.5);
                let pts: Vec<(f64, f64)> = (0..=12)
                    .map(|q| {
                        let t = q as f64 / 12.0 - 0.5;
                        let off = bow * (1.0 - 4.0 * t * t);
                        (ox + c2 * len * t - s2 * off, oy + s2 * len * t + c2 * off)
                    })
                    .collect();
                lines.push(marks::Scratch {
                    pts,
                    width: inch / 170.0 * (0.6 + 1.2 * rand(seed, jj, 11)),
                    px: g.d,
                    k: k * (0.6 + 0.4 * rand(seed, jj, 12) as f32),
                    skip: Fbm::new(seed ^ jj ^ 0x5c1b, len * 0.15, 2.0, 0.5, g),
                });
            }
        } else {
            let a = size * 0.5 * (0.6 + 0.7 * rand(seed, i, 5));
            let dark = kind == "dark";
            let b = a * if dark { 0.14 + 0.12 * rand(seed, i, 6) } else { 0.35 + 0.3 * rand(seed, i, 6) };
            patches.push(marks::Scuff {
                c: (cx, cy),
                a,
                b,
                cos: cs,
                sin: sn,
                k,
                streaks: Fbm::new(seed ^ i ^ 0x7a3c, (b * 0.05).max(inch / 500.0), 3.0, 0.55, g),
                rim: Fbm::new(seed ^ i ^ 0x2b9d, b * 0.6, 4.0, 0.6, g),
                dark,
            });
        }
    }
    ScuffSet { patches, lines }
}

struct ScuffSet {
    patches: Vec<marks::Scuff>,
    lines: Vec<marks::Scratch>,
}

fn apply_scuffs(layer: &mut Layer, set: &ScuffSet, k: &[f32], kind: &str, color: [f32; 3], to: Reveal) {
    let g = Grid::of(layer);
    let mut acc =
        if kind == "scratches" { common::accumulate(&g, &set.lines) } else { common::accumulate(&g, &set.patches) };
    scale(&mut acc, k);
    if kind == "dark" {
        // Rubber leaves a gray-black film: denser where rubbed harder.
        let amt: Vec<f32> = acc.iter().map(|a| a.min(1.0) * 3.2).collect();
        common::stain(layer, &amt, color.map(|c| c.max(0.05)));
    } else {
        common::lift(layer, &acc, to);
    }
}

fn scuffs_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let r = canvas(ctx);
    let n = ctx.check_count("scuffs", p.i("count").max(0) as usize, 10_000)?;
    let size = len_or(p, "size", inch * 1.2);
    let angle = p.is_set("angle").then(|| p.angle("angle"));
    let kind = p.s("kind").to_string();
    let seed = p.seed("seed");
    let to = reveal(p);
    let color = rgb(p.color("color"));
    let layer = ctx.layer()?;
    let g = Grid::of(layer);
    let set = scuff_marks(&g, r, &kind, n, size, angle, inch, seed);
    let k = strength_on(p, layer);
    apply_scuffs(layer, &set, &k, &kind, color, to);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// creases

/// `creases`.
pub const CREASES: OpSpec = OpSpec {
    name: "creases",
    family: FAMILY,
    kind: OpKind::Filter,
    doc: "Worn creases: the piece folded in half, thirds, quarters or eighths and opened again, or crumpled, with the ink cracked off in a broken pale line along each ridge, a fine shadow in the fold and the two sides catching the light differently. Example: `p.creases(\"quarters\")`.",
    params: &[
        ParamSpec::choice("pattern", &["crumple", "half", "thirds", "quarters", "eighths"], "crumple")
            .doc("crumple (random creases fading out at their ends) or fold lines across the whole piece."),
        ParamSpec::int("count", 4)
            .range(0.0, 1000.0)
            .sweep(1.0, 12.0)
            .doc("Number of crumple creases (added to the folds for the fold patterns when set)."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .sweep(3.0, 20.0)
            .doc("Width of the cracked band, document units (default 1/28 inch)."),
        strength(0.8),
        ParamSpec::angle("light_angle", -0.75 * PI)
            .doc("Where the light comes from in the page plane ('-135deg', the default, is the top left)."),
        paper_color("#f2ecdf"),
        erase(),
        seed(),
    ],
    run: creases_op,
};

fn crease_list(pattern: &str, count: Option<usize>, r: Rect, seed: u64) -> Vec<creases::Crease> {
    let mut list = creases::folds(pattern, r);
    let extra = match (pattern, count) {
        ("crumple", c) => c.unwrap_or(4),
        (_, Some(c)) => c,
        _ => 0,
    };
    list.extend(creases::random(extra, r, seed));
    list
}

fn apply_creases(
    layer: &mut Layer,
    list: &[creases::Crease],
    width: f64,
    k: &[f32],
    light: f64,
    to: Reveal,
    seed: u64,
) {
    let g = Grid::of(layer);
    let fx = creases::effects(&g, list, width, k, light, seed);
    common::lift(layer, &fx.lift, to);
    common::stain(layer, &fx.dark, [0.45, 0.42, 0.38]);
    let w = layer.width;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let f = fx.light[y * w + x];
            if f != 1.0 {
                for c in 0..3 {
                    let v = row[x * 4 + c];
                    let a = row[x * 4 + 3];
                    row[x * 4 + c] = if f > 1.0 { v + (a - v) * (f - 1.0) } else { v * f };
                }
            }
        }
    });
}

fn creases_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let r = canvas(ctx);
    let count = if p.is_set("count") || p.s("pattern") == "crumple" {
        Some(ctx.check_count("creases", p.i("count").max(0) as usize, 1000)?)
    } else {
        None
    };
    let list = crease_list(p.s("pattern"), count, r, p.seed("seed"));
    let width = len_or(p, "width", inch / 28.0);
    let light = p.angle("light_angle");
    let to = reveal(p);
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let k = strength_on(p, layer);
    apply_creases(layer, &list, width, &k, light, to, seed);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// stains

/// `stains`.
pub const STAINS: OpSpec = OpSpec {
    name: "stains",
    family: FAMILY,
    kind: OpKind::Filter,
    doc: "Stains: coffee, tea and wine rings left by a cup or glass (a dark tide line at the rim, a faint mottled inside, the ring fading in places, sometimes set down twice, a few splashes), water stains with wandering tide lines, or translucent grease spots. Example: `p.stains(\"coffee\", center=(300, 420))`.",
    params: &[
        ParamSpec::choice("kind", &["coffee", "tea", "wine", "water", "grease"], "coffee").doc("What spilled."),
        ParamSpec::int("count", 0).optional().range(0.0, 1000.0).sweep(1.0, 6.0).doc("How many stains (default 1 with a center, else 2)."),
        ParamSpec::length("diameter", 0.0).optional().range(1e-6, 1e9).sweep(60.0, 300.0).doc(
            "Diameter of a ring or blot, document units (default: a mug's base, 2.8 inches, for coffee; 2.4 tea; 2.6 wine; 2.2 water; 0.7 grease).",
        ),
        ParamSpec::point("center").doc("(x, y) of the first stain; the rest are scattered at random."),
        strength(0.8),
        ParamSpec::color("color", "#000000").optional().doc("Stain color (default per kind)."),
        seed(),
    ],
    run: stains_op,
};

struct StainKind {
    color: &'static str,
    diameter: f64,
    rough: f32,
    tide: f64,
    fill: f32,
    soft: f32,
    twice: f64,
    drops: usize,
    tides: usize,
}

fn stain_kind(kind: &str) -> StainKind {
    match kind {
        "tea" => StainKind {
            color: "#b48a55",
            diameter: 2.4,
            rough: 0.05,
            tide: 0.05,
            fill: 0.35,
            soft: 0.0,
            twice: 0.3,
            drops: 2,
            tides: 1,
        },
        "wine" => StainKind {
            color: "#8a3346",
            diameter: 2.6,
            rough: 0.03,
            tide: 0.04,
            fill: 0.22,
            soft: 0.0,
            twice: 0.5,
            drops: 6,
            tides: 1,
        },
        "water" => StainKind {
            color: "#c9b48c",
            diameter: 2.2,
            rough: 0.2,
            tide: 0.018,
            fill: 0.08,
            soft: 0.0,
            twice: 0.0,
            drops: 0,
            tides: 3,
        },
        "grease" => StainKind {
            color: "#a39c91",
            diameter: 0.7,
            rough: 0.16,
            tide: 0.0,
            fill: 0.0,
            soft: 1.0,
            twice: 0.0,
            drops: 0,
            tides: 1,
        },
        _ => StainKind {
            color: "#946039",
            diameter: 2.8,
            rough: 0.025,
            tide: 0.03,
            fill: 0.16,
            soft: 0.0,
            twice: 0.6,
            drops: 4,
            tides: 1,
        },
    }
}

fn stain_marks(
    g: &Grid,
    r: Rect,
    kind: &str,
    n: usize,
    diameter: f64,
    center: Option<(f64, f64)>,
    seed: u64,
) -> Vec<marks::Ring> {
    let sk = stain_kind(kind);
    let mut out = Vec::new();
    for i in 0..n as u64 {
        let c = match (i, center) {
            (0, Some(c)) => c,
            _ => (r.x + r.w * (0.1 + 0.8 * rand(seed, i, 1)), r.y + r.h * (0.1 + 0.8 * rand(seed, i, 2))),
        };
        let rad = diameter * 0.5 * (0.92 + 0.16 * rand(seed, i, 3));
        let ring = |c: (f64, f64), rad: f64, k: f32, s: u64, tide: f64, fill: f32| marks::Ring {
            c,
            r: rad,
            rough: sk.rough,
            tide: (rad * tide).max(g.d * 0.6),
            fill,
            px: g.d,
            k,
            wander: Fbm::new(seed ^ s ^ 0x11, rad * (0.5 + sk.rough as f64 * 3.0), 3.0, 0.5, g),
            arc: Fbm::new(seed ^ s ^ 0x22, rad * 0.45, 2.0, 0.5, g),
            mottle: Fbm::new(seed ^ s ^ 0x33, rad * 0.35, 4.0, 0.55, g),
            soft: sk.soft,
        };
        for t in 0..sk.tides {
            // Water dries back in stages, each leaving its own tide line inside the last.
            let f = 1.0 - 0.18 * t as f64 * (0.8 + 0.4 * rand(seed, i * 8 + t as u64, 4));
            out.push(ring(c, rad * f, 1.0 - 0.2 * t as f32, i * 131 + t as u64, sk.tide, sk.fill));
        }
        if rand(seed, i, 5) < sk.twice {
            // Set down a second time, a little off.
            let a = 2.0 * PI * rand(seed, i, 6);
            let d = rad * (0.12 + 0.3 * rand(seed, i, 7));
            out.push(ring(
                (c.0 + a.cos() * d, c.1 + a.sin() * d),
                rad * 0.98,
                0.55,
                i * 131 + 77,
                sk.tide * 0.8,
                sk.fill * 0.3,
            ));
        }
        for j in 0..sk.drops as u64 {
            let jj = i * 64 + j;
            let a = 2.0 * PI * rand(seed, jj, 8);
            let d = rad * (1.05 + 0.6 * rand(seed, jj, 9));
            let dr = rad * (0.015 + 0.05 * rand(seed, jj, 10).powi(2));
            out.push(ring((c.0 + a.cos() * d, c.1 + a.sin() * d), dr, 0.8, jj * 7 + 5, 0.3, 0.6));
        }
    }
    out
}

fn apply_stains(layer: &mut Layer, rings: &[marks::Ring], k: &[f32], color: [f32; 3]) {
    let g = Grid::of(layer);
    let mut acc = common::accumulate(&g, rings);
    scale(&mut acc, k);
    common::stain(layer, &acc, color);
}

fn stains_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let r = canvas(ctx);
    let kind = p.s("kind").to_string();
    let sk = stain_kind(&kind);
    let center = p.point_doc("center").map(|c| (c[0], c[1]));
    let n = if p.is_set("count") {
        p.i("count").max(0) as usize
    } else if center.is_some() {
        1
    } else {
        2
    };
    let n = ctx.check_count("stains", n, 1000)?;
    let diameter = len_or(p, "diameter", inch * sk.diameter);
    let color = if p.is_set("color") { rgb(p.color("color")) } else { rgb(Color::parse(sk.color)?) };
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let g = Grid::of(layer);
    let rings = stain_marks(&g, r, &kind, n, diameter, center, seed);
    let k = strength_on(p, layer);
    apply_stains(layer, &rings, &k, color);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// fade

/// `fade`.
pub const FADE: OpSpec = OpSpec {
    name: "fade",
    family: FAMILY,
    kind: OpKind::Filter,
    doc: "Faded inks: color drains unevenly, each dye at its own rate (magenta first, then cyan, yellow last), so faded color drifts toward washed-out yellows and greens, blacks go soft brown-gray, and white paper yellows. Example: `p.fade(0.6)`.",
    params: &[
        strength(0.5),
        ParamSpec::float("yellowing", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How far the paper's white goes toward paper_color."),
        ParamSpec::float("uneven", 0.25).range(0.0, 1.0).sweep(0.0, 1.0).doc("How patchy the fading is."),
        ParamSpec::length("scale", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .sweep(50.0, 400.0)
            .doc("Size of the patches, document units (default 2.5 inches)."),
        paper_color("#efe2c6"),
        seed(),
    ],
    run: fade_op,
};

fn uneven(layer: &Layer, k: &mut [f32], amount: f32, scale: f64, seed: u64) {
    if amount <= 0.0 {
        return;
    }
    let g = Grid::of(layer);
    let n = Fbm::new(seed ^ 0xfade, scale, 4.0, 0.55, &g);
    par::rows_mut(k, g.w, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            let (px, py) = g.at(x, y);
            *v *= 1.0 + amount * 1.6 * (n.at(px, py) - 0.5);
        }
    });
}

fn fade_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let scale = len_or(p, "scale", inch * 2.5);
    let paper = rgb(p.color("paper_color"));
    let yellowing = p.f("yellowing") as f32;
    let un = p.f("uneven") as f32;
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let mut k = strength_on(p, layer);
    uneven(layer, &mut k, un, scale, seed);
    tone::fade(layer, &k, tone::INDOOR, paper, yellowing);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// foxing

/// `foxing`.
pub const FOXING: OpSpec = OpSpec {
    name: "foxing",
    family: FAMILY,
    kind: OpKind::Filter,
    doc: "Foxing: the rust-brown spots old paper grows, from fine specks to blotches with a dark core and a paler halo, gathered in clusters and thicker toward the edges. Example: `p.foxing(0.6)`.",
    params: &[
        ParamSpec::float("density", 0.5).range(0.0, 1.0).sweep(0.05, 1.0).doc("How heavily foxed, 0..1."),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .sweep(2.0, 16.0)
            .doc("Typical spot diameter, document units (default 1/22 inch); a few grow much larger."),
        ParamSpec::float("clusters", 0.6)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("0 spread evenly, 1 gathered in clusters."),
        strength(0.8),
        ParamSpec::color("color", "#9c5f36").doc("Spot color."),
        seed(),
    ],
    run: foxing_op,
};

fn spot_marks(g: &Grid, r: Rect, density: f64, size: f64, clusters: f64, inch: f64, seed: u64) -> Vec<marks::Spot> {
    let area = (r.w / inch) * (r.h / inch);
    let n = (density * density * area * 55.0).round() as usize;
    let cl = Fbm::new(seed ^ 0xc1c1, inch * 1.1, 3.0, 0.5, g);
    let mut out = Vec::with_capacity(n);
    let mut tries = 0u64;
    while out.len() < n && tries < n as u64 * 12 + 16 {
        let i = tries;
        tries += 1;
        let x = r.x + r.w * rand(seed, i, 1);
        let y = r.y + r.h * rand(seed, i, 2);
        let edge = (x - r.x).min(r.x + r.w - x).min(y - r.y).min(r.y + r.h - y);
        let c = cl.at(x, y) as f64;
        let keep =
            (1.0 - clusters) * 0.5 + clusters * ((c - 0.45) * 4.0).clamp(0.0, 1.0) + 0.6 * (-edge / (inch * 0.7)).exp();
        if rand(seed, i, 3) > keep {
            continue;
        }
        // Mostly specks, a few large blotches.
        let z = rand(seed, i, 4);
        let rad = size * 0.5 * (0.25 + 2.2 * z.powi(3)) * (0.8 + 0.4 * rand(seed, i, 5));
        out.push(marks::Spot {
            c: (x, y),
            r: rad,
            k: (0.45 + 0.55 * rand(seed, i, 6)) as f32,
            rough: Fbm::new(seed ^ i ^ 0x5907, rad * 0.6, 2.0, 0.5, g),
        });
    }
    out
}

fn apply_spots(layer: &mut Layer, spots: &[marks::Spot], k: &[f32], color: [f32; 3]) {
    let g = Grid::of(layer);
    let mut acc = common::accumulate(&g, spots);
    scale(&mut acc, k);
    common::stain(layer, &acc, color);
}

fn foxing_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let r = canvas(ctx);
    let density = p.f("density");
    let area = (r.w / inch) * (r.h / inch);
    ctx.check_count_f64(
        "foxing spots (use a lower density or a smaller canvas)",
        density * density * area * 55.0,
        2_000_000,
    )?;
    let size = len_or(p, "size", inch / 22.0);
    let color = rgb(p.color("color"));
    let clusters = p.f("clusters");
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let g = Grid::of(layer);
    let spots = spot_marks(&g, r, density, size, clusters, inch, seed);
    let k = strength_on(p, layer);
    apply_spots(layer, &spots, &k, color);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// sun_bleach

/// `sun_bleach`.
pub const SUN_BLEACH: OpSpec = OpSpec {
    name: "sun_bleach",
    family: FAMILY,
    kind: OpKind::Filter,
    doc: "Sun bleaching: years in a window, colors bleached hard on the side toward the light and less away from it, blues and reds going first, the paper browning; whatever covered part of the piece (a mat, a frame, something lying on it) leaves a crisp unfaded shape. Example: `p.sun_bleach(covered=(40, 40, 520, 720))` leaves a mat's window unfaded.",
    params: &[
        strength(0.8),
        ParamSpec::angle("light_angle", 0.0).doc("Where the light came from in the page plane (0, the default, from the right; '-90deg' from the top)."),
        ParamSpec::float("falloff", 0.7).range(0.0, 1.0).sweep(0.0, 1.0).doc("How much less the far side fades: 0 even all over, 1 the far side hardly at all."),
        ParamSpec::new("exposed", ParamKind::Any, DefaultValue::None)
            .doc("Where the light fell, as a Field (0..1) or a Layer (its alpha), instead of the gradient from light_angle."),
        ParamSpec::new("covered", ParamKind::Any, DefaultValue::None).doc(
            "What kept the light off: a rectangle (x, y, width, height), a list of them, a Field (0..1) or a Layer (its alpha). Those parts stay unfaded.",
        ),
        ParamSpec::length("edge", 0.0).optional().range(0.0, 1e9).sweep(0.0, 20.0).doc("Softness of a covered shape's edge, document units (default 1/60 inch)."),
        ParamSpec::float("yellowing", 0.6).range(0.0, 1.0).sweep(0.0, 1.0).doc("How far exposed paper goes toward paper_color."),
        paper_color("#ecdcbb"),
    ],
    run: sun_bleach_op,
};

/// A 0..1 coverage per pixel from a Field, a Layer's alpha, a rectangle or a list of
/// rectangles (soft edges `edge` wide).
fn coverage_of(v: &Value, layer: &Layer, edge: f64, who: &str) -> Result<Option<Vec<f32>>> {
    let g = Grid::of(layer);
    let rects = |list: &[Value]| -> Result<Vec<[f64; 4]>> {
        list.iter()
            .map(|it| {
                let n: Vec<f64> = match it {
                    Value::List(v) => v.iter().filter_map(Value::as_f64).collect(),
                    Value::Array(a) => a.data.iter().map(|&x| x as f64).collect(),
                    _ => Vec::new(),
                };
                if n.len() == 4 && n.iter().all(|v| v.is_finite()) {
                    Ok([n[0], n[1], n[2], n[3]])
                } else {
                    Err(Error::value(format!("{who} expects (x, y, width, height) rectangles")))
                }
            })
            .collect()
    };
    let list: Vec<[f64; 4]> = match v {
        Value::None => return Ok(None),
        Value::Field(f) => return Ok(Some(f.on_grid_of(layer).data.iter().map(|v| v.clamp(0.0, 1.0)).collect())),
        Value::Layer(l) => return Ok(Some(Field::from_alpha(l).on_grid_of(layer).data)),
        Value::List(items) if items.iter().all(|i| matches!(i, Value::List(_) | Value::Array(_))) => rects(items)?,
        Value::List(_) | Value::Array(_) => rects(std::slice::from_ref(v))?,
        v => {
            return Err(Error::type_(format!(
                "{who} expects a rectangle, a list of them, a Field or a Layer, got {}",
                v.type_name()
            )));
        }
    };
    let e = edge.max(g.d * 0.5);
    let mut out = vec![0.0f32; g.w * g.h];
    par::rows_mut(&mut out, g.w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (px, py) = g.at(x, y);
            for r in &list {
                let dx = (r[0] - px).max(px - (r[0] + r[2]));
                let dy = (r[1] - py).max(py - (r[1] + r[3]));
                let sd = dx.max(dy);
                let c = (0.5 - sd / (2.0 * e)).clamp(0.0, 1.0) as f32;
                *o = o.max(c);
            }
        }
    });
    Ok(Some(out))
}

fn sun_exposure(layer: &Layer, r: Rect, angle: f64, falloff: f32) -> Vec<f32> {
    let g = Grid::of(layer);
    let (s, c) = angle.sin_cos();
    // Project onto the light direction: 1 at the lit side, 0 at the far side.
    let corners = [(r.x, r.y), (r.x + r.w, r.y), (r.x, r.y + r.h), (r.x + r.w, r.y + r.h)];
    let proj: Vec<f64> = corners.iter().map(|q| q.0 * c + q.1 * s).collect();
    let (lo, hi) = proj.iter().fold((f64::INFINITY, f64::NEG_INFINITY), |(a, b), &v| (a.min(v), b.max(v)));
    let span = (hi - lo).max(1e-9);
    let mut out = vec![0.0f32; g.w * g.h];
    par::rows_mut(&mut out, g.w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (px, py) = g.at(x, y);
            let t = (((px * c + py * s) - lo) / span) as f32;
            *o = 1.0 - falloff * (1.0 - t * t * (3.0 - 2.0 * t));
        }
    });
    out
}

fn sun_bleach_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let r = canvas(ctx);
    let edge = len_or(p, "edge", inch / 60.0);
    let paper = rgb(p.color("paper_color"));
    let yellowing = p.f("yellowing") as f32;
    let angle = p.angle("light_angle");
    let falloff = p.f("falloff") as f32;
    let exposed_v = p.get("exposed").clone();
    let covered_v = p.get("covered").clone();
    let layer = ctx.layer()?;
    let mut k = strength_on(p, layer);
    let exposed = match coverage_of(&exposed_v, layer, edge, "exposed")? {
        Some(e) => e,
        None => sun_exposure(layer, r, angle, falloff),
    };
    let covered = coverage_of(&covered_v, layer, edge, "covered")?;
    for (i, v) in k.iter_mut().enumerate() {
        *v *= exposed[i];
        if let Some(c) = &covered {
            *v *= 1.0 - c[i];
        }
    }
    tone::fade(layer, &k, tone::SUN, paper, yellowing);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// edge_wear

/// `edge_wear`.
pub const EDGE_WEAR: OpSpec = OpSpec {
    name: "edge_wear",
    family: FAMILY,
    kind: OpKind::Filter,
    doc: "Edge wear: corners rounded off, small chips bitten out of the edge, ink rubbed pale in a band along the edges (worst at the corners), and grime where hands hold it. Follows the layer's rectangle when it is opaque, else the outline of what is on it. Example: `p.edge_wear()`; `p.edge_wear(rounding=\"0.2in\", chips=0.8)`.",
    params: &[
        ParamSpec::length("width", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .sweep(3.0, 30.0)
            .doc("Width of the rubbed band, document units (default 1/16 inch)."),
        strength(0.8),
        ParamSpec::length("rounding", 0.0)
            .optional()
            .range(0.0, 1e9)
            .sweep(0.0, 30.0)
            .doc("Corner radius for an opaque sheet, document units (default 1/14 inch)."),
        ParamSpec::float("chips", 0.4).range(0.0, 1.0).sweep(0.0, 1.0).doc("How many chips and nicks along the edge."),
        ParamSpec::float("soil", 0.3).range(0.0, 1.0).sweep(0.0, 1.0).doc("Grime along the edges."),
        ParamSpec::color("soil_color", "#6a5a48").doc("Grime color."),
        paper_color("#f2ecdf"),
        erase(),
        seed(),
    ],
    run: edge_wear_op,
};

fn apply_edge_wear(layer: &mut Layer, s: &edges::EdgeWear, k: &[f32], soil_color: [f32; 3], to: Reveal) {
    let fx = edges::edge_wear(layer, s);
    let mut lift = fx.lift;
    scale(&mut lift, k);
    common::lift(layer, &lift, to);
    let mut grime = fx.grime;
    scale(&mut grime, k);
    common::stain(layer, &grime, soil_color);
    let w = layer.width;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let keep = fx.keep[y * w + x];
            if keep < 1.0 {
                for v in &mut row[x * 4..x * 4 + 4] {
                    *v *= keep;
                }
            }
        }
    });
}

fn edge_settings(p: &Params, inch: f64) -> edges::EdgeWear {
    edges::EdgeWear {
        width: len_or(p, "width", inch / 16.0),
        rounding: len_or(p, "rounding", inch / 14.0),
        chips: p.f("chips") as f32,
        soil: p.f("soil") as f32,
        seed: p.seed("seed"),
    }
}

fn edge_wear_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let s = edge_settings(p, ctx.inch);
    let to = reveal(p);
    let soil = rgb(p.color("soil_color"));
    let layer = ctx.layer()?;
    let k = strength_on(p, layer);
    apply_edge_wear(layer, &s, &k, soil, to);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// wear

/// `wear`.
pub const WEAR: OpSpec = OpSpec {
    name: "wear",
    family: FAMILY,
    kind: OpKind::Filter,
    doc: "Wear and aging in one call: handled (rubbed edges and corners, scuffs, a few creases, light fading), attic (faded and yellowed, foxed, a water stain, soft edges), sunlit (bleached from one side), or pocket (folded in quarters, worn soft along the folds and edges, scuffed). `age` sets how far it has gone. Example: `p.wear(style=\"attic\", age=0.7)`.",
    params: &[
        ParamSpec::choice("style", &["handled", "attic", "sunlit", "pocket"], "handled")
            .doc("The life the piece has had."),
        ParamSpec::float("age", 0.6).range(0.0, 1.0).sweep(0.1, 1.0).doc("How worn, 0 new to 1 very old."),
        ParamSpec::angle("light_angle", 0.0)
            .doc("For sunlit: where the light came from (0, the default, from the right)."),
        paper_color("#efe4cb"),
        erase(),
        seed(),
    ],
    run: wear_op,
};

fn wear_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let r = canvas(ctx);
    let style = p.s("style").to_string();
    let age = p.f("age") as f32;
    let paper = rgb(p.color("paper_color"));
    let to = reveal(p);
    let seed = p.seed("seed");
    let light = p.angle("light_angle");
    let layer = ctx.layer()?;
    let g = Grid::of(layer);
    let n = layer.width * layer.height;
    let k = |v: f32| vec![v; n];
    let edge =
        |rounding: f64, chips: f32, soil: f32| edges::EdgeWear { width: inch / 10.0, rounding, chips, soil, seed };
    let soil_c = [0.42, 0.35, 0.28];
    match style.as_str() {
        "attic" => {
            let mut f = k(0.75 * age);
            uneven(layer, &mut f, 0.35, inch * 2.5, seed);
            tone::fade(layer, &f, tone::INDOOR, paper, 0.9);
            let rings = stain_marks(&g, r, "water", 1, inch * 2.6, None, seed ^ 0x77);
            apply_stains(layer, &rings, &k(0.7 * age), rgb(Color::parse("#c4ab80")?));
            let spots = spot_marks(&g, r, (0.75 * age) as f64, inch / 22.0, 0.7, inch, seed);
            apply_spots(layer, &spots, &k(0.85), rgb(Color::parse("#9c5f36")?));
            apply_edge_wear(layer, &edge(inch / 20.0, 0.25 * age, 0.25), &k(0.6 * age), soil_c, to);
        }
        "sunlit" => {
            let mut f = sun_exposure(layer, r, light, 0.75);
            f.iter_mut().for_each(|v| *v *= 0.95 * age);
            tone::fade(layer, &f, tone::SUN, paper, 0.7);
            let mut g2 = k(0.25 * age);
            uneven(layer, &mut g2, 0.3, inch * 2.0, seed);
            tone::fade(layer, &g2, tone::INDOOR, paper, 0.4);
            apply_edge_wear(layer, &edge(inch / 18.0, 0.2, 0.15), &k(0.5 * age), soil_c, to);
        }
        "pocket" => {
            let mut f = k(0.35 * age);
            uneven(layer, &mut f, 0.3, inch * 2.0, seed);
            tone::fade(layer, &f, tone::INDOOR, paper, 0.5);
            let list = crease_list("quarters", Some(2), r, seed);
            apply_creases(layer, &list, inch / 32.0, &k(0.95 * age.sqrt()), -0.75 * PI, to, seed);
            let set = scuff_marks(&g, r, "abrasion", 7, inch * 1.3, None, inch, seed);
            apply_scuffs(layer, &set, &k(0.6 * age), "abrasion", [0.0; 3], to);
            apply_edge_wear(layer, &edge(inch / 7.0, 0.6 * age, 0.5), &k(0.9 * age.sqrt()), soil_c, to);
        }
        _ => {
            let mut f = k(0.25 * age);
            uneven(layer, &mut f, 0.25, inch * 2.0, seed);
            tone::fade(layer, &f, tone::INDOOR, paper, 0.4);
            let list = crease_list("crumple", Some(3), r, seed);
            apply_creases(layer, &list, inch / 50.0, &k(0.6 * age), -0.75 * PI, to, seed);
            let set = scuff_marks(&g, r, "abrasion", 5, inch * 1.1, None, inch, seed);
            apply_scuffs(layer, &set, &k(0.55 * age), "abrasion", [0.0; 3], to);
            let spots = spot_marks(&g, r, (0.25 * age) as f64, inch / 26.0, 0.6, inch, seed);
            apply_spots(layer, &spots, &k(0.6), rgb(Color::parse("#9c5f36")?));
            apply_edge_wear(layer, &edge(inch / 12.0, 0.4 * age, 0.45), &k(0.85 * age.sqrt()), soil_c, to);
        }
    }
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target};

    fn run(op: &str, layer: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let r = layer.extent();
        let env = Env { density: layer.density, inch: 100.0, extent: r, canvas: r, seed: 3 };
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call(op, Target::Layer(layer), args, env).unwrap();
    }

    fn ink(n: usize) -> Layer {
        Layer::filled(n, n, 1.0, Color::rgb(0.1, 0.15, 0.4))
    }

    #[test]
    fn fade_lightens_and_keeps_the_layer_valid() {
        let mut l = ink(64);
        run("fade", &mut l, vec![("strength", Value::Float(1.0)), ("uneven", Value::Float(0.0))]);
        let p = l.pixel(10, 10);
        assert!(p[0] > 0.1 && p[2] > 0.4, "{p:?}");
        assert!(p.iter().all(|v| v.is_finite() && *v <= 1.0));
    }

    #[test]
    fn stains_darken_only() {
        let mut l = Layer::filled(200, 200, 1.0, Color::WHITE);
        run(
            "stains",
            &mut l,
            vec![
                ("center", Value::List(vec![Value::Float(100.0), Value::Float(100.0)])),
                ("diameter", Value::Float(120.0)),
            ],
        );
        let min = l.data.chunks_exact(4).map(|p| p[0]).fold(1.0f32, f32::min);
        assert!(min < 0.85);
        assert!(l.data.chunks_exact(4).all(|p| p[0] <= 1.0 + 1e-6));
    }

    #[test]
    fn edge_wear_rounds_the_corners_off() {
        let mut l = ink(100);
        run("edge_wear", &mut l, vec![("rounding", Value::Float(20.0)), ("chips", Value::Float(0.0))]);
        assert!(l.pixel(0, 0)[3] < 0.01);
        assert!(l.pixel(50, 50)[3] > 0.99);
    }

    #[test]
    fn every_style_of_wear_runs() {
        for s in ["handled", "attic", "sunlit", "pocket"] {
            let mut l = ink(96);
            run("wear", &mut l, vec![("style", Value::Str(s.into()))]);
            assert!(l.data.iter().all(|v| v.is_finite()));
        }
    }
}
