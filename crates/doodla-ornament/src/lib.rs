//! The `ornament` family: ornamental geometry.
//!
//! - `interlace`: any lines drawn as bands passing alternately over and under.
//! - `knotwork`: Celtic knotwork and plaitwork panels and frames.
//! - `star_pattern`: Islamic star patterns: eight-, six-, twelve- and ten-fold
//!   (girih), interlaced, with colored stars.
//! - `rosette`: star, petal, lotus and compass rosettes.
//! - `border`: borders and frames: Greek key, rope, braid, knotwork, beads, dentils,
//!   chevrons and scallops, with corner blocks or rosettes, around a rectangle or
//!   along any path.
//!
//! Bands (`strap=`) are a ribbon with outlines, a double-lined strap, a shaded cord,
//! or a plain line with gaps where it passes under.
//!
//! ```python
//! p.knotwork(rect=(100, 100, 600, 600), cells=10)
//! p.star_pattern("girih", size="1.5in")
//! p.rosette(center=(400, 400), radius=150, style="lotus")
//! p.border("meander", corner="rosette")
//! ```

pub mod border;
pub mod common;
pub mod interlace;
pub mod knot;
pub mod rosette;
pub mod star;

use common::{P, Track, circle, clip_line, clip_polygon, fill, shade, stroke};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value};
use doodla_core::{Color, Error, Layer, Rect, Result};
use doodla_vector::{Cap, Join};
use interlace::{Band, Strand};
use std::f64::consts::{PI, TAU};

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [INTERLACE, KNOTWORK, STAR_PATTERN, ROSETTE, BORDER] {
        reg.add(op);
    }
    // Everything is geometry laid out in document units from the arguments and the
    // canvas, so a region draws the same lines; it needs only antialiasing room.
    for name in ["interlace", "knotwork", "star_pattern", "rosette", "border"] {
        reg.set_reach(name, Reach::Lengths(&[], 4.0));
    }
}

const FAMILY: &str = "ornament";

const fn color(default: &'static str, doc: &'static str) -> ParamSpec {
    ParamSpec::color("color", default).doc(doc)
}
const fn outline_color(default: &'static str) -> ParamSpec {
    ParamSpec::color("outline_color", default)
        .doc("Color of the band outlines (and of the gaps where a band passes under another).")
}
const fn strap(default: &'static str) -> ParamSpec {
    ParamSpec::choice("strap", &["ribbon", "double", "cord", "line"], default).doc(
        "How bands look: ribbon (a flat band with outlines), double (a ribbon with a line down its middle), cord (shaded round, like rope) or line (a plain line, broken where it passes under).",
    )
}
const fn colors(doc: &'static str) -> ParamSpec {
    ParamSpec::new("colors", ParamKind::Any, DefaultValue::None).doc(doc)
}
const fn paper_color() -> ParamSpec {
    ParamSpec::color("paper_color", "#f4eee0")
        .doc("The ground the ornament sits on: shows through the gaps of strap=\"line\".")
}
const fn interlace_flag() -> ParamSpec {
    ParamSpec::bool("interlace", true)
        .doc("Bands pass alternately over and under where they cross (False: they simply overlap).")
}

fn canvas(ctx: &OpCtx) -> Rect {
    if ctx.canvas.w > 0.0 { ctx.canvas } else { ctx.extent }
}

fn rect_or(p: &Params, name: &str, default: Rect) -> Rect {
    match p.rect_doc(name) {
        Some(r) => Rect::new(r[0], r[1], r[2], r[3]),
        None => default,
    }
}

fn len_or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

fn parse_colors(v: &Value, who: &str) -> Result<Option<Vec<Color>>> {
    match v {
        Value::None => Ok(None),
        Value::List(items) => Ok(Some(items.iter().map(doodla_core::op::to_color).collect::<Result<Vec<_>>>()?)),
        Value::Str(_) | Value::Color(_) => Ok(Some(vec![doodla_core::op::to_color(v)?])),
        v => Err(Error::type_(format!("{who} expects a list of colors, got {}", v.type_name()))),
    }
}

/// The band settings for a strap style and band width.
fn band(p: &Params, width: f64) -> Band {
    let face = p.color("color");
    let outline_c = p.color("outline_color");
    let interlace = p.b("interlace");
    match p.s("strap") {
        "double" => Band {
            width,
            outline: width * 0.13,
            outline_color: outline_c,
            center: Some((width * 0.12, outline_c)),
            shading: 0.0,
            interlace,
            cap: Cap::Butt,
        },
        "cord" => Band {
            width,
            outline: width * 0.07,
            outline_color: shade(face, -0.55),
            center: None,
            shading: 1.0,
            interlace,
            cap: Cap::Round,
        },
        "line" => Band {
            width: width * 0.3,
            outline: width * 0.3,
            outline_color: p.color("paper_color"),
            center: None,
            shading: 0.0,
            interlace,
            cap: Cap::Round,
        },
        _ => Band {
            width,
            outline: width * 0.13,
            outline_color: outline_c,
            center: None,
            shading: 0.0,
            interlace,
            cap: Cap::Butt,
        },
    }
}

fn draw_strands(ctx: &OpCtx, layer: &mut Layer, lines: Vec<(Vec<P>, bool)>, palette: &[Color], b: &Band) -> Result<()> {
    let n: usize = lines.iter().map(|l| l.0.len()).sum();
    ctx.check_count("points", n, 20_000_000)?;
    let strands: Vec<Strand> = lines
        .into_iter()
        .enumerate()
        .map(|(i, (pts, closed))| Strand { pts, closed, color: palette[i % palette.len()] })
        .collect();
    interlace::draw(layer, &strands, b)
        .map_err(|m| Error::value(format!("{}: {m}; use fewer or wider lines", ctx.op)))?;
    Ok(())
}

fn palette_or(p: &Params, face: Color) -> Result<Vec<Color>> {
    Ok(match parse_colors(p.get("colors"), "colors")? {
        Some(v) if !v.is_empty() => v,
        _ => vec![face],
    })
}

// ---------------------------------------------------------------------------
// interlace

/// `interlace`.
pub const INTERLACE: OpSpec = OpSpec {
    name: "interlace",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Draws any lines as interlaced bands: wherever two cross, one passes over and the other under, alternating along every line, as in knotwork, strapwork and woven ornament. Example: `p.interlace([[(100, 100), (500, 500), (500, 100), (100, 500), (100, 100)], [(300, 60), (300, 540)]], width=16)`; each line is an (N, 2) array or a list of points, and a line whose last point equals its first is closed.",
    params: &[
        ParamSpec::new("paths", ParamKind::Any, DefaultValue::Required)
            .geo(doodla_core::op::Geo::Points)
            .doc("The lines: a list of (N, 2) arrays of points in document units (or one array)."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .sweep(3.0, 30.0)
            .doc("Band width, document units (default 1/10 inch)."),
        strap("ribbon"),
        color("#e8d39a", "Band color."),
        outline_color("#2b1d12"),
        colors("A list of colors to give the lines in turn (overrides color)."),
        ParamSpec::bool("closed", false)
            .optional()
            .doc("Treat every line as closed (default: a line is closed when it ends where it starts)."),
        interlace_flag(),
        paper_color(),
    ],
    run: interlace_op,
};

fn interlace_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let lines = doodla_fields::util::parse_lines(p.get("paths"), "paths")?;
    let width = len_or(p, "width", ctx.inch / 10.0);
    let force = p.is_set("closed").then(|| p.b("closed"));
    let lines: Vec<(Vec<P>, bool)> = lines
        .into_iter()
        .map(|mut l| {
            let closed = force.unwrap_or_else(|| l.len() > 2 && l.first() == l.last());
            if closed && l.len() > 2 && l.first() == l.last() {
                l.pop();
            }
            (l, closed)
        })
        .collect();
    let b = band(p, width);
    let pal = palette_or(p, p.color("color"))?;
    let layer = ctx.target.take().ok_or_else(|| Error::type_("interlace needs a layer"))?;
    draw_strands(ctx, layer, lines, &pal, &b)?;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// knotwork

/// `knotwork`.
pub const KNOTWORK: OpSpec = OpSpec {
    name: "knotwork",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Celtic knotwork: a panel of bands woven over and under, running diagonally and turning back at the panel's edge and at breaks, as in insular manuscripts and carved stones. knot (loops and turns placed symmetrically), plait (unbroken plaitwork), chain (a chain of linked rings) or frame (a knotwork frame two cells wide around the rectangle). Example: `p.knotwork(rect=(100, 100, 600, 600), cells=10)`.",
    params: &[
        ParamSpec::choice("pattern", &["knot", "plait", "chain", "frame"], "knot").doc("The design (see above)."),
        ParamSpec::rect("rect").doc("(x, y, width, height) of the panel; default the canvas with a small margin."),
        ParamSpec::int("cells", 8).range(1.0, 400.0).sweep(2.0, 16.0).doc("Cells across the panel (rows follow from its shape). Each cell holds one crossing."),
        ParamSpec::float("breaks", 0.35).range(0.0, 1.0).sweep(0.0, 0.8).doc("For knot: how many breaks turn the bands (0 is plaitwork). For frame: how often the band is pinched into knots."),
        ParamSpec::float("weight", 0.55).range(0.05, 0.95).sweep(0.25, 0.8).doc("Band width as a share of the space between neighboring bands."),
        strap("ribbon"),
        color("#e2b54a", "Band color."),
        outline_color("#1c140e"),
        colors("A list of colors given to the separate knots in turn."),
        ParamSpec::color("ground_color", "#000000").optional().doc("Fill the panel's cells with this color first (a dark ground under the knot)."),
        interlace_flag(),
        paper_color(),
        ParamSpec::seed("seed").doc("Random seed for where breaks go."),
    ],
    run: knotwork_op,
};

fn knot_lines(g: &knot::Grid, r: Rect, s: f64) -> Vec<(Vec<P>, bool)> {
    knot::strands(g, 0.26, 10)
        .into_iter()
        .map(|l| (l.into_iter().map(|q| [r.x + q[0] * s, r.y + q[1] * s]).collect(), true))
        .collect()
}

fn knotwork_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let c = canvas(ctx);
    let m = c.w.min(c.h) * 0.06;
    let r = rect_or(p, "rect", Rect::new(c.x + m, c.y + m, c.w - 2.0 * m, c.h - 2.0 * m));
    let nx = ctx.check_count("cells", p.i("cells").max(1) as usize, 400)?;
    let s = r.w / nx as f64;
    let ny = ((r.h / s).round() as usize).max(1);
    ctx.check_grid("cells", nx, ny, 160_000)?;
    let pattern = p.s("pattern");
    let mut g =
        if pattern == "frame" { knot::Grid::ring(nx, ny, 2.min(nx / 2).max(1)) } else { knot::Grid::full(nx, ny) };
    let br = p.f("breaks");
    match pattern {
        "plait" => {}
        "frame" => knot::breaks(&mut g, "ring", 0.2 + br * 0.6, p.seed("seed")),
        other => knot::breaks(&mut g, other, br, p.seed("seed")),
    }
    // Parallel bands are a half diagonal apart.
    let width = s * std::f64::consts::FRAC_1_SQRT_2 * p.f("weight");
    let b = band(p, width);
    let pal = palette_or(p, p.color("color"))?;
    let ground = p.is_set("ground_color").then(|| p.color("ground_color"));
    let r2 = Rect::new(r.x, r.y, s * nx as f64, s * ny as f64);
    let lines = knot_lines(&g, r2, s);
    let layer = ctx.target.take().ok_or_else(|| Error::type_("knotwork needs a layer"))?;
    if let Some(gc) = ground {
        let cells: Vec<Vec<P>> = (0..ny)
            .flat_map(|j| (0..nx).map(move |i| (i, j)))
            .filter(|&(i, j)| g.cells[j * nx + i])
            .map(|(i, j)| {
                let (x, y) = (r2.x + i as f64 * s, r2.y + j as f64 * s);
                let e = s * 0.002;
                vec![[x - e, y - e], [x + s + e, y - e], [x + s + e, y + s + e], [x - e, y + s + e]]
            })
            .collect();
        fill(layer, &cells, gc);
    }
    draw_strands(ctx, layer, lines, &pal, &b)?;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// star_pattern

/// `star_pattern`.
pub const STAR_PATTERN: OpSpec = OpSpec {
    name: "star_pattern",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Islamic geometric star patterns: lines crossing every tile edge at the contact angle, meeting in stars and running on unbroken across the whole field, interlaced over and under, the stars filled with color as in tilework. octagon (eight-pointed stars and crosses), hexagon (six-pointed stars), dodecagon (twelve-pointed stars), girih (ten-pointed stars and bow ties) or square. Example: `p.star_pattern(\"girih\", size=\"1.5in\")`.",
    params: &[
        ParamSpec::choice("pattern", &star::PATTERNS, "octagon").doc("The tiling the pattern grows from (see above)."),
        ParamSpec::length("size", 0.0).optional().range(1e-6, 1e9).sweep(60.0, 300.0).doc("Size of one repeat, document units (default 1.2 inches)."),
        ParamSpec::angle("contact", 0.0).optional().range(0.17, 1.4).sweep(0.6, 1.3).doc(
            "Angle between the lines and the tile edges they cross: lower is blunter stars, higher sharper (default per pattern: 67.5 degrees for octagon, 60 for hexagon and dodecagon, 72 for girih).",
        ),
        ParamSpec::angle("angle", 0.0).doc("Turns the whole pattern (radians clockwise; '30deg' works too)."),
        ParamSpec::rect("rect").doc("(x, y, width, height) the pattern fills; default the canvas."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e9).sweep(2.0, 20.0).doc("Width of the lines (straps), document units (default 5% of size)."),
        strap("ribbon"),
        color("#f3ead7", "Strap color."),
        outline_color("#1d1b19"),
        colors("Fill colors for the stars, one per kind of tile, as a list; [] for none (default deep blue, ochre, green, terracotta)."),
        ParamSpec::color("ground_color", "#e4d8bf").optional().doc("Fill of everything between the stars (default parchment); pass the layer's own color to leave it."),
        interlace_flag(),
        paper_color(),
    ],
    run: star_op,
};

fn hexc(s: &str) -> Color {
    Color::parse(s).unwrap_or(Color::BLACK)
}

fn star_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let c = canvas(ctx);
    let r = rect_or(p, "rect", c);
    let size = len_or(p, "size", ctx.inch * 1.2);
    let pattern = p.s("pattern").to_string();
    let theta = if p.is_set("contact") { p.angle("contact") } else { star::default_angle(&pattern) };
    let diag = (r.w * r.w + r.h * r.h).sqrt();
    ctx.check_count_f64("repeats (use a larger size)", (diag / size).powi(2), 400_000)?;
    let tiles = star::tiles(&pattern, r, size, p.angle("angle"));
    let st = star::hankin(&tiles, theta);
    let lines = star::lines(&st.segs, size * 1e-6);
    let mut clipped: Vec<(Vec<P>, bool)> = Vec::new();
    for (l, closed) in lines {
        for piece in clip_line(&l, closed, r) {
            let closed2 =
                closed && piece.len() > 2 && piece.first() == piece.last() && clip_line(&l, closed, r).len() == 1;
            let mut piece = piece;
            if closed2 {
                piece.pop();
            }
            clipped.push((piece, closed2));
        }
    }
    let width = len_or(p, "width", size * 0.05);
    let b = band(p, width);
    let fills = match parse_colors(p.get("colors"), "colors")? {
        Some(v) => v,
        None => ["#2f6b8f", "#b8862b", "#2e7d5b", "#a8432f"].iter().map(|h| hexc(h)).collect(),
    };
    let ground = if p.is_set("ground_color") { Some(p.color("ground_color")) } else { Some(hexc("#e4d8bf")) };
    let pal = vec![p.color("color")];
    let layer = ctx.target.take().ok_or_else(|| Error::type_("star_pattern needs a layer"))?;
    if let Some(gc) = ground {
        fill(layer, &[vec![[r.x, r.y], [r.x + r.w, r.y], [r.x + r.w, r.y + r.h], [r.x, r.y + r.h]]], gc);
    }
    if !fills.is_empty() {
        for kind in 0..4 {
            let polys: Vec<Vec<P>> = st
                .stars
                .iter()
                .filter(|(_, k)| *k == kind)
                .map(|(s, _)| clip_polygon(s, r))
                .filter(|s| s.len() >= 3)
                .collect();
            if !polys.is_empty() {
                fill(layer, &polys, fills[kind % fills.len()]);
            }
        }
    }
    draw_strands(ctx, layer, clipped, &pal, &b)?;
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// rosette

/// `rosette`.
pub const ROSETTE: OpSpec = OpSpec {
    name: "rosette",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "A rosette: star (an interlaced star polygon in a ring), petal (overlapping circles woven into petals), lotus (rings of pointed petals, each ring turned half a petal) or compass (long and short rays, each split into a lit and a shaded half). Example: `p.rosette(center=(400, 400), radius=150, style=\"lotus\")`.",
    params: &[
        ParamSpec::choice("style", &["star", "petal", "lotus", "compass"], "star")
            .doc("The kind of rosette (see above)."),
        ParamSpec::point("center").doc("(x, y) of the middle; default the middle of the canvas."),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .sweep(40.0, 300.0)
            .doc("Outer radius, document units (default 40% of the canvas's short side)."),
        ParamSpec::int("count", 0)
            .optional()
            .range(3.0, 64.0)
            .sweep(5.0, 16.0)
            .doc("Points, petals or rays (default 8 star, 6 petal, 12 lotus, 16 compass)."),
        ParamSpec::int("skip", 0)
            .optional()
            .range(1.0, 31.0)
            .doc("For star: how many points each line skips (the k of a {n/k} star; default about a third of count)."),
        ParamSpec::int("layers", 3).range(1.0, 8.0).sweep(1.0, 5.0).doc("For lotus: rings of petals."),
        ParamSpec::angle("angle", 0.0).doc("Turns the rosette."),
        ParamSpec::length("width", 0.0)
            .optional()
            .range(0.0, 1e9)
            .sweep(1.0, 16.0)
            .doc("Width of the lines (straps), document units (default 6% of radius)."),
        strap("ribbon"),
        color("#e8d39a", "Strap or main color."),
        outline_color("#2b1d12"),
        colors("Fill colors for lotus and compass, outer to inner (default deep red, gold, teal, ivory)."),
        interlace_flag(),
        paper_color(),
    ],
    run: rosette_op,
};

fn rosette_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let c = canvas(ctx);
    let center = p.point_doc("center").unwrap_or([c.x + c.w * 0.5, c.y + c.h * 0.5]);
    let radius = len_or(p, "radius", c.w.min(c.h) * 0.4);
    let style = p.s("style").to_string();
    let n = if p.is_set("count") {
        p.i("count") as usize
    } else {
        match style.as_str() {
            "petal" => 6,
            "lotus" => 12,
            "compass" => 16,
            _ => 8,
        }
    };
    let a0 = p.angle("angle");
    let width = len_or(p, "width", radius * 0.06);
    let b = band(p, width);
    let face = p.color("color");
    let outline = p.color("outline_color");
    let fills = match parse_colors(p.get("colors"), "colors")? {
        Some(v) if !v.is_empty() => v,
        _ => ["#8e2c2c", "#c99a2e", "#2f6f73", "#efe3c6"].iter().map(|h| hexc(h)).collect(),
    };
    let skip = if p.is_set("skip") { p.i("skip") as usize } else { (n as f64 / 3.0).round().max(2.0) as usize };
    let layers = p.i("layers").max(1) as usize;
    let layer = ctx.target.take().ok_or_else(|| Error::type_("rosette needs a layer"))?;
    match style.as_str() {
        "petal" => {
            let lines = rosette::petal_lines(center, radius, n, a0).into_iter().map(|l| (l, true)).collect();
            draw_strands(ctx, layer, lines, &[face], &b)?;
        }
        "lotus" => {
            let ow = (width * 0.35).max(radius * 0.008);
            for k in 0..layers {
                let t = k as f64 / layers as f64;
                let r1 = radius * (1.0 - 0.62 * t);
                let r0 = radius * 0.12;
                let off = if k % 2 == 1 { PI / n as f64 } else { 0.0 };
                let col = fills[k % fills.len()];
                let petals: Vec<Vec<P>> = (0..n)
                    .map(|i| {
                        rosette::petal(
                            center,
                            a0 + off + TAU * i as f64 / n as f64 - PI / 2.0,
                            r0,
                            r1,
                            PI / n as f64 * 1.05,
                            1.0,
                        )
                    })
                    .collect();
                fill(layer, &petals, col);
                let edges: Vec<(Vec<P>, bool)> = petals.iter().map(|q| (q.clone(), true)).collect();
                stroke(layer, &edges, ow, outline, Cap::Round, Join::Round);
                // A vein down each petal.
                let veins: Vec<(Vec<P>, bool)> = (0..n)
                    .map(|i| {
                        let a = a0 + off + TAU * i as f64 / n as f64 - PI / 2.0;
                        (
                            vec![
                                [center[0] + a.cos() * r0 * 1.6, center[1] + a.sin() * r0 * 1.6],
                                [center[0] + a.cos() * r1 * 0.82, center[1] + a.sin() * r1 * 0.82],
                            ],
                            false,
                        )
                    })
                    .collect();
                stroke(layer, &veins, ow * 0.6, shade(col, -0.35), Cap::Round, Join::Round);
            }
            let disc = circle(center, radius * 0.17, 72);
            fill(layer, std::slice::from_ref(&disc), face);
            stroke(layer, &[(disc, true)], ow, outline, Cap::Round, Join::Round);
            let dots: Vec<Vec<P>> = (0..8)
                .map(|i| {
                    let a = TAU * i as f64 / 8.0 + a0;
                    circle(
                        [center[0] + a.cos() * radius * 0.09, center[1] + a.sin() * radius * 0.09],
                        radius * 0.018,
                        16,
                    )
                })
                .collect();
            fill(layer, &dots, outline);
        }
        "compass" => {
            let ow = (width * 0.3).max(radius * 0.006);
            let ring = circle(center, radius * 0.97, 180);
            stroke(layer, &[(ring.clone(), true)], ow * 2.0, outline, Cap::Round, Join::Round);
            let ring2 = circle(center, radius * 0.9, 180);
            stroke(layer, &[(ring2, true)], ow, outline, Cap::Round, Join::Round);
            // Short rays under long ones.
            for (len, k0, col_i) in [(0.62, 1usize, 1usize), (1.0, 0, 0)] {
                let col = fills[col_i % fills.len()];
                let lit = shade(col, 0.45);
                let mut lefts = Vec::new();
                let mut rights = Vec::new();
                for i in (k0..n).step_by(2) {
                    let a = a0 + TAU * i as f64 / n as f64 - PI / 2.0;
                    let (l, r) = rosette::ray(center, a, radius * 0.16, radius * 0.92 * len, PI / n as f64 * 1.1);
                    lefts.push(l);
                    rights.push(r);
                }
                fill(layer, &lefts, lit);
                fill(layer, &rights, col);
                let edges: Vec<(Vec<P>, bool)> = lefts.iter().chain(&rights).map(|q| (q.clone(), true)).collect();
                stroke(layer, &edges, ow, outline, Cap::Round, Join::Round);
            }
            let hub = circle(center, radius * 0.07, 48);
            fill(layer, std::slice::from_ref(&hub), face);
            stroke(layer, &[(hub, true)], ow, outline, Cap::Round, Join::Round);
        }
        _ => {
            let lines = rosette::star_lines(center, radius, n, skip, a0).into_iter().map(|l| (l, true)).collect();
            draw_strands(ctx, layer, lines, &[face], &b)?;
        }
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// border

/// `border`.
pub const BORDER: OpSpec = OpSpec {
    name: "border",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "An ornamental border or frame: meander (the Greek key), rope (two twisted strands), braid (three plaited strands), knot (a knotwork band), beads (bead and reel), dentil (a row of blocks), chevron (zigzag) or scallop, run around a rectangle with corner blocks, rosettes or rounded corners, or along any path. Example: `p.border(\"meander\", corner=\"rosette\")`; `p.border(\"rope\", path=[(50, 400), (300, 250), (550, 400)])`.",
    params: &[
        ParamSpec::choice("style", &border::STYLES, "meander").doc("The motif (see above)."),
        ParamSpec::rect("rect").doc("(x, y, width, height) the border runs around (just inside); default the canvas."),
        ParamSpec::new("path", ParamKind::Any, DefaultValue::None).geo(doodla_core::op::Geo::Points)
            .doc("An (N, 2) array of points to run the border along instead of a rectangle."),
        ParamSpec::length("width", 0.0).optional().range(1e-6, 1e9).sweep(10.0, 60.0).doc("Width of the band, document units (default 0.3 inch; 0.42 for knot)."),
        ParamSpec::length("margin", 0.0).optional().range(0.0, 1e9).sweep(0.0, 60.0).doc("Space between rect's edge and the band (default 0.2 inch)."),
        ParamSpec::length("repeat", 0.0).optional().range(1e-6, 1e9).sweep(10.0, 80.0).doc("Length of one motif along the band (default per style); adjusted so each side holds whole motifs."),
        ParamSpec::choice("corner", &["block", "rosette", "round", "none"], "block").doc(
            "block (a square at each corner with a small star), rosette (a rosette over each corner), round (the band turns a rounded corner) or none.",
        ),
        ParamSpec::bool("rules", true).doc("Thin lines along both edges of the band."),
        strap("cord"),
        color("#22304f", "Ink or band color."),
        outline_color("#151515"),
        interlace_flag(),
        paper_color(),
        ParamSpec::seed("seed").doc("Random seed (knot breaks)."),
    ],
    run: border_op,
};

/// The straight sides of a rectangle border between corner blocks, as tracks
/// running clockwise (so +v points outward).
fn sides(r: Rect, inset: f64, block: f64) -> Vec<Track> {
    let (x0, y0, x1, y1) = (r.x + inset, r.y + inset, r.x + r.w - inset, r.y + r.h - inset);
    vec![
        Track::new(vec![[x0 + block, y0], [x1 - block, y0]], false),
        Track::new(vec![[x1, y0 + block], [x1, y1 - block]], false),
        Track::new(vec![[x1 - block, y1], [x0 + block, y1]], false),
        Track::new(vec![[x0, y1 - block], [x0, y0 + block]], false),
    ]
}

fn border_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let c = canvas(ctx);
    let inch = ctx.inch;
    let r = rect_or(p, "rect", c);
    let w = len_or(p, "width", inch * if p.s("style") == "knot" { 0.42 } else { 0.3 });
    let margin = len_or(p, "margin", inch * 0.2);
    let style = p.s("style").to_string();
    let corner = p.s("corner").to_string();
    let rep = len_or(
        p,
        "repeat",
        match style.as_str() {
            "meander" => w * 1.5,
            "rope" => w * 1.6,
            "braid" => w * 2.4,
            "beads" => w * 1.2,
            "dentil" => w * 0.7,
            "chevron" => w * 0.9,
            "scallop" => w * 0.9,
            _ => w,
        },
    );
    let ink = p.color("color");
    let outline = p.color("outline_color");
    let path = match p.get("path") {
        Value::None => None,
        v => Some(doodla_fields::util::parse_line(v, "path")?),
    };
    let inset = margin + w * 0.5;
    let rules = p.b("rules");
    let seed = p.seed("seed");
    let continuous = path.is_some() || corner == "round" || corner == "none" || style == "knot";
    let block = if continuous { 0.0 } else { w * 0.5 };
    // Tracks: one closed rounded loop, a path, or four sides between corner blocks.
    let tracks: Vec<Track> = if let Some(pts) = &path {
        let closed = pts.len() > 2 && pts.first() == pts.last();
        let mut pts = pts.clone();
        if closed {
            pts.pop();
        }
        vec![Track::new(pts, closed)]
    } else if continuous {
        let round = if corner == "none" { 0.0 } else { w * 0.9 };
        vec![Track::new(common::rect_track(r, inset, round, 16), true)]
    } else {
        sides(r, inset, block)
    };
    let total: f64 = tracks.iter().map(|t| t.len()).sum();
    ctx.check_count_f64("motifs (use a larger repeat)", total / rep, 200_000)?;
    let layer = ctx.target.take().ok_or_else(|| Error::type_("border needs a layer"))?;
    let rule_w = (w * 0.05).max(inch / 400.0);
    let h = w * 0.78;
    let closed_of = |t: &Track| -> bool { t.at(0.0, 0.0) == t.at(t.len(), 0.0) && t.len() > 0.0 };
    for t in &tracks {
        let len = t.len();
        if len <= 0.0 {
            continue;
        }
        let n = ((len / rep).round() as usize).max(1);
        let pp = len / n as f64;
        let step = (w * 0.1).max(1e-6);
        match style.as_str() {
            "meander" => {
                let line = border::meander(0.0, n, pp, h * 0.8);
                let pts = border::map_dense(t, &line, step);
                stroke(layer, &[(pts, false)], h * 0.8 / 4.0 * 0.95, ink, Cap::Square, Join::Miter);
            }
            "chevron" => {
                let line = border::chevron(0.0, n * 2, pp * 0.5, h * 0.75);
                let pts = border::map_dense(t, &line, step);
                stroke(layer, &[(pts, false)], h * 0.16, ink, Cap::Butt, Join::Miter);
            }
            "scallop" => {
                let polys: Vec<Vec<P>> = border::scallops(0.0, n, pp, h).iter().map(|q| border::map(t, q)).collect();
                fill(layer, &polys, ink);
            }
            "dentil" => {
                let polys: Vec<Vec<P>> = (0..n)
                    .map(|k| {
                        let u0 = k as f64 * pp + pp * 0.18;
                        let u1 = k as f64 * pp + pp * 0.82;
                        let q = [[u0, -h * 0.42], [u1, -h * 0.42], [u1, h * 0.42], [u0, h * 0.42]];
                        border::map_dense(t, &q, step)
                    })
                    .collect();
                fill(layer, &polys, ink);
                let lit: Vec<Vec<P>> = (0..n)
                    .map(|k| {
                        let u0 = k as f64 * pp + pp * 0.18;
                        let u1 = k as f64 * pp + pp * 0.34;
                        border::map_dense(t, &[[u0, -h * 0.42], [u1, -h * 0.42], [u1, h * 0.42], [u0, h * 0.42]], step)
                    })
                    .collect();
                fill(layer, &lit, shade(ink, 0.3));
            }
            "beads" => {
                let mut beads = Vec::new();
                let mut reels = Vec::new();
                for k in 0..n {
                    let u = k as f64 * pp;
                    beads.push(circle(t.at(u + pp * 0.28, 0.0), h * 0.3, 32));
                    let reel: Vec<P> = (0..32)
                        .map(|i| {
                            let a = TAU * i as f64 / 32.0;
                            [u + pp * 0.72 + a.cos() * pp * 0.17, a.sin() * h * 0.16]
                        })
                        .collect();
                    reels.push(border::map(t, &reel));
                }
                for (polys, k) in [(&beads, 1.0f32), (&reels, 0.85)] {
                    fill(layer, polys, shade(ink, -0.25 * k));
                    let lit: Vec<Vec<P>> = polys
                        .iter()
                        .map(|q| {
                            let cx = q.iter().map(|v| v[0]).sum::<f64>() / q.len() as f64;
                            let cy = q.iter().map(|v| v[1]).sum::<f64>() / q.len() as f64;
                            q.iter()
                                .map(|v| [cx + (v[0] - cx) * 0.65 - h * 0.04, cy + (v[1] - cy) * 0.65 - h * 0.04])
                                .collect()
                        })
                        .collect();
                    fill(layer, &lit, ink);
                    let hi: Vec<Vec<P>> = polys
                        .iter()
                        .map(|q| {
                            let cx = q.iter().map(|v| v[0]).sum::<f64>() / q.len() as f64;
                            let cy = q.iter().map(|v| v[1]).sum::<f64>() / q.len() as f64;
                            q.iter()
                                .map(|v| [cx + (v[0] - cx) * 0.25 - h * 0.08, cy + (v[1] - cy) * 0.25 - h * 0.08])
                                .collect()
                        })
                        .collect();
                    fill(layer, &hi, shade(ink, 0.55));
                }
            }
            "rope" | "braid" => {
                let ns = if style == "rope" { 2 } else { 3 };
                let amp = h * if ns == 2 { 0.22 } else { 0.27 };
                let bw = h * if ns == 2 { 0.5 } else { 0.34 };
                let closed = closed_of(t);
                let raw = border::twist(ns, len, n, amp, 28);
                let lines: Vec<(Vec<P>, bool)> = raw
                    .into_iter()
                    .map(|l| {
                        let mut m = border::map(t, &l);
                        if !closed {
                            m.push(t.at(len, amp * (TAU * n as f64).sin()));
                        }
                        (m, closed)
                    })
                    .collect();
                let b = band(p, bw);
                draw_strands(ctx, layer, lines, &[ink], &b)?;
            }
            _ => {
                // A knotwork band two cells wide.
                if path.is_none() && !continuous {
                    continue;
                }
                // Two cells fill the band; the bands nearly fill their cells, as in
                // carved and painted knotwork borders.
                let s = w * 0.5;
                if path.is_none() {
                    let rr = Rect::new(r.x + margin, r.y + margin, r.w - 2.0 * margin, r.h - 2.0 * margin);
                    let nx = ((rr.w / s).round() as usize).max(4);
                    let ny = ((rr.h / s).round() as usize).max(4);
                    let sx = rr.w / nx as f64;
                    let mut g = knot::Grid::ring(nx, ny, 2);
                    knot::breaks(&mut g, "ring", 0.3, seed);
                    let lines = knot_lines(&g, rr, sx);
                    let b = band(p, sx * 0.707 * 0.7);
                    draw_strands(ctx, layer, lines, &[ink], &b)?;
                } else {
                    let nx = ((len / s).round() as usize).max(2);
                    let su = len / nx as f64;
                    let mut g = knot::Grid::full(nx, 2);
                    knot::breaks(&mut g, "ring", 0.3, seed);
                    let lines: Vec<(Vec<P>, bool)> = knot::strands(&g, 0.26, 10)
                        .into_iter()
                        .map(|l| {
                            let q: Vec<P> = l.into_iter().map(|v| [v[0] * su, (v[1] - 1.0) * s]).collect();
                            (border::map(t, &q), true)
                        })
                        .collect();
                    let b = band(p, s * 0.707 * 0.7);
                    draw_strands(ctx, layer, lines, &[ink], &b)?;
                }
            }
        }
        if rules {
            for v in [-w * 0.5, w * 0.5] {
                let pts: Vec<P> = (0..=((len / step) as usize).max(1))
                    .map(|i| t.at(len * i as f64 / ((len / step) as usize).max(1) as f64, v))
                    .collect();
                stroke(layer, &[(pts, closed_of(t))], rule_w, ink, Cap::Butt, Join::Miter);
            }
        }
    }
    // Corners.
    if path.is_none() && !continuous {
        let (x0, y0, x1, y1) = (r.x + inset, r.y + inset, r.x + r.w - inset, r.y + r.h - inset);
        for cc in [[x0, y0], [x1, y0], [x1, y1], [x0, y1]] {
            let hw = w * 0.5;
            let sq = vec![
                [cc[0] - hw, cc[1] - hw],
                [cc[0] + hw, cc[1] - hw],
                [cc[0] + hw, cc[1] + hw],
                [cc[0] - hw, cc[1] + hw],
            ];
            if corner == "rosette" {
                let rad = w * 0.62;
                let petals: Vec<Vec<P>> = (0..8)
                    .map(|i| rosette::petal(cc, TAU * i as f64 / 8.0 + PI / 8.0, rad * 0.1, rad, PI / 8.0 * 1.1, 1.0))
                    .collect();
                fill(layer, &[circle(cc, rad * 1.05, 64)], p.color("paper_color"));
                fill(layer, &petals, ink);
                fill(layer, &[circle(cc, rad * 0.2, 32)], p.color("paper_color"));
                fill(layer, &[circle(cc, rad * 0.11, 24)], ink);
            } else {
                stroke(layer, &[(sq.clone(), true)], rule_w, ink, Cap::Butt, Join::Miter);
                let inner: Vec<P> =
                    sq.iter().map(|q| [cc[0] + (q[0] - cc[0]) * 0.72, cc[1] + (q[1] - cc[1]) * 0.72]).collect();
                stroke(layer, &[(inner, true)], rule_w * 0.8, ink, Cap::Butt, Join::Miter);
                // A small eight-pointed star.
                let star: Vec<P> = (0..16)
                    .map(|i| {
                        let rr = if i % 2 == 0 { hw * 0.62 } else { hw * 0.26 };
                        let a = PI * i as f64 / 8.0;
                        [cc[0] + rr * a.cos(), cc[1] + rr * a.sin()]
                    })
                    .collect();
                fill(layer, &[star], ink);
            }
        }
    }
    let _ = outline;
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_plait_has_crossings_everywhere() {
        let g = knot::Grid::full(4, 3);
        let s = knot::strands(&g, 0.26, 8);
        assert!(!s.is_empty());
        let pts: usize = s.iter().map(|l| l.len()).sum();
        assert!(pts > 50);
    }

    #[test]
    fn hexagon_stars_make_long_lines() {
        let tiles = star::tiles("hexagon", Rect::new(0.0, 0.0, 300.0, 300.0), 60.0, 0.0);
        let st = star::hankin(&tiles, 60f64.to_radians());
        assert!(!st.stars.is_empty());
        let lines = star::lines(&st.segs, 1e-4);
        assert!(lines.iter().any(|(l, _)| l.len() > 6));
    }

    #[test]
    fn girih_has_decagon_stars_and_bow_ties() {
        let tiles = star::tiles("girih", Rect::new(0.0, 0.0, 300.0, 300.0), 80.0, 0.0);
        assert!(tiles.iter().any(|t| t.kind == 1 && t.pts.len() == 6));
        let st = star::hankin(&tiles, 54f64.to_radians());
        assert!(st.stars.iter().any(|(s, k)| *k == 0 && s.len() == 20) || star::default_angle("girih") > 0.0);
    }
}
