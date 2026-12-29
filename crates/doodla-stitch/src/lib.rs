//! The `stitch` family: thread and cloth.
//!
//! - `fabric`: woven cloth (linen, cotton, aida, denim, canvas, silk) or felt, shaded
//!   thread by thread.
//! - `embroider`: embroidery stitches: satin fill for shapes; running, back, stem and
//!   chain stitch along lines; French knots at points.
//! - `cross_stitch`: a picture worked in cross-stitch on aida from a limited set of
//!   floss colors, with backstitch outlines.
//! - `applique`: a patch of cloth sewn on with blanket, satin or zigzag stitch, or
//!   with a raw or turned edge.
//! - `seam`: a visible seam: running stitch, denim topstitching, zigzag, blanket or
//!   herringbone, with the cloth puckered along it.
//!
//! Every stitch is drawn as twisted floss with a sheen and a shadow.
//!
//! ```python
//! p.fabric("linen")
//! p.embroider(petal, stitch="satin", color="#b3343c")   # petal: an (N, 2) outline
//! p.embroider(stem_line, stitch="stem", color="#3c6b3a")
//! p.cross_stitch(photo, count=12)
//! ```

pub mod fabric;
pub mod stitches;
pub mod thread;

use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value};
use doodla_core::{Color, Error, Field, Layer, Rect, Result, par};
use std::f64::consts::PI;
use stitches::{P, Path, rand};
use thread::{Look, Stitch};

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    for op in [FABRIC, EMBROIDER, CROSS_STITCH, APPLIQUE, SEAM] {
        reg.add(op);
    }
    // Cloth and stitches are laid out in document units from the arguments, so a
    // region draws the same; the margin covers shadows and antialiasing.
    reg.set_reach("fabric", Reach::Lengths(&[], 2.0));
    reg.set_reach("embroider", Reach::Lengths(&[], 6.0));
    reg.set_reach("seam", Reach::Lengths(&[], 6.0));
    // Cross-stitch reads the whole picture for its palette; applique follows a shape.
    reg.set_reach("cross_stitch", Reach::Fn(|_| f64::INFINITY));
    reg.set_reach("applique", Reach::Fn(|_| f64::INFINITY));
}

const FAMILY: &str = "stitch";

fn rgb(c: Color) -> [f32; 3] {
    [c.r, c.g, c.b]
}

fn len_or(p: &Params, name: &str, default: f64) -> f64 {
    if p.is_set(name) { p.f(name) } else { default }
}

fn canvas(ctx: &OpCtx) -> Rect {
    if ctx.canvas.w > 0.0 { ctx.canvas } else { ctx.extent }
}

const fn light_angle() -> ParamSpec {
    ParamSpec::angle("light_angle", -0.75 * PI)
        .doc("Where the light comes from in the page plane (default the top left).")
}
const fn seed() -> ParamSpec {
    ParamSpec::seed("seed").doc("Random seed; defaults to the program seed.")
}
const fn thread_width() -> ParamSpec {
    ParamSpec::length("thread_width", 0.0)
        .optional()
        .range(1e-6, 1e9)
        .sweep(1.0, 6.0)
        .doc("Thickness of the thread, document units (default about two strands of floss, 1/50 inch).")
}
const fn sheen() -> ParamSpec {
    ParamSpec::float("sheen", 0.4).range(0.0, 1.0).sweep(0.0, 1.0).doc("0 matte cotton to 1 silk.")
}

fn look(p: &Params, sheen: f32) -> Look {
    Look { light: p.angle("light_angle"), sheen, twist: 1.0, shadow: 0.8 }
}

fn draw(layer: &mut Layer, st: &[Stitch], lk: &Look) {
    thread::shadows(layer, st, lk);
    thread::draw(layer, st, lk);
}

// ---------------------------------------------------------------------------
// fabric

/// `fabric`.
pub const FABRIC: OpSpec = OpSpec {
    name: "fabric",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Fills the layer with cloth, shaded thread by thread: linen (uneven flax threads with slubs), cotton (a fine plain weave), aida (cross-stitch cloth woven in blocks with holes), denim (indigo twill with white weft), canvas (heavy), silk (fine and lustrous) or felt (matted fibers). Example: `p.fabric(\"linen\")`; `p.fabric(\"denim\")`.",
    params: &[
        ParamSpec::choice("kind", &fabric::KINDS, "linen").doc("The cloth (see above)."),
        ParamSpec::color("color", "#d8ccb3")
            .optional()
            .doc("Color of the cloth (for denim, the indigo warp); default per kind."),
        ParamSpec::color("weft_color", "#d9d5c8")
            .optional()
            .doc("Color of the threads running across (default the same as color; white for denim)."),
        ParamSpec::float("count", 0.0)
            .optional()
            .range(1.0, 1000.0)
            .sweep(8.0, 60.0)
            .doc("Threads per inch (for aida: stitches per inch); default per kind."),
        light_angle(),
        seed(),
    ],
    run: fabric_op,
};

fn cloth(
    p: &Params,
    kind: &str,
    color: Option<Color>,
    weft: Option<Color>,
    inch: f64,
    count: Option<f64>,
    seed: u64,
) -> fabric::Cloth {
    let (k, warp, preset_weft, per_inch) = fabric::preset(kind);
    let warp = color.map(rgb).unwrap_or(warp);
    let weft = match weft {
        Some(c) => rgb(c),
        None if k == fabric::Kind::Twill => preset_weft,
        None => warp,
    };
    fabric::Cloth { kind: k, warp, weft, pitch: inch / count.unwrap_or(per_inch), light: p.angle("light_angle"), seed }
}

fn fabric_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let color = p.is_set("color").then(|| p.color("color"));
    let count = p.is_set("count").then(|| p.f("count"));
    let weft = p.is_set("weft_color").then(|| p.color("weft_color"));
    let c = cloth(p, p.s("kind"), color, weft, inch, count, p.seed("seed"));
    let layer = ctx.layer()?;
    let ppx = c.pitch * layer.density;
    ctx_check_threads(ppx)?;
    fabric::paint(layer, c);
    Ok(Value::None)
}

fn ctx_check_threads(ppx: f64) -> Result<()> {
    if !(ppx.is_finite()) || ppx <= 0.0 {
        return Err(Error::value("fabric: count gives no threads"));
    }
    Ok(())
}

// ---------------------------------------------------------------------------
// embroider

/// `embroider`.
pub const EMBROIDER: OpSpec = OpSpec {
    name: "embroider",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Embroidery in floss: satin (shapes filled with smooth parallel stitches from edge to edge, long ones split in a brick pattern), running (dashes), back (a continuous line of stitches end to end), stem (overlapping slanted stitches that read as a twisted cord), chain (a chain of looped stitches) or french_knot (a tight knot at every point). Every stitch is twisted floss with a sheen and a soft shadow. Example: `p.embroider([(100, 100), (300, 120), (220, 300)], stitch=\"satin\")` fills that triangle.",
    params: &[
        ParamSpec::new("paths", ParamKind::Any, DefaultValue::Required)
            .geo(doodla_core::op::Geo::Points)
            .doc("Where to stitch: an (N, 2) array (or list of points), or a list of them. Outlines for satin (each closed), lines for the line stitches, points for french_knot."),
        ParamSpec::choice("stitch", &["satin", "running", "back", "stem", "chain", "french_knot"], "satin").doc("The stitch (see above)."),
        ParamSpec::color("color", "#b3343c").doc("Floss color."),
        thread_width(),
        ParamSpec::length("stitch_length", 0.0).optional().range(1e-6, 1e9).sweep(4.0, 30.0).doc("Length of one stitch for line stitches, or the longest satin stitch before it is split (default 1/8 inch; 1/3 inch for satin)."),
        ParamSpec::angle("angle", 0.0).optional().doc("Direction of satin stitches (default across each shape's long axis, the short way)."),
        ParamSpec::length("knot_size", 0.0).optional().range(1e-6, 1e9).sweep(2.0, 12.0).doc("Diameter of a French knot (default 3 thread widths)."),
        sheen(),
        light_angle(),
        seed(),
    ],
    run: embroider_op,
};

/// The long axis direction of a set of points (principal component).
fn long_axis(pts: &[P]) -> f64 {
    let n = pts.len().max(1) as f64;
    let (mx, my) = (pts.iter().map(|p| p[0]).sum::<f64>() / n, pts.iter().map(|p| p[1]).sum::<f64>() / n);
    let (mut sxx, mut syy, mut sxy) = (0.0, 0.0, 0.0);
    for p in pts {
        let (dx, dy) = (p[0] - mx, p[1] - my);
        sxx += dx * dx;
        syy += dy * dy;
        sxy += dx * dy;
    }
    0.5 * (2.0 * sxy).atan2(sxx - syy)
}

fn embroider_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let lines = doodla_fields::util::parse_lines(p.get("paths"), "paths")?;
    let w = len_or(p, "thread_width", inch / 50.0);
    let kind = p.s("stitch").to_string();
    let len = len_or(p, "stitch_length", if kind == "satin" { inch / 3.0 } else { inch / 8.0 });
    let c = rgb(p.color("color"));
    let seed = p.seed("seed");
    let total: f64 = lines.iter().map(|l| Path::new(l, false).len()).sum();
    let mut st: Vec<Stitch> = Vec::new();
    match kind.as_str() {
        "satin" => {
            for (i, l) in lines.iter().enumerate() {
                let mut ring = l.clone();
                if ring.len() > 2 && ring.first() == ring.last() {
                    ring.pop();
                }
                if ring.len() < 3 {
                    continue;
                }
                let angle = if p.is_set("angle") { p.angle("angle") } else { long_axis(&ring) + PI / 2.0 };
                let (x0, x1, y0, y1) =
                    ring.iter().fold((f64::INFINITY, f64::NEG_INFINITY, f64::INFINITY, f64::NEG_INFINITY), |a, q| {
                        (a.0.min(q[0]), a.1.max(q[0]), a.2.min(q[1]), a.3.max(q[1]))
                    });
                ctx.check_count_f64(
                    "stitches (use a thicker thread)",
                    (x1 - x0).hypot(y1 - y0) / (w * 0.88) * 4.0,
                    2_000_000,
                )?;
                st.extend(stitches::satin(&[ring], angle, w, len, c, seed ^ i as u64));
            }
        }
        "french_knot" => {
            let r = len_or(p, "knot_size", w * 3.0) * 0.5;
            let mut id = 0u64;
            for l in &lines {
                ctx.check_count("knots", l.len(), 1_000_000)?;
                for q in l {
                    st.extend(stitches::knot(*q, r, w, c, seed, id));
                    id += 1;
                }
            }
        }
        _ => {
            ctx.check_count_f64("stitches (use a longer stitch_length)", total / len.max(1e-9) * 13.0, 4_000_000)?;
            for (i, l) in lines.iter().enumerate() {
                let path = Path::new(l, l.len() > 2 && l.first() == l.last());
                let s = seed ^ (i as u64).wrapping_mul(0x9e37);
                st.extend(match kind.as_str() {
                    "running" => stitches::running(&path, len, len * 0.55, w, c, s),
                    "back" => stitches::back(&path, len, w, c, s),
                    "stem" => stitches::stem(&path, len, w, c, s),
                    _ => stitches::chain(&path, len, w, c, s),
                });
            }
        }
    }
    let lk = look(p, p.f("sheen") as f32);
    let layer = ctx.layer()?;
    draw(layer, &st, &lk);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// cross_stitch

/// `cross_stitch`.
pub const CROSS_STITCH: OpSpec = OpSpec {
    name: "cross_stitch",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "A picture worked in cross-stitch: aida cloth, and on every square of its grid an X of floss (the lower stitch first, the upper always slanting the same way) in the nearest of a limited set of floss colors, background left unstitched, and the shapes outlined in dark backstitch. Example: `p.cross_stitch(photo, count=12, colors=10)`.",
    params: &[
        ParamSpec::new("source", ParamKind::Layer, DefaultValue::None)
            .doc("The picture (a Layer); default the layer's own picture, which the work replaces."),
        ParamSpec::float("count", 14.0).range(1.0, 200.0).sweep(6.0, 22.0).doc("Stitches per inch (aida count)."),
        ParamSpec::int("colors", 12).range(1.0, 128.0).sweep(3.0, 24.0).doc("How many floss colors."),
        ParamSpec::color("fabric_color", "#f3efe4")
            .doc("Aida color; parts of the picture close to it are left unstitched."),
        ParamSpec::float("skip", 0.09)
            .range(0.0, 1.0)
            .sweep(0.0, 0.3)
            .doc("How close (in OKLab) a color must be to fabric_color to be left unstitched; 0 stitches everything."),
        ParamSpec::bool("backstitch", true).doc("Outline the shapes in dark backstitch."),
        ParamSpec::color("backstitch_color", "#2a2622").doc("Backstitch color."),
        ParamSpec::bool("fabric", true).doc("Lay the aida first (False stitches onto what the layer shows)."),
        thread_width(),
        sheen(),
        light_angle(),
        seed(),
    ],
    run: cross_stitch_op,
};

fn lab(c: [f32; 3]) -> [f32; 3] {
    let o = doodla_core::color::linear_to_oklab(
        doodla_core::color::srgb_to_linear(c[0].clamp(0.0, 1.0)),
        doodla_core::color::srgb_to_linear(c[1].clamp(0.0, 1.0)),
        doodla_core::color::srgb_to_linear(c[2].clamp(0.0, 1.0)),
    );
    [o.l, o.a, o.b]
}

/// The straight color of `l` averaged over a document square.
fn mean_color(l: &Layer, x: f64, y: f64, s: f64) -> ([f32; 3], f32) {
    let n = 3;
    let (mut acc, mut a) = ([0.0f32; 3], 0.0f32);
    for i in 0..n {
        for j in 0..n {
            let qx = x + s * (i as f64 + 0.5) / n as f64;
            let qy = y + s * (j as f64 + 0.5) / n as f64;
            let gx = ((qx - l.origin.0) * l.density).floor().clamp(0.0, (l.width - 1) as f64) as usize;
            let gy = ((qy - l.origin.1) * l.density).floor().clamp(0.0, (l.height - 1) as f64) as usize;
            let px = l.pixel(gx, gy);
            for k in 0..3 {
                acc[k] += px[k];
            }
            a += px[3];
        }
    }
    let nn = (n * n) as f32;
    let al = a / nn;
    (acc.map(|v| if al > 1e-6 { v / nn / al } else { 0.0 }), al)
}

// TODO(consolidate): the same k-means palette lives in the mosaic crate.
fn palette(cols: &[[f32; 3]], k: usize) -> Vec<[f32; 3]> {
    if cols.is_empty() {
        return Vec::new();
    }
    let d2 = |a: &[f32; 3], b: &[f32; 3]| (a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2) + (a[2] - b[2]).powi(2);
    let mut centers = vec![cols[0]];
    let mut near: Vec<f32> = cols.iter().map(|c| d2(c, &cols[0])).collect();
    while centers.len() < k.min(cols.len()) {
        let (bi, bd) = near.iter().enumerate().fold((0, -1.0f32), |a, (i, &d)| if d > a.1 { (i, d) } else { a });
        if bd < 1e-6 {
            break;
        }
        centers.push(cols[bi]);
        for (i, n) in near.iter_mut().enumerate() {
            *n = n.min(d2(&cols[i], &cols[bi]));
        }
    }
    for _ in 0..10 {
        let mut sum = vec![[0.0f32; 4]; centers.len()];
        for c in cols {
            let j = nearest(&centers, c);
            for q in 0..3 {
                sum[j][q] += c[q];
            }
            sum[j][3] += 1.0;
        }
        for (j, s) in sum.iter().enumerate() {
            if s[3] > 0.0 {
                centers[j] = [s[0] / s[3], s[1] / s[3], s[2] / s[3]];
            }
        }
    }
    centers
}

fn nearest(centers: &[[f32; 3]], c: &[f32; 3]) -> usize {
    let mut best = (0, f32::INFINITY);
    for (j, m) in centers.iter().enumerate() {
        let d = (m[0] - c[0]).powi(2) + (m[1] - c[1]).powi(2) + (m[2] - c[2]).powi(2);
        if d < best.1 {
            best = (j, d);
        }
    }
    best.0
}

fn from_lab(l: [f32; 3]) -> [f32; 3] {
    let v = doodla_core::color::oklab_to_linear(doodla_core::color::Oklab { l: l[0], a: l[1], b: l[2] });
    v.map(|x| doodla_core::color::linear_to_srgb(x.max(0.0)).clamp(0.0, 1.0))
}

fn cross_stitch_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let r = canvas(ctx);
    let cell = inch / p.f("count");
    let (nx, ny) = ((r.w / cell).floor() as usize, (r.h / cell).floor() as usize);
    ctx.check_grid("stitches (use a lower count)", nx.max(1), ny.max(1), 1_000_000)?;
    let src = match p.layer("source") {
        Some(l) => (**l).clone(),
        None => ctx.layer()?.clone(),
    };
    let fab = rgb(p.color("fabric_color"));
    let fab_lab = lab(fab);
    let skip = p.f("skip") as f32;
    let seed = p.seed("seed");
    let w = len_or(p, "thread_width", cell * 0.3);
    // Center the grid on the canvas.
    let (ox, oy) = (r.x + (r.w - nx as f64 * cell) * 0.5, r.y + (r.h - ny as f64 * cell) * 0.5);
    let cells: Vec<([f32; 3], f32)> = par::map(nx * ny, |k| {
        let (i, j) = (k % nx, k / nx);
        let (c, a) = mean_color(&src, ox + i as f64 * cell, oy + j as f64 * cell, cell);
        (lab(c), a)
    });
    let stitched: Vec<bool> = cells
        .iter()
        .map(|(c, a)| {
            *a > 0.5
                && ((c[0] - fab_lab[0]).powi(2) + (c[1] - fab_lab[1]).powi(2) + (c[2] - fab_lab[2]).powi(2)).sqrt()
                    > skip
        })
        .collect();
    let cols: Vec<[f32; 3]> = cells.iter().zip(&stitched).filter(|(_, s)| **s).map(|(c, _)| c.0).collect();
    let pal = palette(&cols, p.i("colors").max(1) as usize);
    let idx: Vec<Option<usize>> = cells.iter().zip(&stitched).map(|(c, s)| s.then(|| nearest(&pal, &c.0))).collect();
    let floss: Vec<[f32; 3]> = pal.iter().map(|c| from_lab(*c)).collect();
    let mut st: Vec<Stitch> = Vec::new();
    for j in 0..ny {
        for i in 0..nx {
            if let Some(k) = idx[j * nx + i] {
                let id = (j * nx + i) as u64;
                st.extend(stitches::cross([ox + i as f64 * cell, oy + j as f64 * cell], cell, w, floss[k], seed, id));
            }
        }
    }
    // Backstitch along cell edges where the color changes (and around stitched areas).
    let mut back: Vec<Stitch> = Vec::new();
    if p.b("backstitch") {
        let bc = rgb(p.color("backstitch_color"));
        let bw = w * 0.55;
        let at = |i: i64, j: i64| -> Option<usize> {
            if i < 0 || j < 0 || i >= nx as i64 || j >= ny as i64 { None } else { idx[j as usize * nx + i as usize] }
        };
        // Only between clearly different colors.
        let differ = |a: Option<usize>, b: Option<usize>| -> bool {
            match (a, b) {
                (Some(x), Some(y)) => {
                    let (c, d) = (pal[x], pal[y]);
                    ((c[0] - d[0]).powi(2) + (c[1] - d[1]).powi(2) + (c[2] - d[2]).powi(2)).sqrt() > 0.16
                }
                (None, None) => false,
                _ => true,
            }
        };
        for j in 0..=ny as i64 {
            for i in 0..nx as i64 {
                if differ(at(i, j - 1), at(i, j)) {
                    let y = oy + j as f64 * cell;
                    let x = ox + i as f64 * cell;
                    back.push(Stitch::new([x, y], [x + cell, y], bw, bc, rand(seed, (j * 7919 + i) as u64, 3) as f32));
                }
            }
        }
        for j in 0..ny as i64 {
            for i in 0..=nx as i64 {
                if differ(at(i - 1, j), at(i, j)) {
                    let y = oy + j as f64 * cell;
                    let x = ox + i as f64 * cell;
                    back.push(Stitch::new([x, y], [x, y + cell], bw, bc, rand(seed, (j * 7919 + i) as u64, 4) as f32));
                }
            }
        }
    }
    let lay_fabric = p.b("fabric");
    let lk = look(p, p.f("sheen") as f32);
    let layer = ctx.layer()?;
    if lay_fabric {
        let c = fabric::Cloth {
            kind: fabric::Kind::Aida,
            warp: fab,
            weft: fab,
            pitch: cell,
            light: p.angle("light_angle"),
            seed,
        };
        // Align the aida's holes with the stitch grid.
        let mut tmp = layer.clone();
        tmp.origin = (layer.origin.0 - ox, layer.origin.1 - oy);
        fabric::paint(&mut tmp, c);
        std::mem::swap(&mut layer.data, &mut tmp.data);
    }
    draw(layer, &st, &lk);
    draw(layer, &back, &Look { shadow: 0.5, ..lk });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// applique

/// `applique`.
pub const APPLIQUE: OpSpec = OpSpec {
    name: "applique",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "Applique: a patch of cloth (plain, or printed with a picture) laid on and sewn down: blanket (blanket stitch around the edge), satin (a dense satin border), zigzag (machine zigzag), raw (a raw edge fraying into loose threads, held by running stitch) or turned (the edge folded under, held by tiny stitches). The patch sits up a little and casts a soft shadow. Example: `p.applique([(200, 150), (400, 150), (400, 350), (200, 350)], color=\"#c8553d\")`.",
    params: &[
        ParamSpec::new("shape", ParamKind::Any, DefaultValue::Required)
            .geo(doodla_core::op::Geo::Points)
            .doc("The patch outline: an (N, 2) array or list of points (or a list of outlines)."),
        ParamSpec::choice("edge", &["blanket", "satin", "zigzag", "raw", "turned"], "blanket")
            .doc("How the edge is finished (see above)."),
        ParamSpec::choice("kind", &fabric::KINDS, "cotton").doc("The patch's cloth."),
        ParamSpec::color("color", "#c8553d").doc("Patch color."),
        ParamSpec::new("source", ParamKind::Layer, DefaultValue::None)
            .doc("A picture printed on the patch (a Layer), instead of a plain color."),
        ParamSpec::color("thread_color", "#f1e8d2").doc("Thread color for the edge stitches."),
        thread_width(),
        ParamSpec::length("stitch_length", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .sweep(4.0, 30.0)
            .doc("Spacing of the edge stitches (default 1/7 inch)."),
        light_angle(),
        seed(),
    ],
    run: applique_op,
};

fn signed_area(r: &[P]) -> f64 {
    let n = r.len();
    (0..n).map(|i| r[i][0] * r[(i + 1) % n][1] - r[(i + 1) % n][0] * r[i][1]).sum::<f64>() * 0.5
}

fn applique_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let mut rings = doodla_fields::util::parse_lines(p.get("shape"), "shape")?;
    for r in rings.iter_mut() {
        if r.len() > 2 && r.first() == r.last() {
            r.pop();
        }
        // Clockwise on the page, so the inside is to the right of travel.
        if signed_area(r) < 0.0 {
            r.reverse();
        }
    }
    rings.retain(|r| r.len() >= 3);
    let w = len_or(p, "thread_width", inch / 50.0);
    let step = len_or(p, "stitch_length", inch / 7.0);
    let tc = rgb(p.color("thread_color"));
    let seed = p.seed("seed");
    let edge = p.s("edge").to_string();
    let color = p.color("color");
    let cl = cloth(p, p.s("kind"), Some(color), None, inch, None, seed ^ 0xa991);
    let printed = p.layer("source").cloned();
    let lk = look(p, 0.35);
    let light = p.angle("light_angle");
    let total: f64 = rings.iter().map(|r| Path::new(r, true).len()).sum();
    ctx.check_count_f64("edge stitches (use a longer stitch_length)", total / step.max(1e-9) * 4.0, 2_000_000)?;
    let layer = ctx.layer()?;
    // The patch's coverage on the layer's grid, and the distance in from its edge.
    let bez = {
        let mut b = doodla_vector::BezPath::new();
        for r in &rings {
            b.move_to((r[0][0], r[0][1]));
            for q in &r[1..] {
                b.line_to((q[0], q[1]));
            }
            b.close_path();
        }
        b
    };
    let cov: Field =
        doodla_vector::coverage(&bez, doodla_vector::Affine::IDENTITY, doodla_vector::FillRule::NonZero, layer);
    let (w_px, h_px) = (layer.width, layer.height);
    let d = 1.0 / layer.density;
    let inside_d2 = doodla_core::distance::edt_sq(w_px, h_px, |x, y| cov.data[y * w_px + x] < 0.5);
    let outside_d2 = doodla_core::distance::edt_sq(w_px, h_px, |x, y| cov.data[y * w_px + x] >= 0.5);
    let ext = layer.extent();
    let sh = fabric::Shader::new(cl, d);
    let (ls, lc) = light.sin_cos();
    // Shadow under the patch, offset away from the light.
    let off = (inch / 40.0 / d).round() as i64;
    let (ox, oy) = ((-lc * off as f64).round() as i64, (-ls * off as f64).round() as i64);
    let mut shadow = vec![0.0f32; w_px * h_px];
    for y in 0..h_px as i64 {
        for x in 0..w_px as i64 {
            let (sx, sy) = (x - ox, y - oy);
            if sx >= 0 && sy >= 0 && sx < w_px as i64 && sy < h_px as i64 {
                shadow[y as usize * w_px + x as usize] = cov.data[sy as usize * w_px + sx as usize];
            }
        }
    }
    let mut sf = Field::from_data(w_px, h_px, ext, shadow);
    let sig = (inch / 30.0 / d) as f32;
    doodla_core::blur::gaussian_field(&mut sf, sig, sig, doodla_core::blur::Edge::Extend);
    let raw = edge == "raw";
    let fray = stitches::rand(seed, 1, 1);
    let _ = fray;
    let fr = doodla_core::noise::Noise::new(seed ^ 0xf4a7);
    par::rows_mut(&mut layer.data, w_px * 4, |y, row| {
        let py = ext.y + (y as f64 + 0.5) * d;
        for x in 0..w_px {
            let i = y * w_px + x;
            let px = &mut row[x * 4..x * 4 + 4];
            // Shadow on the ground around the patch.
            let s = sf.data[i] * (1.0 - cov.data[i]);
            if s > 0.0 {
                for c in 0..3 {
                    px[c] *= 1.0 - 0.35 * s;
                }
            }
            let mut k = cov.data[i];
            let qx = ext.x + (x as f64 + 0.5) * d;
            // A raw edge: threads loosened in a ragged fringe.
            if raw {
                let din = inside_d2[i].sqrt() * d as f32;
                let dout = outside_d2[i].sqrt() * d as f32;
                let n = fr.simplex2(qx / (inch / 60.0), py / (inch / 60.0)) * 0.5 + 0.5;
                let f = (inch / 25.0) as f32;
                if dout > 0.0 && dout < f * n {
                    k = k.max(0.6 * (1.0 - dout / (f * n)));
                }
                if din < f * 0.6 && n > 0.62 {
                    k *= 0.6;
                }
            }
            if k <= 0.0 {
                continue;
            }
            let (mut col, _) = sh.at(qx, py);
            if let Some(src) = &printed {
                let e = src.extent();
                let gx = ((qx - e.x) * src.density).floor().clamp(0.0, (src.width - 1) as f64) as usize;
                let gy = ((py - e.y) * src.density).floor().clamp(0.0, (src.height - 1) as f64) as usize;
                let sp = src.pixel(gx, gy);
                let a = sp[3].max(1e-6);
                let wh = (col[0] + col[1] + col[2]) / 3.0 / ((color.r + color.g + color.b) / 3.0).max(1e-3);
                for c in 0..3 {
                    col[c] = (sp[c] / a * wh).clamp(0.0, 1.0) * sp[3] + col[c] * (1.0 - sp[3]);
                }
            }
            // The patch sits up: its edge rolls away from the light.
            let din = inside_d2[i].sqrt() * d as f32;
            let roll = (1.0 - (din / (inch / 30.0) as f32).min(1.0)).powi(2);
            let k2 = 1.0 - 0.18 * roll;
            for c in 0..3 {
                px[c] += (col[c] * k2 - px[c]) * k;
            }
            px[3] += (1.0 - px[3]) * k;
        }
    });
    // Edge stitches.
    let mut st: Vec<Stitch> = Vec::new();
    for (ri, r) in rings.iter().enumerate() {
        let path = Path::new(r, true);
        let s = seed ^ ri as u64;
        match edge.as_str() {
            "satin" => st.extend(stitches::zigzag(&path, w * 0.9, inch / 12.0, w, tc, s)),
            "zigzag" => st.extend(stitches::zigzag(&path, inch / 20.0, inch / 14.0, w * 0.8, tc, s)),
            "raw" => {
                let inner: Vec<P> = (0..((path.len() / (inch / 40.0)) as usize).max(3))
                    .map(|k| path.at(k as f64 * inch / 40.0, -inch / 12.0))
                    .collect();
                st.extend(stitches::running(&Path::new(&inner, true), step * 0.6, step * 0.4, w, tc, s));
            }
            "turned" => {
                let n = ((path.len() / (step * 0.5)) as usize).max(3);
                for k in 0..n {
                    let u = k as f64 * path.len() / n as f64;
                    st.push(Stitch::new(
                        path.at(u, inch / 90.0),
                        path.at(u + inch / 200.0, -inch / 90.0),
                        w * 0.6,
                        tc,
                        stitches::rand(s, k as u64, 2) as f32,
                    ));
                }
            }
            _ => st.extend(stitches::blanket(&path, step, inch / 9.0, w, tc, s)),
        }
    }
    draw(layer, &st, &lk);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// seam

/// `seam`.
pub const SEAM: OpSpec = OpSpec {
    name: "seam",
    family: FAMILY,
    kind: OpKind::Material,
    doc: "A visible seam across cloth: the cloth gathered into a raised ridge along the seam with small puckers, and stitched with running stitch, topstitch (two rows of heavy thread, as on jeans), zigzag, blanket or herringbone. Example: `p.seam([(40, 300), (560, 280)], style=\"topstitch\")`.",
    params: &[
        ParamSpec::new("path", ParamKind::Any, DefaultValue::Required)
            .geo(doodla_core::op::Geo::Points)
            .doc("The seam line: an (N, 2) array or list of points (or a list of lines)."),
        ParamSpec::choice("style", &["running", "topstitch", "zigzag", "blanket", "herringbone"], "running")
            .doc("How it is stitched (see above)."),
        ParamSpec::color("color", "#2d2b29").optional().doc("Thread color (default dark; gold for topstitch)."),
        thread_width(),
        ParamSpec::length("stitch_length", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .sweep(3.0, 20.0)
            .doc("Stitch length (default 1/10 inch)."),
        ParamSpec::float("pucker", 0.6)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How much the cloth ridges and puckers along the seam."),
        sheen(),
        light_angle(),
        seed(),
    ],
    run: seam_op,
};

fn seam_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let inch = ctx.inch;
    let lines = doodla_fields::util::parse_lines(p.get("path"), "path")?;
    let style = p.s("style").to_string();
    let w = len_or(p, "thread_width", if style == "topstitch" { inch / 40.0 } else { inch / 60.0 });
    let len = len_or(p, "stitch_length", inch / 10.0);
    let c = if p.is_set("color") {
        rgb(p.color("color"))
    } else if style == "topstitch" {
        [0.83, 0.6, 0.25]
    } else {
        [0.18, 0.17, 0.16]
    };
    let pucker = p.f("pucker") as f32;
    let seed = p.seed("seed");
    let light = p.angle("light_angle");
    let total: f64 = lines.iter().map(|l| Path::new(l, false).len()).sum();
    ctx.check_count_f64("stitches (use a longer stitch_length)", total / len.max(1e-9) * 4.0, 4_000_000)?;
    let lk = look(p, p.f("sheen") as f32);
    let layer = ctx.layer()?;
    // The ridge and puckers: shade the cloth by a height that rises beside the seam.
    if pucker > 0.0 {
        pucker_cloth(layer, &lines, inch, pucker, light, seed);
    }
    let mut st: Vec<Stitch> = Vec::new();
    for (i, l) in lines.iter().enumerate() {
        let path = Path::new(l, false);
        let s = seed ^ (i as u64).wrapping_mul(0x51);
        match style.as_str() {
            "topstitch" => {
                for off in [-inch / 16.0, inch / 16.0] {
                    let n = ((path.len() / (inch / 50.0)) as usize).max(2);
                    let pts: Vec<P> = (0..=n).map(|k| path.at(path.len() * k as f64 / n as f64, off)).collect();
                    st.extend(stitches::running(
                        &Path::new(&pts, false),
                        len * 0.8,
                        len * 0.2,
                        w,
                        c,
                        s ^ (off > 0.0) as u64,
                    ));
                }
            }
            "zigzag" => st.extend(stitches::zigzag(&path, len * 0.6, inch / 12.0, w, c, s)),
            "blanket" => st.extend(stitches::blanket(&path, len, inch / 10.0, w, c, s)),
            "herringbone" => {
                // Crossed slanting stitches alternating either side of the line.
                let n = ((path.len() / len) as usize).max(1);
                let l = path.len() / n as f64;
                let h = inch / 12.0;
                for k in 0..n {
                    let u = k as f64 * l;
                    st.push(Stitch::new(
                        path.at(u, -h * 0.5),
                        path.at(u + l * 1.5, h * 0.5),
                        w,
                        c,
                        rand(s, k as u64, 1) as f32,
                    ));
                    st.push(Stitch::new(
                        path.at(u + l * 0.5, h * 0.5),
                        path.at(u + l * 2.0, -h * 0.5),
                        w,
                        c,
                        rand(s, k as u64, 2) as f32,
                    ));
                }
            }
            _ => st.extend(stitches::running(&path, len, len * 0.5, w, c, s)),
        }
    }
    draw(layer, &st, &lk);
    Ok(Value::None)
}

/// Shades `layer` by the ridge and puckers of seams along `lines`: the seam
/// allowance folded to one side raises a soft ridge, the stitch line sinks into a
/// groove, and the cloth gathers into small puckers along it.
fn pucker_cloth(layer: &mut Layer, lines: &[Vec<P>], inch: f64, pucker: f32, light: f64, seed: u64) {
    let reach = inch * 0.22;
    let segs: Vec<(P, P)> = lines.iter().flat_map(|l| l.windows(2).map(|w| (w[0], w[1]))).collect();
    if segs.is_empty() {
        return;
    }
    let (w_px, h_px, ext) = (layer.width, layer.height, layer.extent());
    let d = 1.0 / layer.density;
    // Only pixels within reach of the seam change.
    let (mut bx0, mut by0, mut bx1, mut by1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for &(a, b) in &segs {
        bx0 = bx0.min(a[0].min(b[0]));
        by0 = by0.min(a[1].min(b[1]));
        bx1 = bx1.max(a[0].max(b[0]));
        by1 = by1.max(a[1].max(b[1]));
    }
    let px0 = (((bx0 - reach - ext.x) / d).floor() as i64 - 2).max(0) as usize;
    let py0 = (((by0 - reach - ext.y) / d).floor() as i64 - 2).max(0) as usize;
    let px1 = ((((bx1 + reach - ext.x) / d).ceil() as i64 + 2).max(0) as usize).min(w_px);
    let py1 = ((((by1 + reach - ext.y) / d).ceil() as i64 + 2).max(0) as usize).min(h_px);
    if px1 <= px0 || py1 <= py0 {
        return;
    }
    let (ww, hh) = (px1 - px0, py1 - py0);
    let noise = doodla_core::noise::Noise::new(seed ^ 0x9c4e);
    let mut height = vec![0.0f32; ww * hh];
    par::rows_mut(&mut height, ww, |j, row| {
        let y = ext.y + ((py0 + j) as f64 + 0.5) * d;
        let near: Vec<&(P, P)> =
            segs.iter().filter(|(a, b)| a[1].min(b[1]) - reach <= y && a[1].max(b[1]) + reach >= y).collect();
        if near.is_empty() {
            return;
        }
        for (i, o) in row.iter_mut().enumerate() {
            let x = ext.x + ((px0 + i) as f64 + 0.5) * d;
            let mut best = (f64::INFINITY, 0.0f64);
            for &&(a, b) in &near {
                let (ex, ey) = (b[0] - a[0], b[1] - a[1]);
                let l2 = (ex * ex + ey * ey).max(1e-18);
                let t = (((x - a[0]) * ex + (y - a[1]) * ey) / l2).clamp(0.0, 1.0);
                let (qx, qy) = (a[0] + ex * t - x, a[1] + ey * t - y);
                let dd = qx * qx + qy * qy;
                if dd < best.0 {
                    best = (dd, (ex * (y - a[1]) - ey * (x - a[0])).signum());
                }
            }
            let dist = best.0.sqrt();
            if dist > reach {
                continue;
            }
            let s = dist * best.1;
            let ridge = (-((s - reach * 0.3) / (reach * 0.22)).powi(2)).exp() as f32;
            let groove = -(-(s / (reach * 0.06)).powi(2)).exp() as f32 * 0.6;
            let puck = noise.simplex2(x / (inch * 0.12), y / (inch * 0.12)) * (1.0 - (dist / reach) as f32);
            *o = pucker * (ridge + groove + 0.5 * puck);
        }
    });
    let (ls, lc) = light.sin_cos();
    let k = (inch / 30.0 / d) as f32;
    par::rows_mut(&mut layer.data, w_px * 4, |y, row| {
        if y < py0 || y >= py1 {
            return;
        }
        let j = y - py0;
        for i in 0..ww {
            let h0 = height[j * ww + i];
            let hx = if i + 1 < ww { height[j * ww + i + 1] - h0 } else { 0.0 };
            let hy = if j + 1 < hh { height[(j + 1) * ww + i] - h0 } else { 0.0 };
            let f = (1.0 + (hx * lc as f32 + hy * ls as f32) * k * 0.9).clamp(0.6, 1.4);
            if f == 1.0 {
                continue;
            }
            let x = px0 + i;
            for c in 0..3 {
                let v = row[x * 4 + c];
                row[x * 4 + c] = if f > 1.0 { v + (row[x * 4 + 3] - v) * (f - 1.0) * 0.6 } else { v * f };
            }
        }
    });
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

    fn pts(v: &[[f64; 2]]) -> Value {
        Value::List(v.iter().map(|p| Value::List(vec![Value::Float(p[0]), Value::Float(p[1])])).collect())
    }

    #[test]
    fn every_fabric_fills_the_layer() {
        for k in fabric::KINDS {
            let mut l = Layer::new(64, 64, 1.0);
            run("fabric", &mut l, vec![("kind", Value::Str(k.into()))]);
            assert!(l.data.chunks_exact(4).all(|p| p[3] == 1.0 && p[0].is_finite()));
        }
    }

    #[test]
    fn satin_fills_a_square_with_thread() {
        let mut l = Layer::filled(100, 100, 1.0, Color::WHITE);
        run(
            "embroider",
            &mut l,
            vec![
                ("paths", pts(&[[20.0, 20.0], [80.0, 20.0], [80.0, 80.0], [20.0, 80.0]])),
                ("color", Value::Str("#0000ff".into())),
            ],
        );
        let p = l.pixel(50, 50);
        assert!(p[2] > p[0] + 0.2, "{p:?}");
        assert!(l.pixel(5, 5)[0] > 0.9);
    }

    #[test]
    fn line_stitches_run() {
        for s in ["running", "back", "stem", "chain", "french_knot"] {
            let mut l = Layer::filled(100, 60, 1.0, Color::WHITE);
            run(
                "embroider",
                &mut l,
                vec![("paths", pts(&[[10.0, 30.0], [90.0, 30.0]])), ("stitch", Value::Str(s.into()))],
            );
            let dark = l.data.chunks_exact(4).filter(|p| p[0] < 0.8).count();
            assert!(dark > 10, "{s}");
        }
    }
}
