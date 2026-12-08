//! The registered ops: the `fluid` constructor, its methods, and `draw_fluid`.

use crate::liquid::{LIQUID_NAMES, Liquid, NP, P_K};
use crate::render::{DrawOpts, draw};
use crate::sim::{SS, Sim};
use doodla_core::op::to_color;
use doodla_core::op::{DefaultValue, Object, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Field, Result, par};
use doodla_relief::Light;
use doodla_relief::surface::Environment;
use std::f64::consts::FRAC_PI_2;
use std::sync::Arc;
use std::sync::atomic::{AtomicU32, Ordering};

/// Every op of the family, in registration order.
pub const OPS: [OpSpec; 13] =
    [FLUID, DROP, SPLATTER, POUR, BRUSH, FILL, RUN, FIELD, DRAW_FLUID, FLUID_FILM, DRIP, COVER, BLOOM];

const SEED: ParamSpec = ParamSpec::seed("seed").doc("Random seed; defaults to the program seed.");
/// Water sheen standing on fully wet paper, mm.
const WET_FILM: f32 = 0.028;

// ---- Liquid parameters, shared by every way of adding liquid --------------------------

const fn liquid_param(default: &'static str) -> ParamSpec {
    ParamSpec::choice("liquid", &LIQUID_NAMES, default).doc(
        "What is added: ink, watercolor, water (clear), gouache, acrylic (pouring paint), enamel or resin. Sets \
         every property below; any property given explicitly overrides it.",
    )
}
const VISCOSITY: ParamSpec = ParamSpec::new("viscosity", ParamKind::Float, DefaultValue::None)
    .range(0.0005, 200.0)
    .sweep(0.001, 5.0)
    .doc("Pascal-seconds: water 0.001, ink 0.003, enamel 0.6, pouring acrylic 1.2, resin 2.5. Thick liquids flow slowly and keep their shape.");
const TENSION: ParamSpec =
    ParamSpec::new("tension", ParamKind::Float, DefaultValue::None).range(0.01, 0.1).sweep(0.02, 0.075).doc(
        "Surface tension in N/m: water 0.072, inks and paints 0.03 to 0.05. Higher holds drops rounder and edges back.",
    );
const WETTING: ParamSpec = ParamSpec::new("wetting", ParamKind::Float, DefaultValue::None)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("How readily it wets the surface: 0 beads up like water on wax, 1 spreads into a thin film.");
const DENSITY: ParamSpec = ParamSpec::new("density", ParamKind::Float, DefaultValue::None)
    .range(0.5, 3.0)
    .sweep(0.8, 2.0)
    .doc("g/cm^3: water 1, paints 1.2 to 1.4. Heavier liquids run faster on a tilt.");
const PIGMENT: ParamSpec = ParamSpec::new("pigment", ParamKind::Float, DefaultValue::None)
    .range(0.0, 3.0)
    .sweep(0.0, 1.5)
    .doc("Pigment load: 0 clear, 1 full strength. Color deepens with thickness, so pools read darker than films.");
const OPACITY: ParamSpec = ParamSpec::new("opacity", ParamKind::Float, DefaultValue::None)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("0 a transparent dye or glaze that tints what is under it, 1 a body color that covers it.");
const GLOSS: ParamSpec = ParamSpec::new("gloss", ParamKind::Float, DefaultValue::None)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("Shine of the dried film: 0 matte (watercolor), 1 glassy (enamel, resin).");
const SOLIDS: ParamSpec = ParamSpec::new("solids", ParamKind::Float, DefaultValue::None)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("Share of the wet thickness left as a film when dry: ink 0.03, acrylic 0.45, resin 0.95. Gives the dried relief.");
const GRANULATION: ParamSpec = ParamSpec::new("granulation", ParamKind::Float, DefaultValue::None)
    .range(0.0, 1.0)
    .sweep(0.0, 1.0)
    .doc("How much pigment settles into the surface's hollows as it dries: watercolor 0.5, inks and paints 0.");
const COLOR: ParamSpec = ParamSpec::new("color", ParamKind::Color, DefaultValue::None)
    .doc("Color of a thick, full-strength layer; defaults to the liquid's own.");

fn liquid_of(p: &Params, color_key: Option<&Value>) -> Result<Liquid> {
    let mut l = Liquid::preset(p.s("liquid"));
    if let Some(v) = color_key {
        l.color = to_color(v)?;
    } else if p.is_set("color") {
        l.color = p.color("color");
    }
    let set = |name: &str, slot: &mut f64| {
        if p.is_set(name) {
            *slot = p.f(name);
        }
    };
    set("viscosity", &mut l.viscosity);
    set("tension", &mut l.tension);
    set("wetting", &mut l.wetting);
    set("density", &mut l.density);
    set("pigment", &mut l.pigment);
    set("opacity", &mut l.opacity);
    set("gloss", &mut l.gloss);
    set("solids", &mut l.solids);
    set("granulation", &mut l.granulation);
    Ok(l)
}

fn with_sim<R>(ctx: &OpCtx, f: impl FnOnce(&mut Sim) -> Result<R>) -> Result<R> {
    ctx.object()?.with::<Sim, _>(f)?
}

/// Like [`with_sim`] for ops that add liquid: the sheet is first brought to the
/// requested time, so the liquid lands on the state the last `run` asked for.
fn adding<R>(ctx: &OpCtx, f: impl FnOnce(&mut Sim) -> Result<R>) -> Result<R> {
    with_sim(ctx, |sim| {
        sim.settle();
        f(sim)
    })
}

/// Most points one call may pass (drop centers, path points).
const MAX_POINTS: usize = 1_000_000;

/// Checks a Field argument can be sampled and holds only finite numbers.
fn checked_field(f: &Field, who: &str) -> Result<()> {
    doodla_core::op::check_field(f, true).map_err(|m| Error::value(format!("{who}: {m}")))
}

/// A length argument in document units, or `mm` millimeters when not given.
fn len_or_mm(p: &Params, name: &str, mm: f64, sim: &Sim) -> f64 {
    if p.is_set(name) { p.f(name) } else { mm / sim.mm }
}

/// Numbers from a number, list or array.
/// Drop centers: one `(x, y)`, or a list (or `(N, 2)` array) of them, as x and y lists.
fn centers(v: &Value, who: &str) -> Result<(Vec<f64>, Vec<f64>)> {
    let pair = |it: &Value| -> Option<[f64; 2]> {
        match it {
            Value::List(xy) if xy.len() == 2 => Some([xy[0].as_f64()?, xy[1].as_f64()?]),
            Value::Array(a) if a.data.len() == 2 => Some([a.data[0] as f64, a.data[1] as f64]),
            _ => None,
        }
    };
    let pts: Vec<[f64; 2]> = match v {
        Value::Points(p) => p.clone(),
        Value::Array(a) if a.shape.len() == 2 && a.shape[1] == 2 => {
            a.data.chunks_exact(2).map(|c| [c[0] as f64, c[1] as f64]).collect()
        }
        v if pair(v).is_some() => vec![pair(v).unwrap_or([0.0, 0.0])],
        Value::List(items) => items
            .iter()
            .map(|it| pair(it).ok_or_else(|| Error::type_(format!("{who} expects (x, y) or a list of (x, y)"))))
            .collect::<Result<_>>()?,
        v => return Err(Error::type_(format!("{who} expects (x, y) or a list of (x, y), got {}", v.type_name()))),
    };
    if let Some(bad) = pts.iter().flatten().find(|v| !v.is_finite()) {
        return Err(Error::value(format!("{who} must contain only finite numbers, got {bad}")));
    }
    Ok((pts.iter().map(|q| q[0]).collect(), pts.iter().map(|q| q[1]).collect()))
}

fn numbers(v: &Value, who: &str) -> Result<Vec<f64>> {
    match v {
        Value::Int(_) | Value::Float(_) => Ok(vec![v.as_f64().unwrap_or(0.0)]),
        Value::Array(a) => Ok(a.data.iter().map(|&x| x as f64).collect()),
        Value::List(items) => {
            items.iter().map(|i| i.as_f64().ok_or_else(|| Error::type_(format!("{who} expects numbers")))).collect()
        }
        v => Err(Error::type_(format!("{who} expects a number or a list of numbers, got {}", v.type_name()))),
    }
}

fn path_of(v: &Value, who: &str) -> Result<Vec<[f64; 2]>> {
    if let Value::Points(p) = v {
        return Ok(p.clone());
    }
    let strokes = doodla_strokes::input::strokes(v, who)?;
    Ok(strokes.into_iter().flat_map(|s| s.pts).collect())
}

// ---- The constructor ------------------------------------------------------------------

/// `fluid(...)`: a sheet to put liquid on.
pub const FLUID: OpSpec = OpSpec {
    name: "fluid",
    family: "fluid",
    kind: OpKind::Constructor,
    doc: "A sheet to put liquid on: drop, splatter, pour, brush and fill liquids onto it, run() it for a time \
          under a tilt, then draw it with layer.draw_fluid(sheet). Example: `sheet = dd.fluid(); \
          sheet.drop((500, 400), 120, color='#c0392b'); sheet.run(2.0, tilt='20deg'); p.draw_fluid(sheet)`. Liquid flows by gravity, levels by surface tension, \
          pins at its edges, soaks into absorbent paper and dries with stain and edge rings. The simulation grid \
          is in document units, so previews match finals.",
    params: &[
        ParamSpec::layer("like").doc("The layer to cover, when not inside a program (which covers its canvas)."),
        ParamSpec::new("paper", ParamKind::Any, DefaultValue::None).doc(
            "The sheet: a stock name such as 'cold_press', or the dict paper_sheet() returns. Its absorbency and relief \
             drive soaking and how edges catch.",
        ),
        ParamSpec::new("absorbency", ParamKind::Scalar, DefaultValue::None).varying().range(0.0, 1.0).doc(
            "How readily the surface drinks liquid, 0 (glass, enamel, primed board) to 1 (blotting paper); a \
             number or a Field. Default: the paper's, or 0.3.",
        ),
        ParamSpec::new("roughness", ParamKind::Float, DefaultValue::None)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Surface roughness, 0..1: rough surfaces snag edges into ragged, irregular shapes. Default 0.2 (0.45 on paper)."),
        ParamSpec::scalar("paper_wetness", 0.0).range(0.0, 1.0).doc(
            "How wet the surface already is, 0..1 (a number or a Field): liquid spreads and blooms softly into \
             wet paper instead of stopping at a crisp edge.",
        ),
        ParamSpec::angle("tilt", 0.0)
            .range(0.0, FRAC_PI_2)
            .doc("How far the sheet is tilted from flat, radians or '30deg'; '90deg' is upright."),
        ParamSpec::angle("direction", FRAC_PI_2)
            .doc("Which way is downhill on the canvas; the default '90deg' runs down the page."),
        ParamSpec::new("cell", ParamKind::Length, DefaultValue::None).range(0.0, 1e6).doc(
            "Simulation cell size in document units; default 0.4 mm, or 1/400 of the long edge on sheets over 160 mm.",
        ),
        SEED,
    ],
    run: fluid_new,
};

fn fluid_new(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let has_canvas = ctx.canvas.w > 0.0 && ctx.canvas.h > 0.0;
    let ext = match p.layer("like") {
        // A layer of the program being rendered (its extent is the area being drawn,
        // rounded to whole pixels): the whole document, exactly, so the grid does not
        // depend on the pixel density or on a region render.
        Some(l) if has_canvas && same_area(l.extent(), ctx.extent, 1.0 / l.density) => ctx.canvas,
        Some(l) => l.extent(),
        // The whole document, so a render of a region simulates the same sheet.
        None if has_canvas => ctx.canvas,
        None => ctx.extent,
    };
    if ext.w <= 0.0 || ext.h <= 0.0 {
        return Err(Error::type_("fluid() needs a canvas: call it inside a program, or pass like=<layer>".to_string()));
    }
    let mm = 25.4 / ctx.inch;
    let cell = if p.is_set("cell") {
        let c = p.f("cell");
        if c <= 0.0 {
            return Err(Error::value(format!("fluid: cell must be greater than 0, got {c}")));
        }
        c
    } else {
        // 0.4 mm, but no more than about 400 cells along the long edge.
        (0.4 / mm).max(ext.w.max(ext.h) / 400.0)
    };
    Sim::grid_size(ext, cell, "fluid")?;
    let mut sim = Sim::new(ext, cell, mm, p.seed("seed"));
    sim.tilt = p.angle("tilt");
    sim.direction = p.angle("direction");
    let (paper_abs, paper_h) = match p.get("paper") {
        Value::Dict(items) => {
            let get = |k: &str| {
                items.iter().find(|(n, _)| n == k).and_then(|(_, v)| match v {
                    Value::Field(f) => Some(Arc::clone(f)),
                    _ => None,
                })
            };
            let (a, h) = (get("absorbency"), get("relative_height"));
            for (f, key) in [(&a, "absorbency"), (&h, "relative_height")] {
                if let Some(f) = f {
                    checked_field(f, &format!("fluid: paper['{key}']"))?;
                }
            }
            (a, h)
        }
        Value::None => (None, None),
        v => {
            return Err(Error::type_(format!(
                "fluid: paper expects a stock name or the dict paper_sheet() returns, got {}",
                v.type_name()
            )));
        }
    };
    let rough = if p.is_set("roughness") {
        p.f("roughness")
    } else if paper_h.is_some() {
        0.45
    } else {
        0.2
    };
    sim.roughness = rough as f32;
    let n = doodla_core::noise::Noise::new(sim.seed ^ 0x9a1e);
    let (nx, ny) = (sim.nx, sim.ny);
    let (ox, oy) = sim.origin;
    let absorb_param = if p.is_set("absorbency") { Some(p.scalar("absorbency")) } else { None };
    let wet = p.scalar("paper_wetness");
    let relief_mm = 0.08 * rough as f32;
    let cap = sim.cap;
    let has_paper = paper_h.is_some() || paper_abs.is_some();

    let any_absorb = AtomicU32::new(0);
    let any_water = AtomicU32::new(0);

    // Parallel initialization over rows for deterministic, fast sheet setup.
    type InitRow<'a> = (&'a mut [f32], &'a mut [f32], &'a mut [f32], &'a mut [f32], &'a mut [f32], &'a mut [f32]);
    let mut rows: Vec<InitRow<'_>> = sim
        .absorb
        .chunks_mut(nx)
        .zip(sim.ground.chunks_mut(nx))
        .zip(sim.grain.chunks_mut(nx))
        .zip(sim.pin.chunks_mut(nx))
        .zip(sim.fiber.chunks_mut(nx))
        .zip(sim.w.chunks_mut(nx))
        .map(|(((((a, g), gr), pn), fb), wr)| (a, g, gr, pn, fb, wr))
        .collect();
    let paper_h_ref = paper_h.as_deref();
    let paper_abs_ref = paper_abs.as_deref();
    let absorb_ref = absorb_param.as_ref();
    let q_off = 0.33 * cell;

    par::rows_mut(&mut rows, 1, |j, slot| {
        let (arow, grow, grrow, prow, frow, wrow) = &mut slot[0];
        let y = oy + (j as f64 + 0.5) * cell;
        let ym = y * mm;
        let mut row_abs = false;
        let mut row_wet = false;
        for i in 0..nx {
            let x = ox + (i as f64 + 0.5) * cell;
            let xm = x * mm;
            let ph = paper_h_ref.map(|f| {
                0.2 * (f.sample(x - q_off, y - q_off)
                    + f.sample(x + q_off, y - q_off)
                    + f.sample(x - q_off, y + q_off)
                    + f.sample(x + q_off, y + q_off)
                    + f.sample(x, y))
            });
            let ab = match (absorb_ref, paper_abs_ref) {
                (Some(s), _) => s.at(x, y) as f32,
                (None, Some(f)) => {
                    0.2 * (f.sample(x - q_off, y - q_off)
                        + f.sample(x + q_off, y - q_off)
                        + f.sample(x - q_off, y + q_off)
                        + f.sample(x + q_off, y + q_off)
                        + f.sample(x, y))
                }
                (None, None) => 0.3,
            }
            .clamp(0.0, 1.0);
            arow[i] = ab;
            if ab > 0.0 {
                row_abs = true;
            }
            let bump = ph.unwrap_or_else(|| {
                if rough > 0.01 {
                    0.5 + 0.5 * n.fbm2(doodla_core::noise::NoiseKind::Gradient, xm / 1.2, ym / 1.2, 2.0, 0.5)
                } else {
                    0.5
                }
            });
            grow[i] = relief_mm * bump;
            grrow[i] = bump;
            // Pinning: gentle long-wavelength variation on bare boards so drip spacing
            // emerges from liquid thickness rather than noisy surface bumps; stronger catch on paper.
            if has_paper {
                let snag = n.fbm2(doodla_core::noise::NoiseKind::Gradient, xm / 6.0 + 17.0, ym / 6.0, 2.0, 0.45);
                prow[i] = (1.0 + rough as f32 * (0.45 * snag + 0.35 * (0.5 - bump))).clamp(0.4, 1.8);
            } else if rough > 0.01 {
                let snag = n.fbm2(doodla_core::noise::NoiseKind::Gradient, xm / 18.0 + 17.0, ym / 18.0, 2.0, 0.35);
                prow[i] = (1.0 + rough as f32 * (0.10 * snag + 0.05 * (0.5 - bump))).clamp(0.85, 1.18);
            } else {
                prow[i] = 1.0;
            }
            // Paper water & capillary fiber permeability (only needed when wet or absorbent).
            let wv = wet.at(x, y).clamp(0.0, 1.0) as f32;
            if wv > 0.0 {
                wrow[i] = wv * cap;
                row_wet = true;
            }
            if wv > 0.0 || ab > 0.0 {
                // Drive permeability from paper absorbency and valleys (1 - height),
                // reinforced by directional fiber channels so wet-paper spreading and
                // blooms form organic branching lobes and cauliflower fingers.
                let valley = (0.5 - bump) * 2.0; // positive in valleys, negative on peaks
                let abs_drive = (ab - 0.5) * 2.0;
                let ang = std::f64::consts::PI
                    * n.fbm2(doodla_core::noise::NoiseKind::Gradient, xm / 5.5 + 7.0, ym / 5.5 - 3.0, 2.0, 0.5) as f64;
                let (sa, ca) = ang.sin_cos();
                let (u, v) = (xm * ca + ym * sa, -xm * sa + ym * ca);
                let s1 = 1.0
                    - n.fbm2(doodla_core::noise::NoiseKind::Gradient, u / 0.55 + 11.0, v / 3.2 - 5.0, 2.0, 0.55).abs();
                let s2 = 1.0
                    - n.fbm2(doodla_core::noise::NoiseKind::Gradient, v / 0.65 - 19.0, u / 3.4 + 8.0, 2.0, 0.55).abs();
                let chan = (s1 * s1).max(s2 * s2) * 2.0 - 0.8;
                let p_term = if has_paper { 2.8 * valley + 2.6 * abs_drive } else { 0.8 * valley };
                frow[i] = (p_term + 2.1 * chan).exp().clamp(0.04, 16.0);
            } else {
                frow[i] = 1.0;
            }
        }
        if row_abs {
            any_absorb.store(1, Ordering::Relaxed);
        }
        if row_wet {
            any_water.store(1, Ordering::Relaxed);
        }
    });
    drop(rows);

    sim.has_absorb = any_absorb.load(Ordering::Relaxed) != 0;
    sim.has_water = any_water.load(Ordering::Relaxed) != 0;

    // Only register water and populate the wet-paper sheen when the sheet is actually wet.
    if sim.has_water {
        let wi = sim.liquid(&Liquid::preset("water"))?;
        let q = sim.palette[wi as usize].q;
        let inv_cap = 1.0 / cap.max(1e-6);
        let w_ref = &sim.w;
        let mut hm_rows: Vec<(&mut [f32], &mut [f32])> = sim.h.chunks_mut(nx).zip(sim.m.chunks_mut(nx * NP)).collect();
        par::rows_mut(&mut hm_rows, 1, |j, slot| {
            let (hrow, mrow) = &mut slot[0];
            let wrow = &w_ref[j * nx..(j + 1) * nx];
            for i in 0..nx {
                let wv = wrow[i] * inv_cap;
                if wv > 0.0 {
                    let dh = WET_FILM * wv;
                    hrow[i] += dh;
                    for p in 0..NP {
                        mrow[p * nx + i] += dh * q[p];
                    }
                }
            }
        });
    }

    // Smooth relief, grain, and absorbency at the scale of the simulation cells (skip
    // unnecessary blurs when uniform).
    let gext = sim.grid_extent();
    if has_paper || rough > 0.01 {
        for v in [&mut sim.ground, &mut sim.grain] {
            let mut f = Field::from_data(nx, ny, gext, std::mem::take(v));
            doodla_core::blur::gaussian_field(&mut f, 0.8, 0.8, doodla_core::blur::Edge::Extend);
            *v = f.data;
        }
    }
    if sim.has_absorb && (paper_abs.is_some() || absorb_param.is_some_and(|s| s.constant().is_none())) {
        let mut f = Field::from_data(nx, ny, gext, std::mem::take(&mut sim.absorb));
        doodla_core::blur::gaussian_field(&mut f, 0.8, 0.8, doodla_core::blur::Edge::Extend);
        sim.absorb = f.data;
    }
    sim.paper_height = paper_h;
    sim.paper_absorb = paper_abs;
    Ok(Value::Object(Object::new("fluid", sim)))
}

// ---- Adding liquid ----------------------------------------------------------------

/// `fluid.drop(center, diameter=...)`.
pub const DROP: OpSpec = OpSpec {
    name: "fluid.drop",
    family: "fluid",
    kind: OpKind::Method,
    doc: "Drops liquid at center=(x, y), or at each of a list of centers. Each lands as a rounded drop that \
          spreads, pins, soaks in and dries with a darker rim. Example: `f = dd.fluid(); f.drop((100, 100), \
          diameter=\"8mm\"); p.draw_fluid(f)` is one ink drop.",
    params: &[
        ParamSpec::new("center", ParamKind::Any, DefaultValue::Required)
            .doc("Where, in document units: (x, y), or a list of (x, y) for many drops."),
        ParamSpec::new("diameter", ParamKind::Any, DefaultValue::None)
            .doc("Diameter where it lands, document units (or '8mm'); a number or one per drop. Default 6 mm."),
        liquid_param("ink"),
        COLOR,
        VISCOSITY,
        TENSION,
        WETTING,
        DENSITY,
        PIGMENT,
        OPACITY,
        GLOSS,
        SOLIDS,
        GRANULATION,
    ],
    run: drop_op,
};

fn drop_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (xs, ys) = centers(p.get("center"), "drop: center")?;
    ctx.check_count("drops", xs.len(), MAX_POINTS)?;
    let l = liquid_of(p, None)?;
    let env = ctx_env(ctx);
    adding(ctx, |sim| {
        let sizes = match p.get("diameter") {
            Value::None => vec![6.0 / sim.mm],
            Value::Str(s) => vec![doodla_core::op::parse_length(s, &env).map_err(Error::value)?],
            v => numbers(v, "drop: diameter")?,
        };
        if sizes.len() != 1 && sizes.len() != xs.len() {
            return Err(Error::value(format!(
                "drop: diameter needs one value or one per drop ({}), got {}",
                xs.len(),
                sizes.len()
            )));
        }
        if let Some(bad) = sizes.iter().find(|s| !(s.is_finite() && **s >= 0.0)) {
            return Err(Error::value(format!("drop: diameter must be a finite number of at least 0, got {bad}")));
        }
        doodla_core::op::check_count("fluid.drop", "droplets on the sheet", sim.dots.len() + xs.len(), MAX_POINTS)?;
        let li = sim.liquid(&l)?;
        for (k, (&x, &y)) in xs.iter().zip(&ys).enumerate() {
            let s = sizes[k.min(sizes.len() - 1)];
            sim.drop_at(x, y, s, li);
        }
        Ok(Value::None)
    })
}

/// Whether two rectangles cover the same area to within `tol` document units.
fn same_area(a: doodla_core::Rect, b: doodla_core::Rect, tol: f64) -> bool {
    (a.x - b.x).abs() <= tol && (a.y - b.y).abs() <= tol && (a.w - b.w).abs() <= tol && (a.h - b.h).abs() <= tol
}

fn ctx_env(ctx: &OpCtx) -> doodla_core::op::Env {
    doodla_core::op::Env {
        density: ctx.density,
        inch: ctx.inch,
        extent: ctx.extent,
        canvas: ctx.canvas,
        seed: ctx.seed,
    }
}

/// `fluid.splatter(center, ...)`.
pub const SPLATTER: OpSpec = OpSpec {
    name: "fluid.splatter",
    family: "fluid",
    kind: OpKind::Method,
    doc: "Flings liquid at center=(x, y): a body where it hits, rim fingers ending in beads, and satellite \
          droplets that stretch into streaks further out. Give angle for a sideways throw. Example: `f = dd.fluid(); \
          f.splatter((150, 150)); p.draw_fluid(f)` is an ink splatter there.",
    params: &[
        ParamSpec::point("center")
            .required()
            .geo(doodla_core::op::Geo::None)
            .doc("Impact point (x, y), document units."),
        ParamSpec::new("diameter", ParamKind::Length, DefaultValue::None)
            .range(0.0, 1e7)
            .doc("How far the droplets reach (diameter), document units. Default 60 mm."),
        ParamSpec::float("energy", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How hard it is thrown: 0 a dropped blob, 1 a violent fling with long streaks and many droplets."),
        ParamSpec::new("angle", ParamKind::Angle, DefaultValue::None)
            .doc("Direction of a sideways throw (0 to the right, '90deg' down the page); none flings straight down."),
        ParamSpec::angle("spread", 0.5)
            .range(0.0, 3.2)
            .doc("Half-width of the fan of droplets for a sideways throw, radians or '30deg'."),
        ParamSpec::float("load", 1.0)
            .range(0.05, 5.0)
            .sweep(0.3, 2.0)
            .doc("How much liquid, relative to a normal flick."),
        liquid_param("ink"),
        COLOR,
        VISCOSITY,
        TENSION,
        WETTING,
        DENSITY,
        PIGMENT,
        OPACITY,
        GLOSS,
        SOLIDS,
        GRANULATION,
        SEED,
    ],
    run: splatter_op,
};

fn splatter_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let l = liquid_of(p, None)?;
    let seed = p.is_set("seed").then(|| p.seed("seed"));
    adding(ctx, |sim| {
        let li = sim.liquid(&l)?;
        let size = len_or_mm(p, "diameter", 60.0, sim);
        let angle = p.is_set("angle").then(|| p.angle("angle"));
        let [x, y] = p.point_doc("center").unwrap_or([0.0, 0.0]);
        // A splatter keeps at most a few thousand droplets.
        doodla_core::op::check_count("fluid.splatter", "droplets on the sheet", sim.dots.len() + 8000, MAX_POINTS)?;
        let mut rng = sim.next_rng(seed);
        sim.splatter(x, y, size, p.f("energy"), angle, p.angle("spread"), p.f("load"), li, &mut rng);
        Ok(Value::None)
    })
}

/// `fluid.pour(points, ...)`.
pub const POUR: OpSpec = OpSpec {
    name: "fluid.pour",
    family: "fluid",
    kind: OpKind::Method,
    doc: "Pours liquid along a path (an (N, 2) array; one point pours in place) over a few seconds while the \
          sheet flows. A list of colors pours them in turns like a cup layered with paint: poured in place and \
          then tilted, they make marbled cells and lacing. Example: `f.pour([[150, 150]], volume_ml=10, \
          color=[\"#13315c\", \"#f2c14e\", \"#faf3dd\"])`; to cover the whole sheet, use cover().",
    params: &[
        ParamSpec::new("points", ParamKind::Any, DefaultValue::Required)
            .doc("Where the stream lands, document units: (x, y), or an (N, 2) path followed at an even pace."),
        ParamSpec::float("volume_ml", 5.0)
            .range(0.0, 1e6)
            .sweep(1.0, 20.0)
            .doc("Milliliters poured (a 10-inch sheet takes 20 to 60 ml to cover)."),
        ParamSpec::float("duration", 3.0)
            .range(0.01, 600.0)
            .sweep(0.5, 8.0)
            .doc("Seconds the pour takes; the sheet flows meanwhile."),
        ParamSpec::new("width", ParamKind::Length, DefaultValue::None)
            .range(0.0, 1e7)
            .doc("Width of the stream where it lands, document units. Default 6 mm."),
        ParamSpec::int("cycles", 3)
            .range(1.0, 100.0)
            .doc("With a list of colors: how many times the sequence repeats during the pour."),
        ParamSpec::bool("wait", true).doc(
            "True runs the sheet until the pour ends; False starts it and returns at once, so later run() calls \
             show it landing (frames of a pour in progress).",
        ),
        liquid_param("acrylic"),
        ParamSpec::new("color", ParamKind::Any, DefaultValue::None)
            .doc("A color, or a list of colors poured in turns; defaults to the liquid's own."),
        VISCOSITY,
        TENSION,
        WETTING,
        DENSITY,
        PIGMENT,
        OPACITY,
        GLOSS,
        SOLIDS,
        GRANULATION,
        SEED,
    ],
    run: pour_op,
};

fn pour_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let pts = path_of(p.get("points"), "pour: points")?;
    if pts.is_empty() {
        return Err(Error::value("pour: points is empty".to_string()));
    }
    ctx.check_count("points", pts.len(), MAX_POINTS)?;
    let colors: Vec<Value> = match p.get("color") {
        Value::List(items) if items.iter().all(|i| !matches!(i, Value::Int(_) | Value::Float(_))) => items.clone(),
        Value::Array(a) if a.shape.len() == 2 && (a.shape[1] == 3 || a.shape[1] == 4) => a
            .data
            .chunks_exact(a.shape[1])
            .map(|c| Value::List(c.iter().map(|&v| Value::Float(v as f64)).collect()))
            .collect(),
        Value::None => Vec::new(),
        v => vec![v.clone()],
    };
    ctx.check_count("colors", colors.len(), 256)?;
    let mut liquids = Vec::new();
    if colors.is_empty() {
        liquids.push(liquid_of(p, None)?);
    } else {
        for c in &colors {
            liquids.push(liquid_of(p, Some(c))?);
        }
    }
    let seed = p.is_set("seed").then(|| p.seed("seed"));
    let duration = p.f("duration");
    adding(ctx, |sim| {
        let idx = liquids.iter().map(|l| sim.liquid(l)).collect::<Result<Vec<u16>>>()?;
        let width = len_or_mm(p, "width", 6.0, sim);
        let mut rng = sim.next_rng(seed);
        sim.pour(&pts, width, p.f("volume_ml"), duration, &idx, p.i("cycles") as usize, &mut rng);
        if p.b("wait") {
            sim.advance(duration);
        }
        Ok(Value::None)
    })
}

/// `fluid.brush(points, ...)`.
pub const BRUSH: OpSpec = OpSpec {
    name: "fluid.brush",
    family: "fluid",
    kind: OpKind::Method,
    doc: "Paints a stroke with a loaded brush along a path: ridged by the bristles, thinning as the brush \
          unloads and breaking into dry-brush streaks at the end. Thin paint then levels and pools; thick paint \
          keeps its ridges.",
    params: &[
        ParamSpec::new("points", ParamKind::Any, DefaultValue::Required)
            .doc("The stroke, an (N, 2) array in document units (or a list of strokes)."),
        ParamSpec::new("tip_width", ParamKind::Length, DefaultValue::None)
            .range(0.0, 1e7)
            .doc("Brush width, document units. Default 12 mm."),
        ParamSpec::float("load", 0.7)
            .range(0.0, 1.0)
            .sweep(0.1, 1.0)
            .doc("How much paint is on the brush: low runs dry quickly into broken streaks."),
        liquid_param("acrylic"),
        COLOR,
        VISCOSITY,
        TENSION,
        WETTING,
        DENSITY,
        PIGMENT,
        OPACITY,
        GLOSS,
        SOLIDS,
        GRANULATION,
        SEED,
    ],
    run: brush_op,
};

fn brush_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let strokes = doodla_strokes::input::strokes(p.get("points"), "brush: points")?;
    ctx.check_count("points", strokes.iter().map(|s| s.pts.len()).sum(), MAX_POINTS)?;
    let l = liquid_of(p, None)?;
    let seed = p.is_set("seed").then(|| p.seed("seed"));
    adding(ctx, |sim| {
        let li = sim.liquid(&l)?;
        // Each stroke scans its path for every cell it covers.
        let size = len_or_mm(p, "tip_width", 12.0, sim);
        let mut work = 0usize;
        for s in &strokes {
            let (bx0, by0, bx1, by1) = crate::add::Polyline::new(&s.pts).bounds();
            let cells = (((bx1 - bx0 + size) / sim.cell).ceil().max(1.0)
                * ((by1 - by0 + size) / sim.cell).ceil().max(1.0))
            .min(sim.nx as f64 * sim.ny as f64);
            work = work.saturating_add((cells * s.pts.len() as f64).min(usize::MAX as f64) as usize);
        }
        doodla_core::op::check_count("fluid.brush", "cells times path points", work, 2_000_000_000)?;
        for s in &strokes {
            let mut rng = sim.next_rng(seed);
            sim.brush(&s.pts, size, p.f("load"), li, &mut rng);
        }
        Ok(Value::None)
    })
}

/// `fluid.fill(shape, ...)`.
pub const FILL: OpSpec = OpSpec {
    name: "fluid.fill",
    family: "fluid",
    kind: OpKind::Method,
    doc: "Floods a region with liquid: a polygon (an (N, 2) array, or a list of them, holes by even-odd), \
          letter outlines from text_paths(), or a Field (0..1) giving the depth fraction per point. Example: \
          `f = dd.fluid(absorbency=0); f.fill(dd.text_field(\"pour\", x=150, y=150, align=\"center\", \
          valign=\"center\", font_size=120), liquid=\"resin\"); p.draw_fluid(f)` is glossy resin letters.",
    params: &[
        ParamSpec::new("shape", ParamKind::Any, DefaultValue::Required).doc("The region: polygon(s) or a Field."),
        ParamSpec::new("depth", ParamKind::Length, DefaultValue::None)
            .range(0.0, 1e7)
            .doc(
                "How deep the liquid is laid, document units (or '0.3mm'). Default 0.3 mm (a wet wash) for ink, \
                 watercolor and water, 0.6 mm for gouache, 1.2 mm (a thick glossy layer) for acrylic, enamel and resin.",
            ),
        liquid_param("watercolor"),
        COLOR,
        VISCOSITY,
        TENSION,
        WETTING,
        DENSITY,
        PIGMENT,
        OPACITY,
        GLOSS,
        SOLIDS,
        GRANULATION,
    ],
    run: fill_op,
};

/// Depth a fill lays when none is given, mm: a wet wash for thin liquids, a thick
/// glossy layer for paints and resin.
fn default_depth(liquid: &str) -> f64 {
    match liquid {
        "acrylic" | "enamel" | "resin" => 1.2,
        "gouache" => 0.6,
        _ => 0.3,
    }
}

fn fill_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let l = liquid_of(p, None)?;
    let shape = p.get("shape").clone();
    if let Value::Field(f) = &shape {
        checked_field(f, "fill: shape")?;
    }
    adding(ctx, |sim| {
        let li = sim.liquid(&l)?;
        let depth = len_or_mm(p, "depth", default_depth(p.s("liquid")), sim) * sim.mm;
        match &shape {
            Value::Field(f) => sim.fill_field(f, depth, li),
            v => {
                let polys = doodla_strokes::input::shapes(v, "fill: shape")?;
                let edges: usize = polys.iter().map(|s| s.len()).sum();
                ctx.check_count("polygon points", edges, MAX_POINTS)?;
                let (ox, oy, c) = (sim.origin.0, sim.origin.1, sim.cell);
                let grid: Vec<Vec<[f64; 2]>> =
                    polys.iter().map(|s| s.iter().map(|q| [(q[0] - ox) / c, (q[1] - oy) / c]).collect()).collect();
                if let Some(cov) = doodla_strokes::fill::coverage(&grid, 1.0, sim.nx, sim.ny) {
                    sim.fill_with(depth, li, |i, j| {
                        if i >= cov.x0 && i < cov.x0 + cov.w && j >= cov.y0 && j < cov.y0 + cov.h {
                            cov.data[(j - cov.y0) * cov.w + i - cov.x0]
                        } else {
                            0.0
                        }
                    });
                }
            }
        }
        Ok(Value::None)
    })
}

/// `fluid.run(time, ...)`.
pub const RUN: OpSpec = OpSpec {
    name: "fluid.run",
    family: "fluid",
    kind: OpKind::Method,
    doc: "Lets the liquid flow for `duration` seconds: it levels, runs downhill on a tilted sheet (drips), soaks in \
          and starts to dry. Tilt and direction, when given, stay for later runs and pours. Deterministic: the \
          same calls give the same state, so a program can run(t) for frames of motion.",
    params: &[
        ParamSpec::float("duration", 2.0).range(0.0, 3600.0).sweep(0.5, 20.0).doc(
            "Seconds. Watery liquids settle within a second or two; thick paint keeps moving for tens of seconds.",
        ),
        ParamSpec::new("tilt", ParamKind::Angle, DefaultValue::None)
            .range(0.0, FRAC_PI_2)
            .doc("Tilt the sheet first: radians from flat, or '30deg'; '90deg' is upright."),
        ParamSpec::new("direction", ParamKind::Angle, DefaultValue::None)
            .doc("Which way is downhill on the canvas ('90deg' down the page, 0 to the right)."),
    ],
    run: run_op,
};

fn run_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_sim(ctx, |sim| {
        if p.is_set("tilt") {
            sim.tilt = p.angle("tilt");
        }
        if p.is_set("direction") {
            sim.direction = p.angle("direction");
        }
        sim.advance(p.f("duration"));
        Ok(Value::None)
    })
}

/// `fluid.field(name)`.
pub const FIELD: OpSpec = OpSpec {
    name: "fluid.field",
    family: "fluid",
    kind: OpKind::Method,
    doc: "The state as a Field on the simulation grid, at the time the last run reached: height (liquid \
          thickness in document units, for relief and glass), thickness_mm (the same in millimeters), \
          paper_wetness (paper water 0..1), stain (pigment soaked into the paper) or pigment (pigment carried by \
          the liquid). For the drawn film on a layer's grid, use fluid_film().",
    params: &[ParamSpec::choice(
        "quantity",
        &["height", "thickness_mm", "paper_wetness", "stain", "pigment"],
        "height",
    )
    .doc("Which quantity.")],
    run: field_op,
};

fn field_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_sim(ctx, |sim| {
        let sim = sim.view();
        let ext = sim.grid_extent();
        let data: Vec<f32> = match p.s("quantity") {
            "paper_wetness" => sim.w.iter().map(|&w| (w / sim.cap).clamp(0.0, 1.0)).collect(),
            "height" => sim.thickness().into_iter().map(|t| (t as f64 / sim.mm) as f32).collect(),
            "stain" => sim.stain.chunks_exact(SS).map(|c| c.iter().sum::<f32>()).collect(),
            "pigment" => {
                (0..sim.nx * sim.ny).map(|k| (P_K..P_K + 6).map(|c| sim.m[sim.m_idx_k(k, c)]).sum::<f32>()).collect()
            }
            _ => sim.thickness(),
        };
        Ok(Value::Field(Arc::new(Field::from_data(sim.nx, sim.ny, ext, data))))
    })
}

// ---- Drawing ----------------------------------------------------------------------

/// `layer.draw_fluid(f, ...)`.
pub const DRAW_FLUID: OpSpec = OpSpec {
    name: "draw_fluid",
    family: "fluid",
    kind: OpKind::Material,
    doc: "Draws a fluid onto the layer: dried by default, with stain, darker edge rings, granulation and glossy \
          relief where the film is thick; or wet as it is now. Returns the layer; fluid_film() gives the drawn \
          film's height and coverage as Fields.",
    params: &[
        ParamSpec::new("fluid", ParamKind::Object, DefaultValue::Required).doc("The sheet made by fluid()."),
        ParamSpec::choice("finish", &["dry", "wet"], "dry").doc("Draw it dried, or wet as it is at this moment."),
        ParamSpec::float("ring", 1.0)
            .range(0.0, 3.0)
            .sweep(0.0, 2.0)
            .doc("Strength of the dark rings watery liquids leave at their edges as they dry."),
        ParamSpec::float("relief", 1.0)
            .range(0.0, 10.0)
            .sweep(0.0, 3.0)
            .doc("Light the film's thickness as relief (1 true to life, 0 flat)."),
        ParamSpec::new("gloss", ParamKind::Float, DefaultValue::None)
            .range(0.0, 1.0)
            .doc("Override every liquid's gloss, 0 matte to 1 glassy."),
        ParamSpec::angle("light_angle", -0.75 * std::f64::consts::PI)
            .doc("Where the light comes from (0 the right, '-90deg' the top); default upper left."),
        ParamSpec::angle("light_elevation", 0.6)
            .range(0.02, FRAC_PI_2)
            .doc("Height of the light above the sheet, radians or '35deg'."),
        ParamSpec::choice("environment", &Environment::NAMES, "studio")
            .doc("What glossy liquid reflects: studio, softbox, window, dark or sky."),
    ],
    run: draw_fluid_op,
};

fn draw_fluid_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let obj = match p.get("fluid") {
        Value::Object(o) => o.clone(),
        v => {
            return Err(Error::type_(format!(
                "draw_fluid: fluid expects the object fluid() makes, got {}",
                v.type_name()
            )));
        }
    };
    let opts = DrawOpts {
        dry: p.s("finish") == "dry",
        ring: p.f("ring") as f32,
        relief: p.f("relief") as f32,
        gloss: p.is_set("gloss").then(|| p.f("gloss") as f32),
        light: Light::directional(p.angle("light_angle"), p.angle("light_elevation")),
        env: Environment::named(p.s("environment")).unwrap_or(doodla_relief::surface::STUDIO),
    };
    let layer = ctx.layer()?;
    obj.with::<Sim, _>(|sim| {
        let sim = sim.view();
        crate::render::check_budget(layer, &sim, "draw_fluid")?;
        draw(layer, &sim, &opts);
        Ok::<_, Error>(())
    })??;
    Ok(Value::None)
}

/// `fluid_film(f)`: the drawn film as Fields, without drawing it.
pub const FLUID_FILM: OpSpec = OpSpec {
    name: "fluid_film",
    family: "fluid",
    kind: OpKind::Field,
    doc: "The film draw_fluid() would lay, as Fields on the canvas grid, without drawing it: {'height': film \
          thickness in document units (for relief lighting), 'coverage': where liquid or stain is, 0..1}.",
    params: &[
        ParamSpec::new("fluid", ParamKind::Object, DefaultValue::Required).doc("The sheet made by fluid()."),
        ParamSpec::choice("finish", &["dry", "wet"], "dry").doc("The film dried, or wet as it is at this moment."),
    ],
    run: fluid_film_op,
};

fn fluid_film_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let obj = match p.get("fluid") {
        Value::Object(o) => o.clone(),
        v => {
            return Err(Error::type_(format!(
                "fluid_film: fluid expects the object fluid() makes, got {}",
                v.type_name()
            )));
        }
    };
    let opts = DrawOpts {
        dry: p.s("finish") == "dry",
        ring: 1.0,
        relief: 1.0, // as draw_fluid draws it: the dome and meniscus shape the height
        gloss: None,
        light: Light::directional(-0.75 * std::f64::consts::PI, 0.6),
        env: doodla_relief::surface::STUDIO,
    };
    let (w, h) = ctx.grid();
    ctx.check_grid("fluid_film", w, h, 1 << 28)?;
    let mut layer = doodla_core::Layer::new(w, h, ctx.density);
    layer.origin = (ctx.extent.x, ctx.extent.y);
    let drawn = obj.with::<Sim, _>(|sim| {
        let sim = sim.view();
        crate::render::check_budget(&layer, &sim, "fluid_film")?;
        Ok::<_, Error>(draw(&mut layer, &sim, &opts))
    })??;
    Ok(Value::Dict(vec![
        ("height".into(), Value::Field(Arc::new(drawn.height))),
        ("coverage".into(), Value::Field(Arc::new(drawn.coverage))),
    ]))
}

// ---- Common jobs in one call ------------------------------------------------------------

/// `fluid.drip(points, ...)`.
pub const DRIP: OpSpec = OpSpec {
    name: "fluid.drip",
    family: "fluid",
    kind: OpKind::Method,
    doc: "Paint dripping from an edge: lays a heavy band of paint along the path, stands the sheet up and lets \
          it run for a while, so drips run down from the band with round heads and thin trails. Example: \
          `f = dd.fluid(absorbency=0); f.drip([[20, 40], [280, 40]], color=\"#b5172b\"); p.draw_fluid(f)`.",
    params: &[
        ParamSpec::new("points", ParamKind::Any, DefaultValue::Required)
            .doc("The edge the paint runs from, an (N, 2) array in document units (or a list of strokes)."),
        ParamSpec::new("width", ParamKind::Length, DefaultValue::None)
            .range(0.0, 1e7)
            .doc("Width of the band of paint, document units. Default 8 mm."),
        ParamSpec::float("load", 0.8).range(0.0, 1.0).sweep(0.3, 1.0).doc("How heavily it is laid: more runs further."),
        ParamSpec::float("duration", 15.0)
            .range(0.0, 3600.0)
            .sweep(2.0, 40.0)
            .doc("Seconds it runs; the drips lengthen with time."),
        ParamSpec::new("tilt", ParamKind::Angle, DefaultValue::None)
            .range(0.0, FRAC_PI_2)
            .doc("How far the sheet stands up; default upright ('90deg'). It stays for later runs."),
        ParamSpec::new("direction", ParamKind::Angle, DefaultValue::None)
            .doc("Which way is downhill; default down the page ('90deg')."),
        liquid_param("enamel"),
        COLOR,
        VISCOSITY,
        TENSION,
        WETTING,
        DENSITY,
        PIGMENT,
        OPACITY,
        GLOSS,
        SOLIDS,
        GRANULATION,
        SEED,
    ],
    run: drip_op,
};

fn drip_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let strokes = doodla_strokes::input::strokes(p.get("points"), "drip: points")?;
    ctx.check_count("points", strokes.iter().map(|s| s.pts.len()).sum(), MAX_POINTS)?;
    let l = liquid_of(p, None)?;
    let seed = p.is_set("seed").then(|| p.seed("seed"));
    adding(ctx, |sim| {
        let li = sim.liquid(&l)?;
        let size = len_or_mm(p, "width", 8.0, sim);
        for s in &strokes {
            let mut rng = sim.next_rng(seed);
            sim.brush(&s.pts, size, p.f("load"), li, &mut rng);
        }
        sim.tilt = if p.is_set("tilt") { p.angle("tilt") } else { FRAC_PI_2 };
        sim.direction = if p.is_set("direction") { p.angle("direction") } else { FRAC_PI_2 };
        sim.advance(p.f("duration"));
        Ok(Value::None)
    })
}

/// Where the spiral of a cover pour starts, from the sheet's seed.
fn rng_turn(seed: u64) -> f64 {
    doodla_core::rng::Rng::new(seed ^ 0xc0e7, 1).range(0.0, std::f64::consts::TAU)
}

/// A palette for poured-paint backgrounds when no colors are given.
const COVER_COLORS: [&str; 5] = ["#13315c", "#f2c14e", "#f78154", "#4d9078", "#faf3dd"];

/// `fluid.cover(...)`.
pub const COVER: OpSpec = OpSpec {
    name: "fluid.cover",
    family: "fluid",
    kind: OpKind::Method,
    doc: "A poured-paint background: pours a cup layered with the colors in a spiral over the sheet, then tilts \
          the sheet three ways so the paint runs out toward the edges in marbled cells and lacing. Example: \
          `f = dd.fluid(absorbency=0); f.cover(color=[\"#13315c\", \"#f2c14e\", \"#f78154\", \"#faf3dd\"]); \
          p.draw_fluid(f)`.",
    params: &[
        ParamSpec::new("color", ParamKind::Any, DefaultValue::None)
            .doc("The colors poured in turns (a list); default navy, gold, coral, green and cream."),
        ParamSpec::new("volume_ml", ParamKind::Float, DefaultValue::None)
            .range(0.0, 1e6)
            .doc("Milliliters poured; default enough to cover the sheet (about 1.5 ml per 10 square cm)."),
        ParamSpec::int("cycles", 6).range(1.0, 100.0).doc("How many times the colors repeat in the cup."),
        ParamSpec::angle("tilt", 0.45)
            .range(0.0, FRAC_PI_2)
            .doc("How far the sheet is tilted each way; more runs the paint further and thinner."),
        liquid_param("acrylic"),
        VISCOSITY,
        TENSION,
        WETTING,
        DENSITY,
        PIGMENT,
        OPACITY,
        GLOSS,
        SOLIDS,
        GRANULATION,
        SEED,
    ],
    run: cover_op,
};

fn cover_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let colors: Vec<Value> = match p.get("color") {
        Value::List(items) if items.iter().all(|i| !matches!(i, Value::Int(_) | Value::Float(_))) => items.clone(),
        Value::None => COVER_COLORS.iter().map(|c| Value::Str((*c).into())).collect(),
        v => vec![v.clone()],
    };
    ctx.check_count("colors", colors.len(), 256)?;
    let liquids = colors.iter().map(|c| liquid_of(p, Some(c))).collect::<Result<Vec<_>>>()?;
    let seed = p.is_set("seed").then(|| p.seed("seed"));
    adding(ctx, |sim| {
        let idx = liquids.iter().map(|l| sim.liquid(l)).collect::<Result<Vec<u16>>>()?;
        let g = sim.grid_extent();
        let area_mm2 = g.w * g.h * sim.mm * sim.mm;
        let ml = if p.is_set("volume_ml") { p.f("volume_ml") } else { area_mm2 * 1.5e-3 };
        // A loose spiral out from the middle: the layers of the cup land as bands
        // that the tilts stretch into cells.
        let (cx, cy) = (g.x + 0.5 * g.w, g.y + 0.5 * g.h);
        let reach = 0.3 * g.w.min(g.h);
        let turn0 = rng_turn(sim.seed);
        let spiral: Vec<[f64; 2]> = (0..=90)
            .map(|k| {
                let t = k as f64 / 90.0;
                let a = turn0 + t * 3.0 * std::f64::consts::TAU;
                let r = reach * (0.08 + 0.92 * t);
                [cx + r * a.cos(), cy + r * a.sin()]
            })
            .collect();
        let width = (0.035 * g.w.min(g.h)).max(4.0 / sim.mm);
        let mut rng = sim.next_rng(seed);
        sim.pour(&spiral, width, ml, 8.0, &idx, p.i("cycles").max(1) as usize, &mut rng);
        sim.advance(8.0);
        let tilt = p.angle("tilt");
        for (dir_deg, secs, k) in [(30.0f64, 4.0, 1.0), (210.0, 4.0, 1.0), (120.0, 3.0, 0.8)] {
            sim.tilt = tilt * k;
            sim.direction = dir_deg.to_radians();
            sim.advance(secs);
        }
        Ok(Value::None)
    })
}

/// `fluid.bloom(center, ...)`.
pub const BLOOM: OpSpec = OpSpec {
    name: "fluid.bloom",
    family: "fluid",
    kind: OpKind::Method,
    doc: "An ink drop blooming on wet paper: wets the paper around center=(x, y), drops the ink and lets it \
          feather out along the fibers for a few seconds. (Not bloom, the lens glow in effects.) Example: \
          `p.paper(\"cold_press\"); f = dd.fluid(paper=\"cold_press\"); f.bloom((150, 150)); p.draw_fluid(f)`.",
    params: &[
        ParamSpec::point("center").required().geo(doodla_core::op::Geo::None).doc("Where (x, y), document units."),
        ParamSpec::new("diameter", ParamKind::Length, DefaultValue::None)
            .range(0.0, 1e7)
            .doc("Diameter of the drop where it lands, document units. Default 9 mm."),
        ParamSpec::float("paper_wetness", 1.0)
            .range(0.0, 1.0)
            .doc("How wet the paper is under it, 0..1: wetter paper feathers further and softer."),
        ParamSpec::float("spread", 5.0).range(1.0, 10.0).doc("How far the wet patch reaches, in drop diameters."),
        ParamSpec::float("duration", 4.0).range(0.0, 3600.0).sweep(0.5, 10.0).doc("Seconds it blooms."),
        liquid_param("ink"),
        COLOR,
        VISCOSITY,
        TENSION,
        WETTING,
        DENSITY,
        PIGMENT,
        OPACITY,
        GLOSS,
        SOLIDS,
        GRANULATION,
    ],
    run: bloom_op,
};

fn bloom_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let l = liquid_of(p, None)?;
    adding(ctx, |sim| {
        let size = len_or_mm(p, "diameter", 9.0, sim);
        let [x, y] = p.point_doc("center").unwrap_or([0.0, 0.0]);
        let water = sim.liquid(&Liquid::preset("water"))?;
        sim.wet_patch(x, y, 0.5 * size * p.f("spread"), p.f("paper_wetness") as f32, WET_FILM, water);
        let li = sim.liquid(&l)?;
        sim.drop_at(x, y, size, li);
        sim.advance(p.f("duration"));
        Ok(Value::None)
    })
}
