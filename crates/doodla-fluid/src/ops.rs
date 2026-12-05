//! The registered ops: the `fluid` constructor, its methods, and `draw_fluid`.

use crate::liquid::{LIQUID_NAMES, Liquid, NP};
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
pub const OPS: [OpSpec; 9] = [FLUID, DROP, SPLATTER, POUR, BRUSH, FILL, RUN, FIELD, DRAW_FLUID];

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

/// A length argument in document units, or `mm` millimeters when not given.
fn len_or_mm(p: &Params, name: &str, mm: f64, sim: &Sim) -> f64 {
    if p.is_set(name) { p.f(name) } else { mm / sim.mm }
}

/// Numbers from a number, list or array.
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
          under a tilt, then draw it with layer.draw_fluid(f). Liquid flows by gravity, levels by surface tension, \
          pins at its edges, soaks into absorbent paper and dries with stain and edge rings. The simulation grid \
          is in document units, so previews match finals.",
    params: &[
        ParamSpec::layer("canvas").doc("The layer to cover, when not inside a program (which covers its canvas)."),
        ParamSpec::new("paper", ParamKind::Any, DefaultValue::None).doc(
            "The sheet: the dict paper() returns. Its absorbency and relief drive soaking and how edges catch.",
        ),
        ParamSpec::new("absorbency", ParamKind::Scalar, DefaultValue::None).varying().range(0.0, 1.0).doc(
            "How readily the surface drinks liquid, 0 (glass, enamel, primed board) to 1 (blotting paper); a \
             number or a Field. Default: the paper's, or 0.3.",
        ),
        ParamSpec::new("roughness", ParamKind::Float, DefaultValue::None)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("Surface roughness, 0..1: rough surfaces snag edges into ragged, irregular shapes. Default 0.2 (0.45 on paper)."),
        ParamSpec::scalar("wet", 0.0).range(0.0, 1.0).doc(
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
    let ext = match p.layer("canvas") {
        Some(l) => l.extent(),
        // The whole document, so a render of a region simulates the same sheet.
        None if ctx.canvas.w > 0.0 && ctx.canvas.h > 0.0 => ctx.canvas,
        None => ctx.extent,
    };
    if ext.w <= 0.0 || ext.h <= 0.0 {
        return Err(Error::type_(
            "fluid() needs a canvas: call it inside a program, or pass canvas=<layer>".to_string(),
        ));
    }
    let mm = 25.4 / ctx.inch;
    let cell = if p.is_set("cell") {
        p.f("cell").max(1e-6)
    } else {
        // 0.4 mm, but no more than about 400 cells along the long edge.
        (0.4 / mm).max(ext.w.max(ext.h) / 400.0)
    };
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
            (get("absorbency"), get("height"))
        }
        Value::None => (None, None),
        v => return Err(Error::type_(format!("fluid: paper expects the dict paper() returns, got {}", v.type_name()))),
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
    let wet = p.scalar("wet");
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
        let wi = sim.liquid(&Liquid::preset("water"));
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

/// `fluid.drop(x, y, size=...)`.
pub const DROP: OpSpec = OpSpec {
    name: "fluid.drop",
    family: "fluid",
    kind: OpKind::Method,
    doc: "Drops liquid at (x, y): numbers, or equal lists for many drops. Each lands as a rounded drop that \
          spreads, pins, soaks in and dries with a darker rim.",
    params: &[
        ParamSpec::new("x", ParamKind::Any, DefaultValue::Required)
            .doc("Where, in document units: a number or a list."),
        ParamSpec::new("y", ParamKind::Any, DefaultValue::Required)
            .doc("Where, in document units: a number or a list."),
        ParamSpec::new("size", ParamKind::Any, DefaultValue::None)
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
    let xs = numbers(p.get("x"), "drop: x")?;
    let ys = numbers(p.get("y"), "drop: y")?;
    if xs.len() != ys.len() {
        return Err(Error::value("drop: x and y need the same number of values".to_string()));
    }
    let l = liquid_of(p, None)?;
    let env = ctx_env(ctx);
    with_sim(ctx, |sim| {
        let sizes = match p.get("size") {
            Value::None => vec![6.0 / sim.mm],
            Value::Str(s) => vec![doodla_core::op::parse_length(s, &env).map_err(Error::value)?],
            v => numbers(v, "drop: size")?,
        };
        let li = sim.liquid(&l);
        for (k, (&x, &y)) in xs.iter().zip(&ys).enumerate() {
            let s = sizes[k.min(sizes.len() - 1)];
            sim.drop_at(x, y, s, li);
        }
        Ok(Value::None)
    })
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

/// `fluid.splatter(x, y, ...)`.
pub const SPLATTER: OpSpec = OpSpec {
    name: "fluid.splatter",
    family: "fluid",
    kind: OpKind::Method,
    doc: "Flings liquid at (x, y): a body where it hits, rim fingers ending in beads, and satellite droplets that \
          stretch into streaks further out. Give angle for a sideways throw.",
    params: &[
        ParamSpec::float("x", 0.0).required().doc("Impact point, document units."),
        ParamSpec::float("y", 0.0).required().doc("Impact point, document units."),
        ParamSpec::new("size", ParamKind::Length, DefaultValue::None)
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
        ParamSpec::float("amount", 1.0)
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
    with_sim(ctx, |sim| {
        let li = sim.liquid(&l);
        let size = len_or_mm(p, "size", 60.0, sim);
        let angle = p.is_set("angle").then(|| p.angle("angle"));
        let mut rng = sim.next_rng(seed);
        sim.splatter(p.f("x"), p.f("y"), size, p.f("energy"), angle, p.angle("spread"), p.f("amount"), li, &mut rng);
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
          then tilted, they make marbled cells and lacing.",
    params: &[
        ParamSpec::new("points", ParamKind::Any, DefaultValue::Required)
            .doc("Where the stream lands, document units: (x, y), or an (N, 2) path followed at an even pace."),
        ParamSpec::float("amount", 5.0)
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
    let mut liquids = Vec::new();
    if colors.is_empty() {
        liquids.push(liquid_of(p, None)?);
    } else {
        for c in &colors {
            liquids.push(liquid_of(p, Some(c))?);
        }
    }
    let seed = p.is_set("seed").then(|| p.seed("seed"));
    with_sim(ctx, |sim| {
        let idx: Vec<u16> = liquids.iter().map(|l| sim.liquid(l)).collect();
        let width = len_or_mm(p, "width", 6.0, sim);
        let mut rng = sim.next_rng(seed);
        sim.pour(&pts, width, p.f("amount"), p.f("duration"), &idx, p.i("cycles") as usize, &mut rng);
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
        ParamSpec::new("size", ParamKind::Length, DefaultValue::None)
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
    let l = liquid_of(p, None)?;
    let seed = p.is_set("seed").then(|| p.seed("seed"));
    with_sim(ctx, |sim| {
        let li = sim.liquid(&l);
        let size = len_or_mm(p, "size", 12.0, sim);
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
          letter outlines from text_paths(), or a Field (0..1) giving the depth fraction per point.",
    params: &[
        ParamSpec::new("shape", ParamKind::Any, DefaultValue::Required).doc("The region: polygon(s) or a Field."),
        ParamSpec::new("depth", ParamKind::Length, DefaultValue::None)
            .range(0.0, 1e7)
            .doc("How deep the liquid is laid, document units (or '0.3mm'). Default 0.3 mm, a wet wash."),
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

fn fill_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let l = liquid_of(p, None)?;
    let shape = p.get("shape").clone();
    with_sim(ctx, |sim| {
        let li = sim.liquid(&l);
        let depth = len_or_mm(p, "depth", 0.3, sim) * sim.mm;
        match &shape {
            Value::Field(f) => sim.fill_field(f, depth, li),
            v => {
                let polys = doodla_strokes::input::shapes(v, "fill: shape")?;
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
    doc: "Lets the liquid flow for `time` seconds: it levels, runs downhill on a tilted sheet (drips), soaks in \
          and starts to dry. Tilt and direction, when given, stay for later runs and pours. Deterministic: the \
          same calls give the same state, so a program can run(t) for frames of motion.",
    params: &[
        ParamSpec::float("time", 2.0).range(0.0, 3600.0).sweep(0.5, 20.0).doc(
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
        sim.advance(p.f("time"), |_, _, _| {});
        Ok(Value::Float(sim.time))
    })
}

/// `fluid.field(name)`.
pub const FIELD: OpSpec = OpSpec {
    name: "fluid.field",
    family: "fluid",
    kind: OpKind::Method,
    doc: "The state as a Field on the simulation grid: thickness (mm of liquid), wet (paper water 0..1) or stain \
          (pigment soaked into the paper).",
    params: &[ParamSpec::choice("quantity", &["thickness", "wet", "stain"], "thickness").doc("Which quantity.")],
    run: field_op,
};

fn field_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    with_sim(ctx, |sim| {
        let ext = sim.grid_extent();
        let data: Vec<f32> = match p.s("quantity") {
            "wet" => sim.w.iter().map(|&w| (w / sim.cap).clamp(0.0, 1.0)).collect(),
            "stain" => sim.stain.chunks_exact(SS).map(|c| c.iter().sum::<f32>()).collect(),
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
          relief where the film is thick; or wet as it is now. Returns {'height': Field (dried film thickness in \
          document units, for relief lighting), 'coverage': Field}.",
    params: &[
        ParamSpec::new("fluid", ParamKind::Object, DefaultValue::Required).doc("The sheet made by fluid()."),
        ParamSpec::bool("dry", true).doc("Draw it dried (True) or wet as it is at this moment."),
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
        dry: p.b("dry"),
        ring: p.f("ring") as f32,
        relief: p.f("relief") as f32,
        gloss: p.is_set("gloss").then(|| p.f("gloss") as f32),
        light: Light::directional(p.angle("light_angle"), p.angle("light_elevation")),
        env: Environment::named(p.s("environment")).unwrap_or(doodla_relief::surface::STUDIO),
    };
    let layer = ctx.layer()?;
    let drawn = obj.with::<Sim, _>(|sim| {
        sim.sync_const_channels();
        draw(layer, sim, &opts)
    })?;
    Ok(Value::Dict(vec![
        ("height".into(), Value::Field(Arc::new(drawn.height))),
        ("coverage".into(), Value::Field(Arc::new(drawn.coverage))),
    ]))
}
