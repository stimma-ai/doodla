//! The `paper` material: a sheet of a real stock, lit, plus the Fields that tell
//! other engines how its surface takes media.

use crate::common::{Blobs, Cells, Grid, Light, Nz, enc, lin, lin3, resolve, slopes, smoothstep, sub_seed};
use crate::scatter::{Amounts, Mark, scatter};
use crate::stock::{STOCK_NAMES, Stock, Surface, stock};
use doodla_core::noise::NoiseKind;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, unit_f32};
use doodla_core::{Field, Layer, par};
use std::f64::consts::TAU;
use std::sync::Arc;

/// Default light direction: from the upper left.
pub(crate) const LIGHT_ANGLE: f64 = 3.0 * std::f64::consts::FRAC_PI_4 + std::f64::consts::FRAC_PI_2;

/// The parameters of `paper` and `paper_sheet`.
const PARAMS: &[ParamSpec] = &[
    ParamSpec::choice("stock", STOCK_NAMES, "cold_press").doc(
        "The paper: cold_press, rough, hot_press (watercolor), laid, cotton_rag, handmade, kraft, newsprint, \
             recycled, cardstock, vellum (translucent), parchment, washi (translucent, long fibers), construction, \
             linen (embossed weave), chipboard.",
    ),
    ParamSpec::new("color", ParamKind::Color, DefaultValue::None)
        .doc("Color of the sheet; defaults to the stock's natural color. Fibers and mottling follow it."),
    ParamSpec::float("scale", 1.0)
        .range(0.05, 20.0)
        .sweep(0.5, 3.0)
        .doc("Size of every surface feature relative to the real stock; 1 is true to life."),
    ParamSpec::float("tooth", 1.0)
        .range(0.0, 5.0)
        .sweep(0.0, 2.5)
        .doc("Depth of the surface relief relative to the real stock; 0 is perfectly flat."),
    ParamSpec::float("fibers", 1.0)
        .range(0.0, 10.0)
        .sweep(0.0, 3.0)
        .doc("Amount of visible fibers, 1 as in the real stock."),
    ParamSpec::float("flecks", 1.0)
        .range(0.0, 20.0)
        .sweep(0.0, 4.0)
        .doc("Amount of flecks and inclusions, 1 as in the real stock."),
    ParamSpec::float("mottle", 1.0)
        .range(0.0, 5.0)
        .sweep(0.0, 3.0)
        .doc("Strength of natural variation in tone and formation, 1 as in the real stock."),
    ParamSpec::float("light_strength", 0.6).range(0.0, 3.0).sweep(0.0, 1.5).doc(
        "Strength of the raking light that reveals the relief; 0 is flat, 1 is a strong side light. Textured \
                  stocks (cold_press, watercolor) read strongly across a whole card: 0.3 to 0.4 there.",
    ),
    ParamSpec::angle("light_angle", LIGHT_ANGLE)
        .doc("Direction the light comes from (0 = from the right, '-90deg' = from the top); default upper left."),
    ParamSpec::bool("tile", false).doc("Make the sheet repeat seamlessly across the layer."),
    ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
];

/// The `paper` op.
pub const PAPER: OpSpec = OpSpec {
    name: "paper",
    family: "paper",
    kind: OpKind::Material,
    doc: "Lays a sheet of real paper over the layer: tone, fibers, flecks and surface relief under a soft raking \
          light, at true physical scale. Returns the layer. Strokes, print, fluid and foil ops meet the same \
          surface when given paper= with the stock name (paper='cotton_rag'), or the sheet that \
          paper_sheet() returns for the same arguments.\n\n\
          Which stock for what:\n\
          - Invitations and wedding stationery: cotton_rag with a deckle edge; linen or cardstock for crisp cards.\n\
          - Letterpress: cotton_rag (soft and thick, takes a deep impression); cardstock for a firmer bite.\n\
          - Watercolor: cold_press for most work, rough for bold texture, hot_press for fine detail.\n\
          - Kraft packaging, tags and labels: kraft; chipboard for boxes, backs and covers.\n\
          - Newsprint zines and flyers: newsprint; recycled for a homemade, flecked look.\n\
          - Vellum overlays: vellum over the art beneath; washi for a soft, fibrous overlay.\n\
          - Old letters, certificates and maps: laid or parchment, with age.",
    params: PARAMS,
    run: paper_op,
};

/// The `paper_sheet` query: the surface of a sheet without painting it.
pub const PAPER_SHEET: OpSpec = OpSpec {
    name: "paper_sheet",
    family: "paper",
    kind: OpKind::Field,
    doc: "The surface of a sheet of paper, without painting it: a dict of Fields on the canvas grid that \
          strokes, print, fluid and foil ops take as paper=. 'relative_height' (surface relief, 0 valleys to 1 \
          peaks, not a length), 'tooth' (how readily dry media catch, 0..1, low in valleys of rough stocks, near \
          1 everywhere on smooth ones) and 'absorbency' (how readily wet media soak in and spread, 0..1). Takes \
          the same arguments as paper(), so sheet = dd.paper_sheet(stock='kraft', scale=2) matches \
          p.paper(stock='kraft', scale=2).",
    params: PARAMS,
    run: paper_sheet_op,
};

/// Everything the renderer needs besides the stock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Opts {
    pub tone: Option<[f32; 3]>,
    pub scale: f64,
    pub tooth: f64,
    pub fibers: f64,
    pub flecks: f64,
    pub mottle: f64,
    pub light: f64,
    pub light_angle: f64,
    pub tile: bool,
    pub seed: u64,
}

fn options(p: &Params) -> Opts {
    let tone = p.is_set("color").then(|| {
        let c = p.color("color");
        [c.r, c.g, c.b]
    });
    Opts {
        tone,
        scale: p.f("scale"),
        tooth: p.f("tooth"),
        fibers: p.f("fibers"),
        flecks: p.f("flecks"),
        mottle: p.f("mottle"),
        light: p.f("light_strength"),
        light_angle: p.angle("light_angle"),
        tile: p.b("tile"),
        seed: p.seed("seed"),
    }
}

fn paper_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let st = stock(p.s("stock"));
    let opts = options(p);
    let inch = ctx.inch;
    let layer = ctx.layer()?;
    render(layer, inch, st, &opts);
    Ok(Value::None)
}

fn paper_sheet_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let (w, h) = ctx.grid();
    ctx.check_grid("paper_sheet", w, h, 1 << 28)?;
    let mut layer = Layer::new(w, h, ctx.density);
    layer.origin = (ctx.extent.x, ctx.extent.y);
    let st = stock(p.s("stock"));
    let opts = options(p);
    let fields = render(&mut layer, ctx.inch, st, &opts);
    Ok(Value::Dict(vec![
        ("relative_height".into(), Value::Field(Arc::new(fields.height))),
        ("tooth".into(), Value::Field(Arc::new(fields.tooth))),
        ("absorbency".into(), Value::Field(Arc::new(fields.absorbency))),
    ]))
}

/// The Fields a sheet hands to other engines.
pub(crate) struct PaperFields {
    pub height: Field,
    pub tooth: Field,
    pub absorbency: Field,
}

/// Surface relief of one stock at one position, in relief units (about -1..1).
struct SurfaceEval {
    surface: Surface,
    seed: u64,
    hills: Blobs,
    fine: Blobs,
    cells1: Cells,
    a: Nz,
    b: Nz,
    c: Nz,
    /// Linen: thickness of each yarn along its length (slubs), warp and weft.
    d: Nz,
    e: Nz,
    /// Pitches adjusted to tile, in inches.
    p1: f64,
    p2: f64,
    /// Periodic thread counts when tiling a plain weave (always even).
    nx: i64,
    ny: i64,
    /// Fades for detail near the pixel size.
    f1: f32,
    f2: f32,
    f3: f32,
}

impl SurfaceEval {
    fn new(g: &Grid, seed: u64, surface: Surface, sc: f64) -> Self {
        let fit = |pitch: f64, period: Option<f64>| match period {
            Some(p) => p / (p / pitch).round().max(1.0),
            None => pitch,
        };
        let (pw, ph) = match g.tile {
            Some((a, b)) => (Some(a), Some(b)),
            None => (None, None),
        };
        let gr = NoiseKind::Gradient;
        let none = Nz::new(g, seed, 99, gr, 1.0, 1.0, 1.0, 0.5);
        let nob = Blobs::new(g, seed, 98, 1.0);
        let noc = Cells::new(g, seed, 97, 1.0, 1.0);
        match surface {
            Surface::Felt { cell } => {
                let cell = cell * sc;
                Self {
                    surface,
                    seed,
                    hills: Blobs::new(g, seed, 14, cell),
                    fine: Blobs::new(g, seed, 15, cell * 0.42),
                    cells1: noc,
                    a: Nz::new(g, seed, 12, gr, cell * 3.0, cell * 3.0, 2.0, 0.5),
                    b: none,
                    c: Nz::new(g, seed, 13, gr, cell * 0.6, cell * 0.6, 3.0, 0.5),
                    d: none,
                    e: none,
                    p1: cell,
                    p2: 0.0,
                    nx: 0,
                    ny: 0,
                    f1: 1.0,
                    f2: 1.0,
                    f3: 1.0,
                }
            }
            Surface::RoughFelt { cell } => {
                let cell = cell * sc;
                Self {
                    surface,
                    seed,
                    hills: Blobs::new(g, seed, 14, cell),
                    fine: Blobs::new(g, seed, 15, cell * 0.46),
                    cells1: noc,
                    a: Nz::new(g, seed, 12, gr, cell * 1.8, cell * 1.8, 2.0, 0.5),
                    b: Nz::new(g, seed, 16, gr, cell * 3.4, cell * 3.4, 2.0, 0.5),
                    c: Nz::new(g, seed, 13, gr, cell * 0.42, cell * 0.42, 3.0, 0.55),
                    d: none,
                    e: none,
                    p1: cell,
                    p2: 0.0,
                    nx: 0,
                    ny: 0,
                    f1: 1.0,
                    f2: 1.0,
                    f3: 1.0,
                }
            }
            Surface::Laid { laid, chain } => {
                let laid = fit(laid * sc, ph);
                let chain = fit(chain * sc, pw);
                Self {
                    surface,
                    seed,
                    hills: nob,
                    fine: nob,
                    cells1: noc,
                    a: Nz::new(g, seed, 10, gr, 0.6 * sc, 0.6 * sc, 3.0, 0.5),
                    b: Nz::new(g, seed, 11, gr, 0.3 * sc, 0.05 * sc, 3.0, 0.5),
                    c: Nz::new(g, seed, 12, gr, 0.08 * sc, 0.08 * sc, 3.0, 0.5),
                    d: none,
                    e: none,
                    p1: laid,
                    p2: chain,
                    nx: 0,
                    ny: 0,
                    f1: resolve(laid * g.ppi * 0.8),
                    f2: resolve(0.02 * sc * g.ppi * 2.0),
                    // Narrow grooves need about a dozen pixels per laid pitch.
                    f3: resolve(laid * g.ppi * 0.25),
                }
            }
            Surface::Weave { pitch } => {
                // Keep thread counts even when tiling so plain-weave over/under alternation wraps seamlessly.
                let (px, nx) = match pw {
                    Some(p) => {
                        let pairs = (p / (pitch * sc * 2.0)).round().max(1.0);
                        let n = (pairs * 2.0) as i64;
                        (p / n as f64, n)
                    }
                    None => (pitch * sc, 0),
                };
                let (py, ny) = match ph {
                    Some(p) => {
                        let pairs = (p / (pitch * sc * 2.0)).round().max(1.0);
                        let n = (pairs * 2.0) as i64;
                        (p / n as f64, n)
                    }
                    None => (pitch * sc, 0),
                };
                Self {
                    surface,
                    seed: sub_seed(seed, 19),
                    hills: nob,
                    fine: nob,
                    cells1: noc,
                    a: Nz::new(g, seed, 10, gr, px * 2.5, px * 22.0, 2.0, 0.5),
                    b: Nz::new(g, seed, 11, gr, py * 22.0, py * 2.5, 2.0, 0.5),
                    c: Nz::new(g, seed, 12, gr, px * 6.0, px * 6.0, 2.0, 0.5),
                    d: Nz::new(g, seed, 17, gr, px * 0.9, px * 5.0, 2.0, 0.5),
                    e: Nz::new(g, seed, 18, gr, py * 5.0, py * 0.9, 2.0, 0.5),
                    p1: px,
                    p2: py,
                    nx,
                    ny,
                    f1: resolve(px.min(py) * g.ppi * 0.85),
                    f2: 1.0,
                    f3: 1.0,
                }
            }
            Surface::Lumpy { cell } => Self {
                surface,
                seed,
                hills: nob,
                fine: nob,
                cells1: noc,
                a: Nz::new(g, seed, 10, gr, cell * sc, cell * sc, 4.0, 0.55),
                b: none,
                c: none,
                d: none,
                e: none,
                p1: 0.0,
                p2: 0.0,
                nx: 0,
                ny: 0,
                f1: 1.0,
                f2: 1.0,
                f3: 1.0,
            },
            Surface::Skin { cell, follicle } => {
                let fol = follicle * sc;
                Self {
                    surface,
                    seed,
                    hills: nob,
                    fine: nob,
                    cells1: Cells::new(g, seed, 14, fol * 1.45, fol * 0.9),
                    a: Nz::new(g, seed, 10, gr, cell * sc, cell * sc, 2.0, 0.45),
                    b: Nz::new(g, seed, 11, gr, cell * sc * 0.22, cell * sc * 0.22, 2.0, 0.5),
                    c: Nz::new(g, seed, 12, gr, 0.28 * sc, 0.20 * sc, 2.0, 0.5),
                    d: none,
                    e: none,
                    p1: fol,
                    p2: 0.0,
                    nx: 0,
                    ny: 0,
                    f1: resolve(fol * g.ppi * 1.2),
                    f2: 1.0,
                    f3: 1.0,
                }
            }
            Surface::Smooth => Self {
                surface,
                seed,
                hills: nob,
                fine: nob,
                cells1: noc,
                a: none,
                b: none,
                c: none,
                d: none,
                e: none,
                p1: 0.0,
                p2: 0.0,
                nx: 0,
                ny: 0,
                f1: 1.0,
                f2: 1.0,
                f3: 1.0,
            },
        }
    }

    /// Relief (about -1..1) and how it shows in the tone (about -1..1).
    #[inline]
    fn at(&self, u: f64, v: f64) -> (f32, f32) {
        match self.surface {
            Surface::Felt { .. } => {
                // Rounded hills pressed in by the felt, in clusters, with smaller ones between.
                let cluster = 0.8 + 0.3 * self.a.at(u, v);
                let big = self.hills.at(u, v);
                let small = self.fine.at(u, v);
                (0.7 * big * cluster + 0.3 * small + 0.2 * self.c.at(u, v), 0.0)
            }
            Surface::RoughFelt { .. } => {
                // Unpressed wool-felt rough watercolor paper: fine irregular pebbled tooth
                // with domain-warped organic domes and pinched valleys at two scales (no polygonal cracks).
                let warp = self.p1 * 0.22;
                let wu = u + self.a.at(u, v) as f64 * warp;
                let wv = v + self.a.at(u + 3.7, v - 2.3) as f64 * warp;
                let cluster = 0.72 + 0.42 * self.b.at(u, v);
                let big = self.hills.at(wu, wv);
                let small = self.fine.at(wu, wv);
                let raw = 0.56 * big * cluster + 0.34 * small + 0.28 * self.c.at(u, v);
                // Slightly fuller pebble crowns and tighter pinched troughs.
                let shaped = raw + 0.14 * (raw * raw - 0.35);
                (shaped, 0.0)
            }
            Surface::Laid { .. } => {
                // The laid wires press narrow grooves with broad flat ribs between them,
                // uneven in strength from wire to wire; thin lines along the chain wires.
                let wob = self.a.at(u, v) as f64 * 0.04;
                let x = (0.5 + 0.5 * (TAU * (v / self.p1 + wob)).cos()) as f32;
                // Narrow grooves once resolved, a plain sinusoid when the wires near the pixel size.
                let groove = x + (x * x * x - x) * self.f3;
                let mean = 0.5 + (0.3125 - 0.5) * self.f3;
                let rib = -(groove - mean) * 2.0;
                let amp = (0.7 + 0.4 * self.b.at(u, v)).clamp(0.25, 1.2);
                // Chain lines sit half a pitch in from the sheet's edge (and a tile's seam).
                let cu = u / self.p2 + 0.5;
                let dc = (cu - cu.round()).abs() * self.p2;
                let chain = (-(dc / (0.01 * self.p2.max(0.2))).powi(2)).exp() as f32 * self.f2;
                let rib = rib * amp * self.f1;
                (0.4 * rib - 0.35 * chain + 0.25 * self.c.at(u, v), 0.6 * rib - chain)
            }
            Surface::Weave { .. } => {
                // Fine embossed linen-finish paper: subtle, slightly irregular warp/weft yarn
                // impressions with gentle plain-weave over/under relief and organic slubs.
                if self.f1 <= 0.0 {
                    return (0.18 * self.c.at(u, v), 0.0);
                }
                let slub_x = self.a.at(u, v);
                let slub_y = self.b.at(u, v);
                // Yarns meander a little and are spaced unevenly.
                let a = u / self.p1 + 0.25 + slub_x as f64 * 0.16;
                let b = v / self.p2 + 0.25 + slub_y as f64 * 0.16;
                let mut ix = a.round() as i64;
                let mut iy = b.round() as i64;
                if self.nx > 0 {
                    ix = ix.rem_euclid(self.nx);
                }
                if self.ny > 0 {
                    iy = iy.rem_euclid(self.ny);
                }
                // Per-yarn prominence, and thick slubs and thin stretches along each yarn.
                let thick_x = 0.72 + 0.42 * self.d.at(u, v);
                let thick_y = 0.72 + 0.42 * self.e.at(u, v);
                let vx = ((0.5 + 0.7 * unit_f32(hash2(self.seed, ix, 1)) + 0.25 * slub_x) * thick_x).clamp(0.12, 1.6);
                let vy = ((0.5 + 0.7 * unit_f32(hash2(self.seed, 2, iy)) + 0.25 * slub_y) * thick_y).clamp(0.12, 1.6);
                // Rounded yarn profiles, fuller where the yarn is thick.
                let px = (0.5 + 0.5 * (TAU * a).cos() as f32).powf(2.6 - 1.2 * thick_x.clamp(0.0, 1.0));
                let py = (0.5 + 0.5 * (TAU * b).cos() as f32).powf(2.6 - 1.2 * thick_y.clamp(0.0, 1.0));
                // Gentle plain-weave over/under alternation: +1 when (ix + iy) is even, -1 when odd.
                let over = (std::f64::consts::PI * (a + b)).cos() as f32;
                let warp_h = px * (0.86 + 0.14 * over) * vx;
                let weft_h = py * (0.86 - 0.14 * over) * vy;
                // A soft maximum joins the crossing yarns; the cloth's emboss is soft, not grooved.
                let diff = warp_h - weft_h;
                let yarn = 0.5 * (warp_h + weft_h + (diff * diff + 0.08).sqrt());
                let h = yarn * 1.15 - 0.48;
                (h * self.f1 + 0.28 * self.c.at(u, v), 0.0)
            }
            Surface::Lumpy { .. } => (self.a.at(u, v) * 1.4, 0.0),
            Surface::Skin { .. } => {
                // Scraped animal skin: gentle broad taut cockle + tiny, faint pinpoint follicle pores.
                let cockle = self.a.at(u, v) * 0.85 + self.b.at(u, v) * 0.16;
                if self.f1 <= 0.0 {
                    return (cockle, 0.0);
                }
                let warp = self.p1 * 2.2;
                let wu = u + self.b.at(u, v) as f64 * warp;
                let wv = v + self.b.at(u + 5.1, v - 1.9) as f64 * warp;
                let (d1, _, h1) = self.cells1.at(wu, wv);
                let patch = smoothstep(-0.25, 0.55, self.c.at(u, v));
                let prob = 0.18 + 0.42 * patch;
                let pore = if unit_f32(h1.rotate_left(37)) < prob {
                    let depth = 0.4 + 0.6 * unit_f32(h1.rotate_left(53));
                    (1.0 - smoothstep(0.02, 0.145, d1)) * depth * self.f1
                } else {
                    0.0
                };
                // Very shallow pinpoint relief (scraped smooth) with delicate warm-ochre pore tint.
                (cockle - 0.11 * pore, -1.8 * pore)
            }
            Surface::Smooth => (0.0, 0.0),
        }
    }
}

/// Renders a sheet of `st` over `layer` (source-over) and returns its Fields.
pub(crate) fn render(layer: &mut Layer, inch: f64, st: &Stock, o: &Opts) -> PaperFields {
    let g = Grid::of(layer, inch, o.tile);
    let (w, h) = (g.w, g.h);
    let sc = o.scale;
    let mottle = o.mottle as f32;
    let seed = o.seed;
    let surf = SurfaceEval::new(&g, seed, st.surface, sc);
    let gr = NoiseKind::Gradient;
    let grain = Nz::new(&g, seed, 2, gr, st.grain_in * sc, st.grain_in * sc, 3.0, 0.58);
    // Multi-scale formation: fine flocculation carries most energy so sheets never read like single-scale clouds.
    let form_fine =
        Nz::new(&g, seed, 3, gr, st.form_in * 0.45 * sc * st.form_stretch, st.form_in * 0.45 * sc, 3.0, 0.62);
    let form_med =
        Nz::new(&g, seed, 8, gr, st.form_in * 1.15 * sc * st.form_stretch, st.form_in * 1.15 * sc, 2.0, 0.55);
    // Broad, smooth macro tonal drift across the sheet (no cloud-island thresholding).
    let drift = Nz::new(&g, seed, 4, gr, 4.2 * sc, 3.2 * sc, 2.0, 0.5);
    let has_veins = st.veins > 0.0;
    let vein_warp = Nz::new(&g, seed, 5, gr, 0.55 * sc, 0.55 * sc, 2.0, 0.5);
    let veins1 = Nz::new(&g, seed, 6, gr, 0.72 * sc, 0.72 * sc, 3.0, 0.52);
    let veins2 = Nz::new(&g, seed, 7, gr, 0.32 * sc, 0.32 * sc, 2.0, 0.5);
    let vein_mask = Nz::new(&g, seed, 9, gr, 1.3 * sc, 1.3 * sc, 2.0, 0.5);

    // Fibers and flecks.
    let marks = scatter(&g, seed, st.fibers, st.flecks, Amounts { fibers: o.fibers, flecks: o.flecks, scale: sc });

    let depth = (st.depth_mm / 25.4 * o.tooth * sc) as f32;

    // Pass 1: relief (both dimensionless and physical inches for slopes) and tone terms.
    // Pack `[rel, tone_delta, form_raw, extra]` where `extra` is macro drift (or packed vein + drift).
    let mut px = vec![[0f32; 4]; w * h];
    let mut hbuf = vec![0f32; w * h];
    let mut vn_buf = if has_veins { vec![0f32; w * h] } else { Vec::new() };
    let no_mark = Mark::default();
    let mark_at = |i: usize| if marks.is_empty() { &no_mark } else { &marks[i] };
    par::rows_mut(&mut px, w, |y, row| {
        for x in 0..w {
            let (u, v) = g.at(x, y);
            let m = mark_at(y * w + x);
            let (sh, stn) = surf.at(u, v);
            let gn = grain.at(u, v);
            let rel = sh + st.grain * gn + m.h;
            let fv = 0.65 * form_fine.at(u, v) + 0.35 * form_med.at(u, v);
            let f = fv * st.form_tone + gn * st.speckle + stn * st.surface_tone;
            let d = drift.at(u, v);
            row[x] = [rel, f, fv, d];
        }
    });
    par::rows_zip_mut(&mut hbuf, w, &px, w, |_, hrow, prow| {
        for x in 0..w {
            hrow[x] = prow[x][0] * depth;
        }
    });
    if has_veins {
        let w_amp = 0.22 * sc;
        par::rows_mut(&mut vn_buf, w, |y, row| {
            for (x, out) in row.iter_mut().enumerate() {
                let (u, v) = g.at(x, y);
                let uw = u + vein_warp.at(u, v) as f64 * w_amp;
                let vw = v + vein_warp.at(u + 4.3, v - 2.9) as f64 * w_amp;
                // Veins seen through the skin: soft, faint and broad rather than drawn
                // lines, fading in and out along their length, with finer branches
                // only near the larger vessels.
                let n1 = veins1.at(uw, vw).abs();
                let r1 = (1.0 - n1 * 6.0).max(0.0);
                let v1 = r1 * r1 * (0.55 + 0.45 * r1);
                let n2 = veins2.at(uw + 2.1, vw - 1.7).abs();
                let r2 = (1.0 - n2 * 8.0).max(0.0);
                let near = (1.0 - n1 * 2.2).max(0.0);
                let v2 = r2 * r2 * near * 0.55;
                let vm = smoothstep(-0.2, 0.65, vein_mask.at(u, v));
                *out = (v1 + v2) * vm;
            }
        });
    }

    let light = Light::new(o.light_angle, o.light);
    let base = match o.tone {
        Some(t) => lin(t),
        None => lin3(st.tone),
    };
    // The second tone keeps the stock's relation to its first, whatever the tone.
    let t1 = lin3(st.tone);
    let t2 = lin3(st.tone2);
    let tone2 = [0, 1, 2].map(|c| base[c] * t2[c] / t1[c].max(1e-4));
    let tooth_k = (st.tooth as f64 * o.tooth.min(1.0) + (o.tooth - 1.0).max(0.0) * 0.15).min(1.0) as f32;
    let cavity = st.cavity * o.tooth.min(2.0) as f32;
    let vein_k = st.veins * mottle.min(2.0);
    let drift_k = st.drift * mottle.min(2.0);

    let stride = w * 4;
    par::rows_mut(&mut layer.data, stride, |y, row| {
        let base_i = y * w;
        for x in 0..w {
            let i = base_i + x;
            let [rel, f, fv, d] = px[i];
            let m: Mark = *mark_at(i);
            let (gx, gy) = slopes(&hbuf, &g, x, y);
            let shade = light.shade(gx, gy);
            let h01 = (0.5 + 0.5 * rel).clamp(0.0, 1.0);
            let dt = (0.5 + 0.35 * d).clamp(0.0, 1.0) * drift_k;
            let mut k = 1.0 + f * mottle - cavity * (0.5 - h01) * 2.0;
            k *= (1.0 + m.light) * (1.0 - m.dark);
            let vn = if has_veins { vn_buf[i] * vein_k } else { 0.0 };
            let vein_tint = [1.0 - 0.3 * vn, 1.0 - 0.6 * vn, 1.0 - 1.0 * vn];
            let mut c = [0f32; 3];
            for ch in 0..3 {
                let t = base[ch] + (tone2[ch] - base[ch]) * dt;
                let t = t * k * vein_tint[ch];
                c[ch] = (t * (1.0 - m.cover) + m.color[ch] * m.cover) * shade;
            }
            // Veins are a touch more translucent than the skin around them.
            let a =
                (st.opacity + fv * st.form_alpha * mottle + m.alpha * (1.0 - st.opacity) - vn * 0.35).clamp(0.0, 1.0);
            let e = enc([c[0].max(0.0), c[1].max(0.0), c[2].max(0.0)]);
            let p = &mut row[x * 4..x * 4 + 4];
            let keep = 1.0 - a;
            p[0] = e[0] * a + p[0] * keep;
            p[1] = e[1] * a + p[1] * keep;
            p[2] = e[2] * a + p[2] * keep;
            p[3] = a + p[3] * keep;
        }
    });

    let ext = layer.extent();
    let mut height = Field::new(w, h, ext);
    let mut tooth = Field::new(w, h, ext);
    let mut absorb = Field::new(w, h, ext);
    // The Fields describe the surface as rendered: a flatter sheet (tooth below 1)
    // has proportionally less relief, down to a perfectly level 0.5 at tooth 0.
    let relief_k = o.tooth.min(1.0) as f32;
    par::rows_zip_mut(&mut height.data, w, &px, w, |_, row, prow| {
        for x in 0..w {
            row[x] = (0.5 + 0.5 * prow[x][0] * relief_k).clamp(0.0, 1.0);
        }
    });
    par::rows_zip_mut(&mut tooth.data, w, &height.data, w, |_, row, hrow| {
        for x in 0..w {
            row[x] = 1.0 - tooth_k * (1.0 - smoothstep(0.3, 0.68, hrow[x]));
        }
    });
    let ab = st.absorbency;
    par::rows_zip_mut(&mut absorb.data, w, &px, w, |_, row, prow| {
        for x in 0..w {
            let [rel, f, ..] = prow[x];
            let h01 = (0.5 + 0.5 * rel * relief_k).clamp(0.0, 1.0);
            row[x] = (ab + 0.16 * ab * (0.5 - h01) * 2.0 - 2.0 * f * mottle).clamp(0.0, 1.0);
        }
    });
    PaperFields { height, tooth, absorbency: absorb }
}
