//! The `paper` material: a sheet of a real stock, lit, plus the Fields that tell
//! other engines how its surface takes media.

use crate::common::{Blobs, Grid, Light, Nz, enc, lin, lin3, resolve, slopes, smoothstep};
use crate::scatter::{Amounts, Mark, scatter};
use crate::stock::{STOCK_NAMES, Stock, Surface, stock};
use doodla_core::noise::NoiseKind;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Field, Layer, par};
use std::f64::consts::TAU;
use std::sync::Arc;

/// Default light direction: from the upper left.
pub(crate) const LIGHT_ANGLE: f64 = 3.0 * std::f64::consts::FRAC_PI_4 + std::f64::consts::FRAC_PI_2;

/// The `paper` op.
pub const PAPER: OpSpec = OpSpec {
    name: "paper",
    family: "paper",
    kind: OpKind::Material,
    doc: "Lays a sheet of real paper over the layer: tone, fibers, flecks and surface relief under a soft raking \
          light, at true physical scale. Returns a dict of Fields on the layer's grid for strokes and print ops: \
          'height' (surface relief, 0 valleys to 1 peaks), 'tooth' (how readily dry media catch, 0..1, low in \
          valleys of rough stocks, near 1 everywhere on smooth ones) and 'absorbency' (how readily wet media soak \
          in and spread, 0..1).",
    params: &[
        ParamSpec::choice("stock", STOCK_NAMES, "cold_press").doc(
            "The paper: cold_press, rough, hot_press (watercolor), laid, cotton_rag, handmade, kraft, newsprint, \
             recycled, cardstock, vellum (translucent), parchment, washi (translucent, long fibers), construction, \
             linen (embossed weave), chipboard.",
        ),
        ParamSpec::new("tone", ParamKind::Color, DefaultValue::None)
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
            .doc("Strength of cloudy variation in tone and thickness, 1 as in the real stock."),
        ParamSpec::float("light", 0.6)
            .range(0.0, 3.0)
            .sweep(0.0, 1.5)
            .doc("Strength of the raking light that reveals the relief; 0 is flat, 1 is a strong side light."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE)
            .doc("Direction the light comes from (0 = from the right, '-90deg' = from the top); default upper left."),
        ParamSpec::bool("tile", false).doc("Make the sheet repeat seamlessly across the layer."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: paper_op,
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

fn paper_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let st = stock(p.s("stock"));
    let tone = p.is_set("tone").then(|| {
        let c = p.color("tone");
        [c.r, c.g, c.b]
    });
    let opts = Opts {
        tone,
        scale: p.f("scale"),
        tooth: p.f("tooth"),
        fibers: p.f("fibers"),
        flecks: p.f("flecks"),
        mottle: p.f("mottle"),
        light: p.f("light"),
        light_angle: p.angle("light_angle"),
        tile: p.b("tile"),
        seed: p.seed("seed"),
    };
    let inch = ctx.inch;
    let layer = ctx.layer()?;
    let fields = render(layer, inch, st, &opts);
    Ok(Value::Dict(vec![
        ("height".into(), Value::Field(Arc::new(fields.height))),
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
    hills: Blobs,
    fine: Blobs,
    a: Nz,
    b: Nz,
    c: Nz,
    /// Pitches adjusted to tile, in inches.
    p1: f64,
    p2: f64,
    /// Fades for detail near the pixel size.
    f1: f32,
    f2: f32,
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
        match surface {
            Surface::Felt { cell } => {
                let cell = cell * sc;
                Self {
                    surface,
                    hills: Blobs::new(g, seed, 14, cell),
                    fine: Blobs::new(g, seed, 15, cell * 0.42),
                    a: Nz::new(g, seed, 12, gr, cell * 3.0, cell * 3.0, 2.0, 0.5),
                    b: none,
                    c: Nz::new(g, seed, 13, gr, cell * 0.6, cell * 0.6, 3.0, 0.5),
                    p1: cell,
                    p2: 0.0,
                    f1: resolve(cell * g.ppi),
                    f2: resolve(cell * 0.42 * g.ppi),
                }
            }
            Surface::Laid { laid, chain } => {
                let laid = fit(laid * sc, ph);
                let chain = fit(chain * sc, pw);
                Self {
                    surface,
                    hills: nob,
                    fine: nob,
                    a: Nz::new(g, seed, 10, gr, 0.6 * sc, 0.6 * sc, 3.0, 0.5),
                    b: Nz::new(g, seed, 11, gr, 0.3 * sc, 0.05 * sc, 3.0, 0.5),
                    c: Nz::new(g, seed, 12, gr, 0.08 * sc, 0.08 * sc, 3.0, 0.5),
                    p1: laid,
                    p2: chain,
                    f1: resolve(laid * g.ppi * 0.8),
                    f2: resolve(0.02 * sc * g.ppi * 2.0),
                }
            }
            Surface::Weave { pitch } => {
                let px = fit(pitch * sc, pw);
                let py = fit(pitch * sc, ph);
                Self {
                    surface,
                    hills: nob,
                    fine: nob,
                    a: Nz::new(g, seed, 10, gr, px * 0.9, px * 14.0, 2.0, 0.5),
                    b: Nz::new(g, seed, 11, gr, py * 14.0, py * 0.9, 2.0, 0.5),
                    c: Nz::new(g, seed, 12, gr, px * 6.0, px * 6.0, 3.0, 0.5),
                    p1: px,
                    p2: py,
                    f1: resolve(px.min(py) * g.ppi * 0.7),
                    f2: 1.0,
                }
            }
            Surface::Lumpy { cell } => Self {
                surface,
                hills: nob,
                fine: nob,
                a: Nz::new(g, seed, 10, gr, cell * sc, cell * sc, 5.0, 0.55),
                b: none,
                c: none,
                p1: 0.0,
                p2: 0.0,
                f1: 1.0,
                f2: 1.0,
            },
            Surface::Cockle { cell } => Self {
                surface,
                hills: nob,
                fine: nob,
                a: Nz::new(g, seed, 10, gr, cell * sc, cell * sc, 3.0, 0.45),
                b: Nz::new(g, seed, 11, gr, cell * sc * 0.15, cell * sc * 0.15, 3.0, 0.5),
                c: none,
                p1: 0.0,
                p2: 0.0,
                f1: 1.0,
                f2: 1.0,
            },
            Surface::Smooth => {
                Self { surface, hills: nob, fine: nob, a: none, b: none, c: none, p1: 0.0, p2: 0.0, f1: 1.0, f2: 1.0 }
            }
        }
    }

    /// Relief (about -1..1) and how it shows in the tone (about -1..1).
    #[inline]
    fn at(&self, u: f64, v: f64) -> (f32, f32) {
        match self.surface {
            Surface::Felt { .. } => {
                // Rounded hills pressed in by the felt, in clusters, with smaller ones between.
                let cluster = 0.8 + 0.3 * self.a.at(u, v);
                let big = if self.f1 > 0.0 { self.hills.at(u, v) * self.f1 } else { 0.0 };
                let small = if self.f2 > 0.0 { self.fine.at(u, v) * self.f2 } else { 0.0 };
                (0.7 * big * cluster + 0.3 * small + 0.2 * self.c.at(u, v), 0.0)
            }
            Surface::Laid { .. } => {
                // Fine ribs from the laid wires, uneven in strength; thin lines along the chain wires.
                let wob = self.a.at(u, v) as f64 * 0.1;
                let rib = (TAU * (v / self.p1 + wob)).cos() as f32;
                let amp = (0.55 + 0.6 * self.b.at(u, v)).clamp(0.1, 1.2);
                let cu = u / self.p2;
                let dc = (cu - cu.round()).abs() * self.p2;
                let chain = (-(dc / (0.01 * self.p2.max(0.2))).powi(2)).exp() as f32 * self.f2;
                let rib = rib * amp * self.f1;
                (0.4 * rib - 0.35 * chain + 0.25 * self.c.at(u, v), 0.6 * rib - chain)
            }
            Surface::Weave { .. } => {
                // Linen cloth pressed into the sheet: threads over and under, with slubs.
                let a = u / self.p1;
                let b = v / self.p2;
                let tx = 0.5 - 0.5 * (TAU * a).cos() as f32;
                let ty = 0.5 - 0.5 * (TAU * b).cos() as f32;
                let s = ((std::f64::consts::PI * a).sin() * (std::f64::consts::PI * b).sin()) as f32;
                let sx = 0.75 + 0.35 * self.a.at(u, v);
                let sy = 0.75 + 0.35 * self.b.at(u, v);
                let h = (tx * (0.5 + 0.2 * s) * sx + ty * (0.5 - 0.2 * s) * sy) * 2.2 - 1.0;
                (h * self.f1 + 0.2 * self.c.at(u, v), h * self.f1)
            }
            Surface::Lumpy { .. } => (self.a.at(u, v) * 1.4, 0.0),
            Surface::Cockle { .. } => (self.a.at(u, v) * 1.3 + 0.15 * self.b.at(u, v), 0.0),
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
    let grain = Nz::new(&g, seed, 2, gr, st.grain_in * sc, st.grain_in * sc, 3.0, 0.6);
    let form = Nz::new(&g, seed, 3, gr, st.form_in * sc * st.form_stretch, st.form_in * sc, 6.0, 0.62);
    let drift = Nz::new(&g, seed, 4, gr, 2.2 * sc, 1.6 * sc, 3.0, 0.5);
    let veins = Nz::new(&g, seed, 5, gr, 0.9 * sc, 0.9 * sc, 5.0, 0.55);
    let grain_fade = resolve(st.grain_in * sc * g.ppi * 2.0).max(0.25);

    // Fibers and flecks.
    let marks = scatter(&g, seed, st.fibers, st.flecks, Amounts { fibers: o.fibers, flecks: o.flecks, scale: sc });

    // Relief (relief units) and the slowly varying tone terms.
    let mut px = vec![[0f32; 4]; w * h];
    par::rows_mut(&mut px, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let (u, v) = g.at(x, y);
            let m = &marks[y * w + x];
            let (sh, stn) = surf.at(u, v);
            let gn = grain.at(u, v) * grain_fade;
            let rel = sh + st.grain * gn + m.h;
            let f = form.at(u, v) * st.form_tone + gn * st.speckle + stn * st.surface_tone;
            let d = drift.at(u, v);
            let vn = if st.veins > 0.0 {
                let n = veins.at(u, v).abs();
                let t = (1.0 - n * 7.0).max(0.0);
                t * t
            } else {
                0.0
            };
            *out = [rel, f, d, vn];
        }
    });
    let depth = (st.depth_mm / 25.4 * o.tooth * sc) as f32;
    let hbuf: Vec<f32> = px.iter().map(|p| p[0] * depth).collect();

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

    let stride = w * 4;
    par::rows_mut(&mut layer.data, stride, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let [rel, f, d, vn] = px[i];
            let m: Mark = marks[i];
            let (gx, gy) = slopes(&hbuf, &g, x, y);
            let shade = light.shade(gx, gy);
            let h01 = (0.5 + 0.5 * rel).clamp(0.0, 1.0);
            let dt = smoothstep(-0.35, 0.65, d) * st.drift * mottle.min(2.0);
            let mut k = 1.0 + f * mottle - vn * st.veins * mottle - cavity * (0.5 - h01) * 2.0;
            k *= (1.0 + m.light) * (1.0 - m.dark);
            let mut c = [0f32; 3];
            for ch in 0..3 {
                let t = base[ch] + (tone2[ch] - base[ch]) * dt;
                let t = t * k;
                c[ch] = (t * (1.0 - m.cover) + m.color[ch] * m.cover) * shade;
            }
            let fa = if st.form_tone > 0.0 { f / st.form_tone } else { 0.0 };
            let a = (st.opacity + fa * st.form_alpha * mottle + m.alpha * (1.0 - st.opacity)).clamp(0.0, 1.0);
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
    par::rows_mut(&mut height.data, w, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            *v = (0.5 + 0.5 * px[y * w + x][0]).clamp(0.0, 1.0);
        }
    });
    par::rows_mut(&mut tooth.data, w, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            let h01 = (0.5 + 0.5 * px[y * w + x][0]).clamp(0.0, 1.0);
            *v = 1.0 - tooth_k * (1.0 - smoothstep(0.3, 0.68, h01));
        }
    });
    let ab = st.absorbency;
    par::rows_mut(&mut absorb.data, w, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            let [rel, f, ..] = px[y * w + x];
            let h01 = (0.5 + 0.5 * rel).clamp(0.0, 1.0);
            *v = (ab + 0.16 * ab * (0.5 - h01) * 2.0 - 2.0 * f * mottle).clamp(0.0, 1.0);
        }
    });
    PaperFields { height, tooth, absorbency: absorb }
}
