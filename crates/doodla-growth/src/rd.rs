//! Reaction-diffusion: two chemicals that feed, react and diffuse until they settle
//! into spots, stripes, mazes, coral or dividing cells.
//!
//! The model is the two-chemical feed/kill system: `u` is fed in everywhere, `v`
//! consumes it to make more of itself and decays. Both diffuse, `u` twice as fast.
//!
//! The solve runs on its own grid whose cell is a fixed fraction of the pattern's
//! wavelength in document units, so the result is the same at every output density.
//! The final field is resampled bicubically onto the canvas and, by default,
//! thresholded with an edge exactly one output pixel wide, so previews and finals
//! match and print-resolution output stays sharp.

use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Scalar, Value};
use doodla_core::rng::{hash2, unit_f32};
use doodla_core::{Error, Field, Rect, Result};
use doodla_fields::Flow;
use std::sync::Arc;

/// Diffusion rate of `u` in cells squared per step; `v` diffuses at half this.
const DU: f32 = 0.1;
const DV: f32 = 0.05;
/// How far diffusion speeds up along (and slows across) the stripe direction per unit
/// of anisotropy; at most 0.7 keeps every stencil weight positive.
const ALONG: f32 = 0.65;
/// Time step.
const DT: f32 = 1.6;
/// Solve cells per pattern wavelength at the base diffusion rate (measured).
const CELLS_PER_WAVE: f64 = 9.3;
/// Fewest solve cells per wavelength anywhere (where `scale` is smallest).
const MIN_CELLS_PER_WAVE: f64 = 7.0;
/// Largest solve grid side.
const MAX_SIDE: usize = 3072;
/// Diffusion-and-time product above which a cell slows its local clock instead.
const STABLE: f32 = 0.3;

/// One named pattern: a point on the feed/kill plane and how long it takes to settle.
#[derive(Clone, Copy, Debug)]
struct Preset {
    name: &'static str,
    feed: f32,
    kill: f32,
    /// Time to settle from scattered seeds, in units of the reaction (steps of 1).
    steps: u32,
    /// Fraction of seed sites that start with `v` in them.
    seeds: f32,
    /// Radius of each seed disc, as a fraction of half the site.
    blob: f32,
}

const PRESETS: [Preset; 8] = [
    Preset { name: "spots", feed: 0.034, kill: 0.065, steps: 3200, seeds: 0.9, blob: 0.55 },
    Preset { name: "stripes", feed: 0.032, kill: 0.059, steps: 3200, seeds: 0.6, blob: 0.75 },
    Preset { name: "maze", feed: 0.032, kill: 0.059, steps: 3200, seeds: 0.6, blob: 0.75 },
    Preset { name: "coral", feed: 0.058, kill: 0.062, steps: 3200, seeds: 0.15, blob: 0.75 },
    Preset { name: "cells", feed: 0.032, kill: 0.065, steps: 3200, seeds: 0.35, blob: 0.55 },
    Preset { name: "fingerprint", feed: 0.037, kill: 0.060, steps: 3200, seeds: 0.6, blob: 0.75 },
    Preset { name: "worms", feed: 0.048, kill: 0.065, steps: 3200, seeds: 0.5, blob: 0.75 },
    Preset { name: "holes", feed: 0.042, kill: 0.059, steps: 3200, seeds: 0.6, blob: 0.75 },
];

const NAMES: [&str; 8] = ["spots", "stripes", "maze", "coral", "cells", "fingerprint", "worms", "holes"];

fn preset(name: &str) -> Preset {
    PRESETS.iter().copied().find(|p| p.name == name).unwrap_or(PRESETS[0])
}

/// The reaction-diffusion op.
pub const REACTION_DIFFUSION: OpSpec = OpSpec {
    name: "reaction_diffusion",
    family: "growth",
    kind: OpKind::Field,
    doc: "A pattern grown by two reacting, diffusing chemicals: spots, stripes, maze, coral, cells (spots that \
          divide), fingerprint, worms or holes. Returns a Field, 1 on the pattern and 0 between, with a crisp \
          antialiased edge at any resolution. The pattern can change across the canvas (mix toward pattern2 by a \
          Field, or vary scale, feed and kill by Fields), follow a flow, grow out from a shape or text, stay inside \
          a mask, and be shown part-grown with t.",
    params: &[
        ParamSpec::choice("pattern", &NAMES, "spots").doc("Which pattern to grow."),
        ParamSpec::length("scale", 20.0)
            .varying()
            .range(0.01, 1e6)
            .sweep(10.0, 60.0)
            .doc("Distance from one spot or stripe to the next, in document units; a Field varies it."),
        ParamSpec::choice("pattern2", &NAMES, "maze")
            .optional()
            .doc("A second pattern to blend toward where mix is 1."),
        ParamSpec::scalar("mix", 0.0)
            .range(0.0, 1.0)
            .doc("0 grows pattern, 1 grows pattern2; a Field changes the pattern across the canvas."),
        ParamSpec::scalar("feed", 0.0)
            .optional()
            .range(0.0, 0.12)
            .sweep(0.022, 0.062)
            .doc("Feed rate (advanced): overrides the pattern's; about 0.01 to 0.09."),
        ParamSpec::scalar("kill", 0.0)
            .optional()
            .range(0.0, 0.08)
            .sweep(0.055, 0.067)
            .doc("Kill rate (advanced): overrides the pattern's; about 0.045 to 0.07."),
        ParamSpec::new("flow", ParamKind::Object, DefaultValue::None)
            .doc("A Flow the stripes follow (from curl_flow, direction_flow or field_gradient)."),
        ParamSpec::angle("angle", 0.0).optional().doc("A single direction the stripes follow, when there is no flow."),
        ParamSpec::float("anisotropy", 0.9)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How strongly stripes line up with the flow or angle; strong alignment also narrows them."),
        ParamSpec::new("grow_from", ParamKind::Any, DefaultValue::None).doc(
            "Where growth starts: a Layer (its alpha), a Field (above 0.5), or (n, 2) points. Default: scattered \
             everywhere. Text from text_field() grows into coral letters.",
        ),
        ParamSpec::new("inside", ParamKind::Any, DefaultValue::None)
            .doc("Keeps the pattern inside a shape: a Layer (its alpha) or a Field (0..1)."),
        ParamSpec::float("t", 1.0)
            .range(0.0, 1.0)
            .sweep(0.05, 1.0)
            .doc("Growth progress: 0 is the seeds, 1 fully grown."),
        ParamSpec::float("threshold", 0.5)
            .range(0.0, 1.0)
            .sweep(0.2, 0.8)
            .doc("Where the edge falls between empty and full; higher thins the pattern."),
        ParamSpec::choice("output", &["mask", "smooth"], "mask")
            .doc("mask: crisp 0/1 with an antialiased edge. smooth: the chemical itself, 0..1."),
        ParamSpec::bool("tile", false).doc("Wrap around the edges so the field tiles seamlessly."),
        ParamSpec::int("steps", 0)
            .range(0.0, 200000.0)
            .sweep(200.0, 3000.0)
            .doc("Solver steps (advanced): 0 picks enough for the pattern to settle."),
        ParamSpec::seed("seed"),
    ],
    run: rd_op,
};

/// A coefficient: one value everywhere (stored as a single row) or one per cell.
struct Coef {
    data: Vec<f32>,
    w: usize,
    varies: bool,
}

impl Coef {
    fn from(data: Vec<f32>, w: usize) -> Self {
        let first = data.first().copied().unwrap_or(0.0);
        if data.iter().all(|&v| v == first) {
            Coef { data: vec![first; w], w, varies: false }
        } else {
            Coef { data, w, varies: true }
        }
    }

    #[inline]
    fn row(&self, y: usize) -> &[f32] {
        if self.varies { &self.data[y * self.w..(y + 1) * self.w] } else { &self.data }
    }
}

/// Per-cell coefficients of the solve.
struct Cells {
    wrap: bool,
    feed: Coef,
    kill: Coef,
    /// Local clock: multiplies the reaction where diffusion is fast.
    rate: Coef,
    /// Directional diffusion per cell (from [`weights`]), already times the clock;
    /// `None` is isotropic.
    tensor: Option<Vec<[f32; 4]>>,
    /// Isotropic diffusion multiplier (times the clock).
    diff: Coef,
    /// 1 where growth may happen, 0 where `u` is held at 1 and `v` at 0.
    keep: Option<Coef>,
}

/// Solver state: rows of `[u; w][v; w]`.
struct State {
    w: usize,
    h: usize,
    a: Vec<f32>,
    b: Vec<f32>,
}

#[inline]
fn react(u: f32, v: f32, lu: f32, lv: f32, f: f32, k: f32, r: f32) -> (f32, f32) {
    let uvv = u * v * v;
    (u + lu + r * (f * (1.0 - u) - uvv), v + lv + r * (uvv - (f + k) * v))
}

thread_local! {
    static LOCAL: std::cell::RefCell<(Vec<f32>, Vec<f32>, Vec<usize>)> = const { std::cell::RefCell::new((Vec::new(), Vec::new(), Vec::new())) };
}

impl State {
    /// Runs `steps` steps. Bands of rows advance several steps at a time in a private
    /// buffer with a halo (temporal blocking), which keeps the work in cache and needs
    /// fewer synchronizations. Every cell sees exactly the arithmetic of a plain step,
    /// so the result does not depend on the blocking or the thread count.
    fn run(&mut self, c: &Cells, steps: u32) {
        let (w, h) = (self.w, self.h);
        let mut outside = 1.0f32;
        let band = (h / 32).max(16).min(h);
        let depth = (band / 4).clamp(2, 8) as u32;
        let mut left = steps;
        while left > 0 {
            let k = left.min(depth) as usize;
            left -= k as u32;
            if let Some(keep) = &c.keep {
                outside = self.mean_u_inside(keep);
            }
            let src = &self.a;
            doodla_core::par::bands_mut(&mut self.b, 2 * w, band, |y0, out| {
                let y1 = y0 + out.len() / (2 * w);
                LOCAL.with(|l| {
                    let mut l = l.borrow_mut();
                    let (bufa, bufb, rows) = &mut *l;
                    // Global rows held locally.
                    rows.clear();
                    let (top_edge, bottom_edge);
                    if c.wrap {
                        top_edge = false;
                        bottom_edge = false;
                        for y in y0 as isize - k as isize..(y1 + k) as isize {
                            rows.push(y.rem_euclid(h as isize) as usize);
                        }
                    } else {
                        let lo = y0.saturating_sub(k);
                        let hi = (y1 + k).min(h);
                        top_edge = lo == 0;
                        bottom_edge = hi == h;
                        rows.extend(lo..hi);
                    }
                    let n = rows.len();
                    bufa.resize(n * 2 * w, 0.0);
                    bufb.resize(n * 2 * w, 0.0);
                    for (l, &g) in rows.iter().enumerate() {
                        bufa[l * 2 * w..(l + 1) * 2 * w].copy_from_slice(&src[g * 2 * w..(g + 1) * 2 * w]);
                    }
                    for s in 0..k {
                        let from = if top_edge { 0 } else { s + 1 };
                        let to = if bottom_edge { n } else { n - 1 - s };
                        for l in from..to {
                            let ln = if l == 0 { 0 } else { l - 1 };
                            let ls = if l + 1 == n { n - 1 } else { l + 1 };
                            let row = |j: usize| &bufa[j * 2 * w..(j + 1) * 2 * w];
                            let o = &mut bufb[l * 2 * w..(l + 1) * 2 * w];
                            step_row(row(ln), row(l), row(ls), o, w, rows[l], c, outside);
                        }
                        std::mem::swap(bufa, bufb);
                    }
                    let first = rows.iter().position(|&g| g == y0).unwrap_or(0);
                    let first = if c.wrap { k } else { first };
                    out.copy_from_slice(&bufa[first * 2 * w..(first + (y1 - y0)) * 2 * w]);
                });
            });
            std::mem::swap(&mut self.a, &mut self.b);
        }
    }
}

impl State {
    /// The mean of `u` where growth may happen. Outside a mask, `u` is held at this,
    /// so the edge of the mask neither feeds nor starves the pattern (no bright rim).
    fn mean_u_inside(&self, keep: &Coef) -> f32 {
        let w = self.w;
        let a = &self.a;
        let sums = doodla_core::par::map(self.h, |y| {
            let k = keep.row(y);
            let u = &a[y * 2 * w..y * 2 * w + w];
            let mut s = (0.0f64, 0.0f64);
            for x in 0..w {
                s.0 += (u[x] * k[x]) as f64;
                s.1 += k[x] as f64;
            }
            s
        });
        let (su, sk) = sums.into_iter().fold((0.0, 0.0), |a, b| (a.0 + b.0, a.1 + b.1));
        if sk > 0.0 { (su / sk) as f32 } else { 1.0 }
    }
}

/// Updates one row from the rows above (`n`), at (`c`) and below (`s`) it, each
/// `[u; w][v; w]`. `gy` is the global row, for the coefficients. Interior columns run
/// as straight slices so they vectorize.
fn step_row(n: &[f32], cr: &[f32], s: &[f32], out: &mut [f32], w: usize, gy: usize, c: &Cells, outside: f32) {
    let (un, vn) = n.split_at(w);
    let (uc, vc) = cr.split_at(w);
    let (us, vs) = s.split_at(w);
    let (ou, ov) = out.split_at_mut(w);
    let feed = c.feed.row(gy);
    let kill = c.kill.row(gy);
    let rate = c.rate.row(gy);
    let col = |x: isize| -> usize {
        if x < 0 {
            if c.wrap { w - 1 } else { 0 }
        } else if x as usize >= w {
            if c.wrap { 0 } else { w - 1 }
        } else {
            x as usize
        }
    };
    match &c.tensor {
        None => {
            let diff = c.diff.row(gy);
            // 9-point isotropic Laplacian: (4 * sides + corners - 20 * center) / 6.
            let lap = |n: &[f32], cc: &[f32], s: &[f32], x: usize, xm: usize, xp: usize| {
                (4.0 * (n[x] + s[x] + cc[xm] + cc[xp]) + (n[xm] + n[xp] + s[xm] + s[xp]) - 20.0 * cc[x]) * (1.0 / 6.0)
            };
            let mut edge = |x: usize| {
                let (xm, xp) = (col(x as isize - 1), col(x as isize + 1));
                let lu = DU * diff[x] * lap(un, uc, us, x, xm, xp);
                let lv = DV * diff[x] * lap(vn, vc, vs, x, xm, xp);
                let (a, b) = react(uc[x], vc[x], lu, lv, feed[x], kill[x], rate[x]);
                ou[x] = a;
                ov[x] = b;
            };
            edge(0);
            if w > 1 {
                edge(w - 1);
            }
            if w > 2 {
                let n = w - 2;
                let (unm, unc, unp) = (&un[..n], &un[1..n + 1], &un[2..n + 2]);
                let (ucm, ucc, ucp) = (&uc[..n], &uc[1..n + 1], &uc[2..n + 2]);
                let (usm, usc, usp) = (&us[..n], &us[1..n + 1], &us[2..n + 2]);
                let (vnm, vnc, vnp) = (&vn[..n], &vn[1..n + 1], &vn[2..n + 2]);
                let (vcm, vcc, vcp) = (&vc[..n], &vc[1..n + 1], &vc[2..n + 2]);
                let (vsm, vsc, vsp) = (&vs[..n], &vs[1..n + 1], &vs[2..n + 2]);
                let (f, k, r, d) = (&feed[1..n + 1], &kill[1..n + 1], &rate[1..n + 1], &diff[1..n + 1]);
                let (ou, ov) = (&mut ou[1..n + 1], &mut ov[1..n + 1]);
                for i in 0..n {
                    let lu =
                        4.0 * (unc[i] + usc[i] + ucm[i] + ucp[i]) + (unm[i] + unp[i] + usm[i] + usp[i]) - 20.0 * ucc[i];
                    let lv =
                        4.0 * (vnc[i] + vsc[i] + vcm[i] + vcp[i]) + (vnm[i] + vnp[i] + vsm[i] + vsp[i]) - 20.0 * vcc[i];
                    let u = ucc[i];
                    let v = vcc[i];
                    let uvv = u * v * v;
                    ou[i] = u + d[i] * (DU / 6.0) * lu + r[i] * (f[i] * (1.0 - u) - uvv);
                    ov[i] = v + d[i] * (DV / 6.0) * lv + r[i] * (uvv - (f[i] + k[i]) * v);
                }
            }
        }
        Some(t) => {
            let t = &t[gy * w..(gy + 1) * w];
            for x in 0..w {
                let (xm, xp) = (col(x as isize - 1), col(x as isize + 1));
                // Nonnegative weights on the second differences along the axes and the
                // diagonals (a positive scheme: stable, with no checkerboard modes).
                let [a0, a90, a45, a135] = t[x];
                let lap = |n: &[f32], cc: &[f32], s: &[f32]| {
                    let c2 = 2.0 * cc[x];
                    a0 * (cc[xm] + cc[xp] - c2)
                        + a90 * (n[x] + s[x] - c2)
                        + a45 * 0.5 * (s[xp] + n[xm] - c2)
                        + a135 * 0.5 * (s[xm] + n[xp] - c2)
                };
                let lu = DU * lap(un, uc, us);
                let lv = DV * lap(vn, vc, vs);
                let (a, b) = react(uc[x], vc[x], lu, lv, feed[x], kill[x], rate[x]);
                ou[x] = a;
                ov[x] = b;
            }
        }
    }
    if let Some(keep) = &c.keep {
        let keep = keep.row(gy);
        for x in 0..w {
            let m = keep[x];
            ou[x] = ou[x] * m + (1.0 - m) * outside;
            ov[x] *= m;
        }
    }
}

/// Where growth starts, sampled per solve cell (true = seeded).
enum Origin {
    Scatter,
    Field(Arc<Field>),
    Points(Vec<[f64; 2]>),
}

fn origin_of(v: &Value) -> Result<Origin> {
    Ok(match v {
        Value::None => Origin::Scatter,
        Value::Layer(l) => Origin::Field(Arc::new(Field::from_alpha(l))),
        Value::Field(f) => Origin::Field(f.clone()),
        other => Origin::Points(
            doodla_fields::util::parse_line(other, "reaction_diffusion: grow_from")
                .map_err(|_| Error::type_("reaction_diffusion: grow_from expects a Layer, a Field or (n, 2) points"))?,
        ),
    })
}

fn inside_of(v: &Value) -> Result<Option<Arc<Field>>> {
    Ok(match v {
        Value::None => None,
        Value::Layer(l) => Some(Arc::new(Field::from_alpha(l))),
        Value::Field(f) => Some(f.clone()),
        v => {
            return Err(Error::type_(format!(
                "reaction_diffusion: inside expects a Layer or a Field, got {}",
                v.type_name()
            )));
        }
    })
}

/// Everything the solver needs, in document units, independent of the output grid.
pub struct Setup {
    /// Canvas rectangle.
    pub extent: Rect,
    /// Pattern A and B.
    pub a: &'static str,
    /// Pattern blended toward.
    pub b: &'static str,
    /// 0..1 per point toward `b`.
    pub mix: Scalar,
    /// Wavelength per point, document units.
    pub scale: Scalar,
    /// Overrides.
    pub feed: Option<Scalar>,
    /// Overrides.
    pub kill: Option<Scalar>,
    /// Direction stripes follow.
    pub flow: Option<Flow>,
    /// Constant direction.
    pub angle: Option<f64>,
    /// Anisotropy strength.
    pub anisotropy: f64,
    /// Progress.
    pub t: f64,
    /// Steps override.
    pub steps: u32,
    /// Wrap edges.
    pub tile: bool,
    /// Random seed.
    pub seed: u64,
}

fn static_name(s: &str) -> &'static str {
    NAMES.iter().copied().find(|n| *n == s).unwrap_or("spots")
}

/// The solved chemical `v` on the solve grid, as a Field over the canvas.
fn solve(s: &Setup, origin: &Origin, inside: Option<&Field>) -> Field {
    let ext = s.extent;
    let (smin, _smax) = s.scale.bounds();
    let smin = smin.max(1e-6);
    // Solve cell: the smallest wavelength gets MIN_CELLS_PER_WAVE cells (or the base
    // count when the scale is constant), capped so the grid stays bounded.
    let per_wave = if s.scale.constant().is_some() { CELLS_PER_WAVE } else { MIN_CELLS_PER_WAVE };
    let mixes = s.mix.bounds().1 > 0.0;
    let fingerprint = s.a == "fingerprint" || (s.b == "fingerprint" && mixes);
    let stripes = s.a == "stripes" || (s.b == "stripes" && mixes);
    let aniso = s.flow.is_some() || s.angle.is_some() || fingerprint || stripes;
    let a = if aniso { s.anisotropy.clamp(0.0, 1.0) as f32 } else { 0.0 };
    let mut cell = smin / per_wave;
    let side = (ext.w.max(ext.h) / cell).ceil();
    if side > MAX_SIDE as f64 {
        cell *= side / MAX_SIDE as f64;
    }
    let w = ((ext.w / cell).round() as usize).max(4);
    let h = ((ext.h / cell).round() as usize).max(4);
    let (cx, cy) = (ext.w / w as f64, ext.h / h as f64);
    let center = |i: usize, j: usize| (ext.x + (i as f64 + 0.5) * cx, ext.y + (j as f64 + 0.5) * cy);
    let pa = preset(s.a);
    let pb = preset(s.b);

    let n = w * h;
    let mut feed = vec![0.0f32; n];
    let mut kill = vec![0.0f32; n];
    let mut rate = vec![1.0f32; n];
    let mut diff = vec![1.0f32; n];
    let mut tensor = if aniso { Some(vec![[0.0f32; 4]; n]) } else { None };
    let mut slowest = 1.0f32;
    // How much faster than isotropic the fastest diffusion is (for the stability limit).
    let stiff = if aniso { 1.0 + ALONG * a } else { 1.0 };
    for j in 0..h {
        for i in 0..w {
            let (x, y) = center(i, j);
            let m = s.mix.at(x, y).clamp(0.0, 1.0) as f32;
            let k = j * w + i;
            feed[k] = match &s.feed {
                Some(f) => f.at(x, y) as f32,
                None => pa.feed + (pb.feed - pa.feed) * m,
            };
            kill[k] = match &s.kill {
                Some(f) => f.at(x, y) as f32,
                None => pa.kill + (pb.kill - pa.kill) * m,
            };
            // Wavelength scales with the square root of diffusion over reaction.
            let want = s.scale.at(x, y).max(smin) / cell; // cells per wavelength wanted
            let d = ((want / CELLS_PER_WAVE).powi(2)) as f32;
            // Keep the explicit step stable: slow the local clock where diffusion is fast.
            let de = d * stiff;
            let r = if de * DU * DT > STABLE { STABLE / (de * DU * DT) } else { 1.0 };
            slowest = slowest.min(r);
            rate[k] = r * DT;
            diff[k] = d * r * DT;
            if let Some(t) = &mut tensor {
                let (dx, dy) = direction(s, x, y, fingerprint);
                // Diffusing faster along the direction smooths the pattern along it, so
                // stripes run along the direction.
                let ai = ALONG * a;
                let (along, across) = (1.0 + ai, 1.0 - ai);
                t[k] = weights(dx as f32, dy as f32, d * r * DT * across, d * r * DT * (along - across));
            }
        }
    }
    let keep = inside.map(|f| {
        let mut k = vec![0.0f32; n];
        for j in 0..h {
            for i in 0..w {
                let (x, y) = center(i, j);
                k[j * w + i] = f.sample(x, y).clamp(0.0, 1.0);
            }
        }
        k
    });

    // Initial state: u = 1, v = 0, with v seeded where growth starts.
    let mut st = State { w, h, a: vec![0.0; 2 * n], b: vec![0.0; 2 * n] };
    let seeds = pa.seeds + (pb.seeds - pa.seeds) * s.mix.bounds().1 as f32 * 0.5;
    let blob = pa.blob + (pb.blob - pa.blob) * s.mix.bounds().1 as f32 * 0.5;
    let site = (CELLS_PER_WAVE * 0.5).round().max(2.0) as usize; // seed sites half a wave apart
    let seed_ix = s.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5eed;
    let r_pts = 0.35 * smin;
    for j in 0..h {
        for i in 0..w {
            let k = j * w + i;
            let (x, y) = center(i, j);
            let on = match origin {
                Origin::Scatter => {
                    let (si, sj) = ((i / site) as i64, (j / site) as i64);
                    unit_f32(hash2(seed_ix, si, sj)) < seeds && {
                        // A disc near the middle of the site, nudged at random.
                        let (fx, fy) = ((i % site) as f32 + 0.5, (j % site) as f32 + 0.5);
                        let c = site as f32 * 0.5;
                        let hs = hash2(seed_ix ^ 0x0ff5e7, si, sj);
                        let ox = c + (unit_f32(hs) - 0.5) * c * 0.4;
                        let oy = c + (unit_f32(hs.rotate_left(24)) - 0.5) * c * 0.4;
                        let (rx, ry) = (fx - ox, fy - oy);
                        if aniso {
                            // A dash along the stripe direction.
                            let (dx, dy) = direction(s, x, y, fingerprint);
                            let (dx, dy) = (dx as f32, dy as f32);
                            (rx * dy - ry * dx).abs() <= c * 0.45 && (rx * dx + ry * dy).abs() <= c * 1.3
                        } else {
                            rx * rx + ry * ry <= (c * blob).powi(2)
                        }
                    }
                }
                Origin::Field(f) => f.sample(x, y) > 0.5,
                Origin::Points(p) => p.iter().any(|q| (q[0] - x).powi(2) + (q[1] - y).powi(2) <= r_pts * r_pts),
            };
            let jitter = unit_f32(hash2(seed_ix ^ 0xa11ce, i as i64, j as i64)) - 0.5;
            let row = j * 2 * w;
            if on {
                st.a[row + i] = 0.5 + 0.1 * jitter;
                st.a[row + w + i] = 0.25 + 0.05 * jitter;
            } else {
                st.a[row + i] = 1.0;
                st.a[row + w + i] = 0.0;
            }
            let _ = k;
        }
    }
    let cells = Cells {
        wrap: s.tile,
        feed: Coef::from(feed, w),
        kill: Coef::from(kill, w),
        rate: Coef::from(rate, w),
        tensor: tensor.take(),
        diff: Coef::from(diff, w),
        keep: keep.map(|k| Coef::from(k, w)),
    };
    let base = if s.steps > 0 { s.steps } else { pa.steps.max(if s.mix.bounds().1 > 0.0 { pb.steps } else { 0 }) };
    let base = if s.steps > 0 { base as f32 } else { base as f32 / DT / slowest.max(0.25) };
    let steps = (base * s.t.clamp(0.0, 1.0) as f32).round() as u32;
    st.run(&cells, steps);
    let mut out = Field::new(w, h, ext);
    for j in 0..h {
        out.data[j * w..(j + 1) * w].copy_from_slice(&st.a[j * 2 * w + w..(j + 1) * 2 * w]);
    }
    out
}

/// Per-cell weights `[x, y, down-right diagonal, down-left diagonal]` on the second
/// differences for isotropic diffusion `iso` plus `extra` along the unit direction
/// `(dx, dy)`. All weights are nonnegative while `extra <= 4.8 * iso`; an isotropic
/// tensor gets the isotropic 9-point stencil.
fn weights(dx: f32, dy: f32, iso: f32, extra: f32) -> [f32; 4] {
    let dxx = iso + extra * dx * dx;
    let dyy = iso + extra * dy * dy;
    let dxy = extra * dx * dy;
    let m = (iso / 3.0).min(dxx.min(dyy) - dxy.abs()).max(0.0);
    let a45 = m + (2.0 * dxy).max(0.0);
    let a135 = m + (-2.0 * dxy).max(0.0);
    let a0 = (dxx - 0.5 * (a45 + a135)).max(0.0);
    let a90 = (dyy - 0.5 * (a45 + a135)).max(0.0);
    [a0, a90, a45, a135]
}

/// Unit direction stripes follow at a point.
fn direction(s: &Setup, x: f64, y: f64, fingerprint: bool) -> (f64, f64) {
    if let Some(f) = &s.flow {
        let (vx, vy) = f.at(x, y);
        let m = (vx * vx + vy * vy).sqrt();
        if m > 1e-9 {
            return (vx / m, vy / m);
        }
        return (1.0, 0.0);
    }
    if let Some(a) = s.angle {
        return (a.cos(), a.sin());
    }
    if fingerprint {
        // A whorl: ridges circle a core a little above center, flattening into
        // arches toward the top and bottom edges.
        let e = s.extent;
        let (cx, cy) = (e.x + e.w * 0.5, e.y + e.h * 0.45);
        let sc = e.w.min(e.h).max(1e-9);
        let (dx, dy) = ((x - cx) / sc, (y - cy) / sc / 0.8);
        let r = (dx * dx + dy * dy).sqrt().max(1e-9);
        let (tx, ty) = (-dy / r * 0.8, dx / r);
        let k = ((r - 0.3) / 0.4).clamp(0.0, 1.0) * dy.abs().min(1.0) * 1.5;
        let k = k.min(1.0);
        let (vx, vy) = (tx * (1.0 - k) + tx.signum() * k, ty * (1.0 - k) + ty * 0.3 * k);
        let m = (vx * vx + vy * vy).sqrt().max(1e-9);
        return (vx / m, vy / m);
    }
    (1.0, 0.0)
}

/// Cubic B-spline sample at a document position: smoother than Catmull-Rom (its
/// contours have no kinks at cell boundaries), at the cost of a slight softening
/// that the threshold does not notice.
fn bspline(f: &Field, x: f64, y: f64) -> f32 {
    let (gx, gy) = f.to_grid(x, y);
    let (x0, y0) = (gx.floor(), gy.floor());
    let w = |t: f32| {
        let t2 = t * t;
        let t3 = t2 * t;
        [
            (1.0 - t) * (1.0 - t) * (1.0 - t) / 6.0,
            (3.0 * t3 - 6.0 * t2 + 4.0) / 6.0,
            (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) / 6.0,
            t3 / 6.0,
        ]
    };
    let (wx, wy) = (w((gx - x0) as f32), w((gy - y0) as f32));
    let (i, j) = (x0 as isize, y0 as isize);
    let mut acc = 0.0;
    for (dj, wyj) in wy.iter().enumerate() {
        let mut row = 0.0;
        for (di, wxi) in wx.iter().enumerate() {
            row += wxi * f.at(i + di as isize - 1, j + dj as isize - 1);
        }
        acc += wyj * row;
    }
    acc
}

/// Resamples the chemical onto `grid` and shapes it for output.
fn finish(v: &Field, grid: &mut Field, threshold: f32, smooth: bool) {
    // Normalize by the low and high ends of the chemical's range, ignoring the few
    // brightest samples.
    let (lo, _) = v.min_max();
    let mut sorted: Vec<f32> = v.data.iter().copied().step_by((v.data.len() / 20000).max(1)).collect();
    sorted.sort_by(f32::total_cmp);
    let hi = sorted.get(((sorted.len() as f64) * 0.995) as usize).copied().unwrap_or(1.0);
    let span = (hi - lo).max(1e-6);
    let gw = grid.width;
    let ext = grid.extent;
    let (px, py) = (ext.w / gw as f64, ext.h / grid.height as f64);
    doodla_core::par::rows_mut(&mut grid.data, gw, |j, row| {
        for (i, o) in row.iter_mut().enumerate() {
            let x = ext.x + (i as f64 + 0.5) * px;
            let y = ext.y + (j as f64 + 0.5) * py;
            *o = ((bspline(v, x, y) - lo) / span).clamp(0.0, 1.0);
        }
    });
    if smooth {
        return;
    }
    // A threshold whose edge is one output pixel wide: divide by the local slope.
    let gh = grid.height;
    let src = grid.data.clone();
    doodla_core::par::rows_mut(&mut grid.data, gw, |j, row| {
        let jm = j.saturating_sub(1);
        let jp = (j + 1).min(gh - 1);
        for (i, o) in row.iter_mut().enumerate() {
            let im = i.saturating_sub(1);
            let ip = (i + 1).min(gw - 1);
            let gx = (src[j * gw + ip] - src[j * gw + im]) / (ip - im).max(1) as f32;
            let gy = (src[jp * gw + i] - src[jm * gw + i]) / (jp - jm).max(1) as f32;
            let g = (gx * gx + gy * gy).sqrt().max(1e-4);
            *o = (0.5 + (src[j * gw + i] - threshold) / g).clamp(0.0, 1.0);
        }
    });
}

fn rd_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let flow = match p.get("flow") {
        Value::Object(o) => Some(Flow::from_object(o)?),
        Value::None => None,
        v => return Err(Error::type_(format!("reaction_diffusion: flow expects a Flow, got {}", v.type_name()))),
    };
    let setup = Setup {
        extent: ctx.extent,
        a: static_name(p.s("pattern")),
        b: if p.is_set("pattern2") { static_name(p.s("pattern2")) } else { static_name(p.s("pattern")) },
        mix: p.scalar("mix"),
        scale: p.scalar("scale"),
        feed: p.is_set("feed").then(|| p.scalar("feed")),
        kill: p.is_set("kill").then(|| p.scalar("kill")),
        flow,
        angle: p.is_set("angle").then(|| p.angle("angle")),
        anisotropy: p.f("anisotropy"),
        t: p.f("t"),
        steps: p.i("steps").max(0) as u32,
        tile: p.b("tile"),
        seed: p.seed("seed"),
    };
    let origin = origin_of(p.get("grow_from"))?;
    let inside = inside_of(p.get("inside"))?;
    let v = solve(&setup, &origin, inside.as_deref());
    let mut out = ctx.new_field();
    finish(&v, &mut out, p.f("threshold") as f32, p.s("output") == "smooth");
    Ok(Value::Field(Arc::new(out)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn anisotropic_weights_are_positive_and_exact() {
        for k in 0..64 {
            let a = k as f32 / 64.0 * std::f32::consts::TAU;
            let (dx, dy) = (a.cos(), a.sin());
            let ai = ALONG;
            let (iso, extra) = (1.0 - ai, 2.0 * ai);
            let [a0, a90, a45, a135] = weights(dx, dy, iso, extra);
            assert!(a0 >= 0.0 && a90 >= 0.0 && a45 >= 0.0 && a135 >= 0.0);
            // The weights rebuild the tensor iso * I + extra * t t^T.
            let dxx = a0 + 0.5 * (a45 + a135);
            let dyy = a90 + 0.5 * (a45 + a135);
            let dxy = 0.5 * (a45 - a135);
            assert!((dxx - (iso + extra * dx * dx)).abs() < 1e-5);
            assert!((dyy - (iso + extra * dy * dy)).abs() < 1e-5);
            assert!((dxy - extra * dx * dy).abs() < 1e-5);
        }
        // Isotropic diffusion gets the isotropic 9-point stencil.
        let [a0, a90, a45, a135] = weights(1.0, 0.0, 1.0, 0.0);
        assert!((a0 - 2.0 / 3.0).abs() < 1e-6 && (a90 - 2.0 / 3.0).abs() < 1e-6);
        assert!((a45 - 1.0 / 3.0).abs() < 1e-6 && (a135 - 1.0 / 3.0).abs() < 1e-6);
    }

    #[test]
    fn blocked_steps_match_plain_steps() {
        // Temporal blocking must not change a single value, with or without wrapping,
        // varying coefficients or a direction.
        let (w, h) = (37, 53);
        let n = w * h;
        let r = |i: usize, k: u64| unit_f32(hash2(k, i as i64, 0));
        for wrap in [false, true] {
            let cells = Cells {
                wrap,
                feed: Coef::from((0..n).map(|i| 0.03 + 0.01 * r(i, 1)).collect(), w),
                kill: Coef::from(vec![0.06; n], w),
                rate: Coef::from(vec![1.0; n], w),
                tensor: Some((0..n).map(|i| weights(r(i, 2) * 0.6 + 0.2, 0.8, 0.5, 0.8)).collect()),
                diff: Coef::from(vec![1.0; n], w),
                keep: Some(Coef::from((0..n).map(|i| if i % w < 30 { 1.0 } else { 0.0 }).collect(), w)),
            };
            let mut init = vec![0.0f32; 2 * n];
            for j in 0..h {
                for i in 0..w {
                    init[j * 2 * w + i] = 1.0 - 0.5 * r(j * w + i, 3);
                    init[j * 2 * w + w + i] = 0.25 * r(j * w + i, 4);
                }
            }
            // Run with the mask first, then compare blocked and one-step runs without it
            // (the mask's held value is refreshed per block, by design).
            let mut a = State { w, h, a: init, b: vec![0.0; 2 * n] };
            a.run(&cells, 37);
            let plain = Cells { keep: None, ..cells };
            let mut c = State { w, h, a: a.a.clone(), b: vec![0.0; 2 * n] };
            let mut d = State { w, h, a: a.a.clone(), b: vec![0.0; 2 * n] };
            c.run(&plain, 29);
            for _ in 0..29 {
                d.run(&plain, 1);
            }
            assert_eq!(c.a, d.a, "wrap {wrap}");
            assert!(c.a.iter().all(|v| v.is_finite()));
        }
    }
}
