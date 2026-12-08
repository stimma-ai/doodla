//! Reaction-diffusion: two chemicals that feed, react and diffuse until they settle
//! into spots, stripes, mazes, coral or dividing cells.
//!
//! The model is the two-chemical feed/kill system: `u` is fed in everywhere, `v`
//! consumes it to make more of itself and decays. Both diffuse, `u` twice as fast.
//!
//! The solve runs on its own grid whose cell is a fixed fraction of the pattern's
//! wavelength in document units, so the result is the same at every output density.
//! Directional patterns (stripes, flows, fingerprints) add extra along-direction
//! diffusion to the activator `v` while keeping cross-direction diffusion isotropic,
//! so stripes align cleanly at any off-axis angle and keep their width independent
//! of anisotropy. The final field is resampled bicubically onto the canvas and, by
//! default, thresholded with an edge exactly one output pixel wide, so previews and
//! finals match and print-resolution output stays sharp.

use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Scalar, Value, check_field};
use doodla_core::rng::{hash2, unit_f32};
use doodla_core::{Error, Field, Rect, Result};
use doodla_fields::Flow;
use std::sync::Arc;

/// Diffusion rate of `u` in cells squared per step; `v` diffuses at half this.
/// Calibrated together with [`CELLS_PER_WAVE`] so physical wavelengths match `scale`
/// while needing fewer cells and allowing a larger stable explicit time step.
const DU: f32 = 0.067;
const DV: f32 = 0.0335;
/// Extra activator (`v`) diffusion along the stripe direction at `anisotropy = 1`.
/// Suppresses transverse Turing modes along the stripe axis (ratio `DU/DV` drops
/// below threshold along the stripe while remaining `2.0` across it), aligning
/// stripes accurately at any angle without narrowing them or slowing the time step.
const ANISO_EXTRA_V: f32 = 0.90;
/// Time step (`DU * DT = 0.2144`, comfortably below the 9-point stability limit).
const DT: f32 = 3.2;
/// Solve cells per pattern wavelength at the base diffusion rate (measured).
const CELLS_PER_WAVE: f64 = 7.6;
/// Fewest solve cells per wavelength anywhere (where `scale` is smallest).
const MIN_CELLS_PER_WAVE: f64 = 6.2;
/// Smallest wavelength (the `scale` parameter's lower limit), document units.
const MIN_SCALE: f64 = 0.01;
/// Largest feed and kill rates (the parameters' upper limits).
const MAX_FEED: f64 = 0.12;
const MAX_KILL: f64 = 0.08;
/// Largest solve grid side.
const MAX_SIDE: usize = 3072;
/// Diffusion-and-time product above which a cell slows its local clock instead.
const STABLE: f32 = 0.28;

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
    Preset { name: "spots", feed: 0.035, kill: 0.0645, steps: 2800, seeds: 0.9, blob: 0.55 },
    Preset { name: "stripes", feed: 0.032, kill: 0.059, steps: 2800, seeds: 0.65, blob: 0.72 },
    Preset { name: "maze", feed: 0.032, kill: 0.059, steps: 2800, seeds: 0.6, blob: 0.75 },
    Preset { name: "coral", feed: 0.058, kill: 0.062, steps: 3000, seeds: 0.15, blob: 0.75 },
    Preset { name: "cells", feed: 0.029, kill: 0.0612, steps: 2000, seeds: 0.06, blob: 0.85 },
    Preset { name: "fingerprint", feed: 0.037, kill: 0.060, steps: 2800, seeds: 0.6, blob: 0.75 },
    Preset { name: "worms", feed: 0.048, kill: 0.065, steps: 2800, seeds: 0.5, blob: 0.75 },
    Preset { name: "holes", feed: 0.042, kill: 0.059, steps: 2800, seeds: 0.6, blob: 0.75 },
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
          a mask, and be shown part-grown with t. Example: `letters = p.text_field('RD', 500, 650, font_size=500, \
          align='center'); p.image(dd.colorize(dd.reaction_diffusion(pattern='coral', inside=letters), \
          ['#0d3540', '#ff8a6e']), 0, 0)` grows coral inside the letters.",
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
            .doc("How strongly stripes line up with the flow or angle."),
        ParamSpec::new("grow_from", ParamKind::Any, DefaultValue::None).doc(
            "Where growth starts: a Layer (its alpha), a Field (above 0.5), or (n, 2) points. Default: scattered \
             everywhere. Text from text_field() grows into coral letters.",
        ),
        ParamSpec::new("inside", ParamKind::Any, DefaultValue::None)
            .doc("Keeps the pattern inside a shape: a Layer (its alpha) or a Field (0..1)."),
        ParamSpec::float("progress", 1.0)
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

    #[inline]
    fn constant(&self) -> Option<f32> {
        (!self.varies).then(|| self.data.first().copied().unwrap_or(0.0))
    }
}

/// Structure-of-arrays anisotropic stencil weights for `v` per cell (already
/// multiplied by `DV * d * r * DT`), for vectorized stepping.
struct TensorV {
    a0: Vec<f32>,
    a90: Vec<f32>,
    a45: Vec<f32>,
    a135: Vec<f32>,
    w: usize,
}

impl TensorV {
    fn new(w: usize, h: usize) -> Self {
        let n = w * h;
        TensorV { a0: vec![0.0; n], a90: vec![0.0; n], a45: vec![0.0; n], a135: vec![0.0; n], w }
    }

    #[inline]
    fn set(&mut self, k: usize, w: [f32; 4]) {
        self.a0[k] = w[0];
        self.a90[k] = w[1];
        self.a45[k] = w[2];
        self.a135[k] = w[3];
    }

    fn constant(&self) -> Option<[f32; 4]> {
        let first = [self.a0[0], self.a90[0], self.a45[0], self.a135[0]];
        if self.a0.iter().all(|&v| v == first[0])
            && self.a90.iter().all(|&v| v == first[1])
            && self.a45.iter().all(|&v| v == first[2])
            && self.a135.iter().all(|&v| v == first[3])
        {
            Some(first)
        } else {
            None
        }
    }
}

/// How `v` diffuses (`u` always uses isotropic 9-point diffusion `DU * diff`).
enum VDiff {
    /// Isotropic 9-point diffusion with scalar `[f, f+k, rate, diff]` when uniform.
    IsoUniform([f32; 4]),
    /// Isotropic 9-point diffusion with spatially varying coefficients.
    IsoVarying,
    /// Constant anisotropic `v` stencil `[va0, va90, va45_half, va135_half]` with
    /// constant `[f, f+k, rate, du6]`.
    AnisoUniform { f: f32, fk: f32, r: f32, du6: f32, va0: f32, va90: f32, vw45: f32, vw135: f32 },
    /// Spatially varying anisotropic `v` stencil (`u` remains isotropic).
    AnisoVarying(TensorV),
}

/// Per-cell coefficients of the solve.
struct Cells {
    wrap: bool,
    /// Keep both chemicals within 0..1 (for feed and kill rates given by the caller).
    clamp: bool,
    feed: Coef,
    kill: Coef,
    /// Local clock: multiplies the reaction where diffusion is fast.
    rate: Coef,
    /// Isotropic diffusion multiplier (times the clock).
    diff: Coef,
    /// Specialized diffusion mode for the inner row kernel.
    vdiff: VDiff,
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
        let band = (h / 12).max(24).min(h);
        let depth = (band / 3).clamp(2, 10) as u32;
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
                            if c.clamp {
                                step_row::<true>(row(ln), row(l), row(ls), o, w, rows[l], c, outside);
                            } else {
                                step_row::<false>(row(ln), row(l), row(ls), o, w, rows[l], c, outside);
                            }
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
/// as straight slices so they vectorize cleanly. With `CLAMP`, both chemicals stay
/// within 0..1, as they do in the continuous system: the explicit step can overshoot
/// for feed and kill rates far from the patterns (a kill rate near 0), and the clamp
/// keeps it bounded. The patterns' own rates are stable and skip it.
fn step_row<const CLAMP: bool>(
    n: &[f32],
    cr: &[f32],
    s: &[f32],
    out: &mut [f32],
    w: usize,
    gy: usize,
    c: &Cells,
    outside: f32,
) {
    let bound = |x: f32| if CLAMP { x.clamp(0.0, 1.0) } else { x };
    let (un, vn) = n.split_at(w);
    let (uc, vc) = cr.split_at(w);
    let (us, vs) = s.split_at(w);
    let (ou, ov) = out.split_at_mut(w);
    let col = |x: isize| -> usize {
        if x < 0 {
            if c.wrap { w - 1 } else { 0 }
        } else if x as usize >= w {
            if c.wrap { 0 } else { w - 1 }
        } else {
            x as usize
        }
    };
    let lap9 = |n: &[f32], cc: &[f32], s: &[f32], x: usize, xm: usize, xp: usize| {
        4.0 * (n[x] + s[x] + cc[xm] + cc[xp]) + (n[xm] + n[xp] + s[xm] + s[xp]) - 20.0 * cc[x]
    };
    match &c.vdiff {
        VDiff::IsoUniform([f0, fk0, r0, d0]) => {
            let du6 = d0 * (DU / 6.0);
            let dv6 = d0 * (DV / 6.0);
            let rf = r0 * f0;
            let rfk = r0 * fk0;
            let mut edge = |x: usize| {
                let (xm, xp) = (col(x as isize - 1), col(x as isize + 1));
                let lu = du6 * lap9(un, uc, us, x, xm, xp);
                let lv = dv6 * lap9(vn, vc, vs, x, xm, xp);
                let (u, v) = (uc[x], vc[x]);
                let ruvv = r0 * u * v * v;
                ou[x] = bound(u + lu + rf * (1.0 - u) - ruvv);
                ov[x] = bound(v + lv + ruvv - rfk * v);
            };
            edge(0);
            if w > 1 {
                edge(w - 1);
            }
            if w > 2 {
                let m = w - 2;
                let (unm, unc, unp) = (&un[..m], &un[1..m + 1], &un[2..m + 2]);
                let (ucm, ucc, ucp) = (&uc[..m], &uc[1..m + 1], &uc[2..m + 2]);
                let (usm, usc, usp) = (&us[..m], &us[1..m + 1], &us[2..m + 2]);
                let (vnm, vnc, vnp) = (&vn[..m], &vn[1..m + 1], &vn[2..m + 2]);
                let (vcm, vcc, vcp) = (&vc[..m], &vc[1..m + 1], &vc[2..m + 2]);
                let (vsm, vsc, vsp) = (&vs[..m], &vs[1..m + 1], &vs[2..m + 2]);
                let (ou, ov) = (&mut ou[1..m + 1], &mut ov[1..m + 1]);
                for i in 0..m {
                    let lu =
                        4.0 * (unc[i] + usc[i] + ucm[i] + ucp[i]) + (unm[i] + unp[i] + usm[i] + usp[i]) - 20.0 * ucc[i];
                    let lv =
                        4.0 * (vnc[i] + vsc[i] + vcm[i] + vcp[i]) + (vnm[i] + vnp[i] + vsm[i] + vsp[i]) - 20.0 * vcc[i];
                    let u = ucc[i];
                    let v = vcc[i];
                    let ruvv = r0 * u * v * v;
                    ou[i] = bound(u + du6 * lu + rf * (1.0 - u) - ruvv);
                    ov[i] = bound(v + dv6 * lv + ruvv - rfk * v);
                }
            }
        }
        VDiff::IsoVarying => {
            let feed = c.feed.row(gy);
            let kill = c.kill.row(gy);
            let rate = c.rate.row(gy);
            let diff = c.diff.row(gy);
            let mut edge = |x: usize| {
                let (xm, xp) = (col(x as isize - 1), col(x as isize + 1));
                let lu = diff[x] * (DU / 6.0) * lap9(un, uc, us, x, xm, xp);
                let lv = diff[x] * (DV / 6.0) * lap9(vn, vc, vs, x, xm, xp);
                let (a, b) = react(uc[x], vc[x], lu, lv, feed[x], kill[x], rate[x]);
                ou[x] = bound(a);
                ov[x] = bound(b);
            };
            edge(0);
            if w > 1 {
                edge(w - 1);
            }
            if w > 2 {
                let m = w - 2;
                let (unm, unc, unp) = (&un[..m], &un[1..m + 1], &un[2..m + 2]);
                let (ucm, ucc, ucp) = (&uc[..m], &uc[1..m + 1], &uc[2..m + 2]);
                let (usm, usc, usp) = (&us[..m], &us[1..m + 1], &us[2..m + 2]);
                let (vnm, vnc, vnp) = (&vn[..m], &vn[1..m + 1], &vn[2..m + 2]);
                let (vcm, vcc, vcp) = (&vc[..m], &vc[1..m + 1], &vc[2..m + 2]);
                let (vsm, vsc, vsp) = (&vs[..m], &vs[1..m + 1], &vs[2..m + 2]);
                let (f, k, r, d) = (&feed[1..m + 1], &kill[1..m + 1], &rate[1..m + 1], &diff[1..m + 1]);
                let (ou, ov) = (&mut ou[1..m + 1], &mut ov[1..m + 1]);
                for i in 0..m {
                    let lu =
                        4.0 * (unc[i] + usc[i] + ucm[i] + ucp[i]) + (unm[i] + unp[i] + usm[i] + usp[i]) - 20.0 * ucc[i];
                    let lv =
                        4.0 * (vnc[i] + vsc[i] + vcm[i] + vcp[i]) + (vnm[i] + vnp[i] + vsm[i] + vsp[i]) - 20.0 * vcc[i];
                    let u = ucc[i];
                    let v = vcc[i];
                    let uvv = u * v * v;
                    ou[i] = bound(u + d[i] * (DU / 6.0) * lu + r[i] * (f[i] * (1.0 - u) - uvv));
                    ov[i] = bound(v + d[i] * (DV / 6.0) * lv + r[i] * (uvv - (f[i] + k[i]) * v));
                }
            }
        }
        &VDiff::AnisoUniform { f, fk, r, du6, va0, va90, vw45, vw135 } => {
            let rf = r * f;
            let rfk = r * fk;
            let vcenter = 2.0 * (va0 + va90 + vw45 + vw135);
            let mut edge = |x: usize| {
                let (xm, xp) = (col(x as isize - 1), col(x as isize + 1));
                let lu = du6 * lap9(un, uc, us, x, xm, xp);
                let lv = va0 * (vc[xm] + vc[xp])
                    + va90 * (vn[x] + vs[x])
                    + vw45 * (vs[xp] + vn[xm])
                    + vw135 * (vs[xm] + vn[xp])
                    - vcenter * vc[x];
                let (u, v) = (uc[x], vc[x]);
                let ruvv = r * u * v * v;
                ou[x] = bound(u + lu + rf * (1.0 - u) - ruvv);
                ov[x] = bound(v + lv + ruvv - rfk * v);
            };
            edge(0);
            if w > 1 {
                edge(w - 1);
            }
            if w > 2 {
                let m = w - 2;
                let (unm, unc, unp) = (&un[..m], &un[1..m + 1], &un[2..m + 2]);
                let (ucm, ucc, ucp) = (&uc[..m], &uc[1..m + 1], &uc[2..m + 2]);
                let (usm, usc, usp) = (&us[..m], &us[1..m + 1], &us[2..m + 2]);
                let (vnm, vnc, vnp) = (&vn[..m], &vn[1..m + 1], &vn[2..m + 2]);
                let (vcm, vcc, vcp) = (&vc[..m], &vc[1..m + 1], &vc[2..m + 2]);
                let (vsm, vsc, vsp) = (&vs[..m], &vs[1..m + 1], &vs[2..m + 2]);
                let (ou, ov) = (&mut ou[1..m + 1], &mut ov[1..m + 1]);
                for i in 0..m {
                    let lu =
                        4.0 * (unc[i] + usc[i] + ucm[i] + ucp[i]) + (unm[i] + unp[i] + usm[i] + usp[i]) - 20.0 * ucc[i];
                    let v = vcc[i];
                    let lv = va0 * (vcm[i] + vcp[i])
                        + va90 * (vnc[i] + vsc[i])
                        + vw45 * (vsp[i] + vnm[i])
                        + vw135 * (vsm[i] + vnp[i])
                        - vcenter * v;
                    let u = ucc[i];
                    let ruvv = r * u * v * v;
                    ou[i] = bound(u + du6 * lu + rf * (1.0 - u) - ruvv);
                    ov[i] = bound(v + lv + ruvv - rfk * v);
                }
            }
        }
        VDiff::AnisoVarying(t) => {
            let feed = c.feed.row(gy);
            let kill = c.kill.row(gy);
            let rate = c.rate.row(gy);
            let diff = c.diff.row(gy);
            let off = gy * t.w;
            let (ta0, ta90, ta45, ta135) =
                (&t.a0[off..off + w], &t.a90[off..off + w], &t.a45[off..off + w], &t.a135[off..off + w]);
            let mut edge = |x: usize| {
                let (xm, xp) = (col(x as isize - 1), col(x as isize + 1));
                let lu = diff[x] * (DU / 6.0) * lap9(un, uc, us, x, xm, xp);
                let (a0, a90, w45, w135) = (ta0[x], ta90[x], ta45[x] * 0.5, ta135[x] * 0.5);
                let vc2 = 2.0 * (a0 + a90 + w45 + w135) * vc[x];
                let lv =
                    a0 * (vc[xm] + vc[xp]) + a90 * (vn[x] + vs[x]) + w45 * (vs[xp] + vn[xm]) + w135 * (vs[xm] + vn[xp])
                        - vc2;
                let (a, b) = react(uc[x], vc[x], lu, lv, feed[x], kill[x], rate[x]);
                ou[x] = bound(a);
                ov[x] = bound(b);
            };
            edge(0);
            if w > 1 {
                edge(w - 1);
            }
            if w > 2 {
                let m = w - 2;
                let (unm, unc, unp) = (&un[..m], &un[1..m + 1], &un[2..m + 2]);
                let (ucm, ucc, ucp) = (&uc[..m], &uc[1..m + 1], &uc[2..m + 2]);
                let (usm, usc, usp) = (&us[..m], &us[1..m + 1], &us[2..m + 2]);
                let (vnm, vnc, vnp) = (&vn[..m], &vn[1..m + 1], &vn[2..m + 2]);
                let (vcm, vcc, vcp) = (&vc[..m], &vc[1..m + 1], &vc[2..m + 2]);
                let (vsm, vsc, vsp) = (&vs[..m], &vs[1..m + 1], &vs[2..m + 2]);
                let (a0, a90, a45, a135) = (&ta0[1..m + 1], &ta90[1..m + 1], &ta45[1..m + 1], &ta135[1..m + 1]);
                let (f, k, r, d) = (&feed[1..m + 1], &kill[1..m + 1], &rate[1..m + 1], &diff[1..m + 1]);
                let (ou, ov) = (&mut ou[1..m + 1], &mut ov[1..m + 1]);
                for i in 0..m {
                    let u = ucc[i];
                    let v = vcc[i];
                    let lu = 4.0 * (unc[i] + usc[i] + ucm[i] + ucp[i]) + (unm[i] + unp[i] + usm[i] + usp[i]) - 20.0 * u;
                    let w45 = a45[i] * 0.5;
                    let w135 = a135[i] * 0.5;
                    let lv = a0[i] * (vcm[i] + vcp[i])
                        + a90[i] * (vnc[i] + vsc[i])
                        + w45 * (vsp[i] + vnm[i])
                        + w135 * (vsm[i] + vnp[i])
                        - 2.0 * (a0[i] + a90[i] + w45 + w135) * v;
                    let uvv = u * v * v;
                    ou[i] = bound(u + d[i] * (DU / 6.0) * lu + r[i] * (f[i] * (1.0 - u) - uvv));
                    ov[i] = bound(v + lv + r[i] * (uvv - (f[i] + k[i]) * v));
                }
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

/// A Field argument checked for sampling: at least one sample, a usable extent, and
/// with `finite`, only finite values.
fn checked_field(f: &Arc<Field>, what: &str, finite: bool) -> Result<Arc<Field>> {
    check_field(f, finite).map_err(|m| Error::value(format!("reaction_diffusion: {what}: {m}")))?;
    Ok(f.clone())
}

/// A number-or-Field argument with its Field checked.
fn checked_scalar(s: Scalar, what: &str) -> Result<Scalar> {
    if let Scalar::Field { field, .. } = &s {
        checked_field(field, what, true)?;
    }
    Ok(s)
}

fn origin_of(v: &Value) -> Result<Origin> {
    Ok(match v {
        Value::None => Origin::Scatter,
        Value::Layer(l) => Origin::Field(Arc::new(Field::from_alpha(l))),
        Value::Field(f) => Origin::Field(checked_field(f, "grow_from", false)?),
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
        Value::Field(f) => Some(checked_field(f, "inside", true)?),
        v => {
            return Err(Error::type_(format!(
                "reaction_diffusion: inside expects a Layer or a Field, got {}",
                v.type_name()
            )));
        }
    })
}

/// A mask's value at a document point: its sample clamped to 0..1 inside its extent,
/// 0 outside (a smaller mask does not extend its edge across the canvas).
#[inline]
fn mask_at(f: &Field, x: f64, y: f64) -> f32 {
    let e = f.extent;
    if x < e.x || y < e.y || x > e.x + e.w || y > e.y + e.h {
        return 0.0;
    }
    let v = f.sample(x, y);
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

/// Everything the solver needs, in document units, independent of the output grid.
pub struct Setup {
    /// The rectangle the pattern grows over: the whole document, so a region render
    /// shows the same pattern as the full render.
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

/// Most cell updates (cells times steps) in one solve.
const MAX_UPDATES: usize = 50_000_000_000;
/// Most `grow_from` points.
const MAX_SEED_POINTS: usize = 1_000_000;

/// The solved chemical `v` on the solve grid.
fn solve(ctx: &OpCtx, s: &Setup, origin: &Origin, inside: Option<&Field>) -> Result<Field> {
    let ext = s.extent;
    // Wavelengths below the parameter's lower limit or past a few canvases are clamped
    // (a Field can hold anything), which also keeps the diffusion ratios finite.
    let s_hi = 4.0 * ext.w.max(ext.h).max(1e-6);
    let smin = s.scale.bounds().0.clamp(MIN_SCALE, s_hi.max(MIN_SCALE));
    // Solve cell: the smallest wavelength gets MIN_CELLS_PER_WAVE cells (or the base
    // count when the scale is constant), capped so the grid stays bounded.
    let per_wave = if s.scale.constant().is_some() { CELLS_PER_WAVE } else { MIN_CELLS_PER_WAVE };
    let mut cell = smin / per_wave;
    let side = (ext.w.max(ext.h) / cell).ceil();
    if side > MAX_SIDE as f64 {
        cell *= side / MAX_SIDE as f64;
    }
    let w = ((ext.w / cell).round() as usize).max(4);
    let h = ((ext.h / cell).round() as usize).max(4);
    let n = ctx.check_grid("solve grid", w, h, doodla_core::op::MAX_PIXELS)?;
    ctx.check_alloc("solve state", 2 * n, std::mem::size_of::<f32>(), doodla_core::op::MAX_BYTES)?;
    let (cx, cy) = (ext.w / w as f64, ext.h / h as f64);

    let pa = preset(s.a);
    let pb = preset(s.b);
    let mixes = s.mix.bounds().1 > 0.0;
    let fingerprint = s.a == "fingerprint" || (s.b == "fingerprint" && mixes);
    let stripes = s.a == "stripes" || (s.b == "stripes" && mixes);
    let aniso = s.flow.is_some() || s.angle.is_some() || fingerprint || stripes;
    let a = if aniso { s.anisotropy.clamp(0.0, 1.0) as f32 } else { 0.0 };
    let use_aniso = aniso && a > 1e-4;
    // Extra `v` diffusion along the stripe axis; cross-stripe diffusion stays 1.0
    // so stripe width does not depend on anisotropy.
    let extra_v = if use_aniso { ANISO_EXTRA_V * a } else { 0.0 };
    // Max discrete eigenvalue of `v`'s anisotropic stencil is (16/3 + 4 * extra_v),
    // vs `16/3` for isotropic `u`. Since `DV = DU / 2`, `v`'s stiffness relative to
    // `u` is `0.5 * (1 + 0.75 * extra_v)`.
    let stiff = (0.5 * (1.0 + 0.75 * extra_v)).max(1.0);

    let mut feed = vec![0.0f32; n];
    let mut kill = vec![0.0f32; n];
    let mut rate = vec![1.0f32; n];
    let mut diff = vec![1.0f32; n];
    let mut tensor = if use_aniso { Some(TensorV::new(w, h)) } else { None };
    let mut slowest = 1.0f32;
    for j in 0..h {
        let y = ext.y + (j as f64 + 0.5) * cy;
        for i in 0..w {
            let x = ext.x + (i as f64 + 0.5) * cx;
            let m = s.mix.at(x, y).clamp(0.0, 1.0) as f32;
            let k = j * w + i;
            // Field overrides stay inside the parameters' ranges, where the explicit
            // step is stable.
            feed[k] = match &s.feed {
                Some(f) => f.at(x, y).clamp(0.0, MAX_FEED) as f32,
                None => pa.feed + (pb.feed - pa.feed) * m,
            };
            kill[k] = match &s.kill {
                Some(f) => f.at(x, y).clamp(0.0, MAX_KILL) as f32,
                None => pa.kill + (pb.kill - pa.kill) * m,
            };
            // Wavelength scales with the square root of diffusion over reaction.
            let want = s.scale.at(x, y).clamp(smin, s_hi) / cell; // cells per wavelength wanted
            let d = ((want / CELLS_PER_WAVE).powi(2)) as f32;
            // Keep the explicit step stable: slow the local clock where diffusion is fast.
            let de = d * stiff;
            let r = if de * DU * DT > STABLE { STABLE / (de * DU * DT) } else { 1.0 };
            slowest = slowest.min(r);
            rate[k] = r * DT;
            diff[k] = d * r * DT;
            if let Some(t) = &mut tensor {
                let (dx, dy) = direction(s, x, y, fingerprint);
                let iso_v = DV * d * r * DT;
                t.set(k, weights(dx as f32, dy as f32, iso_v, iso_v * extra_v));
            }
        }
    }
    let keep = inside.map(|f| {
        let mut k = vec![0.0f32; n];
        for j in 0..h {
            let y = ext.y + (j as f64 + 0.5) * cy;
            for i in 0..w {
                let x = ext.x + (i as f64 + 0.5) * cx;
                k[j * w + i] = mask_at(f, x, y);
            }
        }
        k
    });

    let base = if s.steps > 0 { s.steps } else { pa.steps.max(if mixes { pb.steps } else { 0 }) };
    let base = if s.steps > 0 { base as f32 } else { base as f32 / DT / slowest.max(0.2) };
    let steps = (base * s.t.clamp(0.0, 1.0) as f32).round() as u32;
    ctx.check_count_f64("solver cell updates (grid cells x steps)", n as f64 * steps as f64, MAX_UPDATES)?;

    // Initial state: u = 1, v = 0, with v seeded where growth starts.
    let mut st = State { w, h, a: vec![0.0; 2 * n], b: vec![0.0; 2 * n] };
    let site = (CELLS_PER_WAVE * 0.5).round().max(2.0) as usize; // seed sites half a wave apart
    let seed_ix = s.seed.wrapping_mul(0x9e37_79b9_7f4a_7c15) ^ 0x5eed;
    let r_pts = 0.35 * smin;
    // Seed points stamped onto the solve grid (each touches only the cells near it).
    let stamped = match origin {
        Origin::Points(p) => {
            ctx.check_count("grow_from points", p.len(), MAX_SEED_POINTS)?;
            let mut on = vec![false; n];
            let r2 = r_pts * r_pts;
            for q in p {
                let i0 = ((q[0] - r_pts - ext.x) / cx - 0.5).ceil().max(0.0);
                let i1 = ((q[0] + r_pts - ext.x) / cx - 0.5).floor().min(w as f64 - 1.0);
                let j0 = ((q[1] - r_pts - ext.y) / cy - 0.5).ceil().max(0.0);
                let j1 = ((q[1] + r_pts - ext.y) / cy - 0.5).floor().min(h as f64 - 1.0);
                if !(i0 <= i1 && j0 <= j1) {
                    continue;
                }
                for j in j0 as usize..=j1 as usize {
                    let y = ext.y + (j as f64 + 0.5) * cy;
                    for i in i0 as usize..=i1 as usize {
                        let x = ext.x + (i as f64 + 0.5) * cx;
                        if (q[0] - x).powi(2) + (q[1] - y).powi(2) <= r2 {
                            on[j * w + i] = true;
                        }
                    }
                }
            }
            Some(on)
        }
        _ => None,
    };
    for j in 0..h {
        let y = ext.y + (j as f64 + 0.5) * cy;
        for i in 0..w {
            let x = ext.x + (i as f64 + 0.5) * cx;
            let on = match origin {
                Origin::Scatter => {
                    let (si, sj) = ((i / site) as i64, (j / site) as i64);
                    // Sample mix locally at the site center so transitions (e.g. spots -> maze)
                    // seed each region with its own density and blob size (no clump artifacts).
                    let site_i = ((si as usize) * site + site / 2).min(w - 1);
                    let site_j = ((sj as usize) * site + site / 2).min(h - 1);
                    let sx = ext.x + (site_i as f64 + 0.5) * cx;
                    let sy = ext.y + (site_j as f64 + 0.5) * cy;
                    let m = if mixes { s.mix.at(sx, sy).clamp(0.0, 1.0) as f32 } else { 0.0 };
                    let local_seeds = pa.seeds + (pb.seeds - pa.seeds) * m;
                    let local_blob = pa.blob + (pb.blob - pa.blob) * m;
                    unit_f32(hash2(seed_ix, si, sj)) < local_seeds && {
                        // A disc near the middle of the site, nudged at random.
                        let (fx, fy) = ((i % site) as f32 + 0.5, (j % site) as f32 + 0.5);
                        let c = site as f32 * 0.5;
                        let hs = hash2(seed_ix ^ 0x0ff5e7, si, sj);
                        let ox = c + (unit_f32(hs) - 0.5) * c * 0.7;
                        let oy = c + (unit_f32(hs.rotate_left(24)) - 0.5) * c * 0.7;
                        let (rx, ry) = (fx - ox, fy - oy);
                        if fingerprint && use_aniso {
                            // Subtle oval along the whorl tangent helps the spiral core settle cleanly.
                            let (dx, dy) = direction(s, x, y, true);
                            let (dx, dy) = (dx as f32, dy as f32);
                            let along = rx * dx + ry * dy;
                            let across = rx * dy - ry * dx;
                            let r = c * local_blob;
                            (along / (r * (1.0 + 0.35 * a))).powi(2) + (across / (r * (1.0 - 0.2 * a))).powi(2) <= 1.0
                        } else {
                            rx * rx + ry * ry <= (c * local_blob).powi(2)
                        }
                    }
                }
                Origin::Field(f) => mask_at(f, x, y) > 0.5,
                Origin::Points(_) => stamped.as_ref().is_some_and(|on| on[j * w + i]),
            };
            // Nothing starts outside the mask.
            let on = on && keep.as_ref().is_none_or(|k| k[j * w + i] > 0.0);
            let jitter = unit_f32(hash2(seed_ix ^ 0xa11ce, i as i64, j as i64)) - 0.5;
            let row = j * 2 * w;
            if on {
                let m = keep.as_ref().map_or(1.0, |k| k[j * w + i]);
                st.a[row + i] = 1.0 - (0.5 - 0.1 * jitter) * m;
                st.a[row + w + i] = (0.25 + 0.05 * jitter) * m;
            } else {
                st.a[row + i] = 1.0;
                st.a[row + w + i] = 0.0;
            }
        }
    }
    let feed = Coef::from(feed, w);
    let kill = Coef::from(kill, w);
    let rate = Coef::from(rate, w);
    let diff = Coef::from(diff, w);
    let vdiff = match tensor {
        None => match (feed.constant(), kill.constant(), rate.constant(), diff.constant()) {
            (Some(f0), Some(k0), Some(r0), Some(d0)) => VDiff::IsoUniform([f0, f0 + k0, r0, d0]),
            _ => VDiff::IsoVarying,
        },
        Some(t) => match (feed.constant(), kill.constant(), rate.constant(), diff.constant(), t.constant()) {
            (Some(f), Some(k), Some(r), Some(d), Some([va0, va90, va45, va135])) => VDiff::AnisoUniform {
                f,
                fk: f + k,
                r,
                du6: d * (DU / 6.0),
                va0,
                va90,
                vw45: va45 * 0.5,
                vw135: va135 * 0.5,
            },
            _ => VDiff::AnisoVarying(t),
        },
    };
    let cells = Cells {
        wrap: s.tile,
        clamp: s.feed.is_some() || s.kill.is_some(),
        feed,
        kill,
        rate,
        diff,
        vdiff,
        keep: keep.map(|k| Coef::from(k, w)),
    };
    st.run(&cells, steps);
    let mut out = Field::new(w, h, ext);
    for j in 0..h {
        out.data[j * w..(j + 1) * w].copy_from_slice(&st.a[j * 2 * w + w..(j + 1) * 2 * w]);
    }
    Ok(out)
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

#[inline]
fn bspline_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    let omt = 1.0 - t;
    [
        omt * omt * omt * (1.0 / 6.0),
        (3.0 * t3 - 6.0 * t2 + 4.0) * (1.0 / 6.0),
        (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0) * (1.0 / 6.0),
        t3 * (1.0 / 6.0),
    ]
}

/// How the solved chemical lands on the output grid.
struct Output<'a> {
    /// Pixels per document unit.
    density: f64,
    /// Where the edge falls, 0..1.
    threshold: f32,
    /// The chemical itself instead of a crisp mask.
    smooth: bool,
    /// Wrap the reconstruction around the solve rectangle.
    tile: bool,
    /// The mask the pattern stays inside, applied at full output resolution.
    inside: Option<&'a Field>,
}

/// Cubic B-spline taps and weights for `n` samples at document positions
/// `origin + (k + 0.5 - 1) * step` (one sample of padding before the first), on a
/// source of `src_n` samples spread over `[src_x, src_x + src_len]`.
fn taps(
    n: usize,
    origin: f64,
    step: f64,
    src_x: f64,
    src_len: f64,
    src_n: usize,
    wrap: bool,
) -> Vec<([usize; 4], [f32; 4])> {
    let max = src_n as isize - 1;
    let per = src_n as f64 / src_len;
    (0..n)
        .map(|k| {
            let x = origin + (k as f64 - 0.5) * step;
            let g = (x - src_x) * per - 0.5;
            let g0 = g.floor();
            let base = g0 as isize - 1;
            let ix = |o: isize| -> usize {
                let i = base + o;
                if wrap { i.rem_euclid(src_n as isize) as usize } else { i.clamp(0, max) as usize }
            };
            ([ix(0), ix(1), ix(2), ix(3)], bspline_weights((g - g0) as f32))
        })
        .collect()
}

/// Resamples the chemical onto `grid` (any rectangle of the document, at any density)
/// with a separable cubic B-spline and shapes it for output.
///
/// Every output value depends only on its document position and the solve, never on
/// the grid's rectangle, so a region of the document gets exactly the pixels of the
/// same area of a full render. When an output pixel spans more than a solve cell (a
/// wavelength near the pixel size), each pixel averages a few sub-pixel samples, so
/// fine patterns turn gray instead of aliasing.
fn finish(v: &Field, grid: &mut Field, o: &Output) {
    // Normalize by the low and high ends of the chemical's range, ignoring the few
    // brightest samples.
    let (lo, _) = v.min_max();
    let mut sorted: Vec<f32> = v.data.iter().copied().step_by((v.data.len() / 20000).max(1)).collect();
    sorted.sort_by(f32::total_cmp);
    let hi = sorted.get(((sorted.len() as f64) * 0.995) as usize).copied().unwrap_or(1.0);
    let inv_span = 1.0 / (hi - lo).max(1e-6);
    let (gw, gh) = (grid.width, grid.height);
    let (vw, vh) = (v.width, v.height);
    let ve = v.extent;
    let ge = grid.extent;
    // Sub-samples per output pixel along each axis.
    let cell = (ve.w / vw as f64).min(ve.h / vh as f64);
    let ss = ((1.0 / o.density) / cell).ceil().clamp(1.0, 8.0) as usize;
    let (sw, sh) = (gw * ss + 2, gh * ss + 2);
    let step = 1.0 / (o.density * ss as f64);
    let tx = taps(sw, ge.x, step, ve.x, ve.w, vw, o.tile);
    let ty = taps(sh, ge.y, step, ve.y, ve.h, vh, o.tile);
    // Horizontal pass over the solve rows the vertical taps read.
    let r0 = ty.iter().flat_map(|t| t.0).min().unwrap_or(0);
    let r1 = ty.iter().flat_map(|t| t.0).max().unwrap_or(0);
    let mut tmp = vec![0.0f32; (r1 - r0 + 1) * sw];
    doodla_core::par::rows_mut(&mut tmp, sw, |j, row| {
        let src = &v.data[(r0 + j) * vw..(r0 + j + 1) * vw];
        for (out, (idx, w)) in row.iter_mut().zip(&tx) {
            *out = w[0] * src[idx[0]] + w[1] * src[idx[1]] + w[2] * src[idx[2]] + w[3] * src[idx[3]];
        }
    });
    if ss == 1 && o.smooth && o.inside.is_none() {
        // The chemical itself, one sample per pixel: straight into the output.
        doodla_core::par::rows_mut(&mut grid.data, gw, |j, row| {
            let (idx, [w0, w1, w2, w3]) = ty[j + 1];
            let r = |k: usize| &tmp[(idx[k] - r0) * sw + 1..][..gw];
            let (a, b, c, d) = (r(0), r(1), r(2), r(3));
            for i in 0..gw {
                let val = w0 * a[i] + w1 * b[i] + w2 * c[i] + w3 * d[i];
                row[i] = ((val - lo) * inv_span).clamp(0.0, 1.0);
            }
        });
        return;
    }
    let mut smooth = vec![0.0f32; sw * sh];
    doodla_core::par::rows_mut(&mut smooth, sw, |j, row| {
        let (idx, [w0, w1, w2, w3]) = ty[j];
        let r = |k: usize| &tmp[(idx[k] - r0) * sw..][..sw];
        let (a, b, c, d) = (r(0), r(1), r(2), r(3));
        for i in 0..sw {
            let val = w0 * a[i] + w1 * b[i] + w2 * c[i] + w3 * d[i];
            row[i] = ((val - lo) * inv_span).clamp(0.0, 1.0);
        }
    });
    let threshold = o.threshold;
    if ss == 1 {
        // One sample per pixel: straight slices that vectorize.
        doodla_core::par::rows_mut(&mut grid.data, gw, |j, row| {
            let (rm, rc, rp) = (&smooth[j * sw..][..sw], &smooth[(j + 1) * sw..][..sw], &smooth[(j + 2) * sw..][..sw]);
            if o.smooth {
                row.copy_from_slice(&rc[1..gw + 1]);
            } else {
                let (l, c, r, n, s) = (&rc[..gw], &rc[1..gw + 1], &rc[2..gw + 2], &rm[1..gw + 1], &rp[1..gw + 1]);
                for i in 0..gw {
                    let gx = (r[i] - l[i]) * 0.5;
                    let gy = (s[i] - n[i]) * 0.5;
                    let g = (gx * gx + gy * gy).sqrt().max(1e-4);
                    row[i] = (0.5 + (c[i] - threshold) / g).clamp(0.0, 1.0);
                }
            }
            if let Some(m) = o.inside {
                let y = ge.y + (j as f64 + 0.5) * step;
                for (i, v) in row.iter_mut().enumerate() {
                    *v *= mask_at(m, ge.x + (i as f64 + 0.5) * step, y);
                }
            }
        });
        return;
    }
    let inv = 1.0 / (ss * ss) as f32;
    doodla_core::par::rows_mut(&mut grid.data, gw, |j, row| {
        for (i, px) in row.iter_mut().enumerate() {
            let mut acc = 0.0f32;
            for b in 0..ss {
                let r = 1 + j * ss + b;
                let (rm, rc, rp) =
                    (&smooth[(r - 1) * sw..][..sw], &smooth[r * sw..][..sw], &smooth[(r + 1) * sw..][..sw]);
                for a in 0..ss {
                    let c = 1 + i * ss + a;
                    let mut val = if o.smooth {
                        rc[c]
                    } else {
                        // A threshold whose edge is one sample wide: divide by the local slope.
                        let gx = (rc[c + 1] - rc[c - 1]) * 0.5;
                        let gy = (rp[c] - rm[c]) * 0.5;
                        let g = (gx * gx + gy * gy).sqrt().max(1e-4);
                        (0.5 + (rc[c] - threshold) / g).clamp(0.0, 1.0)
                    };
                    if let Some(m) = o.inside {
                        let x = ge.x + (c as f64 - 0.5) * step;
                        let y = ge.y + (r as f64 - 0.5) * step;
                        val *= mask_at(m, x, y);
                    }
                    acc += val;
                }
            }
            *px = acc * inv;
        }
    });
}

fn rd_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let flow = match p.get("flow") {
        Value::Object(o) => Some(Flow::from_object(o)?),
        Value::None => None,
        v => return Err(Error::type_(format!("reaction_diffusion: flow expects a Flow, got {}", v.type_name()))),
    };
    let mut a = static_name(p.s("pattern"));
    let b = if p.is_set("pattern2") { static_name(p.s("pattern2")) } else { a };
    let mut mix = checked_scalar(p.scalar("mix"), "mix")?;
    if mix.bounds().0 >= 1.0 {
        // All the way to pattern2 everywhere: grow it alone.
        a = b;
        mix = Scalar::Const(0.0);
    }
    // The pattern grows over the whole document; the output samples the part asked for.
    // A grid that does not lie within the document (like= a separate layer) grows its own.
    let (e, c) = (ctx.extent, ctx.canvas);
    let within =
        e.x >= c.x - 1e-9 && e.y >= c.y - 1e-9 && e.x + e.w <= c.x + c.w + 1e-9 && e.y + e.h <= c.y + c.h + 1e-9;
    let setup = Setup {
        extent: if within && c.w > 0.0 && c.h > 0.0 { c } else { e },
        a,
        b,
        mix,
        scale: checked_scalar(p.scalar("scale"), "scale")?,
        feed: p.is_set("feed").then(|| checked_scalar(p.scalar("feed"), "feed")).transpose()?,
        kill: p.is_set("kill").then(|| checked_scalar(p.scalar("kill"), "kill")).transpose()?,
        flow,
        angle: p.is_set("angle").then(|| p.angle("angle")),
        anisotropy: p.f("anisotropy"),
        t: p.f("progress"),
        steps: p.i("steps").max(0) as u32,
        tile: p.b("tile"),
        seed: p.seed("seed"),
    };
    let origin = origin_of(p.get("grow_from"))?;
    let inside = inside_of(p.get("inside"))?;
    let v = solve(ctx, &setup, &origin, inside.as_deref())?;
    let mut out = ctx.new_field();
    let o = Output {
        density: ctx.density,
        threshold: p.f("threshold") as f32,
        smooth: p.s("output") == "smooth",
        tile: setup.tile,
        inside: inside.as_deref(),
    };
    finish(&v, &mut out, &o);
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
            let (iso, extra) = (1.0, ANISO_EXTRA_V);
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
            let mut tensor = TensorV::new(w, h);
            for i in 0..n {
                tensor.set(i, weights(r(i, 2) * 0.6 + 0.2, 0.8, DV, DV * ANISO_EXTRA_V));
            }
            let cells = Cells {
                wrap,
                clamp: false,
                feed: Coef::from((0..n).map(|i| 0.03 + 0.01 * r(i, 1)).collect(), w),
                kill: Coef::from(vec![0.06; n], w),
                rate: Coef::from(vec![1.0; n], w),
                diff: Coef::from(vec![1.0; n], w),
                vdiff: VDiff::AnisoVarying(tensor),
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
