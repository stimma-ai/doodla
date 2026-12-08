//! Differential growth: a line that keeps lengthening while its parts push each other
//! away, so it buckles and folds into coral-like or brain-like ruffles.

use crate::colonize::canvas;
use crate::region::{Region, poly_bounds};
use crate::tree::{Line, lines_value};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, unit_f64};
use doodla_core::{Error, Result};
use std::f64::consts::TAU;

/// One curve.
#[derive(Clone)]
struct Curve {
    pts: Vec<[f64; 2]>,
    closed: bool,
}

/// Reusable per-step spatial grid and scratch buffers (zero per-step allocations).
struct Scratch {
    x0: f64,
    y0: f64,
    inv_cell: f64,
    nx: usize,
    ny: usize,
    start: Vec<u32>,
    fill: Vec<u32>,
    cell_of: Vec<u32>,
    /// Spatially sorted coordinates relative to `(x0, y0)`, stored contiguously as
    /// `f32` SoA so the branchless repulsion inner loop auto-vectorizes cleanly.
    sx: Vec<f32>,
    sy: Vec<f32>,
    /// Multi-curve buffers.
    flat: Vec<[f64; 2]>,
    owner: Vec<(u32, u32)>,
    starts: Vec<usize>,
    /// Output buffer: `(new_pos, crowd)` in one cache-line write stream.
    moved: Vec<([f64; 2], u32)>,
}

impl Scratch {
    fn new() -> Self {
        Scratch {
            x0: 0.0,
            y0: 0.0,
            inv_cell: 1.0,
            nx: 1,
            ny: 1,
            start: Vec::new(),
            fill: Vec::new(),
            cell_of: Vec::new(),
            sx: Vec::new(),
            sy: Vec::new(),
            flat: Vec::new(),
            owner: Vec::new(),
            starts: Vec::new(),
            moved: Vec::new(),
        }
    }

    fn build_grid(&mut self, pts: &[[f64; 2]], cell: f64) {
        let b = poly_bounds(pts);
        let (cell, nx, ny) = crate::region::grid_dims(b.w, b.h, cell, 4_000_000);
        let inv_cell = 1.0 / cell;
        let cells = nx * ny;
        self.x0 = b.x;
        self.y0 = b.y;
        self.inv_cell = inv_cell;
        self.nx = nx;
        self.ny = ny;

        self.start.clear();
        self.start.resize(cells + 1, 0);
        self.cell_of.clear();
        self.cell_of.reserve(pts.len());
        let (x0, y0) = (b.x, b.y);
        let (nx_m1, ny_m1) = (nx - 1, ny - 1);
        for q in pts {
            let i = (((q[0] - x0) * inv_cell).max(0.0) as usize).min(nx_m1);
            let j = (((q[1] - y0) * inv_cell).max(0.0) as usize).min(ny_m1);
            let c = j * nx + i;
            self.cell_of.push(c as u32);
            self.start[c + 1] += 1;
        }
        for k in 0..cells {
            self.start[k + 1] += self.start[k];
        }
        self.fill.clear();
        self.fill.extend_from_slice(&self.start);

        let n = pts.len();
        self.sx.resize(n, 0.0);
        self.sy.resize(n, 0.0);
        for (i, q) in pts.iter().enumerate() {
            let c = self.cell_of[i] as usize;
            let pos = self.fill[c] as usize;
            self.fill[c] = (pos + 1) as u32;
            self.sx[pos] = (q[0] - x0) as f32;
            self.sy[pos] = (q[1] - y0) as f32;
        }
    }
}

/// The op.
pub const DIFFERENTIAL_GROWTH: OpSpec = OpSpec {
    name: "differential_growth",
    family: "growth",
    kind: OpKind::Constructor,
    doc: "A line that grows longer while its parts push each other away, buckling and folding into coral or \
          brain-like ruffles. Starts from a shape or path (default a small circle in the middle) and can be kept \
          inside a region. Returns the grown lines, a list of (n, 3) arrays of x, y and width (closed shapes \
          repeat their first point).",
    params: &[
        ParamSpec::new("shape", ParamKind::Any, DefaultValue::None)
            .doc("Starting line: (n, 2) points, a Path, or a list of them. Default: a small circle in the middle."),
        ParamSpec::bool("closed", true).doc("Whether the starting line is a closed loop."),
        ParamSpec::new("inside", ParamKind::Any, DefaultValue::None)
            .doc("Keeps the growth inside a region (a Layer, a Field or a polygon). Default: the canvas."),
        ParamSpec::length("spacing", 0.0)
            .optional()
            .range(0.0, 1e6)
            .doc("Distance between folds. Default: 1/120 of the canvas's shorter side."),
        ParamSpec::int("steps", 600)
            .range(1.0, 20000.0)
            .sweep(50.0, 800.0)
            .doc("Growth steps at progress = 1; more fills more space."),
        ParamSpec::float("irregular", 0.5)
            .range(0.0, 1.0)
            .sweep(0.0, 1.0)
            .doc("How unevenly different parts grow: 0 an even ruffle, 1 lobes and fingers."),
        ParamSpec::length("width", 0.0).optional().range(0.0, 1e6).doc("Line width. Default: spacing / 3."),
        ParamSpec::float("progress", 1.0)
            .range(0.0, 1.0)
            .sweep(0.1, 1.0)
            .doc("Growth progress: 0 the starting line, 1 fully grown."),
        ParamSpec::int("max_points", 20000).range(100.0, 500000.0).doc("Stops adding points beyond this many."),
        ParamSpec::seed("seed"),
    ],
    run: dg_op,
};

fn dg_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = canvas(ctx, "differential_growth")?;
    let region = Region::from_value(p.get("inside"), "differential_growth: inside")?.unwrap_or(Region::Rect(e));
    let b = region.bounds();
    let spacing = if p.is_set("spacing") { p.f("spacing") } else { b.w.min(b.h) / 120.0 };
    if spacing <= 0.0 {
        return Err(Error::value("differential_growth: spacing must be positive"));
    }
    let closed = p.b("closed");
    let mut curves: Vec<Curve> = if p.is_set("shape") {
        let lines = crate::draw::parse_wlines(p.get("shape"), 0.0, "differential_growth: shape")?;
        lines
            .into_iter()
            .map(|l| Curve { pts: l.iter().map(|q| [q[0], q[1]]).collect(), closed })
            .filter(|c| c.pts.len() >= 2)
            .collect()
    } else {
        let c = [b.x + b.w * 0.5, b.y + b.h * 0.5];
        let r = b.w.min(b.h) * 0.06;
        let n = 24;
        vec![Curve {
            pts: (0..n)
                .map(|k| [c[0] + r * (TAU * k as f64 / n as f64).cos(), c[1] + r * (TAU * k as f64 / n as f64).sin()])
                .collect(),
            closed: true,
        }]
    };
    let max_points = p.i("max_points").max(10) as usize;
    for c in curves.iter_mut() {
        resample_curve(c, spacing)?;
    }
    let start_points: usize = curves.iter().map(|c| c.pts.len()).sum();
    if start_points > max_points {
        return Err(Error::value(format!(
            "differential_growth: the starting line needs {start_points} points at this spacing, more than \
             max_points ({max_points}); use a larger spacing or raise max_points"
        )));
    }
    let steps = ((p.i("steps") as f64) * p.f("progress").clamp(0.0, 1.0)).round() as usize;
    let seed = p.seed("seed");
    let irregular = p.f("irregular");
    let repel = spacing * 2.2;
    let split2 = (spacing * 1.4).powi(2);
    let inv_noise_scale = 1.0 / (spacing * 25.0);
    // Upper bound on `0.011 * rate` since `noise.value2` is in `[-1, 1]`.
    let max_roll = 0.011 * (1.0 + irregular * 1.5);
    let noise = doodla_core::noise::Noise::new(seed ^ 0xd1ff);
    let mut scratch = Scratch::new();

    let mut total: usize = start_points;
    for it in 0..steps {
        step(&curves, &region, spacing, repel, &mut scratch);
        let can_grow = total < max_points;
        let mut base = 0;
        for (ci, c) in curves.iter_mut().enumerate() {
            let n = c.pts.len();
            let moved = &scratch.moved[base..base + n];
            base += n;
            c.pts.clear();
            if !can_grow {
                c.pts.extend(moved.iter().map(|m| m.0));
                continue;
            }
            let m = if c.closed { n } else { n - 1 };
            c.pts.reserve(n + n / 8);
            let step_key = (it * 131 + ci) as i64;
            for i in 0..n {
                let (a, crowd) = moved[i];
                c.pts.push(a);
                if i >= m {
                    continue;
                }
                let z = moved[if i + 1 < n { i + 1 } else { 0 }].0;
                let len2 = (z[0] - a[0]).powi(2) + (z[1] - a[1]).powi(2);
                let split = len2 > split2
                    || (crowd < 11 && {
                        let roll = unit_f64(hash2(seed, step_key, i as i64));
                        roll < max_roll && {
                            let rate = 1.0
                                + irregular * 1.5 * noise.value2(a[0] * inv_noise_scale, a[1] * inv_noise_scale) as f64;
                            roll < 0.011 * rate.max(0.0)
                        }
                    });
                if split && total < max_points {
                    c.pts.push([(a[0] + z[0]) * 0.5, (a[1] + z[1]) * 0.5]);
                    total += 1;
                }
            }
        }
    }
    let width = if p.is_set("width") { p.f("width") } else { spacing / 3.0 };
    let lines: Vec<Line> = curves
        .iter()
        .map(|c| {
            let mut l: Line = c.pts.iter().map(|q| [q[0], q[1], width]).collect();
            if c.closed && !l.is_empty() {
                l.push(l[0]);
            }
            l
        })
        .collect();
    lines_value(&lines, "differential_growth")
}

/// Evaluates one point's smoothed + spring + branchless 4-wide SIMD repulsion step.
///
/// The grid loop sums over all points in the 3x3 cell neighborhood without branches
/// or index lookups (`(1 - d^2 / r^2).max(0)^2` vanishes smoothly for `d^2 >= r^2`,
/// and `dx = dy = 0` vanishes for self), then subtracts the known curve-adjacent
/// neighbors (`prev`, `next`) once after the loop.
#[inline]
fn move_point(
    q: [f64; 2],
    prev: Option<[f64; 2]>,
    next: Option<[f64; 2]>,
    region: &Region,
    spacing: f64,
    repel: f64,
    x0: f64,
    y0: f64,
    inv_cell: f64,
    nx: usize,
    ny: usize,
    start: &[u32],
    sx: &[f32],
    sy: &[f32],
) -> ([f64; 2], u32) {
    let mut fx = 0.0;
    let mut fy = 0.0;
    if let (Some(a), Some(z)) = (prev, next) {
        fx += ((a[0] + z[0]) * 0.5 - q[0]) * 0.35;
        fy += ((a[1] + z[1]) * 0.5 - q[1]) * 0.35;
    }
    for nb in [prev, next].into_iter().flatten() {
        let (dx, dy) = (nb[0] - q[0], nb[1] - q[1]);
        let d = (dx * dx + dy * dy).sqrt().max(1e-9);
        let pull = (d - spacing) / d * 0.1;
        fx += dx * pull;
        fy += dy * pull;
    }

    let nx_m1 = nx - 1;
    let ny_m1 = ny - 1;
    let i0 = (((q[0] - repel - x0) * inv_cell).floor().max(0.0) as usize).min(nx_m1);
    let j0 = (((q[1] - repel - y0) * inv_cell).floor().max(0.0) as usize).min(ny_m1);
    let i1 = (((q[0] + repel - x0) * inv_cell).floor().max(0.0) as usize).min(nx_m1);
    let j1 = (((q[1] + repel - y0) * inv_cell).floor().max(0.0) as usize).min(ny_m1);
    let qx = (q[0] - x0) as f32;
    let qy = (q[1] - y0) as f32;
    let inv_r2 = 1.0f32 / (repel * repel) as f32;

    // 4-wide float-domain lane accumulators match SSE2 register width with zero
    // bounds checks, zero branches, zero sqrt, and zero division.
    let mut fx4 = [0.0f32; 4];
    let mut fy4 = [0.0f32; 4];
    let mut cr4 = [0.0f32; 4];
    let mut rfx = 0.0f32;
    let mut rfy = 0.0f32;
    let mut cr_tail = 0.0f32;
    for j in j0..=j1 {
        let row = j * nx;
        let a = start[row + i0] as usize;
        let b = start[row + i1 + 1] as usize;
        if a == b {
            continue;
        }
        let xs = &sx[a..b];
        let ys = &sy[a..b];
        let xchunks = xs.chunks_exact(4);
        let ychunks = ys.chunks_exact(4);
        let xrem = xchunks.remainder();
        let yrem = ychunks.remainder();
        for (xc, yc) in xchunks.zip(ychunks) {
            for lane in 0..4 {
                let dx = qx - xc[lane];
                let dy = qy - yc[lane];
                let u = 1.0 - (dx * dx + dy * dy) * inv_r2;
                cr4[lane] += if u > 0.0 { 1.0 } else { 0.0 };
                let t = u.max(0.0);
                let w = t * t;
                fx4[lane] += dx * w;
                fy4[lane] += dy * w;
            }
        }
        for (&ox, &oy) in xrem.iter().zip(yrem.iter()) {
            let dx = qx - ox;
            let dy = qy - oy;
            let u = 1.0 - (dx * dx + dy * dy) * inv_r2;
            cr_tail += if u > 0.0 { 1.0 } else { 0.0 };
            let t = u.max(0.0);
            let w = t * t;
            rfx += dx * w;
            rfy += dy * w;
        }
    }
    rfx += (fx4[0] + fx4[1]) + (fx4[2] + fx4[3]);
    rfy += (fy4[0] + fy4[1]) + (fy4[2] + fy4[3]);
    let cr_sum = cr_tail + (cr4[0] + cr4[1]) + (cr4[2] + cr4[3]);
    let mut crowd = (cr_sum as u32).saturating_sub(1);
    // Remove the one or two curve-adjacent neighbors that were included in the grid pass.
    for nb in [prev, next].into_iter().flatten() {
        let dx = qx - (nb[0] - x0) as f32;
        let dy = qy - (nb[1] - y0) as f32;
        let u = 1.0 - (dx * dx + dy * dy) * inv_r2;
        if u > 0.0 {
            crowd = crowd.saturating_sub(1);
            let w = u * u;
            rfx -= dx * w;
            rfy -= dy * w;
        }
    }
    // Scale matched to the linear repulsion stiffness at typical fold distance.
    let repel_scale = 0.9 * spacing / repel;
    fx += rfx as f64 * repel_scale;
    fy += rfy as f64 * repel_scale;

    let m2 = fx * fx + fy * fy;
    let cap = spacing * 0.5;
    if m2 > cap * cap {
        let s = cap / m2.sqrt();
        fx *= s;
        fy *= s;
    }
    let to = [q[0] + fx, q[1] + fy];
    (if region.contains(to[0], to[1]) { to } else { q }, crowd)
}

/// Evaluates one movement step for every point into `scratch.moved`: pulled toward its
/// neighbors' middle, pushed away from every other nearby point, and kept inside the region.
fn step(curves: &[Curve], region: &Region, spacing: f64, repel: f64, scratch: &mut Scratch) {
    // Cell size = repel guarantees at most 3 grid rows per point and long contiguous slices.
    let cell = repel;
    const CHUNK: usize = 128;
    if curves.len() == 1 {
        let closed = curves[0].closed;
        let pts = &curves[0].pts;
        let n = pts.len();
        scratch.build_grid(pts, cell);
        scratch.moved.resize(n, ([0.0, 0.0], 0));
        let (x0, y0, inv_cell, nx, ny) = (scratch.x0, scratch.y0, scratch.inv_cell, scratch.nx, scratch.ny);
        let start = &scratch.start;
        let sx = &scratch.sx;
        let sy = &scratch.sy;
        let eval = |i: usize| {
            let prev = if i > 0 {
                Some(pts[i - 1])
            } else if closed {
                Some(pts[n - 1])
            } else {
                None
            };
            let next = if i + 1 < n {
                Some(pts[i + 1])
            } else if closed {
                Some(pts[0])
            } else {
                None
            };
            move_point(pts[i], prev, next, region, spacing, repel, x0, y0, inv_cell, nx, ny, start, sx, sy)
        };
        if n < 512 {
            for i in 0..n {
                scratch.moved[i] = eval(i);
            }
        } else {
            doodla_core::par::chunks_mut(&mut scratch.moved[..n], CHUNK, |ci, out| {
                let base = ci * CHUNK;
                for (off, slot) in out.iter_mut().enumerate() {
                    *slot = eval(base + off);
                }
            });
        }
        return;
    }

    // Multi-curve path.
    scratch.flat.clear();
    scratch.owner.clear();
    scratch.starts.clear();
    for (ci, c) in curves.iter().enumerate() {
        scratch.starts.push(scratch.flat.len());
        scratch.flat.extend_from_slice(&c.pts);
        for i in 0..c.pts.len() {
            scratch.owner.push((ci as u32, i as u32));
        }
    }
    let n_total = scratch.flat.len();
    let flat_copy = std::mem::take(&mut scratch.flat);
    scratch.build_grid(&flat_copy, cell);
    scratch.flat = flat_copy;
    scratch.moved.resize(n_total, ([0.0, 0.0], 0));

    let owner = &scratch.owner;
    let (x0, y0, inv_cell, nx, ny) = (scratch.x0, scratch.y0, scratch.inv_cell, scratch.nx, scratch.ny);
    let start = &scratch.start;
    let sx = &scratch.sx;
    let sy = &scratch.sy;
    let eval = |k: usize| {
        let (ci, i) = owner[k];
        let c = &curves[ci as usize];
        let n = c.pts.len();
        let iu = i as usize;
        let prev = if iu > 0 {
            Some(c.pts[iu - 1])
        } else if c.closed {
            Some(c.pts[n - 1])
        } else {
            None
        };
        let next = if iu + 1 < n {
            Some(c.pts[iu + 1])
        } else if c.closed {
            Some(c.pts[0])
        } else {
            None
        };
        move_point(c.pts[iu], prev, next, region, spacing, repel, x0, y0, inv_cell, nx, ny, start, sx, sy)
    };

    if n_total < 512 {
        for k in 0..n_total {
            scratch.moved[k] = eval(k);
        }
    } else {
        doodla_core::par::chunks_mut(&mut scratch.moved[..n_total], CHUNK, |ci, out| {
            let base = ci * CHUNK;
            for (off, slot) in out.iter_mut().enumerate() {
                *slot = eval(base + off);
            }
        });
    }
}

/// Resamples a curve so points are about `spacing` apart.
fn resample_curve(c: &mut Curve, spacing: f64) -> Result<()> {
    let pts = crate::vine::resample(&c.pts, spacing, c.closed, "differential_growth")?;
    let mut out: Vec<[f64; 2]> = pts.into_iter().map(|(q, _)| q).collect();
    if c.closed && out.len() > 2 {
        let (a, z) = (out[0], out[out.len() - 1]);
        if (a[0] - z[0]).powi(2) + (a[1] - z[1]).powi(2) < (spacing * 0.5).powi(2) {
            out.pop();
        }
    }
    if out.len() >= 2 {
        c.pts = out;
    }
    Ok(())
}
