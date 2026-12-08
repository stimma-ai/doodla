//! Field math: arithmetic, shaping curves, filtering, warping, and color ramps.
//!
//! Each op takes a field first and returns a new field on the same grid. A second
//! field is resampled onto the first one's grid by document position, so fields of any
//! resolution combine. In Python these are also methods (`f.remap(...)`) and
//! operators (`a + b`, `a * 0.5`).

use crate::flow::Flow;
use crate::util::{fast_floor_i32, field_value, on_grid, parse_line, smoothstep};
use doodla_core::blur::{Edge, gaussian_field};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Scalar, Value, to_color};
use doodla_core::{Color, Error, Field, Layer, Rect, Result};
use std::sync::Arc;

fn field_in(p: &Params) -> Result<Arc<Field>> {
    p.field("field").cloned().ok_or_else(|| Error::type_("pass field=<Field>"))
}

/// Applies `f(value)` to every sample.
fn map(src: &Field, f: impl Fn(f32) -> f32 + Sync + Send) -> Field {
    let mut out = Field::new(src.width, src.height, src.extent);
    let w = src.width;
    doodla_core::par::rows_zip_mut(&mut out.data, w, &src.data, w, |_, o, s| {
        for (o, &s) in o.iter_mut().zip(s) {
            *o = f(s);
        }
    });
    out
}

/// A scalar argument on the grid of `like`: constant, or a field resampled.
enum Operand<'a> {
    Const(f32),
    Grid(std::borrow::Cow<'a, Field>),
}

impl Operand<'_> {
    #[inline]
    fn at(&self, i: usize) -> f32 {
        match self {
            Operand::Const(v) => *v,
            Operand::Grid(f) => f.data[i],
        }
    }
}

fn operand<'a>(s: &'a Scalar, like: &Field) -> Operand<'a> {
    match s {
        Scalar::Const(v) => Operand::Const(*v as f32),
        Scalar::Field { field, scale } => {
            let g = on_grid(field, like);
            if *scale == 1.0 {
                Operand::Grid(g)
            } else {
                let mut g = g.into_owned();
                g.data.iter_mut().for_each(|v| *v *= *scale as f32);
                Operand::Grid(std::borrow::Cow::Owned(g))
            }
        }
    }
}

/// Combines two operands sample by sample.
fn zip(src: &Field, b: &Operand, f: impl Fn(f32, f32) -> f32 + Sync + Send) -> Field {
    let mut out = Field::new(src.width, src.height, src.extent);
    let w = src.width;
    doodla_core::par::rows_mut(&mut out.data, w, |y, o| {
        let base = y * w;
        for (x, o) in o.iter_mut().enumerate() {
            *o = f(src.data[base + x], b.at(base + x));
        }
    });
    out
}

const FIELD: ParamSpec = ParamSpec::field("field").required().doc("The input field.");

/// Combine two fields.
pub const COMBINE: OpSpec = OpSpec {
    name: "field_combine",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Combines a field with a number or another field, sample by sample: add, subtract, multiply, divide, min, max, pow, screen, overlay, difference or average. Python operators (+ - * / **) use this. pow raises negative values to whole powers as usual and keeps their sign for fractional ones; like divide by zero, a result that would be infinite is 0.",
    params: &[
        FIELD,
        ParamSpec::scalar("other", 0.0).doc("A number or a Field."),
        ParamSpec::choice(
            "mode",
            &[
                "add",
                "subtract",
                "multiply",
                "divide",
                "min",
                "max",
                "pow",
                "screen",
                "overlay",
                "difference",
                "average",
            ],
            "add",
        )
        .doc("How to combine."),
    ],
    run: combine_op,
};

fn combine_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let a = field_in(p)?;
    let s = p.scalar("other");
    let b = operand(&s, &a);
    let out = match p.s("mode") {
        "subtract" => zip(&a, &b, |x, y| x - y),
        "multiply" => zip(&a, &b, |x, y| x * y),
        "divide" => zip(&a, &b, |x, y| if y.abs() > 1e-12 { x / y } else { 0.0 }),
        "min" => zip(&a, &b, f32::min),
        "max" => zip(&a, &b, f32::max),
        "pow" => zip(&a, &b, power),
        "screen" => zip(&a, &b, |x, y| 1.0 - (1.0 - x) * (1.0 - y)),
        "overlay" => zip(&a, &b, |x, y| if x < 0.5 { 2.0 * x * y } else { 1.0 - 2.0 * (1.0 - x) * (1.0 - y) }),
        "difference" => zip(&a, &b, |x, y| (x - y).abs()),
        "average" => zip(&a, &b, |x, y| 0.5 * (x + y)),
        _ => zip(&a, &b, |x, y| x + y),
    };
    Ok(field_value(out))
}

/// `x` to the power `y`: whole powers of negative numbers as usual, fractional powers of
/// them with the sign kept (an odd extension); 0 where the result would not be finite.
#[inline]
fn power(x: f32, y: f32) -> f32 {
    let r = if y.fract() == 0.0 && y.abs() < 1.0e6 {
        x.powi(y as i32)
    } else if x < 0.0 {
        -(-x).powf(y)
    } else {
        x.powf(y)
    };
    if r.is_finite() { r } else { 0.0 }
}

/// Mix.
pub const MIX: OpSpec = OpSpec {
    name: "field_mix",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Blends from field (mix=0) to other (mix=1). mix may be a Field, which makes one field show through another.",
    params: &[
        FIELD,
        ParamSpec::scalar("other", 0.0).doc("A number or a Field."),
        ParamSpec::scalar("mix", 0.5).sweep(0.0, 1.0).doc("Blend amount, 0..1, a number or a Field."),
    ],
    run: mix_op,
};

fn mix_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let a = field_in(p)?;
    let (so, st) = (p.scalar("other"), p.scalar("mix"));
    let (b, t) = (operand(&so, &a), operand(&st, &a));
    let mut out = Field::new(a.width, a.height, a.extent);
    let w = a.width;
    doodla_core::par::rows_mut(&mut out.data, w, |y, o| {
        for (x, o) in o.iter_mut().enumerate() {
            let i = y * w + x;
            *o = a.data[i] + (b.at(i) - a.data[i]) * t.at(i);
        }
    });
    Ok(field_value(out))
}

/// Clamp.
pub const CLAMP: OpSpec = OpSpec {
    name: "field_clamp",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Limits values to lo..hi.",
    params: &[
        FIELD,
        ParamSpec::float("lo", 0.0).doc("Lowest value."),
        ParamSpec::float("hi", 1.0).doc("Highest value."),
    ],
    run: |_, p| {
        let a = field_in(p)?;
        let (lo, hi) = (p.f("lo") as f32, p.f("hi") as f32);
        Ok(field_value(map(&a, move |v| v.clamp(lo.min(hi), hi.max(lo)))))
    },
};

/// Remap.
pub const REMAP: OpSpec = OpSpec {
    name: "field_remap",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Maps values from one range to another, linearly: from_lo..from_hi becomes lo..hi. The source range defaults to the field's own min..max.",
    params: &[
        FIELD,
        ParamSpec::float("lo", 0.0).doc("Value the bottom of the source range maps to."),
        ParamSpec::float("hi", 1.0).doc("Value the top of the source range maps to."),
        ParamSpec::float("from_lo", 0.0).optional().doc("Bottom of the source range; default the field's minimum."),
        ParamSpec::float("from_hi", 1.0).optional().doc("Top of the source range; default the field's maximum."),
        ParamSpec::bool("clamp", false).doc("Hold values outside the source range at lo and hi."),
    ],
    run: remap_op,
};

fn remap_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let a = field_in(p)?;
    let (mn, mx) = a.min_max();
    let fl = if p.is_set("from_lo") { p.f("from_lo") as f32 } else { mn };
    let fh = if p.is_set("from_hi") { p.f("from_hi") as f32 } else { mx };
    let (lo, hi, clamp) = (p.f("lo") as f32, p.f("hi") as f32, p.b("clamp"));
    let span = if (fh - fl).abs() > 1e-20 { fh - fl } else { 1.0 };
    Ok(field_value(map(&a, move |v| {
        let mut t = (v - fl) / span;
        if clamp {
            t = t.clamp(0.0, 1.0);
        }
        lo + (hi - lo) * t
    })))
}

/// Normalize.
pub const NORMALIZE: OpSpec = OpSpec {
    name: "field_normalize",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Stretches the field so its lowest value becomes 0 and its highest 1.",
    params: &[FIELD],
    run: |_, p| {
        let a = field_in(p)?;
        let (lo, hi) = a.min_max();
        let span = if hi - lo > 1e-20 { hi - lo } else { 1.0 };
        Ok(field_value(map(&a, move |v| (v - lo) / span)))
    },
};

/// Levels.
pub const LEVELS: OpSpec = OpSpec {
    name: "field_levels",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Levels, as in a photo editor: values at or below black become 0, at or above white become 1, and gamma bends the middle (above 1 brightens).",
    params: &[
        FIELD,
        ParamSpec::float("black", 0.0).sweep(0.0, 0.5).doc("Input value that becomes 0."),
        ParamSpec::float("white", 1.0).sweep(0.5, 1.0).doc("Input value that becomes 1."),
        ParamSpec::float("gamma", 1.0)
            .range(0.01, 100.0)
            .sweep(0.3, 3.0)
            .doc("Midtone bend; 1 is straight, above 1 brightens."),
    ],
    run: |_, p| {
        let a = field_in(p)?;
        let (b, w, g) = (p.f("black") as f32, p.f("white") as f32, p.f("gamma") as f32);
        let span = if (w - b).abs() > 1e-20 { w - b } else { 1e-20 };
        Ok(field_value(map(&a, move |v| ((v - b) / span).clamp(0.0, 1.0).powf(1.0 / g))))
    },
};

/// Curve.
pub const CURVE: OpSpec = OpSpec {
    name: "field_curve",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Reshapes values through a smooth curve that passes through the given (input, output) points, like a curves adjustment. The curve never overshoots between points.",
    params: &[
        FIELD,
        ParamSpec::new("points", ParamKind::Points, DefaultValue::Required).doc(
            "(input, output) pairs, e.g. [(0, 0), (0.5, 0.8), (1, 1)]. Inputs outside the points hold the end values.",
        ),
    ],
    run: curve_op,
};

/// A monotone cubic through points sorted by x (Fritsch-Carlson), as a lookup table.
pub struct Curve {
    x0: f32,
    x1: f32,
    lut: Vec<f32>,
}

impl Curve {
    /// Builds the curve. Needs at least one point.
    pub fn new(mut pts: Vec<[f64; 2]>) -> Result<Curve> {
        if pts.is_empty() {
            return Err(Error::value("a curve needs at least one point"));
        }
        pts.sort_by(|a, b| a[0].total_cmp(&b[0]));
        pts.dedup_by(|a, b| (a[0] - b[0]).abs() < 1e-12);
        let n = pts.len();
        let (x0, x1) = (pts[0][0], pts[n - 1][0]);
        if n == 1 {
            return Ok(Curve { x0: x0 as f32, x1: x0 as f32, lut: vec![pts[0][1] as f32; 2] });
        }
        let d: Vec<f64> = (0..n - 1).map(|i| (pts[i + 1][1] - pts[i][1]) / (pts[i + 1][0] - pts[i][0])).collect();
        let mut m = vec![0.0; n];
        m[0] = d[0];
        m[n - 1] = d[n - 2];
        for i in 1..n - 1 {
            m[i] = if d[i - 1] * d[i] <= 0.0 { 0.0 } else { (d[i - 1] + d[i]) / 2.0 };
        }
        for i in 0..n - 1 {
            if d[i] == 0.0 {
                m[i] = 0.0;
                m[i + 1] = 0.0;
                continue;
            }
            let (a, b) = (m[i] / d[i], m[i + 1] / d[i]);
            let s = a * a + b * b;
            if s > 9.0 {
                let t = 3.0 / s.sqrt();
                m[i] = t * a * d[i];
                m[i + 1] = t * b * d[i];
            }
        }
        const N: usize = 4096;
        let mut lut = Vec::with_capacity(N);
        let mut k = 0;
        for s in 0..N {
            let x = x0 + (x1 - x0) * s as f64 / (N - 1) as f64;
            while k < n - 2 && x > pts[k + 1][0] {
                k += 1;
            }
            let hgt = pts[k + 1][0] - pts[k][0];
            let t = ((x - pts[k][0]) / hgt).clamp(0.0, 1.0);
            let (t2, t3) = (t * t, t * t * t);
            let v = (2.0 * t3 - 3.0 * t2 + 1.0) * pts[k][1]
                + (t3 - 2.0 * t2 + t) * hgt * m[k]
                + (-2.0 * t3 + 3.0 * t2) * pts[k + 1][1]
                + (t3 - t2) * hgt * m[k + 1];
            lut.push(v as f32);
        }
        Ok(Curve { x0: x0 as f32, x1: x1 as f32, lut })
    }

    /// The curve's value at `x`.
    #[inline]
    pub fn at(&self, x: f32) -> f32 {
        let n = self.lut.len() - 1;
        if !(self.x1 > self.x0) {
            return self.lut[0];
        }
        let t = ((x - self.x0) / (self.x1 - self.x0)).clamp(0.0, 1.0) * n as f32;
        let i = (t as usize).min(n - 1);
        let f = t - i as f32;
        self.lut[i] + (self.lut[i + 1] - self.lut[i]) * f
    }
}

fn curve_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let a = field_in(p)?;
    let pts = parse_line(p.get("points"), "field_curve: points")?;
    let c = Curve::new(pts)?;
    Ok(field_value(map(&a, |v| c.at(v))))
}

/// Smoothstep.
pub const SMOOTHSTEP: OpSpec = OpSpec {
    name: "field_smoothstep",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "0 below lo, 1 above hi, an S-curve between: a soft threshold.",
    params: &[
        FIELD,
        ParamSpec::float("lo", 0.4).sweep(0.0, 1.0).doc("Where the rise starts."),
        ParamSpec::float("hi", 0.6).sweep(0.0, 1.0).doc("Where the rise ends."),
    ],
    run: |_, p| {
        let a = field_in(p)?;
        let (lo, hi) = (p.f("lo") as f32, p.f("hi") as f32);
        Ok(field_value(map(&a, move |v| smoothstep(lo, hi, v))))
    },
};

/// Threshold.
pub const THRESHOLD: OpSpec = OpSpec {
    name: "field_threshold",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "1 where the field is above level, 0 below; softness widens the edge (in field values) for smooth, antialiased masks.",
    params: &[
        FIELD,
        ParamSpec::scalar("level", 0.5).sweep(0.2, 0.8).doc("The cut, a number or a Field."),
        ParamSpec::float("softness", 0.0)
            .range(0.0, 1e9)
            .sweep(0.0, 0.2)
            .doc("Width of the soft edge, in field values."),
    ],
    run: |_, p| {
        let a = field_in(p)?;
        let s = p.scalar("level");
        let lv = operand(&s, &a);
        let soft = (p.f("softness") as f32).max(1e-6);
        Ok(field_value(zip(&a, &lv, move |v, l| ((v - l) / soft + 0.5).clamp(0.0, 1.0))))
    },
};

/// Invert.
pub const INVERT: OpSpec = OpSpec {
    name: "field_invert",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "1 minus the field: swaps high and low.",
    params: &[FIELD],
    run: |_, p| {
        let a = field_in(p)?;
        Ok(field_value(map(&a, |v| 1.0 - v)))
    },
};

/// Blur.
pub const BLUR: OpSpec = OpSpec {
    name: "field_blur",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Gaussian blur of a field. The radius is the standard deviation in document units.",
    params: &[
        FIELD,
        ParamSpec::length("radius", 4.0).range(0.0, 1e9).sweep(0.0, 30.0).doc("Blur radius in document units."),
        ParamSpec::choice("edges", &Edge::NAMES, "extend")
            .doc("Beyond the edge: transparent (zero), extend, or wrap (for tiles)."),
    ],
    run: blur_op,
};

fn blur_field(a: &Field, radius: f64, edge: Edge) -> Field {
    let mut f = a.clone();
    let (sx, sy) = ((radius * a.density_x()) as f32, (radius * a.density_y()) as f32);
    gaussian_field(&mut f, sx, sy, edge);
    f
}

fn blur_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let a = field_in(p)?;
    let edge = Edge::from_name(p.s("edges")).unwrap_or(Edge::Extend);
    Ok(field_value(blur_field(&a, p.f("radius"), edge)))
}

/// Sharpen.
pub const SHARPEN: OpSpec = OpSpec {
    name: "field_sharpen",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Unsharp mask: pushes each value away from its blurred surroundings, crisping edges and detail.",
    params: &[
        FIELD,
        ParamSpec::length("radius", 2.0)
            .range(0.0, 1e9)
            .sweep(0.5, 10.0)
            .doc("Size of the detail to sharpen, in document units."),
        ParamSpec::float("strength", 1.0).range(0.0, 100.0).sweep(0.0, 3.0).doc("Strength; 1 doubles the detail."),
    ],
    run: |_, p| {
        let a = field_in(p)?;
        let b = blur_field(&a, p.f("radius"), Edge::Extend);
        let k = p.f("strength") as f32;
        let bo = Operand::Grid(std::borrow::Cow::Owned(b));
        Ok(field_value(zip(&a, &bo, move |v, s| v + (v - s) * k)))
    },
};

/// Warp.
pub const WARP: OpSpec = OpSpec {
    name: "field_warp",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Pushes a field along a Flow: each point takes the value from distance upstream. With curl_flow this swirls; with a field's gradient it bulges.",
    params: &[
        FIELD,
        ParamSpec::new("flow", ParamKind::Object, DefaultValue::Required).doc("The Flow that moves things."),
        ParamSpec::scalar("distance", 10.0)
            .sweep(0.0, 60.0)
            .doc("How far to push, in document units per unit of flow; a number or a Field."),
        ParamSpec::int("steps", 4).range(1.0, 64.0).doc("Integration steps; more follow curved flow more faithfully."),
    ],
    run: warp_op,
};

fn warp_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let a = field_in(p)?;
    let Value::Object(o) = p.get("flow") else { return Err(Error::type_("field_warp: flow must be a Flow")) };
    let flow = Flow::from_object(o)?;
    let sampler = crate::flow::FlowSampler::new(&flow);
    let ds = p.scalar("distance");
    let dist = operand(&ds, &a);
    let steps = p.i("steps").max(1) as usize;
    let inv_steps = 1.0f32 / steps as f32;
    let mut out = Field::new(a.width, a.height, a.extent);
    let (w, h) = (a.width, a.height);
    let ext = a.extent;
    let (ex, ey) = (ext.x as f32, ext.y as f32);
    let (dx_px, dy_px) = ((ext.w / w as f64) as f32, (ext.h / h as f64) as f32);
    let (kx, ky) = ((w as f64 / ext.w) as f32, (h as f64 / ext.h) as f32);
    let (fkx, fky) = (sampler.kx_f32, sampler.ky_f32);
    let (fex, fey) = (sampler.ex_f32, sampler.ey_f32);
    let same_grid = flow.x.width == w && flow.x.height == h && flow.x.extent == ext;
    let a_to_f_x = dx_px * fkx;
    let a_to_f_y = dy_px * fky;
    let a_to_f_ox = (ex - fex) * fkx + 0.5 * a_to_f_x - 0.5;
    let a_to_f_oy = (ey - fey) * fky + 0.5 * a_to_f_y - 0.5;
    let f_to_a_x = kx / fkx;
    let f_to_a_y = ky / fky;
    let f_to_a_ox = (fex - ex) * kx + 0.5 * f_to_a_x - 0.5;
    let f_to_a_oy = (fey - ey) * ky + 0.5 * f_to_a_y - 0.5;
    let max_x_i32 = (w as i32 - 1).max(0);
    let max_y_i32 = (h as i32 - 1).max(0);
    let max_x_u32 = max_x_i32 as u32;
    let max_y_u32 = max_y_i32 as u32;
    let src = &a.data;
    doodla_core::par::rows_mut(&mut out.data, w, |y, row| {
        let base = y * w;
        let fy0 = if same_grid { y as f32 } else { a_to_f_oy + y as f32 * a_to_f_y };
        for (x, o) in row.iter_mut().enumerate() {
            let mut fx = if same_grid { x as f32 } else { a_to_f_ox + x as f32 * a_to_f_x };
            let mut fy = fy0;
            let h_step = dist.at(base + x) * inv_steps;
            let hx = h_step * fkx;
            let hy = h_step * fky;
            let half_hx = hx * 0.5;
            let half_hy = hy * 0.5;
            // Trace upstream with midpoint steps in flow grid coordinates.
            for _ in 0..steps {
                let (vx, vy) = sampler.at_grid_f32(fx, fy);
                let (mx, my) = sampler.at_grid_f32(fx - vx * half_hx, fy - vy * half_hy);
                fx -= mx * hx;
                fy -= my * hy;
            }
            let (gx, gy) = if same_grid { (fx, fy) } else { (fx * f_to_a_x + f_to_a_ox, fy * f_to_a_y + f_to_a_oy) };
            let i = fast_floor_i32(gx);
            let j = fast_floor_i32(gy);
            let tx = gx - i as f32;
            let ty = gy - j as f32;
            if (i as u32) < max_x_u32 && (j as u32) < max_y_u32 {
                let r0 = j as usize * w + i as usize;
                let r1 = r0 + w;
                let s0 = &src[r0..r0 + 2];
                let s1 = &src[r1..r1 + 2];
                let va = s0[0] + (s0[1] - s0[0]) * tx;
                let vb = s1[0] + (s1[1] - s1[0]) * tx;
                *o = va + (vb - va) * ty;
            } else {
                let i0 = i.clamp(0, max_x_i32) as usize;
                let i1 = (i + 1).clamp(0, max_x_i32) as usize;
                let j0 = j.clamp(0, max_y_i32) as usize;
                let j1 = (j + 1).clamp(0, max_y_i32) as usize;
                let r0 = j0 * w;
                let r1 = j1 * w;
                let va = src[r0 + i0] + (src[r0 + i1] - src[r0 + i0]) * tx;
                let vb = src[r1 + i0] + (src[r1 + i1] - src[r1 + i0]) * tx;
                *o = va + (vb - va) * ty;
            }
        }
    });
    Ok(field_value(out))
}

/// Slope.
pub const SLOPE: OpSpec = OpSpec {
    name: "field_slope",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "How steep the field is at each point: the length of its gradient, in value per document unit times scale. Bright on edges and slopes, dark on flats.",
    params: &[
        FIELD,
        ParamSpec::float("scale", 1.0).range(0.0, 1e9).doc("Multiplier, for bringing small slopes into 0..1."),
    ],
    run: |_, p| {
        let a = field_in(p)?;
        let k = p.f("scale") as f32;
        let (mut gx, gy) = crate::flow::gradient(&a);
        let w = gx.width;
        doodla_core::par::rows_zip_mut(&mut gx.data, w, &gy.data, w, |_, xs, ys| {
            for (x, &y) in xs.iter_mut().zip(ys) {
                *x = (*x * *x + y * y).sqrt() * k;
            }
        });
        Ok(field_value(gx))
    },
};

/// Seamless.
pub const SEAMLESS: OpSpec = OpSpec {
    name: "field_seamless",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Makes any field repeat seamlessly by cross-fading each edge with the opposite one. Prefer tile=True on generators when they offer it; use this for everything else.",
    params: &[
        FIELD,
        ParamSpec::float("overlap", 0.25)
            .range(0.01, 0.5)
            .sweep(0.05, 0.5)
            .doc("Width of the cross-fade at each edge, as a fraction of the size."),
    ],
    run: seamless_op,
};

fn seamless_op(_ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let a = field_in(p)?;
    let ov = p.f("overlap") as f32;
    let (w, h) = (a.width, a.height);
    let mut out = Field::new(w, h, a.extent);
    // Weight of the original: 1 away from the edges, falling to 0 at each edge, where
    // the half-shifted copy takes over. The shifted copy is continuous across the wrap
    // (its own seam lies in the middle, where the original has full weight).
    let ramp = |t: f32| {
        let e = t.min(1.0 - t); // 0 at the edges, 0.5 in the middle
        smoothstep(0.0, ov, e)
    };
    doodla_core::par::rows_mut(&mut out.data, w, |y, row| {
        let ty = (y as f32 + 0.5) / h as f32;
        let wy = ramp(ty);
        let sy = (y + h / 2) % h;
        for (x, o) in row.iter_mut().enumerate() {
            let tx = (x as f32 + 0.5) / w as f32;
            let wx = ramp(tx);
            let sx = (x + w / 2) % w;
            let v = a.data[y * w + x];
            let vx = a.data[y * w + sx];
            let vy = a.data[sy * w + x];
            let vxy = a.data[sy * w + sx];
            *o = wx * wy * v + (1.0 - wx) * wy * vx + wx * (1.0 - wy) * vy + (1.0 - wx) * (1.0 - wy) * vxy;
        }
    });
    Ok(field_value(out))
}

/// Colorize.
pub const COLORIZE: OpSpec = OpSpec {
    name: "colorize",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "Turns a field into a Layer through a color ramp: 0 takes the first color, 1 the last, interpolated in OKLab by default.",
    params: &[
        FIELD,
        ParamSpec::new("colors", ParamKind::Any, DefaultValue::Required)
            .doc("Two or more colors, e.g. ['#10243e', '#f2c14e', 'white']; or (value, color) pairs to place them."),
        ParamSpec::choice("space", &["oklab", "srgb", "linear"], "oklab").doc("Where colors are interpolated."),
    ],
    run: colorize_op,
};

/// A color ramp sampled into a lookup table of straight sRGB colors.
pub struct Ramp {
    lut: Vec<[f32; 4]>,
}

impl Ramp {
    /// Builds a ramp from `(position, color)` stops sorted by position.
    pub fn new(stops: &[(f32, Color)], space: &str) -> Ramp {
        const N: usize = 1024;
        let enc = |c: &Color| -> [f32; 4] {
            match space {
                "srgb" => [c.r, c.g, c.b, c.a],
                "linear" => {
                    let l = doodla_core::color::srgb_to_linear;
                    [l(c.r), l(c.g), l(c.b), c.a]
                }
                _ => {
                    let o = c.to_oklab();
                    [o.l, o.a, o.b, c.a]
                }
            }
        };
        let dec = |v: [f32; 4]| -> [f32; 4] {
            match space {
                "srgb" => v,
                "linear" => {
                    let e = doodla_core::color::linear_to_srgb;
                    [e(v[0].max(0.0)), e(v[1].max(0.0)), e(v[2].max(0.0)), v[3]]
                }
                _ => {
                    let c = Color::from_oklab(doodla_core::color::Oklab { l: v[0], a: v[1], b: v[2] }, v[3]);
                    [c.r, c.g, c.b, c.a]
                }
            }
        };
        let enc_stops: Vec<(f32, [f32; 4])> = stops.iter().map(|(t, c)| (*t, enc(c))).collect();
        let mut lut = Vec::with_capacity(N);
        let mut k = 0;
        for s in 0..N {
            let t = s as f32 / (N - 1) as f32;
            while k + 1 < enc_stops.len() - 1 && t > enc_stops[k + 1].0 {
                k += 1;
            }
            let v = if enc_stops.len() == 1 || t <= enc_stops[0].0 {
                enc_stops[0].1
            } else if t >= enc_stops[enc_stops.len() - 1].0 {
                enc_stops[enc_stops.len() - 1].1
            } else {
                let (t0, a) = enc_stops[k];
                let (t1, b) = enc_stops[k + 1];
                let f = if t1 > t0 { (t - t0) / (t1 - t0) } else { 0.0 };
                [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f, a[3] + (b[3] - a[3]) * f]
            };
            lut.push(dec(v));
        }
        Ramp { lut }
    }

    /// The premultiplied color at `t` (clamped to 0..1).
    #[inline]
    pub fn premul(&self, t: f32) -> [f32; 4] {
        let n = self.lut.len() - 1;
        let x = t.clamp(0.0, 1.0) * n as f32;
        let i = (x as usize).min(n - 1);
        let f = x - i as f32;
        let (a, b) = (self.lut[i], self.lut[i + 1]);
        let c =
            [a[0] + (b[0] - a[0]) * f, a[1] + (b[1] - a[1]) * f, a[2] + (b[2] - a[2]) * f, a[3] + (b[3] - a[3]) * f];
        [c[0] * c[3], c[1] * c[3], c[2] * c[3], c[3]]
    }
}

/// Reads color stops: a list of colors (evenly spaced) or of `(position, color)` pairs.
pub fn parse_stops(v: &Value) -> Result<Vec<(f32, Color)>> {
    let Value::List(items) = v else { return Err(Error::type_("colors expects a list of colors")) };
    if items.is_empty() {
        return Err(Error::value("colors needs at least one color"));
    }
    let n = items.len();
    let mut stops = Vec::with_capacity(n);
    for (i, it) in items.iter().enumerate() {
        let pair = match it {
            Value::List(pc)
                if pc.len() == 2 && pc[0].as_f64().is_some() && !matches!(pc[1], Value::Int(_) | Value::Float(_)) =>
            {
                Some((pc[0].as_f64().unwrap_or(0.0) as f32, to_color(&pc[1])?))
            }
            _ => None,
        };
        stops.push(match pair {
            Some(s) => s,
            None => (if n > 1 { i as f32 / (n - 1) as f32 } else { 0.0 }, to_color(it)?),
        });
    }
    stops.sort_by(|a, b| a.0.total_cmp(&b.0));
    Ok(stops)
}

fn colorize_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let a = field_in(p)?;
    let stops = parse_stops(p.get("colors"))?;
    let ramp = Ramp::new(&stops, p.s("space"));
    // A layer has square pixels: a field sampled more finely along one axis is
    // resampled at that finer density along both, so the layer covers the field's extent.
    let (dx, dy) = (a.density_x(), a.density_y());
    let a = if (dx - dy).abs() > 1e-9 * dx.max(dy) {
        let d = dx.max(dy);
        let e = a.extent;
        let w = ctx.check_count_f64("width", (e.w * d).round().max(1.0), doodla_core::op::MAX_PIXELS)?;
        let h = ctx.check_count_f64("height", (e.h * d).round().max(1.0), doodla_core::op::MAX_PIXELS)?;
        ctx.check_grid("grid", w, h, doodla_core::op::MAX_PIXELS)?;
        let target = Field::new(w, h, Rect::new(e.x, e.y, w as f64 / d, h as f64 / d));
        Arc::new(on_grid(&a, &target).into_owned())
    } else {
        a
    };
    let density = a.density_x();
    let mut layer = Layer::new(a.width, a.height, density);
    layer.origin = (a.extent.x, a.extent.y);
    let w = a.width;
    doodla_core::par::rows_zip_mut(&mut layer.data, w * 4, &a.data, w, |_, out, src| {
        for (px, &v) in out.chunks_exact_mut(4).zip(src) {
            px.copy_from_slice(&ramp.premul(v));
        }
    });
    Ok(Value::Layer(Arc::new(layer)))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn curve_passes_through_points_without_overshoot() {
        let c = Curve::new(vec![[0.0, 0.0], [0.5, 0.9], [1.0, 1.0]]).unwrap();
        assert!((c.at(0.5) - 0.9).abs() < 1e-3);
        assert!((c.at(0.0)).abs() < 1e-6 && (c.at(1.0) - 1.0).abs() < 1e-6);
        let mut prev = -1.0;
        for i in 0..=100 {
            let v = c.at(i as f32 / 100.0);
            assert!(v >= prev - 1e-6 && v <= 1.0 + 1e-6);
            prev = v;
        }
        assert_eq!(c.at(-3.0), c.at(0.0));
    }

    #[test]
    fn ramp_ends_are_exact() {
        let r = Ramp::new(&[(0.0, Color::BLACK), (1.0, Color::WHITE)], "oklab");
        let a = r.premul(0.0);
        let b = r.premul(1.0);
        assert!(a[0].abs() < 1e-3 && (b[0] - 1.0).abs() < 1e-3 && (b[3] - 1.0).abs() < 1e-6);
        let mid = r.premul(0.5)[0];
        // OKLab midpoint of black and white is a perceptual mid gray, lighter than 0.5 linear.
        assert!(mid > 0.35 && mid < 0.65, "{mid}");
    }
}
