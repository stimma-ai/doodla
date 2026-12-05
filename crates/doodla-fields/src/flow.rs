//! Flows: a direction at every point, stored as two fields (x and y components).
//!
//! A Flow is an engine object with methods (`flow.streamlines(...)`, `flow.rotate(...)`).
//! Streamlines are the basis of flow-field drawings: evenly spaced polylines that
//! follow the flow without crossing or crowding each other.

use crate::generate::Fractal;
use crate::util::{Line, fast_floor_i32, fast_floor_i64, field_value, lines_value, on_grid, parse_lines};
use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::op::{DefaultValue, Object, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Scalar, Value};
use doodla_core::rng::rng;
use doodla_core::{Error, Field, Result};
use std::sync::Arc;

/// A vector field: `x` and `y` components on one grid, in arbitrary units (curl and
/// direction flows have typical length 1).
#[derive(Clone, Debug)]
pub struct Flow {
    /// X component.
    pub x: Arc<Field>,
    /// Y component.
    pub y: Arc<Field>,
}

impl Flow {
    /// The object type name; its methods are `"flow.<method>"`.
    pub const TYPE: &'static str = "flow";

    /// Wraps the flow as an engine object.
    pub fn into_value(self) -> Value {
        Value::Object(Object::new(Self::TYPE, self))
    }

    /// Reads a flow back from an engine object.
    pub fn from_object(o: &Object) -> Result<Flow> {
        if o.type_name != Self::TYPE {
            return Err(Error::type_(format!("expected a Flow, got a {}", o.type_name)));
        }
        o.with(|f: &mut Flow| f.clone())
    }

    /// The vector at a document position (bilinear).
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> (f64, f64) {
        let (gx, gy) = self.x.to_grid(x, y);
        (self.x.sample_grid(gx, gy) as f64, self.y.sample_grid(gx, gy) as f64)
    }

    /// Applies `f(vx, vy) -> (vx, vy)` to every vector.
    fn map(&self, f: impl Fn(f32, f32, usize) -> (f32, f32) + Sync + Send) -> Flow {
        let mut x = (*self.x).clone();
        let mut y = (*self.y).clone();
        let w = x.width;
        doodla_core::par::rows_zip_mut(&mut x.data, w, &self.y.data, w, |row, xs, ys| {
            for (i, (vx, &vy)) in xs.iter_mut().zip(ys).enumerate() {
                *vx = f(*vx, vy, row * w + i).0;
            }
        });
        doodla_core::par::rows_zip_mut(&mut y.data, w, &self.x.data, w, |row, ys, xs| {
            for (i, (vy, &vx)) in ys.iter_mut().zip(xs).enumerate() {
                *vy = f(vx, *vy, row * w + i).1;
            }
        });
        Flow { x: Arc::new(x), y: Arc::new(y) }
    }
}

/// Fast bilinear sampler for a [`Flow`] (precomputed inverse extents, single index calc for x and y).
pub(crate) struct FlowSampler<'a> {
    x: &'a [f32],
    y: &'a [f32],
    w: usize,
    max_x: isize,
    max_y: isize,
    max_x_i32: i32,
    max_y_i32: i32,
    max_x_u32: u32,
    max_y_u32: u32,
    ex: f64,
    ey: f64,
    kx: f64,
    ky: f64,
    pub(crate) ex_f32: f32,
    pub(crate) ey_f32: f32,
    pub(crate) kx_f32: f32,
    pub(crate) ky_f32: f32,
}

impl<'a> FlowSampler<'a> {
    #[inline]
    pub(crate) fn new(flow: &'a Flow) -> Self {
        let f = &flow.x;
        let max_x = (f.width as isize - 1).max(0);
        let max_y = (f.height as isize - 1).max(0);
        let kx = f.width as f64 / f.extent.w;
        let ky = f.height as f64 / f.extent.h;
        Self {
            x: &flow.x.data,
            y: &flow.y.data,
            w: f.width,
            max_x,
            max_y,
            max_x_i32: max_x as i32,
            max_y_i32: max_y as i32,
            max_x_u32: max_x as u32,
            max_y_u32: max_y as u32,
            ex: f.extent.x,
            ey: f.extent.y,
            kx,
            ky,
            ex_f32: f.extent.x as f32,
            ey_f32: f.extent.y as f32,
            kx_f32: kx as f32,
            ky_f32: ky as f32,
        }
    }

    #[inline]
    pub(crate) fn at(&self, px: f64, py: f64) -> (f64, f64) {
        let gx = (px - self.ex) * self.kx - 0.5;
        let gy = (py - self.ey) * self.ky - 0.5;
        let i = fast_floor_i64(gx) as isize;
        let j = fast_floor_i64(gy) as isize;
        let tx = (gx - i as f64) as f32;
        let ty = (gy - j as f64) as f32;
        let i0 = i.clamp(0, self.max_x) as usize;
        let i1 = (i + 1).clamp(0, self.max_x) as usize;
        let j0 = j.clamp(0, self.max_y) as usize;
        let j1 = (j + 1).clamp(0, self.max_y) as usize;
        let r0 = j0 * self.w;
        let r1 = j1 * self.w;
        let (k00, k10, k01, k11) = (r0 + i0, r0 + i1, r1 + i0, r1 + i1);
        let vx0 = self.x[k00] + (self.x[k10] - self.x[k00]) * tx;
        let vx1 = self.x[k01] + (self.x[k11] - self.x[k01]) * tx;
        let vx = vx0 + (vx1 - vx0) * ty;
        let vy0 = self.y[k00] + (self.y[k10] - self.y[k00]) * tx;
        let vy1 = self.y[k01] + (self.y[k11] - self.y[k01]) * tx;
        let vy = vy0 + (vy1 - vy0) * ty;
        (vx as f64, vy as f64)
    }

    #[inline(always)]
    pub(crate) fn at_grid_f32(&self, gx: f32, gy: f32) -> (f32, f32) {
        let i = fast_floor_i32(gx);
        let j = fast_floor_i32(gy);
        let tx = gx - i as f32;
        let ty = gy - j as f32;
        if (i as u32) < self.max_x_u32 && (j as u32) < self.max_y_u32 {
            let r0 = j as usize * self.w + i as usize;
            let r1 = r0 + self.w;
            let x0 = &self.x[r0..r0 + 2];
            let x1 = &self.x[r1..r1 + 2];
            let vx0 = x0[0] + (x0[1] - x0[0]) * tx;
            let vx1 = x1[0] + (x1[1] - x1[0]) * tx;
            let y0 = &self.y[r0..r0 + 2];
            let y1 = &self.y[r1..r1 + 2];
            let vy0 = y0[0] + (y0[1] - y0[0]) * tx;
            let vy1 = y1[0] + (y1[1] - y1[0]) * tx;
            return (vx0 + (vx1 - vx0) * ty, vy0 + (vy1 - vy0) * ty);
        }
        let i0 = i.clamp(0, self.max_x_i32) as usize;
        let i1 = (i + 1).clamp(0, self.max_x_i32) as usize;
        let j0 = j.clamp(0, self.max_y_i32) as usize;
        let j1 = (j + 1).clamp(0, self.max_y_i32) as usize;
        let r0 = j0 * self.w;
        let r1 = j1 * self.w;
        let (k00, k10, k01, k11) = (r0 + i0, r0 + i1, r1 + i0, r1 + i1);
        let vx0 = self.x[k00] + (self.x[k10] - self.x[k00]) * tx;
        let vx1 = self.x[k01] + (self.x[k11] - self.x[k01]) * tx;
        let vy0 = self.y[k00] + (self.y[k10] - self.y[k00]) * tx;
        let vy1 = self.y[k01] + (self.y[k11] - self.y[k01]) * tx;
        (vx0 + (vx1 - vx0) * ty, vy0 + (vy1 - vy0) * ty)
    }
}

/// Central-difference gradient of a field, in value per document unit.
pub fn gradient(f: &Field) -> (Field, Field) {
    let (w, h) = (f.width, f.height);
    let (kx, ky) = (f.density_x() as f32, f.density_y() as f32);
    let mut gx = Field::new(w, h, f.extent);
    let mut gy = Field::new(w, h, f.extent);
    doodla_core::par::rows_mut(&mut gx.data, w, |y, row| {
        let base = y * w;
        if w == 1 {
            row[0] = 0.0;
            return;
        }
        row[0] = (f.data[base + 1] - f.data[base]) * kx;
        let half_kx = 0.5 * kx;
        for x in 1..w - 1 {
            row[x] = (f.data[base + x + 1] - f.data[base + x - 1]) * half_kx;
        }
        row[w - 1] = (f.data[base + w - 1] - f.data[base + w - 2]) * kx;
    });
    doodla_core::par::rows_mut(&mut gy.data, w, |y, row| {
        let (a, b) = (y.saturating_sub(1), (y + 1).min(h - 1));
        let scale = ky / (b - a).max(1) as f32;
        let ra = &f.data[a * w..a * w + w];
        let rb = &f.data[b * w..b * w + w];
        for x in 0..w {
            row[x] = (rb[x] - ra[x]) * scale;
        }
    });
    (gx, gy)
}

/// Curl noise.
pub const CURL_FLOW: OpSpec = OpSpec {
    name: "curl_flow",
    family: "fields",
    kind: OpKind::Field,
    doc: "A swirling Flow made from noise (curl noise): smooth eddies that never converge, the classic flow-field look. Vectors have typical length 1.",
    params: &[
        ParamSpec::length("scale", 200.0)
            .range(1e-6, 1e9)
            .sweep(40.0, 600.0)
            .doc("Size of the eddies, in document units."),
        ParamSpec::int("octaves", 2).range(1.0, 8.0).sweep(1.0, 5.0).doc("Detail: more octaves add smaller eddies."),
        ParamSpec::float("z", 0.0).optional().doc("Third coordinate in units of scale; move it to animate."),
        ParamSpec::bool("tile", false).doc("Repeat seamlessly across the canvas."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
    ],
    run: curl_op,
};

fn curl_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut psi = ctx.new_field();
    let ext = psi.extent;
    let canvas = ctx.canvas;
    let scale = p.f("scale");
    let tile = p.b("tile");
    let seed = p.seed("seed");
    let (w, h) = (psi.width, psi.height);
    // Document positions in cells, so regions match the whole; tiled flows repeat over
    // the full document canvas.
    let (base, u0, v0, du, dv) = if tile {
        let cx = (canvas.w / scale).round().max(1.0);
        let cy = (canvas.h / scale).round().max(1.0);
        let kx = cx / canvas.w;
        let ky = cy / canvas.h;
        (
            Noise::tiled(seed, cx as i64, cy as i64, 0),
            (ext.x - canvas.x) * kx,
            (ext.y - canvas.y) * ky,
            kx * (ext.w / w as f64),
            ky * (ext.h / h as f64),
        )
    } else {
        (Noise::new(seed), ext.x / scale, ext.y / scale, (ext.w / scale) / w as f64, (ext.h / scale) / h as f64)
    };
    let fr = Fractal::fbm(base, NoiseKind::Gradient, octaves_for(p.len("scale"), p.i("octaves") as f32), 0.5);
    let z = p.is_set("z").then(|| p.f("z"));
    if z.is_none() {
        let u_start = u0 + 0.5 * du;
        doodla_core::par::rows_mut(&mut psi.data, w, |y, row| {
            let v = v0 + (y as f64 + 0.5) * dv;
            fr.fill_row_lattice(row, u_start, du, v, 0.0);
        });
    } else {
        doodla_core::par::rows_mut(&mut psi.data, w, |y, row| {
            let v = v0 + (y as f64 + 0.5) * dv;
            let mut cache = crate::generate::NoiseCache::default();
            for (x, o) in row.iter_mut().enumerate() {
                *o = fr.at_cached(u0 + (x as f64 + 0.5) * du, v, z, &mut cache);
            }
        });
    }
    // Curl of the potential: (d/dy, -d/dx), scaled so typical length is 1.
    // The potential's slope averages about 0.6 per cell (measured over octave counts).
    let k = (scale / 0.6) as f32;
    let (kx, ky) = (psi.density_x() as f32 * (-k), psi.density_y() as f32 * k);
    let mut fx = Field::new(w, h, ext);
    let mut fy = Field::new(w, h, ext);
    doodla_core::par::rows_mut(&mut fx.data, w, |y, row| {
        let (a, b) = (y.saturating_sub(1), (y + 1).min(h - 1));
        let sc = ky / (b - a).max(1) as f32;
        let ra = &psi.data[a * w..a * w + w];
        let rb = &psi.data[b * w..b * w + w];
        for x in 0..w {
            row[x] = (rb[x] - ra[x]) * sc;
        }
    });
    doodla_core::par::rows_mut(&mut fy.data, w, |y, row| {
        let base = y * w;
        if w == 1 {
            row[0] = 0.0;
            return;
        }
        row[0] = (psi.data[base + 1] - psi.data[base]) * kx;
        let half_kx = 0.5 * kx;
        for x in 1..w - 1 {
            row[x] = (psi.data[base + x + 1] - psi.data[base + x - 1]) * half_kx;
        }
        row[w - 1] = (psi.data[base + w - 1] - psi.data[base + w - 2]) * kx;
    });
    Ok(Flow { x: Arc::new(fx), y: Arc::new(fy) }.into_value())
}

/// Constant direction.
pub const DIRECTION_FLOW: OpSpec = OpSpec {
    name: "direction_flow",
    family: "fields",
    kind: OpKind::Field,
    doc: "A Flow pointing the same way everywhere. Add it to another flow to give that flow a drift.",
    params: &[
        ParamSpec::angle("angle", 0.0).doc("Direction; 0 points right, pi/2 down."),
        ParamSpec::float("speed", 1.0).doc("Length of every vector."),
    ],
    run: |ctx, p| {
        let (s, c) = p.angle("angle").sin_cos();
        let v = p.f("speed");
        let mut x = ctx.new_field();
        let mut y = ctx.new_field();
        x.data.fill((c * v) as f32);
        y.data.fill((s * v) as f32);
        Ok(Flow { x: Arc::new(x), y: Arc::new(y) }.into_value())
    },
};

/// Flow from two fields.
pub const FLOW_FROM_FIELDS: OpSpec = OpSpec {
    name: "flow_from_fields",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "A Flow from two fields giving the x and y components of each vector.",
    params: &[
        ParamSpec::field("x").required().doc("X component."),
        ParamSpec::field("y").required().doc("Y component (resampled onto x's grid)."),
    ],
    run: |_, p| {
        let x = p.field("x").cloned().ok_or_else(|| Error::type_("flow_from_fields needs x="))?;
        let y = p.field("y").ok_or_else(|| Error::type_("flow_from_fields needs y="))?;
        let y = Arc::new(on_grid(y, &x).into_owned());
        Ok(Flow { x, y }.into_value())
    },
};

/// Gradient of a field as a flow.
pub const FIELD_GRADIENT: OpSpec = OpSpec {
    name: "field_gradient",
    family: "fields",
    kind: OpKind::Constructor,
    doc: "The gradient of a field as a Flow: arrows point uphill, as long as the slope (value per document unit). Rotate it 90 degrees to follow the contours instead.",
    params: &[ParamSpec::field("field").required().doc("The input field.")],
    run: |_, p| {
        let f = p.field("field").ok_or_else(|| Error::type_("pass field=<Field>"))?;
        let (gx, gy) = gradient(f);
        Ok(Flow { x: Arc::new(gx), y: Arc::new(gy) }.into_value())
    },
};

fn this(ctx: &OpCtx) -> Result<Flow> {
    Flow::from_object(ctx.object()?)
}

/// `flow.add`.
pub const FLOW_ADD: OpSpec = OpSpec {
    name: "flow.add",
    family: "fields",
    kind: OpKind::Method,
    doc: "A new Flow: this one plus weight times another (e.g. curl plus a drift).",
    params: &[
        ParamSpec::new("other", ParamKind::Object, DefaultValue::Required).doc("The Flow to add."),
        ParamSpec::scalar("weight", 1.0).doc("Multiplier for the other flow; a number or a Field."),
    ],
    run: |ctx, p| {
        let a = this(ctx)?;
        let Value::Object(o) = p.get("other") else { return Err(Error::type_("flow.add: other must be a Flow")) };
        let b = Flow::from_object(o)?;
        let (bx, by) = (on_grid(&b.x, &a.x).into_owned(), on_grid(&b.y, &a.x).into_owned());
        let wt = p.scalar("weight");
        let wg = scalar_grid(&wt, &a.x);
        Ok(a.map(|x, y, i| (x + bx.data[i] * wg(i), y + by.data[i] * wg(i))).into_value())
    },
};

fn scalar_grid<'a>(s: &'a Scalar, like: &Field) -> impl Fn(usize) -> f32 + Sync + Send + 'a {
    let g: Option<Field> = match s {
        Scalar::Const(_) => None,
        Scalar::Field { field, .. } => Some(on_grid(field, like).into_owned()),
    };
    let (c, k) = match s {
        Scalar::Const(v) => (*v as f32, 1.0),
        Scalar::Field { scale, .. } => (0.0, *scale as f32),
    };
    move |i| match &g {
        Some(f) => f.data[i] * k,
        None => c,
    }
}

/// `flow.rotate`.
pub const FLOW_ROTATE: OpSpec = OpSpec {
    name: "flow.rotate",
    family: "fields",
    kind: OpKind::Method,
    doc: "A new Flow with every vector turned by angle. Turning a gradient by 90 degrees makes it run along contour lines.",
    params: &[ParamSpec::angle("angle", std::f64::consts::FRAC_PI_2)
        .varying()
        .doc("Turn in radians (or '90deg'); a number or a Field.")],
    run: |ctx, p| {
        let a = this(ctx)?;
        let s = p.scalar("angle");
        let ag = scalar_grid(&s, &a.x);
        Ok(a.map(|x, y, i| {
            let (s, c) = ag(i).sin_cos();
            (x * c - y * s, x * s + y * c)
        })
        .into_value())
    },
};

/// `flow.scale`.
pub const FLOW_SCALE: OpSpec = OpSpec {
    name: "flow.scale",
    family: "fields",
    kind: OpKind::Method,
    doc: "A new Flow with every vector multiplied by a number or a Field (to slow it in places).",
    params: &[ParamSpec::scalar("by", 1.0).doc("Multiplier; a number or a Field.")],
    run: |ctx, p| {
        let a = this(ctx)?;
        let s = p.scalar("by");
        let g = scalar_grid(&s, &a.x);
        Ok(a.map(|x, y, i| (x * g(i), y * g(i))).into_value())
    },
};

/// `flow.normalize`.
pub const FLOW_NORMALIZE: OpSpec = OpSpec {
    name: "flow.normalize",
    family: "fields",
    kind: OpKind::Method,
    doc: "A new Flow with every vector set to length 1 (still where the flow is zero).",
    params: &[],
    run: |ctx, _| {
        let a = this(ctx)?;
        Ok(a.map(|x, y, _| {
            let l = (x * x + y * y).sqrt();
            if l > 1e-12 { (x / l, y / l) } else { (0.0, 0.0) }
        })
        .into_value())
    },
};

/// `flow.magnitude`.
pub const FLOW_MAGNITUDE: OpSpec = OpSpec {
    name: "flow.magnitude",
    family: "fields",
    kind: OpKind::Method,
    doc: "The length of each vector, as a Field.",
    params: &[],
    run: |ctx, _| {
        let a = this(ctx)?;
        let mut m = (*a.x).clone();
        let w = m.width;
        doodla_core::par::rows_zip_mut(&mut m.data, w, &a.y.data, w, |_, xs, ys| {
            for (x, &y) in xs.iter_mut().zip(ys) {
                *x = (*x * *x + y * y).sqrt();
            }
        });
        Ok(field_value(m))
    },
};

/// `flow.angle`.
pub const FLOW_ANGLE: OpSpec = OpSpec {
    name: "flow.angle",
    family: "fields",
    kind: OpKind::Method,
    doc: "The direction of each vector in radians (-pi..pi), as a Field.",
    params: &[],
    run: |ctx, _| {
        let a = this(ctx)?;
        let mut m = (*a.x).clone();
        let w = m.width;
        doodla_core::par::rows_zip_mut(&mut m.data, w, &a.y.data, w, |_, xs, ys| {
            for (x, &y) in xs.iter_mut().zip(ys) {
                *x = y.atan2(*x);
            }
        });
        Ok(field_value(m))
    },
};

/// `flow.fields`.
pub const FLOW_FIELDS: OpSpec = OpSpec {
    name: "flow.fields",
    family: "fields",
    kind: OpKind::Method,
    doc: "The x and y components as two Fields, [x, y].",
    params: &[],
    run: |ctx, _| {
        let a = this(ctx)?;
        Ok(Value::List(vec![Value::Field(a.x.clone()), Value::Field(a.y.clone())]))
    },
};

/// `flow.streamlines`.
pub const FLOW_STREAMLINES: OpSpec = OpSpec {
    name: "flow.streamlines",
    family: "fields",
    kind: OpKind::Method,
    doc: "Evenly spaced lines that follow the flow without crossing or crowding, as a list of (n, 2) point arrays in document units: the basis of flow-field drawings.",
    params: &[
        ParamSpec::length("spacing", 12.0)
            .varying()
            .range(1e-3, 1e9)
            .sweep(4.0, 40.0)
            .doc("Distance between neighboring lines, in document units; a Field of lengths varies it (dense here, sparse there)."),
        ParamSpec::float("separation", 0.5)
            .range(0.05, 1.0)
            .sweep(0.2, 0.9)
            .doc("How close a line may run to another before it stops, as a fraction of spacing."),
        ParamSpec::length("step", 0.0).optional().range(1e-6, 1e9).doc("Distance between points along a line; default spacing / 4."),
        ParamSpec::length("min_length", 0.0).optional().range(0.0, 1e9).doc("Shorter lines are dropped; default 2 times spacing."),
        ParamSpec::length("max_length", 0.0).optional().range(0.0, 1e9).doc("Lines stop at this length; default unlimited."),
        ParamSpec::field("mask").doc("Lines only where this Field is above 0.5."),
        ParamSpec::new("region", ParamKind::Any, DefaultValue::None).doc("(x, y, w, h) to fill; default the flow's extent."),
        ParamSpec::seed("seed").doc("Random seed for where the first lines start."),
    ],
    run: streamlines_op,
};

/// `flow.trace`.
pub const FLOW_TRACE: OpSpec = OpSpec {
    name: "flow.trace",
    family: "fields",
    kind: OpKind::Method,
    doc: "Follows the flow from each given start point, like dropping particles; returns one polyline per point. Lines may cross.",
    params: &[
        ParamSpec::new("points", ParamKind::Any, DefaultValue::Required)
            .doc("Start points, an (n, 2) array or list of (x, y)."),
        ParamSpec::length("length", 100.0)
            .range(0.0, 1e9)
            .sweep(10.0, 400.0)
            .doc("Length of each line, in document units."),
        ParamSpec::length("step", 2.0).range(1e-6, 1e9).doc("Distance between points along a line."),
        ParamSpec::bool("both_ways", false).doc("Also trace backward from each point, so it sits mid-line."),
    ],
    run: trace_op,
};

/// One RK2 step of length `h` along the normalized flow; `None` where the flow stalls.
#[inline]
fn advance(flow: &FlowSampler<'_>, p: [f64; 2], h: f64) -> Option<[f64; 2]> {
    let unit = |v: (f64, f64)| {
        let l2 = v.0 * v.0 + v.1 * v.1;
        (l2 > 1e-18).then(|| {
            let inv = 1.0 / l2.sqrt();
            (v.0 * inv, v.1 * inv)
        })
    };
    let a = unit(flow.at(p[0], p[1]))?;
    let b = unit(flow.at(p[0] + a.0 * h * 0.5, p[1] + a.1 * h * 0.5))?;
    Some([p[0] + b.0 * h, p[1] + b.1 * h])
}

/// Most points one traced line may have.
const MAX_TRACE_POINTS: usize = 10_000_000;
/// Most points all traced lines together may have.
const MAX_TRACE_TOTAL: usize = 20_000_000;

fn trace_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let flow = this(ctx)?;
    let sampler = FlowSampler::new(&flow);
    let starts: Vec<[f64; 2]> = parse_lines(p.get("points"), "flow.trace: points")?.concat();
    let (len, step, both) = (p.f("length"), p.f("step"), p.b("both_ways"));
    let n = ctx.check_count_f64("points per line", (len / step).ceil().max(1.0), MAX_TRACE_POINTS)?;
    ctx.check_count_f64("points", n as f64 * starts.len() as f64, MAX_TRACE_TOTAL)?;
    let ext = flow.x.extent;
    let inside = |q: [f64; 2]| q[0] >= ext.x && q[1] >= ext.y && q[0] <= ext.x + ext.w && q[1] <= ext.y + ext.h;
    let lines: Vec<Line> = doodla_core::par::map(starts.len(), |i| {
        let walk = |dir: f64, count: usize| {
            // Lines usually stop at the edge long before `count`: grow as needed.
            let mut pts = Vec::with_capacity((count + 1).min(1024));
            let mut q = starts[i];
            for _ in 0..count {
                match advance(&sampler, q, step * dir) {
                    Some(nq) if inside(nq) => {
                        pts.push(nq);
                        q = nq;
                    }
                    _ => break,
                }
            }
            pts
        };
        if both {
            let mut back = walk(-1.0, n / 2);
            back.reverse();
            back.push(starts[i]);
            back.extend(walk(1.0, n - n / 2));
            back
        } else {
            let mut l = vec![starts[i]];
            l.extend(walk(1.0, n));
            l
        }
    });
    Ok(lines_value(&lines))
}

/// Flat linked-list uniform grid of points for fast neighbor queries (zero per-cell heap allocs).
struct FlatGrid {
    inv_cell: f64,
    x0: f64,
    y0: f64,
    nx: usize,
    ny: usize,
    heads: Vec<u32>,
    pts: Vec<[f64; 2]>,
    next: Vec<u32>,
}

impl FlatGrid {
    fn new(x0: f64, y0: f64, w: f64, h: f64, cell: f64) -> Self {
        let nx = ((w / cell).ceil() as usize).clamp(1, 4096);
        let ny = ((h / cell).ceil() as usize).clamp(1, 4096);
        let cell = (w / nx as f64).max(h / ny as f64);
        Self {
            inv_cell: 1.0 / cell,
            x0,
            y0,
            nx,
            ny,
            heads: vec![u32::MAX; nx * ny],
            pts: Vec::with_capacity(4096),
            next: Vec::with_capacity(4096),
        }
    }

    #[inline]
    fn idx(&self, p: [f64; 2]) -> (isize, isize) {
        (((p[0] - self.x0) * self.inv_cell).floor() as isize, ((p[1] - self.y0) * self.inv_cell).floor() as isize)
    }

    #[inline]
    fn insert(&mut self, p: [f64; 2]) {
        let (i, j) = self.idx(p);
        let i = i.clamp(0, self.nx as isize - 1) as usize;
        let j = j.clamp(0, self.ny as isize - 1) as usize;
        let cell = j * self.nx + i;
        let id = self.pts.len() as u32;
        self.pts.push(p);
        self.next.push(self.heads[cell]);
        self.heads[cell] = id;
    }

    /// Whether any point lies within `r` of `p`.
    #[inline]
    fn near(&self, p: [f64; 2], r: f64) -> bool {
        let (ci, cj) = self.idx(p);
        let k = (r * self.inv_cell).ceil() as isize;
        let r2 = r * r;
        let j0 = (cj - k).max(0) as usize;
        let j1 = (cj + k).min(self.ny as isize - 1) as usize;
        let i0 = (ci - k).max(0) as usize;
        let i1 = (ci + k).min(self.nx as isize - 1) as usize;
        for j in j0..=j1 {
            let row = j * self.nx;
            for i in i0..=i1 {
                let mut id = self.heads[row + i];
                while id != u32::MAX {
                    let q = self.pts[id as usize];
                    let dx = q[0] - p[0];
                    let dy = q[1] - p[1];
                    if dx * dx + dy * dy < r2 {
                        return true;
                    }
                    id = self.next[id as usize];
                }
            }
        }
        false
    }
}

/// Generation-stamped flat spatial grid with O(1) clear, reused across half-streamlines.
struct StampedGrid {
    inv_cell: f64,
    x0: f64,
    y0: f64,
    nx: usize,
    ny: usize,
    epoch: u32,
    stamp: Vec<u32>,
    heads: Vec<u32>,
    pts: Vec<[f64; 2]>,
    next: Vec<u32>,
}

impl StampedGrid {
    fn new(x0: f64, y0: f64, w: f64, h: f64, cell: f64) -> Self {
        let nx = ((w / cell).ceil() as usize).clamp(1, 4096);
        let ny = ((h / cell).ceil() as usize).clamp(1, 4096);
        let cell = (w / nx as f64).max(h / ny as f64);
        Self {
            inv_cell: 1.0 / cell,
            x0,
            y0,
            nx,
            ny,
            epoch: 1,
            stamp: vec![0; nx * ny],
            heads: vec![u32::MAX; nx * ny],
            pts: Vec::with_capacity(256),
            next: Vec::with_capacity(256),
        }
    }

    #[inline]
    fn clear(&mut self) {
        self.pts.clear();
        self.next.clear();
        self.epoch = self.epoch.wrapping_add(1);
        if self.epoch == 0 {
            self.stamp.fill(0);
            self.epoch = 1;
        }
    }

    #[inline]
    fn idx(&self, p: [f64; 2]) -> (isize, isize) {
        (((p[0] - self.x0) * self.inv_cell).floor() as isize, ((p[1] - self.y0) * self.inv_cell).floor() as isize)
    }

    #[inline]
    fn insert(&mut self, p: [f64; 2]) {
        let (i, j) = self.idx(p);
        let i = i.clamp(0, self.nx as isize - 1) as usize;
        let j = j.clamp(0, self.ny as isize - 1) as usize;
        let cell = j * self.nx + i;
        let prev = if self.stamp[cell] == self.epoch {
            self.heads[cell]
        } else {
            self.stamp[cell] = self.epoch;
            u32::MAX
        };
        let id = self.pts.len() as u32;
        self.pts.push(p);
        self.next.push(prev);
        self.heads[cell] = id;
    }

    #[inline]
    fn near(&self, p: [f64; 2], r: f64) -> bool {
        if self.pts.is_empty() {
            return false;
        }
        let (ci, cj) = self.idx(p);
        let k = (r * self.inv_cell).ceil() as isize;
        let r2 = r * r;
        let j0 = (cj - k).max(0) as usize;
        let j1 = (cj + k).min(self.ny as isize - 1) as usize;
        let i0 = (ci - k).max(0) as usize;
        let i1 = (ci + k).min(self.nx as isize - 1) as usize;
        let g = self.epoch;
        for j in j0..=j1 {
            let row = j * self.nx;
            for i in i0..=i1 {
                let cell = row + i;
                if self.stamp[cell] != g {
                    continue;
                }
                let mut id = self.heads[cell];
                while id != u32::MAX {
                    let q = self.pts[id as usize];
                    let dx = q[0] - p[0];
                    let dy = q[1] - p[1];
                    if dx * dx + dy * dy < r2 {
                        return true;
                    }
                    id = self.next[id as usize];
                }
            }
        }
        false
    }
}

fn streamlines_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let flow = this(ctx)?;
    let sampler = FlowSampler::new(&flow);
    let spacing = p.scalar("spacing");
    let (smin, smax) = spacing.bounds();
    let smin = smin.max(1e-3);
    let smax = smax.max(smin);
    let sep = p.f("separation");
    let base_step = if p.is_set("step") { p.f("step") } else { smin / 4.0 };
    let min_len = if p.is_set("min_length") { p.f("min_length") } else { 2.0 * smin };
    let max_len = if p.is_set("max_length") { p.f("max_length") } else { f64::INFINITY };
    let mask = p.field("mask").cloned();
    let region = crate::util::parse_rect(p.get("region"), "flow.streamlines: region")?.unwrap_or(flow.x.extent);
    let budget_pts = 4_000_000usize;
    let sp_at = |q: [f64; 2]| spacing.at(q[0], q[1]).clamp(smin, smax);
    let allowed = |q: [f64; 2]| {
        q[0] >= region.x
            && q[1] >= region.y
            && q[0] <= region.x + region.w
            && q[1] <= region.y + region.h
            && mask.as_ref().is_none_or(|m| m.sample(q[0], q[1]) > 0.5)
    };
    let cell = smin.max(region.w.max(region.h) / 4096.0);
    let mut grid = FlatGrid::new(region.x, region.y, region.w, region.h, cell);
    let mut own = StampedGrid::new(region.x, region.y, region.w, region.h, cell);
    let mut recent: std::collections::VecDeque<[f64; 2]> = std::collections::VecDeque::with_capacity(64);
    let mut lines: Vec<Line> = Vec::new();
    let mut total = 0usize;

    let mut queue: std::collections::VecDeque<[f64; 2]> = std::collections::VecDeque::new();
    // Fallback seeds: a jittered grid at the largest spacing, in a seeded random order.
    let mut r = rng(p.seed("seed"), 0x57);
    let mut fallback: Vec<[f64; 2]> = Vec::new();
    {
        let s = smax;
        let nx = ((region.w / s).ceil() as usize).clamp(1, 2048);
        let ny = ((region.h / s).ceil() as usize).clamp(1, 2048);
        fallback.reserve(nx * ny);
        for j in 0..ny {
            for i in 0..nx {
                fallback.push([
                    region.x + (i as f64 + r.f64()) * region.w / nx as f64,
                    region.y + (j as f64 + r.f64()) * region.h / ny as f64,
                ]);
            }
        }
        for i in (1..fallback.len()).rev() {
            let k = r.below(i as u64 + 1) as usize;
            fallback.swap(i, k);
        }
    }
    let mut fb = 0usize;
    let inv_smin = 1.0 / smin;
    loop {
        let seed = if let Some(s) = queue.pop_front() {
            s
        } else if fb < fallback.len() {
            fb += 1;
            fallback[fb - 1]
        } else {
            break;
        };
        if !allowed(seed) || grid.near(seed, sp_at(seed) * 0.999) {
            continue;
        }
        let mut halves: [Vec<[f64; 2]>; 2] = [Vec::new(), Vec::new()];
        let mut length = 0.0;
        for (side, dir) in [1.0f64, -1.0].into_iter().enumerate() {
            own.clear();
            recent.clear();
            if side == 1 {
                // The backward half must not run into the forward one (a closed orbit
                // would otherwise be traced twice). The forward points just past the
                // seed are behind the backward head too, so they join the obstacles
                // as it moves away, like the line's own trail.
                let local = sp_at(seed);
                let h = (base_step * local * inv_smin).min(local * 0.5);
                let lag = ((2.0 * sep * local / h).ceil() as usize).max(2);
                let fwd = &halves[0];
                let k = fwd.len().min(lag);
                for &q in &fwd[k..] {
                    own.insert(q);
                }
                recent.extend(fwd[..k].iter().rev());
                recent.push_back(seed);
            }
            let mut q = seed;
            let mut local = sp_at(q);
            loop {
                if length >= max_len {
                    break;
                }
                let h = (base_step * local * inv_smin).min(local * 0.5);
                let Some(nq) = advance(&sampler, q, h * dir) else { break };
                if !allowed(nq) {
                    break;
                }
                let next_local = sp_at(nq);
                let dtest = sep * next_local;
                if grid.near(nq, dtest) || own.near(nq, dtest) {
                    break;
                }
                halves[side].push(nq);
                length += h;
                recent.push_back(nq);
                // Points become collision obstacles once they are well behind the head.
                let lag = ((2.0 * dtest / h).ceil() as usize).max(2);
                while recent.len() > lag {
                    if let Some(old) = recent.pop_front() {
                        own.insert(old);
                    }
                }
                q = nq;
                local = next_local;
                if halves[side].len() > 200_000 {
                    break;
                }
            }
        }
        let [fwd, back] = halves;
        let mut line: Line = Vec::with_capacity(back.len() + 1 + fwd.len());
        line.extend(back.into_iter().rev());
        line.push(seed);
        line.extend(fwd);

        let len: f64 =
            line.windows(2).map(|w| ((w[1][0] - w[0][0]).powi(2) + (w[1][1] - w[0][1]).powi(2)).sqrt()).sum();
        if len < min_len || line.len() < 2 {
            continue;
        }
        for &q in &line {
            grid.insert(q);
        }
        // New seeds one spacing to each side of the line.
        for k in 0..line.len() {
            let a = line[k.saturating_sub(1)];
            let b = line[(k + 1).min(line.len() - 1)];
            let (tx, ty) = (b[0] - a[0], b[1] - a[1]);
            let tl = (tx * tx + ty * ty).sqrt();
            if tl < 1e-12 {
                continue;
            }
            let d = sp_at(line[k]);
            let (nx, ny) = (-ty / tl * d, tx / tl * d);
            queue.push_back([line[k][0] + nx, line[k][1] + ny]);
            queue.push_back([line[k][0] - nx, line[k][1] - ny]);
        }
        total += line.len();
        lines.push(line);
        if total > budget_pts {
            break;
        }
    }
    Ok(lines_value(&lines))
}

/// Registers this module's ops.
pub fn register(reg: &mut doodla_core::op::Registry) {
    for op in [
        CURL_FLOW,
        DIRECTION_FLOW,
        FLOW_FROM_FIELDS,
        FIELD_GRADIENT,
        FLOW_ADD,
        FLOW_ROTATE,
        FLOW_SCALE,
        FLOW_NORMALIZE,
        FLOW_MAGNITUDE,
        FLOW_ANGLE,
        FLOW_FIELDS,
        FLOW_STREAMLINES,
        FLOW_TRACE,
    ] {
        reg.add(op);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Rect;
    use doodla_core::op::{Env, Registry, Target};

    fn env() -> Env {
        Env { density: 1.0, extent: Rect::new(0.0, 0.0, 200.0, 150.0), seed: 3, ..Default::default() }
    }

    fn lines(v: Value) -> Vec<Vec<[f32; 2]>> {
        match v {
            Value::List(items) => items
                .into_iter()
                .map(|a| match a {
                    Value::Array(a) => a.data.chunks_exact(2).map(|c| [c[0], c[1]]).collect(),
                    _ => panic!(),
                })
                .collect(),
            _ => panic!(),
        }
    }

    #[test]
    fn streamlines_are_evenly_spaced() {
        let mut reg = Registry::new();
        crate::register(&mut reg);
        let Value::Object(flow) =
            reg.call("curl_flow", Target::None, vec![("scale".into(), Value::Float(80.0))], env()).unwrap()
        else {
            panic!()
        };
        let out = reg
            .call("flow.streamlines", Target::Object(&flow), vec![("spacing".into(), Value::Float(10.0))], env())
            .unwrap();
        let ls = lines(out);
        assert!(ls.len() > 20, "{}", ls.len());
        // No two points of different lines closer than separation * spacing (minus a step).
        let mut pts = Vec::new();
        for (k, l) in ls.iter().enumerate() {
            for p in l {
                pts.push((k, *p));
            }
        }
        let mut closest = f32::MAX;
        for (i, (ka, a)) in pts.iter().enumerate().step_by(7) {
            for (kb, b) in &pts[i + 1..] {
                if ka != kb {
                    closest = closest.min(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt());
                }
            }
        }
        assert!(closest > 4.0, "{closest}");
        // Coverage: most of the canvas lies within one spacing of a line.
        let mut covered = 0;
        for y in (0..150).step_by(5) {
            for x in (0..200).step_by(5) {
                if pts.iter().any(|(_, p)| (p[0] - x as f32).powi(2) + (p[1] - y as f32).powi(2) < 100.0) {
                    covered += 1;
                }
            }
        }
        assert!(covered as f32 / (40.0 * 30.0) > 0.9, "{covered}");
    }
}
