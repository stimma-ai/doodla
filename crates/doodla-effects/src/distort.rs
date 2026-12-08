//! Distortions: every op moves pixels through a coordinate map and resamples with
//! [`crate::warp`], so edges stay sharp when magnified and never alias when shrunk.

use crate::util::{center, doc_px_origin, doc_to_px, frame_px, half_min, len_or};
use crate::warp::{Edges, WarpOpts, warp_fn, warp_map};
use doodla_core::noise::{Noise, NoiseKind, octaves_for};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::{Error, Layer, Rect, Result, par};
use std::f32::consts::{PI, TAU};

/// Adds the distortion ops.
pub fn register(reg: &mut Registry) {
    for op in [
        DISPLACE,
        WAVE,
        RIPPLE,
        TWIRL,
        PINCH,
        BULGE,
        SPHERIZE,
        POLAR,
        PERSPECTIVE,
        MESH_WARP,
        LENS_DISTORTION,
        KALEIDOSCOPE,
        MIRROR,
        OFFSET,
        TURBULENT_DISPLACE,
        LIQUIFY,
    ] {
        reg.add(op);
    }
}

const fn edges(default: &'static str) -> ParamSpec {
    ParamSpec::choice("edges", &Edges::NAMES, default)
        .doc("What shows where the map reaches past the layer: transparent, extend (repeat the edge), wrap (tile) or mirror.")
}

const LINEAR: ParamSpec =
    ParamSpec::bool("linear", true).doc("Resample in linear light (true) or on the encoded values.");
const CENTER: ParamSpec = ParamSpec::point("center")
    .geo(doodla_core::op::Geo::None)
    .doc("Center (x, y) in document units; defaults to the middle of the document.");
const RADIUS: ParamSpec = ParamSpec::length("radius", 0.0)
    .optional()
    .range(0.0, 1e9)
    .doc("Radius of the affected disc in document units; defaults to half the layer's shorter side.");

fn opts(p: &Params) -> WarpOpts {
    WarpOpts::new(Edges::from_name(p.s("edges")), p.b("linear"))
}

/// Center and radius in pixels; by default the center and half the shorter side of
/// `frame` (the document).
fn sweep_center(p: &Params, layer: &Layer, frame: Rect) -> (f32, f32, f32) {
    let (cx, cy) = center(p, layer, frame);
    (cx, cy, len_or(p, "radius", half_min(layer, frame)).max(1e-3))
}

// ---------------------------------------------------------------------------
// displace

/// Displacement by a field or a pair of fields.
pub const DISPLACE: OpSpec = OpSpec {
    name: "displace",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Moves pixels by the values of a Field. With one field each pixel shifts along `angle` by (value - 0.5) * 2 * distance; with `field_y` too, `field` drives x and `field_y` drives y; mode='refract' bends the image along the field's slopes like glass of that height.",
    params: &[
        ParamSpec::field("field").required().doc("The displacement map, values 0..1 (0.5 stays put)."),
        ParamSpec::length("distance", 20.0)
            .varying()
            .range(-1e6, 1e6)
            .sweep(0.0, 60.0)
            .doc("Largest displacement in document units, or a Field of distances."),
        ParamSpec::field("field_y").doc("Optional second map for vertical displacement."),
        ParamSpec::angle("angle", 0.0)
            .doc("Direction of displacement for a single field, in radians (0 is to the right)."),
        ParamSpec::choice("mode", &["shift", "refract"], "shift")
            .doc("shift moves by the field's value; refract moves along its slope, like light through rippled glass."),
        edges("extend"),
        LINEAR,
    ],
    run: displace,
};

fn displace(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let field = p.field("field").cloned().ok_or_else(|| Error::type_("displace: field is required"))?;
    let o = opts(p);
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let f = field.on_grid_of(layer).data;
    let dist = p.len_scalar("distance").on_grid_of(layer);
    let fy = p.field("field_y").map(|g| g.on_grid_of(layer).data);
    let (ca, sa) = (p.angle("angle").cos() as f32, p.angle("angle").sin() as f32);
    let refract = p.s("mode") == "refract";
    // For refraction, gradients are normalized so the steepest slope moves `distance`.
    let grad = |v: &[f32], x: usize, y: usize| -> (f32, f32) {
        let xl = x.saturating_sub(1);
        let xr = (x + 1).min(w - 1);
        let yu = y.saturating_sub(1);
        let yd = (y + 1).min(h - 1);
        (
            (v[y * w + xr] - v[y * w + xl]) / (xr - xl).max(1) as f32,
            (v[yd * w + x] - v[yu * w + x]) / (yd - yu).max(1) as f32,
        )
    };
    let norm = if refract {
        let gmax = par::map(h, |y| {
            (0..w).fold(0.0f32, |m, x| {
                let (gx, gy) = grad(&f, x, y);
                m.max((gx * gx + gy * gy).sqrt())
            })
        })
        .into_iter()
        .fold(1e-9f32, f32::max);
        1.0 / gmax
    } else {
        0.0
    };
    warp_fn(layer, o, |x, y| {
        let (i, j) = ((x as usize).min(w - 1), (y as usize).min(h - 1));
        let k = j * w + i;
        let d = dist[k];
        let (dx, dy) = if refract {
            let (gx, gy) = grad(&f, i, j);
            (-gx * norm * d, -gy * norm * d)
        } else if let Some(fy) = &fy {
            ((f[k] - 0.5) * 2.0 * d, (fy[k] - 0.5) * 2.0 * d)
        } else {
            let v = (f[k] - 0.5) * 2.0 * d;
            (v * ca, v * sa)
        };
        [x - dx, y - dy]
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// wave, ripple

/// Parallel waves.
pub const WAVE: OpSpec = OpSpec {
    name: "wave",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Bends the layer into parallel waves that travel along `angle`; pixels shift sideways by up to `amplitude`.",
    params: &[
        ParamSpec::length("amplitude", 10.0)
            .range(-1e6, 1e6)
            .sweep(0.0, 40.0)
            .doc("Largest sideways shift, in document units."),
        ParamSpec::length("wavelength", 120.0)
            .range(1e-6, 1e9)
            .sweep(30.0, 300.0)
            .doc("Distance between crests, in document units."),
        ParamSpec::angle("angle", 0.0)
            .sweep(0.0, std::f64::consts::PI)
            .doc("Direction the waves travel, in radians (0: crests are vertical lines)."),
        ParamSpec::float("phase", 0.0)
            .sweep(0.0, 1.0)
            .doc("Shift of the waves in turns (0..1 is one wavelength); animate it with t."),
        ParamSpec::choice("shape", &["sine", "triangle", "square"], "sine")
            .doc("Wave profile; square has softened corners."),
        edges("mirror"),
        LINEAR,
    ],
    run: wave,
};

fn wave_shape(shape: u8, s: f32) -> f32 {
    match shape {
        1 => {
            let t = (s / TAU).rem_euclid(1.0);
            1.0 - 4.0 * (t - 0.25).abs().min((t - 1.25).abs())
        }
        2 => (4.0 * s.sin()).tanh() / 4.0f32.tanh(),
        _ => s.sin(),
    }
}

fn wave(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let a = p.len("amplitude") as f32;
    let lam = p.len("wavelength") as f32;
    let (ca, sa) = (p.angle("angle").cos() as f32, p.angle("angle").sin() as f32);
    let ph = p.f("phase") as f32 * TAU;
    let shape = match p.s("shape") {
        "triangle" => 1,
        "square" => 2,
        _ => 0,
    };
    let o = opts(p);
    let layer = ctx.layer()?;
    let (ox, oy) = doc_to_px(layer, 0.0, 0.0);
    warp_fn(layer, o, |x, y| {
        let along = (x - ox) * ca + (y - oy) * sa;
        let d = a * wave_shape(shape, along / lam * TAU + ph);
        [x + sa * d, y - ca * d]
    });
    Ok(Value::None)
}

/// Concentric ripples.
pub const RIPPLE: OpSpec = OpSpec {
    name: "ripple",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Concentric ripples spreading from a point, like a stone dropped in water.",
    params: &[
        ParamSpec::length("amplitude", 6.0)
            .range(-1e6, 1e6)
            .sweep(0.0, 24.0)
            .doc("Largest radial shift, in document units."),
        ParamSpec::length("wavelength", 50.0)
            .range(1e-6, 1e9)
            .sweep(15.0, 150.0)
            .doc("Distance between rings, in document units."),
        ParamSpec::length("decay", 0.0)
            .optional()
            .range(1e-6, 1e9)
            .doc("Distance over which the ripples fade to about a third; none means no fading."),
        ParamSpec::float("phase", 0.0).doc("Shift of the rings in turns; animate it with t to make them travel."),
        CENTER,
        edges("mirror"),
        LINEAR,
    ],
    run: ripple,
};

fn ripple(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let a = p.len("amplitude") as f32;
    let lam = p.len("wavelength") as f32;
    let decay = p.is_set("decay").then(|| p.len("decay") as f32);
    let ph = p.f("phase") as f32 * TAU;
    let o = opts(p);
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (cx, cy) = center(p, layer, frame);
    warp_fn(layer, o, |x, y| {
        let (dx, dy) = (x - cx, y - cy);
        let r = (dx * dx + dy * dy).sqrt();
        if r < 1e-4 {
            return [x, y];
        }
        let mut d = a * (r / lam * TAU - ph).sin();
        if let Some(k) = decay {
            d *= (-r / k).exp();
        }
        // Fade in over the first wavelength so the center is not torn.
        d *= (r / lam).min(1.0);
        [x + dx / r * d, y + dy / r * d]
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// twirl, pinch, bulge, spherize

/// Swirl about a point.
pub const TWIRL: OpSpec = OpSpec {
    name: "twirl",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Swirls the layer about a point: most at the center, easing to none at `radius`.",
    params: &[
        ParamSpec::angle("angle", 1.5)
            .range(-1e3, 1e3)
            .sweep(-6.0, 6.0)
            .doc("Rotation at the center, in radians ('180deg' works too)."),
        RADIUS,
        CENTER,
        edges("extend"),
        LINEAR,
    ],
    run: twirl,
};

fn twirl(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let ang = p.angle("angle") as f32;
    let o = opts(p);
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (cx, cy, r0) = sweep_center(p, layer, frame);
    warp_fn(layer, o, |x, y| {
        let (dx, dy) = (x - cx, y - cy);
        let r = (dx * dx + dy * dy).sqrt();
        if r >= r0 {
            return [x, y];
        }
        let t = 1.0 - r / r0;
        let rot = -ang * t * t;
        let (s, c) = rot.sin_cos();
        [cx + dx * c - dy * s, cy + dx * s + dy * c]
    });
    Ok(Value::None)
}

const STRENGTH_01: ParamSpec =
    ParamSpec::float("strength", 0.5).range(0.0, 1.0).sweep(0.0, 1.0).doc("How strong, 0 (none) to 1.");

/// Pinch toward a point.
pub const PINCH: OpSpec = OpSpec {
    name: "pinch",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Pinches the layer toward a point, shrinking what is near it; the opposite of bulge.",
    params: &[STRENGTH_01, RADIUS, CENTER, edges("extend"), LINEAR],
    run: pinch,
};

/// Bulge away from a point.
pub const BULGE: OpSpec = OpSpec {
    name: "bulge",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Bulges the layer out from a point, magnifying what is near it like a lens; the opposite of pinch.",
    params: &[STRENGTH_01, RADIUS, CENTER, edges("extend"), LINEAR],
    run: bulge,
};

fn pinch(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    radial_power(ctx, p, -(p.f("strength") as f32))
}

fn bulge(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    radial_power(ctx, p, 1.6 * p.f("strength") as f32)
}

/// Radial rescale `r_s = r * exp(-k (1 - (r/R)^2)^2)`: smooth at the rim, fold-free
/// for `k >= -1`.
fn radial_power(ctx: &mut OpCtx, p: &Params, k: f32) -> Result<Value> {
    let o = opts(p);
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (cx, cy, r0) = sweep_center(p, layer, frame);
    warp_fn(layer, o, |x, y| {
        let (dx, dy) = (x - cx, y - cy);
        let rr = (dx * dx + dy * dy) / (r0 * r0);
        if rr >= 1.0 {
            return [x, y];
        }
        let u = 1.0 - rr;
        let s = (-k * u * u).exp();
        [cx + dx * s, cy + dy * s]
    });
    Ok(Value::None)
}

/// Wrap onto a sphere or cylinder.
pub const SPHERIZE: OpSpec = OpSpec {
    name: "spherize",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Wraps the layer around a sphere (or a cylinder) seen face on. Negative strength curves it the other way, like the inside of a bowl.",
    params: &[
        ParamSpec::float("strength", 1.0).range(-1.0, 1.0).sweep(-1.0, 1.0).doc("-1 (concave) to 1 (a full sphere)."),
        RADIUS,
        CENTER,
        ParamSpec::choice("shape", &["sphere", "horizontal", "vertical"], "sphere")
            .doc("sphere, or a cylinder curving left-right (horizontal) or up-down (vertical)."),
        edges("extend"),
        LINEAR,
    ],
    run: spherize,
};

fn spherize(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let s = p.f("strength") as f32;
    let shape = p.s("shape").to_string();
    let o = opts(p);
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (cx, cy, r0) = sweep_center(p, layer, frame);
    let remap = move |rho: f32| -> f32 {
        let f = if s >= 0.0 { rho.min(1.0).asin() / (PI / 2.0) } else { (rho * PI / 2.0).sin() };
        rho + (f - rho) * s.abs()
    };
    warp_fn(layer, o, |x, y| {
        let (dx, dy) = (x - cx, y - cy);
        match shape.as_str() {
            "horizontal" => {
                let rho = dx.abs() / r0;
                if rho >= 1.0 { [x, y] } else { [cx + dx.signum() * remap(rho) * r0, y] }
            }
            "vertical" => {
                let rho = dy.abs() / r0;
                if rho >= 1.0 { [x, y] } else { [x, cy + dy.signum() * remap(rho) * r0] }
            }
            _ => {
                let r = (dx * dx + dy * dy).sqrt();
                let rho = r / r0;
                if rho >= 1.0 || r < 1e-6 {
                    return [x, y];
                }
                let k = remap(rho) / rho;
                [cx + dx * k, cy + dy * k]
            }
        }
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// polar

/// Rectangular to polar coordinates and back.
pub const POLAR: OpSpec = OpSpec {
    name: "polar",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Bends the layer between rectangular and polar coordinates. to_polar rolls the image into a disc (top edge at the center, left-right becomes around); to_rect unrolls a disc into a strip.",
    params: &[
        ParamSpec::choice("mode", &["to_polar", "to_rect"], "to_polar").doc("to_polar or to_rect (the inverse)."),
        RADIUS,
        CENTER,
        edges("transparent"),
        LINEAR,
    ],
    run: polar,
};

fn polar(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let to_polar = p.s("mode") == "to_polar";
    let mut o = opts(p);
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (cx, cy, r0) = sweep_center(p, layer, frame);
    let (w, h) = (layer.width as f32, layer.height as f32);
    if to_polar {
        // Around the circle wraps seamlessly.
        o.edges_x = Edges::Wrap;
        let skip_outer = o.edges_y == Edges::Transparent;
        let r_lim2 = (r0 + 2.0) * (r0 + 2.0);
        let inv_tau_w = w / TAU;
        let inv_r0_h = h / r0;
        warp_fn(layer, o, |x, y| {
            let (dx, dy) = (x - cx, y - cy);
            let r2 = dx * dx + dy * dy;
            if skip_outer && r2 > r_lim2 {
                return [f32::NAN, f32::NAN];
            }
            let r = r2.sqrt();
            let mut th = dx.atan2(-dy);
            if th < 0.0 {
                th += TAU;
            }
            [th * inv_tau_w, r * inv_r0_h]
        });
    } else {
        let tau_over_w = TAU / w;
        let r0_over_h = r0 / h;
        warp_fn(layer, o, |x, y| {
            let (s, c) = (x * tau_over_w).sin_cos();
            let r = y * r0_over_h;
            [cx + r * s, cy - r * c]
        });
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// perspective

/// Four-corner perspective warp.
pub const PERSPECTIVE: OpSpec = OpSpec {
    name: "perspective",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Moves the layer's four corners to four points, with true perspective in between (straight lines stay straight).",
    params: &[
        ParamSpec::new("corners", doodla_core::op::ParamKind::Points, doodla_core::op::DefaultValue::Required)
            .doc("Where the top-left, top-right, bottom-right and bottom-left corners go, as four (x, y) points in document units."),
        edges("transparent"),
        LINEAR,
    ],
    run: perspective,
};

/// The homography taking the unit square's corners (0,0), (1,0), (1,1), (0,1) to `q`.
fn square_to_quad(q: [[f64; 2]; 4]) -> [f64; 9] {
    let [p0, p1, p2, p3] = q;
    let sx = p0[0] - p1[0] + p2[0] - p3[0];
    let sy = p0[1] - p1[1] + p2[1] - p3[1];
    let (dx1, dy1) = (p1[0] - p2[0], p1[1] - p2[1]);
    let (dx2, dy2) = (p3[0] - p2[0], p3[1] - p2[1]);
    let (g, hh) = if sx.abs() < 1e-12 && sy.abs() < 1e-12 {
        (0.0, 0.0)
    } else {
        // Zero when the last three corners are in a line: no homography (NaN).
        let den = dx1 * dy2 - dx2 * dy1;
        if den.abs() < 1e-12 {
            return [f64::NAN; 9];
        }
        ((sx * dy2 - dx2 * sy) / den, (dx1 * sy - sx * dy1) / den)
    };
    [
        p1[0] - p0[0] + g * p1[0],
        p3[0] - p0[0] + hh * p3[0],
        p0[0],
        p1[1] - p0[1] + g * p1[1],
        p3[1] - p0[1] + hh * p3[1],
        p0[1],
        g,
        hh,
        1.0,
    ]
}

fn invert3(m: [f64; 9]) -> Option<[f64; 9]> {
    let [a, b, c, d, e, f, g, h, i] = m;
    let co = [e * i - f * h, -(d * i - f * g), d * h - e * g];
    let det = a * co[0] + b * co[1] + c * co[2];
    if !(det.abs() >= 1e-18) {
        return None;
    }
    let k = 1.0 / det;
    Some([
        co[0] * k,
        -(b * i - c * h) * k,
        (b * f - c * e) * k,
        co[1] * k,
        (a * i - c * g) * k,
        -(a * f - c * d) * k,
        co[2] * k,
        -(a * h - b * g) * k,
        (a * e - b * d) * k,
    ])
}

fn perspective(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let Value::Points(pts) = p.get("corners") else {
        return Err(Error::type_("perspective: corners must be four (x, y) points"));
    };
    if pts.len() != 4 {
        return Err(Error::value(format!("perspective: corners needs exactly 4 points, got {}", pts.len())));
    }
    let o = opts(p);
    let transparent = o.edges_x == Edges::Transparent;
    let layer = ctx.layer()?;
    let q = [0, 1, 2, 3].map(|i| {
        let (x, y) = doc_to_px(layer, pts[i][0], pts[i][1]);
        [x as f64, y as f64]
    });
    let degenerate = || Error::value("perspective: the corners are degenerate (three of them in a line, or crossed)");
    let m = square_to_quad(q);
    if !m.iter().all(|v| v.is_finite()) {
        return Err(degenerate());
    }
    let inv = invert3(m).filter(|m| m.iter().all(|v| v.is_finite())).ok_or_else(degenerate)?;
    let (w, h) = (layer.width as f64, layer.height as f64);
    warp_fn(layer, o, |x, y| {
        let (x, y) = (x as f64, y as f64);
        let z = inv[6] * x + inv[7] * y + inv[8];
        if z <= 1e-12 {
            return [f32::NAN; 2];
        }
        let u = (inv[0] * x + inv[1] * y + inv[2]) / z;
        let v = (inv[3] * x + inv[4] * y + inv[5]) / z;
        if transparent && !(-0.01..=1.01).contains(&u) || transparent && !(-0.01..=1.01).contains(&v) {
            return [f32::NAN; 2];
        }
        [(u * w) as f32, (v * h) as f32]
    });
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// mesh warp

/// Smooth warp through a grid of control points.
pub const MESH_WARP: OpSpec = OpSpec {
    name: "mesh_warp",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Warps the layer through a grid of control points with smooth curves between them. Give `points` row by row ((cols + 1) * (rows + 1) of them, where each grid point should go), or leave it out for a random organic warp of size `jitter`.",
    params: &[
        ParamSpec::new("points", doodla_core::op::ParamKind::Points, doodla_core::op::DefaultValue::None)
            .doc("Destination of each grid point in document units, row by row from the top-left."),
        ParamSpec::int("cols", 3).range(1.0, 64.0).doc("Grid cells across."),
        ParamSpec::int("rows", 3).range(1.0, 64.0).doc("Grid cells down."),
        ParamSpec::length("jitter", 40.0)
            .range(0.0, 1e6)
            .sweep(0.0, 120.0)
            .doc("Without points: how far each inner grid point wanders at random, in document units."),
        ParamSpec::seed("seed").doc("Random seed for the jitter; defaults to the program seed."),
        edges("transparent"),
        LINEAR,
    ],
    run: mesh_warp,
};

/// Catmull-Rom interpolation of four points.
#[inline]
fn cr(p0: [f32; 2], p1: [f32; 2], p2: [f32; 2], p3: [f32; 2], t: f32) -> [f32; 2] {
    let t2 = t * t;
    let t3 = t2 * t;
    let w = [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2];
    [
        w[0] * p0[0] + w[1] * p1[0] + w[2] * p2[0] + w[3] * p3[0],
        w[0] * p0[1] + w[1] * p1[1] + w[2] * p2[1] + w[3] * p3[1],
    ]
}

/// Grid point `(i, j)`, extrapolated linearly one step beyond the border.
fn ghost(ctrl: &[[f32; 2]], gw: usize, gh: usize, i: isize, j: isize) -> [f32; 2] {
    let (lw, lh) = (gw as isize - 1, gh as isize - 1);
    let lin = |a: [f32; 2], b: [f32; 2]| [2.0 * a[0] - b[0], 2.0 * a[1] - b[1]];
    if i < 0 {
        return lin(ghost(ctrl, gw, gh, 0, j), ghost(ctrl, gw, gh, 1.min(lw), j));
    }
    if i > lw {
        return lin(ghost(ctrl, gw, gh, lw, j), ghost(ctrl, gw, gh, (lw - 1).max(0), j));
    }
    if j < 0 {
        return lin(ghost(ctrl, gw, gh, i, 0), ghost(ctrl, gw, gh, i, 1.min(lh)));
    }
    if j > lh {
        return lin(ghost(ctrl, gw, gh, i, lh), ghost(ctrl, gw, gh, i, (lh - 1).max(0)));
    }
    ctrl[j as usize * gw + i as usize]
}

/// A triangle in destination pixels with source positions at its corners.
struct Tri {
    d: [[f32; 2]; 3],
    s: [[f32; 2]; 3],
    y0: f32,
    y1: f32,
}

/// The mesh (`nu x nv` vertices) with one more ring of vertices all round, each far
/// out along the mesh's own border direction (destination and source alike), so the
/// map continues smoothly past the mesh and covers the whole layer. Returns the
/// `(nu + 2) x (nv + 2)` grids.
fn with_outer_ring(
    nu: usize,
    nv: usize,
    dst: &[[f32; 2]],
    src: &[[f32; 2]],
    w: usize,
    h: usize,
) -> (Vec<[f32; 2]>, Vec<[f32; 2]>) {
    let (eu, ev) = (nu + 2, nv + 2);
    let at = |g: &[[f32; 2]], u: usize, v: usize| g[v * nu + u];
    // The shortest destination step along the border sets how far to extrapolate.
    let mut step = f32::INFINITY;
    let mut note = |a: [f32; 2], b: [f32; 2]| step = step.min(((a[0] - b[0]).powi(2) + (a[1] - b[1]).powi(2)).sqrt());
    for v in 0..nv {
        note(at(dst, 0, v), at(dst, 1, v));
        note(at(dst, nu - 1, v), at(dst, nu - 2, v));
    }
    for u in 0..nu {
        note(at(dst, u, 0), at(dst, u, 1));
        note(at(dst, u, nv - 1), at(dst, u, nv - 2));
    }
    let k = (2.0 * (w + h) as f32 / step.max(0.25)).min(1e5);
    let mut out = [vec![[0.0f32; 2]; eu * ev], vec![[0.0f32; 2]; eu * ev]];
    for (g, o) in [dst, src].into_iter().zip(out.iter_mut()) {
        for ev_i in 0..ev {
            for eu_i in 0..eu {
                let u = eu_i.clamp(1, nu) - 1;
                let v = ev_i.clamp(1, nv) - 1;
                let p = at(g, u, v);
                let mut q = p;
                let mut push = |n: [f32; 2]| {
                    q[0] += (p[0] - n[0]) * k;
                    q[1] += (p[1] - n[1]) * k;
                };
                if eu_i == 0 {
                    push(at(g, 1, v));
                } else if eu_i == eu - 1 {
                    push(at(g, nu - 2, v));
                }
                if ev_i == 0 {
                    push(at(g, u, 1));
                } else if ev_i == ev - 1 {
                    push(at(g, u, nv - 2));
                }
                o[ev_i * eu + eu_i] = q;
            }
        }
    }
    let [d, s] = out;
    (d, s)
}

/// Rasterizes a forward mesh (destination and source per vertex, `nu x nv` vertices)
/// into an inverse map, later triangles on top. With `ring`, the outermost ring of
/// cells is drawn first, beneath everything else.
fn rasterize_mesh(
    w: usize,
    h: usize,
    nu: usize,
    nv: usize,
    dst: &[[f32; 2]],
    src: &[[f32; 2]],
    ring: bool,
) -> Vec<[f32; 2]> {
    let mut tris = Vec::with_capacity((nu - 1) * (nv - 1) * 2);
    let on_ring = |i: usize, j: usize| i == 0 || j == 0 || i == nu - 2 || j == nv - 2;
    let cells = (0..nv - 1).flat_map(|j| (0..nu - 1).map(move |i| (i, j)));
    let order: Vec<(usize, usize)> = if ring {
        cells.clone().filter(|&(i, j)| on_ring(i, j)).chain(cells.filter(|&(i, j)| !on_ring(i, j))).collect()
    } else {
        cells.collect()
    };
    for (i, j) in order {
        let k = [j * nu + i, j * nu + i + 1, (j + 1) * nu + i + 1, (j + 1) * nu + i];
        for t in [[k[0], k[1], k[2]], [k[0], k[2], k[3]]] {
            let d = t.map(|v| dst[v]);
            let s = t.map(|v| src[v]);
            let y0 = d.iter().fold(f32::INFINITY, |m, p| m.min(p[1]));
            let y1 = d.iter().fold(f32::NEG_INFINITY, |m, p| m.max(p[1]));
            tris.push(Tri { d, s, y0, y1 });
        }
    }
    let mut map = vec![[f32::NAN; 2]; w * h];
    const BAND: usize = 16;
    par::bands_mut(&mut map, w, BAND, |by, band| {
        let rows = band.len() / w;
        let (b0, b1) = (by as f32, (by + rows) as f32);
        for t in tris.iter().filter(|t| t.y1 >= b0 - 0.5 && t.y0 <= b1 + 0.5) {
            let [a, b, c] = t.d;
            let area = (b[0] - a[0]) * (c[1] - a[1]) - (b[1] - a[1]) * (c[0] - a[0]);
            if area.abs() < 1e-9 {
                continue;
            }
            let inv = 1.0 / area;
            let xmin = a[0].min(b[0]).min(c[0]).floor().max(0.0) as usize;
            let xmax = (a[0].max(b[0]).max(c[0]).ceil().max(0.0) as usize).min(w);
            let ymin = (t.y0.floor().max(b0)) as usize;
            let ymax = (t.y1.ceil().min(b1)).max(0.0) as usize;
            for y in ymin..ymax {
                let py = y as f32 + 0.5;
                let row = &mut band[(y - by) * w..(y - by + 1) * w];
                for (x, out) in row.iter_mut().enumerate().take(xmax).skip(xmin) {
                    let px = x as f32 + 0.5;
                    let w0 = ((b[0] - px) * (c[1] - py) - (b[1] - py) * (c[0] - px)) * inv;
                    let w1 = ((c[0] - px) * (a[1] - py) - (c[1] - py) * (a[0] - px)) * inv;
                    let w2 = 1.0 - w0 - w1;
                    const E: f32 = -1e-4;
                    if w0 >= E && w1 >= E && w2 >= E {
                        let s = t.s;
                        *out = [w0 * s[0][0] + w1 * s[1][0] + w2 * s[2][0], w0 * s[0][1] + w1 * s[1][1] + w2 * s[2][1]];
                    }
                }
            }
        }
    });
    map
}

fn mesh_warp(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let cols = p.i("cols") as usize;
    let rows = p.i("rows") as usize;
    let o = opts(p);
    let seed = p.seed("seed");
    let jitter = p.len("jitter") as f32;
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    // The grid spans the document (`frame`), in this layer's pixels.
    let (fx0, fy0, fw, fh) = frame_px(layer, frame);
    let (gw, gh) = (cols + 1, rows + 1);
    let mut ctrl: Vec<[f32; 2]> = match p.get("points") {
        Value::Points(pts) => {
            if pts.len() != gw * gh {
                return Err(Error::value(format!(
                    "mesh_warp: a {cols} x {rows} grid needs {} points ((cols + 1) * (rows + 1)), got {}",
                    gw * gh,
                    pts.len()
                )));
            }
            pts.iter()
                .map(|q| {
                    let (x, y) = doc_to_px(layer, q[0], q[1]);
                    [x, y]
                })
                .collect()
        }
        _ => Vec::new(),
    };
    if ctrl.is_empty() {
        for j in 0..gh {
            for i in 0..gw {
                let base = [fx0 + i as f32 / cols as f32 * fw, fy0 + j as f32 / rows as f32 * fh];
                let inner = i > 0 && j > 0 && i < cols && j < rows;
                let (jx, jy) = if inner {
                    let hh = doodla_core::rng::hash3(seed, i as i64, j as i64, 17);
                    let a = doodla_core::rng::unit_f32(hh) * TAU;
                    let r = doodla_core::rng::unit_f32(doodla_core::rng::mix64(hh)).sqrt() * jitter;
                    (a.cos() * r, a.sin() * r)
                } else {
                    (0.0, 0.0)
                };
                ctrl.push([base[0] + jx, base[1] + jy]);
            }
        }
    }
    // Ghost points by linear extrapolation keep the border smooth.
    let at = |i: isize, j: isize| ghost(&ctrl, gw, gh, i, j);
    // Subdivide each cell finely enough that the curves look smooth.
    let cell_px = (fw / cols as f32).max(fh / rows as f32);
    let sub = ((cell_px / 6.0).ceil() as usize).clamp(2, 48);
    let (nu, nv) = (cols * sub + 1, rows * sub + 1);
    let mut dst = vec![[0.0f32; 2]; nu * nv];
    let mut src = vec![[0.0f32; 2]; nu * nv];
    for v in 0..nv {
        let (cj, tv) = ((v / sub).min(rows - 1), (v as f32 / sub as f32) - (v / sub).min(rows - 1) as f32);
        for u in 0..nu {
            let (ci, tu) = ((u / sub).min(cols - 1), (u as f32 / sub as f32) - (u / sub).min(cols - 1) as f32);
            let (ci, cj) = (ci as isize, cj as isize);
            let row = |jj: isize| cr(at(ci - 1, jj), at(ci, jj), at(ci + 1, jj), at(ci + 2, jj), tu);
            dst[v * nu + u] = cr(row(cj - 1), row(cj), row(cj + 1), row(cj + 2), tv);
            src[v * nu + u] = [fx0 + u as f32 / (nu - 1) as f32 * fw, fy0 + v as f32 / (nv - 1) as f32 * fh];
        }
    }
    // With an edge mode other than transparent, the map continues past the mesh so
    // that what lies outside it follows the edge mode too.
    let map = if o.edges_x == Edges::Transparent {
        rasterize_mesh(w, h, nu, nv, &dst, &src, false)
    } else {
        let (d2, s2) = with_outer_ring(nu, nv, &dst, &src, w, h);
        rasterize_mesh(w, h, nu + 2, nv + 2, &d2, &s2, true)
    };
    warp_map(layer, o, &map);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// lens, kaleidoscope, mirror, offset

/// Barrel and pincushion distortion.
pub const LENS_DISTORTION: OpSpec = OpSpec {
    name: "lens_distortion",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Lens distortion: positive strength bows straight lines outward (barrel, like a wide or fisheye lens), negative pulls them in (pincushion).",
    params: &[
        ParamSpec::float("strength", 0.5)
            .range(-1.0, 1.0)
            .sweep(-1.0, 1.0)
            .doc("-1 (pincushion) to 1 (strong barrel)."),
        ParamSpec::bool("fit", true).doc("Scale so the corners stay at the corners (no empty edges)."),
        CENTER,
        edges("transparent"),
        LINEAR,
    ],
    run: lens_distortion,
};

fn lens_distortion(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let s = p.f("strength") as f32;
    let k = if s >= 0.0 { 0.6 * s } else { 0.3 * s };
    let o = opts(p);
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (cx, cy) = center(p, layer, frame);
    let (_, _, fw, fh) = frame_px(layer, frame);
    let (hw, hh) = (fw / 2.0, fh / 2.0);
    let r0 = (hw * hw + hh * hh).sqrt().max(1e-3);
    // Barrel keeps the corners; pincushion keeps the middle of the nearer edges.
    let rm = hw.min(hh) / r0;
    let fit = match (p.b("fit"), k >= 0.0) {
        (false, _) => 1.0,
        (true, true) => 1.0 / (1.0 + k),
        (true, false) => 1.0 / (1.0 + k * rm * rm),
    };
    warp_fn(layer, o, |x, y| {
        let (dx, dy) = ((x - cx) / r0, (y - cy) / r0);
        let rr = dx * dx + dy * dy;
        let f = (1.0 + k * rr) * fit;
        [cx + dx * f * r0, cy + dy * f * r0]
    });
    Ok(Value::None)
}

/// Mirrored wedges about a point.
pub const KALEIDOSCOPE: OpSpec = OpSpec {
    name: "kaleidoscope",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Kaleidoscope: one wedge of the layer is mirrored around a point to fill the circle.",
    params: &[
        ParamSpec::int("segments", 8)
            .range(2.0, 64.0)
            .sweep(4.0, 16.0)
            .doc("Number of wedges around the circle (even numbers look most natural)."),
        ParamSpec::angle("angle", 0.0).doc("Rotation of the mirror lines, in radians."),
        ParamSpec::angle("source_angle", 0.0)
            .doc("Which part of the layer the wedge is taken from, as an angle in radians."),
        ParamSpec::float("zoom", 1.0).range(0.01, 100.0).sweep(0.5, 3.0).doc("Magnification of the source wedge."),
        CENTER,
        edges("mirror"),
        LINEAR,
    ],
    run: kaleidoscope,
};

fn kaleidoscope(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let n = p.i("segments") as f32;
    let rot = p.angle("angle") as f32;
    let src_rot = p.angle("source_angle") as f32;
    let zoom = p.f("zoom") as f32;
    let o = opts(p);
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (cx, cy) = center(p, layer, frame);
    let wedge = TAU / n;
    warp_fn(layer, o, |x, y| {
        let (dx, dy) = (x - cx, y - cy);
        let r = (dx * dx + dy * dy).sqrt() / zoom;
        let mut t = (dy.atan2(dx) - rot).rem_euclid(wedge);
        if t > wedge / 2.0 {
            t = wedge - t;
        }
        let a = t + src_rot + rot;
        [cx + r * a.cos(), cy + r * a.sin()]
    });
    Ok(Value::None)
}

/// Mirror one half onto the other.
pub const MIRROR: OpSpec = OpSpec {
    name: "mirror",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Reflects one half of the layer onto the other: left onto right (vertical axis), top onto bottom (horizontal axis), or the top-left quarter into all four.",
    params: &[
        ParamSpec::choice("axis", &["vertical", "horizontal", "both"], "vertical")
            .doc("The mirror line: vertical, horizontal, or both."),
        ParamSpec::bool("flip", false).doc("Keep the other half instead (right or bottom)."),
        CENTER,
        edges("mirror"),
        LINEAR,
    ],
    run: mirror,
};

fn mirror(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let axis = p.s("axis").to_string();
    let flip = p.b("flip");
    let o = opts(p);
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (cx, cy) = center(p, layer, frame);
    let (vx, vy) = (axis != "horizontal", axis != "vertical");
    warp_fn(layer, o, |x, y| {
        let fold = |v: f32, c: f32| if (v > c) != flip { 2.0 * c - v } else { v };
        [if vx { fold(x, cx) } else { x }, if vy { fold(y, cy) } else { y }]
    });
    Ok(Value::None)
}

/// Shift with wrap-around.
pub const OFFSET: OpSpec = OpSpec {
    name: "offset",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Shifts the layer by (dx, dy); give at least one of them. By default what leaves one side comes back on the other, which is how to check a tile's seams: layer.offset(dx=layer.width / 2, dy=layer.height / 2).",
    params: &[
        ParamSpec::length("dx", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .sweep(0.0, 500.0)
            .doc("Shift to the right, in document units (0 when only dy is given)."),
        ParamSpec::length("dy", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .sweep(0.0, 500.0)
            .doc("Shift down, in document units (0 when only dx is given)."),
        edges("wrap"),
        LINEAR,
    ],
    run: offset,
};

fn offset(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    if !p.is_set("dx") && !p.is_set("dy") {
        return Err(doodla_core::Error::type_("offset() needs dx=, dy= or both: how far to shift the layer"));
    }
    let d = p.density();
    let (dx, dy) = ((p.f_or("dx", 0.0) * d) as f32, (p.f_or("dy", 0.0) * d) as f32);
    let o = opts(p);
    let layer = ctx.layer()?;
    warp_fn(layer, o, |x, y| [x - dx, y - dy]);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// turbulence and flow

/// The phase of a stride-`step` grid lined up with the document's pixel lattice: grid
/// node `i` sits at layer pixel coordinate `i * step - phase` (see [`doc_px_origin`]),
/// so a region render samples the same points as the full render.
fn grid_phase(layer: &Layer, step: usize) -> (usize, usize) {
    let (ox, oy) = doc_px_origin(layer);
    let s = step.max(1) as i64;
    (ox.rem_euclid(s) as usize, oy.rem_euclid(s) as usize)
}

/// A vector field sampled every `step` pixels, at layer pixel coordinates
/// `i * step + 0.5 - phase`.
struct VecGrid<'a> {
    vec: &'a [[f32; 2]],
    vw: usize,
    vh: usize,
    step: f32,
    phase: (f32, f32),
}

impl VecGrid<'_> {
    #[inline]
    fn look(&self, x: f32, y: f32) -> [f32; 2] {
        let inv = 1.0 / self.step;
        let gx = ((x - 0.5 + self.phase.0) * inv).clamp(0.0, (self.vw - 1) as f32);
        let gy = ((y - 0.5 + self.phase.1) * inv).clamp(0.0, (self.vh - 1) as f32);
        let (i, j) = (gx as usize, gy as usize);
        let (i1, j1) = ((i + 1).min(self.vw - 1), (j + 1).min(self.vh - 1));
        let (tx, ty) = (gx - i as f32, gy - j as f32);
        let v = self.vec;
        let (a, b, c, d) = (v[j * self.vw + i], v[j * self.vw + i1], v[j1 * self.vw + i], v[j1 * self.vw + i1]);
        let top0 = a[0] + (b[0] - a[0]) * tx;
        let bot0 = c[0] + (d[0] - c[0]) * tx;
        let top1 = a[1] + (b[1] - a[1]) * tx;
        let bot1 = c[1] + (d[1] - c[1]) * tx;
        [top0 + (bot0 - top0) * ty, top1 + (bot1 - top1) * ty]
    }
}

/// Traces each pixel backward through `field` with midpoint RK2 steps, for `dist`
/// pixels (per pixel), and returns the source warp map. Tracing runs on a grid of
/// stride `t_step` phased by `phase`, interpolated between; `max_dist` sets the steps.
#[allow(clippy::too_many_arguments)]
fn trace_grid(
    w: usize,
    h: usize,
    field: &VecGrid,
    t_step: usize,
    phase: (usize, usize),
    dist: &[f32],
    max_dist: f32,
) -> Vec<[f32; 2]> {
    let steps = ((max_dist / 8.0).ceil() as usize).clamp(1, 12);
    let (gw, gh) = ((w + phase.0) / t_step + 2, (h + phase.1) / t_step + 2);
    let mut g = vec![[0.0f32; 2]; gw * gh];
    par::rows_mut(&mut g, gw, |j, row| {
        let yc = (t_step * j) as isize - phase.1 as isize;
        let y = yc as f32;
        let yi = yc.clamp(0, h as isize - 1) as usize;
        for (i, out) in row.iter_mut().enumerate() {
            let xc = (t_step * i) as isize - phase.0 as isize;
            let x = xc as f32;
            let xi = xc.clamp(0, w as isize - 1) as usize;
            let (mut px, mut py) = (x, y);
            let ds = -dist[yi * w + xi] / steps as f32;
            for _ in 0..steps {
                let v = field.look(px, py);
                let m = field.look(px + v[0] * ds * 0.5, py + v[1] * ds * 0.5);
                px += m[0] * ds;
                py += m[1] * ds;
            }
            *out = [px - x, py - y];
        }
    });
    let inv_ts = 1.0 / t_step as f32;
    let (phx, phy) = (phase.0 as f32, phase.1 as f32);
    let mut map = vec![[0.0f32; 2]; w * h];
    par::rows_mut(&mut map, w, |y, row| {
        let fy = (y as f32 + 0.5 + phy) * inv_ts;
        let j = fy as usize;
        let ty = fy - j as f32;
        let r0 = &g[j * gw..(j + 1) * gw];
        let r1 = &g[(j + 1) * gw..(j + 2) * gw];
        let py = y as f32 + 0.5;
        for (x, out) in row.iter_mut().enumerate() {
            let fx = (x as f32 + 0.5 + phx) * inv_ts;
            let i = fx as usize;
            let tx = fx - i as f32;
            let (a, b, c, d) = (r0[i], r0[i + 1], r1[i], r1[i + 1]);
            let ox = (a[0] + (b[0] - a[0]) * tx) * (1.0 - ty) + (c[0] + (d[0] - c[0]) * tx) * ty;
            let oy = (a[1] + (b[1] - a[1]) * tx) * (1.0 - ty) + (c[1] + (d[1] - c[1]) * tx) * ty;
            *out = [x as f32 + 0.5 + ox, py + oy];
        }
    });
    map
}

/// Evaluates `f` at layer pixel coordinates on a stride-`step` grid phased by `phase`
/// (node `i` at `i * step - phase`) and returns `(grid, gw, gh)`.
fn eval_coarse<const N: usize>(
    w: usize,
    h: usize,
    step: usize,
    phase: (usize, usize),
    f: impl Fn(f64, f64) -> [f32; N] + Sync + Send,
) -> (Vec<[f32; N]>, usize, usize) {
    let gw = (w + phase.0) / step + 2;
    let gh = (h + phase.1) / step + 2;
    let sf = step as f64;
    let mut g = vec![[0.0f32; N]; gw * gh];
    par::rows_mut(&mut g, gw, |j, row| {
        let y = sf * j as f64 - phase.1 as f64;
        for (i, out) in row.iter_mut().enumerate() {
            *out = f(sf * i as f64 - phase.0 as f64, y);
        }
    });
    (g, gw, gh)
}

/// Bilinear lookup of an [`eval_coarse`] grid at the center of pixel `(x, y)`.
#[inline]
fn coarse_at<const N: usize>(
    g: &[[f32; N]],
    gw: usize,
    step: usize,
    phase: (usize, usize),
    x: usize,
    y: usize,
) -> [f32; N] {
    let inv = 1.0 / step as f32;
    let fy = (y as f32 + 0.5 + phase.1 as f32) * inv;
    let fx = (x as f32 + 0.5 + phase.0 as f32) * inv;
    let (i, j) = (fx as usize, fy as usize);
    let (tx, ty) = (fx - i as f32, fy - j as f32);
    let (a, b, c, d) = (g[j * gw + i], g[j * gw + i + 1], g[(j + 1) * gw + i], g[(j + 1) * gw + i + 1]);
    let mut o = [0.0f32; N];
    for k in 0..N {
        let top = a[k] + (b[k] - a[k]) * tx;
        let bot = c[k] + (d[k] - c[k]) * tx;
        o[k] = top + (bot - top) * ty;
    }
    o
}

/// Noise-driven displacement.
pub const TURBULENT_DISPLACE: OpSpec = OpSpec {
    name: "turbulent_displace",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Displaces the layer with fractal noise. kind='noise' gives a rough, heat-haze wobble; kind='swirl' drags the image along smooth eddies like stirred liquid.",
    params: &[
        ParamSpec::length("distance", 20.0)
            .varying()
            .range(0.0, 1e6)
            .sweep(0.0, 80.0)
            .doc("How far pixels move, in document units, or a Field."),
        ParamSpec::length("scale", 150.0)
            .range(1e-6, 1e9)
            .sweep(30.0, 500.0)
            .doc("Size of the largest eddies, in document units."),
        ParamSpec::int("octaves", 4)
            .range(1.0, 10.0)
            .sweep(1.0, 8.0)
            .doc("Layers of finer detail (fewer are used when they would be smaller than a pixel)."),
        ParamSpec::float("roughness", 0.5).range(0.0, 1.0).sweep(0.2, 0.8).doc("How strong each finer octave is."),
        ParamSpec::choice("kind", &["noise", "swirl"], "noise").doc("noise (wobble) or swirl (liquid eddies)."),
        ParamSpec::float("phase", 0.0).doc("Moves through the noise in time; animate it with t."),
        ParamSpec::seed("seed").doc("Random seed; defaults to the program seed."),
        edges("mirror"),
        LINEAR,
    ],
    run: turbulent_displace,
};

fn turbulent_displace(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let scale = p.f("scale");
    let gain = p.f("roughness") as f32;
    let seed = p.seed("seed");
    let z = p.f("phase");
    let swirl = p.s("kind") == "swirl";
    let o = opts(p);
    let layer = ctx.layer()?;
    if layer.width == 0 || layer.height == 0 {
        return Ok(Value::None);
    }
    let scale_px = p.len("scale");
    // Every octave asked for, each kept as far as the pixels can show it; the grid
    // step follows the finest octave that fits above two pixels.
    let octaves = p.i("octaves") as f32;
    let fit = octaves_for(scale_px, octaves);
    let finest_px = scale_px / 2.0f64.powf((fit - 1.0).max(0.0) as f64);
    let step = if finest_px >= 12.0 { 4 } else { 2 };
    let amount = p.len_scalar("distance");
    let dist = amount.on_grid_of(layer);
    let (w, h) = (layer.width, layer.height);
    let density = layer.density;
    let (ox, oy) = layer.origin;
    let to_uv = move |x: f64, y: f64| ((ox + x / density) / scale, (oy + y / density) / scale);
    let nx = Noise::new(seed);
    let ny = Noise::new(seed ^ 0x5bd1_e995_1234_5678);
    let is_2d = z == 0.0;
    let phase = grid_phase(layer, step);
    if !swirl {
        let (g, gw, _) = eval_coarse(w, h, step, phase, |x, y| {
            let (u, v) = to_uv(x, y);
            if is_2d {
                [
                    nx.fbm2_px(NoiseKind::Gradient, u, v, octaves, scale_px, gain),
                    ny.fbm2_px(NoiseKind::Gradient, u + 31.7, v + 11.3, octaves, scale_px, gain),
                ]
            } else {
                [
                    nx.fbm3_px(NoiseKind::Gradient, u, v, z, octaves, scale_px, gain),
                    ny.fbm3_px(NoiseKind::Gradient, u + 31.7, v + 11.3, z, octaves, scale_px, gain),
                ]
            }
        });
        let mut map = vec![[0.0f32; 2]; w * h];
        par::rows_mut(&mut map, w, |y, row| {
            let drow = &dist[y * w..(y + 1) * w];
            let py = y as f32 + 0.5;
            for (x, out) in row.iter_mut().enumerate() {
                let [ox, oy] = coarse_at(&g, gw, step, phase, x, y);
                let dm = drow[x];
                *out = [x as f32 + 0.5 + ox * dm, py + oy * dm];
            }
        });
        warp_map(layer, o, &map);
        return Ok(Value::None);
    }
    // Swirl: trace along the curl of a noise potential (divergence free, so it stirs
    // rather than bunches). Its speed is normalized over the whole layer.
    let (g, gw, _) = eval_coarse(w, h, step, phase, |x, y| {
        let (u, v) = to_uv(x, y);
        // Curl doubles each octave's strength, so damp the finer ones to match.
        if is_2d {
            [nx.fbm2_px(NoiseKind::Simplex, u, v, octaves, scale_px, gain * 0.5)]
        } else {
            [nx.fbm3_px(NoiseKind::Simplex, u, v, z, octaves, scale_px, gain * 0.5)]
        }
    });
    let mut psi = vec![0.0f32; w * h];
    par::rows_mut(&mut psi, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            *o = coarse_at(&g, gw, step, phase, x, y)[0];
        }
    });
    let mut vec = vec![[0.0f32; 2]; w * h];
    par::rows_mut(&mut vec, w, |y, row| {
        let (yu, yd) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for (x, out) in row.iter_mut().enumerate() {
            let (xl, xr) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let gx = (psi[y * w + xr] - psi[y * w + xl]) / (xr - xl).max(1) as f32;
            let gy = (psi[yd * w + x] - psi[yu * w + x]) / (yd - yu).max(1) as f32;
            *out = [gy, -gx];
        }
    });
    let rms = (par::sum_f64(w * h, |i| (vec[i][0] * vec[i][0] + vec[i][1] * vec[i][1]) as f64) / (w * h) as f64)
        .sqrt()
        .max(1e-12) as f32;
    let inv_rms = 1.0 / rms;
    par::rows_mut(&mut vec, w, |_, row| {
        for v in row.iter_mut() {
            v[0] *= inv_rms;
            v[1] *= inv_rms;
        }
    });
    let hi = dist.iter().fold(0.0f32, |a, &b| a.max(b)) * 2.5;
    let field = VecGrid { vec: &vec, vw: w, vh: h, step: 1.0, phase: (0.0, 0.0) };
    let map = trace_grid(w, h, &field, 2, grid_phase(layer, 2), &dist, hi);
    warp_map(layer, o, &map);
    Ok(Value::None)
}

/// Push pixels along a flow.
pub const LIQUIFY: OpSpec = OpSpec {
    name: "liquify",
    family: "effects",
    kind: OpKind::Filter,
    doc: "Pushes pixels along a flow, like dragging a finger through wet paint: call it as liquify(flow=field), with a Field of directions (0..1 is a full turn; a noise field gives marbled swirls), or as liquify(path=points), a path the paint is dragged along.",
    params: &[
        ParamSpec::field("flow")
            .doc("Directions as a Field: 0 points right, 0.25 down, 0.5 left, 0.75 up, 1 right again."),
        ParamSpec::new("path", doodla_core::op::ParamKind::Points, doodla_core::op::DefaultValue::None)
            .doc("Instead of a flow field: points (x, y) of a stroke; pixels near it are dragged along it."),
        ParamSpec::length("distance", 30.0)
            .varying()
            .range(0.0, 1e6)
            .sweep(0.0, 120.0)
            .doc("How far pixels travel, in document units, or a Field."),
        ParamSpec::length("radius", 40.0)
            .range(1e-6, 1e9)
            .sweep(10.0, 150.0)
            .doc("With a path: how far from it the drag reaches, in document units."),
        edges("extend"),
        LINEAR,
    ],
    run: liquify,
};

/// A polyline segment: start, end, unit direction, length.
type Seg = ([f32; 2], [f32; 2], [f32; 2], f32);

/// Unit flow vectors (weighted) from a polyline on a `(vw x vh)` grid spaced by `step`
/// pixels and offset by `-phase`: each sample follows the tangent of the nearest
/// segment, fading with distance.
fn path_flow_grid(vw: usize, vh: usize, step: f32, phase: (f32, f32), pts: &[[f32; 2]], radius: f32) -> Vec<[f32; 2]> {
    let mut vec = vec![[0.0f32; 2]; vw * vh];
    let segs: Vec<Seg> = pts
        .windows(2)
        .filter_map(|s| {
            let d = [s[1][0] - s[0][0], s[1][1] - s[0][1]];
            let l = (d[0] * d[0] + d[1] * d[1]).sqrt();
            (l > 1e-6).then(|| (s[0], s[1], [d[0] / l, d[1] / l], l))
        })
        .collect();
    let reach = radius * 3.0;
    let reach2 = reach * reach;
    let inv_r2 = 1.0 / (radius * radius);
    par::rows_mut(&mut vec, vw, |y, row| {
        let py = y as f32 * step + 0.5 - phase.1;
        let near: Vec<&Seg> =
            segs.iter().filter(|s| py >= s.0[1].min(s.1[1]) - reach && py <= s.0[1].max(s.1[1]) + reach).collect();
        if near.is_empty() {
            return;
        }
        for (x, out) in row.iter_mut().enumerate() {
            let px = x as f32 * step + 0.5 - phase.0;
            let mut best = (f32::INFINITY, [0.0f32; 2]);
            for (a, _, t, l) in &near {
                let rel = [px - a[0], py - a[1]];
                let u = (rel[0] * t[0] + rel[1] * t[1]).clamp(0.0, *l);
                let q = [a[0] + t[0] * u - px, a[1] + t[1] * u - py];
                let d2 = q[0] * q[0] + q[1] * q[1];
                if d2 < best.0 {
                    best = (d2, *t);
                }
            }
            if best.0 < reach2 {
                let k = (-best.0 * inv_r2).exp();
                *out = [best.1[0] * k, best.1[1] * k];
            }
        }
    });
    vec
}

fn liquify(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let o = opts(p);
    let flow = p.field("flow").cloned();
    let path = match p.get("path") {
        Value::Points(pts) => Some(pts.clone()),
        _ => None,
    };
    let radius = p.len("radius") as f32;
    let frame = ctx.canvas;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    // The flow is sampled more coarsely on big documents (by the document's size, so a
    // region render samples it like the full render), on grids lined up with it.
    let (_, _, fw, fh) = frame_px(layer, frame);
    let v_step = if fw >= 256.0 && fh >= 256.0 {
        4usize
    } else if fw >= 64.0 && fh >= 64.0 {
        2
    } else {
        1
    };
    let vph = grid_phase(layer, v_step);
    let (vw, vh) = ((w + vph.0).div_ceil(v_step) + 1, (h + vph.1).div_ceil(v_step) + 1);
    let vsf = v_step as f32;
    let vphf = (vph.0 as f32, vph.1 as f32);
    let vec = match (flow, path) {
        (Some(f), _) => {
            let mut v = vec![[0.0f32; 2]; vw * vh];
            let (ox, oy) = layer.origin;
            let inv_d = 1.0 / layer.density;
            let v_step_f = v_step as f64;
            par::rows_mut(&mut v, vw, |y, row| {
                let dy = oy + (y as f64 * v_step_f + 0.5 - vph.1 as f64) * inv_d;
                for (x, out) in row.iter_mut().enumerate() {
                    let dx = ox + (x as f64 * v_step_f + 0.5 - vph.0 as f64) * inv_d;
                    let (s, c) = (f.sample(dx, dy) * TAU).sin_cos();
                    *out = [c, s];
                }
            });
            v
        }
        (None, Some(pts)) => {
            let px: Vec<[f32; 2]> = pts
                .iter()
                .map(|q| {
                    let (x, y) = doc_to_px(layer, q[0], q[1]);
                    [x, y]
                })
                .collect();
            path_flow_grid(vw, vh, vsf, vphf, &px, radius)
        }
        (None, None) => return Err(Error::type_("liquify needs a flow Field or a path of points")),
    };
    let distance = p.len_scalar("distance");
    let dist = distance.on_grid_of(layer);
    // Steps from the largest distance anywhere (not just on this layer).
    let hi = distance.bounds().1.max(0.0) as f32;
    let field = VecGrid { vec: &vec, vw, vh, step: vsf, phase: vphf };
    let t_step = v_step.clamp(2, 4);
    let map = trace_grid(w, h, &field, t_step, grid_phase(layer, t_step), &dist, hi);
    warp_map(layer, o, &map);
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Target};

    fn checker(n: usize) -> Layer {
        let mut l = Layer::new(n, n, 1.0);
        for y in 0..n {
            for x in 0..n {
                let v = (((x / 8) + (y / 8)) % 2) as f32;
                l.set_pixel(x, y, [v, v, v, 1.0]);
            }
        }
        l
    }

    fn call(name: &str, l: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call(name, Target::Layer(l), args, Env::default()).unwrap();
    }

    #[test]
    fn every_distortion_runs_and_keeps_alpha_sane() {
        let names = [
            "wave",
            "ripple",
            "twirl",
            "pinch",
            "bulge",
            "spherize",
            "polar",
            "lens_distortion",
            "kaleidoscope",
            "mirror",
            "offset",
            "turbulent_displace",
            "mesh_warp",
        ];
        for n in names {
            let mut l = checker(64);
            let args = if n == "offset" { vec![("dx", Value::Float(5.0))] } else { vec![] };
            call(n, &mut l, args);
            assert!(l.data.iter().all(|v| v.is_finite()), "{n}");
            assert!(l.data.chunks_exact(4).all(|p| (0.0..=1.0).contains(&p[3])), "{n}");
        }
    }

    #[test]
    fn offset_wraps_exactly() {
        let mut l = checker(64);
        let orig = l.clone();
        call("offset", &mut l, vec![("dx", Value::Float(8.0)), ("linear", Value::Bool(false))]);
        assert!((l.pixel(8, 0)[0] - orig.pixel(0, 0)[0]).abs() < 1e-5);
        assert!((l.pixel(0, 0)[0] - orig.pixel(56, 0)[0]).abs() < 1e-5);
    }

    #[test]
    fn perspective_identity_corners() {
        let mut l = checker(64);
        let orig = l.clone();
        let c = vec![[0.0, 0.0], [64.0, 0.0], [64.0, 64.0], [0.0, 64.0]];
        call("perspective", &mut l, vec![("corners", Value::Points(c)), ("linear", Value::Bool(false))]);
        for (a, b) in l.data.iter().zip(&orig.data) {
            assert!((a - b).abs() < 1e-3);
        }
    }

    #[test]
    fn mesh_identity_points() {
        let mut l = checker(64);
        let orig = l.clone();
        let mut pts = Vec::new();
        for j in 0..3 {
            for i in 0..3 {
                pts.push([i as f64 * 32.0, j as f64 * 32.0]);
            }
        }
        call(
            "mesh_warp",
            &mut l,
            vec![
                ("points", Value::Points(pts)),
                ("cols", Value::Int(2)),
                ("rows", Value::Int(2)),
                ("linear", Value::Bool(false)),
                ("edges", Value::Str("extend".into())),
            ],
        );
        let mut bad = 0;
        for (a, b) in l.data.iter().zip(&orig.data) {
            if (a - b).abs() > 1e-2 {
                bad += 1;
            }
        }
        assert!(bad == 0, "{bad}");
    }

    #[test]
    fn flows_on_empty_layers_do_nothing() {
        let mut l = Layer::new(0, 2, 1.0);
        call("liquify", &mut l, vec![("path", Value::Points(vec![[0.0, 0.0], [1.0, 0.0]]))]);
        call("turbulent_displace", &mut l, vec![("kind", Value::Str("swirl".into()))]);
        call("turbulent_displace", &mut l, vec![]);
        assert_eq!((l.width, l.height), (0, 2));
    }

    #[test]
    fn homography_maps_corners() {
        let q = [[10.0, 5.0], [90.0, 12.0], [70.0, 80.0], [3.0, 60.0]];
        let m = square_to_quad(q);
        for (k, (u, v)) in [(0.0, 0.0), (1.0, 0.0), (1.0, 1.0), (0.0, 1.0)].into_iter().enumerate() {
            let z = m[6] * u + m[7] * v + m[8];
            let x = (m[0] * u + m[1] * v + m[2]) / z;
            let y = (m[3] * u + m[4] * v + m[5]) / z;
            assert!((x - q[k][0]).abs() < 1e-9 && (y - q[k][1]).abs() < 1e-9);
        }
    }
}
