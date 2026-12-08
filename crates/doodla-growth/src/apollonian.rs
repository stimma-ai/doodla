//! Recursive Apollonian fractal circle gaskets generated via exact Soddy-Descartes
//! linear involution, with jewel, filled, rings and etched rendering styles.

use crate::fern::{lerp_oklab, shift_tone};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::rng::{hash2, unit_f64};
use doodla_core::{Color, Error, Result};
use doodla_vector::{Affine, Cap, FillRule, Join, Paint, Point, Polyline, StrokeStyle};
use std::f64::consts::TAU;

/// Hard upper bound on generated circles so extreme parameters stay bounded.
const MAX_CIRCLES: usize = 25_000;

/// Supported initial Apollonian gasket symmetries/arrangements.
pub const APOLLONIAN_KINDS: &[&str] = &["classic", "triad", "asymmetric", "spiral"];

/// Supported visual rendering styles.
pub const APOLLONIAN_STYLES: &[&str] = &["jewel", "filled", "rings", "etched"];

/// Apollonian circle gasket op.
pub const APOLLONIAN: OpSpec = OpSpec {
    name: "apollonian",
    family: "growth",
    kind: OpKind::Material,
    doc: "Draws a recursive Apollonian fractal circle gasket directly onto the layer using exact \
          Descartes circle tangency: classic (2-fold symmetric), triad (3-fold trefoil), asymmetric \
          (golden-ratio crescent), or spiral (nested crescent-within-circle fractal). Styled as \
          sculpted jewel enamel, flat filled discs, tapered concentric rings or double-line etched filigree.",
    params: &[
        ParamSpec::choice("arrangement", APOLLONIAN_KINDS, "classic")
            .doc("Initial circle arrangement: classic, triad, asymmetric or spiral."),
        ParamSpec::choice("style", APOLLONIAN_STYLES, "jewel")
            .doc("Visual style: jewel (shaded glossy discs), filled (crisp flat discs), rings (hollow tapered circles), or etched (fine double-ring filigree)."),
        ParamSpec::new("center", ParamKind::Any, DefaultValue::None)
            .doc("(x, y) center of the outer circle. Default: canvas center."),
        ParamSpec::length("radius", 0.0)
            .optional()
            .range(0.0, 1e6)
            .sweep(80.0, 230.0)
            .doc("Radius of the outer enclosing circle in document units. Default: 45% of the canvas's shorter side."),
        ParamSpec::length("min_radius", 1.4)
            .range(0.2, 500.0)
            .sweep(1.0, 12.0)
            .doc("Smallest circle radius to recurse down to, in document units."),
        ParamSpec::int("depth", 7)
            .range(1.0, 11.0)
            .sweep(2.0, 9.0)
            .doc("Maximum recursion depth (1..11)."),
        ParamSpec::angle("rotation", 0.0).doc("Rotation of the gasket in radians."),
        ParamSpec::color("color", "#1d3557").doc("Outer / largest circle color."),
        ParamSpec::color("accent", "#e0a458").doc("Inner / finest fractal circle color."),
        ParamSpec::color("stroke_color", "#f7f2e8").doc("Outline or etched ring color."),
        ParamSpec::length("stroke_width", 1.2)
            .range(0.0, 100.0)
            .sweep(0.0, 3.5)
            .doc("Base outline width for the outer circle; inner circles taper smoothly."),
        ParamSpec::float("progress", 1.0)
            .range(0.0, 1.0)
            .sweep(0.1, 1.0)
            .doc("Growth progress from 0 (empty) to 1 (all fractal gaps filled, largest first)."),
        ParamSpec::seed("seed"),
    ],
    run: apollonian_op,
};

/// A circle stored in curvature-weighted coordinates `(k, k*x, k*y)` so the
/// Soddy-Descartes reflection is purely linear with zero square roots.
#[derive(Clone, Copy, Debug)]
struct DCircle {
    k: f64,
    kx: f64,
    ky: f64,
    depth: u32,
}

impl DCircle {
    fn from_cr(x: f64, y: f64, r: f64, signed_outer: bool, depth: u32) -> Self {
        let k = if signed_outer { -1.0 / r } else { 1.0 / r };
        Self { k, kx: k * x, ky: k * y, depth }
    }

    #[inline]
    fn center(self) -> [f64; 2] {
        [self.kx / self.k, self.ky / self.k]
    }

    #[cfg(test)]
    #[inline]
    fn radius(self) -> f64 {
        1.0 / self.k.abs()
    }

    /// Exact linear Soddy-Descartes flip of `old` across mutually tangent `(a, b, c)`.
    #[inline]
    fn flip(a: Self, b: Self, c: Self, old: Self, depth: u32) -> Self {
        Self {
            k: 2.0 * (a.k + b.k + c.k) - old.k,
            kx: 2.0 * (a.kx + b.kx + c.kx) - old.kx,
            ky: 2.0 * (a.ky + b.ky + c.ky) - old.ky,
            depth,
        }
    }
}

/// Output circle in document units.
#[derive(Clone, Copy, Debug)]
struct OutCircle {
    c: [f64; 2],
    r: f64,
    depth: u32,
}

/// Builds the closed-form Descartes quadruple for two inner circles tangent on a
/// horizontal diameter (`r1 + r2 = 1`) plus the upper tangent circle `c3`.
fn diameter_quad(r1: f64) -> [DCircle; 4] {
    let r2 = 1.0 - r1;
    let c0 = DCircle::from_cr(0.0, 0.0, 1.0, true, 0);
    let c1 = DCircle::from_cr(r1 - 1.0, 0.0, r1, false, 1);
    let c2 = DCircle::from_cr(1.0 - r2, 0.0, r2, false, 1);
    // Exact identity when r1 + r2 = 1: k1*k2 - k1 - k2 = 0, so k3 = k1 + k2 - 1.
    let k3 = c1.k + c2.k - 1.0;
    let r3 = 1.0 / k3;
    let x3 = (r3 * (1.0 + r1) - r2) / r2;
    let y3 = ((1.0 - r3).powi(2) - x3 * x3).max(0.0).sqrt();
    let c3 = DCircle::from_cr(x3, y3, r3, false, 1);
    [c0, c1, c2, c3]
}

/// Builds the 3-fold symmetric trefoil Descartes quadruple inside the unit circle.
fn triad_quad() -> [DCircle; 4] {
    let r = 2.0 * 3.0_f64.sqrt() - 3.0;
    let dist = 1.0 - r;
    let c0 = DCircle::from_cr(0.0, 0.0, 1.0, true, 0);
    let mk = |idx: usize| {
        let a = TAU * idx as f64 / 3.0 - std::f64::consts::FRAC_PI_2;
        DCircle::from_cr(a.cos() * dist, a.sin() * dist, r, false, 1)
    };
    [c0, mk(0), mk(1), mk(2)]
}

/// Generates all circles of one Apollonian gasket inside `(cx, cy, R)` (unit-normalized
/// then transformed by scale, rotation and translation).
fn generate_gasket(
    out: &mut Vec<OutCircle>,
    quad: [DCircle; 4],
    center: [f64; 2],
    radius: f64,
    rot: f64,
    min_r: f64,
    max_depth: u32,
    depth_offset: u32,
) {
    let min_norm = (min_r / radius.max(1e-9)).max(1e-5);
    let (sr, cr) = rot.sin_cos();
    let emit = |out: &mut Vec<OutCircle>, d: DCircle| {
        if out.len() >= MAX_CIRCLES || d.k <= 0.0 {
            return false;
        }
        let r_norm = 1.0 / d.k;
        if r_norm < min_norm || !r_norm.is_finite() {
            return false;
        }
        let p = d.center();
        if !p[0].is_finite() || !p[1].is_finite() {
            return false;
        }
        let x = center[0] + (p[0] * cr - p[1] * sr) * radius;
        let y = center[1] + (p[0] * sr + p[1] * cr) * radius;
        out.push(OutCircle { c: [x, y], r: r_norm * radius, depth: d.depth + depth_offset });
        true
    };

    // Emit the 3 initial inner circles.
    for &c in &quad[1..] {
        emit(out, c);
    }

    // Iterative stack of (a, b, c, old, depth) so deep recursion never overflows the call stack.
    let mut stack: Vec<(DCircle, DCircle, DCircle, DCircle, u32)> = Vec::with_capacity(256);
    if max_depth >= 1 {
        let [c0, c1, c2, c3] = quad;
        stack.push((c1, c2, c3, c0, 2));
        stack.push((c0, c2, c3, c1, 2));
        stack.push((c0, c1, c3, c2, 2));
        stack.push((c0, c1, c2, c3, 2));
    }

    while let Some((a, b, c, old, d)) = stack.pop() {
        if out.len() >= MAX_CIRCLES || d > max_depth + 1 {
            continue;
        }
        let next = DCircle::flip(a, b, c, old, d);
        if next.k <= 0.0 || !next.k.is_finite() {
            continue;
        }
        if 1.0 / next.k < min_norm {
            continue;
        }
        if emit(out, next) && d < max_depth + 1 {
            stack.push((a, b, next, c, d + 1));
            stack.push((a, c, next, b, d + 1));
            stack.push((b, c, next, a, d + 1));
        }
    }
}

fn circle_poly(c: [f64; 2], r: f64, density: f64) -> Polyline {
    let r_px = r * density;
    let n = (r_px * 1.65).clamp(12.0, 72.0) as usize;
    let pts: Vec<Point> = (0..n)
        .map(|k| {
            let a = TAU * k as f64 / n as f64;
            Point::new(c[0] + a.cos() * r, c[1] + a.sin() * r)
        })
        .collect();
    Polyline::from_points(pts, true)
}

fn apollonian_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let e = ctx.canvas;
    let short = e.w.min(e.h);
    let arrangement = p.s("arrangement").to_string();
    let style_name = p.s("style").to_string();
    let center = if p.is_set("center") {
        crate::region::point(p.get("center"), "apollonian: center")?
    } else {
        [e.x + e.w * 0.5, e.y + e.h * 0.5]
    };
    let radius = if p.is_set("radius") { p.f("radius") } else { short * 0.45 };
    if radius <= 0.0 {
        return Err(Error::value("apollonian: radius must be positive"));
    }
    let min_radius = p.f("min_radius").max(0.2);
    let max_depth = p.i("depth").clamp(1, 11) as u32;
    let rot = p.angle("rotation");
    let color = p.color("color");
    let accent = p.color("accent");
    let stroke_col = p.color("stroke_color");
    let stroke_w = p.f("stroke_width");
    let t = p.f("progress").clamp(0.0, 1.0);
    let seed = p.seed("seed");

    if t <= 0.0 {
        return Ok(Value::None);
    }

    let mut circles: Vec<OutCircle> = Vec::with_capacity(1024);
    match arrangement.as_str() {
        "triad" => {
            generate_gasket(&mut circles, triad_quad(), center, radius, rot, min_radius, max_depth, 0);
        }
        "asymmetric" => {
            // Golden-ratio partition on the diameter: r1 = 1 / phi.
            let r1 = 0.618_033_988_749_894_9;
            generate_gasket(&mut circles, diameter_quad(r1), center, radius, rot, min_radius, max_depth, 0);
        }
        "spiral" => {
            // Nested swirling crescent cascade: each level nests an inner rotated gasket inside c1!
            let r1 = 0.67;
            let mut cur_c = center;
            let mut cur_r = radius;
            let mut cur_rot = rot;
            for nest in 0..4u32 {
                if cur_r < min_radius * 4.0 || circles.len() >= MAX_CIRCLES {
                    break;
                }
                let q = diameter_quad(r1);
                let before = circles.len();
                generate_gasket(
                    &mut circles,
                    q,
                    cur_c,
                    cur_r,
                    cur_rot,
                    min_radius,
                    max_depth.saturating_sub(nest),
                    nest,
                );
                // Keep the largest circle of the innermost level, and remove the host c1
                // from outer levels so the nested inner gasket shines cleanly inside it.
                if nest < 3 && before < circles.len() && cur_r * r1 >= min_radius * 4.0 {
                    let host = circles.remove(before);
                    cur_c = host.c;
                    cur_r = host.r;
                    cur_rot += 0.68;
                } else {
                    break;
                }
            }
        }
        _ => {
            generate_gasket(&mut circles, diameter_quad(0.5), center, radius, rot, min_radius, max_depth, 0);
        }
    }

    // Sort largest to smallest so growth progress `t` fills gaps progressively from coarse to fine.
    circles.sort_by(|a, b| b.r.total_cmp(&a.r).then(a.depth.cmp(&b.depth)));
    let keep = if t >= 1.0 {
        circles.len()
    } else if circles.is_empty() {
        0
    } else {
        let n = circles.len() as f64;
        (n.powf(t.powf(0.85)).round() as usize).clamp(1, circles.len())
    };
    circles.truncate(keep);

    let layer = ctx.layer()?;
    let density = layer.density;
    let stroke_style = StrokeStyle { cap: Cap::Round, join: Join::Round, ..Default::default() };

    // Paint outer enclosing frame first.
    let outer_poly = circle_poly(center, radius, density);
    match style_name.as_str() {
        "jewel" | "filled" => {
            let bg_disc = shift_tone(color, -0.36, -0.02);
            doodla_vector::fill_polylines(
                layer,
                std::slice::from_ref(&outer_poly),
                &Paint::solid(bg_disc),
                Affine::IDENTITY,
                FillRule::NonZero,
            );
            if stroke_w > 0.0 {
                let mut st = stroke_style.clone();
                st.width = stroke_w * 1.4;
                doodla_vector::stroke_polylines(layer, &[outer_poly], &Paint::solid(stroke_col), &st, Affine::IDENTITY);
            }
        }
        "rings" => {
            let mut st = stroke_style.clone();
            st.width = (stroke_w * 1.5).max(0.8);
            doodla_vector::stroke_polylines(layer, &[outer_poly], &Paint::solid(color), &st, Affine::IDENTITY);
        }
        _ => {
            // etched: crisp double outer rim.
            let mut st = stroke_style.clone();
            st.width = (stroke_w * 1.35).max(0.7);
            doodla_vector::stroke_polylines(layer, &[outer_poly], &Paint::solid(color), &st, Affine::IDENTITY);
            let inner_rim = circle_poly(center, (radius - st.width * 2.1).max(1.0), density);
            st.width = (stroke_w * 0.6).max(0.4);
            doodla_vector::stroke_polylines(layer, &[inner_rim], &Paint::solid(color), &st, Affine::IDENTITY);
        }
    }

    if circles.is_empty() {
        return Ok(Value::None);
    }

    let r_max = circles[0].r.max(1e-6);
    let log_span = (r_max / min_radius.min(r_max * 0.5).max(1e-6)).ln().max(1.0);

    // Bucket circles by logarithmic radius scale (0 = largest, 1 = finest) for smooth OKLab shading and fast batched draws.
    const BINS: usize = 14;
    match style_name.as_str() {
        "filled" => {
            let mut fill_bins: Vec<Vec<Polyline>> = (0..BINS).map(|_| Vec::new()).collect();
            let mut stroke_bins: Vec<Vec<Polyline>> = (0..BINS).map(|_| Vec::new()).collect();
            for (idx, ci) in circles.iter().enumerate() {
                let u = ((r_max / ci.r.max(1e-6)).ln() / log_span).clamp(0.0, 1.0);
                let jit = (unit_f64(hash2(seed, idx as i64, 17)) - 0.5) * 0.08;
                let b = (((u + jit).clamp(0.0, 1.0) * (BINS - 1) as f64).round() as usize).min(BINS - 1);
                let pl = circle_poly(ci.c, ci.r, density);
                if stroke_w > 0.0 && ci.r * density >= 1.5 {
                    stroke_bins[b].push(pl.clone());
                }
                fill_bins[b].push(pl);
            }
            for b in 0..BINS {
                let u = b as f64 / (BINS - 1) as f64;
                if !fill_bins[b].is_empty() {
                    let c = lerp_oklab(color, accent, u);
                    doodla_vector::fill_polylines(
                        layer,
                        &fill_bins[b],
                        &Paint::solid(c),
                        Affine::IDENTITY,
                        FillRule::NonZero,
                    );
                }
                if !stroke_bins[b].is_empty() && stroke_w > 0.0 {
                    let mut st = stroke_style.clone();
                    st.width = (stroke_w * (1.0 - 0.72 * u)).max(0.35);
                    doodla_vector::stroke_polylines(
                        layer,
                        &stroke_bins[b],
                        &Paint::solid(stroke_col),
                        &st,
                        Affine::IDENTITY,
                    );
                }
            }
        }
        "rings" => {
            let mut ring_bins: Vec<Vec<Polyline>> = (0..BINS).map(|_| Vec::new()).collect();
            for (idx, ci) in circles.iter().enumerate() {
                let u = ((r_max / ci.r.max(1e-6)).ln() / log_span).clamp(0.0, 1.0);
                let jit = (unit_f64(hash2(seed, idx as i64, 29)) - 0.5) * 0.06;
                let b = (((u + jit).clamp(0.0, 1.0) * (BINS - 1) as f64).round() as usize).min(BINS - 1);
                ring_bins[b].push(circle_poly(ci.c, ci.r, density));
            }
            for b in 0..BINS {
                if ring_bins[b].is_empty() {
                    continue;
                }
                let u = b as f64 / (BINS - 1) as f64;
                let c = lerp_oklab(color, accent, u);
                let mut st = stroke_style.clone();
                st.width = (stroke_w * (1.35 - 0.92 * u.powf(0.7))).max(0.45);
                doodla_vector::stroke_polylines(layer, &ring_bins[b], &Paint::solid(c), &st, Affine::IDENTITY);
            }
        }
        "etched" => {
            let mut outer_bins: Vec<Vec<Polyline>> = (0..BINS).map(|_| Vec::new()).collect();
            let mut inner_rings: Vec<Polyline> = Vec::new();
            let mut accents: Vec<Polyline> = Vec::new();
            for ci in &circles {
                let u = ((r_max / ci.r.max(1e-6)).ln() / log_span).clamp(0.0, 1.0);
                let b = ((u * (BINS - 1) as f64).round() as usize).min(BINS - 1);
                outer_bins[b].push(circle_poly(ci.c, ci.r, density));
                // Architectural concentric double-ring inside larger circles.
                if ci.r >= 9.0 {
                    let inset = (ci.r * 0.14).clamp(1.8, 7.5);
                    inner_rings.push(circle_poly(ci.c, ci.r - inset, density));
                }
                if ci.r >= 22.0 {
                    accents.push(circle_poly(ci.c, ci.r * 0.16, density));
                }
            }
            for b in 0..BINS {
                if outer_bins[b].is_empty() {
                    continue;
                }
                let u = b as f64 / (BINS - 1) as f64;
                let c = lerp_oklab(color, accent, u * 0.75);
                let mut st = stroke_style.clone();
                st.width = (stroke_w * (1.15 - 0.72 * u)).max(0.42);
                doodla_vector::stroke_polylines(layer, &outer_bins[b], &Paint::solid(c), &st, Affine::IDENTITY);
            }
            if !inner_rings.is_empty() {
                let mut st = stroke_style.clone();
                st.width = (stroke_w * 0.48).max(0.35);
                let mut paint = Paint::solid(accent);
                paint.opacity = 0.78;
                doodla_vector::stroke_polylines(layer, &inner_rings, &paint, &st, Affine::IDENTITY);
            }
            if !accents.is_empty() {
                let mut st = stroke_style.clone();
                st.width = (stroke_w * 0.42).max(0.35);
                let mut paint = Paint::solid(color);
                paint.opacity = 0.55;
                doodla_vector::stroke_polylines(layer, &accents, &paint, &st, Affine::IDENTITY);
            }
        }
        _ => {
            // "jewel": shaded cloisonné enamel discs with sunlit offset dome, specular glint & crisp rim.
            let mut body_bins: Vec<Vec<Polyline>> = (0..BINS).map(|_| Vec::new()).collect();
            let mut dome_bins: Vec<Vec<Polyline>> = (0..BINS).map(|_| Vec::new()).collect();
            let mut rim_bins: Vec<Vec<Polyline>> = (0..BINS).map(|_| Vec::new()).collect();
            let mut glints: Vec<Polyline> = Vec::new();
            for (idx, ci) in circles.iter().enumerate() {
                let u = ((r_max / ci.r.max(1e-6)).ln() / log_span).clamp(0.0, 1.0);
                let jit = (unit_f64(hash2(seed, idx as i64, 31)) - 0.5) * 0.10;
                let b = (((u + jit).clamp(0.0, 1.0) * (BINS - 1) as f64).round() as usize).min(BINS - 1);
                let pl = circle_poly(ci.c, ci.r, density);
                body_bins[b].push(pl.clone());
                if ci.r * density >= 3.0 {
                    let dome_c = [ci.c[0] - ci.r * 0.14, ci.c[1] - ci.r * 0.14];
                    dome_bins[b].push(circle_poly(dome_c, ci.r * 0.78, density));
                }
                if ci.r * density >= 6.0 {
                    let spec_c = [ci.c[0] - ci.r * 0.34, ci.c[1] - ci.r * 0.34];
                    glints.push(circle_poly(spec_c, ci.r * 0.20, density));
                }
                if stroke_w > 0.0 && ci.r * density >= 1.6 {
                    rim_bins[b].push(pl);
                }
            }
            for b in 0..BINS {
                let u = b as f64 / (BINS - 1) as f64;
                let base_c = lerp_oklab(color, accent, u);
                if !body_bins[b].is_empty() {
                    let shaded = shift_tone(base_c, -0.14, -0.02);
                    doodla_vector::fill_polylines(
                        layer,
                        &body_bins[b],
                        &Paint::solid(shaded),
                        Affine::IDENTITY,
                        FillRule::NonZero,
                    );
                }
                if !dome_bins[b].is_empty() {
                    let lit = shift_tone(base_c, 0.10, 0.025);
                    doodla_vector::fill_polylines(
                        layer,
                        &dome_bins[b],
                        &Paint::solid(lit),
                        Affine::IDENTITY,
                        FillRule::NonZero,
                    );
                }
                if !rim_bins[b].is_empty() && stroke_w > 0.0 {
                    let mut st = stroke_style.clone();
                    st.width = (stroke_w * (1.05 - 0.72 * u)).max(0.35);
                    doodla_vector::stroke_polylines(
                        layer,
                        &rim_bins[b],
                        &Paint::solid(stroke_col),
                        &st,
                        Affine::IDENTITY,
                    );
                }
            }
            if !glints.is_empty() {
                let mut sp = Paint::solid(Color::rgba(1.0, 0.99, 0.96, 1.0));
                sp.opacity = 0.42;
                doodla_vector::fill_polylines(layer, &glints, &sp, Affine::IDENTITY, FillRule::NonZero);
            }
        }
    }

    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Registry, Target};

    #[test]
    fn descartes_quads_are_mutually_tangent() {
        for q in [diameter_quad(0.5), diameter_quad(0.6180339887), triad_quad()] {
            // Check Descartes curvature equation: (sum k_i)^2 = 2 * sum(k_i^2).
            let s: f64 = q.iter().map(|c| c.k).sum();
            let sq: f64 = q.iter().map(|c| c.k * c.k).sum();
            assert!((s * s - 2.0 * sq).abs() < 1e-9, "Descartes curvature failed: {} vs {}", s * s, 2.0 * sq);
            // Check pairwise tangency between every pair of inner circles.
            for i in 1..4 {
                let p = q[i].center();
                let r = q[i].radius();
                assert!((p[0].hypot(p[1]) + r - 1.0).abs() < 1e-9, "inner circle {i} not tangent to outer");
                for j in (i + 1)..4 {
                    let pj = q[j].center();
                    let d = (p[0] - pj[0]).hypot(p[1] - pj[1]);
                    assert!((d - (r + q[j].radius())).abs() < 1e-9, "circles {i},{j} not tangent");
                }
            }
        }
    }

    #[test]
    fn all_apollonian_styles_and_arrangements_render() {
        let mut reg = Registry::new();
        reg.add(APOLLONIAN);
        for arr in APOLLONIAN_KINDS {
            for style in APOLLONIAN_STYLES {
                let mut layer = doodla_core::Layer::new(128, 128, 1.0);
                let args = vec![
                    ("arrangement".to_string(), Value::Str((*arr).to_string())),
                    ("style".to_string(), Value::Str((*style).to_string())),
                    ("depth".to_string(), Value::Int(4)),
                ];
                reg.call("apollonian", Target::Layer(&mut layer), args, Env::default()).unwrap();
                let alpha_sum: f32 = layer.data.chunks_exact(4).map(|p| p[3]).sum();
                assert!(alpha_sum > 100.0, "{arr}/{style} drew too little");
            }
        }
    }
}
