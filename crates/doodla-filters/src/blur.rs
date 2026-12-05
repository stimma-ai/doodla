//! Blurs: Gaussian (constant or per-pixel radius), box, motion, spin and zoom.
//!
//! All of them model light, so by default they run in linear light.

use crate::util::{self, idx, sample4};
use doodla_core::Layer;
use doodla_core::blur::{self as core_blur, Edge};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Scalar, Value};
use doodla_core::par;

/// Adds the blur ops.
pub fn register(reg: &mut Registry) {
    for op in [BLUR, BOX_BLUR, MOTION_BLUR, SPIN_BLUR, ZOOM_BLUR] {
        reg.add(op);
    }
}

const F: &str = "filters";

/// Edge choices for every blur: `auto` extends the edge of a layer whose border is
/// opaque (a photo) and fades the edge of one that is not (artwork on transparent).
pub const EDGES: [&str; 4] = ["auto", "transparent", "extend", "wrap"];

pub(crate) const EDGES_DOC: &str =
    "Beyond the layer edge: auto (extend opaque photos, fade artwork), transparent, extend or wrap (for tiles).";

/// Resolves an `edges` argument for a layer.
pub fn edge_for(layer: &Layer, name: &str) -> Edge {
    match name {
        "auto" => {
            if border_opaque(layer) {
                Edge::Extend
            } else {
                Edge::Transparent
            }
        }
        n => Edge::from_name(n).unwrap_or_default(),
    }
}

fn border_opaque(l: &Layer) -> bool {
    let (w, h) = (l.width, l.height);
    if w == 0 || h == 0 {
        return false;
    }
    let a = |x: usize, y: usize| l.data[(y * w + x) * 4 + 3] >= 0.999;
    (0..w).all(|x| a(x, 0) && a(x, h - 1)) && (0..h).all(|y| a(0, y) && a(w - 1, y))
}

/// Gaussian blur.
pub const BLUR: OpSpec = OpSpec {
    name: "blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Gaussian blur. The radius is the standard deviation, as in CSS blur(); pass a Field to blur some places more than others (depth of field from a mask).",
    params: &[
        ParamSpec::length("radius", 4.0)
            .varying()
            .range(0.0, 1.0e5)
            .sweep(0.0, 40.0)
            .doc("Blur radius (Gaussian standard deviation) in document units, or a Field of radii."),
        ParamSpec::bool("linear", true).doc("Blur in linear light, like real defocus. False blurs the encoded values."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: blur_op,
};

fn blur_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let radius = p.len_scalar("radius");
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    match radius.constant() {
        Some(r) => core_blur::gaussian_layer(layer, r as f32, r as f32, edge, linear),
        None => blur_varying(layer, &radius, edge, linear),
    }
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Variable-radius Gaussian

/// A Gaussian level of the pyramid: the image blurred to variance `var` (full-res
/// pixels squared), stored at `1 / f` resolution.
struct Level {
    var: f32,
    f: usize,
    w: usize,
    h: usize,
    data: Vec<f32>,
}

impl Level {
    /// The level reconstructed at full-resolution pixel `(x, y)`.
    #[inline]
    fn at(&self, x: usize, y: usize, edge: Edge) -> [f32; 4] {
        if self.f == 1 {
            let i = (y * self.w + x) * 4;
            return [self.data[i], self.data[i + 1], self.data[i + 2], self.data[i + 3]];
        }
        let inv = 1.0 / self.f as f32;
        sample4(&self.data, self.w, self.h, (x as f32 + 0.5) * inv, (y as f32 + 0.5) * inv, edge)
    }
}

/// Ratio between the standard deviations of neighboring levels. Each pixel mixes the
/// two levels around its radius by variance, so the mix has exactly the requested
/// variance; at this spacing the mixed kernel stays within a few percent of a true
/// Gaussian everywhere.
const LEVEL_RATIO: f32 = std::f32::consts::SQRT_2;
/// A level is stored at the coarsest power-of-two grid on which its deviation still
/// spans this many cells, which keeps bilinear reconstruction invisible.
const CELLS_PER_SIGMA: f32 = 2.5;

/// Halves a buffer by 2x2 box averaging; edge rows and columns follow the edge rule.
fn reduce2(src: &[f32], w: usize, h: usize, edge: Edge) -> (Vec<f32>, usize, usize) {
    let (rw, rh) = (w.div_ceil(2), h.div_ceil(2));
    let mut out = vec![0.0f32; rw * rh * 4];
    par::rows_mut(&mut out, rw * 4, |j, row| {
        for i in 0..rw {
            let mut acc = [0.0f32; 4];
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                if let (Some(x), Some(y)) = (idx((2 * i + dx) as isize, w, edge), idx((2 * j + dy) as isize, h, edge)) {
                    let k = (y * w + x) * 4;
                    for c in 0..4 {
                        acc[c] += src[k + c];
                    }
                }
            }
            for c in 0..4 {
                row[i * 4 + c] = acc[c] * 0.25;
            }
        }
    });
    (out, rw, rh)
}

/// Blur whose radius (standard deviation, in pixels) varies per pixel.
///
/// Builds a pyramid of Gaussian levels whose deviations grow by [`LEVEL_RATIO`],
/// each blurred incrementally from the one before and stored as coarse as its blur
/// allows. Every pixel then mixes the two levels that bracket its own radius, with
/// weights chosen so the result has exactly the requested variance. The cost is a
/// few full-resolution passes plus one gather, whatever the largest radius.
pub fn blur_varying(layer: &mut Layer, radius: &Scalar, edge: Edge, linear: bool) {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return;
    }
    let r = radius.on_grid_of(layer);
    let hi = r.iter().fold(0.0f32, |a, &b| a.max(b));
    if !(hi > 0.0) {
        return;
    }
    util::in_linear(layer, linear, |layer| {
        let levels = build_levels(&layer.data, w, h, hi, edge);
        let rr = &r;
        let lv = &levels;
        par::rows_mut(&mut layer.data, w * 4, |y, row| {
            for x in 0..w {
                let s = rr[y * w + x].max(0.0);
                let v = s * s;
                if v <= 0.0 {
                    continue;
                }
                // First level whose variance reaches v.
                let k = lv.partition_point(|l| l.var < v).min(lv.len() - 1);
                if k == 0 {
                    continue;
                }
                let (a, b) = (&lv[k - 1], &lv[k]);
                let t = ((v - a.var) / (b.var - a.var)).clamp(0.0, 1.0);
                let pb = b.at(x, y, edge);
                let px = &mut row[x * 4..x * 4 + 4];
                let pa = if k == 1 { [px[0], px[1], px[2], px[3]] } else { a.at(x, y, edge) };
                for c in 0..4 {
                    px[c] = pa[c] + (pb[c] - pa[c]) * t;
                }
            }
        });
    });
}

/// Discrete variance of the core's direct Gaussian kernel for deviation `s` (its taps
/// integrate the Gaussian over each pixel).
fn direct_kernel_variance(s: f64) -> f64 {
    let rad = (s * 3.5).ceil().max(1.0) as i64;
    let cdf = |x: f64| 0.5 * (1.0 + core_blur::erf(x / (s * std::f64::consts::SQRT_2)));
    let (mut sum, mut var) = (0.0, 0.0);
    for i in -rad..=rad {
        let k = cdf(i as f64 + 0.5) - cdf(i as f64 - 0.5);
        sum += k;
        var += k * (i * i) as f64;
    }
    var / sum
}

/// The deviation to ask the core's direct kernel for so the blur adds exactly
/// `var` (pixels squared). Above a few pixels this is `sqrt(var - 1/12)`; below, the
/// discrete kernel departs from that and is solved for.
fn direct_sigma(var: f32) -> f32 {
    let var = var as f64;
    if var > 4.0 {
        return (var - 1.0 / 12.0).sqrt() as f32;
    }
    let (mut lo, mut hi) = (1e-4f64, 2.5f64);
    for _ in 0..50 {
        let mid = 0.5 * (lo + hi);
        if direct_kernel_variance(mid) < var { lo = mid } else { hi = mid }
    }
    (0.5 * (lo + hi)) as f32
}

fn build_levels(src: &[f32], w: usize, h: usize, hi: f32, edge: Edge) -> Vec<Level> {
    // Level 0 is the image itself (it is read from the layer, so no copy is kept).
    let mut levels = vec![Level { var: 0.0, f: 1, w, h, data: Vec::new() }];
    let mut sigma = 0.5f32;
    // The current working image: its grid factor and its variance as samples.
    let mut cur = src.to_vec();
    let (mut cw, mut ch, mut cf, mut cvar) = (w, h, 1usize, 0.0f32);
    loop {
        let var = sigma * sigma;
        // Coarsest grid this level can live on.
        let mut f = 1usize;
        while sigma / (2 * f) as f32 >= CELLS_PER_SIGMA {
            f *= 2;
        }
        while cf < f {
            let (d, nw, nh) = reduce2(&cur, cw, ch, edge);
            cvar += 0.25 * (cf * cf) as f32;
            cur = d;
            cw = nw;
            ch = nh;
            cf *= 2;
        }
        // Bilinear reconstruction from a coarse grid adds f^2 / 6 of variance.
        let recon = if cf > 1 { (cf * cf) as f32 / 6.0 } else { 0.0 };
        let want = (var - recon).max(cvar);
        let inc = (want - cvar) / (cf * cf) as f32;
        if inc > 1e-4 {
            let s = direct_sigma(inc);
            core_blur::gaussian_planes::<4>(&mut cur, cw, ch, s, s, edge);
        }
        cvar = cvar.max(want);
        levels.push(Level { var: cvar + recon, f: cf, w: cw, h: ch, data: cur.clone() });
        if sigma >= hi {
            break;
        }
        sigma *= LEVEL_RATIO;
    }
    levels
}

// ---------------------------------------------------------------------------
// Box blur

/// Box blur.
pub const BOX_BLUR: OpSpec = OpSpec {
    name: "box_blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Box blur: the plain average of a square around each pixel. passes=3 approaches a Gaussian; one pass gives the hard-edged look of a cheap blur.",
    params: &[
        ParamSpec::length("radius", 4.0)
            .range(0.0, 1.0e5)
            .sweep(0.0, 30.0)
            .doc("Half the box width, in document units."),
        ParamSpec::int("passes", 1).range(1.0, 6.0).sweep(1.0, 3.0).doc("How many times to apply the box."),
        ParamSpec::bool("linear", true).doc("Blur in linear light."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: box_blur,
};

fn box_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let passes = p.i("passes") as usize;
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    // Box width 2r + 1 pixels in total, fractional parts weighting the outer taps.
    core_blur::box_layer(layer, (r - 0.5).max(0.0), (r - 0.5).max(0.0), passes, edge, linear);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// Motion, spin and zoom blur
//
// A uniform average over n = 2^k taps along a path can be built from k passes that
// each average two copies of the image moved half as far as the last pass. When the
// moves commute (translations, rotations about one center, scalings about one
// center) the passes compose exactly into the full set of taps, so the cost is
// 2k samples per pixel instead of n.

/// Number of halving passes so neighboring taps sit at most `spacing` pixels apart
/// along a path of length `len` pixels.
fn passes_for(len: f32, spacing: f32) -> u32 {
    let mut k = 0;
    while len / (1u32 << k) as f32 > spacing && k < 16 {
        k += 1;
    }
    k
}

/// Runs halving passes: `warp(j, sign, x, y)` gives the source position for pass `j`
/// (offset size `1 / 2^(j+1)` of the full path) in direction `sign`.
fn halving_passes(layer: &mut Layer, k: u32, edge: Edge, warp: impl Fn(u32, f32, f32, f32) -> (f32, f32) + Sync) {
    let (w, h) = (layer.width, layer.height);
    let mut src = layer.data.clone();
    for j in 0..k {
        let s = &src;
        par::rows_mut(&mut layer.data, w * 4, |y, row| {
            let py = y as f32 + 0.5;
            for x in 0..w {
                let px = x as f32 + 0.5;
                let (ax, ay) = warp(j, 1.0, px, py);
                let (bx, by) = warp(j, -1.0, px, py);
                let a = sample4(s, w, h, ax, ay, edge);
                let b = sample4(s, w, h, bx, by, edge);
                for c in 0..4 {
                    row[x * 4 + c] = 0.5 * (a[c] + b[c]);
                }
            }
        });
        if j + 1 < k {
            src.copy_from_slice(&layer.data);
        }
    }
}

/// Motion blur.
pub const MOTION_BLUR: OpSpec = OpSpec {
    name: "motion_blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Motion blur: streaks every point along a straight line, as if the camera moved during the exposure.",
    params: &[
        ParamSpec::length("distance", 20.0)
            .range(0.0, 1.0e5)
            .sweep(0.0, 80.0)
            .doc("Length of the streak in document units."),
        ParamSpec::angle("angle", 0.0)
            .range(-100.0, 100.0)
            .sweep(0.0, std::f64::consts::PI)
            .doc("Direction of motion in radians (0 is horizontal)."),
        ParamSpec::bool("linear", true).doc("Blur in linear light."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: motion_blur,
};

fn motion_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let len = p.len("distance") as f32;
    let (s, c) = (p.angle("angle") as f32).sin_cos();
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    let k = passes_for(len, 0.5);
    if k == 0 {
        return Ok(Value::None);
    }
    util::in_linear(layer, linear, |l| {
        halving_passes(l, k, edge, |j, sign, x, y| {
            let o = sign * len / (1u32 << (j + 2)) as f32;
            (x + o * c, y + o * s)
        })
    });
    Ok(Value::None)
}

/// Document point to pixel coordinates, defaulting to the layer center.
pub(crate) fn center_px(layer: &Layer, p: &Params, xn: &str, yn: &str) -> (f32, f32) {
    let d = layer.density;
    let cx = if p.is_set(xn) { ((p.f(xn) - layer.origin.0) * d) as f32 } else { layer.width as f32 * 0.5 };
    let cy = if p.is_set(yn) { ((p.f(yn) - layer.origin.1) * d) as f32 } else { layer.height as f32 * 0.5 };
    (cx, cy)
}

fn farthest_corner(layer: &Layer, cx: f32, cy: f32) -> f32 {
    let (w, h) = (layer.width as f32, layer.height as f32);
    [(0.0, 0.0), (w, 0.0), (0.0, h), (w, h)].iter().map(|&(x, y)| (x - cx).hypot(y - cy)).fold(0.0, f32::max)
}

/// Spin blur.
pub const SPIN_BLUR: OpSpec = OpSpec {
    name: "spin_blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Spin blur: smears every point along a circle around a center, like a spinning wheel or a twisted camera.",
    params: &[
        ParamSpec::angle("angle", 0.2)
            .range(0.0, 6.3)
            .sweep(0.0, 0.8)
            .doc("Total arc each point sweeps, in radians (or '10deg')."),
        ParamSpec::length("x", 0.0).optional().doc("Center x in document units (default: layer center)."),
        ParamSpec::length("y", 0.0).optional().doc("Center y in document units (default: layer center)."),
        ParamSpec::bool("linear", true).doc("Blur in linear light."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: spin_blur,
};

fn spin_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let a = p.angle("angle") as f32;
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    let (cx, cy) = center_px(layer, p, "x", "y");
    let k = passes_for(a * farthest_corner(layer, cx, cy), 0.6);
    if k == 0 {
        return Ok(Value::None);
    }
    let rot: Vec<(f32, f32)> = (0..k).map(|j| (a / (1u32 << (j + 2)) as f32).sin_cos()).collect();
    util::in_linear(layer, linear, |l| {
        halving_passes(l, k, edge, |j, sign, x, y| {
            let (s, c) = rot[j as usize];
            let s = s * sign;
            let (dx, dy) = (x - cx, y - cy);
            (cx + dx * c - dy * s, cy + dx * s + dy * c)
        })
    });
    Ok(Value::None)
}

/// Zoom blur.
pub const ZOOM_BLUR: OpSpec = OpSpec {
    name: "zoom_blur",
    family: F,
    kind: OpKind::Filter,
    doc: "Zoom blur: streaks every point along the line toward a center, like zooming the lens during the exposure. Streaks grow with distance from the center.",
    params: &[
        ParamSpec::float("strength", 0.15)
            .range(0.0, 4.0)
            .sweep(0.0, 0.5)
            .doc("Length of the streaks as a fraction of the distance from the center."),
        ParamSpec::length("x", 0.0).optional().doc("Center x in document units (default: layer center)."),
        ParamSpec::length("y", 0.0).optional().doc("Center y in document units (default: layer center)."),
        ParamSpec::bool("linear", true).doc("Blur in linear light."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: zoom_blur,
};

fn zoom_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let lam = (1.0 + p.f("strength") as f32).ln();
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    let (cx, cy) = center_px(layer, p, "x", "y");
    let k = passes_for(lam * farthest_corner(layer, cx, cy), 0.6);
    if k == 0 {
        return Ok(Value::None);
    }
    let sc: Vec<f32> = (0..k).map(|j| lam / (1u32 << (j + 2)) as f32).collect();
    util::in_linear(layer, linear, |l| {
        halving_passes(l, k, edge, |j, sign, x, y| {
            let m = (sc[j as usize] * sign).exp();
            (cx + (x - cx) * m, cy + (y - cy) * m)
        })
    });
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Field;
    use doodla_core::Rect;
    use std::sync::Arc;

    fn impulse(n: usize) -> Layer {
        let mut l = Layer::new(n, n, 1.0);
        l.set_pixel(n / 2, n / 2, [1.0, 1.0, 1.0, 1.0]);
        l
    }

    fn moments(l: &Layer) -> (f64, f64, f64) {
        let (mut m, mut vx, mut vy) = (0.0, 0.0, 0.0);
        let c = (l.width / 2) as f64;
        for y in 0..l.height {
            for x in 0..l.width {
                let v = l.pixel(x, y)[3] as f64;
                m += v;
                vx += v * (x as f64 - c).powi(2);
                vy += v * (y as f64 - c).powi(2);
            }
        }
        (m, vx / m, vy / m)
    }

    #[test]
    fn varying_blur_hits_the_requested_variance() {
        for sigma in [0.7f32, 1.3, 2.9, 4.4, 7.0, 13.0, 22.0] {
            let mut l = impulse(257);
            let f = Field::from_data(257, 257, Rect::new(0.0, 0.0, 257.0, 257.0), vec![sigma; 257 * 257]);
            // A field forces the varying path even though it is uniform.
            blur_varying(&mut l, &Scalar::Field { field: Arc::new(f), scale: 1.0 }, Edge::Transparent, false);
            let (m, vx, vy) = moments(&l);
            let want = (sigma * sigma) as f64;
            assert!((m - 1.0).abs() < 2e-3, "mass {sigma}: {m}");
            assert!(
                (vx - want).abs() / want < 0.06 && (vy - want).abs() / want < 0.06,
                "sigma {sigma}: {vx} {vy} want {want}"
            );
        }
    }

    #[test]
    fn motion_blur_is_a_line() {
        let mut l = impulse(129);
        halving_passes(&mut l, passes_for(40.0, 0.5), Edge::Transparent, |j, s, x, y| {
            (x + s * 40.0 / (1u32 << (j + 2)) as f32, y)
        });
        let (m, vx, vy) = moments(&l);
        assert!((m - 1.0).abs() < 1e-3);
        // A box of length L has variance L^2 / 12.
        assert!((vx - 40.0f64.powi(2) / 12.0).abs() < 4.0, "{vx}");
        assert!(vy < 0.3, "{vy}");
    }
}
