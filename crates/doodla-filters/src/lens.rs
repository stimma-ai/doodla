//! Lens blur: defocus through a real aperture, with bokeh discs.
//!
//! Each pixel gathers the average of the image over the aperture shape (a circle or
//! a polygon with straight blades) scaled to its own radius, so a Field of radii
//! gives depth of field. The shape is integrated exactly per row from running sums,
//! with antialiased edges, so a disc costs a few operations per row of its height
//! rather than per pixel of its area. Bright highlights are boosted before blurring
//! (in linear light) so they bloom into the bright discs a real lens makes.

use crate::blur::{EDGES, EDGES_DOC, edge_for};
use crate::util::{self, idx, smoothstep};
use doodla_core::blur::Edge;
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::{Layer, par};

/// Adds the lens blur op.
pub fn register(reg: &mut Registry) {
    reg.add(LENS_BLUR);
}

/// Lens blur.
pub const LENS_BLUR: OpSpec = OpSpec {
    name: "lens_blur",
    family: "filters",
    kind: OpKind::Filter,
    doc: "Camera defocus: every point spreads into the shape of the lens aperture, and bright highlights bloom into crisp bokeh discs. Pass a Field of radii for depth of field.",
    params: &[
        ParamSpec::length("radius", 8.0)
            .varying()
            .range(0.0, 1.0e5)
            .sweep(0.0, 30.0)
            .doc("Radius of the aperture disc in document units, or a Field of radii."),
        ParamSpec::int("blades", 0)
            .range(0.0, 16.0)
            .sweep(0.0, 8.0)
            .doc("Aperture blades: 0 for a round disc, or 3 to 16 for a polygon."),
        ParamSpec::angle("rotation", 0.0)
            .range(-100.0, 100.0)
            .sweep(0.0, 1.0)
            .doc("Rotation of a bladed aperture, in radians."),
        ParamSpec::float("highlights", 1.0)
            .range(0.0, 20.0)
            .sweep(0.0, 4.0)
            .doc("How much brighter highlights become in their bokeh discs (0 leaves them as they are)."),
        ParamSpec::float("threshold", 0.85)
            .range(0.0, 1.0)
            .sweep(0.5, 1.0)
            .doc("Brightness above which a pixel counts as a highlight."),
        ParamSpec::bool("linear", true).doc("Blur in linear light, like real optics."),
        ParamSpec::choice("edges", &EDGES, "auto").doc(EDGES_DOC),
    ],
    run: lens_blur,
};

/// The aperture shape at unit radius: its half height and, for rows across that
/// height, the left and right extents.
struct Shape {
    left: Vec<f32>,
    right: Vec<f32>,
    /// Half height of the shape at unit radius.
    hh: f32,
}

const AP_N: usize = 512;

impl Shape {
    fn new(blades: usize, rotation: f32) -> Self {
        // Polygon vertices with circumradius chosen so the area matches the unit disc,
        // keeping brightness and apparent size steady as the blade count changes.
        let verts: Vec<(f32, f32)> = if blades >= 3 {
            let n = blades as f32;
            let area_unit = 0.5 * n * (std::f32::consts::TAU / n).sin();
            let rc = (std::f32::consts::PI / area_unit).sqrt();
            (0..blades)
                .map(|i| {
                    let a = rotation - std::f32::consts::FRAC_PI_2 + i as f32 * std::f32::consts::TAU / n;
                    (rc * a.cos(), rc * a.sin())
                })
                .collect()
        } else {
            Vec::new()
        };
        let hh = if verts.is_empty() { 1.0 } else { verts.iter().map(|p| p.1.abs()).fold(0.0, f32::max) };
        let mut left = vec![0.0f32; AP_N + 1];
        let mut right = vec![0.0f32; AP_N + 1];
        for i in 0..=AP_N {
            let v = -1.0 + 2.0 * i as f32 / AP_N as f32;
            if verts.is_empty() {
                let x = (1.0 - v * v).max(0.0).sqrt();
                left[i] = x;
                right[i] = x;
            } else {
                let (lo, hi) = poly_span(&verts, v * hh);
                left[i] = -lo;
                right[i] = hi;
            }
        }
        Self { left, right, hh }
    }

    /// Left and right extents (unit radius) at height `y` in units of the radius.
    #[inline]
    fn span(&self, y: f32) -> (f32, f32) {
        let v = (y / self.hh).clamp(-1.0, 1.0);
        let f = (v + 1.0) * 0.5 * AP_N as f32;
        let i = (f as usize).min(AP_N - 1);
        let t = f - i as f32;
        let l = self.left[i] + (self.left[i + 1] - self.left[i]) * t;
        let r = self.right[i] + (self.right[i + 1] - self.right[i]) * t;
        (l, r)
    }

    /// Widest extent at unit radius.
    fn reach(&self) -> f32 {
        self.left.iter().chain(&self.right).fold(self.hh, |a, &b| a.max(b))
    }
}

/// Horizontal extent of a convex polygon at height `y` (empty gives (0, 0)).
fn poly_span(v: &[(f32, f32)], y: f32) -> (f32, f32) {
    let mut lo = f32::INFINITY;
    let mut hi = f32::NEG_INFINITY;
    for i in 0..v.len() {
        let (a, b) = (v[i], v[(i + 1) % v.len()]);
        let (y0, y1) = (a.1.min(b.1), a.1.max(b.1));
        if y < y0 - 1e-6 || y > y1 + 1e-6 {
            continue;
        }
        if (b.1 - a.1).abs() < 1e-9 {
            lo = lo.min(a.0.min(b.0));
            hi = hi.max(a.0.max(b.0));
            continue;
        }
        let x = a.0 + (b.0 - a.0) * (y - a.1) / (b.1 - a.1);
        lo = lo.min(x);
        hi = hi.max(x);
    }
    if lo > hi { (0.0, 0.0) } else { (lo, hi) }
}

/// Row running sums with padding: `s[(y, i)]` is the sum of the first `i` padded
/// samples of row `y`, so the integral over any real interval is two lookups.
struct Sums {
    w: usize,
    pad: usize,
    stride: usize,
    s: Vec<f32>,
}

impl Sums {
    fn new(data: &[f32], w: usize, h: usize, pad: usize, edge: Edge) -> Self {
        let n = w + 2 * pad;
        let stride = (n + 1) * 4;
        let mut s = vec![0.0f32; stride * h];
        par::rows_mut(&mut s, stride, |y, row| {
            let src = &data[y * w * 4..(y + 1) * w * 4];
            // Pairwise-free running sum in f64 for accuracy, stored as f32.
            let mut acc = [0.0f64; 4];
            for i in 0..n {
                if let Some(x) = idx(i as isize - pad as isize, w, edge) {
                    for c in 0..4 {
                        acc[c] += src[x * 4 + c] as f64;
                    }
                }
                for c in 0..4 {
                    row[(i + 1) * 4 + c] = acc[c] as f32;
                }
            }
        });
        Self { w, pad, stride, s }
    }

    /// Integral of row `y` from pixel coordinate `a` to `b` (pixel x spans x..x+1).
    #[inline]
    fn integral(&self, y: usize, a: f32, b: f32, out: &mut [f32; 4]) {
        let row = &self.s[y * self.stride..(y + 1) * self.stride];
        let at = |t: f32, c: usize| -> f32 {
            let u = (t + self.pad as f32).clamp(0.0, (self.w + 2 * self.pad) as f32);
            let i = (u as usize).min(self.w + 2 * self.pad - 1);
            let f = u - i as f32;
            let p0 = row[i * 4 + c];
            let p1 = row[(i + 1) * 4 + c];
            p0 + (p1 - p0) * f
        };
        for c in 0..4 {
            out[c] += at(b, c) - at(a, c);
        }
    }
}

fn lens_blur(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let radius = p.len_scalar("radius");
    let blades = p.i("blades") as usize;
    let blades = if blades < 3 { 0 } else { blades };
    let rot = p.angle("rotation") as f32;
    let boost = p.f("highlights") as f32;
    let thr = p.f("threshold") as f32;
    let linear = p.b("linear");
    let layer = ctx.layer()?;
    let edge = edge_for(layer, p.s("edges"));
    let r = radius.on_grid_of(layer);
    let hi = r.iter().fold(0.0f32, |a, &b| a.max(b));
    if !(hi >= 0.5) {
        return Ok(Value::None);
    }
    let shape = Shape::new(blades, rot);
    util::in_linear(layer, linear, |l| {
        // Highlight boost. A highlight is a pixel that is bright (decided on encoded
        // values, so the threshold reads the way it looks) and small next to its
        // bokeh disc: a lamp, a glint. Broad bright areas such as a white wall or sky
        // are not boosted, and neither is anything in focus.
        if boost > 0.0 {
            let (w, h) = (l.width, l.height);
            let m: Vec<f32> = l
                .data
                .chunks_exact(4)
                .map(|px| {
                    let a = px[3];
                    if a <= 0.0 {
                        return 0.0;
                    }
                    doodla_core::color::linear_to_srgb_fast((px[0].max(px[1]).max(px[2]) / a).clamp(0.0, 1.0))
                })
                .collect();
            let sigma = (0.3 * hi).max(2.0);
            let mut local =
                doodla_core::Field::from_data(w, h, doodla_core::Rect::new(0.0, 0.0, w as f64, h as f64), m.clone());
            doodla_core::blur::gaussian_field(&mut local, sigma, sigma, Edge::Extend);
            let stops = 4.0 * boost;
            let rr = &r;
            util::map_px(l, |x, y, px| {
                let i = y * w + x;
                let e = m[i];
                if e <= thr {
                    return;
                }
                let bright = smoothstep(thr, 1.0, e);
                let isolated = 1.0 - smoothstep(0.25, 0.6, local.data[i] / e.max(1e-4));
                let focus = smoothstep(0.5, 2.0, rr[i]);
                let g = 2f32.powf(stops * bright * bright * isolated * focus);
                for c in &mut px[..3] {
                    *c *= g;
                }
            });
        }
        // Very large discs run on a reduced copy: the disc edge is still crisp at that
        // scale, and the cost stays bounded.
        let mut f = 1usize;
        while hi / f as f32 > 32.0 {
            f *= 2;
        }
        if f == 1 {
            let out = gather(&l.data, l.width, l.height, &r, &shape, edge);
            l.data = out;
        } else {
            let small = doodla_core::resample::resample_layer(l, l.width.div_ceil(f), l.height.div_ceil(f), false);
            let (sw, sh) = (small.width, small.height);
            let rs: Vec<f32> = (0..sh)
                .flat_map(|y| {
                    let rr = &r;
                    let w = l.width;
                    let h = l.height;
                    (0..sw).map(move |x| {
                        let fx = ((x * f + f / 2).min(w - 1), (y * f + f / 2).min(h - 1));
                        rr[fx.1 * w + fx.0] / f as f32
                    })
                })
                .collect();
            let blurred = gather(&small.data, sw, sh, &rs, &shape, edge);
            let small = Layer::from_data(sw, sh, small.density, blurred);
            let big = doodla_core::resample::resample_layer(&small, l.width, l.height, false);
            // Keep sharp pixels sharp where the radius is small.
            let (w, data) = (l.width, &mut l.data);
            let src = data.clone();
            par::rows_mut(data, w * 4, |y, row| {
                for x in 0..w {
                    let rad = r[y * w + x];
                    let t = smoothstep(0.0, 2.0 * f as f32, rad);
                    let i = (y * w + x) * 4;
                    for c in 0..4 {
                        row[x * 4 + c] = src[i + c] + (big.data[i + c] - src[i + c]) * t;
                    }
                }
            });
        }
    });
    Ok(Value::None)
}

/// Each pixel gathers the mean over the aperture at its own radius.
fn gather(data: &[f32], w: usize, h: usize, r: &[f32], shape: &Shape, edge: Edge) -> Vec<f32> {
    let hi = r.iter().fold(0.0f32, |a, &b| a.max(b));
    let pad = (hi * shape.reach()).ceil() as usize + 2;
    let sums = Sums::new(data, w, h, pad, edge);
    let mut out = vec![0.0f32; data.len()];
    par::rows_mut(&mut out, w * 4, |y, row| {
        for x in 0..w {
            let rad = r[y * w + x];
            let i = (y * w + x) * 4;
            if rad < 0.5 {
                // Below half a pixel: blend from sharp toward a tiny disc.
                row[x * 4..x * 4 + 4].copy_from_slice(&data[i..i + 4]);
                if rad <= 0.0 {
                    continue;
                }
            }
            let rr = rad.max(0.5);
            let half = rr * shape.hh;
            let top = (half + 0.5).floor() as isize;
            let mut acc = [0.0f32; 4];
            let mut wsum = 0.0f32;
            let cx = x as f32 + 0.5;
            for dy in -top..=top {
                // Vertical coverage of this pixel row by the shape [-half, half].
                let (y0, y1) = (dy as f32 - 0.5, dy as f32 + 0.5);
                let (a, b) = (y0.max(-half), y1.min(half));
                let cov = b - a;
                if cov <= 0.0 {
                    continue;
                }
                let ym = 0.5 * (a + b) / rr;
                let (l, rt) = shape.span(ym);
                let (xa, xb) = (cx - l * rr, cx + rt * rr);
                let width = (xb - xa).max(0.0);
                if width <= 0.0 {
                    continue;
                }
                let yy = y as isize + dy;
                let mut part = [0.0f32; 4];
                if let Some(sy) = idx(yy, h, edge) {
                    sums.integral(sy, xa, xb, &mut part);
                }
                for c in 0..4 {
                    acc[c] += part[c] * cov;
                }
                wsum += width * cov;
            }
            if wsum > 0.0 {
                let inv = 1.0 / wsum;
                let t = if rad < 0.5 { rad * 2.0 } else { 1.0 };
                for c in 0..4 {
                    let v = acc[c] * inv;
                    row[x * 4 + c] = if t < 1.0 { data[i + c] + (v - data[i + c]) * t } else { v };
                }
            }
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disc_keeps_mass_and_size() {
        let n = 101;
        let mut img = vec![0.0f32; n * n * 4];
        let c = (50 * n + 50) * 4;
        img[c..c + 4].copy_from_slice(&[1.0; 4]);
        let r = vec![10.0f32; n * n];
        for blades in [0usize, 6] {
            let out = gather(&img, n, n, &r, &Shape::new(blades, 0.3), Edge::Transparent);
            let mass: f32 = out.chunks_exact(4).map(|p| p[3]).sum();
            assert!((mass - 1.0).abs() < 0.02, "mass {blades}: {mass}");
            // Area of the disc is pi r^2 = 314 pixels: the impulse spreads evenly.
            let lit = out.chunks_exact(4).filter(|p| p[3] > 0.5 / 314.0).count();
            assert!((lit as f32 - 314.0).abs() < 25.0, "lit {blades}: {lit}");
        }
    }

    #[test]
    fn flat_stays_flat() {
        let n = 40;
        let img = vec![0.5f32; n * n * 4];
        let r: Vec<f32> = (0..n * n).map(|i| (i % n) as f32 * 0.4).collect();
        let out = gather(&img, n, n, &r, &Shape::new(5, 0.0), Edge::Extend);
        for v in out {
            assert!((v - 0.5).abs() < 1e-4);
        }
    }
}
