//! Separable Gaussian and box blur for layers and fields.
//!
//! The Gaussian uses a direct kernel whose taps integrate the Gaussian over each pixel.
//! Above a deviation of 8 px the image is first reduced by box averaging (a power of
//! two per axis), blurred with the exact kernel at the reduced scale, and expanded
//! with bilinear interpolation; the variance those two steps add is subtracted from
//! the kernel, so the result stays a true Gaussian while the cost per pixel stays
//! bounded at any radius. Rows are filtered in place; columns are filtered by
//! transposing in cache-friendly blocks. Box blur uses running sums.

use crate::field::Field;
use crate::layer::Layer;

/// What lies beyond the edge of the image while blurring.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Edge {
    /// Transparent (zero): edges fade.
    #[default]
    Transparent,
    /// The edge pixels repeat outward.
    Extend,
    /// The image wraps around (for tiles).
    Wrap,
}

impl Edge {
    /// Names used by ops.
    pub const NAMES: [&'static str; 3] = ["transparent", "extend", "wrap"];

    /// Looks up an edge mode by name.
    pub fn from_name(name: &str) -> Option<Edge> {
        Some(match name {
            "transparent" => Edge::Transparent,
            "extend" => Edge::Extend,
            "wrap" => Edge::Wrap,
            _ => return None,
        })
    }
}

/// Gaussian blur of a layer with standard deviation `sigma_x`, `sigma_y` in pixels.
/// With `linear`, the blur runs in linear light.
pub fn gaussian_layer(layer: &mut Layer, sigma_x: f32, sigma_y: f32, edge: Edge, linear: bool) {
    if sigma_x <= 0.0 && sigma_y <= 0.0 {
        return;
    }
    if linear {
        crate::color::to_linear_premul(&mut layer.data);
    }
    gaussian_planes::<4>(&mut layer.data, layer.width, layer.height, sigma_x, sigma_y, edge);
    if linear {
        crate::color::to_srgb_premul(&mut layer.data);
    }
}

/// Gaussian blur of a field with standard deviation `sigma` in samples.
pub fn gaussian_field(field: &mut Field, sigma_x: f32, sigma_y: f32, edge: Edge) {
    gaussian_planes::<1>(&mut field.data, field.width, field.height, sigma_x, sigma_y, edge);
}

/// Gaussian blur of an interleaved buffer of `C`-value pixels.
pub fn gaussian_planes<const C: usize>(data: &mut [f32], w: usize, h: usize, sigma_x: f32, sigma_y: f32, edge: Edge) {
    if w == 0 || h == 0 {
        return;
    }
    let fx = reduce_factor(sigma_x);
    let fy = reduce_factor(sigma_y);
    if fx == 1 && fy == 1 {
        separable::<C>(data, w, h, &plan_gauss(sigma_x), &plan_gauss(sigma_y), edge);
        return;
    }
    // Variance added by box reduction ((f^2 - 1) / 12) and bilinear expansion (f^2 / 6).
    let rest = |s: f32, f: usize| {
        let f2 = (f * f) as f32;
        if f == 1 { s } else { ((s * s - (f2 - 1.0) / 12.0 - f2 / 6.0).max(0.0)).sqrt() / f as f32 }
    };
    let (rw, rh) = (w.div_ceil(fx), h.div_ceil(fy));
    let mut small = reduce::<C>(data, w, h, fx, fy, edge);
    separable::<C>(&mut small, rw, rh, &plan_gauss(rest(sigma_x, fx)), &plan_gauss(rest(sigma_y, fy)), edge);
    expand::<C>(&small, rw, rh, fx, fy, data, w, h, edge);
}

const REDUCE_ABOVE: f32 = 8.0;

fn reduce_factor(sigma: f32) -> usize {
    let mut f = 1;
    while sigma / f as f32 >= REDUCE_ABOVE {
        f *= 2;
    }
    f
}

#[inline]
fn edge_index(i: isize, n: usize, edge: Edge) -> Option<usize> {
    match edge {
        Edge::Transparent => (i >= 0 && (i as usize) < n).then_some(i as usize),
        Edge::Extend => Some(i.clamp(0, n as isize - 1) as usize),
        Edge::Wrap => Some(i.rem_euclid(n as isize) as usize),
    }
}

/// Averages `fx x fy` blocks; blocks hanging past the edge follow the edge rule.
fn reduce<const C: usize>(src: &[f32], w: usize, h: usize, fx: usize, fy: usize, edge: Edge) -> Vec<f32> {
    let (rw, rh) = (w.div_ceil(fx), h.div_ceil(fy));
    let mut out = vec![0.0f32; rw * rh * C];
    let norm = 1.0 / (fx * fy) as f32;
    crate::par::rows_mut(&mut out, rw * C, |j, row| {
        for b in 0..fy {
            let Some(y) = edge_index((j * fy + b) as isize, h, edge) else { continue };
            let srow = &src[y * w * C..(y + 1) * w * C];
            for i in 0..rw {
                let mut acc = [0.0f32; C];
                for a in 0..fx {
                    if let Some(x) = edge_index((i * fx + a) as isize, w, edge) {
                        for c in 0..C {
                            acc[c] += srow[x * C + c];
                        }
                    }
                }
                for c in 0..C {
                    row[i * C + c] += acc[c] * norm;
                }
            }
        }
    });
    out
}

/// Bilinear expansion of a reduced image back onto the full grid.
#[allow(clippy::too_many_arguments)]
fn expand<const C: usize>(
    small: &[f32],
    rw: usize,
    rh: usize,
    fx: usize,
    fy: usize,
    dst: &mut [f32],
    w: usize,
    h: usize,
    edge: Edge,
) {
    let taps = |n: usize, f: usize, rn: usize| -> Vec<(Option<usize>, Option<usize>, f32)> {
        (0..n)
            .map(|x| {
                let u = (x as f32 + 0.5) / f as f32 - 0.5;
                let i0 = u.floor();
                (edge_index(i0 as isize, rn, edge), edge_index(i0 as isize + 1, rn, edge), u - i0)
            })
            .collect()
    };
    let tx = taps(w, fx, rw);
    let ty = taps(h, fy, rh);
    let zero = [0.0f32; C];
    crate::par::rows_mut(dst, w * C, |y, row| {
        let (r0, r1, t) = ty[y];
        let srow = |r: Option<usize>| r.map(|r| &small[r * rw * C..(r + 1) * rw * C]);
        let (a, b) = (srow(r0), srow(r1));
        for (x, &(c0, c1, s)) in tx.iter().enumerate() {
            let px = |rowo: Option<&[f32]>, c: Option<usize>| -> [f32; C] {
                match (rowo, c) {
                    (Some(r), Some(c)) => r[c * C..c * C + C].try_into().unwrap(),
                    _ => zero,
                }
            };
            let (p00, p01, p10, p11) = (px(a, c0), px(a, c1), px(b, c0), px(b, c1));
            for c in 0..C {
                let top = p00[c] + (p01[c] - p00[c]) * s;
                let bot = p10[c] + (p11[c] - p10[c]) * s;
                row[x * C + c] = top + (bot - top) * t;
            }
        }
    });
}

/// Box blur of a layer: `passes` box filters of radius `rx`, `ry` pixels (fractional
/// radii weight the outermost taps).
pub fn box_layer(layer: &mut Layer, rx: f32, ry: f32, passes: usize, edge: Edge, linear: bool) {
    if linear {
        crate::color::to_linear_premul(&mut layer.data);
    }
    separable::<4>(&mut layer.data, layer.width, layer.height, &plan_box(rx, passes), &plan_box(ry, passes), edge);
    if linear {
        crate::color::to_srgb_premul(&mut layer.data);
    }
}

/// Box blur of a field; see [`box_layer`].
pub fn box_field(field: &mut Field, rx: f32, ry: f32, passes: usize, edge: Edge) {
    separable::<1>(&mut field.data, field.width, field.height, &plan_box(rx, passes), &plan_box(ry, passes), edge);
}

/// How one axis is filtered.
#[derive(Clone, Debug)]
enum Plan {
    Identity,
    Direct(Vec<f32>),
    Boxes { r: usize, alpha: f64, passes: usize },
}

impl Plan {
    fn pad(&self) -> usize {
        match self {
            Plan::Identity => 0,
            Plan::Direct(k) => k.len() / 2,
            Plan::Boxes { r, passes, .. } => passes * (r + 1),
        }
    }
}

fn plan_gauss(sigma: f32) -> Plan {
    if !(sigma > 0.0) {
        return Plan::Identity;
    }
    Plan::Direct(gauss_kernel(sigma as f64))
}

fn plan_box(radius: f32, passes: usize) -> Plan {
    if !(radius > 0.0) || passes == 0 {
        return Plan::Identity;
    }
    let r = radius.floor() as usize;
    Plan::Boxes { r, alpha: (radius - r as f32) as f64, passes }
}

/// Taps that integrate a unit Gaussian over each pixel, normalized to sum to one.
fn gauss_kernel(sigma: f64) -> Vec<f32> {
    let rad = (sigma * 3.5).ceil().max(1.0) as i64;
    let cdf = |x: f64| 0.5 * (1.0 + erf(x / (sigma * std::f64::consts::SQRT_2)));
    let mut k: Vec<f64> = (-rad..=rad).map(|i| cdf(i as f64 + 0.5) - cdf(i as f64 - 0.5)).collect();
    let sum: f64 = k.iter().sum();
    k.iter_mut().for_each(|v| *v /= sum);
    k.into_iter().map(|v| v as f32).collect()
}

/// Error function (Abramowitz and Stegun 7.1.26, absolute error below 1.5e-7).
pub fn erf(x: f64) -> f64 {
    let t = 1.0 / (1.0 + 0.327_591_1 * x.abs());
    let y = 1.0
        - (((((1.061_405_429 * t - 1.453_152_027) * t) + 1.421_413_741) * t - 0.284_496_736) * t + 0.254_829_592)
            * t
            * (-x * x).exp();
    y.copysign(x)
}

#[derive(Default)]
struct Scratch {
    a: Vec<f32>,
    b: Vec<f32>,
    prefix: Vec<f64>,
}

fn separable<const C: usize>(data: &mut [f32], w: usize, h: usize, px: &Plan, py: &Plan, edge: Edge) {
    if w == 0 || h == 0 {
        return;
    }
    if !matches!(px, Plan::Identity) {
        filter_rows::<C>(data, w, px, edge);
    }
    if !matches!(py, Plan::Identity) {
        let mut t = vec![0.0f32; data.len()];
        transpose::<C>(data, w, h, &mut t);
        filter_rows::<C>(&mut t, h, py, edge);
        transpose::<C>(&t, h, w, data);
    }
}

fn filter_rows<const C: usize>(data: &mut [f32], n: usize, plan: &Plan, edge: Edge) {
    crate::par::rows_mut_init(data, n * C, Scratch::default, |s, _, row| filter_row::<C>(row, n, plan, edge, s));
}

fn filter_row<const C: usize>(row: &mut [f32], n: usize, plan: &Plan, edge: Edge, s: &mut Scratch) {
    let p = plan.pad();
    let len = n + 2 * p;
    s.a.resize(len * C, 0.0);
    for i in 0..len {
        let src = i as isize - p as isize;
        let idx = match edge {
            Edge::Transparent => (src >= 0 && (src as usize) < n).then_some(src as usize),
            Edge::Extend => Some(src.clamp(0, n as isize - 1) as usize),
            Edge::Wrap => Some(src.rem_euclid(n as isize) as usize),
        };
        let dst = &mut s.a[i * C..i * C + C];
        match idx {
            Some(j) => dst.copy_from_slice(&row[j * C..j * C + C]),
            None => dst.fill(0.0),
        }
    }
    match plan {
        Plan::Identity => {}
        Plan::Direct(k) => {
            for i in 0..n {
                let mut acc = [0.0f32; C];
                let base = &s.a[i * C..(i + k.len()) * C];
                for (j, &kw) in k.iter().enumerate() {
                    for c in 0..C {
                        acc[c] += kw * base[j * C + c];
                    }
                }
                row[i * C..i * C + C].copy_from_slice(&acc);
            }
        }
        Plan::Boxes { r, alpha, passes } => {
            s.b.resize(len * C, 0.0);
            s.prefix.resize((len + 1) * C, 0.0);
            for _ in 0..*passes {
                box_pass::<C>(&s.a, &mut s.b, len, *r, *alpha, &mut s.prefix);
                std::mem::swap(&mut s.a, &mut s.b);
            }
            row.copy_from_slice(&s.a[p * C..(p + n) * C]);
        }
    }
}

/// One extended-box pass over a padded row. Only the interior is computed; values
/// within `r + 1` of the buffer ends are copied, which the padding makes harmless.
fn box_pass<const C: usize>(src: &[f32], dst: &mut [f32], len: usize, r: usize, alpha: f64, prefix: &mut [f64]) {
    for c in 0..C {
        prefix[c] = 0.0;
    }
    for i in 0..len {
        for c in 0..C {
            prefix[(i + 1) * C + c] = prefix[i * C + c] + src[i * C + c] as f64;
        }
    }
    let norm = 1.0 / (2.0 * r as f64 + 1.0 + 2.0 * alpha);
    let lo = r + 1;
    let hi = len.saturating_sub(r + 1);
    dst[..lo.min(len) * C].copy_from_slice(&src[..lo.min(len) * C]);
    if hi > lo {
        dst[hi * C..].copy_from_slice(&src[hi * C..]);
        for i in lo..hi {
            for c in 0..C {
                let sum = prefix[(i + r + 1) * C + c] - prefix[(i - r) * C + c]
                    + alpha * (src[(i + r + 1) * C + c] as f64 + src[(i - r - 1) * C + c] as f64);
                dst[i * C + c] = (sum * norm) as f32;
            }
        }
    } else {
        dst.copy_from_slice(src);
    }
}

/// Transposes a `w x h` image of `C`-value pixels into `dst` (`h x w`).
pub(crate) fn transpose<const C: usize>(src: &[f32], w: usize, h: usize, dst: &mut [f32]) {
    const B: usize = 32;
    crate::par::bands_mut(dst, h * C, B, |x0, band| {
        let rows = band.len() / (h * C);
        for y in 0..h {
            let srow = &src[y * w * C..];
            for dx in 0..rows {
                let x = x0 + dx;
                band[(dx * h + y) * C..(dx * h + y) * C + C].copy_from_slice(&srow[x * C..x * C + C]);
            }
        }
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::color::Color;

    fn impulse(n: usize) -> Field {
        let mut f = Field::new(n, n, crate::Rect::new(0.0, 0.0, n as f64, n as f64));
        f.data[(n / 2) * n + n / 2] = 1.0;
        f
    }

    fn variance_x(f: &Field) -> f64 {
        let c = (f.width / 2) as f64;
        let row = &f.data[(f.height / 2) * f.width..(f.height / 2 + 1) * f.width];
        let total: f64 = row.iter().map(|&v| v as f64).sum();
        row.iter().enumerate().map(|(i, &v)| v as f64 * (i as f64 - c).powi(2)).sum::<f64>() / total
    }

    #[test]
    fn variance_matches_sigma_and_mass_is_kept() {
        for sigma in [0.7f32, 2.0, 3.0, 5.5, 6.0, 7.5, 11.0, 20.0, 40.0] {
            let mut f = impulse(513);
            gaussian_field(&mut f, sigma, sigma, Edge::Transparent);
            let mass: f64 = f.data.iter().map(|&v| v as f64).sum();
            assert!((mass - 1.0).abs() < 1e-4, "mass {sigma} {mass}");
            let var = variance_x(&f);
            // Direct kernels add the pixel-integration variance of 1/12.
            let want = (sigma as f64).powi(2) + if sigma < REDUCE_ABOVE { 1.0 / 12.0 } else { 0.0 };
            assert!((var - want).abs() / want < 0.02, "sigma {sigma}: var {var} want {want}");
            // Close to a true Gaussian profile.
            let c = 256usize;
            let peak = f.data[c * 513 + c] as f64;
            let ideal = 1.0 / (std::f64::consts::TAU * want);
            eprintln!("sigma {sigma}: peak err {:.4}", (peak - ideal) / ideal);
            assert!((peak - ideal).abs() / ideal < 0.03, "peak {sigma}: {peak} vs {ideal}");
        }
    }

    #[test]
    fn edges_and_flat_fields() {
        let mut l = Layer::filled(40, 30, 1.0, Color::rgb(0.5, 0.25, 1.0));
        gaussian_layer(&mut l, 6.0, 6.0, Edge::Extend, true);
        for v in l.data.chunks_exact(4) {
            assert!((v[0] - 0.5).abs() < 1e-4 && (v[1] - 0.25).abs() < 1e-4 && (v[3] - 1.0).abs() < 1e-5);
        }
        let mut l = Layer::filled(40, 30, 1.0, Color::WHITE);
        gaussian_layer(&mut l, 6.0, 6.0, Edge::Transparent, false);
        assert!(l.pixel(0, 0)[3] < 0.5 && l.pixel(20, 15)[3] > 0.95);
        let mut l = Layer::filled(40, 30, 1.0, Color::WHITE);
        box_layer(&mut l, 3.5, 2.0, 2, Edge::Wrap, false);
        assert!((l.pixel(0, 0)[3] - 1.0).abs() < 1e-5);
    }

    #[test]
    fn deterministic_across_thread_counts() {
        let mut base = Layer::new(301, 203, 1.0);
        let mut r = crate::rng::rng(1, 0);
        base.data.iter_mut().for_each(|v| *v = r.f32());
        let run = |t| {
            let mut l = base.clone();
            crate::par::with_threads(t, || gaussian_layer(&mut l, 9.0, 4.0, Edge::Transparent, true));
            l.data
        };
        assert_eq!(run(1), run(7));
    }
}
