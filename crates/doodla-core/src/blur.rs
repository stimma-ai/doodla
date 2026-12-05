//! Separable Gaussian and box blur for layers and fields.
//!
//! The Gaussian uses a direct symmetric kernel whose taps integrate the Gaussian over
//! each pixel. Above a deviation of 8 px the image is first reduced by box averaging
//! (a power of two per axis), blurred with the exact kernel at the reduced scale, and
//! expanded with bilinear interpolation; the variance those two steps add is subtracted
//! from the kernel, so the result stays a true Gaussian while the cost per pixel stays
//! bounded at any radius. Rows are filtered in place; columns are filtered in
//! cache-resident vertical strips with no full-image transpose. Box blur uses `f64`
//! running sums.

use crate::field::Field;
use crate::layer::Layer;
use crate::simd;
use crate::simd::MulAdd;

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
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return;
    }
    let sigma_x = clamp_sigma(sigma_x, w);
    let sigma_y = clamp_sigma(sigma_y, h);
    if sigma_x <= 0.0 && sigma_y <= 0.0 {
        return;
    }
    let fx = reduce_factor(sigma_x, w);
    let fy = reduce_factor(sigma_y, h);
    if edge == Edge::Wrap && (!w.is_multiple_of(fx) || !h.is_multiple_of(fy)) {
        if linear {
            convert_rows(&mut layer.data, w, true);
        }
        gaussian_wrap_fractional::<4>(&mut layer.data, w, h, sigma_x, sigma_y, fx, fy);
        if linear {
            convert_rows(&mut layer.data, w, false);
        }
        return;
    }
    if linear && (fx > 1 || fy > 1) {
        // Fuse linear decode into reduction and sRGB encode into expansion so we touch
        // the full-resolution buffer once on read and once on write.
        let rest = |s: f32, f: usize| {
            let f2 = (f * f) as f32;
            if f == 1 { s } else { ((s * s - (f2 - 1.0) / 12.0 - f2 / 6.0).max(0.0)).sqrt() / f as f32 }
        };
        let (rw, rh) = (w.div_ceil(fx), h.div_ceil(fy));
        let mut small = reduce_rgba_linear(&layer.data, w, h, fx, fy, edge);
        separable::<4>(&mut small, rw, rh, &plan_gauss(rest(sigma_x, fx)), &plan_gauss(rest(sigma_y, fy)), edge);
        expand::<4>(&small, rw, rh, fx, fy, &mut layer.data, w, h, edge, true);
        return;
    }
    if fx == 1 && fy == 1 {
        separable_linear::<4>(&mut layer.data, w, h, &plan_gauss(sigma_x), &plan_gauss(sigma_y), edge, linear);
        return;
    }
    gaussian_planes::<4>(&mut layer.data, w, h, sigma_x, sigma_y, edge);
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
    let sigma_x = clamp_sigma(sigma_x, w);
    let sigma_y = clamp_sigma(sigma_y, h);
    let fx = reduce_factor(sigma_x, w);
    let fy = reduce_factor(sigma_y, h);
    if edge == Edge::Wrap && (!w.is_multiple_of(fx) || !h.is_multiple_of(fy)) {
        gaussian_wrap_fractional::<C>(data, w, h, sigma_x, sigma_y, fx, fy);
        return;
    }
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
    expand::<C>(&small, rw, rh, fx, fy, data, w, h, edge, false);
}

const REDUCE_ABOVE: f32 = 8.0;

/// Deviations above this many times the image size change nothing visible (the image
/// is spread to near zero, or to its edge color with `Extend`); capping there keeps
/// kernels and reduction factors bounded for any input, including infinity.
const MAX_SIGMA_PER_PIXEL: f32 = 64.0;

/// A usable deviation: NaN and negative become 0, and huge values are capped.
fn clamp_sigma(sigma: f32, n: usize) -> f32 {
    if sigma > 0.0 { sigma.min(MAX_SIGMA_PER_PIXEL * n.max(1) as f32) } else { 0.0 }
}

/// The power-of-two reduction for a deviation, never more than the image size needs.
fn reduce_factor(sigma: f32, n: usize) -> usize {
    let cap = n.max(1).next_power_of_two();
    let mut f = 1;
    while f < cap && sigma / f as f32 >= REDUCE_ABOVE {
        f *= 2;
    }
    f
}

/// Converts interleaved RGBA rows to linear light (`to_linear`) or back to sRGB.
fn convert_rows(data: &mut [f32], w: usize, to_linear: bool) {
    crate::par::rows_mut(data, w * 4, |_, row| {
        if to_linear {
            simd::to_linear_premul_slice(row);
        } else {
            simd::to_srgb_premul_slice(row);
        }
    });
}

/// A linear map between two sample grids along one axis: for each output, the input
/// indices and weights.
struct AxisMap {
    start: Vec<usize>,
    idx: Vec<usize>,
    wgt: Vec<f32>,
}

impl AxisMap {
    fn taps(&self, o: usize) -> impl Iterator<Item = (usize, f32)> + '_ {
        let (a, b) = (self.start[o], self.start[o + 1]);
        self.idx[a..b].iter().copied().zip(self.wgt[a..b].iter().copied())
    }

    fn len(&self) -> usize {
        self.start.len() - 1
    }

    /// Area averaging of `n` samples into `m` cells of `n / m` samples each, on a circle.
    fn reduce_wrap(n: usize, m: usize) -> Self {
        let s = n as f64 / m as f64;
        let mut out = AxisMap { start: vec![0], idx: Vec::new(), wgt: Vec::new() };
        for j in 0..m {
            let (a, b) = (j as f64 * s, (j + 1) as f64 * s);
            let mut i = a.floor() as usize;
            while (i as f64) < b {
                let overlap = (b.min(i as f64 + 1.0) - a.max(i as f64)).max(0.0);
                if overlap > 0.0 {
                    out.idx.push(i % n);
                    out.wgt.push((overlap / s) as f32);
                }
                i += 1;
            }
            out.start.push(out.idx.len());
        }
        out
    }

    /// Bilinear expansion of `m` cells back onto `n` samples, on a circle.
    fn expand_wrap(m: usize, n: usize) -> Self {
        let s = n as f64 / m as f64;
        let mut out = AxisMap { start: vec![0], idx: Vec::new(), wgt: Vec::new() };
        for x in 0..n {
            let u = (x as f64 + 0.5) / s - 0.5;
            let i0 = u.floor();
            let t = (u - i0) as f32;
            let i0 = i0 as isize;
            out.idx.push(i0.rem_euclid(m as isize) as usize);
            out.wgt.push(1.0 - t);
            out.idx.push((i0 + 1).rem_euclid(m as isize) as usize);
            out.wgt.push(t);
            out.start.push(out.idx.len());
        }
        out
    }
}

/// Applies `map` along rows: `w`-wide rows become `map.len()`-wide rows.
fn map_rows<const C: usize>(src: &[f32], w: usize, h: usize, map: &AxisMap) -> Vec<f32> {
    let nw = map.len();
    let mut out = vec![0.0f32; nw * h * C];
    crate::par::rows_mut(&mut out, nw * C, |y, row| {
        let srow = &src[y * w * C..(y + 1) * w * C];
        for o in 0..nw {
            let mut acc = [0.0f32; C];
            for (i, wt) in map.taps(o) {
                for c in 0..C {
                    acc[c] = srow[i * C + c].madd(wt, acc[c]);
                }
            }
            row[o * C..o * C + C].copy_from_slice(&acc);
        }
    });
    out
}

/// Applies `map` along columns: `h` rows become `map.len()` rows.
fn map_cols<const C: usize>(src: &[f32], w: usize, map: &AxisMap, out: &mut [f32]) {
    let rl = w * C;
    crate::par::rows_mut(out, rl, |o, row| {
        row.fill(0.0);
        for (i, wt) in map.taps(o) {
            let srow = &src[i * rl..(i + 1) * rl];
            for (d, &v) in row.iter_mut().zip(srow) {
                *d = v.madd(wt, *d);
            }
        }
    });
}

/// Circular Gaussian for sizes the power-of-two reduction does not divide: the image is
/// area-averaged onto a grid whose cells exactly tile the period, blurred there with
/// wrapping, and expanded back, so the blur keeps its mass and moves with the input.
fn gaussian_wrap_fractional<const C: usize>(
    data: &mut [f32],
    w: usize,
    h: usize,
    sigma_x: f32,
    sigma_y: f32,
    fx: usize,
    fy: usize,
) {
    let cells = |n: usize, f: usize| ((n as f64 / f as f64).round() as usize).clamp(1, n);
    let (rw, rh) = (cells(w, fx), cells(h, fy));
    // Variance added by area reduction and bilinear expansion at scale `s`.
    let rest = |sigma: f32, n: usize, m: usize| {
        if m == n {
            return sigma;
        }
        let s = (n as f64 / m as f64) as f32;
        let s2 = s * s;
        ((sigma * sigma - (s2 - 1.0) / 12.0 - s2 / 6.0).max(0.0)).sqrt() / s
    };
    let small = map_rows::<C>(data, w, h, &AxisMap::reduce_wrap(w, rw));
    let mut small2 = vec![0.0f32; rw * rh * C];
    map_cols::<C>(&small, rw, &AxisMap::reduce_wrap(h, rh), &mut small2);
    separable::<C>(
        &mut small2,
        rw,
        rh,
        &plan_gauss(rest(sigma_x, w, rw)),
        &plan_gauss(rest(sigma_y, h, rh)),
        Edge::Wrap,
    );
    let mut tall = vec![0.0f32; rw * h * C];
    map_cols::<C>(&small2, rw, &AxisMap::expand_wrap(rh, h), &mut tall);
    let wide = map_rows::<C>(&tall, rw, h, &AxisMap::expand_wrap(rw, w));
    data.copy_from_slice(&wide);
}

#[inline]
fn edge_index(i: isize, n: usize, edge: Edge) -> Option<usize> {
    match edge {
        Edge::Transparent => (i >= 0 && (i as usize) < n).then_some(i as usize),
        Edge::Extend => Some(i.clamp(0, n as isize - 1) as usize),
        Edge::Wrap => Some(i.rem_euclid(n as isize) as usize),
    }
}

#[inline]
fn accumulate_reduced_row<const C: usize>(
    srow: &[f32],
    w: usize,
    fx: usize,
    rw: usize,
    norm: f32,
    edge: Edge,
    out: &mut [f32],
) {
    let full = w / fx;
    for i in 0..full {
        let base = i * fx * C;
        let mut acc = [0.0f32; C];
        for a in 0..fx {
            let p = base + a * C;
            for c in 0..C {
                acc[c] += srow[p + c];
            }
        }
        let o = i * C;
        for c in 0..C {
            out[o + c] += acc[c] * norm;
        }
    }
    for i in full..rw {
        let mut acc = [0.0f32; C];
        for a in 0..fx {
            if let Some(x) = edge_index((i * fx + a) as isize, w, edge) {
                let p = x * C;
                for c in 0..C {
                    acc[c] += srow[p + c];
                }
            }
        }
        let o = i * C;
        for c in 0..C {
            out[o + c] += acc[c] * norm;
        }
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
            accumulate_reduced_row::<C>(srow, w, fx, rw, norm, edge, row);
        }
    });
    out
}

/// Fused linear-light decode + `fx x fy` box reduction for RGBA layers.
fn reduce_rgba_linear(src: &[f32], w: usize, h: usize, fx: usize, fy: usize, edge: Edge) -> Vec<f32> {
    let (rw, rh) = (w.div_ceil(fx), h.div_ceil(fy));
    let mut out = vec![0.0f32; rw * rh * 4];
    let norm = 1.0 / (fx * fy) as f32;
    crate::par::rows_mut_init(
        &mut out,
        rw * 4,
        || vec![0.0f32; w * 4],
        |lin, j, row| {
            for b in 0..fy {
                let Some(y) = edge_index((j * fy + b) as isize, h, edge) else { continue };
                let srow = &src[y * w * 4..(y + 1) * w * 4];
                simd::copy_to_linear_premul_slice(srow, lin);
                accumulate_reduced_row::<4>(lin, w, fx, rw, norm, edge, row);
            }
        },
    );
    out
}

/// Bilinear expansion of a reduced image back onto the full grid.
/// When `to_srgb` is true (only valid for `C == 4`), encodes each expanded row back to sRGB
/// while it is hot in L1 cache.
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
    to_srgb: bool,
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

    // Find the contiguous interior x range where both c0 and c1 are `Some`.
    let x_lo = tx.iter().position(|t| t.0.is_some() && t.1.is_some()).unwrap_or(w);
    let x_hi = tx.iter().rposition(|t| t.0.is_some() && t.1.is_some()).map_or(x_lo, |p| p + 1);
    let tx_in: Vec<(usize, usize, f32)> =
        tx[x_lo..x_hi].iter().map(|&(c0, c1, s)| (c0.unwrap() * C, c1.unwrap() * C, s)).collect();

    let zero = [0.0f32; C];
    crate::par::rows_mut(dst, w * C, |y, row| {
        let (r0, r1, t) = ty[y];
        let srow = |r: Option<usize>| r.map(|r| &small[r * rw * C..(r + 1) * rw * C]);
        let (a, b) = (srow(r0), srow(r1));
        if let (Some(ra), Some(rb)) = (a, b) {
            let slow = |row: &mut [f32], range: std::ops::Range<usize>| {
                for x in range {
                    let (c0, c1, s) = tx[x];
                    let p00 = c0.map_or(&zero[..], |c| &ra[c * C..c * C + C]);
                    let p01 = c1.map_or(&zero[..], |c| &ra[c * C..c * C + C]);
                    let p10 = c0.map_or(&zero[..], |c| &rb[c * C..c * C + C]);
                    let p11 = c1.map_or(&zero[..], |c| &rb[c * C..c * C + C]);
                    let o = x * C;
                    for c in 0..C {
                        let top = (p01[c] - p00[c]).madd(s, p00[c]);
                        let bot = (p11[c] - p10[c]).madd(s, p10[c]);
                        row[o + c] = (bot - top).madd(t, top);
                    }
                }
            };
            slow(row, 0..x_lo);
            for (idx, &(c0, c1, s)) in tx_in.iter().enumerate() {
                let o = (x_lo + idx) * C;
                for c in 0..C {
                    let top = (ra[c1 + c] - ra[c0 + c]).madd(s, ra[c0 + c]);
                    let bot = (rb[c1 + c] - rb[c0 + c]).madd(s, rb[c0 + c]);
                    row[o + c] = (bot - top).madd(t, top);
                }
            }
            slow(row, x_hi..w);
        } else {
            for (x, &(c0, c1, s)) in tx.iter().enumerate() {
                let p00 = match (a, c0) {
                    (Some(r), Some(c)) => &r[c * C..c * C + C],
                    _ => &zero[..],
                };
                let p01 = match (a, c1) {
                    (Some(r), Some(c)) => &r[c * C..c * C + C],
                    _ => &zero[..],
                };
                let p10 = match (b, c0) {
                    (Some(r), Some(c)) => &r[c * C..c * C + C],
                    _ => &zero[..],
                };
                let p11 = match (b, c1) {
                    (Some(r), Some(c)) => &r[c * C..c * C + C],
                    _ => &zero[..],
                };
                let o = x * C;
                for c in 0..C {
                    let top = (p01[c] - p00[c]).madd(s, p00[c]);
                    let bot = (p11[c] - p10[c]).madd(s, p10[c]);
                    row[o + c] = (bot - top).madd(t, top);
                }
            }
        }
        if to_srgb && C == 4 {
            simd::to_srgb_premul_slice(row);
        }
    });
}

/// Box blur of a layer: `passes` box filters of radius `rx`, `ry` pixels (fractional
/// radii weight the outermost taps).
pub fn box_layer(layer: &mut Layer, rx: f32, ry: f32, passes: usize, edge: Edge, linear: bool) {
    separable_linear::<4>(
        &mut layer.data,
        layer.width,
        layer.height,
        &plan_box(rx, passes, layer.width),
        &plan_box(ry, passes, layer.height),
        edge,
        linear,
    );
}

/// Box blur of a field; see [`box_layer`].
pub fn box_field(field: &mut Field, rx: f32, ry: f32, passes: usize, edge: Edge) {
    let (w, h) = (field.width, field.height);
    separable::<1>(&mut field.data, w, h, &plan_box(rx, passes, w), &plan_box(ry, passes, h), edge);
}

/// How one axis is filtered.
#[derive(Clone, Debug)]
enum Plan {
    Identity,
    /// Half of a symmetric Gaussian kernel: `half[0]` is center, `half[d]` is `±d`.
    SymGauss(Vec<f32>),
    Boxes {
        r: usize,
        alpha: f64,
        passes: usize,
    },
}

impl Plan {
    fn pad(&self) -> usize {
        match self {
            Plan::Identity => 0,
            Plan::SymGauss(half) => half.len() - 1,
            Plan::Boxes { r, passes, .. } => passes * (r + 1),
        }
    }
}

fn plan_gauss(sigma: f32) -> Plan {
    if !(sigma > 0.0) {
        return Plan::Identity;
    }
    Plan::SymGauss(gauss_half_kernel(sigma as f64))
}

fn plan_box(radius: f32, passes: usize, n: usize) -> Plan {
    if !(radius > 0.0) || passes == 0 {
        return Plan::Identity;
    }
    // Like the Gaussian's cap: wider boxes change nothing visible and would need
    // unbounded padding.
    let radius = radius.min(MAX_SIGMA_PER_PIXEL * n.max(1) as f32);
    let r = radius.floor() as usize;
    Plan::Boxes { r, alpha: (radius - r as f32) as f64, passes }
}

/// Center and positive-side taps that integrate a unit Gaussian over each pixel,
/// normalized so `half[0] + 2 * sum(half[1..]) == 1`.
fn gauss_half_kernel(sigma: f64) -> Vec<f32> {
    let rad = (sigma * 3.5).ceil().max(1.0) as i64;
    let cdf = |x: f64| 0.5 * (1.0 + erf(x / (sigma * std::f64::consts::SQRT_2)));
    let mut half: Vec<f64> = (0..=rad).map(|i| cdf(i as f64 + 0.5) - cdf(i as f64 - 0.5)).collect();
    let sum = half[0] + 2.0 * half[1..].iter().sum::<f64>();
    half.iter_mut().for_each(|v| *v /= sum);
    half.into_iter().map(|v| v as f32).collect()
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
struct RowScratch {
    a: Vec<f32>,
    b: Vec<f32>,
}

#[derive(Default)]
struct StripScratch {
    a: Vec<f32>,
    b: Vec<f32>,
    sum: Vec<f64>,
}

fn separable<const C: usize>(data: &mut [f32], w: usize, h: usize, px: &Plan, py: &Plan, edge: Edge) {
    separable_linear::<C>(data, w, h, px, py, edge, false);
}

fn separable_linear<const C: usize>(
    data: &mut [f32],
    w: usize,
    h: usize,
    px: &Plan,
    py: &Plan,
    edge: Edge,
    linear: bool,
) {
    if w == 0 || h == 0 {
        return;
    }
    let do_x = !matches!(px, Plan::Identity);
    let do_y = !matches!(py, Plan::Identity);
    match (do_x, do_y) {
        (true, true) => {
            filter_rows::<C>(data, w, px, edge, linear, false);
            filter_cols::<C>(data, w, h, py, edge, false, linear);
        }
        (true, false) => {
            filter_rows::<C>(data, w, px, edge, linear, linear);
        }
        (false, true) => {
            filter_cols::<C>(data, w, h, py, edge, linear, linear);
        }
        (false, false) => {}
    }
}

fn filter_rows<const C: usize>(data: &mut [f32], n: usize, plan: &Plan, edge: Edge, to_linear: bool, to_srgb: bool) {
    crate::par::rows_mut_init(data, n * C, RowScratch::default, |s, _, row| {
        if to_linear && C == 4 {
            simd::to_linear_premul_slice(row);
        }
        filter_row::<C>(row, n, plan, edge, s);
        if to_srgb && C == 4 {
            simd::to_srgb_premul_slice(row);
        }
    });
}

fn fill_pad_h<const C: usize>(row: &[f32], n: usize, p: usize, edge: Edge, dst: &mut [f32]) {
    dst[p * C..(p + n) * C].copy_from_slice(row);
    match edge {
        Edge::Transparent => {
            dst[..p * C].fill(0.0);
            dst[(p + n) * C..(n + 2 * p) * C].fill(0.0);
        }
        Edge::Extend => {
            let first = &row[..C];
            let last = &row[(n - 1) * C..n * C];
            for i in 0..p {
                dst[i * C..(i + 1) * C].copy_from_slice(first);
                dst[(p + n + i) * C..(p + n + i + 1) * C].copy_from_slice(last);
            }
        }
        Edge::Wrap => {
            for i in 0..p {
                let li = (i as isize - p as isize).rem_euclid(n as isize) as usize;
                let ri = i % n;
                dst[i * C..(i + 1) * C].copy_from_slice(&row[li * C..(li + 1) * C]);
                dst[(p + n + i) * C..(p + n + i + 1) * C].copy_from_slice(&row[ri * C..(ri + 1) * C]);
            }
        }
    }
}

fn filter_row<const C: usize>(row: &mut [f32], n: usize, plan: &Plan, edge: Edge, s: &mut RowScratch) {
    let p = plan.pad();
    let len = n + 2 * p;
    s.a.resize(len * C, 0.0);
    fill_pad_h::<C>(row, n, p, edge, &mut s.a);
    match plan {
        Plan::Identity => {}
        Plan::SymGauss(half) => {
            simd::convolve_sym_h::<C>(&s.a, row, n, half);
        }
        Plan::Boxes { r, alpha, passes } => {
            s.b.resize(len * C, 0.0);
            for _ in 0..*passes {
                box_pass_h::<C>(&s.a, &mut s.b, len, *r, *alpha);
                std::mem::swap(&mut s.a, &mut s.b);
            }
            row.copy_from_slice(&s.a[p * C..(p + n) * C]);
        }
    }
}

/// One extended-box pass over a padded horizontal row using an `f64` running sum.
fn box_pass_h<const C: usize>(src: &[f32], dst: &mut [f32], len: usize, r: usize, alpha: f64) {
    let norm = 1.0 / (2.0 * r as f64 + 1.0 + 2.0 * alpha);
    let lo = r + 1;
    let hi = len.saturating_sub(r + 1);
    if hi <= lo {
        dst.copy_from_slice(src);
        return;
    }
    dst[..lo * C].copy_from_slice(&src[..lo * C]);
    dst[hi * C..len * C].copy_from_slice(&src[hi * C..len * C]);

    // Initial window for i = lo is indices [lo - r ..= lo + r] = [1 ..= 2*r + 1].
    let mut sum = [0.0f64; C];
    for j in 1..=(2 * r + 1) {
        let base = j * C;
        for c in 0..C {
            sum[c] += src[base + c] as f64;
        }
    }
    if alpha == 0.0 {
        for i in lo..hi {
            let out = i * C;
            let add_i = (i + r + 1) * C;
            let sub_i = (i - r) * C;
            for c in 0..C {
                dst[out + c] = (sum[c] * norm) as f32;
                sum[c] += src[add_i + c] as f64 - src[sub_i + c] as f64;
            }
        }
    } else {
        for i in lo..hi {
            let out = i * C;
            let add_i = (i + r + 1) * C;
            let sub_i = (i - r) * C;
            let far_l = (i - r - 1) * C;
            for c in 0..C {
                let s = sum[c] + alpha * (src[add_i + c] as f64 + src[far_l + c] as f64);
                dst[out + c] = (s * norm) as f32;
                sum[c] += src[add_i + c] as f64 - src[sub_i + c] as f64;
            }
        }
    }
}

/// Filters columns in place using L2-resident vertical strips (64 floats = 256 bytes wide,
/// 4 cache lines) — zero full-image allocation and zero transposes.
fn filter_cols<const C: usize>(
    data: &mut [f32],
    w: usize,
    h: usize,
    plan: &Plan,
    edge: Edge,
    to_linear: bool,
    to_srgb: bool,
) {
    // 64 floats per strip = 16 RGBA pixels or 64 Field samples (multiple of 64-byte cache line).
    let strip_floats = 64;
    let p = plan.pad();
    let len = h + 2 * p;
    crate::par::strips_mut_init(data, w * C, h, strip_floats, StripScratch::default, |s, _, strip| {
        let sf = strip.width();
        s.a.resize(len * sf, 0.0);
        // Copy interior rows of this strip into padded scratch (with optional fused linear decode).
        if to_linear && C == 4 {
            for y in 0..h {
                simd::copy_to_linear_premul_slice(strip.row(y), &mut s.a[(p + y) * sf..(p + y + 1) * sf]);
            }
        } else {
            for y in 0..h {
                s.a[(p + y) * sf..(p + y + 1) * sf].copy_from_slice(strip.row(y));
            }
        }
        // Fill top and bottom padding rows from the already-copied interior of `s.a`.
        match edge {
            Edge::Transparent => {
                s.a[..p * sf].fill(0.0);
                s.a[(p + h) * sf..len * sf].fill(0.0);
            }
            Edge::Extend => {
                for y in 0..p {
                    s.a.copy_within(p * sf..(p + 1) * sf, y * sf);
                    s.a.copy_within((p + h - 1) * sf..(p + h) * sf, (p + h + y) * sf);
                }
            }
            Edge::Wrap => {
                for y in 0..p {
                    let ty = (y as isize - p as isize).rem_euclid(h as isize) as usize;
                    let by = y % h;
                    s.a.copy_within((p + ty) * sf..(p + ty + 1) * sf, y * sf);
                    s.a.copy_within((p + by) * sf..(p + by + 1) * sf, (p + h + y) * sf);
                }
            }
        }
        match plan {
            Plan::Identity => {}
            Plan::SymGauss(half) => {
                for y in 0..h {
                    let out = strip.row_mut(y);
                    simd::convolve_sym_v_row(&s.a, sf, y + p, out, half);
                    if to_srgb && C == 4 {
                        simd::to_srgb_premul_slice(out);
                    }
                }
            }
            Plan::Boxes { r, alpha, passes } => {
                s.b.resize(len * sf, 0.0);
                s.sum.resize(sf, 0.0);
                for _ in 0..*passes {
                    box_pass_v(&s.a, &mut s.b, len, sf, *r, *alpha, &mut s.sum);
                    std::mem::swap(&mut s.a, &mut s.b);
                }
                for y in 0..h {
                    let out = strip.row_mut(y);
                    out.copy_from_slice(&s.a[(p + y) * sf..(p + y + 1) * sf]);
                    if to_srgb && C == 4 {
                        simd::to_srgb_premul_slice(out);
                    }
                }
            }
        }
    });
}

/// One vertical extended-box pass over a padded strip of `len` rows, `sf` floats per row.
fn box_pass_v(src: &[f32], dst: &mut [f32], len: usize, sf: usize, r: usize, alpha: f64, sum: &mut [f64]) {
    let norm = 1.0 / (2.0 * r as f64 + 1.0 + 2.0 * alpha);
    let lo = r + 1;
    let hi = len.saturating_sub(r + 1);
    if hi <= lo {
        dst[..len * sf].copy_from_slice(&src[..len * sf]);
        return;
    }
    dst[..lo * sf].copy_from_slice(&src[..lo * sf]);
    dst[hi * sf..len * sf].copy_from_slice(&src[hi * sf..len * sf]);

    sum[..sf].fill(0.0);
    for j in 1..=(2 * r + 1) {
        let srow = &src[j * sf..(j + 1) * sf];
        for k in 0..sf {
            sum[k] += srow[k] as f64;
        }
    }
    if alpha == 0.0 {
        for i in lo..hi {
            let out = &mut dst[i * sf..(i + 1) * sf];
            let add_r = &src[(i + r + 1) * sf..(i + r + 2) * sf];
            let sub_r = &src[(i - r) * sf..(i - r + 1) * sf];
            for k in 0..sf {
                out[k] = (sum[k] * norm) as f32;
                sum[k] += add_r[k] as f64 - sub_r[k] as f64;
            }
        }
    } else {
        for i in lo..hi {
            let out = &mut dst[i * sf..(i + 1) * sf];
            let add_r = &src[(i + r + 1) * sf..(i + r + 2) * sf];
            let sub_r = &src[(i - r) * sf..(i - r + 1) * sf];
            let far_l = &src[(i - r - 1) * sf..(i - r) * sf];
            for k in 0..sf {
                let s = sum[k] + alpha * (add_r[k] as f64 + far_l[k] as f64);
                out[k] = (s * norm) as f32;
                sum[k] += add_r[k] as f64 - sub_r[k] as f64;
            }
        }
    }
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

    #[test]
    fn wrapped_blur_keeps_mass_and_moves_with_the_input() {
        // 65 does not divide by the reduction factor; the blur must still be circular.
        let sum_at = |x: usize, linear: bool| {
            let mut l = Layer::new(65, 1, 1.0);
            l.set_pixel(x, 0, [1.0, 1.0, 1.0, 1.0]);
            gaussian_layer(&mut l, 12.0, 0.0, Edge::Wrap, linear);
            let a: Vec<f32> = l.data.chunks_exact(4).map(|p| p[3]).collect();
            (a.iter().sum::<f32>(), a)
        };
        for linear in [false, true] {
            let (s0, a0) = sum_at(0, linear);
            let (s32, a32) = sum_at(32, linear);
            assert!((s0 - 1.0).abs() < 0.01, "mass at x=0: {s0}");
            assert!((s32 - 1.0).abs() < 0.01, "mass at x=32: {s32}");
            // Translating the impulse translates the result.
            for x in 0..65 {
                let b = a32[(x + 32) % 65];
                assert!((a0[x] - b).abs() < 2e-3, "x={x}: {} vs {b}", a0[x]);
            }
        }
        // Fields too, in 2D, with sizes that leave a remainder on both axes.
        let mut f = Field::new(37, 23, crate::Rect::new(0.0, 0.0, 37.0, 23.0));
        f.data[0] = 1.0;
        gaussian_field(&mut f, 20.0, 20.0, Edge::Wrap);
        let s: f32 = f.data.iter().sum();
        assert!((s - 1.0).abs() < 0.01, "{s}");
    }

    #[test]
    fn huge_or_invalid_deviations_finish() {
        let mut l = Layer::new(3, 2, 1.0);
        l.set_pixel(1, 1, [1.0, 1.0, 1.0, 1.0]);
        for sigma in [f32::INFINITY, f32::MAX, 1.0e30, f32::NAN] {
            for edge in [Edge::Transparent, Edge::Extend, Edge::Wrap] {
                let mut m = l.clone();
                gaussian_layer(&mut m, sigma, sigma, edge, true);
                assert!(m.data.iter().all(|v| v.is_finite()), "{sigma} {edge:?}");
                let mut m = l.clone();
                box_layer(&mut m, sigma, sigma, 3, edge, false);
                assert!(m.data.iter().all(|v| v.is_finite()), "box {sigma} {edge:?}");
            }
        }
    }
}
