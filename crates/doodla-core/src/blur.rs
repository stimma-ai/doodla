//! Separable Gaussian and box blur for layers and fields.
//!
//! The Gaussian uses a direct symmetric kernel whose taps integrate the Gaussian over
//! each pixel. Above a deviation of 8 px the image is first reduced onto a coarser grid
//! of cells (a power of two apart, or the nearest spacing that tiles the period when
//! wrapping), blurred with the exact kernel there, and expanded with linear
//! interpolation; the variance those steps add is subtracted from the kernel, so the
//! whole chain stays within a fraction of a percent of the direct Gaussian while the
//! cost per pixel stays bounded at any radius. The reduction weights each cell with a
//! tent twice the cell spacing wide (a box would alias fine detail into the result).
//! The cells sit on fixed blocks of document pixels, wherever the buffer starts, so a
//! region render groups the same pixels as the full render and matches it exactly;
//! an image that spans whole cells (or sits symmetrically on them) reduces to a
//! mirrored grid when mirrored. The grid reaches past the edges far enough that the
//! expansion always interpolates between blurred values that follow the edge rule. Rows are filtered in place;
//! columns are filtered in cache-resident vertical strips with no full-image
//! transpose. Box blur uses `f64` running sums.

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
/// The layer's position on the document's pixel grid anchors the blur, so the same
/// document pixels blur the same way in any buffer that holds them.
pub fn gaussian_layer(layer: &mut Layer, sigma_x: f32, sigma_y: f32, edge: Edge, linear: bool) {
    layer.mark_all_dirty();
    let (w, h) = (layer.width, layer.height);
    let at = (layer.origin.0 * layer.density, layer.origin.1 * layer.density);
    gaussian_any::<4>(&mut layer.data, w, h, at, sigma_x, sigma_y, edge, linear);
}

/// Gaussian blur of a field with standard deviation `sigma` in samples, anchored to
/// the field's position on its own sample grid (see [`gaussian_layer`]).
pub fn gaussian_field(field: &mut Field, sigma_x: f32, sigma_y: f32, edge: Edge) {
    let e = field.extent;
    let at = |pos: f64, size: f64, n: usize| if size > 0.0 { pos * n as f64 / size } else { 0.0 };
    let at = (at(e.x, e.w, field.width), at(e.y, e.h, field.height));
    gaussian_any::<1>(&mut field.data, field.width, field.height, at, sigma_x, sigma_y, edge, false);
}

/// Gaussian blur of an interleaved buffer of `C`-value pixels, anchored to its first
/// pixel. A buffer that is a window of a larger image should use
/// [`gaussian_planes_at`] so it blurs exactly like the same pixels of the whole.
pub fn gaussian_planes<const C: usize>(data: &mut [f32], w: usize, h: usize, sigma_x: f32, sigma_y: f32, edge: Edge) {
    gaussian_any::<C>(data, w, h, (0.0, 0.0), sigma_x, sigma_y, edge, false);
}

/// [`gaussian_planes`] for a buffer whose first pixel is pixel `at` (column, row, in
/// pixels; fractions allowed) of a larger grid: the result inside the buffer, away
/// from its edges, does not depend on where the buffer starts or how large it is.
#[allow(clippy::too_many_arguments)]
pub fn gaussian_planes_at<const C: usize>(
    data: &mut [f32],
    w: usize,
    h: usize,
    at: (f64, f64),
    sigma_x: f32,
    sigma_y: f32,
    edge: Edge,
) {
    gaussian_any::<C>(data, w, h, at, sigma_x, sigma_y, edge, false);
}

#[allow(clippy::too_many_arguments)]
fn gaussian_any<const C: usize>(
    data: &mut [f32],
    w: usize,
    h: usize,
    at: (f64, f64),
    sigma_x: f32,
    sigma_y: f32,
    edge: Edge,
    linear: bool,
) {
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
    if fx == 1 && fy == 1 {
        separable_linear::<C>(data, w, h, &plan_gauss(sigma_x), &plan_gauss(sigma_y), edge, linear && C == 4);
        return;
    }
    let ax = Axis::new(w, fx, edge, at.0);
    let ay = Axis::new(h, fy, edge, at.1);
    let mut small = reduce::<C>(data, w, h, &ax, &ay, edge, linear && C == 4);
    separable::<C>(&mut small, ax.cells, ay.cells, &plan_gauss(ax.rest(sigma_x)), &plan_gauss(ay.rest(sigma_y)), edge);
    expand::<C>(&small, &ax, &ay, data, w, linear && C == 4);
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

#[inline]
fn edge_index(i: isize, n: usize, edge: Edge) -> Option<usize> {
    match edge {
        Edge::Transparent => (i >= 0 && (i as usize) < n).then_some(i as usize),
        Edge::Extend => Some(i.clamp(0, n as isize - 1) as usize),
        Edge::Wrap => Some(i.rem_euclid(n as isize) as usize),
    }
}

/// One axis of the reduced grid: `cells` samples `step` source pixels apart, how each
/// is averaged from the source, and how the source grid is interpolated back from them.
struct Axis {
    cells: usize,
    step: f64,
    /// Per cell, the first source index its taps read (it may lie outside the image);
    /// the taps cover consecutive indices from there.
    first: Vec<isize>,
    /// Offsets of each cell's weights in `wgt` (`cells + 1` entries).
    start: Vec<usize>,
    wgt: Vec<f32>,
    /// Per source sample: the two cells it lies between and their weights.
    lerp: Vec<(usize, usize, f32, f32)>,
    /// Compact lerp for non-wrapping axes where `c1 == c0 + 1`: `(c0, t)` so
    /// `p * (1 - t) + q * t = (q - p) * t + p`.
    lerp_compact: Vec<(u32, f32)>,
    /// Variance the reduction and the expansion add, in source samples squared.
    added: f64,
}

impl Axis {
    /// The grid for reducing `n` samples by about `f`, the first of which is sample
    /// `at` of the document's grid. Without wrapping, cells are centered on the blocks
    /// `[k f, (k + 1) f)` of document samples, and the grid reaches far enough past both
    /// ends that the cells beyond it would read nothing but what lies past the edge
    /// (zero, or the edge sample repeated), so blurring the grid with the same edge rule
    /// is exact and every sample interpolates between two real cells. With wrapping,
    /// the buffer is the period: the cells tile it exactly, `n` over a whole number of
    /// cells apart.
    fn new(n: usize, f: usize, edge: Edge, at: f64) -> Self {
        if f <= 1 {
            return Axis {
                cells: n,
                step: 1.0,
                first: (0..n as isize).collect(),
                start: (0..=n).collect(),
                wgt: vec![1.0; n],
                lerp: (0..n).map(|i| (i, i, 1.0, 0.0)).collect(),
                lerp_compact: Vec::new(),
                added: 0.0,
            };
        }
        let (cells, step, c0) = if edge == Edge::Wrap {
            let cells = ((n as f64 / f as f64).round() as usize).clamp(1, n);
            let step = n as f64 / cells as f64;
            (cells, step, (step - 1.0) * 0.5)
        } else {
            let step = f as f64;
            // Snap the anchor so tiny rounding in `origin * density` cannot move it.
            let at = if at.is_finite() { (at * 1048576.0).round() / 1048576.0 } else { 0.0 };
            let phase = ((step - 1.0) * 0.5 - at).rem_euclid(step);
            // A tent reaches one spacing from its center. The cell past the first must
            // read only outside samples: none at all when the outside is zero (first
            // center at or before sample 0), only the edge sample when it repeats.
            let reach = if edge == Edge::Extend { 1.0 - step } else { 0.0 };
            let lo = phase + step * ((reach - phase) / step).floor();
            let hi = phase + step * ((n as f64 - 1.0 - reach - phase) / step).ceil();
            let cells = ((hi - lo) / step).round() as usize + 1;
            (cells, step, lo)
        };
        let mut first = Vec::with_capacity(cells);
        let mut start = Vec::with_capacity(cells + 1);
        let mut wgt = Vec::new();
        let mut var = 0.0;
        start.push(0);
        for j in 0..cells {
            let c = c0 + j as f64 * step;
            let lo = (c - step).floor() as isize + 1;
            let hi = (c + step).ceil() as isize - 1;
            let taps: Vec<f64> = (lo..=hi).map(|i| (1.0 - (i as f64 - c).abs() / step).max(0.0)).collect();
            let sum: f64 = taps.iter().sum();
            if j == 0 {
                var = (lo..=hi).zip(&taps).map(|(i, t)| t / sum * (i as f64 - c).powi(2)).sum();
            }
            first.push(lo);
            wgt.extend(taps.iter().map(|t| (t / sum) as f32));
            start.push(wgt.len());
        }
        // Linear interpolation at fraction `t` adds variance t (1 - t) step^2; use its
        // mean over the samples.
        let mut lerp = Vec::with_capacity(n);
        let mut spread = 0.0;
        for x in 0..n {
            let u = (x as f64 - c0) / step;
            let i0 = u.floor();
            let t = u - i0;
            spread += t * (1.0 - t);
            let i0 = i0 as isize;
            let (a, b) = if edge == Edge::Wrap {
                (i0.rem_euclid(cells as isize) as usize, (i0 + 1).rem_euclid(cells as isize) as usize)
            } else {
                let a = i0.clamp(0, cells as isize - 2) as usize;
                (a, a + 1)
            };
            lerp.push((a, b, (1.0 - t) as f32, t as f32));
        }
        let added = var + spread / n as f64 * step * step;
        let lerp_compact = if edge != Edge::Wrap && cells >= 2 {
            lerp.iter().map(|&(a, _, _, t)| (a as u32, t)).collect()
        } else {
            Vec::new()
        };
        Axis { cells, step, first, start, wgt, lerp, lerp_compact, added }
    }

    /// The deviation, in cells, the reduced grid must be blurred by so that the chain
    /// matches a direct pixel-integrated Gaussian of `sigma` source samples.
    fn rest(&self, sigma: f32) -> f32 {
        if sigma <= 0.0 {
            return 0.0;
        }
        // The direct kernel integrates over each sample (variance 1/12), and so does the
        // kernel on the grid, over a cell.
        let s2 = self.step * self.step;
        let want = sigma as f64 * sigma as f64 + 1.0 / 12.0 - self.added - s2 / 12.0;
        (want.max(0.0).sqrt() / self.step) as f32
    }

    #[inline]
    fn taps(&self, j: usize) -> (isize, &[f32]) {
        (self.first[j], &self.wgt[self.start[j]..self.start[j + 1]])
    }
}

/// Reduces a `C`-value image onto the `ax x ay` grid: rows first (decoding to linear
/// light on the way when `to_linear`), then columns of the much narrower result.
fn reduce<const C: usize>(
    src: &[f32],
    w: usize,
    h: usize,
    ax: &Axis,
    ay: &Axis,
    edge: Edge,
    to_linear: bool,
) -> Vec<f32> {
    let rw = ax.cells;
    let mut narrow = vec![0.0f32; rw * h * C];
    crate::par::rows_mut_init(&mut narrow, rw * C, Vec::new, |lin: &mut Vec<f32>, y, out| {
        let mut srow = &src[y * w * C..(y + 1) * w * C];
        if srow.iter().all(|&v| v == 0.0) {
            return;
        }
        if to_linear {
            lin.resize(w * C, 0.0);
            simd::copy_to_linear_premul_slice(srow, lin);
            srow = lin;
        }
        if C == 1 {
            for j in 0..rw {
                let (first, wts) = ax.taps(j);
                let mut acc = 0.0f32;
                if first >= 0 && first as usize + wts.len() <= w {
                    let x = first as usize;
                    if let [w0, w1, w2, w3] = *wts {
                        acc = srow[x + 3].madd(w3, srow[x + 2].madd(w2, srow[x + 1].madd(w1, srow[x] * w0)));
                    } else {
                        for (&v, &wt) in srow[x..x + wts.len()].iter().zip(wts) {
                            acc = v.madd(wt, acc);
                        }
                    }
                } else {
                    for (k, &wt) in wts.iter().enumerate() {
                        if let Some(x) = edge_index(first + k as isize, w, edge) {
                            acc = srow[x].madd(wt, acc);
                        }
                    }
                }
                out[j] = acc;
            }
            return;
        }
        for j in 0..rw {
            let (first, wts) = ax.taps(j);
            let mut acc = [0.0f32; C];
            if first >= 0 && first as usize + wts.len() <= w {
                let seg = &srow[first as usize * C..(first as usize + wts.len()) * C];
                for (px, &wt) in seg.chunks_exact(C).zip(wts) {
                    for c in 0..C {
                        acc[c] = px[c].madd(wt, acc[c]);
                    }
                }
            } else {
                for (k, &wt) in wts.iter().enumerate() {
                    if let Some(x) = edge_index(first + k as isize, w, edge) {
                        for c in 0..C {
                            acc[c] = srow[x * C + c].madd(wt, acc[c]);
                        }
                    }
                }
            }
            out[j * C..j * C + C].copy_from_slice(&acc);
        }
    });
    if ay.cells == h && ay.step == 1.0 {
        return narrow;
    }
    let rl = rw * C;
    let mut out = vec![0.0f32; rl * ay.cells];
    crate::par::rows_mut(&mut out, rl, |j, row| {
        let (first, wts) = ay.taps(j);
        for (k, &wt) in wts.iter().enumerate() {
            let Some(y) = edge_index(first + k as isize, h, edge) else { continue };
            let nrow = &narrow[y * rl..(y + 1) * rl];
            if nrow.iter().all(|&v| v == 0.0) {
                continue;
            }
            for (d, &v) in row.iter_mut().zip(nrow) {
                *d = v.madd(wt, *d);
            }
        }
    });
    out
}

/// Interpolates the reduced grid back onto the `w`-wide source grid, row by row:
/// first between two grid rows, then along the row. With `to_srgb` (only for `C == 4`),
/// each finished row is encoded back to sRGB while it is hot in cache.
fn expand<const C: usize>(small: &[f32], ax: &Axis, ay: &Axis, dst: &mut [f32], w: usize, to_srgb: bool) {
    let rl = ax.cells * C;
    crate::par::rows_mut_init(dst, w * C, Vec::new, |mid: &mut Vec<f32>, y, row| {
        let (r0, r1, a, b) = ay.lerp[y];
        let (top, bot) = (&small[r0 * rl..(r0 + 1) * rl], &small[r1 * rl..(r1 + 1) * rl]);
        if top.iter().all(|&v| v == 0.0) && (b == 0.0 || bot.iter().all(|&v| v == 0.0)) {
            row.fill(0.0);
            return;
        }
        mid.resize(rl, 0.0);
        if b == 0.0 {
            mid.copy_from_slice(top);
        } else {
            for ((m, &p), &q) in mid.iter_mut().zip(top).zip(bot) {
                *m = p * a + q * b;
            }
        }
        if C == 1 {
            if !ax.lerp_compact.is_empty() {
                for (dst_px, &(c0, t)) in row.iter_mut().zip(&ax.lerp_compact) {
                    let i = c0 as usize;
                    let p = mid[i];
                    let q = mid[i + 1];
                    *dst_px = (q - p).madd(t, p);
                }
            } else {
                for (dst_px, &(c0, c1, s, t)) in row.iter_mut().zip(&ax.lerp) {
                    *dst_px = mid[c0] * s + mid[c1] * t;
                }
            }
            return;
        }
        for (px, &(c0, c1, s, t)) in row.chunks_exact_mut(C).zip(&ax.lerp) {
            let (p, q) = (&mid[c0 * C..c0 * C + C], &mid[c1 * C..c1 * C + C]);
            for c in 0..C {
                px[c] = p[c] * s + q[c] * t;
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
    layer.mark_all_dirty();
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
        if row.iter().all(|&v| v == 0.0) {
            return;
        }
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
            // Kernels integrate over each pixel, which adds a variance of 1/12.
            let want = (sigma as f64).powi(2) + 1.0 / 12.0;
            assert!((var - want).abs() / want < 0.02, "sigma {sigma}: var {var} want {want}");
            // Close to a true Gaussian profile.
            let c = 256usize;
            let peak = f.data[c * 513 + c] as f64;
            let ideal = 1.0 / (std::f64::consts::TAU * want);
            assert!((peak - ideal).abs() / ideal < 0.03, "peak {sigma}: {peak} vs {ideal}");
        }
    }

    /// A direct pixel-integrated Gaussian of a `C`-value image along one axis, in `f64`,
    /// reading past the edge by the edge rule.
    fn reference_axis<const C: usize>(
        src: &[f64],
        w: usize,
        h: usize,
        sigma: f64,
        edge: Edge,
        along_x: bool,
    ) -> Vec<f64> {
        if sigma <= 0.0 {
            return src.to_vec();
        }
        let r = (sigma * 6.0).ceil() as isize + 1;
        let cdf = |x: f64| 0.5 * (1.0 + erf(x / (sigma * std::f64::consts::SQRT_2)));
        let k: Vec<f64> = (-r..=r).map(|i| cdf(i as f64 + 0.5) - cdf(i as f64 - 0.5)).collect();
        let total: f64 = k.iter().sum();
        let (n, m) = if along_x { (w, h) } else { (h, w) };
        let mut out = vec![0.0; src.len()];
        for line in 0..m {
            for i in 0..n {
                let mut acc = [0.0f64; C];
                for (d, &kv) in (-r..=r).zip(&k) {
                    let Some(j) = edge_index(i as isize + d, n, edge) else { continue };
                    let p = if along_x { line * w + j } else { j * w + line };
                    for c in 0..C {
                        acc[c] += kv / total * src[p * C + c];
                    }
                }
                let p = if along_x { line * w + i } else { i * w + line };
                out[p * C..p * C + C].copy_from_slice(&acc);
            }
        }
        out
    }

    fn reference<const C: usize>(src: &[f32], w: usize, h: usize, sx: f32, sy: f32, edge: Edge) -> Vec<f64> {
        let src: Vec<f64> = src.iter().map(|&v| v as f64).collect();
        let a = reference_axis::<C>(&src, w, h, sx as f64, edge, true);
        reference_axis::<C>(&a, w, h, sy as f64, edge, false)
    }

    const EDGES: [Edge; 3] = [Edge::Transparent, Edge::Extend, Edge::Wrap];

    /// Inputs that expose edge and aliasing errors: a constant (all edge), pixel-sized
    /// random dots (all fine detail) and a lopsided block (a step near one corner).
    fn test_inputs(w: usize, h: usize) -> Vec<Vec<f32>> {
        let mut r = crate::rng::rng(5, 0);
        let dots: Vec<f32> = (0..w * h).map(|_| if r.f32() < 0.5 { 1.0 } else { 0.0 }).collect();
        let block: Vec<f32> = (0..w * h).map(|i| if i % w < w / 3 && i / w < h / 4 { 1.0 } else { 0.0 }).collect();
        vec![vec![1.0; w * h], dots, block]
    }

    #[test]
    fn reduced_blur_matches_a_direct_gaussian_at_every_edge() {
        for sigma in [2.0f32, 8.0, 9.0, 20.0, 60.0, 200.0] {
            for (w, h) in [(64usize, 48usize), (67, 41)] {
                for edge in EDGES {
                    for (n, input) in test_inputs(w, h).into_iter().enumerate() {
                        let mut got = input.clone();
                        gaussian_planes::<1>(&mut got, w, h, sigma, sigma, edge);
                        let want = reference::<1>(&input, w, h, sigma, sigma, edge);
                        let err = got.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max);
                        assert!(err < 0.01, "sigma {sigma} {w}x{h} {edge:?} input {n}: error {err}");
                    }
                }
            }
        }
        // One axis reduced, the other direct.
        for edge in EDGES {
            let input = test_inputs(67, 41).swap_remove(1);
            let mut got = input.clone();
            gaussian_planes::<1>(&mut got, 67, 41, 20.0, 2.5, edge);
            let want = reference::<1>(&input, 67, 41, 20.0, 2.5, edge);
            let err = got.iter().zip(&want).map(|(&a, &b)| (a as f64 - b).abs()).fold(0.0, f64::max);
            assert!(err < 0.01, "anisotropic {edge:?}: error {err}");
        }
    }

    #[test]
    fn reduced_layer_blur_matches_in_linear_light() {
        let (w, h) = (67, 48);
        let dots = test_inputs(w, h).swap_remove(1);
        let mut l = Layer::new(w, h, 1.0);
        for (i, px) in l.data.chunks_exact_mut(4).enumerate() {
            px.copy_from_slice(&[dots[i], 0.25 + 0.5 * dots[(i * 7) % (w * h)], 0.6, 1.0]);
        }
        for sigma in [9.0f32, 60.0] {
            for edge in EDGES {
                let mut got = l.clone();
                gaussian_layer(&mut got, sigma, sigma, edge, true);
                let lin: Vec<f32> = l
                    .data
                    .iter()
                    .enumerate()
                    .map(|(i, &v)| if i % 4 == 3 { v } else { crate::color::srgb_to_linear(v) })
                    .collect();
                let want = reference::<4>(&lin, w, h, sigma, sigma, edge);
                for (i, (&g, &v)) in got.data.iter().zip(&want).enumerate() {
                    let alpha = want[i / 4 * 4 + 3];
                    let v = if i % 4 == 3 || alpha <= 0.0 {
                        v
                    } else {
                        crate::color::linear_to_srgb((v / alpha) as f32) as f64 * alpha
                    };
                    assert!((g as f64 - v).abs() < 0.01, "sigma {sigma} {edge:?} at {i}: {g} vs {v}");
                }
            }
        }
    }

    /// How far a mirrored image may differ when it falls on the grid differently.
    const MIRROR_TOL: f32 = 1e-3;

    #[test]
    fn blur_is_mirror_symmetric() {
        let flip_x = |d: &[f32], w: usize, h: usize, c: usize| -> Vec<f32> {
            let mut o = vec![0.0; d.len()];
            for y in 0..h {
                for x in 0..w {
                    let (a, b) = ((y * w + x) * c, (y * w + w - 1 - x) * c);
                    o[a..a + c].copy_from_slice(&d[b..b + c]);
                }
            }
            o
        };
        let flip_y = |d: &[f32], w: usize, h: usize, c: usize| -> Vec<f32> {
            let mut o = vec![0.0; d.len()];
            for y in 0..h {
                o[y * w * c..(y + 1) * w * c].copy_from_slice(&d[(h - 1 - y) * w * c..(h - y) * w * c]);
            }
            o
        };
        for sigma in [2.0f32, 8.0, 9.0, 20.0, 60.0, 200.0] {
            for (w, h) in [(64usize, 48usize), (67, 41)] {
                for edge in EDGES {
                    // Exact when the buffer spans whole cells of the document grid (always,
                    // when wrapping: the cells tile the period); otherwise a mirrored
                    // image falls on the grid differently, within the chain's accuracy.
                    let whole = edge == Edge::Wrap
                        || (w.is_multiple_of(reduce_factor(sigma, w)) && h.is_multiple_of(reduce_factor(sigma, h)));
                    let tol = if whole { 1e-5 } else { MIRROR_TOL };
                    let input = test_inputs(w, h).swap_remove(1);
                    let mut a = input.clone();
                    gaussian_planes::<1>(&mut a, w, h, sigma, sigma, edge);
                    for (name, flip) in
                        [("x", &flip_x as &dyn Fn(&[f32], usize, usize, usize) -> Vec<f32>), ("y", &flip_y)]
                    {
                        let mut b = flip(&input, w, h, 1);
                        gaussian_planes::<1>(&mut b, w, h, sigma, sigma, edge);
                        let b = flip(&b, w, h, 1);
                        let d = a.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
                        assert!(d < tol, "sigma {sigma} {w}x{h} {edge:?} flip {name}: {d}");
                    }
                    // Layers, through linear light.
                    let mut l = Layer::new(w, h, 1.0);
                    for (i, px) in l.data.chunks_exact_mut(4).enumerate() {
                        let v = input[i];
                        px.copy_from_slice(&[v * 0.8, 0.3 * v, 0.5, 0.5 + 0.5 * v]);
                    }
                    let mut a = l.clone();
                    gaussian_layer(&mut a, sigma, sigma, edge, true);
                    let mut b = l.clone();
                    b.data = flip_x(&l.data, w, h, 4);
                    gaussian_layer(&mut b, sigma, sigma, edge, true);
                    let b = flip_x(&b.data, w, h, 4);
                    let d = a.data.iter().zip(&b).map(|(p, q)| (p - q).abs()).fold(0.0, f32::max);
                    assert!(d < tol, "layer sigma {sigma} {w}x{h} {edge:?}: {d}");
                }
            }
        }
    }

    #[test]
    fn a_window_blurs_like_the_same_pixels_of_the_whole() {
        // Windows that start at odd document pixels and differ in size from the whole:
        // away from the window's edges the result must be the same, so a region render
        // matches the full render.
        for (sigma, (w, h), (x0, y0, ww, wh)) in [
            (12.0f32, (400usize, 300usize), (61usize, 37usize, 251usize, 200usize)),
            (40.0, (700, 520), (123, 61, 451, 390)),
            (9.0, (120, 90), (3, 5, 117, 85)),
        ] {
            let mut r = crate::rng::rng(11, 0);
            let rect =
                |x: usize, y: usize, w: usize, h: usize| crate::Rect::new(x as f64, y as f64, w as f64, h as f64);
            let mut whole = Field::new(w, h, rect(0, 0, w, h));
            whole.data.iter_mut().for_each(|v| *v = if r.f32() < 0.5 { 1.0 } else { 0.0 });
            let mut part = Field::new(ww, wh, rect(x0, y0, ww, wh));
            for y in 0..wh {
                part.data[y * ww..(y + 1) * ww].copy_from_slice(&whole.data[(y0 + y) * w + x0..(y0 + y) * w + x0 + ww]);
            }
            let mut layer = Layer::new(ww, wh, 1.0);
            layer.origin = (x0 as f64, y0 as f64);
            for (px, &v) in layer.data.chunks_exact_mut(4).zip(&part.data) {
                px.copy_from_slice(&[v, 0.5 * v, 0.2, 1.0]);
            }
            let mut whole_layer = Layer::new(w, h, 1.0);
            for (px, &v) in whole_layer.data.chunks_exact_mut(4).zip(&whole.data) {
                px.copy_from_slice(&[v, 0.5 * v, 0.2, 1.0]);
            }
            gaussian_field(&mut whole, sigma, sigma, Edge::Transparent);
            gaussian_field(&mut part, sigma, sigma, Edge::Transparent);
            gaussian_layer(&mut whole_layer, sigma, sigma, Edge::Extend, true);
            gaussian_layer(&mut layer, sigma, sigma, Edge::Extend, true);
            let m = (4.5 * sigma) as usize;
            let (mut df, mut dl) = (0.0f32, 0.0f32);
            for y in m..wh - m {
                for x in m..ww - m {
                    let (i, j) = ((y0 + y) * w + x0 + x, y * ww + x);
                    df = df.max((whole.data[i] - part.data[j]).abs());
                    for c in 0..4 {
                        dl = dl.max((whole_layer.data[i * 4 + c] - layer.data[j * 4 + c]).abs());
                    }
                }
            }
            assert!(df < 1e-5 && dl < 1e-5, "sigma {sigma}: field {df}, layer {dl}");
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
            std::mem::take(&mut l.data)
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
