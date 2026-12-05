//! What line work reads from its source: tone (how much ink a spot needs) and
//! orientation (which way lines run to follow the form).
//!
//! Tone is darkness 0..1 sampled on a grid in document units. From a Layer it is one
//! minus the picture's perceived lightness (luma of the sRGB-encoded values over
//! white), the way an engraver judges a value; a Field is read directly as ink
//! coverage. Orientation comes from a heavily smoothed, magnitude-compressed
//! structure tensor of the tone: lines wrap calmly around large forms, resolve
//! singular points cleanly, and settle to a default angle where the image is flat.

use crate::geom::smoothstep;
use doodla_core::blur::{Edge, gaussian_field};
use doodla_core::op::{Object, Value};
use doodla_core::resample::resample_field;
use doodla_core::{Error, Field, Layer, Rect, Result, par};
use doodla_fields::Flow;
use std::sync::Arc;

/// How strongly flat areas settle to the default angle.
const CALM: f32 = 1.0;
/// How strongly the eye of a whorl is filled with the calm direction.
const CORE: f32 = 1.2;
/// Broad form strength below which an area reads as flat, and above which as form.
const PRESENCE: (f64, f64) = (0.03, 0.14);

/// The largest tone grid along either side.
const MAX_GRID: f64 = 2048.0;

/// Darkness 0..1 on a grid over a document rectangle.
#[derive(Clone, Debug)]
pub struct Tone {
    /// The samples.
    pub f: Field,
}

fn same_rect(a: Rect, b: Rect) -> bool {
    (a.x - b.x).abs() <= 0.005 * b.w.max(1e-9)
        && (a.y - b.y).abs() <= 0.005 * b.h.max(1e-9)
        && (a.w - b.w).abs() <= 0.005 * b.w.max(1e-9)
        && (a.h - b.h).abs() <= 0.005 * b.h.max(1e-9)
}

/// How a Layer source maps onto document coordinates (anchored to `canvas`).
fn placement(src: Rect, canvas: Rect, is_self: bool) -> impl Fn(f64, f64) -> (f64, f64) {
    let identity = is_self || same_rect(src, canvas);
    // An explicit source of a different size is cover-fitted to the full canvas,
    // never stretched to a cropped render region.
    let k = if identity { 1.0 } else { (src.w / canvas.w).min(src.h / canvas.h) };
    let (sx, sy) = (src.x + src.w / 2.0, src.y + src.h / 2.0);
    let (cx, cy) = (canvas.x + canvas.w / 2.0, canvas.y + canvas.h / 2.0);
    move |x, y| if identity { (x, y) } else { (sx + (x - cx) * k, sy + (y - cy) * k) }
}

/// Darkness of a layer's picture over white, on its own pixel grid.
pub fn darkness_of(layer: &Layer) -> Field {
    let mut f = Field::like_layer(layer);
    let w = layer.width;
    par::rows_zip_mut(&mut f.data, w, &layer.data, w * 4, |_, out, px| {
        for (o, p) in out.iter_mut().zip(px.chunks_exact(4)) {
            let bg = 1.0 - p[3].clamp(0.0, 1.0);
            let c = |v: f32| (v + bg).clamp(0.0, 1.0);
            let t = 1.0 - (0.2126 * c(p[0]) + 0.7152 * c(p[1]) + 0.0722 * c(p[2]));
            // A pixel with no number in it carries no ink.
            *o = if t.is_finite() { t } else { 0.0 };
        }
    });
    f
}

/// Grid dimensions for `ext` at about `cell` document units per sample.
pub fn grid_for(ext: Rect, cell: f64) -> (usize, usize) {
    let cell = cell.max(ext.w.max(ext.h) / MAX_GRID).max(1e-9);
    (((ext.w / cell).round() as usize).max(2), ((ext.h / cell).round() as usize).max(2))
}

/// Separable O(N) box blur on a `w x h` scalar slice (radius `r` samples, edge-clamped).
fn box_blur(src: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if r == 0 || w == 0 || h == 0 {
        return src.to_vec();
    }
    let span = (2 * r + 1) as f32;
    let inv = 1.0 / span;
    let mut tmp = vec![0.0f32; w * h];
    par::rows_zip_mut(&mut tmp, w, src, w, |_, dst, row| {
        let mut acc = row[0] * (r + 1) as f32;
        for i in 1..=r {
            acc += row[i.min(w - 1)];
        }
        dst[0] = acc * inv;
        for x in 1..w {
            let add = row[(x + r).min(w - 1)];
            let sub = row[x.saturating_sub(r + 1)];
            acc += add - sub;
            dst[x] = acc * inv;
        }
    });
    let mut out = vec![0.0f32; w * h];
    // Vertical pass in parallel column strips for good cache locality.
    let strip = 64usize;
    let ns = w.div_ceil(strip);
    let cols: Vec<Vec<f32>> = par::map(ns, |si| {
        let x0 = si * strip;
        let sw = (w - x0).min(strip);
        let mut buf = vec![0.0f32; sw * h];
        let mut acc = vec![0.0f32; sw];
        for i in 0..sw {
            let v0 = tmp[x0 + i];
            acc[i] = v0 * (r + 1) as f32;
        }
        for y in 1..=r {
            let ry = y.min(h - 1) * w + x0;
            for i in 0..sw {
                acc[i] += tmp[ry + i];
            }
        }
        for i in 0..sw {
            buf[i] = acc[i] * inv;
        }
        for y in 1..h {
            let add_y = (y + r).min(h - 1) * w + x0;
            let sub_y = y.saturating_sub(r + 1) * w + x0;
            let dst_y = y * sw;
            for i in 0..sw {
                acc[i] += tmp[add_y + i] - tmp[sub_y + i];
                buf[dst_y + i] = acc[i] * inv;
            }
        }
        buf
    });
    for (si, buf) in cols.into_iter().enumerate() {
        let x0 = si * strip;
        let sw = (w - x0).min(strip);
        for y in 0..h {
            out[y * w + x0..y * w + x0 + sw].copy_from_slice(&buf[y * sw..(y + 1) * sw]);
        }
    }
    out
}

impl Tone {
    /// Tone from a Layer (its picture) or a Field (ink coverage), sampled every
    /// `cell` document units over `ext`, with any explicit Layer anchored to `canvas`.
    pub fn from_value(v: &Value, ext: Rect, canvas: Rect, is_self: bool, cell: f64, who: &str) -> Result<Tone> {
        let empty = || Error::value(format!("{who}: source is empty (it has no pixels to read the tone from)"));
        match v {
            Value::Layer(l) if l.width == 0 || l.height == 0 => Err(empty()),
            Value::Field(f) if f.width == 0 || f.height == 0 || !(f.extent.w > 0.0 && f.extent.h > 0.0) => Err(empty()),
            Value::Layer(l) => Ok(Tone::from_layer(l, ext, canvas, is_self, cell)),
            Value::Field(f) => Ok(Tone::from_field(f, ext, cell)),
            other => Err(Error::type_(format!(
                "{who}: source must be a Layer (a picture) or a Field (ink coverage 0..1), not {}",
                other.type_name()
            ))),
        }
    }

    /// Tone of a picture.
    pub fn from_layer(layer: &Layer, ext: Rect, canvas: Rect, is_self: bool, cell: f64) -> Tone {
        let mut dark = darkness_of(layer);
        let src = layer.extent();
        let map = placement(src, canvas, is_self);
        let (gw, gh) = grid_for(ext, cell);
        // Shrink a much finer picture first so sampling does not alias.
        let (a, _) = map(ext.x, ext.y);
        let (b, _) = map(ext.x + ext.w, ext.y);
        let src_px_per_cell = (b - a).abs() / gw as f64 * layer.density;
        if src_px_per_cell > 1.5 {
            let nw = ((layer.width as f64 / src_px_per_cell).round() as usize).max(2);
            let nh = ((layer.height as f64 / src_px_per_cell).round() as usize).max(2);
            dark = resample_field(&dark, nw, nh);
        }
        let mut f = Field::new(gw, gh, ext);
        par::rows_mut(&mut f.data, gw, |j, row| {
            let y = ext.y + (j as f64 + 0.5) * ext.h / gh as f64;
            for (i, o) in row.iter_mut().enumerate() {
                let x = ext.x + (i as f64 + 0.5) * ext.w / gw as f64;
                let (sx, sy) = map(x, y);
                *o = dark.sample(sx, sy).clamp(0.0, 1.0);
            }
        });
        Tone { f }
    }

    /// Tone from a field of ink coverage (read in document coordinates).
    pub fn from_field(src: &Field, ext: Rect, cell: f64) -> Tone {
        // Samples with no number in them carry no ink (and must not spread through
        // interpolation and blurring).
        let clean;
        let src = if src.data.iter().all(|v| v.is_finite()) {
            src
        } else {
            // A missing sample takes the mean of its finite neighbors (none: no ink).
            let (w, h) = (src.width, src.height);
            let mut c = src.clone();
            for j in 0..h {
                for i in 0..w {
                    if src.data[j * w + i].is_finite() {
                        continue;
                    }
                    let (mut sum, mut n) = (0.0f32, 0);
                    for y in j.saturating_sub(1)..(j + 2).min(h) {
                        for x in i.saturating_sub(1)..(i + 2).min(w) {
                            let v = src.data[y * w + x];
                            if v.is_finite() {
                                sum += v;
                                n += 1;
                            }
                        }
                    }
                    c.data[j * w + i] = if n > 0 { sum / n as f32 } else { 0.0 };
                }
            }
            clean = c;
            &clean
        };
        let (gw, gh) = grid_for(ext, cell);
        let mut f = Field::new(gw, gh, ext);
        par::rows_mut(&mut f.data, gw, |j, row| {
            let y = ext.y + (j as f64 + 0.5) * ext.h / gh as f64;
            for (i, o) in row.iter_mut().enumerate() {
                let x = ext.x + (i as f64 + 0.5) * ext.w / gw as f64;
                *o = src.sample(x, y).clamp(0.0, 1.0);
            }
        });
        Tone { f }
    }

    /// Document units per sample along x.
    pub fn cell(&self) -> f64 {
        self.f.extent.w / self.f.width as f64
    }

    /// Softens detail finer than `sigma` document units.
    pub fn blur(&mut self, sigma: f64) {
        // Past a few grid widths a blur is already flat: cap it so a huge sigma
        // costs nothing extra.
        let cap = 4.0 * self.f.width.max(self.f.height) as f64;
        let s = (sigma / self.cell()).min(cap) as f32;
        if s > 0.05 {
            gaussian_field(&mut self.f, s, s, Edge::Extend);
        }
    }

    /// Edge-aware tonal simplification (self-guided filter): flattens gradual
    /// surfaces over `radius` document units while keeping crisp tonal edges
    /// whose contrast exceeds `sqrt(eps)`.
    pub fn guided_simplify(&self, radius: f64, eps: f32) -> Tone {
        let (w, h) = (self.f.width, self.f.height);
        let r = ((radius / self.cell()).round() as usize).clamp(1, (w.min(h) / 4).max(1));
        let src = &self.f.data;
        let mean_i = box_blur(src, w, h, r);
        let sq: Vec<f32> = src.iter().map(|&v| v * v).collect();
        let mean_ii = box_blur(&sq, w, h, r);
        let mut a = vec![0.0f32; w * h];
        let mut b = vec![0.0f32; w * h];
        for i in 0..w * h {
            let m = mean_i[i];
            let var = (mean_ii[i] - m * m).max(0.0);
            let ai = var / (var + eps);
            a[i] = ai;
            b[i] = m - ai * m;
        }
        let mean_a = box_blur(&a, w, h, r);
        let mean_b = box_blur(&b, w, h, r);
        let mut out = vec![0.0f32; w * h];
        for i in 0..w * h {
            out[i] = (mean_a[i] * src[i] + mean_b[i]).clamp(0.0, 1.0);
        }
        Tone { f: Field::from_data(w, h, self.f.extent, out) }
    }

    /// Applies a tone curve: `gamma` above 1 lightens, below 1 darkens; `contrast`
    /// steepens around the middle (0 leaves it alone).
    pub fn shape(&mut self, gamma: f64, contrast: f64) {
        let g = gamma.max(1e-3) as f32;
        let c = contrast as f32;
        par::rows_mut(&mut self.f.data, self.f.width, |_, row| {
            for v in row {
                let mut t = v.clamp(0.0, 1.0).powf(g);
                if c != 0.0 {
                    // A sigmoid around 0.5 whose slope there is 1 + 3 * contrast.
                    let k = 1.0 + 3.0 * c.max(-0.3);
                    let x = (t - 0.5) * 2.0;
                    let y = x * k / (1.0 + (k - 1.0) * x.abs());
                    t = (y * 0.5 + 0.5).clamp(0.0, 1.0);
                }
                *v = t;
            }
        });
    }

    /// Darkness at a document position.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f64 {
        self.f.sample(x, y).clamp(0.0, 1.0) as f64
    }

    /// Fast bilinear sampler for repeated queries.
    pub fn sampler(&self) -> ToneSampler<'_> {
        let f = &self.f;
        ToneSampler {
            data: &f.data,
            w: f.width,
            max_x: (f.width as isize - 1).max(0),
            max_y: (f.height as isize - 1).max(0),
            ex: f.extent.x,
            ey: f.extent.y,
            kx: f.width as f64 / f.extent.w,
            ky: f.height as f64 / f.extent.h,
        }
    }
}

/// Fast bilinear sampler for [`Tone`] with precomputed grid transforms.
pub struct ToneSampler<'a> {
    data: &'a [f32],
    w: usize,
    max_x: isize,
    max_y: isize,
    ex: f64,
    ey: f64,
    kx: f64,
    ky: f64,
}

impl<'a> ToneSampler<'a> {
    /// Darkness 0..1 at document position `(x, y)`.
    #[inline]
    pub fn at(&self, x: f64, y: f64) -> f64 {
        let gx = (x - self.ex) * self.kx - 0.5;
        let gy = (y - self.ey) * self.ky - 0.5;
        let x0 = gx.floor();
        let y0 = gy.floor();
        let tx = (gx - x0) as f32;
        let ty = (gy - y0) as f32;
        let i0 = (x0 as isize).clamp(0, self.max_x) as usize;
        let i1 = (x0 as isize + 1).clamp(0, self.max_x) as usize;
        let j0 = (y0 as isize).clamp(0, self.max_y) as usize;
        let j1 = (y0 as isize + 1).clamp(0, self.max_y) as usize;
        let r0 = j0 * self.w;
        let r1 = j1 * self.w;
        let a = self.data[r0 + i0] + (self.data[r0 + i1] - self.data[r0 + i0]) * tx;
        let b = self.data[r1 + i0] + (self.data[r1 + i1] - self.data[r1 + i0]) * tx;
        (a + (b - a) * ty).clamp(0.0, 1.0) as f64
    }
}

/// Line orientation over the work: an angle at every point, stored as double-angle
/// components so it interpolates without the 180 degree ambiguity.
#[derive(Clone, Debug)]
pub struct Orient {
    c: Arc<Field>,
    s: Arc<Field>,
    rot: f64,
    rc: f64,
    rs: f64,
    /// How flat (formless) the picture is around each point, 0..1, with the angle
    /// lines settle to there; only for orientation read from a picture.
    calm: Option<(Arc<Field>, f64)>,
}

/// Fast bilinear orientation sampler with precomputed grid transforms.
pub struct OrientSampler<'a> {
    c: &'a [f32],
    s: &'a [f32],
    w: usize,
    max_x: isize,
    max_y: isize,
    ex: f64,
    ey: f64,
    kx: f64,
    ky: f64,
    has_rot: bool,
    rc: f64,
    rs: f64,
}

impl<'a> OrientSampler<'a> {
    /// Unit vector along the orientation field at `(x, y)`.
    #[inline]
    pub fn dir(&self, x: f64, y: f64) -> [f64; 2] {
        let gx = (x - self.ex) * self.kx - 0.5;
        let gy = (y - self.ey) * self.ky - 0.5;
        let x0 = gx.floor();
        let y0 = gy.floor();
        let tx = (gx - x0) as f32;
        let ty = (gy - y0) as f32;
        let i0 = (x0 as isize).clamp(0, self.max_x) as usize;
        let i1 = (x0 as isize + 1).clamp(0, self.max_x) as usize;
        let j0 = (y0 as isize).clamp(0, self.max_y) as usize;
        let j1 = (y0 as isize + 1).clamp(0, self.max_y) as usize;
        let r0 = j0 * self.w;
        let r1 = j1 * self.w;
        let k00 = r0 + i0;
        let k10 = r0 + i1;
        let k01 = r1 + i0;
        let k11 = r1 + i1;
        let c0 = self.c[k00] + (self.c[k10] - self.c[k00]) * tx;
        let c1 = self.c[k01] + (self.c[k11] - self.c[k01]) * tx;
        let c = (c0 + (c1 - c0) * ty) as f64;
        let s0 = self.s[k00] + (self.s[k10] - self.s[k00]) * tx;
        let s1 = self.s[k01] + (self.s[k11] - self.s[k01]) * tx;
        let s = (s0 + (s1 - s0) * ty) as f64;
        let m = (c * c + s * s).sqrt();
        let (hc, hs) = if m > 1e-30 {
            let cn = (c / m).clamp(-1.0, 1.0);
            (((1.0 + cn) * 0.5).sqrt(), ((1.0 - cn) * 0.5).sqrt().copysign(s))
        } else {
            (1.0, 0.0)
        };
        if self.has_rot { [hc * self.rc - hs * self.rs, hc * self.rs + hs * self.rc] } else { [hc, hs] }
    }
}

/// Core 8-neighbor geodesic subject segmentation on a contiguous grid `src` of size
/// `(gw, gh)` where the perimeter represents the image's true border.
fn subject_mask_core(src: &[f32], gw: usize, gh: usize, ext: Rect) -> Vec<f32> {
    let n = gw * gh;
    if gw < 8 || gh < 8 {
        return vec![1.0; n];
    }
    let min_dim = gw.min(gh) as f32;
    let mut t = Field::from_data(gw, gh, ext, src.to_vec());
    // Smooth out oil-canvas weave and grain so flat dark studio backgrounds stay 100% uniform.
    let sig0 = (0.011 * min_dim).max(1.2);
    gaussian_field(&mut t, sig0, sig0, Edge::Extend);

    // Normalized local gradient magnitude (tone change per short-side length).
    let mut g = vec![0.0f32; n];
    for y in 0..gh {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(gh - 1);
        let dy = (yp - ym).max(1) as f32;
        for x in 0..gw {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(gw - 1);
            let dx = (xp - xm).max(1) as f32;
            let gx = (t.data[y * gw + xp] - t.data[y * gw + xm]) / dx;
            let gy = (t.data[yp * gw + x] - t.data[ym * gw + x]) / dy;
            g[y * gw + x] = (gx * gx + gy * gy).sqrt() * min_dim;
        }
    }
    // Medium-scale gradient filters out small smooth patches inside textured subjects.
    let mut g_med = Field::from_data(gw, gh, ext, g.clone());
    let sig_g = (0.018 * min_dim).max(1.4);
    gaussian_field(&mut g_med, sig_g, sig_g, Edge::Extend);

    // Walk the perimeter in circular order to find contiguous flat background runs.
    let mut perim: Vec<usize> = Vec::with_capacity(2 * (gw + gh));
    for x in 0..gw {
        perim.push(x);
    }
    for y in 1..gh {
        perim.push(y * gw + (gw - 1));
    }
    for x in (0..gw - 1).rev() {
        perim.push((gh - 1) * gw + x);
    }
    for y in (1..gh - 1).rev() {
        perim.push(y * gw);
    }
    let plen = perim.len();
    let flat_flag: Vec<bool> = perim.iter().map(|&idx| g[idx] < 0.72 && g_med.data[idx] < 0.90).collect();
    let min_run = (plen / 16).max(6);

    let mut is_seed = vec![false; n];
    if flat_flag.iter().all(|&f| f) {
        for &idx in &perim {
            is_seed[idx] = true;
        }
    } else if let Some(start) = flat_flag.iter().position(|&f| !f) {
        let mut run = 0usize;
        for step in 1..=plen {
            let k = (start + step) % plen;
            if flat_flag[k] {
                run += 1;
            } else {
                if run >= min_run {
                    for b in 1..=run {
                        let pk = (start + step + plen - b) % plen;
                        is_seed[perim[pk]] = true;
                    }
                }
                run = 0;
            }
        }
        if run >= min_run {
            for b in 0..run {
                let pk = (start + plen - b) % plen;
                is_seed[perim[pk]] = true;
            }
        }
    }

    if !is_seed.iter().any(|&s| s) {
        return vec![1.0; n];
    }

    // Exact 8-neighbor geodesic Dijkstra from flat border seeds.
    use std::cmp::Reverse;
    use std::collections::BinaryHeap;
    const SCALE_Q: f32 = 1_000_000.0;
    let mut dist = vec![f32::INFINITY; n];
    let mut seed_tone = vec![0.0f32; n];
    let mut heap: BinaryHeap<Reverse<(u32, u32)>> = BinaryHeap::new();
    for (idx, &s) in is_seed.iter().enumerate() {
        if s {
            dist[idx] = 0.0;
            seed_tone[idx] = t.data[idx];
            heap.push(Reverse((0, idx as u32)));
        }
    }
    const D8: [(isize, isize, f32); 8] = [
        (-1, 0, 1.0),
        (1, 0, 1.0),
        (0, -1, 1.0),
        (0, 1, 1.0),
        (-1, -1, std::f32::consts::SQRT_2),
        (1, -1, std::f32::consts::SQRT_2),
        (-1, 1, std::f32::consts::SQRT_2),
        (1, 1, std::f32::consts::SQRT_2),
    ];
    let inv_dim = 1.0 / min_dim;
    while let Some(Reverse((q_cost, idx_u))) = heap.pop() {
        let idx = idx_u as usize;
        let cur = q_cost as f32 / SCALE_Q;
        if cur > dist[idx] + 1e-5 {
            continue;
        }
        if cur > 0.50 {
            break;
        }
        let x = (idx % gw) as isize;
        let y = (idx / gw) as isize;
        let tp = t.data[idx];
        let st = seed_tone[idx];
        for (dx, dy, ds) in D8 {
            let nx = x + dx;
            let ny = y + dy;
            if nx < 0 || ny < 0 || (nx as usize) >= gw || (ny as usize) >= gh {
                continue;
            }
            let nidx = ny as usize * gw + nx as usize;
            let tq = t.data[nidx];
            let dt = (tq - tp).abs();
            let drift = ((tq - st).abs() - 0.075).max(0.0);
            let edge_pen = (g[nidx] - 0.65).max(0.0) * 0.20 * ds * inv_dim;
            let step = dt * 1.25 + drift * 2.2 * ds * inv_dim + edge_pen;
            let nd = cur + step;
            if nd < dist[nidx] {
                dist[nidx] = nd;
                seed_tone[nidx] = st;
                let nq = (nd.min(10.0) * SCALE_Q) as u32;
                heap.push(Reverse((nq, nidx as u32)));
            }
        }
    }

    // Tight smoothstep puts mask == 0.5 right on the true silhouette transition
    // rather than protruding into the surrounding dark background.
    let mut m_data = vec![0.0f32; n];
    for i in 0..n {
        m_data[i] = smoothstep(0.18, 0.30, dist[i] as f64) as f32;
    }
    let mut mask = Field::from_data(gw, gh, ext, m_data);
    let sig_m = (0.005 * min_dim).max(0.75);
    gaussian_field(&mut mask, sig_m, sig_m, Edge::Extend);
    mask.data
}

/// Computes a clean, smooth subject mask in `0..1` (`1` = subject, `0` = flat background)
/// by running exact 8-neighbor geodesic distance inward from flat border runs on a
/// resolution-independent working grid over `tone.f.extent`.
pub fn subject_mask(tone: &Tone) -> Field {
    let ext = tone.f.extent;
    let short_side = ext.w.min(ext.h).max(1e-9);
    let cell = (short_side / 180.0).max(tone.cell());
    let (gw, gh) = grid_for(ext, cell);
    let t = if gw < tone.f.width || gh < tone.f.height { resample_field(&tone.f, gw, gh) } else { tone.f.clone() };
    let n = gw * gh;
    if gw < 8 || gh < 8 {
        return Field::from_data(gw, gh, ext, vec![1.0; n]);
    }
    // If content sits inside a strictly smaller non-empty sub-rectangle on an empty
    // canvas (e.g. a portrait placed inside a banknote vignette layer), segment the
    // cropped photo directly so its outer transparent cliff never pollutes the border.
    let (mut bx0, mut bx1, mut by0, mut by1) = (gw, 0usize, gh, 0usize);
    for y in 0..gh {
        let row = y * gw;
        for x in 0..gw {
            if t.data[row + x] > 1e-3 {
                bx0 = bx0.min(x);
                bx1 = bx1.max(x);
                by0 = by0.min(y);
                by1 = by1.max(y);
            }
        }
    }
    let inset = bx0 < bx1 && by0 < by1 && (bx0 > 2 || bx1 + 3 < gw || by0 > 2 || by1 + 3 < gh);
    if inset && bx1 - bx0 >= 20 && by1 - by0 >= 20 {
        // Trim 2 cells on any inset edge to clear blurred alpha-premultiply fringes.
        let cx0 = if bx0 > 2 { bx0 + 2 } else { bx0 };
        let cx1 = if bx1 + 3 < gw { bx1 - 2 } else { bx1 };
        let cy0 = if by0 > 2 { by0 + 2 } else { by0 };
        let cy1 = if by1 + 3 < gh { by1 - 2 } else { by1 };
        let cw = cx1 - cx0 + 1;
        let ch = cy1 - cy0 + 1;
        let mut sub = Vec::with_capacity(cw * ch);
        for y in cy0..=cy1 {
            let row = y * gw;
            sub.extend_from_slice(&t.data[row + cx0..=row + cx1]);
        }
        let sub_ext = Rect {
            x: ext.x + cx0 as f64 * ext.w / gw as f64,
            y: ext.y + cy0 as f64 * ext.h / gh as f64,
            w: cw as f64 * ext.w / gw as f64,
            h: ch as f64 * ext.h / gh as f64,
        };
        let sub_mask = subject_mask_core(&sub, cw, ch, sub_ext);
        let mut full = vec![0.0f32; n];
        for y in 0..ch {
            let dst = (cy0 + y) * gw + cx0;
            let src_row = y * cw;
            full[dst..dst + cw].copy_from_slice(&sub_mask[src_row..src_row + cw]);
        }
        return Field::from_data(gw, gh, ext, full);
    }

    let full = subject_mask_core(&t.data, gw, gh, ext);
    Field::from_data(gw, gh, ext, full)
}

/// 1D squared Euclidean distance transform (Felzenszwalb-Huttenlocher lower envelope).
fn edt_1d(f: &[f32], d: &mut [f32], v: &mut [usize], z: &mut [f32]) {
    let n = f.len();
    let mut k = 0usize;
    v[0] = 0;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in 1..n {
        let fq = f[q];
        loop {
            let vk = v[k];
            let s = ((fq + (q * q) as f32) - (f[vk] + (vk * vk) as f32)) / (2.0 * (q as f32 - vk as f32));
            if s <= z[k] {
                if k == 0 {
                    v[0] = q;
                    break;
                }
                k -= 1;
            } else {
                k += 1;
                v[k] = q;
                z[k] = s;
                z[k + 1] = f32::INFINITY;
                break;
            }
        }
    }
    let mut k = 0usize;
    for (q, dq) in d.iter_mut().enumerate().take(n) {
        let qf = q as f32;
        while z[k + 1] < qf {
            k += 1;
        }
        let diff = qf - v[k] as f32;
        *dq = diff * diff + f[v[k]];
    }
}

/// Smooth dome height `0..1` inside `mask >= 0.5` via exact 2D Euclidean distance
/// transform followed by broad smoothing.
fn smooth_dome(mask: &Field) -> Field {
    let (w, h) = (mask.width, mask.height);
    let n = w * h;
    let inf = (w * w + h * h) as f32 * 4.0;
    let mut any_bg = false;
    let mut any_fg = false;
    let mut tmp = vec![0.0f32; n];
    for i in 0..n {
        if mask.data[i] >= 0.5 {
            tmp[i] = inf;
            any_fg = true;
        } else {
            tmp[i] = 0.0;
            any_bg = true;
        }
    }
    if !any_bg || !any_fg {
        return Field::from_data(w, h, mask.extent, vec![0.0; n]);
    }
    let m = w.max(h);
    let mut v = vec![0usize; m];
    let mut z = vec![0.0f32; m + 1];
    let mut row_out = vec![0.0f32; w];
    for y in 0..h {
        let row = &mut tmp[y * w..(y + 1) * w];
        edt_1d(row, &mut row_out, &mut v, &mut z);
        row.copy_from_slice(&row_out);
    }
    let mut col_in = vec![0.0f32; h];
    let mut col_out = vec![0.0f32; h];
    let mut out = vec![0.0f32; n];
    for x in 0..w {
        for y in 0..h {
            col_in[y] = tmp[y * w + x];
        }
        edt_1d(&col_in, &mut col_out, &mut v, &mut z);
        for y in 0..h {
            out[y * w + x] = col_out[y].max(0.0).sqrt();
        }
    }
    let max_d = out.iter().copied().fold(0.0f32, f32::max).max(1e-6);
    for val in &mut out {
        // Soft dome profile: gently concave like a hemisphere, peaking at 1.0.
        let r = (*val / max_d).clamp(0.0, 1.0);
        *val = (2.0 * r - r * r).sqrt();
    }
    let mut dome = Field::from_data(w, h, mask.extent, out);
    let sig = (0.065 * w.min(h) as f32).max(2.0);
    gaussian_field(&mut dome, sig, sig, Edge::Extend);
    dome
}

/// Normalized convolution of `val` weighted by `mask` with Gaussian radius `sig_px`,
/// preventing dark/flat background tone from bleeding across the subject silhouette.
fn masked_blur(val: &[f32], mask: &Field, sig_px: f32) -> Field {
    let (w, h) = (mask.width, mask.height);
    let n = w * h;
    let mut num = vec![0.0f32; n];
    let mut den = vec![0.0f32; n];
    for i in 0..n {
        let m = mask.data[i].clamp(0.0, 1.0);
        num[i] = val[i] * m;
        den[i] = m;
    }
    let mut nf = Field::from_data(w, h, mask.extent, num);
    let mut df = Field::from_data(w, h, mask.extent, den);
    if sig_px > 0.1 {
        gaussian_field(&mut nf, sig_px, sig_px, Edge::Extend);
        gaussian_field(&mut df, sig_px, sig_px, Edge::Extend);
    }
    for i in 0..n {
        let d = df.data[i];
        nf.data[i] = if d > 1e-4 { nf.data[i] / d } else { val[i] };
    }
    nf
}

impl Orient {
    /// The same angle everywhere.
    pub fn constant(angle: f64, ext: Rect) -> Orient {
        let c = Field::from_data(1, 1, ext, vec![(2.0 * angle).cos() as f32]);
        let s = Field::from_data(1, 1, ext, vec![(2.0 * angle).sin() as f32]);
        Orient { c: Arc::new(c), s: Arc::new(s), rot: 0.0, rc: 1.0, rs: 0.0, calm: None }
    }

    /// Singularity-free sculptural orientation field for portrait and globe engraving
    /// (`style="banknote"` and `lines="across"`): lines sweep calmly around `base_angle`
    /// like latitude lines on a globe — arching smoothly over rounded crowns, sweeping
    /// across cheeks/equators, cradling chins, and responding gently to internal 3D
    /// shading — with zero point singularities or starbursts anywhere.
    pub fn from_sculpt(tone: &Tone, mask: &Field, scale: f64, base_angle: f64) -> Orient {
        let ext = tone.f.extent;
        let (gw, gh) = (mask.width, mask.height);
        let n = gw * gh;
        let t_grid =
            if gw == tone.f.width && gh == tone.f.height { tone.f.clone() } else { resample_field(&tone.f, gw, gh) };
        let cell = ext.w / gw as f64;
        let scale = scale.min(2.0 * ext.w.max(ext.h)).max(1e-9);

        // Smooth 3D dome from the subject silhouette (zero if no background).
        let dome = smooth_dome(mask);
        let has_dome = dome.data.iter().any(|&v| v > 0.05);

        // Smooth internal lightness relief (1 - tone) via normalized convolution inside
        // the subject so the dark background silhouette never pulls the face's field.
        let light: Vec<f32> = t_grid.data.iter().map(|&v| 1.0 - v).collect();
        let sig_l = ((0.42 * scale / cell) as f32).clamp(1.5, 0.22 * gw.min(gh) as f32);
        let l_subj = masked_blur(&light, mask, sig_l);

        let (dx_f, dy_f) = doodla_fields::flow::gradient(&dome);
        let (lx_f, ly_f) = doodla_fields::flow::gradient(&l_subj);

        // Compute typical gradient magnitudes inside the subject for scale-invariant normalization.
        let mut d_sum = 0.0f64;
        let mut l_sum = 0.0f64;
        let mut cnt = 0usize;
        for i in 0..n {
            if mask.data[i] >= 0.5 {
                d_sum += (dx_f.data[i] * dx_f.data[i] + dy_f.data[i] * dy_f.data[i]).sqrt() as f64;
                l_sum += (lx_f.data[i] * lx_f.data[i] + ly_f.data[i] * ly_f.data[i]).sqrt() as f64;
                cnt += 1;
            }
        }
        let d_ref = ((d_sum / cnt.max(1) as f64) * 0.32).max(1e-6) as f32;
        let l_ref = ((l_sum / cnt.max(1) as f64) * 0.45).max(1e-5) as f32;

        // Prevailing line axis u0 = (cos(a), sin(a)) and normal n0 = (-sin(a), cos(a)).
        let (cu, su) = (base_angle.cos() as f32, base_angle.sin() as f32);
        let (cn, sn) = (-su, cu);
        let (c2, s2) = ((2.0 * base_angle).cos() as f32, (2.0 * base_angle).sin() as f32);

        // Directional stability anchor B > w_d + w_l keeps C > 0 everywhere, making
        // topological singularities (+1/2 starbursts or hairpins) mathematically impossible
        // while allowing stately ~22-28 degree sculptural wrapping over crowns and globes.
        let (w_d, w_l) = if has_dome { (0.64f32, 0.36f32) } else { (0.0f32, 1.0f32) };
        let bias = 1.28f32;

        let mut c_loc = vec![0.0f32; n];
        let mut s_loc = vec![0.0f32; n];
        for i in 0..n {
            let mut cd = 0.0f32;
            let mut sd = 0.0f32;
            if has_dome {
                let (gx, gy) = (dx_f.data[i], dy_f.data[i]);
                let m = (gx * gx + gy * gy + d_ref * d_ref).sqrt();
                let du = (gx * cu + gy * su) / m;
                let dn = (gx * cn + gy * sn) / m;
                cd = dn * dn - du * du;
                // Globe-latitude curvature: arches over crowns, sweeps across cheeks/equators,
                // cradles chins/south poles.
                sd = -1.85 * du * dn;
            }
            let (lx, ly) = (lx_f.data[i], ly_f.data[i]);
            let lm = (lx * lx + ly * ly + l_ref * l_ref).sqrt();
            let lu = (lx * cu + ly * su) / lm;
            let ln = (lx * cn + ly * sn) / lm;
            // Internal 3D shading curvature plus gentle relief lift over bright ridges
            // (cheekbone, nose bridge, brow, cloth folds).
            let cl = ln * ln - lu * lu;
            let sl = -1.45 * lu * ln - 0.38 * lu;

            c_loc[i] = bias + w_d * cd + w_l * cl;
            s_loc[i] = w_d * sd + w_l * sl;
        }

        let mut cf = Field::from_data(gw, gh, ext, c_loc);
        let mut sf = Field::from_data(gw, gh, ext, s_loc);
        let sig_s = ((0.30 * scale / cell) as f32).clamp(1.2, 0.16 * gw.min(gh) as f32);
        gaussian_field(&mut cf, sig_s, sig_s, Edge::Extend);
        gaussian_field(&mut sf, sig_s, sig_s, Edge::Extend);

        // Rotate local double-angle (C, S) back to world double-angle (a, b).
        let mut a = vec![0.0f32; n];
        let mut b = vec![0.0f32; n];
        for i in 0..n {
            let ci = cf.data[i].max(0.25);
            let si = sf.data[i];
            a[i] = ci * c2 - si * s2;
            b[i] = ci * s2 + si * c2;
        }
        Orient {
            c: Arc::new(Field::from_data(gw, gh, ext, a)),
            s: Arc::new(Field::from_data(gw, gh, ext, b)),
            rot: 0.0,
            rc: 1.0,
            rs: 0.0,
            calm: None,
        }
    }

    /// Clean contour-following orientation field for `lines="form"` inside a subject:
    /// follows the large-scale tone contours of the subject smoothly (without dark
    /// background bleed or artificial dome-peak bullseyes) while relaxing weak interior
    /// regions toward `fallback`.
    pub fn from_form(tone: &Tone, mask: &Field, scale: f64, fallback: f64) -> Orient {
        let ext = tone.f.extent;
        let (gw, gh) = (mask.width, mask.height);
        let n = gw * gh;
        let t_grid =
            if gw == tone.f.width && gh == tone.f.height { tone.f.clone() } else { resample_field(&tone.f, gw, gh) };
        let cell = ext.w / gw as f64;
        let scale = scale.min(2.0 * ext.w.max(ext.h)).max(1e-9);
        let min_dim = gw.min(gh) as f32;

        // Broadly smooth subject tone inside `mask` so lines follow large lighting
        // forms (sphere, cheek-to-shadow roll, cloth folds) instead of local noise.
        let sig_t = ((0.75 * scale / cell) as f32).clamp(0.055 * min_dim, 0.24 * min_dim);
        let t_subj = masked_blur(&t_grid.data, mask, sig_t);

        let (gx, gy) = doodla_fields::flow::gradient(&t_subj);
        let (fc, fs) = ((2.0 * fallback).cos() as f32, (2.0 * fallback).sin() as f32);

        let mut a = vec![0.0f32; n];
        let mut b = vec![0.0f32; n];
        for i in 0..n {
            let (x, y) = (gx.data[i], gy.data[i]);
            let m = mask.data[i].clamp(0.0, 1.0);
            // Weight structure by subject membership so silhouette discontinuities
            // never pull interior contours into harsh onion rings.
            a[i] = -(x * x - y * y) * m;
            b[i] = -(2.0 * x * y) * m;
        }
        let mut af = Field::from_data(gw, gh, ext, a);
        let mut bf = Field::from_data(gw, gh, ext, b);
        let sig_d = ((0.65 * scale / cell) as f32).clamp(0.045 * min_dim, 0.18 * min_dim);
        gaussian_field(&mut af, sig_d, sig_d, Edge::Extend);
        gaussian_field(&mut bf, sig_d, sig_d, Edge::Extend);
        let peak = af.data.iter().zip(&bf.data).map(|(&x, &y)| x * x + y * y).fold(0.0f32, f32::max).sqrt().max(1e-12);
        let bias = 0.04 * peak;
        for i in 0..n {
            af.data[i] += bias * fc;
            bf.data[i] += bias * fs;
        }
        Orient { c: Arc::new(af), s: Arc::new(bf), rot: 0.0, rc: 1.0, rs: 0.0, calm: None }
    }

    /// Lines along the large-scale iso-tone contours of `tone`, smoothed over
    /// `scale` document units, with singular points resolved cleanly and flat areas
    /// settling to `fallback`.
    pub fn from_tone(tone: &Tone, scale: f64, fallback: f64) -> Orient {
        let ext = tone.f.extent;
        // Smoothing much broader than the work settles to the same calm field; cap it
        // so the derived blurs stay a few grid widths at most.
        let scale = scale.min(2.0 * ext.w.max(ext.h)).max(1e-9);
        // Work on a grid a few samples per smoothing radius.
        let (gw, gh) = grid_for(ext, (scale / 5.0).max(tone.cell()));
        let mut t = if gw < tone.f.width { resample_field(&tone.f, gw, gh) } else { tone.f.clone() };
        let cell = ext.w / t.width as f64;
        // Pre-smoothing removes pixel-level texture and small facial details so
        // gradients reflect the large forms (head, cheek, neck, cloth folds).
        let pre = (0.45 * scale / cell) as f32;
        gaussian_field(&mut t, pre, pre, Edge::Extend);
        let (gx, gy) = doodla_fields::flow::gradient(&t);
        let n = t.data.len();

        let mean_g =
            gx.data.iter().zip(&gy.data).map(|(x, y)| (x * x + y * y).sqrt() as f64).sum::<f64>() / n.max(1) as f64;
        let m_ref = (0.65 * mean_g).max(1e-7) as f32;

        let mut a = Field::from_data(t.width, t.height, ext, vec![0.0; n]);
        let mut b = a.clone();
        let mut wf = a.clone();
        // Magnitude-compressed double-angle representation with flat-noise gating:
        // subtle background noise/vignetting drops to zero while real tonal forms
        // contribute bounded, balanced weight.
        for i in 0..n {
            let (x, y) = (gx.data[i], gy.data[i]);
            let m2 = x * x + y * y;
            if m2 > 1e-18 {
                let m = m2.sqrt();
                let gate = smoothstep(0.025, 0.11, m as f64 * scale) as f32;
                let w = gate * (m / (m + m_ref));
                let inv = w / m2;
                // Tangent runs perpendicular to the gradient: flip the double angle.
                a.data[i] = -(x * x - y * y) * inv;
                b.data[i] = -(2.0 * x * y) * inv;
                wf.data[i] = w;
            }
        }
        // How much real form there is around each point, over a broad area: flat
        // backgrounds (a dark studio wall, a clear sky) get one calm, even system of
        // lines instead of swirls traced from faint texture and vignetting.
        let mut presence = wf.clone();
        let sig_p = (0.8 * scale / cell) as f32;
        gaussian_field(&mut presence, sig_p, sig_p, Edge::Extend);
        let sig = (0.85 * scale / cell) as f32;
        gaussian_field(&mut a, sig, sig, Edge::Extend);
        gaussian_field(&mut b, sig, sig, Edge::Extend);
        gaussian_field(&mut wf, sig, sig, Edge::Extend);

        // Dampen incoherent singularities (vortices/saddles where competing edges cancel)
        // so the second diffusion pass fills them smoothly from coherent neighbors, while
        // a gentle fallback floor relaxes flat areas without creating a sharp halo ring.
        let (fc, fs) = ((2.0 * fallback).cos() as f32, (2.0 * fallback).sin() as f32);
        for i in 0..n {
            let (ai, bi) = (a.data[i], b.data[i]);
            let r = (ai * ai + bi * bi).sqrt();
            let coh = (r / (wf.data[i] + 1e-6)) as f64;
            let keep = smoothstep(0.18, 0.58, coh) as f32;
            let flat = 1.0 - smoothstep(PRESENCE.0, PRESENCE.1, presence.data[i] as f64) as f32;
            presence.data[i] = flat;
            let calm = 0.14 + CALM * flat;
            a.data[i] = ai * keep + calm * fc;
            b.data[i] = bi * keep + calm * fs;
        }
        // Singular points (the eye of a whorl, where lines would converge into a
        // starburst) are where the field fades well below its surroundings: fill them
        // with the calm direction, in proportion to that local strength, so lines
        // pass straight through instead of meeting in a point.
        let mut strength = a.clone();
        for (m, (x, y)) in strength.data.iter_mut().zip(a.data.iter().zip(&b.data)) {
            *m = (x * x + y * y).sqrt();
        }
        let mut around = strength.clone();
        let sig_c = (1.2 * scale / cell) as f32;
        gaussian_field(&mut around, sig_c, sig_c, Edge::Extend);
        for i in 0..n {
            let (r, ref_r) = (strength.data[i], around.data[i]);
            let hole = 1.0 - smoothstep(0.25, 0.75, (r / ref_r.max(1e-6)) as f64) as f32;
            let fill = CORE * ref_r * hole;
            a.data[i] += fill * fc;
            b.data[i] += fill * fs;
        }
        let sig2 = (0.65 * scale / cell) as f32;
        gaussian_field(&mut a, sig2, sig2, Edge::Extend);
        gaussian_field(&mut b, sig2, sig2, Edge::Extend);
        // Tiny floor prevents any residual zero-crossing from spinning abruptly.
        for i in 0..n {
            a.data[i] += 0.02 * fc;
            b.data[i] += 0.02 * fs;
        }
        Orient {
            c: Arc::new(a),
            s: Arc::new(b),
            rot: 0.0,
            rc: 1.0,
            rs: 0.0,
            calm: Some((Arc::new(presence), fallback)),
        }
    }

    /// How flat the picture is around each point (0 form .. 1 flat), and the
    /// direction lines take there, if this orientation was read from a picture.
    pub fn calm(&self) -> Option<(&Field, f64)> {
        self.calm.as_ref().map(|(f, a)| (&**f, a + self.rot))
    }

    /// Lines along a flow (its direction; its strength is ignored).
    pub fn from_flow(flow: &Flow) -> Orient {
        let (fx, fy) = (&flow.x, &flow.y);
        let mut c = (**fx).clone();
        let mut s = (**fy).clone();
        for i in 0..c.data.len() {
            let (x, y) = (fx.data[i], fy.data[i.min(fy.data.len() - 1)]);
            let m = (x * x + y * y).max(1e-20);
            c.data[i] = (x * x - y * y) / m.sqrt();
            s.data[i] = 2.0 * x * y / m.sqrt();
        }
        Orient { c: Arc::new(c), s: Arc::new(s), rot: 0.0, rc: 1.0, rs: 0.0, calm: None }
    }

    /// Lines at the angle a field gives (radians) at each point.
    pub fn from_angles(f: &Field) -> Orient {
        let mut c = f.clone();
        let mut s = f.clone();
        for i in 0..f.data.len() {
            c.data[i] = (2.0 * f.data[i]).cos();
            s.data[i] = (2.0 * f.data[i]).sin();
        }
        Orient { c: Arc::new(c), s: Arc::new(s), rot: 0.0, rc: 1.0, rs: 0.0, calm: None }
    }

    /// From a `flow=` argument: a Flow object or a Field of angles.
    pub fn from_value(v: &Value, who: &str) -> Result<Option<Orient>> {
        match v {
            Value::None => Ok(None),
            Value::Object(o) => Ok(Some(Orient::from_flow(&flow_of(o)?))),
            Value::Field(f) => Ok(Some(Orient::from_angles(f))),
            other => Err(Error::type_(format!(
                "{who}: flow must be a Flow (from curl_flow, direction_flow, ...) or a Field of angles, not {}",
                other.type_name()
            ))),
        }
    }

    /// The same orientation turned by `angle` radians.
    pub fn rotated(&self, angle: f64) -> Orient {
        let rot = self.rot + angle;
        Orient { c: self.c.clone(), s: self.s.clone(), rot, rc: rot.cos(), rs: rot.sin(), calm: self.calm.clone() }
    }

    /// Fast sampler for repeated queries (e.g. streamline integration).
    pub fn sampler(&self) -> OrientSampler<'_> {
        let f = &self.c;
        OrientSampler {
            c: &self.c.data,
            s: &self.s.data,
            w: f.width,
            max_x: (f.width as isize - 1).max(0),
            max_y: (f.height as isize - 1).max(0),
            ex: f.extent.x,
            ey: f.extent.y,
            kx: f.width as f64 / f.extent.w,
            ky: f.height as f64 / f.extent.h,
            has_rot: self.rot != 0.0,
            rc: self.rc,
            rs: self.rs,
        }
    }

    /// The line angle at a document position.
    #[inline]
    pub fn angle(&self, x: f64, y: f64) -> f64 {
        let c = self.c.sample(x, y) as f64;
        let s = self.s.sample(x, y) as f64;
        0.5 * s.atan2(c) + self.rot
    }

    /// A unit vector along the lines at a document position.
    #[inline]
    pub fn dir(&self, x: f64, y: f64) -> [f64; 2] {
        self.sampler().dir(x, y)
    }
}

fn flow_of(o: &Object) -> Result<Flow> {
    Flow::from_object(o)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn layer_darkness_reads_over_white() {
        let mut l = Layer::new(4, 4, 1.0);
        l.data.chunks_exact_mut(4).take(8).for_each(|p| p.copy_from_slice(&[0.0, 0.0, 0.0, 1.0]));
        let d = darkness_of(&l);
        assert!((d.data[0] - 1.0).abs() < 1e-6);
        assert!(d.data[15].abs() < 1e-6);
    }

    #[test]
    fn orientation_follows_contours() {
        // A vertical ramp: contours are horizontal lines.
        let ext = Rect::new(0.0, 0.0, 100.0, 100.0);
        let mut f = Field::new(100, 100, ext);
        for j in 0..100 {
            for i in 0..100 {
                f.data[j * 100 + i] = j as f32 / 100.0;
            }
        }
        let o = Orient::from_tone(&Tone { f }, 10.0, 1.0);
        let d = o.dir(50.0, 50.0);
        assert!(d[0].abs() > 0.99, "{d:?}");
    }

    #[test]
    fn guided_simplify_keeps_step_edge_sharp() {
        let ext = Rect::new(0.0, 0.0, 64.0, 64.0);
        let mut f = Field::new(64, 64, ext);
        for j in 0..64 {
            for i in 0..64 {
                f.data[j * 64 + i] = if i < 32 { 0.1 } else { 0.9 };
            }
        }
        let s = Tone { f }.guided_simplify(4.0, 0.01);
        assert!(s.f.data[32 * 64 + 30] < 0.2);
        assert!(s.f.data[32 * 64 + 33] > 0.8);
    }

    fn synthetic_portrait_tone(n: usize) -> Tone {
        let ext = Rect::new(0.0, 0.0, 200.0, 200.0);
        let mut f = Field::new(n, n, ext);
        for j in 0..n {
            let y = (j as f64 + 0.5) / n as f64;
            for i in 0..n {
                let x = (i as f64 + 0.5) / n as f64;
                let u = (x - 0.5) / 0.26;
                let v = (y - 0.45) / 0.30;
                let r2 = u * u + v * v;
                f.data[j * n + i] = if r2 < 1.0 {
                    let z = (1.0 - r2).sqrt();
                    let lam = (-0.5 * u - 0.4 * v + 0.75 * z).clamp(0.0, 1.0);
                    (1.0 - (0.15 + 0.8 * lam)) as f32
                } else {
                    0.90
                };
            }
        }
        Tone { f }
    }

    #[test]
    fn subject_mask_separates_head_from_dark_backdrop() {
        let tone = synthetic_portrait_tone(128);
        let mask = subject_mask(&tone);
        assert!(mask.sample(10.0, 10.0) < 0.1, "top-left backdrop should be background");
        assert!(mask.sample(190.0, 10.0) < 0.1, "top-right backdrop should be background");
        assert!(mask.sample(100.0, 90.0) > 0.9, "head center should be subject");

        let flat = Tone { f: Field::from_data(64, 64, Rect::new(0.0, 0.0, 100.0, 100.0), vec![0.6; 64 * 64]) };
        let fm = subject_mask(&flat);
        assert!(fm.data.iter().all(|&v| v < 0.1), "flat field should be 100% background");
    }

    #[test]
    fn sculpt_field_has_no_singularities() {
        let tone = synthetic_portrait_tone(128);
        let mask = subject_mask(&tone);
        let o = Orient::from_sculpt(&tone, &mask, 24.0, 0.0);
        // Every double-angle vector must stay strictly in the right half-plane (C > 0),
        // making +1/2 starbursts or hairpins mathematically impossible.
        assert!(o.c.data.iter().all(|&c| c > 0.15));
        // Neighboring angles inside the subject vary smoothly without sudden flips.
        let mut max_curve = 0.0f64;
        for j in 1..o.c.height - 1 {
            for i in 1..o.c.width - 1 {
                let x = o.c.extent.x + (i as f64 + 0.5) * o.c.extent.w / o.c.width as f64;
                let y = o.c.extent.y + (j as f64 + 0.5) * o.c.extent.h / o.c.height as f64;
                let d0 = o.dir(x, y);
                let dx = o.dir(x + o.c.extent.w / o.c.width as f64, y);
                let dy = o.dir(x, y + o.c.extent.h / o.c.height as f64);
                assert!((d0[0] * dx[0] + d0[1] * dx[1]).abs() > 0.94);
                assert!((d0[0] * dy[0] + d0[1] * dy[1]).abs() > 0.94);
                max_curve = max_curve.max(d0[1].abs());
            }
        }
        assert!(max_curve > 0.15, "sculpt field should curve visibly around the form: {max_curve}");
    }
}
