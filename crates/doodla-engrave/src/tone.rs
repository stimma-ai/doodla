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

impl Orient {
    /// The same angle everywhere.
    pub fn constant(angle: f64, ext: Rect) -> Orient {
        let c = Field::from_data(1, 1, ext, vec![(2.0 * angle).cos() as f32]);
        let s = Field::from_data(1, 1, ext, vec![(2.0 * angle).sin() as f32]);
        Orient { c: Arc::new(c), s: Arc::new(s), rot: 0.0, rc: 1.0, rs: 0.0, calm: None }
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
}
