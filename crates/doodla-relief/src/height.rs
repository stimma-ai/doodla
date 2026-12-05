//! Heights from shapes: a profile laid across a shape's edge.
//!
//! A shape is given as coverage (a layer's alpha, a mask) or as a signed distance
//! field. Its signed distance to the edge, divided by the profile `width`, is passed
//! through the profile curve and scaled by `depth`. Heights are in document units,
//! the same units as [`doodla_core::normals::normals_from_height`] expects, so the
//! same call gives the same relief at any density.

use crate::distance::{BoundedDistance, signed_distance_bounded_px, signed_distance_px};
use crate::light::{fast_blur_1ch, sub_extent};
use doodla_core::{Field, Layer, par};

/// The cross-section of a relief edge, from outside the shape (0) to its full height (1).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Profile {
    /// Flat top with soft shoulders: an S-curve over the width. The look of a blind emboss die.
    #[default]
    Flat,
    /// A quarter round: a steep edge that rounds over into a flat top (bullnose).
    Round,
    /// A straight bevel; wide enough, it meets itself in a sharp ridge like a chiseled letter.
    Chisel,
    /// A soft dome, steep at the silhouette, that reaches full height `width` in from
    /// the edge; shapes wider than twice the width keep a plateau (see the `inflate`
    /// op for a dome right across any shape).
    Pillow,
    /// A rounded ridge running along the outline, half inside and half outside; flat elsewhere.
    Ridge,
    /// A concave curve: flat at the edge, rising ever more steeply toward the top.
    Cove,
}

impl Profile {
    /// Names used by ops, in a stable order.
    pub const NAMES: [&'static str; 6] = ["flat", "round", "chisel", "pillow", "ridge", "cove"];

    /// Looks up a profile by name.
    pub fn from_name(name: &str) -> Option<Self> {
        Some(match name {
            "flat" => Self::Flat,
            "round" => Self::Round,
            "chisel" => Self::Chisel,
            "pillow" => Self::Pillow,
            "ridge" => Self::Ridge,
            "cove" => Self::Cove,
            _ => return None,
        })
    }

    /// Height 0..1 at `t`, the signed distance from the edge divided by the width
    /// (positive inside).
    #[inline]
    pub fn eval(self, t: f32) -> f32 {
        let c = t.clamp(0.0, 1.0);
        match self {
            Profile::Flat => c * c * c * (c * (c * 6.0 - 15.0) + 10.0),
            Profile::Round => {
                let u = 1.0 - c;
                (1.0 - u * u).max(0.0).sqrt()
            }
            Profile::Chisel => c,
            Profile::Pillow => {
                // An inflated cross-section: elliptical, steep at the silhouette.
                let u = 1.0 - c;
                (1.0 - u * u).max(0.0).powf(0.65)
            }
            Profile::Ridge => {
                let a = t.abs();
                if a >= 1.0 {
                    0.0
                } else {
                    let s = (a * std::f32::consts::FRAC_PI_2).cos();
                    s * s
                }
            }
            Profile::Cove => 1.0 - (1.0 - c * c).max(0.0).sqrt(),
        }
    }

    /// How much the crease along the middle of a stroke is rounded over, as a
    /// fraction of the width (the pillow is domed, not ridged). Zero keeps it sharp.
    fn crest_round(self) -> f32 {
        match self {
            Profile::Pillow => 0.35,
            _ => 0.0,
        }
    }
}

/// How to raise a shape into a height field. Lengths are in document units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct HeightSpec {
    /// The cross-section across the edge.
    pub profile: Profile,
    /// How far in from the edge the profile reaches its full height.
    pub width: f64,
    /// Full height; negative pushes the shape down (deboss).
    pub depth: f64,
    /// Gaussian softening of the result (standard deviation). A floor of half a pixel
    /// is always applied so edges never alias.
    pub soften: f64,
    /// Moves the edge outward (positive) or inward (negative) before the profile.
    pub offset: f64,
}

impl Default for HeightSpec {
    fn default() -> Self {
        Self { profile: Profile::Flat, width: 2.0, depth: 1.0, soften: 0.0, offset: 0.0 }
    }
}

/// Signed distance to the edge of a coverage field, in document units, on the
/// field's own grid: negative inside, positive outside, the same convention as the
/// fields family's `distance` op and `text_field(kind="distance")`.
///
/// Edges are located to a fraction of a pixel from antialiased coverage, so the
/// result is smooth enough to light directly.
pub fn signed_distance(coverage: &Field) -> Field {
    let px = signed_distance_px(&coverage.data, coverage.width, coverage.height);
    let k = -1.0 / coverage.density_x() as f32;
    Field::from_data(coverage.width, coverage.height, coverage.extent, px.into_iter().map(|v| v * k).collect())
}

/// A height field from a signed distance field in document units, negative inside
/// (as [`signed_distance`], the fields `distance` op and `text_field` give it).
pub fn height_from_distance(distance: &Field, spec: &HeightSpec) -> Field {
    let density = distance.density_x() as f32;
    let px: Vec<f32> = distance.data.iter().map(|v| -v * density).collect();
    heights_from_px(&px, distance, density, spec)
}

/// Margin in pixels needed around boundary seeds for `spec` at `density`.
pub(crate) fn spec_margin_px(spec: &HeightSpec, density: f32) -> f32 {
    let width_px = (spec.width as f32 * density).max(0.5);
    let offset_px = (spec.offset as f32 * density).abs();
    let crest = spec.profile.crest_round() * width_px;
    let soft = (spec.soften as f32 * density).max(0.5);
    width_px + offset_px + 3.5 * crest + 3.5 * soft + 2.0
}

/// Margin in pixels needed around boundary seeds for blind emboss/deboss,
/// covering the outer elastic paper skirt, deboss counter-bulge, and local width window.
pub(crate) fn press_margin_px(spec: &HeightSpec, density: f32) -> f32 {
    let width_px = (spec.width as f32 * density).max(0.5);
    let offset_px = (spec.offset as f32 * density).abs();
    let crest = spec.profile.crest_round() * width_px;
    let soft = (spec.soften as f32 * density).max(0.5);
    2.6 * width_px + offset_px + 3.5 * crest + 3.5 * soft + 4.0
}

/// The same field on a grid with square samples (the finer of its two spacings),
/// or `None` when its samples are square already.
fn isotropic(f: &Field) -> Option<Field> {
    let (dx, dy) = (f.density_x(), f.density_y());
    if (dx - dy).abs() <= 1e-6 * dx.max(dy) {
        return None;
    }
    let d = dx.max(dy);
    let w = ((f.extent.w * d).round() as usize).max(1);
    let h = ((f.extent.h * d).round() as usize).max(1);
    let e = f.extent;
    let mut out = Field::new(w, h, e);
    let (sx, sy) = (e.w / w as f64, e.h / h as f64);
    par::rows_mut(&mut out.data, w, |y, row| {
        let py = e.y + (y as f64 + 0.5) * sy;
        for (x, v) in row.iter_mut().enumerate() {
            *v = f.sample(e.x + (x as f64 + 0.5) * sx, py);
        }
    });
    Some(out)
}

/// A height field from coverage (0..1), on the coverage's grid (or, when its
/// samples are not square, on a grid of square samples over the same extent, so
/// widths are the same in every direction).
pub fn height_from_coverage(coverage: &Field, spec: &HeightSpec) -> Field {
    if let Some(iso) = isotropic(coverage) {
        return height_from_coverage(&iso, spec);
    }
    let (w, h) = (coverage.width, coverage.height);
    let density = coverage.density_x() as f32;
    let margin = spec_margin_px(spec, density);
    let bd = signed_distance_bounded_px(&coverage.data, w, h, margin);
    let ext_val = if bd.exterior_inside && spec.profile != Profile::Ridge { spec.depth as f32 } else { 0.0 };
    if bd.empty {
        return Field::from_data(w, h, coverage.extent, vec![ext_val; w * h]);
    }
    if bd.x0 == 0 && bd.y0 == 0 && bd.bw == w && bd.bh == h {
        return heights_from_px(&bd.data, coverage, density, spec);
    }
    let sub_h = heights_from_px_buf(&bd.data, bd.bw, bd.bh, density, spec);
    let mut data = vec![ext_val; w * h];
    for ly in 0..bd.bh {
        let dst = &mut data[(bd.y0 + ly) * w + bd.x0..(bd.y0 + ly) * w + bd.x0 + bd.bw];
        dst.copy_from_slice(&sub_h[ly * bd.bw..(ly + 1) * bd.bw]);
    }
    Field::from_data(w, h, coverage.extent, data)
}

/// A height field from a layer's alpha, on the layer's grid.
pub fn height_from_alpha(layer: &Layer, spec: &HeightSpec) -> Field {
    height_from_coverage(&Field::from_alpha(layer), spec)
}

/// Evaluates heights on a bounded distance window, returning a `Field` sized to the window.
pub(crate) fn heights_on_bounded(bd: &BoundedDistance, layer: &Layer, spec: &HeightSpec) -> Field {
    let density = layer.density as f32;
    let data = heights_from_px_buf(&bd.data, bd.bw, bd.bh, density, spec);
    Field::from_data(bd.bw, bd.bh, sub_extent(layer, bd.x0, bd.y0, bd.bw, bd.bh), data)
}

/// Applies the profile to signed distances in pixels; `grid` gives size and extent.
pub(crate) fn heights_from_px(sd_px: &[f32], grid: &Field, density: f32, spec: &HeightSpec) -> Field {
    let data = heights_from_px_buf(sd_px, grid.width, grid.height, density, spec);
    Field::from_data(grid.width, grid.height, grid.extent, data)
}

pub(crate) fn heights_from_px_buf(sd_px: &[f32], w: usize, h: usize, density: f32, spec: &HeightSpec) -> Vec<f32> {
    let width_px = (spec.width as f32 * density).max(0.5);
    let offset_px = spec.offset as f32 * density;
    let depth = spec.depth as f32;
    let profile = spec.profile;
    let inv = 1.0 / width_px;
    // Rounding the crest: inside the shape, blend toward a blurred distance, whose
    // ridges along stroke centers are rounded; at the edge keep the exact distance so
    // the silhouette stays crisp.
    let crest = profile.crest_round() * width_px;
    let smooth_sd = (crest > 0.5).then(|| {
        let mut sm = sd_px.to_vec();
        fast_blur_1ch(&mut sm, w, h, crest);
        sm
    });
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let src = &sd_px[y * w..(y + 1) * w];
        match &smooth_sd {
            Some(sm) => {
                let srow = &sm[y * w..(y + 1) * w];
                let inv_2c = 1.0 / (2.0 * crest);
                for x in 0..w {
                    let d = src[x];
                    let t = (d * inv_2c).clamp(0.0, 1.0);
                    let t = t * t * (3.0 - 2.0 * t);
                    let d = d + (srow[x].min(d) - d) * t;
                    row[x] = depth * profile.eval((d + offset_px) * inv);
                }
            }
            None => {
                for (o, &d) in row.iter_mut().zip(src) {
                    *o = depth * profile.eval((d + offset_px) * inv);
                }
            }
        }
    });
    let soft = (spec.soften as f32 * density).max(0.5);
    fast_blur_1ch(&mut out, w, h, soft);
    out
}

/// Exact O(n) 1D sliding-window maximum with radius `r` (van Herk / Gil-Werman).
fn max_filter_1d(src: &[f32], out: &mut [f32], pref: &mut [f32], suff: &mut [f32], r: usize) {
    let n = src.len();
    if n == 0 {
        return;
    }
    if r == 0 {
        out.copy_from_slice(src);
        return;
    }
    let k = 2 * r + 1;
    let mut b0 = 0;
    while b0 < n {
        let b1 = (b0 + k).min(n);
        let mut m = src[b0];
        pref[b0] = m;
        for i in b0 + 1..b1 {
            m = m.max(src[i]);
            pref[i] = m;
        }
        let mut m = src[b1 - 1];
        suff[b1 - 1] = m;
        for i in (b0..b1 - 1).rev() {
            m = m.max(src[i]);
            suff[i] = m;
        }
        b0 = b1;
    }
    for (i, o) in out.iter_mut().enumerate() {
        let lo = i.saturating_sub(r);
        let hi = (i + r).min(n - 1);
        let bl = lo / k;
        let bh = hi / k;
        *o = if bl == bh { if lo == bl * k { pref[hi] } else { suff[lo] } } else { suff[lo].max(pref[hi]) };
    }
}

/// Exact parallel 2D box maximum of `sd_px.max(0.0)` over radius `r` (pixels).
fn max_positive_2d(sd_px: &[f32], w: usize, h: usize, r: usize) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    // Horizontal pass on clamped non-negative signed distance.
    let mut horiz = vec![0.0f32; w * h];
    par::rows_mut_init(
        &mut horiz,
        w,
        || (vec![0.0f32; w], vec![0.0f32; w], vec![0.0f32; w]),
        |(clamped, pref, suff), y, out| {
            let src = &sd_px[y * w..(y + 1) * w];
            for (c, &v) in clamped.iter_mut().zip(src) {
                *c = v.max(0.0);
            }
            max_filter_1d(clamped, out, pref, suff, r);
        },
    );
    // Vertical pass: parallel prefix/suffix down columns in blocks of height `k`.
    let mut out = vec![0.0f32; w * h];
    let k = 2 * r + 1;
    let mut pref = vec![0.0f32; w * h];
    let mut suff = vec![0.0f32; w * h];
    par::join(
        || {
            par::bands_mut(&mut pref, w, k, |y0, band| {
                let bh = band.len() / w;
                band[..w].copy_from_slice(&horiz[y0 * w..(y0 + 1) * w]);
                for ly in 1..bh {
                    let prev_off = (ly - 1) * w;
                    let cur_off = ly * w;
                    let src = &horiz[(y0 + ly) * w..(y0 + ly + 1) * w];
                    for x in 0..w {
                        band[cur_off + x] = band[prev_off + x].max(src[x]);
                    }
                }
            });
        },
        || {
            par::bands_mut(&mut suff, w, k, |y0, band| {
                let bh = band.len() / w;
                let last = (bh - 1) * w;
                band[last..last + w].copy_from_slice(&horiz[(y0 + bh - 1) * w..(y0 + bh) * w]);
                for ly in (0..bh - 1).rev() {
                    let next_off = (ly + 1) * w;
                    let cur_off = ly * w;
                    let src = &horiz[(y0 + ly) * w..(y0 + ly + 1) * w];
                    for x in 0..w {
                        band[cur_off + x] = band[next_off + x].max(src[x]);
                    }
                }
            });
        },
    );
    par::rows_mut(&mut out, w, |y, row| {
        let lo = y.saturating_sub(r);
        let hi = (y + r).min(h - 1);
        let bl = lo / k;
        let bh = hi / k;
        if bl == bh {
            let src = if lo == bl * k { &pref[hi * w..(hi + 1) * w] } else { &suff[lo * w..(lo + 1) * w] };
            row.copy_from_slice(src);
        } else {
            let s = &suff[lo * w..(lo + 1) * w];
            let p = &pref[hi * w..(hi + 1) * w];
            for x in 0..w {
                row[x] = s[x].max(p[x]);
            }
        }
    });
    out
}

/// C² quintic smoothstep on 0..1.
#[inline]
fn s5(x: f32) -> f32 {
    let c = x.clamp(0.0, 1.0);
    c * c * c * (c * (c * 6.0 - 15.0) + 10.0)
}

/// C²-smooth displaced-fiber counter-bulge outside a deboss rim.
/// Compact support on `t in [-1.60, 0.20]`, peaking at `t = -0.57` with amplitude 1.0.
#[inline]
fn counter_bulge(t: f32) -> f32 {
    let s = (t + 1.60) * (1.0 / 1.80);
    if s <= 0.0 || s >= 1.0 {
        return 0.0;
    }
    let s2 = s * s;
    let u = 1.0 - s;
    // Peak of s^4 * (1 - s)^3 at s = 4/7 is (4/7)^4 * (3/7)^3 = 0.008398916...
    s2 * s2 * u * u * u * (1.0 / 0.008_398_916)
}

/// Evaluates the normalized signed brass-die paper deformation height at `t = d / w_eff`
/// (positive inside the shape), with `wf = w_eff / width_px` in `(0, 1]`.
/// Broad shapes (`wf == 1`) get the full elastic paper skirt and counter-bulge;
/// fine hairlines (`wf -> 0`) keep a more localized ridge so thin strokes stay crisp.
#[inline]
fn eval_press_profile(profile: Profile, t: f32, wf: f32, is_deboss: bool) -> f32 {
    match profile {
        Profile::Flat => {
            if is_deboss {
                // Crisp-yet-soft rolled rim dipping into a cushioned basin, with displaced
                // paper fibers pillowing gently upward right outside the die perimeter.
                let skirt = 0.12 + 0.13 * wf;
                let span = 0.78 + 0.32 * wf;
                let wall = s5((t + skirt) / span);
                let basin = 0.05 * wf * s5(t * 0.50);
                let bulge = (0.10 + 0.06 * wf) * counter_bulge(t);
                bulge - (wall + basin) / (1.0 + 0.05 * wf)
            } else {
                // Sheet tents smoothly upward outside the die edge (elastic paper skirt),
                // rolls over a soft shoulder, and carries a subtle organic crown on the face.
                let skirt = 0.14 + 0.31 * wf;
                let span = 0.78 + 0.62 * wf;
                let base = s5((t + skirt) / span);
                let crown = 0.07 * wf * s5(t * 0.50);
                (base + crown) / (1.0 + 0.07 * wf)
            }
        }
        Profile::Ridge => {
            let h = profile.eval(t);
            if is_deboss { -h } else { h }
        }
        _ => {
            if is_deboss {
                let skirt = 0.15 * wf;
                let u = (t + skirt) / (1.0 + skirt);
                (0.08 + 0.04 * wf) * counter_bulge(t) - profile.eval(u)
            } else {
                let skirt = 0.18 * wf;
                let u = (t + skirt) / (1.0 + skirt);
                profile.eval(u)
            }
        }
    }
}

/// Feature-size-adaptive brass-die paper heights for blind emboss and deboss,
/// returning `(heights, thin)`.
///
/// Broad shapes (local half-width >= `width`) get the full paper-sheet profile
/// (`thin = 0`): a soft elastic skirt and gentle crown for emboss, or a rolled
/// rim with a subtle displaced-fiber counter-bulge for deboss. Thin strokes and
/// hairlines adapt shoulder width, press height, and softening proportionally so
/// slopes stay paper-realistic rather than turning into harsh vertical cliffs.
pub(crate) fn heights_adaptive_buf(
    sd_px: &[f32],
    w: usize,
    h: usize,
    density: f32,
    spec: &HeightSpec,
) -> (Vec<f32>, Vec<f32>) {
    if spec.profile == Profile::Ridge {
        return (heights_from_px_buf(sd_px, w, h, density, spec), vec![0.0; w * h]);
    }
    let width_px = (spec.width as f32 * density).max(0.5);
    let offset_px = spec.offset as f32 * density;
    let is_deboss = spec.depth < 0.0;
    let abs_depth = spec.depth.abs() as f32;
    let profile = spec.profile;
    // Reach far enough outside the edge that the full counter-bulge / outer skirt
    // sees the adjacent stroke's real half-width smoothly.
    let r = (width_px * 1.65).ceil().max(1.0) as usize;
    let mut local_hw = max_positive_2d(sd_px, w, h, r);
    // Smooth transitions where thin serifs meet broad stems.
    fast_blur_1ch(&mut local_hw, w, h, (width_px * 0.30).max(0.75));

    let crest = profile.crest_round() * width_px;
    let smooth_sd = (crest > 0.5).then(|| {
        let mut sm = sd_px.to_vec();
        fast_blur_1ch(&mut sm, w, h, crest);
        sm
    });

    let ref_hw = (0.90 * width_px).max(0.5);
    let inv_ref = 1.0 / ref_hw;
    let inv_w = 1.0 / width_px;
    let min_w = (width_px * 0.09).max(0.55).min(width_px);
    let mut out = vec![0.0f32; w * h];
    let mut thin = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let src = &sd_px[y * w..(y + 1) * w];
        let lhw = &local_hw[y * w..(y + 1) * w];
        match &smooth_sd {
            Some(sm) => {
                let srow = &sm[y * w..(y + 1) * w];
                let inv_2c = 1.0 / (2.0 * crest);
                for x in 0..w {
                    let d0 = src[x];
                    let w_eff = (lhw[x] * 0.95).clamp(min_w, width_px);
                    let wf = (w_eff * inv_w).clamp(0.0, 1.0);
                    let h_scale = (0.48 + 0.52 * wf.powf(0.55)).min(1.0);
                    let t = (d0 * inv_2c).clamp(0.0, 1.0);
                    let t = t * t * (3.0 - 2.0 * t);
                    let d = d0 + (srow[x].min(d0) - d0) * t;
                    row[x] = abs_depth * h_scale * eval_press_profile(profile, (d + offset_px) / w_eff, wf, is_deboss);
                }
            }
            None => {
                for x in 0..w {
                    let d = src[x];
                    let w_eff = (lhw[x] * 0.95).clamp(min_w, width_px);
                    let wf = (w_eff * inv_w).clamp(0.0, 1.0);
                    let h_scale = (0.48 + 0.52 * wf.powf(0.55)).min(1.0);
                    row[x] = abs_depth * h_scale * eval_press_profile(profile, (d + offset_px) / w_eff, wf, is_deboss);
                }
            }
        }
    });
    // Smooth thinness mask (0 on broad shapes, approaching 1 on fine hairlines).
    par::rows_mut(&mut thin, w, |y, row| {
        let lhw = &local_hw[y * w..(y + 1) * w];
        for (o, &hw) in row.iter_mut().zip(lhw) {
            let ratio = (hw * inv_ref).clamp(0.0, 1.0);
            let t = 1.0 - ratio;
            *o = t * t * (3.0 - 2.0 * t);
        }
    });

    // Blend between gentler softening on thin strokes and full softening on broad shapes.
    let soft = (spec.soften as f32 * density).max(0.5);
    let soft_min = (soft * 0.30).max(0.45);
    if soft > soft_min + 0.15 {
        fast_blur_1ch(&mut out, w, h, soft_min);
        let mut broad = out.clone();
        let rem = (soft * soft - soft_min * soft_min).max(0.0).sqrt();
        fast_blur_1ch(&mut broad, w, h, rem);
        par::rows_mut(&mut out, w, |y, row| {
            let br = &broad[y * w..(y + 1) * w];
            let tr = &thin[y * w..(y + 1) * w];
            for x in 0..w {
                row[x] = br[x] + (row[x] - br[x]) * tr[x];
            }
        });
    } else {
        fast_blur_1ch(&mut out, w, h, soft);
    }
    (out, thin)
}

/// Evaluates feature-size-adaptive heights on a bounded distance window.
pub(crate) fn heights_adaptive_on_bounded(bd: &BoundedDistance, layer: &Layer, spec: &HeightSpec) -> (Field, Vec<f32>) {
    let density = layer.density as f32;
    let (data, thin) = heights_adaptive_buf(&bd.data, bd.bw, bd.bh, density, spec);
    (Field::from_data(bd.bw, bd.bh, sub_extent(layer, bd.x0, bd.y0, bd.bw, bd.bh), data), thin)
}

/// Evaluates feature-size-adaptive heights on the full grid.
pub(crate) fn heights_from_px_adaptive(
    sd_px: &[f32],
    grid: &Field,
    density: f32,
    spec: &HeightSpec,
) -> (Field, Vec<f32>) {
    let (data, thin) = heights_adaptive_buf(sd_px, grid.width, grid.height, density, spec);
    (Field::from_data(grid.width, grid.height, grid.extent, data), thin)
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Rect;

    #[test]
    fn profiles_span_zero_to_one() {
        for name in Profile::NAMES {
            let p = Profile::from_name(name).unwrap();
            if p == Profile::Ridge {
                assert_eq!(p.eval(0.0), 1.0);
                assert_eq!(p.eval(1.0), 0.0);
                assert_eq!(p.eval(-1.0), 0.0);
            } else {
                assert_eq!(p.eval(-0.5), 0.0, "{name}");
                assert!((p.eval(1.0) - 1.0).abs() < 1e-6, "{name}");
                assert!((p.eval(3.0) - 1.0).abs() < 1e-6, "{name}");
                assert!(p.eval(0.5) > 0.0 && p.eval(0.5) < 1.0, "{name}");
            }
        }
    }

    #[test]
    fn square_rises_to_depth_in_document_units() {
        // A 40 x 40 unit square at density 2 in a 64 x 64 unit field.
        let d = 2.0;
        let n = 128;
        let mut cov = Field::new(n, n, Rect::new(0.0, 0.0, 64.0, 64.0));
        for y in 0..n {
            for x in 0..n {
                let (dx, dy) = (x as f64 / d, y as f64 / d);
                if (12.0..52.0).contains(&dx) && (12.0..52.0).contains(&dy) {
                    cov.data[y * n + x] = 1.0;
                }
            }
        }
        let spec = HeightSpec { profile: Profile::Round, width: 4.0, depth: 1.5, ..Default::default() };
        let hf = height_from_coverage(&cov, &spec);
        assert!((hf.sample(32.0, 32.0) - 1.5).abs() < 1e-3);
        assert!(hf.sample(4.0, 4.0).abs() < 1e-3);
        // Halfway up the shoulder: 2 units in, the quarter round is at sqrt(1 - 0.25).
        let mid = hf.sample(14.0, 32.0);
        assert!((mid - 1.5 * 0.75f32.sqrt()).abs() < 0.08, "{mid}");
        let sd = signed_distance(&cov);
        assert!((sd.sample(22.0, 32.0) + 10.0).abs() < 0.3);
    }

    #[test]
    fn max_positive_2d_matches_brute_force() {
        let (w, h, r) = (29, 23, 4);
        let mut src = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                src[y * w + x] = ((x * 13 + y * 7) % 19) as f32 - 9.0;
            }
        }
        let got = max_positive_2d(&src, w, h, r);
        for y in 0..h {
            for x in 0..w {
                let mut best = 0.0f32;
                for yy in y.saturating_sub(r)..=(y + r).min(h - 1) {
                    for xx in x.saturating_sub(r)..=(x + r).min(w - 1) {
                        best = best.max(src[yy * w + xx]);
                    }
                }
                assert!((got[y * w + x] - best).abs() < 1e-6, "({x},{y}): {} != {best}", got[y * w + x]);
            }
        }
    }

    #[test]
    fn adaptive_heights_lift_thin_strokes_without_changing_broad_shapes() {
        let n = 128;
        let mut cov = vec![0.0f32; n * n];
        // Broad 44x44 square on the left, thin 3px-wide vertical stroke on the right.
        for y in 42..86 {
            for x in 14..58 {
                cov[y * n + x] = 1.0;
            }
            for x in 96..99 {
                cov[y * n + x] = 1.0;
            }
        }
        let sd = signed_distance_px(&cov, n, n);
        let spec = HeightSpec { profile: Profile::Flat, width: 10.0, depth: 2.0, soften: 2.0, offset: 0.0 };
        let plain = heights_from_px_buf(&sd, n, n, 1.0, &spec);
        let (adapt, thin) = heights_adaptive_buf(&sd, n, n, 1.0, &spec);
        // Broad square interior is untouched and marked non-thin.
        let broad_idx = 64 * n + 36;
        assert!(thin[broad_idx] < 1e-3, "broad thin={}", thin[broad_idx]);
        assert!((adapt[broad_idx] - plain[broad_idx]).abs() < 1e-3);
        // Thin stroke center is flagged thin and reaches noticeably higher relief than unadapted.
        let thin_idx = 64 * n + 97;
        assert!(thin[thin_idx] > 0.7, "stroke thin={}", thin[thin_idx]);
        assert!(adapt[thin_idx] > plain[thin_idx] * 1.4, "adapt={} plain={}", adapt[thin_idx], plain[thin_idx]);
    }
}
