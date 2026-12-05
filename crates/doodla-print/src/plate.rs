//! Laying plates of ink onto stock.
//!
//! A plate is a coverage field printed in one ink. [`print`] lays plates in order:
//!
//! 1. **Registration.** The plate is shifted and turned; the art and the screen move
//!    with it, so misregistered plates slide against each other as on a press.
//! 2. **Screening.** Tones become dots, lines or grain ([`crate::screen`]); line art
//!    is thresholded with antialiased, optionally ragged edges. Dot gain bends tones.
//! 3. **Paper contact.** Where the paper surface (`tooth`) dips below the reach of the
//!    plate (`pressure`), no ink transfers: salty solids, partial stamps.
//!    Absorbent stock wicks ink outward and dulls it.
//! 4. **Ink film.** Film thickness varies (mottle, roller streaks along the feed,
//!    banding across it) and per process (squash rings, wood grain, mesh, hollow
//!    toner solids).
//! 5. **Overprint.** In linear light, translucent ink filters what is under it
//!    (`T^film`, so two inks crossing make their subtractive mix), and the opaque part
//!    of the ink covers it. Debossed paper and raised ink are shaded by raking light.

use crate::screen::{Am, Dot, Fm, ScreenKind};
use crate::texture::{Coarse, Fbm, Specks, smoothstep, soft_step};
use doodla_core::blur::{self, Edge};
use doodla_core::color::{linear_to_srgb, srgb_to_linear, to_linear_premul, to_srgb_premul};
use doodla_core::op::Scalar;
use doodla_core::rng::{hash, hash1, unit_f64};
use doodla_core::{Color, Field, Layer, Rect, par};
use doodla_relief::{HeightSpec, Light, Profile, ReliefShading, height_from_coverage, shade_relief};
use std::f64::consts::{FRAC_PI_2, TAU};
use std::sync::Arc;

/// The printing process, which decides how ink meets paper.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Process {
    /// Relief type pressed into soft paper.
    Letterpress,
    /// Stencil duplicator: grainy translucent spot inks.
    Riso,
    /// Thick ink pushed through a mesh.
    Screenprint,
    /// Lithographic process color.
    Offset,
    /// High-speed web offset on gray absorbent stock.
    Newsprint,
    /// Xerographic toner.
    Photocopy,
    /// A hand-inked rubber stamp.
    Stamp,
    /// A carved wood block, hand printed.
    Woodblock,
    /// A carved linoleum block, hand printed.
    Linocut,
    /// A perfect press with no texture (the `halftone` filter).
    Clean,
}

/// Everything about one plate. Lengths are in pixels.
#[derive(Clone, Debug)]
pub struct Plate {
    /// Process.
    pub process: Process,
    /// Ink color at full strength on white stock (straight sRGB).
    pub ink: Color,
    /// Screen kind (for line art, when `tones_screen` is set).
    pub screen: ScreenKind,
    /// With `screen='auto'`: the screen for the parts of the art that are tones
    /// (photographs, tints, gradients), chosen area by area.
    pub tones_screen: Option<ScreenKind>,
    /// Halftone dot shape.
    pub dot: Dot,
    /// Halftone cell size.
    pub cell_px: f64,
    /// Screen angle, radians.
    pub angle: f64,
    /// Stochastic grain size.
    pub grain_px: f64,
    /// Plate offset.
    pub shift: (f64, f64),
    /// Plate rotation, radians.
    pub rotate: f64,
    /// Dot gain at 50%.
    pub gain: f32,
    /// The dot gain the plate was made to expect: tones are thinned by this first,
    /// as a platemaker does for a photograph, so only gain beyond it darkens.
    pub prepress_gain: f32,
    /// Ink film mottle, 0..1.
    pub mottle: f32,
    /// Roller streaks along the feed, 0..1.
    pub streaks: f32,
    /// Bands across the feed, 0..1.
    pub banding: f32,
    /// How far into the paper surface the plate reaches, 0..1.
    pub pressure: f32,
    /// Paper tooth field from `paper()` (1 on peaks / smooth stocks, lower in rough valleys).
    pub paper_tooth: Option<Arc<Field>>,
    /// Paper surface height field from `paper()` (0..1, high is a peak).
    pub paper_height: Option<Arc<Field>>,
    /// Paper roughness (number) or user-supplied surface height (field, 0..1).
    pub tooth: Scalar,
    /// How much the stock wicks and dulls ink, 0..1 (number or field).
    pub absorbency: Scalar,
    /// Hiding power of the ink, 0..1.
    pub opacity: f32,
    /// Ink film strength multiplier.
    pub strength: f32,
    /// Seed of everything about the paper (shared by every plate).
    pub paper_seed: u64,
    /// Seed of this plate's own randomness.
    pub plate_seed: u64,
    /// Pixels per millimeter.
    pub mm: f64,
    /// Full document rectangle in document units (for edge burn, stamp tilt, mirroring).
    pub canvas: Rect,
    /// Process-specific settings.
    pub x: Extras,
}

/// Process-specific plate settings (pixels and 0..1 amounts).
#[derive(Clone, Debug, Default)]
pub struct Extras {
    /// Letterpress and stamp: ink squeezed into a darker rim.
    pub squash: f32,
    /// Letterpress: depth of the impression.
    pub deboss_px: f64,
    /// Direction toward the raking light, radians.
    pub light: f64,
    /// Screenprint: mesh thread pitch.
    pub mesh_px: f64,
    /// Screenprint: pinholes in the ink.
    pub pinholes: f32,
    /// Screenprint: raised ink edge.
    pub ridge: f32,
    /// Newsprint: the reverse side showing through.
    pub show_through: f32,
    /// Photocopy: contrast.
    pub contrast: f32,
    /// Photocopy: stray toner specks.
    pub toner: f32,
    /// Photocopy: dark border from the lid gap.
    pub burn_px: f64,
    /// Photocopy: large solids fading in the middle.
    pub hollow: f32,
    /// Stamp: rocking pressure across the stamp.
    pub rock: f32,
    /// Stamp: faint shifted second impression.
    pub double: f32,
    /// Woodblock: grain in solids.
    pub wood: f32,
    /// Woodblock: grain direction.
    pub wood_angle: f64,
    /// Woodblock and linocut: gouge marks in carved areas.
    pub chatter: f32,
    /// Linocut: hand burnishing marks.
    pub burnish: f32,
}

/// Maps document pixels (document units times density, so a region render sees the
/// same coordinates as the full render) to plate pixels: the inverse of the plate's
/// registration. Skew pivots on the document origin, as a sheet pivots on the
/// gripper corner.
#[derive(Clone, Copy)]
struct Xform {
    cos: f64,
    sin: f64,
    sx: f64,
    sy: f64,
}

impl Xform {
    fn new(p: &Plate) -> Self {
        Self { cos: p.rotate.cos(), sin: p.rotate.sin(), sx: p.shift.0, sy: p.shift.1 }
    }

    #[inline]
    fn to_plate(self, x: f64, y: f64) -> (f64, f64) {
        let dx = x - self.sx;
        let dy = y - self.sy;
        (dx * self.cos + dy * self.sin, -dx * self.sin + dy * self.cos)
    }
}

/// How a process treats the edges of line art.
struct EdgeStyle {
    soften_mm: f64,
    jitter: f32,
    jitter_mm: f64,
}

fn edge_style(p: Process) -> EdgeStyle {
    let e = |soften_mm, jitter, jitter_mm| EdgeStyle { soften_mm, jitter, jitter_mm };
    match p {
        Process::Letterpress => e(0.03, 0.06, 0.2),
        Process::Riso => e(0.035, 0.08, 0.15),
        Process::Screenprint => e(0.025, 0.04, 0.3),
        Process::Offset | Process::Clean => e(0.0, 0.0, 1.0),
        Process::Newsprint => e(0.025, 0.06, 0.15),
        Process::Photocopy => e(0.05, 0.16, 0.1),
        Process::Stamp => e(0.055, 0.2, 0.22),
        Process::Woodblock => e(0.05, 0.24, 0.35),
        Process::Linocut => e(0.035, 0.14, 0.25),
    }
}

/// How far a process softens the edges of line art, in millimeters.
pub(crate) fn edge_softening_mm(p: Process) -> f64 {
    edge_style(p).soften_mm
}

#[inline]
fn sample_art(art: &Field, x: f64, y: f64) -> f32 {
    let e = art.extent;
    if x < e.x || y < e.y || x > e.x + e.w || y > e.y + e.h {
        return 0.0;
    }
    let v = art.sample(x, y);
    // NaN (a hole in the art) prints nothing.
    if v > 0.0 { v.min(1.0) } else { 0.0 }
}

/// How fully each pixel's feature takes the squashed-ink rim, 0..1, from the width of
/// the stroke it belongs to. Squeezing ink into a darker bead needs a body of ink to
/// squeeze: a hairline or a small letter's stem holds too little, so on real presses
/// small type stays crisp while large type and solids show the rim. Widths are local
/// stroke widths (twice the deepest point within reach of the pixel), in pixels;
/// `thin` and `full` (pixels) are the widths where the rim starts and is complete.
fn rim_strength(cov: &[f32], w: usize, h: usize, thin: f32, full: f32) -> Vec<f32> {
    let sd = doodla_core::distance::signed_distance(cov, w, h, doodla_core::distance::Edge::Coverage);
    let depth: Vec<f32> = sd
        .iter()
        .map(|&d| {
            if d.is_finite() {
                (-d).max(0.0)
            } else if d < 0.0 {
                1e6
            } else {
                0.0
            }
        })
        .collect();
    // The deepest point within half the full width: a stroke's middle, seen from its edges.
    let r = (0.5 * full).ceil().max(1.0) as usize;
    let mut rows = vec![0.0f32; w * h];
    par::rows_mut(&mut rows, w, |y, row| {
        let src = &depth[y * w..(y + 1) * w];
        for (x, o) in row.iter_mut().enumerate() {
            let (a, b) = (x.saturating_sub(r), (x + r).min(w - 1));
            *o = src[a..=b].iter().fold(0.0f32, |m, &v| m.max(v));
        }
    });
    let mut out = vec![0.0f32; w * h];
    par::rows_mut(&mut out, w, |y, row| {
        let (a, b) = (y.saturating_sub(r), (y + r).min(h - 1));
        for (x, o) in row.iter_mut().enumerate() {
            let mut m = 0.0f32;
            for yy in a..=b {
                m = m.max(rows[yy * w + x]);
            }
            *o = smoothstep(thin, full, 2.0 * m);
        }
    });
    out
}

/// `src` blurred, for a buffer whose first pixel is document pixel `at`, so a region
/// render blurs exactly like the full render.
fn blurred(src: &[f32], w: usize, h: usize, at: (f64, f64), sigma: f64) -> Vec<f32> {
    let mut out = src.to_vec();
    blur::gaussian_planes_at::<1>(&mut out, w, h, at, sigma as f32, sigma as f32, Edge::Extend);
    out
}

/// Lays `plates` (each with its coverage art) onto `layer` in order. `back` is the
/// art of the reverse side for show-through; without it the plates' own art is used,
/// mirrored, as a stand-in. `area`, for a separated image, is where the image lies
/// (its alpha): the plates print its colors in full and the print is mixed with the
/// bare stock by it, so the inks of a partly covered pixel share one patch of it.
pub fn print(layer: &mut Layer, plates: &[(Plate, &Field)], back: Option<&Field>, area: Option<&Field>) {
    if plates.is_empty() {
        return;
    }
    to_linear_premul(&mut layer.data);
    let first = &plates[0].0;
    if first.x.show_through > 0.0 {
        show_through(layer, plates, back);
    }
    let stock = area.map(|_| layer.data.clone());
    for (plate, art) in plates {
        if plate.process == Process::Stamp && plate.x.double > 0.0 {
            let mut ghost = plate.clone();
            let s = hash(plate.plate_seed, &[0xd0b1]);
            let ang = unit_f64(hash1(s, 1)) * TAU;
            let dist = (0.45 + 0.55 * plate.x.double as f64) * plate.mm;
            ghost.shift.0 += ang.cos() * dist;
            ghost.shift.1 += ang.sin() * dist;
            ghost.rotate += (unit_f64(hash1(s, 2)) - 0.5) * 0.025 * plate.x.double as f64;
            ghost.strength *= 0.22 + 0.24 * plate.x.double;
            ghost.pressure *= 0.72;
            ghost.x.squash *= 0.5;
            ghost.x.double = 0.0;
            ghost.plate_seed = s;
            lay(layer, &ghost, art);
        }
        lay(layer, plate, art);
    }
    if let (Some(area), Some(stock)) = (area, stock) {
        let (w, density, origin) = (layer.width, layer.density, layer.origin);
        par::rows_mut(&mut layer.data, w * 4, |y, row| {
            let dy = origin.1 + (y as f64 + 0.5) / density;
            let base = &stock[y * w * 4..(y + 1) * w * 4];
            for x in 0..w {
                let a = sample_art(area, origin.0 + (x as f64 + 0.5) / density, dy);
                if a < 1.0 {
                    for c in x * 4..x * 4 + 4 {
                        row[c] = base[c] + a * (row[c] - base[c]);
                    }
                }
            }
        });
    }
    to_srgb_premul(&mut layer.data);
}

/// Darkens the stock where ink on the reverse side shows through it.
fn show_through(layer: &mut Layer, plates: &[(Plate, &Field)], back: Option<&Field>) {
    let (w, h) = (layer.width, layer.height);
    let (density, origin) = (layer.density, layer.origin);
    let p0 = &plates[0].0;
    let amount = p0.x.show_through;
    let cx = p0.canvas.x + p0.canvas.w * 0.5;
    let mut absorb = [0.0f32; 3];
    let mut ghost = vec![0.0f32; w * h];
    for (plate, art) in plates {
        let a = [plate.ink.r, plate.ink.g, plate.ink.b].map(|v| 1.0 - srgb_to_linear(v));
        let src: &Field = back.unwrap_or(art);
        let mirror = back.is_none();
        par::rows_mut(&mut ghost, w, |y, row| {
            let dy = origin.1 + (y as f64 + 0.5) / density;
            for (x, g) in row.iter_mut().enumerate() {
                let raw_x = origin.0 + (x as f64 + 0.5) / density;
                let dx = if mirror { 2.0 * cx - raw_x } else { raw_x };
                let v = sample_art(src, dx, dy);
                *g = g.max(v);
            }
        });
        for c in 0..3 {
            absorb[c] = absorb[c].max(a[c]);
        }
        if back.is_some() {
            break;
        }
    }
    let ghost = blurred(&ghost, w, h, (origin.0 * density, origin.1 * density), 0.3 * p0.mm);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let g = ghost[y * w + x] * amount * 0.6;
            for c in 0..3 {
                row[x * 4 + c] *= 1.0 - g * absorb[c];
            }
        }
    });
}

/// The noise sources one plate needs, built once.
struct Noises {
    tooth: Fbm,
    tooth_macro: Coarse,
    /// Standard deviation of the detail of `tooth_macro` that the pixels average away.
    tooth_macro_missing: f32,
    mottle: Coarse,
    streaks: Fbm,
    banding: Coarse,
    jitter: Fbm,
    pressure: Coarse,
    rock_dir: (f64, f64),
    grain_warp: Fbm,
    grain_space: Fbm,
    grain_fiber: Fbm,
    gouge: Fbm,
    burnish: Coarse,
    burn: Coarse,
    specks: Specks,
    pinholes: Specks,
}

impl Noises {
    fn new(p: &Plate, w: usize, h: usize, o: (f64, f64)) -> Self {
        let mm = p.mm;
        let s = p.plate_seed;
        let e = edge_style(p.process);
        let rock = unit_f64(hash1(s, 0x70c)) * TAU;
        let gouge_angle = p.x.wood_angle + FRAC_PI_2 + (unit_f64(hash1(s, 0x90)) - 0.5) * 0.6;
        let synth_tooth =
            p.paper_tooth.is_none() && p.paper_height.is_none() && matches!(p.tooth, Scalar::Const(v) if v > 0.0);
        let tooth_macro = Fbm::new(p.paper_seed ^ 0x7008, 2.0 * mm, 3.0);
        Self {
            tooth: Fbm::new(p.paper_seed ^ 0x7007, 0.26 * mm, 4.0).gain(0.55),
            tooth_macro: Coarse::new_if(synth_tooth, &tooth_macro, 2.0 * mm, w, h, o),
            tooth_macro_missing: tooth_macro.missing_std(),
            mottle: Coarse::new_if(p.mottle > 0.0, &Fbm::new(s ^ 0x3011, 2.4 * mm, 5.0).gain(0.6), 2.4 * mm, w, h, o),
            streaks: Fbm::stretched(s ^ 0x5123, 0.4 * mm, 50.0, FRAC_PI_2, 3.0),
            banding: Coarse::new_if(
                p.banding > 0.0,
                &Fbm::stretched(s ^ 0xba2d, 5.0 * mm, 300.0, 0.0, 2.0),
                5.0 * mm,
                w,
                h,
                o,
            ),
            jitter: Fbm::new(s ^ 0x1e7, e.jitter_mm * mm, 3.0),
            pressure: Coarse::new_if(
                matches!(
                    p.process,
                    Process::Stamp | Process::Riso | Process::Woodblock | Process::Letterpress | Process::Linocut
                ),
                &Fbm::new(s ^ 0x9e55, 4.5 * mm, 3.0),
                4.5 * mm,
                w,
                h,
                o,
            ),
            rock_dir: (rock.cos(), rock.sin()),
            grain_warp: Fbm::stretched(s ^ 0x3a7, 5.0 * mm, 6.0, p.x.wood_angle, 3.0),
            grain_space: Fbm::new(s ^ 0x5ac, 18.0, 3.0),
            grain_fiber: Fbm::stretched(s ^ 0xf1b, 0.12 * mm, 30.0, p.x.wood_angle, 3.0),
            gouge: Fbm::stretched(s ^ 0x60a, 0.35 * mm, 7.0, gouge_angle, 3.0),
            burnish: Coarse::new_if(
                p.x.burnish > 0.0,
                &Fbm::stretched(s ^ 0xb0b, 1.2 * mm, 5.0, 0.8, 3.0),
                1.2 * mm,
                w,
                h,
                o,
            ),
            burn: Coarse::new_if(p.x.burn_px > 0.0, &Fbm::new(s ^ 0xb07, 1.8 * mm, 4.0), 1.8 * mm, w, h, o),
            specks: Specks::new(s ^ 0x5bec, 0.8 * mm, p.x.toner * 0.3, 0.02 * mm, 0.07 * mm),
            pinholes: Specks::new(s ^ 0x9101, 1.6 * mm, p.x.pinholes * 0.6, 0.03 * mm, 0.1 * mm),
        }
    }
}

/// How much each pixel belongs to tones (a photograph, a tint, a gradient) rather than
/// line work, 0..1: the share of the inked art within about 1.5 mm that is smooth
/// and neither paper nor solid. Antialiased edges of type are steep, so they do not
/// count. `None` when the art is line work throughout.
fn tone_map(raw: &[f32], w: usize, h: usize, at: (f64, f64), mm: f64) -> Option<Vec<f32>> {
    if w < 2 || h < 2 {
        return None;
    }
    // A smooth gradient changes more per pixel at a low density; allow for it.
    let flat = (0.25 / mm as f32).clamp(0.05, 0.2);
    let mut ind = vec![0.0f32; w * h];
    let mut inked = vec![0.0f32; w * h];
    let mut any = false;
    for y in 0..h {
        let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for x in 0..w {
            let v = raw[y * w + x];
            if !(v > 0.06) {
                continue;
            }
            inked[y * w + x] = 1.0;
            if v < 0.94 {
                let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
                let ok = |u: f32| (u - v).abs() < flat;
                if ok(raw[y * w + x0]) && ok(raw[y * w + x1]) && ok(raw[y0 * w + x]) && ok(raw[y1 * w + x]) {
                    ind[y * w + x] = 1.0;
                    any = true;
                }
            }
        }
    }
    if !any {
        return None;
    }
    let sigma = (1.5 * mm).max(1.0);
    let ind = blurred(&ind, w, h, at, sigma);
    let inked = blurred(&inked, w, h, at, sigma);
    let wt: Vec<f32> =
        ind.iter().zip(&inked).map(|(&a, &b)| if b > 0.02 { smoothstep(0.1, 0.3, a / b) } else { 0.0 }).collect();
    wt.iter().any(|&v| v > 0.0).then_some(wt)
}

/// Half-width of the contact ramp once unresolved surface detail widens it.
#[inline]
fn contact_half(sigma: f32) -> f32 {
    (0.12f32 * 0.12 + 5.0 * sigma * sigma).sqrt()
}

/// Mean of `ring^4` over a ring period, `ring = 0.5 + 0.5 sin`.
const RING4_MEAN: f32 = 35.0 / 128.0;
/// Mean and spread of `smoothstep(0.5, 0.95, late * ring^4)` over a ring period, for
/// `late` = 0.5, 0.6, ... 1.0.
const RING_STEP: [(f32, f32); 6] =
    [(0.0, 0.0), (0.0091, 0.028), (0.0414, 0.107), (0.0899, 0.209), (0.1404, 0.300), (0.1774, 0.351)];

/// [`RING_STEP`] at any `late`.
#[inline]
fn ring_step(late: f32) -> (f32, f32) {
    let f = ((late - 0.5) * 10.0).clamp(0.0, 4.999);
    let i = f as usize;
    let t = f - i as f32;
    let (a, b) = (RING_STEP[i], RING_STEP[i + 1]);
    (a.0 + (b.0 - a.0) * t, a.1 + (b.1 - a.1) * t)
}

/// How much of the woodblock's grain the pixel grid resolves.
struct WoodBand {
    /// 1 when the rings are a few pixels apart, 0 when they are finer than pixels.
    rings: f32,
    /// Spread of the fiber pressure lost to the band limit, per unit of `wood`.
    fiber: f32,
}

impl WoodBand {
    fn new(p: &Plate, nz: &Noises) -> Self {
        let rings = smoothstep(2.0, 4.0, (0.9 * p.mm) as f32);
        Self { rings, fiber: 0.08 * 0.5 * nz.grain_fiber.missing_std() }
    }
}

/// Dot gain: a 50% dot prints as `50% + gain`, solids and paper stay put.
#[inline]
fn gain_curve(v: f32, gain: f32) -> f32 {
    (v + gain * 4.0 * v * (1.0 - v)).clamp(0.0, 1.0)
}

/// The inverse of [`gain_curve`]: the dot to put on the plate so it prints as `v`.
#[inline]
fn thin(v: f32, gain: f32) -> f32 {
    if gain <= 1e-4 {
        return v;
    }
    let b = 1.0 + 4.0 * gain;
    ((b - (b * b - 16.0 * gain * v).max(0.0).sqrt()) / (8.0 * gain)).clamp(0.0, 1.0)
}

/// The woven mesh pattern of a screenprint (-1..1), faded out when finer than a few
/// pixels.
#[inline]
fn mesh_wave(px: f64, py: f64, pitch: f64) -> f32 {
    if pitch <= 0.0 {
        return 0.0;
    }
    let fade = smoothstep(2.5, 5.0, pitch as f32);
    if fade <= 0.0 {
        return 0.0;
    }
    const A: f64 = 0.21;
    let (c, s) = (A.cos(), A.sin());
    let u = (px * c + py * s) / pitch;
    let v = (py * c - px * s) / pitch;
    ((TAU * u).cos() * (TAU * v).cos()) as f32 * fade
}

fn lay(layer: &mut Layer, p: &Plate, art: &Field) {
    let (w, h) = (layer.width, layer.height);
    let n = w * h;
    let xf = Xform::new(p);
    let (density, origin) = (layer.density, layer.origin);
    // Absolute document pixel of this layer's top-left corner.
    let (ox, oy) = (origin.0 * density, origin.1 * density);
    let doc = move |x: f64, y: f64| (x / density, y / density);
    let nz = Noises::new(p, w, h, (ox, oy));
    let mm = p.mm;

    // 1. Tone on the plate, moved by registration, through the tone curve. `raw`
    // keeps the art's own coverage for the antialiased edges of line art: the tone
    // curves (dot gain, the photocopier's contrast) act on the flat tones on either
    // side of an edge, not on the edge's antialiasing, which would make it bolder or
    // thinner at a low density only.
    let mut raw = vec![0.0f32; n];
    par::rows_mut(&mut raw, w, |y, row| {
        for (x, t) in row.iter_mut().enumerate() {
            let (px, py) = xf.to_plate(x as f64 + 0.5 + ox, y as f64 + 0.5 + oy);
            let (dx, dy) = doc(px, py);
            *t = sample_art(art, dx, dy);
        }
    });
    // Where the art is tones rather than line work, for `screen='auto'`.
    let tone_weight = match p.tones_screen {
        Some(k) if k != p.screen => tone_map(&raw, w, h, (ox, oy), mm),
        _ => None,
    };
    let is_screen = |k: ScreenKind| matches!(k, ScreenKind::Halftone | ScreenKind::Lines | ScreenKind::Stochastic);
    let screened = is_screen(p.screen) || (tone_weight.is_some() && p.tones_screen.is_some_and(is_screen));
    let contrast = p.x.contrast;
    let gain = if screened { p.gain } else { 0.0 };
    let prepress = if screened { p.prepress_gain } else { 0.0 };
    let snap = p.process == Process::Photocopy && contrast > 0.0;
    let curved = gain != 0.0 || prepress != 0.0 || snap;
    let curve = |mut v: f32| {
        if snap {
            // The curve acts on perceived darkness, not linear coverage, so the
            // midtones of a photograph stay mid.
            let half = 0.5 * (1.0 - contrast) + 0.03;
            let tp = 1.0 - linear_to_srgb(1.0 - v);
            v = 1.0 - srgb_to_linear(1.0 - smoothstep(0.5 - half, 0.5 + half, tp));
        }
        if gain != 0.0 || prepress != 0.0 {
            v = gain_curve(thin(v, prepress), gain);
        }
        v
    };
    let tone: Vec<f32> = if curved {
        let mut t = raw.clone();
        par::rows_mut(&mut t, w, |_, row| {
            for v in row {
                *v = curve(*v);
            }
        });
        t
    } else {
        Vec::new()
    };
    let tone: &[f32] = if curved { &tone } else { &raw };
    let edge_src: &[f32] = &raw;

    // 2. Screening. Where the tone jumps across about a cell (the edge of type or a
    // solid shape) the art is line work, which a platemaker images solid, so the
    // screen gives way to the antialiased edge instead of breaking it into dots.
    let mut cov = vec![0.0f32; n];
    let screen_at = |x: usize, y: usize, scale: f64, s: &dyn Fn(f32, f32, f32) -> f32| {
        let fine = 1.0 - smoothstep(1.0, 3.0, scale as f32);
        let t = tone[y * w + x];
        let (px, py) = xf.to_plate(x as f64 + 0.5 + ox, y as f64 + 0.5 + oy);
        let c = s(px as f32, py as f32, t);
        let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
        let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
        let a = edge_src[y * w + x];
        let gx = edge_src[y * w + x1] - edge_src[y * w + x0];
        let gy = edge_src[y1 * w + x] - edge_src[y0 * w + x];
        // How much the art changes across a cell.
        let mut edge = smoothstep(0.5, 1.0, 0.5 * (gx * gx + gy * gy).sqrt() * scale as f32);
        if fine > 0.0 {
            // Cells smaller than the pixels: a jump between neighboring pixels is
            // sharper than a cell, and the peak of a hairline jumps both ways.
            let step = (edge_src[y * w + x0] - a)
                .abs()
                .max((edge_src[y * w + x1] - a).abs())
                .max((edge_src[y0 * w + x] - a).abs())
                .max((edge_src[y1 * w + x] - a).abs());
            edge = edge.max(fine * smoothstep(0.2, 0.45, step));
        }
        if edge <= 0.0 {
            return c;
        }
        // The edge pixel is part one flat tone, part the other. Dot gain leaves the
        // edge alone; the photocopier's hard contrast moves the flat tones (a pale
        // gray patch drops out, edges and all), so curve the two tones and keep the
        // pixel's share between them.
        let n4 = [edge_src[y * w + x0], edge_src[y * w + x1], edge_src[y0 * w + x], edge_src[y1 * w + x]];
        let lo = n4.iter().fold(a, |m, &v| m.min(v));
        let hi = n4.iter().fold(a, |m, &v| m.max(v));
        let line = if !snap {
            a
        } else if hi - lo > 1e-4 {
            let (t_lo, t_hi) = (curve(lo), curve(hi));
            t_lo + (a - lo) / (hi - lo) * (t_hi - t_lo)
        } else {
            t
        };
        c + (line - c) * edge
    };
    let run_screen = |kind: ScreenKind, cov: &mut [f32]| match kind {
        // Line art keeps its own edges: no dot gain, no tone curve.
        ScreenKind::Solid => solid(if screened { edge_src } else { tone }, cov, w, h, p, &xf, &nz, (ox, oy)),
        ScreenKind::Halftone | ScreenKind::Lines => {
            let dot = if kind == ScreenKind::Lines { Dot::Line } else { p.dot };
            let am = Am::new(dot, p.cell_px, p.angle);
            let f = |x: f32, y: f32, t: f32| am.coverage(x, y, t);
            par::rows_mut(cov, w, |y, row| {
                for (x, c) in row.iter_mut().enumerate() {
                    *c = screen_at(x, y, p.cell_px, &f);
                }
            });
        }
        ScreenKind::Stochastic => {
            let fm = Fm::new(p.grain_px, p.plate_seed);
            let f = |x: f32, y: f32, t: f32| fm.coverage(x, y, t);
            par::rows_mut(cov, w, |y, row| {
                for (x, c) in row.iter_mut().enumerate() {
                    *c = screen_at(x, y, 3.0 * p.grain_px, &f);
                }
            });
        }
        ScreenKind::Continuous => cov.copy_from_slice(tone),
    };
    run_screen(p.screen, &mut cov);
    if let (Some(wt), Some(kind)) = (&tone_weight, p.tones_screen) {
        let mut tc = vec![0.0f32; n];
        run_screen(kind, &mut tc);
        par::rows_mut(&mut cov, w, |y, row| {
            for (x, c) in row.iter_mut().enumerate() {
                let k = wt[y * w + x];
                *c += (tc[y * w + x] - *c) * k;
            }
        });
    }

    // 3. Neighborhood buffers some processes read.
    let ring_sigma = match p.process {
        Process::Letterpress => 0.18,
        Process::Stamp => 0.18,
        Process::Screenprint => 0.07,
        _ => 0.0,
    } * mm;
    // Ink squashes out at the edges of the image area: type and shapes, not every
    // halftone dot, whose rims only a loupe resolves (and a preview cannot).
    let rim_src: &[f32] = if screened { edge_src } else { &cov };
    let near = (ring_sigma > 0.3).then(|| blurred(rim_src, w, h, (ox, oy), ring_sigma));
    // Thin strokes (small type, hairlines, fine rules) hold too little ink to squash a
    // rim: the rim, and the extra reach it gives, fade in with the stroke's width,
    // from a hairline (0.12 mm) to a stroke a little wider than the rim itself (0.7 mm).
    let rim_k = (near.is_some() && !screened && p.process == Process::Letterpress)
        .then(|| rim_strength(&cov, w, h, (0.12 * mm) as f32, (0.7 * mm) as f32));
    let prox = (p.x.chatter > 0.0 && matches!(p.process, Process::Woodblock | Process::Linocut))
        .then(|| blurred(&cov, w, h, (ox, oy), 1.6 * mm));
    let hollow = (p.process == Process::Photocopy && p.x.hollow > 0.0).then(|| blurred(&cov, w, h, (ox, oy), 1.4 * mm));
    let (_, max_abs) = p.absorbency.bounds();
    let feather_sigma = 0.045 * mm * max_abs.clamp(0.0, 1.0);
    let feather = (feather_sigma > 0.25).then(|| blurred(&cov, w, h, (ox, oy), feather_sigma));

    // The relief the plate leaves, as heights in document units: the impression a
    // letterpress plate presses into soft paper, or the film a screen print leaves
    // standing on the sheet.
    let doc_mm = mm / density;
    let relief_spec = match p.process {
        Process::Letterpress if p.x.deboss_px > 0.05 => {
            let depth = p.x.deboss_px / density;
            Some(HeightSpec {
                profile: Profile::Round,
                width: 0.7 * depth + 0.03 * doc_mm,
                depth: -depth,
                soften: 0.12 * depth,
                offset: 0.0,
            })
        }
        Process::Screenprint if p.x.ridge > 0.0 => Some(HeightSpec {
            profile: Profile::Round,
            width: 0.12 * doc_mm,
            depth: 0.05 * doc_mm * p.x.ridge as f64,
            soften: 0.02 * doc_mm,
            offset: 0.0,
        }),
        _ => None,
    };
    let relief = relief_spec.map(|spec| (print_relief_height(&cov, w, h, layer.extent(), density, &spec), spec.depth));

    // The impression crushes the paper flat, so the stock's own texture fades where
    // the plate pressed it.
    if let (Process::Letterpress, Some((hf, depth))) = (p.process, &relief) {
        crush_paper(layer, hf, *depth, (0.1 * mm) as f32);
    }

    // 4. Contact, film and overprint.
    let ink = [p.ink.r, p.ink.g, p.ink.b].map(srgb_to_linear);
    let t_ln = ink.map(|v| v.clamp(1e-5, 1.0).ln());
    // A color with alpha is that much of the ink.
    let ink_alpha = p.ink.a.clamp(0.0, 1.0);
    let ln_clear = if p.opacity > 0.0 { (1.0 - p.opacity.min(0.999)).ln() } else { 0.0 };
    let cx0 = p.canvas.x * density;
    let cy0 = p.canvas.y * density;
    let cx1 = (p.canvas.x + p.canvas.w) * density;
    let cy1 = (p.canvas.y + p.canvas.h) * density;
    let cx_mid = (cx0 + cx1) * 0.5;
    let cy_mid = (cy0 + cy1) * 0.5;
    let c_size = (p.canvas.w.max(p.canvas.h) * density).max(1.0);
    let paper_tooth = p.paper_tooth.as_deref();
    let paper_height = p.paper_height.as_deref();
    let wood = WoodBand::new(p, &nz);
    // How far a spot of the sheet sits in a valley of its real surface, from the
    // fields paper() returned (0 on peaks and smooth stock).
    let paper_valley_at = |dx: f64, dy: f64| -> f32 {
        if let Some(pt) = paper_tooth {
            let t = pt.sample(dx, dy).clamp(0.0, 1.0);
            let h = paper_height.map_or(0.5, |ph| ph.sample(dx, dy).clamp(0.0, 1.0));
            (1.0 - t) * (0.68 + 1.15 * (0.40 - h).max(0.0))
        } else if let Some(ph) = paper_height {
            let h = ph.sample(dx, dy).clamp(0.0, 1.0);
            (0.55 - h).max(0.0) * 1.6
        } else {
            0.0
        }
    };
    // TODO(consolidate): paper() fields now band-limit like a downsampled final, but the
    // relief their pixels average away is not reported, so this contact ramp is not
    // widened by it and a stamp on real stock still drifts about 2.5% at 50 pixels per
    // inch. Widen it once paper() reports that spread.
    let paper_valley = (paper_tooth.is_some() || paper_height.is_some()).then_some(&paper_valley_at);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let fy = y as f64 + 0.5 + oy;
        for x in 0..w {
            let i = y * w + x;
            let fx = x as f64 + 0.5 + ox;
            let (px, py) = xf.to_plate(fx, fy);
            let mut c = cov[i];
            let (dx, dy) = doc(fx, fy);
            let absorb = p.absorbency.at(dx, dy).clamp(0.0, 1.0) as f32;
            // Absorbent stock wicks ink sideways: edges soften slightly, but the ink is
            // only moved, so a tint keeps its tone at every density.
            if let Some(fe) = &feather {
                c += (fe[i] - c) * (absorb * 0.45);
            }

            // Process additions to coverage. Extra marks join the screened ink as a
            // union, `c + m (1 - c)`, which reads the same whether the screen is
            // resolved into dots or averaged into a tone.
            let union = |c: f32, m: f32| c + m * (1.0 - c);
            match p.process {
                Process::Photocopy => {
                    if c < 0.95 {
                        c = union(c, nz.specks.at(fx, fy) * 0.95);
                    }
                    if p.x.burn_px > 0.0 {
                        let d = (fx - cx0).min(fy - cy0).min(cx1 - fx).min(cy1 - fy).max(0.0);
                        let u = 0.5 + 0.5 * nz.burn.at(fx, fy) as f64;
                        let edge = p.x.burn_px * (0.12 + 0.55 * u);
                        let band = 1.0 - smoothstep((edge * 0.55) as f32, edge as f32, d as f32);
                        let haze = 0.18 * (-d / p.x.burn_px).exp() as f32;
                        c = union(c, (band * 0.92 + haze).min(0.95));
                    }
                }
                Process::Woodblock | Process::Linocut => {
                    if let Some(pr) = &prox {
                        let zone = smoothstep(0.02, 0.22, pr[i]) * (1.0 - smoothstep(0.55, 0.95, pr[i]));
                        if zone > 0.0 {
                            let g = nz.gouge.at(px, py);
                            let lo = if p.process == Process::Woodblock { 0.42 } else { 0.5 };
                            let mark = soft_step(lo, lo + 0.12, g, nz.gouge.missing_std());
                            c = union(c, p.x.chatter * zone * mark);
                        }
                    }
                }
                Process::Screenprint if c > 0.0 => c *= 1.0 - nz.pinholes.at(px, py),
                _ => {}
            }

            if c <= 0.0 {
                continue;
            }

            // Edge bead factor used both for contact (squashed rim bridges paper tooth)
            // and film thickness.
            let (nb_val, ring) = match &near {
                Some(nb) => {
                    let k = rim_k.as_ref().map_or(1.0, |rk| rk[i]);
                    (nb[i] * k, (rim_src[i] - nb[i]).max(0.0) * 2.0 * k)
                }
                None => (0.0, 0.0),
            };

            let mut reach = p.pressure + 0.12 * (p.strength - 1.0);
            let mut stamp_bias = 0.0f32;
            match p.process {
                Process::Stamp => {
                    let along = ((fx - cx_mid) * nz.rock_dir.0 + (fy - cy_mid) * nz.rock_dir.1) / c_size;
                    let hand = nz.pressure.at(fx, fy);
                    stamp_bias = (0.32 + 0.22 * p.x.rock) * hand + p.x.rock * 1.15 * along as f32;
                    reach += stamp_bias * 1.25;
                }
                Process::Letterpress => {
                    reach += 0.09 * nz.pressure.at(fx, fy) + p.x.squash * 0.22 * ring;
                }
                Process::Linocut => reach += p.x.burnish * 0.3 * nz.burnish.at(fx, fy) + 0.08 * nz.pressure.at(fx, fy),
                Process::Riso | Process::Woodblock => reach += 0.12 * nz.pressure.at(fx, fy),
                _ => {}
            }
            let mut grain_lines = 0.0;
            let mut fiber = 0.0f32;
            let mut reach_sigma = 0.0f32;
            if p.process == Process::Woodblock && p.x.wood > 0.0 {
                fiber = nz.grain_fiber.at(px, py);
                let (cw, sw) = (p.x.wood_angle.cos(), p.x.wood_angle.sin());
                let v = (py * cw - px * sw) / (0.9 * mm);
                // Uneven ring spacing: the phase drifts with a slow 1D noise across the
                // grain as well as with the warp along it.
                let drift = 1.4 * nz.grain_space.at(v * 7.0, 0.0) as f64;
                let phase = v + drift + 2.6 * nz.grain_warp.at(px, py) as f64;
                let ring_w = 0.5 + 0.5 * (TAU * phase).sin() as f32;
                let late = 0.6 + 0.4 * nz.grain_space.at(v * 7.0, 91.0);
                // Rings closer than a few pixels average out: their mean darkens the
                // film and their spread widens the contact ramp.
                let rings = wood.rings;
                grain_lines = (rings * ring_w.powi(4) + (1.0 - rings) * RING4_MEAN) * late;
                let (step_mean, step_std) = ring_step(late);
                let pressed = rings * smoothstep(0.5, 0.95, grain_lines) + (1.0 - rings) * step_mean;
                reach -= p.x.wood * (0.16 * pressed + 0.08 * fiber.max(0.0));
                let ring_sigma = 0.16 * step_std * (1.0 - rings);
                reach_sigma = p.x.wood * (ring_sigma * ring_sigma + wood.fiber * wood.fiber).sqrt();
            }

            // Contact between plate and paper surface: `valley` is how far this spot of
            // paper sits in a valley of the stock's real surface (0 on peaks and smooth stock).
            let mut valley_sigma = 0.0f32;
            let valley = if let Some(pv) = paper_valley {
                pv(dx, dy)
            } else {
                match &p.tooth {
                    Scalar::Field { field, scale } => {
                        let h = field.sample(dx, dy).clamp(0.0, 1.0);
                        (0.55 - h).max(0.0) * 1.8 * *scale as f32
                    }
                    Scalar::Const(r) if *r > 0.0 => {
                        let scale = (*r as f32) * 1.55;
                        // Tooth finer than the pixels widens the contact ramp instead.
                        let (fine, coarse) = (0.45 * nz.tooth.missing_std(), 0.55 * nz.tooth_macro_missing);
                        valley_sigma = (fine * fine + coarse * coarse).sqrt() * scale;
                        let threshold = reach - contact_half(valley_sigma + reach_sigma);
                        if scale * 1.2 <= threshold {
                            0.0
                        } else {
                            let ms = 0.55 * nz.tooth_macro.at(fx, fy);
                            if (0.55 - ms) * scale <= threshold {
                                0.0
                            } else {
                                // Unclamped: detail finer than the pixels can still open
                                // a void where the resolved surface is a peak.
                                -(ms + 0.45 * nz.tooth.at(fx, fy)) * scale
                            }
                        }
                    }
                    Scalar::Const(_) => 0.0,
                }
            };

            let sigma = (valley_sigma * valley_sigma + reach_sigma * reach_sigma).sqrt();
            let contact = if valley > reach - contact_half(sigma) {
                1.0 - soft_step(reach - 0.12, reach + 0.12, valley, sigma)
            } else {
                1.0
            };
            c *= contact;
            if c <= 0.0 {
                continue;
            }

            // Ink film thickness.
            let mut film = p.strength;
            let mut vary = 0.0;
            if p.mottle > 0.0 {
                vary += p.mottle * 0.35 * nz.mottle.at(fx, fy);
            }
            if p.streaks > 0.0 {
                vary += p.streaks * 0.45 * nz.streaks.at(fx, fy);
            }
            if p.banding > 0.0 {
                vary += p.banding * 0.3 * nz.banding.at(fx, fy);
            }
            film *= 1.0 + vary;
            if near.is_some() {
                match p.process {
                    Process::Screenprint => film *= 1.0 + p.x.ridge * 0.6 * ring,
                    _ => {
                        // Ink squeezed out to the rim leaves the middle of a solid thinner.
                        // A screened plate's dots each squash out their own ink, which
                        // nets out over the dot, so only the rim at its edges shows.
                        let thin = if screened { 0.0 } else { 0.40 * p.x.squash * nb_val };
                        film *= (1.0 + p.x.squash * 2.8 * ring) * (1.0 - thin)
                    }
                }
            }
            match p.process {
                Process::Stamp => film *= (1.0 + 0.55 * stamp_bias).clamp(0.25, 1.45),
                Process::Screenprint => film *= 1.0 - 0.1 * mesh_wave(px, py, p.x.mesh_px),
                Process::Woodblock => film *= 1.0 - p.x.wood * (0.42 * grain_lines + 0.2 * fiber),
                Process::Photocopy => {
                    if let Some(hb) = &hollow {
                        film *= 1.0 - p.x.hollow * 0.55 * smoothstep(0.7, 1.0, hb[i]);
                    }
                }
                _ => {}
            }
            film *= 1.0 - 0.3 * absorb;
            let film = film.max(0.0);

            overprint(&mut row[x * 4..x * 4 + 4], c.min(1.0) * ink_alpha, film, t_ln, ink, ln_clear);
        }
    });

    // 5. Raking light across the impression or the raised ink. The layer is in
    // linear light here, so the shading works on its values directly.
    if let Some((hf, depth)) = relief {
        let ink_film = p.process == Process::Screenprint;
        let shading = ReliefShading {
            ambient: 0.4,
            specular: if ink_film { 0.3 } else { 0.04 },
            gloss: if ink_film { 0.55 } else { 0.2 },
            shadow: 0.6,
            shadow_softness: 0.04 * doc_mm,
            occlusion: if ink_film { 0.0 } else { 0.3 },
            occlusion_radius: 2.0 * depth.abs(),
            keep_flat: true,
            linear: false,
            ..ReliefShading::default()
        };
        shade_print_relief(layer, &hf, &Light::directional(p.x.light, RAKING), &shading, depth);
    }
}

/// Elevation of the raking light that reveals impressions and ink films.
const RAKING: f64 = 0.42;

// TODO(consolidate): move narrow-band height_from_coverage and short-ray parallel relief
// shading into doodla-relief so every shallow-relief caller benefits.

/// Signed distance from a pixel center to a straight edge crossing it (positive inside),
/// matching `doodla_relief::distance::edge_offset`.
#[inline]
fn edge_offset(a: f32, nx: f32, ny: f32) -> f32 {
    let (p, q) = if nx >= ny { (nx, ny) } else { (ny, nx) };
    let lin = (a - 0.5) * p;
    if q < 1.0e-4 {
        return lin;
    }
    let c = 0.5 * (p - q);
    if lin.abs() <= c {
        return lin;
    }
    let e = 0.5 * (p + q);
    let k = 2.0 * p * q;
    if a > 0.5 { e - (k * (1.0 - a)).max(0.0).sqrt() } else { (k * a).max(0.0).sqrt() - e }
}

/// Squared distance from `(x, y)` to a seed's short tangent edge segment.
#[inline]
fn seg_dist2(x: f32, y: f32, e: &[f32; 4]) -> f32 {
    const SEGMENT: f32 = 0.6;
    let (dx, dy) = (x - e[0], y - e[1]);
    let (tx, ty) = (-e[3], e[2]);
    let along = (dx * tx + dy * ty).clamp(-SEGMENT, SEGMENT);
    let (rx, ry) = (dx - tx * along, dy - ty * along);
    rx * rx + ry * ry
}

/// Narrow-band exact `Profile::Round` height from coverage for shallow print bevels
/// (`width_px <= 6`), falling back to `doodla_relief::height_from_coverage` for wide bevels.
fn print_relief_height(cov: &[f32], w: usize, h: usize, ext: Rect, density: f64, spec: &HeightSpec) -> Field {
    let width_px = (spec.width * density) as f32;
    if width_px > 6.0 || spec.profile != Profile::Round || spec.offset != 0.0 {
        let coverage = Field::from_data(w, h, ext, cov.to_vec());
        return height_from_coverage(&coverage, spec);
    }
    let width_px = width_px.max(0.5);
    let inv_w = 1.0 / width_px;
    let depth = spec.depth as f32;
    let r = width_px.ceil() as isize + 1;
    let r_u16 = r as u16;
    let w2 = width_px * width_px;

    // 1. Identify boundary seeds with sub-pixel edge positions, and record per-row
    // horizontal distance to the nearest seed so interior/exterior pixels skip searching.
    let mut pts = vec![[f32::NAN; 4]; w * h];
    let mut hx = vec![u16::MAX; w * h];
    par::rows_mut(&mut pts, w, |y, row| {
        let at = |x: isize, y: isize| -> f32 {
            let x = x.clamp(0, w as isize - 1) as usize;
            let y = y.clamp(0, h as isize - 1) as usize;
            cov[y * w + x]
        };
        let yi = y as isize;
        for (x, out) in row.iter_mut().enumerate() {
            let a = cov[y * w + x].clamp(0.0, 1.0);
            let mut seed = a > 1.0e-3 && a < 1.0 - 1.0e-3;
            if !seed {
                let inside = a >= 0.5;
                let xi = x as isize;
                for (dx, dy) in [(1, 0), (-1, 0), (0, 1), (0, -1)] {
                    let (nx, ny) = (xi + dx, yi + dy);
                    if nx >= 0 && ny >= 0 && nx < w as isize && ny < h as isize {
                        let b = cov[ny as usize * w + nx as usize];
                        if (b >= 0.5) != inside && !(1.0e-3..=1.0 - 1.0e-3).contains(&b) {
                            seed = true;
                            break;
                        }
                    }
                }
            }
            if !seed {
                continue;
            }
            let xi = x as isize;
            let gx = (at(xi + 1, yi - 1) + 2.0 * at(xi + 1, yi) + at(xi + 1, yi + 1))
                - (at(xi - 1, yi - 1) + 2.0 * at(xi - 1, yi) + at(xi - 1, yi + 1));
            let gy = (at(xi - 1, yi + 1) + 2.0 * at(xi, yi + 1) + at(xi + 1, yi + 1))
                - (at(xi - 1, yi - 1) + 2.0 * at(xi, yi - 1) + at(xi + 1, yi - 1));
            let len = (gx * gx + gy * gy).sqrt();
            let (nx, ny) = if len > 1.0e-6 { (-gx / len, -gy / len) } else { (0.0, 0.0) };
            let off = if len > 1.0e-6 { edge_offset(a, nx.abs(), ny.abs()) } else { a - 0.5 };
            *out = [x as f32 + nx * off, y as f32 + ny * off, nx, ny];
        }
    });
    par::rows_mut(&mut hx, w, |y, row| {
        let p_row = &pts[y * w..(y + 1) * w];
        let mut d = u16::MAX - 1;
        for x in 0..w {
            if !p_row[x][0].is_nan() {
                d = 0;
            } else if d < u16::MAX - 1 {
                d += 1;
            }
            row[x] = d;
        }
        let mut d = u16::MAX - 1;
        for x in (0..w).rev() {
            if !p_row[x][0].is_nan() {
                d = 0;
            } else if d < u16::MAX - 1 {
                d += 1;
            }
            if d < row[x] {
                row[x] = d;
            }
        }
    });

    // 2. Evaluate height only inside the shape (`cov >= 0.5`); outside is 0, deep inside is `depth`.
    let mut out = Field::new(w, h, ext);
    par::rows_mut(&mut out.data, w, |y, row| {
        let yi = y as isize;
        let y0 = (yi - r).max(0) as usize;
        let y1 = (yi + r).min(h as isize - 1) as usize;
        let c_row = &cov[y * w..(y + 1) * w];
        for (x, o) in row.iter_mut().enumerate() {
            if c_row[x] < 0.5 {
                *o = 0.0;
                continue;
            }
            let xi = x as isize;
            let x0 = (xi - r).max(0) as usize;
            let x1 = (xi + r).min(w as isize - 1) as usize;
            let mut min_d2 = w2;
            let xf = x as f32;
            let yf = y as f32;
            for sy in y0..=y1 {
                if hx[sy * w + x] > r_u16 {
                    continue;
                }
                let p_row = &pts[sy * w..(sy + 1) * w];
                for p in &p_row[x0..=x1] {
                    if p[0].is_nan() {
                        continue;
                    }
                    let d2 = seg_dist2(xf, yf, p);
                    if d2 < min_d2 {
                        min_d2 = d2;
                    }
                }
            }
            *o = if min_d2 >= w2 { depth } else { depth * Profile::Round.eval(min_d2.sqrt() * inv_w) };
        }
    });
    let soft = (spec.soften * density).max(0.5) as f32;
    blur::gaussian_field(&mut out, soft, soft, Edge::Extend);
    out
}

/// Flattens paper texture under the debossed impression without blurring untouched areas.
fn crush_paper(layer: &mut Layer, hf: &Field, depth: f64, sigma: f32) {
    if sigma < 0.3 || depth == 0.0 {
        return;
    }
    let (w, h) = (layer.width, layer.height);
    let inv = (1.0 / depth) as f32;
    if sigma <= 1.25 {
        // Direct tiny Gaussian kernel evaluated only on pressed pixels (skips ~80% of sheet).
        let rad = (sigma * 2.5).ceil().min(3.0) as isize;
        let klen = (2 * rad + 1) as usize;
        let mut kern = [0.0f32; 7];
        let mut sum = 0.0f32;
        let inv2s2 = 0.5 / (sigma * sigma);
        for i in 0..klen {
            let d = (i as isize - rad) as f32;
            let v = (-d * d * inv2s2).exp();
            kern[i] = v;
            sum += v;
        }
        for v in &mut kern[..klen] {
            *v /= sum;
        }
        let src = &layer.data;
        let updates: Vec<Vec<(usize, [f32; 4])>> = par::map(h, |y| {
            let hrow = &hf.data[y * w..(y + 1) * w];
            let mut row_up = Vec::new();
            for x in 0..w {
                let k = 0.85 * (hrow[x] * inv).clamp(0.0, 1.0);
                if k <= 0.0 {
                    continue;
                }
                let mut acc = [0.0f32; 4];
                for dy in -rad..=rad {
                    let sy = (y as isize + dy).clamp(0, h as isize - 1) as usize;
                    let wy = kern[(dy + rad) as usize];
                    let srow = &src[sy * w * 4..(sy + 1) * w * 4];
                    for dx in -rad..=rad {
                        let sx = (x as isize + dx).clamp(0, w as isize - 1) as usize;
                        let wt = wy * kern[(dx + rad) as usize];
                        let p = &srow[sx * 4..sx * 4 + 4];
                        acc[0] += p[0] * wt;
                        acc[1] += p[1] * wt;
                        acc[2] += p[2] * wt;
                        acc[3] += p[3] * wt;
                    }
                }
                let idx = (y * w + x) * 4;
                let cur = &src[idx..idx + 4];
                row_up.push((
                    idx,
                    [
                        cur[0] + (acc[0] - cur[0]) * k,
                        cur[1] + (acc[1] - cur[1]) * k,
                        cur[2] + (acc[2] - cur[2]) * k,
                        cur[3] + (acc[3] - cur[3]) * k,
                    ],
                ));
            }
            row_up
        });
        for row_up in updates {
            for (idx, rgba) in row_up {
                layer.data[idx..idx + 4].copy_from_slice(&rgba);
            }
        }
        return;
    }

    // Wider blur: restrict to the padded bounding box of pressed pixels.
    let (mut x0, mut y0, mut x1, mut y1) = (w, h, 0usize, 0usize);
    for y in 0..h {
        let hrow = &hf.data[y * w..(y + 1) * w];
        for (x, &v) in hrow.iter().enumerate() {
            if v * inv > 0.0 {
                x0 = x0.min(x);
                x1 = x1.max(x + 1);
                y0 = y0.min(y);
                y1 = y1.max(y + 1);
            }
        }
    }
    if x0 >= x1 || y0 >= y1 {
        return;
    }
    let pad = (sigma * 3.0).ceil() as usize;
    let bx0 = x0.saturating_sub(pad);
    let by0 = y0.saturating_sub(pad);
    let bx1 = (x1 + pad).min(w);
    let by1 = (y1 + pad).min(h);
    let (bw, bh) = (bx1 - bx0, by1 - by0);
    let mut smooth = vec![0.0f32; bw * bh * 4];
    for y in 0..bh {
        let src_off = ((by0 + y) * w + bx0) * 4;
        smooth[y * bw * 4..(y + 1) * bw * 4].copy_from_slice(&layer.data[src_off..src_off + bw * 4]);
    }
    let at = (layer.origin.0 * layer.density + bx0 as f64, layer.origin.1 * layer.density + by0 as f64);
    blur::gaussian_planes_at::<4>(&mut smooth, bw, bh, at, sigma, sigma, Edge::Extend);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        if y < by0 || y >= by1 {
            return;
        }
        let srow = &smooth[(y - by0) * bw * 4..(y - by0 + 1) * bw * 4];
        for x in bx0..bx1 {
            let k = 0.85 * (hf.data[y * w + x] * inv).clamp(0.0, 1.0);
            if k > 0.0 {
                let s = (x - bx0) * 4;
                let d = x * 4;
                for c in 0..4 {
                    row[d + c] += (srow[s + c] - row[d + c]) * k;
                }
            }
        }
    });
}

#[inline]
fn smoothstep01(x: f32) -> f32 {
    let t = x.clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn blinn_dir(n: [f32; 3], l: [f32; 3], h_unit: [f32; 3], exp: f32, norm_exp: f32) -> f32 {
    let nl = n[0] * l[0] + n[1] * l[1] + n[2] * l[2];
    if nl <= 0.0 {
        return 0.0;
    }
    let nh = (n[0] * h_unit[0] + n[1] * h_unit[1] + n[2] * h_unit[2]).max(0.0);
    nh.powf(exp) * norm_exp * nl.min(1.0).sqrt()
}

/// Fast parallel directional relief shading for shallow print impressions and ink ridges,
/// matching `doodla_relief::shade_relief` and falling back to it when shadow reach is deep.
fn shade_print_relief(layer: &mut Layer, hf: &Field, light: &Light, s: &ReliefShading, depth: f64) {
    let density = layer.density;
    let depth_px = (depth.abs() * density) as f32;
    let (se, ce) = light.elevation.sin_cos();
    let (sa, ca) = light.angle.sin_cos();
    let l = [(ce * ca) as f32, (ce * sa) as f32, se as f32];
    let horiz = (l[0] * l[0] + l[1] * l[1]).sqrt();
    let tan_e = if horiz > 1e-4 { l[2] / horiz } else { 1e6 };
    let max_reach =
        if s.shadow > 0.0 && horiz > 1e-4 && l[2] > 0.0 { (depth_px / tan_e).ceil() as usize + 1 } else { 0 };
    if max_reach > 24 || light.position.is_some() || s.linear {
        shade_relief(layer, hf, light, s);
        return;
    }

    let (w, h) = (layer.width, layer.height);
    let k_px = (density * s.strength as f64) as f32;
    let hp: Vec<f32> = hf.data.iter().map(|&v| v * k_px).collect();
    let max_h = if depth < 0.0 { 0.0f32 } else { depth_px * s.strength };

    // Cast shadow: parallel short-ray march toward the light, skipping pixels at max height.
    let lit: Vec<f32> = if max_reach > 0 {
        let step_x = l[0] / horiz;
        let step_y = l[1] / horiz;
        let soft_px = (s.shadow_softness * density).max(0.5) as f32;
        let ramp = (soft_px * tan_e).max(0.02);
        let mut amt = Field::new(w, h, hf.extent);
        let w_max = (w - 1) as f32;
        let h_max = (h - 1) as f32;
        par::rows_mut(&mut amt.data, w, |y, row| {
            let hrow = &hp[y * w..(y + 1) * w];
            for (x, out) in row.iter_mut().enumerate() {
                let hv = hrow[x];
                if hv >= max_h - 1e-5 {
                    *out = 0.0;
                    continue;
                }
                let mut best = 0.0f32;
                let xf = x as f32;
                let yf = y as f32;
                for step in 1..=max_reach {
                    let sf = step as f32;
                    let sx = (xf + sf * step_x).clamp(0.0, w_max);
                    let sy = (yf + sf * step_y).clamp(0.0, h_max);
                    let ix = (sx as usize).min(w - 1);
                    let iy = (sy as usize).min(h - 1);
                    let ix1 = (ix + 1).min(w - 1);
                    let iy1 = (iy + 1).min(h - 1);
                    let fx = sx - ix as f32;
                    let fy = sy - iy as f32;
                    let h00 = hp[iy * w + ix];
                    let h10 = hp[iy * w + ix1];
                    let h01 = hp[iy1 * w + ix];
                    let h11 = hp[iy1 * w + ix1];
                    let hs = (h00 + (h10 - h00) * fx) * (1.0 - fy) + (h01 + (h11 - h01) * fx) * fy;
                    let d = hs - sf * tan_e - hv;
                    if d > best {
                        best = d;
                    }
                }
                *out = if best > 0.0 { smoothstep01(best / ramp) } else { 0.0 };
            }
        });
        if soft_px * 0.5 >= 0.35 {
            blur::gaussian_field(&mut amt, soft_px * 0.5, soft_px * 0.5, Edge::Extend);
        }
        let sh = s.shadow.clamp(0.0, 1.0);
        amt.data.into_iter().map(|a| 1.0 - sh * a).collect()
    } else {
        vec![1.0; w * h]
    };

    // Ambient occlusion (only when enabled, e.g. letterpress deboss).
    let open: Option<Vec<f32>> = if s.occlusion > 0.0 {
        let r = (s.occlusion_radius * density).max(1.0) as f32;
        let base = Field::from_data(w, h, hf.extent, hp.clone());
        let (b1, b2) = par::join(
            || {
                let mut b = base.clone();
                blur::gaussian_field(&mut b, r, r, Edge::Extend);
                b
            },
            || {
                let mut b = base.clone();
                blur::gaussian_field(&mut b, 3.0 * r, 3.0 * r, Edge::Extend);
                b
            },
        );
        let occ = s.occlusion.clamp(0.0, 1.0);
        let inv_r = 1.0 / r;
        let inv_3r = 1.0 / (3.0 * r);
        let mut out = vec![1.0f32; w * h];
        par::rows_mut(&mut out, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let i = y * w + x;
                let v = hp[i];
                let d = 0.6 * (b1.data[i] - v).max(0.0) * inv_r + 0.4 * (b2.data[i] - v).max(0.0) * inv_3r;
                if d > 0.0 {
                    *o = 1.0 - occ * smoothstep01(d * 2.5);
                }
            }
        });
        Some(out)
    } else {
        None
    };

    // Inline normal + Blinn-Lambert shading, skipping completely flat unshadowed pixels.
    let amb = s.ambient.clamp(0.0, 1.0);
    let dif = 1.0 - amb;
    let exp = (2.0f32).powf(1.0 + 10.0 * s.gloss.clamp(0.0, 1.0));
    let norm_exp = ((exp + 2.0) / 4.0).sqrt();
    let hx_v = l[0];
    let hy_v = l[1];
    let hz_v = l[2] + 1.0;
    let h_inv = 1.0 / (hx_v * hx_v + hy_v * hy_v + hz_v * hz_v).sqrt().max(1e-6);
    let h_unit = [hx_v * h_inv, hy_v * h_inv, hz_v * h_inv];
    let norm = if s.keep_flat { 1.0 / (amb + dif * l[2].max(0.0)).max(1e-3) } else { 1.0 };
    let spec_off = if s.keep_flat { s.specular * blinn_dir([0.0, 0.0, 1.0], l, h_unit, exp, norm_exp) } else { 0.0 };

    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let r0 = &hp[ym * w..(ym + 1) * w];
        let r1 = &hp[y * w..(y + 1) * w];
        let r2 = &hp[yp * w..(yp + 1) * w];
        for x in 0..w {
            let i = y * w + x;
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let gx = (r0[xp] + 2.0 * r1[xp] + r2[xp]) - (r0[xm] + 2.0 * r1[xm] + r2[xm]);
            let gy = (r2[xm] + 2.0 * r2[x] + r2[xp]) - (r0[xm] + 2.0 * r0[x] + r0[xp]);
            let lt = lit[i];
            let op = open.as_ref().map_or(1.0, |v| v[i]);
            if gx == 0.0 && gy == 0.0 && lt >= 1.0 - 1e-6 && op >= 1.0 - 1e-6 && s.keep_flat {
                continue;
            }
            let vx = -gx * 0.125;
            let vy = -gy * 0.125;
            let inv_len = 1.0 / (vx * vx + vy * vy + 1.0).sqrt();
            let n = [vx * inv_len, vy * inv_len, inv_len];
            let nl = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
            let spec = s.specular * blinn_dir(n, l, h_unit, exp, norm_exp) * lt - spec_off;
            let light_c = (amb * op + dif * nl * lt) * norm;
            let p = &mut row[x * 4..x * 4 + 4];
            let a = p[3];
            p[0] = (p[0] * light_c + spec * a).max(0.0);
            p[1] = (p[1] * light_c + spec * a).max(0.0);
            p[2] = (p[2] * light_c + spec * a).max(0.0);
        }
    });
}

/// Line art: soften the edge a little, wobble the threshold for processes with
/// ragged edges, and threshold at half coverage with a one-pixel antialiased edge
/// taken from the local gradient.
#[allow(clippy::too_many_arguments)]
fn solid(tone: &[f32], cov: &mut [f32], w: usize, h: usize, p: &Plate, xf: &Xform, nz: &Noises, o: (f64, f64)) {
    let e = edge_style(p.process);
    let sigma = e.soften_mm * p.mm;
    let soft;
    let t: &[f32] = if sigma > 0.35 {
        soft = blurred(tone, w, h, o, sigma);
        &soft
    } else {
        tone
    };
    let jitter = e.jitter;
    let is_screen = p.process == Process::Screenprint;
    let max_wob = jitter + if is_screen { 0.12 } else { 0.0 };
    // Edge wobble finer than the pixels widens the ramp (a ramp of width `g` spreads
    // like a variance of `g^2 / 12`), so a ragged edge keeps its mean coverage.
    let unresolved = jitter * nz.jitter.missing_std();
    let wide = 12.0 * unresolved * unresolved;
    par::rows_mut(cov, w, |y, row| {
        let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for (x, c) in row.iter_mut().enumerate() {
            let v = t[y * w + x];
            if v <= 0.0 {
                *c = 0.0;
                continue;
            }
            let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let gx = (t[y * w + x1] - t[y * w + x0]) * 0.5;
            let gy = (t[y1 * w + x] - t[y0 * w + x]) * 0.5;
            let g = (gx * gx + gy * gy + wide).sqrt().max(0.02);
            if v >= 0.5 + max_wob + 0.5 * g {
                *c = 1.0;
                continue;
            }
            if v <= 0.5 - max_wob - 0.5 * g {
                *c = 0.0;
                continue;
            }
            let mut thr = 0.5;
            if jitter > 0.0 || is_screen {
                let (px, py) = xf.to_plate(x as f64 + 0.5 + o.0, y as f64 + 0.5 + o.1);
                if jitter > 0.0 {
                    thr += jitter * nz.jitter.at(px, py);
                }
                if is_screen {
                    thr += 0.12 * mesh_wave(px, py, p.x.mesh_px);
                }
            }
            *c = (0.5 + (v - thr) / g).clamp(0.0, 1.0);
        }
    });
}

/// Lays ink at coverage `c` and film `film` over one premultiplied linear pixel.
///
/// The covered fraction `c` of the pixel gets the ink film; the rest keeps its stock.
/// Inside the film, a part `hide` of the ink is opaque and shows its own color, and
/// the rest is a filter with transmittance `T^film` over whatever is under it. On
/// clear stock that filter is the ink color with the alpha it needs to look the same
/// over white: `1 - min(T^film)`. `ln_clear` is `ln(1 - opacity)`, so the hiding
/// power at film 1 is the ink's opacity and thicker films hide more, never past 1.
#[inline]
fn overprint(px: &mut [f32], c: f32, film: f32, t_ln: [f32; 3], ink: [f32; 3], ln_clear: f32) {
    if c <= 0.0 || film <= 0.0 {
        return;
    }
    let a = px[3];
    let tf = t_ln.map(|l| (film * l).exp());
    let t_min = tf[0].min(tf[1]).min(tf[2]);
    let hide = if ln_clear < 0.0 { 1.0 - (film * ln_clear).exp() } else { 0.0 };
    for ch in 0..3 {
        let filtered = px[ch] * tf[ch] + (1.0 - a) * (tf[ch] - t_min);
        let inked = hide * ink[ch] + (1.0 - hide) * filtered;
        px[ch] += c * (inked - px[ch]);
    }
    let inked_a = hide + (1.0 - hide) * (a + (1.0 - a) * (1.0 - t_min));
    px[3] = a + c * (inked_a - a);
}

#[cfg(test)]
mod tests {
    use super::*;

    fn plate(process: Process, ink: Color) -> Plate {
        Plate {
            process,
            ink,
            screen: ScreenKind::Solid,
            tones_screen: None,
            dot: Dot::Round,
            cell_px: 8.0,
            angle: 0.7,
            grain_px: 2.0,
            shift: (0.0, 0.0),
            rotate: 0.0,
            gain: 0.0,
            prepress_gain: 0.0,
            mottle: 0.0,
            streaks: 0.0,
            banding: 0.0,
            pressure: 1.0,
            paper_tooth: None,
            paper_height: None,
            tooth: Scalar::Const(0.0),
            absorbency: Scalar::Const(0.0),
            opacity: 0.0,
            strength: 1.0,
            paper_seed: 1,
            plate_seed: 2,
            mm: 4.0,
            canvas: Rect::new(0.0, 0.0, 8.0, 8.0),
            x: Extras::default(),
        }
    }

    fn full(w: usize, h: usize) -> Field {
        Field::from_data(w, h, Rect::new(0.0, 0.0, w as f64, h as f64), vec![1.0; w * h])
    }

    #[test]
    fn translucent_inks_overprint_subtractively() {
        let mut l = Layer::filled(8, 8, 1.0, Color::WHITE);
        let art = full(8, 8);
        let yellow = Color::rgb(1.0, 0.9, 0.1);
        let cyan = Color::rgb(0.1, 0.7, 0.95);
        print(&mut l, &[(plate(Process::Clean, yellow), &art), (plate(Process::Clean, cyan), &art)], None, None);
        let px = l.pixel(4, 4);
        // Yellow over cyan is green: red absorbed by cyan, blue by yellow.
        assert!(px[1] > px[0] + 0.3 && px[1] > px[2] + 0.3, "{px:?}");
        let expect = |a: f32, b: f32| doodla_core::color::linear_to_srgb(srgb_to_linear(a) * srgb_to_linear(b));
        assert!((px[1] - expect(0.9, 0.7)).abs() < 0.01);
    }

    #[test]
    fn opaque_ink_covers_only_its_share_and_film_stays_in_range() {
        // Half a pixel of opaque black on white is half white, half black in light.
        let mut px = [1.0f32, 1.0, 1.0, 1.0];
        overprint(&mut px, 0.5, 1.0, [0.0f32.max(1e-5).ln(); 3], [0.0; 3], (1.0f32 - 0.999).ln());
        assert!((px[0] - 0.5).abs() < 1e-3, "{px:?}");
        // No film deposits nothing, even on clear stock.
        let mut clear = [0.0f32; 4];
        overprint(&mut clear, 0.5, 0.0, [0.0; 3], [1.0; 3], (1.0f32 - 0.999).ln());
        assert_eq!(clear, [0.0; 4]);
        // A thick opaque white film on black never goes past white.
        let mut black = [0.0f32, 0.0, 0.0, 1.0];
        overprint(&mut black, 1.0, 3.0, [0.0; 3], [1.0; 3], (1.0f32 - 0.999).ln());
        assert!(black.iter().all(|&v| v <= 1.0 + 1e-6), "{black:?}");
    }

    #[test]
    fn opaque_ink_covers() {
        let mut l = Layer::filled(4, 4, 1.0, Color::BLACK);
        let mut p = plate(Process::Screenprint, Color::WHITE);
        p.opacity = 1.0;
        print(&mut l, &[(p, &full(4, 4))], None, None);
        assert!(l.pixel(1, 1)[0] > 0.9);
    }

    #[test]
    fn prints_onto_transparent_stock() {
        let mut l = Layer::new(4, 4, 1.0);
        let red = Color::rgb(0.9, 0.1, 0.1);
        print(&mut l, &[(plate(Process::Clean, red), &full(4, 4))], None, None);
        let px = l.pixel(1, 1);
        // The ink absorbs nearly all green and blue, so it is nearly opaque on clear stock.
        assert!((px[3] - 1.0).abs() < 0.02 && (px[0] / px[3] - 0.9).abs() < 0.01 && px[1] < 0.15, "{px:?}");
    }

    #[test]
    fn registration_moves_the_art() {
        let w = 32;
        let mut data = vec![0.0; w * w];
        for y in 10..20 {
            for x in 10..20 {
                data[y * w + x] = 1.0;
            }
        }
        let art = Field::from_data(w, w, Rect::new(0.0, 0.0, w as f64, w as f64), data);
        let mut l = Layer::filled(w, w, 1.0, Color::WHITE);
        let mut p = plate(Process::Clean, Color::BLACK);
        p.shift = (5.0, 0.0);
        print(&mut l, &[(p, &art)], None, None);
        assert!(l.pixel(12, 15)[0] > 0.9, "left edge should now be paper");
        assert!(l.pixel(22, 15)[0] < 0.1, "ink moved right");
    }
}
