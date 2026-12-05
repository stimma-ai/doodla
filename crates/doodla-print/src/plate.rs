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
use crate::texture::{Coarse, Fbm, Specks, smoothstep};
use doodla_core::blur::{self, Edge};
use doodla_core::color::{linear_to_srgb, srgb_to_linear, to_linear_premul, to_srgb_premul};
use doodla_core::op::Scalar;
use doodla_core::rng::{hash1, unit_f64};
use doodla_core::{Color, Field, Layer, par};
use doodla_relief::{HeightSpec, Light, Profile, ReliefShading, height_from_coverage, shade_relief};
use std::f64::consts::{FRAC_PI_2, TAU};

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
    /// Screen kind.
    pub screen: ScreenKind,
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
    /// Paper roughness (number) or surface height (field, 0..1).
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
        Process::Newsprint => e(0.05, 0.08, 0.15),
        Process::Photocopy => e(0.05, 0.16, 0.1),
        Process::Stamp => e(0.06, 0.2, 0.22),
        Process::Woodblock => e(0.05, 0.24, 0.35),
        Process::Linocut => e(0.035, 0.14, 0.25),
    }
}

#[inline]
fn sample_art(art: &Field, x: f64, y: f64) -> f32 {
    let e = art.extent;
    if x < e.x || y < e.y || x > e.x + e.w || y > e.y + e.h {
        return 0.0;
    }
    art.sample(x, y).clamp(0.0, 1.0)
}

fn blurred(src: &[f32], w: usize, h: usize, sigma: f64) -> Vec<f32> {
    let mut out = src.to_vec();
    blur::gaussian_planes::<1>(&mut out, w, h, sigma as f32, sigma as f32, Edge::Extend);
    out
}

/// Lays `plates` (each with its coverage art) onto `layer` in order. `back` is the
/// art of the reverse side for show-through; without it the plates' own art is used,
/// mirrored, as a stand-in.
pub fn print(layer: &mut Layer, plates: &[(Plate, &Field)], back: Option<&Field>) {
    if plates.is_empty() {
        return;
    }
    to_linear_premul(&mut layer.data);
    let first = &plates[0].0;
    if first.x.show_through > 0.0 {
        show_through(layer, plates, back);
    }
    for (plate, art) in plates {
        lay(layer, plate, art);
    }
    to_srgb_premul(&mut layer.data);
}

/// Darkens the stock where ink on the reverse side shows through it.
fn show_through(layer: &mut Layer, plates: &[(Plate, &Field)], back: Option<&Field>) {
    let (w, h) = (layer.width, layer.height);
    let (density, origin) = (layer.density, layer.origin);
    let p0 = &plates[0].0;
    let amount = p0.x.show_through;
    let mut absorb = [0.0f32; 3];
    let mut ghost = vec![0.0f32; w * h];
    for (plate, art) in plates {
        let a = [plate.ink.r, plate.ink.g, plate.ink.b].map(|v| 1.0 - srgb_to_linear(v));
        let src: &Field = back.unwrap_or(art);
        let mirror = back.is_none();
        par::rows_mut(&mut ghost, w, |y, row| {
            for (x, g) in row.iter_mut().enumerate() {
                let fx = if mirror { w as f64 - x as f64 - 0.5 } else { x as f64 + 0.5 };
                let v = sample_art(src, origin.0 + fx / density, origin.1 + (y as f64 + 0.5) / density);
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
    let ghost = blurred(&ghost, w, h, 0.3 * p0.mm);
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
        Self {
            tooth: Fbm::new(p.paper_seed ^ 0x7007, (0.16 * mm).max(1.2), 4.0).gain(0.55),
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
                matches!(p.process, Process::Stamp | Process::Riso | Process::Woodblock),
                &Fbm::new(s ^ 0x9e55, 5.0 * mm, 3.0),
                5.0 * mm,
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

    // 1. Tone on the plate, moved by registration, through the tone curve.
    let screened = matches!(p.screen, ScreenKind::Halftone | ScreenKind::Lines | ScreenKind::Stochastic);
    let contrast = p.x.contrast;
    let gain = if screened { p.gain } else { 0.0 };
    let prepress = if screened { p.prepress_gain } else { 0.0 };
    let mut tone = vec![0.0f32; n];
    par::rows_mut(&mut tone, w, |y, row| {
        for (x, t) in row.iter_mut().enumerate() {
            let (px, py) = xf.to_plate(x as f64 + 0.5 + ox, y as f64 + 0.5 + oy);
            let (dx, dy) = doc(px, py);
            let mut v = sample_art(art, dx, dy);
            if p.process == Process::Photocopy && contrast > 0.0 {
                // The curve acts on perceived darkness, not linear coverage, so the
                // midtones of a photograph stay mid.
                let half = 0.5 * (1.0 - contrast) + 0.03;
                let tp = 1.0 - linear_to_srgb(1.0 - v);
                v = 1.0 - srgb_to_linear(1.0 - smoothstep(0.5 - half, 0.5 + half, tp));
            }
            if gain != 0.0 || prepress != 0.0 {
                v = gain_curve(thin(v, prepress), gain);
            }
            *t = v;
        }
    });

    // 2. Screening. Where the tone jumps across about a cell (the edge of type or a
    // solid shape) the art is line work, which a platemaker images solid, so the
    // screen gives way to the antialiased edge instead of breaking it into dots.
    let mut cov = vec![0.0f32; n];
    let screen_at = |x: usize, y: usize, scale: f64, s: &dyn Fn(f32, f32, f32) -> f32| {
        let t = tone[y * w + x];
        let (px, py) = xf.to_plate(x as f64 + 0.5 + ox, y as f64 + 0.5 + oy);
        let c = s(px as f32, py as f32, t);
        let (x0, x1) = (x.saturating_sub(1), (x + 1).min(w - 1));
        let (y0, y1) = (y.saturating_sub(1), (y + 1).min(h - 1));
        let gx = tone[y * w + x1] - tone[y * w + x0];
        let gy = tone[y1 * w + x] - tone[y0 * w + x];
        let edge = smoothstep(0.5, 1.0, 0.5 * (gx * gx + gy * gy).sqrt() * scale as f32);
        c + (t - c) * edge
    };
    match p.screen {
        ScreenKind::Solid => solid(&tone, &mut cov, w, h, p, &xf, &nz, (ox, oy)),
        ScreenKind::Halftone | ScreenKind::Lines => {
            let dot = if p.screen == ScreenKind::Lines { Dot::Line } else { p.dot };
            let am = Am::new(dot, p.cell_px, p.angle);
            let f = |x: f32, y: f32, t: f32| am.coverage(x, y, t);
            par::rows_mut(&mut cov, w, |y, row| {
                for (x, c) in row.iter_mut().enumerate() {
                    *c = screen_at(x, y, p.cell_px, &f);
                }
            });
        }
        ScreenKind::Stochastic => {
            let fm = Fm::new(p.grain_px, p.plate_seed);
            let f = |x: f32, y: f32, t: f32| fm.coverage(x, y, t);
            par::rows_mut(&mut cov, w, |y, row| {
                for (x, c) in row.iter_mut().enumerate() {
                    *c = screen_at(x, y, 3.0 * p.grain_px, &f);
                }
            });
        }
        ScreenKind::Continuous => cov.copy_from_slice(&tone),
    }
    drop(tone);

    // 3. Neighborhood buffers some processes read.
    let ring_sigma = match p.process {
        Process::Letterpress => 0.12,
        Process::Stamp => 0.16,
        Process::Screenprint => 0.07,
        _ => 0.0,
    } * mm;
    let near = (ring_sigma > 0.3).then(|| blurred(&cov, w, h, ring_sigma));
    let prox = (p.x.chatter > 0.0 && matches!(p.process, Process::Woodblock | Process::Linocut))
        .then(|| blurred(&cov, w, h, 1.6 * mm));
    let hollow = (p.process == Process::Photocopy && p.x.hollow > 0.0).then(|| blurred(&cov, w, h, 1.4 * mm));
    let (_, max_abs) = p.absorbency.bounds();
    let feather_sigma = 0.09 * mm * max_abs.clamp(0.0, 1.0);
    let feather = (feather_sigma > 0.25).then(|| blurred(&cov, w, h, feather_sigma));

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
    let relief = relief_spec.map(|spec| {
        let coverage = Field::from_data(w, h, layer.extent(), cov.clone());
        (height_from_coverage(&coverage, &spec), spec.depth)
    });

    // The impression crushes the paper flat, so the stock's own texture fades where
    // the plate pressed it.
    if let (Process::Letterpress, Some((hf, depth))) = (p.process, &relief) {
        let mut smooth = layer.data.clone();
        let sigma = (0.1 * mm) as f32;
        blur::gaussian_planes::<4>(&mut smooth, w, h, sigma, sigma, Edge::Extend);
        let inv = (1.0 / depth) as f32;
        par::rows_mut(&mut layer.data, w * 4, |y, row| {
            for x in 0..w {
                let k = 0.85 * (hf.data[y * w + x] * inv).clamp(0.0, 1.0);
                if k > 0.0 {
                    for c in 0..4 {
                        let i = x * 4 + c;
                        row[i] += (smooth[y * w * 4 + i] - row[i]) * k;
                    }
                }
            }
        });
    }

    // 4. Contact, film and overprint.
    let ink = [p.ink.r, p.ink.g, p.ink.b].map(srgb_to_linear);
    let t_ln = ink.map(|v| v.clamp(0.004, 1.0).ln());
    let valleys = match &p.tooth {
        Scalar::Field { field, .. } => Some(fine_valleys(field, w, h, density, (ox, oy), 0.15 * mm)),
        Scalar::Const(_) => None,
    };
    let rough = match &p.tooth {
        Scalar::Const(r) => *r as f32,
        Scalar::Field { scale, .. } => 0.6 * *scale as f32,
    };
    let (wf, hf) = (w as f64, h as f64);
    let size = wf.max(hf);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let ly = y as f64 + 0.5;
        let fy = ly + oy;
        for x in 0..w {
            let i = y * w + x;
            let lx = x as f64 + 0.5;
            let fx = lx + ox;
            let (px, py) = xf.to_plate(fx, fy);
            let mut c = cov[i];

            // Process additions to coverage.
            match p.process {
                Process::Photocopy => {
                    c = c.max(nz.specks.at(fx, fy) * 0.95);
                    if p.x.burn_px > 0.0 {
                        let d = lx.min(ly).min(wf - lx).min(hf - ly);
                        let u = 0.5 + 0.5 * nz.burn.at(fx, fy) as f64;
                        let edge = p.x.burn_px * (0.12 + 0.55 * u);
                        let band = 1.0 - smoothstep((edge * 0.55) as f32, edge as f32, d as f32);
                        let haze = 0.18 * (-d / p.x.burn_px).exp() as f32;
                        c = c.max((band * 0.92 + haze).min(0.95));
                    }
                }
                Process::Woodblock | Process::Linocut => {
                    if let Some(pr) = &prox {
                        let zone = smoothstep(0.02, 0.22, pr[i]) * (1.0 - smoothstep(0.55, 0.95, pr[i]));
                        if zone > 0.0 {
                            let g = nz.gouge.at(px, py);
                            let lo = if p.process == Process::Woodblock { 0.42 } else { 0.5 };
                            let mark = smoothstep(lo, lo + 0.12, g);
                            c = c.max(p.x.chatter * zone * mark);
                        }
                    }
                }
                Process::Screenprint => c *= 1.0 - nz.pinholes.at(px, py),
                _ => {}
            }

            let (dx, dy) = doc(fx, fy);
            let absorb = p.absorbency.at(dx, dy).clamp(0.0, 1.0) as f32;
            // Absorbent stock wicks ink sideways: edges soften, but the ink is only
            // moved, so a tint keeps its tone at every density.
            if let Some(fe) = &feather {
                c += (fe[i] - c) * absorb;
            }
            if c <= 0.0 {
                continue;
            }

            // Contact between plate and paper surface: `low` is how far this spot of
            // paper sits below the mean surface (0 at or above it).
            let low = match &valleys {
                Some(v) => v[i],
                None if rough > 0.0 => (-nz.tooth.at(fx, fy)).max(0.0),
                None => 0.0,
            };
            let mut reach = p.pressure + 0.12 * (p.strength - 1.0);
            match p.process {
                Process::Stamp => {
                    let along = ((lx - wf * 0.5) * nz.rock_dir.0 + (ly - hf * 0.5) * nz.rock_dir.1) / size;
                    reach += 0.3 * nz.pressure.at(fx, fy) + p.x.rock * 1.1 * along as f32;
                }
                Process::Linocut => reach += p.x.burnish * 0.3 * nz.burnish.at(fx, fy),
                Process::Riso | Process::Woodblock => reach += 0.1 * nz.pressure.at(fx, fy),
                _ => {}
            }
            let mut grain_lines = 0.0;
            if p.process == Process::Woodblock && p.x.wood > 0.0 {
                let (cw, sw) = (p.x.wood_angle.cos(), p.x.wood_angle.sin());
                let v = (py * cw - px * sw) / (0.9 * mm);
                // Uneven ring spacing: the phase drifts with a slow 1D noise across the
                // grain as well as with the warp along it.
                let drift = 1.4 * nz.grain_space.at(v * 7.0, 0.0) as f64;
                let phase = v + drift + 2.6 * nz.grain_warp.at(px, py) as f64;
                let ring = 0.5 + 0.5 * (TAU * phase).sin() as f32;
                let late = 0.6 + 0.4 * nz.grain_space.at(v * 7.0, 91.0);
                grain_lines = ring.powi(4) * late;
                reach -=
                    p.x.wood * (0.16 * smoothstep(0.5, 0.95, grain_lines) + 0.08 * nz.grain_fiber.at(px, py).max(0.0));
            }
            let valley = low * rough * 1.8;
            let contact = 1.0 - smoothstep(reach - 0.08, reach + 0.08, valley);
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
            if let Some(nb) = &near {
                let ring = (cov[i] - nb[i]).max(0.0) * 2.0;
                match p.process {
                    Process::Screenprint => film *= 1.0 + p.x.ridge * 0.6 * ring,
                    _ => film *= (1.0 + p.x.squash * 2.2 * ring) * (1.0 - 0.32 * p.x.squash * nb[i]),
                }
            }
            match p.process {
                Process::Screenprint => film *= 1.0 - 0.1 * mesh_wave(px, py, p.x.mesh_px),
                Process::Woodblock => film *= 1.0 - p.x.wood * (0.42 * grain_lines + 0.2 * nz.grain_fiber.at(px, py)),
                Process::Photocopy => {
                    if let Some(hb) = &hollow {
                        film *= 1.0 - p.x.hollow * 0.55 * smoothstep(0.7, 1.0, hb[i]);
                    }
                }
                _ => {}
            }
            film *= 1.0 - 0.3 * absorb;
            let film = film.max(0.0);

            overprint(&mut row[x * 4..x * 4 + 4], c.min(1.0), film, t_ln, ink, p.opacity);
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
        shade_relief(layer, &hf, &Light::directional(p.x.light, RAKING), &shading);
    }
}

/// Elevation of the raking light that reveals impressions and ink films.
const RAKING: f64 = 0.42;

/// How far each pixel of a surface height field sits below its surroundings, in
/// roughly the units of the tooth noise (0 at or above the local mean). A plate
/// follows the long waves of a sheet and misses only its fine valleys, so the height
/// is compared with its own blur over `sigma` pixels and scaled by its spread.
fn fine_valleys(height: &Field, w: usize, h: usize, density: f64, o: (f64, f64), sigma: f64) -> Vec<f32> {
    let mut s = vec![0.0f32; w * h];
    par::rows_mut(&mut s, w, |y, row| {
        let dy = (y as f64 + 0.5 + o.1) / density;
        for (x, v) in row.iter_mut().enumerate() {
            *v = height.sample((x as f64 + 0.5 + o.0) / density, dy);
        }
    });
    let mean = blurred(&s, w, h, sigma.max(0.5));
    let mut sq = 0.0f64;
    for (v, m) in s.iter_mut().zip(&mean) {
        *v -= m;
        sq += (*v as f64) * (*v as f64);
    }
    let rms = ((sq / (w * h).max(1) as f64).sqrt() as f32).max(1e-6);
    let k = 0.27 / rms;
    for v in &mut s {
        *v = (-*v * k).max(0.0);
    }
    s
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
        soft = blurred(tone, w, h, sigma);
        &soft
    } else {
        tone
    };
    let jitter = e.jitter;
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
            let g = (gx * gx + gy * gy).sqrt().max(0.02);
            let mut thr = 0.5;
            if jitter > 0.0 || p.process == Process::Screenprint {
                let (px, py) = xf.to_plate(x as f64 + 0.5 + o.0, y as f64 + 0.5 + o.1);
                if jitter > 0.0 {
                    thr += jitter * nz.jitter.at(px, py);
                }
                if p.process == Process::Screenprint {
                    thr += 0.12 * mesh_wave(px, py, p.x.mesh_px);
                }
            }
            *c = (0.5 + (v - thr) / g).clamp(0.0, 1.0);
        }
    });
}

/// Lays ink at coverage `c` and film `film` over one premultiplied linear pixel.
#[inline]
fn overprint(px: &mut [f32], c: f32, film: f32, t_ln: [f32; 3], ink: [f32; 3], opacity: f32) {
    let a = px[3];
    let na = a + (1.0 - a) * c;
    let o = if opacity > 0.0 { c * opacity * (1.0 - (-2.5 * film).exp()) / (1.0 - (-2.5f32).exp()) } else { 0.0 };
    for ch in 0..3 {
        let tf = (film * t_ln[ch]).exp();
        let v = px[ch] * (1.0 - c + c * tf) + (1.0 - a) * c * tf;
        px[ch] = v + (ink[ch] * na - v) * o;
    }
    px[3] = na;
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Rect;

    fn plate(process: Process, ink: Color) -> Plate {
        Plate {
            process,
            ink,
            screen: ScreenKind::Solid,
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
            tooth: Scalar::Const(0.0),
            absorbency: Scalar::Const(0.0),
            opacity: 0.0,
            strength: 1.0,
            paper_seed: 1,
            plate_seed: 2,
            mm: 4.0,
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
        print(&mut l, &[(plate(Process::Clean, yellow), &art), (plate(Process::Clean, cyan), &art)], None);
        let px = l.pixel(4, 4);
        // Yellow over cyan is green: red absorbed by cyan, blue by yellow.
        assert!(px[1] > px[0] + 0.3 && px[1] > px[2] + 0.3, "{px:?}");
        let expect = |a: f32, b: f32| doodla_core::color::linear_to_srgb(srgb_to_linear(a) * srgb_to_linear(b));
        assert!((px[1] - expect(0.9, 0.7)).abs() < 0.01);
    }

    #[test]
    fn opaque_ink_covers() {
        let mut l = Layer::filled(4, 4, 1.0, Color::BLACK);
        let mut p = plate(Process::Screenprint, Color::WHITE);
        p.opacity = 1.0;
        print(&mut l, &[(p, &full(4, 4))], None);
        assert!(l.pixel(1, 1)[0] > 0.9);
    }

    #[test]
    fn prints_onto_transparent_stock() {
        let mut l = Layer::new(4, 4, 1.0);
        let red = Color::rgb(0.9, 0.1, 0.1);
        print(&mut l, &[(plate(Process::Clean, red), &full(4, 4))], None);
        let px = l.pixel(1, 1);
        assert!((px[3] - 1.0).abs() < 1e-5 && (px[0] - 0.9).abs() < 0.01 && px[1] < 0.15, "{px:?}");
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
        print(&mut l, &[(p, &art)], None);
        assert!(l.pixel(12, 15)[0] > 0.9, "left edge should now be paper");
        assert!(l.pixel(22, 15)[0] < 0.1, "ink moved right");
    }
}
