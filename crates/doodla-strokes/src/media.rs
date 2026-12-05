//! The media: how each tool's tip is shaped and how it lays pigment down.
//!
//! Every medium is described by physical quantities (ink load, flex, bristle count,
//! softness, wetness) and shades a pixel from its stroke coordinates: the distance to
//! the mark's edge, arc length `s`, across-coordinate `v`, the pressure and speed at
//! that point, and the paper's height there.

use crate::composite::Comp;
use crate::path::Sample;
use crate::raster::Tip;
use doodla_core::Color;
use doodla_core::noise::Noise;
use doodla_core::rng::{hash2, unit_f32};

/// Shape of a pen's nib.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Nib {
    /// Flexible pointed dip pen: width swells with pressure.
    Pointed,
    /// Broad calligraphy edge held at a fixed angle.
    Broad,
    /// Brush pen: a fine felt or fiber brush tip.
    Brush,
    /// Technical pen or fineliner: one even width.
    Fine,
}

impl Nib {
    /// Names used by ops.
    pub const NAMES: [&'static str; 4] = ["pointed", "broad", "brush", "fine"];

    /// Looks up a nib by name.
    pub fn from_name(s: &str) -> Nib {
        match s {
            "broad" => Nib::Broad,
            "brush" => Nib::Brush,
            "fine" => Nib::Fine,
            _ => Nib::Pointed,
        }
    }
}

/// Which dry medium.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Dry {
    /// Graphite pencil.
    Pencil,
    /// Vine or compressed charcoal.
    Charcoal,
    /// Chalk or soft pastel.
    Pastel,
    /// Wax crayon.
    Crayon,
}

/// A medium and its physical parameters.
#[derive(Clone, Copy, Debug)]
pub enum Kind {
    /// Ink from a nib.
    Pen {
        /// Nib shape.
        nib: Nib,
        /// How much the width follows pressure, 0..1.
        flex: f32,
        /// Ink on the nib, 0 (dry, skipping) to 1 (full).
        load: f32,
        /// Ink pooling at stops and edges, 0..1.
        pool: f32,
        /// Broad-edge angle in layer pixels (y down), radians.
        angle: f32,
    },
    /// A loaded bristle brush.
    Brush {
        /// Opaque gouache instead of transparent ink.
        gouache: bool,
        /// Number of bristles across the brush.
        bristles: f32,
        /// Paint in the brush, 0..1.
        load: f32,
        /// Water in the paint, 0..1.
        water: f32,
    },
    /// Pigment abraded against the paper's tooth.
    Dry {
        /// Which medium.
        kind: Dry,
        /// 0 hard to 1 soft.
        softness: f32,
        /// Loose particles scattered around the stroke, 0..1.
        dust: f32,
    },
    /// Dye through a felt tip.
    Marker {
        /// Flat chisel tip instead of a round bullet.
        chisel: bool,
        /// Chisel angle in layer pixels (y down), radians.
        angle: f32,
        /// Ink in the marker, 0 (running dry) to 1.
        load: f32,
        /// Highlighter ink: lighter and flatter.
        highlighter: bool,
    },
    /// Atomized paint.
    Airbrush {
        /// Paint per pass, 0..1.
        flow: f32,
        /// 0 smooth airbrush to 1 coarse spatter.
        spray: f32,
    },
    /// Transparent watercolor (handled by the wet pipeline).
    Watercolor {
        /// Pigment strength, 0..1.
        pigment: f32,
        /// Water in the brush, 0..1.
        water: f32,
        /// Pigment settling into the paper's valleys, 0..1.
        granulation: f32,
        /// Darkening of the drying edge, 0..1.
        edge: f32,
        /// Painted into wet paper: soft, bleeding edges.
        wet: bool,
    },
    /// An eraser.
    Erase {
        /// How much pigment one pass lifts, 0..1.
        strength: f32,
        /// What erasing reveals; transparency when `None`.
        ground: Option<Color>,
    },
}

/// A medium ready to draw with.
#[derive(Clone, Copy, Debug)]
pub struct Medium {
    /// What it is.
    pub kind: Kind,
    /// Pigment color.
    pub color: Color,
    /// Mark width at full pressure, pixels.
    pub size_px: f32,
    /// How readily the paper drinks liquid, 0..1.
    pub absorb: f32,
    /// Pixels per inch, for physical texture scales.
    pub ppi: f32,
}

/// Everything a medium needs to shade one pixel.
#[derive(Clone, Copy, Debug)]
pub struct Px {
    /// Pixel center in absolute document-pixel coordinates (layer origin included).
    pub gx: f32,
    /// Pixel center in absolute document-pixel coordinates.
    pub gy: f32,
    /// Signed distance to the mark edge, pixels.
    pub sd: f32,
    /// Across-coordinate, -1..1 edge to edge.
    pub v: f32,
    /// Attributes at this point of the stroke (`s` is the arc length).
    pub a: Sample,
    /// Stroke length, pixels.
    pub len: f32,
    /// Paper height 0..1.
    pub h: f32,
    /// Extra threshold softness from unresolved paper grain.
    pub soft: f32,
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

#[inline]
fn cov(sd: f32) -> f32 {
    (0.5 - sd).clamp(0.0, 1.0)
}

/// A round particle in a grid of `cell_in`-inch cells at a point given in inches:
/// the cell's hash, the particle's coverage of this pixel, and how resolved particles
/// are at this density (0 when a cell is under a pixel; callers then use the mean).
#[inline]
fn speck(seed: u64, ix: f32, iy: f32, cell_in: f32, ppi: f32) -> (u64, f32, f32) {
    let (u, v) = (ix / cell_in, iy / cell_in);
    let (cx, cy) = (u.floor(), v.floor());
    let hsh = hash2(seed, cx as i64, cy as i64);
    let rad = 0.18 + 0.27 * unit_f32(hsh.rotate_left(9));
    let ox = 0.5 + (unit_f32(hsh.rotate_left(21)) - 0.5) * (1.0 - 2.0 * rad);
    let oy = 0.5 + (unit_f32(hsh.rotate_left(43)) - 0.5) * (1.0 - 2.0 * rad);
    let cell_px = cell_in * ppi;
    let dd = ((u - cx - ox).powi(2) + (v - cy - oy).powi(2)).sqrt();
    let dot = ((rad - dd) * cell_px + 0.5).clamp(0.0, 1.0);
    (hsh, dot, smoothstep(0.7, 2.0, cell_px))
}

/// Noise in physical units: `x`, `y` in inches, `cell` in inches.
#[inline]
fn nz(n: &Noise, x: f32, y: f32, cell: f32) -> f32 {
    n.gradient2((x / cell) as f64, (y / cell) as f64)
}

impl Medium {
    /// The tip shape.
    pub fn tip(&self) -> Tip {
        let thin_px = (self.size_px * 0.05).max(0.45);
        match self.kind {
            Kind::Pen { nib: Nib::Broad, angle, .. } => Tip::Flat { angle, thin: thin_px },
            Kind::Marker { chisel: true, angle, .. } => Tip::Flat { angle, thin: (self.size_px * 0.1).max(0.5) },
            _ => Tip::Round,
        }
    }

    /// How far outside the mark (pixels) the medium still deposits or needs data.
    pub fn pad(&self) -> f32 {
        let r = self.size_px * 0.5;
        match self.kind {
            Kind::Pen { .. } => 1.0 + self.absorb * (0.006 * self.ppi + 1.0),
            Kind::Brush { .. } => 1.0 + r * 0.15,
            Kind::Dry { kind, dust, .. } => match kind {
                Dry::Charcoal | Dry::Pastel => 1.0 + r * (0.3 + 0.9 * dust) + 0.02 * self.ppi * dust,
                _ => 1.0 + r * 0.1,
            },
            Kind::Marker { .. } => 1.5 + self.absorb * 2.0,
            Kind::Airbrush { .. } => r * 1.3 + 1.0,
            Kind::Watercolor { .. } => 1.0 + r * 0.35 + 0.006 * self.ppi,
            Kind::Erase { .. } => 1.0,
        }
    }

    /// How the deposit combines with the layer.
    pub fn comp(&self) -> Comp {
        match self.kind {
            Kind::Brush { gouache: true, .. } | Kind::Airbrush { .. } => Comp::Body(self.color),
            Kind::Dry { kind: Dry::Pastel | Dry::Crayon, .. } => Comp::Body(self.color),
            Kind::Erase { ground, .. } => Comp::Erase(ground),
            _ => Comp::Dye(self.color),
        }
    }

    /// Whether this medium writes a tint channel.
    pub fn is_body(&self) -> bool {
        matches!(self.comp(), Comp::Body(_))
    }

    /// Tip radius in pixels for a sample (pressure, speed and tilt set).
    pub fn radius(&self, q: &Sample) -> f32 {
        let r0 = self.size_px * 0.5;
        let p = q.p.clamp(0.0, 1.0);
        match self.kind {
            Kind::Pen { nib, flex, pool, .. } => {
                let slow = 1.0 + pool * 0.1 * (1.0 - q.speed);
                match nib {
                    Nib::Pointed => r0 * (0.55 + (0.05 + 0.95 * p.powf(1.4) - 0.55) * flex) * slow,
                    Nib::Broad => r0 * (0.88 + 0.12 * p),
                    Nib::Brush => r0 * (0.03 + 0.97 * p.powf(1.1)) * slow,
                    Nib::Fine => r0 * (0.93 + 0.07 * p) * (1.0 + pool * 0.04 * (1.0 - q.speed)),
                }
            }
            Kind::Brush { .. } => r0 * (0.05 + 0.95 * p.powf(0.85)),
            Kind::Dry { .. } => r0 * (0.8 + 0.2 * p) * (1.0 + q.tilt * 5.0),
            Kind::Marker { chisel, .. } => {
                if chisel {
                    r0
                } else {
                    r0 * (0.92 + 0.08 * p)
                }
            }
            Kind::Airbrush { .. } => r0 * (0.75 + 0.25 * p),
            Kind::Watercolor { .. } => r0 * (0.2 + 0.8 * p.powf(0.8)),
            Kind::Erase { .. } => r0 * (0.9 + 0.1 * p),
        }
    }

    /// Adjusts radii once the stroke length is known (ink blobs where a pen rests).
    pub fn finish_radii(&self, pts: &mut [Sample], len: f32) {
        if let Kind::Pen { pool, nib, .. } = self.kind {
            if nib == Nib::Broad {
                return;
            }
            let r0 = (self.size_px * 0.5).max(0.5);
            for q in pts.iter_mut() {
                let a = (q.s / (r0 * 2.5)).powi(2);
                let b = ((len - q.s) / (r0 * 2.5)).powi(2);
                q.r *= 1.0 + pool * 0.12 * ((-a).exp() + (-b).exp());
            }
        }
    }

    /// The deposit `[amount, tint]` at one pixel.
    #[inline]
    pub fn shade(&self, x: &Px, seed: u64) -> [f32; 2] {
        match self.kind {
            Kind::Pen { nib, flex, load, pool, .. } => self.pen(x, seed, nib, flex, load, pool),
            Kind::Brush { gouache, bristles, load, water } => self.brush(x, seed, gouache, bristles, load, water),
            Kind::Dry { kind, softness, dust } => self.dry(x, seed, kind, softness, dust),
            Kind::Marker { load, highlighter, .. } => self.marker(x, seed, load, highlighter),
            Kind::Airbrush { flow, spray } => self.airbrush(x, seed, flow, spray),
            Kind::Watercolor { pigment, .. } => self.watercolor(x, seed, pigment),
            Kind::Erase { strength, .. } => self.erase(x, strength),
        }
    }

    fn pen(&self, x: &Px, seed: u64, nib: Nib, flex: f32, load: f32, pool: f32) -> [f32; 2] {
        let n = Noise::new(seed);
        let paper = Noise::new(0x51be);
        let ppi = self.ppi;
        let (ix, iy) = (x.gx / ppi, x.gy / ppi);
        let r = x.a.r;
        // Ink wicks along paper fibers a little: a slightly irregular edge and, on
        // absorbent paper, a faint feathered halo.
        let fiber = 0.5 + 0.5 * nz(&paper, ix, iy, 1.0 / 180.0);
        let wick = self.absorb * (0.25 + 0.75 * fiber) * (0.35 + 0.004 * ppi).min(1.6);
        let sd = x.sd - wick + 0.25 * (fiber - 0.5);
        let c = cov(sd);
        let feather = if self.absorb > 0.0 && sd > 0.0 {
            let reach = 0.004 * ppi * self.absorb + 0.4;
            self.absorb * 0.3 * (-sd / reach).exp() * fiber * fiber
        } else {
            0.0
        };
        if c <= 0.0 && feather <= 1e-4 {
            return [0.0, 0.0];
        }
        // Ink flow: more when slow, less when fast or the nib is running dry.
        let sp = x.a.speed;
        let s_in = x.a.s / ppi;
        let flow = load * (1.3 - 0.6 * sp) + 0.1 * (1.0 - sp);
        let dry = ((1.0 - flow) * 0.8).clamp(0.0, 1.0);
        let mut m = 1.0;
        if dry > 0.0 {
            let streak = nz(&n, x.v * 1.6, s_in, 0.06) * 0.6 + nz(&n, x.v * 4.0 + 3.0, s_in, 0.02) * 0.4;
            let mut q = 0.55 * x.h + 0.45 * (0.5 + 0.5 * streak) + 0.1;
            if nib == Nib::Pointed {
                // Split tines under heavy pressure with little ink: the middle starves.
                let rail = flex * smoothstep(0.5, 0.95, x.a.p) * dry * 1.4;
                q -= rail * (1.0 - x.v.abs()).max(0.0).powf(1.5);
            }
            let w = 0.1 + x.soft;
            m = smoothstep(dry - w, dry + w, q);
        }
        let fine = nz(&n, ix, iy, 1.0 / 90.0);
        let mut dens = 0.94 + 0.06 * fine;
        // Ink pools toward the edges of wide marks, where it slows, and at the ends.
        dens += pool * 0.4 * smoothstep(0.55, 1.0, x.v.abs()) * smoothstep(1.5, 5.0, r);
        dens += pool * 0.45 * (1.0 - sp) * (1.0 - sp);
        let re = (self.size_px * 0.9).max(1.5);
        dens += pool * 0.4 * ((-(x.a.s / re).powi(2)).exp() + (-((x.len - x.a.s) / re).powi(2)).exp());
        if nib == Nib::Fine {
            dens = 0.97
                + 0.03 * fine
                + pool * 0.15 * ((-(x.a.s / re).powi(2)).exp() + (-((x.len - x.a.s) / re).powi(2)).exp());
        }
        [(c * m * dens + feather * (1.0 - c)) * x.a.fade, 0.0]
    }

    fn brush(&self, x: &Px, seed: u64, gouache: bool, bristles: f32, load: f32, water: f32) -> [f32; 2] {
        let n = Noise::new(seed);
        let r_nom = (self.size_px * 0.5).max(0.5);
        let vv = x.v.clamp(-1.0, 1.0);
        // Bristle coordinate across the brush, and a long scale along the stroke.
        let along = x.a.s / (r_nom * 10.0 + 2.0);
        // Bristles drift sideways a little as the brush flexes.
        let drift = 0.06 * n.gradient2(along as f64 * 0.7, 40.0);
        let u = ((vv + drift) * 0.5 + 0.5) * bristles;
        let clump = 0.5 + 0.5 * n.gradient2(u as f64 * 0.22, along as f64 * 0.6 + 7.0);
        let streak = 0.5 + 0.5 * n.gradient2(u as f64 * 0.9, along as f64 * 1.5);
        let per_bristle = 0.5 + 0.5 * n.value2(u as f64, 13.7);
        let ink = 0.4 * clump + 0.35 * streak + 0.25 * per_bristle;
        // Ragged ends of bristles at the edge of the mark.
        let sd = x.sd + r_nom * 0.18 * (0.5 - ink) * smoothstep(0.4, 1.0, vv.abs());
        let c = cov(sd);
        if c <= 0.0 {
            return [0.0, 0.0];
        }
        // Paint runs out along the stroke, faster with a light load and a fast hand.
        let reach = 6.0 + 80.0 * load * load + 30.0 * water;
        let used = x.a.s / (r_nom * 2.0) / reach;
        let supply = load * (1.05 - 0.5 * x.a.speed) * (-used).exp() * (0.65 + 0.35 * x.a.p) * (1.0 + 0.25 * water);
        let q = 0.5 * ink + 0.22 * x.h + 0.28 * (1.0 - vv.abs().powi(4));
        let thr = 1.0 - supply * 1.8;
        let w = 0.05 + x.soft + 0.08 * water;
        let m = smoothstep(thr - w, thr + w, q);
        if gouache {
            let a = (c * m * 1.1).min(1.0);
            let tint = (ink - 0.5) * 0.14 - 0.05 * smoothstep(0.75, 1.0, vv.abs());
            [a * x.a.fade, tint]
        } else {
            let d = c * m * (0.7 + 0.55 * ink) * (1.0 - 0.5 * water);
            [d * x.a.fade, 0.0]
        }
    }

    fn dry(&self, x: &Px, seed: u64, kind: Dry, softness: f32, dust: f32) -> [f32; 2] {
        let n = Noise::new(seed);
        let grain_n = Noise::new(0x6a11);
        let ppi = self.ppi;
        let (ix, iy) = (x.gx / ppi, x.gy / ppi);
        let r = x.a.r.max(0.5);
        let vv = x.v.clamp(-1.0, 1.0);
        let side = x.a.tilt.clamp(0.0, 1.0);
        // Contact across the tip: rounded at the point, flat on the side.
        let prof = (1.0 - vv * vv) * (1.0 - side) + (1.0 - vv.abs().powi(5)) * side;
        let force = x.a.p * prof * (1.1 - 0.3 * x.a.speed) / (1.0 + side * 0.5);
        // Constants of each medium: how deep into the tooth it reaches, how soft the
        // threshold is, how dark it builds, how streaky, how crumbly its edge.
        let (reach, ramp, dark, streaky, crumble) = match kind {
            Dry::Pencil => (0.75 + 0.35 * softness, 0.22, 0.3 + 0.85 * softness, 0.35, 0.05),
            Dry::Charcoal => (0.7 + 0.3 * softness, 0.2, 1.05 + 0.45 * softness, 0.3, 0.45),
            Dry::Pastel => (0.8 + 0.3 * softness, 0.1, 1.0, 0.25, 0.3),
            Dry::Crayon => (0.62 + 0.25 * softness, 0.06, 0.92, 0.55, 0.08),
        };
        let crumb = nz(&n, ix, iy, 0.012) * 0.55 + nz(&n, ix, iy, 0.005) * 0.45;
        let sd = x.sd + crumble * (r * 0.3 + 0.006 * ppi) * crumb;
        let c = cov(sd);
        // Fine striations along the direction of travel.
        let across_in = vv * r / ppi;
        let s_in = x.a.s / ppi;
        let streak = nz(&grain_n, across_in, s_in * 0.08, 0.004);
        let g = x.h + streaky * 0.18 * streak;
        // The tip rests on the peaks of the tooth; pressing harder reaches deeper. Each
        // bump takes pigment in proportion to how far it rises into the tip.
        let depth = (0.3 + 0.8 * force.min(1.2)) * reach;
        let thr = 1.0 - depth;
        let w = ramp + x.soft;
        let m = smoothstep(thr - 0.03, thr + w, g);
        let mut out = c * m;
        let mut tint = 0.0;
        let mut amount = match kind {
            Dry::Pencil => out * dark * (0.5 + 0.5 * force.min(1.0)),
            Dry::Charcoal => out * dark * (0.45 + 0.6 * force.min(1.0)),
            Dry::Pastel => {
                tint = 0.08 * nz(&n, ix, iy, 0.03);
                (out * (0.9 + 0.2 * force)).min(1.0)
            }
            Dry::Crayon => {
                tint = 0.07 * streak;
                (out * 0.95).min(0.95)
            }
        };
        // Dust: loose particles around the stroke and a faint haze for charcoal.
        if dust > 0.0 && matches!(kind, Dry::Charcoal | Dry::Pastel) {
            let out_d = x.sd.max(0.0);
            let near = (-out_d / (r * 0.45 + 0.01 * ppi)).exp();
            let prob = dust * 0.22 * near * (1.0 - c);
            let (hsh, dot, k) = speck(seed ^ 0xd057, ix, iy, 0.007, ppi);
            let speck = if unit_f32(hsh) < prob { (0.5 + 0.5 * unit_f32(hsh.rotate_left(17))) * dot } else { 0.0 };
            let specks = speck * k + prob * 0.25 * (1.0 - k);
            out = specks * smoothstep(0.35, 0.6, x.h);
            amount += out * if kind == Dry::Charcoal { dark * 0.8 } else { 0.9 };
            if kind == Dry::Charcoal {
                amount += dust * 0.012 * near * smoothstep(0.4, 0.8, x.h);
            }
        }
        if kind == Dry::Pastel || kind == Dry::Crayon {
            amount = amount.min(1.0);
        }
        [amount * x.a.fade, tint]
    }

    fn marker(&self, x: &Px, seed: u64, load: f32, highlighter: bool) -> [f32; 2] {
        let n = Noise::new(seed);
        let ppi = self.ppi;
        let sd = x.sd - self.absorb * 0.6;
        let c = (0.5 - sd * 0.8).clamp(0.0, 1.0);
        if c <= 0.0 {
            return [0.0, 0.0];
        }
        let r = x.a.r.max(0.5);
        let flow = load * (1.2 - 0.4 * x.a.speed);
        let dry = (1.0 - flow).clamp(0.0, 1.0);
        let mut m = 1.0;
        if dry > 0.0 {
            let streak = nz(&n, x.v * 0.9 * r / ppi, x.a.s / ppi * 0.1, 0.01);
            let q = 0.5 + 0.4 * streak + 0.2 * (x.h - 0.5);
            m = smoothstep(dry - 0.15 - x.soft, dry + 0.15 + x.soft, q);
        }
        let re = r * 1.3;
        let ends = (-(x.a.s / re).powi(2)).exp() + (-((x.len - x.a.s) / re).powi(2)).exp();
        let edge = smoothstep(0.7, 1.0, x.v.abs());
        let d = if highlighter {
            0.85 + 0.08 * edge + 0.18 * ends
        } else {
            0.8 + 0.18 * edge + 0.3 * ends + 0.03 * nz(&n, x.gx / ppi, x.gy / ppi, 0.02)
        };
        [c * m * d * x.a.fade, 0.0]
    }

    fn airbrush(&self, x: &Px, seed: u64, flow: f32, spray: f32) -> [f32; 2] {
        let r = x.a.r.max(0.5);
        let dist = (x.sd + r).max(0.0);
        let g = (-2.2 * (dist / r).powi(2)).exp();
        let a = flow * g * (1.25 - 0.7 * x.a.speed) * (0.35 + 0.65 * x.a.p) * x.a.fade;
        if a <= 1e-5 {
            return [0.0, 0.0];
        }
        let mut val = a;
        if spray > 0.0 {
            let ppi = self.ppi;
            let cell_in = 0.0025 + 0.0075 * spray;
            let (hsh, dot, k) = speck(seed ^ 0x5b7a, x.gx / ppi, x.gy / ppi, cell_in, ppi);
            let present = if unit_f32(hsh) < (a * 1.6).min(1.0) { 1.0 } else { 0.0 };
            let dots = present * dot * k + a * (1.0 - k);
            val = a * (1.0 - spray) + dots * spray;
        }
        [1.0 - (-2.2 * val).exp(), 0.0]
    }

    fn watercolor(&self, x: &Px, seed: u64, pigment: f32) -> [f32; 2] {
        let n = Noise::new(seed);
        let ppi = self.ppi;
        let (ix, iy) = (x.gx / ppi, x.gy / ppi);
        let r_in = (self.size_px * 0.5 / ppi).max(0.01);
        // An organic edge: water spreads unevenly along the stroke.
        let wob =
            nz(&n, ix, iy, r_in * 1.4) * 0.6 + nz(&n, ix + 3.1, iy, r_in * 0.4) * 0.3 + nz(&n, ix, iy, 0.012) * 0.1;
        let sd = x.sd + x.a.r.max(1.0) * 0.17 * wob + 0.35 * nz(&n, ix, iy, 0.004);
        let wc = cov(sd);
        if wc <= 0.0 {
            return [0.0, 0.0];
        }
        let blotch = 0.5 + 0.5 * nz(&n, ix + 9.0, iy - 4.0, 0.22);
        let pg = wc * pigment * (0.72 + 0.56 * blotch) * (0.7 + 0.3 * x.a.p) * x.a.fade;
        [wc, pg]
    }

    fn erase(&self, x: &Px, strength: f32) -> [f32; 2] {
        let c = (0.5 - x.sd * 0.6).clamp(0.0, 1.0);
        if c <= 0.0 {
            return [0.0, 0.0];
        }
        // Pigment deep in the paper's valleys survives a light pass.
        let keep = 0.4 * smoothstep(0.5, 0.15, x.h) * (1.0 - x.a.p * 0.6);
        [c * strength * (0.75 + 0.25 * x.a.p) * (1.0 - keep), 0.0]
    }
}
