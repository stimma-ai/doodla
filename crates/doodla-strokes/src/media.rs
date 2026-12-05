//! The media: how each tool's tip is shaped and how it lays pigment down.
//!
//! Every medium is described by physical quantities (ink load, flex, bristle count,
//! softness, wetness) and shades a pixel from its stroke coordinates: the distance to
//! the mark's edge, arc length `s`, across-coordinate `v`, the pressure and speed at
//! that point, and the paper's tooth and absorbency there.
//!
//! Transparent media return `[density, coverage]`: the fraction of the pixel the ink
//! covers and the ink's density where it does. Keeping them apart is what lets a
//! hairline drawn in a preview, where it covers part of a pixel, filter the same light
//! as the full-density final averaged over that pixel. Opaque media return
//! `[alpha, tint]`.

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
    /// Upper bound of paper absorbency across the sheet, 0..1 (used for padding).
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
    /// Paper tooth/height 0..1 at this pixel.
    pub h: f32,
    /// The paper's fine tooth alone, 0..1 (see `Paper::tooth2`).
    pub hf: f32,
    /// Paper absorbency 0..1 at this pixel.
    pub absorb: f32,
    /// Extra symmetric threshold half-width from unresolved paper grain.
    pub soft: f32,
    /// The same for the fine tooth.
    pub soft_f: f32,
}

/// Log transmittance per unit density of a dye's darkest channel: the channel whose
/// light the [`add_halo`] and [`union`] helpers keep exact.
pub fn log_t(color: Color) -> f32 {
    (color.r.min(color.g).min(color.b).clamp(0.002, 1.0).ln() * color.a).min(-1e-3)
}

/// Dye `[density, coverage]` with a resolved faint `halo` density (ink wicked or dust
/// settled into the paper) over the whole pixel: the halo shows where the mark does not
/// cover, the denser of the two where it does. `l` is [`log_t`].
#[inline]
pub fn add_halo(d: f32, c: f32, halo: f32, l: f32) -> [f32; 2] {
    if halo <= 1e-6 {
        return [d, c];
    }
    let dm = d.max(halo);
    let t = (1.0 - c) * (l * halo).exp() + c * (l * dm).exp();
    let opaque = 1.0 - (l * dm).exp();
    [dm, ((1.0 - t) / opaque.max(1e-9)).clamp(0.0, 1.0)]
}

/// Two dye deposits `[density, coverage]` falling independently on one pixel, as one.
#[inline]
pub fn union(a: [f32; 2], b: [f32; 2], l: f32) -> [f32; 2] {
    if b[1] <= 1e-6 || b[0] <= 1e-6 {
        return a;
    }
    if a[1] <= 1e-6 || a[0] <= 1e-6 {
        return b;
    }
    let t = (1.0 - a[1] * (1.0 - (l * a[0]).exp())) * (1.0 - b[1] * (1.0 - (l * b[0]).exp()));
    let dm = a[0].max(b[0]);
    let opaque = 1.0 - (l * dm).exp();
    if 1.0 - t >= opaque {
        return [t.max(1e-9).ln() / l, 1.0];
    }
    [dm, (1.0 - t) / opaque.max(1e-9)]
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
    let rad = 0.16 + 0.24 * unit_f32(hsh.rotate_left(9));
    let ox = 0.5 + (unit_f32(hsh.rotate_left(21)) - 0.5) * (1.0 - 2.0 * rad);
    let oy = 0.5 + (unit_f32(hsh.rotate_left(43)) - 0.5) * (1.0 - 2.0 * rad);
    let cell_px = cell_in * ppi;
    let dd = ((u - cx - ox).powi(2) + (v - cy - oy).powi(2)).sqrt();
    let dot = ((rad - dd) * cell_px + 0.5).clamp(0.0, 1.0);
    (hsh, dot, smoothstep(0.7, 2.0, cell_px))
}

/// The coverage left to a round mark drawn at radius `r` but truly `r * fade` wide,
/// when ink wicks `wick` pixels beyond either edge: its true width over the drawn one.
#[inline]
fn wick_fade(r: f32, fade: f32, wick: f32) -> f32 {
    if fade >= 1.0 { 1.0 } else { (r * fade + wick) / (r + wick).max(1e-6) }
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
            // The wick, then the feather until it has faded to 2% of its strength.
            Kind::Pen { .. } => 1.5 + self.absorb * 0.0035 * self.ppi + 4.0 * (0.006 * self.absorb + 0.0006) * self.ppi,
            Kind::Brush { gouache: false, water, .. } => {
                let bleed = water * water * self.size_px * 0.10 + self.absorb * (0.008 * self.ppi + 1.0);
                1.5 + r * 0.25 + bleed * 2.5
            }
            Kind::Brush { gouache: true, .. } => 1.5 + r * 0.28,
            Kind::Dry { kind, dust, .. } => match kind {
                Dry::Charcoal => 1.5 + r * (0.72 + 0.55 * dust) + 0.022 * self.ppi * (0.45 + dust),
                Dry::Pastel => 1.5 + r * (0.52 + 0.45 * dust) + 0.018 * self.ppi * (0.35 + dust),
                Dry::Pencil => 1.5 + r * 0.35,
                Dry::Crayon => 1.5 + r * 0.20,
            },
            Kind::Marker { .. } => 2.0 + self.absorb * 0.0030 * self.ppi,
            Kind::Airbrush { .. } => r * 1.3 + 1.0,
            Kind::Watercolor { .. } => 1.5 + r * 0.35 + 0.008 * self.ppi,
            Kind::Erase { .. } => 1.0,
        }
    }

    /// The narrowest tip radius drawn, in pixels; thinner marks are drawn this wide with
    /// proportionally less coverage. A spray cone needs a little more to be sampled.
    pub fn min_r(&self) -> f32 {
        match self.kind {
            Kind::Airbrush { .. } => 1.5,
            // A marker's edge ramp is 1.25 px wide; narrower marks would overlap it.
            Kind::Marker { .. } => 0.65,
            _ => 0.5,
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

    /// The true thickness radius of a flat edge, in pixels, before [`Medium::tip`] widens
    /// it to what can be drawn.
    pub fn flat_thin(&self) -> f32 {
        match self.kind {
            Kind::Marker { .. } => self.size_px * 0.1,
            _ => self.size_px * 0.05,
        }
    }

    /// The coverage left to a flat edge drawn thicker than it is ([`Medium::tip`] widens
    /// it to what can be drawn): the swept mark's true width across the motion over the
    /// drawn width, both with `wick` pixels of ink spreading beyond each side.
    pub fn flat_fade(&self, a: &Sample, wick: f32) -> f32 {
        let Tip::Flat { angle, thin } = self.tip() else { return a.fade };
        let true_thin = self.flat_thin();
        if true_thin >= thin {
            return a.fade;
        }
        let across = (a.tx * angle.sin() - a.ty * angle.cos()).abs() * a.r;
        a.fade * (across + true_thin + wick) / (across + thin + wick)
    }

    /// Tip radius in pixels for a sample (pressure, speed and tilt set).
    pub fn radius(&self, q: &Sample) -> f32 {
        let r0 = self.size_px * 0.5;
        let p = q.p.clamp(0.0, 1.0);
        match self.kind {
            Kind::Pen { nib, flex, pool, .. } => {
                let slow = 1.0 + pool * 0.1 * (1.0 - q.speed);
                match nib {
                    Nib::Pointed => {
                        // High-flex dip pen: crisp hairline at light pressure (~0.07 at flex 0.8),
                        // lush full swell under downstroke pressure.
                        let min_f = 0.05 + 0.55 * (1.0 - flex).powi(2);
                        let max_f = 0.60 + 0.40 * flex;
                        r0 * (min_f + (max_f - min_f) * p.powf(1.35)) * slow
                    }
                    Nib::Broad => r0 * (0.90 + 0.10 * p),
                    Nib::Brush => r0 * (0.04 + 0.96 * p.powf(1.1)) * slow,
                    Nib::Fine => r0 * (0.93 + 0.07 * p) * (1.0 + pool * 0.04 * (1.0 - q.speed)),
                }
            }
            Kind::Brush { .. } => r0 * (0.08 + 0.92 * p.powf(0.85)),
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
                q.r *= 1.0 + pool * 0.10 * ((-a).exp() + (-b).exp());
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
        let ab = x.absorb;
        // Ink wicks along paper fibers per pixel according to local absorbency.
        let fiber = 0.5 + 0.5 * nz(&paper, ix, iy, 1.0 / 180.0);
        // Wicking and feathering are physical lengths, so a preview spreads ink as far
        // (in the document) as the final does.
        let wick = ab * (0.25 + 0.75 * fiber) * 0.0035 * ppi;
        let sd = x.sd - wick + 0.22 * (fiber - 0.5);
        let c = cov(sd);
        let feather = if ab > 0.0 && sd > 0.0 {
            let reach = (0.006 * ab + 0.0006) * ppi;
            ab * 0.38 * (-sd / reach).exp() * fiber * fiber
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
        // A hairline drawn wider than it is (`fade` < 1) keeps the ink of its true width
        // plus the wick on both sides; the feather around it is the same either way.
        let fade = if nib == Nib::Broad { self.flat_fade(&x.a, wick) } else { wick_fade(r, x.a.fade, wick) };
        add_halo(dens, c * m * fade, feather, log_t(self.color))
    }

    fn brush(&self, x: &Px, seed: u64, gouache: bool, bristles: f32, load: f32, water: f32) -> [f32; 2] {
        let n = Noise::new(seed);
        let ppi = self.ppi;
        let (ix, iy) = (x.gx / ppi, x.gy / ppi);
        let r_nom = (self.size_px * 0.5).max(1e-3);
        let vv = x.v.clamp(-1.0, 1.0);
        let av = vv.abs();
        let t_pos = (x.a.s / x.len.max(1.0)).clamp(0.0, 1.0);

        // Bristle coordinate across the brush, and a long scale along the stroke.
        let along = x.a.s / (r_nom * 9.0 + 2.0);
        // Bristles drift sideways slightly as the brush flexes.
        let drift = 0.06 * n.gradient2(along as f64 * 0.7, 40.0);
        let u = ((vv + drift) * 0.5 + 0.5) * bristles;
        let clump = 0.5 + 0.5 * n.gradient2(u as f64 * 0.22, along as f64 * 0.6 + 7.0);
        let streak = 0.5 + 0.5 * n.gradient2(u as f64 * 0.9, along as f64 * 1.5);
        let per_bristle = 0.5 + 0.5 * n.value2(u as f64, 13.7);
        let ink = 0.40 * clump + 0.36 * streak + 0.24 * per_bristle;

        // Paint runs out along the stroke, faster with a light load and a fast hand.
        let reach = 6.0 + 70.0 * load * load + 28.0 * water;
        let used = x.a.s / (r_nom * 2.0) / reach;
        let supply = load * (1.06 - 0.48 * x.a.speed) * (-used).exp() * (0.60 + 0.40 * x.a.p) * (1.0 + 0.22 * water);

        if gouache {
            // Opaque matte body paint: bristle-dragged edges, micro tooth catches at the
            // rim, and clear internal bristle-track ridges so it never looks vector-flat.
            let end_zone = (1.0 - smoothstep(0.0, (r_nom * 1.4).min(x.len * 0.25), x.a.s)).max(smoothstep(
                (x.len - r_nom * 2.2).max(x.len * 0.7),
                x.len,
                x.a.s,
            ));
            let rag = r_nom * (0.20 * smoothstep(0.32, 1.0, av) + 0.16 * end_zone) * (0.52 - ink);
            let tooth_edge = (0.46 - x.h) * (r_nom * 0.11 + 0.7) * smoothstep(-r_nom * 0.25, r_nom * 0.15, x.sd);
            let sd = x.sd + rag + tooth_edge;
            let c = cov(sd);
            if c <= 0.0 {
                return [0.0, 0.0];
            }
            // Gouache stays opaque in the loaded body, breaking into crisp dry bristle
            // streaks at the lift-off tail, low load, or fast strokes.
            let lift = smoothstep(0.76, 1.0, t_pos) * (0.35 + 0.65 * (1.0 - x.a.p));
            let sup_g = (supply * (1.0 - 0.55 * lift)).max(0.0);
            let q = 0.54 * ink + 0.22 * x.h + 0.24 * (1.0 - av.powi(3));
            let thr = 0.94 - sup_g * 1.45;
            let w = 0.06 + x.soft + 0.05 * water;
            let m = smoothstep(thr - w, thr + w, q);
            // Thin rim tooth catch right along the outer 15% of the edge.
            let rim_tooth = smoothstep(0.22 - x.soft, 0.58 + x.soft, x.h + 0.22 * ink);
            let at_rim = smoothstep(-r_nom * 0.22, 0.5, sd);
            let edge_cover = 1.0 - at_rim * (1.0 - rim_tooth) * 0.52;
            // Subtle bristle-groove translucency inside even full strokes.
            let groove = 0.85 + 0.15 * smoothstep(0.16, 0.72, ink);
            let a = (c * m * edge_cover * groove * 1.06).clamp(0.0, 1.0);
            // Velvety matte tonal life: bristle ridges, slightly thicker paint pushed to
            // the outer edge ridges, and subtle matte body grain.
            let ridge = (streak - 0.5) * 0.62 + (clump - 0.5) * 0.38;
            let push_ridge = smoothstep(0.55, 0.88, av) * (1.0 - smoothstep(0.88, 1.0, av));
            let matte = nz(&n, ix, iy, 0.045) * 0.55 + nz(&n, ix, iy, 0.015) * 0.45;
            let tint = (ridge * 0.24 + push_ridge * 0.085 + matte * 0.07 - 0.045 * (1.0 - x.h) * (1.0 - load * 0.4))
                .clamp(-0.28, 0.28);
            return [a * x.a.fade, tint];
        }

        // Sumi ink: rich tonal range from velvety black landings/pauses to luminous
        // charcoal-gray washes, bristles splitting cleanly at lift-off, and soft wicking
        // into absorbent paper.
        let tail = smoothstep(0.65, 0.98, t_pos);
        let lift = tail * (0.48 + 0.52 * (1.0 - x.a.p));
        let edge_rag = r_nom * (0.20 * smoothstep(0.35, 1.0, av) + 0.28 * lift) * (0.50 - ink);
        let fiber = 0.5 + 0.5 * nz(&n, ix, iy, 1.0 / 150.0);
        let wick = x.absorb * (0.2 + 0.8 * fiber) * 0.0030 * ppi * (0.45 + 0.55 * water);
        let sd = x.sd + edge_rag - wick;
        let c = cov(sd);
        if c <= 0.0 {
            return [0.0, 0.0];
        }

        // Supply falls as the brush lifts off, pulling bristle tufts apart into crisp
        // dry-brush hairs at the tail.
        let supply_eff = supply * (1.0 - 0.62 * lift);
        // Stronger bristle separation near the outer edge and at lift-off.
        let bristle_w = 0.52 + 0.18 * lift;
        let q = bristle_w * ink + 0.22 * x.h + (1.0 - bristle_w - 0.22) * (1.0 - av.powi(3));
        let thr = 0.98 - supply_eff * 1.65;
        let w = 0.05 + x.soft + 0.07 * water;
        let m = smoothstep(thr - w, thr + w, q);

        // Ink tone: deep velvety sumi black at landing, pauses, and heavy pressure,
        // thinning into luminous charcoal-silver gray as pressure drops or the brush
        // speeds up, with subtle bristle tonal streaks inside the stroke.
        let landing = (-(x.a.s / (r_nom * 2.8 + 2.0)).powi(2)).exp();
        let pause = (1.0 - x.a.speed).powi(2);
        let core_body = 0.44 + 0.90 * supply_eff.min(1.15);
        let across_tone = 0.72 + 0.28 * (1.0 - av * av);
        let bristle_tone = 0.62 + 0.56 * ink;
        let pool_boost = 1.0 + 0.65 * landing * load + 0.45 * pause * load;
        let dilute = (1.0 - 0.55 * water).max(0.20);
        // Gentle lengthwise tonal breath so long strokes feel hand-inked, not uniform.
        let breath = 0.90 + 0.18 * (0.5 + 0.5 * n.gradient2(along as f64 * 0.45, 2.3));
        [core_body * across_tone * bristle_tone * pool_boost * dilute * breath, c * m * x.a.fade]
    }

    fn dry(&self, x: &Px, seed: u64, kind: Dry, softness: f32, dust: f32) -> [f32; 2] {
        let n = Noise::new(seed);
        let grain_n = Noise::new(0x6a11);
        let ppi = self.ppi;
        let (ix, iy) = (x.gx / ppi, x.gy / ppi);
        let r = x.a.r.max(0.5);
        let vv = x.v.clamp(-1.0, 1.0);
        let side = x.a.tilt.clamp(0.0, 1.0);
        let across_in = vv * r / ppi;
        let s_in = x.a.s / ppi;

        match kind {
            Dry::Pastel => {
                // Coherent tooth-threshold model: a dense, soft-edged stick body whose
                // pressure rolls off smoothly toward the edges so the paper's peaks catch
                // pigment coherently and valleys fill in with pressure.
                let wob = (nz(&n, ix, iy, 0.045) * 0.60 + nz(&n, ix, iy, 0.014) * 0.40) * (r * 0.11 + 0.002 * ppi);
                let sd = x.sd + wob;
                let edge_w = r * (0.30 + 0.16 * side) + 0.003 * ppi;
                // Smooth contact falloff across the stick and its rounded ends.
                let body = smoothstep(edge_w, -r * 0.38, sd);
                let p_drive = (0.24 + 0.76 * x.a.p) * (1.08 - 0.24 * x.a.speed) / (1.0 + 0.32 * side);
                let contact = body * p_drive;

                // Fine powdery sub-tooth grain keeps smooth and rough paper stocks equally
                // velvety and prevents chunky camo patches on coarse paper() tooth fields.
                let micro = nz(&grain_n, ix, iy, 0.0042) * (1.0 - x.soft * 1.4).max(0.0);
                let streak = nz(&grain_n, across_in, s_in * 0.10, 0.0055);
                let g = x.h + 0.075 * streak + 0.095 * micro;
                let reach = 0.78 + 0.30 * softness;
                let mid = (0.92 - contact * reach * 1.15).clamp(-0.25, 0.96);
                // Symmetric widening by `x.soft` preserves mean tone across preview/final.
                let half_w = 0.09 + 0.05 * (1.0 - x.a.p) + x.soft;
                let catch = smoothstep(mid - half_w, mid + half_w, g);

                let body_gate = smoothstep(0.0, 0.22, body);
                let mut amount = (catch * (0.86 + 0.24 * contact) * body_gate).min(1.0);

                // Compactly-supported veil that vanishes smoothly well inside `pad`.
                let out_d = (sd + r * 0.12).max(0.0);
                let halo_r = r * (0.26 + 0.18 * dust) + 0.007 * ppi;
                let near = smoothstep(halo_r, 0.0, out_d).powi(3);
                let haze_w = 0.22 + x.soft;
                let tooth_haze = smoothstep(0.52 - haze_w, 0.52 + haze_w, g);
                let wisp = 0.55 + 0.45 * (0.5 + 0.5 * nz(&n, ix, iy, 0.025));
                if dust > 0.0 {
                    let veil = 0.04 * dust * p_drive * near * tooth_haze * wisp;
                    amount += veil * (1.0 - catch);
                }

                // Subtle, fine loose dust around the edge, strictly secondary.
                let dust_r = r * (0.46 + 0.32 * dust) + 0.011 * ppi;
                if dust > 0.0 && sd > -r * 0.05 && sd < dust_r {
                    let d_near = smoothstep(dust_r, 0.0, sd.max(0.0)).powi(2);
                    let prob = dust * 0.05 * d_near * (1.0 - catch).max(0.0);
                    let (hsh, dot, k) = speck(seed ^ 0xd057, ix, iy, 0.0052, ppi);
                    let s_val =
                        if unit_f32(hsh) < prob { (0.16 + 0.26 * unit_f32(hsh.rotate_left(17))) * dot } else { 0.0 };
                    let specks = s_val * k + prob * 0.11 * (1.0 - k);
                    amount += specks * tooth_haze * 0.75;
                }
                let tint = 0.045 * nz(&n, ix, iy, 0.032) + 0.04 * (x.h - 0.5);
                [amount.min(1.0) * x.a.fade, tint]
            }
            Dry::Charcoal => self.charcoal(x, seed, softness, dust),
            Dry::Pencil => {
                // A sharp point tracks into the paper surface so light lines stay
                // continuous even at high density. Laid on its side, the flat of the lead
                // rides over the paper's fine bumps (not its broad hills), leaving an even,
                // fine graphite grain with a faint burnished sheen along the stroke that
                // fills in smoothly with pressure and with each pass.
                let crumb = nz(&n, ix, iy, 0.018) * 0.6 + nz(&n, ix, iy, 0.007) * 0.4;
                let sd = x.sd + (0.04 + 0.05 * side) * r * crumb;
                let sharp_cov = cov(sd);
                let soft_cov = smoothstep(r * 0.30 + 0.6, -r * 0.30 - 0.4, sd);
                let c = sharp_cov * (1.0 - side) + soft_cov * side;
                if c <= 0.0 {
                    return [0.0, 0.0];
                }
                let prof = (1.0 - 0.65 * vv * vv) * (1.0 - side) + (1.0 - vv.abs().powi(4)) * side;
                let force = x.a.p * prof * (1.08 - 0.24 * x.a.speed) / (1.0 + side * 0.42);

                // Fine directional graphite grain plus micro tooth texture.
                let streak = nz(&grain_n, across_in, s_in * 0.07, 0.0038) * 0.65
                    + nz(&grain_n, across_in + 0.7, s_in * 0.14, 0.008) * 0.35;
                let reach = 0.74 + 0.34 * softness;
                let pt_mid = (0.86 - (0.18 + 0.82 * force.min(1.2)) * reach).clamp(-0.20, 0.92);
                let pt_w = 0.22 + x.soft;
                let pt_catch = smoothstep(pt_mid - pt_w, pt_mid + pt_w, x.h + 0.10 * streak);
                // Point contact floor: a sharp point follows paper valleys instead of
                // breaking into isolated dots at high density.
                let core_floor = (0.36 + 0.32 * x.a.p) * (1.0 - 0.55 * vv * vv).max(0.0);
                let point = core_floor + (1.0 - core_floor) * pt_catch;

                // The side: fine tooth with only a trace of the broad hills.
                let g = x.hf + 0.15 * (x.h - 0.5) + 0.16 * streak;
                let sd_mid = (0.70 - (0.10 + 0.72 * force.min(1.2)) * reach).clamp(-0.30, 0.92);
                let sd_w = 0.26 + x.soft_f;
                let side_catch = smoothstep(sd_mid - sd_w, sd_mid + sd_w, g);
                // Pressure and repeated passes press graphite into the valleys too.
                let fill = 0.35 * smoothstep(0.45, 1.0, force);
                let flat = fill + (1.0 - fill) * side_catch;

                let m = point * (1.0 - side) + flat * side;
                let dark = 0.34 + 0.82 * softness;
                let tone = 0.46 + 0.54 * force.min(1.0);
                let sheen_n = nz(&grain_n, across_in * 0.8 + 3.3, s_in * 0.02, 0.006);
                let sheen = 1.0 + side * 0.14 * sheen_n;
                [dark * tone * sheen, c * m * x.a.fade]
            }
            Dry::Crayon => {
                // Waxy, nearly opaque body pigment catching the paper peaks with bold
                // directional drag streaks; fills in as pressure builds.
                let crumb = nz(&n, ix, iy, 0.014) * 0.55 + nz(&n, ix, iy, 0.006) * 0.45;
                let sd = x.sd + 0.09 * (r * 0.3 + 0.005 * ppi) * crumb;
                let c = cov(sd);
                if c <= 0.0 {
                    return [0.0, 0.0];
                }
                let prof = (1.0 - vv * vv) * (1.0 - side) + (1.0 - vv.abs().powi(5)) * side;
                let force = x.a.p * prof * (1.1 - 0.25 * x.a.speed) / (1.0 + side * 0.45);
                let streak = nz(&grain_n, across_in, s_in * 0.08, 0.0045);
                let g = x.h + 0.16 * streak;
                let reach = 0.66 + 0.28 * softness;
                let mid = (0.86 - (0.22 + 0.80 * force.min(1.2)) * reach).clamp(-0.20, 0.92);
                let half_w = 0.075 + x.soft;
                let m = smoothstep(mid - half_w, mid + half_w, g);
                let amount = (c * m * 0.95).min(0.95);
                let tint = 0.07 * streak;
                [amount * x.a.fade, tint]
            }
        }
    }

    /// Charcoal: a dense, velvety body that thins at its edges into a soft, smoky
    /// falloff of ever sparser grains on the paper's fine tooth, a faint haze of loose
    /// powder beside the stroke, and a few specks of dust.
    fn charcoal(&self, x: &Px, seed: u64, softness: f32, dust: f32) -> [f32; 2] {
        let n = Noise::new(seed);
        let grain_n = Noise::new(0x6a11);
        let ppi = self.ppi;
        let (ix, iy) = (x.gx / ppi, x.gy / ppi);
        let r = x.a.r.max(0.5);
        let vv = x.v.clamp(-1.0, 1.0);
        let side = x.a.tilt.clamp(0.0, 1.0);
        let across_in = vv * r / ppi;
        let s_in = x.a.s / ppi;
        let l = log_t(self.color);

        // A gently wavering contact edge, not torn lobes.
        let wob = (nz(&n, ix, iy, 0.06) * 0.7 + nz(&n, ix, iy, 0.02) * 0.3) * (r * 0.07 + 0.0015 * ppi);
        let sd = x.sd + wob;
        // Contact rolls off over a wide band at the edge.
        let edge_w = r * (0.75 + 0.20 * side) + 0.010 * ppi;
        let body = smoothstep(edge_w, -r * 0.42, sd);
        let p_drive = (0.24 + 0.76 * x.a.p) * (1.08 - 0.24 * x.a.speed) / (1.0 + 0.32 * side);
        let contact = body * p_drive;

        // The stick catches the fine tooth; broad hills only nudge it.
        let streak = nz(&grain_n, across_in, s_in * 0.10, 0.0055);
        let micro = nz(&grain_n, ix, iy, 0.0042) * (1.0 - x.soft_f * 1.4).max(0.0);
        let g = x.hf + 0.20 * (x.h - 0.5) + 0.06 * streak + 0.08 * micro;
        let reach = 0.70 + 0.32 * softness;
        let mid = (0.93 - reach * 1.5 * contact.powf(0.85)).clamp(-0.40, 0.98);
        let half_w = 0.12 + 0.06 * (1.0 - x.a.p) + x.soft_f;
        let catch = smoothstep(mid - half_w, mid + half_w, g);
        let gate = smoothstep(0.0, 0.10, body);
        // Grains near the edge carry less charcoal: gray, not black.
        let dens = (1.05 + 0.45 * softness) * (0.12 + 0.95 * contact.min(1.0).powf(1.3));
        let mut dep = [dens, catch * gate * x.a.fade];

        // Smoky haze: loose powder dragged just beyond the contact, settling on the
        // tooth, fading smoothly to nothing.
        let out_d = (sd + r * 0.25).max(0.0);
        let halo_r = r * (0.70 + 0.40 * dust) + 0.012 * ppi;
        let near = smoothstep(halo_r, 0.0, out_d).powf(1.5);
        let haze_w = 0.25 + x.soft_f;
        let on_tooth = smoothstep(0.50 - haze_w, 0.50 + haze_w, g);
        let wisp = 0.60 + 0.40 * (0.5 + 0.5 * nz(&n, ix, iy, 0.03));
        let smoke = (0.10 + 0.16 * dust) * p_drive * near * (0.35 + 0.65 * on_tooth) * wisp;
        dep = add_halo(dep[0], dep[1], smoke * x.a.fade, l);

        // A few loose specks of dust beside the stroke.
        let dust_r = r * (0.50 + 0.40 * dust) + 0.012 * ppi;
        if dust > 0.0 && sd > -r * 0.05 && sd < dust_r {
            let d_near = smoothstep(dust_r, 0.0, sd.max(0.0)).powi(2);
            let prob = dust * 0.07 * d_near * (1.0 - catch);
            let (hsh, dot, k) = speck(seed ^ 0xd057, ix, iy, 0.0050, ppi);
            let hit = unit_f32(hsh) < prob;
            // Resolved specks are dots; below a pixel they average into a faint tone.
            let speck_c = if hit { dot * k } else { 0.0 } + prob * 0.35 * (1.0 - k);
            let speck_d = 0.25 + 0.45 * unit_f32(hsh.rotate_left(17));
            dep = union(dep, [speck_d, speck_c * x.a.fade], l);
        }
        dep
    }

    fn marker(&self, x: &Px, seed: u64, load: f32, highlighter: bool) -> [f32; 2] {
        let n = Noise::new(seed);
        let ppi = self.ppi;
        let ab = x.absorb;
        let wick = ab * 0.0030 * ppi;
        let sd = x.sd - wick;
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
        let absorb_soak = 0.95 + 0.14 * ab;
        let d = if highlighter {
            (0.85 + 0.08 * edge + 0.18 * ends) * absorb_soak
        } else {
            (0.8 + 0.18 * edge + 0.3 * ends + 0.03 * nz(&n, x.gx / ppi, x.gy / ppi, 0.02)) * absorb_soak
        };
        let fade = if self.tip() == Tip::Round { wick_fade(x.a.r, x.a.fade, wick) } else { self.flat_fade(&x.a, wick) };
        [d, c * m * fade]
    }

    fn airbrush(&self, x: &Px, seed: u64, flow: f32, spray: f32) -> [f32; 2] {
        let r = x.a.r.max(0.5);
        let dist = (x.sd + r).max(0.0);
        let g = (-2.2 * (dist / r).powi(2)).exp();
        let a = flow * g * (1.25 - 0.7 * x.a.speed) * (0.35 + 0.65 * x.a.p);
        if a * x.a.fade <= 1e-5 {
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
        [(1.0 - (-2.2 * val).exp()) * x.a.fade, 0.0]
    }

    fn watercolor(&self, x: &Px, seed: u64, pigment: f32) -> [f32; 2] {
        let n = Noise::new(seed);
        let ppi = self.ppi;
        let (ix, iy) = (x.gx / ppi, x.gy / ppi);
        let r_in = (self.size_px * 0.5 / ppi).max(0.01);
        // Gentle organic edge where water spreads unevenly along the stroke.
        let wob =
            nz(&n, ix, iy, r_in * 1.5) * 0.62 + nz(&n, ix + 3.1, iy, r_in * 0.45) * 0.28 + nz(&n, ix, iy, 0.018) * 0.10;
        let mut sd = x.sd + x.a.r.max(1.0) * 0.15 * wob + 0.28 * nz(&n, ix, iy, 0.006);
        // A mark thinner than drawn covers less of each pixel: the water's cover, which
        // the wet pipeline reads back from this distance, shrinks with it.
        let c = cov(sd);
        if x.a.fade < 1.0 && c > 0.0 {
            sd = sd.max(0.5 - c * x.a.fade);
        }
        let wc = cov(sd);
        if wc <= 0.0 {
            return [sd, 0.0];
        }
        // Smooth, large-scale flowing tone variation (never small noisy blotches).
        let wx = ix + 0.18 * nz(&n, ix + 5.2, iy - 2.1, 0.65);
        let wy = iy + 0.18 * nz(&n, ix - 3.7, iy + 8.4, 0.65);
        let flow = 0.5 + 0.5 * (0.68 * nz(&n, wx + 9.0, wy - 4.0, 0.85) + 0.32 * nz(&n, wx - 2.0, wy + 6.0, 0.36));
        let pg = wc * pigment * (0.85 + 0.30 * flow) * (0.76 + 0.24 * x.a.p);
        [sd, pg]
    }

    fn erase(&self, x: &Px, strength: f32) -> [f32; 2] {
        let c = (0.5 - x.sd * 0.6).clamp(0.0, 1.0);
        if c <= 0.0 {
            return [0.0, 0.0];
        }
        // Pigment deep in the paper's valleys survives a light pass.
        let keep = 0.4 * smoothstep(0.5, 0.15, x.h) * (1.0 - x.a.p * 0.6);
        [c * strength * (0.75 + 0.25 * x.a.p) * (1.0 - keep) * x.a.fade, 0.0]
    }
}
