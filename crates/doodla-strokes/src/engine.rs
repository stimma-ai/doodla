//! Drawing strokes with a medium: tracks, rasters, deposits, compositing, and the wet
//! pipeline shared by watercolor strokes and washes.

use crate::composite::{self, Comp, Deposit};
use crate::input::{PerPoint, StrokeIn};
use crate::media::{Kind, Medium, Px};
use crate::paper::Paper;
use crate::path::{self, Profile, Track, TrackOpts};
use crate::raster::{self, Raster, Tip};
use doodla_core::Layer;
use doodla_core::blur::{Edge, gaussian_planes};
use doodla_core::noise::Noise;
use doodla_core::rng::hash;

/// Settings shared by every stroke op.
#[derive(Clone, Debug)]
pub struct Hand {
    /// Pressure level or per-point pressure.
    pub pressure: PerPoint,
    /// Pressure profile along each stroke.
    pub profile: Profile,
    /// Speed level.
    pub speed: f32,
    /// Smoothing.
    pub smooth: f32,
    /// Tremor.
    pub wobble: f32,
    /// Tilt level (side of a pencil or stick).
    pub tilt: f32,
    /// Seed.
    pub seed: u64,
}

fn track_for(layer: &Layer, m: &Medium, hand: &Hand, s: &StrokeIn, i: usize) -> Option<Track> {
    let o = TrackOpts {
        origin: layer.origin,
        density: layer.density,
        px_per_inch: m.ppi,
        size_px: m.size_px,
        smooth: hand.smooth,
        wobble: hand.wobble,
        profile: hand.profile,
        pressure: hand.pressure.level(),
        speed: hand.speed,
        tilt: hand.tilt,
        seed: hash(hand.seed, &[i as i64, 0x7ac4]),
    };
    let mut t = path::build(s, hand.pressure.list(i), &o, |q| m.radius(q))?;
    let len = t.len;
    m.finish_radii(&mut t.pts, len);
    if m.tip() == Tip::Round {
        path::hairline(&mut t, 0.5);
    }
    Some(t)
}

/// Shades a raster into a deposit.
fn shade(m: &Medium, track: &Track, ras: &Raster, paper: &Paper, layer: &Layer, seed: u64) -> Deposit {
    let mut dep = Deposit::new(ras.x0, ras.y0, ras.w, ras.h);
    if let Kind::Watercolor { .. } = m.kind {
        // Watercolor shades to [edge distance, pigment]; far pixels are outside.
        dep.data.iter_mut().for_each(|d| d[0] = f32::INFINITY);
    }
    let pad = m.pad() + 0.5;
    let (ox, oy) = ((layer.origin.0 * layer.density) as f32, (layer.origin.1 * layer.density) as f32);
    let soft = paper.soft();
    doodla_core::par::rows_mut(&mut dep.data, ras.w, |ry, row| {
        let cells = &ras.cells[ry * ras.w..(ry + 1) * ras.w];
        let y = (ras.y0 + ry) as f32 + 0.5;
        for (k, (out, cell)) in row.iter_mut().zip(cells).enumerate() {
            if !(cell[0] < pad) {
                continue;
            }
            let x = (ras.x0 + k) as f32 + 0.5;
            let a = track.attrs(cell[1]);
            let px =
                Px { gx: x + ox, gy: y + oy, sd: cell[0], v: cell[2], a, len: track.len, h: paper.height(x, y), soft };
            *out = m.shade(&px, seed);
        }
    });
    dep
}

/// Draws `strokes` with medium `m` onto `layer`. Each stroke is laid down in order;
/// watercolor strokes given together are wet together and merge.
pub fn draw(layer: &mut Layer, m: &Medium, strokes: &[StrokeIn], hand: &Hand, paper: &Paper) {
    if let Kind::Watercolor { .. } = m.kind {
        watercolor(layer, m, strokes, hand, paper);
        return;
    }
    let (lw, lh) = (layer.width, layer.height);
    let tip = m.tip();
    let pad = m.pad();
    let shared: &Layer = layer;
    let deps: Vec<Option<Deposit>> = doodla_core::par::map(strokes.len(), |i| {
        let t = track_for(shared, m, hand, &strokes[i], i)?;
        let ras = raster::rasterize(&t, tip, pad, lw, lh)?;
        let seed = hash(hand.seed, &[i as i64, 0x5ade]);
        let mut dep = shade(m, &t, &ras, paper, shared, seed);
        if let Kind::Brush { gouache: false, water, .. } = m.kind {
            let bleed = water * water * m.size_px * 0.12 + m.absorb * water * 0.004 * m.ppi;
            if bleed > 0.3 {
                bleed_out(&mut dep, bleed, 0.45 * water);
            }
        }
        Some(dep)
    });
    let comp = m.comp();
    for dep in deps.into_iter().flatten() {
        composite::apply(layer, &dep, comp);
    }
}

/// Wet ink spreading into the paper: a soft halo under the mark.
fn bleed_out(dep: &mut Deposit, sigma: f32, strength: f32) {
    let mut halo: Vec<f32> = dep.data.iter().map(|d| d[0]).collect();
    gaussian_planes::<1>(&mut halo, dep.w, dep.h, sigma, sigma, Edge::Transparent);
    for (d, h) in dep.data.iter_mut().zip(halo) {
        d[0] = d[0].max(h * strength);
    }
}

/// Parameters of the wet pipeline.
#[derive(Clone, Copy, Debug)]
pub struct Wet {
    /// Water 0..1.
    pub water: f32,
    /// Granulation 0..1.
    pub granulation: f32,
    /// Wet-edge darkening 0..1.
    pub edge: f32,
    /// Into wet paper.
    pub wet: bool,
    /// Typical brush radius in pixels (sets the bleed scale).
    pub r_px: f32,
}

/// The watercolor pipeline over a box: `water` (where the paper is wet, 0..1) and
/// `pigment` (how much pigment the water carries) become a dye density with a dark
/// drying edge, granulation in the paper's valleys and soft bleeding when wet.
#[allow(clippy::too_many_arguments)]
pub fn wet_layer(
    layer: &mut Layer,
    m: &Medium,
    w: &Wet,
    x0: usize,
    y0: usize,
    bw: usize,
    bh: usize,
    mut water: Vec<f32>,
    mut pig: Vec<f32>,
    inside: Option<Vec<f32>>,
    paper: &Paper,
    seed: u64,
) {
    let ppi = m.ppi;
    let mut inside = inside;
    if w.wet {
        let s = (0.35 + 0.65 * w.water) * w.r_px * 0.9 + 0.01 * ppi;
        gaussian_planes::<1>(&mut water, bw, bh, s, s, Edge::Transparent);
        gaussian_planes::<1>(&mut pig, bw, bh, s, s, Edge::Transparent);
        inside = None;
    } else {
        let s = 0.5 + w.water * w.water * 0.006 * ppi;
        if s > 0.9 {
            gaussian_planes::<1>(&mut pig, bw, bh, s, s, Edge::Transparent);
        }
    }
    // The drying edge: pigment carried outward to where the water stops. With the
    // distance to the edge known it is exact; otherwise a blur finds the edge.
    let se = (0.006 + 0.016 * w.water) * ppi + 0.7;
    let wide = match &inside {
        Some(_) => Vec::new(),
        None => {
            let mut wide = water.clone();
            gaussian_planes::<1>(&mut wide, bw, bh, se, se, Edge::Transparent);
            wide
        }
    };
    let edge = if w.wet { w.edge * 0.25 } else { w.edge };
    let n = Noise::new(seed ^ 0x6e7a);
    let (ox, oy) = ((layer.origin.0 * layer.density) as f32, (layer.origin.1 * layer.density) as f32);
    let mut dep = Deposit::new(x0, y0, bw, bh);
    let soft = paper.soft();
    let lighten = 1.3 - 0.8 * w.water;
    doodla_core::par::rows_mut(&mut dep.data, bw, |ry, row| {
        let y = (y0 + ry) as f32 + 0.5;
        for (k, out) in row.iter_mut().enumerate() {
            let i = ry * bw + k;
            let p = pig[i];
            if p <= 1e-5 {
                continue;
            }
            let x = (x0 + k) as f32 + 0.5;
            let rim = match &inside {
                Some(d) => 0.32 * (-d[i].max(0.0) / se).exp() * water[i],
                None => (water[i] - wide[i]).max(0.0) * water[i],
            };
            let h = paper.height(x, y);
            let (ix, iy) = ((x + ox) / ppi, (y + oy) / ppi);
            let floc = n.gradient2((ix / 0.025) as f64, (iy / 0.025) as f64);
            let clump = 0.5 + 0.5 * n.gradient2((ix / 0.09) as f64 + 4.0, (iy / 0.09) as f64);
            // Granulation: pigment settles into the paper's valleys in clumps; less
            // visible where the grain is finer than a pixel.
            let valley = (0.5 - h) * 2.0 * (1.0 - soft * 2.0).max(0.0);
            let gran = (1.0 + w.granulation * ((0.35 + 0.9 * clump) * valley + 0.4 * floc)).max(0.0);
            let d = p * (1.0 + edge * 7.0 * rim) * gran * lighten;
            *out = [d, 0.0];
        }
    });
    composite::apply(layer, &dep, Comp::Dye(m.color));
}

fn watercolor(layer: &mut Layer, m: &Medium, strokes: &[StrokeIn], hand: &Hand, paper: &Paper) {
    let Kind::Watercolor { water, granulation, edge, wet, .. } = m.kind else { return };
    let (lw, lh) = (layer.width, layer.height);
    let r_px = m.size_px * 0.5;
    let extra = if wet { ((0.35 + 0.65 * water) * r_px * 0.9 + 0.01 * m.ppi) * 3.0 } else { 0.0 };
    let pad = m.pad() + extra + (0.006 + 0.01 * water) * m.ppi * 2.0;
    let shared: &Layer = layer;
    let parts: Vec<Option<Deposit>> = doodla_core::par::map(strokes.len(), |i| {
        let t = track_for(shared, m, hand, &strokes[i], i)?;
        let ras = raster::rasterize(&t, Tip::Round, pad, lw, lh)?;
        let seed = hash(hand.seed, &[i as i64, 0x5ade]);
        Some(shade(m, &t, &ras, paper, shared, seed))
    });
    let parts: Vec<Deposit> = parts.into_iter().flatten().collect();
    if parts.is_empty() {
        return;
    }
    let x0 = parts.iter().map(|d| d.x0).min().unwrap();
    let y0 = parts.iter().map(|d| d.y0).min().unwrap();
    let x1 = parts.iter().map(|d| d.x0 + d.w).max().unwrap();
    let y1 = parts.iter().map(|d| d.y0 + d.h).max().unwrap();
    let (bw, bh) = (x1 - x0, y1 - y0);
    let mut sd = vec![f32::INFINITY; bw * bh];
    let mut pig = vec![0.0f32; bw * bh];
    for d in &parts {
        for ry in 0..d.h {
            let o = (d.y0 - y0 + ry) * bw + (d.x0 - x0);
            for k in 0..d.w {
                let [e, pg] = d.data[ry * d.w + k];
                let b = pig[o + k];
                sd[o + k] = sd[o + k].min(e);
                pig[o + k] = b.max(pg) + 0.25 * b.min(pg);
            }
        }
    }
    let wat: Vec<f32> = sd.iter().map(|&e| (0.5 - e).clamp(0.0, 1.0)).collect();
    let inside: Vec<f32> = sd.iter().map(|&e| -e).collect();
    let w = Wet { water, granulation, edge, wet, r_px };
    wet_layer(layer, m, &w, x0, y0, bw, bh, wat, pig, Some(inside), paper, hand.seed);
}
