//! Drawing strokes with a medium: tracks, rasters, deposits, compositing, and the wet
//! pipeline shared by watercolor strokes and washes.

use crate::composite::{self, Comp, Deposit};
use crate::input::{PerPoint, StrokeIn};
use crate::media::{Kind, Medium, Px, add_halo, log_t};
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
    /// The document rectangle (document units) paths are trimmed to, besides the
    /// layer, so a region of the document samples each path exactly as the whole
    /// document does. `None` trims to the layer alone.
    pub doc: Option<doodla_core::Rect>,
    /// Tilt level (side of a pencil or stick).
    pub tilt: f32,
    /// Seed.
    pub seed: u64,
}

#[inline]
fn smoothstep(a: f32, b: f32, x: f32) -> f32 {
    let t = ((x - a) / (b - a)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Builds stroke `i`'s track, sampling only the part of the path that can reach the
/// layer: within `pad` pixels of a mark, plus room for the widest tip, smoothing and
/// tremor.
fn track_for(
    layer: &Layer,
    m: &Medium,
    hand: &Hand,
    s: &StrokeIn,
    i: usize,
    pad: f32,
) -> doodla_core::Result<Option<Track>> {
    let size = m.size_px as f64;
    let ppi = m.ppi as f64;
    let margin = pad as f64
        + 3.5 * size
        + 2.5 * hand.smooth as f64 * (1.5 * size + 0.03 * ppi)
        + hand.wobble as f64 * (0.7 * size + 0.013 * ppi)
        + 4.0;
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
        clip: Some(trim_box(layer, hand.doc, margin)),
    };
    let Some(mut t) = path::build(s, hand.pressure.list(i), &o, |q| m.radius(q))? else { return Ok(None) };
    let len = t.len;
    m.finish_radii(&mut t.pts, len);
    // Flat edges thinner than can be drawn are handled by the medium (`flat_fade`).
    if m.tip() == Tip::Round {
        path::hairline(&mut t, m.min_r());
    }
    Ok(Some(t))
}

/// Shades a raster into a deposit.
/// The box (layer pixels) a path is trimmed to: the layer, and the document when
/// given, grown by `margin`. Trimming only saves work; what is kept is sampled from
/// where the trimmed path starts, so the box must not depend on a region's edges.
pub fn trim_box(layer: &Layer, doc: Option<doodla_core::Rect>, margin: f64) -> [f64; 4] {
    let (mut x0, mut y0, mut x1, mut y1) = (0.0, 0.0, layer.width as f64, layer.height as f64);
    if let Some(r) = doc {
        let d = layer.density;
        let (dx0, dy0) = ((r.x - layer.origin.0) * d, (r.y - layer.origin.1) * d);
        x0 = f64::min(x0, dx0);
        y0 = f64::min(y0, dy0);
        x1 = f64::max(x1, dx0 + r.w * d);
        y1 = f64::max(y1, dy0 + r.h * d);
    }
    [x0 - margin, y0 - margin, x1 + margin, y1 + margin]
}

fn shade(m: &Medium, track: &Track, ras: &Raster, paper: &Paper, layer: &Layer, seed: u64) -> Deposit {
    let mut dep = Deposit::new(ras.x0, ras.y0, ras.w, ras.h);
    if let Kind::Watercolor { .. } = m.kind {
        // Watercolor shades to [edge distance, pigment]; far pixels are outside.
        dep.data.iter_mut().for_each(|d| d[0] = f32::INFINITY);
    }
    let pad = m.pad() + 0.5;
    let (ox, oy) = ((layer.origin.0 * layer.density) as f32, (layer.origin.1 * layer.density) as f32);
    let soft = paper.soft();
    let soft_f = paper.soft_fine();
    doodla_core::par::rows_mut(&mut dep.data, ras.w, |ry, row| {
        let cells = &ras.cells[ry * ras.w..(ry + 1) * ras.w];
        let y = (ras.y0 + ry) as f32 + 0.5;
        for (k, (out, cell)) in row.iter_mut().zip(cells).enumerate() {
            if !(cell[0] < pad) {
                continue;
            }
            let x = (ras.x0 + k) as f32 + 0.5;
            let mut a = track.attrs(cell[1]);
            a.s += track.s0;
            let (h, hf) = paper.tooth2(x, y);
            let px = Px {
                gx: x + ox,
                gy: y + oy,
                sd: cell[0],
                v: cell[2],
                a,
                len: track.len,
                h,
                hf,
                absorb: paper.absorbency(x, y),
                soft,
                soft_f,
            };
            *out = m.shade(&px, seed);
        }
    });
    dep
}

/// Most raster cells held at once while drawing a batch of strokes: strokes are
/// rasterized and shaded in groups up to this size, then composited in order.
const BATCH_CELLS: usize = 1 << 23;

/// Builds every stroke's track, in parallel.
fn tracks(
    layer: &Layer,
    m: &Medium,
    hand: &Hand,
    strokes: &[StrokeIn],
    pad: f32,
) -> doodla_core::Result<Vec<Option<Track>>> {
    hand.pressure.check(strokes, "pressure")?;
    doodla_core::par::map(strokes.len(), |i| track_for(layer, m, hand, &strokes[i], i, pad)).into_iter().collect()
}

/// Pixels of the layer a track's raster can cover.
fn cells(t: &Track, pad: f32, lw: usize, lh: usize) -> usize {
    let (x0, y0, x1, y1) = t.bounds(pad + 2.0);
    let w = (x1.ceil().min(lw as f32) - x0.floor().max(0.0)).max(0.0);
    let h = (y1.ceil().min(lh as f32) - y0.floor().max(0.0)).max(0.0);
    (w * h) as usize
}

/// Splits tracks into consecutive groups of at most [`BATCH_CELLS`] raster cells.
fn batches(tracks: &[Option<Track>], pad: f32, lw: usize, lh: usize) -> Vec<std::ops::Range<usize>> {
    let mut out = Vec::new();
    let (mut start, mut acc) = (0, 0usize);
    for (i, t) in tracks.iter().enumerate() {
        let c = t.as_ref().map(|t| cells(t, pad, lw, lh)).unwrap_or(0);
        if i > start && acc + c > BATCH_CELLS {
            out.push(start..i);
            start = i;
            acc = 0;
        }
        acc += c;
    }
    if start < tracks.len() {
        out.push(start..tracks.len());
    }
    out
}

/// Draws `strokes` with medium `m` onto `layer`. Each stroke is laid down in order;
/// watercolor strokes given together are wet together and merge.
pub fn draw(
    layer: &mut Layer,
    m: &Medium,
    strokes: &[StrokeIn],
    hand: &Hand,
    paper: &Paper,
) -> doodla_core::Result<()> {
    if m.size_px <= 0.0 || strokes.is_empty() {
        return Ok(());
    }
    if let Kind::Watercolor { .. } = m.kind {
        return watercolor(layer, m, strokes, hand, paper);
    }
    let (lw, lh) = (layer.width, layer.height);
    let tip = m.tip();
    let pad = m.pad();
    let max_ab = paper.max_absorbency();
    let comp = m.comp();
    let tracks = tracks(layer, m, hand, strokes, pad)?;
    for range in batches(&tracks, pad, lw, lh) {
        let shared: &Layer = layer;
        let deps: Vec<Option<Deposit>> = doodla_core::par::map(range.len(), |j| {
            let i = range.start + j;
            let t = tracks[i].as_ref()?;
            let ras = raster::rasterize(t, tip, pad, lw, lh)?;
            let seed = hash(hand.seed, &[i as i64, 0x5ade]);
            let mut dep = shade(m, t, &ras, paper, shared, seed);
            if let Kind::Brush { gouache: false, water, .. } = m.kind {
                let bleed = water * water * m.size_px * 0.10 + max_ab * (0.010 * m.ppi + 1.0) * (0.50 + 0.50 * water);
                if bleed > 0.35 && (max_ab > 0.04 || water > 0.15) {
                    bleed_out(&mut dep, bleed, water, m, paper, shared, seed);
                }
            }
            Some(dep)
        });
        for dep in deps.into_iter().flatten() {
            composite::apply(layer, &dep, comp);
        }
    }
    Ok(())
}

/// Wet sumi ink bleeding softly into absorbent paper (`nijimi`), driven per pixel by
/// the sheet's absorbency and modulated by fine paper fibers.
fn bleed_out(dep: &mut Deposit, sigma: f32, water: f32, m: &Medium, paper: &Paper, layer: &Layer, seed: u64) {
    let ppi = m.ppi;
    let l = log_t(m.color);
    // The ink the paper can draw from: density times coverage, spread by the blur.
    let mut halo: Vec<f32> = dep.data.iter().map(|d| d[0] * d[1]).collect();
    gaussian_planes::<1>(&mut halo, dep.w, dep.h, sigma, sigma, Edge::Extend);
    let n = Noise::new(seed ^ 0x411b);
    let (ox, oy) = ((layer.origin.0 * layer.density) as f32, (layer.origin.1 * layer.density) as f32);
    let (x0, y0, w) = (dep.x0, dep.y0, dep.w);
    doodla_core::par::rows_mut(&mut dep.data, w, |ry, row| {
        let y = (y0 + ry) as f32 + 0.5;
        let hrow = &halo[ry * w..(ry + 1) * w];
        for (k, (d, &h)) in row.iter_mut().zip(hrow).enumerate() {
            if h <= 1e-4 {
                continue;
            }
            let x = (x0 + k) as f32 + 0.5;
            let ab = paper.absorbency(x, y);
            let (ix, iy) = ((x + ox) / ppi, (y + oy) / ppi);
            let fiber = 0.50 + 0.50 * (0.5 + 0.5 * n.gradient2((ix / 0.016) as f64, (iy / 0.016) as f64));
            let strength = (0.28 * ab + 0.28 * water * (0.35 + 0.65 * ab)) * fiber;
            *d = add_halo(d[0], d[1], h * strength, l);
        }
    });
}

/// Bilinear lookup into a single-channel `bw x bh` buffer, returning 0 outside.
#[inline]
fn sample_buf(buf: &[f32], bw: usize, bh: usize, x: f32, y: f32) -> f32 {
    if x < 0.0 || y < 0.0 || x >= (bw - 1) as f32 || y >= (bh - 1) as f32 {
        let ix = (x.round() as isize).clamp(0, bw as isize - 1) as usize;
        let iy = (y.round() as isize).clamp(0, bh as isize - 1) as usize;
        return buf[iy * bw + ix];
    }
    let x0 = x as usize;
    let y0 = y as usize;
    let fx = x - x0 as f32;
    let fy = y - y0 as f32;
    let i00 = y0 * bw + x0;
    let a = buf[i00] + (buf[i00 + 1] - buf[i00]) * fx;
    let b = buf[i00 + bw] + (buf[i00 + bw + 1] - buf[i00 + bw]) * fx;
    a + (b - a) * fy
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
/// `pigment` (how much pigment the water carries) become a smooth, luminous dye density
/// with pigment gathering at the drying edge, subtle granulation following the paper's
/// `height` Field, occasional organic backruns on wet washes, and capillary wet-in-wet
/// blooms when painted into wet paper.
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
    let mut wet_sigma = 0.0f32;
    // Edges extend past the box: where it is cut by the layer's edge, the water and
    // pigment beyond the layer are taken to continue rather than stop.
    if w.wet {
        let s = (0.35 + 0.65 * w.water) * w.r_px * 0.85 + 0.01 * ppi;
        wet_sigma = s;
        gaussian_planes::<1>(&mut water, bw, bh, s, s, Edge::Extend);
        gaussian_planes::<1>(&mut pig, bw, bh, s, s, Edge::Extend);
        inside = None;
    } else {
        // On dry paper `pig` is pigment times water cover; the shading wants the
        // pigment's density where there is water, with the cover kept apart.
        let s = 0.5 + w.water * w.water * 0.005 * ppi;
        let cover = if s > 0.9 {
            gaussian_planes::<1>(&mut pig, bw, bh, s, s, Edge::Extend);
            let mut c = water.clone();
            gaussian_planes::<1>(&mut c, bw, bh, s, s, Edge::Extend);
            c
        } else {
            water.clone()
        };
        for (p, c) in pig.iter_mut().zip(&cover) {
            *p = if *c > 1e-3 { *p / *c } else { 0.0 };
        }
    }
    // The drying edge: pigment carried outward to where the water stops. With the
    // distance to the edge known it is exact; otherwise a blur finds the edge.
    let se = (0.007 + 0.018 * w.water) * ppi + 0.8;
    let wide = match &inside {
        Some(_) => Vec::new(),
        None => {
            let mut wide = water.clone();
            gaussian_planes::<1>(&mut wide, bw, bh, se, se, Edge::Extend);
            wide
        }
    };
    let edge_base = if w.wet { w.edge * 0.20 } else { w.edge };
    let n = Noise::new(seed ^ 0x6e7a);
    let (ox, oy) = ((layer.origin.0 * layer.density) as f32, (layer.origin.1 * layer.density) as f32);
    let mut dep = Deposit::new(x0, y0, bw, bh);
    let soft = paper.soft();
    // Luminous interior transparency so glazing layers read as glowing transparent overlays.
    let lighten = (0.98 - 0.50 * w.water).max(0.32);
    let backrun_on = !w.wet && w.water > 0.30 && w.edge > 0.10;
    let backrun_str = if backrun_on { smoothstep(0.30, 0.78, w.water) * w.edge } else { 0.0 };

    doodla_core::par::rows_mut(&mut dep.data, bw, |ry, row| {
        let y = (y0 + ry) as f32 + 0.5;
        for (k, out) in row.iter_mut().enumerate() {
            let i = ry * bw + k;
            let x = (x0 + k) as f32 + 0.5;
            let (ix, iy) = ((x + ox) / ppi, (y + oy) / ppi);
            let ab = paper.absorbency(x, y);

            // Wet-in-wet blooms feather organically along capillary channels instead of
            // blurring into uniform circular puffs.
            let (p, wat_v) = if w.wet {
                if pig[i] <= 1e-6 && water[i] <= 1e-6 {
                    continue;
                }
                let amp = wet_sigma * (0.48 + 0.30 * ab);
                let dx = (0.65 * n.gradient2((ix / 0.13) as f64 + 3.1, (iy / 0.13) as f64 - 1.7)
                    + 0.35 * n.gradient2((ix / 0.042) as f64 + 8.4, (iy / 0.042) as f64 + 2.3))
                    * amp;
                let dy = (0.65 * n.gradient2((ix / 0.13) as f64 - 5.2, (iy / 0.13) as f64 + 6.9)
                    + 0.35 * n.gradient2((ix / 0.042) as f64 - 4.1, (iy / 0.042) as f64 - 7.5))
                    * amp;
                let sx = k as f32 + dx;
                let sy = ry as f32 + dy;
                (sample_buf(&pig, bw, bh, sx, sy), sample_buf(&water, bw, bh, sx, sy))
            } else {
                (pig[i], water[i])
            };
            if p <= 1e-5 {
                continue;
            }
            let h = paper.relief(x, y);

            // Drying edge: pigment migrates from the wash interior toward the perimeter,
            // modulated gently around the edge and softened slightly by local absorbency.
            let rim = match &inside {
                Some(d) => 0.30 * (-d[i].max(0.0) / se).exp() * wat_v,
                None => (wat_v - wide[i]).max(0.0) * wat_v,
            };
            let edge_var = 0.72 + 0.56 * (0.5 + 0.5 * n.gradient2((ix / 0.22) as f64 + 1.3, (iy / 0.22) as f64 - 2.7));
            let edge_ab = (1.16 - 0.48 * ab).clamp(0.6, 1.2);
            let edge_eff = edge_base * edge_ab;
            // Subtle coffee-ring depletion inside the wash keeps the belly luminous.
            let rim_factor = (1.0 - 0.14 * edge_eff) + edge_eff * 5.6 * rim * edge_var;

            // Subtle granulation: pigment settles gently into the paper's actual height
            // valleys in soft clusters, never harsh cellular noise.
            let valley = (0.5 - h) * 2.0 * (1.0 - soft * 1.4).max(0.0);
            let clump = 0.65 + 0.35 * (0.5 + 0.5 * n.gradient2((ix / 0.18) as f64 + 4.0, (iy / 0.18) as f64));
            let gran = (1.0 + w.granulation * (0.34 + 0.24 * w.water) * clump * valley).clamp(0.58, 1.50);

            // Occasional organic backruns where wetter water pushes into damp pigment:
            // a soft pale interior lobe bordered by a delicate valley-following tideline.
            let mut backrun = 1.0f32;
            if backrun_on {
                let inner = (1.0 - rim * 2.4).clamp(0.0, 1.0);
                if inner > 0.01 {
                    let bwarp =
                        n.gradient2((ix / 0.22) as f64 - 7.3, (iy / 0.22) as f64 + 3.1) * 0.32 + (0.5 - h) * 0.18;
                    let bf =
                        n.gradient2((ix / 0.56) as f64 + 13.7 + bwarp as f64, (iy / 0.56) as f64 - 9.2 - bwarp as f64);
                    let pale = -0.26 * smoothstep(0.35, 0.52, bf);
                    let tideline = 0.44 * (-((bf - 0.36) / 0.026).powi(2)).exp() * (0.65 + 0.75 * (0.5 - h).max(0.0));
                    backrun = (1.0 + backrun_str * inner * (pale + tideline)).clamp(0.62, 1.55);
                }
            }

            // Wet-in-wet blooms gather subtly into feathery dendritic fringes at the rim.
            let bloom_mod = if w.wet {
                let cap = 0.5
                    + 0.5
                        * (0.65 * n.gradient2((ix / 0.11) as f64 + 2.1, (iy / 0.11) as f64 - 5.4)
                            + 0.35 * n.gradient2((ix / 0.035) as f64, (iy / 0.035) as f64));
                let outer = (1.0 - wat_v).clamp(0.0, 1.0);
                (1.0 + outer * (cap - 0.42) * (0.75 + 0.50 * ab) + outer * (0.5 - h) * 0.36).clamp(0.20, 1.65)
            } else {
                1.0
            };

            let soak = 0.92 + 0.20 * ab;
            let d = p * rim_factor * gran * backrun * bloom_mod * soak * lighten;
            // Wet paint is resolved and covers its pixels; on dry paper the water's
            // cover is the coverage.
            *out = [d.max(0.0), if w.wet { 1.0 } else { wat_v.clamp(0.0, 1.0) }];
        }
    });
    composite::apply(layer, &dep, Comp::Dye(m.color));
}

fn watercolor(
    layer: &mut Layer,
    m: &Medium,
    strokes: &[StrokeIn],
    hand: &Hand,
    paper: &Paper,
) -> doodla_core::Result<()> {
    let Kind::Watercolor { water, granulation, edge, wet, .. } = m.kind else { return Ok(()) };
    let (lw, lh) = (layer.width, layer.height);
    let r_px = m.size_px * 0.5;
    let extra = if wet { ((0.35 + 0.65 * water) * r_px * 0.85 + 0.01 * m.ppi) * 3.0 } else { 0.0 };
    let pad = m.pad() + extra + (0.007 + 0.012 * water) * m.ppi * 2.0;
    let tracks = tracks(layer, m, hand, strokes, pad)?;
    let shared: &Layer = layer;
    let parts: Vec<Option<Deposit>> = doodla_core::par::map(strokes.len(), |i| {
        let t = tracks[i].as_ref()?;
        let ras = raster::rasterize(t, Tip::Round, pad, lw, lh)?;
        let seed = hash(hand.seed, &[i as i64, 0x5ade]);
        Some(shade(m, t, &ras, paper, shared, seed))
    });
    let parts: Vec<Deposit> = parts.into_iter().flatten().collect();
    if parts.is_empty() {
        return Ok(());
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
    Ok(())
}
