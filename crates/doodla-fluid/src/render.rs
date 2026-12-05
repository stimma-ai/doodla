//! Drawing the liquid onto a layer, wet or dried.
//!
//! The simulation grid is fixed in document units; the picture is reconstructed
//! smoothly at the layer's own density so previews and finals agree without showing
//! the underlying simulation grid:
//!
//! - **Edges** are reconstructed as a smooth C^2 cubic B-spline implicit surface
//!   from the continuous thickness/presence field, with gradient-normalized
//!   antialiased edges (~1.5 px wide at any density or angle) and band-limited
//!   contact-line roughness.
//! - **Wet paper feathering, blooms, and backruns** are driven directly by the
//!   paper's `height` and `absorbency` fields, local wetness, and the simulation's
//!   backrun front field (`tide`), producing fine branching fibrous tendrils,
//!   uneven interior pooling, darker stopping rings, and cauliflower-edged backruns
//!   with crinkled tide lines.
//! - **Color** is Kubelka-Munk: absorption and scattering per millimeter, plus
//!   stain held in the paper, coffee-ring drying, and granulation in paper valleys.
//! - **Relief & glossy beads**: when the film has visible thickness or is wet, a
//!   fast cut-cell multigrid screened-Poisson solver reconstructs a mirror-smooth
//!   3D dome/meniscus profile directly from the output-resolution sub-pixel signed
//!   distance field, turning small drops into round spherical domes with clean
//!   specular highlights while preserving thick drip heads, thin trails, and brush
//!   ridges.

use crate::liquid::{
    NP, P_ADV, P_FX, P_FY, P_GLOSS, P_GRAN, P_K, P_LC, P_RING, P_S, P_SLOT, P_SNAP, P_SOLID, P_TRAVEL, SLOTS,
    km_reflect,
};
use crate::sim::{SS, Sim};
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::distance::{
    Edge as DistEdge, signed_distance as core_sdf, signed_distance_bounded as core_sdf_bounded,
};
use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::{Field, Layer, Rect, color, par};
use doodla_relief::light::{ReliefTerms, apply_terms_linear};
use doodla_relief::surface::Environment;
use doodla_relief::{Light, ReliefShading, relief_terms};

/// Channels per cell in the prepared concentration buffer: the carried quantities
/// plus the ring catchment `A` (mm).
const CC: usize = NP + 1;
/// Width of the dried edge band, mm.
const RING_MM: f32 = 0.3;
/// Optical depth at which dye saturates: paper holds only so much dye, so pools
/// deepen toward the ink's own masstone instead of going black.
const DYE_SAT: f32 = 3.5;
/// Thickness (mm) at which a cell reads as fully covered.
const H_VIS: f32 = 0.006;
/// Thickest film (mm) at which relief lighting starts to fade in, and where it is full.
const LIT_FROM: f32 = 0.01;
const LIT_FULL: f32 = 0.03;
/// Stain amount (absorption plus scattering optical depth) that reads as stained.
const S_VIS: f32 = 0.012;

/// How to draw.
#[derive(Clone, Copy, Debug)]
pub struct DrawOpts {
    /// Draw the dried result (true) or the liquid as it is now.
    pub dry: bool,
    /// Multiplies the dried edge rings.
    pub ring: f32,
    /// Relief exaggeration for lighting; 0 draws flat.
    pub relief: f32,
    /// Overrides every liquid's gloss.
    pub gloss: Option<f32>,
    /// The light.
    pub light: Light,
    /// The surroundings seen in glossy reflections.
    pub env: Environment,
}

/// What drawing returns besides the pixels.
pub struct Drawn {
    /// Thickness of the dried (or wet) film in document units, on the layer grid.
    pub height: Field,
    /// Where liquid or stain is, 0..1, on the layer grid.
    pub coverage: Field,
}

/// One row of pixels with its height, optional gloss and coverage rows.
type RowSet<'a> = (&'a mut [f32], (&'a mut [f32], (Option<&'a mut [f32]>, &'a mut [f32])));

/// The grid quantities prepared for sampling.
struct Prep {
    nx: usize,
    ny: usize,
    /// Smoothly extended thickness (mm) for Kubelka-Munk optical depth.
    h: Vec<f32>,
    /// Smooth non-vanishing plateau thickness (mm) for 3D convex dome/meniscus relief.
    h_plat: Vec<f32>,
    /// Presence of liquid, 0..1.
    pres: Vec<f32>,
    /// Carried quantities per mm, extended past each spot, plus the catchment.
    conc: Vec<f32>,
    /// Broadly smoothed slot shares (`SLOTS` channels interleaved) for pour cells/lacing.
    slot_wide: Vec<f32>,
    /// Paper water, 0..1 of saturation.
    water: Vec<f32>,
    /// Presence of stain, 0..1 (empty if no stain).
    spres: Vec<f32>,
    /// How sharp the stain's edge is, 0 soft to 1 crisp (empty if no stain).
    ssharp: Vec<f32>,
    /// Stain amounts, extended past each stained spot (empty if no stain).
    stain: Vec<f32>,
    /// Ring catchment (mm) for stains (empty if no stain).
    catchment: Vec<f32>,
    /// Pigment (liquid and stain) relative to the most within ~2.5 mm, 0..1.
    fringe: Vec<f32>,
    /// Smoothed wet-paper backrun / front-stop tide field (empty if no wet paper).
    tide: Vec<f32>,
    /// Coarse activity mask (1 if any liquid, stain, or wet paper within 2 cells).
    active: Vec<u8>,
    /// True if there is any stain on the sheet.
    has_stain: bool,
    /// True if there is any wet paper on the sheet.
    has_water: bool,
    /// True if any liquid has a nonzero ring tendency.
    has_ring: bool,
    /// True if multi-liquid immiscible pour marbling/cells can occur.
    has_pour_marble: bool,
    /// True if only one uniform liquid exists and there is no stain (fast path).
    uniform_q: Option<[f32; NP]>,
    /// Representative capillary length (mm) for the dome/meniscus solver.
    lc_mm: f32,
}

#[inline]
fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Bilinear sample of channel `ch` of a `stride`-interleaved grid.
#[inline]
fn bilinear(d: &[f32], nx: usize, ny: usize, stride: usize, ch: usize, gx: f64, gy: f64) -> f32 {
    let x0 = gx.floor();
    let y0 = gy.floor();
    let (tx, ty) = ((gx - x0) as f32, (gy - y0) as f32);
    let cl = |v: f64, n: usize| (v as isize).clamp(0, n as isize - 1) as usize;
    let (i0, i1) = (cl(x0, nx), cl(x0 + 1.0, nx));
    let (j0, j1) = (cl(y0, ny), cl(y0 + 1.0, ny));
    let at = |i: usize, j: usize| d[(j * nx + i) * stride + ch];
    let a = at(i0, j0) + (at(i1, j0) - at(i0, j0)) * tx;
    let b = at(i0, j1) + (at(i1, j1) - at(i0, j1)) * tx;
    a + (b - a) * ty
}

/// Bilinear weights and indices, for sampling many channels at one point.
#[derive(Clone, Copy)]
struct Taps {
    k: [usize; 4],
    w: [f32; 4],
}

impl Taps {
    #[inline]
    fn new(nx: usize, ny: usize, gx: f64, gy: f64) -> Self {
        let x0 = gx.floor();
        let y0 = gy.floor();
        let (tx, ty) = ((gx - x0) as f32, (gy - y0) as f32);
        let cl = |v: f64, n: usize| (v as isize).clamp(0, n as isize - 1) as usize;
        let (i0, i1) = (cl(x0, nx), cl(x0 + 1.0, nx));
        let (j0, j1) = (cl(y0, ny), cl(y0 + 1.0, ny));
        Self {
            k: [j0 * nx + i0, j0 * nx + i1, j1 * nx + i0, j1 * nx + i1],
            w: [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty],
        }
    }

    #[inline]
    fn get(&self, d: &[f32], stride: usize, ch: usize) -> f32 {
        self.w[0] * d[self.k[0] * stride + ch]
            + self.w[1] * d[self.k[1] * stride + ch]
            + self.w[2] * d[self.k[2] * stride + ch]
            + self.w[3] * d[self.k[3] * stride + ch]
    }
}

/// Uniform cubic B-spline basis weights and derivatives for `t` in `0..1`.
#[inline(always)]
fn bspline_weights(t: f32) -> ([f32; 4], [f32; 4]) {
    let t2 = t * t;
    let t3 = t2 * t;
    let om = 1.0 - t;
    let w = [
        (1.0 / 6.0) * om * om * om,
        (1.0 / 6.0) * (3.0 * t3 - 6.0 * t2 + 4.0),
        (1.0 / 6.0) * (-3.0 * t3 + 3.0 * t2 + 3.0 * t + 1.0),
        (1.0 / 6.0) * t3,
    ];
    let dw = [-0.5 * om * om, 0.5 * (3.0 * t2 - 4.0 * t), 0.5 * (-3.0 * t2 + 2.0 * t + 1.0), 0.5 * t2];
    (w, dw)
}

/// C^2 uniform cubic B-spline sample of a single-channel grid (non-negative, zero
/// ringing, strongly isotropic — eliminates square-grid stair-stepping).
#[inline]
fn bspline(d: &[f32], nx: usize, ny: usize, gx: f64, gy: f64) -> f32 {
    let x0 = gx.floor();
    let y0 = gy.floor();
    let (wx, _) = bspline_weights((gx - x0) as f32);
    let (wy, _) = bspline_weights((gy - y0) as f32);
    let (i, j) = (x0 as isize, y0 as isize);
    let ix = [
        (i - 1).clamp(0, nx as isize - 1) as usize,
        i.clamp(0, nx as isize - 1) as usize,
        (i + 1).clamp(0, nx as isize - 1) as usize,
        (i + 2).clamp(0, nx as isize - 1) as usize,
    ];
    let mut acc = 0.0;
    for (dj, &wj) in wy.iter().enumerate() {
        let jj = (j + dj as isize - 1).clamp(0, ny as isize - 1) as usize;
        let row = &d[jj * nx..(jj + 1) * nx];
        let r = wx[0] * row[ix[0]] + wx[1] * row[ix[1]] + wx[2] * row[ix[2]] + wx[3] * row[ix[3]];
        acc += wj * r;
    }
    acc
}

/// Uniform cubic B-spline value AND analytic gradient `(val, d/dgx, d/dgy)` in grid
/// cell units, for gradient-normalized implicit-surface antialiasing.
#[inline]
fn bspline_val_grad(d: &[f32], nx: usize, ny: usize, gx: f64, gy: f64) -> (f32, f32, f32) {
    let x0 = gx.floor();
    let y0 = gy.floor();
    let (wx, dwx) = bspline_weights((gx - x0) as f32);
    let (wy, dwy) = bspline_weights((gy - y0) as f32);
    let (i, j) = (x0 as isize, y0 as isize);
    let ix = [
        (i - 1).clamp(0, nx as isize - 1) as usize,
        i.clamp(0, nx as isize - 1) as usize,
        (i + 1).clamp(0, nx as isize - 1) as usize,
        (i + 2).clamp(0, nx as isize - 1) as usize,
    ];
    let mut val = 0.0;
    let mut dvx = 0.0;
    let mut dvy = 0.0;
    for dj in 0..4 {
        let jj = (j + dj as isize - 1).clamp(0, ny as isize - 1) as usize;
        let row = &d[jj * nx..(jj + 1) * nx];
        let (v0, v1, v2, v3) = (row[ix[0]], row[ix[1]], row[ix[2]], row[ix[3]]);
        let rx = wx[0] * v0 + wx[1] * v1 + wx[2] * v2 + wx[3] * v3;
        let drx = dwx[0] * v0 + dwx[1] * v1 + dwx[2] * v2 + dwx[3] * v3;
        val += wy[dj] * rx;
        dvx += wy[dj] * drx;
        dvy += dwy[dj] * rx;
    }
    (val, dvx, dvy)
}

/// Labels 4-connected cells where `inside` is true; returns labels (0 = outside)
/// and the count.
fn label(nx: usize, ny: usize, inside: &[bool]) -> (Vec<u32>, usize) {
    let mut lab = vec![0u32; nx * ny];
    let mut n = 0u32;
    let mut stack = Vec::new();
    for start in 0..nx * ny {
        if !inside[start] || lab[start] != 0 {
            continue;
        }
        n += 1;
        lab[start] = n;
        stack.push(start);
        while let Some(k) = stack.pop() {
            let (x, y) = (k % nx, k / nx);
            let mut visit = |q: usize| {
                if inside[q] && lab[q] == 0 {
                    lab[q] = n;
                    stack.push(q);
                }
            };
            if x > 0 {
                visit(k - 1);
            }
            if x + 1 < nx {
                visit(k + 1);
            }
            if y > 0 {
                visit(k - nx);
            }
            if y + 1 < ny {
                visit(k + nx);
            }
        }
    }
    (lab, n as usize)
}

/// Parallel ping-pong morphological extension of `data` (`ch` channels interleaved)
/// into unknown 4-neighbors within `bbox`, `iters` times.
/// Extends values past the cells that hold them, like [`extend_bbox`], but with a
/// confidence per cell (0..1) instead of known or unknown: a cell keeps its own value
/// in proportion to its confidence and takes its neighbors' (weighted by theirs) for
/// the rest. Everything varies continuously with the confidences, so a cell growing
/// past a threshold between two frames never makes the picture jump.
#[allow(clippy::too_many_arguments)]
fn extend_soft(
    data: &mut [f32],
    conf: &mut [f32],
    nx: usize,
    ny: usize,
    ch: usize,
    bbox: (usize, usize, usize, usize),
    iters: usize,
) {
    let (x0, y0, x1, y1) = bbox;
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let mut prev = vec![0.0f32; data.len()];
    let mut prev_conf = vec![0.0f32; conf.len()];
    for _ in 0..iters {
        prev.copy_from_slice(data);
        prev_conf.copy_from_slice(conf);
        let mut rows: Vec<(&mut [f32], &mut [f32])> =
            data.chunks_mut(nx * ch).zip(conf.chunks_mut(nx)).skip(y0).take(y1 - y0).collect();
        par::rows_mut(&mut rows, 1, |ry, slot| {
            let y = y0 + ry;
            let (drow, crow) = &mut slot[0];
            let mut nb = [0.0f32; CC];
            for x in x0..x1 {
                let k = y * nx + x;
                let c = prev_conf[k];
                if c >= 1.0 {
                    continue;
                }
                let mut wsum = 0.0f32;
                let mut wmax = 0.0f32;
                nb[..ch].fill(0.0);
                for q in [
                    (x > 0).then(|| k - 1),
                    (x + 1 < nx).then(|| k + 1),
                    (y > 0).then(|| k - nx),
                    (y + 1 < ny).then(|| k + nx),
                ]
                .into_iter()
                .flatten()
                {
                    let wq = prev_conf[q];
                    if wq > 0.0 {
                        for (n, &v) in nb[..ch].iter_mut().zip(&prev[q * ch..(q + 1) * ch]) {
                            *n += wq * v;
                        }
                        wsum += wq;
                        wmax = wmax.max(wq);
                    }
                }
                if wsum <= 0.0 {
                    continue;
                }
                // How much the neighbors can say, and how much of that this cell takes.
                let s = wsum.min(1.0);
                let take = (1.0 - c) * s;
                let own = &prev[k * ch..(k + 1) * ch];
                let dst = &mut drow[x * ch..(x + 1) * ch];
                for i in 0..ch {
                    dst[i] = own[i] + (nb[i] / wsum - own[i]) * take;
                }
                crow[x] = c + (1.0 - c) * wmax;
            }
        });
    }
}

fn extend_bbox(
    data: &mut [f32],
    known: &mut [bool],
    nx: usize,
    ny: usize,
    ch: usize,
    bbox: (usize, usize, usize, usize),
    iters: usize,
) {
    let (x0, y0, x1, y1) = bbox;
    if x1 <= x0 || y1 <= y0 {
        return;
    }
    let mut prev = vec![0.0f32; data.len()];
    let mut prev_known = vec![false; known.len()];
    for _ in 0..iters {
        prev.copy_from_slice(data);
        prev_known.copy_from_slice(known);
        let mut rows: Vec<(&mut [f32], &mut [bool])> =
            data.chunks_mut(nx * ch).zip(known.chunks_mut(nx)).skip(y0).take(y1 - y0).collect();
        par::rows_mut(&mut rows, 1, |ry, slot| {
            let y = y0 + ry;
            let (drow, krow) = &mut slot[0];
            for x in x0..x1 {
                let k = y * nx + x;
                if prev_known[k] {
                    continue;
                }
                let mut cnt = 0.0f32;
                let mut first = true;
                for q in [
                    (x > 0).then(|| k - 1),
                    (x + 1 < nx).then(|| k + 1),
                    (y > 0).then(|| k - nx),
                    (y + 1 < ny).then(|| k + nx),
                ]
                .into_iter()
                .flatten()
                {
                    if prev_known[q] {
                        if first {
                            drow[x * ch..(x + 1) * ch].fill(0.0);
                            first = false;
                        }
                        let src = &prev[q * ch..(q + 1) * ch];
                        let dst = &mut drow[x * ch..(x + 1) * ch];
                        for c in 0..ch {
                            dst[c] += src[c];
                        }
                        cnt += 1.0;
                    }
                }
                if cnt > 0.0 {
                    let inv = 1.0 / cnt;
                    for v in &mut drow[x * ch..(x + 1) * ch] {
                        *v *= inv;
                    }
                    krow[x] = true;
                }
            }
        });
    }
}

/// Largest value within `r` cells (a square window), separably.
fn max_filter(v: &[f32], nx: usize, ny: usize, r: usize) -> Vec<f32> {
    let mut tmp = vec![0.0f32; nx * ny];
    par::rows_mut(&mut tmp, nx, |y, row| {
        let src = &v[y * nx..(y + 1) * nx];
        for (x, o) in row.iter_mut().enumerate() {
            *o = src[x.saturating_sub(r)..(x + r + 1).min(nx)].iter().cloned().fold(0.0, f32::max);
        }
    });
    let mut out = vec![0.0f32; nx * ny];
    par::rows_mut(&mut out, nx, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let mut m = 0.0f32;
            for j in y.saturating_sub(r)..(y + r + 1).min(ny) {
                m = m.max(tmp[j * nx + x]);
            }
            *o = m;
        }
    });
    out
}

/// Lightly softens a field on the simulation grid.
fn soften_sigma(sim: &Sim, v: Vec<f32>, sigma: f32) -> Vec<f32> {
    let mut f = Field::from_data(sim.nx, sim.ny, sim.grid_extent(), v);
    doodla_core::blur::gaussian_field(&mut f, sigma, sigma, doodla_core::blur::Edge::Transparent);
    f.data
}

fn prepare(sim: &Sim, needs_relief: bool) -> Prep {
    let (nx, ny) = (sim.nx, sim.ny);
    let n = nx * ny;
    let h = &sim.h;
    let has_water = sim.has_water;
    let has_stain = sim.has_stain;
    let has_ring = sim.palette.iter().any(|e| e.q[P_RING] > 1e-3);
    // `conc` only stores surface-liquid channels, so any single-liquid sim can skip it
    // even when stain is present (huge win for single-color ink splatters on paper).
    let uniform_q = (sim.palette.len() == 1).then(|| sim.palette[0].q);
    // Length over which the free surface curves down to the contact line: the
    // capillary length, longer for liquids that bead up (a steep contact angle keeps a
    // drop a round dome to a larger size, where a wetting one flattens into a puddle).
    let lc_mm = if sim.palette.is_empty() {
        1.8
    } else {
        let n = sim.palette.len() as f32;
        let lc = sim.palette.iter().map(|e| e.q[P_LC]).sum::<f32>() / n;
        // sin(contact angle / 2), from the puddle height 2 lc sin(theta / 2).
        let s = sim.palette.iter().map(|e| e.q[P_ADV] / (2.0 * e.q[P_LC]).max(1e-6)).sum::<f32>() / n;
        lc * (1.0 + 2.2 * (s - 0.5).max(0.0))
    }
    .clamp(0.8, 5.0);

    // Smooth local thickness scale: use purely isotropic Gaussian `h_loc` (never a
    // square max_filter, which imprints octagonal facets on round beads and breaks thin
    // 1-cell drip trails near thick pools). `0.60 * h_loc` preserves fractional sub-cell
    // coverage ramps while keeping 1-cell drip trails 100% solid, and sigma=0.65 +
    // cubic B-spline gives silky isotropic anti-aliased contours on every curve.
    let h_loc = soften_sigma(sim, h.clone(), 0.9);
    let pres_raw: Vec<f32> = (0..n)
        .map(|k| {
            let hv = h[k];
            if hv <= 0.0 {
                return 0.0;
            }
            let vis = H_VIS.max(0.60 * h_loc[k]);
            (hv / vis).clamp(0.0, 1.0)
        })
        .collect();
    let pres = soften_sigma(sim, pres_raw, 0.65);

    // Smoothly extended thickness for Kubelka-Munk optical depth.
    let mut h_ext = h.clone();
    let mut h_known: Vec<f32> = h.iter().map(|&v| smoothstep(0.5 * H_VIS, 2.0 * H_VIS, v)).collect();
    let bbox = sim.wet_bounds(4).unwrap_or((0, 0, 0, 0));
    if bbox.2 > bbox.0 && bbox.3 > bbox.1 {
        extend_soft(&mut h_ext, &mut h_known, nx, ny, 1, bbox, 2);
    }
    let h_smooth = soften_sigma(sim, h_ext, 0.65);

    // Smooth non-vanishing plateau thickness for 3D dome/meniscus relief (only built
    // when relief lighting will actually run).
    let h_plat = if needs_relief {
        // The dome profile gives the shape; this gives its scale: the thickness of the
        // nearby peak, nearly constant across a bead so the grid's own bumps never show
        // as facets.
        let peak = max_filter(h, nx, ny, 2);
        let mut hp: Vec<f32> = (0..n).map(|k| if h[k] > 0.0 { peak[k] } else { 0.0 }).collect();
        let mut p_known: Vec<f32> = (0..n)
            .map(|k| {
                let t = H_VIS.max(0.45 * h_loc[k]);
                smoothstep(0.7 * t, 1.3 * t, h[k])
            })
            .collect();
        if bbox.2 > bbox.0 && bbox.3 > bbox.1 {
            extend_soft(&mut hp, &mut p_known, nx, ny, 1, bbox, 4);
        }
        soften_sigma(sim, hp, 1.6)
    } else {
        Vec::new()
    };

    let water: Vec<f32> = if has_water {
        let inv_cap = 1.0 / sim.cap.max(1e-6);
        sim.w.iter().map(|&w| (w * inv_cap).clamp(0.0, 1.0)).collect()
    } else {
        vec![0.0; n]
    };

    // Stain quantities (skipped completely when no stain exists!).
    let mut stain_bbox = (0usize, 0usize, 0usize, 0usize);
    let (spres, ssharp, stain_dil, stain_total) = if has_stain {
        let st_tot: Vec<f32> = sim.stain.chunks_exact(SS).map(|c| c.iter().sum()).collect();
        let (mut sx0, mut sy0, mut sx1, mut sy1) = (nx, ny, 0usize, 0usize);
        for y in 0..ny {
            let row = &st_tot[y * nx..(y + 1) * nx];
            if let Some(a) = row.iter().position(|&v| v > 0.0) {
                let b = row.iter().rposition(|&v| v > 0.0).unwrap();
                sx0 = sx0.min(a);
                sx1 = sx1.max(b);
                if sy0 == ny {
                    sy0 = y;
                }
                sy1 = y;
            }
        }
        if sx0 < nx {
            stain_bbox = (sx0.saturating_sub(4), sy0.saturating_sub(4), (sx1 + 5).min(nx), (sy1 + 5).min(ny));
        }
        let sp = soften_sigma(sim, st_tot.iter().map(|&t| smoothstep(0.0, S_VIS, t)).collect(), 0.55);
        let sh: Vec<f32> = (0..n)
            .map(|k| {
                let (x, y) = (k % nx, k / nx);
                let at = |i: usize, j: usize| sp[j * nx + i];
                let gx = at((x + 1).min(nx - 1), y) - at(x.saturating_sub(1), y);
                let gy = at(x, (y + 1).min(ny - 1)) - at(x, y.saturating_sub(1));
                (1.6 * (gx * gx + gy * gy).sqrt()).clamp(0.0, 1.0)
            })
            .collect();
        let mut sd = sim.stain.clone();
        let mut sk: Vec<f32> = st_tot.iter().map(|&t| smoothstep(0.15 * S_VIS, 0.35 * S_VIS, t)).collect();
        if stain_bbox.2 > stain_bbox.0 && stain_bbox.3 > stain_bbox.1 {
            extend_soft(&mut sd, &mut sk, nx, ny, SS, stain_bbox, 3);
        }
        (sp, sh, sd, st_tot)
    } else {
        (Vec::new(), Vec::new(), Vec::new(), Vec::new())
    };

    // Ring catchment (only needed when dried rings can appear).
    let mut catchment = vec![0.0f32; n];
    if has_ring || has_stain {
        let inside: Vec<bool> = (0..n).map(|k| pres[k] > 0.5 || (has_stain && spres[k] > 0.5)).collect();
        if inside.iter().any(|&b| b) {
            let mask_f: Vec<f32> = inside.iter().map(|&b| b as u8 as f32).collect();
            let sd = core_sdf(&mask_f, nx, ny, DistEdge::Coverage);
            let (lab, nl) = label(nx, ny, &inside);
            let mut deepest = vec![0.0f32; nl + 1];
            let dx_mm = sim.dx() as f32;
            for k in 0..n {
                let l = lab[k] as usize;
                if l > 0 {
                    deepest[l] = deepest[l].max(-sd[k] * dx_mm);
                }
            }
            let mut cknown = vec![false; n];
            for k in 0..n {
                let l = lab[k] as usize;
                if l > 0 {
                    catchment[k] = (0.5 * deepest[l]).clamp(0.15, 1.5);
                    cknown[k] = true;
                }
            }
            let cb = match (bbox.2 > bbox.0, stain_bbox.2 > stain_bbox.0) {
                (true, true) => (
                    bbox.0.min(stain_bbox.0),
                    bbox.1.min(stain_bbox.1),
                    bbox.2.max(stain_bbox.2),
                    bbox.3.max(stain_bbox.3),
                ),
                (true, false) => bbox,
                (false, true) => stain_bbox,
                (false, false) => (0, 0, 0, 0),
            };
            if cb.2 > cb.0 && cb.3 > cb.1 {
                extend_bbox(&mut catchment, &mut cknown, nx, ny, 1, cb, 3);
            }
        }
    }

    // Concentration buffer (skipped when single uniform liquid!).
    let conc = if uniform_q.is_some() {
        Vec::new()
    } else {
        let mut cbuf = vec![0.0f32; n * CC];
        let mut known = vec![0.0f32; n];
        let mut rows: Vec<(&mut [f32], &mut [f32])> = cbuf.chunks_mut(nx * CC).zip(known.chunks_mut(nx)).collect();
        par::rows_mut(&mut rows, 1, |y, slot| {
            let (crow, krow) = &mut slot[0];
            let hrow = &h[y * nx..(y + 1) * nx];
            let mrow = &sim.m[y * NP * nx..(y + 1) * NP * nx];
            let catrow = &catchment[y * nx..(y + 1) * nx];
            for x in 0..nx {
                let hv = hrow[x];
                let dst = &mut crow[x * CC..(x + 1) * CC];
                dst[NP] = catrow[x];
                if hv > 1e-6 {
                    let inv = 1.0 / hv;
                    for p in 0..NP {
                        dst[p] = mrow[p * nx + x] * inv;
                    }
                    krow[x] = smoothstep(1e-6, 2e-4, hv);
                }
            }
        });
        drop(rows);
        if bbox.2 > bbox.0 && bbox.3 > bbox.1 {
            extend_soft(&mut cbuf, &mut known, nx, ny, CC, bbox, 3);
        }
        cbuf
    };

    // Broadly blurred slot shares for multi-color immiscible pours (cells/lacing need
    // to know neighboring/underlying colors even inside wide color bands).
    let has_pour_marble = uniform_q.is_none() && sim.palette.iter().any(|e| e.q[P_SNAP] > 0.3);
    let slot_wide = if has_pour_marble {
        let mut sw = vec![0.0f32; n * SLOTS];
        let mut plane = vec![0.0f32; n];
        for s in 0..SLOTS {
            let mut any_s = false;
            for k in 0..n {
                let v = conc[k * CC + P_SLOT + s];
                plane[k] = v;
                if v > 1e-4 {
                    any_s = true;
                }
            }
            if !any_s {
                continue;
            }
            let blurred = soften_sigma(sim, std::mem::take(&mut plane), 4.2);
            for k in 0..n {
                sw[k * SLOTS + s] = blurred[k];
            }
            plane = blurred;
        }
        sw
    } else {
        Vec::new()
    };

    // Fringe ratio (only needed on wet paper for dendritic feathering!).
    let fringe = if has_water {
        let pig: Vec<f32> = (0..n)
            .map(|k| {
                let y = k / nx;
                let x = k - y * nx;
                let mbase = y * NP * nx + x;
                let mut sum = 0.0f32;
                for c in 0..6 {
                    sum += sim.m[mbase + (P_K + c) * nx];
                }
                if has_stain {
                    sum += stain_total[k];
                }
                sum
            })
            .collect();
        let r = ((2.4 / sim.dx()).round() as usize).clamp(2, 14);
        let near = max_filter(&pig, nx, ny, r);
        (0..n).map(|k| if near[k] > 1e-5 { (pig[k] / near[k]).clamp(0.0, 1.0) } else { 0.0 }).collect()
    } else {
        Vec::new()
    };

    let tide = if has_water { soften_sigma(sim, sim.tide.clone(), 0.55) } else { Vec::new() };

    // Coarse activity mask dilated by 3 cells so blank pixels skip noise & B-spline.
    let mut active = vec![0u8; n];
    for j in 0..ny {
        for i in 0..nx {
            let k = j * nx + i;
            let live = h[k] > 0.0 || (has_stain && stain_total[k] > 0.0) || (has_water && water[k] > 0.0);
            if live {
                for jj in j.saturating_sub(3)..(j + 4).min(ny) {
                    for ii in i.saturating_sub(3)..(i + 4).min(nx) {
                        active[jj * nx + ii] = 1;
                    }
                }
            }
        }
    }

    Prep {
        nx,
        ny,
        h: h_smooth,
        h_plat,
        pres,
        conc,
        slot_wide,
        water,
        spres,
        ssharp,
        stain: stain_dil,
        catchment,
        fringe,
        tide,
        active,
        has_stain,
        has_water,
        has_ring,
        has_pour_marble,
        uniform_q,
        lc_mm,
    }
}

/// Dots bucketed by tiles of the layer.
struct DotTiles {
    tile: usize,
    tw: usize,
    lists: Vec<Vec<u32>>,
}

impl DotTiles {
    fn new(sim: &Sim, layer: &Layer) -> Self {
        let tile = 32;
        let tw = layer.width.div_ceil(tile);
        let th = layer.height.div_ceil(tile);
        let mut lists = vec![Vec::new(); tw * th];
        let d = layer.density;
        for (i, dot) in sim.dots.iter().enumerate() {
            let r = dot.r * 1.3 + 2.0 / d;
            let x0 = ((dot.x - r - layer.origin.0) * d).floor().max(0.0) as usize / tile;
            let y0 = ((dot.y - r - layer.origin.1) * d).floor().max(0.0) as usize / tile;
            let x1 = (((dot.x + r - layer.origin.0) * d).ceil().max(0.0) as usize / tile).min(tw.saturating_sub(1));
            let y1 = (((dot.y + r - layer.origin.1) * d).ceil().max(0.0) as usize / tile).min(th.saturating_sub(1));
            if x0 > x1 || y0 > y1 || dot.x + r < layer.origin.0 || dot.y + r < layer.origin.1 {
                continue;
            }
            for ty in y0..=y1 {
                for tx in x0..=x1 {
                    lists[ty * tw + tx].push(i as u32);
                }
            }
        }
        Self { tile, tw, lists }
    }
}

/// Edge noise, fiber capillary network, and widths for one draw.
struct Edge {
    noise: Noise,
    feature: f64,
    amp: f32,
    mm: f64,
    /// Pixels per millimeter, so each noise is band-limited to what pixels show.
    px_mm: f64,
}

/// Design octave counts of the edge, fiber and fine-tendril noises.
const EDGE_OCTAVES: f32 = 4.0;
const FIBER_OCTAVES: f32 = 3.0;
const FINE_OCTAVES: f32 = 2.0;

impl Edge {
    /// Fractal noise at `(a, b)` in units of a noise cell `scale_mm` millimeters wide
    /// (its finest axis), band-limited to the pixels it is drawn on.
    #[inline]
    fn fbm(&self, a: f64, b: f64, octaves: f32, scale_mm: f64, gain: f32) -> f32 {
        self.noise.fbm2_px(NoiseKind::Gradient, a, b, octaves, scale_mm * self.px_mm, gain)
    }

    /// Multi-scale paper capillary fiber network driven by `paper.height` and
    /// `paper.absorbency`. Returns `(conductance, crinkle, mottle)`:
    /// - `conductance` (0..1.45) peaks sharply along long, domain-warped branching
    ///   fiber strands and paper valleys so ink shoots outward in distinct fine
    ///   feathery fingers with clean gaps between them.
    /// - `crinkle` (0..1) has sharp cauliflower cusps for hard backrun tide lines.
    /// - `mottle` (0..1) captures uneven capillary pooling across paper valleys.
    #[inline]
    fn fiber_network(&self, x: f64, y: f64, ph: f32, pa: f32) -> (f32, f32, f32) {
        let xm = x * self.mm;
        let ym = y * self.mm;

        // Domain-warp coordinates slightly so crossing fiber strands bend and branch
        // organically like real rag/cold-press paper fibers (not straight hatched lines).
        let bx = self.fbm(xm / 1.8 + 5.1, ym / 1.8 - 2.3, 2.0, 1.8, 0.5) as f64;
        let by = self.fbm(xm / 1.8 - 9.4, ym / 1.8 + 6.7, 2.0, 1.8, 0.5) as f64;
        let wx = xm + 0.55 * bx;
        let wy = ym + 0.55 * by;

        // Slowly turning fiber orientation across the paper (~6 mm scale).
        let a = std::f64::consts::PI * self.fbm(xm / 6.0 + 13.0, ym / 6.0 - 7.0, 2.0, 6.0, 0.5) as f64;
        let (sa, ca) = a.sin_cos();
        let (u1, v1) = (wx * ca + wy * sa, -wx * sa + wy * ca);
        // Second and third crossing fiber families at +/- 60 deg.
        const C60: f64 = 0.5;
        const S60: f64 = 0.8660254037844386;
        let (u2, v2) = (u1 * C60 - v1 * S60, u1 * S60 + v1 * C60);
        let (u3, v3) = (u1 * C60 + v1 * S60, -u1 * S60 + v1 * C60);

        // Long primary fibrous veins (sharp cubed ridges: narrow bright tracks with
        // wide low-conductance gaps between them so fingers separate cleanly!).
        let r1 = (1.0 - self.fbm(u1 / 0.34 + 2.1, v1 / 3.2 - 1.3, FIBER_OCTAVES, 0.34, 0.55).abs()).max(0.0);
        let r2 = (1.0 - self.fbm(u2 / 0.38 - 4.7, v2 / 3.5 + 3.2, FIBER_OCTAVES, 0.38, 0.55).abs()).max(0.0);
        let r3 = (1.0 - self.fbm(u3 / 0.30 + 8.3, v3 / 2.8 - 5.1, FIBER_OCTAVES, 0.3, 0.55).abs()).max(0.0);
        let primary = (r1 * r1 * r1).max(r2 * r2 * r2).max(r3 * r3 * r3 * 0.92);

        // Fine branching offshoot tendrils (band-limited to pixel density so low-res
        // previews match high-res downsampled).
        let fine = {
            let f1 = (1.0 - self.fbm(u1 / 0.13 + 19.0, v1 / 1.15 + 4.0, FINE_OCTAVES, 0.13, 0.55).abs()).max(0.0);
            let f2 = (1.0 - self.fbm(u2 / 0.14 - 11.0, v2 / 1.25 - 8.0, FINE_OCTAVES, 0.14, 0.55).abs()).max(0.0);
            (f1 * f1 * f1).max(f2 * f2 * f2)
        };

        // Macro paper-valley & absorbency lanes (~2.2 mm) so fingers cluster into
        // asymmetric branching plumes instead of a uniform circular fringe.
        let valley = (1.0 - ph).clamp(0.0, 1.0);
        let macro_lobe = 0.5 + 0.5 * self.fbm(xm / 2.4 - 3.7, ym / 2.4 + 9.2, 2.0, 2.4, 0.5);
        let strands = 0.60 * primary + 0.40 * fine * (0.35 + 0.65 * primary);
        let cap = (0.58 * strands + 0.28 * valley + 0.24 * pa + 0.28 * (macro_lobe - 0.5)).clamp(0.0, 1.45);

        // Sharp cauliflower crinkle cusps (ridged cellular-like modulation for backruns).
        let c1 = (1.0 - self.fbm(xm / 0.95 + 31.0, ym / 0.95 - 17.0, EDGE_OCTAVES, 0.95, 0.6).abs()).max(0.0);
        let c2 = (1.0 - self.fbm(wx / 0.42 - 14.0, wy / 0.42 + 23.0, FIBER_OCTAVES, 0.42, 0.55).abs()).max(0.0);
        let crinkle = (0.65 * c1 * c1 + 0.35 * c2 * c2).clamp(0.0, 1.0);

        // Slow interior uneven pooling mottle.
        let pool = (0.5 + 0.5 * self.fbm(xm / 1.9 + 41.0, ym / 1.9 - 29.0, 2.5, 1.9, 0.55)).clamp(0.0, 1.0);
        let mottle = (0.45 * pool + 0.35 * valley + 0.20 * pa).clamp(0.0, 1.0);
        (cap, crinkle, mottle)
    }

    /// Grid coordinates warped along paper fibers, valleys, and cauliflower lobes
    /// when the surface is wet. Pulls both ink drop edges and wet-wash bloom color
    /// boundaries into organic dendritic fingers and cauliflower petals.
    #[inline]
    fn wet_warp(&self, sim: &Sim, x: f64, y: f64, water: f32, ph: f32, pa: f32) -> (f64, f64) {
        let xm = x * self.mm;
        let ym = y * self.mm;
        // Macro cauliflower lobe warp (~2.2 mm) + medium cusp warp (~0.72 mm).
        let (qx, qy) = (
            self.fbm(xm / 2.2 + 3.1, ym / 2.2 - 1.7, EDGE_OCTAVES, 2.2, 0.55) as f64,
            self.fbm(xm / 2.2 - 8.3, ym / 2.2 + 4.9, EDGE_OCTAVES, 2.2, 0.55) as f64,
        );
        let (ux, uy) = (xm + 1.15 * qx, ym + 1.15 * qy);
        let (rx, ry) = (
            self.fbm(ux / 0.72 + 11.0, uy / 0.72, EDGE_OCTAVES, 0.72, 0.6) as f64,
            self.fbm(ux / 0.72, uy / 0.72 - 13.0, EDGE_OCTAVES, 0.72, 0.6) as f64,
        );
        // Fine directional fiber pull so color boundaries feather along paper fibers.
        let (fx, fy) = (
            self.fbm(ux / 0.28 + 23.0, uy / 1.4 - 7.0, FIBER_OCTAVES, 0.28, 0.55) as f64,
            self.fbm(ux / 1.4 - 19.0, uy / 0.28 + 11.0, FIBER_OCTAVES, 0.28, 0.55) as f64,
        );
        // Paper absorbency & valleys amplify local wicking reach.
        let paper_boost = (0.72 + 0.75 * (1.0 - ph) + 0.55 * (pa - 0.5)).clamp(0.35, 1.8) as f64;
        let w = water as f64 * paper_boost;
        let dx_mm = (1.05 * qx + 0.72 * rx + 0.38 * fx) * w;
        let dy_mm = (1.05 * qy + 0.72 * ry + 0.38 * fy) * w;
        sim.to_grid(x + dx_mm / self.mm, y + dy_mm / self.mm)
    }

    #[inline]
    fn displace(&self, x: f64, y: f64) -> f32 {
        if self.amp <= 0.0 {
            return 0.0;
        }
        self.amp
            * self.noise.fbm2_px(
                NoiseKind::Gradient,
                x / self.feature,
                y / self.feature,
                EDGE_OCTAVES,
                self.feature * self.px_mm * self.mm,
                0.55,
            )
    }
}

/// Where a pixel falls inside a dot: `(mask, normalized radius squared)`.
#[inline]
fn dot_hit(dot: &crate::sim::Dot, x: f64, y: f64, px_doc: f64, wobble: f32) -> Option<(f32, f32)> {
    let minor = dot.r / dot.elong;
    if minor < 0.8 * px_doc {
        // Narrower than a pixel: spread its area over the pixels around it with a tent,
        // so it covers as much as it would averaged down from a fine render.
        let reach = px_doc + dot.r;
        let d = (x - dot.x).hypot(y - dot.y);
        if d >= reach {
            return None;
        }
        let area = std::f64::consts::PI * dot.r * minor;
        let m = 3.0 * area / (std::f64::consts::PI * reach * reach) * (1.0 - d / reach);
        // A negative second value marks a speck narrower than a pixel.
        return Some((m.min(1.0) as f32, -1.0));
    }
    let (s, c) = dot.angle.sin_cos();
    let (dx, dy) = (x - dot.x, y - dot.y);
    let u = (dx * c + dy * s) / dot.r;
    let v = (-dx * s + dy * c) / minor;
    let q2 = u * u + v * v;
    let q = q2.sqrt() as f32 + wobble;
    let e = (0.75 * px_doc / minor).clamp(0.02, 0.6) as f32;
    if q > 1.0 + e {
        return None;
    }
    Some((smoothstep(1.0 + e, 1.0 - e, q), q2 as f32))
}

/// Where paints that resist mixing meet, draws the dominant one on each side of a
/// crisp boundary instead of their blend.
fn snap(cv: &mut [f32; CC], slot_q: &[Option<[f32; NP]>; SLOTS], half: f32) {
    let strength = cv[P_SNAP].clamp(0.0, 1.0);
    if strength <= 0.01 {
        return;
    }
    let (mut a, mut b) = (0usize, usize::MAX);
    for s in 1..SLOTS {
        if cv[P_SLOT + s] > cv[P_SLOT + a] {
            b = a;
            a = s;
        } else if b == usize::MAX || cv[P_SLOT + s] > cv[P_SLOT + b] {
            b = s;
        }
    }
    let (Some(qa), wa) = (slot_q[a], cv[P_SLOT + a]) else { return };
    let wb = if b < SLOTS { cv[P_SLOT + b] } else { 0.0 };
    let t = if wa + wb > 1e-6 { wa / (wa + wb) } else { 1.0 };
    let t = smoothstep(0.5 - half, 0.5 + half, t);
    let qb = if b < SLOTS { slot_q[b].unwrap_or(qa) } else { qa };
    for ch in (P_K..P_K + 3).chain(P_S..P_S + 3) {
        let pure = qa[ch] * t + qb[ch] * (1.0 - t);
        cv[ch] += (pure - cv[ch]) * strength;
    }
}

/// Fast deterministic 2D Worley (cellular) distance `(f1, f2, cell_hash_01)` for
/// organic acrylic pour cells and lacing webs.
#[inline]
fn worley2(x: f64, y: f64, seed: u64) -> (f32, f32, f32) {
    let ix = x.floor() as i64;
    let iy = y.floor() as i64;
    let fx = (x - ix as f64) as f32;
    let fy = (y - iy as f64) as f32;
    let mut f1 = 9.0f32;
    let mut f2 = 9.0f32;
    let mut best_h = 0.0f32;
    for dj in -1..=1i64 {
        for di in -1..=1i64 {
            let cx = ix + di;
            let cy = iy + dj;
            let mut h = (cx as u64).wrapping_mul(0x9e37_79b9_7f4a_7c15)
                ^ (cy as u64).wrapping_mul(0xbf58_476d_1ce4_e5b9)
                ^ seed;
            h = (h ^ (h >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            h = (h ^ (h >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            h ^= h >> 31;
            let jx = 0.12 + 0.76 * ((h & 0xffff) as f32 * (1.0 / 65535.0));
            let jy = 0.12 + 0.76 * (((h >> 16) & 0xffff) as f32 * (1.0 / 65535.0));
            let dx = di as f32 + jx - fx;
            let dy = dj as f32 + jy - fy;
            let d2 = dx * dx + dy * dy;
            if d2 < f1 {
                f2 = f1;
                f1 = d2;
                best_h = ((h >> 32) & 0xffff) as f32 * (1.0 / 65535.0);
            } else if d2 < f2 {
                f2 = d2;
            }
        }
    }
    (f1.sqrt(), f2.sqrt(), best_h)
}

/// High-resolution flow-driven acrylic/enamel pour marbling:
/// - Applies 2-step laminar divergence-free curl advection (area-preserving) to turn
///   simulated color bands into sweeping S-curves, curls, hooks, and folded plumes.
/// - Carves tapered nested parallel ribbons and triple-color veins along continuous
///   layer contours (`ws` blended with `slot_wide`) so wide pour bands develop silky
///   layered striations instead of flat color-blocked slabs.
/// - Synthesizes tasteful pockets of flow-stretched organic rounded cells (never
///   polygonal Voronoi wireframes) using actual neighboring palette colors.
/// - Returns a broad, glassy wet-surface swell (mm) so studio light glides smoothly.
#[allow(clippy::too_many_arguments)]
fn pour_marble(
    cv: &mut [f32; CC],
    prep: &Prep,
    sim: &Sim,
    edge: &Edge,
    slot_q: &[Option<[f32; NP]>; SLOTS],
    x: f64,
    y: f64,
    gx: f64,
    gy: f64,
    px_mm: f32,
    snap_half: f32,
    interior_fade: f32,
) -> f32 {
    let strength = cv[P_SNAP].clamp(0.0, 1.0);
    if strength <= 0.01 {
        return 0.0;
    }
    let fx = cv[P_FX];
    let fy = cv[P_FY];
    let travel = cv[P_TRAVEL];
    let flow_amt = smoothstep(0.25, 4.2, travel) * strength;
    if flow_amt <= 0.002 {
        snap(cv, slot_q, snap_half);
        return 0.0;
    }

    let (nx, ny) = (prep.nx, prep.ny);
    let xm = x * sim.mm;
    let ym = y * sim.mm;

    // Softly compressed advected material shift (Lagrangian stretch along flow).
    let dx_mm = sim.dx();
    let f_mag = fx.hypot(fy);
    let f_comp = if f_mag > 1e-4 { (f_mag / (1.0 + f_mag / 26.0)) / f_mag } else { 0.0 };
    let adv_x = (fx * f_comp) as f64 * dx_mm * 0.55;
    let adv_y = (fy * f_comp) as f64 * dx_mm * 0.55;

    // Smooth, laminar 2-scale streamfunction (macro swirls + medium viscous folds,
    // no choppy high-frequency noise).
    let psi = |ax: f64, ay: f64| -> f32 {
        let p_macro = edge.fbm(ax / 22.0 + 4.3, ay / 22.0 - 6.1, 2.0, 22.0, 0.45) * 26.0;
        let p_med = edge.fbm(ax / 9.5 - 9.7, ay / 9.5 + 3.2, 1.5, 9.5, 0.45) * 7.5;
        p_macro + p_med
    };
    const EPS: f64 = 0.75;
    let curl_at = |ax: f64, ay: f64| -> (f64, f64) {
        let p0 = psi(ax, ay);
        let px_v = psi(ax + EPS, ay);
        let py_v = psi(ax, ay + EPS);
        ((py_v - p0) as f64 / EPS, -((px_v - p0) as f64 / EPS))
    };

    // 2-step iterative divergence-free curl advection creates authentic liquid curls,
    // spiral hooks, and folded plumes while strictly preserving color areas!
    let step_s = (flow_amt * interior_fade) as f64 * 0.24;
    let (v1x, v1y) = curl_at(xm, ym);
    let (x1, y1) = (xm + v1x * step_s, ym + v1y * step_s);
    let (v2x, v2y) = curl_at(x1, y1);
    let (x2, y2) = (x1 + v2x * step_s, y1 + v2y * step_s);

    // Advected laminar material coordinates for smooth ribbons and stretched cells.
    let (mx, my) = (x2 - adv_x, y2 - adv_y);

    let (mut gx_w, mut gy_w) = sim.to_grid(x2 / sim.mm, y2 / sim.mm);
    // Keep warped sampling strictly inside the wet puddle so rims never bleed.
    let p_w = bspline(&prep.pres, nx, ny, gx_w, gy_w);
    if p_w < 0.62 {
        let keep = smoothstep(0.20, 0.62, p_w) as f64;
        gx_w = gx + (gx_w - gx) * keep;
        gy_w = gy + (gy_w - gy) * keep;
    }

    let wtaps = Taps::new(nx, ny, gx_w, gy_w);
    let mut w_eff = [0.0f32; SLOTS];
    let mut w_tot = 0.0f32;
    let has_wide = !prep.slot_wide.is_empty();
    for s in 0..SLOTS {
        if slot_q[s].is_some() {
            let sharp = wtaps.get(&prep.conc, CC, P_SLOT + s).max(0.0);
            let wide = if has_wide { wtaps.get(&prep.slot_wide, SLOTS, s).max(0.0) } else { sharp };
            // Blend sharp sim shares with wide smoothed layer gradient so ribbons glide
            // across wide poured bands instead of stopping at thin cell boundaries.
            let v = 0.62 * sharp + 0.38 * wide;
            w_eff[s] = v;
            w_tot += v;
        }
    }
    if w_tot <= 1e-5 {
        snap(cv, slot_q, snap_half);
        return 0.0;
    }

    // Top 3 active slot weights at the advected sample point.
    let (mut s1, mut s2, mut s3) = (usize::MAX, usize::MAX, usize::MAX);
    let (mut w1, mut w2, mut w3) = (-1.0f32, -1.0f32, -1.0f32);
    for (s, &v) in w_eff.iter().enumerate() {
        if slot_q[s].is_none() || v <= 0.0 {
            continue;
        }
        if v > w1 {
            s3 = s2;
            w3 = w2;
            s2 = s1;
            w2 = w1;
            s1 = s;
            w1 = v;
        } else if v > w2 {
            s3 = s2;
            w3 = w2;
            s2 = s;
            w2 = v;
        } else if v > w3 {
            s3 = s;
            w3 = v;
        }
    }
    let Some(q1) = (s1 < SLOTS).then(|| slot_q[s1]).flatten() else {
        snap(cv, slot_q, snap_half);
        return 0.0;
    };

    // Sweeping, tapered nested parallel ribbons along smooth layer contours.
    let mut mix_k = [q1[P_K], q1[P_K + 1], q1[P_K + 2]];
    let mut mix_s = [q1[P_S], q1[P_S + 1], q1[P_S + 2]];
    let mut chosen_slot = s1;
    let mut env = 0.0f32;
    let aa = (0.020 + 0.030 * px_mm).clamp(0.014, 0.095);

    if s2 < SLOTS && w2 > 1e-4 {
        if let Some(q2) = slot_q[s2] {
            // Deterministic slot-index ordering keeps ribbon phase continuous across seams.
            let (hi_s, hi_q, hi_w, lo_s, lo_q, lo_w) =
                if s1 > s2 { (s1, q1, w1, s2, q2, w2) } else { (s2, q2, w2, s1, q1, w1) };
            let signed_d = (hi_w - lo_w) / (hi_w + lo_w).max(1e-6);
            env = smoothstep(0.92, 0.06, signed_d.abs()) * flow_amt;

            // Dampen ribbon folding as w2 approaches w3 so there is never a phase jump
            // where the 2nd and 3rd palette slots swap rank in triple-color junctions.
            let pair_sep = if s3 < SLOTS && w3 > 0.0 { smoothstep(0.02, 0.36, (w2 - w3) / w2.max(1e-5)) } else { 1.0 };

            // Slow taper along streamlines makes secondary ribbons pinch out into
            // delicate feathery tips instead of infinite uniform zebra stripes.
            let taper = smoothstep(0.20, 0.80, 0.5 + 0.5 * edge.fbm(mx / 20.0 + 7.1, my / 20.0 - 4.3, 1.5, 20.0, 0.5));
            let freq = 10.5 + 5.0 * (0.5 + 0.5 * edge.fbm(mx / 16.0 + 2.1, my / 16.0 - 5.3, 1.5, 16.0, 0.5));
            let phase = signed_d * freq + 1.8 * edge.fbm(mx / 9.0 - 3.4, my / 9.0 + 8.1, 1.5, 9.0, 0.5);
            let fold_amp = (0.26 + 0.24 * taper) * env * pair_sep;
            let rib = signed_d + fold_amp * phase.sin();
            let t_hi = smoothstep(-aa, aa, rib);
            chosen_slot = if t_hi >= 0.5 { hi_s } else { lo_s };
            for c in 0..3 {
                mix_k[c] = hi_q[P_K + c] * t_hi + lo_q[P_K + c] * (1.0 - t_hi);
                mix_s[c] = hi_q[P_S + c] * t_hi + lo_q[P_S + c] * (1.0 - t_hi);
            }
            // Thread a sleek tapered ribbon of a 3rd neighboring color through triple-color
            // shear zones; `s3_gate` modulates ribbon width (pinching cleanly to a tip)
            // rather than opacity so immiscible colors never semi-blend into muddy fringes.
            if s3 < SLOTS && w3 > 0.04 * w_tot {
                if let Some(q3) = slot_q[s3] {
                    let s3_gate = smoothstep(0.04, 0.18, w3 / w_tot) * env * (0.30 + 0.70 * taper) * pair_sep;
                    if s3_gate > 0.02 {
                        let thresh = 1.0 - 0.32 * s3_gate;
                        let v3 = smoothstep(thresh - aa, thresh + aa, phase.cos());
                        if v3 > 0.001 {
                            for c in 0..3 {
                                mix_k[c] += (q3[P_K + c] - mix_k[c]) * v3;
                                mix_s[c] += (q3[P_S + c] - mix_s[c]) * v3;
                            }
                            if v3 > 0.5 {
                                chosen_slot = s3;
                            }
                        }
                    }
                }
            }
        }
    }

    // Tasteful pockets of organic, flow-stretched rounded acrylic cells (evaluated in
    // the curl-advected coordinate frame `(mx, my)` so cells curve naturally along the
    // ribbons, with ZERO polygonal Voronoi wireframes). `cluster` drives cell radius
    // (never partial K/S transparency) so every droplet stays crisp, pure paint.
    let cell_vis1 = smoothstep(1.30, 0.28, px_mm);
    let cell_flow = smoothstep(2.4, 9.0, travel) * strength;
    if cell_vis1 > 0.01 && cell_flow > 0.02 && has_wide {
        let (mut c_slot, mut c_w) = (usize::MAX, 0.0f32);
        let (mut c2_slot, mut c2_w) = (usize::MAX, 0.0f32);
        for s in 0..SLOTS {
            if s == chosen_slot || slot_q[s].is_none() {
                continue;
            }
            let sw = wtaps.get(&prep.slot_wide, SLOTS, s);
            if sw > c_w {
                c2_slot = c_slot;
                c2_w = c_w;
                c_slot = s;
                c_w = sw;
            } else if sw > c2_w {
                c2_slot = s;
                c2_w = sw;
            }
        }
        if c_slot < SLOTS && c_w > 0.09 {
            if let Some(qc) = slot_q[c_slot] {
                let c_pres = smoothstep(0.09, 0.28, c_w) * cell_flow * interior_fade;
                let cluster_n = 0.5 + 0.5 * edge.fbm(mx / 16.0 + 19.3, my / 16.0 - 11.7, 2.0, 16.0, 0.5);
                let cluster = smoothstep(0.52, 0.80, cluster_n + 0.14 * env) * c_pres;
                if cluster > 0.08 {
                    let (f1, _, chash) = worley2(mx / 4.8, my / 4.8, sim.seed ^ 0xc311);
                    let mut c_mask = 0.0f32;
                    let mut inner_ring = 0.0f32;
                    let c_scale = smoothstep(0.08, 0.45, cluster);
                    // Varied rounded droplets (~45% of Worley sites active inside pockets).
                    if chash > 0.55 {
                        let sz = (chash - 0.55) / 0.45;
                        let r_cell = (0.14 + 0.25 * sz * sz) * (0.30 + 0.70 * c_scale) * cell_vis1;
                        let c_aa = (0.020 + 0.11 * px_mm / 4.8).clamp(0.014, 0.11);
                        if r_cell > 1.1 * c_aa {
                            c_mask = smoothstep(r_cell + c_aa, r_cell - c_aa, f1);
                            // Optional concentric bullseye center with a 3rd palette color on larger cells.
                            if c2_slot < SLOTS && c2_w > 0.12 && sz > 0.58 && c_scale > 0.35 {
                                let r_in = r_cell * (0.48 * smoothstep(0.12, 0.28, c2_w));
                                if r_in > 1.1 * c_aa {
                                    inner_ring = smoothstep(r_in + c_aa, r_in - c_aa, f1) * c_mask;
                                }
                            }
                        }
                    }
                    // Tiny satellite droplets nestled inside high-cluster lacing pockets.
                    let cell_vis2 = smoothstep(0.55, 0.16, px_mm);
                    let mut c_fine = 0.0f32;
                    if cell_vis2 > 0.05 && cluster > 0.34 {
                        let (sf1, _, shash) = worley2(mx / 2.0 + 37.0, my / 2.0 - 19.0, sim.seed ^ 0x5a7e);
                        if shash > 0.62 {
                            let ssz = (shash - 0.62) / 0.38;
                            let sr = (0.12 + 0.19 * ssz) * smoothstep(0.34, 0.75, cluster) * cell_vis2;
                            let saa = (0.028 + 0.14 * px_mm / 2.0).clamp(0.018, 0.13);
                            if sr > 1.1 * saa {
                                c_fine = smoothstep(sr + saa, sr - saa, sf1);
                            }
                        }
                    }
                    let c_tot = c_mask.max(c_fine);
                    if c_tot > 0.001 {
                        for c in 0..3 {
                            mix_k[c] += (qc[P_K + c] - mix_k[c]) * c_tot;
                            mix_s[c] += (qc[P_S + c] - mix_s[c]) * c_tot;
                        }
                        if inner_ring > 0.001 {
                            if let Some(qc2) = slot_q[c2_slot] {
                                for c in 0..3 {
                                    mix_k[c] += (qc2[P_K + c] - mix_k[c]) * inner_ring;
                                    mix_s[c] += (qc2[P_S + c] - mix_s[c]) * inner_ring;
                                }
                            }
                        }
                    }
                }
            }
        }
    }

    for c in 0..3 {
        cv[P_K + c] += (mix_k[c] - cv[P_K + c]) * strength;
        cv[P_S + c] += (mix_s[c] - cv[P_S + c]) * strength;
    }

    // Broad, glassy wet-paint surface swell (never sharp ridges or dimples that cause
    // distracting white specular rings around cells).
    let flow_swell = edge.fbm(xm / 22.0 - 7.1, ym / 22.0 + 4.2, 2.0, 22.0, 0.5);
    0.018 * flow_swell * flow_amt * interior_fade
}

/// Modulates the boundary between two pigmented miscible liquids in a wet wash
/// into fibrous cauliflower petals with a crisp crinkled backrun tide line.
/// Returns the edge tide-line pigment multiplier (>= 1.0).
#[inline]
#[allow(clippy::too_many_arguments)]
fn wet_bloom_boundary(
    cv: &mut [f32; CC],
    slot_q: &[Option<[f32; NP]>; SLOTS],
    slot_pig: &[f32; SLOTS],
    _cap_net: f32,
    crinkle: f32,
    water: f32,
    ring: f32,
) -> f32 {
    if cv[P_SNAP] >= 0.35 || water <= 0.04 {
        return 1.0;
    }
    let (mut a, mut b) = (usize::MAX, usize::MAX);
    let (mut oa, mut ob) = (0.0f32, 0.0f32);
    for s in 0..SLOTS {
        let p = slot_pig[s];
        if p <= 0.1 {
            continue;
        }
        let o = cv[P_SLOT + s].max(0.0) * p;
        if o > oa {
            b = a;
            ob = oa;
            a = s;
            oa = o;
        } else if o > ob {
            b = s;
            ob = o;
        }
    }
    if a == usize::MAX || b == usize::MAX || ob <= 1e-4 {
        return 1.0;
    }
    let (Some(qa), Some(qb)) = (slot_q[a], slot_q[b]) else { return 1.0 };
    let (wa, wb) = (cv[P_SLOT + a].max(0.0), cv[P_SLOT + b].max(0.0));
    let w_ab = wa + wb;
    let o_tot = oa + ob;
    if w_ab <= 1e-6 || o_tot <= 1e-6 {
        return 1.0;
    }
    let t_opt = oa / o_tot;
    let minor = ob / o_tot;
    let gate = smoothstep(0.008, 0.06, minor) * smoothstep(0.04, 0.20, water);
    if gate <= 0.0 {
        return 1.0;
    }
    // Order consistently by slot index so the fiber/crinkle perturbation never flips
    // sign across the optical midpoint.
    let (q_hi, w_hi, p_hi, q_lo, w_lo, p_lo, t_dir) = if a > b {
        (qa, wa, slot_pig[a], qb, wb, slot_pig[b], t_opt)
    } else {
        (qb, wb, slot_pig[b], qa, wa, slot_pig[a], 1.0 - t_opt)
    };
    // Drive wet-in-wet blooms with macro cauliflower crinkle lobes (not fine hairline
    // fibers) so petals stay continuous and scalloped with a crisp crinkled tide line.
    let pert = (0.46 * (crinkle - 0.44)) * water * gate;
    let t_bloom = smoothstep(0.24, 0.76, t_dir + pert);
    let t_use = t_dir + (t_bloom - t_dir) * gate;
    let denom = (t_use * p_lo + (1.0 - t_use) * p_hi).max(1e-6);
    let f_hi = (t_use * p_lo / denom).clamp(0.0, 1.0);
    let w_hi_new = w_ab * f_hi;
    let w_lo_new = w_ab * (1.0 - f_hi);
    for ch in (P_K..P_K + 3).chain(P_S..P_S + 3) {
        let base = cv[ch] - w_hi * q_hi[ch] - w_lo * q_lo[ch];
        cv[ch] = (base + w_hi_new * q_hi[ch] + w_lo_new * q_lo[ch]).max(0.0);
    }
    let edge_b = 4.0 * t_bloom * (1.0 - t_bloom);
    1.0 + 2.20 * edge_b * (0.45 + 1.05 * crinkle) * water * ring.clamp(0.0, 2.0) * gate
}

// -----------------------------------------------------------------------------
// Cut-cell multigrid screened-Poisson dome solver
// -----------------------------------------------------------------------------

/// One Red-Black Gauss-Seidel sweep for `lap(u) - screen * u = -1` (in pixel units)
/// with exact Shortley-Weller cut-cell Dirichlet boundary conditions `u = 0` at the
/// sub-pixel zero crossing of `dm` (positive inside, negative outside, in pixels).
fn rb_sweep_cutcell(u: &mut [f32], snap: &mut [f32], rhs: &[f32], dm: &[f32], w: usize, h: usize, screen: f32) {
    for color_parity in 0..2 {
        snap.copy_from_slice(u);
        let snap_ref: &[f32] = snap;
        par::rows_mut(u, w, |y, row| {
            let x_start = (y + color_parity) & 1;
            let mut x = x_start;
            while x < w {
                let k = y * w + x;
                let d0 = dm[k];
                if d0 <= 0.0 {
                    row[x] = 0.0;
                    x += 2;
                    continue;
                }
                let (ax, ul) = if x > 0 {
                    let dl = dm[k - 1];
                    if dl > 0.0 { (1.0, snap_ref[k - 1]) } else { ((d0 / (d0 - dl)).clamp(0.18, 1.0), 0.0) }
                } else {
                    (1.0, 0.0)
                };
                let (bx, ur) = if x + 1 < w {
                    let dr = dm[k + 1];
                    if dr > 0.0 { (1.0, snap_ref[k + 1]) } else { ((d0 / (d0 - dr)).clamp(0.18, 1.0), 0.0) }
                } else {
                    (1.0, 0.0)
                };
                let (ay, uu) = if y > 0 {
                    let du = dm[k - w];
                    if du > 0.0 { (1.0, snap_ref[k - w]) } else { ((d0 / (d0 - du)).clamp(0.18, 1.0), 0.0) }
                } else {
                    (1.0, 0.0)
                };
                let (by, ud) = if y + 1 < h {
                    let dd = dm[k + w];
                    if dd > 0.0 { (1.0, snap_ref[k + w]) } else { ((d0 / (d0 - dd)).clamp(0.18, 1.0), 0.0) }
                } else {
                    (1.0, 0.0)
                };
                let cx = 2.0 / (ax + bx);
                let cy = 2.0 / (ay + by);
                let diag = 2.0 / (ax * bx) + 2.0 / (ay * by) + screen;
                let num = rhs[k] + cx * (ul / ax + ur / bx) + cy * (uu / ay + ud / by);
                row[x] = (num / diag).max(0.0);
                x += 2;
            }
        });
    }
}

/// Residual `r = rhs - (screen * u - lap(u))` for multigrid restriction.
fn cutcell_residual(u: &[f32], rhs: &[f32], dm: &[f32], w: usize, h: usize, screen: f32) -> Vec<f32> {
    let mut res = vec![0.0f32; w * h];
    par::rows_mut(&mut res, w, |y, row| {
        for x in 0..w {
            let k = y * w + x;
            let d0 = dm[k];
            if d0 <= 0.0 {
                continue;
            }
            let (ax, ul) = if x > 0 {
                let dl = dm[k - 1];
                if dl > 0.0 { (1.0, u[k - 1]) } else { ((d0 / (d0 - dl)).clamp(0.18, 1.0), 0.0) }
            } else {
                (1.0, 0.0)
            };
            let (bx, ur) = if x + 1 < w {
                let dr = dm[k + 1];
                if dr > 0.0 { (1.0, u[k + 1]) } else { ((d0 / (d0 - dr)).clamp(0.18, 1.0), 0.0) }
            } else {
                (1.0, 0.0)
            };
            let (ay, uu) = if y > 0 {
                let du = dm[k - w];
                if du > 0.0 { (1.0, u[k - w]) } else { ((d0 / (d0 - du)).clamp(0.18, 1.0), 0.0) }
            } else {
                (1.0, 0.0)
            };
            let (by, ud) = if y + 1 < h {
                let dd = dm[k + w];
                if dd > 0.0 { (1.0, u[k + w]) } else { ((d0 / (d0 - dd)).clamp(0.18, 1.0), 0.0) }
            } else {
                (1.0, 0.0)
            };
            let cx = 2.0 / (ax + bx);
            let cy = 2.0 / (ay + by);
            let diag = 2.0 / (ax * bx) + 2.0 / (ay * by) + screen;
            let au = diag * u[k] - cx * (ul / ax + ur / bx) - cy * (uu / ay + ud / by);
            row[x] = rhs[k] - au;
        }
    });
    res
}

fn restrict_2x(src: &[f32], w: usize, h: usize, scale: f32) -> (Vec<f32>, usize, usize) {
    let cw = w.div_ceil(2);
    let ch = h.div_ceil(2);
    let mut dst = vec![0.0f32; cw * ch];
    par::rows_mut(&mut dst, cw, |cy, row| {
        let y0 = cy * 2;
        let y1 = (y0 + 1).min(h - 1);
        for cx in 0..cw {
            let x0 = cx * 2;
            let x1 = (x0 + 1).min(w - 1);
            row[cx] = 0.25 * scale * (src[y0 * w + x0] + src[y0 * w + x1] + src[y1 * w + x0] + src[y1 * w + x1]);
        }
    });
    (dst, cw, ch)
}

fn prolong_add(u: &mut [f32], c: &[f32], dm: &[f32], w: usize, _h: usize, cw: usize, ch: usize) {
    par::rows_mut(u, w, |y, row| {
        let gy = (y as f32 - 0.5) * 0.5;
        let j0 = gy.floor().max(0.0) as usize;
        let j1 = (j0 + 1).min(ch - 1);
        let ty = (gy - j0 as f32).clamp(0.0, 1.0);
        for x in 0..w {
            if dm[y * w + x] <= 0.0 {
                row[x] = 0.0;
                continue;
            }
            let gx = (x as f32 - 0.5) * 0.5;
            let i0 = gx.floor().max(0.0) as usize;
            let i1 = (i0 + 1).min(cw - 1);
            let tx = (gx - i0 as f32).clamp(0.0, 1.0);
            let a = c[j0 * cw + i0] + (c[j0 * cw + i1] - c[j0 * cw + i0]) * tx;
            let b = c[j1 * cw + i0] + (c[j1 * cw + i1] - c[j1 * cw + i0]) * tx;
            row[x] = (row[x] + a + (b - a) * ty).max(0.0);
        }
    });
}

fn v_cycle(u: &mut [f32], rhs: &[f32], dm: &[f32], w: usize, h: usize, screen: f32) {
    let mut snap = vec![0.0f32; w * h];
    if w.min(h) <= 24 {
        for _ in 0..16 {
            rb_sweep_cutcell(u, &mut snap, rhs, dm, w, h, screen);
        }
        return;
    }
    for _ in 0..2 {
        rb_sweep_cutcell(u, &mut snap, rhs, dm, w, h, screen);
    }
    let res = cutcell_residual(u, rhs, dm, w, h, screen);
    let (cdm, cw, ch) = restrict_2x(dm, w, h, 0.5);
    let (crhs, _, _) = restrict_2x(&res, w, h, 4.0);
    let mut cu = vec![0.0f32; cw * ch];
    v_cycle(&mut cu, &crhs, &cdm, cw, ch, screen * 4.0);
    prolong_add(u, &cu, dm, w, h, cw, ch);
    for _ in 0..2 {
        rb_sweep_cutcell(u, &mut snap, rhs, dm, w, h, screen);
    }
}

/// Solves `lap(u) - u / lc_men^2 = -1` (in mm^2) on the smooth sub-pixel contact
/// line (`dm_px > 0`, in pixels) using Full Multigrid with Shortley-Weller cut-cell
/// boundary conditions, returning a smooth 0..1 convex spherical-cap / meniscus profile.
fn solve_dome_profile(dm_px: &[f32], bw: usize, bh: usize, px_mm: f32, lc_mm: f32) -> Vec<f32> {
    let lc_men = (0.76 * lc_mm).max(0.55);
    // For very large bboxes (> 1024px), solve at half resolution and smoothly upsample.
    if bw.max(bh) > 1024 {
        let (cdm, cw, ch) = restrict_2x(dm_px, bw, bh, 0.5);
        let cprof = solve_dome_profile(&cdm, cw, ch, px_mm * 2.0, lc_mm);
        let mut out = vec![0.0f32; bw * bh];
        par::rows_mut(&mut out, bw, |y, row| {
            let gy = (y as f64 + 0.5) * 0.5 - 0.5;
            for (x, o) in row.iter_mut().enumerate() {
                if dm_px[y * bw + x] <= 0.0 {
                    *o = 0.0;
                } else {
                    let gx = (x as f64 + 0.5) * 0.5 - 0.5;
                    *o = bspline(&cprof, cw, ch, gx, gy).clamp(0.0, 1.0);
                }
            }
        });
        return out;
    }
    let screen = (px_mm / lc_men) * (px_mm / lc_men);
    let rhs = vec![1.0f32; bw * bh];
    let mut u = vec![0.0f32; bw * bh];
    // Full Multigrid start + 1 V-cycle converges to <0.2% error across all drop sizes!
    if bw.min(bh) > 24 {
        let (cdm, cw, ch) = restrict_2x(dm_px, bw, bh, 0.5);
        let crhs = vec![4.0f32; cw * ch];
        let mut cu = vec![0.0f32; cw * ch];
        v_cycle(&mut cu, &crhs, &cdm, cw, ch, screen * 4.0);
        prolong_add(&mut u, &cu, dm_px, bw, bh, cw, ch);
    }
    v_cycle(&mut u, &rhs, dm_px, bw, bh, screen);
    let scale = px_mm * px_mm;
    // Regularization `a` keeps contact-line normals smooth and finite (preventing
    // 1-pixel normal cliffs) while making small beads plump spherical domes!
    let a = 0.16 * lc_men;
    let inv_plat = 1.0 / ((a * a + 4.0 * lc_men * lc_men).sqrt() - a);
    let mut out = vec![0.0f32; bw * bh];
    par::rows_mut(&mut out, bw, |y, row| {
        for x in 0..bw {
            let k = y * bw + x;
            if dm_px[k] <= 0.0 {
                row[x] = 0.0;
            } else {
                let u_mm2 = u[k] * scale;
                let h_dome = (a * a + 4.0 * u_mm2).sqrt() - a;
                row[x] = (h_dome * inv_plat).clamp(0.0, 1.0);
            }
        }
    });
    out
}

/// Draws `sim` onto `layer` and returns the film height and coverage.
/// Refuses draws whose scratch would be absurdly large: the output-size height,
/// coverage and gloss rows plus the per-pixel mask, distance and dome buffers over the
/// area the liquid covers.
pub fn check_budget(layer: &Layer, sim: &Sim, op: &str) -> doodla_core::Result<()> {
    use doodla_core::op::{MAX_BYTES, MAX_PIXELS, check_alloc, check_grid};
    let n = check_grid(op, "output", layer.width, layer.height, MAX_PIXELS)?;
    // Three output-size rows, up to eight liquid-area buffers, and the grid buffers.
    let grid = sim.nx * sim.ny * (CC + 16);
    check_alloc(op, "drawing scratch", n.saturating_mul(11).saturating_add(grid), 4, 4 * MAX_BYTES)?;
    Ok(())
}

/// Draws `sim` onto `layer` and returns the film height and coverage.
pub fn draw(layer: &mut Layer, sim: &Sim, o: &DrawOpts) -> Drawn {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Drawn { height: Field::like_layer(layer), coverage: Field::like_layer(layer) };
    }
    let ext = layer.extent();
    let d = layer.density;
    let mm = sim.mm as f32;
    let dots = &sim.dots;
    let palette = &sim.palette;

    // Check whether this draw will actually produce visible 3D relief or wet sheen
    // before preparing fields so flat ink/watercolor skips plateau relief prep.
    let max_sim_h = sim.h.iter().cloned().fold(0.0f32, f32::max);
    let max_dot_h = dots.iter().map(|dt| dt.h0).fold(0.0f32, f32::max);
    let max_solid = palette.iter().map(|e| e.q[P_SOLID]).fold(0.0f32, f32::max);
    let max_film_est = max_sim_h.max(max_dot_h) * if o.dry { max_solid } else { 1.0 };
    let needs_relief = o.relief > 0.0 && (max_film_est > LIT_FROM || !o.dry);

    let prep = prepare(sim, needs_relief);
    let (nx, ny) = (prep.nx, prep.ny);
    let px_doc = 1.0 / d;
    let px_mm = (px_doc * sim.mm) as f32;
    let cell_px = sim.cell * d;
    let feature = if sim.paper_height.is_some() { 0.45 / sim.mm } else { 0.85 / sim.mm };
    let edge = Edge {
        noise: Noise::new(sim.seed ^ 0xed6e),
        feature,
        px_mm: d / sim.mm,
        amp: (0.36 * (0.20 * sim.roughness as f64) / sim.dx()) as f32,
        mm: sim.mm,
    };
    let tiles = DotTiles::new(sim, layer);
    let slot_q = sim.slot_q();
    let mut slot_pig = [0.0f32; SLOTS];
    for (s, q) in slot_q.iter().enumerate() {
        if let Some(q) = q {
            slot_pig[s] = (P_K..P_K + 3).chain(P_S..P_S + 3).map(|c| q[c]).sum();
        }
    }
    let snap_half = (0.12 / cell_px as f32).clamp(0.01, 0.5);

    // Pixel bounding box of cells that can change.
    let mut any = (usize::MAX, usize::MAX, 0usize, 0usize);
    for j in 0..ny {
        for i in 0..nx {
            if prep.active[j * nx + i] != 0 {
                any = (any.0.min(i), any.1.min(j), any.2.max(i), any.3.max(j));
            }
        }
    }
    let to_px = |x: f64, y: f64| ((x - ext.x) * d, (y - ext.y) * d);
    let mut bx = (w, h, 0usize, 0usize);
    if any.0 != usize::MAX {
        let (x0, y0) = sim.cell_center(any.0, any.1);
        let (x1, y1) = sim.cell_center(any.2, any.3);
        let m = 2.0 * sim.cell;
        let (a, b) = to_px(x0 - m, y0 - m);
        let (c, e) = to_px(x1 + m, y1 + m);
        bx = (
            a.floor().max(0.0) as usize,
            b.floor().max(0.0) as usize,
            c.ceil().max(0.0) as usize,
            e.ceil().max(0.0) as usize,
        );
    }
    for dot in dots {
        let r = dot.r * 1.3 + 2.0 * px_doc;
        let (a, b) = to_px(dot.x - r, dot.y - r);
        let (c, e) = to_px(dot.x + r, dot.y + r);
        bx = (
            bx.0.min(a.floor().max(0.0) as usize),
            bx.1.min(b.floor().max(0.0) as usize),
            bx.2.max(c.ceil().max(0.0) as usize),
            bx.3.max(e.ceil().max(0.0) as usize),
        );
    }
    let (bx0, by0, bx1, by1) = (bx.0, bx.1, bx.2.min(w), bx.3.min(h));
    let empty = Drawn { height: Field::like_layer(layer), coverage: Field::like_layer(layer) };
    if bx1 <= bx0 || by1 <= by0 {
        return empty;
    }
    let (bw, bh) = (bx1 - bx0, by1 - by0);
    let center = |px: usize, py: usize| (ext.x + (px as f64 + 0.5) * px_doc, ext.y + (py as f64 + 0.5) * px_doc);

    // Coarse 32x32 pixel tile activity mask so Pass 1 & Pass 2 skip blank tiles in O(1).
    let tile_sz = tiles.tile;
    let tw = tiles.tw;
    let th = h.div_ceil(tile_sz);
    let mut tile_active = vec![false; tw * th];
    for ty in (by0 / tile_sz)..=((by1 - 1) / tile_sz) {
        let py0 = ty * tile_sz;
        let py1 = (py0 + tile_sz).min(h) - 1;
        let (_, y0) = center(0, py0);
        let (_, y1) = center(0, py1);
        let (_, gy0) = sim.to_grid(0.0, y0);
        let (_, gy1) = sim.to_grid(0.0, y1);
        let iy0 = (gy0.floor() as isize - 1).clamp(0, ny as isize - 1) as usize;
        let iy1 = (gy1.ceil() as isize + 1).clamp(0, ny as isize - 1) as usize;
        for tx in (bx0 / tile_sz)..=((bx1 - 1) / tile_sz) {
            if !tiles.lists[ty * tw + tx].is_empty() {
                tile_active[ty * tw + tx] = true;
                continue;
            }
            let px0 = tx * tile_sz;
            let px1 = (px0 + tile_sz).min(w) - 1;
            let (x0, _) = center(px0, 0);
            let (x1, _) = center(px1, 0);
            let (gx0, _) = sim.to_grid(x0, 0.0);
            let (gx1, _) = sim.to_grid(x1, 0.0);
            let ix0 = (gx0.floor() as isize - 1).clamp(0, nx as isize - 1) as usize;
            let ix1 = (gx1.ceil() as isize + 1).clamp(0, nx as isize - 1) as usize;
            'scan: for iy in iy0..=iy1 {
                let row = &prep.active[iy * nx..];
                for ix in ix0..=ix1 {
                    if row[ix] != 0 {
                        tile_active[ty * tw + tx] = true;
                        break 'scan;
                    }
                }
            }
        }
    }

    let sheet = sim.grid_extent();
    let needs_ring = o.dry && o.ring > 0.0 && (prep.has_ring || prep.has_stain);
    let inv_cell_px = 1.0 / cell_px as f32;
    let edge_band = edge.amp + 0.18;
    let has_water = prep.has_water;
    let has_stain = prep.has_stain;
    let paper_h = sim.paper_height.as_deref();
    let paper_a = sim.paper_absorb.as_deref();

    // Pass 1: smooth C^2 cubic B-spline implicit surface with gradient-normalized AA.
    // Cache `mg` and `ms` so Pass 2 never recomputes B-spline or edge noise!
    let mut mask = vec![0.0f32; bw * bh];
    let mut mg_buf = vec![0.0f32; bw * bh];
    let mut ms_buf = if has_stain { vec![0.0f32; bw * bh] } else { Vec::new() };

    {
        type Pass1Row<'a> = (&'a mut [f32], &'a mut [f32], Option<&'a mut [f32]>);
        let mut p1_rows: Vec<Pass1Row<'_>> = if has_stain {
            mask.chunks_mut(bw)
                .zip(mg_buf.chunks_mut(bw))
                .zip(ms_buf.chunks_mut(bw))
                .map(|((a, b), c)| (a, b, Some(c)))
                .collect()
        } else {
            mask.chunks_mut(bw).zip(mg_buf.chunks_mut(bw)).map(|(a, b)| (a, b, None)).collect()
        };
        par::rows_mut(&mut p1_rows, 1, |ry, slot| {
            let py = by0 + ry;
            let ty = py / tile_sz;
            let (mrow, mgrow, mut msrow) = (&mut slot[0].0, &mut slot[0].1, slot[0].2.as_deref_mut());
            let mut rx = 0usize;
            while rx < bw {
                let px_start = bx0 + rx;
                let tx = px_start / tile_sz;
                let rx_end = (((tx + 1) * tile_sz).saturating_sub(bx0)).min(bw);
                if !tile_active[ty * tw + tx] {
                    rx = rx_end;
                    continue;
                }
                let tile_dots = &tiles.lists[ty * tw + tx];
                for rx_i in rx..rx_end {
                    let px = bx0 + rx_i;
                    let (x, y) = center(px, py);
                    let (gx0, gy0) = sim.to_grid(x, y);
                    let ix = (gx0.round() as isize).clamp(0, nx as isize - 1) as usize;
                    let iy = (gy0.round() as isize).clamp(0, ny as isize - 1) as usize;
                    let active_cell = prep.active[iy * nx + ix] != 0;
                    if !active_cell && tile_dots.is_empty() {
                        continue;
                    }
                    let mut wob_cached = None;
                    let mut get_wob = || *wob_cached.get_or_insert_with(|| edge.displace(x, y));

                    let mut m = 0.0f32;
                    if active_cell {
                        let (gx, gy, water) = if has_water {
                            let wv = bilinear(&prep.water, nx, ny, 1, 0, gx0, gy0);
                            if wv > 0.02 {
                                let ph = paper_h.map_or(0.5, |f| f.sample(x, y).clamp(0.0, 1.0));
                                let pa = paper_a.map_or(0.5, |f| f.sample(x, y).clamp(0.0, 1.0));
                                let (wx, wy) = edge.wet_warp(sim, x, y, wv, ph, pa);
                                (wx, wy, wv)
                            } else {
                                (gx0, gy0, wv)
                            }
                        } else {
                            (gx0, gy0, 0.0)
                        };
                        let (p, dpx, dpy) = bspline_val_grad(&prep.pres, nx, ny, gx, gy);

                        let mg = if p <= 0.5 - edge_band {
                            0.0
                        } else if p >= 0.5 + edge_band {
                            1.0
                        } else {
                            let wob = get_wob();
                            let grad_px = (dpx * dpx + dpy * dpy).sqrt() * inv_cell_px;
                            let half_px = 0.85 + 0.4 * water;
                            let d_px = (p + wob - 0.5) / grad_px.max(0.08 * inv_cell_px);
                            smoothstep(-half_px, half_px, d_px)
                        };
                        // Nothing lies past the sheet's edge.
                        let inside =
                            ((x - sheet.x).min(sheet.x + sheet.w - x).min(y - sheet.y).min(sheet.y + sheet.h - y)
                                / px_doc
                                + 0.5)
                                .clamp(0.0, 1.0) as f32;
                        let mg = mg * inside;
                        mgrow[rx_i] = mg;
                        m = mg;

                        if let Some(ms_r) = msrow.as_deref_mut() {
                            let (sp, dsx, dsy) = bspline_val_grad(&prep.spres, nx, ny, gx, gy);
                            let ms = if sp <= 0.5 - edge_band {
                                0.0
                            } else if sp >= 0.5 + edge_band {
                                1.0
                            } else {
                                let wob = get_wob();
                                let grad_px = (dsx * dsx + dsy * dsy).sqrt() * inv_cell_px;
                                let half_px = 0.75 + 0.4 * water;
                                let d_px = (sp + 0.6 * wob - 0.5) / grad_px.max(0.08 * inv_cell_px);
                                smoothstep(-half_px, half_px, d_px)
                            };
                            let ms = ms * inside;
                            ms_r[rx_i] = ms;
                            if ms > 0.0 {
                                m = m.max(ms * bilinear(&prep.ssharp, nx, ny, 1, 0, gx, gy));
                            }
                        }
                    }

                    if !tile_dots.is_empty() {
                        let dot_pad = 1.65 + 0.2 * edge.amp as f64;
                        let mut wob_dot = None;
                        for &i in tile_dots {
                            let dot = &dots[i as usize];
                            let rmax = dot.r * dot_pad + 2.0 * px_doc;
                            let dx = x - dot.x;
                            let dy = y - dot.y;
                            if dx * dx + dy * dy > rmax * rmax {
                                continue;
                            }
                            let wob = *wob_dot.get_or_insert_with(|| get_wob() * 0.15);
                            if let Some((dm, _)) = dot_hit(dot, x, y, px_doc, wob) {
                                m = m.max(dm);
                            }
                        }
                    }
                    mrow[rx_i] = m;
                }
                rx = rx_end;
            }
        });
    }

    // Sub-pixel Euclidean SDF (in pixels, positive inside) + cut-cell dome profile.
    let (depth_mm_dense, depth_bnd, dome_prof) = if needs_relief {
        // Need full interior SDF for smooth cut-cell dome/meniscus.
        let sd_px = core_sdf(&mask, bw, bh, DistEdge::Coverage);
        let dm_px: Vec<f32> = sd_px.into_iter().map(|v| -v).collect();
        let prof = solve_dome_profile(&dm_px, bw, bh, px_mm, prep.lc_mm);
        let dm_mm = if needs_ring { Some(dm_px.into_iter().map(|v| v * px_mm).collect::<Vec<f32>>()) } else { None };
        (dm_mm, None, Some(prof))
    } else if needs_ring {
        // Flat matte dried ink/watercolor: query BoundedSdf directly without materializing a dense buffer.
        let margin_px = (4.0 * RING_MM / px_mm).max(4.0);
        let bnd = core_sdf_bounded(&mask, bw, bh, DistEdge::Coverage, margin_px);
        (None, Some(bnd), None)
    } else {
        (None, None, None)
    };

    // Pass 2: color, wet-paper feathering/blooms, and smooth film height.
    let ring_w = RING_MM.max(0.8 * px_mm);
    let gloss_override = o.gloss;
    let mut height = vec![0.0f32; w * h];
    let mut gloss_cov = if needs_relief { vec![0.0f32; w * h] } else { Vec::new() };
    let mut coverage = vec![0.0f32; w * h];
    let stain = &sim.stain;
    let stride = w * 4;
    let dot_pad = 1.65 + 0.2 * edge.amp as f64;

    {
        let mut rows: Vec<RowSet<'_>> = if needs_relief {
            layer
                .data
                .chunks_mut(stride)
                .zip(height.chunks_mut(w).zip(gloss_cov.chunks_mut(w).map(Some).zip(coverage.chunks_mut(w))))
                .skip(by0)
                .take(bh)
                .collect()
        } else {
            layer
                .data
                .chunks_mut(stride)
                .zip(height.chunks_mut(w).zip(std::iter::repeat_with(|| None).zip(coverage.chunks_mut(w))))
                .skip(by0)
                .take(bh)
                .collect()
        };
        par::rows_mut(&mut rows, 1, |ry, slot| {
            let (pix, (hrow, (mut grow, crow))) =
                (&mut slot[0].0, (&mut slot[0].1.0, (slot[0].1.1.0.as_deref_mut(), &mut slot[0].1.1.1)));
            let py = by0 + ry;
            let ty = py / tile_sz;
            let row_off = ry * bw;
            let mut rx = 0usize;
            while rx < bw {
                let px_start = bx0 + rx;
                let tx = px_start / tile_sz;
                let rx_end = (((tx + 1) * tile_sz).saturating_sub(bx0)).min(bw);
                if !tile_active[ty * tw + tx] {
                    rx = rx_end;
                    continue;
                }
                let tile_dots = &tiles.lists[ty * tw + tx];
                for rx_i in rx..rx_end {
                    let px = bx0 + rx_i;
                    let idx = row_off + rx_i;
                    let mg = mg_buf[idx];
                    let ms = if has_stain { ms_buf[idx] } else { 0.0 };
                    // Fast blank-pixel skip when no grid liquid/stain, no wet paper, and no nearby dots.
                    if mg <= 0.0 && ms <= 0.0 && tile_dots.is_empty() && !has_stain && !has_water {
                        continue;
                    }
                    let (x, y) = center(px, py);
                    let (gx0, gy0) = sim.to_grid(x, y);
                    let ix = (gx0.round() as isize).clamp(0, nx as isize - 1) as usize;
                    let iy = (gy0.round() as isize).clamp(0, ny as isize - 1) as usize;
                    let active_cell = prep.active[iy * nx + ix] != 0;
                    if !active_cell && tile_dots.is_empty() {
                        continue;
                    }

                    // Check if any dot in this tile is actually within reach of (x, y)
                    // before paying for paper_h, grain B-spline, or edge noise!
                    let near_dot = if !tile_dots.is_empty() {
                        tile_dots.iter().any(|&i| {
                            let dot = &dots[i as usize];
                            let rmax = dot.r * dot_pad + 2.0 * px_doc;
                            let dx = x - dot.x;
                            let dy = y - dot.y;
                            dx * dx + dy * dy <= rmax * rmax
                        })
                    } else {
                        false
                    };
                    if !active_cell && !near_dot {
                        continue;
                    }

                    // Skip blank pixels inside active_cell when no liquid, no nearby dot, no water, and no soft stain.
                    if mg <= 0.0 && ms <= 0.0 && !near_dot && !has_water {
                        if !has_stain {
                            continue;
                        }
                        let t0 = Taps::new(nx, ny, gx0, gy0);
                        if t0.get(&prep.spres, 1, 0) <= 1e-6 {
                            continue;
                        }
                    }

                    // Sample paper height once per active pixel; paper absorbency only when wet.
                    let ph_raw = paper_h.map(|f| f.sample(x, y).clamp(0.0, 1.0));
                    let pa_raw = if has_water { paper_a.map(|f| f.sample(x, y).clamp(0.0, 1.0)) } else { None };

                    let (gx, gy, water) = if has_water && active_cell {
                        let wv = bilinear(&prep.water, nx, ny, 1, 0, gx0, gy0);
                        if wv > 0.02 {
                            let ph = ph_raw.unwrap_or(0.5);
                            let pa = pa_raw.unwrap_or(0.5);
                            let (wx, wy) = edge.wet_warp(sim, x, y, wv, ph, pa);
                            (wx, wy, wv)
                        } else {
                            (gx0, gy0, wv)
                        }
                    } else {
                        (gx0, gy0, 0.0)
                    };

                    let taps = Taps::new(nx, ny, gx, gy);
                    let mut kx = [0.0f32; 3];
                    let mut sx = [0.0f32; 3];
                    let mut film = 0.0f32;
                    let mut gloss_w = 0.0f32;
                    let mut liquid_h = 0.0f32;
                    let ring_d = if let Some(dd) = &depth_mm_dense {
                        Some(dd[idx])
                    } else if let Some(bnd) = &depth_bnd {
                        if bnd.empty {
                            Some(0.0)
                        } else {
                            let s = bnd.at(rx_i, ry);
                            Some(if s.is_finite() {
                                -s * px_mm
                            } else if s < 0.0 {
                                1e3
                            } else {
                                -1e3
                            })
                        }
                    } else {
                        None
                    };
                    let mottle = bspline(&sim.grain, nx, ny, gx, gy).clamp(0.0, 1.0);
                    let paper_val = match ph_raw {
                        Some(f) => 0.72 * f + 0.28 * mottle,
                        None => mottle,
                    };
                    let pa_val = pa_raw.unwrap_or(0.5);

                    // Wet-paper dendritic feathering, uneven interior density, darker stopping
                    // ring, and hard crinkled cauliflower backrun tide lines!
                    let (wet_feather, wet_tide_boost, wet_cap_net, wet_crinkle) = if has_water && water > 0.04 {
                        let r_pig = bspline(&prep.fringe, nx, ny, gx, gy).clamp(0.0, 1.0);
                        let tide_v = bspline(&prep.tide, nx, ny, gx, gy).max(0.0);
                        let (cap_net, crinkle, mottle_f) = edge.fiber_network(x, y, paper_val, pa_val);

                        // Branching fibrous front: ink wicks far along high-conductance fiber
                        // veins & paper valleys, stopping crisply with clean gaps between fingers.
                        let front = r_pig + 0.80 * (cap_net - 0.44) * water;
                        const T_STOP: f32 = 0.29;
                        let fw = (0.042 + 0.10 * px_mm).clamp(0.042, 0.16);
                        let dendrite = smoothstep(T_STOP - fw, T_STOP + fw, front);

                        // Narrow crisp capillary stopping ring right along the branching finger
                        // tips (modulated by fiber network so straight wash edges don't get boxed).
                        let d_stop = (front - T_STOP).max(0.0);
                        let ring_peak = (-(d_stop - 0.028) * (d_stop - 0.028) / (0.024 * 0.024)).exp()
                            * smoothstep(0.0, 0.012, d_stop);
                        let rim_lift = (0.35 + 0.65 * smoothstep(0.10, 0.60, cap_net))
                            * (1.0 + 1.15 * (1.0 - r_pig).clamp(0.0, 1.0));
                        let stop_ring = 1.0 + 1.85 * water * o.ring.clamp(0.0, 2.0) * ring_peak * rim_lift;

                        // Smooth organic interior pooling (no abrupt ring-shaped core hole).
                        let core_dep = 1.0 - 0.18 * water * r_pig * r_pig;
                        // Gentle uneven pooling: a wet wash stays smooth and luminous.
                        let uneven = (0.76 + 0.48 * mottle_f).clamp(0.74, 1.24);
                        let wf = dendrite * stop_ring * core_dep * (1.0 + (uneven - 1.0) * water);

                        // Hard, narrow crinkled cauliflower backrun tide line where clear water
                        // pushed wet wash pigment aside and piled it up.
                        let tide_mod = tide_v * (0.45 + 1.25 * crinkle) * (0.65 + 0.70 * (1.0 - paper_val));
                        let tide_line =
                            smoothstep(0.025, 0.085, tide_mod) * (1.0 - 0.55 * smoothstep(0.18, 0.45, tide_mod));
                        let tb = 1.0 + 2.6 * tide_line * (0.60 + 0.85 * crinkle) * o.ring.clamp(0.0, 2.0);
                        (wf.max(0.0), tb, cap_net, crinkle)
                    } else {
                        (1.0, 1.0, 0.5, 0.5)
                    };

                    // `liq` is the share still liquid (droplets kept as shapes dry on
                    // their own); the dried share keeps its pigment and its solids.
                    let mut add = |c: &dyn Fn(usize) -> f32, hh: f32, a_mm: f32, liq: f32| -> f32 {
                        if hh <= 0.0 {
                            return 0.0;
                        }
                        let mut amt = hh;
                        if o.dry && o.ring > 0.0 {
                            if let Some(dm) = ring_d {
                                let r = (c(P_RING) * o.ring).clamp(0.0, 0.95);
                                if r > 0.0 {
                                    let band = (a_mm / ring_w) * (-(dm.max(0.0)) / ring_w).exp();
                                    amt *= (1.0 - r) + r * band;
                                }
                            }
                        }
                        if o.dry {
                            amt *= (1.0 + 0.9 * c(P_GRAN) * (0.5 - paper_val)).max(0.3);
                        }
                        for ch in 0..3 {
                            kx[ch] += c(P_K + ch) * amt;
                            sx[ch] += c(P_S + ch) * amt;
                        }
                        let g = gloss_override.unwrap_or_else(|| c(P_GLOSS));
                        let solid = c(P_SOLID);
                        let f = if o.dry { hh * solid } else { hh * (liq + (1.0 - liq) * solid) };
                        film += f;
                        gloss_w += g * f;
                        liquid_h += hh * liq;
                        f
                    };

                    let mut grid_film_plat = 0.0f32;
                    let mut grid_film_raw = 0.0f32;
                    let mut pour_relief = 0.0f32;
                    if mg > 0.0 {
                        let hh_raw = bspline(&prep.h, nx, ny, gx, gy).max(0.0) * mg;
                        let mut hh_pig = hh_raw * wet_feather * wet_tide_boost;
                        let hh_plat =
                            if dome_prof.is_some() { bspline(&prep.h_plat, nx, ny, gx, gy).max(0.0) } else { hh_raw };
                        if let Some(uq) = prep.uniform_q {
                            let a_mm = if prep.has_ring { taps.get(&prep.catchment, 1, 0) } else { 0.5 };
                            grid_film_raw = add(&|ch| uq[ch], hh_pig, a_mm, 1.0);
                            grid_film_plat = if o.dry { hh_plat * uq[P_SOLID] } else { hh_plat };
                        } else {
                            let mut cv = [0.0f32; CC];
                            for (ch, v) in cv.iter_mut().enumerate() {
                                *v = taps.get(&prep.conc, CC, ch);
                            }
                            if prep.has_pour_marble && cv[P_SNAP] > 0.3 {
                                let interior_fade = dome_prof.as_ref().map_or(1.0, |p| smoothstep(0.04, 0.36, p[idx]))
                                    * smoothstep(0.18, 0.82, mg);
                                pour_relief = pour_marble(
                                    &mut cv,
                                    &prep,
                                    sim,
                                    &edge,
                                    &slot_q,
                                    x,
                                    y,
                                    gx,
                                    gy,
                                    px_mm,
                                    snap_half,
                                    interior_fade,
                                );
                            } else {
                                snap(&mut cv, &slot_q, snap_half);
                            }
                            if has_water && water > 0.04 {
                                let bloom_boost = wet_bloom_boundary(
                                    &mut cv,
                                    &slot_q,
                                    &slot_pig,
                                    wet_cap_net,
                                    wet_crinkle,
                                    water,
                                    o.ring,
                                );
                                hh_pig *= bloom_boost;
                            }
                            grid_film_raw = add(&|ch| cv[ch], hh_pig, cv[NP], 1.0);
                            grid_film_plat = if o.dry { hh_plat * cv[P_SOLID] } else { hh_plat };
                        }
                    }

                    let mut md = 0.0f32;
                    let mut md_wet = 0.0f32;
                    let (mut speck_k, mut speck_s, mut speck_cov) = ([0.0f32; 3], [0.0f32; 3], 0.0f32);
                    let mut speck_film = 0.0f32;
                    let mut dot_film = 0.0f32;
                    if near_dot {
                        let wob = edge.displace(x, y) * 0.15;
                        for &i in tile_dots {
                            let dot = &dots[i as usize];
                            if let Some((dm, q2)) = dot_hit(dot, x, y, px_doc, wob) {
                                md = md.max(dm);
                                md_wet = md_wet.max(dm * dot.wet);
                                let q = &palette[dot.liquid as usize].q;
                                if q2 < 0.0 {
                                    // A speck narrower than a pixel: full strength on the share
                                    // of the pixel it covers.
                                    let hh = dot.h0 * 0.62;
                                    for ch in 0..3 {
                                        speck_k[ch] += q[P_K + ch] * hh * dm;
                                        speck_s[ch] += q[P_S + ch] * hh * dm;
                                    }
                                    speck_cov = 1.0 - (1.0 - speck_cov) * (1.0 - dm);
                                    let f = hh * dm * if o.dry { q[P_SOLID] } else { 1.0 };
                                    speck_film += f;
                                    continue;
                                }
                                // Smooth spherical-cap height for small analytical dots (no rim cliff!).
                                let cap = ((1.0 - q2.min(1.0) * 0.88).sqrt() - 0.3464) / (1.0 - 0.3464);
                                let hh = dot.h0 * cap.max(0.0) * dm;
                                let a_mm = (0.5 * dot.r / dot.elong) as f32 * mm;
                                dot_film += add(&|ch| q[ch], hh, a_mm, dot.wet);
                            }
                        }
                    }

                    film += speck_film;
                    dot_film += speck_film;

                    // Pigment held in the paper (stain). On wet paper, attenuate sharp dry-edge
                    // cutoff so wet washes never show an artificial inner rectangle frame.
                    let mut stained = 0.0f32;
                    if has_stain && active_cell {
                        let sharp = taps.get(&prep.ssharp, 1, 0) * (1.0 - water);
                        let mut sf = (1.0 + 0.28 * (0.5 - paper_val)) * wet_feather * wet_tide_boost;
                        if o.dry && o.ring > 0.0 {
                            if let Some(dm) = ring_d {
                                let r = (0.35 * o.ring * sharp).clamp(0.0, 0.9);
                                let a_mm = taps.get(&prep.catchment, 1, 0);
                                sf *= (1.0 - r) + r * (a_mm / ring_w) * (-(dm.max(0.0)) / ring_w).exp();
                            }
                        }
                        for ch in 0..6 {
                            let soft_v = taps.get(stain, SS, ch);
                            let crisp = taps.get(&prep.stain, SS, ch) * ms;
                            let v = (soft_v + (crisp - soft_v) * sharp) * sf;
                            if ch < 3 {
                                kx[ch] += v;
                            } else {
                                sx[ch - 3] += v;
                            }
                            stained += v;
                        }
                    }

                    // Dye saturates (hue kept): scale absorption down where it is deep.
                    let kmax = kx[0].max(kx[1]).max(kx[2]);
                    let smax = sx[0].max(sx[1]).max(sx[2]);
                    if kmax > 0.3 {
                        let dye = 1.0 / (1.0 + (smax / 0.3) * (smax / 0.3));
                        let f = 1.0 / (1.0 + dye * kmax / DYE_SAT);
                        for v in &mut kx {
                            *v *= f;
                        }
                    }

                    let m = mg.max(md);
                    let wet = if o.dry { 0.0 } else { mg.max(md_wet).max(water) };
                    // Clear liquid still has a surface: keep its height, gloss and coverage.
                    if kx.iter().chain(sx.iter()).all(|&v| v <= 1e-6) && speck_cov <= 0.0 && wet <= 0.0 && film <= 1e-6
                    {
                        continue;
                    }

                    let pp = &mut pix[px * 4..px * 4 + 4];
                    let a = pp[3];
                    let inv = if a > 1e-6 { 1.0 / a } else { 0.0 };
                    let wet_dark = 1.0 - 0.22 * wet;
                    let mut rg = [0.0f32; 3];
                    for ch in 0..3 {
                        let v = srgb_to_linear_fast((pp[ch] * inv).clamp(0.0, 1.0));
                        rg[ch] = v * wet_dark;
                    }
                    // Specks: their pigment per covered area, and how much of the pixel
                    // they cover, so a pixel mixes "with speck" and "without" by area.
                    let sc = speck_cov.max(1e-6);
                    let (sk, ss) = (speck_k.map(|v| v / sc), speck_s.map(|v| v / sc));
                    let refl = |ch: usize, g: f32| -> f32 {
                        let base = km_reflect(kx[ch], sx[ch], g);
                        if speck_cov > 0.0 {
                            base + (km_reflect(kx[ch] + sk[ch], sx[ch] + ss[ch], g) - base) * speck_cov
                        } else {
                            base
                        }
                    };
                    let mut over = [0.0f32; 3];
                    for ch in 0..3 {
                        over[ch] = refl(ch, rg[ch]);
                    }
                    // Where the layer is transparent, the liquid becomes a pixel of its own
                    // whose sRGB source-over composite onto white is what drawing it on
                    // white gives (wet darkening included), and onto black nearly so.
                    let mut out_rgb = over;
                    let (mut paint, mut ap) = ([0.0f32; 3], 0.0f32);
                    if a < 0.999 {
                        let mut ws = [0.0f32; 3];
                        let mut bs = [0.0f32; 3];
                        for ch in 0..3 {
                            ws[ch] = linear_to_srgb_fast(refl(ch, wet_dark));
                            bs[ch] = linear_to_srgb_fast(refl(ch, 0.0));
                        }
                        let lift = (0..3).map(|ch| ws[ch] - bs[ch]).fold(1.0f32, f32::min).clamp(0.0, 1.0);
                        ap = 1.0 - lift;
                        for ch in 0..3 {
                            paint[ch] = (ws[ch] - lift).clamp(0.0, ap);
                        }
                    }
                    // Subtle contact-meniscus darkening right inside the glossy edge (faded
                    // out across the AA rim so outer pixels never form a jagged dark halo).
                    let mut dark = 1.0f32;
                    if let Some(prof) = &dome_prof {
                        let gl = if o.dry { gloss_w / film.max(1e-6) } else { 0.85 };
                        let rim = (1.0 - smoothstep(0.0, 0.24, prof[idx])) * smoothstep(0.18, 0.78, m);
                        dark = 1.0 - 0.16 * rim * gl.clamp(0.0, 1.0) * smoothstep(0.03, 0.2, film);
                    }
                    for v in &mut out_rgb {
                        *v *= dark;
                    }
                    // Premultiplied sRGB: the covered part keeps the liquid over what was
                    // there; the uncovered part gets the liquid's own pixel.
                    for ch in 0..3 {
                        pp[ch] = a * linear_to_srgb_fast(out_rgb[ch]) + (1.0 - a) * paint[ch] * dark;
                    }
                    pp[3] = a + (1.0 - a) * ap;

                    // Smooth 3D film height: apply the cut-cell multigrid convex dome/meniscus
                    // profile to plateau thickness near rims/small beads, while blending back
                    // interior thickness variations (impasto bristle ridges & pour undulations)
                    // deep inside wide pools.
                    let shaped_film = match &dome_prof {
                        Some(prof) => {
                            let p = prof[idx];
                            let interior = smoothstep(0.62, 0.98, p);
                            let base = grid_film_plat + (grid_film_raw - grid_film_plat) * (0.48 * interior);
                            (base * p + pour_relief * p).max(0.0) + dot_film
                        }
                        None => film,
                    };
                    hrow[px] = shaped_film / mm;
                    if let Some(grow_row) = grow.as_deref_mut() {
                        let gl = if o.dry { gloss_w / film.max(1e-6) } else { 0.85 };
                        let thick = if o.dry {
                            smoothstep(0.01, 0.10, shaped_film)
                        } else {
                            smoothstep(0.002, 0.025, liquid_h)
                        };
                        grow_row[px] = (gl * gl.sqrt() * m * thick).clamp(0.0, 1.0);
                    }
                    crow[px] = m.max(smoothstep(0.0, 0.05, stained));
                }
                rx = rx_end;
            }
        });
    }

    let height = Field::from_data(w, h, ext, height);
    let coverage = Field::from_data(w, h, ext, coverage);
    if needs_relief {
        let max_h = height.data.iter().cloned().fold(0.0f32, f32::max);
        let max_g = gloss_cov.iter().cloned().fold(0.0f32, f32::max);
        // Lighting fades in with the film rather than switching on at a threshold, so
        // frames of a film soaking away never pop.
        let lit = smoothstep(LIT_FROM, LIT_FULL, max_h * mm).max(smoothstep(0.004, 0.01, max_g));
        if lit > 0.0 {
            let faded = DrawOpts { relief: o.relief * lit, ..*o };
            if lit < 1.0 {
                for g in &mut gloss_cov {
                    *g *= lit;
                }
            }
            light_film_region(layer, &height, &gloss_cov, (bx0, by0, bx1, by1), max_h, sim, &faded);
        }
    }
    Drawn { height, coverage }
}

/// Lights the film's relief and lays a clear coat where it is glossy, restricted to
/// the active lit sub-region (padded by shadow and ambient-occlusion reach).
fn light_film_region(
    layer: &mut Layer,
    height: &Field,
    gloss: &[f32],
    bbox: (usize, usize, usize, usize),
    max_h: f32,
    sim: &Sim,
    o: &DrawOpts,
) {
    let mm = sim.mm;
    let shading = ReliefShading {
        strength: o.relief,
        ambient: 0.45,
        ambient_color: [1.0; 3],
        specular: 0.0,
        gloss: 0.5,
        shadow: 0.3,
        shadow_softness: 0.25 / mm,
        occlusion: 0.15,
        occlusion_radius: 0.8 / mm,
        keep_flat: true,
        linear: true,
    };
    let (w, h) = (layer.width, layer.height);
    let d = layer.density;
    // Pad bbox by maximum shadow throw + softness + occlusion radius.
    let ldir = o.light.dir_at(0.0, 0.0, 0.0);
    let horiz = (ldir[0] * ldir[0] + ldir[1] * ldir[1]).sqrt();
    let shadow_throw = if ldir[2] > 0.02 { (max_h * o.relief * horiz / ldir[2]) as f64 * d } else { 0.0 };
    let pad = (shadow_throw + (shading.shadow_softness + shading.occlusion_radius) * d).ceil() as usize + 8;
    let (x0, y0) = (bbox.0.saturating_sub(pad), bbox.1.saturating_sub(pad));
    let (x1, y1) = ((bbox.2 + pad).min(w), (bbox.3 + pad).min(h));
    let (rw, rh) = (x1 - x0, y1 - y0);

    // If the padded region covers almost the whole layer, light directly in place.
    if rw * rh * 5 >= w * h * 4 {
        light_in_place(layer, height, gloss, &shading, o, sim.grid_extent());
        return;
    }

    // Extract compact sub-layer, sub-height, sub-gloss, light, and copy back.
    let sub_ext =
        Rect::new(layer.origin.0 + x0 as f64 / d, layer.origin.1 + y0 as f64 / d, rw as f64 / d, rh as f64 / d);
    let mut sub_layer = Layer::new(rw, rh, d);
    sub_layer.origin = (sub_ext.x, sub_ext.y);
    let mut sub_h = vec![0.0f32; rw * rh];
    let mut sub_g = vec![0.0f32; rw * rh];
    for ry in 0..rh {
        let y = y0 + ry;
        sub_layer.data[ry * rw * 4..(ry + 1) * rw * 4].copy_from_slice(&layer.data[(y * w + x0) * 4..(y * w + x1) * 4]);
        sub_h[ry * rw..(ry + 1) * rw].copy_from_slice(&height.data[y * w + x0..y * w + x1]);
        sub_g[ry * rw..(ry + 1) * rw].copy_from_slice(&gloss[y * w + x0..y * w + x1]);
    }
    let sub_field = Field::from_data(rw, rh, sub_ext, sub_h);
    light_in_place(&mut sub_layer, &sub_field, &sub_g, &shading, o, sim.grid_extent());
    for ry in 0..rh {
        let y = y0 + ry;
        layer.data[(y * w + x0) * 4..(y * w + x1) * 4].copy_from_slice(&sub_layer.data[ry * rw * 4..(ry + 1) * rw * 4]);
    }
}

fn light_in_place(
    layer: &mut Layer,
    height: &Field,
    gloss: &[f32],
    shading: &ReliefShading,
    o: &DrawOpts,
    sheet: Rect,
) {
    // Sub-pixel Gaussian smoothing of the height field before Sobel normals eliminates
    // 1-pixel normal aliasing along curved beads, drips, brush strokes, and resin text.
    let mut h_norm = height.clone();
    doodla_core::blur::gaussian_field(&mut h_norm, 0.65, 0.65, doodla_core::blur::Edge::Extend);
    let terms = relief_terms(layer, &h_norm, &o.light, shading);
    color::to_linear_premul(&mut layer.data);
    apply_terms_linear(layer, &h_norm, &terms, &o.light, shading);
    if gloss.iter().any(|&g| g > 0.0) {
        shade_liquid_gloss(layer, gloss, &terms, &o.light, &o.env, sheet);
    }
    color::to_srgb_premul(&mut layer.data);
}

/// Precomputed studio strip for fast dielectric liquid clearcoat reflections.
#[derive(Clone, Copy, Default)]
struct GlossStrip {
    sa: f32,
    ca: f32,
    offset: f32,
    length: f32,
    inv_2we2: f32,
    gain: f32,
    soft: f32,
    inv_2soft: f32,
}

/// Physical dielectric clearcoat pass for glossy liquid paint, enamel, and resin:
/// - Does NOT double-apply diffuse shading (`apply_terms_linear` already lit the base).
/// - Aligns the studio environment's brightest softbox strip to `light.angle` so key
///   reflections sit on the lit shoulder matching cast shadows (never inverted!).
/// - Attenuates below-horizon environment strips so steep contact rims never glow white.
/// - Adds a crisp two-lobe dielectric catchlight from the key light plus subtle internal
///   lower-rim bounce for jewel-like glossy liquid beads and wet surfaces.
fn shade_liquid_gloss(
    layer: &mut Layer,
    gloss: &[f32],
    terms: &ReliefTerms,
    light: &Light,
    env: &Environment,
    sheet: Rect,
) {
    let w = layer.width;
    let d = layer.density;
    let cx = sheet.x + 0.5 * sheet.w;
    let cy = sheet.y + 0.5 * sheet.h;
    let cz = 2.5 * sheet.w.max(sheet.h).max(1.0);

    // Align the environment's brightest softbox strip with the key light azimuth.
    let key_az = match light.position {
        Some([lx, ly, _]) => (ly - cy).atan2(lx - cx) as f32,
        None => light.angle as f32,
    };
    let mut best_i = 0.0f32;
    let mut strip_az = key_az;
    for st in &env.strips {
        if st.intensity > best_i {
            best_i = st.intensity;
            strip_az = if st.offset >= 0.0 { st.angle } else { st.angle + std::f32::consts::PI };
        }
    }
    let (rot_s, rot_c) = (strip_az - key_az).sin_cos();

    let roughness = 0.055f32;
    let blur = roughness * 0.6;
    let rb = roughness * 0.45;
    let soft = 0.06 + rb * 1.5;
    let inv_2soft = 1.0 / (2.0 * soft);
    let mut strips = [GlossStrip::default(); 4];
    let mut n_strips = 0usize;
    for st in &env.strips {
        if st.intensity <= 0.0 {
            continue;
        }
        let (sa, ca) = st.angle.sin_cos();
        let we2 = st.width * st.width + rb * rb;
        let gain = st.intensity * (st.width / we2.sqrt());
        strips[n_strips] =
            GlossStrip { sa, ca, offset: st.offset, length: st.length, inv_2we2: 0.5 / we2, gain, soft, inv_2soft };
        n_strips += 1;
    }

    let sky_off = blur * 0.5;
    let inv_sky = 1.0 / (1.0 + blur);
    let inv_gnd = 1.0 / (env.horizon_soft + blur);
    let inv_glow = 1.0 / (env.glow_width + blur * 0.5).max(1e-3);
    let l_fixed = light.position.is_none().then(|| light.dir_at(0.0, 0.0, 0.0));
    let lcol = [light.color[0] * light.intensity, light.color[1] * light.intensity, light.color[2] * light.intensity];
    let ox = layer.origin.0;
    let oy = layer.origin.1;
    let inv_d = 1.0 / d;

    let stride = w * 4;
    par::rows_mut(&mut layer.data, stride, |y, row| {
        let row_off = y * w;
        let wy = oy + (y as f64 + 0.5) * inv_d;
        for x in 0..w {
            let k = row_off + x;
            let g = gloss[k];
            if g <= 0.0 {
                continue;
            }
            let pp = &mut row[x * 4..x * 4 + 4];
            let a = pp[3];
            if a <= 1e-6 {
                continue;
            }
            let wx = ox + (x as f64 + 0.5) * inv_d;
            let n = terms.normals[k];
            let lit = terms.lit[k];
            let open = terms.open[k];

            // Fixed overhead camera view vector (identical in full and region renders).
            let vx = (cx - wx) as f32;
            let vy = (cy - wy) as f32;
            let vz = cz as f32;
            let v_inv = 1.0 / (vx * vx + vy * vy + vz * vz).sqrt().max(1e-6);
            let v = [vx * v_inv, vy * v_inv, vz * v_inv];

            let nv = (n[0] * v[0] + n[1] * v[1] + n[2] * v[2]).clamp(0.0, 1.0);
            // Dielectric Schlick Fresnel (n ~ 1.5 -> F0 = 0.04), gently capped at grazing
            // angles so steep contact rims never become pixelated white rings.
            let om = 1.0 - nv;
            let om2 = om * om;
            let fres = (0.04 + 0.54 * om2 * om2 * om).min(0.58);

            // Mirror reflection direction r = 2 (n.v) n - v.
            let r = [2.0 * nv * n[0] - v[0], 2.0 * nv * n[1] - v[1], 2.0 * nv * n[2] - v[2]];
            // Rays pointing below the horizon reflect the dark substrate, not studio lights!
            let above = smoothstep(-0.04, 0.24, r[2]);

            // Evaluate aligned studio environment in stereographic reflection disk.
            let r_inv = 1.0 / (1.0 + r[2].max(-0.95));
            let (qx, qy) = (r[0] * r_inv, r[1] * r_inv);
            let px = qx * rot_c - qy * rot_s;
            let py = qx * rot_s + qy * rot_c;
            let q = (px * px + py * py).sqrt();
            let qs = if env.sky_curve == 0.5 { q.sqrt() } else { q.powf(env.sky_curve) };
            let t_sky = smoothstep(0.0, 1.0, (qs - sky_off) * inv_sky);
            let t_gnd = smoothstep(0.0, 1.0, (q - 1.0) * inv_gnd);
            let t_nadir = 1.0 - 1.0 / q.max(1.0);
            let mut room = [0.0f32; 3];
            for ch in 0..3 {
                let sky = env.zenith[ch] + (env.horizon[ch] - env.zenith[ch]) * t_sky;
                let gnd = env.ground[ch] + (env.nadir[ch] - env.ground[ch]) * t_nadir;
                room[ch] = sky + (gnd - sky) * t_gnd;
            }
            let mut env_lights = 0.0f32;
            if env.glow > 0.0 {
                let u = (1.0 - q) * inv_glow;
                let u = if u < 0.0 { u * 4.0 } else { u };
                env_lights += env.glow * (-u * u).exp();
            }
            for st in &strips[..n_strips] {
                let u = px * st.ca + py * st.sa - st.offset;
                let sv = -px * st.sa + py * st.ca;
                let gauss = (-u * u * st.inv_2we2).exp();
                let win = smoothstep(0.0, 1.0, (sv + st.length + st.soft) * st.inv_2soft)
                    * (1.0 - smoothstep(0.0, 1.0, (sv - st.length + st.soft) * st.inv_2soft));
                env_lights += st.gain * gauss * win;
            }
            let strip_contrib = env_lights * above * (0.45 + 0.55 * lit) * 2.35;

            // Direct key-light two-lobe dielectric catchlight on the lit shoulder:
            // crisp glassy jewel dot (exp 72) + soft wet sheen (exp 18) so even small
            // enamel beads catch a clear, unmistakable liquid studio highlight.
            let l = l_fixed.unwrap_or_else(|| light.dir_at(wx, wy, 0.0));
            let nl = (n[0] * l[0] + n[1] * l[1] + n[2] * l[2]).max(0.0);
            let mut spec_key = 0.0f32;
            if nl > 0.0 && lit > 0.0 {
                let (hx, hy, hz) = (l[0] + v[0], l[1] + v[1], l[2] + v[2]);
                let h_inv = 1.0 / (hx * hx + hy * hy + hz * hz).sqrt().max(1e-6);
                let nh = (n[0] * hx + n[1] * hy + n[2] * hz).max(0.0) * h_inv;
                if nh > 0.0 {
                    let tight = nh.powf(72.0) * 2.45;
                    let broad = nh.powf(18.0) * 0.22;
                    spec_key = (tight + broad) * lit * smoothstep(0.0, 0.14, nl) * (0.90 + 2.4 * fres);
                }
            }

            // Very subtle opposite-rim internal bounce inside curved glossy drops.
            let opp = (-(n[0] * l[0] + n[1] * l[1])).max(0.0);
            let bounce = 0.07 * opp * n[2].clamp(0.0, 1.0) * (1.0 - n[2].clamp(0.0, 1.0)) * (0.3 + 0.7 * open);

            let inv_a = 1.0 / a;
            let atten = 1.0 - g * ((fres - 0.04).max(0.0) * 0.42);
            for ch in 0..3 {
                let base = pp[ch] * inv_a;
                let refl_env = fres * (room[ch] * (0.35 + 0.65 * open) + strip_contrib * lcol[ch]);
                let add = g * (refl_env + spec_key * lcol[ch] + bounce * base);
                let val = base * atten + add;
                // Gentle highlight shoulder above 0.90 keeps specular rims silky anti-aliased.
                let toned = if val > 0.90 { 0.90 + 0.10 * (1.0 - (-(val - 0.90) / 0.35).exp()) } else { val };
                pp[ch] = toned.clamp(0.0, 1.0) * a;
            }
        }
    });
}
