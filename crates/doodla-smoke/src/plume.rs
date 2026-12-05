//! The smoke density at time `t`, in closed form.
//!
//! Every pixel traces its air parcel backward through the time-varying wind for a
//! bounded number of steps. Whatever the parcel passed through a source at age `a`
//! is in it now, widened by diffusion for `a` seconds and thinned by `exp(-a / life)`.
//! The wind at time `t - a` is curl noise riding with the mean flow, so any `t` is
//! reached directly and neighboring times give neighboring images.

use crate::flow::{Air, Heat, Wind, WindSpec};
use crate::source::{Geo, Prim, Shape, Source, prims};
use doodla_core::noise::Noise;
use doodla_core::{Field, Rect, par};
use std::sync::Arc;

/// Everything about the smoke's motion and body, resolved to document units.
#[derive(Clone, Debug)]
pub struct Motion {
    /// The air it moves in.
    pub air: Air,
    /// How fast the plume widens with distance traveled (0 stays thin).
    pub spread: f64,
    /// Seconds for the smoke to thin to about a third.
    pub life: f64,
    /// Default source width.
    pub size: f64,
    /// How much emission pulses over time (0 steady, 1 strong puffs).
    pub puff: f64,
    /// Contrast of the lumpy texture carried along with the smoke (0 smooth).
    pub texture: f64,
    /// Size of that texture.
    pub texture_scale: f64,
    /// Column density at the smoke's visible edge, where the texture bites.
    pub edge: f64,
}

/// The resolved inputs of one render.
pub struct Scene<'a> {
    /// Sources.
    pub sources: &'a [Source],
    /// Motion.
    pub motion: &'a Motion,
    /// Obstacles (0 clear, 1 solid).
    pub obstacle: Option<Arc<Field>>,
    /// Time.
    pub t: f64,
    /// The canvas in document units (relative defaults and grid layout come from it).
    pub canvas: Rect,
}

fn heat_of(sources: &[Source]) -> Vec<Heat> {
    sources
        .iter()
        .map(|s| {
            let (x, y) = match &s.shape {
                Shape::Point { x, y } => (*x, *y),
                Shape::Polyline { pts, .. } => {
                    let n = pts.len() as f64;
                    (pts.iter().map(|p| p[0]).sum::<f64>() / n, pts.iter().map(|p| p[1]).sum::<f64>() / n)
                }
                Shape::Area { field } => (field.extent.x + field.extent.w * 0.5, field.extent.y + field.extent.h * 0.5),
            };
            Heat { x, y, temperature: s.temperature }
        })
        .collect()
}

fn bbox_of(prims: &[Prim]) -> [f32; 4] {
    let mut b = [f32::MAX, f32::MAX, f32::MIN, f32::MIN];
    for p in prims {
        b[0] = b[0].min(p.bbox[0]);
        b[1] = b[1].min(p.bbox[1]);
        b[2] = b[2].max(p.bbox[2]);
        b[3] = b[3].max(p.bbox[3]);
    }
    b
}

/// Distance from a point to the nearest primitive's geometry (area sources count
/// their box), for the laminar ramp.
fn distance_to(prims: &[Prim], x: f64, y: f64) -> f64 {
    let (x, y) = (x as f32, y as f32);
    let mut best = f32::MAX;
    for p in prims {
        let d = match &p.geo {
            Geo::Point { c } => ((x - c[0]).powi(2) + (y - c[1]).powi(2)).sqrt(),
            Geo::Seg { a, e, len, .. } => {
                let (rx, ry) = (x - a[0], y - a[1]);
                let u = (rx * e[0] + ry * e[1]).clamp(0.0, *len);
                ((rx - e[0] * u).powi(2) + (ry - e[1] * u).powi(2)).sqrt()
            }
            Geo::Area { .. } => {
                let dx = (p.bbox[0] - x).max(x - p.bbox[2]).max(0.0);
                let dy = (p.bbox[1] - y).max(y - p.bbox[3]).max(0.0);
                (dx * dx + dy * dy).sqrt()
            }
        };
        best = best.min(d);
    }
    best as f64
}

/// Column density (optical depth before `opacity`) on the pixel grid of a layer at
/// `origin` with `density` pixels per unit.
pub fn density(scene: &Scene, width: usize, height: usize, origin: (f64, f64), dens: f64) -> Vec<f32> {
    let m = scene.motion;
    let air = &m.air;
    let heat = heat_of(scene.sources);
    let speed_at = |x: f64, y: f64, temp: f64| {
        let _ = temp;
        let (vx, vy) = air.mean_at(&heat, x, y);
        (vx * vx + vy * vy).sqrt().max(air.scale * 0.02).max(1e-6)
    };
    let prims = prims(scene.sources, m.size, (m.puff, air.scale * 0.12, air.seed ^ 0x9a7c), speed_at);
    if prims.is_empty() {
        return vec![0.0; width * height];
    }
    let sb = bbox_of(&prims);
    let c = scene.canvas;
    let long = c.w.max(c.h);
    let (cx, cy) = (((sb[0] + sb[2]) * 0.5) as f64, ((sb[1] + sb[3]) * 0.5) as f64);
    let (mvx, mvy) = air.mean_at(&heat, cx, cy);
    let vref = (mvx * mvx + mvy * mvy).sqrt().max(air.scale * 0.02).max(1e-6);

    // How far back in time to look: until the smoke has thinned away, it has crossed
    // the canvas, or emission had not started yet.
    let earliest = prims.iter().map(|p| p.start).fold(f32::INFINITY, f32::min) as f64;
    let diag = (c.w * c.w + c.h * c.h).sqrt();
    let far = [(c.x, c.y), (c.x + c.w, c.y), (c.x, c.y + c.h), (c.x + c.w, c.y + c.h)]
        .iter()
        .map(|&(x, y)| ((x - cx).powi(2) + (y - cy).powi(2)).sqrt())
        .fold(0.0, f64::max);
    let _ = diag;
    let mut age = (m.life * 3.5).min(1.4 * (far + long * 0.3) / vref);
    if earliest.is_finite() {
        age = age.min((scene.t - earliest).max(0.0));
    }
    if age <= 0.0 {
        return vec![0.0; width * height];
    }

    // Grid and step: resolve the smallest eddy that survives band-limiting.
    let region = {
        let x0 = (c.x as f32).min(sb[0]) as f64 - long * 0.15;
        let y0 = (c.y as f32).min(sb[1]) as f64 - long * 0.15;
        let x1 = ((c.x + c.w) as f32).max(sb[2]) as f64 + long * 0.15;
        let y1 = ((c.y + c.h) as f32).max(sb[3]) as f64 + long * 0.15;
        [x0, y0, x1 - x0, y1 - y0]
    };
    let max_cells = 210.0 * 210.0;
    let mut air = air.clone();
    let mut smallest = air.scale / 2f64.powf(air.octaves.max(1.0) - 1.0);
    let mut cell = (smallest / 3.5).max((region[2] * region[3] / max_cells).sqrt());
    // Band-limit: drop octaves the grid cannot carry, and never resolve below 2 px.
    let px = 1.0 / dens;
    cell = cell.max(px * 2.0);
    while smallest < cell * 2.5 && air.octaves > 1.0 {
        air.octaves = (air.octaves - 0.5).max(1.0);
        smallest = air.scale / 2f64.powf(air.octaves - 1.0);
    }
    let step_len = smallest.max(long / 260.0);
    let steps = ((vref * age / step_len).ceil() as usize).clamp(12, 112);
    let dt = age / steps as f64;

    let src_dist = |x: f64, y: f64| distance_to(&prims, x, y);
    let wind = Wind::build(&WindSpec {
        air: &air,
        heat: &heat,
        source_distance: &src_dist,
        obstacle: scene.obstacle.clone(),
        region,
        cell,
        t: scene.t,
        dt,
        steps,
    });

    // Early exit: once a backward trace is well upstream of every source it will not
    // meet one again.
    let (ux, uy) = ((mvx / vref) as f32, (mvy / vref) as f32);
    let along = |x: f32, y: f32| x * ux + y * uy;
    let corners = [(sb[0], sb[1]), (sb[2], sb[1]), (sb[0], sb[3]), (sb[2], sb[3])];
    let s_min = corners.iter().map(|&(x, y)| along(x, y)).fold(f32::MAX, f32::min);
    let sig_max = prims.iter().map(|p| p.sigma0).fold(0.0, f32::max);
    let spread_max = (m.spread * vref * age) as f32;
    let upstream_margin =
        4.0 * (sig_max + spread_max) + (air.scale * air.turbulence.min(2.0) * 0.6) as f32 + 2.0 * step_len as f32;

    // Advected texture: two phases of a texture carried with the smoke, each restarted
    // when its weight is zero.
    let tex_on = m.texture > 1e-3;
    let period = (0.7 * m.texture_scale.max(1e-6) / vref).max(1e-3);
    let ph = |off: f64| {
        let u = scene.t / period + off;
        let cyc = u.floor();
        (((u - cyc) * period) as f32, cyc as i64)
    };
    let (lag1, cyc1) = ph(0.0);
    let (lag2, cyc2) = ph(0.5);
    let w1 = 1.0 - (2.0 * lag1 / period as f32 - 1.0).abs();
    let tex_seed = air.seed ^ 0x7e57_ab1e;
    let n1 = Noise::new(doodla_core::rng::hash1(tex_seed, cyc1));
    let n2 = Noise::new(doodla_core::rng::hash1(tex_seed, cyc2));
    // Puffs come in sizes from the largest eddy down to a couple of pixels; which
    // sizes show depends on how wide the plume has grown where the smoke is.
    let lam_max = m.texture_scale.max(1e-6);
    let lam_min = (4.0 / dens).max(lam_max / 16.0);
    let tex_octs = ((lam_max / lam_min).log2().floor() as usize + 1).clamp(1, 7);
    let sig0_mean = prims.iter().map(|p| p.sigma0).sum::<f32>() / prims.len() as f32;
    let tex_norm = 1.0 / (w1 * w1 + (1.0 - w1) * (1.0 - w1)).sqrt();

    // Puffing: emission rate modulated along emission time.
    let puff_rate = vref / (air.scale * 0.6).max(1e-6);
    let puff_noise = Noise::new(air.seed ^ 0x9f1f);
    let t = scene.t;
    let dtf = dt as f32;
    let life = m.life.max(1e-6) as f32;
    let spread_v = (m.spread * vref) as f32;
    let puff = m.puff as f32;
    let texture = m.texture as f32;
    let inv_edge = 1.0 / m.edge.max(1e-9) as f32;

    // Trace on a grid as coarse as the narrowest source allows: the result is smooth
    // at that scale, so it is interpolated to pixels, where the texture is added.
    let min_sigma_px = prims.iter().map(|p| p.sigma0).fold(f32::MAX, f32::min) as f64 * dens;
    let f = ((min_sigma_px / 1.6).floor() as usize).clamp(1, 4);
    let sig_px2 = (0.6 * f as f32 / dens as f32).powi(2);
    // The state of one backward trace. `jac` is how a neighborhood of the pixel is
    // deformed going back in time (the backward map's Jacobian). Each source is
    // blurred by what maps back onto it: the pixel's own footprint (so filaments
    // stretched thinner than a pixel stay smooth) and the spreading the smoke did
    // on the way (`kacc`, a covariance in today's coordinates), as an ellipse
    // `J (K + px²) Jᵀ`. With `block_r` (the radius of a block of pixels whose
    // corner this is), `clear` is how far beyond every kernel's reach the whole
    // block's smoke stays from the sources, to first order in the backward map.
    #[derive(Clone, Copy)]
    struct Tr {
        p: [f32; 2],
        d: f32,
        q1: [f32; 2],
        q2: [f32; 2],
        age_w: f32,
        jac: [f32; 4],
        kacc: [f64; 3],
        clear: f32,
        alive: bool,
    }
    let start = |px: f32, py: f32| Tr {
        p: [px, py],
        d: 0.0,
        q1: [px, py],
        q2: [px, py],
        age_w: 0.0,
        jac: [1.0, 0.0, 0.0, 1.0],
        kacc: [0.0; 3],
        clear: f32::MAX,
        alive: true,
    };
    let step = |st: &mut Tr, k: usize, block_r: f32| {
        let a0 = k as f32 * dtf;
        // Heun step backward in time.
        let (v1, g) = wind.at_grad(k, st.p[0], st.p[1]);
        st.jac = [
            st.jac[0] - dtf * (g[0] * st.jac[0] + g[1] * st.jac[2]),
            st.jac[1] - dtf * (g[0] * st.jac[1] + g[1] * st.jac[3]),
            st.jac[2] - dtf * (g[2] * st.jac[0] + g[3] * st.jac[2]),
            st.jac[3] - dtf * (g[2] * st.jac[1] + g[3] * st.jac[3]),
        ];
        // The air is (nearly) incompressible, so keep det J = 1 against drift.
        if k.is_multiple_of(4) {
            let det = st.jac[0] * st.jac[3] - st.jac[1] * st.jac[2];
            if det < 1e-3 {
                st.alive = false;
                return;
            }
            let rs = 1.0 / det.sqrt();
            st.jac.iter_mut().for_each(|v| *v *= rs);
        }
        let fro = 0.5 * (st.jac[0] * st.jac[0] + st.jac[1] * st.jac[1] + st.jac[2] * st.jac[2] + st.jac[3] * st.jac[3]);
        if fro > 1e6 {
            // Mixed beyond recognition: nothing older is visible.
            st.alive = false;
            return;
        }
        let pe = [st.p[0] - v1[0] * dtf, st.p[1] - v1[1] * dtf];
        let v2 = wind.at(k + 1, pe[0], pe[1]);
        let np = [st.p[0] - 0.5 * (v1[0] + v2[0]) * dtf, st.p[1] - 0.5 * (v1[1] + v2[1]) * dtf];
        if tex_on {
            let a1 = a0 + dtf;
            if lag1 >= a0 && lag1 < a1 {
                let f = (lag1 - a0) / dtf;
                st.q1 = [st.p[0] + (np[0] - st.p[0]) * f, st.p[1] + (np[1] - st.p[1]) * f];
            }
            if lag2 >= a0 && lag2 < a1 {
                let f = (lag2 - a0) / dtf;
                st.q2 = [st.p[0] + (np[0] - st.p[0]) * f, st.p[1] + (np[1] - st.p[1]) * f];
            }
        }
        let amid = a0 + 0.5 * dtf;
        // Spreading at rate st.d/da (spread·v·a)², moved into today's coordinates.
        let rate = 2.0 * (spread_v * spread_v * amid * dtf) as f64;
        let jd = st.jac.map(|v| v as f64);
        if rate > 0.0 {
            // J⁻¹ is the adjugate since det J = 1.
            let ji = [jd[3], -jd[1], -jd[2], jd[0]];
            st.kacc[0] += rate * (ji[0] * ji[0] + ji[1] * ji[1]);
            st.kacc[1] += rate * (ji[0] * ji[2] + ji[1] * ji[3]);
            st.kacc[2] += rate * (ji[2] * ji[2] + ji[3] * ji[3]);
        }
        let px2 = sig_px2 as f64;
        // An upper bound on the ellipse's longer axis squared (|J|² · trace K),
        // enough to tell whether any source is in reach.
        let widen2 = (fro as f64 * (st.kacc[0] + st.kacc[2] + 2.0 * px2)) as f32;
        if !(widen2 < 1e12) {
            st.alive = false;
            return;
        }
        let ellipse = || {
            let (kx, kxy, ky) = (st.kacc[0] + px2, st.kacc[1], st.kacc[2] + px2);
            // J K Jᵀ for symmetric K, kept positive definite.
            let [a, b, c, e] = jd;
            let t00 = a * kx + b * kxy;
            let t01 = a * kxy + b * ky;
            let t10 = c * kx + e * kxy;
            let t11 = c * kxy + e * ky;
            let xx = (t00 * a + t01 * b).max(0.0);
            let yy = (t10 * c + t11 * e).max(0.0);
            let lim = (xx * yy).sqrt();
            let xy = (t00 * c + t01 * e).clamp(-lim, lim);
            [xx as f32, xy as f32, yy as f32]
        };
        let lo = [st.p[0].min(np[0]), st.p[1].min(np[1])];
        let hi = [st.p[0].max(np[0]), st.p[1].max(np[1])];
        let reach = 4.0 * (sig_max * sig_max + widen2).sqrt();
        if block_r > 0.0 {
            let gx = (sb[0] - hi[0]).max(lo[0] - sb[2]).max(0.0);
            let gy = (sb[1] - hi[1]).max(lo[1] - sb[3]).max(0.0);
            st.clear = st.clear.min((gx * gx + gy * gy).sqrt() - reach - 2.0 * (2.0 * fro).sqrt() * block_r);
        }
        if !(hi[0] + reach < sb[0] || lo[0] - reach > sb[2] || hi[1] + reach < sb[1] || lo[1] - reach > sb[3]) {
            let te0 = t as f32 - a0 - dtf;
            let te1 = t as f32 - a0;
            let mut cov_cache: Option<[f32; 3]> = None;
            for pr in &prims {
                if !pr.within(st.p, np, lo, hi, 4.0 * (pr.sigma0 * pr.sigma0 + widen2).sqrt()) {
                    continue;
                }
                // The part of the step whose smoke was emitted while the source was
                // on (emission time runs from te1 at the start of the step to te0).
                let s_lo = ((te1 - pr.stop) / dtf).clamp(0.0, 1.0);
                let s_hi = ((te1 - pr.start) / dtf).clamp(0.0, 1.0);
                let win = s_hi - s_lo;
                if win <= 0.0 {
                    continue;
                }
                let mut q = pr.q;
                if puff > 0.0 {
                    let te = 0.5 * (te0 + te1);
                    let n = puff_noise.gradient2(te as f64 * puff_rate, pr.id as f64 * 7.31);
                    q *= (1.0 + puff * 1.6 * n).max(0.0);
                }
                let (pa, pb) = if win < 1.0 {
                    let lerp = |f: f32| [st.p[0] + (np[0] - st.p[0]) * f, st.p[1] + (np[1] - st.p[1]) * f];
                    (lerp(s_lo), lerp(s_hi))
                } else {
                    (st.p, np)
                };
                let cov = *cov_cache.get_or_insert_with(&ellipse);
                let (val, at) = pr.integral(pa, pb, cov);
                // Age where the smoke met the source, for its exact thinning.
                let age = a0 + (s_lo + at * win) * dtf;
                let c = q * win * val * dtf * (-age / life).exp();
                st.d += c;
                st.age_w += c * age;
            }
        }
        st.p = np;
        if wind.solid(st.p[0], st.p[1]) > 0.75 {
            st.alive = false;
            return;
        }
        if along(st.p[0], st.p[1]) < s_min - upstream_margin {
            // Keep the texture coordinates continuous past an early exit.
            if tex_on {
                if lag1 >= a0 + dtf {
                    st.q1 = st.p;
                }
                if lag2 >= a0 + dtf {
                    st.q2 = st.p;
                }
            }
            st.alive = false;
        }
    };
    // Traces a batch of neighboring points in lockstep, so each slice of the wind is
    // read while it is in cache. Returns (density, texture coordinates, mean age,
    // clearance) per point.
    let trace_batch = |pts: &[[f32; 2]], block_r: f32, out: &mut Vec<Traced>| {
        let mut sts: Vec<Tr> = pts.iter().map(|q| start(q[0], q[1])).collect();
        for k in 0..steps {
            let mut any = false;
            for st in sts.iter_mut().filter(|s| s.alive) {
                step(st, k, block_r);
                any |= st.alive;
            }
            if !any {
                break;
            }
        }
        out.clear();
        out.extend(sts.iter().map(|s| (s.d, s.q1, s.q2, if s.d > 0.0 { s.age_w / s.d } else { 0.0 }, s.clear)));
    };
    let tex_at = |d: f32, q1: [f32; 2], q2: [f32; 2], age: f32| -> f32 {
        if !tex_on || d <= 1e-5 {
            return d;
        }
        let width = (sig0_mean * sig0_mean + (spread_v * age).powi(2)).sqrt();
        let amps = puff_sizes(lam_max as f32, tex_octs, 1.8 * width);
        let t1 = billow(&n1, q1, lam_max as f32, &amps[..tex_octs]);
        let t2 = billow(&n2, q2, lam_max as f32, &amps[..tex_octs]);
        let tv = (w1 * t1 + (1.0 - w1) * t2) * tex_norm;
        // The texture moves the smoke's edge in and out (thin smoke below the edge
        // density is eaten away in rounded bites) and varies the body a little.
        let s = ((d * inv_edge).ln() + 2.4 * tv) / 0.7;
        let keep = 1.0 / (1.0 + (-s).exp());
        d * (1.0 - texture + texture * keep) * (1.0 + 0.35 * texture * tv).max(0.0)
    };

    let mut out = vec![0f32; width * height];
    if f == 1 {
        // Trace the corners of 8 x 8 pixel blocks first and skip blocks no smoke
        // can reach (most of the canvas for thin wisps).
        const B: usize = 8;
        let (bw, bh) = (width.div_ceil(B) + 1, height.div_ceil(B) + 1);
        let block_r = (B as f64 / dens * std::f64::consts::FRAC_1_SQRT_2) as f32;
        let mut corner = vec![0f32; bw * bh];
        par::rows_mut(&mut corner, bw, |j, row| {
            let py = (origin.1 + (j * B) as f64 / dens) as f32;
            let pts: Vec<[f32; 2]> = (0..row.len()).map(|i| [(origin.0 + (i * B) as f64 / dens) as f32, py]).collect();
            let mut res = Vec::new();
            trace_batch(&pts, block_r, &mut res);
            for (o, r) in row.iter_mut().zip(&res) {
                *o = r.4;
            }
        });
        par::rows_mut(&mut out, width, |y, row| {
            let py = (origin.1 + (y as f64 + 0.5) / dens) as f32;
            let j = y / B;
            let xs: Vec<usize> = (0..row.len())
                .filter(|&x| {
                    let i = x / B;
                    ![
                        corner[j * bw + i],
                        corner[j * bw + i + 1],
                        corner[(j + 1) * bw + i],
                        corner[(j + 1) * bw + i + 1],
                    ]
                    .iter()
                    .all(|&c| c > 0.0)
                })
                .collect();
            let pts: Vec<[f32; 2]> = xs.iter().map(|&x| [(origin.0 + (x as f64 + 0.5) / dens) as f32, py]).collect();
            let mut res = Vec::new();
            trace_batch(&pts, 0.0, &mut res);
            for (&x, &(d, q1, q2, age, _)) in xs.iter().zip(&res) {
                row[x] = tex_at(d, q1, q2, age);
            }
        });
        return out;
    }
    // Coarse samples at the centers of f x f blocks, one extra ring for interpolation.
    let (gw, gh) = (width.div_ceil(f) + 2, height.div_ceil(f) + 2);
    let mut coarse = vec![0f32; gw * gh * 6];
    let cell = f as f64 / dens;
    let (gx0, gy0) = (origin.0 + 0.5 * cell - cell, origin.1 + 0.5 * cell - cell);
    par::rows_mut(&mut coarse, gw * 6, |j, row| {
        let py = (gy0 + j as f64 * cell) as f32;
        let pts: Vec<[f32; 2]> = (0..gw).map(|i| [(gx0 + i as f64 * cell) as f32, py]).collect();
        let mut res = Vec::new();
        trace_batch(&pts, 0.0, &mut res);
        for (i, &(d, q1, q2, age, _)) in res.iter().enumerate() {
            row[i * 6..i * 6 + 6].copy_from_slice(&[d, q1[0], q1[1], q2[0], q2[1], age]);
        }
    });
    par::rows_mut(&mut out, width, |y, row| {
        let fy = ((origin.1 + (y as f64 + 0.5) / dens - gy0) / cell) as f32;
        let j = (fy.floor() as isize).clamp(0, gh as isize - 2) as usize;
        let ty = (fy - j as f32).clamp(0.0, 1.0);
        let wy = cubic_weights(ty);
        for (x, o) in row.iter_mut().enumerate() {
            let fx = ((origin.0 + (x as f64 + 0.5) / dens - gx0) / cell) as f32;
            let i = (fx.floor() as isize).clamp(0, gw as isize - 2) as usize;
            let tx = (fx - i as f32).clamp(0.0, 1.0);
            let wx = cubic_weights(tx);
            // Density: Catmull-Rom (smooth gradients for lighting); positions: bilinear.
            let mut d = 0.0;
            for (b, wyb) in wy.iter().enumerate() {
                let jj = (j as isize + b as isize - 1).clamp(0, gh as isize - 1) as usize;
                for (a, wxa) in wx.iter().enumerate() {
                    let ii = (i as isize + a as isize - 1).clamp(0, gw as isize - 1) as usize;
                    d += wyb * wxa * coarse[(jj * gw + ii) * 6];
                }
            }
            let d = d.max(0.0);
            if d <= 1e-6 {
                continue;
            }
            let c00 = &coarse[(j * gw + i) * 6..];
            let c10 = &coarse[(j * gw + i + 1) * 6..];
            let c01 = &coarse[((j + 1) * gw + i) * 6..];
            let c11 = &coarse[((j + 1) * gw + i + 1) * 6..];
            let lerp = |k: usize| {
                let a = c00[k] + (c10[k] - c00[k]) * tx;
                let b = c01[k] + (c11[k] - c01[k]) * tx;
                a + (b - a) * ty
            };
            *o = tex_at(d, [lerp(1), lerp(2)], [lerp(3), lerp(4)], lerp(5));
        }
    });
    out
}

/// What one trace found: density, two texture coordinates, mean age, clearance.
type Traced = (f32, [f32; 2], [f32; 2], f32, f32);

/// Amplitude of each puff size (octave `o` has size `lam_max / 2^o`): a fractal
/// falloff toward small puffs, with sizes much larger than the plume's local
/// `width` suppressed.
#[inline]
fn puff_sizes(lam_max: f32, octs: usize, width: f32) -> [f32; 8] {
    let mut a = [0f32; 8];
    let mut norm = 0.0;
    for (o, ao) in a.iter_mut().enumerate().take(octs) {
        let lam = lam_max / (1u32 << o) as f32;
        let fit = (width / lam).min(1.0);
        *ao = (lam / lam_max).powf(1.3) * fit * fit;
        norm += *ao;
    }
    if norm > 0.0 {
        a.iter_mut().for_each(|v| *v /= norm);
    }
    a
}

/// The texture smoke carries: octaves of gradient noise with the given amplitudes,
/// roughly `-1..1`.
fn billow(n: &Noise, q: [f32; 2], lam_max: f32, amps: &[f32]) -> f32 {
    let mut sum = 0.0;
    let mut freq = 1.0 / lam_max as f64;
    for (o, &a) in amps.iter().enumerate() {
        if a > 1e-4 {
            let v = n.gradient2(q[0] as f64 * freq + o as f64 * 17.3, q[1] as f64 * freq - o as f64 * 9.1);
            sum += a * v * 1.6;
        }
        freq *= 2.0;
    }
    sum
}

/// Catmull-Rom weights for the four samples around a point at fraction `t`.
#[inline]
fn cubic_weights(t: f32) -> [f32; 4] {
    let t2 = t * t;
    let t3 = t2 * t;
    [-0.5 * t3 + t2 - 0.5 * t, 1.5 * t3 - 2.5 * t2 + 1.0, -1.5 * t3 + 2.0 * t2 + 0.5 * t, 0.5 * t3 - 0.5 * t2]
}
