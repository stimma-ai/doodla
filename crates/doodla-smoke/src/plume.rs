//! The smoke density at time `t`, in closed form.
//!
//! Every pixel traces its air parcel backward through the time-varying wind for a
//! bounded number of steps. Whatever the parcel passed through a source at age `a`
//! is in it now, widened by diffusion for `a` seconds and thinned by `exp(-a / life)`.
//! The wind at time `t - a` is curl noise riding with the mean flow, so any `t` is
//! reached directly and neighboring times give neighboring images.
//!
//! Empty space is culled with a conservative forward-advected reachability mask,
//! and thin sources trace adaptively (`4x4 -> 2x2 -> 1x1`) so soft diffused smoke
//! is interpolated while crisp filaments are refined to full pixel resolution.

use crate::fast_noise::{grad2, seed_key};
use crate::flow::{Air, Heat, VortexRing, Wind, WindSpec, temp_spread_factor};
use crate::ring::{add_toroidal_rings, is_toroidal_ring};
use crate::source::{Geo, Prim, Shape, Source, point_gauss_integral, prims};
use doodla_core::op::{MAX_BYTES, check_alloc, check_count, check_grid};
use doodla_core::{Field, Rect, Result, par};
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
    /// Braided multi-strand silk filament structure (1 for wisps, 0 for billboards/billows).
    pub filament: f64,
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

fn source_center(s: &Source) -> (f64, f64) {
    match &s.shape {
        Shape::Point { x, y } => (*x, *y),
        Shape::Polyline { pts, .. } => {
            let n = pts.len().max(1) as f64;
            (pts.iter().map(|p| p[0]).sum::<f64>() / n, pts.iter().map(|p| p[1]).sum::<f64>() / n)
        }
        Shape::Area { field } => (field.extent.x + field.extent.w * 0.5, field.extent.y + field.extent.h * 0.5),
    }
}

fn heat_of(sources: &[Source]) -> Vec<Heat> {
    sources
        .iter()
        .map(|s| {
            let (x, y) = source_center(s);
            Heat { x, y, temperature: s.temperature }
        })
        .collect()
}

fn vortex_rings_of(
    sources: &[Source],
    air: &Air,
    heat: &[Heat],
    default_size: f64,
    ring_period: f64,
    max_age: f64,
    t: f64,
) -> Vec<VortexRing> {
    let mut out = Vec::new();
    for s in sources {
        if s.roll <= 0.0 || is_toroidal_ring(s) {
            continue;
        }
        let (cx, cy) = source_center(s);
        let (mvx, mvy) = air.mean_at(heat, cx, cy);
        let vm = (mvx * mvx + mvy * mvy).sqrt();
        let (dir, v_mean) = if vm > 1e-4 {
            ([(mvx / vm) as f32, (mvy / vm) as f32], vm as f32)
        } else {
            ([0.0, -1.0], air.rise.abs().max(air.scale * 0.15) as f32)
        };
        let sz = s.size.unwrap_or(default_size).max(1e-3);
        let (r0, ry0) = match s.ring_radii {
            Some([rx, ry]) => (rx as f32, ry as f32),
            None => ((sz * 0.72) as f32, 0.0f32),
        };
        // Launch times relative to the image time `t`.
        let (t_emit, period) = if let Some(st) = s.start {
            let sp = s.stop.unwrap_or(st + 0.28);
            ((0.5 * (st + sp) - t) as f32, 0.0f32)
        } else if let Some(sp) = s.stop {
            ((sp - 0.14 - t) as f32, 0.0f32)
        } else {
            let period = ring_period.max(0.8);
            ((0.13 - t).rem_euclid(period) as f32, period as f32)
        };
        let roll = s.roll as f32;
        out.push(VortexRing {
            x0: cx as f32,
            y0: cy as f32,
            dir,
            v_mean,
            v_boost: 0.42 * v_mean * roll.sqrt().min(1.8),
            tau_dec: 1.6,
            r0: r0.max(4.0),
            ry0,
            roll,
            t_emit,
            period,
            max_age: max_age as f32,
        });
    }
    out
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

/// What one trace found: density, two texture coordinates, mean age, the narrowest
/// smoke feature width in pixels and the largest stretching (half the Jacobian's
/// squared Frobenius norm) among the smoke it met. The last two are power means
/// weighted by each step's contribution, so they change continuously as a step's
/// contribution fades in or out (a hard min or max would jump).
#[derive(Clone, Copy, Default)]
struct Traced {
    d: f32,
    q1: [f32; 2],
    q2: [f32; 2],
    age: f32,
    min_sig_px: f32,
    fro_max: f32,
}

/// Active state of one backward trace.
#[derive(Clone, Copy)]
struct Tr {
    p: [f32; 2],
    d: f32,
    q1: [f32; 2],
    q2: [f32; 2],
    age_w: f32,
    jac: [f32; 4],
    kacc: [f32; 3],
    /// Sum of contribution / width^4 (squared variance), for the narrowest width.
    sig_w: f32,
    /// Sum of contribution * stretch^4, for the largest stretch.
    fro_w: f32,
    widen2: f32,
    /// Age the trace has reached.
    reached: f32,
    alive: bool,
}

/// The most primitives (segments of all paths and rings, points, areas) one render takes.
pub const MAX_PRIMS: usize = 50_000;

/// Column density (optical depth before `opacity`) on the pixel grid of a layer at
/// `origin` with `density` pixels per unit. Fails on sources too complex to trace.
pub fn density(scene: &Scene, width: usize, height: usize, origin: (f64, f64), dens: f64) -> Result<Vec<f32>> {
    if width == 0 || height == 0 {
        return Ok(Vec::new());
    }
    check_alloc("smoke", "density buffer", width.saturating_mul(height), 4 * 4, MAX_BYTES)?;
    let m = scene.motion;
    let air = &m.air;
    let heat = heat_of(scene.sources);
    let ring_period = (m.life * 0.55).clamp(1.2, 3.2);
    let speed_at = |x: f64, y: f64, _temp: f64| {
        let (vx, vy) = air.mean_at(&heat, x, y);
        (vx * vx + vy * vy).sqrt().max(air.scale * 0.02).max(1e-6)
    };

    let has_toroidal = scene.sources.iter().any(is_toroidal_ring);
    let traced_sources: Vec<Source> = if has_toroidal {
        scene.sources.iter().filter(|s| !is_toroidal_ring(s)).cloned().collect()
    } else {
        Vec::new()
    };
    let active_sources: &[Source] = if has_toroidal { &traced_sources } else { scene.sources };

    // Organic breakup along lines/paths/areas: gentle large-scale modulation keeps
    // contours soft and cloudy rather than carving parallel comb streaks.
    let wisp_patch = if air.turbulence > 1e-4 { m.filament * 0.42 } else { 0.0 };
    let patch_amt = m.puff.max(wisp_patch);
    let patch_len = if m.filament > 0.5 && m.puff < 0.2 { air.scale * 0.34 } else { air.scale * 0.46 };
    let mut prims =
        prims(active_sources, scene.t, m.size, (patch_amt, patch_len, air.seed ^ 0x9a7c), ring_period, speed_at);
    check_count("smoke", "source segments", prims.len(), MAX_PRIMS)?;
    let c = scene.canvas;
    let long = c.w.max(c.h);
    // Sources too far away for their smoke to reach the canvas within the longest
    // trace add nothing; dropping them keeps the wind grid on the canvas.
    {
        let v_all = heat
            .iter()
            .fold(air.wind.abs() + air.rise.abs(), |v, h| v.max(air.wind.abs() + (air.rise * h.temperature).abs()));
        let horizon = m.life * 3.5;
        let travel = 2.0 * horizon * v_all * (1.0 + air.turbulence) + long * 0.5;
        prims.retain(|p| {
            let gx = (c.x - p.bbox[2] as f64).max(p.bbox[0] as f64 - (c.x + c.w)).max(0.0);
            let gy = (c.y - p.bbox[3] as f64).max(p.bbox[1] as f64 - (c.y + c.h)).max(0.0);
            let blur = 6.0 * (p.sigma0 as f64 + m.spread * v_all * horizon);
            (gx * gx + gy * gy).sqrt() <= travel + blur
        });
    }
    let v_base = (air.wind * air.wind + air.rise * air.rise).sqrt().max(air.scale * 0.02).max(1e-6);

    // Measure min and max source speeds across all sources (hot + cool may coexist).
    let (mut v_max, mut v_min) = (0.0f64, f64::INFINITY);
    for h in &heat {
        let (vx, vy) = (air.wind, -air.rise * h.temperature);
        let sp = (vx * vx + vy * vy).sqrt().max(air.scale * 0.02);
        v_max = v_max.max(sp);
        v_min = v_min.min(sp);
    }
    if v_max <= 0.0 {
        v_max = v_base;
        v_min = v_base;
    }

    if prims.is_empty() {
        let mut out = vec![0.0; width * height];
        if has_toroidal {
            let far = (c.w * c.w + c.h * c.h).sqrt();
            let ring_age = (m.life * 3.5).min(1.4 * (far + long * 0.3) / v_min.max(v_base * 0.25));
            add_toroidal_rings(
                scene.sources,
                air,
                &heat,
                m,
                scene.obstacle.as_deref(),
                scene.t,
                ring_age,
                ring_period,
                width,
                height,
                origin,
                dens,
                &mut out,
            );
        }
        return Ok(out);
    }
    let sb = bbox_of(&prims);
    let (cx, cy) = (((sb[0] + sb[2]) * 0.5) as f64, ((sb[1] + sb[3]) * 0.5) as f64);
    let (mvx, mvy) = air.mean_at(&heat, cx, cy);
    let vref = (mvx * mvx + mvy * mvy).sqrt().max(v_max * 0.5).max(1e-6);

    // How far back in time to look: until the smoke has thinned away or it has crossed
    // the canvas. The horizon, the step and every sample time depend only on the
    // scene, never on `t`, so neighboring times give neighboring images; smoke fades
    // out smoothly before the horizon instead of being cut off there.
    let far = [(c.x, c.y), (c.x + c.w, c.y), (c.x, c.y + c.h), (c.x + c.w, c.y + c.h)]
        .iter()
        .map(|&(x, y)| ((x - cx).powi(2) + (y - cy).powi(2)).sqrt())
        .fold(0.0, f64::max);
    let age = (m.life * 3.5).min(1.4 * (far + long * 0.3) / v_min.max(v_base * 0.25));
    // Emission that has not started yet adds nothing, so the trace can stop there.
    let earliest = prims.iter().map(|p| p.start).fold(f32::INFINITY, f32::min) as f64;
    if earliest >= 0.0 || !(age > 0.0) {
        let mut out = vec![0.0; width * height];
        if has_toroidal && age > 0.0 {
            add_toroidal_rings(
                scene.sources,
                air,
                &heat,
                m,
                scene.obstacle.as_deref(),
                scene.t,
                age,
                ring_period,
                width,
                height,
                origin,
                dens,
                &mut out,
            );
        }
        return Ok(out);
    }

    let rings = vortex_rings_of(active_sources, air, &heat, m.size, ring_period, age, scene.t);
    let has_rings = !rings.is_empty();
    let has_obstacle = scene.obstacle.is_some();

    // Grid and step: resolve the smallest eddy that survives band-limiting.
    let region = {
        let x0 = (c.x as f32).min(sb[0]) as f64 - long * 0.15;
        let y0 = (c.y as f32).min(sb[1]) as f64 - long * 0.15;
        let x1 = ((c.x + c.w) as f32).max(sb[2]) as f64 + long * 0.15;
        let y1 = ((c.y + c.h) as f32).max(sb[3]) as f64 + long * 0.15;
        [x0, y0, x1 - x0, y1 - y0]
    };
    let max_cells = 240.0 * 240.0;
    let mut air = air.clone();
    let mut smallest = air.scale / 2f64.powf(air.octaves.max(1.0) - 1.0);
    let mut cell = (smallest / 3.5).max((region[2] * region[3] / max_cells).sqrt());
    // Band-limit: drop octaves the grid cannot carry, and never resolve below 2 px. A
    // very long, thin region still gets a bounded number of cells along each side.
    let px = 1.0 / dens;
    cell = cell.max(px * 2.0).max(region[2].max(region[3]) / 600.0);
    while smallest < cell * 2.5 && air.octaves > 1.0 {
        air.octaves = (air.octaves - 0.5).max(1.0);
        smallest = air.scale / 2f64.powf(air.octaves - 1.0);
    }
    let mut step_len = smallest.max(long / 260.0);
    if has_obstacle {
        // Finer steps around obstacles so curved ceiling/ball flows stay crisp.
        step_len = step_len.min((cell * 2.4).max(long / 140.0));
    }
    if has_rings {
        let min_r = rings.iter().map(|r| r.r0 as f64).fold(f64::INFINITY, f64::min);
        step_len = step_len.min((min_r * 0.45).max(long / 180.0));
    }
    let max_steps = if has_obstacle || has_rings { 144 } else { 112 };
    let full_steps = ((v_max * age / step_len).ceil().min(1e6) as usize).clamp(12, max_steps);
    let dt = age / full_steps as f64;
    // The trace steps back along a fixed lattice of absolute times `n * dt`, after one
    // partial step from `t` to the lattice. Moving `t` then changes only that first
    // step, so the integration error (which turbulence amplifies along old, stretched
    // smoke) does not shift from frame to frame and motion stays smooth.
    let lattice = (scene.t / dt).floor();
    let first = scene.t - lattice * dt;
    let live = if earliest.is_finite() { -earliest } else { f64::INFINITY };
    let mut sched: Vec<(f32, f32)> = Vec::with_capacity(full_steps + 1);
    let mut times = vec![scene.t];
    let mut a = 0.0f64;
    if first > dt * 1e-6 {
        sched.push((0.0, first as f32));
        times.push(lattice * dt);
        a = first;
    }
    for j in 1..=full_steps {
        if a >= age || a >= live {
            break;
        }
        sched.push((a as f32, dt as f32));
        times.push((lattice - j as f64) * dt);
        a += dt;
    }
    if sched.is_empty() {
        let mut out = vec![0.0; width * height];
        if has_toroidal {
            add_toroidal_rings(
                scene.sources,
                &air,
                &heat,
                m,
                scene.obstacle.as_deref(),
                scene.t,
                age,
                ring_period,
                width,
                height,
                origin,
                dens,
                &mut out,
            );
        }
        return Ok(out);
    }

    let nodes = check_grid(
        "smoke",
        "wind grid",
        (region[2] / cell).ceil() as usize + 3,
        (region[3] / cell).ceil() as usize + 3,
        1 << 20,
    )?;
    check_alloc("smoke", "wind slices", nodes.saturating_mul(times.len()), 6 * 4, MAX_BYTES)?;
    let src_dist = |x: f64, y: f64| distance_to(&prims, x, y);
    let wind = Wind::build(&WindSpec {
        air: &air,
        heat: &heat,
        source_distance: &src_dist,
        obstacle: scene.obstacle.clone(),
        rings: &rings,
        region,
        cell,
        t: scene.t,
        times: &times,
    });

    // Early exit: once a backward trace is well upstream of every source it will not
    // meet one again. Only enable directional upstream exit when all sources flow in
    // the same general hemisphere and there are no rolling vortex rings.
    let (ux, uy) = ((mvx / vref) as f32, (mvy / vref) as f32);
    let aligned_flow = !has_rings
        && !has_obstacle
        && heat.iter().all(|h| {
            let (vx, vy) = (air.wind, -air.rise * h.temperature);
            let sp = (vx * vx + vy * vy).sqrt();
            sp > 1e-4 && ((vx / sp) as f32 * ux + (vy / sp) as f32 * uy) > 0.5
        });
    let along = |x: f32, y: f32| x * ux + y * uy;
    let corners = [(sb[0], sb[1]), (sb[2], sb[1]), (sb[0], sb[3]), (sb[2], sb[3])];
    let s_min = corners.iter().map(|&(x, y)| along(x, y)).fold(f32::MAX, f32::min);
    let sig_max = prims.iter().map(|p| p.sigma0).fold(0.0, f32::max);
    let max_spread_fac = heat.iter().map(|h| temp_spread_factor(h.temperature)).fold(1.0, f64::max);
    let turb_diff = 0.032 * air.turbulence.min(1.5) * vref;
    let spread_max = ((m.spread * v_base * max_spread_fac + turb_diff) * age) as f32;
    let upstream_margin =
        4.5 * (sig_max + spread_max) + (air.scale * air.turbulence.min(2.0) * 0.6) as f32 + 2.0 * step_len as f32;
    let bound_pad = (long * 0.8 + spread_max as f64 * 2.0) as f32;
    let bound_box = [
        (c.x as f32).min(sb[0]) - bound_pad,
        (c.y as f32).min(sb[1]) - bound_pad,
        ((c.x + c.w) as f32).max(sb[2]) + bound_pad,
        ((c.y + c.h) as f32).max(sb[3]) + bound_pad,
    ];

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
    let sk1 = seed_key(doodla_core::rng::hash1(tex_seed, cyc1));
    let sk2 = seed_key(doodla_core::rng::hash1(tex_seed, cyc2));
    // Puffs come in sizes from the largest eddy down to a couple of pixels; which
    // sizes show depends on how wide the plume has grown where the smoke is.
    let lam_max = m.texture_scale.max(1e-6);
    let lam_min = (2.8 / dens).max(lam_max / 24.0);
    let tex_octs = ((lam_max / lam_min).log2().floor() as usize + 1).clamp(1, 6);
    let sig0_mean = prims.iter().map(|p| p.sigma0).sum::<f32>() / prims.len() as f32;
    let tex_norm = 1.0 / (w1 * w1 + (1.0 - w1) * (1.0 - w1)).sqrt();

    // Puffing: emission rate modulated along emission time, analytically diffused as
    // the plume widens so it makes soft lobes instead of sharp topographic bands.
    let puff_len = (air.scale * 0.65).max(1e-6);
    let puff_rate = v_base / puff_len;
    let inv_puff_len = (1.0 / puff_len) as f32;
    let puff_sk = seed_key(air.seed ^ 0x9f1f);
    let t = scene.t;
    let life = m.life.max(1e-6) as f32;
    // Smoke older than the horizon is not traced; it fades out over the last part.
    let (fade_end, inv_fade_len) = (age as f32, 1.0 / (0.3 * age as f32).max(1e-6));
    let horizon_fade = |a: f32| {
        let u = ((fade_end - a) * inv_fade_len).clamp(0.0, 1.0);
        u * u * (3.0 - 2.0 * u)
    };
    let spread_v = (m.spread * v_base) as f32;
    let turb_diff_v = turb_diff as f32;
    let puff = m.puff as f32;
    let texture = m.texture as f32;
    let filament = if air.turbulence > 1e-4 { m.filament.clamp(0.0, 1.0) as f32 } else { 0.0 };
    let perp = [-uy, ux];
    let inv_edge = 1.0 / m.edge.max(1e-9) as f32;
    let air_scale_f = air.scale as f32;
    let wind_has_ob = wind.has_obstacle();
    // Check steps against the obstacle at least every 0.7 of its sample spacing, so a
    // wall one sample thick cannot be stepped over.
    let ob_sub_inv = match (&scene.obstacle, wind_has_ob) {
        (Some(ob), true) => {
            let fc = (ob.extent.w / ob.width as f64).min(ob.extent.h / ob.height as f64) as f32;
            1.0 / (wind.cell_size() * 0.45).min(0.7 * fc).max(1e-4)
        }
        _ => 0.0,
    };

    // Trace on a grid as coarse as the narrowest source allows: wisps trace adaptively
    // at 1x1 (`f == 1`), while broad billows stay crisp at `f <= 4`.
    let min_sigma_px = prims.iter().map(|p| p.sigma0).fold(f32::MAX, f32::min) as f64 * dens;
    let f = if filament > 0.2 {
        1
    } else if has_rings {
        ((min_sigma_px / 4.5).floor() as usize).clamp(1, 3)
    } else if has_obstacle {
        ((min_sigma_px / 3.5).floor() as usize).clamp(1, 2)
    } else {
        ((min_sigma_px / 3.5).floor() as usize).clamp(1, 4)
    };
    let sig_px2 = (0.76 * f as f32 / dens as f32).powi(2);
    let dens_f = dens as f32;
    let lam_age = ((air.laminar / vref).max(0.28)) as f32;

    // Conservative forward-advected reachability mask on a coarse grid (~140x140):
    // skips empty space cleanly in ~1-2 ms without exploding curl-noise Jacobian bounds.
    let reach = build_reach_mask(
        &wind,
        &prims,
        region,
        cell,
        step_len as f32,
        &sched,
        spread_v * max_spread_fac as f32 + turb_diff_v * 1.4,
        wind_has_ob,
    );

    let start = |px: f32, py: f32| Tr {
        p: [px, py],
        d: 0.0,
        q1: [px, py],
        q2: [px, py],
        age_w: 0.0,
        jac: [1.0, 0.0, 0.0, 1.0],
        kacc: [0.0; 3],
        sig_w: 0.0,
        fro_w: 0.0,
        widen2: 2.0 * sig_px2,
        reached: 0.0,
        alive: true,
    };

    let finish = |s: &Tr| -> Traced {
        let (min_sig_px, fro_max) = if s.d > 0.0 && s.sig_w > 0.0 {
            ((s.d / s.sig_w).sqrt().sqrt() * dens_f, (s.fro_w / s.d).sqrt().sqrt().max(1.0))
        } else {
            (f32::MAX, 1.0)
        };
        // A texture phase older than the trace reached rides with where it ended, so
        // the texture coordinate moves continuously as its lag passes the trace's end.
        let q_at = |lag: f32, q: [f32; 2]| if tex_on && lag >= s.reached { s.p } else { q };
        Traced {
            d: s.d,
            q1: q_at(lag1, s.q1),
            q2: q_at(lag2, s.q2),
            age: if s.d > 0.0 { s.age_w / s.d } else { 0.0 },
            min_sig_px,
            fro_max,
        }
    };

    // Single step on one tracer state using hoisted slice references.
    let step_one = |st: &mut Tr, k: usize, s0: &[f32], s1: &[f32]| {
        let (a0, dtf) = sched[k];
        let (v1, mut g) = wind.at_grad_slice(s0, st.p[0], st.p[1]);
        if wind_has_ob {
            clamp_ob_grad(&mut g, dtf);
        }
        // Deform the footprint by the flow over this step, `exp(-dt G)`: never singular
        // however strong the shear, so no trace has to be dropped (which would punch
        // holes in the smoke), and continuous in `G`.
        let [j0, j1, j2, j3] = st.jac;
        let e = expm2([-dtf * g[0], -dtf * g[1], -dtf * g[2], -dtf * g[3]]);
        st.jac = [e[0] * j0 + e[1] * j2, e[0] * j1 + e[1] * j3, e[2] * j0 + e[3] * j2, e[2] * j1 + e[3] * j3];
        // Keep det J = 1 against numerical drift in nearly incompressible air, every
        // step, so the result does not depend on where the step lattice starts.
        {
            let det = st.jac[0] * st.jac[3] - st.jac[1] * st.jac[2];
            if !(det > 1e-12) {
                st.jac = [1.0, 0.0, 0.0, 1.0];
            } else {
                let rs = 1.0 / det.sqrt();
                st.jac[0] *= rs;
                st.jac[1] *= rs;
                st.jac[2] *= rs;
                st.jac[3] *= rs;
            }
        }
        let mut fro =
            0.5 * (st.jac[0] * st.jac[0] + st.jac[1] * st.jac[1] + st.jac[2] * st.jac[2] + st.jac[3] * st.jac[3]);
        // Smoothly saturate extreme shear stretching (mimicking turbulent diffusion
        // thickening stretched smoke sheets) instead of creating oil-slick folds.
        let fro_cap = if wind_has_ob { 28.0 } else { 18.0 };
        if fro > fro_cap {
            fro = relax_jac(&mut st.jac, fro, fro_cap);
        }
        if !fro.is_finite() {
            st.jac = [1.0, 0.0, 0.0, 1.0];
            fro = 1.0;
        }
        let pe = [st.p[0] - v1[0] * dtf, st.p[1] - v1[1] * dtf];
        let v2 = wind.at_slice(s1, pe[0], pe[1]);
        let np = [st.p[0] - 0.5 * (v1[0] + v2[0]) * dtf, st.p[1] - 0.5 * (v1[1] + v2[1]) * dtf];

        // Anti-tunneling obstacle check: verify the step segment does not cross a solid shelf.
        if let Some(ob) = scene.obstacle.as_deref() {
            if segment_hits_obstacle(ob, st.p, np, ob_sub_inv) {
                st.alive = false;
                return;
            }
        }

        if tex_on {
            let a1 = a0 + dtf;
            if lag1 >= a0 && lag1 < a1 {
                let frac = (lag1 - a0) / dtf;
                st.q1 = [st.p[0] + (np[0] - st.p[0]) * frac, st.p[1] + (np[1] - st.p[1]) * frac];
            }
            if lag2 >= a0 && lag2 < a1 {
                let frac = (lag2 - a0) / dtf;
                st.q2 = [st.p[0] + (np[0] - st.p[0]) * frac, st.p[1] + (np[1] - st.p[1]) * frac];
            }
        }
        let amid = a0 + 0.5 * dtf;
        let sf = wind.spread_factor(st.p[0], st.p[1]);
        let sv = spread_v * sf;
        let shear_boost = 1.0 + 0.18 * (fro - 1.0).max(0.0);
        let rate = 2.0 * sv * sv * amid * dtf * shear_boost;
        let [ja, jb, jc, je] = st.jac;
        if rate > 0.0 {
            // J⁻¹ is the adjugate since det J = 1.
            let ji0 = je;
            let ji1 = -jb;
            let ji2 = -jc;
            let ji3 = ja;
            st.kacc[0] += rate * (ji0 * ji0 + ji1 * ji1);
            st.kacc[1] += rate * (ji0 * ji2 + ji1 * ji3);
            st.kacc[2] += rate * (ji2 * ji2 + ji3 * ji3);
        }
        // Ongoing isotropic turbulent mixing in today's coordinates: zero in pure laminar
        // flow, sleek near the emitter, and guarantees soft diffuse edges under turbulence/shear.
        let u_turb = (amid / lam_age).clamp(0.0, 1.0);
        let turb_env = u_turb * u_turb * (3.0 - 2.0 * u_turb);
        let shear_mix = ((fro - 1.05) / 4.0).clamp(0.0, 1.0);
        let iso_sig = 0.34 * sv * amid * shear_mix + turb_diff_v * amid * turb_env;
        let iso_var = iso_sig * iso_sig;
        let widen2 = fro * (st.kacc[0] + st.kacc[2] + 2.0 * sig_px2) + 2.0 * iso_var;
        st.widen2 = widen2;
        if !widen2.is_finite() {
            st.alive = false;
            return;
        }
        let lo = [st.p[0].min(np[0]), st.p[1].min(np[1])];
        let hi = [st.p[0].max(np[0]), st.p[1].max(np[1])];
        // Squared-distance check avoids sqrt on all steps that do not touch any source.
        let gx = (sb[0] - hi[0]).max(lo[0] - sb[2]).max(0.0);
        let gy = (sb[1] - hi[1]).max(lo[1] - sb[3]).max(0.0);
        let fil_pad = if filament > 0.0 { 6.5 * sig_max } else { 0.0 };
        let reach_r =
            5.0 * (sig_max * sig_max + 2.0 * widen2 * if filament > 0.0 { 3.5 } else { 1.15 }).sqrt() + fil_pad;
        if gx * gx + gy * gy <= reach_r * reach_r {
            // Emission times relative to `t`.
            let te0 = -a0 - dtf;
            let te1 = -a0;
            let cov_from = |kscale: f32| -> [f32; 3] {
                let (kx, kxy, ky) = (st.kacc[0] * kscale + sig_px2, st.kacc[1] * kscale, st.kacc[2] * kscale + sig_px2);
                let t00 = ja * kx + jb * kxy;
                let t01 = ja * kxy + jb * ky;
                let t10 = jc * kx + je * kxy;
                let t11 = jc * kxy + je * ky;
                let iso = iso_var * kscale;
                let xx = (t00 * ja + t01 * jb).max(0.0) + iso;
                let yy = (t10 * jc + t11 * je).max(0.0) + iso;
                let lim = (xx * yy).sqrt();
                let xy = (t00 * jc + t01 * je).clamp(-lim, lim);
                [xx, xy, yy]
            };
            let cov = cov_from(1.0);
            let cov_max = 0.5 * (cov[0] + cov[2]) + (0.25 * (cov[0] - cov[2]).powi(2) + cov[1] * cov[1]).sqrt();
            for pr in &prims {
                let extra = if filament > 0.0 {
                    match pr.geo {
                        Geo::Point { .. } => 12.0 * pr.sigma0 + 1.8 * cov_max.sqrt(),
                        Geo::Seg { .. } => 1.2 * cov_max.sqrt(),
                        Geo::Area { .. } => 0.0,
                    }
                } else {
                    0.0
                };
                let pr_reach = 5.0 * (pr.sigma0 * pr.sigma0 + cov_max).sqrt() + extra;
                if !pr.within(st.p, np, lo, hi, pr_reach) {
                    continue;
                }
                let (s_lo, s_hi) = pr.window(te0, te1, dtf);
                let win = s_hi - s_lo;
                if win <= 0.0 {
                    continue;
                }
                let (pa, pb) = if win < 1.0 {
                    let lerp = |frac: f32| [st.p[0] + (np[0] - st.p[0]) * frac, st.p[1] + (np[1] - st.p[1]) * frac];
                    (lerp(s_lo), lerp(s_hi))
                } else {
                    (st.p, np)
                };
                let (mut val, at) = if filament > 0.0 {
                    match pr.geo {
                        Geo::Point { c } => {
                            // Soft diffusing incense plume: rises as one sleek cohesive thread in
                            // the laminar stem (`unfurl = 0`), then gently diffuses into misty
                            // inner folds cradled by a broad atmospheric veil.
                            let u_unf = ((amid - 0.30 * lam_age) / (1.05 * lam_age)).clamp(0.0, 1.0);
                            let unfurl = u_unf * u_unf * (3.0 - 2.0 * u_unf);
                            let k_strand = 0.50 + 0.65 * unfurl;
                            let cov_sharp = cov_from(k_strand);
                            let cov_veil = cov_from(2.8 + 2.8 * unfurl);
                            let te_mid = 0.5 * (te0 + te1);
                            let ph_em = ((t + te_mid as f64) * 1.15).rem_euclid(std::f64::consts::TAU) as f32
                                + pr.id as f32 * 2.13;
                            let s0 = pr.sigma0;
                            let s_str = s0 * (1.0 + 0.78 * unfurl);
                            let sep = s0 * (0.08 + 2.8 * unfurl);
                            let off_l = -sep * (0.64 + 0.36 * ph_em.cos());
                            let off_r = sep * (0.66 + 0.34 * (ph_em + 1.25).cos());
                            let off_sat =
                                1.50 * sep * (0.62 * (ph_em * 0.65 + 2.1).sin() + 0.38 * (ph_em * 1.25).cos());
                            let shift = |o: f32| [c[0] + perp[0] * o, c[1] + perp[1] * o];
                            // Soft misty balance: rich diffuse veil cradling delicate inner threads.
                            let w_l = 0.19 * (0.55 + 0.45 * (ph_em * 0.85 + 0.4).sin());
                            let w_r = 0.19 * (0.55 + 0.45 * (ph_em * 0.85 + 3.2).sin());
                            let w_s = 0.13 * unfurl * (0.50 + 0.50 * (ph_em * 1.1 + 1.7).cos());
                            let w_0 = 0.46 - 0.18 * unfurl;
                            let w_v = 0.42 + 0.48 * unfurl;
                            let (v0, a0p) = point_gauss_integral(c, 1.05 * s_str, pa, pb, cov_sharp);
                            let (v1, a1p) = point_gauss_integral(shift(off_l), 0.95 * s_str, pa, pb, cov_sharp);
                            let (v2, a2p) = point_gauss_integral(shift(off_r), 0.95 * s_str, pa, pb, cov_sharp);
                            let (v3, a3p) = if w_s > 1e-4 {
                                point_gauss_integral(shift(off_sat), 0.90 * s_str, pa, pb, cov_sharp)
                            } else {
                                (0.0, 0.5)
                            };
                            let (vv, avp) = point_gauss_integral(c, (2.2 + 4.0 * unfurl) * s0, pa, pb, cov_veil);
                            let v_fil = w_0 * v0 + w_l * v1 + w_r * v2 + w_s * v3 + w_v * vv;
                            let a_fil = if v_fil > 1e-12 {
                                (w_0 * v0 * a0p + w_l * v1 * a1p + w_r * v2 * a2p + w_s * v3 * a3p + w_v * vv * avp)
                                    / v_fil
                            } else {
                                0.5
                            };
                            if filament >= 0.999 {
                                (v_fil, a_fil)
                            } else {
                                let (vb, ab) = pr.integral(pa, pb, cov);
                                (vb + (v_fil - vb) * filament, ab + (a_fil - ab) * filament)
                            }
                        }
                        Geo::Area { .. } => {
                            let (mut va, aa) = pr.integral(pa, pb, cov);
                            if va > 0.0 {
                                // Gentle time-advected cloudy modulation breaks filled areas softly
                                // without creating hard streaks.
                                let px = (pa[0] + (pb[0] - pa[0]) * aa) as f64;
                                let py = (pa[1] + (pb[1] - pa[1]) * aa) as f64;
                                let te_mid = 0.5 * (te0 + te1) as f64;
                                let inv_l = 1.0 / (air.scale * 0.30).max(1e-6);
                                let fx = px * inv_l;
                                let fy = (py + (t + te_mid) * vref * 0.65) * inv_l;
                                let n1 = grad2(puff_sk ^ 0xa3c1, fx, fy);
                                let n2 = grad2(puff_sk ^ 0x1b7e, fx * 2.0 + 5.3, fy * 2.0 - 3.7);
                                let mod_v = (0.88 + 0.24 * n1 + 0.10 * n2).clamp(0.45, 1.32);
                                va *= 1.0 + (mod_v - 1.0) * filament;
                            }
                            (va, aa)
                        }
                        Geo::Seg { .. } => pr.integral(pa, pb, cov_from(1.85)),
                    }
                } else {
                    pr.integral(pa, pb, cov)
                };
                // Grazing normalization on polyline segments: prevents vertical edges parallel
                // to the rise direction from piling up density into a hard bright border.
                if val > 0.0 {
                    if let Geo::Seg { e, .. } = &pr.geo {
                        let dx = pb[0] - pa[0];
                        let dy = pb[1] - pa[1];
                        let step_l = (dx * dx + dy * dy).sqrt();
                        if step_l > 1e-6 {
                            let cross = (-dx * e[1] + dy * e[0]).abs() / step_l;
                            val *= cross + 0.34 * (1.0 - cross);
                        }
                    }
                }
                if val > 0.0 {
                    let age = a0 + (s_lo + at * win) * dtf;
                    let te_a = te1 - s_hi * dtf;
                    let te_b = te1 - s_lo * dtf;
                    let env = pr.emission_envelope(te_a, te_b);
                    if env <= 0.0 {
                        continue;
                    }
                    let mut q = pr.q * env;
                    if puff > 0.0 && pr.period <= 0.0 {
                        let qp = widen2.sqrt() * inv_puff_len;
                        let atten = (-2.4 * qp * qp).exp();
                        if atten > 1e-3 {
                            // Evaluate puff at the exact continuous source crossing time & position
                            // so line/ring emitters never show step-size horizontal banding.
                            let hx = (pa[0] + (pb[0] - pa[0]) * at) as f64;
                            let hy = (pa[1] + (pb[1] - pa[1]) * at) as f64;
                            let sp = (hx * 1.15 + hy * 0.43) / (air.scale * 0.38).max(1e-6);
                            let tt = (t - age as f64) * puff_rate;
                            let n1 = grad2(puff_sk, tt, pr.id as f64 * 7.31 + sp);
                            let n2 = grad2(puff_sk ^ 0x517c, tt * 1.9 + 4.2, pr.id as f64 * 3.17 - sp * 1.7);
                            let n = 0.76 * n1 + 0.24 * n2;
                            q *= (1.0 + puff * 0.72 * atten * n).max(0.24);
                        }
                    }
                    let c = q * win * val * dtf * (-age / life).exp() * horizon_fade(age);
                    st.d += c;
                    st.age_w += c * age;
                    // Minimum semi-axis squared in today's coordinates for adaptive refinement.
                    let tr_k = st.kacc[0] + st.kacc[2];
                    let diff_k = st.kacc[0] - st.kacc[2];
                    let disc = (diff_k * diff_k + 4.0 * st.kacc[1] * st.kacc[1]).sqrt();
                    let lam_min = 0.5 * (tr_k - disc).max(0.0);
                    let k_ref = if filament > 0.0 && matches!(pr.geo, Geo::Point { .. }) { 0.55 } else { 1.0 };
                    let local_sig2 =
                        (pr.sigma0 * pr.sigma0 / (2.0 * fro).max(1.0) + (lam_min + iso_var) * k_ref).max(1e-12);
                    st.sig_w += c / (local_sig2 * local_sig2);
                    st.fro_w += c * (fro * fro) * (fro * fro);
                }
            }
        }
        st.p = np;
        st.reached = a0 + dtf;
        let exit = if aligned_flow {
            along(st.p[0], st.p[1]) < s_min - upstream_margin
        } else {
            st.p[0] < bound_box[0] || st.p[0] > bound_box[2] || st.p[1] < bound_box[1] || st.p[1] > bound_box[3]
        };
        if exit {
            st.alive = false;
        }
    };

    // Traces a batch of neighboring points in lockstep using caller-provided scratch buffers.
    let trace_batch = |pts: &[[f32; 2]], sts: &mut Vec<Tr>, out: &mut Vec<Traced>| {
        sts.clear();
        sts.extend(pts.iter().map(|q| start(q[0], q[1])));
        for k in 0..sched.len() {
            let s0 = wind.slice(k);
            let s1 = wind.slice(k + 1);
            let mut any = false;
            for st in sts.iter_mut() {
                if st.alive {
                    step_one(st, k, s0, s1);
                    any |= st.alive;
                }
            }
            if !any {
                break;
            }
        }
        out.clear();
        out.extend(sts.iter().map(finish));
    };

    let eval_tv = |q1: [f32; 2], q2: [f32; 2], age: f32, fro: f32| -> f32 {
        let width = (sig0_mean * sig0_mean + (spread_v * age).powi(2)).sqrt();
        // Smoothly filter out fine Lagrangian octaves and damp texture amplitude under
        // vortex shear so billows stay soft and cloud-like instead of marbling into divisions.
        let stretch = fro.max(1.0).sqrt();
        let eff_dens = dens_f / (1.0 + 1.85 * (stretch - 1.0));
        let shear_fade = 1.0 / (1.0 + 0.35 * (fro - 1.2).max(0.0));
        let amps = puff_sizes(lam_max as f32, tex_octs, 2.35 * width, eff_dens);
        let t1 = if w1 > 1e-4 { billow(sk1, q1, lam_max as f32, &amps[..tex_octs]) } else { 0.0 };
        let t2 = if (1.0 - w1) > 1e-4 { billow(sk2, q2, lam_max as f32, &amps[..tex_octs]) } else { 0.0 };
        (w1 * t1 + (1.0 - w1) * t2) * tex_norm * shear_fade
    };

    let apply_tv = |d: f32, tv: f32| -> f32 {
        // Soft volumetric billow modulation: preserves a continuous diffuse envelope
        // rather than carving hard dark trenches across dense smoke.
        let s = ((d * inv_edge).ln() + (0.68 + 0.42 * texture) * tv) / (1.42 - 0.12 * texture);
        let keep = 1.0 / (1.0 + (-s).exp());
        let base_keep = 1.0 - 0.68 * texture + 0.68 * texture * keep;
        d * base_keep * (1.0 + 0.24 * texture * tv).max(0.32)
    };

    let turb_fac = (air.turbulence as f32 / 0.55).clamp(0.0, 1.0);
    let turb_mix = |a: f32, fro: f32| -> f32 {
        if turb_fac <= 0.0 {
            return 0.0;
        }
        let u_age = ((a - 0.55 * lam_age) / (1.8 * lam_age)).clamp(0.0, 1.0);
        let age_s = u_age * u_age * (3.0 - 2.0 * u_age);
        let u_sh = ((fro - 1.35) / 5.5).clamp(0.0, 1.0);
        let shear_s = u_sh * u_sh * (3.0 - 2.0 * u_sh);
        (0.35 * age_s + 0.65 * shear_s).clamp(0.0, 1.0) * turb_fac
    };

    let tex_at = |d: f32, q1: [f32; 2], q2: [f32; 2], a: f32, fro: f32| -> [f32; 2] {
        if d <= 1e-5 {
            return [0.0, 0.0];
        }
        let dt = if tex_on { apply_tv(d, eval_tv(q1, q2, a, fro)) } else { d };
        [dt, dt * turb_mix(a, fro)]
    };

    // Physical Eulerian turbulent diffusion radii (in pixels) for aged/sheared smoke:
    // erases 1-pixel Lyapunov marbling creases across eddy separatrices while leaving
    // laminar flow (`turbulence == 0`) and young laminar stems completely crisp.
    let base_diff = (turb_diff_v * (age as f32).min(3.5)).clamp(0.0, 0.09 * air_scale_f);
    let r1_px = (base_diff * (0.42 + 0.28 * (1.0 - filament))).clamp(0.0, 0.035 * air_scale_f) * dens_f;
    let r2_px = (base_diff * (1.15 + 0.55 * (1.0 - filament))).clamp(0.0, 0.090 * air_scale_f) * dens_f;
    let do_diffuse = !wind_has_ob && r2_px > 0.6 && !prims.is_empty();

    let mut out_pair = vec![[0f32; 2]; width * height];
    let inv_dens = 1.0 / dens;

    if f == 1 {
        // Pixel-center-reusing 4x4 -> 2x2 -> 1x1 adaptive tracer inside the forward
        // reachability mask:
        //   1. Skip 4x4 cells outside `reach`.
        //   2. Trace shared 4-pixel-stride pixel centers; skip empty 4x4 cells (any
        //      continuous filament passes <= 2 px from a corner, well inside 4.5*sig_px)
        //      and bilinearly interpolate wide, smooth 4x4 cells.
        //   3. Refine active 4x4 cells to 2-pixel-stride centers (reusing all 4-stride
        //      samples); skip empty 2x2 sub-cells and interpolate moderately soft ones.
        //   4. Refine sharp 2x2 sub-cells to 1x1, reusing (0, 0) and tracing only the
        //      3 remaining pixels.
        const BAND_H: usize = 8;
        let nx2 = width.div_ceil(2);
        let gx2_cnt = nx2 + 1;
        let nx4 = width.div_ceil(4);
        let src_pad = (8.0 * inv_dens) as f32 + sig_max * (4.5 + 8.5 * filament);

        par::bands_mut(&mut out_pair, width, BAND_H, |y0, band| {
            let band_h = band.len() / width;
            let ny2 = band_h.div_ceil(2);
            let gy2_cnt = ny2 + 1;
            let ny4 = band_h.div_ceil(4);

            // Quick band-level reject via reachability mask.
            let by0 = (origin.1 + y0 as f64 * inv_dens) as f32;
            let by1 = (origin.1 + (y0 + band_h) as f64 * inv_dens) as f32;
            let bx0 = origin.0 as f32;
            let bx1 = (origin.0 + width as f64 * inv_dens) as f32;
            if !reach.any_in_rect(bx0, by0, bx1, by1) {
                return;
            }

            // Mark active 4x4 cells overlapping `reach` and their 4-stride corners on the 2-stride lattice.
            let mut active4 = vec![false; nx4 * ny4];
            let mut state2 = vec![0u8; gx2_cnt * gy2_cnt]; // 0=unused, 1=queued, 2=traced
            let mut any4 = false;
            for cj in 0..ny4 {
                let ly0 = cj * 4;
                let ly1 = (ly0 + 4).min(band_h);
                let py0 = (origin.1 + (y0 + ly0) as f64 * inv_dens) as f32;
                let py1 = (origin.1 + (y0 + ly1) as f64 * inv_dens) as f32;
                let gj0 = cj * 2;
                let gj1 = (gj0 + 2).min(gy2_cnt - 1);
                for ci in 0..nx4 {
                    let lx0 = ci * 4;
                    let lx1 = (lx0 + 4).min(width);
                    let px0 = (origin.0 + lx0 as f64 * inv_dens) as f32;
                    let px1 = (origin.0 + lx1 as f64 * inv_dens) as f32;
                    if reach.any_in_rect(px0, py0, px1, py1) {
                        active4[cj * nx4 + ci] = true;
                        any4 = true;
                        let gi0 = ci * 2;
                        let gi1 = (gi0 + 2).min(gx2_cnt - 1);
                        state2[gj0 * gx2_cnt + gi0] = 1;
                        state2[gj0 * gx2_cnt + gi1] = 1;
                        state2[gj1 * gx2_cnt + gi0] = 1;
                        state2[gj1 * gx2_cnt + gi1] = 1;
                    }
                }
            }
            if !any4 {
                return;
            }

            // Level 4: batch-trace all queued 4-stride pixel centers.
            let mut ids: Vec<usize> = Vec::new();
            let mut pts: Vec<[f32; 2]> = Vec::new();
            for gj in (0..gy2_cnt).step_by(2) {
                let py = (origin.1 + ((y0 + (gj * 2).min(band_h)) as f64 + 0.5) * inv_dens) as f32;
                for gi in (0..gx2_cnt).step_by(2) {
                    let idx = gj * gx2_cnt + gi;
                    if state2[idx] == 1 {
                        let px = (origin.0 + ((gi * 2).min(width) as f64 + 0.5) * inv_dens) as f32;
                        ids.push(idx);
                        pts.push([px, py]);
                    }
                }
            }
            // Handle odd band bottom or right edge if `gy2_cnt - 1` or `gx2_cnt - 1` is odd.
            if (gy2_cnt - 1) % 2 == 1 {
                let gj = gy2_cnt - 1;
                let py = (origin.1 + ((y0 + band_h) as f64 + 0.5) * inv_dens) as f32;
                for gi in 0..gx2_cnt {
                    let idx = gj * gx2_cnt + gi;
                    if state2[idx] == 1 {
                        let px = (origin.0 + ((gi * 2).min(width) as f64 + 0.5) * inv_dens) as f32;
                        ids.push(idx);
                        pts.push([px, py]);
                    }
                }
            }
            if (gx2_cnt - 1) % 2 == 1 {
                let gi = gx2_cnt - 1;
                let px = (origin.0 + (width as f64 + 0.5) * inv_dens) as f32;
                for gj in (0..gy2_cnt).step_by(2) {
                    let idx = gj * gx2_cnt + gi;
                    if state2[idx] == 1 {
                        let py = (origin.1 + ((y0 + (gj * 2).min(band_h)) as f64 + 0.5) * inv_dens) as f32;
                        ids.push(idx);
                        pts.push([px, py]);
                    }
                }
            }

            let mut scratch_tr: Vec<Tr> = Vec::with_capacity(pts.len());
            let mut scratch_res: Vec<Traced> = Vec::with_capacity(pts.len());
            let mut grid2 = vec![Traced::default(); gx2_cnt * gy2_cnt];
            if !pts.is_empty() {
                trace_batch(&pts, &mut scratch_tr, &mut scratch_res);
                for (&id, &r) in ids.iter().zip(&scratch_res) {
                    grid2[id] = r;
                    state2[id] = 2;
                }
            }

            // Classify active 4x4 cells by how far they are from being safe to
            // interpolate (`score`, 1 at the old hard threshold): smooth ones are
            // interpolated, rough ones are refined, and the band in between blends the
            // two so a cell drifting across the threshold from one frame to the next
            // changes the image continuously instead of popping.
            let mut refine4: Vec<(usize, usize, f32)> = Vec::new();
            for cj in 0..ny4 {
                let sy0 = cj * 4;
                let sy1 = (sy0 + 4).min(band_h);
                let gj0 = cj * 2;
                let gj1 = (gj0 + 2).min(gy2_cnt - 1);
                let py0 = (origin.1 + (y0 + sy0) as f64 * inv_dens) as f32;
                let py1 = (origin.1 + (y0 + sy1) as f64 * inv_dens) as f32;
                for ci in 0..nx4 {
                    if !active4[cj * nx4 + ci] {
                        continue;
                    }
                    let sx0 = ci * 4;
                    let sx1 = (sx0 + 4).min(width);
                    let gi0 = ci * 2;
                    let gi1 = (gi0 + 2).min(gx2_cnt - 1);
                    let cs = [
                        grid2[gj0 * gx2_cnt + gi0],
                        grid2[gj0 * gx2_cnt + gi1],
                        grid2[gj1 * gx2_cnt + gi0],
                        grid2[gj1 * gx2_cnt + gi1],
                    ];
                    let max_d = cs.iter().fold(0f32, |m, c| m.max(c.d));
                    let px0 = (origin.0 + sx0 as f64 * inv_dens) as f32;
                    let px1 = (origin.0 + sx1 as f64 * inv_dens) as f32;
                    let near_src = !(px1 + src_pad < sb[0]
                        || px0 - src_pad > sb[2]
                        || py1 + src_pad < sb[1]
                        || py0 - src_pad > sb[3]);
                    if max_d <= 1e-6 && !near_src {
                        continue;
                    }
                    let score =
                        if near_src || max_d <= 1e-6 { f32::INFINITY } else { roughness(&cs, 3.2, 49.0, 0.14, 0.015) };
                    let cell = Cell {
                        cs,
                        sx0,
                        sx1,
                        sy0,
                        sy1,
                        inv_dx: 0.5 / (gi1 - gi0).max(1) as f32,
                        inv_dy: 0.5 / (gj1 - gj0).max(1) as f32,
                    };
                    if score <= BLEND_LO {
                        cell.fill(band, width, &tex_at);
                        continue;
                    }
                    refine4.push((ci, cj, blend_weight(score)));
                    for gj in gj0..=gj1 {
                        for gi in gi0..=gi1 {
                            let idx = gj * gx2_cnt + gi;
                            if state2[idx] == 0 {
                                state2[idx] = 1;
                            }
                        }
                    }
                }
            }
            if refine4.is_empty() {
                return;
            }

            // Level 2: batch-trace only the missing 2-stride centers.
            ids.clear();
            pts.clear();
            for gj in 0..gy2_cnt {
                let py = (origin.1 + ((y0 + (gj * 2).min(band_h)) as f64 + 0.5) * inv_dens) as f32;
                for gi in 0..gx2_cnt {
                    let idx = gj * gx2_cnt + gi;
                    if state2[idx] == 1 {
                        let px = (origin.0 + ((gi * 2).min(width) as f64 + 0.5) * inv_dens) as f32;
                        ids.push(idx);
                        pts.push([px, py]);
                    }
                }
            }
            if !pts.is_empty() {
                trace_batch(&pts, &mut scratch_tr, &mut scratch_res);
                for (&id, &r) in ids.iter().zip(&scratch_res) {
                    grid2[id] = r;
                    state2[id] = 2;
                }
            }

            // Level 1: classify each 2x2 sub-cell inside refined 4x4 cells the same way.
            // Pixels traced one by one remember the interpolated value and weight they
            // blend with.
            let mut px_coords: Vec<(usize, usize, [f32; 2], f32)> = Vec::new();
            let mut px_pts: Vec<[f32; 2]> = Vec::new();
            for &(ci, cj, _) in &refine4 {
                for sj in 0..2 {
                    let gj = cj * 2 + sj;
                    let sy0 = gj * 2;
                    if sy0 >= band_h {
                        continue;
                    }
                    let sy1 = (sy0 + 2).min(band_h);
                    let gj1 = (gj + 1).min(gy2_cnt - 1);
                    for si in 0..2 {
                        let gi = ci * 2 + si;
                        let sx0 = gi * 2;
                        if sx0 >= width {
                            continue;
                        }
                        let sx1 = (sx0 + 2).min(width);
                        let gi1 = (gi + 1).min(gx2_cnt - 1);
                        let cs = [
                            grid2[gj * gx2_cnt + gi],
                            grid2[gj * gx2_cnt + gi1],
                            grid2[gj1 * gx2_cnt + gi],
                            grid2[gj1 * gx2_cnt + gi1],
                        ];
                        let max_d = cs.iter().fold(0f32, |m, c| m.max(c.d));
                        if max_d <= 1e-6 {
                            continue;
                        }
                        let cell = Cell {
                            cs,
                            sx0,
                            sx1,
                            sy0,
                            sy1,
                            inv_dx: 0.5 / (gi1 - gi).max(1) as f32,
                            inv_dy: 0.5 / (gj1 - gj).max(1) as f32,
                        };
                        let score = roughness(&cs, 1.5, 81.0, 0.28, 0.025);
                        if score <= BLEND_LO {
                            cell.fill(band, width, &tex_at);
                            continue;
                        }
                        let w = blend_weight(score);
                        // Top-left pixel (sx0, sy0) was already traced as `c00`: reuse it.
                        if cs[0].d > 1e-6 {
                            band[sy0 * width + sx0] = tex_at(cs[0].d, cs[0].q1, cs[0].q2, cs[0].age, cs[0].fro_max);
                        }
                        for ly in sy0..sy1 {
                            let py = (origin.1 + ((y0 + ly) as f64 + 0.5) * inv_dens) as f32;
                            for lx in sx0..sx1 {
                                if lx == sx0 && ly == sy0 {
                                    continue;
                                }
                                let px = (origin.0 + (lx as f64 + 0.5) * inv_dens) as f32;
                                px_coords.push((lx, ly, cell.value(lx, ly, &tex_at), w));
                                px_pts.push([px, py]);
                            }
                        }
                    }
                }
            }

            if !px_pts.is_empty() {
                trace_batch(&px_pts, &mut scratch_tr, &mut scratch_res);
                for (&(lx, ly, v, w), r) in px_coords.iter().zip(&scratch_res) {
                    let traced = if r.d > 1e-6 { tex_at(r.d, r.q1, r.q2, r.age, r.fro_max) } else { [0.0, 0.0] };
                    band[ly * width + lx] = [v[0] + (traced[0] - v[0]) * w, v[1] + (traced[1] - v[1]) * w];
                }
            }

            // Blend partly refined 4x4 cells back toward their interpolation.
            for &(ci, cj, w) in &refine4 {
                if w >= 1.0 {
                    continue;
                }
                let sy0 = cj * 4;
                let sx0 = ci * 4;
                let gj0 = cj * 2;
                let gj1 = (gj0 + 2).min(gy2_cnt - 1);
                let gi0 = ci * 2;
                let gi1 = (gi0 + 2).min(gx2_cnt - 1);
                let cell = Cell {
                    cs: [
                        grid2[gj0 * gx2_cnt + gi0],
                        grid2[gj0 * gx2_cnt + gi1],
                        grid2[gj1 * gx2_cnt + gi0],
                        grid2[gj1 * gx2_cnt + gi1],
                    ],
                    sx0,
                    sx1: (sx0 + 4).min(width),
                    sy0,
                    sy1: (sy0 + 4).min(band_h),
                    inv_dx: 0.5 / (gi1 - gi0).max(1) as f32,
                    inv_dy: 0.5 / (gj1 - gj0).max(1) as f32,
                };
                for ly in cell.sy0..cell.sy1 {
                    for lx in cell.sx0..cell.sx1 {
                        let v = cell.value(lx, ly, &tex_at);
                        let o = &mut band[ly * width + lx];
                        o[0] = v[0] + (o[0] - v[0]) * w;
                        o[1] = v[1] + (o[1] - v[1]) * w;
                    }
                }
            }
        });
        let mut out = diffuse_turbulent(out_pair, width, height, r1_px, r2_px, do_diffuse);
        if has_toroidal {
            add_toroidal_rings(
                scene.sources,
                &air,
                &heat,
                m,
                scene.obstacle.as_deref(),
                scene.t,
                age,
                ring_period,
                width,
                height,
                origin,
                dens,
                &mut out,
            );
        }
        return Ok(out);
    }

    // Soft/wide sources (`f > 1`): coarse samples at the centers of `f x f` blocks,
    // one extra ring for Catmull-Rom interpolation, skipping unreachable empty points.
    const CSTRIDE: usize = 7;
    let (gw, gh) = (width.div_ceil(f) + 2, height.div_ceil(f) + 2);
    let mut coarse = vec![0f32; gw * gh * CSTRIDE];
    let cell_c = f as f64 / dens;
    let (gx0, gy0) = (origin.0 + 0.5 * cell_c - cell_c, origin.1 + 0.5 * cell_c - cell_c);
    let pad_c = cell_c as f32 * 1.2;
    par::rows_mut_init(
        &mut coarse,
        gw * CSTRIDE,
        || {
            (
                Vec::<usize>::with_capacity(gw),
                Vec::<[f32; 2]>::with_capacity(gw),
                Vec::<Tr>::with_capacity(gw),
                Vec::<Traced>::with_capacity(gw),
            )
        },
        |(cols, pts, sts, res), j, row| {
            let py = (gy0 + j as f64 * cell_c) as f32;
            cols.clear();
            pts.clear();
            for i in 0..gw {
                let px = (gx0 + i as f64 * cell_c) as f32;
                if reach.any_in_rect(px - pad_c, py - pad_c, px + pad_c, py + pad_c) {
                    cols.push(i);
                    pts.push([px, py]);
                }
            }
            if pts.is_empty() {
                return;
            }
            trace_batch(pts, sts, res);
            for (&i, r) in cols.iter().zip(res.iter()) {
                row[i * CSTRIDE..i * CSTRIDE + CSTRIDE]
                    .copy_from_slice(&[r.d, r.q1[0], r.q1[1], r.q2[0], r.q2[1], r.age, r.fro_max]);
            }
        },
    );

    // Precompute which coarse cells have any nonzero density in their 4x4 Catmull-Rom
    // footprint so empty sky pixels skip all 16 taps in one check.
    let mut non_empty = vec![false; gw * gh];
    for j in 0..gh {
        let j0 = j.saturating_sub(1);
        let j1 = (j + 2).min(gh - 1);
        for i in 0..gw {
            let i0 = i.saturating_sub(1);
            let i1 = (i + 2).min(gw - 1);
            'scan: for jj in j0..=j1 {
                for ii in i0..=i1 {
                    if coarse[(jj * gw + ii) * CSTRIDE] > 1e-6 {
                        non_empty[j * gw + i] = true;
                        break 'scan;
                    }
                }
            }
        }
    }

    // Subsample smooth billow noise when its smallest wavelength is many pixels wide
    // (~5 samples per shortest wavelength), while keeping the crisp edge sigmoid per-pixel.
    let tf = if tex_on { ((lam_min * dens / 4.5).floor() as usize).clamp(1, 2) } else { 1 };
    let (tw, th, tv_grid) = if tex_on && tf > 1 {
        let tw = width.div_ceil(tf) + 1;
        let th = height.div_ceil(tf) + 1;
        let mut g = vec![0f32; tw * th];
        par::rows_mut(&mut g, tw, |tj, row| {
            let py_px = (tj * tf).min(height.saturating_sub(1));
            let fy = ((origin.1 + (py_px as f64 + 0.5) * inv_dens - gy0) / cell_c) as f32;
            let j = (fy.floor() as isize).clamp(0, gh as isize - 2) as usize;
            let ty = (fy - j as f32).clamp(0.0, 1.0);
            let ne_row = &non_empty[j * gw..];
            for (ti, o) in row.iter_mut().enumerate() {
                let px_px = (ti * tf).min(width.saturating_sub(1));
                let fx = ((origin.0 + (px_px as f64 + 0.5) * inv_dens - gx0) / cell_c) as f32;
                let i = (fx.floor() as isize).clamp(0, gw as isize - 2) as usize;
                if !ne_row[i] {
                    continue;
                }
                let tx = (fx - i as f32).clamp(0.0, 1.0);
                let c00 = &coarse[(j * gw + i) * CSTRIDE..];
                let c10 = &coarse[(j * gw + i + 1) * CSTRIDE..];
                let c01 = &coarse[((j + 1) * gw + i) * CSTRIDE..];
                let c11 = &coarse[((j + 1) * gw + i + 1) * CSTRIDE..];
                let q1 =
                    [bilerp(c00[1], c10[1], c01[1], c11[1], tx, ty), bilerp(c00[2], c10[2], c01[2], c11[2], tx, ty)];
                let q2 =
                    [bilerp(c00[3], c10[3], c01[3], c11[3], tx, ty), bilerp(c00[4], c10[4], c01[4], c11[4], tx, ty)];
                let age = bilerp(c00[5], c10[5], c01[5], c11[5], tx, ty);
                let fro = bilerp(c00[6], c10[6], c01[6], c11[6], tx, ty).max(1.0);
                *o = eval_tv(q1, q2, age, fro);
            }
        });
        (tw, th, g)
    } else {
        (0, 0, Vec::new())
    };
    let inv_tf = 1.0 / tf as f32;

    par::rows_mut(&mut out_pair, width, |y, row| {
        let fy = ((origin.1 + (y as f64 + 0.5) * inv_dens - gy0) / cell_c) as f32;
        let j = (fy.floor() as isize).clamp(0, gh as isize - 2) as usize;
        let ty = (fy - j as f32).clamp(0.0, 1.0);
        let wy = cubic_weights(ty);
        let ne_row = &non_empty[j * gw..];
        let jj = [j.saturating_sub(1), j, (j + 1).min(gh - 1), (j + 2).min(gh - 1)];
        let (tj, tfy, tj1) = if !tv_grid.is_empty() {
            let v = y as f32 * inv_tf;
            let k = (v as usize).min(th - 2);
            (k, (v - k as f32).clamp(0.0, 1.0), (k + 1).min(th - 1))
        } else {
            (0, 0.0, 0)
        };
        for (x, o) in row.iter_mut().enumerate() {
            let fx = ((origin.0 + (x as f64 + 0.5) * inv_dens - gx0) / cell_c) as f32;
            let i = (fx.floor() as isize).clamp(0, gw as isize - 2) as usize;
            if !ne_row[i] {
                continue;
            }
            let tx = (fx - i as f32).clamp(0.0, 1.0);
            let wx = cubic_weights(tx);
            let ii = [i.saturating_sub(1), i, (i + 1).min(gw - 1), (i + 2).min(gw - 1)];
            let mut d = 0.0;
            for b in 0..4 {
                let rbase = jj[b] * gw;
                let row_sum = wx[0] * coarse[(rbase + ii[0]) * CSTRIDE]
                    + wx[1] * coarse[(rbase + ii[1]) * CSTRIDE]
                    + wx[2] * coarse[(rbase + ii[2]) * CSTRIDE]
                    + wx[3] * coarse[(rbase + ii[3]) * CSTRIDE];
                d += wy[b] * row_sum;
            }
            let d = d.max(0.0);
            if d <= 1e-6 {
                continue;
            }
            let c00 = &coarse[(j * gw + i) * CSTRIDE..];
            let c10 = &coarse[(j * gw + i + 1) * CSTRIDE..];
            let c01 = &coarse[((j + 1) * gw + i) * CSTRIDE..];
            let c11 = &coarse[((j + 1) * gw + i + 1) * CSTRIDE..];
            let lerp = |k: usize| {
                let a = c00[k] + (c10[k] - c00[k]) * tx;
                let b = c01[k] + (c11[k] - c01[k]) * tx;
                a + (b - a) * ty
            };
            let a_loc = lerp(5);
            let fro_loc = lerp(6).max(1.0);
            if !tex_on {
                *o = [d, d * turb_mix(a_loc, fro_loc)];
                continue;
            }
            if !tv_grid.is_empty() {
                let u = x as f32 * inv_tf;
                let ti = (u as usize).min(tw - 2);
                let tfx = (u - ti as f32).clamp(0.0, 1.0);
                let tv = bilerp(
                    tv_grid[tj * tw + ti],
                    tv_grid[tj * tw + ti + 1],
                    tv_grid[tj1 * tw + ti],
                    tv_grid[tj1 * tw + ti + 1],
                    tfx,
                    tfy,
                );
                let dt = apply_tv(d, tv);
                *o = [dt, dt * turb_mix(a_loc, fro_loc)];
                continue;
            }
            *o = tex_at(d, [lerp(1), lerp(2)], [lerp(3), lerp(4)], a_loc, fro_loc);
        }
    });
    let mut out = diffuse_turbulent(out_pair, width, height, r1_px, r2_px, do_diffuse);
    if has_toroidal {
        add_toroidal_rings(
            scene.sources,
            &air,
            &heat,
            m,
            scene.obstacle.as_deref(),
            scene.t,
            age,
            ring_period,
            width,
            height,
            origin,
            dens,
            &mut out,
        );
    }
    Ok(out)
}

/// `exp(a)` of a 2x2 matrix up to a positive factor (the trace part, which only scales
/// the determinant, is left out since callers renormalize it to 1).
#[inline]
fn expm2(a: [f32; 4]) -> [f32; 4] {
    let tr = 0.5 * (a[0] + a[3]);
    let b = [a[0] - tr, a[1], a[2], a[3] - tr];
    // For a traceless `b`, `b^2 = s2 I`, so `exp(b) = c I + k b`.
    let s2 = -(b[0] * b[3] - b[1] * b[2]);
    let (c, k) = if s2 > 1e-4 {
        let s = s2.sqrt().min(20.0);
        let (e, ie) = (s.exp(), (-s).exp());
        (0.5 * (e + ie), 0.5 * (e - ie) / s)
    } else if s2 < -1e-4 {
        let w = (-s2).sqrt();
        let (sn, cs) = w.sin_cos();
        (cs, sn / w)
    } else {
        (1.0 + 0.5 * s2, 1.0 + s2 / 6.0)
    };
    [c + k * b[0], k * b[1], k * b[2], c + k * b[3]]
}

/// Interpolation is used below this roughness and fully replaced by tracing at 1.
const BLEND_LO: f32 = 0.75;

/// How rough a cell's four corner traces are, relative to the limits under which
/// bilinear interpolation is safe: 1 at the first limit reached.
#[inline]
fn roughness(cs: &[Traced; 4], min_sig: f32, max_fro: f32, rel: f32, abs: f32) -> f32 {
    let (mut lo, mut hi, mut sig, mut fro) = (f32::MAX, 0f32, f32::MAX, 0f32);
    for c in cs {
        lo = lo.min(c.d);
        hi = hi.max(c.d);
        sig = sig.min(c.min_sig_px);
        fro = fro.max(c.fro_max);
    }
    ((hi - lo) / (rel * hi + abs)).max(min_sig / sig.max(1e-6)).max(fro / max_fro)
}

/// Weight of the traced value in a cell of the given roughness.
#[inline]
fn blend_weight(score: f32) -> f32 {
    let u = ((score - BLEND_LO) / (1.0 - BLEND_LO)).clamp(0.0, 1.0);
    u * u * (3.0 - 2.0 * u)
}

/// A cell of the adaptive tracer: its four traced corners and the pixels it covers.
struct Cell {
    cs: [Traced; 4],
    sx0: usize,
    sx1: usize,
    sy0: usize,
    sy1: usize,
    inv_dx: f32,
    inv_dy: f32,
}

impl Cell {
    /// The interpolated (and textured) `[density, density * mix]` pair at pixel `(lx, ly)` of the band.
    #[inline]
    fn value(&self, lx: usize, ly: usize, tex_at: &impl Fn(f32, [f32; 2], [f32; 2], f32, f32) -> [f32; 2]) -> [f32; 2] {
        let [c00, c10, c01, c11] = &self.cs;
        let tx = (lx - self.sx0) as f32 * self.inv_dx;
        let ty = (ly - self.sy0) as f32 * self.inv_dy;
        let d = bilerp(c00.d, c10.d, c01.d, c11.d, tx, ty);
        if d <= 1e-6 {
            return [0.0, 0.0];
        }
        let lerp2 = |a: [f32; 2], b: [f32; 2], c: [f32; 2], e: [f32; 2]| {
            [bilerp(a[0], b[0], c[0], e[0], tx, ty), bilerp(a[1], b[1], c[1], e[1], tx, ty)]
        };
        let q1 = lerp2(c00.q1, c10.q1, c01.q1, c11.q1);
        let q2 = lerp2(c00.q2, c10.q2, c01.q2, c11.q2);
        let age = bilerp(c00.age, c10.age, c01.age, c11.age, tx, ty);
        let fro = bilerp(c00.fro_max, c10.fro_max, c01.fro_max, c11.fro_max, tx, ty).max(1.0);
        tex_at(d, q1, q2, age, fro)
    }

    /// Writes the interpolated values into the band.
    fn fill(
        &self,
        band: &mut [[f32; 2]],
        width: usize,
        tex_at: &impl Fn(f32, [f32; 2], [f32; 2], f32, f32) -> [f32; 2],
    ) {
        for ly in self.sy0..self.sy1 {
            for lx in self.sx0..self.sx1 {
                band[ly * width + lx] = self.value(lx, ly, tex_at);
            }
        }
    }
}

/// Applies age- and shear-weighted Eulerian turbulent diffusion across streamlines.
///
/// Backward Lagrangian advection across curl-noise separatrices can place neighboring
/// pixels far apart in source coordinates, creating thin marbling creases that real
/// smoke's turbulent eddy diffusion erases. Blending toward two resolution-independent
/// Gaussian scales weighted by smoothed `(age, shear)` keeps laminar stems sharp while
/// dissolving sharp divisions in aged and sheared turbulent plumes.
fn diffuse_turbulent(
    out_pair: Vec<[f32; 2]>,
    width: usize,
    height: usize,
    r1_px: f32,
    r2_px: f32,
    do_diffuse: bool,
) -> Vec<f32> {
    let n = out_pair.len();
    let mut out = Vec::with_capacity(n);
    if !do_diffuse {
        out.extend(out_pair.into_iter().map(|p| p[0]));
        return out;
    }
    let mut mix_num = Vec::with_capacity(n);
    let mut has_mix = false;
    for p in out_pair {
        out.push(p[0]);
        mix_num.push(p[1]);
        if p[1] > 1e-6 {
            has_mix = true;
        }
    }
    if !has_mix {
        return out;
    }
    let ext = Rect::new(0.0, 0.0, width as f64, height as f64);
    let blur = |data: Vec<f32>, r: f32| -> Vec<f32> {
        if r <= 0.35 {
            return data;
        }
        let mut fld = Field::from_data(width, height, ext, data);
        doodla_core::blur::gaussian_field(&mut fld, r, r, doodla_core::blur::Edge::Extend);
        fld.data
    };
    let d_s1 = blur(out.clone(), r1_px);
    let d_s2 = blur(out.clone(), r2_px);
    let m_s2 = blur(mix_num, r2_px);
    par::rows_mut(&mut out, width, |y, row| {
        let base = y * width;
        for (x, o) in row.iter_mut().enumerate() {
            let idx = base + x;
            let den = d_s2[idx];
            if den <= 1e-6 {
                continue;
            }
            let m = (m_s2[idx] / den).clamp(0.0, 1.0);
            if m <= 1e-4 {
                continue;
            }
            let u1 = (m / 0.45).clamp(0.0, 1.0);
            let w1 = u1 * u1 * (3.0 - 2.0 * u1);
            let u2 = ((m - 0.35) / 0.65).clamp(0.0, 1.0);
            let w2 = u2 * u2 * (3.0 - 2.0 * u2);
            let d0 = *o;
            let d1 = d0 + (d_s1[idx] - d0) * w1;
            *o = (d1 + (den - d1) * w2).max(0.0);
        }
    });
    out
}

/// Conservative coarse reachability mask built by forward semi-Lagrangian advection
/// of source footprints through `Wind`.
struct ReachMask {
    x0: f32,
    y0: f32,
    inv_h: f32,
    nx: usize,
    ny: usize,
    mask: Vec<u8>,
}

impl ReachMask {
    /// True if any cell overlapping `[x0, x1] x [y0, y1]` may contain smoke.
    #[inline]
    fn any_in_rect(&self, x0: f32, y0: f32, x1: f32, y1: f32) -> bool {
        let i0 = ((x0 - self.x0) * self.inv_h).floor().clamp(0.0, (self.nx - 1) as f32) as usize;
        let i1 = ((x1 - self.x0) * self.inv_h).floor().clamp(0.0, (self.nx - 1) as f32) as usize;
        let j0 = ((y0 - self.y0) * self.inv_h).floor().clamp(0.0, (self.ny - 1) as f32) as usize;
        let j1 = ((y1 - self.y0) * self.inv_h).floor().clamp(0.0, (self.ny - 1) as f32) as usize;
        for j in j0..=j1 {
            let row = &self.mask[j * self.nx..];
            for i in i0..=i1 {
                if row[i] != 0 {
                    return true;
                }
            }
        }
        false
    }
}

#[inline]
fn prim_dist(pr: &Prim, x: f32, y: f32) -> f32 {
    match &pr.geo {
        Geo::Point { c } => ((x - c[0]).powi(2) + (y - c[1]).powi(2)).sqrt(),
        Geo::Seg { a, e, len, .. } => {
            let (rx, ry) = (x - a[0], y - a[1]);
            let u = (rx * e[0] + ry * e[1]).clamp(0.0, *len);
            ((rx - e[0] * u).powi(2) + (ry - e[1] * u).powi(2)).sqrt()
        }
        Geo::Area { .. } => {
            let dx = (pr.bbox[0] - x).max(x - pr.bbox[2]).max(0.0);
            let dy = (pr.bbox[1] - y).max(y - pr.bbox[3]).max(0.0);
            (dx * dx + dy * dy).sqrt()
        }
    }
}

#[allow(clippy::too_many_arguments)]
fn build_reach_mask(
    wind: &Wind,
    prims: &[Prim],
    region: [f64; 4],
    cell: f64,
    step_len: f32,
    sched: &[(f32, f32)],
    max_spread_v: f32,
    wind_has_ob: bool,
) -> ReachMask {
    let [rx, ry, rw, rh_doc] = region;
    let h = ((rw.max(rh_doc) / 96.0).max(cell * 1.4)).max(1e-4) as f32;
    let inv_h = 1.0 / h;
    let nx = ((rw as f32 * inv_h).ceil() as usize + 2).max(4);
    let ny = ((rh_doc as f32 * inv_h).ceil() as usize + 2).max(4);
    let x0 = rx as f32 - h;
    let y0 = ry as f32 - h;
    let n = nx * ny;

    // Precompute cell footprints for static (always-on) vs timed primitives.
    let mut static_foot = vec![0u8; n];
    let mut timed_foots: Vec<(usize, Vec<usize>)> = Vec::new();
    for (pi, pr) in prims.iter().enumerate() {
        let rad = 4.5 * pr.sigma0 + 1.6 * h + 0.5 * step_len;
        let i0 = ((pr.bbox[0] - rad - x0) * inv_h).floor().clamp(0.0, (nx - 1) as f32) as usize;
        let i1 = ((pr.bbox[2] + rad - x0) * inv_h).ceil().clamp(0.0, (nx - 1) as f32) as usize;
        let j0 = ((pr.bbox[1] - rad - y0) * inv_h).floor().clamp(0.0, (ny - 1) as f32) as usize;
        let j1 = ((pr.bbox[3] + rad - y0) * inv_h).ceil().clamp(0.0, (ny - 1) as f32) as usize;
        let is_timed = pr.start.is_finite() || pr.stop.is_finite() || pr.period > 0.0;
        let mut cells = Vec::new();
        for j in j0..=j1 {
            let py = y0 + (j as f32 + 0.5) * h;
            for i in i0..=i1 {
                let px = x0 + (i as f32 + 0.5) * h;
                if prim_dist(pr, px, py) <= rad {
                    let c = j * nx + i;
                    if is_timed {
                        cells.push(c);
                    } else {
                        static_foot[c] = 1;
                    }
                }
            }
        }
        if is_timed && !cells.is_empty() {
            timed_foots.push((pi, cells));
        }
    }

    let static_cells: Vec<usize> = static_foot.iter().enumerate().filter_map(|(i, &v)| (v != 0).then_some(i)).collect();
    let inject = |buf: &mut [f32], te0: f32, te1: f32, dtf: f32| {
        for &c in &static_cells {
            buf[c] = 1.0;
        }
        for (pi, cells) in &timed_foots {
            let (lo, hi) = prims[*pi].window(te0, te1, dtf);
            if hi > lo {
                for &c in cells {
                    buf[c] = 1.0;
                }
            }
        }
    };

    let mut cur = vec![0f32; n];
    let mut next = vec![0f32; n];
    let mut diff_tmp = if max_spread_v > 1e-4 { vec![0f32; n] } else { Vec::new() };
    let mut excess_var = 0.0f32;
    let inv_h2 = inv_h * inv_h;
    let nx_lim = (nx - 1) as f32 - 1e-3;
    let ny_lim = (ny - 1) as f32 - 1e-3;

    // March forward in time: the last step down to the first (t - age -> t).
    for k in (0..sched.len()).rev() {
        let (a0, dtf) = sched[k];
        let te0 = -a0 - dtf;
        let te1 = -a0;
        inject(&mut cur, te0, te1, dtf);

        let s0 = wind.slice(k);
        par::rows_mut(&mut next, nx, |j, row| {
            let py = y0 + (j as f32 + 0.5) * h;
            for (i, o) in row.iter_mut().enumerate() {
                let px = x0 + (i as f32 + 0.5) * h;
                if wind_has_ob && wind.raw_solid(px, py) > 0.65 {
                    *o = 0.0;
                    continue;
                }
                let v = wind.at_slice(s0, px, py);
                let qx = px - v[0] * dtf;
                let qy = py - v[1] * dtf;
                let gx = ((qx - x0) * inv_h - 0.5).clamp(0.0, nx_lim);
                let gy = ((qy - y0) * inv_h - 0.5).clamp(0.0, ny_lim);
                let (ci, cj) = (gx as usize, gy as usize);
                let (fx, fy) = (gx - ci as f32, gy - cj as f32);
                let b0 = cj * nx + ci;
                let b1 = b0 + nx;
                *o = bilerp(cur[b0], cur[b0 + 1], cur[b1], cur[b1 + 1], fx, fy);
            }
        });

        let amid = a0 + 0.5 * dtf;
        let alpha_need = max_spread_v * max_spread_v * amid * dtf * inv_h2;
        if alpha_need > 0.01 {
            let alpha = alpha_need.min(0.22);
            if alpha_need > 0.22 {
                excess_var += 2.0 * (alpha_need - 0.22) * h * h;
            }
            let c_mid = 1.0 - 4.0 * alpha;
            par::rows_mut(&mut diff_tmp, nx, |j, row| {
                let ja = j.saturating_sub(1);
                let jb = (j + 1).min(ny - 1);
                let r_a = &next[ja * nx..];
                let r_m = &next[j * nx..];
                let r_b = &next[jb * nx..];
                for (i, o) in row.iter_mut().enumerate() {
                    let ia = i.saturating_sub(1);
                    let ib = (i + 1).min(nx - 1);
                    *o = c_mid * r_m[i] + alpha * (r_m[ia] + r_m[ib] + r_a[i] + r_b[i]);
                }
            });
            std::mem::swap(&mut next, &mut diff_tmp);
        }

        inject(&mut next, te0, te1, dtf);
        std::mem::swap(&mut cur, &mut next);
    }

    // Dilate thresholded mask by a safety cushion (plus any clamped diffusion variance).
    let pad = 2usize + ((4.5 * excess_var.sqrt() * inv_h).ceil() as usize).min(12);
    let mut hx = vec![0u8; n];
    for j in 0..ny {
        let src_r = &cur[j * nx..];
        let dst_r = &mut hx[j * nx..(j + 1) * nx];
        let mut last = isize::MIN / 2;
        for i in 0..nx {
            if src_r[i] > 1e-4 {
                last = i as isize;
            }
            if i as isize - last <= pad as isize {
                dst_r[i] = 1;
            }
        }
        last = isize::MAX / 2;
        for i in (0..nx).rev() {
            if src_r[i] > 1e-4 {
                last = i as isize;
            }
            if last - i as isize <= pad as isize {
                dst_r[i] = 1;
            }
        }
    }
    let mut mask = vec![0u8; n];
    for i in 0..nx {
        let mut last = isize::MIN / 2;
        for j in 0..ny {
            if hx[j * nx + i] != 0 {
                last = j as isize;
            }
            if j as isize - last <= pad as isize {
                mask[j * nx + i] = 1;
            }
        }
        last = isize::MAX / 2;
        for j in (0..ny).rev() {
            if hx[j * nx + i] != 0 {
                last = j as isize;
            }
            if last - j as isize <= pad as isize {
                mask[j * nx + i] = 1;
            }
        }
    }

    ReachMask { x0, y0, inv_h, nx, ny, mask }
}

#[inline(always)]
fn bilerp(v00: f32, v10: f32, v01: f32, v11: f32, tx: f32, ty: f32) -> f32 {
    let a = (v10 - v00).mul_add(tx, v00);
    let b = (v11 - v01).mul_add(tx, v01);
    (b - a).mul_add(ty, a)
}

/// Amplitude of each puff size (octave `o` has size `lam_max / 2^o`): a Kolmogorov-like
/// fractal falloff toward small puffs, with sizes much larger than the plume's local
/// `width` suppressed and sub-pixel octaves smoothly band-limited without shifting
/// lower-octave gain.
#[inline]
fn puff_sizes(lam_max: f32, octs: usize, width: f32, dens: f32) -> [f32; 8] {
    let mut a = [0f32; 8];
    let mut raw_norm = 0.0f32;
    let mut band = [0f32; 8];
    for o in 0..octs.min(8) {
        let lam = lam_max / (1u32 << o) as f32;
        let fit = (width / lam).min(1.0);
        let raw = (lam / lam_max).powf(0.78) * fit * fit;
        raw_norm += raw;
        let px = lam * dens;
        let u = ((px - 2.2) / (5.0 - 2.2)).clamp(0.0, 1.0);
        band[o] = u * u * (3.0 - 2.0 * u);
        a[o] = raw;
    }
    if raw_norm > 0.0 {
        let inv = 1.0 / raw_norm;
        for o in 0..octs.min(8) {
            a[o] = a[o] * inv * band[o];
        }
    }
    a
}

/// The texture smoke carries: gently domain-warped octaves of bulbous cauliflower noise
/// (rounded lobes with crisp recessed creases) with the given amplitudes, roughly `-1..1`.
#[inline]
fn billow(sk: u64, q: [f32; 2], lam_max: f32, amps: &[f32]) -> f32 {
    // Low-frequency domain warp twists puff coordinates into rolling swirls.
    let inv_l = 1.0 / lam_max as f64;
    let wx = grad2(sk ^ 0x9e37_79b9_7f4a_7c15, q[0] as f64 * inv_l * 1.15 + 3.1, q[1] as f64 * inv_l * 1.15 - 5.7);
    let wy = grad2(sk ^ 0xbf58_476d_1ce4_e5b9, q[0] as f64 * inv_l * 1.15 - 7.3, q[1] as f64 * inv_l * 1.15 + 2.9);
    let warp = 0.24 * lam_max as f64;
    let qx = q[0] as f64 + warp * wx as f64;
    let qy = q[1] as f64 + warp * wy as f64;

    let mut sum = 0.0;
    let mut freq = inv_l;
    for (o, &a) in amps.iter().enumerate() {
        if a > 1e-4 {
            let v = grad2(sk, qx * freq + o as f64 * 17.3, qy * freq - o as f64 * 9.1);
            // Smooth zero-mean blend of gradient noise and rounded cumulus domes.
            let lobe = 0.72 - 1.85 * (v * v + 0.065).sqrt();
            let shape = 0.72 * v + 0.28 * lobe;
            sum += a * shape * 1.55;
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

/// Keeps `I - dtf * G` orientation-preserving across sharp obstacle boundary layers
/// so stagnation points don't flip `det(J) <= 0` and punch holes in pooled smoke.
#[cold]
#[inline(never)]
fn clamp_ob_grad(g: &mut [f32; 4], dtf: f32) {
    let g_norm2 = g[0] * g[0] + g[1] * g[1] + g[2] * g[2] + g[3] * g[3];
    let g_lim = 0.45 / dtf.max(1e-6);
    if g_norm2 > g_lim * g_lim {
        let s = g_lim / g_norm2.sqrt();
        g[0] *= s;
        g[1] *= s;
        g[2] *= s;
        g[3] *= s;
    }
}

/// Smoothly relaxes extreme shear stretching toward the closest rotation `R` (polar
/// decomposition of a det-1 2x2 matrix) so rotating eddies never pass through `det = 0`
/// and punch dark cracks in high-turbulence smoke.
#[cold]
#[inline(never)]
fn relax_jac(jac: &mut [f32; 4], fro: f32, cap: f32) -> f32 {
    let b = (cap / fro).sqrt();
    let w = 1.0 - b;
    // For det(J) = 1, (a+d)^2 + (c-b)^2 = 2*fro + 2 >= 4, so `rn` is never zero.
    let rc = jac[0] + jac[3];
    let rs = jac[2] - jac[1];
    let inv_rn = 1.0 / (rc * rc + rs * rs).sqrt();
    let (c, s) = (rc * inv_rn, rs * inv_rn);
    *jac = [jac[0] * b + w * c, jac[1] * b - w * s, jac[2] * b + w * s, jac[3] * b + w * c];
    let det = (jac[0] * jac[3] - jac[1] * jac[2]).max(1e-4);
    let inv_sd = 1.0 / det.sqrt();
    jac[0] *= inv_sd;
    jac[1] *= inv_sd;
    jac[2] *= inv_sd;
    jac[3] *= inv_sd;
    0.5 * (jac[0] * jac[0] + jac[1] * jac[1] + jac[2] * jac[2] + jac[3] * jac[3])
}

/// Returns true if the step segment from `p0` to `p1` crosses into solid obstacle interior.
#[cold]
#[inline(never)]
fn segment_hits_obstacle(ob: &Field, p0: [f32; 2], p1: [f32; 2], ob_sub_inv: f32) -> bool {
    let dx = p1[0] - p0[0];
    let dy = p1[1] - p0[1];
    let seg_len = (dx * dx + dy * dy).sqrt();
    let subs = ((seg_len * ob_sub_inv).ceil() as usize).clamp(1, 64);
    let inv_subs = 1.0 / subs as f32;
    for i in 1..=subs {
        let u = i as f32 * inv_subs;
        let qx = (p0[0] + dx * u) as f64;
        let qy = (p0[1] + dy * u) as f64;
        if ob.sample(qx, qy) > 0.65 {
            return true;
        }
    }
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::source;
    use doodla_core::op::Value;

    #[test]
    fn adaptive_wisp_density_is_finite_and_continuous() {
        let sources = source::parse(&Value::List(vec![Value::Float(128.0), Value::Float(240.0)])).unwrap();
        let motion = Motion {
            air: Air {
                wind: 0.0,
                rise: 60.0,
                turbulence: 0.55,
                scale: 60.0,
                detail: 0.22 + 0.32 * 0.55,
                octaves: 2.0 + 3.0 * 0.55,
                laminar: 60.0,
                seed: 3,
            },
            spread: 0.012,
            life: 6.0,
            size: 1.5,
            puff: 0.0,
            texture: 0.0,
            texture_scale: 40.0,
            edge: 0.35 / 1.6,
            filament: 1.0,
        };
        let scene = Scene {
            sources: &sources,
            motion: &motion,
            obstacle: None,
            t: 3.0,
            canvas: Rect::new(0.0, 0.0, 256.0, 256.0),
        };
        let d = density(&scene, 256, 256, (0.0, 0.0), 1.0).unwrap();
        assert_eq!(d.len(), 256 * 256);
        assert!(d.iter().all(|v| v.is_finite() && *v >= 0.0));
        let peak = d.iter().copied().fold(0.0f32, f32::max);
        assert!(peak > 0.2, "expected visible wisp peak, got {peak}");
        // Plume should rise into the upper half as well as near the emitter.
        let upper_peak = d[..256 * 128].iter().copied().fold(0.0f32, f32::max);
        assert!(upper_peak > 0.05, "expected wisp to rise into upper half, got {upper_peak}");
    }

    #[test]
    fn temperature_spread_factor_orders_hot_normal_cool() {
        let hot = temp_spread_factor(2.2);
        let normal = temp_spread_factor(1.0);
        let cool = temp_spread_factor(-0.65);
        assert!(hot < normal && normal < cool, "expected hot ({hot}) < normal ({normal}) < cool ({cool})");
    }
}
