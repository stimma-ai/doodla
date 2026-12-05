//! Pen and ink: hand-drawn patch hatching, contour hatching, organic scribble, and
//! clean Canny-style outlines.
//!
//! A hatching hand lays down short, slightly irregular parallel strokes in local
//! patches, adding a second and third crossing direction only as the tone deepens,
//! while keeping crisp single-line outlines around the main shapes.

use crate::engrave::{Center, Lines, centerlines};
use crate::geom::{Pt, Stroke, chaikin, dist, grow, inside, noise1, normals, resample, smoothstep};
use crate::stipple::blue_noise_tiles;
use crate::tone::{Orient, Tone};
use crate::{doc_len, finish_groups, take_source};
use doodla_core::blur::{Edge, gaussian_field};
use doodla_core::op::{OpCtx, Params, Value};
use doodla_core::rng::{hash, unit_f64};
use doodla_core::{Rect, Result};
use std::collections::VecDeque;
use std::f64::consts::{PI, TAU};

/// Clean single-line outlines around the main shapes of `tone`: edge-preserving
/// simplification followed by non-maximum-suppressed gradient ridge tracing with
/// hysteresis, so features read at every tonal level (eyes, nose, mouth, jaw,
/// silhouettes) without double-edge artifacts.
pub fn outlines(tone: &Tone, scale: f64, width: f64, wobble: f64, seed: u64) -> Vec<Stroke> {
    outlines_tuned(tone, scale, width, wobble, 0.22, 0.10, seed)
}

/// Configurable outline extractor (allows `carve` and `pen_ink` to tune sensitivity).
pub fn outlines_tuned(
    tone: &Tone,
    scale: f64,
    width: f64,
    wobble: f64,
    hi_thresh: f32,
    lo_thresh: f32,
    seed: u64,
) -> Vec<Stroke> {
    let ext = tone.f.extent;
    let simp = tone.guided_simplify(scale * 0.7, 0.012);
    let mut f = simp.f;
    let cell = tone.cell();
    let s = (0.35 * scale / cell) as f32;
    if s > 0.1 {
        gaussian_field(&mut f, s, s, Edge::Extend);
    }
    let (w, h) = (f.width, f.height);
    if w < 4 || h < 4 {
        return Vec::new();
    }
    let (gx, gy) = doodla_fields::flow::gradient(&f);
    let scale_f = scale as f32;
    let n = w * h;
    let mut mag = vec![0.0f32; n];
    for i in 0..n {
        mag[i] = (gx.data[i] * gx.data[i] + gy.data[i] * gy.data[i]).sqrt() * scale_f;
    }

    // Non-maximum suppression along the exact gradient normal (bilinear interpolation).
    let sample_mag = |fx: f32, fy: f32| -> f32 {
        let x0 = (fx.floor() as isize).clamp(0, w as isize - 1) as usize;
        let y0 = (fy.floor() as isize).clamp(0, h as isize - 1) as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = (fx - x0 as f32).clamp(0.0, 1.0);
        let ty = (fy - y0 as f32).clamp(0.0, 1.0);
        let a = mag[y0 * w + x0] + (mag[y0 * w + x1] - mag[y0 * w + x0]) * tx;
        let b = mag[y1 * w + x0] + (mag[y1 * w + x1] - mag[y1 * w + x0]) * tx;
        a + (b - a) * ty
    };

    // 0 = none, 1 = weak ridge, 2 = strong ridge / accepted.
    let mut state = vec![0u8; n];
    let mut q: VecDeque<usize> = VecDeque::new();
    for y in 1..h - 1 {
        for x in 1..w - 1 {
            let idx = y * w + x;
            let m = mag[idx];
            if m < lo_thresh {
                continue;
            }
            let (dx, dy) = (gx.data[idx], gy.data[idx]);
            let gm = (dx * dx + dy * dy).sqrt();
            if gm < 1e-12 {
                continue;
            }
            let (ux, uy) = (dx / gm, dy / gm);
            let m1 = sample_mag(x as f32 + ux, y as f32 + uy);
            let m2 = sample_mag(x as f32 - ux, y as f32 - uy);
            if m >= m1 && m > m2 {
                if m >= hi_thresh {
                    state[idx] = 2;
                    q.push_back(idx);
                } else {
                    state[idx] = 1;
                }
            }
        }
    }

    // Hysteresis: promote weak ridges connected to strong ridges.
    const D8: [(isize, isize); 8] = [(-1, 0), (1, 0), (0, -1), (0, 1), (-1, -1), (1, -1), (-1, 1), (1, 1)];
    while let Some(idx) = q.pop_front() {
        let (x, y) = ((idx % w) as isize, (idx / w) as isize);
        for (dx, dy) in D8 {
            let (nx, ny) = (x + dx, y + dy);
            if nx > 0 && ny > 0 && (nx as usize) < w - 1 && (ny as usize) < h - 1 {
                let nidx = ny as usize * w + nx as usize;
                if state[nidx] == 1 {
                    state[nidx] = 2;
                    q.push_back(nidx);
                }
            }
        }
    }

    // Trace connected ridge pixels into ordered chains (endpoints first, then loops).
    let mut visited = vec![false; n];
    let mut chains: Vec<Vec<usize>> = Vec::new();
    let neighbor_count = |idx: usize, st: &[u8]| -> usize {
        let (x, y) = ((idx % w) as isize, (idx / w) as isize);
        let mut c = 0;
        for (dx, dy) in D8 {
            let (nx, ny) = (x + dx, y + dy);
            if nx >= 0 && ny >= 0 && (nx as usize) < w && (ny as usize) < h && st[ny as usize * w + nx as usize] == 2 {
                c += 1;
            }
        }
        c
    };

    for pass in 0..2 {
        for idx in 0..n {
            if state[idx] != 2 || visited[idx] {
                continue;
            }
            if pass == 0 && neighbor_count(idx, &state) > 1 {
                continue;
            }
            let mut chain = Vec::new();
            let mut cur = idx;
            let mut prev_dir: Option<(f32, f32)> = None;
            loop {
                visited[cur] = true;
                chain.push(cur);
                let (x, y) = ((cur % w) as isize, (cur / w) as isize);
                // Prefer cardinal/aligned unvisited neighbor with strongest gradient.
                let mut best: Option<(usize, f32)> = None;
                for (dx, dy) in D8 {
                    let (nx, ny) = (x + dx, y + dy);
                    if nx < 0 || ny < 0 || (nx as usize) >= w || (ny as usize) >= h {
                        continue;
                    }
                    let nidx = ny as usize * w + nx as usize;
                    if state[nidx] != 2 || visited[nidx] {
                        continue;
                    }
                    let dl = ((dx * dx + dy * dy) as f32).sqrt();
                    let (ux, uy) = (dx as f32 / dl, dy as f32 / dl);
                    let align = prev_dir.map_or(0.0, |(px, py)| px * ux + py * uy);
                    let score = align * 2.0 + mag[nidx] - 0.15 * dl;
                    if best.is_none_or(|(_, bs)| score > bs) {
                        best = Some((nidx, score));
                    }
                }
                if let Some((next, _)) = best {
                    let (nx, ny) = ((next % w) as isize, (next / w) as isize);
                    let (dx, dy) = ((nx - x) as f32, (ny - y) as f32);
                    let dl = (dx * dx + dy * dy).sqrt().max(1e-6);
                    prev_dir = Some((dx / dl, dy / dl));
                    cur = next;
                } else {
                    break;
                }
            }
            if chain.len() >= 3 {
                chains.push(chain);
            }
        }
    }

    let cw = ext.w / w as f64;
    let ch = ext.h / h as f64;
    let mut out = Vec::new();
    for (ci, chain) in chains.into_iter().enumerate() {
        let raw_pts: Vec<Pt> = chain
            .iter()
            .map(|&idx| {
                let i = idx % w;
                let j = idx / w;
                [ext.x + (i as f64 + 0.5) * cw, ext.y + (j as f64 + 0.5) * ch]
            })
            .collect();
        if crate::geom::length(&raw_pts) < 1.8 * scale {
            continue;
        }
        let pts = chaikin(&resample(&raw_pts, (scale / 2.5).max(cell)), false, 1);
        let ns = normals(&pts);
        let arc = crate::geom::arc_lengths(&pts);
        let stream = (ci as u64).wrapping_mul(100_003) ^ 0x0071;
        let mut st = Stroke { pts: Vec::with_capacity(pts.len()), w: Vec::with_capacity(pts.len()) };
        for i in 0..pts.len() {
            let p = pts[i];
            let gx_i = (((p[0] - ext.x) / cw) as isize).clamp(0, w as isize - 1) as usize;
            let gy_i = (((p[1] - ext.y) / ch) as isize).clamp(0, h as isize - 1) as usize;
            let m = mag[gy_i * w + gx_i] as f64;
            let o = wobble * 0.16 * scale * noise1(seed ^ 0x0071, stream, arc[i] / (3.0 * scale));
            st.pts.push([p[0] + ns[i][0] * o, p[1] + ns[i][1] * o]);
            let e = smoothstep(lo_thresh as f64 * 0.8, hi_thresh as f64 * 1.6, m);
            let press = 0.85 + 0.3 * (0.5 + 0.5 * noise1(seed ^ 0x0072, stream, arc[i] / (1.5 * scale)));
            st.w.push(width * (0.45 + 0.65 * e) * press);
        }
        lift(&mut st, scale * 0.6, scale * 1.2);
        out.push(st);
    }
    out
}

/// Tapers the start over `a` and the end over `b`: the pen lands and lifts (zero allocation).
fn lift(s: &mut Stroke, a: f64, b: f64) {
    let n = s.pts.len();
    if n < 2 {
        return;
    }
    let mut total = 0.0;
    for i in 1..n {
        total += dist(s.pts[i - 1], s.pts[i]);
    }
    if total <= 1e-9 {
        return;
    }
    let a_lim = a.min(total * 0.4);
    let b_lim = b.min(total * 0.5);
    let mut acc = 0.0;
    for i in 0..n {
        if i > 0 {
            acc += dist(s.pts[i - 1], s.pts[i]);
        }
        let k = smoothstep(0.0, a_lim, acc) * smoothstep(0.0, b_lim, total - acc);
        s.w[i] *= 0.2 + 0.8 * k;
    }
}

#[inline]
fn rand(seed: u64, a: u64, b: u64) -> f64 {
    unit_f64(hash(seed, &[a as i64, b as i64]))
}

#[inline]
fn rand3(seed: u64, a: i64, b: i64, c: i64) -> f64 {
    unit_f64(hash(seed, &[a, b, c]))
}

/// Hand-drawn hatching in local patches of short, slightly irregular parallel strokes.
/// Patches are anchored in global document coordinates so region renders match full renders.
fn patch_hatch(
    ext: Rect,
    tone: &Tone,
    soft: &Tone,
    angle: f64,
    d: f64,
    pen: f64,
    tau: f64,
    jitter: f64,
    seed: u64,
    layer_k: usize,
) -> Vec<Stroke> {
    let patch = d * 5.4;
    let r = grow(ext, patch);
    // Offset patch grid per layer so layer seams never line up.
    let ox = (layer_k as f64 * 0.37) * patch;
    let oy = (layer_k as f64 * 0.61) * patch;
    let px0 = ((r.x - ox) / patch).floor() as i64 - 1;
    let px1 = ((r.x + r.w - ox) / patch).ceil() as i64 + 1;
    let py0 = ((r.y - oy) / patch).floor() as i64 - 1;
    let py1 = ((r.y + r.h - oy) / patch).ceil() as i64 + 1;
    let step = d / 2.4;
    let lk = layer_k as i64 * 1_000_003;
    let tone_s = tone.sampler();
    let soft_s = soft.sampler();
    let reject_th = (tau - 0.14).max(0.0);
    let mut out = Vec::new();

    for py in py0..=py1 {
        for px in px0..=px1 {
            let cell_x = ox + (px as f64 + 0.5) * patch;
            let cell_y = oy + (py as f64 + 0.5) * patch;
            let cx = cell_x + jitter * 0.15 * patch * (rand3(seed ^ 0x11, lk ^ px, py, 1) - 0.5);
            let cy = cell_y + jitter * 0.15 * patch * (rand3(seed ^ 0x12, lk ^ px, py, 2) - 0.5);

            // Fast coarse reject: skip patches lying completely in tone below threshold.
            let hp = patch * 0.6;
            if soft_s.at(cx, cy) < reject_th
                && soft_s.at(cx - hp, cy - hp) < reject_th
                && soft_s.at(cx + hp, cy - hp) < reject_th
                && soft_s.at(cx - hp, cy + hp) < reject_th
                && soft_s.at(cx + hp, cy + hp) < reject_th
            {
                continue;
            }

            // Slight natural wrist drift per patch (up to ~+-5 deg).
            let theta = angle + jitter * 0.16 * (rand3(seed ^ 0x13, lk ^ px, py, 3) - 0.5);
            let u = [theta.cos(), theta.sin()];
            let n = [-u[1], u[0]];

            let sp = d * (0.90 + 0.18 * jitter * rand3(seed ^ 0x14, lk ^ px, py, 4));
            let hw = patch * (0.58 + 0.10 * rand3(seed ^ 0x15, lk ^ px, py, 5));
            let hl = patch * (0.56 + 0.20 * rand3(seed ^ 0x16, lk ^ px, py, 6));
            let m = ((2.0 * hw / sp).round() as i64).max(1);

            for si in 0..m {
                let sid = (px.wrapping_mul(73856093) ^ py.wrapping_mul(19349663) ^ (si * 83492791)) ^ lk;
                let r1 = rand3(seed ^ 0x21, sid, si, 1);
                let r2 = rand3(seed ^ 0x22, sid, si, 2);
                let r3 = rand3(seed ^ 0x23, sid, si, 3);
                let r4 = rand3(seed ^ 0x24, sid, si, 4);
                let r5 = rand3(seed ^ 0x25, sid, si, 5);
                let r6 = rand3(seed ^ 0x26, sid, si, 6);

                let off_n = (si as f64 - (m - 1) as f64 * 0.5) * sp + jitter * 0.20 * d * (r1 - 0.5);
                let t0 = -hl * (0.80 + 0.38 * r2);
                let t1 = hl * (0.80 + 0.38 * r3);
                let len = (t1 - t0).max(step);
                let steps = ((len / step).ceil() as usize).max(2);
                let bow = jitter * 0.34 * d * (r4 * 2.0 - 1.0);
                let tilt = jitter * 0.20 * d * (r5 * 2.0 - 1.0);
                let press = 0.80 + 0.36 * r6;
                let edge_th = tau + jitter * 0.035 * (r1 - 0.5);

                let mut cur = Stroke::default();
                let mut prev_t: Option<f64> = None;
                for k in 0..=steps {
                    let frac = k as f64 / steps as f64;
                    let along = t0 + len * frac;
                    let lat = off_n + tilt * (frac - 0.5) + bow * (PI * frac).sin();
                    let q = [cx + u[0] * along + n[0] * lat, cy + u[1] * along + n[1] * lat];
                    let ts = soft_s.at(q[0], q[1]);
                    let tf = tone_s.at(q[0], q[1]);
                    // Break stroke cleanly when crossing a sharp tonal edge or leaving the tonal zone.
                    let jump = prev_t.is_some_and(|pt| (tf - pt).abs() > 0.28);
                    let on = ts > edge_th && tf > (edge_th - 0.04).max(0.04);
                    if on && !jump {
                        cur.pts.push(q);
                        let w_val = pen * press * (0.70 + 0.52 * smoothstep(tau, tau + 0.30, tf));
                        cur.w.push(w_val);
                        prev_t = Some(tf);
                    } else {
                        if cur.pts.len() >= 2 && cur.length() >= 1.1 * d {
                            lift(&mut cur, d * 0.65, d * 1.3);
                            out.push(std::mem::take(&mut cur));
                        } else {
                            cur.pts.clear();
                            cur.w.clear();
                        }
                        prev_t = if on { Some(tf) } else { None };
                    }
                }
                if cur.pts.len() >= 2 && cur.length() >= 1.1 * d {
                    lift(&mut cur, d * 0.65, d * 1.3);
                    out.push(cur);
                }
            }
        }
    }
    out
}

/// Cuts a contour streamline into hand-drawn strokes where tone exceeds `tau`,
/// each a few spacings long, slightly bowed and tapered.
fn hand_strokes(
    c: &Center,
    tone: &Tone,
    soft: &Tone,
    tau: f64,
    d: f64,
    pen: f64,
    jitter: f64,
    seed: u64,
    stream: u64,
    out: &mut Vec<Stroke>,
) {
    let n = c.pts.len();
    if n < 2 {
        return;
    }
    let ns = normals(&c.pts);
    let s = &c.s;
    let tone_s = tone.sampler();
    let soft_s = soft.sampler();
    let on: Vec<bool> = (0..n)
        .map(|i| {
            let q = c.pts[i];
            let edge = tau + jitter * 0.04 * noise1(seed ^ 0xed9e, stream, s[i] / (3.0 * d));
            soft_s.at(q[0], q[1]) > edge && tone_s.at(q[0], q[1]) > (edge - 0.03).max(0.04)
        })
        .collect();
    let mut i = 0;
    let mut piece = 0u64;
    while i < n {
        if !on[i] {
            i += 1;
            continue;
        }
        piece += 1;
        let r = |k: u64| rand(seed, stream * 8191 + piece, k);
        let want = d * (3.5 + 6.5 * r(1));
        let start_s = s[i];
        let mut j = i;
        while j + 1 < n && on[j + 1] && s[j + 1] - start_s < want {
            j += 1;
        }
        if j > i && s[j] - start_s >= 1.0 * d {
            let len = (s[j] - start_s).max(1e-9);
            let bow = jitter * 0.28 * d * (r(2) * 2.0 - 1.0);
            let (a0, a1) = (jitter * 0.22 * d * (r(3) * 2.0 - 1.0), jitter * 0.22 * d * (r(4) * 2.0 - 1.0));
            let press = 0.82 + 0.34 * r(5);
            let mut st = Stroke::default();
            for k in i..=j {
                let u = (s[k] - start_s) / len;
                let o = a0 + (a1 - a0) * u + bow * (PI * u).sin();
                let q = c.pts[k];
                st.pts.push([q[0] + ns[k][0] * o, q[1] + ns[k][1] * o]);
                let t = tone_s.at(q[0], q[1]);
                st.w.push(pen * press * (0.72 + 0.52 * smoothstep(tau, tau + 0.28, t)));
            }
            lift(&mut st, d * 0.6, d * 1.4);
            out.push(st);
        }
        let q = c.pts[j];
        let gap = d * jitter * 0.75 * r(6) * (1.0 - soft_s.at(q[0], q[1])).powi(2);
        let next_s = s[j] + gap;
        i = j + 1;
        while i < n && s[i] < next_s {
            i += 1;
        }
    }
}

/// Organic multi-directional pen scribble: blue-noise waypoints weighted by tone
/// chained into continuous wandering paths that swing irregular loops and figure-8s,
/// lifting off cleanly in white areas with no parallel row structure.
fn scribble(tone: &Tone, canvas: Rect, ext: Rect, d: f64, pen: f64, jitter: f64, seed: u64) -> Vec<Stroke> {
    let base_sp = d * 0.78;
    let pts = blue_noise_tiles(
        canvas,
        base_sp,
        &tone.f,
        |v| {
            let t = v as f64;
            if t < 0.04 {
                0.0
            } else {
                // Denser waypoints in dark areas, sparser in light areas.
                let dens = (t * 1.10).clamp(0.04, 1.0);
                (base_sp / dens.sqrt()) as f32
            }
        },
        seed ^ 0x5c21_bb1e,
    );
    if pts.is_empty() {
        return Vec::new();
    }

    // Spatial hash for fast nearest-neighbor chaining of waypoints.
    let cell = (base_sp * 2.8).max(1e-5);
    let nx = ((canvas.w / cell).ceil() as usize).max(1);
    let ny = ((canvas.h / cell).ceil() as usize).max(1);
    let mut head = vec![u32::MAX; nx * ny];
    let mut next_link = vec![u32::MAX; pts.len()];
    let cell_of = |x: f64, y: f64| -> (usize, usize) {
        let i = (((x - canvas.x) / cell).floor() as isize).clamp(0, nx as isize - 1) as usize;
        let j = (((y - canvas.y) / cell).floor() as isize).clamp(0, ny as isize - 1) as usize;
        (i, j)
    };
    for (idx, p) in pts.iter().enumerate() {
        let (ci, cj) = cell_of(p[0] as f64, p[1] as f64);
        let c = cj * nx + ci;
        next_link[idx] = head[c];
        head[c] = idx as u32;
    }

    let tone_s = tone.sampler();
    let max_hop = base_sp * 3.2;
    let max_hop2 = max_hop * max_hop;
    let mut visited = vec![false; pts.len()];
    let clip = grow(ext, d * 4.0);
    let mut out = Vec::new();
    let mut chain_id = 0u64;

    for start in 0..pts.len() {
        if visited[start] {
            continue;
        }
        // Build a wandering chain of nearby unvisited waypoints.
        let mut chain: Vec<Pt> = Vec::with_capacity(32);
        let mut cur = start;
        let mut heading = [1.0f64, 0.0];
        let mut has_heading = false;
        let mut any_in = false;
        loop {
            visited[cur] = true;
            let p = [pts[cur][0] as f64, pts[cur][1] as f64];
            if inside(clip, p) {
                any_in = true;
            }
            chain.push(p);
            if chain.len() >= 140 {
                break;
            }
            let (ci, cj) = cell_of(p[0], p[1]);
            let mut best: Option<(usize, f64)> = None;
            let j0 = cj.saturating_sub(1);
            let j1 = (cj + 1).min(ny - 1);
            let i0 = ci.saturating_sub(1);
            let i1 = (ci + 1).min(nx - 1);
            for jj in j0..=j1 {
                for ii in i0..=i1 {
                    let mut idx = head[jj * nx + ii];
                    while idx != u32::MAX {
                        let u = idx as usize;
                        if !visited[u] {
                            let q = [pts[u][0] as f64, pts[u][1] as f64];
                            let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
                            let d2 = dx * dx + dy * dy;
                            if d2 < max_hop2 && d2 > 1e-12 {
                                // Gentle momentum preference keeps pen strokes sweeping organically.
                                let dl = d2.sqrt();
                                let align = if has_heading { (dx * heading[0] + dy * heading[1]) / dl } else { 0.0 };
                                let jitter_bias = rand(seed ^ 0x4444, u as u64, chain_id) * 0.35 * base_sp;
                                let score = dl - align * 0.45 * base_sp + jitter_bias;
                                if best.is_none_or(|(_, bs)| score < bs) {
                                    best = Some((u, score));
                                }
                            }
                        }
                        idx = next_link[u];
                    }
                }
            }
            if let Some((nxt, _)) = best {
                let q = [pts[nxt][0] as f64, pts[nxt][1] as f64];
                // Don't jump across pure white gaps.
                let mid_t = tone_s.at((p[0] + q[0]) * 0.5, (p[1] + q[1]) * 0.5);
                if mid_t < 0.03 {
                    break;
                }
                let l = dist(p, q).max(1e-9);
                heading = [(q[0] - p[0]) / l, (q[1] - p[1]) / l];
                has_heading = true;
                cur = nxt;
            } else {
                break;
            }
        }
        chain_id += 1;
        if !any_in || chain.len() < 2 {
            continue;
        }

        // Convert waypoint chain into a continuous, erratic looping scribble stroke.
        let mut st = Stroke::default();
        let mut phi = rand(seed ^ 0x5c01, chain_id, 0) * TAU;
        let mut spin = if rand(seed ^ 0x5c02, chain_id, 1) < 0.5 { 1.0 } else { -1.0 };
        let jitter_eff = 0.35 + 0.65 * jitter;

        for seg in 0..chain.len() - 1 {
            let a = chain[seg];
            let b = chain[seg + 1];
            let h_id = chain_id * 1009 + seg as u64;
            let r1 = rand(seed ^ 0x5c11, h_id, 1);
            let r2 = rand(seed ^ 0x5c12, h_id, 2);
            let r3 = rand(seed ^ 0x5c13, h_id, 3);
            let r4 = rand(seed ^ 0x5c14, h_id, 4);
            let r5 = rand(seed ^ 0x5c15, h_id, 5);

            // Occasionally reverse loop chirality for organic figure-8s and S-turns.
            if r1 < 0.35 * jitter_eff {
                spin = -spin;
            }
            let mid_t = tone_s.at((a[0] + b[0]) * 0.5, (a[1] + b[1]) * 0.5);
            // More overlapping tangle in deep darks, loose meandering loops in midtones.
            let turns = 0.36 + 1.18 * mid_t * (0.65 + 0.7 * r2);
            let rx = d * (0.30 + 0.38 * r3) * (0.75 + 0.45 * jitter_eff);
            let ry = rx * (0.45 + 0.55 * r4);
            let tilt = r5 * PI;
            let (ct, st_a) = (tilt.cos(), tilt.sin());
            let total_dphi = turns * TAU;
            let steps = ((total_dphi / 0.48).ceil() as usize).clamp(4, 24);
            let dphi = spin * total_dphi / steps as f64;

            for k in 0..steps {
                let u = k as f64 / steps as f64;
                let cx = a[0] + (b[0] - a[0]) * u;
                let cy = a[1] + (b[1] - a[1]) * u;
                let (sn, cs) = phi.sin_cos();
                // Irregular radius wobble along each loop so loops never look circular/mechanical.
                let wob = 1.0 + 0.28 * jitter_eff * (2.0 * phi + r2 * TAU).sin();
                let ex = rx * wob * cs;
                let ey = ry * wob * sn;
                let px = cx + ex * ct - ey * st_a;
                let py = cy + ex * st_a + ey * ct;
                let t = tone_s.at(px, py);
                st.pts.push([px, py]);
                st.w.push(pen * (0.52 + 0.38 * smoothstep(0.10, 0.90, t)));
                phi += dphi;
            }
        }
        if st.pts.len() >= 2 {
            lift(&mut st, d * 0.8, d * 1.2);
            out.push(st);
        }
    }
    out
}

/// `pen_ink`.
pub fn pen_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let (inch, seed, canvas) = (ctx.inch, p.seed("seed"), ctx.canvas);
    let layer = ctx.layer()?;
    let ext = layer.extent();
    let d = doc_len(p, "spacing", inch / 20.0);
    crate::engrave::check_budget(canvas, d, d / 3.0, 4, "pen_ink")?;
    let (src, is_self) = take_source(layer, p);
    let mut tone = Tone::from_value(&src, canvas, canvas, is_self, d / 4.0, "pen_ink")?;
    let raw = tone.clone();
    tone.blur(0.35 * d);
    let angle = p.angle("angle");
    let style = p.s("style");
    let weight = p.f("weight");
    let pen = weight * d;
    let jitter = p.f("jitter");
    let orient = if style == "contour" {
        Some(match Orient::from_value(p.get("flow"), "pen_ink: flow")? {
            Some(o) => o,
            None => Orient::from_tone(&tone, doc_len(p, "smooth", 11.0 * d), angle),
        })
    } else {
        None
    };
    tone.shape(p.f("gamma"), p.f("contrast"));
    let mut soft = tone.clone();
    soft.blur(0.75 * d);

    let groups: Vec<Vec<Stroke>> = if style == "scribble" {
        vec![scribble(&tone, canvas, ext, d, pen, jitter, seed)]
    } else if style == "contour" {
        let o = orient.as_ref().unwrap();
        // Progressive contour layers: primary direction in lights/midtones,
        // crossing directions entering only as tone deepens into shadows.
        let sets: Vec<(Lines, f64)> = vec![
            (Lines::Form(o.clone()), 0.14),
            (Lines::Form(o.rotated(1.08)), 0.44),
            (Lines::Form(o.rotated(-0.88)), 0.66),
            (Lines::Form(o.rotated(0.28)), 0.80),
        ];
        doodla_core::par::map(sets.len(), |k| {
            let (kind, th) = &sets[k];
            let set_seed = seed.wrapping_add(k as u64 * 7919);
            let lines = centerlines(kind, canvas, canvas, d, d / 3.0, set_seed).unwrap_or_default();
            let clip = grow(ext, d * 2.0);
            let mut out = Vec::new();
            for (li, c) in lines.iter().enumerate() {
                if !c.pts.iter().any(|&q| inside(clip, q)) {
                    continue;
                }
                hand_strokes(c, &tone, &soft, *th, d, pen, jitter, set_seed, li as u64, &mut out);
            }
            out
        })
    } else {
        // Patch-based hand hatching: short irregular parallel strokes in local patches,
        // with crossing directions layered in only as tone deepens.
        let layers: Vec<(f64, f64)> = if style == "hatch" {
            vec![(angle, 0.14), (angle + 0.06, 0.38), (angle - 0.08, 0.62), (angle + 0.14, 0.80)]
        } else {
            // Classic ~60 deg diamond cross-hatching, third and fourth directions in shadows.
            vec![(angle, 0.14), (angle + 1.05, 0.42), (angle - 0.85, 0.66), (angle + 0.26, 0.82)]
        };
        doodla_core::par::map(layers.len(), |k| {
            let (ang, th) = layers[k];
            patch_hatch(ext, &tone, &soft, ang, d, pen, th, jitter, seed, k)
        })
    };

    let outline = p.f("outline");
    let edges = if outline > 0.0 {
        let hi = (0.30 - 0.14 * outline).max(0.12) as f32;
        let lo = (hi * 0.45).max(0.06);
        outlines_tuned(&raw, d * 1.1, pen * (0.9 + 1.4 * outline), jitter, hi, lo, seed)
    } else {
        Vec::new()
    };
    let mut all: Vec<&[Stroke]> = groups.iter().map(|g| g.as_slice()).collect();
    all.push(&edges);
    let ink = p.color("color");
    finish_groups(layer, p, &all, ink, d)
}
