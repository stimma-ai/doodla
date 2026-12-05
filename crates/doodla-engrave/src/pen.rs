//! Pen and ink: hand-drawn patch hatching, contour hatching, organic scribble, and
//! clean Canny-style outlines.
//!
//! A hatching hand lays down short, slightly irregular parallel strokes in local
//! patches, adding a second and third crossing direction only as the tone deepens,
//! while keeping crisp single-line outlines around the main shapes.

use crate::engrave::{Center, Lines, centerlines};
use crate::geom::{Pt, Stroke, chaikin, dist, grow, inside, noise1, normals, resample, smoothstep};
use crate::layout::MAX_POINTS;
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
                        // The crossing layers overlap less than they add: thinner
                        // strokes through the midtones keep the overall tone true.
                        let true_tone = 0.72 + 0.36 * smoothstep(0.5, 1.0, ts);
                        let w_val = pen * press * true_tone * (0.70 + 0.52 * smoothstep(tau, tau + 0.30, tf));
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
                // Contour strokes break up more than patch strokes: a little wider
                // so the tone matches.
                st.w.push(CONTOUR_PRESS * pen * press * (0.72 + 0.52 * smoothstep(tau, tau + 0.28, t)));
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

/// Pen width of contour strokes relative to patch hatching, for a true tone.
const CONTOUR_PRESS: f64 = 1.2;

/// Rows of a scribble, as a fraction of the spacing apart.
const SCRIBBLE_ROW: f64 = 1.2;

/// Scribble: one continuous pen line looping along rows across the picture, like a
/// hand filling tone with circles. Loops are wide and drawn out in the light and
/// tighten and pile up over each other as the tone deepens; the pen lifts over bare
/// paper. The advance per loop is set so the ink covers about the tone.
fn scribble(
    tone: &Tone,
    canvas: Rect,
    ext: Rect,
    d: f64,
    pen: f64,
    angle: f64,
    jitter: f64,
    seed: u64,
) -> Result<Vec<Stroke>> {
    let h = SCRIBBLE_ROW * d;
    let ts = tone.sampler();
    // In the light the hand works every second or fourth row with wider loops.
    let level = |t: f64| {
        if t < 0.12 {
            4
        } else if t < 0.36 {
            2
        } else {
            1
        }
    };
    // The same, changing smoothly with tone so loops grow without a jump.
    let spread = |t: f64| 1.0 + (1.0 - smoothstep(0.30, 0.42, t)) + 2.0 * (1.0 - smoothstep(0.07, 0.17, t));
    // Loop radius and advance per loop at darkness t.
    let radius = |t: f64| h * spread(t) * (0.95 - 0.25 * t);
    let advance = |t: f64, r: f64| {
        // Paper covered by overlapping loops: 1 - exp(-ink length * pen / area).
        let x = -(1.0 - 0.96 * t).ln();
        (pen * TAU * r / (h * spread(t) * x.max(1e-6))).clamp(0.12 * r, 6.0 * r)
    };
    // Bound the work before tracing: the pen line's length over the canvas.
    let (gw, gh) = (tone.f.width, tone.f.height);
    let cell_area = canvas.w * canvas.h / (gw * gh) as f64;
    let mut length = 0.0;
    for &v in &tone.f.data {
        let t = v as f64;
        if t >= 0.03 {
            let r = radius(t);
            length += cell_area / (h * spread(t)) * (TAU * r / advance(t, r) + 1.0);
        }
    }
    let step_min = 0.3 * radius(1.0);
    doodla_core::op::check_count_f64("pen_ink", "scribble points", length / step_min.min(d / 3.0), MAX_POINTS)?;

    let u = [angle.cos(), angle.sin()];
    let nrm = [-u[1], u[0]];
    let corners = [
        [canvas.x, canvas.y],
        [canvas.x + canvas.w, canvas.y],
        [canvas.x, canvas.y + canvas.h],
        [canvas.x + canvas.w, canvas.y + canvas.h],
    ];
    let span = |v: Pt| {
        let p = corners.map(|c| c[0] * v[0] + c[1] * v[1]);
        (p.iter().copied().fold(f64::INFINITY, f64::min), p.iter().copied().fold(f64::NEG_INFINITY, f64::max))
    };
    let (a0, a1) = span(u);
    let (b0, b1) = span(nrm);
    let rows = ((b1 - b0) / h).ceil() as i64 + 1;
    let clip = grow(ext, d * 3.0);
    let loose = 0.25 + 0.75 * jitter;
    let mut out = Vec::new();
    let mut cur = Stroke::default();
    let flush = |cur: &mut Stroke, out: &mut Vec<Stroke>| {
        if cur.pts.len() >= 2 && cur.pts.iter().any(|&q| inside(clip, q)) {
            let mut st = std::mem::take(cur);
            lift(&mut st, d * 0.6, d * 0.6);
            out.push(st);
        }
        cur.pts.clear();
        cur.w.clear();
    };
    let mut phi = rand(seed ^ 0x5c01, 0, 0) * TAU;
    for row in 0..rows {
        let rs = row as u64;
        let off = b0 + (row as f64 + 0.5) * h;
        // Rows run back and forth, as the hand does.
        let (start, dir) = if row % 2 == 0 { (a0 - d, 1.0) } else { (a1 + d, -1.0) };
        let len = a1 - a0 + 2.0 * d;
        let mut s = 0.0;
        while s < len {
            let along = start + dir * s;
            // The loop center wanders a little across its row.
            let wander = loose * 0.5 * h * noise1(seed ^ 0x5c02, rs, s / (3.0 * d));
            let c = [u[0] * along + nrm[0] * (off + wander), u[1] * along + nrm[1] * (off + wander)];
            let t = ts.at(c[0], c[1]);
            if t < 0.03 || row % level(t) != 0 {
                flush(&mut cur, &mut out);
                s += 0.5 * d;
                continue;
            }
            let r0 = radius(t) * (1.0 + loose * 0.3 * noise1(seed ^ 0x5c03, rs, s / (1.7 * d)));
            let a = advance(t, r0);
            // Loops are ellipses whose shape and tilt drift as the hand moves.
            let squash = 1.0 - loose * 0.35 * (0.5 + 0.5 * noise1(seed ^ 0x5c04, rs, s / (2.3 * d)));
            let tilt = loose * 0.6 * noise1(seed ^ 0x5c05, rs, s / (4.0 * d));
            let (sx, sy) = (r0, r0 * squash);
            let (ct, st) = (tilt.cos(), tilt.sin());
            let (cs, sn) = (phi.cos(), phi.sin());
            let (ex, ey) = (sx * cs * dir, sy * sn);
            let ox = ex * ct - ey * st;
            let oy = ex * st + ey * ct;
            let q = [c[0] + u[0] * ox + nrm[0] * oy, c[1] + u[1] * ox + nrm[1] * oy];
            cur.pts.push(q);
            cur.w.push(pen * (0.8 + 0.3 * t));
            // About step along the pen line per sample.
            let step = (0.3 * r0).min(d / 3.0);
            let dphi = step / r0.max(1e-9);
            phi += dphi;
            s += a * dphi / TAU;
        }
        // The pen sweeps on into the next row (it lifts only over bare paper).
    }
    flush(&mut cur, &mut out);
    Ok(out)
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
        vec![scribble(&tone, canvas, ext, d, pen, angle, jitter, seed)?]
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
