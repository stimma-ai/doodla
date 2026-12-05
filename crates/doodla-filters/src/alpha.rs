//! Alpha: grow, shrink, feather, alpha from luminance, threshold and invert alpha,
//! matte cleanup and filling transparent pixels.
//!
//! Distances are exact Euclidean distances (so grown corners stay round), measured
//! from the antialiased edge rather than from pixel centers, so growing by zero
//! changes nothing and edges stay smooth at any distance.

use crate::simd;
use crate::util::{luma, smoothstep, unpremul};
use doodla_core::blur::Edge;
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Registry, Value};
use doodla_core::{Layer, par};

/// Adds the alpha ops.
pub fn register(reg: &mut Registry) {
    for op in [GROW, SHRINK, FEATHER, ALPHA_FROM_LUMINANCE, THRESHOLD_ALPHA, INVERT_ALPHA, DEFRINGE, FILL_TRANSPARENT] {
        reg.add(op);
    }
}

const F: &str = "filters";
const INF: f32 = 1.0e20;

/// One-dimensional squared distance transform (lower envelope of parabolas) of `f`,
/// writing distances to `d` and the index of the nearest sample to `arg`.
fn dt1(f: &[f32], d: &mut [f32], arg: &mut [u32], v: &mut Vec<usize>, z: &mut Vec<f32>) {
    let n = f.len();
    v.clear();
    z.clear();
    v.resize(n, 0);
    z.resize(n + 1, 0.0);
    let mut k = 0usize;
    // Skip leading empty samples so the envelope starts at a real one.
    let first = match f.iter().position(|&x| x < INF) {
        Some(i) => i,
        None => {
            d.fill(INF);
            arg.fill(u32::MAX);
            return;
        }
    };
    v[0] = first;
    z[0] = f32::NEG_INFINITY;
    z[1] = f32::INFINITY;
    for q in first + 1..n {
        if f[q] >= INF {
            continue;
        }
        loop {
            let p = v[k];
            let s = ((f[q] + (q * q) as f32) - (f[p] + (p * p) as f32)) / (2.0 * (q as f32 - p as f32));
            if s <= z[k] && k > 0 {
                k -= 1;
                continue;
            }
            if s <= z[k] {
                // k == 0 and the new parabola dominates everywhere.
                v[0] = q;
                z[1] = f32::INFINITY;
                break;
            }
            k += 1;
            v[k] = q;
            z[k] = s;
            z[k + 1] = f32::INFINITY;
            break;
        }
    }
    let mut k = 0usize;
    for q in 0..n {
        while z[k + 1] < q as f32 {
            k += 1;
        }
        let p = v[k];
        d[q] = (q as f32 - p as f32).powi(2) + f[p];
        arg[q] = p as u32;
    }
}

/// Exact Euclidean distance transform: for every pixel, the squared distance to the
/// nearest seed pixel and that pixel's index (`u32::MAX` when there are no seeds).
pub(crate) fn edt(seed: &[bool], w: usize, h: usize) -> (Vec<f32>, Vec<u32>) {
    if w == 0 || h == 0 {
        return (Vec::new(), Vec::new());
    }
    let n = w * h;
    let mut col_d2 = vec![INF; n];
    let mut col_qy = vec![u32::MAX; n];

    // Pass 1 (columns): binary 1D distance transform is a 2-pass linear scan.
    // Process strips of 64 columns in parallel so reads/writes stay contiguous.
    const STRIP: usize = 64;
    let cd_ptr = col_d2.as_mut_ptr() as usize;
    let cq_ptr = col_qy.as_mut_ptr() as usize;
    let mut strips: Vec<usize> = (0..w).step_by(STRIP).collect();
    par::chunks_mut(&mut strips, 1, |_, si| {
        let x0 = si[0];
        let len = STRIP.min(w - x0);
        let mut last_y = [u32::MAX; STRIP];
        for y in 0..h {
            let row_off = y * w + x0;
            let srow = &seed[row_off..row_off + len];
            let drow = unsafe { std::slice::from_raw_parts_mut((cd_ptr as *mut f32).add(row_off), len) };
            let qrow = unsafe { std::slice::from_raw_parts_mut((cq_ptr as *mut u32).add(row_off), len) };
            let yu = y as u32;
            for k in 0..len {
                if srow[k] {
                    last_y[k] = yu;
                    drow[k] = 0.0;
                    qrow[k] = yu;
                } else {
                    let ly = last_y[k];
                    if ly != u32::MAX {
                        let dy = (yu - ly) as f32;
                        drow[k] = dy * dy;
                        qrow[k] = ly;
                    }
                }
            }
        }
        let mut next_y = [u32::MAX; STRIP];
        for y in (0..h).rev() {
            let row_off = y * w + x0;
            let srow = &seed[row_off..row_off + len];
            let drow = unsafe { std::slice::from_raw_parts_mut((cd_ptr as *mut f32).add(row_off), len) };
            let qrow = unsafe { std::slice::from_raw_parts_mut((cq_ptr as *mut u32).add(row_off), len) };
            let yu = y as u32;
            for k in 0..len {
                if srow[k] {
                    next_y[k] = yu;
                } else {
                    let ny = next_y[k];
                    if ny != u32::MAX {
                        let dy = (ny - yu) as f32;
                        let d2 = dy * dy;
                        if d2 < drow[k] {
                            drow[k] = d2;
                            qrow[k] = ny;
                        }
                    }
                }
            }
        }
    });

    // Pass 2 (rows): parabola envelope on contiguous rows, reusing scratch per thread.
    let mut dist = vec![0.0f32; n];
    let mut near = vec![u32::MAX; n];
    let dist_ptr = dist.as_mut_ptr() as usize;
    let near_ptr = near.as_mut_ptr() as usize;
    let mut bands: Vec<usize> = (0..h).step_by(16).collect();
    let cd_ref = &col_d2;
    let cq_ref = &col_qy;
    par::chunks_mut(&mut bands, 1, |_, bi| {
        let y0 = bi[0];
        let y1 = (y0 + 16).min(h);
        let mut v = Vec::with_capacity(w);
        let mut z = Vec::with_capacity(w + 1);
        let mut arg = vec![0u32; w];
        for y in y0..y1 {
            let off = y * w;
            let f = &cd_ref[off..off + w];
            let qys = &cq_ref[off..off + w];
            let drow = unsafe { std::slice::from_raw_parts_mut((dist_ptr as *mut f32).add(off), w) };
            let nrow = unsafe { std::slice::from_raw_parts_mut((near_ptr as *mut u32).add(off), w) };
            dt1(f, drow, &mut arg, &mut v, &mut z);
            for x in 0..w {
                let qx = arg[x];
                nrow[x] = if qx == u32::MAX || drow[x] >= INF {
                    u32::MAX
                } else {
                    let qy = qys[qx as usize];
                    qy * w as u32 + qx
                };
            }
        }
    });
    (dist, near)
}

/// Signed distance from a unit pixel's center to a straight edge that covers `a` of
/// the pixel, for an edge with unit normal `(gx, gy)`: positive when the center is
/// outside. Exact for straight edges at any angle.
fn coverage_distance(a: f32, gx: f32, gy: f32) -> f32 {
    let (mut gx, mut gy) = (gx.abs(), gy.abs());
    if gx < gy {
        std::mem::swap(&mut gx, &mut gy);
    }
    let a = a.clamp(0.0, 1.0);
    if gy < 1e-6 {
        return 0.5 - a;
    }
    // A corner of the square is cut off below a1 coverage and above 1 - a1.
    let a1 = 0.5 * gy / gx;
    if a < a1 {
        0.5 * (gx + gy) - (2.0 * gx * gy * a).sqrt()
    } else if a < 1.0 - a1 {
        (0.5 - a) * gx
    } else {
        -0.5 * (gx + gy) + (2.0 * gx * gy * (1.0 - a)).sqrt()
    }
}

/// Signed distance (pixels) from each pixel center to the shape's edge: negative
/// inside, positive outside, with the edge at half of the local full alpha. Every
/// edge pixel places a point of the edge from its coverage and alpha gradient; other
/// pixels measure to the nearest such point along its normal, rounding off past the
/// end of its edge segment, so curves stay smooth and corners stay round. Also
/// returns, for every pixel, the nearest inside pixel and the local alpha plateau.
struct SignedDistance {
    /// Signed distance per pixel.
    s: Vec<f32>,
    /// Nearest inside pixel per pixel (`u32::MAX` when there is none).
    near_in: Vec<u32>,
    /// The local full alpha.
    plateau: Vec<f32>,
    /// Alpha as a fraction of the plateau.
    cov: Vec<f32>,
    /// Outward normal of the nearest edge point (zero when there is none).
    normal: Vec<[f32; 2]>,
}

fn signed_distance(l: &Layer) -> SignedDistance {
    let (w, h) = (l.width, l.height);
    let n = w * h;
    let mut alpha = vec![0.0f32; n];
    par::bands_mut(&mut alpha, w, 16, |y0, band| {
        let base = y0 * w;
        for (k, a) in band.iter_mut().enumerate() {
            *a = l.data[(base + k) * 4 + 3].clamp(0.0, 1.0);
        }
    });
    // The alpha of solid areas nearby (largest in a 5 x 5 window), so a shape drawn at
    // 80% opacity has its edge at 40%.
    let plateau = crate::morph::max_filter1(&alpha, w, h, 2);
    let mut cov = vec![0.0f32; n];
    let mut inside = vec![false; n];
    {
        let cov_ptr = cov.as_mut_ptr() as usize;
        let in_ptr = inside.as_mut_ptr() as usize;
        let mut bands: Vec<usize> = (0..h).step_by(16).collect();
        par::chunks_mut(&mut bands, 1, |_, bi| {
            let y0 = bi[0];
            let y1 = (y0 + 16).min(h);
            let start = y0 * w;
            let len = (y1 - y0) * w;
            let cs = unsafe { std::slice::from_raw_parts_mut((cov_ptr as *mut f32).add(start), len) };
            let ins = unsafe { std::slice::from_raw_parts_mut((in_ptr as *mut bool).add(start), len) };
            for i in 0..len {
                let p = plateau[start + i];
                let c = if p > 0.0 { (alpha[start + i] / p).min(1.0) } else { 0.0 };
                cs[i] = c;
                ins[i] = c >= 0.5;
            }
        });
    }
    let (_, near_in) = edt(&inside, w, h);
    let at = |x: isize, y: isize| cov[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize];
    // Edge pixels: partly covered, or with a 4-neighbor on the other side.
    let mut edge = vec![false; n];
    // Edge point (x, y) and outward normal per edge pixel.
    let mut pts = vec![[0.0f32; 4]; n];
    {
        let edge_ptr = edge.as_mut_ptr() as usize;
        let pts_ptr = pts.as_mut_ptr() as usize;
        let mut bands: Vec<usize> = (0..h).step_by(16).collect();
        par::chunks_mut(&mut bands, 1, |_, bi| {
            let y0 = bi[0];
            let y1 = (y0 + 16).min(h);
            for y in y0..y1 {
                let erow = unsafe { std::slice::from_raw_parts_mut((edge_ptr as *mut bool).add(y * w), w) };
                let prow = unsafe { std::slice::from_raw_parts_mut((pts_ptr as *mut [f32; 4]).add(y * w), w) };
                let yi = y as isize;
                for x in 0..w {
                    let xi = x as isize;
                    let c = at(xi, yi);
                    if c <= 0.0 || c >= 1.0 {
                        let target = if c >= 1.0 { 0.0 } else { 1.0 };
                        let mut n = (0.0f32, 0.0f32);
                        for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                            if xi + dx >= 0
                                && yi + dy >= 0
                                && ((xi + dx) as usize) < w
                                && ((yi + dy) as usize) < h
                                && at(xi + dx, yi + dy) == target
                            {
                                n.0 += dx as f32;
                                n.1 += dy as f32;
                            }
                        }
                        let mut len = n.0.hypot(n.1);
                        if len == 0.0 {
                            // Neighbors on opposite sides cancel: a one-pixel line. Put
                            // its edge on one side; shrink finds the other side itself.
                            let Some((dx, dy)) =
                                [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)].into_iter().find(|&(dx, dy)| {
                                    xi + dx >= 0
                                        && yi + dy >= 0
                                        && ((xi + dx) as usize) < w
                                        && ((yi + dy) as usize) < h
                                        && at(xi + dx, yi + dy) == target
                                })
                            else {
                                continue;
                            };
                            n = (dx as f32, dy as f32);
                            len = 1.0;
                        }
                        let (nx, ny) = if c >= 1.0 { (n.0 / len, n.1 / len) } else { (-n.0 / len, -n.1 / len) };
                        let f = if c >= 1.0 { -0.5 } else { 0.5 };
                        erow[x] = true;
                        prow[x] = [x as f32 + 0.5 - f * nx, y as f32 + 0.5 - f * ny, nx, ny];
                        continue;
                    }
                    let me = c >= 0.5;
                    let mut crosses = false;
                    for dy in -1..=1isize {
                        for dx in -1..=1isize {
                            crosses |= (at(xi + dx, yi + dy) >= 0.5) != me;
                        }
                    }
                    if !crosses {
                        continue;
                    }
                    let r2 = std::f32::consts::SQRT_2;
                    let gx = (at(xi + 1, yi - 1) + r2 * at(xi + 1, yi) + at(xi + 1, yi + 1))
                        - (at(xi - 1, yi - 1) + r2 * at(xi - 1, yi) + at(xi - 1, yi + 1));
                    let gy = (at(xi - 1, yi + 1) + r2 * at(xi, yi + 1) + at(xi + 1, yi + 1))
                        - (at(xi - 1, yi - 1) + r2 * at(xi, yi - 1) + at(xi + 1, yi - 1));
                    let g = gx.hypot(gy);
                    if g < 1e-6 {
                        continue;
                    }
                    let (nx, ny) = (-gx / g, -gy / g);
                    let f = coverage_distance(c, nx, ny);
                    erow[x] = true;
                    prow[x] = [x as f32 + 0.5 - f * nx, y as f32 + 0.5 - f * ny, nx, ny];
                }
            }
        });
    }
    let (_, near_edge) = edt(&edge, w, h);
    let normal: Vec<[f32; 2]> = near_edge
        .iter()
        .map(|&q| if q == u32::MAX { [0.0, 0.0] } else { [pts[q as usize][2], pts[q as usize][3]] })
        .collect();
    let mut s = vec![0.0f32; n];
    par::bands_mut(&mut s, w, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            for x in 0..w {
                let i = y * w + x;
                let q = near_edge[i];
                let sign = if inside[i] { -1.0 } else { 1.0 };
                if q == u32::MAX {
                    row[x] = sign * 1.0e6;
                    continue;
                }
                let [ex, ey, nx, ny] = pts[q as usize];
                let (vx, vy) = (x as f32 + 0.5 - ex, y as f32 + 0.5 - ey);
                let proj = vx * nx + vy * ny;
                let tang = (-vx * ny + vy * nx).abs();
                let d = proj.hypot((tang - 0.5).max(0.0));
                row[x] = if edge[i] { proj } else { sign * d };
            }
        }
    });
    SignedDistance { s, near_in, plateau, cov, normal }
}

/// Coverage of a pixel after moving the edge `d` pixels inward, from its signed
/// distance `s`. Where the shape is thinner than the shrink, the edge on the far
/// side (found by walking inward along the normal) eats into the pixel too.
fn shrunk_coverage(sd: &SignedDistance, w: usize, h: usize, i: usize, d: f32) -> f32 {
    let c1 = (0.5 - (sd.s[i] + d)).clamp(0.0, 1.0);
    if c1 <= 0.0 || c1 >= 1.0 {
        return c1;
    }
    let [nx, ny] = sd.normal[i];
    if nx == 0.0 && ny == 0.0 {
        return c1;
    }
    let cov_at = |x: f32, y: f32| -> f32 {
        let (u, v) = (x - 0.5, y - 0.5);
        let (x0, y0) = (u.floor(), v.floor());
        let (tx, ty) = (u - x0, v - y0);
        let px = |xi: f32, yi: f32| -> f32 {
            if xi < 0.0 || yi < 0.0 || xi >= w as f32 || yi >= h as f32 {
                0.0
            } else {
                sd.cov[yi as usize * w + xi as usize]
            }
        };
        let top = px(x0, y0) + (px(x0 + 1.0, y0) - px(x0, y0)) * tx;
        let bot = px(x0, y0 + 1.0) + (px(x0 + 1.0, y0 + 1.0) - px(x0, y0 + 1.0)) * tx;
        top + (bot - top) * ty
    };
    let (cx, cy) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
    // Past this reach the far edge no longer touches the pixel.
    let reach = d + 0.5;
    let step = 0.5f32;
    let (mut t0, mut c0) = (0.0f32, cov_at(cx, cy).max(0.5));
    let mut far = f32::INFINITY;
    while t0 < reach {
        let t = t0 + step;
        let c = cov_at(cx - nx * t, cy - ny * t);
        if c < 0.5 {
            far = t0 + step * (c0 - 0.5) / (c0 - c).max(1e-6);
            break;
        }
        t0 = t;
        c0 = c;
    }
    let c2 = (0.5 + far - d).clamp(0.0, 1.0);
    (c1 + c2 - 1.0).max(0.0)
}

/// Grow.
pub const GROW: OpSpec = OpSpec {
    name: "grow",
    family: F,
    kind: OpKind::Filter,
    doc: "Grows shapes on transparency outward by a distance, with round corners and smooth edges; new pixels take the color of the nearest edge. Good for outlines, stickers and bleed.",
    params: &[ParamSpec::length("distance", 4.0)
        .range(0.0, 1.0e5)
        .sweep(0.0, 30.0)
        .doc("How far to grow, in document units.")],
    run: grow,
};

/// Shrink.
pub const SHRINK: OpSpec = OpSpec {
    name: "shrink",
    family: F,
    kind: OpKind::Filter,
    doc: "Shrinks shapes on transparency inward by a distance, keeping smooth edges and rounding convex corners.",
    params: &[ParamSpec::length("distance", 2.0)
        .range(0.0, 1.0e5)
        .sweep(0.0, 20.0)
        .doc("How far to shrink, in document units.")],
    run: shrink,
};

fn grow(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let dist = p.len("distance") as f32;
    let layer = ctx.layer()?;
    if dist <= 0.0 {
        return Ok(Value::None);
    }
    let SignedDistance { s, near_in: near, plateau, .. } = signed_distance(layer);
    let w = layer.width;
    let src = &layer.data;
    let mut out = vec![0.0f32; src.len()];
    par::bands_mut(&mut out, w * 4, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
            let y = y0 + dy;
            for x in 0..w {
                let i = y * w + x;
                let px = &mut row[x * 4..x * 4 + 4];
                if near[i] == u32::MAX {
                    px.copy_from_slice(&src[i * 4..i * 4 + 4]);
                    continue;
                }
                let cov = (0.5 - (s[i] - dist)).clamp(0.0, 1.0);
                let own = &src[i * 4..i * 4 + 4];
                let oa = own[3].clamp(0.0, 1.0);
                let q = near[i] as usize;
                let (nc, _) = unpremul(&src[q * 4..q * 4 + 4]);
                let full = plateau[q];
                // The pixel keeps its own paint; the coverage the grow adds beneath it
                // takes the nearest edge's color, so a tiny grow changes a fringe pixel
                // only a little.
                let added = ((cov * full).max(oa) - oa).max(0.0);
                px[0] = own[0] + nc[0] * added;
                px[1] = own[1] + nc[1] * added;
                px[2] = own[2] + nc[2] * added;
                px[3] = oa + added;
            }
        }
    });
    layer.data = out;
    Ok(Value::None)
}

fn shrink(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let dist = p.len("distance") as f32;
    let layer = ctx.layer()?;
    if dist <= 0.0 {
        return Ok(Value::None);
    }
    let sd = signed_distance(layer);
    let (w, h) = (layer.width, layer.height);
    let plateau = &sd.plateau;
    let sd = &sd;
    par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
            let y = y0 + dy;
            for x in 0..w {
                let i = y * w + x;
                let cov = shrunk_coverage(sd, w, h, i, dist);
                let px = &mut row[x * 4..x * 4 + 4];
                let (c, oa) = unpremul(px);
                // Partly transparent interiors keep their own alpha, only edges move.
                let na = oa.min(cov * plateau[i]);
                px[0] = c[0] * na;
                px[1] = c[1] * na;
                px[2] = c[2] * na;
                px[3] = na;
            }
        }
    });
    Ok(Value::None)
}

/// Feather.
pub const FEATHER: OpSpec = OpSpec {
    name: "feather",
    family: F,
    kind: OpKind::Filter,
    doc: "Softens the edges of shapes on transparency: alpha is blurred while the colors inside stay sharp.",
    params: &[ParamSpec::length("radius", 4.0)
        .range(0.0, 1.0e5)
        .sweep(0.0, 30.0)
        .doc("Softness of the edge (Gaussian radius), in document units.")],
    run: feather,
};

fn feather(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let r = p.len("radius") as f32;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if r <= 0.0 || w == 0 || h == 0 {
        return Ok(Value::None);
    }
    // The blurred premultiplied layer supplies color for pixels that were empty.
    let mut b = vec![0.0f32; layer.data.len()];
    let mut tmp = vec![0.0f32; layer.data.len()];
    crate::sep::gauss_planes_into::<4>(&layer.data, &mut b, &mut tmp, w, h, r, Edge::Transparent);
    par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |ci, ch| {
        let base = ci * CHUNK_FLOATS;
        for k in 0..ch.len() / 4 {
            let o = k * 4;
            let px = &mut ch[o..o + 4];
            let (c, oa) = unpremul(px);
            let na = b[base + o + 3].clamp(0.0, 1.0);
            let col = if oa > 0.02 {
                c
            } else if na > 0.0 {
                let (bc, _) = unpremul(&b[base + o..base + o + 4]);
                // Blend toward the blurred color as the original coverage vanishes.
                let t = oa / 0.02;
                [bc[0] + (c[0] - bc[0]) * t, bc[1] + (c[1] - bc[1]) * t, bc[2] + (c[2] - bc[2]) * t]
            } else {
                c
            };
            px[0] = col[0] * na;
            px[1] = col[1] * na;
            px[2] = col[2] * na;
            px[3] = na;
        }
    });
    Ok(Value::None)
}

/// Alpha from luminance.
pub const ALPHA_FROM_LUMINANCE: OpSpec = OpSpec {
    name: "alpha_from_luminance",
    family: F,
    kind: OpKind::Filter,
    doc: "Makes brightness into transparency: white becomes opaque and black transparent, or the reverse with invert=True (dark ink on white paper becomes ink on transparency). The paper color is removed from partly covered pixels.",
    params: &[
        ParamSpec::bool("invert", false).doc("Dark becomes opaque instead of light."),
        ParamSpec::color("color", "")
            .optional()
            .doc("Paint the result this color instead of keeping the image's colors."),
    ],
    run: alpha_from_luminance,
};

const CHUNK_FLOATS: usize = 4 * 4096;

#[cfg(target_arch = "x86_64")]
mod avx2_alpha {
    use crate::simd::avx2::{load_rgba8, smoothstep8, store_rgba8};
    use crate::util::{LUMA, luma, smoothstep, unpremul};
    use doodla_core::Color;
    use std::arch::x86_64::*;

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn alpha_from_luminance_chunk(chunk: &mut [f32], inv: bool, fill: Option<Color>) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let lr = _mm256_set1_ps(LUMA[0]);
            let lg = _mm256_set1_ps(LUMA[1]);
            let lb = _mm256_set1_ps(LUMA[2]);
            let eps = _mm256_set1_ps(1e-4);
            let vbg = _mm256_set1_ps(if inv { 1.0 } else { 0.0 });
            let n = chunk.len() / 4;
            let mut i = 0;
            let ptr = chunk.as_mut_ptr();
            while i + 8 <= n {
                let p = ptr.add(i * 4);
                let (pr, pg, pb, a) = load_rgba8(p);
                let pos = _mm256_cmp_ps(a, zero, _CMP_GT_OQ);
                let inv_a = _mm256_and_ps(pos, _mm256_div_ps(one, _mm256_blendv_ps(one, a, pos)));
                let r = _mm256_mul_ps(pr, inv_a);
                let g = _mm256_mul_ps(pg, inv_a);
                let b = _mm256_mul_ps(pb, inv_a);
                let l = _mm256_min_ps(
                    one,
                    _mm256_max_ps(zero, _mm256_fmadd_ps(lr, r, _mm256_fmadd_ps(lg, g, _mm256_mul_ps(lb, b)))),
                );
                let k = if inv { _mm256_sub_ps(one, l) } else { l };
                let na0 = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_mul_ps(k, a)));
                if let Some(f) = fill {
                    let na = _mm256_mul_ps(na0, _mm256_set1_ps(f.a));
                    store_rgba8(
                        p,
                        _mm256_mul_ps(_mm256_set1_ps(f.r), na),
                        _mm256_mul_ps(_mm256_set1_ps(f.g), na),
                        _mm256_mul_ps(_mm256_set1_ps(f.b), na),
                        na,
                    );
                } else {
                    let unmix = _mm256_cmp_ps(na0, eps, _CMP_GT_OQ);
                    let inv_k = _mm256_div_ps(one, _mm256_max_ps(k, eps));
                    let ur =
                        _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_sub_ps(r, vbg), inv_k, vbg)));
                    let ug =
                        _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_sub_ps(g, vbg), inv_k, vbg)));
                    let ub =
                        _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_sub_ps(b, vbg), inv_k, vbg)));
                    let cr = _mm256_blendv_ps(r, ur, unmix);
                    let cg = _mm256_blendv_ps(g, ug, unmix);
                    let cb = _mm256_blendv_ps(b, ub, unmix);
                    store_rgba8(p, _mm256_mul_ps(cr, na0), _mm256_mul_ps(cg, na0), _mm256_mul_ps(cb, na0), na0);
                }
                i += 8;
            }
            for px in chunk[i * 4..].chunks_exact_mut(4) {
                let (c, a) = unpremul(px);
                let l = luma(c).clamp(0.0, 1.0);
                let k = if inv { 1.0 - l } else { l };
                let na = (k * a).clamp(0.0, 1.0);
                let col = match fill {
                    Some(f) => [f.r, f.g, f.b],
                    None if na > 1e-4 => {
                        let bg = if inv { 1.0 } else { 0.0 };
                        std::array::from_fn(|j| (bg + (c[j] - bg) / k.max(1e-4)).clamp(0.0, 1.0))
                    }
                    None => c,
                };
                let na = na * fill.map_or(1.0, |f| f.a);
                px[0] = col[0] * na;
                px[1] = col[1] * na;
                px[2] = col[2] * na;
                px[3] = na;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn threshold_alpha_chunk(chunk: &mut [f32], lv: f32, s: f32) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let vlv = _mm256_set1_ps(lv);
            let vlo = _mm256_set1_ps(lv - s);
            let vhi = _mm256_set1_ps(lv + s);
            let soft = s > 0.0;
            let n = chunk.len() / 4;
            let mut i = 0;
            let ptr = chunk.as_mut_ptr();
            while i + 8 <= n {
                let p = ptr.add(i * 4);
                let (pr, pg, pb, a) = load_rgba8(p);
                let pos = _mm256_cmp_ps(a, zero, _CMP_GT_OQ);
                let na = if soft {
                    smoothstep8(vlo, vhi, a)
                } else {
                    let hit = _mm256_and_ps(_mm256_cmp_ps(a, vlv, _CMP_GE_OQ), pos);
                    _mm256_and_ps(hit, one)
                };
                let scale = _mm256_and_ps(pos, _mm256_div_ps(na, _mm256_blendv_ps(one, a, pos)));
                store_rgba8(p, _mm256_mul_ps(pr, scale), _mm256_mul_ps(pg, scale), _mm256_mul_ps(pb, scale), na);
                i += 8;
            }
            for px in chunk[i * 4..].chunks_exact_mut(4) {
                let (c, a) = unpremul(px);
                let na = if soft {
                    smoothstep(lv - s, lv + s, a)
                } else if a >= lv && a > 0.0 {
                    1.0
                } else {
                    0.0
                };
                px[0] = c[0] * na;
                px[1] = c[1] * na;
                px[2] = c[2] * na;
                px[3] = na;
            }
        }
    }

    #[target_feature(enable = "avx2,fma")]
    pub unsafe fn invert_alpha_chunk(chunk: &mut [f32], fill: Color) {
        unsafe {
            let zero = _mm256_setzero_ps();
            let one = _mm256_set1_ps(1.0);
            let fr = _mm256_set1_ps(fill.r);
            let fg = _mm256_set1_ps(fill.g);
            let fb = _mm256_set1_ps(fill.b);
            let n = chunk.len() / 4;
            let mut i = 0;
            let ptr = chunk.as_mut_ptr();
            while i + 8 <= n {
                let p = ptr.add(i * 4);
                let (pr, pg, pb, a) = load_rgba8(p);
                let na = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_sub_ps(one, a)));
                let pos = _mm256_cmp_ps(a, zero, _CMP_GT_OQ);
                let scale = _mm256_div_ps(na, _mm256_blendv_ps(one, a, pos));
                let or = _mm256_blendv_ps(_mm256_mul_ps(fr, na), _mm256_mul_ps(pr, scale), pos);
                let og = _mm256_blendv_ps(_mm256_mul_ps(fg, na), _mm256_mul_ps(pg, scale), pos);
                let ob = _mm256_blendv_ps(_mm256_mul_ps(fb, na), _mm256_mul_ps(pb, scale), pos);
                store_rgba8(p, or, og, ob, na);
                i += 8;
            }
            for px in chunk[i * 4..].chunks_exact_mut(4) {
                let (c, a) = unpremul(px);
                let col = if a > 0.0 { c } else { [fill.r, fill.g, fill.b] };
                let na = (1.0 - a).clamp(0.0, 1.0);
                px[0] = col[0] * na;
                px[1] = col[1] * na;
                px[2] = col[2] * na;
                px[3] = na;
            }
        }
    }
}

fn alpha_from_luminance(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inv = p.b("invert");
    let fill = if p.is_set("color") { Some(p.color("color")) } else { None };
    let layer = ctx.layer()?;
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_alpha::alpha_from_luminance_chunk(ch, inv, fill);
        });
        return Ok(Value::None);
    }
    crate::util::map_px(layer, |_, _, px| {
        let (c, a) = unpremul(px);
        let l = luma(c).clamp(0.0, 1.0);
        let k = if inv { 1.0 - l } else { l };
        let na = (k * a).clamp(0.0, 1.0);
        let col = match fill {
            Some(f) => [f.r, f.g, f.b],
            None if na > 1e-4 => {
                // Unmix from the background that luminance treats as empty.
                let bg = if inv { 1.0 } else { 0.0 };
                std::array::from_fn(|i| (bg + (c[i] - bg) / k.max(1e-4)).clamp(0.0, 1.0))
            }
            None => c,
        };
        let fa = fill.map_or(1.0, |f| f.a);
        let na = na * fa;
        px[0] = col[0] * na;
        px[1] = col[1] * na;
        px[2] = col[2] * na;
        px[3] = na;
    });
    Ok(Value::None)
}

/// Threshold alpha.
pub const THRESHOLD_ALPHA: OpSpec = OpSpec {
    name: "threshold_alpha",
    family: F,
    kind: OpKind::Filter,
    doc: "Makes alpha hard: pixels above the level become opaque and the rest transparent. softness keeps a smooth ramp across the cut.",
    params: &[
        ParamSpec::float("level", 0.5).range(0.0, 1.0).sweep(0.1, 0.9).doc("Alpha at the cut."),
        ParamSpec::float("softness", 0.0).range(0.0, 1.0).sweep(0.0, 0.5).doc("Width of the ramp around the cut."),
    ],
    run: threshold_alpha,
};

fn threshold_alpha(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let lv = p.f("level") as f32;
    let s = p.f("softness") as f32 * 0.5;
    let layer = ctx.layer()?;
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_alpha::threshold_alpha_chunk(ch, lv, s);
        });
        return Ok(Value::None);
    }
    crate::util::map_px(layer, |_, _, px| {
        let (c, a) = unpremul(px);
        let na = if s > 0.0 {
            smoothstep(lv - s, lv + s, a)
        } else if a >= lv && a > 0.0 {
            1.0
        } else {
            0.0
        };
        px[0] = c[0] * na;
        px[1] = c[1] * na;
        px[2] = c[2] * na;
        px[3] = na;
    });
    Ok(Value::None)
}

/// Invert alpha.
pub const INVERT_ALPHA: OpSpec = OpSpec {
    name: "invert_alpha",
    family: F,
    kind: OpKind::Filter,
    doc: "Swaps opaque and transparent: shapes become holes in a filled layer. Pixels that had no color take color.",
    params: &[ParamSpec::color("color", "black").doc("Color for pixels that were fully transparent.")],
    run: invert_alpha,
};

fn invert_alpha(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let fill = p.color("color");
    let layer = ctx.layer()?;
    #[cfg(target_arch = "x86_64")]
    if simd::has_avx2_fma() {
        par::chunks_mut(&mut layer.data, CHUNK_FLOATS, |_, ch| unsafe {
            avx2_alpha::invert_alpha_chunk(ch, fill);
        });
        return Ok(Value::None);
    }
    crate::util::map_px(layer, |_, _, px| {
        let (c, a) = unpremul(px);
        let col = if a > 0.0 { c } else { [fill.r, fill.g, fill.b] };
        let na = (1.0 - a).clamp(0.0, 1.0);
        px[0] = col[0] * na;
        px[1] = col[1] * na;
        px[2] = col[2] * na;
        px[3] = na;
    });
    Ok(Value::None)
}

/// Matte cleanup.
pub const DEFRINGE: OpSpec = OpSpec {
    name: "defringe",
    family: F,
    kind: OpKind::Filter,
    doc: "Removes the halo of old background color around a cut-out: edge pixels take the color of the solid interior nearby. Give matte= (the old background color) to subtract it exactly instead.",
    params: &[
        ParamSpec::length("width", 1.5)
            .range(0.0, 1.0e3)
            .sweep(0.5, 6.0)
            .doc("Width of the fringe to recolor, in document units."),
        ParamSpec::color("matte", "")
            .optional()
            .doc("The background the cut-out was on; when given, it is unmixed from edge pixels."),
    ],
    run: defringe,
};

fn dial_propagate(seed: &mut [u32], dist: &mut [u16], allowed: &[bool], w: usize, h: usize, max_cost: u16) {
    let mut buckets: [Vec<u32>; 4] = Default::default();
    const DIRS: [(isize, isize, u16); 8] =
        [(-1, 0, 2), (1, 0, 2), (0, -1, 2), (0, 1, 2), (-1, -1, 3), (1, -1, 3), (-1, 1, 3), (1, 1, 3)];
    let mut remaining = 0usize;
    for y in 0..h {
        let y0 = y.saturating_sub(1);
        let y1 = (y + 1).min(h - 1);
        let row = y * w;
        for x in 0..w {
            let i = row + x;
            if seed[i] == u32::MAX || dist[i] != 0 {
                continue;
            }
            let x0 = x.saturating_sub(1);
            let x1 = (x + 1).min(w - 1);
            let mut has_frontier = false;
            'nb: for ny in y0..=y1 {
                let ro = ny * w;
                for nx in x0..=x1 {
                    let ni = ro + nx;
                    if allowed[ni] && dist[ni] > 0 {
                        has_frontier = true;
                        break 'nb;
                    }
                }
            }
            if has_frontier {
                buckets[0].push(i as u32);
                remaining += 1;
            }
        }
    }
    let mut d: u16 = 0;
    while d < max_cost && remaining > 0 {
        let b = (d & 3) as usize;
        if buckets[b].is_empty() {
            d += 1;
            continue;
        }
        let cur = std::mem::take(&mut buckets[b]);
        remaining -= cur.len();
        for idx in cur {
            let i = idx as usize;
            if dist[i] != d {
                continue;
            }
            let s = seed[i];
            let x = (i % w) as isize;
            let y = (i / w) as isize;
            for &(dx, dy, step) in &DIRS {
                let nd = d + step;
                if nd > max_cost {
                    continue;
                }
                let nx = x + dx;
                let ny = y + dy;
                if nx < 0 || nx >= w as isize || ny < 0 || ny >= h as isize {
                    continue;
                }
                let ni = ny as usize * w + nx as usize;
                if !allowed[ni] || nd >= dist[ni] {
                    continue;
                }
                dist[ni] = nd;
                seed[ni] = s;
                buckets[(nd & 3) as usize].push(ni as u32);
                remaining += 1;
            }
        }
        d += 1;
    }
}

fn defringe(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let width = p.len("width") as f32;
    let matte = if p.is_set("matte") { Some(p.color("matte")) } else { None };
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return Ok(Value::None);
    }
    if let Some(m) = matte {
        let mc = [m.r, m.g, m.b];
        crate::util::map_px(layer, |_, _, px| {
            let (c, a) = unpremul(px);
            if a > 0.0 && a < 1.0 {
                for i in 0..3 {
                    px[i] = (mc[i] + (c[i] - mc[i]) / a).clamp(0.0, 1.0) * a;
                }
            }
        });
        return Ok(Value::None);
    }
    if width <= 0.0 {
        return Ok(Value::None);
    }
    let n = w * h;
    let mut alpha = vec![0.0f32; n];
    par::bands_mut(&mut alpha, w, 16, |y0, band| {
        let base = y0 * w;
        for (k, a) in band.iter_mut().enumerate() {
            *a = layer.data[(base + k) * 4 + 3].clamp(0.0, 1.0);
        }
    });
    // Local full alpha so uniform translucent shapes (e.g. 80% opaque fills) also
    // defringe cleanly while feathered alpha ramps do not seed false interiors.
    let plateau = crate::morph::max_filter1(&alpha, w, h, 2);

    let mut outside = vec![false; n];
    let mut core_mask = vec![false; n];
    let mut visible_mask = vec![false; n];
    par::bands_mut(&mut outside, w, 16, |y0, band| {
        let base = y0 * w;
        for (k, o) in band.iter_mut().enumerate() {
            *o = alpha[base + k] < 0.5;
        }
    });
    par::bands_mut(&mut core_mask, w, 16, |y0, band| {
        let base = y0 * w;
        for (k, m) in band.iter_mut().enumerate() {
            let i = base + k;
            let pl = plateau[i];
            *m = pl >= 0.5 && alpha[i] >= 0.90 * pl;
        }
    });
    par::bands_mut(&mut visible_mask, w, 16, |y0, band| {
        let base = y0 * w;
        for (k, m) in band.iter_mut().enumerate() {
            *m = alpha[base + k] > 0.0;
        }
    });

    let (d_in, _) = edt(&outside, w, h);

    // Primary clean seeds: interior pixels at full local opacity whose 4 cardinal
    // neighbors are also at full opacity (zero alpha gradient, so free of edge spill),
    // either deeper than the fringe band or on the medial ridge of a thin stroke.
    let deep2 = (width + 1.0) * (width + 1.0);
    let mut solid = vec![false; n];
    par::bands_mut(&mut solid, w, 16, |y0, band| {
        for (dy, srow) in band.chunks_exact_mut(w).enumerate() {
            let y = y0 + dy;
            let y_lo = y.saturating_sub(1);
            let y_hi = (y + 1).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                let pl = plateau[i];
                let thresh = 0.98 * pl;
                if pl < 0.5 || alpha[i] < thresh {
                    continue;
                }
                let x_lo = x.saturating_sub(1);
                let x_hi = (x + 1).min(w - 1);
                if alpha[y * w + x_lo] < thresh
                    || alpha[y * w + x_hi] < thresh
                    || alpha[y_lo * w + x] < thresh
                    || alpha[y_hi * w + x] < thresh
                {
                    continue;
                }
                let d = d_in[i];
                if d > deep2 {
                    srow[x] = true;
                    continue;
                }
                if d >= 2.0 {
                    let mut is_ridge = true;
                    'nb: for ny in y_lo..=y_hi {
                        let ro = ny * w;
                        for nx in x_lo..=x_hi {
                            if d_in[ro + nx] > d {
                                is_ridge = false;
                                break 'nb;
                            }
                        }
                    }
                    if is_ridge {
                        srow[x] = true;
                    }
                }
            }
        }
    });

    // Phase A: propagate clean interior seeds along connected full-opacity cores
    // (never jumping across transparent gaps or into soft feathered gradients).
    let mut seed = vec![u32::MAX; n];
    let mut dist = vec![u16::MAX; n];
    for i in 0..n {
        if solid[i] {
            seed[i] = i as u32;
            dist[i] = 0;
        }
    }
    let stroke_cost = ((width + 512.0).ceil() as u16).saturating_mul(2).min(2048);
    dial_propagate(&mut seed, &mut dist, &core_mask, w, h, stroke_cost);

    // Phase A2: fallback for isolated ultra-thin strokes (1-2 px wide) whose entire
    // connected component has no pixel with d_in >= 2. Seed from their cleanest
    // full-opacity core pixels (minimal local alpha gradient) and propagate along
    // the stroke.
    let mut any_unseeded_full = false;
    for i in 0..n {
        let pl = plateau[i];
        if seed[i] == u32::MAX && pl >= 0.5 && alpha[i] >= 0.98 * pl {
            any_unseeded_full = true;
            break;
        }
    }
    if any_unseeded_full {
        let mut grad = vec![f32::INFINITY; n];
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                let pl = plateau[i];
                if seed[i] != u32::MAX || pl < 0.5 || alpha[i] < 0.98 * pl {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let gx = alpha[y * w + x1] - alpha[y * w + x0];
                let gy = alpha[y1 * w + x] - alpha[y0 * w + x];
                grad[i] = gx * gx + gy * gy;
            }
        }
        let mut new_seeds = Vec::new();
        for y in 0..h {
            let y0 = y.saturating_sub(1);
            let y1 = (y + 1).min(h - 1);
            for x in 0..w {
                let i = y * w + x;
                let g = grad[i];
                if !g.is_finite() {
                    continue;
                }
                let x0 = x.saturating_sub(1);
                let x1 = (x + 1).min(w - 1);
                let mut best = true;
                'nb: for ny in y0..=y1 {
                    let ro = ny * w;
                    for nx in x0..=x1 {
                        if grad[ro + nx] + 1e-4 < g {
                            best = false;
                            break 'nb;
                        }
                    }
                }
                if best {
                    new_seeds.push(i);
                }
            }
        }
        if !new_seeds.is_empty() {
            let mut dist2 = vec![u16::MAX; n];
            for &i in &new_seeds {
                seed[i] = i as u32;
                dist2[i] = 0;
            }
            dial_propagate(&mut seed, &mut dist2, &core_mask, w, h, stroke_cost);
        }
    }

    // Phase B: extend every seeded core color outward across the antialiased border.
    let mut halo_dist = vec![u16::MAX; n];
    for i in 0..n {
        if seed[i] != u32::MAX {
            halo_dist[i] = 0;
        }
    }
    let halo_cost = ((width + 1.5).ceil() as u16).saturating_mul(2).min(200);
    dial_propagate(&mut seed, &mut halo_dist, &visible_mask, w, h, halo_cost);

    let src = &layer.data;
    let mut out = vec![0.0f32; src.len()];
    par::bands_mut(&mut out, w * 4, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
            let y = y0 + dy;
            for x in 0..w {
                let i = y * w + x;
                let sp = &src[i * 4..i * 4 + 4];
                let px = &mut row[x * 4..x * 4 + 4];
                px.copy_from_slice(sp);
                let (c, a) = unpremul(sp);
                let q = seed[i];
                if a <= 0.0 || solid[i] || q == u32::MAX || q as usize == i {
                    continue;
                }
                let depth = if !core_mask[i] { halo_dist[i] as f32 * 0.5 - 1.0 } else { d_in[i].sqrt() };
                let t = 1.0 - smoothstep(width, width + 1.0, depth.max(0.0));
                if t <= 0.0 {
                    continue;
                }
                let qi = q as usize * 4;
                let (nc, _) = unpremul(&src[qi..qi + 4]);
                for k in 0..3 {
                    px[k] = (c[k] + (nc[k] - c[k]) * t) * a;
                }
            }
        }
    });
    layer.data = out;
    Ok(Value::None)
}

/// Fill transparent pixels.
pub const FILL_TRANSPARENT: OpSpec = OpSpec {
    name: "fill_transparent",
    family: F,
    kind: OpKind::Filter,
    doc: "Fills transparent pixels with color spread smoothly from their visible neighbors, making them opaque. With distance=, fills only that far from the visible pixels (an edge bleed for print or texture padding).",
    params: &[ParamSpec::length("distance", 0.0)
        .optional()
        .range(0.0, 1.0e6)
        .sweep(0.0, 30.0)
        .doc("How far to fill, in document units; everything when not given.")],
    run: fill_transparent,
};

/// Smooth fill of the premultiplied buffer's empty pixels by pull-push: average down
/// a pyramid by coverage, then fill each level's gaps from the level above.
pub(crate) fn pull_push(src: &[f32], w: usize, h: usize) -> Vec<f32> {
    if w <= 1 && h <= 1 {
        return src.to_vec();
    }
    let (rw, rh) = (w.div_ceil(2), h.div_ceil(2));
    let mut small = vec![0.0f32; rw * rh * 4];
    let inner_w = w / 2;
    let inner_h = h / 2;
    let stride = w * 4;
    par::bands_mut(&mut small, rw * 4, 16, |j0, band| {
        for (dj, row) in band.chunks_exact_mut(rw * 4).enumerate() {
            let j = j0 + dj;
            if j < inner_h {
                let r0 = &src[(2 * j) * stride..(2 * j + 1) * stride];
                let r1 = &src[(2 * j + 1) * stride..(2 * j + 2) * stride];
                for i in 0..inner_w {
                    let p = 2 * i * 4;
                    let q = p + 4;
                    let a0 = r0[p] + r0[q] + r1[p] + r1[q];
                    let a1 = r0[p + 1] + r0[q + 1] + r1[p + 1] + r1[q + 1];
                    let a2 = r0[p + 2] + r0[q + 2] + r1[p + 2] + r1[q + 2];
                    let a3 = r0[p + 3] + r0[q + 3] + r1[p + 3] + r1[q + 3];
                    let k = if a3 > 1.0 { 1.0 / a3 } else { 1.0 };
                    let d = i * 4;
                    row[d] = a0 * k;
                    row[d + 1] = a1 * k;
                    row[d + 2] = a2 * k;
                    row[d + 3] = a3 * k;
                }
                for i in inner_w..rw {
                    let mut acc = [0.0f32; 4];
                    for dx in 0..2 {
                        let x = 2 * i + dx;
                        if x < w {
                            let p = x * 4;
                            for c in 0..4 {
                                acc[c] += r0[p + c] + r1[p + c];
                            }
                        }
                    }
                    let k = if acc[3] > 1.0 { 1.0 / acc[3] } else { 1.0 };
                    for c in 0..4 {
                        row[i * 4 + c] = acc[c] * k;
                    }
                }
            } else {
                for i in 0..rw {
                    let mut acc = [0.0f32; 4];
                    for dy in 0..2 {
                        let y = 2 * j + dy;
                        if y < h {
                            for dx in 0..2 {
                                let x = 2 * i + dx;
                                if x < w {
                                    let p = (y * w + x) * 4;
                                    for c in 0..4 {
                                        acc[c] += src[p + c];
                                    }
                                }
                            }
                        }
                    }
                    let k = if acc[3] > 1.0 { 1.0 / acc[3] } else { 1.0 };
                    for c in 0..4 {
                        row[i * 4 + c] = acc[c] * k;
                    }
                }
            }
        }
    });
    let coarse = pull_push(&small, rw, rh);
    let mut out = vec![0.0f32; w * h * 4];
    let max_rx = (rw - 1) as isize;
    let max_ry = (rh - 1) as isize;
    let tx: Vec<(usize, usize, f32)> = (0..w)
        .map(|x| {
            let u = (x as f32 + 0.5) * 0.5 - 0.5;
            let i0 = u.floor();
            ((i0 as isize).clamp(0, max_rx) as usize, (i0 as isize + 1).clamp(0, max_rx) as usize, u - i0)
        })
        .collect();
    let ty: Vec<(usize, usize, f32)> = (0..h)
        .map(|y| {
            let v = (y as f32 + 0.5) * 0.5 - 0.5;
            let j0 = v.floor();
            ((j0 as isize).clamp(0, max_ry) as usize, (j0 as isize + 1).clamp(0, max_ry) as usize, v - j0)
        })
        .collect();
    let rstride = rw * 4;
    par::bands_mut(&mut out, stride, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(stride).enumerate() {
            let y = y0 + dy;
            let (r0, r1, t) = ty[y];
            let omt = 1.0 - t;
            let c0 = &coarse[r0 * rstride..(r0 + 1) * rstride];
            let c1 = &coarse[r1 * rstride..(r1 + 1) * rstride];
            let srow = &src[y * stride..(y + 1) * stride];
            for (x, &(i0, i1, s)) in tx.iter().enumerate() {
                let oms = 1.0 - s;
                let (w00, w01, w10, w11) = (oms * omt, s * omt, oms * t, s * t);
                let (p0, p1, d) = (i0 * 4, i1 * 4, x * 4);
                let ua = w00 * c0[p0 + 3] + w01 * c0[p1 + 3] + w10 * c1[p0 + 3] + w11 * c1[p1 + 3];
                let a = srow[d + 3].clamp(0.0, 1.0);
                let norm = if ua > 0.0 { (1.0 - a) / ua } else { 0.0 };
                let u0 = w00 * c0[p0] + w01 * c0[p1] + w10 * c1[p0] + w11 * c1[p1];
                let u1 = w00 * c0[p0 + 1] + w01 * c0[p1 + 1] + w10 * c1[p0 + 1] + w11 * c1[p1 + 1];
                let u2 = w00 * c0[p0 + 2] + w01 * c0[p1 + 2] + w10 * c1[p0 + 2] + w11 * c1[p1 + 2];
                row[d] = srow[d] + u0 * norm;
                row[d + 1] = srow[d + 1] + u1 * norm;
                row[d + 2] = srow[d + 2] + u2 * norm;
                row[d + 3] = if ua > 0.0 || a > 0.0 { 1.0 } else { 0.0 };
            }
        }
    });
    out
}

fn fill_transparent(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let limit = if p.is_set("distance") { Some(p.len("distance") as f32) } else { None };
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let filled = pull_push(&layer.data, w, h);
    let reach: Option<Vec<f32>> = limit.map(|lim| {
        let s = signed_distance(layer).s;
        s.iter().map(|&d| (0.5 - (d - lim)).clamp(0.0, 1.0)).collect()
    });
    par::bands_mut(&mut layer.data, w * 4, 16, |y0, band| {
        for (dy, row) in band.chunks_exact_mut(w * 4).enumerate() {
            let y = y0 + dy;
            for x in 0..w {
                let i = y * w + x;
                let k = match &reach {
                    Some(r) => r[i],
                    None => 1.0,
                };
                let px = &mut row[x * 4..x * 4 + 4];
                let a = px[3].clamp(0.0, 1.0);
                if filled[i * 4 + 3] <= 0.0 || a >= 1.0 {
                    continue;
                }
                // `filled` is already the original over an opaque background; take the
                // background back out and lay the original over it once, the background
                // limited to `k` coverage.
                let cover = k * (1.0 - a);
                let to_bg = cover / (1.0 - a);
                for c in 0..3 {
                    px[c] += (filled[i * 4 + c] - px[c]) * to_bg;
                }
                px[3] = a + cover;
            }
        }
    });
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edt_matches_brute_force() {
        let (w, h) = (23, 17);
        let mut seed = vec![false; w * h];
        for &(x, y) in &[(3usize, 4usize), (15, 2), (10, 12), (20, 16)] {
            seed[y * w + x] = true;
        }
        let (d, n) = edt(&seed, w, h);
        for y in 0..h {
            for x in 0..w {
                let mut best = f32::MAX;
                for yy in 0..h {
                    for xx in 0..w {
                        if seed[yy * w + xx] {
                            best = best.min((x as f32 - xx as f32).powi(2) + (y as f32 - yy as f32).powi(2));
                        }
                    }
                }
                assert_eq!(d[y * w + x], best, "({x},{y})");
                let q = n[y * w + x] as usize;
                let (qx, qy) = (q % w, q / w);
                assert!(seed[q]);
                assert_eq!((x as f32 - qx as f32).powi(2) + (y as f32 - qy as f32).powi(2), best);
            }
        }
    }

    #[test]
    fn coverage_distance_is_exact_for_lines() {
        // A vertical edge covering 30% of a pixel sits 0.2 past its center.
        assert!((coverage_distance(0.3, 1.0, 0.0) - 0.2).abs() < 1e-6);
        // A diagonal edge through the center covers half.
        let k = std::f32::consts::FRAC_1_SQRT_2;
        assert!(coverage_distance(0.5, k, k).abs() < 1e-6);
        // Cutting a corner of area 1/8 along the diagonal: the line is at distance
        // sqrt(2) / 4 from the center.
        assert!((coverage_distance(0.125, k, k) - 0.5 * k).abs() < 1e-5);
    }

    #[test]
    fn pull_push_fills_everything_opaque() {
        let (w, h) = (16, 9);
        let mut d = vec![0.0f32; w * h * 4];
        d[(4 * w + 5) * 4..(4 * w + 5) * 4 + 4].copy_from_slice(&[0.8, 0.2, 0.1, 1.0]);
        let o = pull_push(&d, w, h);
        for px in o.chunks_exact(4) {
            assert!((px[3] - 1.0).abs() < 1e-6);
            assert!((px[0] - 0.8).abs() < 1e-4 && (px[1] - 0.2).abs() < 1e-4);
        }
    }
}
