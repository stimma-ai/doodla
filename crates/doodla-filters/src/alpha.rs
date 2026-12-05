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
    // Columns: distance down each column to the nearest seed in it.
    let cols = par::map(w, |x| {
        let f: Vec<f32> = (0..h).map(|y| if seed[y * w + x] { 0.0 } else { INF }).collect();
        let mut d = vec![0.0f32; h];
        let mut a = vec![0u32; h];
        dt1(&f, &mut d, &mut a, &mut Vec::new(), &mut Vec::new());
        (d, a)
    });
    let mut dist = vec![0.0f32; w * h];
    let mut near = vec![0u32; w * h];
    let pair: Vec<(&mut [f32], &mut [u32])> = dist.chunks_mut(w).zip(near.chunks_mut(w)).collect();
    let mut pair = pair;
    par::chunks_mut(&mut pair, 1, |y, item| {
        let (drow, nrow) = &mut item[0];
        let f: Vec<f32> = (0..w).map(|x| cols[x].0[y]).collect();
        let mut a = vec![0u32; w];
        dt1(&f, drow, &mut a, &mut Vec::new(), &mut Vec::new());
        for x in 0..w {
            let qx = a[x];
            nrow[x] = if qx == u32::MAX || drow[x] >= INF {
                u32::MAX
            } else {
                let qy = cols[qx as usize].1[y];
                qy * w as u32 + qx
            };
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
/// returns, for every pixel, the nearest inside pixel.
fn signed_distance(l: &Layer) -> (Vec<f32>, Vec<u32>) {
    let (w, h) = (l.width, l.height);
    let alpha: Vec<f32> = l.data.chunks_exact(4).map(|p| p[3].clamp(0.0, 1.0)).collect();
    // The alpha of solid areas nearby (largest in a 5 x 5 window), so a shape drawn at
    // 80% opacity has its edge at 40%.
    let plateau = crate::morph::max_filter1(&alpha, w, h, 2);
    let cov: Vec<f32> =
        alpha.iter().zip(&plateau).map(|(&a, &p)| if p > 0.0 { (a / p).min(1.0) } else { 0.0 }).collect();
    let inside: Vec<bool> = cov.iter().map(|&c| c >= 0.5).collect();
    let (_, near_in) = edt(&inside, w, h);
    let at = |x: isize, y: isize| cov[y.clamp(0, h as isize - 1) as usize * w + x.clamp(0, w as isize - 1) as usize];
    // Edge pixels: partly covered, or with a 4-neighbor on the other side.
    let mut edge = vec![false; w * h];
    // Edge point (x, y) and outward normal per edge pixel.
    let mut pts = vec![[0.0f32; 4]; w * h];
    let pair: Vec<(&mut [bool], &mut [[f32; 4]])> = edge.chunks_mut(w).zip(pts.chunks_mut(w)).collect();
    let mut pair = pair;
    par::chunks_mut(&mut pair, 1, |y, item| {
        let (erow, prow) = &mut item[0];
        let yi = y as isize;
        for x in 0..w {
            let xi = x as isize;
            let c = at(xi, yi);
            if c <= 0.0 || c >= 1.0 {
                // A pixel-aligned step: the edge is the border shared with a neighbor
                // that is fully on the other side.
                let target = if c >= 1.0 { 0.0 } else { 1.0 };
                let mut n = (0.0f32, 0.0f32);
                for (dx, dy) in [(-1isize, 0isize), (1, 0), (0, -1), (0, 1)] {
                    if at(xi + dx, yi + dy) == target
                        && xi + dx >= 0
                        && yi + dy >= 0
                        && ((xi + dx) as usize) < w
                        && ((yi + dy) as usize) < h
                    {
                        n.0 += dx as f32;
                        n.1 += dy as f32;
                    }
                }
                let len = n.0.hypot(n.1);
                if len == 0.0 {
                    continue;
                }
                // Outward normal: toward empty neighbors from a full pixel, away from
                // full neighbors for an empty one.
                let (nx, ny) = if c >= 1.0 { (n.0 / len, n.1 / len) } else { (-n.0 / len, -n.1 / len) };
                let f = if c >= 1.0 { -0.5 } else { 0.5 };
                erow[x] = true;
                prow[x] = [x as f32 + 0.5 - f * nx, y as f32 + 0.5 - f * ny, nx, ny];
                continue;
            }
            // A partly covered pixel holds an edge only when the 0.5 crossing passes
            // next to it; the inside of a translucent shape does not.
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
            // Outward normal points down the alpha slope.
            let (nx, ny) = (-gx / g, -gy / g);
            let f = coverage_distance(c, nx, ny);
            erow[x] = true;
            prow[x] = [x as f32 + 0.5 - f * nx, y as f32 + 0.5 - f * ny, nx, ny];
        }
    });
    let (_, near_edge) = edt(&edge, w, h);
    let mut s = vec![0.0f32; w * h];
    par::rows_mut(&mut s, w, |y, row| {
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
    });
    (s, near_in)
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
    let (s, near) = signed_distance(layer);
    let src = layer.data.clone();
    let alpha: Vec<f32> = src.chunks_exact(4).map(|p| p[3].clamp(0.0, 1.0)).collect();
    let plateau = crate::morph::max_filter1(&alpha, layer.width, layer.height, 2);
    let w = layer.width;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let cov = (0.5 - (s[i] - dist)).clamp(0.0, 1.0);
            let px = &mut row[x * 4..x * 4 + 4];
            let (own, oa) = unpremul(&src[i * 4..i * 4 + 4]);
            if near[i] == u32::MAX {
                continue;
            }
            let q = near[i] as usize;
            let (nc, _) = unpremul(&src[q * 4..q * 4 + 4]);
            let full = plateau[q];
            let c = if oa >= 0.5 * full { own } else { nc };
            let na = (cov * full).max(oa);
            px[0] = c[0] * na;
            px[1] = c[1] * na;
            px[2] = c[2] * na;
            px[3] = na;
        }
    });
    Ok(Value::None)
}

fn shrink(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let dist = p.len("distance") as f32;
    let layer = ctx.layer()?;
    if dist <= 0.0 {
        return Ok(Value::None);
    }
    let (s, _) = signed_distance(layer);
    let w = layer.width;
    let alpha: Vec<f32> = layer.data.chunks_exact(4).map(|p| p[3].clamp(0.0, 1.0)).collect();
    let plateau = crate::morph::max_filter1(&alpha, w, layer.height, 2);
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let cov = (0.5 - (s[y * w + x] + dist)).clamp(0.0, 1.0);
            let px = &mut row[x * 4..x * 4 + 4];
            let (c, oa) = unpremul(px);
            // Partly transparent interiors keep their own alpha, only edges move.
            let na = oa.min(cov * plateau[y * w + x]);
            px[0] = c[0] * na;
            px[1] = c[1] * na;
            px[2] = c[2] * na;
            px[3] = na;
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
                    let ur = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_sub_ps(r, vbg), inv_k, vbg)));
                    let ug = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_sub_ps(g, vbg), inv_k, vbg)));
                    let ub = _mm256_min_ps(one, _mm256_max_ps(zero, _mm256_fmadd_ps(_mm256_sub_ps(b, vbg), inv_k, vbg)));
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

fn defringe(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let width = p.len("width") as f32;
    let matte = if p.is_set("matte") { Some(p.color("matte")) } else { None };
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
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
    // Distance into the shape from its outside.
    let outside: Vec<bool> = layer.data.chunks_exact(4).map(|p| p[3] < 0.5).collect();
    let (d_in, _) = edt(&outside, w, h);
    // Clean color comes from solid pixels deeper than the fringe.
    let solid: Vec<bool> =
        layer.data.chunks_exact(4).zip(&d_in).map(|(p, &d)| p[3] >= 0.98 && d.sqrt() > width + 0.5).collect();
    let (d_solid, near) = edt(&solid, w, h);
    let src = layer.data.clone();
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let px = &mut row[x * 4..x * 4 + 4];
            let (c, a) = unpremul(px);
            // Only the fringe of a solid area: soft shapes far from one are left alone.
            if a <= 0.0 || near[i] == u32::MAX || solid[i] || d_solid[i].sqrt() > 2.0 * width + 1.5 {
                continue;
            }
            let depth = d_in[i].sqrt();
            let t = 1.0 - smoothstep(width - 0.5, width + 0.5, depth);
            let n = near[i] as usize * 4;
            let (nc, _) = unpremul(&src[n..n + 4]);
            for k in 0..3 {
                px[k] = (c[k] + (nc[k] - c[k]) * t) * a;
            }
        }
    });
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
    par::rows_mut(&mut small, rw * 4, |j, row| {
        for i in 0..rw {
            let mut acc = [0.0f32; 4];
            for (dy, dx) in [(0, 0), (0, 1), (1, 0), (1, 1)] {
                let (x, y) = (2 * i + dx, 2 * j + dy);
                if x < w && y < h {
                    let k = (y * w + x) * 4;
                    for c in 0..4 {
                        acc[c] += src[k + c];
                    }
                }
            }
            // Coverage saturates at one, color keeps its average over what is covered.
            let a = acc[3];
            let k = if a > 1.0 { 1.0 / a } else { 1.0 };
            for c in 0..4 {
                row[i * 4 + c] = acc[c] * k;
            }
        }
    });
    let coarse = pull_push(&small, rw, rh);
    let mut out = vec![0.0f32; w * h * 4];
    par::rows_mut(&mut out, w * 4, |y, row| {
        for x in 0..w {
            let up =
                crate::util::sample4(&coarse, rw, rh, (x as f32 + 0.5) * 0.5, (y as f32 + 0.5) * 0.5, Edge::Extend);
            let k = (y * w + x) * 4;
            let a = src[k + 3].clamp(0.0, 1.0);
            // The coarse level is normalized to full coverage where it has any.
            let ua = up[3];
            let norm = if ua > 0.0 { 1.0 / ua } else { 0.0 };
            for c in 0..3 {
                row[x * 4 + c] = src[k + c] + (1.0 - a) * up[c] * norm;
            }
            row[x * 4 + 3] = if ua > 0.0 || a > 0.0 { 1.0 } else { 0.0 };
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
        let (s, _) = signed_distance(layer);
        s.iter().map(|&d| (0.5 - (d - lim)).clamp(0.0, 1.0)).collect()
    });
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let k = match &reach {
                Some(r) => r[i],
                None => 1.0,
            };
            let px = &mut row[x * 4..x * 4 + 4];
            let a = px[3].clamp(0.0, 1.0);
            let fa = filled[i * 4 + 3];
            if fa <= 0.0 {
                continue;
            }
            // Original over the fill, the fill limited to `k` coverage.
            let cover = k * (1.0 - a);
            for c in 0..3 {
                px[c] += filled[i * 4 + c] / fa * cover;
            }
            px[3] = a + cover;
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
