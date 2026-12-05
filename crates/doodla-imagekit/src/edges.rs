//! Paper edges on a picture: torn, scissor-cut, deckled, pinked and rounded.

use crate::util::{
    Bounds, alpha_bounds, alpha_of, cover, fbm, is_solid_rect, over, parse_sides, premul, rgb, seg_dist, smoothstep,
};
use doodla_core::noise::{Noise, octaves_for};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::{Layer, Result, par, rng};

/// Edge style names.
pub const STYLES: [&str; 5] = ["torn", "scissor", "deckle", "pinking", "rounded"];

/// The paper edge op.
pub const TRIM: OpSpec = OpSpec {
    name: "trim",
    family: "imagekit",
    kind: OpKind::Filter,
    doc: "Gives the picture a paper edge: torn (with the white fibrous core a tear exposes), scissor (slightly \
          irregular hand cuts), deckle (the wavy cut of vintage snapshots), pinking (zigzag shears) or rounded \
          corners. Cuts inward from the picture's edges; the layer keeps its size.",
    params: &[
        ParamSpec::choice("style", &STYLES, "torn").doc("torn, scissor, deckle, pinking or rounded."),
        ParamSpec::length("size", 0.0)
            .optional()
            .range(0.0, 1.0e5)
            .sweep(2.0, 60.0)
            .doc("Size of the edge in document units: tear depth, cut wander, tooth size or corner radius. Default scales with the picture."),
        ParamSpec::str("sides", "all").doc("Which sides: 'all', or any of 'top bottom left right' (for rounded: the corners touching them)."),
        ParamSpec::color("core", "#fbfaf6").doc("Color of the paper core a torn edge reveals."),
        ParamSpec::seed("seed"),
    ],
    run: trim_op,
};

fn trim_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let sides = parse_sides("trim", p.s("sides"))?;
    let layer = ctx.layer()?;
    let Some(b) = alpha_bounds(layer, 0.02) else { return Ok(Value::None) };
    let style = p.s("style");
    let u = b.min_side();
    let default = match style {
        "torn" => 0.05,
        "scissor" => 0.02,
        "deckle" => 0.018,
        "pinking" => 0.018,
        _ => 0.06,
    } * u;
    let size = if p.is_set("size") { p.len("size") as f32 } else { default }.max(0.5);
    let seed = p.seed("seed");
    match style {
        "torn" => torn(layer, b, size, sides, p.color("core"), seed),
        "rounded" => rounded(layer, b, size, sides),
        _ => cut(layer, b, style, size, sides, seed),
    }
    Ok(Value::None)
}

/// Distances from a pixel center to the four sides of `b`: left, top, right, bottom,
/// and the position along each side.
#[inline]
fn side_dist(b: &Bounds, px: f32, py: f32) -> ([f32; 4], [f32; 4]) {
    let (x0, y0, x1, y1) = (b.x0 as f32, b.y0 as f32, b.x1 as f32, b.y1 as f32);
    ([px - x0, py - y0, x1 - px, y1 - py], [py - y0, px - x0, py - y0, px - x0])
}

/// Multiplies the layer by a coverage computed from a signed distance per pixel.
fn apply_cover(layer: &mut Layer, f: impl Fn(f32, f32) -> f32 + Sync + Send) {
    let w = layer.width;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let py = y as f32 + 0.5;
        for x in 0..w {
            let c = cover(f(x as f32 + 0.5, py));
            if c < 1.0 {
                for v in &mut row[x * 4..x * 4 + 4] {
                    *v *= c;
                }
            }
        }
    });
}

fn rounded(layer: &mut Layer, b: Bounds, r: f32, sides: [bool; 4]) {
    let r = r.min(0.5 * b.min_side());
    // Corners: top-left, top-right, bottom-right, bottom-left; each rounds when either side does.
    let corners = [sides[0] || sides[1], sides[1] || sides[2], sides[2] || sides[3], sides[3] || sides[0]];
    let (x0, y0, x1, y1) = (b.x0 as f32, b.y0 as f32, b.x1 as f32, b.y1 as f32);
    apply_cover(layer, |px, py| {
        let (d, _) = side_dist(&b, px, py);
        let mut e = d[0].min(d[1]).min(d[2]).min(d[3]);
        let centers = [(x0 + r, y0 + r), (x1 - r, y0 + r), (x1 - r, y1 - r), (x0 + r, y1 - r)];
        for (k, &(cx, cy)) in centers.iter().enumerate() {
            if !corners[k] {
                continue;
            }
            let inx = if k == 0 || k == 3 { px < cx } else { px > cx };
            let iny = if k <= 1 { py < cy } else { py > cy };
            if inx && iny {
                e = e.min(r - (px - cx).hypot(py - cy));
            }
        }
        e
    });
}

/// One side's cut profile: how far the cut sits inside the side at a position along it.
struct Profile {
    kind: u8,
    size: f32,
    /// Pinking tooth period and inverse Euclidean slope factor for crisp antialiasing.
    step: f32,
    inv_slope: f32,
    /// Scissor: segment boundaries and the inset at each segment's two ends.
    segs: Vec<(f32, f32, f32)>,
    /// Deckle: tooth boundaries and heights.
    teeth: Vec<(f32, f32)>,
}

impl Profile {
    fn new(kind: &str, len: f32, size: f32, seed: u64, side: u64, ref_len: f32) -> Self {
        let mut r = rng::rng(seed, 0xed6e + side);
        let mut segs = Vec::new();
        let mut teeth = Vec::new();
        let mut step = 1.0f32;
        let mut inv_slope = 1.0f32;
        let k = match kind {
            "scissor" => {
                let mut s = 0.0f32;
                let mut prev_b = size * (0.2 + 0.65 * r.f32());
                while s < len {
                    let l = ref_len * (0.18 + 0.24 * r.f32());
                    // Slight jump where the blades re-open, then a slightly tilted straight stroke.
                    let a = (prev_b + size * (r.f32() - 0.5) * 0.45).clamp(0.1 * size, 1.0 * size);
                    let b = size * (0.15 + 0.85 * r.f32());
                    segs.push((s, a, b));
                    prev_b = b;
                    s += l;
                }
                segs.push((s, prev_b, prev_b));
                0
            }
            "deckle" => {
                let period = 2.6 * size;
                let n = (len / period).round().max(1.0) as usize;
                let mut widths: Vec<f32> = (0..n).map(|_| 0.75 + 0.5 * r.f32()).collect();
                let total: f32 = widths.iter().sum();
                widths.iter_mut().for_each(|w| *w *= len / total);
                let mut s = 0.0;
                for wv in widths {
                    teeth.push((s, 0.65 + 0.35 * r.f32()));
                    s += wv;
                }
                teeth.push((len, 0.0));
                1
            }
            _ => {
                let period = 2.0 * size;
                let n = (len / period).round().max(1.0);
                step = len / n;
                let slope = 2.0 * size / step.max(1e-3);
                inv_slope = 1.0 / (1.0 + slope * slope).sqrt();
                2
            }
        };
        Self { kind: k, size, step, inv_slope, segs, teeth }
    }

    /// Signed distance (pixels, positive inside) from a pixel at distance `d` from the
    /// side and position `s` along the side.
    #[inline]
    fn signed_dist(&self, d: f32, s: f32) -> f32 {
        match self.kind {
            0 => {
                let i = self.segs.partition_point(|&(s0, _, _)| s0 <= s).clamp(1, self.segs.len() - 1) - 1;
                let at = |j: usize, s: f32| {
                    let (s0, a, b) = self.segs[j];
                    let s1 = self.segs[j + 1].0;
                    let t = ((s - s0) / (s1 - s0).max(1e-3)).clamp(-0.2, 1.2);
                    a + (b - a) * t
                };
                let mut v = at(i, s);
                // Where two cuts meet, the blades overlap a little and leave a small notch.
                let ov = 0.8 * self.size;
                if i + 2 < self.segs.len() && self.segs[i + 1].0 - s < ov {
                    v = v.max(at(i + 1, s));
                }
                if i > 0 && s - self.segs[i].0 < ov {
                    v = v.max(at(i - 1, s));
                }
                d - v
            }
            1 => {
                let i = self.teeth.partition_point(|&(s0, _)| s0 <= s).clamp(1, self.teeth.len() - 1) - 1;
                let (s0, hgt) = self.teeth[i];
                let s1 = self.teeth[i + 1].0;
                let ph = ((s - s0) / (s1 - s0).max(1e-3)).clamp(0.0, 1.0);
                // Rounded scallops with sharp valleys.
                let bump = (std::f32::consts::PI * ph).sin().max(0.0).powf(0.55);
                d - self.size * (1.0 - hgt * bump)
            }
            _ => {
                // Start and end at a valley (ph = 0 -> inset = size), so meeting edges
                // slice every cut corner cleanly at 45 degrees with no square tip.
                let ph = (s / self.step).rem_euclid(1.0);
                let inset = self.size * (2.0 * ph - 1.0).abs();
                (d - inset) * self.inv_slope
            }
        }
    }
}

fn cut(layer: &mut Layer, b: Bounds, style: &str, size: f32, sides: [bool; 4], seed: u64) {
    let (bw, bh) = (b.w() as f32, b.h() as f32);
    let ref_len = bw.max(bh);
    let lens = [bh, bw, bh, bw];
    let profiles: Vec<Option<Profile>> =
        (0..4).map(|k| sides[k].then(|| Profile::new(style, lens[k], size, seed, k as u64, ref_len))).collect();
    // For hand-cut scissors, snip off each corner where two cut sides meet so corners
    // do not stay mechanically square.
    let corner_pairs = [(0usize, 1usize), (1, 2), (2, 3), (3, 0)];
    type CornerCut = (usize, usize, f32, f32, f32);
    let corner_cuts: [Option<CornerCut>; 4] = if style == "scissor" {
        let mut r = rng::rng(seed, 0xc0_4e);
        std::array::from_fn(|k| {
            let (a, c) = corner_pairs[k];
            if sides[a] && sides[c] {
                let ang = std::f32::consts::FRAC_PI_4 + (r.f32() - 0.5) * 0.5;
                let depth = size * (1.05 + 0.9 * r.f32());
                Some((a, c, ang.cos(), ang.sin(), depth))
            } else {
                None
            }
        })
    } else {
        [None; 4]
    };
    apply_cover(layer, |px, py| {
        let (d, s) = side_dist(&b, px, py);
        let mut e = f32::MAX;
        for k in 0..4 {
            let sd = match &profiles[k] {
                Some(pr) => pr.signed_dist(d[k], s[k]),
                None => d[k],
            };
            e = e.min(sd);
        }
        for cc in &corner_cuts {
            if let Some((a, c, ca, sa, depth)) = *cc {
                e = e.min(d[a] * ca + d[c] * sa - depth);
            }
        }
        e
    });
}

fn torn(layer: &mut Layer, b: Bounds, depth: f32, sides: [bool; 4], core: doodla_core::Color, seed: u64) {
    let (w, h) = (layer.width, layer.height);
    let all = sides == [true; 4];
    let solid_rect = all && is_solid_rect(layer, b, 0.5);
    // Distance into the paper: exact analytic box distance for solid rectangles or partial
    // sides, and exact Euclidean inside-distance for arbitrary alpha cutouts.
    let dist_field: Option<Vec<f32>> =
        if all && !solid_rect { Some(inside_distance(&alpha_of(layer), w, h)) } else { None };
    let band = 1.9 * depth;
    let n_meander = Noise::new(rng::hash1(seed, 1));
    let n_core = Noise::new(rng::hash1(seed, 2));
    let n_jag = Noise::new(rng::hash1(seed, 3));
    let n_jag2 = Noise::new(rng::hash1(seed, 4));
    let n_fiber = Noise::new(rng::hash1(seed, 5));
    let c_meander = 2.6 * depth;
    let c_core = 1.6 * depth;
    let c_jag = 0.14 * depth;
    let c_fiber = 0.05 * depth;
    let o_meander = octaves_for(c_meander as f64, 5.0);
    let o_core = octaves_for(c_core as f64, 3.0);
    let o_jag = octaves_for(c_jag as f64, 3.0);
    let o_fiber = octaves_for(c_fiber as f64, 2.0);
    let inv_meander = 1.0 / c_meander as f64;
    let inv_core = 1.0 / c_core as f64;
    let inv_jag = 1.0 / c_jag as f64;
    let inv_jag2 = inv_jag / 0.7;
    let inv_fiber = 1.0 / c_fiber as f64;

    let core_rgb = rgb(core);
    let dist_ref = dist_field.as_deref();
    let base_at = |x: usize, y: usize| -> f32 {
        if let Some(df) = dist_ref {
            df[y * w + x]
        } else {
            let (dd, _) = side_dist(&b, x as f32 + 0.5, y as f32 + 0.5);
            if all {
                dd[0].min(dd[1]).min(dd[2]).min(dd[3])
            } else {
                let mut m = f32::MAX;
                for k in 0..4 {
                    if sides[k] {
                        m = m.min(dd[k]);
                    }
                }
                m
            }
        }
    };

    // Interior rectangle guaranteed to be deeper than `band` when using analytic box distance.
    let band_i = (band.ceil() as usize) + 2;
    let skip_box = if dist_ref.is_none() {
        let ix0 = if sides[0] { b.x0.saturating_add(band_i) } else { 0 };
        let iy0 = if sides[1] { b.y0.saturating_add(band_i) } else { 0 };
        let ix1 = if sides[2] { b.x1.saturating_sub(band_i) } else { w };
        let iy1 = if sides[3] { b.y1.saturating_sub(band_i) } else { h };
        (iy0 < iy1 && ix0 < ix1).then_some((ix0, iy0, ix1, iy1))
    } else {
        None
    };

    // Pass 1: evaluate paper & image edges only in the tear band. Zero-initialized so
    // untouched interior pages are never faulted; active entries use non-zero `pe`.
    let mut edges = vec![[0.0f32; 2]; w * h];
    let src = &layer.data;
    par::rows_mut(&mut edges, w, |y, row| {
        let py = y as f64 + 0.5;
        let my = py * inv_meander;
        let cy = py * inv_core;
        let jy = py * inv_jag;
        let j2y = py * inv_jag2;
        let eval_span = |row: &mut [[f32; 2]], x0: usize, x1: usize| {
            let cut_lo = -0.11 * depth - 0.5;
            let keep_hi = 0.85 * depth + 1.2;
            let lip_hi = 0.15 * depth + 1.0;
            for x in x0..x1 {
                let d = base_at(x, y);
                if d > band || d < -2.0 {
                    continue;
                }
                if src[(y * w + x) * 4 + 3] <= 0.0 {
                    // Nothing here to tear (a gap between shapes along a torn side): mark
                    // it torn off so no fibers start in empty space.
                    row[x] = [-1.0, -1.0];
                    continue;
                }
                let px = x as f64 + 0.5;
                let m = fbm(&n_meander, px * inv_meander, my, o_meander);
                let t = depth * (0.5 + 0.8 * m).clamp(0.06, 1.15);
                let dt = d - t;
                // |j1| <= 0.1 * depth, cw in [0.1, 0.7] * depth, |j2| <= 0.09 * depth.
                if dt <= cut_lo {
                    // Guaranteed pe <= -0.5 (completely torn off).
                    row[x] = [-1.0, -1.0];
                    continue;
                }
                if dt >= keep_hi {
                    // Guaranteed rim == 1, ic == 1, lip == 0 (pixel completely unchanged).
                    continue;
                }
                let j1 = 0.1 * depth * fbm(&n_jag, px * inv_jag, jy, o_jag);
                let mut pe = dt - j1;
                if pe == 0.0 {
                    pe = 1e-12;
                }
                if pe <= -0.5 {
                    row[x] = [pe, pe];
                    continue;
                }
                let cm = 0.5 + 0.5 * fbm(&n_core, px * inv_core, cy, o_core);
                let cw = depth * (0.1 + 0.6 * cm * cm);
                let ie_base = dt - cw;
                if pe >= 0.16 * depth + 0.5 && ie_base >= lip_hi {
                    // Guaranteed unchanged interior pixel.
                    continue;
                }
                let j2 = 0.09 * depth * fbm(&n_jag2, px * inv_jag2, j2y, o_jag);
                row[x] = [pe, ie_base - j2];
            }
        };
        if let Some((ix0, iy0, ix1, iy1)) = skip_box {
            if y >= iy0 && y < iy1 {
                eval_span(row, 0, ix0);
                eval_span(row, ix1, w);
                return;
            }
        }
        eval_span(row, 0, w);
    });

    // Pass 2: composite in place (zero layer clone!) and skip pixels outside the tear band.
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let py = y as f64 + 0.5;
        let fy = py * inv_fiber;
        let erow = &edges[y * w..(y + 1) * w];
        let comp_span = |row: &mut [f32], x0: usize, x1: usize| {
            for x in x0..x1 {
                let [pe, ie] = erow[x];
                if pe == 0.0 {
                    continue;
                }
                let s = &mut row[x * 4..x * 4 + 4];
                let a0 = s[3];
                if a0 <= 0.0 {
                    continue;
                }
                if pe <= -0.5 {
                    s.copy_from_slice(&[0.0; 4]);
                    continue;
                }
                let rim = smoothstep(0.0, 0.16 * depth, pe);
                let ic = cover(ie);
                let lip = (1.0 - (ie / (0.05 * depth + 0.6)).abs()).clamp(0.0, 1.0);
                if rim >= 1.0 && ic >= 1.0 {
                    if lip > 0.0 {
                        let dark = 1.0 - 0.22 * lip;
                        s[0] *= dark;
                        s[1] *= dark;
                        s[2] *= dark;
                    }
                    continue;
                }
                let px = x as f64 + 0.5;
                let fib = 0.5 + 0.5 * fbm(&n_fiber, px * inv_fiber, fy, o_fiber);
                // The outermost sliver of paper is thin and fibrous, so partly see-through.
                let pc = cover(pe) * (0.45 + 0.55 * rim.max(fib * 0.8));
                let shade = 0.93 + 0.07 * fib - 0.06 * smoothstep(0.2 * depth, 0.0, ie.max(0.0)) * (1.0 - ic);
                let core_c = [core_rgb[0] * shade, core_rgb[1] * shade, core_rgb[2] * shade];
                let mut out = [0.0f32; 4];
                let core_a = (pc - ic).max(0.0) * a0;
                over(&mut out, premul(core_c, core_a));
                let k = ic.min(pc);
                let dark = 1.0 - 0.22 * lip;
                let img = [s[0] * k * dark, s[1] * k * dark, s[2] * k * dark, s[3] * k];
                let ka = 1.0 - img[3];
                for c in 0..4 {
                    out[c] = img[c] + out[c] * ka;
                }
                s.copy_from_slice(&out);
            }
        };
        if let Some((ix0, iy0, ix1, iy1)) = skip_box {
            if y >= iy0 && y < iy1 {
                comp_span(row, 0, ix0);
                comp_span(row, ix1, w);
                return;
            }
        }
        comp_span(row, 0, w);
    });

    // Loose fibers standing out past the paper edge.
    fibers(layer, &edges, &base_at, skip_box, depth, core_rgb, seed);
}

/// Draws short loose fibers out from the torn paper edge.
fn fibers(
    layer: &mut Layer,
    edges: &[[f32; 2]],
    base_at: &(impl Fn(usize, usize) -> f32 + Sync),
    skip_box: Option<(usize, usize, usize, usize)>,
    depth: f32,
    core: [f32; 3],
    seed: u64,
) {
    let (w, h) = (layer.width, layer.height);
    if w < 3 || h < 3 {
        return;
    }
    let spacing = (0.07 * depth).max(1.2);
    let prob = (1.0 / spacing).min(1.0);
    let width = 0.022 * depth;
    let (draw_w, alpha_k) = if width < 0.7 { (0.7, width / 0.7) } else { (width, 1.0) };
    // Discover fiber seeds in parallel per row, then flatten in row order for determinism.
    type FiberSeed = (f32, f32, f32, f32, u64);
    let row_seeds: Vec<Vec<FiberSeed>> = par::map(h - 2, |j| {
        let y = j + 1;
        let mut s = Vec::new();
        let edge_val = |idx: usize| -> f32 {
            let v = edges[idx][0];
            if v == 0.0 { 1e6 } else { v }
        };
        let mut scan_span = |x0: usize, x1: usize| {
            for x in x0..x1 {
                let i = y * w + x;
                let pe = edges[i][0];
                if pe == 0.0 || pe.abs() > 0.5 || base_at(x, y) < -1.0 {
                    continue;
                }
                let hsh = rng::hash2(seed ^ 0xf1be, x as i64, y as i64);
                if rng::unit_f32(hsh) >= prob {
                    continue;
                }
                let gx = edge_val(i + 1) - edge_val(i - 1);
                let gy = edge_val(i + w) - edge_val(i - w);
                let gl = gx.hypot(gy);
                if !(gl > 1e-4) || gl > 1e5 {
                    continue;
                }
                s.push((x as f32 + 0.5, y as f32 + 0.5, -gx / gl, -gy / gl, hsh));
            }
        };
        if let Some((ix0, iy0, ix1, iy1)) = skip_box {
            if y >= iy0 && y < iy1 {
                scan_span(1, ix0.min(w - 1));
                scan_span(ix1.max(1), w - 1);
                return s;
            }
        }
        scan_span(1, w - 1);
        s
    });
    for (x, y, nx, ny, hsh) in row_seeds.into_iter().flatten() {
        let mut r = rng::rng(hsh, 7);
        let len = depth * (0.06 + 0.32 * r.f32().powi(2));
        let ang = ny.atan2(nx) + (r.f32() - 0.5) * 1.7;
        let bend = (r.f32() - 0.5) * 1.2;
        let a = alpha_k * (0.35 + 0.5 * r.f32());
        // Start a little inside the paper so the fiber grows out of it.
        let start = [x - nx * 0.15 * depth * r.f32(), y - ny * 0.15 * depth * r.f32()];
        let mut pts = [[0.0f32; 2]; 4];
        for (k, pt) in pts.iter_mut().enumerate() {
            let t = k as f32 / 3.0;
            let an = ang + bend * t;
            *pt = [start[0] + an.cos() * len * t, start[1] + an.sin() * len * t];
        }
        let pad = draw_w + 1.0;
        let x0 = pts.iter().map(|p| p[0]).fold(f32::MAX, f32::min) - pad;
        let y0 = pts.iter().map(|p| p[1]).fold(f32::MAX, f32::min) - pad;
        let x1 = pts.iter().map(|p| p[0]).fold(f32::MIN, f32::max) + pad;
        let y1 = pts.iter().map(|p| p[1]).fold(f32::MIN, f32::max) + pad;
        let (xa, ya) = (x0.max(0.0) as usize, y0.max(0.0) as usize);
        let (xb, yb) = ((x1.ceil() as usize).min(w), (y1.ceil() as usize).min(h));
        for py in ya..yb {
            for px in xa..xb {
                let (qx, qy) = (px as f32 + 0.5, py as f32 + 0.5);
                let mut d = f32::MAX;
                let mut tt = 0.0;
                for k in 0..3 {
                    let (dd, t) = seg_dist(qx, qy, pts[k][0], pts[k][1], pts[k + 1][0], pts[k + 1][1]);
                    if dd < d {
                        d = dd;
                        tt = (k as f32 + t) / 3.0;
                    }
                }
                let c = cover(0.5 * draw_w - d) * a * (1.0 - 0.6 * tt);
                if c > 0.0 {
                    let i = (py * w + px) * 4;
                    over(&mut layer.data[i..i + 4], premul(core, c));
                }
            }
        }
    }
}

/// Distance in pixels from each pixel to the 0.5 contour of `alpha`, measured only
/// inside (outside pixels get a value at or below zero), with everything beyond the
/// grid outside so a fully opaque layer measures distance to its own edges. Pixels on
/// a soft edge use their alpha for sub-pixel placement.
fn inside_distance(alpha: &[f32], w: usize, h: usize) -> Vec<f32> {
    let (pw, ph) = (w + 2, h + 2);
    let to_out = doodla_core::distance::edt_sq(pw, ph, |x, y| {
        x == 0 || y == 0 || x == pw - 1 || y == ph - 1 || alpha[(y - 1) * w + (x - 1)] < 0.5
    });
    let mut d = vec![0.0f32; w * h];
    par::rows_mut(&mut d, w, |y, row| {
        for (x, out) in row.iter_mut().enumerate() {
            let a = alpha[y * w + x];
            let mut v = if a < 0.5 { a - 0.5 } else { to_out[(y + 1) * pw + x + 1].sqrt() - 0.5 };
            if a > 0.0 && a < 1.0 && v <= 1.0 {
                v = a - 0.5;
            }
            *out = v;
        }
    });
    d
}
