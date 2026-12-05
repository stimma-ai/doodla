//! Exact Euclidean distance fields from a layer's alpha, a field, or polylines.
//!
//! The raster transform is the separable lower-envelope algorithm (Felzenszwalb and
//! Huttenlocher), extended to remember which site is nearest. Distances to polylines
//! are then measured exactly to the nearest site's segment, and distances to an
//! antialiased edge are corrected by the coverage of the nearest site.

use crate::util::{Line, field_value, parse_lines};
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Field, Layer, Result};

/// Distance field.
pub const DISTANCE: OpSpec = OpSpec {
    name: "distance",
    family: "fields",
    kind: OpKind::Field,
    doc: "Exact distance field in document units: how far each point is from a shape. The shape is a Layer (its alpha), a Field (above threshold), or polylines. Signed makes it negative inside. The basis of outlines, glows, offsets and bevels.",
    params: &[
        ParamSpec::new("source", ParamKind::Any, DefaultValue::Required)
            .doc("A Layer, a Field, an (n, 2) polyline, or a list of polylines."),
        ParamSpec::bool("signed", false)
            .doc("Negative inside the shape, positive outside. Polylines need closed=True."),
        ParamSpec::bool("closed", false)
            .optional()
            .doc("Treat polylines as closed shapes (default: closed when the first and last points meet)."),
        ParamSpec::float("threshold", 0.5).range(0.0, 1.0).doc("For a Field source, values above this are inside."),
    ],
    run: distance_op,
};

const INF: f32 = 1e20;
const STRIP: usize = 64;

struct Strip {
    sw: usize,
    g: Vec<f32>,
    r: Vec<u32>,
}

struct EnvScratch {
    f: Vec<f32>,
    d: Vec<f32>,
    q: Vec<u32>,
    v: Vec<(u32, f32, f32)>,
    z: Vec<f32>,
}

impl EnvScratch {
    fn new(w: usize) -> Self {
        Self {
            f: vec![0.0; w],
            d: vec![0.0; w],
            q: vec![0; w],
            v: Vec::with_capacity(w),
            z: Vec::with_capacity(w + 1),
        }
    }
}

/// The 1D lower envelope of parabolas `f(q) + (x - q)^2` for one row, with the argmin.
fn envelope(f: &[f32], out_d: &mut [f32], out_q: &mut [u32], v: &mut Vec<(u32, f32, f32)>, z: &mut Vec<f32>) {
    let n = f.len();
    v.clear();
    z.clear();
    for (q, &fv) in f.iter().enumerate() {
        if fv >= INF {
            continue;
        }
        let qf = q as f32;
        let fq = fv + qf * qf;
        loop {
            match v.last() {
                None => {
                    v.push((q as u32, fq, fv));
                    z.push(f32::NEG_INFINITY);
                    break;
                }
                Some(&(p, fp, _)) => {
                    let s = (fq - fp) / (2.0 * (qf - p as f32));
                    if s <= *z.last().unwrap_or(&f32::NEG_INFINITY) {
                        v.pop();
                        z.pop();
                    } else {
                        v.push((q as u32, fq, fv));
                        z.push(s);
                        break;
                    }
                }
            }
        }
    }
    if v.is_empty() {
        out_d.fill(INF);
        out_q.fill(u32::MAX);
        return;
    }
    let len = v.len();
    let mut k = 0usize;
    for x in 0..n {
        let xf = x as f32;
        while k + 1 < len && z[k + 1] < xf {
            k += 1;
        }
        let (q, _, fv) = v[k];
        let dx = xf - q as f32;
        out_d[x] = dx * dx + fv;
        out_q[x] = q;
    }
}

/// Column pass over 64-column strips so every read and write is contiguous in L1 cache.
fn column_strips(site: &[bool], w: usize, h: usize) -> Vec<Strip> {
    let n_strips = w.div_ceil(STRIP);
    doodla_core::par::map(n_strips, |s| {
        let x0 = s * STRIP;
        let sw = (w - x0).min(STRIP);
        let mut g = vec![INF; sw * h];
        let mut r = vec![u32::MAX; sw * h];
        let mut last = [-1i32; STRIP];
        for y in 0..h {
            let src = &site[y * w + x0..y * w + x0 + sw];
            let grow = &mut g[y * sw..y * sw + sw];
            let rrow = &mut r[y * sw..y * sw + sw];
            let yi = y as i32;
            for dx in 0..sw {
                if src[dx] {
                    last[dx] = yi;
                    grow[dx] = 0.0;
                    rrow[dx] = y as u32;
                } else if last[dx] >= 0 {
                    let dy = (yi - last[dx]) as f32;
                    grow[dx] = dy * dy;
                    rrow[dx] = last[dx] as u32;
                }
            }
        }
        let mut next = [i32::MAX; STRIP];
        for y in (0..h).rev() {
            let src = &site[y * w + x0..y * w + x0 + sw];
            let grow = &mut g[y * sw..y * sw + sw];
            let rrow = &mut r[y * sw..y * sw + sw];
            let yi = y as i32;
            for dx in 0..sw {
                if src[dx] {
                    next[dx] = yi;
                } else if next[dx] != i32::MAX {
                    let dy = (next[dx] - yi) as f32;
                    let d = dy * dy;
                    if d < grow[dx] {
                        grow[dx] = d;
                        rrow[dx] = next[dx] as u32;
                    }
                }
            }
        }
        Strip { sw, g, r }
    })
}

#[inline]
fn gather_row(strips: &[Strip], y: usize, out: &mut [f32]) {
    let mut x = 0;
    for st in strips {
        let sw = st.sw;
        out[x..x + sw].copy_from_slice(&st.g[y * sw..y * sw + sw]);
        x += sw;
    }
}

#[inline]
fn strip_site_idx(strips: &[Strip], y: usize, qx: u32, w: usize) -> u32 {
    let s = (qx as usize) / STRIP;
    let dx = (qx as usize) % STRIP;
    let st = &strips[s];
    st.r[y * st.sw + dx] * w as u32 + qx
}

/// Squared distance (pixels) to the nearest site, without site indices.
pub(crate) fn edt_dist(site: &[bool], w: usize, h: usize) -> Vec<f32> {
    let strips = column_strips(site, w, h);
    let mut d2 = vec![0.0f32; w * h];
    doodla_core::par::rows_mut_init(
        &mut d2,
        w,
        || EnvScratch::new(w),
        |sc, y, row| {
            gather_row(&strips, y, &mut sc.f);
            envelope(&sc.f, row, &mut sc.q, &mut sc.v, &mut sc.z);
        },
    );
    d2
}

/// Nearest site index for every pixel, without squared distances.
fn edt_nearest(site: &[bool], w: usize, h: usize) -> Vec<u32> {
    let strips = column_strips(site, w, h);
    let mut idx = vec![u32::MAX; w * h];
    doodla_core::par::rows_mut_init(
        &mut idx,
        w,
        || EnvScratch::new(w),
        |sc, y, row| {
            gather_row(&strips, y, &mut sc.f);
            envelope(&sc.f, &mut sc.d, &mut sc.q, &mut sc.v, &mut sc.z);
            for (o, &qx) in row.iter_mut().zip(&sc.q) {
                *o = if qx == u32::MAX { u32::MAX } else { strip_site_idx(&strips, y, qx, w) };
            }
        },
    );
    idx
}

/// Squared distance (pixels) to the nearest site and that site's index, for every pixel.
pub fn edt(site: &[bool], w: usize, h: usize) -> (Vec<f32>, Vec<u32>) {
    let strips = column_strips(site, w, h);
    let band_rows = (h / 32).max(16);
    let n_bands = h.div_ceil(band_rows);
    let bands: Vec<(Vec<f32>, Vec<u32>)> = doodla_core::par::map(n_bands, |b| {
        let y0 = b * band_rows;
        let y1 = (y0 + band_rows).min(h);
        let bh = y1 - y0;
        let mut bd = vec![0.0f32; bh * w];
        let mut bi = vec![u32::MAX; bh * w];
        let mut sc = EnvScratch::new(w);
        for ly in 0..bh {
            let y = y0 + ly;
            gather_row(&strips, y, &mut sc.f);
            let drow = &mut bd[ly * w..(ly + 1) * w];
            let irow = &mut bi[ly * w..(ly + 1) * w];
            envelope(&sc.f, drow, &mut sc.q, &mut sc.v, &mut sc.z);
            for (o, &qx) in irow.iter_mut().zip(&sc.q) {
                *o = if qx == u32::MAX { u32::MAX } else { strip_site_idx(&strips, y, qx, w) };
            }
        }
        (bd, bi)
    });
    let mut d2 = Vec::with_capacity(w * h);
    let mut idx = Vec::with_capacity(w * h);
    for (bd, bi) in bands {
        d2.extend_from_slice(&bd);
        idx.extend_from_slice(&bi);
    }
    (d2, idx)
}

/// Coverage source evaluated directly without an intermediate buffer when grids match.
enum CovSrc<'a> {
    LayerAlpha(&'a [f32]),
    Slice(&'a [f32]),
}

impl CovSrc<'_> {
    #[inline]
    fn at(&self, i: usize) -> f32 {
        match self {
            CovSrc::LayerAlpha(data) => data[i * 4 + 3].clamp(0.0, 1.0),
            CovSrc::Slice(cov) => cov[i],
        }
    }
}

/// Fused column pass + row envelope writing signed/unsigned distance directly into `out`,
/// scaled by `scale` (e.g. `1 / density` for document units).
fn from_coverage_into(cov: CovSrc<'_>, w: usize, h: usize, signed: bool, scale: f32, out: &mut [f32]) {
    let n_strips = w.div_ceil(STRIP);
    let inf_dist = INF.sqrt() * scale;
    let strips: Vec<(Strip, Option<Strip>)> = doodla_core::par::map(n_strips, |s| {
        let x0 = s * STRIP;
        let sw = (w - x0).min(STRIP);
        let mut g_in = vec![INF; sw * h];
        let mut r_in = vec![u32::MAX; sw * h];
        let mut g_out = if signed { vec![INF; sw * h] } else { Vec::new() };
        let mut r_out = if signed { vec![u32::MAX; sw * h] } else { Vec::new() };
        let mut last_in = [-1i32; STRIP];
        let mut last_out = [-1i32; STRIP];
        for y in 0..h {
            let base = y * w + x0;
            let row_off = y * sw;
            let yi = y as i32;
            if signed {
                for dx in 0..sw {
                    if cov.at(base + dx) >= 0.5 {
                        last_in[dx] = yi;
                        g_in[row_off + dx] = 0.0;
                        r_in[row_off + dx] = y as u32;
                        if last_out[dx] >= 0 {
                            let dy = (yi - last_out[dx]) as f32;
                            g_out[row_off + dx] = dy * dy;
                            r_out[row_off + dx] = last_out[dx] as u32;
                        }
                    } else {
                        last_out[dx] = yi;
                        g_out[row_off + dx] = 0.0;
                        r_out[row_off + dx] = y as u32;
                        if last_in[dx] >= 0 {
                            let dy = (yi - last_in[dx]) as f32;
                            g_in[row_off + dx] = dy * dy;
                            r_in[row_off + dx] = last_in[dx] as u32;
                        }
                    }
                }
            } else {
                for dx in 0..sw {
                    if cov.at(base + dx) >= 0.5 {
                        last_in[dx] = yi;
                        g_in[row_off + dx] = 0.0;
                        r_in[row_off + dx] = y as u32;
                    } else if last_in[dx] >= 0 {
                        let dy = (yi - last_in[dx]) as f32;
                        g_in[row_off + dx] = dy * dy;
                        r_in[row_off + dx] = last_in[dx] as u32;
                    }
                }
            }
        }
        let mut next_in = [i32::MAX; STRIP];
        let mut next_out = [i32::MAX; STRIP];
        for y in (0..h).rev() {
            let base = y * w + x0;
            let row_off = y * sw;
            let yi = y as i32;
            if signed {
                for dx in 0..sw {
                    if cov.at(base + dx) >= 0.5 {
                        next_in[dx] = yi;
                        if next_out[dx] != i32::MAX {
                            let dy = (next_out[dx] - yi) as f32;
                            let d = dy * dy;
                            if d < g_out[row_off + dx] {
                                g_out[row_off + dx] = d;
                                r_out[row_off + dx] = next_out[dx] as u32;
                            }
                        }
                    } else {
                        next_out[dx] = yi;
                        if next_in[dx] != i32::MAX {
                            let dy = (next_in[dx] - yi) as f32;
                            let d = dy * dy;
                            if d < g_in[row_off + dx] {
                                g_in[row_off + dx] = d;
                                r_in[row_off + dx] = next_in[dx] as u32;
                            }
                        }
                    }
                }
            } else {
                for dx in 0..sw {
                    if cov.at(base + dx) >= 0.5 {
                        next_in[dx] = yi;
                    } else if next_in[dx] != i32::MAX {
                        let dy = (next_in[dx] - yi) as f32;
                        let d = dy * dy;
                        if d < g_in[row_off + dx] {
                            g_in[row_off + dx] = d;
                            r_in[row_off + dx] = next_in[dx] as u32;
                        }
                    }
                }
            }
        }
        (
            Strip { sw, g: g_in, r: r_in },
            signed.then_some(Strip { sw, g: g_out, r: r_out }),
        )
    });

    doodla_core::par::rows_mut_init(
        out,
        w,
        || EnvScratch::new(w),
        |sc, y, row| {
            let base = y * w;
            let mut has_in = false;
            let mut has_out = false;
            for x in 0..w {
                if cov.at(base + x) >= 0.5 {
                    has_in = true;
                } else {
                    has_out = true;
                }
                if has_in && has_out {
                    break;
                }
            }
            if has_out {
                let mut x = 0;
                for (st, _) in &strips {
                    let sw = st.sw;
                    sc.f[x..x + sw].copy_from_slice(&st.g[y * sw..y * sw + sw]);
                    x += sw;
                }
                envelope(&sc.f, &mut sc.d, &mut sc.q, &mut sc.v, &mut sc.z);
                for x in 0..w {
                    if cov.at(base + x) < 0.5 {
                        let qx = sc.q[x];
                        row[x] = if qx == u32::MAX {
                            inf_dist
                        } else {
                            let s = (qx as usize) / STRIP;
                            let dx = (qx as usize) % STRIP;
                            let st = &strips[s].0;
                            let site_i = st.r[y * st.sw + dx] as usize * w + qx as usize;
                            (sc.d[x].sqrt() - (cov.at(site_i) - 0.5)).max(0.0) * scale
                        };
                    } else if !signed {
                        row[x] = 0.0;
                    }
                }
            } else if !signed {
                row.fill(0.0);
            }
            if signed && has_in {
                let mut x = 0;
                for (_, st_opt) in &strips {
                    let st = st_opt.as_ref().unwrap();
                    let sw = st.sw;
                    sc.f[x..x + sw].copy_from_slice(&st.g[y * sw..y * sw + sw]);
                    x += sw;
                }
                envelope(&sc.f, &mut sc.d, &mut sc.q, &mut sc.v, &mut sc.z);
                for x in 0..w {
                    if cov.at(base + x) >= 0.5 {
                        let qx = sc.q[x];
                        row[x] = if qx == u32::MAX {
                            -inf_dist
                        } else {
                            let s = (qx as usize) / STRIP;
                            let dx = (qx as usize) % STRIP;
                            let st = strips[s].1.as_ref().unwrap();
                            let site_i = st.r[y * st.sw + dx] as usize * w + qx as usize;
                            -(sc.d[x].sqrt() - (0.5 - cov.at(site_i))).max(0.0) * scale
                        };
                    }
                }
            }
        },
    );
}

/// Signed distance in pixels from coverage: negative inside (coverage at least 0.5).
#[cfg(test)]
fn from_coverage(cov: &[f32], w: usize, h: usize, signed: bool) -> Vec<f32> {
    let mut out = vec![0.0f32; w * h];
    from_coverage_into(CovSrc::Slice(cov), w, h, signed, 1.0, &mut out);
    out
}

/// Resamples coverage (0..1) of a source onto a field grid when grids differ.
fn resample_coverage(field: &Field, sample: &(dyn Fn(f64, f64) -> f32 + Sync)) -> Vec<f32> {
    let (w, h) = (field.width, field.height);
    let mut out = vec![0.0f32; w * h];
    doodla_core::par::rows_mut(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let (dx, dy) = crate::util::sample_pos(field, x, y);
            *o = sample(dx, dy);
        }
    });
    out
}

#[inline]
fn seg_dist(p: [f64; 2], a: [f64; 2], b: [f64; 2]) -> f64 {
    let (dx, dy) = (b[0] - a[0], b[1] - a[1]);
    let l2 = dx * dx + dy * dy;
    let t = if l2 > 0.0 { (((p[0] - a[0]) * dx + (p[1] - a[1]) * dy) / l2).clamp(0.0, 1.0) } else { 0.0 };
    ((p[0] - a[0] - t * dx).powi(2) + (p[1] - a[1] - t * dy).powi(2)).sqrt()
}

/// Distance in pixels to polylines (given in pixel coordinates), and an inside mask
/// (even-odd) for the closed ones.
fn from_lines(lines: &[Line], closed: &[bool], w: usize, h: usize, signed: bool) -> Vec<f32> {
    // Segments with their neighbors in the same line.
    let mut segs: Vec<([f64; 2], [f64; 2])> = Vec::new();
    let mut prev: Vec<u32> = Vec::new();
    let mut next: Vec<u32> = Vec::new();
    for (l, &c) in lines.iter().zip(closed) {
        let n = l.len();
        if n == 0 {
            continue;
        }
        let first = segs.len();
        let count = if n == 1 {
            1
        } else if c {
            n
        } else {
            n - 1
        };
        for k in 0..count {
            let a = l[k];
            let b = if n == 1 { l[0] } else { l[(k + 1) % n] };
            segs.push((a, b));
            let id = (first + k) as u32;
            prev.push(if k > 0 {
                id - 1
            } else if c {
                (first + count - 1) as u32
            } else {
                id
            });
            next.push(if k + 1 < count {
                id + 1
            } else if c {
                first as u32
            } else {
                id
            });
        }
    }
    let mut owner = vec![u32::MAX; w * h];
    let mut site = vec![false; w * h];
    for (s, &(a, b)) in segs.iter().enumerate() {
        let len = ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt();
        let steps = (len * 2.0).ceil().max(1.0) as usize;
        for k in 0..=steps {
            let t = k as f64 / steps as f64;
            let (x, y) = (a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t);
            let (i, j) = (x.floor(), y.floor());
            if i < 0.0 || j < 0.0 || i >= w as f64 || j >= h as f64 {
                continue;
            }
            let idx = j as usize * w + i as usize;
            if !site[idx] {
                site[idx] = true;
                owner[idx] = s as u32;
            }
        }
    }
    let mut out = vec![0.0f32; w * h];
    if segs.is_empty() {
        out.fill(INF.sqrt());
        return out;
    }
    let any_site = site.iter().any(|&b| b);
    let near = if any_site { edt_nearest(&site, w, h) } else { Vec::new() };
    doodla_core::par::rows_mut(&mut out, w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let p = [x as f64 + 0.5, y as f64 + 0.5];
            let d = if any_site {
                // The nearest site's segment and its neighbors, plus the same for the
                // four neighboring pixels: sites sit up to half a pixel off their line,
                // so near a tie the other segment shows up next door.
                let mut d = f64::MAX;
                let mut seen = [u32::MAX; 15];
                let mut n = 0;
                for (dx, dy) in [(0isize, 0isize), (-1, 0), (1, 0), (0, -1), (0, 1)] {
                    let (qx, qy) = (x as isize + dx, y as isize + dy);
                    if qx < 0 || qy < 0 || qx >= w as isize || qy >= h as isize {
                        continue;
                    }
                    let s = owner[near[qy as usize * w + qx as usize] as usize];
                    for t in [s, prev[s as usize], next[s as usize]] {
                        if !seen[..n].contains(&t) {
                            seen[n] = t;
                            n += 1;
                            d = d.min(seg_dist(p, segs[t as usize].0, segs[t as usize].1));
                        }
                    }
                }
                d
            } else {
                // Every line lies off the grid: measure all segments directly.
                segs.iter().map(|s| seg_dist(p, s.0, s.1)).fold(f64::MAX, f64::min)
            };
            *o = d as f32;
        }
    });
    if signed {
        // Even-odd inside test per row from edge crossings of the closed lines.
        let rows: Vec<Vec<f64>> = doodla_core::par::map(h, |y| {
            let yc = y as f64 + 0.5;
            let mut xs = Vec::new();
            for (l, &c) in lines.iter().zip(closed) {
                if !c || l.len() < 3 {
                    continue;
                }
                for k in 0..l.len() {
                    let (a, b) = (l[k], l[(k + 1) % l.len()]);
                    if (a[1] <= yc) != (b[1] <= yc) {
                        xs.push(a[0] + (yc - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
                    }
                }
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            xs
        });
        doodla_core::par::rows_mut(&mut out, w, |y, row| {
            let xs = &rows[y];
            for pair in xs.chunks_exact(2) {
                let x0 = (pair[0] - 0.5).ceil().max(0.0) as usize;
                let x1 = ((pair[1] - 0.5).floor() + 1.0).clamp(0.0, w as f64) as usize;
                for v in row.iter_mut().take(x1).skip(x0) {
                    *v = -*v;
                }
            }
        });
    }
    out
}

fn distance_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let mut field = ctx.new_field();
    let (w, h) = (field.width, field.height);
    let signed = p.b("signed");
    let src = p.get("source");
    let px_to_doc = (1.0 / field.density_x()) as f32;
    match src {
        Value::Layer(l) => {
            if l.width == w && l.height == h && l.extent() == field.extent {
                from_coverage_into(CovSrc::LayerAlpha(&l.data), w, h, signed, px_to_doc, &mut field.data);
            } else {
                let a = Field::from_alpha(l);
                let cov = resample_coverage(&field, &|x, y| a.sample(x, y).clamp(0.0, 1.0));
                from_coverage_into(CovSrc::Slice(&cov), w, h, signed, px_to_doc, &mut field.data);
            }
        }
        Value::Field(f) => {
            let threshold = p.f("threshold") as f32;
            let cov = if f.width == w && f.height == h && f.extent == field.extent {
                let mut c = vec![0.0f32; w * h];
                doodla_core::par::rows_zip_mut(&mut c, w, &f.data, w, |_, o, s| {
                    for (o, &v) in o.iter_mut().zip(s) {
                        *o = if v > threshold { 1.0 } else { 0.0 };
                    }
                });
                c
            } else {
                resample_coverage(&field, &|x, y| if f.sample(x, y) > threshold { 1.0 } else { 0.0 })
            };
            from_coverage_into(CovSrc::Slice(&cov), w, h, signed, px_to_doc, &mut field.data);
        }
        Value::None => return Err(Error::type_("distance needs source=")),
        v => {
            let lines = parse_lines(v, "distance: source")?;
            let auto = |l: &Line| {
                l.len() > 2 && (l[0][0] - l[l.len() - 1][0]).abs() + (l[0][1] - l[l.len() - 1][1]).abs() < 1e-9
            };
            let closed: Vec<bool> =
                lines.iter().map(|l| if p.is_set("closed") { p.b("closed") } else { auto(l) }).collect();
            let (ex, ey, kx, ky) = (field.extent.x, field.extent.y, field.density_x(), field.density_y());
            let px: Vec<Line> =
                lines.iter().map(|l| l.iter().map(|q| [(q[0] - ex) * kx, (q[1] - ey) * ky]).collect()).collect();
            let mut d = from_lines(&px, &closed, w, h, signed);
            doodla_core::par::rows_mut(&mut d, w, |_, row| {
                for v in row {
                    *v *= px_to_doc;
                }
            });
            field.data = d;
        }
    }
    Ok(field_value(field))
}

/// Distance in document units from a layer's alpha (exposed for other families).
pub fn layer_distance(layer: &Layer, signed: bool) -> Field {
    let mut f = Field::like_layer(layer);
    from_coverage_into(
        CovSrc::LayerAlpha(&layer.data),
        layer.width,
        layer.height,
        signed,
        (1.0 / layer.density) as f32,
        &mut f.data,
    );
    f
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn edt_matches_brute_force() {
        let (w, h) = (37, 29);
        let mut site = vec![false; w * h];
        for &(x, y) in &[(3usize, 4usize), (30, 20), (12, 27), (20, 2)] {
            site[y * w + x] = true;
        }
        let (d2, idx) = edt(&site, w, h);
        for y in 0..h {
            for x in 0..w {
                let best = site
                    .iter()
                    .enumerate()
                    .filter(|(_, s)| **s)
                    .map(|(i, _)| ((i % w) as f32 - x as f32).powi(2) + ((i / w) as f32 - y as f32).powi(2))
                    .fold(f32::MAX, f32::min);
                assert_eq!(d2[y * w + x], best);
                let s = idx[y * w + x] as usize;
                assert!(site[s]);
            }
        }
    }

    #[test]
    fn polyline_distance_is_exact() {
        let sq: Line = vec![[10.0, 10.0], [40.0, 10.0], [40.0, 30.0], [10.0, 30.0]];
        let d = from_lines(&[sq], &[true], 50, 40, true);
        // Inside, near the center: negative, distance to the nearest side.
        assert!((d[20 * 50 + 25] + 9.5).abs() < 1e-4, "{}", d[20 * 50 + 25]);
        // Outside a corner: Euclidean to the corner.
        let v = d[(3) * 50 + 3];
        let e = ((10.0f32 - 3.5).powi(2) * 2.0).sqrt();
        assert!((v - e).abs() < 1e-4, "{v} {e}");
    }

    #[test]
    fn coverage_distance_is_subpixel() {
        // A half-plane with an antialiased edge at x = 10.25.
        let (w, h) = (32, 4);
        let mut cov = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                cov[y * w + x] = (10.25 - x as f32).clamp(0.0, 1.0);
            }
        }
        let d = from_coverage(&cov, w, h, true);
        for x in 12..20 {
            let want = x as f32 + 0.5 - 10.25;
            assert!((d[x] - want).abs() < 0.3, "{x} {} {want}", d[x]);
        }
        assert!(d[5] < -4.0);
    }
}
