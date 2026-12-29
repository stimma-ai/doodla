//! Exact Euclidean distance transforms and sub-pixel signed distance to an edge.
//!
//! Two kinds of transform live here:
//!
//! - **Between pixel centers.** [`edt_sq`] gives every pixel the squared distance to
//!   the nearest feature pixel; [`edt_nearest`] also gives that pixel's index. Both are
//!   exact: a separable pass down the columns followed by the lower envelope of
//!   parabolas along the rows, in integer arithmetic. [`edt_sq`] is the fast path (a
//!   banded column pass on 16-bit distances); use it when only distances matter.
//! - **To an edge.** [`signed_distance`] measures from every pixel center to the edge
//!   of a shape given as coverage (a layer's antialiased alpha) or as a sampled
//!   function and a level. Every boundary pixel becomes a seed holding a short piece
//!   of edge (a point and a normal) placed to a fraction of a pixel, from its coverage
//!   for crisp antialiased edges or by interpolating across the level for soft ones.
//!   An exact feature transform finds each pixel's nearest seed, two local passes
//!   swap in a neighbor's seed where its edge piece is nearer, and the distance is
//!   measured to that edge piece. Slanted and curved edges come out smooth, without
//!   pixel steps. [`signed_distance_bounded`] does the same work only near the edge.
//!
//! Pixel `(x, y)` covers `[x, x + 1) x [y, y + 1)`, so its center is `(x + 0.5, y + 0.5)`.
//! Signed distances are negative inside the shape and positive outside, in pixels.

use crate::par;

/// Which side of the edge a raster value is on, and how its edge is placed.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Edge {
    /// Box-filtered coverage in `0..=1`, such as a layer's alpha: inside where the
    /// coverage is at least one half. Partly covered pixels place the edge from their
    /// coverage, so crisp antialiased edges are exact at any angle.
    Coverage,
    /// Samples of a smooth function: inside where the value is above the level. The
    /// edge is placed by linear interpolation between neighboring samples.
    Level(f32),
}

impl Edge {
    #[inline]
    fn inside(self, v: f32) -> bool {
        match self {
            Edge::Coverage => v >= 0.5,
            Edge::Level(t) => v > t,
        }
    }

    #[inline]
    fn level(self) -> f32 {
        match self {
            Edge::Coverage => 0.5,
            Edge::Level(t) => t,
        }
    }
}

/// A piece of edge held by one boundary pixel.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct EdgePoint {
    /// A point on the edge, in pixel coordinates.
    pub x: f32,
    /// Y of the point on the edge.
    pub y: f32,
    /// Outward unit normal (pointing out of the shape); zero for an isolated point.
    pub nx: f32,
    /// Y of the outward normal.
    pub ny: f32,
}

/// Half the length of the piece of edge a seed stands for, in pixels. One half makes
/// neighboring pieces of an axis-aligned edge meet, so the corners of hard pixel
/// shapes measure exactly.
const HALF_PIECE: f32 = 0.5;
/// Coverage within this of 0 or 1 counts as fully off or on.
const SAT: f32 = 1.0e-3;

impl EdgePoint {
    /// Squared distance from `(px, py)` to this piece of edge.
    #[inline]
    pub fn dist2(&self, px: f32, py: f32) -> f32 {
        let (dx, dy) = (px - self.x, py - self.y);
        let along = (-dx * self.ny + dy * self.nx).clamp(-HALF_PIECE, HALF_PIECE);
        let (rx, ry) = (dx + self.ny * along, dy - self.nx * along);
        rx * rx + ry * ry
    }
}

// ---------------------------------------------------------------------------------
// Between pixel centers.
// ---------------------------------------------------------------------------------

const BAND_ROWS: usize = 64;
const STRIP: usize = 64;
const NONE_I64: i64 = i64::MAX / 4;

/// Squared distance stored per column in the banded pass.
trait Lane: Copy + Ord + Send + Sync + 'static {
    const MAX: Self;
    const ZERO: Self;
    fn add(self, n: usize) -> Self;
    fn sq(self) -> i64;
}

impl Lane for u16 {
    const MAX: Self = u16::MAX;
    const ZERO: Self = 0;
    #[inline(always)]
    fn add(self, n: usize) -> Self {
        self.saturating_add(n.min(u16::MAX as usize) as u16)
    }
    #[inline(always)]
    fn sq(self) -> i64 {
        if self == u16::MAX { NONE_I64 } else { self as i64 * self as i64 }
    }
}

impl Lane for u32 {
    const MAX: Self = u32::MAX;
    const ZERO: Self = 0;
    #[inline(always)]
    fn add(self, n: usize) -> Self {
        self.saturating_add(n.min(u32::MAX as usize) as u32)
    }
    #[inline(always)]
    fn sq(self) -> i64 {
        if self == u32::MAX { NONE_I64 } else { self as i64 * self as i64 }
    }
}

/// Scratch for one row's lower envelope.
struct Envelope {
    f: Vec<i64>,
    v: Vec<u32>,
    z: Vec<f64>,
}

impl Envelope {
    fn new(n: usize) -> Self {
        Self { f: vec![NONE_I64; n], v: vec![0; n], z: vec![0.0; n + 1] }
    }

    /// Builds the lower envelope of `f[q] + (x - q)^2` over the samples in `self.f`;
    /// returns the number of parabolas, zero when every sample is empty.
    #[inline]
    fn build(&mut self) -> usize {
        let (f, v, z) = (&self.f, &mut self.v, &mut self.z);
        let mut k: isize = -1;
        for (q, &fq) in f.iter().enumerate() {
            if fq >= NONE_I64 {
                continue;
            }
            let q64 = q as i64;
            loop {
                if k < 0 {
                    k = 0;
                    v[0] = q as u32;
                    z[0] = f64::NEG_INFINITY;
                    z[1] = f64::INFINITY;
                    break;
                }
                let p = v[k as usize] as i64;
                // Exact numerator; the division only orders breakpoints.
                let num = (fq + q64 * q64) - (f[p as usize] + p * p);
                let s = num as f64 / (2 * (q64 - p)) as f64;
                if s <= z[k as usize] {
                    k -= 1;
                    continue;
                }
                k += 1;
                v[k as usize] = q as u32;
                z[k as usize] = s;
                z[k as usize + 1] = f64::INFINITY;
                break;
            }
        }
        (k + 1) as usize
    }
}

/// Banded column pass: the exact vertical distance (in pixels) from every pixel to the
/// nearest feature in its column, as `L` per band plus carries between bands.
struct Columns<L: Lane> {
    w: usize,
    h: usize,
    bands: Vec<Vec<L>>,
    above: Vec<Vec<L>>,
    below: Vec<Vec<L>>,
}

impl<L: Lane> Columns<L> {
    fn new(w: usize, h: usize, feat: &(impl Fn(usize, usize) -> bool + Sync)) -> Self {
        let nb = h.div_ceil(BAND_ROWS);
        let parts: Vec<(Vec<L>, Vec<L>, Vec<L>)> = par::map(nb, |b| {
            let y0 = b * BAND_ROWS;
            let bh = (y0 + BAND_ROWS).min(h) - y0;
            let mut local = vec![L::MAX; bh * w];
            let mut down = vec![L::MAX; w];
            for j in 0..bh {
                let row = &mut local[j * w..(j + 1) * w];
                for x in 0..w {
                    let d = if feat(x, y0 + j) { L::ZERO } else { down[x].add(1) };
                    down[x] = d;
                    row[x] = d;
                }
            }
            let mut up = vec![L::MAX; w];
            for j in (0..bh).rev() {
                let row = &mut local[j * w..(j + 1) * w];
                for x in 0..w {
                    let d = if row[x] == L::ZERO { L::ZERO } else { up[x].add(1) };
                    up[x] = d;
                    row[x] = row[x].min(d);
                }
            }
            (local, down, up)
        });
        let mut bands = Vec::with_capacity(nb);
        let mut bottoms = Vec::with_capacity(nb);
        let mut tops = Vec::with_capacity(nb);
        for (l, d, u) in parts {
            bands.push(l);
            bottoms.push(d);
            tops.push(u);
        }
        // Distance from each band's first row up to a feature above it, and from its
        // last row down to one below it.
        let mut above = vec![vec![L::MAX; w]; nb];
        for b in 1..nb {
            let ph = BAND_ROWS.min(h - (b - 1) * BAND_ROWS);
            let (lo, hi) = above.split_at_mut(b);
            for x in 0..w {
                hi[0][x] = bottoms[b - 1][x].min(lo[b - 1][x].add(ph));
            }
        }
        let mut below = vec![vec![L::MAX; w]; nb];
        for b in (0..nb.saturating_sub(1)).rev() {
            let nh = BAND_ROWS.min(h - (b + 1) * BAND_ROWS);
            let (lo, hi) = below.split_at_mut(b + 1);
            for x in 0..w {
                lo[b][x] = tops[b + 1][x].min(hi[0][x].add(nh));
            }
        }
        Self { w, h, bands, above, below }
    }

    /// Squared vertical distances of row `y` into `f`.
    #[inline]
    fn row_sq(&self, y: usize, f: &mut [i64]) {
        let b = y / BAND_ROWS;
        let y0 = b * BAND_ROWS;
        let y1 = (y0 + BAND_ROWS).min(self.h);
        let w = self.w;
        let local = &self.bands[b][(y - y0) * w..(y - y0 + 1) * w];
        let (ca, cb) = (&self.above[b], &self.below[b]);
        let (dt, db) = (y - y0 + 1, y1 - y);
        for x in 0..w {
            f[x] = local[x].min(ca[x].add(dt)).min(cb[x].add(db)).sq();
        }
    }
}

fn edt_sq_lane<L: Lane>(w: usize, h: usize, feat: &(impl Fn(usize, usize) -> bool + Sync)) -> Vec<f32> {
    let cols = Columns::<L>::new(w, h, feat);
    let mut out = vec![0.0f32; w * h];
    par::rows_mut_init(
        &mut out,
        w,
        || Envelope::new(w),
        |env, y, row| {
            cols.row_sq(y, &mut env.f);
            let n = env.build();
            if n == 0 {
                row.fill(f32::INFINITY);
                return;
            }
            let mut k = 0usize;
            for (x, o) in row.iter_mut().enumerate() {
                while env.z[k + 1] < x as f64 {
                    k += 1;
                }
                let q = env.v[k] as i64;
                let dx = x as i64 - q;
                *o = (dx * dx + env.f[q as usize]) as f32;
            }
        },
    );
    out
}

/// Squared distance in pixels from every pixel center to the center of the nearest
/// pixel where `feat(x, y)` is true; `f32::INFINITY` when there is no feature at all.
/// Exact. The fastest transform here: use it when only distances matter.
pub fn edt_sq(w: usize, h: usize, feat: impl Fn(usize, usize) -> bool + Sync) -> Vec<f32> {
    if w == 0 || h == 0 {
        return Vec::new();
    }
    if h < u16::MAX as usize { edt_sq_lane::<u16>(w, h, &feat) } else { edt_sq_lane::<u32>(w, h, &feat) }
}

/// Column pass over 64-column strips (contiguous in cache), keeping the row of the
/// nearest feature: squared distance and row per pixel, strip-major.
struct Strip {
    sw: usize,
    g: Vec<u32>,
    r: Vec<u32>,
}

fn column_strips(w: usize, h: usize, feat: &(impl Fn(usize, usize) -> bool + Sync)) -> Vec<Strip> {
    par::map(w.div_ceil(STRIP), |s| {
        let x0 = s * STRIP;
        let sw = (w - x0).min(STRIP);
        let mut g = vec![u32::MAX; sw * h];
        let mut r = vec![u32::MAX; sw * h];
        let mut last = [u32::MAX; STRIP];
        for y in 0..h {
            for dx in 0..sw {
                let i = y * sw + dx;
                if feat(x0 + dx, y) {
                    last[dx] = y as u32;
                    g[i] = 0;
                    r[i] = y as u32;
                } else if last[dx] != u32::MAX {
                    let d = (y as u32 - last[dx]) as u64;
                    g[i] = (d * d).min(u32::MAX as u64 - 1) as u32;
                    r[i] = last[dx];
                }
            }
        }
        let mut next = [u32::MAX; STRIP];
        for y in (0..h).rev() {
            for dx in 0..sw {
                let i = y * sw + dx;
                if g[i] == 0 {
                    next[dx] = y as u32;
                } else if next[dx] != u32::MAX {
                    let d = (next[dx] - y as u32) as u64;
                    let d2 = (d * d).min(u32::MAX as u64 - 1) as u32;
                    if d2 < g[i] {
                        g[i] = d2;
                        r[i] = next[dx];
                    }
                }
            }
        }
        Strip { sw, g, r }
    })
}

/// Squared distance and nearest feature index (`y * w + x`) for one row.
#[inline]
fn nearest_row(strips: &[Strip], w: usize, y: usize, env: &mut Envelope, d2: Option<&mut [f32]>, idx: &mut [u32]) {
    let mut x = 0;
    for st in strips {
        let src = &st.g[y * st.sw..(y + 1) * st.sw];
        for (f, &g) in env.f[x..x + st.sw].iter_mut().zip(src) {
            *f = if g == u32::MAX { NONE_I64 } else { g as i64 };
        }
        x += st.sw;
    }
    let n = env.build();
    if n == 0 {
        idx.fill(u32::MAX);
        if let Some(d) = d2 {
            d.fill(f32::INFINITY);
        }
        return;
    }
    let mut k = 0usize;
    let mut d2 = d2;
    for qx in 0..w {
        while env.z[k + 1] < qx as f64 {
            k += 1;
        }
        let q = env.v[k] as usize;
        let st = &strips[q / STRIP];
        let row = st.r[y * st.sw + q % STRIP];
        idx[qx] = row * w as u32 + q as u32;
        if let Some(d) = d2.as_deref_mut() {
            let dx = qx as i64 - q as i64;
            d[qx] = (dx * dx + env.f[q]) as f32;
        }
    }
}

/// Squared distance in pixels from every pixel center to the nearest feature pixel's
/// center, and that pixel's index `y * w + x` (`u32::MAX` and `f32::INFINITY` when
/// there is no feature). Exact.
pub fn edt_nearest(w: usize, h: usize, feat: impl Fn(usize, usize) -> bool + Sync) -> (Vec<f32>, Vec<u32>) {
    if w == 0 || h == 0 {
        return (Vec::new(), Vec::new());
    }
    assert!(w * h < u32::MAX as usize, "edt_nearest: grid too large for 32-bit indices");
    let strips = column_strips(w, h, &feat);
    let mut d2 = vec![0.0f32; w * h];
    let mut idx = vec![u32::MAX; w * h];
    let bands: Vec<(&mut [f32], &mut [u32])> = d2.chunks_mut(w * 16).zip(idx.chunks_mut(w * 16)).collect();
    let mut bands = bands;
    par::chunks_mut(&mut bands, 1, |b, item| {
        let (d, i) = &mut item[0];
        let mut env = Envelope::new(w);
        for (ly, (dr, ir)) in d.chunks_mut(w).zip(i.chunks_mut(w)).enumerate() {
            nearest_row(&strips, w, b * 16 + ly, &mut env, Some(dr), ir);
        }
    });
    (d2, idx)
}

// ---------------------------------------------------------------------------------
// To an edge.
// ---------------------------------------------------------------------------------

/// Signed distance from the center of a pixel to a straight edge crossing it,
/// positive when the center is inside, from the pixel's box-filtered coverage `a` and
/// the edge normal's absolute components. Inverts the area of a unit square cut by a
/// line: linear while the line crosses two opposite sides, quadratic once it only
/// clips a corner.
#[inline]
fn coverage_offset(a: f32, nx: f32, ny: f32) -> f32 {
    let (p, q) = if nx >= ny { (nx, ny) } else { (ny, nx) };
    let lin = (a - 0.5) * p;
    if q < 1.0e-4 {
        return lin;
    }
    if lin.abs() <= 0.5 * (p - q) {
        return lin;
    }
    let e = 0.5 * (p + q);
    let k = 2.0 * p * q;
    if a > 0.5 { e - (k * (1.0 - a)).max(0.0).sqrt() } else { (k * a).max(0.0).sqrt() - e }
}

/// Box-filtered coverage of a unit pixel whose center is `s` inside a straight edge
/// with normal components `nx`, `ny` (absolute): the inverse of [`coverage_offset`].
#[inline]
fn coverage_at(s: f32, nx: f32, ny: f32) -> f32 {
    let (p, q) = if nx >= ny { (nx, ny) } else { (ny, nx) };
    if q < 1.0e-4 {
        return (s / p + 0.5).clamp(0.0, 1.0);
    }
    let (c, e) = (0.5 * (p - q), 0.5 * (p + q));
    if s.abs() <= c {
        0.5 + s / p
    } else if s >= e {
        1.0
    } else if s <= -e {
        0.0
    } else if s > 0.0 {
        1.0 - (e - s) * (e - s) / (2.0 * p * q)
    } else {
        (e + s) * (e + s) / (2.0 * p * q)
    }
}

/// The edge pieces of boundary pixel `(x, y)`, pushed to `out`.
#[inline]
fn edge_points(v: &[f32], w: usize, h: usize, x: usize, y: usize, edge: Edge, out: &mut Vec<(u32, EdgePoint)>) {
    if let Some(p) = edge_point(v, w, h, x, y, edge, out) {
        out.push((x as u32, p));
    }
}

/// The edge piece of boundary pixel `(x, y)`, or `None` when it holds one piece or
/// none. A fully covered pixel next to fully uncovered ones pushes the sides it shares
/// with them to `out` (a hard edge is the outline of whole pixels).
#[inline]
fn edge_point(
    v: &[f32],
    w: usize,
    h: usize,
    x: usize,
    y: usize,
    edge: Edge,
    out: &mut Vec<(u32, EdgePoint)>,
) -> Option<EdgePoint> {
    let at = |xx: usize, yy: usize| v[yy * w + xx];
    let a = at(x, y);
    let inside = edge.inside(a);
    let xm = x.saturating_sub(1);
    let xp = (x + 1).min(w - 1);
    let ym = y.saturating_sub(1);
    let yp = (y + 1).min(h - 1);
    let coverage = matches!(edge, Edge::Coverage);
    let sat = |b: f32| !(SAT..=1.0 - SAT).contains(&b);
    let partial = coverage && !sat(a);
    // Neighbors across the edge, as (value, direction). In coverage, a fully on pixel
    // next to a partly covered one leaves the edge to that pixel, which places it.
    let nb = [(xp, y, 1.0f32, 0.0f32), (xm, y, -1.0, 0.0), (x, yp, 0.0, 1.0), (x, ym, 0.0, -1.0)];
    let mut straddle = [(0.0f32, 0.0f32, 0.0f32); 4];
    let mut ns = 0;
    for &(xx, yy, ex, ey) in &nb {
        if (xx, yy) != (x, y) {
            let b = at(xx, yy);
            if edge.inside(b) != inside && (partial || !coverage || sat(b)) {
                straddle[ns] = (b, ex, ey);
                ns += 1;
            }
        }
    }
    if ns == 0 && !partial {
        return None;
    }
    let (cx, cy) = (x as f32 + 0.5, y as f32 + 0.5);
    if coverage && !partial {
        if inside {
            for &(_, ex, ey) in &straddle[..ns] {
                out.push((x as u32, EdgePoint { x: cx + 0.5 * ex, y: cy + 0.5 * ey, nx: ex, ny: ey }));
            }
        }
        return None;
    }
    // Outward normal: down the Sobel gradient of the values.
    let gx = (at(xp, ym) + 2.0 * at(xp, y) + at(xp, yp)) - (at(xm, ym) + 2.0 * at(xm, y) + at(xm, yp));
    let gy = (at(xm, yp) + 2.0 * at(x, yp) + at(xp, yp)) - (at(xm, ym) + 2.0 * at(x, ym) + at(xp, ym));
    let len = (gx * gx + gy * gy).sqrt();
    let (mut nx, mut ny) = if len > 1.0e-6 { (-gx / len, -gy / len) } else { (0.0, 0.0) };
    if nx == 0.0 && ny == 0.0 && ns > 0 {
        // No gradient (an isolated or symmetric pixel): point away from the inside.
        let s = if inside { 1.0 } else { -1.0 };
        let (sx, sy) = straddle[..ns].iter().fold((0.0, 0.0), |acc, &(_, ex, ey)| (acc.0 + ex * s, acc.1 + ey * s));
        let l = (sx * sx + sy * sy).sqrt();
        if l > 1.0e-6 {
            nx = sx / l;
            ny = sy / l;
        }
    }
    if nx == 0.0 && ny == 0.0 {
        // Symmetric all round. A faint dot or hairline is a point at its center; a full
        // pixel is left to its neighbors, whose seeds outline its square.
        return partial.then_some(EdgePoint { x: cx, y: cy, nx: 0.0, ny: 0.0 });
    }
    // A crisp antialiased edge: the straight edge this pixel's coverage implies also
    // explains its neighbors along the normal's main axis. Then the coverage says
    // exactly where the edge crosses; otherwise (a soft ramp) interpolate.
    let crisp = coverage && {
        let (p, q) = (nx.abs(), ny.abs());
        let s = coverage_offset(a.clamp(0.0, 1.0), p, q);
        let fits = |b: f32, step: f32| (coverage_at(s - step, p, q) - b.clamp(0.0, 1.0)).abs() <= 0.15;
        if p >= q {
            (xp == x || fits(at(xp, y), nx)) && (xm == x || fits(at(xm, y), -nx))
        } else {
            (yp == y || fits(at(x, yp), ny)) && (ym == y || fits(at(x, ym), -ny))
        }
    };
    if crisp {
        let off = coverage_offset(a.clamp(0.0, 1.0), nx.abs(), ny.abs());
        return Some(EdgePoint { x: cx + nx * off, y: cy + ny * off, nx, ny });
    }
    // Interpolate across the level toward each neighbor on the other side: one piece per
    // crossing, facing along the gradient unless that faces away from the crossing (a
    // thin feature crossed on both sides).
    let t = edge.level();
    for &(b, ex, ey) in &straddle[..ns] {
        let c = if (a - b).abs() > 1.0e-12 { ((a - t) / (a - b)).clamp(0.0, 1.0) } else { 0.5 };
        let (ox, oy) = if inside { (ex, ey) } else { (-ex, -ey) };
        let (px, py) = if nx * ox + ny * oy > 0.0 { (nx, ny) } else { (ox, oy) };
        out.push((x as u32, EdgePoint { x: cx + c * ex, y: cy + c * ey, nx: px, ny: py }));
    }
    None
}

/// Edge pieces per row, sorted by x.
fn seeds(v: &[f32], w: usize, h: usize, edge: Edge) -> Vec<Vec<(u32, EdgePoint)>> {
    par::map(h, |y| {
        let row = &v[y * w..(y + 1) * w];
        let up = &v[y.saturating_sub(1) * w..][..w];
        let dn = &v[(y + 1).min(h - 1) * w..][..w];
        let mut out = Vec::new();
        for x in 0..w {
            let a = row[x];
            // Quickest reject: inside a flat area (a saturated one, for coverage).
            if x > 0
                && x + 1 < w
                && row[x - 1] == a
                && row[x + 1] == a
                && up[x] == a
                && dn[x] == a
                && (matches!(edge, Edge::Level(_)) || a == 0.0 || a == 1.0)
            {
                continue;
            }
            let inside = edge.inside(a);
            // Quick reject: a saturated pixel with all four neighbors on its side.
            let quick = match edge {
                Edge::Coverage => !(SAT..=1.0 - SAT).contains(&a),
                Edge::Level(_) => true,
            } && (x + 1 >= w || edge.inside(row[x + 1]) == inside)
                && (x == 0 || edge.inside(row[x - 1]) == inside)
                && edge.inside(up[x]) == inside
                && edge.inside(dn[x]) == inside;
            if quick {
                continue;
            }
            edge_points(v, w, h, x, y, edge, &mut out);
        }
        out
    })
}

/// The seeds of a raster, packed row by row (sorted by y, then x), with each seed's
/// neighbors: the seeds in the 3 x 3 pixels around its own.
struct Seeds {
    pts: Vec<EdgePoint>,
    /// Pixel of each seed.
    pix: Vec<(u32, u32)>,
    /// First seed of each row (`h + 1` entries).
    row_start: Vec<u32>,
    /// Offsets of each seed's neighbors in `adj` (`pts.len() + 1` entries).
    adj_start: Vec<u32>,
    /// Neighbor seeds, in row, then column, then seed order.
    adj: Vec<u32>,
    /// Bounding box of the seed pixels, `[x0, y0, x1, y1)`.
    bbox: Option<[usize; 4]>,
}

impl Seeds {
    /// The column of every seed in row `y`, ascending.
    #[inline]
    fn row(&self, y: usize) -> std::ops::Range<usize> {
        self.row_start[y] as usize..self.row_start[y + 1] as usize
    }

    #[inline]
    fn neighbors(&self, k: u32) -> &[u32] {
        &self.adj[self.adj_start[k as usize] as usize..self.adj_start[k as usize + 1] as usize]
    }
}

fn pack(rows: Vec<Vec<(u32, EdgePoint)>>, h: usize) -> Seeds {
    let total: usize = rows.iter().map(Vec::len).sum();
    let mut pts = Vec::with_capacity(total);
    let mut pix = Vec::with_capacity(total);
    let mut row_start = Vec::with_capacity(h + 1);
    let (mut x0, mut y0, mut x1, mut y1) = (usize::MAX, usize::MAX, 0, 0);
    for (y, r) in rows.into_iter().enumerate() {
        row_start.push(pts.len() as u32);
        if let (Some(first), Some(last)) = (r.first(), r.last()) {
            x0 = x0.min(first.0 as usize);
            x1 = x1.max(last.0 as usize + 1);
            y0 = y0.min(y);
            y1 = y1.max(y + 1);
        }
        for (x, p) in r {
            pts.push(p);
            pix.push((x, y as u32));
        }
    }
    row_start.push(pts.len() as u32);
    // Neighbors per row, in parallel, then concatenated.
    let parts: Vec<(Vec<u32>, Vec<u32>)> = par::map(h, |y| {
        let own = row_start[y] as usize..row_start[y + 1] as usize;
        let mut counts = Vec::with_capacity(own.len());
        let mut list = Vec::new();
        let rows: Vec<std::ops::Range<usize>> = (y.saturating_sub(1)..(y + 2).min(h))
            .map(|yy| row_start[yy] as usize..row_start[yy + 1] as usize)
            .collect();
        let mut lo: Vec<usize> = rows.iter().map(|r| r.start).collect();
        for k in own {
            let sx = pix[k].0;
            let before = list.len();
            for (r, l) in rows.iter().zip(lo.iter_mut()) {
                while *l < r.end && pix[*l].0 + 1 < sx {
                    *l += 1;
                }
                let mut i = *l;
                while i < r.end && pix[i].0 <= sx + 1 {
                    list.push(i as u32);
                    i += 1;
                }
            }
            counts.push((list.len() - before) as u32);
        }
        (counts, list)
    });
    let mut adj_start = Vec::with_capacity(total + 1);
    let mut adj = Vec::with_capacity(parts.iter().map(|p| p.1.len()).sum());
    adj_start.push(0);
    for (counts, list) in parts {
        for c in counts {
            adj_start.push(adj_start.last().unwrap() + c);
        }
        adj.extend_from_slice(&list);
    }
    Seeds { pts, pix, row_start, adj_start, adj, bbox: (total > 0).then_some([x0, y0, x1, y1]) }
}

/// Columns per strip of the column pass.
const SEED_STRIP: usize = 16;

/// Per-strip scratch for the lower envelopes of the column pass.
#[derive(Default)]
struct Stacks {
    v: Vec<u32>,
    f: Vec<i64>,
    z: Vec<f64>,
    n: Vec<usize>,
    k: Vec<usize>,
}

/// The seed nearest by pixel center for every pixel of the window `[bx, by, bw, bh]`,
/// exactly. For each strip of columns, the nearest seed along each row comes from a
/// walk over that row's few seeds, and the lower envelope of parabolas down each
/// column picks the nearest overall; nothing is stored per pixel but the result.
fn nearest_ids(s: &Seeds, win: [usize; 4]) -> Vec<u32> {
    let [bx, by, bw, bh] = win;
    let mut out = vec![u32::MAX; bw * bh];
    par::strips_mut_init(&mut out, bw, bh, SEED_STRIP, Stacks::default, |st, x0, strip| {
        let sw = strip.width();
        st.v.resize(sw * bh, 0);
        st.f.resize(sw * bh, 0);
        st.z.resize(sw * (bh + 1), 0.0);
        st.n.clear();
        st.n.resize(sw, 0);
        for ly in 0..bh {
            let y = by + ly;
            let r = s.row(y);
            if r.is_empty() {
                continue;
            }
            let q = y as i64;
            let last = r.end - 1;
            let gx0 = (bx + x0) as u32;
            // Start at the last seed left of the strip.
            let mut j = r.start + s.pix[r.clone()].partition_point(|p| p.0 < gx0).saturating_sub(1);
            for c in 0..sw {
                let x = gx0 + c as u32;
                while j < last && s.pix[j].0 + s.pix[j + 1].0 < 2 * x {
                    j += 1;
                }
                let dx = x as i64 - s.pix[j].0 as i64;
                let fq = dx * dx;
                let (v, f, z) = (&mut st.v[c * bh..], &mut st.f[c * bh..], &mut st.z[c * (bh + 1)..]);
                let mut k = st.n[c] as isize - 1;
                loop {
                    if k < 0 {
                        v[0] = j as u32;
                        f[0] = fq;
                        z[0] = f64::NEG_INFINITY;
                        z[1] = f64::INFINITY;
                        k = 0;
                        break;
                    }
                    let ku = k as usize;
                    let p = s.pix[v[ku] as usize].1 as i64;
                    // Exact numerator; the division only orders breakpoints.
                    let num = (fq + q * q) - (f[ku] + p * p);
                    let b = num as f64 / (2 * (q - p)) as f64;
                    if b <= z[ku] {
                        k -= 1;
                        continue;
                    }
                    let ku = ku + 1;
                    v[ku] = j as u32;
                    f[ku] = fq;
                    z[ku] = b;
                    z[ku + 1] = f64::INFINITY;
                    k = ku as isize;
                    break;
                }
                st.n[c] = k as usize + 1;
            }
        }
        st.k.clear();
        st.k.resize(sw, 0);
        for ly in 0..bh {
            let y = (by + ly) as f64;
            let row = strip.row_mut(ly);
            for (c, o) in row.iter_mut().enumerate() {
                if st.n[c] == 0 {
                    continue;
                }
                let z = &st.z[c * (bh + 1)..];
                let mut k = st.k[c];
                while z[k + 1] < y {
                    k += 1;
                }
                st.k[c] = k;
                *o = st.v[c * bh + k];
            }
        }
    });
    out
}

/// Walks from `seed` (or `alt`, when its piece is nearer) to neighboring seeds while
/// their edge pieces are nearer to `(px, py)`; returns the squared distance and the
/// seed. The edge is a chain of seeds in touching pixels, so this settles on the
/// nearest piece along it.
#[inline]
fn climb(s: &Seeds, mut seed: u32, mut bd: f32, alt: u32, px: f32, py: f32) -> (f32, u32) {
    if alt != seed && alt != u32::MAX {
        let d = s.pts[alt as usize].dist2(px, py);
        if d < bd {
            bd = d;
            seed = alt;
        }
    }
    for _ in 0..64 {
        let mut best = seed;
        for &k in s.neighbors(seed) {
            if k != seed {
                let d = s.pts[k as usize].dist2(px, py);
                if d < bd {
                    bd = d;
                    best = k;
                }
            }
        }
        if best == seed {
            break;
        }
        seed = best;
    }
    (bd, seed)
}

/// Rows per parallel task of the final pass.
const SOLVE_ROWS: usize = 4;

/// Signed distances on the window `[bx, by, bw, bh]` (and each pixel's nearest piece
/// of edge, with `keep_nearest`). Each pixel starts from the seed nearest its center,
/// takes the best piece among its eight neighbors' seeds (the nearest seed by center is
/// not always the one with the nearest piece: seeds sit up to a pixel off their edge
/// points, and this matters where two edges are about equally far), then climbs along
/// the edge. Pixels farther than `limit` from every piece skip the climb; their
/// distance is then too large, never too small.
fn solve(
    v: &[f32],
    w: usize,
    s: &Seeds,
    win: [usize; 4],
    edge: Edge,
    limit: f32,
    keep_nearest: bool,
) -> (Vec<f32>, Vec<u32>) {
    let [bx, by, bw, bh] = win;
    let ids = nearest_ids(s, win);
    let lim2 = if limit.is_finite() { (limit + 2.5) * (limit + 2.5) } else { f32::INFINITY };
    let mut d = vec![0.0f32; bw * bh];
    let mut nearest = if keep_nearest { vec![0u32; bw * bh] } else { Vec::new() };
    let mut rows: Vec<(&mut [f32], &mut [u32])> = if keep_nearest {
        d.chunks_mut(bw).zip(nearest.chunks_mut(bw)).collect()
    } else {
        d.chunks_mut(bw).zip(std::iter::repeat_with(|| &mut [][..])).collect()
    };
    par::chunks_mut(&mut rows, SOLVE_ROWS, |band, items| {
        for (i, (drow, nrow)) in items.iter_mut().enumerate() {
            let ly = band * SOLVE_ROWS + i;
            let y = by + ly;
            let py = y as f32 + 0.5;
            let r0 = &ids[ly.saturating_sub(1) * bw..][..bw];
            let r1 = &ids[ly * bw..][..bw];
            let r2 = &ids[(ly + 1).min(bh - 1) * bw..][..bw];
            let vrow = &v[y * w + bx..y * w + bx + bw];
            let mut prev = u32::MAX;
            for lx in 0..bw {
                let px = (bx + lx) as f32 + 0.5;
                let (xa, xb) = (lx.saturating_sub(1), (lx + 1).min(bw - 1));
                let c = [r0[xa], r0[lx], r0[xb], r1[xa], r1[xb], r2[xa], r2[lx], r2[xb]];
                let mut best = r1[lx];
                let mut bd = s.pts[best as usize].dist2(px, py);
                if !c.iter().all(|&k| k == best) {
                    for k in c {
                        if k != best {
                            let d = s.pts[k as usize].dist2(px, py);
                            if d < bd {
                                bd = d;
                                best = k;
                            }
                        }
                    }
                }
                let (d2, k) = if bd > lim2 { (bd, best) } else { climb(s, best, bd, prev, px, py) };
                prev = k;
                if keep_nearest {
                    nrow[lx] = k;
                }
                let e = d2.sqrt();
                drow[lx] = if edge.inside(vrow[lx]) { -e } else { e };
            }
        }
    });
    drop(rows);
    (d, nearest)
}

fn check(v: &[f32], w: usize, h: usize) {
    assert_eq!(v.len(), w * h, "distance: raster length must be width * height");
    assert!(w * h < u32::MAX as usize, "distance: grid too large for 32-bit indices");
}

/// Signed distance in pixels from every pixel center to the edge of the shape in `v`
/// (`w x h`): negative inside, positive outside, sub-pixel accurate. With no edge at
/// all every value is `-INFINITY` (all inside) or `INFINITY` (all outside).
pub fn signed_distance(v: &[f32], w: usize, h: usize, edge: Edge) -> Vec<f32> {
    check(v, w, h);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let s = pack(seeds(v, w, h, edge), h);
    if s.bbox.is_none() {
        return v.iter().map(|&a| if edge.inside(a) { f32::NEG_INFINITY } else { f32::INFINITY }).collect();
    }
    solve(v, w, &s, [0, 0, w, h], edge, f32::INFINITY, false).0
}

/// Distance in pixels from every pixel center to the shape in `v`: zero inside.
pub fn distance(v: &[f32], w: usize, h: usize, edge: Edge) -> Vec<f32> {
    let mut d = signed_distance(v, w, h, edge);
    par::chunks_mut(&mut d, 1 << 14, |_, c| c.iter_mut().for_each(|x| *x = x.max(0.0)));
    d
}

/// A signed distance field with each pixel's nearest piece of edge.
pub struct Sdf {
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
    /// Signed distance in pixels, negative inside.
    pub d: Vec<f32>,
    /// Index into `edges` of each pixel's nearest piece of edge (`u32::MAX` if none).
    pub nearest: Vec<u32>,
    /// The pieces of edge.
    pub edges: Vec<EdgePoint>,
}

/// [`signed_distance`] together with each pixel's nearest piece of edge, for effects
/// that need the edge's direction (miters, bevel lighting).
pub fn signed_distance_with_edges(v: &[f32], w: usize, h: usize, edge: Edge) -> Sdf {
    check(v, w, h);
    if w == 0 || h == 0 {
        return Sdf { w, h, d: Vec::new(), nearest: Vec::new(), edges: Vec::new() };
    }
    let s = pack(seeds(v, w, h, edge), h);
    if s.bbox.is_none() {
        let d = v.iter().map(|&a| if edge.inside(a) { f32::NEG_INFINITY } else { f32::INFINITY }).collect();
        return Sdf { w, h, d, nearest: vec![u32::MAX; w * h], edges: Vec::new() };
    }
    let (d, nearest) = solve(v, w, &s, [0, 0, w, h], edge, f32::INFINITY, true);
    Sdf { w, h, d, nearest, edges: s.pts }
}

/// A signed distance field computed only near the edge.
#[derive(Clone, Debug)]
pub struct Bounded {
    /// Left of the computed window, in pixels.
    pub x0: usize,
    /// Top of the computed window.
    pub y0: usize,
    /// Window width.
    pub bw: usize,
    /// Window height.
    pub bh: usize,
    /// Signed distance in pixels for the window (`bw * bh`, negative inside).
    pub data: Vec<f32>,
    /// Whether everything outside the window is inside the shape.
    pub exterior_inside: bool,
    /// True when the raster has no edge at all (and the window is empty).
    pub empty: bool,
}

impl Bounded {
    /// The signed distance at pixel `(x, y)`; outside the window, `-INFINITY` or
    /// `INFINITY` (it is at least the margin away from the edge there).
    #[inline]
    pub fn at(&self, x: usize, y: usize) -> f32 {
        if x >= self.x0 && y >= self.y0 && x < self.x0 + self.bw && y < self.y0 + self.bh {
            self.data[(y - self.y0) * self.bw + x - self.x0]
        } else if self.exterior_inside {
            f32::NEG_INFINITY
        } else {
            f32::INFINITY
        }
    }
}

/// Exact narrow-band signed distance for small `margin` (<= 8 px): each output row
/// reads only seeds from rows within `±r`, visiting every seed that could possibly be
/// within `margin` of any pixel in the row. Bit-exact for every pixel with
/// `|d| <= margin`, and `±INFINITY` (matching sign) where no seed is within reach.
fn solve_narrow_band(
    v: &[f32],
    w: usize,
    h: usize,
    rows: &[Vec<(u32, EdgePoint)>],
    win: [usize; 4],
    edge: Edge,
    margin: f32,
) -> Vec<f32> {
    let [bx, by, bw, bh] = win;
    let r = (margin.max(0.0) + 2.0).ceil() as usize;
    let m_eff = margin.max(0.0) + 0.55;
    let m_eff2 = m_eff * m_eff;
    let mut out = vec![f32::INFINITY; bw * bh];
    par::rows_mut(&mut out, bw, |ly, drow| {
        let y = by + ly;
        let py = y as f32 + 0.5;
        let sy0 = y.saturating_sub(r);
        let sy1 = (y + r + 1).min(h);
        for srow in &rows[sy0..sy1] {
            for &(_, p) in srow {
                let dy_abs = (py - p.y).abs();
                if dy_abs > m_eff {
                    continue;
                }
                let dy_eff = (dy_abs - HALF_PIECE).max(0.0);
                let rem2 = m_eff2 - dy_eff * dy_eff;
                if rem2 < 0.0 {
                    continue;
                }
                let x_reach = rem2.sqrt() + HALF_PIECE + 0.5;
                let gx0 = ((p.x - x_reach).floor() as isize).max(bx as isize) as usize;
                let gx1 = ((p.x + x_reach).ceil() as isize).min((bx + bw) as isize) as usize;
                if gx0 >= gx1 {
                    continue;
                }
                for x in gx0..gx1 {
                    let d2 = p.dist2(x as f32 + 0.5, py);
                    let slot = &mut drow[x - bx];
                    if d2 < *slot {
                        *slot = d2;
                    }
                }
            }
        }
        let vrow = &v[y * w + bx..y * w + bx + bw];
        for (o, &val) in drow.iter_mut().zip(vrow) {
            let e = if o.is_finite() { o.sqrt() } else { f32::INFINITY };
            *o = if edge.inside(val) { -e } else { e };
        }
    });
    out
}

/// [`signed_distance`] on the bounding box of the edge grown by `margin` pixels; every
/// pixel outside that window is at least `margin` from the edge. Cheaper when the
/// shape is small or only distances near the edge matter.
pub fn signed_distance_bounded(v: &[f32], w: usize, h: usize, edge: Edge, margin: f32) -> Bounded {
    check(v, w, h);
    let empty = |inside| Bounded { x0: 0, y0: 0, bw: 0, bh: 0, data: Vec::new(), exterior_inside: inside, empty: true };
    if w == 0 || h == 0 {
        return empty(false);
    }
    let rows = seeds(v, w, h, edge);
    let (mut sx0, mut sy0, mut sx1, mut sy1) = (usize::MAX, usize::MAX, 0usize, 0usize);
    for (y, r) in rows.iter().enumerate() {
        if let (Some(first), Some(last)) = (r.first(), r.last()) {
            sx0 = sx0.min(first.0 as usize);
            sx1 = sx1.max(last.0 as usize + 1);
            sy0 = sy0.min(y);
            sy1 = sy1.max(y + 1);
        }
    }
    if sx0 == usize::MAX {
        return empty(edge.inside(v[0]));
    }
    let pad = if margin.is_finite() { margin.max(0.0).ceil() as usize + 2 } else { w.max(h) };
    let (x0, y0) = (sx0.saturating_sub(pad), sy0.saturating_sub(pad));
    let (x1, y1) = ((sx1 + pad).min(w), (sy1 + pad).min(h));
    let exterior_inside = if x0 > 0 || y0 > 0 {
        edge.inside(v[0])
    } else if x1 < w || y1 < h {
        edge.inside(v[w * h - 1])
    } else {
        false
    };
    let win = [x0, y0, x1 - x0, y1 - y0];
    let data = if margin.is_finite() && margin <= 8.0 {
        solve_narrow_band(v, w, h, &rows, win, edge, margin)
    } else {
        let s = pack(rows, h);
        solve(v, w, &s, win, edge, margin, false).0
    };
    Bounded { x0, y0, bw: x1 - x0, bh: y1 - y0, data, exterior_inside, empty: false }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn brute(feat: &[bool], w: usize, x: usize, y: usize) -> f32 {
        let mut best = f32::INFINITY;
        for (i, _) in feat.iter().enumerate().filter(|(_, f)| **f) {
            let (dx, dy) = ((i % w) as f32 - x as f32, (i / w) as f32 - y as f32);
            best = best.min(dx * dx + dy * dy);
        }
        best
    }

    #[test]
    fn center_transforms_match_brute_force() {
        for &(w, h, m) in &[(37usize, 23usize, 41u64), (70, 140, 97), (130, 9, 13), (5, 3, 1000)] {
            let feat: Vec<bool> = (0..w * h).map(|i| crate::rng::hash1(5, i as i64).is_multiple_of(m)).collect();
            let d = edt_sq(w, h, |x, y| feat[y * w + x]);
            let (d2, idx) = edt_nearest(w, h, |x, y| feat[y * w + x]);
            for y in 0..h {
                for x in 0..w {
                    let b = brute(&feat, w, x, y);
                    assert_eq!(d[y * w + x], b, "edt_sq at {x},{y} of {w}x{h}");
                    assert_eq!(d2[y * w + x], b, "edt_nearest at {x},{y} of {w}x{h}");
                    if b.is_finite() {
                        let i = idx[y * w + x] as usize;
                        assert!(feat[i]);
                        let (dx, dy) = ((i % w) as f32 - x as f32, (i / w) as f32 - y as f32);
                        assert_eq!(dx * dx + dy * dy, b);
                    } else {
                        assert_eq!(idx[y * w + x], u32::MAX);
                    }
                }
            }
        }
    }

    #[test]
    fn wide_rows_pick_the_nearest_site_exactly() {
        // Breakpoints near x = 4097 are not representable in f32 sums of squares.
        let (w, h) = (4200, 5);
        let feat = |x: usize, y: usize| (x, y) == (4096, 1) || (x, y) == (4098, 2);
        let (d2, idx) = edt_nearest(w, h, feat);
        assert_eq!(d2[4098], 4.0);
        assert_eq!(idx[4098], (2 * w + 4098) as u32);
        assert_eq!(edt_sq(w, h, feat)[4098], 4.0);
    }

    #[test]
    fn transforms_do_not_depend_on_thread_count() {
        let (w, h) = (130, 97);
        let feat: Vec<bool> = (0..w * h).map(|i| crate::rng::hash1(9, i as i64).is_multiple_of(53)).collect();
        let a = par::with_threads(1, || edt_nearest(w, h, |x, y| feat[y * w + x]));
        let b = par::with_threads(4, || edt_nearest(w, h, |x, y| feat[y * w + x]));
        assert_eq!(a.0, b.0);
        assert_eq!(a.1, b.1);
        let cov = disc(w, h, 61.3, 47.8, 30.0);
        let s1 = par::with_threads(1, || signed_distance(&cov, w, h, Edge::Coverage));
        let s4 = par::with_threads(4, || signed_distance(&cov, w, h, Edge::Coverage));
        assert_eq!(s1, s4);
    }

    /// Box-filtered coverage of a disc, 16 x 16 samples per pixel, like a rasterizer.
    fn disc(w: usize, h: usize, cx: f32, cy: f32, r: f32) -> Vec<f32> {
        let mut c = vec![0.0; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut n = 0;
                for j in 0..16 {
                    for i in 0..16 {
                        let sx = x as f32 + (i as f32 + 0.5) / 16.0;
                        let sy = y as f32 + (j as f32 + 0.5) / 16.0;
                        if (sx - cx).powi(2) + (sy - cy).powi(2) <= r * r {
                            n += 1;
                        }
                    }
                }
                c[y * w + x] = n as f32 / 256.0;
            }
        }
        c
    }

    fn worst_error(sd: &[f32], w: usize, h: usize, truth: impl Fn(f32, f32) -> f32, band: f32) -> f32 {
        let mut worst = 0.0f32;
        for y in 0..h {
            for x in 0..w {
                let t = truth(x as f32 + 0.5, y as f32 + 0.5);
                if t.abs() < band {
                    worst = worst.max((sd[y * w + x] - t).abs());
                }
            }
        }
        worst
    }

    #[test]
    fn antialiased_disc_is_accurate() {
        let (w, h) = (96, 80);
        let (cx, cy, r) = (47.3, 39.6, 25.0);
        let sd = signed_distance(&disc(w, h, cx, cy, r), w, h, Edge::Coverage);
        let truth = |x: f32, y: f32| ((x - cx).powi(2) + (y - cy).powi(2)).sqrt() - r;
        let near = worst_error(&sd, w, h, truth, 2.0);
        let far = worst_error(&sd, w, h, truth, 30.0);
        assert!(near < 0.06, "near the edge {near}");
        assert!(far < 0.06, "within 30 px {far}");
    }

    #[test]
    fn two_shapes_meet_cleanly_between_them() {
        let (w, h) = (120, 90);
        let (a, b) = (disc(w, h, 37.3, 44.1, 20.0), disc(w, h, 83.6, 47.9, 17.5));
        let cov: Vec<f32> = a.iter().zip(&b).map(|(p, q)| (p + q).min(1.0)).collect();
        let sd = signed_distance(&cov, w, h, Edge::Coverage);
        let truth = |x: f32, y: f32| {
            let da = ((x - 37.3).powi(2) + (y - 44.1).powi(2)).sqrt() - 20.0;
            let db = ((x - 83.6).powi(2) + (y - 47.9).powi(2)).sqrt() - 17.5;
            da.min(db)
        };
        let worst = worst_error(&sd, w, h, truth, 40.0);
        assert!(worst < 0.06, "{worst}");
    }

    #[test]
    fn slanted_antialiased_edge_has_no_steps() {
        let (w, h) = (64, 64);
        let (nx, ny) = (0.8f32, 0.6f32);
        let c = 30.2f32;
        let mut cov = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                let mut n = 0;
                for j in 0..16 {
                    for i in 0..16 {
                        let (sx, sy) = (x as f32 + (i as f32 + 0.5) / 16.0, y as f32 + (j as f32 + 0.5) / 16.0);
                        n += usize::from(sx * nx + sy * ny <= c);
                    }
                }
                cov[y * w + x] = n as f32 / 256.0;
            }
        }
        let sd = signed_distance(&cov, w, h, Edge::Coverage);
        // Only where the nearest point of the line lies well inside the image.
        let truth = |x: f32, y: f32| {
            let t = x * nx + y * ny - c;
            let (fx, fy) = (x - nx * t, y - ny * t);
            if (4.0..60.0).contains(&fx) && (4.0..60.0).contains(&fy) { t } else { f32::INFINITY }
        };
        let worst = worst_error(&sd, w, h, truth, 20.0);
        assert!(worst < 0.05, "{worst}");
    }

    #[test]
    fn hard_pixel_square_measures_to_its_corner() {
        // One opaque pixel at (1, 1): the diagonal neighbor is sqrt(1/2) from its corner.
        let mut a = vec![0.0f32; 16];
        a[5] = 1.0;
        let sd = signed_distance(&a, 4, 4, Edge::Coverage);
        assert!((sd[0] - 0.5f32.sqrt()).abs() < 1e-3, "{}", sd[0]);
        assert!((sd[1] - 0.5).abs() < 1e-3 && (sd[4] - 0.5).abs() < 1e-3);
        assert!(sd[5] < 0.0);
        // A hard square: inside its center, half a pixel per pixel to the side.
        let (w, h) = (40, 40);
        let mut b = vec![0.0f32; w * h];
        for y in 10..30 {
            for x in 10..30 {
                b[y * w + x] = 1.0;
            }
        }
        let sd = signed_distance(&b, w, h, Edge::Coverage);
        assert!((sd[20 * w + 20] + 9.5).abs() < 1e-3, "{}", sd[20 * w + 20]);
        assert!((sd[20 * w + 5] - 4.5).abs() < 1e-3);
        assert!((sd[5 * w + 5] - 40.5f32.sqrt()).abs() < 1e-3);
    }

    #[test]
    fn coverage_round_trips() {
        for &(nx, ny) in &[
            (1.0f32, 0.0f32),
            (0.8, 0.6),
            (std::f32::consts::FRAC_1_SQRT_2, std::f32::consts::FRAC_1_SQRT_2),
            (0.28, 0.96),
        ] {
            for k in 1..20 {
                let a = k as f32 / 20.0;
                let s = coverage_offset(a, nx, ny);
                assert!((coverage_at(s, nx, ny) - a).abs() < 1e-4, "{nx},{ny} {a}");
            }
        }
    }

    #[test]
    fn soft_ramps_cross_halfway() {
        // Between full pixels, a two-pixel ramp is soft, not a crisp edge.
        let sd = signed_distance(&[1.0, 1.0, 0.75, 0.25, 0.0, 0.0], 6, 1, Edge::Coverage);
        assert!((sd[2] + 0.5).abs() < 1e-4 && (sd[3] - 0.5).abs() < 1e-4, "{sd:?}");
        let sd = signed_distance(&[0.75, 0.25], 2, 1, Edge::Coverage);
        assert!((sd[0] + 0.5).abs() < 1e-4 && (sd[1] - 0.5).abs() < 1e-4, "{sd:?}");
        // A wide ramp: 0.1 per pixel, crossing 0.5 halfway between pixels 5 and 6.
        let v: Vec<f32> = (0..12).map(|x| (1.05 - 0.1 * x as f32).clamp(0.0, 1.0)).collect();
        let sd = signed_distance(&v, 12, 1, Edge::Coverage);
        for (x, d) in sd.iter().enumerate() {
            assert!((d - (x as f32 + 0.5 - 6.0)).abs() < 1e-3, "{x}: {d}");
        }
    }

    #[test]
    fn level_sets_of_smooth_functions() {
        let (w, h) = (80, 70);
        let (cx, cy, r) = (40.4f32, 33.1f32, 21.0f32);
        let v: Vec<f32> = (0..w * h)
            .map(|i| {
                let (x, y) = ((i % w) as f32 + 0.5, (i / w) as f32 + 0.5);
                (-((x - cx).powi(2) + (y - cy).powi(2)) / 400.0).exp()
            })
            .collect();
        let t = (-(r * r) / 400.0f32).exp();
        let sd = signed_distance(&v, w, h, Edge::Level(t));
        let worst = worst_error(&sd, w, h, |x, y| ((x - cx).powi(2) + (y - cy).powi(2)).sqrt() - r, 25.0);
        assert!(worst < 0.1, "{worst}");
    }

    #[test]
    fn bounded_matches_full_near_the_edge() {
        let (w, h) = (120, 90);
        let cov = disc(w, h, 40.0, 50.0, 12.0);
        let full = signed_distance(&cov, w, h, Edge::Coverage);
        let b = signed_distance_bounded(&cov, w, h, Edge::Coverage, 6.0);
        assert!(!b.empty && b.bw < w && b.bh < h);
        for y in 0..h {
            for x in 0..w {
                let f = full[y * w + x];
                let v = b.at(x, y);
                if f.abs() <= 6.0 {
                    assert_eq!(v, f, "{x},{y}");
                } else {
                    assert!(v.abs() >= 6.0 && v.signum() == f.signum(), "{x},{y}: {v} {f}");
                }
            }
        }
        let none = signed_distance_bounded(&[1.0; 12], 4, 3, Edge::Coverage, 3.0);
        assert!(none.empty && none.exterior_inside && none.at(1, 1) == f32::NEG_INFINITY);
    }

    #[test]
    fn empty_and_full() {
        assert!(signed_distance(&[0.0; 12], 4, 3, Edge::Coverage).iter().all(|&v| v == f32::INFINITY));
        assert!(signed_distance(&[1.0; 12], 4, 3, Edge::Coverage).iter().all(|&v| v == f32::NEG_INFINITY));
        assert!(distance(&[1.0; 12], 4, 3, Edge::Coverage).iter().all(|&v| v == 0.0));
        assert!(edt_sq(0, 5, |_, _| true).is_empty());
    }
}
