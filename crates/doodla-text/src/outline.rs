//! Glyph outlines and text as paths, in document units.

use crate::layout::Layout;
use crate::merge::{Loop, merge_contours};
use crate::shape::{FontInst, Shaped};
use harfrust::GlyphId;
use harfrust::font::glyph::outline::{DrawMemory, DrawOptions, PathSink};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, OnceLock};

/// One path command. Points are `(x, y)` in the path's units.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Cmd {
    /// Start a contour.
    Move([f64; 2]),
    /// Straight segment.
    Line([f64; 2]),
    /// Quadratic curve: control, end.
    Quad([f64; 2], [f64; 2]),
    /// Cubic curve: control, control, end.
    Cubic([f64; 2], [f64; 2], [f64; 2]),
    /// Close the contour.
    Close,
}

/// A 2D affine transform `[a, b, c, d, e, f]`: `x' = a x + c y + e`, `y' = b x + d y + f`
/// (the canvas convention).
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Affine(pub [f64; 6]);

impl Affine {
    /// The identity.
    pub const IDENTITY: Affine = Affine([1.0, 0.0, 0.0, 1.0, 0.0, 0.0]);

    /// Applies the transform to a point.
    #[inline]
    pub fn apply(&self, p: [f64; 2]) -> [f64; 2] {
        let [a, b, c, d, e, f] = self.0;
        [a * p[0] + c * p[1] + e, b * p[0] + d * p[1] + f]
    }

    /// `self` after `other` (apply `other` first).
    pub fn then(&self, other: &Affine) -> Affine {
        let [a, b, c, d, e, f] = other.0;
        let [a2, b2, c2, d2, e2, f2] = self.0;
        Affine([
            a2 * a + c2 * b,
            b2 * a + d2 * b,
            a2 * c + c2 * d,
            b2 * c + d2 * d,
            a2 * e + c2 * f + e2,
            b2 * e + d2 * f + f2,
        ])
    }

    /// How much the transform scales lengths, on average.
    pub fn scale(&self) -> f64 {
        let [a, b, c, d, _, _] = self.0;
        (a * d - b * c).abs().sqrt()
    }
}

/// A path: a list of contours drawn with the nonzero rule.
#[derive(Clone, Debug, Default, PartialEq)]
pub struct Path {
    /// Commands.
    pub cmds: Vec<Cmd>,
}

impl Path {
    /// Appends `other` transformed by `t`.
    pub fn extend_transformed(&mut self, other: &[Cmd], t: &Affine) {
        self.cmds.extend(other.iter().map(|c| match *c {
            Cmd::Move(p) => Cmd::Move(t.apply(p)),
            Cmd::Line(p) => Cmd::Line(t.apply(p)),
            Cmd::Quad(a, p) => Cmd::Quad(t.apply(a), t.apply(p)),
            Cmd::Cubic(a, b, p) => Cmd::Cubic(t.apply(a), t.apply(b), t.apply(p)),
            Cmd::Close => Cmd::Close,
        }));
    }

    /// Bounds of the control points `(x0, y0, x1, y1)`, or `None` when empty.
    pub fn control_bounds(&self) -> Option<[f64; 4]> {
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        let mut add = |p: [f64; 2]| {
            b[0] = b[0].min(p[0]);
            b[1] = b[1].min(p[1]);
            b[2] = b[2].max(p[0]);
            b[3] = b[3].max(p[1]);
        };
        for c in &self.cmds {
            match *c {
                Cmd::Move(p) | Cmd::Line(p) => add(p),
                Cmd::Quad(a, p) => {
                    add(a);
                    add(p)
                }
                Cmd::Cubic(a, bb, p) => {
                    add(a);
                    add(bb);
                    add(p)
                }
                Cmd::Close => {}
            }
        }
        (b[0] <= b[2]).then_some(b)
    }

    /// The contours as polylines, curves flattened to within `tolerance`.
    pub fn flatten(&self, tolerance: f64) -> Vec<Vec<[f64; 2]>> {
        let mut out: Vec<Vec<[f64; 2]>> = Vec::new();
        let mut cur: Vec<[f64; 2]> = Vec::new();
        let mut last = [0.0, 0.0];
        let mut start = [0.0, 0.0];
        let tol = tolerance.max(1e-6);
        for c in &self.cmds {
            match *c {
                Cmd::Move(p) => {
                    if cur.len() > 1 {
                        out.push(std::mem::take(&mut cur));
                    }
                    cur.clear();
                    cur.push(p);
                    last = p;
                    start = p;
                }
                Cmd::Line(p) => {
                    cur.push(p);
                    last = p;
                }
                Cmd::Quad(a, p) => {
                    let dd = ((last[0] - 2.0 * a[0] + p[0]).powi(2) + (last[1] - 2.0 * a[1] + p[1]).powi(2)).sqrt();
                    let n = ((dd / (8.0 * tol)).sqrt().ceil() as usize).clamp(1, 64);
                    for i in 1..=n {
                        let t = i as f64 / n as f64;
                        let mt = 1.0 - t;
                        cur.push([
                            mt * mt * last[0] + 2.0 * mt * t * a[0] + t * t * p[0],
                            mt * mt * last[1] + 2.0 * mt * t * a[1] + t * t * p[1],
                        ]);
                    }
                    last = p;
                }
                Cmd::Cubic(a, b, p) => {
                    let d1 = ((last[0] - 2.0 * a[0] + b[0]).powi(2) + (last[1] - 2.0 * a[1] + b[1]).powi(2)).sqrt();
                    let d2 = ((a[0] - 2.0 * b[0] + p[0]).powi(2) + (a[1] - 2.0 * b[1] + p[1]).powi(2)).sqrt();
                    let dd = d1.max(d2);
                    let n = ((6.0 * dd / (8.0 * tol)).sqrt().ceil() as usize).clamp(1, 96);
                    for i in 1..=n {
                        let t = i as f64 / n as f64;
                        let mt = 1.0 - t;
                        let (w0, w1, w2, w3) = (mt * mt * mt, 3.0 * mt * mt * t, 3.0 * mt * t * t, t * t * t);
                        cur.push([
                            w0 * last[0] + w1 * a[0] + w2 * b[0] + w3 * p[0],
                            w0 * last[1] + w1 * a[1] + w2 * b[1] + w3 * p[1],
                        ]);
                    }
                    last = p;
                }
                Cmd::Close => {
                    if cur.last() != Some(&start) && !cur.is_empty() {
                        cur.push(start);
                    }
                    if cur.len() > 1 {
                        out.push(std::mem::take(&mut cur));
                    }
                    last = start;
                }
            }
        }
        if cur.len() > 1 {
            out.push(cur);
        }
        out
    }
}

/// Collects outline commands in ems, y up.
struct Sink {
    cmds: Vec<Cmd>,
    em: f64,
}

impl PathSink for Sink {
    fn move_to(&mut self, x: f32, y: f32) {
        self.cmds.push(Cmd::Move([x as f64 * self.em, y as f64 * self.em]));
    }
    fn line_to(&mut self, x: f32, y: f32) {
        self.cmds.push(Cmd::Line([x as f64 * self.em, y as f64 * self.em]));
    }
    fn quad_to(&mut self, cx0: f32, cy0: f32, x: f32, y: f32) {
        let e = self.em;
        self.cmds.push(Cmd::Quad([cx0 as f64 * e, cy0 as f64 * e], [x as f64 * e, y as f64 * e]));
    }
    fn curve_to(&mut self, cx0: f32, cy0: f32, cx1: f32, cy1: f32, x: f32, y: f32) {
        let e = self.em;
        self.cmds.push(Cmd::Cubic(
            [cx0 as f64 * e, cy0 as f64 * e],
            [cx1 as f64 * e, cy1 as f64 * e],
            [x as f64 * e, y as f64 * e],
        ));
    }
    fn close(&mut self) {
        self.cmds.push(Cmd::Close);
    }
}

type OutlineMap = HashMap<(u64, u32), Arc<Vec<Cmd>>>;
type FlatContours = Vec<Vec<[f64; 2]>>;
type FlatMap = HashMap<(u64, u32, u64), Arc<FlatContours>>;
type MergedMap = HashMap<(u64, u32, u64), Arc<Vec<Loop>>>;
type InkBoundsMap = HashMap<(u64, u32, bool), Option<[f64; 4]>>;

/// Process-wide cache of raw glyph outlines in ems (y up), keyed by `(inst_id, gid)`.
fn global_outline(fi: &FontInst, gid: u32) -> Arc<Vec<Cmd>> {
    static CACHE: OnceLock<Mutex<OutlineMap>> = OnceLock::new();
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let key = (fi.inst_id, gid);
    if fi.inst_id != 0 {
        if let Ok(map) = cache.lock() {
            if let Some(hit) = map.get(&key) {
                return hit.clone();
            }
        }
    }
    let mut sink = Sink { cmds: Vec::new(), em: fi.em as f64 };
    if let Some(g) = fi.font.outline_glyphs().get(GlyphId::new(gid)) {
        let _ = g.draw(&DrawOptions::new(), DrawMemory::Scratch, &mut sink);
    }
    if fi.synth_bold > 0.0 {
        embolden(&mut sink.cmds, fi.synth_bold as f64);
    }
    let out = Arc::new(sink.cmds);
    if fi.inst_id != 0 {
        if let Ok(mut map) = cache.lock() {
            if map.len() >= 8192 {
                map.clear();
            }
            map.insert(key, out.clone());
        }
    }
    out
}

/// Process-wide cache of flattened em-space contours, keyed by `(inst_id, gid, tol_em.to_bits())`.
pub fn cached_flat_em(
    insts: &[FontInst],
    inst: u16,
    gid: u32,
    tol_em: f64,
    cache: &mut OutlineCache,
) -> Arc<FlatContours> {
    static CACHE: OnceLock<Mutex<FlatMap>> = OnceLock::new();
    let fi = &insts[inst as usize];
    let key = (fi.inst_id, gid, tol_em.to_bits());
    let global = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if fi.inst_id != 0 {
        if let Ok(map) = global.lock() {
            if let Some(hit) = map.get(&key) {
                return hit.clone();
            }
        }
    }
    let cmds = cache.get(insts, inst, gid);
    let flat = Arc::new(Path { cmds: (*cmds).clone() }.flatten(tol_em));
    if fi.inst_id != 0 {
        if let Ok(mut map) = global.lock() {
            if map.len() >= 8192 {
                map.clear();
            }
            map.insert(key, flat.clone());
        }
    }
    flat
}

/// Process-wide cache of merged em-space stroke loops for a single glyph, keyed by
/// `(inst_id, gid, tol_em.to_bits())`.
pub fn cached_merged_em(fi: &FontInst, gid: u32, tol_em: f64, flat: &[Vec<[f64; 2]>]) -> Arc<Vec<Loop>> {
    static CACHE: OnceLock<Mutex<MergedMap>> = OnceLock::new();
    let key = (fi.inst_id, gid, tol_em.to_bits());
    let global = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if fi.inst_id != 0 {
        if let Ok(map) = global.lock() {
            if let Some(hit) = map.get(&key) {
                return hit.clone();
            }
        }
    }
    let merged = Arc::new(merge_contours(flat));
    if fi.inst_id != 0 {
        if let Ok(mut map) = global.lock() {
            if map.len() >= 4096 {
                map.clear();
            }
            map.insert(key, merged.clone());
        }
    }
    merged
}

/// Em-space ink bounds `[min_x, min_y, max_x, max_y]` (y up, with `synth_italic`
/// applied when set), flattened at `0.002` em and cached process-wide.
pub fn layout_ink_bounds(shaped: &Shaped, layout: &Layout) -> Option<(f64, f64, f64, f64)> {
    static CACHE: OnceLock<Mutex<InkBoundsMap>> = OnceLock::new();
    let global = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    let mut local = OutlineCache::default();
    let s = layout.size;
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for g in &layout.glyphs {
        let fi = &shaped.insts[g.inst as usize];
        let key = (fi.inst_id, g.gid, fi.synth_italic);
        let gb = if fi.inst_id != 0 { global.lock().ok().and_then(|m| m.get(&key).copied()) } else { None };
        let gb = match gb {
            Some(v) => v,
            None => {
                let cmds = local.get(&shaped.insts, g.inst, g.gid);
                let k = if fi.synth_italic { SYNTH_SLANT } else { 0.0 };
                let mut eb = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
                for c in (Path { cmds: (*cmds).clone() }).flatten(0.002) {
                    for p in c {
                        let px = p[0] + k * p[1];
                        let py = p[1];
                        eb[0] = eb[0].min(px);
                        eb[1] = eb[1].min(py);
                        eb[2] = eb[2].max(px);
                        eb[3] = eb[3].max(py);
                    }
                }
                let val = (eb[0] <= eb[2]).then_some(eb);
                if fi.inst_id != 0 {
                    if let Ok(mut map) = global.lock() {
                        if map.len() >= 8192 {
                            map.clear();
                        }
                        map.insert(key, val);
                    }
                }
                val
            }
        };
        if let Some([x0, y0, x1, y1]) = gb {
            b[0] = b[0].min(g.x + s * x0);
            b[1] = b[1].min(g.y - s * y1);
            b[2] = b[2].max(g.x + s * x1);
            b[3] = b[3].max(g.y - s * y0);
        }
    }
    (b[0] <= b[2]).then(|| (b[0], b[1], b[2] - b[0], b[3] - b[1]))
}

/// Glyph outlines in ems (y up), cached per font instance and glyph for one call,
/// backed by the process-wide outline cache.
#[derive(Default)]
pub struct OutlineCache {
    map: HashMap<(u16, u32), Arc<Vec<Cmd>>>,
}

impl OutlineCache {
    /// The outline of `gid` in instance `inst`, in ems with y up.
    pub fn get(&mut self, insts: &[FontInst], inst: u16, gid: u32) -> Arc<Vec<Cmd>> {
        self.map.entry((inst, gid)).or_insert_with(|| global_outline(&insts[inst as usize], gid)).clone()
    }
}

/// Thickens an outline (in ems, y up) by `strength`: every contour moves outward by
/// half of it along the corner bisectors, holes shrink, and the glyph then shifts
/// right by half so its left side bearing stays and it grows to the right, as its
/// advance does. Used to fake a bold a family lacks.
pub fn embolden(cmds: &mut [Cmd], strength: f64) {
    // Every point of each contour, control points included, in drawing order.
    let mut contours: Vec<Vec<(usize, usize)>> = Vec::new();
    let mut cur: Vec<(usize, usize)> = Vec::new();
    for (i, c) in cmds.iter().enumerate() {
        match c {
            Cmd::Move(_) => {
                if !cur.is_empty() {
                    contours.push(std::mem::take(&mut cur));
                }
                cur.push((i, 0));
            }
            Cmd::Line(_) => cur.push((i, 0)),
            Cmd::Quad(..) => {
                cur.push((i, 0));
                cur.push((i, 1));
            }
            Cmd::Cubic(..) => {
                cur.push((i, 0));
                cur.push((i, 1));
                cur.push((i, 2));
            }
            Cmd::Close => {}
        }
    }
    if !cur.is_empty() {
        contours.push(cur);
    }
    let get = |cmds: &[Cmd], (i, k): (usize, usize)| -> [f64; 2] {
        match cmds[i] {
            Cmd::Move(p) | Cmd::Line(p) => p,
            Cmd::Quad(a, p) => [a, p][k],
            Cmd::Cubic(a, b, p) => [a, b, p][k],
            Cmd::Close => [0.0, 0.0],
        }
    };
    // Orientation of the whole glyph: outer contours run counterclockwise (y up) when
    // the total signed area is positive.
    let mut area = 0.0;
    for c in &contours {
        let n = c.len();
        for j in 0..n {
            let (p, q) = (get(cmds, c[j]), get(cmds, c[(j + 1) % n]));
            area += p[0] * q[1] - q[0] * p[1];
        }
    }
    let o = if area >= 0.0 { 1.0 } else { -1.0 };
    let d = 0.5 * strength;
    let mut moved: Vec<((usize, usize), [f64; 2])> = Vec::new();
    for c in &contours {
        let pts: Vec<[f64; 2]> = c.iter().map(|&r| get(cmds, r)).collect();
        // Drop a closing point that repeats the first.
        let mut n = pts.len();
        if n > 1 && (pts[0][0] - pts[n - 1][0]).abs() + (pts[0][1] - pts[n - 1][1]).abs() < 1e-12 {
            n -= 1;
        }
        if n < 2 {
            continue;
        }
        let dir = |a: [f64; 2], b: [f64; 2]| -> Option<[f64; 2]> {
            let (x, y) = (b[0] - a[0], b[1] - a[1]);
            let l = x.hypot(y);
            (l > 1e-12).then(|| [x / l, y / l])
        };
        for j in 0..pts.len() {
            let jj = j % n;
            let p = pts[jj];
            // Nearest distinct neighbors.
            let mut pi = (jj + n - 1) % n;
            let mut din = dir(pts[pi], p);
            let mut guard = 0;
            while din.is_none() && guard < n {
                pi = (pi + n - 1) % n;
                din = dir(pts[pi], p);
                guard += 1;
            }
            let mut ni = (jj + 1) % n;
            let mut dout = dir(p, pts[ni]);
            guard = 0;
            while dout.is_none() && guard < n {
                ni = (ni + 1) % n;
                dout = dir(p, pts[ni]);
                guard += 1;
            }
            let (Some(a), Some(b)) = (din, dout) else { continue };
            // Outward normals: right of travel for counterclockwise outer contours.
            let na = [o * a[1], -o * a[0]];
            let nb = [o * b[1], -o * b[0]];
            let cos = (na[0] * nb[0] + na[1] * nb[1]).max(-0.75);
            let k = d / (1.0 + cos);
            let shift = [(na[0] + nb[0]) * k, (na[1] + nb[1]) * k];
            moved.push((c[j], [p[0] + shift[0] + d, p[1] + shift[1]]));
        }
    }
    for ((i, k), p) in moved {
        match &mut cmds[i] {
            Cmd::Move(q) | Cmd::Line(q) => *q = p,
            Cmd::Quad(a, q) => {
                if k == 0 {
                    *a = p
                } else {
                    *q = p
                }
            }
            Cmd::Cubic(a, b, q) => match k {
                0 => *a = p,
                1 => *b = p,
                _ => *q = p,
            },
            Cmd::Close => {}
        }
    }
}

/// The slant used to fake an italic.
pub const SYNTH_SLANT: f64 = 0.2;

/// The transform that puts one glyph (outline in ems, y up) on the page at `(x, y)`
/// at `size`, then applies `t`.
pub fn glyph_transform(x: f64, y: f64, size: f64, slant: bool, t: &Affine) -> Affine {
    let k = if slant { SYNTH_SLANT } else { 0.0 };
    t.then(&Affine([size, 0.0, k * size, -size, x, y]))
}

/// The outlines of every glyph of a layout, one path per glyph, transformed by `t`.
pub fn glyph_paths(shaped: &Shaped, layout: &Layout, t: &Affine, cache: &mut OutlineCache) -> Vec<Path> {
    layout
        .glyphs
        .iter()
        .map(|g| {
            let cmds = cache.get(&shaped.insts, g.inst, g.gid);
            let slant = shaped.insts[g.inst as usize].synth_italic;
            let gt = glyph_transform(g.x, g.y, layout.size, slant, t);
            let mut p = Path::default();
            p.extend_transformed(&cmds, &gt);
            p
        })
        .collect()
}

/// All glyphs of a layout as one path, transformed by `t`.
pub fn text_path(shaped: &Shaped, layout: &Layout, t: &Affine, cache: &mut OutlineCache) -> Path {
    let mut p = Path::default();
    for g in &layout.glyphs {
        let cmds = cache.get(&shaped.insts, g.inst, g.gid);
        let slant = shaped.insts[g.inst as usize].synth_italic;
        let gt = glyph_transform(g.x, g.y, layout.size, slant, t);
        p.extend_transformed(&cmds, &gt);
    }
    p
}

/// Ink bounds `(x, y, w, h)` of a path (from flattened contours), or `None` when empty.
pub fn ink_bounds(path: &Path, tolerance: f64) -> Option<(f64, f64, f64, f64)> {
    let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
    for c in path.flatten(tolerance) {
        for p in c {
            b[0] = b[0].min(p[0]);
            b[1] = b[1].min(p[1]);
            b[2] = b[2].max(p[0]);
            b[3] = b[3].max(p[1]);
        }
    }
    (b[0] <= b[2]).then(|| (b[0], b[1], b[2] - b[0], b[3] - b[1]))
}
