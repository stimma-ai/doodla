//! A grown branching structure and its conversion to tapered polylines.
//!
//! Every branching generator in this family (space colonization, aggregation,
//! L-systems, lightning, frost) builds a [`Tree`]: nodes with a parent and the moment
//! they grew. [`Tree::lines`] then keeps the part grown by progress `t`, gives every
//! node a width by the pipe model (a branch is as thick as the tips it feeds), and
//! splits the tree into polylines that follow the main axis through each fork, so
//! each line can be drawn as one tapered stroke.

use doodla_core::op::{Array, Value, check_count};
use doodla_core::{Error, Result};

/// No parent.
pub const ROOT: u32 = u32::MAX;

/// One node.
#[derive(Clone, Copy, Debug)]
pub struct Node {
    /// Position in document units.
    pub p: [f64; 2],
    /// Parent index, or [`ROOT`].
    pub parent: u32,
    /// When it grew, 0..1.
    pub birth: f32,
    /// Extra width factor (1 for ordinary nodes; lightning's main channel is wider).
    pub weight: f32,
    /// On the main line: a fork continues along this child before any other, whatever
    /// the tip counts (lightning's channel to the strike point).
    pub main: bool,
}

/// A branching structure.
#[derive(Clone, Debug, Default)]
pub struct Tree {
    /// Nodes; a parent always comes before its children.
    pub nodes: Vec<Node>,
}

/// How widths are assigned.
#[derive(Clone, Copy, Debug)]
pub struct Widths {
    /// Width at the thickest root, document units.
    pub root: f64,
    /// Width at the tips, document units.
    pub tip: f64,
    /// Pipe-model exponent: 2 keeps cross-section area, higher thins faster toward the root.
    pub exponent: f64,
}

/// A polyline with a width per point.
pub type Line = Vec<[f64; 3]>;

impl Tree {
    /// Adds a node and returns its index.
    pub fn push(&mut self, p: [f64; 2], parent: u32, birth: f32) -> u32 {
        self.nodes.push(Node { p, parent, birth, weight: 1.0, main: false });
        (self.nodes.len() - 1) as u32
    }

    /// Number of segments (nodes with a parent).
    pub fn segments(&self) -> usize {
        self.nodes.iter().filter(|n| n.parent != ROOT).count()
    }

    /// Clears `alive` for side twigs shorter than `min` segments (spurs), keeping the
    /// longest child at every fork.
    fn prune(&self, alive: &mut [bool], min: u32) {
        let n = self.nodes.len();
        let mut height = vec![0u32; n];
        let mut tallest = vec![u32::MAX; n];
        for i in (0..n).rev() {
            if !alive[i] {
                continue;
            }
            let p = self.nodes[i].parent;
            if p != ROOT && alive[p as usize] {
                let p = p as usize;
                let h = height[i] + 1;
                if tallest[p] == u32::MAX || h > height[p] || (h == height[p] && (i as u32) < tallest[p]) {
                    height[p] = height[p].max(h);
                    tallest[p] = i as u32;
                }
            }
        }
        for i in 0..n {
            let p = self.nodes[i].parent;
            if p == ROOT || !alive[i] {
                continue;
            }
            let p = p as usize;
            if !alive[p] || (tallest[p] != i as u32 && height[i] + 1 < min) {
                alive[i] = false;
            }
        }
    }

    /// Tips fed by every node.
    pub fn tip_counts(&self) -> Vec<f64> {
        let n = self.nodes.len();
        let mut kids = vec![0u32; n];
        for nd in &self.nodes {
            if nd.parent != ROOT {
                kids[nd.parent as usize] += 1;
            }
        }
        let mut tips: Vec<f64> = kids.iter().map(|&k| if k == 0 { 1.0 } else { 0.0 }).collect();
        for i in (0..n).rev() {
            let p = self.nodes[i].parent;
            if p != ROOT {
                tips[p as usize] += tips[i];
            }
        }
        tips
    }

    /// Adds short side twigs along the thin outer branches: about one every `every`
    /// units of branch, `len` long, leaving at `angle` (radians) to alternate sides,
    /// with a smaller twig on each when `levels` is 2. Only branches feeding at most
    /// `max_tips` tips get twigs. `bend` pulls twigs toward a direction (unit vector
    /// times strength).
    pub fn add_twigs(
        &mut self,
        every: f64,
        len: f64,
        angle: f64,
        max_tips: f64,
        levels: u32,
        bend: [f64; 2],
        seed: u64,
    ) {
        use doodla_core::rng::{hash2, unit_f64};
        let tips = self.tip_counts();
        let n0 = self.nodes.len();
        for i in 0..n0 {
            let nd = self.nodes[i];
            if nd.parent == ROOT || tips[i] > max_tips {
                continue;
            }
            let q = self.nodes[nd.parent as usize].p;
            let (dx, dy) = (nd.p[0] - q[0], nd.p[1] - q[1]);
            let seg = (dx * dx + dy * dy).sqrt();
            if seg < 1e-9 {
                continue;
            }
            let h = hash2(seed, i as i64, 3);
            if unit_f64(h) > seg / every {
                continue;
            }
            let side = if h & (1 << 40) != 0 { 1.0 } else { -1.0 };
            let a = side * angle * (0.75 + 0.5 * unit_f64(h.rotate_left(17)));
            let dir = [dx / seg, dy / seg];
            let l = len * (0.55 + 0.7 * unit_f64(h.rotate_left(31)));
            self.twig(i as u32, dir, a, l, levels, bend, h);
        }
    }

    fn twig(&mut self, from: u32, dir: [f64; 2], turn: f64, len: f64, levels: u32, bend: [f64; 2], h: u64) {
        use doodla_core::rng::unit_f64;
        let steps = 4;
        let (s, c) = turn.sin_cos();
        let mut d = [dir[0] * c - dir[1] * s, dir[0] * s + dir[1] * c];
        let mut at = from;
        let birth0 = self.nodes[from as usize].birth;
        let curl = (unit_f64(h.rotate_left(7)) - 0.5) * 0.3;
        let mut mid = from;
        for k in 0..steps {
            let (s, c) = curl.sin_cos();
            d = [d[0] * c - d[1] * s + bend[0] * 0.25, d[0] * s + d[1] * c + bend[1] * 0.25];
            let m = (d[0] * d[0] + d[1] * d[1]).sqrt().max(1e-12);
            d = [d[0] / m, d[1] / m];
            let p = self.nodes[at as usize].p;
            let q = [p[0] + d[0] * len / steps as f64, p[1] + d[1] * len / steps as f64];
            at = self.push(q, at, birth0 + 0.02 * (k + 1) as f32);
            if k == 1 {
                mid = at;
            }
        }
        if levels > 1 {
            self.twig(mid, d, -turn.signum() * turn.abs().max(0.5), len * 0.5, levels - 1, bend, h.rotate_left(23));
        }
    }

    /// Sets birth times to each node's rank in growth order (ties keep their order), so
    /// progress `t` reveals an even share of the nodes.
    pub fn births_by_rank(&mut self) {
        let n = self.nodes.len();
        let mut order: Vec<usize> = (0..n).collect();
        order.sort_by(|&a, &b| self.nodes[a].birth.total_cmp(&self.nodes[b].birth).then(a.cmp(&b)));
        let d = (n.max(2) - 1) as f32;
        for (rank, i) in order.into_iter().enumerate() {
            self.nodes[i].birth = rank as f32 / d;
        }
    }

    /// Rescales birth times to 0..1 in growth order.
    pub fn normalize_births(&mut self) {
        let hi = self.nodes.iter().map(|n| n.birth).fold(0.0f32, f32::max);
        if hi > 0.0 {
            self.nodes.iter_mut().for_each(|n| n.birth /= hi);
        }
    }

    /// The structure grown by progress `t` as tapered polylines `[x, y, width]`.
    /// `smooth` rounds the corners (Chaikin passes) without moving forks or tips.
    /// Side twigs shorter than `min_twig` segments are left out.
    ///
    /// The fully grown lines are built first (widths, main axes and pruning all come
    /// from the whole structure), then each line is cut where its growth reaches `t`,
    /// with the growing tip interpolated along its segment. So a part-grown result is
    /// always a prefix of the fully grown one, lines keep their order as `t` rises
    /// (new lines are appended), and a sequence of `t` values grows smoothly.
    pub fn lines(&self, t: f64, w: Widths, smooth: u32, min_twig: u32) -> Result<Vec<Line>> {
        let (full, last) = self.grown_lines(w, smooth, min_twig)?;
        Ok(reveal(&full, t, last))
    }

    /// Every line of the fully grown structure with a birth time per point, sorted by
    /// when each line starts growing, and the latest birth.
    pub fn grown_lines(&self, w: Widths, smooth: u32, min_twig: u32) -> Result<(Vec<TimedLine>, f32)> {
        let n = self.nodes.len();
        if n == 0 {
            return Ok((Vec::new(), 0.0));
        }
        let mut alive = vec![true; n];
        if min_twig > 0 {
            self.prune(&mut alive, min_twig);
        }
        // A node never shows before its parent: births rise along every branch.
        let mut birth = vec![0.0f32; n];
        for (i, nd) in self.nodes.iter().enumerate() {
            let own = if nd.birth.is_finite() { nd.birth.max(0.0) } else { 0.0 };
            birth[i] =
                if nd.parent != ROOT && (nd.parent as usize) < i { own.max(birth[nd.parent as usize]) } else { own };
        }
        let mut tips = vec![0.0f64; n];
        let mut kids: Vec<Vec<u32>> = vec![Vec::new(); n];
        for (i, nd) in self.nodes.iter().enumerate() {
            if alive[i] && nd.parent != ROOT && alive[nd.parent as usize] {
                kids[nd.parent as usize].push(i as u32);
            }
        }
        for i in (0..n).rev() {
            if !alive[i] {
                continue;
            }
            if kids[i].is_empty() {
                tips[i] = 1.0;
            }
            let p = self.nodes[i].parent;
            if p != ROOT && alive[p as usize] {
                tips[p as usize] += tips[i];
            }
        }
        let most = tips.iter().copied().fold(1.0f64, f64::max);
        let e = w.exponent.max(1.0);
        let width = |i: usize| {
            let f = (tips[i] / most).powf(1.0 / e);
            (w.tip + (w.root - w.tip) * f).max(0.0) * self.nodes[i].weight as f64
        };
        // Main axis through each fork: a child marked main, else the one feeding the most tips.
        let main = |i: u32| self.nodes[i as usize].main;
        for k in kids.iter_mut() {
            k.sort_by(|a, b| {
                main(*b).cmp(&main(*a)).then(tips[*b as usize].total_cmp(&tips[*a as usize])).then(a.cmp(b))
            });
        }
        let mut out: Vec<TimedLine> = Vec::new();
        // Each entry starts a line at `from` (the fork it leaves) then `node`.
        let mut starts: Vec<(Option<u32>, u32)> = Vec::new();
        for (i, nd) in self.nodes.iter().enumerate().rev() {
            let root = nd.parent == ROOT || !alive[nd.parent as usize];
            if alive[i] && root && !kids[i].is_empty() {
                starts.push((None, i as u32));
            }
        }
        while let Some((from, start)) = starts.pop() {
            let mut line = TimedLine::default();
            if let Some(f) = from {
                let p = self.nodes[f as usize].p;
                // A side branch starts as wide as itself, not as the fork.
                line.pts.push([p[0], p[1], width(start as usize)]);
                line.births.push(birth[f as usize]);
            }
            let mut cur = start;
            loop {
                let p = self.nodes[cur as usize].p;
                line.pts.push([p[0], p[1], width(cur as usize)]);
                line.births.push(birth[cur as usize]);
                let ks = &kids[cur as usize];
                if ks.is_empty() {
                    break;
                }
                for &side in ks[1..].iter().rev() {
                    starts.push((Some(cur), side));
                }
                cur = ks[0];
            }
            if line.pts.len() >= 2 {
                out.push(line);
            }
        }
        // Smoothing doubles the points per pass: drop passes that would not fit.
        let total: usize = out.iter().map(|l| l.pts.len()).sum();
        check_count("growth", "line points", total, MAX_LINE_POINTS)?;
        let mut passes = smooth;
        while passes > 0 && total.saturating_mul(1usize << passes.min(30)) > MAX_LINE_POINTS {
            passes -= 1;
        }
        for l in out.iter_mut() {
            chaikin_timed(l, passes);
        }
        // Lines in the order they appear, so growing more only appends lines. A line shows
        // once `t` passes its first birth (or reaches it, when its first segment is born
        // all at once); see `reveal`.
        let key = |l: &TimedLine| (l.births[0], l.births[1] > l.births[0]);
        out.sort_by(|a, b| {
            let (ka, kb) = (key(a), key(b));
            ka.0.total_cmp(&kb.0).then(ka.1.cmp(&kb.1))
        });
        let last = birth.iter().copied().fold(0.0f32, f32::max);
        Ok((out, last))
    }
}

/// Most points the growth generators return in all their lines together.
pub const MAX_LINE_POINTS: usize = 8_000_000;

/// A polyline `[x, y, width]` with the moment each point grew.
#[derive(Clone, Debug, Default)]
pub struct TimedLine {
    /// Points.
    pub pts: Line,
    /// Birth of each point; never decreasing along the line.
    pub births: Vec<f32>,
}

/// The lines grown by progress `t` (0..1 of `last`, the latest birth): each line cut
/// where its growth reaches `t`, the growing tip interpolated along its segment. A
/// line that ends in a point (width 0) also comes to a point while it grows.
pub fn reveal(lines: &[TimedLine], t: f64, last: f32) -> Vec<Line> {
    let t = t.clamp(0.0, 1.0);
    if t <= 0.0 {
        return Vec::new();
    }
    let now = if t >= 1.0 { f32::INFINITY } else { (t * last as f64) as f32 };
    let mut out = Vec::with_capacity(lines.len());
    for l in lines {
        let n = l.births.partition_point(|&b| b <= now);
        if n == 0 {
            continue;
        }
        let mut line: Line = l.pts[..n].to_vec();
        if n < l.pts.len() {
            let (b0, b1) = (l.births[n - 1], l.births[n]);
            if now > b0 && b1 > b0 {
                let f = ((now - b0) / (b1 - b0)) as f64;
                let (a, z) = (l.pts[n - 1], l.pts[n]);
                let tip_w = if l.pts[l.pts.len() - 1][2] <= 0.0 { 0.0 } else { a[2] + (z[2] - a[2]) * f };
                line.push([a[0] + (z[0] - a[0]) * f, a[1] + (z[1] - a[1]) * f, tip_w]);
            }
        }
        if line.len() >= 2 {
            out.push(line);
        }
    }
    out
}

/// [`chaikin`] that carries each point's birth along.
fn chaikin_timed(l: &mut TimedLine, passes: u32) {
    for _ in 0..passes {
        let n = l.pts.len();
        if n < 3 {
            break;
        }
        let mut o = Vec::with_capacity(n * 2);
        let mut ob = Vec::with_capacity(n * 2);
        o.push(l.pts[0]);
        ob.push(l.births[0]);
        let mix = |a: [f64; 3], b: [f64; 3], u: f64| {
            [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u, a[2] + (b[2] - a[2]) * u]
        };
        for k in 0..n - 1 {
            let (a, b) = (l.pts[k], l.pts[k + 1]);
            let (ba, bb) = (l.births[k], l.births[k + 1]);
            if k > 0 {
                o.push(mix(a, b, 0.25));
                ob.push(ba + (bb - ba) * 0.25);
            }
            if k + 1 < n - 1 {
                o.push(mix(a, b, 0.75));
                ob.push(ba + (bb - ba) * 0.75);
            }
        }
        o.push(l.pts[n - 1]);
        ob.push(l.births[n - 1]);
        l.pts = o;
        l.births = ob;
    }
}

/// Corner-cutting smoothing that keeps the first and last points.
pub fn chaikin(mut line: Line, passes: u32) -> Line {
    for _ in 0..passes {
        if line.len() < 3 {
            break;
        }
        let mut o = Vec::with_capacity(line.len() * 2);
        o.push(line[0]);
        for k in 0..line.len() - 1 {
            let (a, b) = (line[k], line[k + 1]);
            let q = [0.75 * a[0] + 0.25 * b[0], 0.75 * a[1] + 0.25 * b[1], 0.75 * a[2] + 0.25 * b[2]];
            let r = [0.25 * a[0] + 0.75 * b[0], 0.25 * a[1] + 0.75 * b[1], 0.25 * a[2] + 0.75 * b[2]];
            if k > 0 {
                o.push(q);
            }
            if k + 1 < line.len() - 1 {
                o.push(r);
            }
        }
        o.push(line[line.len() - 1]);
        line = o;
    }
    line
}

/// Polylines as a list of `(n, 3)` arrays of `x, y, width`, or an error naming `op`
/// when a value is too large to store (coordinates are returned as 32-bit floats).
pub fn lines_value(lines: &[Line], op: &str) -> Result<Value> {
    let ok = |v: f64| v.is_finite() && v.abs() <= f32::MAX as f64;
    if lines.iter().flatten().any(|q| !(ok(q[0]) && ok(q[1]) && ok(q[2]))) {
        return Err(Error::value(format!(
            "{op}: the grown lines reach coordinates too large to store; keep points and sizes within about 1e30"
        )));
    }
    Ok(Value::List(
        lines
            .iter()
            .map(|l| {
                Value::Array(Array {
                    shape: vec![l.len(), 3],
                    data: l.iter().flat_map(|p| [p[0] as f32, p[1] as f32, p[2] as f32]).collect(),
                })
            })
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn y_tree() -> Tree {
        let mut t = Tree::default();
        let r = t.push([0.0, 0.0], ROOT, 0.0);
        let a = t.push([0.0, -1.0], r, 0.2);
        let b = t.push([-1.0, -2.0], a, 0.6);
        let c = t.push([1.0, -2.0], a, 0.6);
        let _ = t.push([-1.5, -3.0], b, 1.0);
        let _ = t.push([1.5, -3.0], c, 0.8);
        t
    }

    #[test]
    fn lines_follow_the_main_axis_and_taper() {
        let t = y_tree();
        let w = Widths { root: 4.0, tip: 1.0, exponent: 2.0 };
        let lines = t.lines(1.0, w, 0, 0).unwrap();
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[0].len(), 4);
        assert_eq!(lines[0][0][2], 4.0);
        assert!(lines[0].last().unwrap()[2] < lines[0][0][2]);
        // The side branch starts at the fork.
        assert_eq!(&lines[1][0][..2], &[0.0, -1.0]);
        assert_eq!(t.segments(), 5);
    }

    #[test]
    fn progress_keeps_what_has_grown() {
        let t = y_tree();
        let w = Widths { root: 4.0, tip: 1.0, exponent: 2.0 };
        let n: usize = t.lines(0.6, w, 0, 0).unwrap().iter().map(|l| l.len()).sum();
        let all: usize = t.lines(1.0, w, 0, 0).unwrap().iter().map(|l| l.len()).sum();
        assert!(n < all);
        assert!(t.lines(0.0, w, 0, 0).unwrap().is_empty());
    }

    #[test]
    fn smoothing_keeps_the_ends() {
        let l = vec![[0.0, 0.0, 1.0], [1.0, 0.0, 1.0], [1.0, 1.0, 1.0]];
        let s = chaikin(l.clone(), 2);
        assert_eq!(s[0], l[0]);
        assert_eq!(*s.last().unwrap(), l[2]);
        assert!(s.len() > 3);
    }
}
