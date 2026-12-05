//! Filling shapes: antialiased polygon coverage for washes, and hand-drawn hatching,
//! cross-hatching, scribble and stipple paths for any medium.

use doodla_core::op::check_count_f64;
use doodla_core::rng::Rng;
use doodla_core::{Error, Result};

/// Most rows of strokes one fill may produce (stipple: four times as many dots).
pub const MAX_FILL_ROWS: usize = 500_000;

const TOO_FINE: &str = "rows of strokes this spacing needs for the shape";

/// Antialiased coverage of polygons (even-odd) on a layer's pixel grid.
#[derive(Clone, Debug, Default)]
pub struct Coverage {
    /// Left pixel.
    pub x0: usize,
    /// Top pixel.
    pub y0: usize,
    /// Width.
    pub w: usize,
    /// Height.
    pub h: usize,
    /// Coverage 0..1 per pixel.
    pub data: Vec<f32>,
}

// TODO(consolidate): the vector crate owns general coverage rasterization; switch to it
// once it lands.
/// Rasterizes polygons given in layer pixels, with `pad` pixels of margin, clipped to a
/// `lw x lh` layer.
pub fn coverage(polys: &[Vec<[f64; 2]>], pad: f64, lw: usize, lh: usize) -> Option<Coverage> {
    let mut b = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
    let mut edges: Vec<[f64; 4]> = Vec::new();
    for poly in polys {
        let n = poly.len();
        for i in 0..n {
            let (a, c) = (poly[i], poly[(i + 1) % n]);
            b = (b.0.min(a[0]), b.1.min(a[1]), b.2.max(a[0]), b.3.max(a[1]));
            if a[1] != c[1] {
                edges.push(if a[1] < c[1] { [a[0], a[1], c[0], c[1]] } else { [c[0], c[1], a[0], a[1]] });
            }
        }
    }
    let x0 = (b.0 - pad).floor().max(0.0) as usize;
    let y0 = (b.1 - pad).floor().max(0.0) as usize;
    let x1 = ((b.2 + pad).ceil().max(0.0) as usize).min(lw);
    let y1 = ((b.3 + pad).ceil().max(0.0) as usize).min(lh);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (w, h) = (x1 - x0, y1 - y0);
    edges.sort_by(|a, b| a[1].total_cmp(&b[1]));
    let mut cov = Coverage { x0, y0, w, h, data: vec![0.0; w * h] };
    const SUB: usize = 5;
    doodla_core::par::rows_mut(&mut cov.data, w, |ry, row| {
        let y = (y0 + ry) as f64;
        let mut acc = vec![0.0f32; w + 2];
        let mut xs: Vec<f64> = Vec::new();
        let hi = edges.partition_point(|e| e[1] < y + 1.0);
        for k in 0..SUB {
            let ys = y + (k as f64 + 0.5) / SUB as f64;
            xs.clear();
            for e in &edges[..hi] {
                if e[1] <= ys && ys < e[3] {
                    xs.push(e[0] + (e[2] - e[0]) * (ys - e[1]) / (e[3] - e[1]));
                }
            }
            xs.sort_by(|a, b| a.total_cmp(b));
            for pair in xs.chunks_exact(2) {
                let xa = (pair[0] - x0 as f64).clamp(0.0, w as f64);
                let xb = (pair[1] - x0 as f64).clamp(0.0, w as f64);
                if xb <= xa {
                    continue;
                }
                let wt = 1.0 / SUB as f32;
                let (ia, ib) = (xa.floor() as usize, xb.floor() as usize);
                let (fa, fb) = ((xa - ia as f64) as f32, (xb - ib as f64) as f32);
                acc[ia] += (1.0 - fa) * wt;
                acc[ia + 1] += fa * wt;
                acc[ib] -= (1.0 - fb) * wt;
                acc[ib + 1] -= fb * wt;
            }
        }
        let mut run = 0.0;
        for (x, out) in row.iter_mut().enumerate() {
            run += acc[x];
            *out = run.clamp(0.0, 1.0);
        }
    });
    Some(cov)
}

/// Even-odd point-in-polygons test.
pub fn inside(polys: &[Vec<[f64; 2]>], x: f64, y: f64) -> bool {
    let mut c = false;
    for poly in polys {
        let n = poly.len();
        let mut j = n - 1;
        for i in 0..n {
            let (a, b) = (poly[i], poly[j]);
            if (a[1] > y) != (b[1] > y) && x < (b[0] - a[0]) * (y - a[1]) / (b[1] - a[1]) + a[0] {
                c = !c;
            }
            j = i;
        }
    }
    c
}

/// How a shape is filled with strokes.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Style {
    /// Parallel strokes.
    Hatch,
    /// Two crossing sets of parallel strokes.
    Crosshatch,
    /// One continuous back-and-forth scribble per region.
    Scribble,
    /// Dots.
    Stipple,
}

impl Style {
    /// Names used by ops.
    pub const NAMES: [&'static str; 4] = ["hatch", "crosshatch", "scribble", "stipple"];

    /// Looks up a style by name.
    pub fn from_name(s: &str) -> Style {
        match s {
            "crosshatch" => Style::Crosshatch,
            "scribble" => Style::Scribble,
            "stipple" => Style::Stipple,
            _ => Style::Hatch,
        }
    }
}

/// Spans of the line `across = c` inside the polygons, in the rotated frame.
fn spans(rot: &[Vec<[f64; 2]>], c: f64) -> Vec<(f64, f64)> {
    let mut xs = Vec::new();
    for poly in rot {
        let n = poly.len();
        for i in 0..n {
            let (a, b) = (poly[i], poly[(i + 1) % n]);
            if (a[1] <= c) != (b[1] <= c) {
                xs.push(a[0] + (b[0] - a[0]) * (c - a[1]) / (b[1] - a[1]));
            }
        }
    }
    xs.sort_by(|a, b| a.total_cmp(b));
    xs.chunks_exact(2).map(|p| (p[0], p[1])).collect()
}

#[inline]
fn ease(x: f64) -> f64 {
    let x = x.clamp(0.0, 1.0);
    1.0 - (1.0 - x) * (1.0 - x)
}

/// Hand-drawn fill paths for polygons in document units: each path is a list of
/// `[x, y, pressure]`. `angle` is the stroke direction in radians (p5 convention:
/// clockwise from +x, y down), `jitter` 0..1 how loose the hand is.
pub fn lines(
    polys: &[Vec<[f64; 2]>],
    style: Style,
    spacing: f64,
    angle: f64,
    jitter: f64,
    seed: u64,
) -> Result<Vec<Vec<[f64; 3]>>> {
    if !(spacing > 0.0 && spacing.is_finite()) {
        return Err(Error::value(format!("spacing must be a positive number, got {spacing}")));
    }
    let mut rng = Rng::new(seed, 0x4a7c);
    // How many rows of strokes the shape needs, checked before any are made.
    let rows = |angle: f64, step: f64| -> Result<()> {
        let (rot, _, _) = rotate(polys, angle);
        let (lo, hi) = across_range(&rot);
        check_count_f64("spacing", TOO_FINE, (hi - lo) / step, MAX_FILL_ROWS).map(|_| ())
    };
    Ok(match style {
        Style::Stipple => {
            let mut b = (f64::MAX, f64::MAX, f64::MIN, f64::MIN);
            for p in polys.iter().flatten() {
                b = (b.0.min(p[0]), b.1.min(p[1]), b.2.max(p[0]), b.3.max(p[1]));
            }
            let mut out = Vec::new();
            // Hexagonal rows advance by sqrt(3)/2 of the spacing.
            let (cols, rows) = ((b.2 - b.0) / spacing + 1.0, (b.3 - b.1) / (spacing * 0.866) + 1.0);
            check_count_f64("spacing", "dots this spacing needs for the shape", cols * rows, MAX_FILL_ROWS * 4)?;
            let (cols, rows) = (cols.ceil() as i64, rows.ceil() as i64);
            for j in 0..rows {
                for i in 0..cols {
                    // Offset rows like a hand working across, with jitter.
                    let off = if j % 2 == 1 { 0.5 } else { 0.0 };
                    let x = b.0 + (i as f64 + off + (rng.f64() - 0.5) * jitter.max(0.15) * 0.9) * spacing;
                    let y = b.1 + (j as f64 * 0.866 + (rng.f64() - 0.5) * jitter.max(0.15) * 0.9) * spacing;
                    let p = 0.55 + 0.45 * rng.f64();
                    if inside(polys, x, y) {
                        out.push(vec![[x, y, p]]);
                    }
                }
            }
            out
        }
        Style::Crosshatch => {
            rows(angle, spacing * 0.5)?;
            let mut out = hatch(polys, spacing, angle, jitter, &mut rng);
            out.extend(hatch(polys, spacing, angle + std::f64::consts::FRAC_PI_2, jitter, &mut rng));
            out
        }
        Style::Hatch => {
            rows(angle, spacing)?;
            hatch(polys, spacing, angle, jitter, &mut rng)
        }
        Style::Scribble => {
            rows(angle, spacing)?;
            scribble(polys, spacing, angle, jitter, &mut rng)
        }
    })
}

/// Rotates polygons into a frame where strokes run along +x.
fn rotate(polys: &[Vec<[f64; 2]>], angle: f64) -> (Vec<Vec<[f64; 2]>>, [f64; 2], [f64; 2]) {
    let d = [angle.cos(), angle.sin()];
    let n = [-d[1], d[0]];
    let rot = polys
        .iter()
        .map(|p| p.iter().map(|q| [q[0] * d[0] + q[1] * d[1], q[0] * n[0] + q[1] * n[1]]).collect())
        .collect();
    (rot, d, n)
}

fn across_range(rot: &[Vec<[f64; 2]>]) -> (f64, f64) {
    rot.iter().flatten().fold((f64::MAX, f64::MIN), |(lo, hi), p| (lo.min(p[1]), hi.max(p[1])))
}

fn hatch(polys: &[Vec<[f64; 2]>], spacing: f64, angle: f64, jitter: f64, rng: &mut Rng) -> Vec<Vec<[f64; 3]>> {
    let (rot, d, n) = rotate(polys, angle);
    let (lo, hi) = across_range(&rot);
    let mut out = Vec::new();
    let mut c = lo + spacing * (0.5 + 0.3 * (rng.f64() - 0.5) * jitter);
    while c < hi {
        let cc = c + (rng.f64() - 0.5) * jitter * spacing * 0.25;
        for (a0, a1) in spans(&rot, cc) {
            let span = a1 - a0;
            // Hands stop short or overshoot a little at each end.
            let s0 = a0 + (rng.f64() * 0.9 - 0.35) * jitter * spacing.min(span * 0.3);
            let s1 = a1 - (rng.f64() * 0.9 - 0.35) * jitter * spacing.min(span * 0.3);
            if s1 - s0 < spacing * 0.2 {
                continue;
            }
            let tilt = (rng.f64() - 0.5) * jitter * spacing * 0.35;
            let bow = (rng.f64() - 0.5) * jitter * spacing * 0.35;
            let k = ((s1 - s0) / spacing * 0.5).clamp(2.0, 40.0) as usize;
            let weight = 0.85 + 0.15 * rng.f64();
            let mut pts = Vec::with_capacity(k + 1);
            for i in 0..=k {
                let t = i as f64 / k as f64;
                let a = s0 + (s1 - s0) * t;
                let b = cc + tilt * (t - 0.5) + bow * 4.0 * t * (1.0 - t);
                let p = weight * (0.45 + 0.55 * ease(t / 0.12)) * (0.3 + 0.7 * ease((1.0 - t) / 0.3));
                pts.push([a * d[0] + b * n[0], a * d[1] + b * n[1], p]);
            }
            out.push(pts);
        }
        c += spacing * (1.0 + (rng.f64() - 0.5) * jitter * 0.3);
    }
    out
}

fn scribble(polys: &[Vec<[f64; 2]>], spacing: f64, angle: f64, jitter: f64, rng: &mut Rng) -> Vec<Vec<[f64; 3]>> {
    let (rot, d, n) = rotate(polys, angle);
    let (lo, hi) = across_range(&rot);
    // Lanes: one continuous path per run of rows whose spans line up with the row
    // before (same count, each overlapping its predecessor), so a scribble never jumps
    // across blank space between separate parts of the shape.
    let mut lanes: Vec<Vec<[f64; 2]>> = Vec::new();
    let mut open: Vec<usize> = Vec::new();
    let mut prev: Vec<(f64, f64)> = Vec::new();
    let mut c = lo + spacing * 0.5;
    let mut row = 0usize;
    while c < hi {
        let sp = spans(&rot, c);
        let follows = sp.len() == prev.len() && sp.iter().zip(&prev).all(|(a, b)| a.0 <= b.1 && a.1 >= b.0);
        prev.clone_from(&sp);
        if !follows {
            let base = lanes.len();
            lanes.extend((0..sp.len()).map(|_| Vec::new()));
            open = (base..lanes.len()).collect();
        }
        for (j, (a0, a1)) in sp.iter().enumerate() {
            let inset = |r: &mut Rng| (r.f64() * 0.5 + 0.05) * spacing * (0.4 + jitter);
            let (mut s0, mut s1) = (a0 + inset(rng), a1 - inset(rng));
            if s1 < s0 {
                let m = 0.5 * (s0 + s1);
                s0 = m;
                s1 = m;
            }
            let cj = c + (rng.f64() - 0.5) * jitter * spacing * 0.4;
            let lane = &mut lanes[open[j]];
            if row.is_multiple_of(2) {
                lane.push([s0, cj]);
                lane.push([s1, cj]);
            } else {
                lane.push([s1, cj]);
                lane.push([s0, cj]);
            }
        }
        row += 1;
        c += spacing * (1.0 + (rng.f64() - 0.5) * jitter * 0.25);
    }
    lanes
        .into_iter()
        .filter(|l| l.len() >= 2)
        .map(|l| {
            let m = l.len();
            l.iter()
                .enumerate()
                .map(|(i, q)| {
                    let t = i as f64 / (m - 1).max(1) as f64;
                    let p = (0.6 + 0.4 * ease(t / 0.05)) * (0.5 + 0.5 * ease((1.0 - t) / 0.1));
                    [q[0] * d[0] + q[1] * n[0], q[0] * d[1] + q[1] * n[1], p]
                })
                .collect()
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn square() -> Vec<Vec<[f64; 2]>> {
        vec![vec![[10.0, 10.0], [50.0, 10.0], [50.0, 50.0], [10.0, 50.0]]]
    }

    #[test]
    fn coverage_of_a_square() {
        let c = coverage(&square(), 1.0, 64, 64).unwrap();
        let total: f32 = c.data.iter().sum();
        assert!((total - 1600.0).abs() < 1.0, "{total}");
        let half = vec![vec![[10.5, 10.0], [20.0, 10.0], [20.0, 20.0], [10.5, 20.0]]];
        let c = coverage(&half, 0.0, 64, 64).unwrap();
        assert!((c.data[(15 - c.y0) * c.w + (10 - c.x0)] - 0.5).abs() < 1e-4);
    }

    #[test]
    fn hatching_stays_near_the_shape() {
        for style in [Style::Hatch, Style::Crosshatch, Style::Scribble, Style::Stipple] {
            let l = lines(&square(), style, 4.0, 0.7, 0.5, 3).unwrap();
            assert!(!l.is_empty());
            for p in l.iter().flatten() {
                assert!(p[0] > 5.0 && p[0] < 55.0 && p[1] > 5.0 && p[1] < 55.0, "{style:?} {p:?}");
            }
        }
        let h = lines(&square(), Style::Hatch, 4.0, 0.0, 0.0, 3).unwrap();
        assert!((h.len() as i64 - 10).abs() <= 1, "{}", h.len());
    }

    #[test]
    fn fills_reject_runaway_spacing_and_keep_shapes_apart() {
        let sq = vec![vec![[2.0, 2.0], [62.0, 2.0], [62.0, 62.0], [2.0, 62.0]]];
        for style in [Style::Hatch, Style::Crosshatch, Style::Scribble, Style::Stipple] {
            assert!(lines(&sq, style, 1e-6, 0.0, 0.0, 1).is_err(), "{style:?}");
            assert!(lines(&sq, style, 0.0, 0.0, 0.0, 1).is_err(), "{style:?}");
        }
        // Two shapes side by side, each one row tall: two scribbles, not one.
        let two = vec![
            vec![[10.0, 4.0], [30.0, 4.0], [30.0, 10.0], [10.0, 10.0]],
            vec![[40.0, 10.4], [60.0, 10.4], [60.0, 18.0], [40.0, 18.0]],
        ];
        let l = lines(&two, Style::Scribble, 6.0, 0.0, 0.0, 1).unwrap();
        for p in &l {
            let (lo, hi) = p.iter().fold((f64::MAX, f64::MIN), |(lo, hi), q| (lo.min(q[0]), hi.max(q[0])));
            assert!(hi < 35.0 || lo > 35.0, "a scribble spans both shapes: {lo}..{hi}");
        }
        // Stipple reaches the bottom of the shape.
        let dots =
            lines(&[vec![[0.0, 0.0], [100.0, 0.0], [100.0, 100.0], [0.0, 100.0]]], Style::Stipple, 5.0, 0.0, 0.0, 1)
                .unwrap();
        let ymax = dots.iter().flatten().map(|q| q[1]).fold(f64::MIN, f64::max);
        assert!(ymax > 96.0, "{ymax}");
    }
}
