//! Contour lines with index contours and their elevation labels.
//!
//! Labels sit on the straightest stretches of index contours, spaced along each line,
//! with the line cut away under them. As on survey maps, each number is turned so its
//! top faces uphill.

use doodla_core::{Color, Field, Layer, Rect, Result};
use doodla_text::fonts::book;
use doodla_text::layout::{LayoutOpts, layout};
use doodla_text::outline::{Affine as TAffine, OutlineCache, ink_bounds, text_path};
use doodla_text::shape::{ShapeStyle, shape};
use doodla_vector::{Affine, Cap, FillRule, Join, Paint, Point, Polyline, StrokeStyle};

/// One contour level's lines in document units.
pub struct Level {
    /// The field value.
    pub value: f64,
    /// Whether it is an index contour (drawn heavier and labeled).
    pub index: bool,
    /// Its polylines.
    pub lines: Vec<Vec<[f64; 2]>>,
}

/// The levels from `lo` to `hi` every `interval`, every `index_every`-th an index.
pub fn levels(lo: f64, hi: f64, interval: f64, index_every: i64) -> Vec<(f64, bool)> {
    let k0 = (lo / interval).ceil() as i64;
    let k1 = (hi / interval).floor() as i64;
    (k0..=k1)
        .map(|k| {
            let idx = index_every > 0 && k.rem_euclid(index_every) == 0;
            (k as f64 * interval, idx)
        })
        .collect()
}

/// Extracts the contour lines of `f` at each level.
pub fn trace(f: &Field, lv: &[(f64, bool)]) -> Vec<Level> {
    doodla_core::par::map(lv.len(), |i| {
        let (value, index) = lv[i];
        let lines = doodla_fields::contour::contour(f, value as f32);
        Level { value, index, lines: lines.into_iter().filter(|l| l.len() >= 2).collect() }
    })
}

/// How a label is drawn.
pub struct LabelStyle {
    /// Font size, document units.
    pub size: f64,
    /// Distance between labels along a line, document units.
    pub spacing: f64,
    /// Ink color.
    pub color: Color,
    /// Font family.
    pub font: String,
    /// Extra clear line on each side of a label, document units.
    pub pad: f64,
    /// Seed for where along each line the first label goes.
    pub seed: u64,
}

/// Format a level as a label: whole numbers without a decimal point.
pub fn format_level(v: f64) -> String {
    if (v - v.round()).abs() < 1e-6 * v.abs().max(1.0) {
        format!("{}", v.round() as i64)
    } else {
        let s = format!("{v:.2}");
        s.trim_end_matches('0').trim_end_matches('.').to_string()
    }
}

/// Glyph outlines of `text` at `size`, centered on the origin (ink box), and the
/// ink width.
fn glyphs(text: &str, size: f64, font: &str) -> Result<(Placed, f64, f64)> {
    let face = book().find(font, 500.0, false).unwrap_or_else(|_| book().default_face());
    let shaped = shape(text, &ShapeStyle::new(face))?;
    let lay = layout(&shaped, &LayoutOpts { size, ..Default::default() });
    let mut cache = OutlineCache::default();
    let path = text_path(&shaped, &lay, &TAffine::IDENTITY, &mut cache);
    let tol = size * 0.004;
    let Some((bx, by, bw, bh)) = ink_bounds(&path, tol) else {
        return Ok((Vec::new(), 0.0, 0.0));
    };
    let (cx, cy) = (bx + bw * 0.5, by + bh * 0.5);
    let cs = path.flatten(tol).into_iter().map(|c| c.into_iter().map(|p| [p[0] - cx, p[1] - cy]).collect()).collect();
    Ok((cs, bw, bh))
}

fn cumulative(line: &[[f64; 2]]) -> Vec<f64> {
    let mut c = Vec::with_capacity(line.len());
    let mut s = 0.0;
    c.push(0.0);
    for w in line.windows(2) {
        s += (w[1][0] - w[0][0]).hypot(w[1][1] - w[0][1]);
        c.push(s);
    }
    c
}

fn at(line: &[[f64; 2]], cum: &[f64], s: f64) -> [f64; 2] {
    let s = s.clamp(0.0, *cum.last().unwrap_or(&0.0));
    let i = cum.partition_point(|&c| c < s).clamp(1, line.len() - 1);
    let (a, b) = (line[i - 1], line[i]);
    let seg = (cum[i] - cum[i - 1]).max(1e-12);
    let t = ((s - cum[i - 1]) / seg).clamp(0.0, 1.0);
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

/// Cuts the stretches `[s0, s1]` (arc length) out of `line`.
fn cut(line: &[[f64; 2]], cum: &[f64], gaps: &[(f64, f64)]) -> Vec<Vec<[f64; 2]>> {
    if gaps.is_empty() {
        return vec![line.to_vec()];
    }
    let total = *cum.last().unwrap();
    let mut keep: Vec<(f64, f64)> = Vec::new();
    let mut s = 0.0;
    for &(a, b) in gaps {
        if a > s {
            keep.push((s, a));
        }
        s = s.max(b);
    }
    if s < total {
        keep.push((s, total));
    }
    keep.into_iter()
        .filter(|(a, b)| b - a > 1e-9)
        .map(|(a, b)| {
            let mut out = vec![at(line, cum, a)];
            for (i, p) in line.iter().enumerate() {
                if cum[i] > a && cum[i] < b {
                    out.push(*p);
                }
            }
            out.push(at(line, cum, b));
            out
        })
        .collect()
}

/// Most labels one call sets.
const MAX_LABELS: usize = 100_000;

/// A placed label: its glyph outlines in document units.
type Placed = Vec<Vec<[f64; 2]>>;

/// Picks label spots on index lines, cuts the lines there, and returns the label
/// outlines. `uphill(x, y)` is the field gradient (pointing uphill).
pub fn place_labels(
    levels: &mut [Level],
    style: &LabelStyle,
    bounds: Rect,
    uphill: &dyn Fn(f64, f64) -> (f64, f64),
) -> Result<Vec<Placed>> {
    let mut out = Vec::new();
    for lv in levels.iter_mut() {
        if !lv.index {
            continue;
        }
        let text = format_level(lv.value);
        let (gl, gw, gh) = glyphs(&text, style.size, &style.font)?;
        if gl.is_empty() {
            continue;
        }
        let need = gw + 2.0 * style.pad;
        // Labels never crowd closer than twice their own length along a line.
        let spacing = style.spacing.max(need * 2.0);
        let mut new_lines = Vec::new();
        for (li, line) in lv.lines.iter().enumerate() {
            let cum = cumulative(line);
            let total = *cum.last().unwrap();
            if total < need * 2.5 {
                new_lines.push(line.clone());
                continue;
            }
            let mut gaps = Vec::new();
            let h = doodla_core::rng::hash2(style.seed, (lv.value * 1000.0) as i64, li as i64);
            let first = spacing * (0.25 + 0.5 * doodla_core::rng::unit_f64(h));
            let mut s = first.min(total * 0.5);
            while s < total - need * 0.5 {
                // Search around s for the straightest stretch.
                let mut best: Option<(f64, f64)> = None;
                let steps = 9;
                for k in 0..steps {
                    let c = s + (k as f64 / (steps - 1) as f64 - 0.5) * spacing * 0.5;
                    if c - need * 0.5 < 0.0 || c + need * 0.5 > total {
                        continue;
                    }
                    let a = at(line, &cum, c - need * 0.5);
                    let b = at(line, &cum, c + need * 0.5);
                    let chord = (b[0] - a[0]).hypot(b[1] - a[1]);
                    let straight = chord / need;
                    let m = at(line, &cum, c);
                    let inside = m[0] - need > bounds.x
                        && m[1] - need > bounds.y
                        && m[0] + need < bounds.x + bounds.w
                        && m[1] + need < bounds.y + bounds.h;
                    if inside && straight > 0.985 && best.is_none_or(|(_, q)| straight > q) {
                        best = Some((c, straight));
                    }
                }
                if let Some((c, _)) = best {
                    let a = at(line, &cum, c - need * 0.5);
                    let b = at(line, &cum, c + need * 0.5);
                    let m = at(line, &cum, c);
                    let len = (b[0] - a[0]).hypot(b[1] - a[1]).max(1e-12);
                    let mut t = [(b[0] - a[0]) / len, (b[1] - a[1]) / len];
                    // Glyph +y (down the letter) maps to n; the letter's top faces -n.
                    let mut n = [-t[1], t[0]];
                    let (gx, gy) = uphill(m[0], m[1]);
                    if -(n[0] * gx + n[1] * gy) < 0.0 {
                        t = [-t[0], -t[1]];
                        n = [-n[0], -n[1]];
                    }
                    let _ = gh;
                    out.push(
                        gl.iter()
                            .map(|c| {
                                c.iter()
                                    .map(|p| [m[0] + p[0] * t[0] + p[1] * n[0], m[1] + p[0] * t[1] + p[1] * n[1]])
                                    .collect()
                            })
                            .collect(),
                    );
                    gaps.push((c - need * 0.5, c + need * 0.5));
                }
                s += spacing;
                if out.len() > MAX_LABELS {
                    return Err(doodla_core::Error::value("contours: too many labels (use a larger label_spacing)"));
                }
            }
            new_lines.extend(cut(line, &cum, &gaps));
        }
        lv.lines = new_lines;
    }
    Ok(out)
}

/// Drops points that lie within `tol` of the line through their neighbors
/// (Ramer-Douglas-Peucker), keeping the ends.
pub fn simplify(line: &[[f64; 2]], tol: f64) -> Vec<[f64; 2]> {
    let n = line.len();
    if n <= 2 {
        return line.to_vec();
    }
    let mut keep = vec![false; n];
    keep[0] = true;
    keep[n - 1] = true;
    let mut stack = vec![(0usize, n - 1)];
    let tol2 = tol * tol;
    while let Some((a, b)) = stack.pop() {
        if b <= a + 1 {
            continue;
        }
        let (p, q) = (line[a], line[b]);
        let (dx, dy) = (q[0] - p[0], q[1] - p[1]);
        let len2 = dx * dx + dy * dy;
        let mut best = (0.0, a);
        for (i, r) in line.iter().enumerate().take(b).skip(a + 1) {
            let d2 = if len2 > 1e-24 {
                let c = (r[0] - p[0]) * dy - (r[1] - p[1]) * dx;
                c * c / len2
            } else {
                (r[0] - p[0]).powi(2) + (r[1] - p[1]).powi(2)
            };
            if d2 > best.0 {
                best = (d2, i);
            }
        }
        if best.0 > tol2 {
            keep[best.1] = true;
            stack.push((a, best.1));
            stack.push((best.1, b));
        }
    }
    line.iter().zip(&keep).filter(|(_, k)| **k).map(|(p, _)| *p).collect()
}

/// Strokes `lines` (document units) onto the layer.
pub fn stroke(layer: &mut Layer, lines: &[Vec<[f64; 2]>], width: f64, color: Color) {
    if lines.is_empty() || width <= 0.0 {
        return;
    }
    // A tenth of a pixel is invisible; marching squares leaves a point every pixel.
    let tol = 0.1 / layer.density.max(1e-12);
    let pls: Vec<Polyline> = doodla_core::par::map(lines.len(), |i| {
        let l = simplify(&lines[i], tol);
        Polyline::from_points(l.iter().map(|p| Point::new(p[0], p[1])).collect(), false)
    });
    let style = StrokeStyle { width, cap: Cap::Round, join: Join::Round, ..Default::default() };
    doodla_vector::stroke_polylines(layer, &pls, &Paint::solid(color), &style, Affine::IDENTITY);
}

/// Fills label outlines onto the layer.
pub fn fill(layer: &mut Layer, labels: &[Placed], color: Color) {
    let pls: Vec<Polyline> = labels
        .iter()
        .flatten()
        .map(|c| Polyline::from_points(c.iter().map(|p| Point::new(p[0], p[1])).collect(), true))
        .collect();
    if pls.is_empty() {
        return;
    }
    doodla_vector::fill_polylines(layer, &pls, &Paint::solid(color), Affine::IDENTITY, FillRule::NonZero);
}
