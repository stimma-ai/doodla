//! Coverage rasterization of glyph paths: exact area coverage per pixel, nonzero
//! winding, computed in parallel bands.
//!
//! TODO(consolidate): fills on layers should go through the vector crate's path fill
//! once it lands; this stays for coverage fields until vector exposes a coverage mask.

use crate::outline::Path;
use doodla_core::{Color, Layer, par};

/// A coverage mask over a pixel rectangle.
pub struct Mask {
    /// Left pixel column in the target grid.
    pub x0: usize,
    /// Top pixel row in the target grid.
    pub y0: usize,
    /// Width in pixels.
    pub w: usize,
    /// Height in pixels.
    pub h: usize,
    /// Coverage 0..1, row-major.
    pub data: Vec<f32>,
}

/// Rows per parallel band.
const BAND: usize = 16;

/// Rasterizes `path` (document units) onto a `width x height` pixel grid whose
/// pixel (0, 0) starts at document `origin`, at `density` pixels per unit. Only the
/// part of the grid the path touches is returned.
pub fn coverage(path: &Path, width: usize, height: usize, origin: (f64, f64), density: f64) -> Option<Mask> {
    let tol = 0.12 / density;
    let contours = path.flatten(tol);
    let to_px = |p: [f64; 2]| [((p[0] - origin.0) * density) as f32, ((p[1] - origin.1) * density) as f32];
    let mut segs: Vec<[f32; 4]> = Vec::new();
    let (mut bx0, mut by0, mut bx1, mut by1) = (f32::INFINITY, f32::INFINITY, f32::NEG_INFINITY, f32::NEG_INFINITY);
    for c in &contours {
        let mut prev = to_px(c[0]);
        for &q in &c[1..] {
            let p = to_px(q);
            if p != prev {
                segs.push([prev[0], prev[1], p[0], p[1]]);
                bx0 = bx0.min(p[0]).min(prev[0]);
                bx1 = bx1.max(p[0]).max(prev[0]);
                by0 = by0.min(p[1]).min(prev[1]);
                by1 = by1.max(p[1]).max(prev[1]);
            }
            prev = p;
        }
        // Contours are closed by `flatten`; close any that are not.
        let first = to_px(c[0]);
        if prev != first {
            segs.push([prev[0], prev[1], first[0], first[1]]);
        }
    }
    if segs.is_empty() || bx1 < 0.0 || by1 < 0.0 || bx0 > width as f32 || by0 > height as f32 {
        return None;
    }
    let x0 = (bx0.floor().max(0.0) as usize).min(width);
    let y0 = (by0.floor().max(0.0) as usize).min(height);
    let x1 = (bx1.ceil().max(0.0) as usize + 1).min(width);
    let y1 = (by1.ceil().max(0.0) as usize + 1).min(height);
    if x1 <= x0 || y1 <= y0 {
        return None;
    }
    let (w, h) = (x1 - x0, y1 - y0);
    for s in &mut segs {
        s[0] -= x0 as f32;
        s[2] -= x0 as f32;
        s[1] -= y0 as f32;
        s[3] -= y0 as f32;
    }
    // Bin segments by band.
    let nb = h.div_ceil(BAND);
    let mut bins: Vec<Vec<u32>> = vec![Vec::new(); nb];
    for (i, s) in segs.iter().enumerate() {
        let lo = s[1].min(s[3]).max(0.0);
        let hi = s[1].max(s[3]).min(h as f32);
        if hi <= lo {
            continue;
        }
        let b0 = (lo as usize / BAND).min(nb - 1);
        let b1 = ((hi.ceil() as usize).saturating_sub(1) / BAND).min(nb - 1);
        for b in &mut bins[b0..=b1] {
            b.push(i as u32);
        }
    }
    let stride = w + 2;
    let mut data = vec![0.0f32; w * h];
    par::bands_mut(&mut data, w, BAND, |row0, band| {
        let rows = band.len() / w;
        let mut acc = vec![0.0f32; stride * rows];
        for &si in &bins[row0 / BAND] {
            let s = segs[si as usize];
            add_line(&mut acc, stride, row0, rows, w, s);
        }
        for r in 0..rows {
            let a = &acc[r * stride..(r + 1) * stride];
            let out = &mut band[r * w..(r + 1) * w];
            let mut run = 0.0f32;
            for x in 0..w {
                run += a[x];
                out[x] = run.abs().min(1.0);
            }
        }
    });
    Some(Mask { x0, y0, w, h, data })
}

/// Adds one line segment's signed area to the accumulation rows `row0..row0+rows`.
/// Each cell receives the part of the segment's height that covers it; the running
/// sum along a row then gives each pixel's coverage.
fn add_line(acc: &mut [f32], stride: usize, row0: usize, rows: usize, w: usize, s: [f32; 4]) {
    let [mut xa, mut ya, mut xb, mut yb] = s;
    let mut dir = 1.0f32;
    if ya > yb {
        std::mem::swap(&mut xa, &mut xb);
        std::mem::swap(&mut ya, &mut yb);
        dir = -1.0;
    }
    let top = row0 as f32;
    let bot = (row0 + rows) as f32;
    if yb <= top || ya >= bot || yb == ya {
        return;
    }
    let dxdy = (xb - xa) / (yb - ya);
    let ys = ya.max(top);
    let ye = yb.min(bot);
    let mut r = ys.floor() as usize;
    let wf = w as f32;
    while (r as f32) < ye {
        let ry0 = (r as f32).max(ys);
        let ry1 = ((r + 1) as f32).min(ye);
        if ry1 > ry0 {
            let px0 = xa + (ry0 - ya) * dxdy;
            let px1 = xa + (ry1 - ya) * dxdy;
            let line = &mut acc[(r - row0) * stride..(r - row0 + 1) * stride];
            add_row_piece(line, wf, px0, px1, (ry1 - ry0) * dir);
        }
        r += 1;
    }
}

/// One segment piece inside a single pixel row, from `x0` to `x1`, covering height
/// `d` (signed). Splits at pixel boundaries and adds each part's trapezoid area.
#[inline]
fn add_row_piece(line: &mut [f32], wf: f32, x0: f32, x1: f32, d: f32) {
    let (lo, hi) = if x0 < x1 { (x0, x1) } else { (x1, x0) };
    let cell = |line: &mut [f32], a: f32, b: f32, dd: f32| {
        // a, b within one cell (or both clamped to an edge).
        let a = a.clamp(0.0, wf);
        let b = b.clamp(0.0, wf);
        let m = 0.5 * (a + b);
        let i = (m.floor() as usize).min(line.len() - 2);
        let f = m - i as f32;
        line[i] += dd * (1.0 - f);
        line[i + 1] += dd * f;
    };
    let span = hi - lo;
    if span < 1e-6 || lo.floor() == (hi - 1e-6).floor() || hi <= 0.0 || lo >= wf {
        cell(line, lo, hi, d);
        return;
    }
    // Parts outside the grid collapse onto its edges.
    let mut a = lo;
    let mut end = hi;
    if a < 0.0 {
        cell(line, a, 0.0, d * (0.0 - a) / span);
        a = 0.0;
    }
    if end > wf {
        cell(line, wf, end, d * (end - wf) / span);
        end = wf;
    }
    let hi = end;
    // Walk the pixel boundaries between lo and hi.
    let mut next = a.floor() + 1.0;
    while a < hi {
        let b = next.min(hi);
        let dd = d * (b - a) / span;
        cell(line, a, b, dd);
        a = b;
        next += 1.0;
    }
}

/// Composites `color` through `mask` onto `layer` (source over, premultiplied).
pub fn composite(layer: &mut Layer, mask: &Mask, color: Color) {
    let src = color.premultiplied();
    let lw = layer.width;
    let (x0, y0, w) = (mask.x0, mask.y0, mask.w);
    let rows = &mut layer.data[y0 * lw * 4..(y0 + mask.h) * lw * 4];
    par::rows_mut(rows, lw * 4, |r, row| {
        let m = &mask.data[r * w..(r + 1) * w];
        let px = &mut row[x0 * 4..(x0 + w) * 4];
        for (p, &c) in px.chunks_exact_mut(4).zip(m) {
            if c <= 0.0 {
                continue;
            }
            let k = 1.0 - src[3] * c;
            p[0] = src[0] * c + p[0] * k;
            p[1] = src[1] * c + p[1] * k;
            p[2] = src[2] * c + p[2] * k;
            p[3] = src[3] * c + p[3] * k;
        }
    });
}

/// Fills `path` (document units) on `layer` with `color`.
pub fn fill(layer: &mut Layer, path: &Path, color: Color) {
    if let Some(m) = coverage(path, layer.width, layer.height, layer.origin, layer.density) {
        composite(layer, &m, color);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::outline::Cmd;

    #[test]
    fn square_has_exact_coverage() {
        let mut p = Path::default();
        p.cmds = vec![
            Cmd::Move([2.5, 2.0]),
            Cmd::Line([6.5, 2.0]),
            Cmd::Line([6.5, 6.0]),
            Cmd::Line([2.5, 6.0]),
            Cmd::Close,
        ];
        let m = coverage(&p, 10, 10, (0.0, 0.0), 1.0).unwrap();
        let at = |x: usize, y: usize| m.data[(y - m.y0) * m.w + (x - m.x0)];
        assert!((at(2, 3) - 0.5).abs() < 1e-5);
        assert!((at(4, 3) - 1.0).abs() < 1e-5);
        assert!((at(6, 3) - 0.5).abs() < 1e-5);
        let total: f32 = m.data.iter().sum();
        assert!((total - 16.0).abs() < 1e-3, "{total}");
    }

    #[test]
    fn diagonal_triangle_area() {
        let mut p = Path::default();
        p.cmds = vec![Cmd::Move([0.0, 0.0]), Cmd::Line([8.0, 0.0]), Cmd::Line([0.0, 8.0]), Cmd::Close];
        let m = coverage(&p, 16, 16, (0.0, 0.0), 1.0).unwrap();
        let total: f32 = m.data.iter().sum();
        assert!((total - 32.0).abs() < 1e-3, "{total}");
    }
}
