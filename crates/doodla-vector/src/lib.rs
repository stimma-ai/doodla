//! The `vector` family: paths, exact-area coverage rasterization, fills, strokes,
//! dashes, gradients, patterns, clipping, transforms, and the p5 canvas state machine.
//!
//! The entry points other crates use:
//!
//! - [`fill_path`] and [`stroke_path`] paint a [`BezPath`] into a [`Layer`] with a
//!   [`Paint`], a transform and a [`FillRule`] or [`StrokeStyle`].
//! - [`stroke_path_width`] strokes with a width that varies along the path.
//! - [`coverage`] returns the path's coverage as a [`Field`].
//!
//! Paths are in document units. `transform` maps path coordinates to document units;
//! the layer's density and origin then map document units to pixels. Gradient and
//! pattern coordinates in a [`Paint`] are in path coordinates (before `transform`).

pub mod canvas;
pub mod paint;
pub mod path_ops;
pub mod raster;
pub mod shapes;
pub mod stroke;

pub use kurbo;
pub use kurbo::{Affine, BezPath, Point, Vec2};
pub use paint::{Compose, Filter, Gradient, GradientShape, MeshPoint, MixSpace, Paint, Pattern, Source, Spread};
pub use path_ops::BoolOp;
pub use raster::{FillRule, Rasterizer};
pub use stroke::{Cap, Join, Polyline, StrokeScratch, StrokeStyle};

use doodla_core::op::Registry;
use doodla_core::{Field, Layer, Rect, par};
use std::cell::RefCell;

/// Adds this family's ops to the registry. Called once by the Python extension.
pub fn register(reg: &mut Registry) {
    let _ = reg;
}

thread_local! {
    static RASTER: RefCell<Rasterizer> = RefCell::new(Rasterizer::new());
    static STROKE_SCRATCH: RefCell<StrokeScratch> = RefCell::new(StrokeScratch::default());
}

/// Runs `f` with this thread's reusable rasterizer.
pub fn with_rasterizer<R>(f: impl FnOnce(&mut Rasterizer) -> R) -> R {
    RASTER.with(|r| match r.try_borrow_mut() {
        Ok(mut r) => f(&mut r),
        Err(_) => f(&mut Rasterizer::new()),
    })
}

/// Runs `f` with this thread's reusable stroke scratch buffers.
pub fn with_stroke_scratch<R>(f: impl FnOnce(&mut StrokeScratch) -> R) -> R {
    STROKE_SCRATCH.with(|s| match s.try_borrow_mut() {
        Ok(mut s) => f(&mut s),
        Err(_) => f(&mut StrokeScratch::default()),
    })
}

/// Document units to the pixels of `layer`.
pub fn doc_to_pixels(layer: &Layer) -> Affine {
    Affine::scale(layer.density) * Affine::translate((-layer.origin.0, -layer.origin.1))
}

/// The largest factor by which `xf` stretches any direction.
pub fn max_scale(xf: Affine) -> f64 {
    let [a, b, c, d, _, _] = xf.as_coeffs();
    let t = a * a + b * b + c * c + d * d;
    let det = a * d - b * c;
    ((t + (t * t - 4.0 * det * det).max(0.0).sqrt()) * 0.5).sqrt()
}

/// Flattening tolerance in path units for a path drawn through `to_pixels`.
pub fn tolerance_for(to_pixels: Affine) -> f64 {
    raster::TOLERANCE / max_scale(to_pixels).max(1e-12)
}

/// Paints coverage of the edges currently in `ras` into `layer`.
pub(crate) fn paint_raster(ras: &mut Rasterizer, layer: &mut Layer, paint: &Paint, to_pixels: Affine, rule: FillRule) {
    paint::prepare_replace(layer, paint);
    let shader = paint::Shader::new(paint, to_pixels, layer.width);
    let (w, h) = (layer.width, layer.height);
    if let Some(b) = ras.bounds(h) {
        layer.mark_dirty_rows(b.y0, b.y1);
    }
    ras.render(&mut layer.data, w * 4, h, rule, |y, x0, cov, row| shader.span(y, x0, cov, row));
}

/// Fills `path` into `layer`.
pub fn fill_path(layer: &mut Layer, path: &BezPath, paint: &Paint, transform: Affine, rule: FillRule) {
    let px = doc_to_pixels(layer) * transform;
    with_rasterizer(|ras| {
        ras.reset(layer.width);
        ras.add_path(path, px);
        paint_raster(ras, layer, paint, px, rule);
    });
}

/// Fills already-flattened polygons (path coordinates) into `layer`.
pub fn fill_polylines(layer: &mut Layer, lines: &[Polyline], paint: &Paint, transform: Affine, rule: FillRule) {
    let px = doc_to_pixels(layer) * transform;
    with_rasterizer(|ras| {
        ras.reset(layer.width);
        for pl in lines {
            ras.add_polygon_xf(&pl.pts, px);
        }
        paint_raster(ras, layer, paint, px, rule);
    });
}

/// Strokes `path` into `layer`. The width, dashes and joins are in path units, so a
/// non-uniform `transform` stretches the stroke as it does the path.
pub fn stroke_path(layer: &mut Layer, path: &BezPath, paint: &Paint, style: &StrokeStyle, transform: Affine) {
    let px = doc_to_pixels(layer) * transform;
    let lines = stroke::flatten(path, tolerance_for(px));
    stroke_polylines(layer, &lines, paint, style, transform);
}

/// Strokes already-flattened polylines (path coordinates) into `layer`.
pub fn stroke_polylines(layer: &mut Layer, lines: &[Polyline], paint: &Paint, style: &StrokeStyle, transform: Affine) {
    let r = style.width * 0.5;
    if r <= 0.0 || lines.is_empty() {
        return;
    }
    if style.dash.is_empty() {
        let px = doc_to_pixels(layer) * transform;
        let tol = tolerance_for(px);
        with_rasterizer(|ras| {
            with_stroke_scratch(|scratch| {
                ras.reset(layer.width);
                for pl in lines {
                    stroke::outline_const_scratch(pl, r, style, tol, scratch, &mut |c| ras.add_polygon_xf(c, px));
                }
                paint_raster(ras, layer, paint, px, FillRule::NonZero);
            });
        });
        return;
    }
    let with_r: Vec<(Polyline, Vec<f64>)> = lines.iter().map(|pl| (pl.clone(), vec![r; pl.pts.len()])).collect();
    stroke_with_radii(layer, &with_r, paint, style, transform);
}

/// Most dashes one stroke call cuts; finer patterns are drawn as their average.
pub const MAX_DASHES: usize = 1_000_000;

/// Most vertices a width profile adds when it densifies a path.
pub const MAX_PROFILE_VERTICES: f64 = 500_000.0;

/// Strokes polylines with a half width per vertex.
pub fn stroke_with_radii(
    layer: &mut Layer,
    lines: &[(Polyline, Vec<f64>)],
    paint: &Paint,
    style: &StrokeStyle,
    transform: Affine,
) {
    let px = doc_to_pixels(layer) * transform;
    let tol = tolerance_for(px);
    let dashed;
    let faded;
    let mut paint = paint;
    let lines = if style.dash.is_empty() {
        lines
    } else {
        let period: f64 = style.dash.iter().sum::<f64>() * if style.dash.len() % 2 == 1 { 2.0 } else { 1.0 };
        let len: f64 = lines.iter().map(|(pl, _)| pl.length()).sum();
        let dashes = len / period.max(1e-300) * (style.dash.len() as f64 / 2.0).ceil();
        if dashes > MAX_DASHES as f64 || !dashes.is_finite() {
            // Dashes this fine cannot be told apart: draw the line they average to.
            let on: f64 = style.dash.iter().step_by(2).sum::<f64>()
                + if style.dash.len() % 2 == 1 { style.dash.iter().skip(1).step_by(2).sum::<f64>() } else { 0.0 };
            faded = Paint { opacity: paint.opacity * (on / period).clamp(0.0, 1.0) as f32, ..paint.clone() };
            paint = &faded;
            lines
        } else {
            dashed = stroke::dash(lines, &style.dash, style.dash_offset);
            &dashed[..]
        }
    };
    with_rasterizer(|ras| {
        with_stroke_scratch(|scratch| {
            ras.reset(layer.width);
            for (pl, radii) in lines {
                stroke::outline_scratch(pl, radii, style, tol, scratch, &mut |c| ras.add_polygon_xf(c, px));
            }
            paint_raster(ras, layer, paint, px, FillRule::NonZero);
        });
    });
}

/// Strokes `path` with a width that varies along it. `width(t, tangent)` gives the full
/// width at fraction `t` (0..1) of the path's total length, where the path runs in the
/// unit direction `tangent`. Calligraphic, tapered and pressure strokes are all this
/// call. `style.width` is ignored; caps, joins and dashes apply.
pub fn stroke_path_width(
    layer: &mut Layer,
    path: &BezPath,
    paint: &Paint,
    style: &StrokeStyle,
    width: &dyn Fn(f64, Vec2) -> f64,
    transform: Affine,
) {
    let px = doc_to_pixels(layer) * transform;
    let tol = tolerance_for(px);
    let lines = stroke::flatten(path, tol);
    let with_r = vary_width(&lines, width, 2.0 / max_scale(px).max(1e-12));
    stroke_with_radii(layer, &with_r, paint, style, transform);
}

/// Strokes already-flattened polylines with a broad nib (see [`stroke_path_nib`]).
pub fn stroke_polylines_nib(
    layer: &mut Layer,
    lines: &[Polyline],
    paint: &Paint,
    width: &dyn Fn(f64) -> f64,
    angle: f64,
    hairline: f64,
    transform: Affine,
) {
    let px = doc_to_pixels(layer) * transform;
    let tol = tolerance_for(px);
    let step = 1.0 / max_scale(px).max(1e-12);
    let with_r = vary_width(lines, &|t, _| width(t), step);
    let nib = Vec2::new(angle.cos(), angle.sin());
    let thin = StrokeStyle { cap: Cap::Round, join: Join::Round, ..Default::default() };
    with_rasterizer(|ras| {
        with_stroke_scratch(|scratch| {
            ras.reset(layer.width);
            for (pl, radii) in &with_r {
                let n = pl.pts.len();
                let m = if pl.closed { n } else { n.saturating_sub(1) };
                for i in 0..m {
                    let j = (i + 1) % n;
                    let (a, b) = (pl.pts[i], pl.pts[j]);
                    let (na, nb) = (nib * radii[i], nib * radii[j]);
                    let mut quad = [a - na, a + na, b + nb, b - nb];
                    // Wind every piece the way stroke outlines wind, so overlaps with each
                    // other and with the hairline add up (nonzero union).
                    let area: f64 = (0..4).map(|k| quad[k].to_vec2().cross(quad[(k + 1) % 4].to_vec2())).sum();
                    if area > 0.0 {
                        quad.reverse();
                    }
                    ras.add_polygon_xf(&quad, px);
                }
                if hairline > 0.0 {
                    stroke::outline_const_scratch(pl, hairline * 0.5, &thin, tol, scratch, &mut |c| {
                        ras.add_polygon_xf(c, px)
                    });
                }
            }
            paint_raster(ras, layer, paint, px, FillRule::NonZero);
        });
    });
}

/// Strokes `path` with a broad nib: a line segment `width(t)` long, held at `angle`
/// (radians, in path coordinates), swept along the path. Strokes are wide moving
/// across the nib and hairlines moving along it, with sharp terminals, as with a
/// calligraphy pen. `hairline` is the thinnest width (in path units) anywhere.
pub fn stroke_path_nib(
    layer: &mut Layer,
    path: &BezPath,
    paint: &Paint,
    width: &dyn Fn(f64) -> f64,
    angle: f64,
    hairline: f64,
    transform: Affine,
) {
    let px = doc_to_pixels(layer) * transform;
    let lines = stroke::flatten(path, tolerance_for(px));
    stroke_polylines_nib(layer, &lines, paint, width, angle, hairline, transform);
}

/// Paints `paint` into `layer` using `mask`'s alpha channel as coverage. `mask` must
/// have the same pixel dimensions as `layer`.
pub fn paint_mask(layer: &mut Layer, mask: &Layer, paint: &Paint, transform: Affine) {
    if layer.width != mask.width || layer.height != mask.height || layer.width == 0 || layer.height == 0 {
        return;
    }
    paint::prepare_replace(layer, paint);
    let px = doc_to_pixels(layer) * transform;
    let shader = paint::Shader::new(paint, px, layer.width);
    let w = layer.width;
    let stride = w * 4;
    let mask_data = &mask.data;

    let shade_row = |y: usize, dst_row: &mut [f32]| {
        let mrow = &mask_data[y * stride..(y + 1) * stride];
        let mut x0 = 0usize;
        while x0 < w && mrow[x0 * 4 + 3] <= 0.0 {
            x0 += 1;
        }
        if x0 == w {
            return;
        }
        let mut x1 = w;
        while x1 > x0 && mrow[(x1 - 1) * 4 + 3] <= 0.0 {
            x1 -= 1;
        }
        let mut cov = vec![0.0f32; x1 - x0];
        for (i, c) in cov.iter_mut().enumerate() {
            *c = mrow[(x0 + i) * 4 + 3].clamp(0.0, 1.0);
        }
        shader.span(y, x0, &cov, dst_row);
    };

    let (y0, y1) = mask.dirty_row_range();
    if y0 >= y1 {
        return;
    }
    layer.mark_dirty_rows(y0, y1);
    let rows = &mut layer.data[y0 * stride..y1 * stride];
    let bh = y1 - y0;
    if bh >= 64 && w * bh >= 16_384 {
        par::bands_mut(rows, stride, 16, |band_y, band| {
            let nrows = band.len() / stride;
            for r in 0..nrows {
                shade_row(y0 + band_y + r, &mut band[r * stride..(r + 1) * stride]);
            }
        });
    } else {
        for (r, dst_row) in rows.chunks_mut(stride).enumerate() {
            shade_row(y0 + r, dst_row);
        }
    }
}

/// Per-vertex half widths from a width function over the total length, densifying so
/// that no segment is longer than `step`.
pub fn vary_width(lines: &[Polyline], width: &dyn Fn(f64, Vec2) -> f64, step: f64) -> Vec<(Polyline, Vec<f64>)> {
    // Paths far longer than the canvas would densify into billions of vertices; a
    // coarser profile step keeps the count bounded.
    let len: f64 = lines.iter().map(|l| l.length()).sum();
    let step = if len.is_finite() { step.max(len / MAX_PROFILE_VERTICES) } else { f64::INFINITY };
    let lines: Vec<Polyline> = lines.iter().map(|pl| stroke::densify(pl, step)).collect();
    let total: f64 = lines.iter().map(|l| l.length()).sum::<f64>().max(1e-12);
    let mut done = 0.0;
    let mut out = Vec::with_capacity(lines.len());
    for pl in lines {
        let n = pl.pts.len();
        let cum = stroke::cumulative_lengths(&pl.pts);
        let radii = (0..n)
            .map(|i| {
                let prev = if i > 0 {
                    pl.pts[i - 1]
                } else if pl.closed {
                    pl.pts[n - 1]
                } else {
                    pl.pts[i]
                };
                let next = if i + 1 < n {
                    pl.pts[i + 1]
                } else if pl.closed {
                    pl.pts[0]
                } else {
                    pl.pts[i]
                };
                let d = next - prev;
                let tan = if d.hypot() > 0.0 { d / d.hypot() } else { Vec2::new(1.0, 0.0) };
                (width((done + cum[i]) / total, tan) * 0.5).max(0.0)
            })
            .collect();
        done += pl.length();
        out.push((pl, radii));
    }
    out
}

/// The coverage (0..1) of `path` on the pixel grid of `like`.
pub fn coverage(path: &BezPath, transform: Affine, rule: FillRule, like: &Layer) -> Field {
    coverage_on(path, transform, rule, like.width, like.height, like.extent())
}

/// The coverage (0..1) of `path` on a `width x height` grid covering `extent`.
pub fn coverage_on(
    path: &BezPath,
    transform: Affine,
    rule: FillRule,
    width: usize,
    height: usize,
    extent: Rect,
) -> Field {
    let mut f = Field::new(width, height, extent);
    let px = Affine::scale_non_uniform(width as f64 / extent.w, height as f64 / extent.h)
        * Affine::translate((-extent.x, -extent.y))
        * transform;
    with_rasterizer(|ras| {
        ras.reset(width);
        ras.add_path(path, px);
        ras.render(&mut f.data, width, height, rule, |_, x0, cov, row| {
            row[x0..x0 + cov.len()].copy_from_slice(cov);
        });
    });
    f
}

/// Coverage of polygons (path coordinates mapped by `to_pixels`) on a pixel grid,
/// accumulated into `out` (row-major, `width x height`) with `combine(old, cov)`.
pub fn coverage_into(
    out: &mut [f32],
    width: usize,
    height: usize,
    to_pixels: Affine,
    lines: &[Polyline],
    rule: FillRule,
    combine: &(dyn Fn(f32, f32) -> f32 + Sync),
) {
    with_rasterizer(|ras| {
        ras.reset(width);
        for pl in lines {
            ras.add_polygon_xf(&pl.pts, to_pixels);
        }
        ras.render(out, width, height, rule, |_, x0, cov, row| {
            for (o, &c) in row[x0..x0 + cov.len()].iter_mut().zip(cov) {
                *o = combine(*o, c);
            }
        });
    });
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::Color;
    use std::sync::Arc;

    #[test]
    fn fill_and_stroke_a_layer() {
        let mut l = Layer::new(64, 64, 2.0);
        let mut p = BezPath::new();
        p.move_to((4.0, 4.0));
        p.line_to((28.0, 4.0));
        p.line_to((28.0, 28.0));
        p.close_path();
        fill_path(&mut l, &p, &Paint::solid(Color::rgb(1.0, 0.0, 0.0)), Affine::IDENTITY, FillRule::NonZero);
        // Inside the triangle at document (24, 8) -> pixel (48, 16).
        assert!((l.pixel(48, 16)[0] - 1.0).abs() < 1e-6);
        assert_eq!(l.pixel(10, 50)[3], 0.0);
        let st = StrokeStyle { width: 2.0, ..Default::default() };
        stroke_path(&mut l, &p, &Paint::solid(Color::BLACK), &st, Affine::IDENTITY);
        // On the top edge.
        assert!(l.pixel(30, 8)[3] > 0.99);
        assert!(l.pixel(30, 8)[0] < 0.01);
        let c = coverage(&p, Affine::IDENTITY, FillRule::NonZero, &l);
        let total: f32 = c.data.iter().sum();
        assert!((total - 0.5 * 24.0 * 24.0 * 4.0).abs() < 0.5);
    }

    fn xorshift(seed: &mut u64) -> f64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        (*seed >> 11) as f64 / (1u64 << 53) as f64
    }

    fn max_diff(a: &Layer, b: &Layer) -> f32 {
        a.data.iter().zip(&b.data).map(|(x, y)| (x - y).abs()).fold(0.0, f32::max)
    }

    #[test]
    fn fused_circle_matches_general_fill_and_stroke() {
        let mut seed = 0xdead_beef_1234_5678u64;
        for i in 0..60 {
            let mut r = || xorshift(&mut seed);
            let (w, h) = (48usize, 40usize);
            let (cx, cy) = (r() * 60.0 - 6.0, r() * 50.0 - 5.0);
            let rad = if i % 3 == 0 { r() * 2.0 } else { r() * 25.0 };
            let hw = if i % 4 == 0 { 0.0 } else { r() * 6.0 };
            let fill = (i % 5 != 4).then(|| Color::rgba(r() as f32, r() as f32, r() as f32, (0.3 + r() * 0.7) as f32));
            let stroke = (hw > 0.0).then(|| Color::rgba(r() as f32, 0.2, r() as f32, (0.2 + r() * 0.8) as f32));
            let bg = Color::rgba(0.3, 0.5, 0.7, 0.6);
            let mut fast = Layer::filled(w, h, 1.0, bg);
            raster::draw_circle_solid(
                &mut fast,
                cx,
                cy,
                rad,
                fill.map(|c| c.premultiplied()),
                rad + hw,
                (rad - hw).max(0.0),
                stroke.map(|c| c.premultiplied()),
            );
            let mut general = Layer::filled(w, h, 1.0, bg);
            let steps = 6000;
            if let Some(c) = fill {
                with_rasterizer(|ras| {
                    ras.reset(w);
                    ras.add_ellipse_xf(cx, cy, rad, rad, steps, Affine::IDENTITY, false);
                    paint_raster(ras, &mut general, &Paint::solid(c), Affine::IDENTITY, FillRule::NonZero);
                });
            }
            if let Some(c) = stroke {
                with_rasterizer(|ras| {
                    ras.reset(w);
                    ras.add_ellipse_xf(cx, cy, rad + hw, rad + hw, steps, Affine::IDENTITY, false);
                    if rad > hw {
                        ras.add_ellipse_xf(cx, cy, rad - hw, rad - hw, steps, Affine::IDENTITY, true);
                    }
                    paint_raster(ras, &mut general, &Paint::solid(c), Affine::IDENTITY, FillRule::NonZero);
                });
            }
            let d = max_diff(&fast, &general);
            assert!(d < 4e-3, "circle {i} ({cx:.2}, {cy:.2}) r {rad:.3} hw {hw:.3}: max diff {d}");
        }
    }

    #[test]
    fn direct_rects_match_general_polygons() {
        let mut seed = 0x5eed_0000_1111_2222u64;
        let g = Gradient::new(
            GradientShape::Linear { p0: Point::new(0.0, 0.0), p1: Point::new(40.0, 30.0) },
            vec![(0.0, Color::rgb(1.0, 0.0, 0.0)), (1.0, Color::rgb(0.0, 0.0, 1.0))],
            MixSpace::Oklab,
            Spread::Pad,
        );
        for i in 0..60 {
            let mut r = || xorshift(&mut seed);
            let (x0, y0) = (r() * 50.0 - 8.0, r() * 40.0 - 8.0);
            let (x1, y1) = (x0 + r() * 30.0, y0 + if i % 7 == 0 { r() * 0.8 } else { r() * 30.0 });
            let src = match i % 3 {
                0 => Source::Solid(Color::rgba(0.2, 0.9, 0.4, 1.0)),
                1 => Source::Solid(Color::rgba(0.9, 0.1, 0.4, 0.55)),
                _ => Source::Gradient(Arc::new(g.clone())),
            };
            let paint =
                Paint { opacity: if i % 2 == 0 { 1.0 } else { 0.7 }, ..Paint::solid(Color::BLACK).with_source(src) };
            let bg = Color::rgba(0.4, 0.4, 0.1, 0.8);
            let mut fast = Layer::filled(40, 32, 1.0, bg);
            paint::fill_rect_aa(&mut fast, x0, y0, x1, y1, &paint, Affine::IDENTITY);
            let mut general = Layer::filled(40, 32, 1.0, bg);
            with_rasterizer(|ras| {
                ras.reset(40);
                ras.add_polygon(&[Point::new(x0, y0), Point::new(x1, y0), Point::new(x1, y1), Point::new(x0, y1)]);
                paint_raster(ras, &mut general, &paint, Affine::IDENTITY, FillRule::NonZero);
            });
            let d = max_diff(&fast, &general);
            assert!(d < 1e-4, "rect {i} ({x0:.2}, {y0:.2})-({x1:.2}, {y1:.2}): max diff {d}");
        }
    }

    #[test]
    fn scale_of_transforms() {
        assert!((max_scale(Affine::scale_non_uniform(2.0, 5.0)) - 5.0).abs() < 1e-12);
        assert!((max_scale(Affine::rotate(0.7) * Affine::scale(3.0)) - 3.0).abs() < 1e-9);
    }
}
