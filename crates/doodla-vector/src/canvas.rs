//! The p5 drawing state machine: style, transform stack, shapes, `begin_shape`,
//! clipping and images, drawing into any [`Layer`].
//!
//! Coordinates are document units. Every verb reads the current style, as p5 does:
//! a shape is filled with the fill paint, then stroked with the stroke paint.

use crate::paint::{Compose, Filter, Paint, Pattern, Source};
use crate::raster::FillRule;
use crate::stroke::{Polyline, StrokeStyle};
use crate::{doc_to_pixels, shapes, stroke, tolerance_for};
use doodla_core::color::ColorMode;
use doodla_core::{BlendMode, Color, Error, Layer, Result};
use kurbo::{Affine, BezPath, Point, Vec2};
use std::f64::consts::TAU;
use std::sync::Arc;

/// How the four numbers of `rect`, `ellipse` and `image` are read (p5
/// `rectMode`, `ellipseMode`, `imageMode`).
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Mode {
    /// `x, y` is the top-left corner, then width and height.
    #[default]
    Corner,
    /// `x1, y1, x2, y2` are opposite corners.
    Corners,
    /// `x, y` is the center, then width and height.
    Center,
    /// `x, y` is the center, then half width and half height.
    Radius,
}

impl Mode {
    /// Parses `corner`, `corners`, `center`, `radius`.
    pub fn parse(s: &str) -> Result<Mode> {
        match s.to_ascii_lowercase().as_str() {
            "corner" => Ok(Mode::Corner),
            "corners" => Ok(Mode::Corners),
            "center" => Ok(Mode::Center),
            "radius" => Ok(Mode::Radius),
            _ => Err(Error::value(format!("'{s}' is not a mode; use CORNER, CORNERS, CENTER or RADIUS"))),
        }
    }

    /// The box `(x, y, w, h)` with `x, y` the top-left corner. As in p5, negative
    /// sizes count as their absolute value (a CORNER box keeps its anchor).
    pub fn resolve(self, a: f64, b: f64, c: f64, d: f64) -> (f64, f64, f64, f64) {
        match self {
            Mode::Corner => (a, b, c.abs(), d.abs()),
            Mode::Corners => (a.min(c), b.min(d), (c - a).abs(), (d - b).abs()),
            Mode::Center => (a - c.abs() / 2.0, b - d.abs() / 2.0, c.abs(), d.abs()),
            Mode::Radius => (a - c.abs(), b - d.abs(), 2.0 * c.abs(), 2.0 * d.abs()),
        }
    }
}

/// The vertex grouping of `begin_shape`.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ShapeKind {
    /// One outline through every vertex (the default).
    #[default]
    Polygon,
    /// Each vertex is a point.
    Points,
    /// Each pair is a line.
    Lines,
    /// Each three are a triangle.
    Triangles,
    /// Triangles sharing the first vertex.
    TriangleFan,
    /// Each vertex makes a triangle with the two before it.
    TriangleStrip,
    /// Each four are a quad.
    Quads,
    /// Each pair makes a quad with the pair before it.
    QuadStrip,
}

impl ShapeKind {
    /// Parses p5 names (`POINTS`, `TRIANGLE_STRIP`, ...), any case.
    pub fn parse(s: &str) -> Result<ShapeKind> {
        Ok(match s.to_ascii_lowercase().replace('-', "_").as_str() {
            "polygon" | "" => ShapeKind::Polygon,
            "points" => ShapeKind::Points,
            "lines" => ShapeKind::Lines,
            "triangles" => ShapeKind::Triangles,
            "triangle_fan" => ShapeKind::TriangleFan,
            "triangle_strip" => ShapeKind::TriangleStrip,
            "quads" => ShapeKind::Quads,
            "quad_strip" => ShapeKind::QuadStrip,
            _ => {
                return Err(Error::value(format!(
                    "'{s}' is not a shape kind; use POINTS, LINES, TRIANGLES, TRIANGLE_FAN, TRIANGLE_STRIP, QUADS or QUAD_STRIP"
                )));
            }
        })
    }
}

/// How `arc` closes (p5 `OPEN`, `CHORD`, `PIE`). Without a mode the fill is a pie and
/// the stroke is open, as in p5.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum ArcMode {
    /// Fill as a pie, stroke the curve only.
    #[default]
    Default,
    /// Fill to the chord, stroke the curve only.
    Open,
    /// Fill and stroke closed by the chord.
    Chord,
    /// Fill and stroke closed through the center.
    Pie,
}

impl ArcMode {
    /// Parses `open`, `chord`, `pie`.
    pub fn parse(s: &str) -> Result<ArcMode> {
        match s.to_ascii_lowercase().as_str() {
            "open" => Ok(ArcMode::Open),
            "chord" => Ok(ArcMode::Chord),
            "pie" => Ok(ArcMode::Pie),
            _ => Err(Error::value(format!("'{s}' is not an arc mode; use OPEN, CHORD or PIE"))),
        }
    }
}

/// Everything `push` saves and `pop` restores.
#[derive(Clone, Debug)]
pub struct Style {
    /// Fill paint source, or none (`no_fill`).
    pub fill: Option<Source>,
    /// Stroke paint source, or none (`no_stroke`).
    pub stroke: Option<Source>,
    /// Weight, caps, joins, miter limit and dashes.
    pub line: StrokeStyle,
    /// `rect_mode`.
    pub rect_mode: Mode,
    /// `ellipse_mode`.
    pub ellipse_mode: Mode,
    /// `image_mode`.
    pub image_mode: Mode,
    /// Blend mode for drawing.
    pub blend: BlendMode,
    /// Over, replace or erase.
    pub compose: Compose,
    /// `erase(fill, stroke)` strengths 0..1, while erasing.
    pub erase: Option<(f32, f32)>,
    /// `tint` for images.
    pub tint: Option<Color>,
    /// How numeric color arguments are read.
    pub color_mode: ColorMode,
    /// Whether angles are in degrees (`angle_mode(DEGREES)`).
    pub degrees: bool,
    /// User space to document units.
    pub transform: Affine,
    /// Clip mask on the layer's pixel grid.
    pub clip: Option<Arc<Vec<f32>>>,
    /// `curve_tightness`.
    pub curve_tightness: f64,
    /// Fill rule for shapes with several contours.
    pub fill_rule: FillRule,
    /// Smooth image sampling (`smooth` / `no_smooth`).
    pub smooth: bool,
    /// Overall opacity multiplier for everything drawn, 0..1.
    pub opacity: f32,
    /// Interpolate images in linear light when `image()` resamples them.
    pub linear_images: bool,
}

impl Default for Style {
    fn default() -> Self {
        Self {
            fill: Some(Source::Solid(Color::WHITE)),
            stroke: Some(Source::Solid(Color::BLACK)),
            line: StrokeStyle::default(),
            rect_mode: Mode::Corner,
            ellipse_mode: Mode::Center,
            image_mode: Mode::Corner,
            blend: BlendMode::Normal,
            compose: Compose::Over,
            erase: None,
            tint: None,
            color_mode: ColorMode::default(),
            degrees: false,
            transform: Affine::IDENTITY,
            clip: None,
            curve_tightness: 0.0,
            fill_rule: FillRule::NonZero,
            smooth: true,
            opacity: 1.0,
            linear_images: true,
        }
    }
}

#[derive(Clone, Copy, Debug)]
enum Vtx {
    Plain(Point),
    Curve(Point),
    Bezier(Point, Point, Point),
    Quad(Point, Point),
}

impl Vtx {
    fn end(&self) -> Point {
        match *self {
            Vtx::Plain(p) | Vtx::Curve(p) | Vtx::Bezier(_, _, p) | Vtx::Quad(_, p) => p,
        }
    }
}

#[derive(Clone, Debug, Default)]
struct ShapeBuilder {
    kind: ShapeKind,
    main: Vec<Vtx>,
    /// The fill and stroke current when each main vertex was added (p5 paints each
    /// group of a POINTS ... QUAD_STRIP shape with its last vertex's colors).
    paints: Vec<(Option<Source>, Option<Source>)>,
    contours: Vec<Vec<Vtx>>,
    in_contour: bool,
}

#[derive(Clone, Debug, Default)]
struct ClipCapture {
    polys: Vec<Vec<Point>>,
    invert: bool,
    rule: FillRule,
}

/// The p5 state machine. Holds no pixels: every drawing verb takes the target layer.
#[derive(Clone, Debug, Default)]
pub struct Canvas2D {
    /// Current style.
    pub style: Style,
    stack: Vec<Style>,
    shape: Option<ShapeBuilder>,
    capture: Option<ClipCapture>,
}

/// p5 blend mode names to a blend mode and compose operation.
pub fn parse_blend(name: &str) -> Result<(BlendMode, Compose)> {
    let key = doodla_core::op::snake_case(name).replace('-', "_");
    Ok(match key.as_str() {
        "blend" | "normal" | "source_over" => (BlendMode::Normal, Compose::Over),
        "darkest" => (BlendMode::Darken, Compose::Over),
        "lightest" => (BlendMode::Lighten, Compose::Over),
        "dodge" => (BlendMode::ColorDodge, Compose::Over),
        "burn" => (BlendMode::ColorBurn, Compose::Over),
        "replace" | "copy" => (BlendMode::Normal, Compose::Replace),
        "add" | "lighter" => (BlendMode::Normal, Compose::Add),
        "remove" | "destination_out" => (BlendMode::Normal, Compose::Erase),
        _ => (BlendMode::parse(&key)?, Compose::Over),
    })
}

impl Canvas2D {
    /// A canvas state with p5's defaults: white fill, black 1-unit stroke.
    pub fn new() -> Self {
        Self::default()
    }

    // -- State stack and transforms ------------------------------------------------

    /// Saves the style and transform.
    pub fn push(&mut self) {
        self.stack.push(self.style.clone());
    }

    /// Restores the last saved style and transform.
    pub fn pop(&mut self) -> Result<()> {
        let degrees = self.style.degrees;
        self.style = self.stack.pop().ok_or_else(|| Error::runtime("pop() without a matching push()"))?;
        // The angle mode is sketch state, not style: p5's pop() keeps it.
        self.style.degrees = degrees;
        Ok(())
    }

    /// Removes the clip from the current style and every saved one (for when the
    /// target's pixel grid changes).
    pub fn drop_clips(&mut self) {
        self.style.clip = None;
        for st in &mut self.stack {
            st.clip = None;
        }
        if let Some(cap) = &mut self.capture {
            cap.polys.clear();
        }
    }

    /// How deep the push stack is.
    pub fn depth(&self) -> usize {
        self.stack.len()
    }

    /// Converts an angle argument to radians under the current angle mode.
    pub fn angle(&self, a: f64) -> f64 {
        if self.style.degrees { a.to_radians() } else { a }
    }

    fn apply(&mut self, m: Affine) {
        self.style.transform *= m;
    }

    /// Moves the origin.
    pub fn translate(&mut self, x: f64, y: f64) {
        self.apply(Affine::translate((x, y)));
    }

    /// Rotates clockwise on screen by `a` (radians or degrees per `angle_mode`).
    pub fn rotate(&mut self, a: f64) {
        let a = self.angle(a);
        self.apply(Affine::rotate(a));
    }

    /// Scales.
    pub fn scale(&mut self, sx: f64, sy: f64) {
        self.apply(Affine::scale_non_uniform(sx, sy));
    }

    /// Shears along x by angle `a`.
    pub fn shear_x(&mut self, a: f64) {
        let a = self.angle(a);
        self.apply(Affine::new([1.0, 0.0, a.tan(), 1.0, 0.0, 0.0]));
    }

    /// Shears along y by angle `a`.
    pub fn shear_y(&mut self, a: f64) {
        let a = self.angle(a);
        self.apply(Affine::new([1.0, a.tan(), 0.0, 1.0, 0.0, 0.0]));
    }

    /// Multiplies the transform by `[a, b, c, d, e, f]` (canvas order).
    pub fn apply_matrix(&mut self, m: [f64; 6]) {
        self.apply(Affine::new(m));
    }

    /// Back to the identity transform.
    pub fn reset_matrix(&mut self) {
        self.style.transform = Affine::IDENTITY;
    }

    // -- Paint -----------------------------------------------------------------------

    fn paint(&self, src: &Source, stroke: bool) -> Paint {
        let s = &self.style;
        if let Some((f, k)) = s.erase {
            let a = if stroke { k } else { f };
            return Paint {
                source: Source::Solid(Color::rgba(0.0, 0.0, 0.0, a)),
                blend: BlendMode::Normal,
                compose: Compose::Erase,
                opacity: s.opacity,
                clip: s.clip.clone(),
            };
        }
        Paint { source: src.clone(), blend: s.blend, compose: s.compose, opacity: s.opacity, clip: s.clip.clone() }
    }

    /// Sets the blend mode by p5 or doodla name.
    pub fn blend_mode(&mut self, name: &str) -> Result<()> {
        let (b, c) = parse_blend(name)?;
        self.style.blend = b;
        self.style.compose = c;
        Ok(())
    }

    /// Flattening tolerance in user units for drawing into `layer`.
    pub fn tolerance(&self, layer: &Layer) -> f64 {
        tolerance_for(doc_to_pixels(layer) * self.style.transform)
    }

    /// Fills `fill` and strokes `stroke` (user-space polylines) with the current style,
    /// or adds the fill outlines to the clip being recorded.
    pub fn draw(&mut self, layer: &mut Layer, fill: &[Polyline], stroke: &[Polyline]) {
        if let Some(cap) = &mut self.capture {
            let px = doc_to_pixels(layer) * self.style.transform;
            for pl in fill {
                cap.polys.push(pl.pts.iter().map(|p| px * *p).collect());
            }
            return;
        }
        let xf = self.style.transform;
        if let Some(src) = &self.style.fill {
            if !fill.is_empty() {
                let paint = self.paint(src, false);
                crate::fill_polylines(layer, fill, &paint, xf, self.style.fill_rule);
            }
        }
        if let Some(src) = &self.style.stroke {
            if !stroke.is_empty() && self.style.line.width > 0.0 {
                let paint = self.paint(src, true);
                crate::stroke_polylines(layer, stroke, &paint, &self.style.line, xf);
            }
        }
    }

    /// Draws a path with the current fill and stroke.
    pub fn draw_path(&mut self, layer: &mut Layer, path: &BezPath) {
        let lines = stroke::flatten(path, self.tolerance(layer));
        self.draw(layer, &lines, &lines);
    }

    /// Strokes a path whose width varies: `width(t, tangent)` gives the full width at
    /// fraction `t` of its length. Fills it first if a fill is set.
    pub fn draw_path_width(&mut self, layer: &mut Layer, path: &BezPath, width: &dyn Fn(f64, Vec2) -> f64) {
        let tol = self.tolerance(layer);
        let lines = stroke::flatten(path, tol);
        let stroke_src = self.style.stroke.take();
        self.draw(layer, &lines, &[]);
        self.style.stroke = stroke_src;
        if self.capture.is_some() {
            return;
        }
        let Some(src) = &self.style.stroke else { return };
        let px = doc_to_pixels(layer) * self.style.transform;
        let step = 1.5 / crate::max_scale(px).max(1e-12);
        let with_r = crate::vary_width(&lines, width, step);
        let paint = self.paint(src, true);
        crate::stroke_with_radii(layer, &with_r, &paint, &self.style.line, self.style.transform);
    }

    /// Strokes a path with a broad nib held at `angle` (see [`crate::stroke_path_nib`]),
    /// filling it first if a fill is set. `width(t)` is the nib width at fraction `t`.
    pub fn draw_path_nib(
        &mut self,
        layer: &mut Layer,
        path: &BezPath,
        width: &dyn Fn(f64) -> f64,
        angle: f64,
        thin: f64,
    ) {
        let lines = stroke::flatten(path, self.tolerance(layer));
        let stroke_src = self.style.stroke.take();
        self.draw(layer, &lines, &[]);
        self.style.stroke = stroke_src;
        if self.capture.is_some() {
            return;
        }
        let Some(src) = &self.style.stroke else { return };
        let paint = self.paint(src, true);
        let hair = thin * width(0.5).max(0.0);
        crate::stroke_polylines_nib(layer, &lines, &paint, width, angle, hair, self.style.transform);
    }

    /// Whether the active fill or stroke needs full shader compositing (gradient,
    /// pattern, non-normal blend, replace/erase, clip, or overall opacity < 1).
    pub fn has_rich_paint(&self, stroke: bool) -> bool {
        let s = &self.style;
        if s.erase.is_some()
            || s.blend != BlendMode::Normal
            || s.compose != Compose::Over
            || s.clip.is_some()
            || s.opacity < 1.0
        {
            return true;
        }
        let src = if stroke { s.stroke.as_ref() } else { s.fill.as_ref() };
        matches!(src, Some(Source::Gradient(_) | Source::Pattern(_)))
    }

    /// Paints `mask`'s alpha channel into `layer` using the current fill or stroke
    /// paint (or an explicit `override_src`), respecting transform, blend, compose,
    /// opacity, and clip.
    pub fn paint_mask(&self, layer: &mut Layer, mask: &Layer, stroke: bool, override_src: Option<&Source>) {
        let src = match override_src {
            Some(s) => s,
            None => {
                let s = if stroke { self.style.stroke.as_ref() } else { self.style.fill.as_ref() };
                match s {
                    Some(src) => src,
                    None => return,
                }
            }
        };
        let paint = self.paint(src, stroke);
        crate::paint_mask(layer, mask, &paint, self.style.transform);
    }

    // -- Whole-layer verbs -----------------------------------------------------------

    /// Paints the whole layer with `src`, as p5 does: the transform is ignored, the
    /// blend mode and clip apply (erasing does not).
    pub fn background(&self, layer: &mut Layer, src: &Source) {
        let s = &self.style;
        let plain = s.clip.is_none() && s.blend == BlendMode::Normal && s.compose == Compose::Over;
        if let Source::Solid(c) = src {
            if c.a >= 1.0 && plain {
                layer.fill(*c);
                return;
            }
        }
        let paint =
            Paint { source: src.clone(), blend: s.blend, compose: s.compose, opacity: 1.0, clip: s.clip.clone() };
        let px = doc_to_pixels(layer);
        crate::paint::fill_rect_aa(layer, 0.0, 0.0, layer.width as f64, layer.height as f64, &paint, px);
    }

    /// Makes every pixel transparent (inside the clip, when one is set).
    pub fn clear(&self, layer: &mut Layer) {
        match &self.style.clip {
            Some(clip) if clip.len() == layer.width * layer.height => {
                layer.mark_all_dirty();
                for (px, &m) in layer.data.chunks_exact_mut(4).zip(clip.iter()) {
                    let k = 1.0 - m.clamp(0.0, 1.0);
                    px.iter_mut().for_each(|v| *v *= k);
                }
            }
            _ => layer.clear_transparent(),
        }
    }

    // -- Shapes ---------------------------------------------------------------------

    /// A point: a dot the stroke weight across, in the stroke color.
    pub fn point(&mut self, layer: &mut Layer, x: f64, y: f64) {
        if self.capture.is_some() {
            let r = self.style.line.width * 0.5;
            let pl = shapes::ellipse(x, y, r, r, self.tolerance(layer));
            self.draw(layer, &[pl], &[]);
            return;
        }
        let Some(src) = &self.style.stroke else { return };
        let w = self.style.line.width;
        if w <= 0.0 {
            return;
        }
        let hw = w * 0.5;
        let px = doc_to_pixels(layer) * self.style.transform;
        // p5 draws a point as a disk whatever the line cap.
        if self.style.blend == BlendMode::Normal
            && self.style.compose == Compose::Over
            && self.style.clip.is_none()
            && self.style.erase.is_none()
        {
            if let Source::Solid(col) = src {
                let [ma, mb, mc, md, tx, ty] = px.as_coeffs();
                let u2 = ma * ma + mb * mb;
                let v2 = mc * mc + md * md;
                let uv = ma * mc + mb * md;
                if (u2 - v2).abs() <= 1e-9 * u2.max(1.0) && uv.abs() <= 1e-9 * u2.max(1.0) {
                    let scale = u2.sqrt();
                    let pcx = ma * x + mc * y + tx;
                    let pcy = mb * x + md * y + ty;
                    let premul = col.with_alpha(col.a * self.style.opacity).premultiplied();
                    crate::raster::draw_circle_solid(layer, pcx, pcy, hw * scale, Some(premul), 0.0, 0.0, None);
                    return;
                }
            }
        }
        let paint = self.paint(src, true);
        let tol = tolerance_for(px);
        let steps = shapes::circle_steps(hw, tol);
        crate::with_rasterizer(|ras| {
            ras.reset(layer.width);
            ras.add_ellipse_xf(x, y, hw, hw, steps, px, false);
            crate::paint_raster(ras, layer, &paint, px, FillRule::NonZero);
        });
    }

    /// A line from `(x1, y1)` to `(x2, y2)` in the stroke style.
    pub fn line(&mut self, layer: &mut Layer, x1: f64, y1: f64, x2: f64, y2: f64) {
        if self.capture.is_some() {
            return;
        }
        let Some(src) = &self.style.stroke else { return };
        let w = self.style.line.width;
        if w <= 0.0 {
            return;
        }
        if !self.style.line.dash.is_empty() {
            let pl = Polyline::from_points(vec![Point::new(x1, y1), Point::new(x2, y2)], false);
            self.draw(layer, &[], &[pl]);
            return;
        }
        let px = doc_to_pixels(layer) * self.style.transform;
        let tol = tolerance_for(px);
        let paint = self.paint(src, true);
        let cap = self.style.line.cap;
        crate::with_rasterizer(|ras| {
            crate::with_stroke_scratch(|scratch| {
                ras.reset(layer.width);
                stroke::outline_segment(Point::new(x1, y1), Point::new(x2, y2), w * 0.5, cap, tol, scratch, &mut |c| {
                    ras.add_polygon_xf(c, px)
                });
                crate::paint_raster(ras, layer, &paint, px, FillRule::NonZero);
            });
        });
    }

    /// A rectangle read through `rect_mode`, with optional corner radii
    /// (top-left, top-right, bottom-right, bottom-left).
    pub fn rect(&mut self, layer: &mut Layer, a: f64, b: f64, c: f64, d: f64, radii: [f64; 4]) {
        let (x, y, w, h) = self.style.rect_mode.resolve(a, b, c, d);
        if self.capture.is_some() || radii.iter().any(|&r| r > 0.0) {
            let pl = shapes::rect(x, y, w, h, radii, self.tolerance(layer));
            self.draw(layer, std::slice::from_ref(&pl), std::slice::from_ref(&pl));
            return;
        }
        let (x0, x1) = if w < 0.0 { (x + w, x) } else { (x, x + w) };
        let (y0, y1) = if h < 0.0 { (y + h, y) } else { (y, y + h) };
        let px = doc_to_pixels(layer) * self.style.transform;
        let [ma, mb, mc, md, tx, ty] = px.as_coeffs();
        let axis_aligned = mb == 0.0 && mc == 0.0;

        if let Some(src) = &self.style.fill {
            if x1 > x0 && y1 > y0 {
                let paint = self.paint(src, false);
                if axis_aligned {
                    crate::paint::fill_rect_aa(
                        layer,
                        ma * x0 + tx,
                        md * y0 + ty,
                        ma * x1 + tx,
                        md * y1 + ty,
                        &paint,
                        px,
                    );
                } else {
                    let quad = [Point::new(x0, y0), Point::new(x1, y0), Point::new(x1, y1), Point::new(x0, y1)];
                    crate::with_rasterizer(|ras| {
                        ras.reset(layer.width);
                        ras.add_polygon_xf(&quad, px);
                        crate::paint_raster(ras, layer, &paint, px, self.style.fill_rule);
                    });
                }
            }
        }
        if let Some(src) = &self.style.stroke {
            let sw = self.style.line.width;
            if sw > 0.0 {
                let hw = sw * 0.5;
                let paint = self.paint(src, true);
                if self.style.line.dash.is_empty()
                    && self.style.line.join == crate::Join::Miter
                    && self.style.line.miter_limit >= 1.42
                    && x1 - x0 > 1e-12
                    && y1 - y0 > 1e-12
                {
                    let ox0 = x0 - hw;
                    let oy0 = y0 - hw;
                    let ox1 = x1 + hw;
                    let oy1 = y1 + hw;
                    let has_hole = (x1 - x0) > sw && (y1 - y0) > sw;
                    if !has_hole && axis_aligned {
                        crate::paint::fill_rect_aa(
                            layer,
                            ma * ox0 + tx,
                            md * oy0 + ty,
                            ma * ox1 + tx,
                            md * oy1 + ty,
                            &paint,
                            px,
                        );
                    } else {
                        let outer =
                            [Point::new(ox0, oy0), Point::new(ox1, oy0), Point::new(ox1, oy1), Point::new(ox0, oy1)];
                        crate::with_rasterizer(|ras| {
                            ras.reset(layer.width);
                            ras.add_polygon_xf(&outer, px);
                            if has_hole {
                                let ix0 = x0 + hw;
                                let iy0 = y0 + hw;
                                let ix1 = x1 - hw;
                                let iy1 = y1 - hw;
                                let inner = [
                                    Point::new(ix0, iy0),
                                    Point::new(ix0, iy1),
                                    Point::new(ix1, iy1),
                                    Point::new(ix1, iy0),
                                ];
                                ras.add_polygon_xf(&inner, px);
                            }
                            crate::paint_raster(ras, layer, &paint, px, FillRule::NonZero);
                        });
                    }
                } else {
                    let quad = [Point::new(x0, y0), Point::new(x1, y0), Point::new(x1, y1), Point::new(x0, y1)];
                    if self.style.line.dash.is_empty() {
                        let tol = tolerance_for(px);
                        crate::with_rasterizer(|ras| {
                            crate::with_stroke_scratch(|scratch| {
                                ras.reset(layer.width);
                                stroke::outline_slice_const_scratch(
                                    &quad,
                                    true,
                                    hw,
                                    &self.style.line,
                                    tol,
                                    scratch,
                                    &mut |c| ras.add_polygon_xf(c, px),
                                );
                                crate::paint_raster(ras, layer, &paint, px, FillRule::NonZero);
                            });
                        });
                    } else {
                        let pl = Polyline::from_points(quad.to_vec(), true);
                        crate::stroke_polylines(layer, &[pl], &paint, &self.style.line, self.style.transform);
                    }
                }
            }
        }
    }

    /// An ellipse read through `ellipse_mode`.
    pub fn ellipse(&mut self, layer: &mut Layer, a: f64, b: f64, c: f64, d: f64) {
        let (x, y, w, h) = self.style.ellipse_mode.resolve(a, b, c, d);
        let (cx, cy, rx, ry) = (x + w * 0.5, y + h * 0.5, (w * 0.5).abs(), (h * 0.5).abs());
        if self.capture.is_some() {
            let pl = shapes::ellipse(cx, cy, rx, ry, self.tolerance(layer));
            self.draw(layer, std::slice::from_ref(&pl), std::slice::from_ref(&pl));
            return;
        }
        let has_fill = self.style.fill.is_some() && rx > 0.0 && ry > 0.0;
        let hw = self.style.line.width * 0.5;
        let has_stroke = self.style.stroke.is_some() && hw > 0.0;
        if !has_fill && !has_stroke {
            return;
        }
        let px = doc_to_pixels(layer) * self.style.transform;
        // Fast bounding-box cull against layer pixel bounds.
        let [ma, mb, mc, md, tx, ty] = px.as_coeffs();
        let pcx = ma * cx + mc * cy + tx;
        let pcy = mb * cx + md * cy + ty;
        let pad = if has_stroke { hw * 1.05 } else { 0.0 };
        let rxt = rx * 1.05 + pad;
        let ryt = ry * 1.05 + pad;
        let ex = (ma * rxt).abs() + (mc * ryt).abs() + 1.0;
        let ey = (mb * rxt).abs() + (md * ryt).abs() + 1.0;
        if pcx + ex <= 0.0 || pcx - ex >= layer.width as f64 || pcy + ey <= 0.0 || pcy - ey >= layer.height as f64 {
            return;
        }

        let is_circle = (rx - ry).abs() <= 1e-9 * rx.max(ry).max(1.0);
        if is_circle
            && self.style.blend == BlendMode::Normal
            && self.style.compose == Compose::Over
            && self.style.clip.is_none()
            && self.style.erase.is_none()
            && (!has_stroke || self.style.line.dash.is_empty())
        {
            let fill_c = match (has_fill, &self.style.fill) {
                (false, _) => Some(None),
                (true, Some(Source::Solid(c))) => Some(Some(c.with_alpha(c.a * self.style.opacity).premultiplied())),
                _ => None,
            };
            let stroke_c = match (has_stroke, &self.style.stroke) {
                (false, _) => Some(None),
                (true, Some(Source::Solid(c))) => Some(Some(c.with_alpha(c.a * self.style.opacity).premultiplied())),
                _ => None,
            };
            if let (Some(fc), Some(sc)) = (fill_c, stroke_c) {
                let u2 = ma * ma + mb * mb;
                let v2 = mc * mc + md * md;
                let uv = ma * mc + mb * md;
                if (u2 - v2).abs() <= 1e-9 * u2.max(1.0) && uv.abs() <= 1e-9 * u2.max(1.0) {
                    let scale = u2.sqrt();
                    let pr_fill = rx * scale;
                    let pr_hw = hw * scale;
                    let pr_out = pr_fill + pr_hw;
                    let pr_in = (pr_fill - pr_hw).max(0.0);
                    crate::raster::draw_circle_solid(layer, pcx, pcy, pr_fill, fc, pr_out, pr_in, sc);
                    return;
                }
            }
        }

        let tol = tolerance_for(px);
        if has_fill {
            let paint = self.paint(self.style.fill.as_ref().unwrap(), false);
            let steps = shapes::circle_steps(rx.max(ry), tol);
            crate::with_rasterizer(|ras| {
                ras.reset(layer.width);
                ras.add_ellipse_xf(cx, cy, rx, ry, steps, px, false);
                crate::paint_raster(ras, layer, &paint, px, self.style.fill_rule);
            });
        }
        if has_stroke {
            let paint = self.paint(self.style.stroke.as_ref().unwrap(), true);
            let is_circle = (rx - ry).abs() <= 1e-9 * rx.max(ry).max(1.0);
            if is_circle && self.style.line.dash.is_empty() {
                let r = rx;
                let r_out = r + hw;
                let steps_out = shapes::circle_steps(r_out, tol);
                crate::with_rasterizer(|ras| {
                    ras.reset(layer.width);
                    ras.add_ellipse_xf(cx, cy, r_out, r_out, steps_out, px, false);
                    if r > hw + 1e-12 {
                        let r_in = r - hw;
                        let steps_in = shapes::circle_steps(r_in, tol);
                        ras.add_ellipse_xf(cx, cy, r_in, r_in, steps_in, px, true);
                    }
                    crate::paint_raster(ras, layer, &paint, px, FillRule::NonZero);
                });
            } else {
                let pl = shapes::ellipse(cx, cy, rx, ry, tol);
                crate::stroke_polylines(layer, &[pl], &paint, &self.style.line, self.style.transform);
            }
        }
    }

    /// An ellipse given by its center and size, whatever the ellipse mode.
    fn ellipse_through_mode(&mut self, layer: &mut Layer, cx: f64, cy: f64, w: f64, h: f64) {
        let saved = self.style.ellipse_mode;
        self.style.ellipse_mode = Mode::Center;
        self.ellipse(layer, cx, cy, w, h);
        self.style.ellipse_mode = saved;
    }

    /// A superellipse (Lamé curve) read through `ellipse_mode`, with exponent `n`.
    pub fn superellipse(&mut self, layer: &mut Layer, a: f64, b: f64, c: f64, d: f64, n: f64) {
        let (x, y, w, h) = self.style.ellipse_mode.resolve(a, b, c, d);
        let pl = shapes::superellipse(x + w * 0.5, y + h * 0.5, w * 0.5, h * 0.5, n, self.tolerance(layer));
        self.draw(layer, std::slice::from_ref(&pl), std::slice::from_ref(&pl));
    }

    /// A smooth organic blob read through `ellipse_mode`.
    #[allow(clippy::too_many_arguments)]
    pub fn blob(&mut self, layer: &mut Layer, a: f64, b: f64, c: f64, d: f64, points: usize, wobble: f64, seed: u64) {
        let (x, y, w, h) = self.style.ellipse_mode.resolve(a, b, c, d);
        let path = shapes::blob(x + w * 0.5, y + h * 0.5, w * 0.5, h * 0.5, points, wobble, seed);
        self.draw_path(layer, &path);
    }

    /// An arc of the ellipse read through `ellipse_mode`, clockwise from `start` to
    /// `stop`. As in p5, the angles are where the arc's ends appear on the stretched
    /// ellipse, equal angles draw nothing, and angles a whole turn apart draw the
    /// whole ellipse.
    #[allow(clippy::too_many_arguments)]
    pub fn arc(&mut self, layer: &mut Layer, a: f64, b: f64, c: f64, d: f64, start: f64, stop: f64, mode: ArcMode) {
        if start == stop || !(start.is_finite() && stop.is_finite()) {
            return;
        }
        let (x, y, w, h) = self.style.ellipse_mode.resolve(a, b, c, d);
        let (cx, cy, rx, ry) = (x + w * 0.5, y + h * 0.5, w * 0.5, h * 0.5);
        let wrap = |v: f64| v - TAU * (v / TAU).floor();
        let (s0, e0) = (wrap(self.angle(start)), wrap(self.angle(stop)));
        let sep = (s0 - e0).abs().min(TAU - (s0 - e0).abs());
        if sep < 1e-5 {
            self.ellipse_through_mode(layer, cx, cy, w, h);
            return;
        }
        // The parameter whose point on the stretched ellipse lies at the visible angle.
        let half = std::f64::consts::FRAC_PI_2;
        let fix = |t: f64| {
            let base = (w / h * t.tan()).atan();
            if t <= half {
                base
            } else if t <= 3.0 * half {
                base + std::f64::consts::PI
            } else {
                base + TAU
            }
        };
        let (s, mut e) = if w > 0.0 && h > 0.0 { (fix(s0), fix(e0)) } else { (s0, e0) };
        if s > e {
            e += TAU;
        }
        let pts = shapes::arc_points(cx, cy, rx, ry, s, e, self.tolerance(layer));
        let n = pts.len();
        if n < 2 {
            return;
        }
        let mut corner = vec![false; n];
        corner[0] = true;
        corner[n - 1] = true;
        let curve = Polyline { pts, corner, closed: false };
        let mut pie = curve.clone();
        pie.pts.push(Point::new(cx, cy));
        pie.corner.push(true);
        pie.closed = true;
        let chord = Polyline { closed: true, ..curve.clone() };
        let (f, s) = match mode {
            ArcMode::Default => (pie, curve),
            ArcMode::Open => (chord, curve),
            ArcMode::Chord => (chord.clone(), chord),
            ArcMode::Pie => (pie.clone(), pie),
        };
        self.draw(layer, std::slice::from_ref(&f), std::slice::from_ref(&s));
    }

    /// A closed polygon through the given corners (triangle, quad).
    pub fn polygon(&mut self, layer: &mut Layer, pts: &[Point]) {
        self.polyline(layer, pts, true);
    }

    /// A polygon (or open polyline) with circularly rounded corners.
    pub fn rounded_polygon(&mut self, layer: &mut Layer, pts: &[Point], radii: &[f64], closed: bool) {
        if radii.is_empty() || radii.iter().all(|&r| r <= 0.0) {
            self.polyline(layer, pts, closed);
            return;
        }
        let pl = shapes::rounded_polygon(pts, radii, closed, self.tolerance(layer));
        self.draw(layer, std::slice::from_ref(&pl), std::slice::from_ref(&pl));
    }

    /// An open polyline in the stroke style (and filled if a fill is set, as p5 does
    /// for open shapes).
    pub fn polyline(&mut self, layer: &mut Layer, pts: &[Point], closed: bool) {
        if pts.is_empty() {
            return;
        }
        if let Some(cap) = &mut self.capture {
            let px = doc_to_pixels(layer) * self.style.transform;
            cap.polys.push(pts.iter().map(|p| px * *p).collect());
            return;
        }
        let px = doc_to_pixels(layer) * self.style.transform;
        if let Some(src) = &self.style.fill {
            let paint = self.paint(src, false);
            crate::with_rasterizer(|ras| {
                ras.reset(layer.width);
                ras.add_polygon_xf(pts, px);
                crate::paint_raster(ras, layer, &paint, px, self.style.fill_rule);
            });
        }
        if let Some(src) = &self.style.stroke {
            let w = self.style.line.width;
            if w > 0.0 {
                let paint = self.paint(src, true);
                if self.style.line.dash.is_empty() {
                    let tol = tolerance_for(px);
                    crate::with_rasterizer(|ras| {
                        crate::with_stroke_scratch(|scratch| {
                            ras.reset(layer.width);
                            stroke::outline_slice_const_scratch(
                                pts,
                                closed,
                                w * 0.5,
                                &self.style.line,
                                tol,
                                scratch,
                                &mut |c| ras.add_polygon_xf(c, px),
                            );
                            crate::paint_raster(ras, layer, &paint, px, FillRule::NonZero);
                        });
                    });
                } else {
                    let pl = Polyline::from_points(pts.to_vec(), closed);
                    crate::stroke_polylines(layer, &[pl], &paint, &self.style.line, self.style.transform);
                }
            }
        }
    }

    /// Strokes a slice of points without filling (used by open `p.polyline()`).
    pub fn stroke_polyline(&mut self, layer: &mut Layer, pts: &[Point], closed: bool) {
        if pts.is_empty() || self.capture.is_some() {
            return;
        }
        let Some(src) = &self.style.stroke else { return };
        let w = self.style.line.width;
        if w <= 0.0 {
            return;
        }
        let px = doc_to_pixels(layer) * self.style.transform;
        let paint = self.paint(src, true);
        if self.style.line.dash.is_empty() {
            let tol = tolerance_for(px);
            crate::with_rasterizer(|ras| {
                crate::with_stroke_scratch(|scratch| {
                    ras.reset(layer.width);
                    stroke::outline_slice_const_scratch(
                        pts,
                        closed,
                        w * 0.5,
                        &self.style.line,
                        tol,
                        scratch,
                        &mut |c| ras.add_polygon_xf(c, px),
                    );
                    crate::paint_raster(ras, layer, &paint, px, FillRule::NonZero);
                });
            });
        } else {
            let pl = Polyline::from_points(pts.to_vec(), closed);
            crate::stroke_polylines(layer, &[pl], &paint, &self.style.line, self.style.transform);
        }
    }

    /// A cubic Bézier curve from `p0` to `p3` with controls `p1`, `p2`.
    pub fn bezier(&mut self, layer: &mut Layer, p: [Point; 4]) {
        let mut path = BezPath::new();
        path.move_to(p[0]);
        path.curve_to(p[1], p[2], p[3]);
        self.draw_path(layer, &path);
    }

    /// A p5 curve segment from `p1` to `p2`, steered by `p0` and `p3`.
    pub fn curve(&mut self, layer: &mut Layer, p: [Point; 4]) {
        let mut path = BezPath::new();
        shapes::curve_path(&p, self.style.curve_tightness, &mut path, true);
        self.draw_path(layer, &path);
    }

    // -- begin_shape -------------------------------------------------------------------

    /// Starts recording vertices.
    pub fn begin_shape(&mut self, kind: ShapeKind) {
        self.shape = Some(ShapeBuilder { kind, ..Default::default() });
    }

    fn vtx(&mut self, v: Vtx) -> Result<()> {
        let s = self.shape.as_mut().ok_or_else(|| Error::runtime("vertex() needs begin_shape() first"))?;
        if s.in_contour {
            s.contours.last_mut().unwrap().push(v);
        } else {
            s.main.push(v);
            if s.kind != ShapeKind::Polygon {
                s.paints.push((self.style.fill.clone(), self.style.stroke.clone()));
            }
        }
        Ok(())
    }

    /// A corner vertex.
    pub fn vertex(&mut self, x: f64, y: f64) -> Result<()> {
        self.vtx(Vtx::Plain(Point::new(x, y)))
    }

    /// A vertex of a smooth curve through consecutive curve vertices.
    pub fn curve_vertex(&mut self, x: f64, y: f64) -> Result<()> {
        self.vtx(Vtx::Curve(Point::new(x, y)))
    }

    /// A cubic Bézier from the previous vertex to `(x, y)` with two controls.
    pub fn bezier_vertex(&mut self, c1: Point, c2: Point, p: Point) -> Result<()> {
        self.vtx(Vtx::Bezier(c1, c2, p))
    }

    /// A quadratic Bézier from the previous vertex to `p` with control `c`.
    pub fn quadratic_vertex(&mut self, c: Point, p: Point) -> Result<()> {
        self.vtx(Vtx::Quad(c, p))
    }

    /// Starts a contour (a hole, wound opposite to the outline) inside the shape.
    pub fn begin_contour(&mut self) -> Result<()> {
        let s = self.shape.as_mut().ok_or_else(|| Error::runtime("begin_contour() needs begin_shape() first"))?;
        s.contours.push(Vec::new());
        s.in_contour = true;
        Ok(())
    }

    /// Ends the current contour.
    pub fn end_contour(&mut self) -> Result<()> {
        let s = self.shape.as_mut().ok_or_else(|| Error::runtime("end_contour() needs begin_shape() first"))?;
        s.in_contour = false;
        Ok(())
    }

    /// Draws the recorded shape. `close` joins the last vertex to the first.
    pub fn end_shape(&mut self, layer: &mut Layer, close: bool) -> Result<()> {
        let s = self.shape.take().ok_or_else(|| Error::runtime("end_shape() needs begin_shape() first"))?;
        let pts: Vec<Point> = s.main.iter().map(Vtx::end).collect();
        match s.kind {
            ShapeKind::Polygon => {
                let tol = self.tolerance(layer);
                let simple = s.contours.is_empty() && s.main.iter().all(|v| matches!(v, Vtx::Plain(_)));
                if simple {
                    if pts.is_empty() {
                        return Ok(());
                    }
                    self.polyline(layer, &pts, close);
                    return Ok(());
                }
                let mut path = BezPath::new();
                append_vertices(&mut path, &s.main, close, self.style.curve_tightness);
                for c in &s.contours {
                    append_vertices(&mut path, c, true, self.style.curve_tightness);
                }
                let lines = stroke::flatten(&path, tol);
                self.draw(layer, &lines, &lines);
            }
            ShapeKind::Points => {
                for (i, p) in pts.iter().enumerate() {
                    self.use_vertex_paint(&s.paints, i, false, true);
                    self.point(layer, p.x, p.y);
                }
            }
            ShapeKind::Lines => {
                for i in (0..pts.len().saturating_sub(1)).step_by(2) {
                    self.use_vertex_paint(&s.paints, i + 1, false, true);
                    self.line(layer, pts[i].x, pts[i].y, pts[i + 1].x, pts[i + 1].y);
                }
            }
            ShapeKind::Triangles => {
                for i in (0..pts.len().saturating_sub(2)).step_by(3) {
                    self.use_vertex_paint(&s.paints, i + 2, true, true);
                    self.polyline(layer, &pts[i..i + 3], true);
                }
            }
            ShapeKind::TriangleFan => {
                // Consecutive triangles of one color are one fill and one stroke, so
                // shared edges are not stroked twice.
                let mut i = 2;
                while i < pts.len() {
                    let start = i;
                    while i + 1 < pts.len() && same_paints(&s.paints[i], &s.paints[i + 1]) {
                        i += 1;
                    }
                    self.use_vertex_paint(&s.paints, i, true, true);
                    let tris: Vec<Polyline> = (start..=i)
                        .map(|k| Polyline::from_points(vec![pts[0], pts[k - 1], pts[k], pts[0]], false))
                        .collect();
                    self.draw(layer, &tris, &tris);
                    i += 1;
                }
            }
            ShapeKind::TriangleStrip => {
                for i in 0..pts.len().saturating_sub(1) {
                    let mut tri = vec![pts[i + 1], pts[i]];
                    let last = if i + 2 < pts.len() {
                        tri.push(pts[i + 2]);
                        i + 2
                    } else {
                        i + 1
                    };
                    self.use_vertex_paint(&s.paints, last, true, true);
                    self.polyline(layer, &tri, close);
                }
            }
            ShapeKind::Quads => {
                for i in (0..pts.len().saturating_sub(3)).step_by(4) {
                    self.use_vertex_paint(&s.paints, i + 3, true, true);
                    let q = [pts[i], pts[i + 1], pts[i + 2], pts[i + 3], pts[i]];
                    if close {
                        self.polyline(layer, &q[..4], true);
                    } else {
                        self.polyline(layer, &q, false);
                    }
                }
            }
            ShapeKind::QuadStrip => {
                let mut i = 0;
                while pts.len() > 3 && i + 1 < pts.len() {
                    if i + 3 < pts.len() {
                        self.use_vertex_paint(&s.paints, i + 3, true, true);
                        self.polyline(layer, &[pts[i + 2], pts[i], pts[i + 1], pts[i + 3]], close);
                    } else {
                        self.polyline(layer, &[pts[i], pts[i + 1]], close);
                    }
                    i += 2;
                }
            }
        }
        Ok(())
    }

    /// Makes vertex `i`'s recorded colors current, as p5 does while drawing a group:
    /// whether a group is filled or stroked follows the style when the shape ends,
    /// its colors follow the vertex.
    fn use_vertex_paint(&mut self, paints: &[(Option<Source>, Option<Source>)], i: usize, fill: bool, stroke: bool) {
        let Some((f, k)) = paints.get(i) else { return };
        if fill && self.style.fill.is_some() {
            if let Some(f) = f {
                self.style.fill = Some(f.clone());
            }
        }
        if stroke && self.style.stroke.is_some() {
            if let Some(k) = k {
                self.style.stroke = Some(k.clone());
            }
        }
    }

    // -- Clipping --------------------------------------------------------------------

    /// Starts recording a clip: shapes drawn until [`Canvas2D::end_clip`] define the
    /// region later drawing is limited to (outside it with `invert`).
    pub fn begin_clip(&mut self, invert: bool) {
        self.capture = Some(ClipCapture { polys: Vec::new(), invert, rule: self.style.fill_rule });
    }

    /// Whether a clip is being recorded.
    pub fn recording_clip(&self) -> bool {
        self.capture.is_some()
    }

    /// Ends the clip recording and intersects the new region with the current clip.
    pub fn end_clip(&mut self, layer: &Layer) -> Result<()> {
        let cap = self.capture.take().ok_or_else(|| Error::runtime("end_clip() needs begin_clip() first"))?;
        let (w, h) = (layer.width, layer.height);
        let mut mask = vec![0.0f32; w * h];
        crate::with_rasterizer(|ras| {
            ras.reset(w);
            for p in &cap.polys {
                ras.add_polygon(p);
            }
            ras.render(&mut mask, w, h, cap.rule, |_, x0, cov, row| {
                row[x0..x0 + cov.len()].copy_from_slice(cov);
            });
        });
        if cap.invert {
            mask.iter_mut().for_each(|v| *v = 1.0 - *v);
        }
        if let Some(old) = &self.style.clip {
            if old.len() == mask.len() {
                mask.iter_mut().zip(old.iter()).for_each(|(m, o)| *m *= o);
            }
        }
        self.style.clip = Some(Arc::new(mask));
        Ok(())
    }

    /// Clips to the coverage of `path` (user space) directly.
    pub fn clip_path(&mut self, layer: &Layer, path: &BezPath, invert: bool) -> Result<()> {
        self.begin_clip(invert);
        let lines = stroke::flatten(path, self.tolerance(layer));
        let px = doc_to_pixels(layer) * self.style.transform;
        if let Some(cap) = &mut self.capture {
            for pl in &lines {
                cap.polys.push(pl.pts.iter().map(|p| px * *p).collect());
            }
        }
        self.end_clip(layer)
    }

    /// Removes the clip.
    pub fn no_clip(&mut self) {
        self.style.clip = None;
    }

    // -- Images ----------------------------------------------------------------------

    /// Draws `img` into the box `dst = (x, y, w, h)` (user units, already resolved
    /// through `image_mode`), taking the source rectangle `src = (x, y, w, h)` in image
    /// pixels. Shrinking is filtered (Lanczos, in linear light) so detail does not
    /// alias; enlarging is bicubic, or nearest with `no_smooth`.
    pub fn image(&mut self, layer: &mut Layer, img: &Arc<Layer>, dst: [f64; 4], src: [f64; 4]) {
        let [mut dx, mut dy, mut dw, mut dh] = dst;
        let [mut sx, mut sy, mut sw, mut sh] = src;
        if dw == 0.0 || dh == 0.0 || sw <= 0.0 || sh <= 0.0 || img.width == 0 || img.height == 0 {
            return;
        }
        if ![dx, dy, dw, dh, sx, sy, sw, sh].iter().all(|v| v.is_finite()) {
            return;
        }
        // As canvas drawImage does: clip the source rectangle to the image and the
        // destination box in proportion, so source pixels past the edge draw nothing.
        let (iw, ih) = (img.width as f64, img.height as f64);
        let (cx0, cx1) = (sx.max(0.0), (sx + sw).min(iw));
        let (cy0, cy1) = (sy.max(0.0), (sy + sh).min(ih));
        if cx1 <= cx0 || cy1 <= cy0 {
            return;
        }
        if (cx0, cx1, cy0, cy1) != (sx, sx + sw, sy, sy + sh) {
            let (kx, ky) = (dw / sw, dh / sh);
            dx += (cx0 - sx) * kx;
            dy += (cy0 - sy) * ky;
            dw = (cx1 - cx0) * kx;
            dh = (cy1 - cy0) * ky;
            (sx, sy, sw, sh) = (cx0, cy0, cx1 - cx0, cy1 - cy0);
        }
        if self.capture.is_some() {
            let rect = shapes::rect(dx, dy, dw, dh, [0.0; 4], 1.0);
            self.draw(layer, &[rect], &[]);
            return;
        }
        // User space to source pixels.
        let to_img =
            Affine::translate((sx, sy)) * Affine::scale_non_uniform(sw / dw, sh / dh) * Affine::translate((-dx, -dy));
        let px = doc_to_pixels(layer) * self.style.transform;
        let img_to_px = px * to_img.inverse();
        let [a, b, c, d, _, _] = img_to_px.as_coeffs();
        let kx = a.hypot(b);
        let ky = c.hypot(d);
        let mut image = img.clone();
        let mut xf = to_img;
        if self.style.smooth && (kx < 0.9 || ky < 0.9) {
            // Pre-shrink the used region (with a margin for the filter) near the target size.
            let x0 = (sx.floor() as i64 - 3).max(0) as usize;
            let y0 = (sy.floor() as i64 - 3).max(0) as usize;
            let x1 = ((sx + sw).ceil() as i64 + 3).min(img.width as i64).max(x0 as i64 + 1) as usize;
            let y1 = ((sy + sh).ceil() as i64 + 3).min(img.height as i64).max(y0 as i64 + 1) as usize;
            let (cw, ch) = (x1 - x0, y1 - y0);
            let nw = ((cw as f64 * kx.min(1.0)).round() as usize).max(1);
            let nh = ((ch as f64 * ky.min(1.0)).round() as usize).max(1);
            let small = if x0 == 0 && y0 == 0 && x1 == img.width && y1 == img.height {
                doodla_core::resample::resample_layer(img, nw, nh, true)
            } else {
                let mut crop = Layer::new(cw, ch, img.density);
                for r in 0..ch {
                    crop.data[r * cw * 4..(r + 1) * cw * 4].copy_from_slice(&img.row(y0 + r)[x0 * 4..x1 * 4]);
                }
                doodla_core::resample::resample_layer(&crop, nw, nh, true)
            };
            xf = Affine::scale_non_uniform(nw as f64 / cw as f64, nh as f64 / ch as f64)
                * Affine::translate((-(x0 as f64), -(y0 as f64)))
                * to_img;
            image = Arc::new(small);
        }
        let filter = if !self.style.smooth {
            Filter::Nearest
        } else if kx > 1.05 || ky > 1.05 {
            Filter::Bicubic
        } else {
            Filter::Bilinear
        };
        // Pixel-for-pixel copies need no interpolation; everything else is filtered in
        // linear light (as resampling is everywhere in doodla) unless turned off.
        let [ia, ib, ic, id, ie, if_] = img_to_px.as_coeffs();
        let aligned = (ia - 1.0).abs() < 1e-9
            && (id - 1.0).abs() < 1e-9
            && ib == 0.0
            && ic == 0.0
            && (ie - ie.round()).abs() < 1e-6
            && (if_ - if_.round()).abs() < 1e-6;
        let linear = self.style.linear_images && filter != Filter::Nearest && !aligned;
        if linear {
            let mut lin = (*image).clone();
            doodla_core::color::to_linear_premul(&mut lin.data);
            image = Arc::new(lin);
        }
        let pattern = Pattern { image, transform: xf, repeat: false, filter, tint: self.style.tint, linear };
        let s = &self.style;
        let paint = Paint {
            source: Source::Pattern(Arc::new(pattern)),
            blend: s.blend,
            compose: s.compose,
            opacity: s.opacity,
            clip: s.clip.clone(),
        };
        let [ma, mb, mc, md, tx, ty] = px.as_coeffs();
        if mb == 0.0 && mc == 0.0 {
            let (x0, x1) = if dw < 0.0 { (dx + dw, dx) } else { (dx, dx + dw) };
            let (y0, y1) = if dh < 0.0 { (dy + dh, dy) } else { (dy, dy + dh) };
            crate::paint::fill_rect_aa(layer, ma * x0 + tx, md * y0 + ty, ma * x1 + tx, md * y1 + ty, &paint, px);
        } else {
            let rect = shapes::rect(dx, dy, dw, dh, [0.0; 4], 1.0);
            crate::fill_polylines(layer, &[rect], &paint, s.transform, FillRule::NonZero);
        }
    }
}

/// Whether two recorded vertex paints are the same (solid colors by value, gradients
/// and patterns by identity).
fn same_paints(a: &(Option<Source>, Option<Source>), b: &(Option<Source>, Option<Source>)) -> bool {
    fn same(a: &Option<Source>, b: &Option<Source>) -> bool {
        match (a, b) {
            (None, None) => true,
            (Some(Source::Solid(x)), Some(Source::Solid(y))) => x == y,
            (Some(Source::Gradient(x)), Some(Source::Gradient(y))) => Arc::ptr_eq(x, y),
            (Some(Source::Pattern(x)), Some(Source::Pattern(y))) => Arc::ptr_eq(x, y),
            _ => false,
        }
    }
    same(&a.0, &b.0) && same(&a.1, &b.1)
}

fn append_vertices(path: &mut BezPath, vs: &[Vtx], close: bool, tightness: f64) {
    // A shape made only of curve vertices closes as p5 closes it: a straight line to
    // the last (steering) vertex, then back to the first drawn one.
    if close && vs.len() >= 4 && vs.iter().all(|v| matches!(v, Vtx::Curve(_))) {
        let pts: Vec<Point> = vs.iter().map(Vtx::end).collect();
        shapes::curve_path(&pts, tightness, path, true);
        path.line_to(pts[pts.len() - 1]);
        path.close_path();
        return;
    }
    let mut started = false;
    let mut i = 0;
    while i < vs.len() {
        match vs[i] {
            Vtx::Curve(_) => {
                let mut run = Vec::new();
                while i < vs.len() {
                    if let Vtx::Curve(p) = vs[i] {
                        run.push(p);
                        i += 1;
                    } else {
                        break;
                    }
                }
                if run.len() >= 4 {
                    shapes::curve_path(&run, tightness, path, !started);
                    started = true;
                }
                continue;
            }
            Vtx::Plain(p) => {
                if started {
                    path.line_to(p);
                } else {
                    path.move_to(p);
                    started = true;
                }
            }
            Vtx::Bezier(c1, c2, p) => {
                if started {
                    path.curve_to(c1, c2, p);
                } else {
                    path.move_to(p);
                    started = true;
                }
            }
            Vtx::Quad(c, p) => {
                if started {
                    path.quad_to(c, p);
                } else {
                    path.move_to(p);
                    started = true;
                }
            }
        }
        i += 1;
    }
    if started && close {
        path.close_path();
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn default_style_draws_white_with_black_outline() {
        let mut l = Layer::filled(40, 40, 1.0, Color::rgb(0.5, 0.5, 0.5));
        let mut c = Canvas2D::new();
        c.style.line.width = 2.0;
        c.ellipse(&mut l, 20.0, 20.0, 30.0, 30.0);
        assert!((l.pixel(20, 20)[0] - 1.0).abs() < 1e-5);
        assert!(l.pixel(20, 5)[0] < 0.05);
        assert!((l.pixel(1, 1)[0] - 0.5).abs() < 1e-6);
    }

    #[test]
    fn push_pop_restores_transform_and_style() {
        let mut c = Canvas2D::new();
        c.push();
        c.translate(5.0, 5.0);
        c.style.fill = None;
        c.pop().unwrap();
        assert_eq!(c.style.transform, Affine::IDENTITY);
        assert!(c.style.fill.is_some());
        assert!(c.pop().is_err());
    }

    #[test]
    fn clip_limits_drawing() {
        let mut l = Layer::new(20, 20, 1.0);
        let mut c = Canvas2D::new();
        c.style.stroke = None;
        c.begin_clip(false);
        c.rect(&mut l, 0.0, 0.0, 10.0, 20.0, [0.0; 4]);
        c.end_clip(&l).unwrap();
        c.rect(&mut l, 0.0, 0.0, 20.0, 20.0, [0.0; 4]);
        assert_eq!(l.pixel(5, 5)[3], 1.0);
        assert_eq!(l.pixel(15, 5)[3], 0.0);
    }

    #[test]
    fn shape_kinds_and_contours() {
        let mut l = Layer::new(40, 40, 1.0);
        let mut c = Canvas2D::new();
        c.style.stroke = None;
        c.begin_shape(ShapeKind::Polygon);
        for (x, y) in [(0.0, 0.0), (40.0, 0.0), (40.0, 40.0), (0.0, 40.0)] {
            c.vertex(x, y).unwrap();
        }
        c.begin_contour().unwrap();
        for (x, y) in [(10.0, 10.0), (10.0, 30.0), (30.0, 30.0), (30.0, 10.0)] {
            c.vertex(x, y).unwrap();
        }
        c.end_contour().unwrap();
        c.end_shape(&mut l, true).unwrap();
        assert_eq!(l.pixel(20, 20)[3], 0.0);
        assert_eq!(l.pixel(5, 5)[3], 1.0);
    }
}
