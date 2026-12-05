//! The p5 drawing state machine: style, transform stack, shapes, `begin_shape`,
//! clipping and images, drawing into any [`Layer`].
//!
//! Coordinates are document units. Every verb reads the current style, as p5 does:
//! a shape is filled with the fill paint, then stroked with the stroke paint.

use crate::paint::{Compose, Filter, Paint, Pattern, Source};
use crate::raster::FillRule;
use crate::stroke::{Cap, Polyline, StrokeStyle};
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

    /// The box `(x, y, w, h)` with `x, y` the top-left corner.
    pub fn resolve(self, a: f64, b: f64, c: f64, d: f64) -> (f64, f64, f64, f64) {
        match self {
            Mode::Corner => (a, b, c, d),
            Mode::Corners => (a.min(c), b.min(d), (c - a).abs(), (d - b).abs()),
            Mode::Center => (a - c / 2.0, b - d / 2.0, c, d),
            Mode::Radius => (a - c, b - d, 2.0 * c, 2.0 * d),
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
    contours: Vec<Vec<Vtx>>,
    in_contour: bool,
}

#[derive(Clone, Debug, Default)]
struct ClipCapture {
    polys: Vec<Vec<Point>>,
    invert: bool,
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
        self.style = self.stack.pop().ok_or_else(|| Error::runtime("pop() without a matching push()"))?;
        Ok(())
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
        crate::stroke_path_nib(layer, path, &paint, width, angle, hair, self.style.transform);
    }

    // -- Whole-layer verbs -----------------------------------------------------------

    /// Paints the whole layer with `src` (ignores the transform, blend mode and clip).
    pub fn background(&self, layer: &mut Layer, src: &Source) {
        if let Source::Solid(c) = src {
            if c.a >= 1.0 {
                layer.fill(*c);
                return;
            }
        }
        let e = layer.extent();
        let pl = Polyline::from_points(
            vec![
                Point::new(e.x, e.y),
                Point::new(e.x + e.w, e.y),
                Point::new(e.x + e.w, e.y + e.h),
                Point::new(e.x, e.y + e.h),
            ],
            true,
        );
        let paint = Paint::solid(Color::BLACK).with_source(src.clone());
        crate::fill_polylines(layer, &[pl], &paint, Affine::IDENTITY, FillRule::NonZero);
    }

    /// Makes every pixel transparent.
    pub fn clear(&self, layer: &mut Layer) {
        layer.data.iter_mut().for_each(|v| *v = 0.0);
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
        let paint = self.paint(src, true);
        let xf = self.style.transform;
        if self.style.line.cap == Cap::Round {
            let pl = shapes::ellipse(x, y, w * 0.5, w * 0.5, self.tolerance(layer));
            crate::fill_polylines(layer, &[pl], &paint, xf, FillRule::NonZero);
        } else {
            let pl = Polyline::from_points(vec![Point::new(x, y)], false);
            let st = StrokeStyle { cap: Cap::Square, ..self.style.line.clone() };
            crate::stroke_polylines(layer, &[pl], &paint, &st, xf);
        }
    }

    /// A line from `(x1, y1)` to `(x2, y2)` in the stroke style.
    pub fn line(&mut self, layer: &mut Layer, x1: f64, y1: f64, x2: f64, y2: f64) {
        let pl = Polyline::from_points(vec![Point::new(x1, y1), Point::new(x2, y2)], false);
        self.draw(layer, &[], &[pl]);
    }

    /// A rectangle read through `rect_mode`, with optional corner radii
    /// (top-left, top-right, bottom-right, bottom-left).
    pub fn rect(&mut self, layer: &mut Layer, a: f64, b: f64, c: f64, d: f64, radii: [f64; 4]) {
        let (x, y, w, h) = self.style.rect_mode.resolve(a, b, c, d);
        let pl = shapes::rect(x, y, w, h, radii, self.tolerance(layer));
        self.draw(layer, std::slice::from_ref(&pl), std::slice::from_ref(&pl));
    }

    /// An ellipse read through `ellipse_mode`.
    pub fn ellipse(&mut self, layer: &mut Layer, a: f64, b: f64, c: f64, d: f64) {
        let (x, y, w, h) = self.style.ellipse_mode.resolve(a, b, c, d);
        let pl = shapes::ellipse(x + w * 0.5, y + h * 0.5, w * 0.5, h * 0.5, self.tolerance(layer));
        self.draw(layer, std::slice::from_ref(&pl), std::slice::from_ref(&pl));
    }

    /// An arc of the ellipse read through `ellipse_mode`, from `start` to `stop`.
    #[allow(clippy::too_many_arguments)]
    pub fn arc(&mut self, layer: &mut Layer, a: f64, b: f64, c: f64, d: f64, start: f64, stop: f64, mode: ArcMode) {
        let (x, y, w, h) = self.style.ellipse_mode.resolve(a, b, c, d);
        let (cx, cy, rx, ry) = (x + w * 0.5, y + h * 0.5, w * 0.5, h * 0.5);
        let (mut s, mut e) = (self.angle(start), self.angle(stop));
        if e < s {
            // p5 draws clockwise from start to stop.
            e += ((s - e) / TAU).ceil() * TAU;
        }
        if e - s > TAU {
            s = 0.0;
            e = TAU;
        }
        let full = e - s >= TAU - 1e-9;
        let pts = shapes::arc_points(cx, cy, rx, ry, s, e, self.tolerance(layer));
        let n = pts.len();
        let mut corner = vec![false; n];
        corner[0] = true;
        corner[n - 1] = true;
        let curve = Polyline { pts: pts.clone(), corner: corner.clone(), closed: full };
        let mut pie = curve.clone();
        if !full {
            pie.pts.push(Point::new(cx, cy));
            pie.corner.push(true);
            pie.closed = true;
        }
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
        let pl = Polyline::from_points(pts.to_vec(), true);
        self.draw(layer, std::slice::from_ref(&pl), std::slice::from_ref(&pl));
    }

    /// An open polyline in the stroke style (and filled if a fill is set, as p5 does
    /// for open shapes).
    pub fn polyline(&mut self, layer: &mut Layer, pts: &[Point], closed: bool) {
        let pl = Polyline::from_points(pts.to_vec(), closed);
        self.draw(layer, std::slice::from_ref(&pl), std::slice::from_ref(&pl));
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
                    let pl = Polyline::from_points(pts, close);
                    self.draw(layer, std::slice::from_ref(&pl), std::slice::from_ref(&pl));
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
                for p in pts {
                    self.point(layer, p.x, p.y);
                }
            }
            ShapeKind::Lines => {
                for c in pts.chunks_exact(2) {
                    self.line(layer, c[0].x, c[0].y, c[1].x, c[1].y);
                }
            }
            ShapeKind::Triangles => {
                for c in pts.chunks_exact(3) {
                    self.polygon(layer, c);
                }
            }
            ShapeKind::TriangleFan => {
                for i in 1..pts.len().saturating_sub(1) {
                    self.polygon(layer, &[pts[0], pts[i], pts[i + 1]]);
                }
            }
            ShapeKind::TriangleStrip => {
                for i in 0..pts.len().saturating_sub(2) {
                    self.polygon(layer, &[pts[i], pts[i + 1], pts[i + 2]]);
                }
            }
            ShapeKind::Quads => {
                for c in pts.chunks_exact(4) {
                    self.polygon(layer, c);
                }
            }
            ShapeKind::QuadStrip => {
                let mut i = 0;
                while i + 3 < pts.len() {
                    self.polygon(layer, &[pts[i], pts[i + 1], pts[i + 3], pts[i + 2]]);
                    i += 2;
                }
            }
        }
        Ok(())
    }

    // -- Clipping --------------------------------------------------------------------

    /// Starts recording a clip: shapes drawn until [`Canvas2D::end_clip`] define the
    /// region later drawing is limited to (outside it with `invert`).
    pub fn begin_clip(&mut self, invert: bool) {
        self.capture = Some(ClipCapture { polys: Vec::new(), invert });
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
            ras.render(&mut mask, w, h, FillRule::NonZero, |_, x0, cov, row| {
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
        let [dx, dy, dw, dh] = dst;
        let [sx, sy, sw, sh] = src;
        if dw == 0.0 || dh == 0.0 || sw <= 0.0 || sh <= 0.0 || img.width == 0 || img.height == 0 {
            return;
        }
        let rect = shapes::rect(dx, dy, dw, dh, [0.0; 4], 1.0);
        if self.capture.is_some() {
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
            let mut crop = Layer::new(cw, ch, img.density);
            for r in 0..ch {
                crop.data[r * cw * 4..(r + 1) * cw * 4].copy_from_slice(&img.row(y0 + r)[x0 * 4..x1 * 4]);
            }
            let nw = ((cw as f64 * kx.min(1.0)).round() as usize).max(1);
            let nh = ((ch as f64 * ky.min(1.0)).round() as usize).max(1);
            let small = doodla_core::resample::resample_layer(&crop, nw, nh, true);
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
        let pattern = Pattern { image, transform: xf, repeat: false, filter, tint: self.style.tint };
        let s = &self.style;
        let paint = Paint {
            source: Source::Pattern(Arc::new(pattern)),
            blend: s.blend,
            compose: s.compose,
            opacity: s.opacity,
            clip: s.clip.clone(),
        };
        crate::fill_polylines(layer, &[rect], &paint, s.transform, FillRule::NonZero);
    }
}

fn append_vertices(path: &mut BezPath, vs: &[Vtx], close: bool, tightness: f64) {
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
