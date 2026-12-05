//! Path boolean operations and self-intersection-free offsetting, backed by
//! `i_overlay`.

use crate::stroke::{self, Join};
use i_overlay::core::fill_rule::FillRule as IoFillRule;
use i_overlay::core::overlay_rule::OverlayRule;
use i_overlay::float::simplify::SimplifyShape;
use i_overlay::float::single::SingleFloatOverlay;
use i_overlay::mesh::float::outline::offset::OutlineOffset;
use i_overlay::mesh::float::style::{LineJoin, OutlineStyle};
use kurbo::{BezPath, Shape};

/// Two-path boolean operation.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum BoolOp {
    /// Area covered by either path.
    Union,
    /// Area covered by both paths.
    Intersect,
    /// Area covered by the first path and not the second.
    Subtract,
    /// Area covered by one path or the other, not both.
    Xor,
}

fn flatten_contours(path: &BezPath) -> Vec<Vec<[f64; 2]>> {
    let bb = path.bounding_box();
    let diag = bb.width().hypot(bb.height());
    let tol = (diag * 2e-4).clamp(1e-4, 0.05);
    stroke::flatten(path, tol)
        .into_iter()
        .filter(|pl| pl.pts.len() >= 3)
        .map(|pl| pl.pts.into_iter().map(|p| [p.x, p.y]).collect())
        .collect()
}

fn shapes_to_bez(shapes: &[Vec<Vec<[f64; 2]>>]) -> BezPath {
    let mut out = BezPath::new();
    for shape in shapes {
        for contour in shape {
            if contour.len() < 3 {
                continue;
            }
            out.move_to((contour[0][0], contour[0][1]));
            for pt in &contour[1..] {
                out.line_to((pt[0], pt[1]));
            }
            out.close_path();
        }
    }
    out
}

/// Offsets a closed path outward (`d > 0`) or inward (`d < 0`), removing all
/// self-intersections, collapsed loops and vanished contours.
pub fn offset_path(path: &BezPath, d: f64, join: Join, miter_limit: f64) -> BezPath {
    if !d.is_finite() || path.elements().is_empty() {
        return BezPath::new();
    }
    if d == 0.0 {
        return path.clone();
    }
    let contours = flatten_contours(path);
    if contours.is_empty() {
        return BezPath::new();
    }
    // Normalize winding (CCW outer, CW holes) and clean self-intersections first.
    let clean = contours.simplify_shape_as::<i64>(IoFillRule::NonZero);
    if clean.is_empty() {
        return BezPath::new();
    }
    let io_join = match join {
        Join::Bevel => LineJoin::Bevel,
        Join::Round => LineJoin::Round(0.06),
        Join::Miter => {
            let m = miter_limit.max(1.0);
            let min_angle = 2.0 * (1.0 / m).clamp(0.0, 1.0).asin();
            LineJoin::Miter(min_angle)
        }
    };
    let style = OutlineStyle::new(d).line_join(io_join);
    let result = clean.outline_as::<i64>(&style);
    shapes_to_bez(&result)
}

/// Applies a boolean operation (`Union`, `Intersect`, `Subtract`, `Xor`) between two
/// closed paths (using nonzero fill rule).
pub fn boolean_op(a: &BezPath, b: &BezPath, op: BoolOp) -> BezPath {
    let sa = flatten_contours(a);
    let sb = flatten_contours(b);
    if sa.is_empty() {
        return match op {
            BoolOp::Union | BoolOp::Xor => shapes_to_bez(&sb.simplify_shape_as::<i64>(IoFillRule::NonZero)),
            BoolOp::Intersect | BoolOp::Subtract => BezPath::new(),
        };
    }
    if sb.is_empty() {
        return match op {
            BoolOp::Union | BoolOp::Subtract | BoolOp::Xor => {
                shapes_to_bez(&sa.simplify_shape_as::<i64>(IoFillRule::NonZero))
            }
            BoolOp::Intersect => BezPath::new(),
        };
    }
    let rule = match op {
        BoolOp::Union => OverlayRule::Union,
        BoolOp::Intersect => OverlayRule::Intersect,
        BoolOp::Subtract => OverlayRule::Difference,
        BoolOp::Xor => OverlayRule::Xor,
    };
    let result = sa.overlay_as::<i64>(&sb, rule, IoFillRule::NonZero);
    shapes_to_bez(&result)
}

#[cfg(test)]
mod tests {
    use super::*;
    use kurbo::{Circle, Rect};

    #[test]
    fn offset_grows_and_shrinks_cleanly() {
        let sq = Rect::new(0.0, 0.0, 100.0, 100.0).to_path(0.01);
        let bigger = offset_path(&sq, 10.0, Join::Miter, 4.0);
        assert!((bigger.area().abs() - 120.0 * 120.0).abs() < 2.0, "area {}", bigger.area().abs());
        let smaller = offset_path(&sq, -10.0, Join::Miter, 4.0);
        assert!((smaller.area().abs() - 80.0 * 80.0).abs() < 2.0, "area {}", smaller.area().abs());
        // Over-shrinking vanishes cleanly with no inverted self-overlapping square.
        let gone = offset_path(&sq, -60.0, Join::Round, 4.0);
        assert!(gone.area().abs() < 1e-6);
    }

    #[test]
    fn inner_offset_splits_dumbbell_without_self_overlap() {
        // Two 40x40 squares joined by a 10-tall bridge. Shrinking by 8 removes the
        // bridge and leaves two clean separate squares (24x24 each).
        let mut p = BezPath::new();
        let pts = [
            (0.0, 0.0),
            (40.0, 0.0),
            (40.0, 15.0),
            (70.0, 15.0),
            (70.0, 0.0),
            (110.0, 0.0),
            (110.0, 40.0),
            (70.0, 40.0),
            (70.0, 25.0),
            (40.0, 25.0),
            (40.0, 40.0),
            (0.0, 40.0),
        ];
        p.move_to(pts[0]);
        for &q in &pts[1..] {
            p.line_to(q);
        }
        p.close_path();
        let shrunk = offset_path(&p, -8.0, Join::Miter, 4.0);
        let expected = 2.0 * 24.0 * 24.0;
        assert!((shrunk.area().abs() - expected).abs() < 5.0, "got {} expected {}", shrunk.area().abs(), expected);
        // Should have two subpaths (MoveTo count == 2).
        let moves = shrunk.elements().iter().filter(|e| matches!(e, kurbo::PathEl::MoveTo(_))).count();
        assert_eq!(moves, 2);
    }

    #[test]
    fn boolean_ops_areas() {
        let a = Rect::new(0.0, 0.0, 100.0, 100.0).to_path(0.01);
        let b = Rect::new(50.0, 0.0, 150.0, 100.0).to_path(0.01);
        assert!((boolean_op(&a, &b, BoolOp::Union).area().abs() - 15_000.0).abs() < 2.0);
        assert!((boolean_op(&a, &b, BoolOp::Intersect).area().abs() - 5_000.0).abs() < 2.0);
        assert!((boolean_op(&a, &b, BoolOp::Subtract).area().abs() - 5_000.0).abs() < 2.0);
        assert!((boolean_op(&a, &b, BoolOp::Xor).area().abs() - 10_000.0).abs() < 2.0);

        // Circle minus smaller circle = ring.
        let c1 = Circle::new((50.0, 50.0), 40.0).to_path(0.01);
        let c2 = Circle::new((50.0, 50.0), 20.0).to_path(0.01);
        let ring = boolean_op(&c1, &c2, BoolOp::Subtract);
        let want = std::f64::consts::PI * (40.0 * 40.0 - 20.0 * 20.0);
        assert!((ring.area().abs() - want).abs() < 15.0, "{} vs {}", ring.area().abs(), want);
    }
}
