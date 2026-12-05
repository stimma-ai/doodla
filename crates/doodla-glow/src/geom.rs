//! Small polyline geometry shared by the emitters.

/// A 2D point in pixels.
pub type P2 = [f32; 2];

/// Distance between two points.
#[inline]
pub fn dist(a: P2, b: P2) -> f32 {
    ((b[0] - a[0]).powi(2) + (b[1] - a[1]).powi(2)).sqrt()
}

/// Linear interpolation between two points.
#[inline]
pub fn lerp2(a: P2, b: P2, t: f32) -> P2 {
    [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t]
}

/// The turn at `b` between `a -> b` and `b -> c`, as `(1 - cos(angle)) / 2`: zero for
/// straight on, one for a full reversal.
pub fn turn(a: P2, b: P2, c: P2) -> f32 {
    let (ux, uy) = (b[0] - a[0], b[1] - a[1]);
    let (vx, vy) = (c[0] - b[0], c[1] - b[1]);
    let (lu, lv) = ((ux * ux + uy * uy).sqrt(), (vx * vx + vy * vy).sqrt());
    if lu < 1e-6 || lv < 1e-6 {
        return 0.0;
    }
    let cos = (ux * vx + uy * vy) / (lu * lv);
    ((1.0 - cos) * 0.5).clamp(0.0, 1.0)
}

/// Rounds the corners of a polyline with arcs of up to `radius` pixels (shorter where
/// the legs are short), as a bent glass tube or a smooth hand would. `vals` carries a
/// value per point that is interpolated onto the new points. Closed lines (first point
/// repeated at the end) are rounded at the seam too.
pub fn fillet(pts: &[P2], vals: &[f32], radius: f32) -> (Vec<P2>, Vec<f32>) {
    let n = pts.len();
    if radius <= 0.0 || n < 3 {
        return (pts.to_vec(), vals.to_vec());
    }
    let closed = dist(pts[0], pts[n - 1]) < 1e-3;
    let m = if closed { n - 1 } else { n };
    let at = |i: isize| -> usize { i.rem_euclid(m as isize) as usize };
    let mut out_p = Vec::with_capacity(n * 4);
    let mut out_v = Vec::with_capacity(n * 4);
    for i in 0..m {
        let interior = closed || (i > 0 && i < m - 1);
        if !interior {
            out_p.push(pts[i]);
            out_v.push(vals[i]);
            continue;
        }
        let (a, b, c) = (pts[at(i as isize - 1)], pts[i], pts[at(i as isize + 1)]);
        let (la, lc) = (dist(a, b), dist(b, c));
        let tr = turn(a, b, c);
        if tr < 1e-4 || la < 1e-6 || lc < 1e-6 {
            out_p.push(b);
            out_v.push(vals[i]);
            continue;
        }
        // Half the angle between the legs sets how far back the arc starts.
        let theta = (1.0 - 2.0 * tr).clamp(-1.0, 1.0).acos(); // turning angle
        let half = (std::f32::consts::PI - theta) * 0.5;
        let back = (radius / half.tan().max(1e-3)).min(0.5 * la).min(0.5 * lc);
        let p0 = lerp2(b, a, back / la);
        let p1 = lerp2(b, c, back / lc);
        // A quadratic Bezier through the corner is close to an arc and stays tangent.
        let steps = ((theta * 8.0).ceil() as usize).clamp(2, 24);
        let (va, vb, vc) = (vals[at(i as isize - 1)], vals[i], vals[at(i as isize + 1)]);
        let v0 = vb + (va - vb) * (back / la);
        let v1 = vb + (vc - vb) * (back / lc);
        for k in 0..=steps {
            let t = k as f32 / steps as f32;
            let q0 = lerp2(p0, b, t);
            let q1 = lerp2(b, p1, t);
            out_p.push(lerp2(q0, q1, t));
            let w0 = v0 + (vb - v0) * t;
            let w1 = vb + (v1 - vb) * t;
            out_v.push(w0 + (w1 - w0) * t);
        }
    }
    if closed {
        out_p.push(out_p[0]);
        out_v.push(out_v[0]);
    }
    (out_p, out_v)
}

/// Total length of a polyline.
pub fn length(pts: &[P2]) -> f32 {
    pts.windows(2).map(|w| dist(w[0], w[1])).sum()
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn turn_measures_corners() {
        assert!(turn([0.0, 0.0], [1.0, 0.0], [2.0, 0.0]) < 1e-6);
        assert!((turn([0.0, 0.0], [1.0, 0.0], [1.0, 1.0]) - 0.5).abs() < 1e-6);
        assert!((turn([0.0, 0.0], [1.0, 0.0], [0.0, 0.0]) - 1.0).abs() < 1e-6);
    }

    #[test]
    fn fillet_rounds_a_square_corner() {
        let pts = [[0.0, 0.0], [10.0, 0.0], [10.0, 10.0]];
        let (p, v) = fillet(&pts, &[1.0, 1.0, 1.0], 3.0);
        assert!(p.len() > 5 && p.len() == v.len());
        // The corner itself is cut: no point lies on it.
        assert!(p.iter().all(|q| dist(*q, [10.0, 0.0]) > 0.5));
        // Ends are kept.
        assert_eq!(p[0], [0.0, 0.0]);
        assert_eq!(*p.last().unwrap(), [10.0, 10.0]);
    }
}
