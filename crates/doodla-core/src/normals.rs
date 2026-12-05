//! Surface normals from a height field.

use crate::field::Field;

/// Unit normals (x right, y down, z toward the viewer) of a height field whose values
/// are heights in document units, multiplied by `scale`. Row-major, one per sample.
pub fn normals_from_height(height: &Field, scale: f32) -> Vec<[f32; 3]> {
    let (w, h) = (height.width, height.height);
    if w == 0 || h == 0 {
        return Vec::new();
    }
    let sx = scale * height.density_x() as f32 / 8.0;
    let sy = scale * height.density_y() as f32 / 8.0;
    // Zero-initialized so allocation uses calloc and page faults happen in parallel.
    let mut out = vec![[0.0f32; 3]; w * h];
    let src = &height.data;
    crate::par::rows_mut(&mut out, w, |y, row| {
        let ym1 = y.saturating_sub(1);
        let yp1 = (y + 1).min(h - 1);
        let top = &src[ym1 * w..(ym1 + 1) * w];
        let mid = &src[y * w..(y + 1) * w];
        let bot = &src[yp1 * w..(yp1 + 1) * w];

        let edge_px = |x: usize| -> [f32; 3] {
            let xm1 = x.saturating_sub(1);
            let xp1 = (x + 1).min(w - 1);
            let gx = (top[xp1] + 2.0 * mid[xp1] + bot[xp1]) - (top[xm1] + 2.0 * mid[xm1] + bot[xm1]);
            let gy = (bot[xm1] + 2.0 * bot[x] + bot[xp1]) - (top[xm1] + 2.0 * top[x] + top[xp1]);
            let nx = -gx * sx;
            let ny = -gy * sy;
            let inv = 1.0 / (nx * nx + ny * ny + 1.0).sqrt();
            [nx * inv, ny * inv, inv]
        };

        row[0] = edge_px(0);
        if w > 1 {
            row[w - 1] = edge_px(w - 1);
        }
        if w > 2 {
            crate::simd::sobel_normals_interior(top, mid, bot, row, sx, sy);
        }
    });
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn slope_tilts_normal() {
        let mut f = Field::new(8, 8, crate::Rect::new(0.0, 0.0, 8.0, 8.0));
        f.data.iter_mut().enumerate().for_each(|(i, v)| *v = (i % 8) as f32);
        let n = normals_from_height(&f, 1.0);
        let c = n[4 * 8 + 4];
        // Height rises one unit per unit in x: normal leans to -x at 45 degrees.
        assert!((c[0] + std::f32::consts::FRAC_1_SQRT_2).abs() < 1e-5 && c[1].abs() < 1e-6);
    }
}
