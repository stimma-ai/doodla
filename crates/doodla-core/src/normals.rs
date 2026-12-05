//! Surface normals from a height field.

use crate::field::Field;

/// Unit normals (x right, y down, z toward the viewer) of a height field whose values
/// are heights in document units, multiplied by `scale`. Row-major, one per sample.
pub fn normals_from_height(height: &Field, scale: f32) -> Vec<[f32; 3]> {
    let (w, h) = (height.width, height.height);
    let sx = scale * height.density_x() as f32 / 8.0;
    let sy = scale * height.density_y() as f32 / 8.0;
    let mut out = vec![[0.0, 0.0, 1.0]; w * h];
    crate::par::rows_mut(&mut out, w, |y, row| {
        let y = y as isize;
        for (x, n) in row.iter_mut().enumerate() {
            let x = x as isize;
            let a = |dx, dy| height.at(x + dx, y + dy);
            // Sobel gradient, in height units per document unit.
            let gx = (a(1, -1) + 2.0 * a(1, 0) + a(1, 1)) - (a(-1, -1) + 2.0 * a(-1, 0) + a(-1, 1));
            let gy = (a(-1, 1) + 2.0 * a(0, 1) + a(1, 1)) - (a(-1, -1) + 2.0 * a(0, -1) + a(1, -1));
            let v = [-gx * sx, -gy * sy, 1.0];
            let len = (v[0] * v[0] + v[1] * v[1] + 1.0).sqrt();
            *n = [v[0] / len, v[1] / len, 1.0 / len];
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
