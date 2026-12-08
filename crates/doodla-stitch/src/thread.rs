//! Thread: stitches drawn as twisted, rounded strands lying on cloth.
//!
//! A stitch is a straight run of thread between two holes. Across its width it is a
//! round cord: lit on the side toward the light, with a soft sheen along its crown;
//! the plies of floss twist around it as fine diagonal stripes; at each end it
//! narrows and darkens as it dives into the cloth. Every stitch casts a soft shadow
//! a little away from the light. Stitches are drawn in order, so later ones lie on
//! top, and rows of the image are drawn in parallel bands (each band walks the same
//! stitches in the same order, so the result does not depend on thread count).

use doodla_core::{Layer, par};

/// One stitch.
#[derive(Clone, Copy, Debug)]
pub struct Stitch {
    /// Start, document units.
    pub a: [f64; 2],
    /// End.
    pub b: [f64; 2],
    /// Thread width.
    pub w: f64,
    /// Thread color (sRGB).
    pub color: [f32; 3],
    /// Whether the thread dives into the cloth at the start (else it continues).
    pub dive_a: bool,
    /// At the end.
    pub dive_b: bool,
    /// Phase of the ply twist, so neighboring stitches do not line up.
    pub phase: f32,
}

impl Stitch {
    /// A stitch from `a` to `b` diving in at both ends.
    pub fn new(a: [f64; 2], b: [f64; 2], w: f64, color: [f32; 3], phase: f32) -> Self {
        Stitch { a, b, w, color, dive_a: true, dive_b: true, phase }
    }

    fn bounds(&self, pad: f64) -> [f64; 4] {
        let m = self.w * 0.5 + pad;
        [
            self.a[0].min(self.b[0]) - m,
            self.a[1].min(self.b[1]) - m,
            self.a[0].max(self.b[0]) + m,
            self.a[1].max(self.b[1]) + m,
        ]
    }
}

/// How thread is lit and how it looks.
#[derive(Clone, Copy, Debug)]
pub struct Look {
    /// Light direction in the page plane (radians, where it comes from).
    pub light: f64,
    /// Sheen 0 (matte cotton) to 1 (silk).
    pub sheen: f32,
    /// Plies per twist: how visible the twist is, 0 none.
    pub twist: f32,
    /// Shadow strength 0..1.
    pub shadow: f32,
}

/// The rows each stitch touches, bucketed by bands of 16 rows.
fn bands(layer: &Layer, st: &[Stitch], pad: f64) -> (Vec<Vec<u32>>, usize) {
    let band = 16usize;
    let nb = layer.height.div_ceil(band).max(1);
    let mut per: Vec<Vec<u32>> = vec![Vec::new(); nb];
    let oy = layer.origin.1;
    let d = layer.density;
    for (i, s) in st.iter().enumerate() {
        let b = s.bounds(pad);
        let y0 = (((b[1] - oy) * d).floor().max(0.0) as usize).min(layer.height);
        let y1 = (((b[3] - oy) * d).ceil().max(0.0) as usize).min(layer.height);
        if y1 <= y0 {
            continue;
        }
        for k in (y0 / band)..=((y1 - 1) / band).min(nb - 1) {
            per[k].push(i as u32);
        }
    }
    (per, band)
}

/// Draws the stitches' shadows onto the layer (darkening what is there).
pub fn shadows(layer: &mut Layer, st: &[Stitch], look: &Look) {
    if look.shadow <= 0.0 || st.is_empty() {
        return;
    }
    let (sa, ca) = look.light.sin_cos();
    let wmax = st.iter().map(|s| s.w).fold(0.0, f64::max);
    let (per, band) = bands(layer, st, wmax * 1.6);
    let (w, ext) = (layer.width, layer.extent());
    let d = 1.0 / layer.density;
    let px = d;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let py = ext.y + (y as f64 + 0.5) * d;
        let list = &per[y / band];
        if list.is_empty() {
            return;
        }
        let mut dark = vec![0.0f32; w];
        for &i in list {
            let s = &st[i as usize];
            // The shadow falls away from the light by about half a thread.
            let off = s.w * 0.45;
            let (ax, ay) = (s.a[0] - ca * off, s.a[1] - sa * off);
            let (bx, by) = (s.b[0] - ca * off, s.b[1] - sa * off);
            let (ex, ey) = (bx - ax, by - ay);
            let l2 = (ex * ex + ey * ey).max(1e-18);
            let soft = s.w * 0.6 + px;
            let reach = s.w * 0.5 + soft * 1.5;
            let x0 = ((ax.min(bx) - reach - ext.x) / d).floor().max(0.0) as usize;
            let x1 = (((ax.max(bx) + reach - ext.x) / d).ceil().max(0.0) as usize).min(w);
            for (x, o) in dark.iter_mut().enumerate().take(x1).skip(x0) {
                let qx = ext.x + (x as f64 + 0.5) * d;
                let t = (((qx - ax) * ex + (py - ay) * ey) / l2).clamp(0.0, 1.0);
                let (dx, dy) = (ax + ex * t - qx, ay + ey * t - py);
                let dist = (dx * dx + dy * dy).sqrt();
                let k = (1.0 - ((dist - s.w * 0.3) / soft).clamp(0.0, 1.0)) as f32;
                *o = o.max(k * k * (3.0 - 2.0 * k));
            }
        }
        for x in 0..w {
            let k = 1.0 - dark[x] * look.shadow * 0.55;
            if k < 1.0 {
                for c in 0..3 {
                    row[x * 4 + c] *= k;
                }
            }
        }
    });
}

/// Draws the stitches onto the layer, in order.
pub fn draw(layer: &mut Layer, st: &[Stitch], look: &Look) {
    if st.is_empty() {
        return;
    }
    let (sa, ca) = look.light.sin_cos();
    let wmax = st.iter().map(|s| s.w).fold(0.0, f64::max);
    let (per, band) = bands(layer, st, wmax);
    let (w, ext) = (layer.width, layer.extent());
    let d = 1.0 / layer.density;
    let px = d as f32;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        let py = ext.y + (y as f64 + 0.5) * d;
        for &i in &per[y / band] {
            let s = &st[i as usize];
            let (ex, ey) = (s.b[0] - s.a[0], s.b[1] - s.a[1]);
            let len = (ex * ex + ey * ey).sqrt().max(1e-9);
            let (tx, ty) = (ex / len, ey / len);
            let half = (s.w * 0.5) as f32;
            let reach = s.w * 0.5 + d;
            let x0 = ((s.a[0].min(s.b[0]) - reach - ext.x) / d).floor().max(0.0) as usize;
            let x1 = (((s.a[0].max(s.b[0]) + reach - ext.x) / d).ceil().max(0.0) as usize).min(w);
            // Light across the thread: which side of the cord faces it.
            let across_l = (-ty * ca + tx * sa) as f32;
            let along_l = (tx * ca + ty * sa) as f32;
            let lenf = len as f32;
            let taper = (s.w * 0.7) as f32;
            for x in x0..x1 {
                let qx = ext.x + (x as f64 + 0.5) * d;
                let (rx, ry) = (qx - s.a[0], py - s.a[1]);
                let u = (rx * tx + ry * ty) as f32;
                let v = (-rx * ty + ry * tx) as f32;
                if u < -half || u > lenf + half {
                    continue;
                }
                // Narrower where the thread dives into its hole.
                let mut hw = half;
                if s.dive_a && u < taper {
                    hw *= (0.45 + 0.55 * (u.max(0.0) / taper).sqrt()).min(1.0);
                }
                if s.dive_b && u > lenf - taper {
                    hw *= (0.45 + 0.55 * ((lenf - u).max(0.0) / taper).sqrt()).min(1.0);
                }
                let ends = if (!s.dive_a && u < 0.0) || (!s.dive_b && u > lenf) {
                    // A continuing thread: round the joint.
                    let du = if u < 0.0 { u } else { u - lenf };
                    (du * du + v * v).sqrt()
                } else if u < 0.0 || u > lenf {
                    f32::INFINITY
                } else {
                    v.abs()
                };
                let cov = ((hw - ends) / px + 0.5).clamp(0.0, 1.0);
                if cov <= 0.0 {
                    continue;
                }
                // Round cord: n across in -1..1.
                let n = (v / hw.max(1e-6)).clamp(-1.0, 1.0);
                let nz = (1.0 - n * n).max(0.0).sqrt();
                let lam = 0.55 + 0.45 * (nz * 0.8 + n * across_l * 0.6);
                // Plies twisting round the cord: diagonal stripes about a width apart.
                let ph = (u / (half * 1.6) + n * 1.2 + s.phase) * std::f32::consts::TAU;
                let ply = 1.0 + look.twist * 0.16 * ph.sin() * nz;
                // Sheen along the crown, stronger when the thread runs across the light.
                let crown = (-(n + across_l * 0.35).powi(2) * 6.0).exp();
                let spec = look.sheen * crown * (0.35 + 0.65 * (1.0 - along_l.abs())) * 0.55;
                // Darker where it dives into the cloth.
                let mut dive = 1.0f32;
                if s.dive_a && u < taper {
                    dive *= 0.55 + 0.45 * (u.max(0.0) / taper).min(1.0);
                }
                if s.dive_b && u > lenf - taper {
                    dive *= 0.55 + 0.45 * ((lenf - u).max(0.0) / taper).min(1.0);
                }
                let k = lam * ply * dive;
                let p = &mut row[x * 4..x * 4 + 4];
                for c in 0..3 {
                    let col = (s.color[c] * k + (1.0 - s.color[c] * k) * spec).clamp(0.0, 1.0);
                    p[c] += (col * 1.0 - p[c]) * cov;
                }
                p[3] += (1.0 - p[3]) * cov;
            }
        }
    });
}
