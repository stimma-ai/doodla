//! Edge wear: corners rounded off, small chips bitten out of the edge, ink rubbed
//! away in a band along the edge (worst at the corners), and a little grime where
//! hands hold it.

use crate::common::{Fbm, Grid, smoothstep};
use doodla_core::{Layer, par};

/// Settings for [`edge_wear`].
pub struct EdgeWear {
    /// Width of the rubbed band, document units.
    pub width: f64,
    /// Corner radius for a rectangular sheet, document units.
    pub rounding: f64,
    /// 0 no chips, 1 many.
    pub chips: f32,
    /// 0 no grime, 1 heavy.
    pub soil: f32,
    /// Seed.
    pub seed: u64,
}

/// What the edge wear does at each pixel.
pub struct EdgeEffects {
    /// Ink lifted 0..1 (before strength).
    pub lift: Vec<f32>,
    /// Grime 0..1 (before strength).
    pub grime: Vec<f32>,
    /// What survives of the sheet itself (alpha factor).
    pub keep: Vec<f32>,
}

/// Distance inward from the edge of the layer's shape, in document units: from its
/// rectangle (rounded at the corners) when it is opaque, else from its alpha.
fn inward(layer: &Layer, g: &Grid, rounding: f64) -> (Vec<f32>, bool) {
    let opaque = layer.data.chunks_exact(4).all(|p| p[3] >= 0.999);
    let n = g.w * g.h;
    let mut d = vec![0.0f32; n];
    if opaque {
        let (x0, y0) = (g.x0, g.y0);
        let (x1, y1) = (g.x0 + g.w as f64 * g.d, g.y0 + g.h as f64 * g.d);
        let (cx, cy) = ((x0 + x1) * 0.5, (y0 + y1) * 0.5);
        let (hx, hy) = ((x1 - x0) * 0.5, (y1 - y0) * 0.5);
        let r = rounding.min(hx).min(hy).max(0.0);
        par::rows_mut(&mut d, g.w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let (px, py) = g.at(x, y);
                let qx = (px - cx).abs() - (hx - r);
                let qy = (py - cy).abs() - (hy - r);
                let outside = (qx.max(0.0).powi(2) + qy.max(0.0).powi(2)).sqrt();
                let sd = outside + qx.max(qy).min(0.0) - r;
                *o = (-sd) as f32;
            }
        });
        (d, true)
    } else {
        let (w, h) = (g.w, g.h);
        let sq = doodla_core::distance::edt_sq(w, h, |x, y| layer.data[(y * w + x) * 4 + 3] < 0.5);
        par::rows_mut(&mut d, w, |y, row| {
            for (x, o) in row.iter_mut().enumerate() {
                let a = layer.data[(y * w + x) * 4 + 3];
                // The layer's border counts as an edge too.
                let border = (x.min(w - 1 - x).min(y).min(h - 1 - y) as f32 + 0.5) * g.d as f32;
                let e =
                    if sq[y * w + x].is_finite() { (sq[y * w + x].sqrt() - 0.5) * g.d as f32 } else { f32::INFINITY };
                *o = if a < 0.5 { -(g.d as f32) } else { e.min(border) };
            }
        });
        (d, false)
    }
}

/// Works out the edge wear for `layer`.
pub fn edge_wear(layer: &Layer, s: &EdgeWear) -> EdgeEffects {
    let g = Grid::of(layer);
    let (d, rect) = inward(layer, &g, s.rounding);
    let n = g.w * g.h;
    let rub = Fbm::new(s.seed ^ 0x3e1d, s.width * 0.7, 4.0, 0.5, &g);
    let bite = Fbm::new(s.seed ^ 0xb17e, s.width * 0.9, 3.0, 0.5, &g);
    let blot = Fbm::new(s.seed ^ 0x9a11, s.width * 1.2, 4.0, 0.6, &g);
    let (x0, y0) = (g.x0, g.y0);
    let (x1, y1) = (g.x0 + g.w as f64 * g.d, g.y0 + g.h as f64 * g.d);
    let px = g.d as f32;
    let width = s.width as f32;
    let mut fx = vec![[0.0f32, 0.0, 1.0]; n];
    par::rows_mut(&mut fx, g.w, |y, row| {
        for (x, o) in row.iter_mut().enumerate() {
            let dd = d[y * g.w + x];
            if !dd.is_finite() || dd > width * 3.0 {
                continue;
            }
            let (qx, qy) = g.at(x, y);
            // Chips: bites out of the edge where the noise peaks.
            let b = bite.at(qx, qy);
            let depth = width * 0.6 * s.chips * smoothstep(0.72 - 0.12 * s.chips, 0.9, b);
            let keep = ((dd - depth) / px + 0.5).clamp(0.0, 1.0);
            o[2] = keep;
            if keep <= 0.0 {
                continue;
            }
            // Corners are rubbed hardest.
            let corner = if rect {
                let cx = (qx - x0).min(x1 - qx);
                let cy = (qy - y0).min(y1 - qy);
                1.0 + 1.2 * (-((cx * cx + cy * cy).sqrt() as f32) / (width * 2.5)).exp()
            } else {
                1.0
            };
            // The worn front runs ragged a little way in: everything rubbed bare at
            // the very edge, patches of wear further in where the noise is high.
            let t = (dd - depth).max(0.0) / (width * corner);
            let r = rub.at(qx, qy);
            let front = smoothstep(0.15, -0.1, t - (r - 0.35) * 1.4);
            let haze = (-t * 2.5).exp() * 0.35;
            o[0] = front.max(haze).min(1.0);
            // Grime right along the edge, patchy, heaviest at the corners.
            let band = (-(dd / (width * 0.35))).exp();
            o[1] = s.soil * band * corner * (0.35 + 0.65 * smoothstep(0.35, 0.7, blot.at(qx, qy)));
        }
    });
    let mut out = EdgeEffects { lift: vec![0.0; n], grime: vec![0.0; n], keep: vec![1.0; n] };
    for (i, v) in fx.iter().enumerate() {
        out.lift[i] = v[0];
        out.grime[i] = v[1];
        out.keep[i] = v[2];
    }
    out
}
