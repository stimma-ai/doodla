//! Lighting a column-density field and laying it over a layer: self-shadowing toward a
//! key light, rounded body from the density's slope, ambient sky light, and forward
//! scattering of a light behind the smoke. Light math runs in linear light.

use doodla_core::color::{self, Color};
use doodla_core::{Layer, par};

/// How the smoke is lit.
#[derive(Clone, Debug)]
pub struct Lighting {
    /// Albedo of the smoke (linear RGB): pale for steam, dark for soot.
    pub albedo: [f32; 3],
    /// Optical depth per unit of column density.
    pub opacity: f32,
    /// Direction toward the key light in the image plane (unit, y down).
    pub light_dir: [f32; 2],
    /// How far the key light is above the image plane toward the viewer (0 grazing,
    /// 1 straight on).
    pub light_front: f32,
    /// Key light color and strength (linear RGB).
    pub key: [f32; 3],
    /// Ambient light (linear RGB).
    pub ambient: [f32; 3],
    /// Strength of self-shadowing (0 none, 1 physical, more for drama).
    pub shadow: f32,
    /// Typical depth of the smoke volume, document units: how far light travels inside it.
    pub depth: f32,
    /// How far shadows reach, document units.
    pub shadow_len: f32,
    /// A light behind the smoke: position (document units), color (linear), strength.
    pub back: Option<BackLight>,
}

/// A light behind the smoke, seen through it.
#[derive(Clone, Copy, Debug)]
pub struct BackLight {
    /// Position in document units.
    pub x: f32,
    /// Position in document units.
    pub y: f32,
    /// Linear color times strength.
    pub color: [f32; 3],
    /// How far behind the smoke it is, document units: sets the size of the glow.
    pub distance: f32,
}

/// Linear RGB of a color (alpha ignored).
pub fn linear(c: Color) -> [f32; 3] {
    [color::srgb_to_linear(c.r), color::srgb_to_linear(c.g), color::srgb_to_linear(c.b)]
}

/// A downsampled copy of `src` (`w x h`) by an integer factor, box-averaged.
pub fn downsample(src: &[f32], w: usize, h: usize, f: usize) -> (Vec<f32>, usize, usize) {
    let (gw, gh) = (w.div_ceil(f), h.div_ceil(f));
    let mut out = vec![0f32; gw * gh];
    par::rows_mut(&mut out, gw, |j, row| {
        let y0 = j * f;
        let y1 = (y0 + f).min(h);
        for (i, o) in row.iter_mut().enumerate() {
            let x0 = i * f;
            let x1 = (x0 + f).min(w);
            let mut s = 0.0;
            for y in y0..y1 {
                for x in x0..x1 {
                    s += src[y * w + x];
                }
            }
            *o = s / ((y1 - y0) * (x1 - x0)).max(1) as f32;
        }
    });
    (out, gw, gh)
}

/// Bilinear sample of a grid at grid coordinates (cell centers at `i + 0.5`), clamped.
#[inline]
pub fn bilinear(g: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let gx = (x - 0.5).clamp(0.0, (w - 1) as f32);
    let gy = (y - 0.5).clamp(0.0, (h - 1) as f32);
    let (i, j) = (gx as usize, gy as usize);
    let (i1, j1) = ((i + 1).min(w - 1), (j + 1).min(h - 1));
    let (fx, fy) = (gx - i as f32, gy - j as f32);
    let a = g[j * w + i] + (g[j * w + i1] - g[j * w + i]) * fx;
    let b = g[j1 * w + i] + (g[j1 * w + i1] - g[j1 * w + i]) * fx;
    a + (b - a) * fy
}

/// Optical depth toward a direction, marched over a coarse grid. `dir` is in grid
/// cells per step; `steps` samples are taken.
pub fn march(g: &[f32], w: usize, h: usize, dir: [f32; 2], steps: usize, out_scale: f32) -> Vec<f32> {
    let mut out = vec![0f32; w * h];
    par::rows_mut(&mut out, w, |j, row| {
        for (i, o) in row.iter_mut().enumerate() {
            let (x, y) = (i as f32 + 0.5, j as f32 + 0.5);
            let mut acc = 0.0;
            for s in 0..steps {
                let k = s as f32 + 0.5;
                // Past the edge, assume the smoke goes on as it does at the edge.
                acc += bilinear(g, w, h, x + dir[0] * k, y + dir[1] * k);
            }
            *o = acc * out_scale;
        }
    });
    out
}

/// Lights the column density `dens` (on `layer`'s pixel grid) and composites it over
/// the layer.
pub fn shade_over(layer: &mut Layer, dens: &[f32], lit: &Lighting) {
    let (w, h) = (layer.width, layer.height);
    let d = layer.density as f32;
    // Lighting grid: about 2.5 document units per cell at the usual scale, but at least
    // one pixel and at most a few.
    let f = ((lit.depth * d / 24.0).round() as usize).clamp(1, 4);
    let (g, gw, gh) = downsample(dens, w, h, f);
    let cell_doc = f as f32 / d;
    // Self-shadowing: optical depth from each point toward the key light. The light
    // is partly in front, so a ray toward it leaves through the front of the volume
    // after crossing about `depth / tan(elevation)` of the image plane.
    let fz = lit.light_front.clamp(0.0, 0.95);
    let (sin_e, cos_e) = (fz, (1.0 - fz * fz).sqrt());
    let tau = if lit.shadow > 0.0 {
        let steps = 24usize;
        let reach = lit.shadow_len.min(lit.depth * cos_e / sin_e.max(0.12));
        let step_doc = reach / steps as f32;
        let dir = [lit.light_dir[0] * step_doc / cell_doc, lit.light_dir[1] * step_doc / cell_doc];
        // A ray through column density D over a smoke volume `depth` deep meets
        // D / depth of optical depth per unit of path.
        march(&g, gw, gh, dir, steps, lit.shadow * lit.opacity * step_doc / (cos_e * lit.depth.max(1e-6)))
    } else {
        vec![0.0; gw * gh]
    };
    // Rounded body: treat the smoke's apparent thickness as a height (whole lobes and
    // the puffs on them) and light it.
    let base: Vec<f32> = g.iter().map(|&v| (1.0 + lit.opacity * v).ln()).collect();
    let blurred = |sigma_doc: f32| {
        let mut fld =
            doodla_core::Field::from_data(gw, gh, doodla_core::Rect::new(0.0, 0.0, gw as f64, gh as f64), base.clone());
        let s = (sigma_doc / cell_doc).clamp(0.7, 24.0);
        doodla_core::blur::gaussian_field(&mut fld, s, s, doodla_core::blur::Edge::Extend);
        fld.data
    };
    let (fine, broad) = (blurred(lit.depth * 0.1), blurred(lit.depth * 0.45));
    let thick: Vec<f32> = fine.iter().zip(&broad).map(|(a, b)| 0.45 * a + 0.55 * b).collect();
    let relief = lit.depth * 0.5 / cell_doc;
    let mut lam = vec![0f32; gw * gh];
    let l3 = [lit.light_dir[0] * cos_e, lit.light_dir[1] * cos_e, sin_e.max(0.05)];
    par::rows_mut(&mut lam, gw, |j, row| {
        for (i, o) in row.iter_mut().enumerate() {
            let at = |ii: usize, jj: usize| thick[jj * gw + ii];
            let dx = (at((i + 1).min(gw - 1), j) - at(i.saturating_sub(1), j)) * 0.5 * relief;
            let dy = (at(i, (j + 1).min(gh - 1)) - at(i, j.saturating_sub(1))) * 0.5 * relief;
            let n = [-dx, -dy, 1.0];
            let nl = (n[0] * n[0] + n[1] * n[1] + 1.0).sqrt();
            let ndl = (n[0] * l3[0] + n[1] * l3[1] + n[2] * l3[2]) / nl;
            // Wrapped diffuse: smoke scatters, so the dark side is not black.
            *o = ((ndl + 0.4) / 1.4).max(0.0);
        }
    });

    let back = lit.back;
    let mut src = vec![0f32; w * h * 4];
    let inv_f = 1.0 / f as f32;
    par::rows_mut(&mut src, w * 4, |y, row| {
        let gy = (y as f32 + 0.5) * inv_f;
        let docy = layer.origin.1 as f32 + (y as f32 + 0.5) / d;
        for x in 0..w {
            let dv = dens[y * w + x];
            if dv <= 1e-6 {
                continue;
            }
            let gx = (x as f32 + 0.5) * inv_f;
            let od = lit.opacity * dv;
            let alpha = 1.0 - (-od).exp();
            let t = bilinear(&tau, gw, gh, gx, gy);
            // Two-lobe transmittance: single scattering plus a softer multiple-scattering tail.
            let vis = 0.7 * (-t).exp() + 0.3 * (-t * 0.25).exp();
            let shape = bilinear(&lam, gw, gh, gx, gy);
            let mut rgb = [0f32; 3];
            for c in 0..3 {
                let light = lit.ambient[c] + lit.key[c] * vis * shape;
                rgb[c] = lit.albedo[c] * light * alpha;
            }
            if let Some(b) = back {
                let docx = layer.origin.0 as f32 + (x as f32 + 0.5) / d;
                let (rx, ry) = (docx - b.x, docy - b.y);
                let r2 = rx * rx + ry * ry;
                // Forward scattering (Henyey-Greenstein, g = 0.7) at the angle off the light.
                let cos_t = b.distance / (b.distance * b.distance + r2).sqrt();
                let g = 0.7f32;
                // Normalized to 1 looking straight at the light.
                let phase =
                    (1.0 - g * g) / (1.0 + g * g - 2.0 * g * cos_t).powf(1.5) * ((1.0 - g) * (1.0 - g) / (1.0 + g));
                // Light through the column: scattered once, dimmed by what is left.
                let through = od * (-od).exp() * std::f32::consts::E;
                for c in 0..3 {
                    rgb[c] += b.color[c] * phase * through * lit.albedo[c].max(0.2);
                }
            }
            row[x * 4..x * 4 + 3].copy_from_slice(&rgb);
            row[x * 4 + 3] = alpha;
        }
    });
    color::to_srgb_premul(&mut src);
    over(layer, &src);
}

/// Premultiplied "over" of `src` (same grid) onto the layer.
pub fn over(layer: &mut Layer, src: &[f32]) {
    let w = layer.width;
    par::rows_zip_mut(&mut layer.data, w * 4, src, w * 4, |_, dst, s| {
        for x in 0..w {
            let sa = s[x * 4 + 3];
            let (r, g, b) = (s[x * 4], s[x * 4 + 1], s[x * 4 + 2]);
            if sa <= 0.0 && r == 0.0 && g == 0.0 && b == 0.0 {
                continue;
            }
            let k = 1.0 - sa;
            dst[x * 4] = r + dst[x * 4] * k;
            dst[x * 4 + 1] = g + dst[x * 4 + 1] * k;
            dst[x * 4 + 2] = b + dst[x * 4 + 2] * k;
            dst[x * 4 + 3] = sa + dst[x * 4 + 3] * k;
        }
    });
}
