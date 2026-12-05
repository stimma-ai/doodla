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
    /// Whether the colors above are linear and the result is encoded to sRGB (true),
    /// or the math runs directly on encoded values (false).
    pub linear: bool,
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

/// A color in the space the light math runs in: linear, or as encoded when `linear`
/// is off.
pub fn working(c: Color, linear_light: bool) -> [f32; 3] {
    if linear_light { linear(c) } else { [c.r, c.g, c.b] }
}

/// Encodes a working-space value for the layer (identity when the math is not linear).
#[inline]
pub fn encode(v: f32, linear_light: bool) -> f32 {
    if linear_light { color::linear_to_srgb_fast(v) } else { v }
}

/// Coverage of an optical depth: `1 - exp(-od)`, exact for thin media so faint
/// light always comes with the coverage that carries it.
#[inline]
pub fn coverage(od: f32) -> f32 {
    -(-od).exp_m1()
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
        let j0 = j.saturating_sub(1);
        let j1 = (j + 1).min(h - 1);
        for (i, o) in row.iter_mut().enumerate() {
            let i0 = i.saturating_sub(1);
            let i1 = (i + 1).min(w - 1);
            // Only pixels near nonzero density ever read this cell via bilinear lookup.
            let mut has = false;
            'chk: for jj in j0..=j1 {
                let r = &g[jj * w..];
                for ii in i0..=i1 {
                    if r[ii] > 1e-7 {
                        has = true;
                        break 'chk;
                    }
                }
            }
            if !has {
                continue;
            }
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
    // Lighting grid: keep high enough resolution for crisp self-shadowing and dome normals.
    let f = ((lit.depth * d / 32.0).round() as usize).clamp(1, 4);
    let (g, gw, gh) = downsample(dens, w, h, f);
    let cell_doc = f as f32 / d;
    // Self-shadowing: optical depth from each point toward the key light. The light
    // is partly in front, so a ray toward it leaves through the front of the volume
    // after crossing about `depth / tan(elevation)` of the image plane.
    let fz = lit.light_front.clamp(0.0, 0.95);
    let (sin_e, cos_e) = (fz, (1.0 - fz * fz).sqrt());
    let has_shadow = lit.shadow > 0.0;
    let tau = if has_shadow {
        let steps = 28usize;
        let reach = lit.shadow_len.min(lit.depth * cos_e / sin_e.max(0.12));
        let step_doc = reach / steps as f32;
        let dir = [lit.light_dir[0] * step_doc / cell_doc, lit.light_dir[1] * step_doc / cell_doc];
        // A ray through column density D over a smoke volume `depth` deep meets
        // D / depth of optical depth per unit of path.
        march(&g, gw, gh, dir, steps, lit.shadow * lit.opacity * step_doc / (cos_e * lit.depth.max(1e-6)))
    } else {
        Vec::new()
    };
    // Rounded body: treat the smoke's apparent thickness as a height (whole lobes and
    // the puffs on them) and light it.
    let base: Vec<f32> = g.iter().map(|&v| (1.0 + lit.opacity * v).ln()).collect();
    let blurred = |sigma_doc: f32| {
        let mut fld =
            doodla_core::Field::from_data(gw, gh, doodla_core::Rect::new(0.0, 0.0, gw as f64, gh as f64), base.clone());
        let s = (sigma_doc / cell_doc).clamp(0.6, 24.0);
        doodla_core::blur::gaussian_field(&mut fld, s, s, doodla_core::blur::Edge::Extend);
        fld.data
    };
    let (fine, broad) = (blurred(lit.depth * 0.08), blurred(lit.depth * 0.42));
    let thick: Vec<f32> = fine.iter().zip(&broad).map(|(a, b)| 0.50 * a + 0.50 * b).collect();
    let relief = lit.depth * 0.52 / cell_doc;
    // Pack `[bdx, bdy, vis, broad_h]` per coarse cell so per-pixel shading only does one lookup.
    let mut light_grid = vec![[0f32; 4]; gw * gh];
    par::rows_mut(&mut light_grid, gw, |j, row| {
        for (i, o) in row.iter_mut().enumerate() {
            let at = |ii: usize, jj: usize| thick[jj * gw + ii];
            let dx = (at((i + 1).min(gw - 1), j) - at(i.saturating_sub(1), j)) * 0.5 * relief;
            let dy = (at(i, (j + 1).min(gh - 1)) - at(i, j.saturating_sub(1))) * 0.5 * relief;
            let vis = if has_shadow {
                let t = tau[j * gw + i];
                // Two-lobe transmittance: crisp single scattering plus softer multiple scattering.
                0.72 * (-t).exp() + 0.28 * (-t * 0.24).exp()
            } else {
                1.0
            };
            *o = [dx, dy, vis, broad[j * gw + i]];
        }
    });

    let l3 = [lit.light_dir[0] * cos_e, lit.light_dir[1] * cos_e, sin_e.max(0.05)];
    let back = lit.back;
    let inv_f = 1.0 / f as f32;
    let inv_d = 1.0 / d;
    let org_x = layer.origin.0 as f32;
    let org_y = layer.origin.1 as f32;
    let back_albedo = [lit.albedo[0].max(0.2), lit.albedo[1].max(0.2), lit.albedo[2].max(0.2)];

    // Scale-invariant micro-relief finite-difference radius (roughly 2-3% of smoke depth).
    let r_px = ((lit.depth * 0.03 * d).round() as usize).clamp(1, 4);
    let micro_scale = lit.depth * 0.11 * d / (2.0 * r_px as f32);
    // Dial sculpting with shadow strength so cirrus/flat haze stays silky while billows sculpt sharply.
    let sculpt = (lit.shadow / 0.6).clamp(0.16, 1.0);
    let ao_strength = (lit.shadow * 0.16).clamp(0.0, 0.26);
    let rim_strength = 0.20 + 0.12 * sculpt;

    let sample_grid4 = |gx: f32, gy: f32| -> [f32; 4] {
        let sx = (gx - 0.5).clamp(0.0, (gw - 1) as f32);
        let sy = (gy - 0.5).clamp(0.0, (gh - 1) as f32);
        let (i, j) = (sx as usize, sy as usize);
        let (i1, j1) = ((i + 1).min(gw - 1), (j + 1).min(gh - 1));
        let (fx, fy) = (sx - i as f32, sy - j as f32);
        let c00 = light_grid[j * gw + i];
        let c10 = light_grid[j * gw + i1];
        let c01 = light_grid[j1 * gw + i];
        let c11 = light_grid[j1 * gw + i1];
        let mut out = [0.0; 4];
        for k in 0..4 {
            let a = c00[k] + (c10[k] - c00[k]) * fx;
            let b = c01[k] + (c11[k] - c01[k]) * fx;
            out[k] = a + (b - a) * fy;
        }
        out
    };

    par::rows_mut(&mut layer.data, w * 4, |y, dst| {
        let drow = &dens[y * w..(y + 1) * w];
        let ym = y.saturating_sub(r_px);
        let yp = (y + r_px).min(h - 1);
        let row_m = &dens[ym * w..(ym + 1) * w];
        let row_p = &dens[yp * w..(yp + 1) * w];
        let gy = (y as f32 + 0.5) * inv_f;
        let docy = org_y + (y as f32 + 0.5) * inv_d;
        for (x, &dv) in drow.iter().enumerate() {
            if dv <= 1e-6 {
                continue;
            }
            let gx = (x as f32 + 0.5) * inv_f;
            let od = lit.opacity * dv;
            let alpha = coverage(od);
            if alpha <= 0.0 {
                continue;
            }
            let [bdx, bdy, vis, broad_h] = sample_grid4(gx, gy);

            // Full-resolution micro-relief normal from local log-thickness slope,
            // smoothly saturated so steep outer rims never turn into dark contour outlines.
            let xm = x.saturating_sub(r_px);
            let xp = (x + r_px).min(w - 1);
            let h_xm = (1.0 + lit.opacity * drow[xm]).ln();
            let h_xp = (1.0 + lit.opacity * drow[xp]).ln();
            let h_ym = (1.0 + lit.opacity * row_m[x]).ln();
            let h_yp = (1.0 + lit.opacity * row_p[x]).ln();
            let od_w = ((od - 0.12) / (od + 0.55)).clamp(0.0, 1.0) * sculpt;
            let rdx = (h_xp - h_xm) * micro_scale * od_w;
            let rdy = (h_yp - h_ym) * micro_scale * od_w;
            let mdx = rdx / (1.0 + 0.55 * rdx.abs());
            let mdy = rdy / (1.0 + 0.55 * rdy.abs());

            let dx = bdx * 0.78 + mdx * 0.36;
            let dy = bdy * 0.78 + mdy * 0.36;
            let nl = (dx * dx + dy * dy + 1.0).sqrt();
            let ndl = (-dx * l3[0] - dy * l3[1] + l3[2]) / nl;
            // Wrapped diffuse: smoke scatters internally so the shadow side stays soft.
            let lam = ((ndl + 0.40) / 1.40).max(0.0);

            // Interior cavity ambient occlusion: only darken deep valleys inside thick billows,
            // never outer rims or translucent wisps.
            let h_here = (1.0 + od).ln();
            let thick_mask = ((od - 0.75) / 1.45).clamp(0.0, 1.0);
            let crevice = (broad_h - h_here).max(0.0) * thick_mask * thick_mask;
            let cavity_ao = (1.0 - ao_strength * crevice).clamp(0.68, 1.0);

            // Volumetric edge/silver-lining scatter: thin-to-medium wisps and backlit billow rims
            // glow gently where single scattering dominates.
            let thin_rim = (od * (-0.8 * od).exp() * 2.18).clamp(0.0, 1.0);
            let rim = rim_strength * thin_rim * vis * (0.35 + 0.65 * lam);
            let vs = vis * lam * cavity_ao + rim;

            let mut sr = lit.albedo[0] * (lit.ambient[0] * cavity_ao + lit.key[0] * vs);
            let mut sg = lit.albedo[1] * (lit.ambient[1] * cavity_ao + lit.key[1] * vs);
            let mut sb = lit.albedo[2] * (lit.ambient[2] * cavity_ao + lit.key[2] * vs);
            if let Some(b) = back {
                let docx = org_x + (x as f32 + 0.5) * inv_d;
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
                let k_back = phase * through / alpha;
                sr += b.color[0] * k_back * back_albedo[0];
                sg += b.color[1] * k_back * back_albedo[1];
                sb += b.color[2] * k_back * back_albedo[2];
            }
            let (sr, sg, sb) = if back.is_none() {
                (sr.clamp(0.0, 1.0), sg.clamp(0.0, 1.0), sb.clamp(0.0, 1.0))
            } else {
                (sr.max(0.0), sg.max(0.0), sb.max(0.0))
            };
            let pr = encode(sr, lit.linear) * alpha;
            let pg = encode(sg, lit.linear) * alpha;
            let pb = encode(sb, lit.linear) * alpha;
            let o = x * 4;
            let k = 1.0 - alpha;
            dst[o] = pr + dst[o] * k;
            dst[o + 1] = pg + dst[o + 1] * k;
            dst[o + 2] = pb + dst[o + 2] * k;
            dst[o + 3] = alpha + dst[o + 3] * k;
        }
    });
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
