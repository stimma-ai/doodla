//! The optics every glass op shares.
//!
//! A sheet of glass lies over a layer. Its top surface is a height field; its bottom
//! is flat. A ray from the viewer (straight down) refracts at the top surface by
//! Snell's law and travels `thickness` down to the layer, landing to one side of
//! where it entered: that offset is the whole distortion. Each color channel has its
//! own index of refraction (dispersion), so steep slopes split into color fringes.
//!
//! On top of that: scattering from a rough or frosted face (a blur of what is
//! beneath, and a milky haze), absorption by tinted glass (deeper where the path
//! through the glass is longer), Fresnel reflection of a procedural environment
//! (the highlights), rays that cannot leave the glass at steep slopes (the dark
//! rims of drops and reeds), and caustics: the same surface focuses the light that
//! falls through it onto the layer beneath.
//!
//! Everything here works in pixels on the layer's grid, in linear light.

use doodla_core::blur::{self, Edge};
use doodla_core::{Layer, color, par};
use doodla_relief::surface::Environment;

/// How the glass bends, scatters, tints and reflects light. Lengths are in pixels.
#[derive(Clone, Copy, Debug)]
pub struct Optics {
    /// Distance from the glass surface down to the layer: how far a bent ray travels
    /// before it lands, so how strongly slopes distort.
    pub thickness: f32,
    /// Index of refraction for green light (1.5 for window glass, 1.33 for water).
    pub ior: f32,
    /// Difference of the index of refraction between blue and red light.
    pub dispersion: f32,
    /// Standard deviation of the scattering blur of a frosted face.
    pub frost: f32,
    /// Milky light scattered by a frosted face, 0..1.
    pub haze: f32,
    /// Color of that scattered light (linear).
    pub haze_color: [f32; 3],
    /// Linear transmittance looking straight through; longer paths absorb more.
    pub tint: [f32; 3],
    /// Multiplier of the Fresnel reflection of the environment (1 is physical).
    pub reflection: f32,
    /// What the glass reflects.
    pub env: Environment,
    /// Blur of reflections, 0 mirror to 1 matte.
    pub roughness: f32,
    /// How dark the glass gets where rays cannot leave it (steep slopes), 0..1.
    pub edges: f32,
    /// Strength of the caustics cast onto the layer beneath, 0..1.
    pub caustics: f32,
    /// Distance from the surface to where the caustic light lands.
    pub caustic_distance: f32,
    /// Direction the light comes from in the canvas plane, radians (0 from the right).
    pub light_angle: f32,
    /// Height of the light above the horizon, radians.
    pub light_elevation: f32,
    /// Strength of the key light's highlight on the surface (sun glints on water,
    /// a soft sheen on a glass object), 0 for none.
    pub glints: f32,
    /// Tightness of that highlight: thousands for pinpoint glints, around a hundred
    /// for a soft sheen.
    pub glint_power: f32,
    /// Whether the surface reflects part of the light away (false for hot air,
    /// which bends light without a surface).
    pub fresnel: bool,
}

impl Default for Optics {
    fn default() -> Self {
        Self {
            thickness: 20.0,
            ior: 1.5,
            dispersion: 0.0,
            frost: 0.0,
            haze: 0.0,
            haze_color: [0.8, 0.8, 0.8],
            tint: [1.0; 3],
            reflection: 1.0,
            env: doodla_relief::surface::WINDOW,
            roughness: 0.05,
            edges: 0.6,
            caustics: 0.0,
            caustic_distance: 20.0,
            light_angle: -2.356,
            light_elevation: 1.0,
            glints: 0.0,
            glint_power: 4000.0,
            fresnel: true,
        }
    }
}

/// The glass over one layer: heights and optional per-pixel maps, all on the layer's
/// grid (row-major, one value per pixel).
#[derive(Clone, Copy, Default)]
pub struct Pane<'a> {
    /// Surface heights in pixels.
    pub height: &'a [f32],
    /// Where there is glass, 0..1; `None` means everywhere.
    pub cover: Option<&'a [f32]>,
    /// Per-pixel share of [`Optics::frost`], 0..1; `None` means all of it everywhere.
    pub frost: Option<&'a [f32]>,
    /// Per-pixel share of [`Optics::haze`], 0..1; `None` means all of it everywhere.
    pub haze: Option<&'a [f32]>,
}

/// Brightness of the environment's lights seen in glass, relative to the room. A
/// four percent reflection of a soft box still reads near white.
const LIGHT_GAIN: f32 = 3.0;

/// Soft shoulder for light above 0.8, so hot highlights roll off toward white
/// instead of clipping.
#[inline]
fn shoulder(c: f32) -> f32 {
    if c <= 0.8 { c } else { 0.8 + 0.2 * (1.0 - (-(c - 0.8) / 0.2).exp()) }
}

#[inline]
pub(crate) fn smoothstep(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Reflects a coordinate back into `0..=n-1` (mirror edges), so rays that land off
/// the canvas see a plausible continuation instead of a smeared edge.
#[inline]
fn mirror(v: f32, n: usize) -> f32 {
    let m = (n - 1) as f32;
    if (0.0..=m).contains(&v) {
        return v;
    }
    if m <= 0.0 {
        return 0.0;
    }
    let p = 2.0 * m;
    let mut r = v.rem_euclid(p);
    if r > m {
        r = p - r;
    }
    r
}

/// The four pixels and weights of a bilinear sample, read channel by channel.
pub(crate) struct Taps {
    idx: [usize; 4],
    wt: [f32; 4],
}

impl Taps {
    /// Taps at continuous pixel-center coordinates (mirrored at the edges).
    #[inline]
    pub(crate) fn new(w: usize, h: usize, x: f32, y: f32) -> Self {
        let fx = mirror(x, w);
        let fy = mirror(y, h);
        let x0 = fx as usize;
        let y0 = fy as usize;
        let x1 = (x0 + 1).min(w - 1);
        let y1 = (y0 + 1).min(h - 1);
        let tx = fx - x0 as f32;
        let ty = fy - y0 as f32;
        Self {
            idx: [(y0 * w + x0) * 4, (y0 * w + x1) * 4, (y1 * w + x0) * 4, (y1 * w + x1) * 4],
            wt: [(1.0 - tx) * (1.0 - ty), tx * (1.0 - ty), (1.0 - tx) * ty, tx * ty],
        }
    }

    /// Channel `ch` of interleaved RGBA `buf`.
    #[inline]
    pub(crate) fn read(&self, buf: &[f32], ch: usize) -> f32 {
        buf[self.idx[0] + ch] * self.wt[0]
            + buf[self.idx[1] + ch] * self.wt[1]
            + buf[self.idx[2] + ch] * self.wt[2]
            + buf[self.idx[3] + ch] * self.wt[3]
    }
}

/// Bilinear sample of a scalar grid with clamped edges.
#[inline]
fn sample1(buf: &[f32], w: usize, h: usize, x: f32, y: f32) -> f32 {
    let fx = x.clamp(0.0, (w - 1) as f32);
    let fy = y.clamp(0.0, (h - 1) as f32);
    let x0 = fx as usize;
    let y0 = fy as usize;
    let x1 = (x0 + 1).min(w - 1);
    let y1 = (y0 + 1).min(h - 1);
    let tx = fx - x0 as f32;
    let ty = fy - y0 as f32;
    let top = buf[y0 * w + x0] + (buf[y0 * w + x1] - buf[y0 * w + x0]) * tx;
    let bot = buf[y1 * w + x0] + (buf[y1 * w + x1] - buf[y1 * w + x0]) * tx;
    top + (bot - top) * ty
}

/// Softens a scalar grid with a 1-2-1 kernel across and down (a Gaussian of about
/// 0.7 pixels): just enough that steep steps in a height field antialias.
pub fn soften3(data: &mut [f32], w: usize, h: usize) {
    if w < 2 || h < 2 {
        return;
    }
    par::rows_mut(data, w, |_, row| {
        let mut prev = row[0];
        for x in 0..w {
            let cur = row[x];
            let next = row[(x + 1).min(w - 1)];
            row[x] = 0.25 * prev + 0.5 * cur + 0.25 * next;
            prev = cur;
        }
    });
    let src = data.to_vec();
    par::rows_mut(data, w, |y, row| {
        let up = &src[y.saturating_sub(1) * w..][..w];
        let mid = &src[y * w..][..w];
        let dn = &src[(y + 1).min(h - 1) * w..][..w];
        for x in 0..w {
            row[x] = 0.25 * up[x] + 0.5 * mid[x] + 0.25 * dn[x];
        }
    });
}

/// Height gradients (central differences) of a pixel-unit height field.
pub(crate) fn gradients(height: &[f32], w: usize, h: usize) -> Vec<[f32; 2]> {
    let mut g = vec![[0.0f32; 2]; w * h];
    par::rows_mut(&mut g, w, |y, row| {
        let ym = y.saturating_sub(1);
        let yp = (y + 1).min(h - 1);
        let sy = if yp - ym == 2 { 0.5 } else { 1.0 };
        for (x, o) in row.iter_mut().enumerate() {
            let xm = x.saturating_sub(1);
            let xp = (x + 1).min(w - 1);
            let sx = if xp - xm == 2 { 0.5 } else { 1.0 };
            o[0] = (height[y * w + xp] - height[y * w + xm]) * sx;
            o[1] = (height[yp * w + x] - height[ym * w + x]) * sy;
        }
    });
    g
}

/// Refracts the downward ray `d` into glass with surface normal `n` and relative
/// index `eta` (outside over inside). Returns the refracted direction.
#[inline]
fn refract(d: [f32; 3], n: [f32; 3], eta: f32) -> [f32; 3] {
    let cosi = -(d[0] * n[0] + d[1] * n[1] + d[2] * n[2]);
    let k = (1.0 - eta * eta * (1.0 - cosi * cosi)).max(0.0);
    let s = eta * cosi - k.sqrt();
    [eta * d[0] + s * n[0], eta * d[1] + s * n[1], eta * d[2] + s * n[2]]
}

#[inline]
fn normal(g: [f32; 2]) -> [f32; 3] {
    let inv = 1.0 / (g[0] * g[0] + g[1] * g[1] + 1.0).sqrt();
    [-g[0] * inv, -g[1] * inv, inv]
}

/// The light falling through the surface onto the layer beneath, relative to the
/// light without glass (1): bright where the surface focuses it, dim where it
/// spreads. Computed by sending rays through every pixel (2 x 2 per pixel) and
/// counting where they land.
pub fn caustic_map(grad: &[[f32; 2]], cover: Option<&[f32]>, w: usize, h: usize, o: &Optics) -> Vec<f32> {
    let (sa, ca) = o.light_angle.sin_cos();
    let (se, ce) = o.light_elevation.clamp(0.05, std::f32::consts::FRAC_PI_2).sin_cos();
    // Ray from the light, heading down.
    let d = [-ca * ce, -sa * ce, -se];
    let eta = 1.0 / o.ior.max(1.0001);
    let flat = refract(d, [0.0, 0.0, 1.0], eta);
    let flat_off = [flat[0] / -flat[2], flat[1] / -flat[2]];
    let dist = o.caustic_distance;
    // Landing offsets per pixel, relative to flat glass.
    let mut off = vec![[0.0f32; 2]; w * h];
    par::rows_mut(&mut off, w, |y, row| {
        for (x, v) in row.iter_mut().enumerate() {
            let i = y * w + x;
            let t = refract(d, normal(grad[i]), eta);
            let tz = (-t[2]).max(0.05);
            let c = cover.map_or(1.0, |c| c[i].clamp(0.0, 1.0));
            *v = [(t[0] / tz - flat_off[0]) * dist * c, (t[1] / tz - flat_off[1]) * dist * c];
        }
    });
    let reach = off.iter().fold(0.0f32, |m, v| m.max(v[0].abs()).max(v[1].abs()));
    let margin = (reach.ceil() as usize + 2).min(w.max(h));
    const BAND: usize = 32;
    const SS: usize = 2;
    let ox: Vec<f32> = off.iter().map(|v| v[0]).collect();
    let oy: Vec<f32> = off.iter().map(|v| v[1]).collect();
    let src_h = h + 2 * margin;
    let bands = src_h.div_ceil(BAND);
    // Each band of source rows splats into its own buffer, covering the rows it can
    // reach; the buffers are then summed in a fixed order, so the result does not
    // depend on the thread count.
    let parts: Vec<(usize, usize, Vec<f32>)> = par::map(bands, |b| {
        let sy0 = b * BAND;
        let sy1 = ((b + 1) * BAND).min(src_h);
        // Destination rows this band can reach.
        let lo = (sy0 as isize - 2 * margin as isize - 2).max(0) as usize;
        let hi = ((sy1 + 2) as isize).min(h as isize).max(lo as isize) as usize;
        let rows = hi - lo;
        let mut acc = vec![0.0f32; rows * w];
        if rows == 0 {
            return (lo, hi, acc);
        }
        let step = 1.0 / SS as f32;
        for sy in sy0..sy1 {
            for sub_y in 0..SS {
                let py = sy as f32 - margin as f32 + (sub_y as f32 + 0.5) * step - 0.5;
                for sx in 0..w + 2 * margin {
                    for sub_x in 0..SS {
                        let px = sx as f32 - margin as f32 + (sub_x as f32 + 0.5) * step - 0.5;
                        let lx = px + sample1(&ox, w, h, px, py);
                        let ly = py + sample1(&oy, w, h, px, py);
                        if lx < -1.0 || ly < lo as f32 - 1.0 || lx > w as f32 || ly > hi as f32 {
                            continue;
                        }
                        let x0 = lx.floor();
                        let y0 = ly.floor();
                        let tx = lx - x0;
                        let ty = ly - y0;
                        let (xi, yi) = (x0 as isize, y0 as isize - lo as isize);
                        let mut put = |xx: isize, yy: isize, wt: f32| {
                            if xx >= 0 && (xx as usize) < w && yy >= 0 && (yy as usize) < rows {
                                acc[yy as usize * w + xx as usize] += wt;
                            }
                        };
                        put(xi, yi, (1.0 - tx) * (1.0 - ty));
                        put(xi + 1, yi, tx * (1.0 - ty));
                        put(xi, yi + 1, (1.0 - tx) * ty);
                        put(xi + 1, yi + 1, tx * ty);
                    }
                }
            }
        }
        (lo, hi, acc)
    });
    let mut light = vec![0.0f32; w * h];
    let norm = 1.0 / (SS * SS) as f32;
    par::rows_mut(&mut light, w, |y, row| {
        for (lo, hi, acc) in &parts {
            if y >= *lo && y < *hi {
                let src = &acc[(y - lo) * w..(y - lo + 1) * w];
                row.iter_mut().zip(src).for_each(|(o, s)| *o += s * norm);
            }
        }
    });
    blur::gaussian_planes::<1>(&mut light, w, h, 0.75, 0.75, Edge::Extend);
    light
}

/// Renders the glass over `layer` in place.
pub fn render(layer: &mut Layer, pane: &Pane, o: &Optics) {
    let (w, h) = (layer.width, layer.height);
    if w == 0 || h == 0 {
        return;
    }
    color::to_linear_premul(&mut layer.data);
    let grad = gradients(pane.height, w, h);

    // Caustics change the light on the layer beneath before we look through.
    let lit = (o.caustics > 0.0).then(|| {
        let light = caustic_map(&grad, pane.cover, w, h, o);
        let k = o.caustics;
        let mut src = layer.data.clone();
        par::rows_mut(&mut src, w * 4, |y, row| {
            for x in 0..w {
                // Focused light is compressed so bright lines stay lines, not blown-out patches.
                let l = light[y * w + x];
                let l = if l > 1.0 { 1.0 + (l - 1.0) / (1.0 + 0.3 * (l - 1.0)) } else { l };
                let f = 1.0 + k * (l - 1.0);
                for c in &mut row[x * 4..x * 4 + 3] {
                    *c *= f;
                }
            }
        });
        src
    });
    let src: &[f32] = lit.as_deref().unwrap_or(&layer.data);

    // Frosting: the sharp layer, a light blur and a full blur, mixed per pixel.
    let frost = o.frost.max(0.0);
    let blurred = |s: f32| {
        let mut b = src.to_vec();
        blur::gaussian_planes::<4>(&mut b, w, h, s, s, Edge::Extend);
        b
    };
    let (mid, far) =
        if frost > 0.3 { (pane.frost.map(|_| blurred(frost * 0.35)), Some(blurred(frost))) } else { (None, None) };

    // Where the surface curves so sharply that one pixel looks out over many (drop
    // rims, reed valleys), the view through it is an average: mix toward a blurred
    // copy by how far the view moves from one pixel to the next.
    let bend = o.thickness * (1.0 - 1.0 / o.ior.max(1.0001));
    // Per pixel: [share of the across-blurred view, share of the down-blurred view,
    // how far the reflected view turns]. Reeds spread the view only across them, so
    // the averaging follows the direction the surface curves in.
    let mut spread = vec![[0.0f32; 3]; w * h];
    par::rows_mut(&mut spread, w, |y, row| {
        let (ym, yp) = (y.saturating_sub(1), (y + 1).min(h - 1));
        for (x, o) in row.iter_mut().enumerate() {
            let (xm, xp) = (x.saturating_sub(1), (x + 1).min(w - 1));
            let hxx = 0.5 * (grad[y * w + xp][0] - grad[y * w + xm][0]);
            let hyy = 0.5 * (grad[yp * w + x][1] - grad[ym * w + x][1]);
            let hxy = 0.5 * (grad[y * w + xp][1] - grad[y * w + xm][1]);
            let g = grad[y * w + x];
            let steep = 1.0 + g[0] * g[0] + g[1] * g[1];
            let sx = smoothstep(1.5, 6.0, bend * (hxx * hxx + hxy * hxy).sqrt() * steep);
            let sy = smoothstep(1.5, 6.0, bend * (hyy * hyy + hxy * hxy).sqrt() * steep);
            let curve = (hxx * hxx + hyy * hyy + 2.0 * hxy * hxy).sqrt() * steep;
            *o = [sx * (1.0 - 0.5 * sy), sy * (1.0 - 0.5 * sx), smoothstep(0.2, 0.9, curve)];
        }
    });
    const WIDE: f32 = 2.5;
    let directional = |sx: f32, sy: f32| {
        let mut b = src.to_vec();
        blur::gaussian_planes::<4>(&mut b, w, h, sx, sy, Edge::Extend);
        b
    };
    let use_far = frost >= WIDE;
    let wide_x = (!use_far && spread.iter().any(|s| s[0] > 0.0)).then(|| directional(WIDE, 0.0));
    let wide_y = (!use_far && spread.iter().any(|s| s[1] > 0.0)).then(|| directional(0.0, WIDE));
    let (wide_x, wide_y): (Option<&[f32]>, Option<&[f32]>) =
        if use_far { (far.as_deref(), far.as_deref()) } else { (wide_x.as_deref(), wide_y.as_deref()) };

    let iors = [o.ior - o.dispersion * 0.5, o.ior, o.ior + o.dispersion * 0.5];
    let disperse = o.dispersion.abs() > 1e-4;
    let f0 = if o.fresnel { ((o.ior - 1.0) / (o.ior + 1.0)).powi(2) } else { 0.0 };
    let rot = (o.light_angle + 2.356).sin_cos();
    let (cx, cy) = (w as f32 * 0.5, h as f32 * 0.5);
    let view_d = 1.6 * w.max(h) as f32;
    let (sa, ca) = o.light_angle.sin_cos();
    let (se, ce) = o.light_elevation.sin_cos();
    let sun = [ca * ce, sa * ce, se];
    let tint_log = o.tint.map(|t| t.clamp(1e-4, 1.0).ln());
    let tinted = o.tint.iter().any(|&t| t < 0.999);
    let reflect = o.reflection > 0.0 && o.fresnel;
    let orig = &layer.data;
    let mut out = vec![0.0f32; w * h * 4];
    par::rows_mut(&mut out, w * 4, |y, row| {
        for x in 0..w {
            let i = y * w + x;
            let p = &mut row[x * 4..x * 4 + 4];
            let cov = pane.cover.map_or(1.0, |c| c[i].clamp(0.0, 1.0));
            if cov <= 0.0 {
                p.copy_from_slice(&orig[i * 4..i * 4 + 4]);
                continue;
            }
            let g = grad[i];
            let n = normal(g);
            // Which blurred copies to look at, and how much of each.
            let fs = pane.frost.map_or(1.0, |f| f[i].clamp(0.0, 1.0));
            let (a_buf, b_buf, mix): (&[f32], Option<&[f32]>, f32) = match (&mid, &far) {
                (_, None) => (src, None, 0.0),
                (None, Some(f)) => (f, None, 0.0),
                (Some(m), Some(f)) => {
                    if fs < 0.35 {
                        (src, Some(m), fs / 0.35)
                    } else {
                        (m, Some(f), (fs - 0.35) / 0.65)
                    }
                }
            };
            let [ax, ay, rough] = spread[i];
            let fetch = |t: &Taps, ch: usize| -> f32 {
                let v = t.read(a_buf, ch);
                let mut v = match b_buf {
                    Some(b) => v + (t.read(b, ch) - v) * mix,
                    None => v,
                };
                let base = v;
                if let Some(wb) = wide_x.filter(|_| ax > 0.0) {
                    v += (t.read(wb, ch) - base) * ax;
                }
                if let Some(wb) = wide_y.filter(|_| ay > 0.0) {
                    v += (t.read(wb, ch) - base) * ay;
                }
                v
            };
            let (fx, fy) = (x as f32, y as f32);
            let mut col = [0.0f32; 4];
            let t = refract([0.0, 0.0, -1.0], n, 1.0 / iors[1]);
            let tz = (-t[2]).max(0.02);
            let tg = Taps::new(w, h, fx + o.thickness * t[0] / tz, fy + o.thickness * t[1] / tz);
            let path = 1.0 / tz;
            let exit = exit_share(t, iors[1]);
            col[1] = fetch(&tg, 1);
            col[3] = fetch(&tg, 3);
            if disperse {
                for k in [0, 2] {
                    let tk = refract([0.0, 0.0, -1.0], n, 1.0 / iors[k]);
                    let zk = (-tk[2]).max(0.02);
                    let tp = Taps::new(w, h, fx + o.thickness * tk[0] / zk, fy + o.thickness * tk[1] / zk);
                    col[k] = fetch(&tp, k);
                }
            } else {
                col[0] = fetch(&tg, 0);
                col[2] = fetch(&tg, 2);
            }
            // Fresnel at the top surface, viewer above.
            let (vx, vy, vz) = (cx - fx, cy - fy, view_d);
            let vn = 1.0 / (vx * vx + vy * vy + vz * vz).sqrt();
            let v = [vx * vn, vy * vn, vz * vn];
            let nv = (n[0] * v[0] + n[1] * v[1] + n[2] * v[2]).clamp(1e-3, 1.0);
            let fres = if o.fresnel { f0 + (1.0 - f0) * (1.0 - nv).powi(5) } else { 0.0 };
            // Steep rims look out at the far, dim periphery and bounce light inside:
            // they read dark even where the light could get out.
            let slope = (g[0] * g[0] + g[1] * g[1]).sqrt();
            let exit = exit.min(1.0 - 0.85 * smoothstep(1.1, 3.2, slope));
            let trans = (1.0 - fres) * (1.0 - o.edges * (1.0 - exit));
            let mut absorb = [1.0f32; 3];
            if tinted {
                for k in 0..3 {
                    absorb[k] = (tint_log[k] * path).exp();
                }
            }
            let haze = o.haze * pane.haze.map_or(1.0, |m| m[i].clamp(0.0, 1.0));
            let (room, lights) = if reflect {
                let r = [2.0 * nv * n[0] - v[0], 2.0 * nv * n[1] - v[1], 2.0 * nv * n[2] - v[2]];
                // Reflections in sharply curved places blur too, or rims would sparkle
                // pixel by pixel.
                o.env.radiance_parts(r, (o.roughness + 0.7 * rough).min(1.0), rot)
            } else {
                ([0.0; 3], 0.0)
            };
            let mut glint = 0.0;
            if o.glints > 0.0 {
                // Blinn highlight of the sun, very tight: sparkles on crests.
                let hv = [sun[0] + v[0], sun[1] + v[1], sun[2] + v[2]];
                let hn = 1.0 / (hv[0] * hv[0] + hv[1] * hv[1] + hv[2] * hv[2]).sqrt();
                let nh = ((n[0] * hv[0] + n[1] * hv[1] + n[2] * hv[2]) * hn).max(0.0);
                glint = o.glints * nh.powf(o.glint_power) * 12.0 * (o.glint_power / 4000.0).sqrt() * (1.0 - rough);
            }
            let a = col[3];
            for k in 0..3 {
                let through = col[k] * absorb[k] * trans;
                let scattered = through * (1.0 - haze) + haze * o.haze_color[k] * a.max(0.3);
                let refl = o.reflection * fres * (room[k] + lights * LIGHT_GAIN) + glint;
                p[k] = scattered + refl;
            }
            let refl_a = (o.reflection * fres * lights * LIGHT_GAIN + glint).clamp(0.0, 1.0);
            p[3] = a + (1.0 - a) * refl_a.max(haze * 0.5);
            for k in 0..3 {
                p[k] = shoulder(p[k]);
            }
            if cov < 1.0 {
                let q = &orig[i * 4..i * 4 + 4];
                for k in 0..4 {
                    p[k] = q[k] + (p[k] - q[k]) * cov;
                }
            }
        }
    });
    layer.data = out;
    color::to_srgb_premul(&mut layer.data);
}

/// Share of light that can leave through the flat back of the glass: rays steeper
/// than the critical angle are reflected back inside. Softened so edges antialias.
#[inline]
fn exit_share(t: [f32; 3], ior: f32) -> f32 {
    let s = (t[0] * t[0] + t[1] * t[1]).sqrt();
    let crit = 1.0 / ior.max(1.0001);
    1.0 - smoothstep(crit * 0.72, crit * 1.02, s)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn refraction_bends_toward_the_normal() {
        // A surface tilted to face +x bends a downward ray toward -x.
        let n = normal([-0.0, 0.0]);
        let t = refract([0.0, 0.0, -1.0], n, 1.0 / 1.5);
        assert!(t[0].abs() < 1e-6 && (t[2] + 1.0).abs() < 1e-6);
        let n = normal([-0.5, 0.0]);
        let t = refract([0.0, 0.0, -1.0], n, 1.0 / 1.5);
        assert!(t[0] < 0.0, "{t:?}");
    }

    #[test]
    fn flat_glass_leaves_the_layer_alone() {
        let mut l = Layer::new(16, 16, 1.0);
        for (i, v) in l.data.iter_mut().enumerate() {
            *v = if i % 4 == 3 { 1.0 } else { ((i / 4) % 7) as f32 / 7.0 };
        }
        let orig = l.clone();
        let hgt = vec![0.0; 256];
        let o = Optics { reflection: 0.0, ..Default::default() };
        render(&mut l, &Pane { height: &hgt, ..Default::default() }, &o);
        // Only the Fresnel loss (4 %) remains.
        for (a, b) in l.data.iter().zip(&orig.data) {
            assert!((a - b).abs() < 0.05, "{a} {b}");
        }
    }

    #[test]
    fn caustics_conserve_light() {
        let (w, h) = (64, 64);
        let mut hgt = vec![0.0f32; w * h];
        for y in 0..h {
            for x in 0..w {
                hgt[y * w + x] = 3.0 * ((x as f32) * 0.3).sin() * ((y as f32) * 0.25).cos();
            }
        }
        let g = gradients(&hgt, w, h);
        let o = Optics { caustic_distance: 10.0, light_elevation: 1.5, ..Default::default() };
        let m = caustic_map(&g, None, w, h, &o);
        let mean = m.iter().sum::<f32>() / m.len() as f32;
        let max = m.iter().fold(0.0f32, |a, &b| a.max(b));
        assert!((mean - 1.0).abs() < 0.1, "{mean}");
        assert!(max > 1.5, "{max}");
    }
}
