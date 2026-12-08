//! Woven cloth, shaded thread by thread.
//!
//! Warp threads run down the cloth, weft threads across. At each crossing one is on
//! top: in a plain weave they alternate like a checkerboard, in a twill the warp
//! floats over two and under one, shifting one thread per row, which makes the
//! diagonal ribs of denim. Each thread is a rounded strand: highest where it floats
//! on top, diving at the crossings, with small differences of thickness and tone
//! from thread to thread (and slubs along linen). Aida cloth for cross-stitch is
//! woven in square blocks with open holes at their corners. Felt has no weave, only
//! matted fibers. When threads come closer than a few pixels the weave fades to its
//! average tone instead of aliasing.

use doodla_core::noise::{Noise, NoiseKind};
use doodla_core::rng::{hash2, mix64, unit_f32};
use doodla_core::{Layer, par};

/// Kinds of cloth.
pub const KINDS: [&str; 7] = ["linen", "cotton", "aida", "denim", "canvas", "felt", "silk"];

/// A cloth.
#[derive(Clone, Copy, Debug)]
pub struct Cloth {
    /// Which weave.
    pub kind: Kind,
    /// Warp color (sRGB).
    pub warp: [f32; 3],
    /// Weft color.
    pub weft: [f32; 3],
    /// Distance between threads, document units (for aida: between stitch holes).
    pub pitch: f64,
    /// Light direction (radians, where it comes from).
    pub light: f64,
    /// Seed.
    pub seed: u64,
}

/// Weave structure.
#[derive(Clone, Copy, Debug, PartialEq)]
pub enum Kind {
    /// Over one, under one.
    Plain,
    /// Plain, with uneven threads and slubs.
    Linen,
    /// Warp over two, under one.
    Twill,
    /// Blocks with holes.
    Aida,
    /// Matted fibers.
    Felt,
    /// Fine and lustrous.
    Silk,
}

/// The cloth's kind, default color (warp, weft) and threads per inch.
pub fn preset(name: &str) -> (Kind, [f32; 3], [f32; 3], f64) {
    let h = |s: &str| -> [f32; 3] {
        let v = u32::from_str_radix(&s[1..], 16).unwrap_or(0);
        [((v >> 16) & 255) as f32 / 255.0, ((v >> 8) & 255) as f32 / 255.0, (v & 255) as f32 / 255.0]
    };
    match name {
        "cotton" => (Kind::Plain, h("#efe9dc"), h("#efe9dc"), 70.0),
        "aida" => (Kind::Aida, h("#f3efe4"), h("#f3efe4"), 14.0),
        "denim" => (Kind::Twill, h("#2d4b78"), h("#d9d5c8"), 48.0),
        "canvas" => (Kind::Plain, h("#cdbb98"), h("#cdbb98"), 22.0),
        "felt" => (Kind::Felt, h("#a33a3a"), h("#a33a3a"), 40.0),
        "silk" => (Kind::Silk, h("#c9b8d8"), h("#c9b8d8"), 160.0),
        _ => (Kind::Linen, h("#d8ccb3"), h("#d8ccb3"), 34.0),
    }
}

#[inline]
fn smooth(e0: f32, e1: f32, x: f32) -> f32 {
    let t = ((x - e0) / (e1 - e0)).clamp(0.0, 1.0);
    t * t * (3.0 - 2.0 * t)
}

/// Slowly varying tone: denim wear, fine grain, silk folds, overall unevenness.
pub struct Tone {
    wear: f32,
    grain: f32,
    fold: f32,
    cloud: f32,
    yarn: f32,
    slub: f32,
}

/// The cloth's color at a document point, and its height (0..1) for anything
/// that wants to lie on it. `px` is the pixel size in document units.
pub struct Shader {
    c: Cloth,
    noise: Noise,
    fine: Noise,
    px: f64,
}

impl Shader {
    /// A shader for `c` seen at `px` document units per pixel.
    pub fn new(c: Cloth, px: f64) -> Self {
        Shader { c, noise: Noise::new(mix64(c.seed ^ 0xfab1)), fine: Noise::new(mix64(c.seed ^ 0xf1be)), px }
    }

    /// Height of one thread across its width (`f` from 0 at one edge to 1 at the
    /// other) as it rises over (`up`) or dives under a crossing (`along` 0..1).
    #[inline]
    fn cord(f: f32, along: f32, up: bool, w: f32) -> f32 {
        let a = ((f - 0.5).abs() * 2.0 / w).min(1.0);
        let round = (1.0 - a * a).max(0.0).sqrt();
        let arch = if up { 0.55 + 0.45 * (std::f32::consts::PI * along).sin() } else { 0.35 };
        round * arch
    }

    /// The slowly varying parts of the cloth's tone at `(x, y)` (shared by every
    /// sample within a pixel).
    pub fn tone(&self, x: f64, y: f64) -> Tone {
        let c = &self.c;
        let pitch = if c.kind == Kind::Aida { c.pitch / 4.0 } else { c.pitch };
        let wear = if c.kind == Kind::Twill {
            self.noise.fbm2(NoiseKind::Simplex, x / (pitch * 24.0), y / (pitch * 70.0), 3.0, 0.5)
        } else {
            0.0
        };
        let grain = self.fine.fbm2_px(
            NoiseKind::Simplex,
            x / (pitch * 1.5),
            y / (pitch * 1.5),
            3.0,
            (pitch * 1.5 / self.px).max(1e-6),
            0.6,
        );
        let fold = if c.kind == Kind::Silk {
            self.noise.fbm2(NoiseKind::Simplex, x / (pitch * 220.0), y / (pitch * 600.0), 2.0, 0.35)
        } else {
            0.0
        };
        let cloud =
            1.0 + 0.015 * self.noise.fbm2(NoiseKind::Simplex, x / (pitch * 120.0), y / (pitch * 120.0), 3.0, 0.5);
        // Yarn: groups of threads spun a little thicker or thinner, dyed a little
        // lighter or darker, run as faint streaks along warp and weft; they stay
        // visible long after single threads are finer than the pixels.
        let across = (pitch * 3.0 / self.px).max(1e-6);
        let wa = self.fine.fbm2_px(NoiseKind::Simplex, x / (pitch * 3.0), y / (pitch * 90.0), 3.0, across, 0.55);
        let wb = self.fine.fbm2_px(NoiseKind::Simplex, x / (pitch * 90.0) + 50.0, y / (pitch * 3.0), 3.0, across, 0.55);
        let yarn = 0.5 * (wa + wb);
        // Silk is reeled with slubs: short thick bright dashes along the weft.
        let slub = if c.kind == Kind::Silk {
            let n = self.noise.fbm2_px(
                NoiseKind::Simplex,
                x / (pitch * 70.0),
                y / (pitch * 3.0),
                3.0,
                (pitch * 3.0 / self.px).max(1e-6),
                0.5,
            );
            smooth(0.25, 0.65, n) - 0.5 * smooth(-0.65, -0.3, n)
        } else {
            0.0
        };
        Tone { wear, grain, fold, cloud, yarn, slub }
    }

    /// (sRGB color, height) at `(x, y)`.
    pub fn at(&self, x: f64, y: f64) -> ([f32; 3], f32) {
        self.at_with(x, y, &self.tone(x, y))
    }

    /// (sRGB color, height) at `(x, y)` with the slow tone already worked out.
    pub fn at_with(&self, x: f64, y: f64, t: &Tone) -> ([f32; 3], f32) {
        let c = &self.c;
        let pitch = if c.kind == Kind::Aida { c.pitch / 4.0 } else { c.pitch };
        let ppx = (pitch / self.px) as f32;
        // How much of the weave survives at this density.
        let vis = smooth(1.4, 3.5, ppx);
        let u = x / pitch;
        let v = y / pitch;
        let (i, j) = (u.floor() as i64, v.floor() as i64);
        let (fu, fv) = ((u - i as f64) as f32, (v - j as f64) as f32);
        // Thread-to-thread differences.
        let ti = unit_f32(hash2(c.seed, i, 0x51));
        let tj = unit_f32(hash2(c.seed, j, 0x77));
        let lumpy = matches!(c.kind, Kind::Linen);
        let slub_w = if lumpy { 1.0 + 0.35 * self.noise.simplex2(i as f64 * 7.3, v * 0.35).max(0.0) } else { 1.0 };
        let slub_f =
            if lumpy { 1.0 + 0.35 * self.noise.simplex2(u * 0.35, j as f64 * 7.3 + 100.0).max(0.0) } else { 1.0 };
        let ww = (0.78 + 0.16 * ti) * slub_w;
        // In a twill the weft is finer and mostly hidden under the floating warp.
        let wf = (0.78 + 0.16 * tj) * slub_f * if c.kind == Kind::Twill { 0.7 } else { 1.0 };
        let warp_up = match c.kind {
            Kind::Twill => (i - j).rem_euclid(3) != 0,
            _ => (i + j).rem_euclid(2) == 0,
        };
        if c.kind == Kind::Felt {
            let n = self.noise.fbm2_px(
                NoiseKind::Simplex,
                x / (pitch * 3.0),
                y / (pitch * 3.0),
                5.0,
                (pitch * 3.0 / self.px).max(1e-6),
                0.6,
            );
            let fib = self.fine.fbm2_px(
                NoiseKind::Simplex,
                x / (pitch * 0.4),
                y / (pitch * 0.4),
                3.0,
                (pitch * 0.4 / self.px).max(1e-6),
                0.7,
            );
            let k = 0.92 + 0.08 * n + 0.07 * fib;
            return (c.warp.map(|v| (v * k).clamp(0.0, 1.0)), 0.5 + 0.2 * n);
        }
        let hw = Self::cord(fu, fv, warp_up, ww);
        let hf = Self::cord(fv, fu, !warp_up, wf);
        let (h, top_warp) = if hw >= hf { (hw, true) } else { (hf, false) };
        // Slope of the top thread for light: across it, and along its arch.
        let gap = (1.0 - (hw.max(hf) * 1.8).min(1.0)) * 0.6;
        let (sl, ca) = c.light.sin_cos();
        let (gx, gy) = if top_warp {
            let across = (0.5 - fu) * 2.0;
            let along = if warp_up { (0.5 - fv) * 1.2 } else { 0.0 };
            (across, along)
        } else {
            let across = (0.5 - fv) * 2.0;
            let along = if !warp_up { (0.5 - fu) * 1.2 } else { 0.0 };
            (along, across)
        };
        let lit = 0.82 + 0.28 * (gx * ca as f32 + gy * sl as f32) * h.min(1.0);
        let base = if top_warp { c.warp } else { c.weft };
        let tone = if top_warp { 0.94 + 0.12 * ti } else { 0.94 + 0.12 * tj };
        // Denim's indigo fades unevenly along each warp thread.
        let fade = if c.kind == Kind::Twill && top_warp {
            1.0 + 0.18 * self.noise.simplex2(i as f64 * 3.1, v * 0.15)
        } else {
            1.0
        };
        let mut k = lit * tone * fade * (1.0 - gap);
        if c.kind == Kind::Silk {
            k *= 1.0 + 0.25 * (1.0 - (gx * ca as f32 + gy * sl as f32).abs()) * h;
        }
        // Where the weave is finer than the pixels: its average tone.
        let mut col = [0.0f32; 3];
        let flat_k = 0.88;
        let m = if c.kind == Kind::Twill {
            [
                c.warp[0] * 0.66 + c.weft[0] * 0.34,
                c.warp[1] * 0.66 + c.weft[1] * 0.34,
                c.warp[2] * 0.66 + c.weft[2] * 0.34,
            ]
        } else {
            [(c.warp[0] + c.weft[0]) * 0.5, (c.warp[1] + c.weft[1]) * 0.5, (c.warp[2] + c.weft[2]) * 0.5]
        };
        // What still shows when single threads are finer than the pixels: the
        // diagonal ribs of a twill (three threads apart), and a fine grain.
        let mut far = flat_k;
        if c.kind == Kind::Twill {
            let rib = ((u - v) * std::f64::consts::TAU / 3.0).sin() as f32;
            far *= 1.0 + 0.07 * rib * smooth(0.5, 1.2, ppx);
            // Indigo worn paler along some warp threads and in patches.
            far *= 1.0 + 0.1 * t.wear;
        }
        far *= 1.0 + 0.05 * t.grain;
        for q in 0..3 {
            let woven = base[q] * k;
            col[q] = woven * vis + m[q] * far * (1.0 - vis);
        }
        if c.kind == Kind::Silk {
            // Lustre: broad soft folds of light across the cloth.
            let fold = t.fold;
            let sheen = smooth(-0.1, 0.7, fold) * 0.2;
            for v in col.iter_mut() {
                *v = (*v + (1.0 - *v) * sheen) * (1.0 - 0.07 * smooth(0.0, -0.7, fold));
            }
        }
        // Aida: open holes at the corners of each block of four threads.
        if c.kind == Kind::Aida {
            let bu = (x / c.pitch).rem_euclid(1.0) as f32;
            let bv = (y / c.pitch).rem_euclid(1.0) as f32;
            let du = bu.min(1.0 - bu);
            let dv = bv.min(1.0 - bv);
            let hole = smooth(0.13, 0.05, du.max(dv)) * smooth(0.16, 0.04, du.min(dv));
            let bvis = smooth(1.5, 4.0, (c.pitch / self.px) as f32);
            let block = 1.0 + 0.05 * smooth(0.5, 0.2, (du - 0.25).abs() + (dv - 0.25).abs());
            for q in 0..3 {
                col[q] *= (1.0 - 0.55 * hole * bvis) * block;
            }
        }
        // A little unevenness over the whole cloth, and the yarn streaks.
        let yarn_amp = match c.kind {
            Kind::Plain | Kind::Linen => 0.06,
            Kind::Silk => 0.05,
            Kind::Aida => 0.03,
            Kind::Twill => 0.04,
            Kind::Felt => 0.0,
        };
        let cloud = t.cloud * (1.0 + yarn_amp * t.yarn) * (1.0 + 0.16 * t.slub);
        (col.map(|v| (v * cloud).clamp(0.0, 1.0)), h * vis + 0.4 * (1.0 - vis))
    }
}

/// Paints the cloth over the layer (covering it).
pub fn paint(layer: &mut Layer, c: Cloth) {
    let sh = Shader::new(c, 1.0 / layer.density);
    let (w, ext) = (layer.width, layer.extent());
    let d = 1.0 / layer.density;
    // Supersample threads near the pixel size.
    let ppx = (c.pitch / if c.kind == Kind::Aida { 4.0 } else { 1.0 }) / d;
    let ss = if ppx > 1.2 && ppx < 6.0 { 2 } else { 1 };
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let mut acc = [0.0f32; 3];
            let tone = sh.tone(ext.x + (x as f64 + 0.5) * d, ext.y + (y as f64 + 0.5) * d);
            for sy in 0..ss {
                for sx in 0..ss {
                    let qx = ext.x + (x as f64 + (sx as f64 + 0.5) / ss as f64) * d;
                    let qy = ext.y + (y as f64 + (sy as f64 + 0.5) / ss as f64) * d;
                    let (col, _) = sh.at_with(qx, qy, &tone);
                    for q in 0..3 {
                        acc[q] += col[q];
                    }
                }
            }
            let n = (ss * ss) as f32;
            row[x * 4] = acc[0] / n;
            row[x * 4 + 1] = acc[1] / n;
            row[x * 4 + 2] = acc[2] / n;
            row[x * 4 + 3] = 1.0;
        }
    });
}
