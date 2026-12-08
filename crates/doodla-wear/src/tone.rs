//! Fading: inks lose density, each dye at its own rate, while the paper yellows.
//!
//! Color is treated as layers of dye over white: each channel's optical density is
//! `-ln(value)`. The part all three channels share (a neutral black) is the most
//! lightfast; the rest fades at a rate per dye: the magenta that holds back green
//! goes first, then the cyan holding back red, and the yellow holding back blue
//! lasts longest. So faded color drifts toward washed-out yellows and greens, blacks
//! go a little brown and gray, and white paper takes the paper color.

use doodla_core::{Layer, par};

/// How quickly each dye fades.
#[derive(Clone, Copy, Debug)]
pub struct Dyes {
    /// Per channel (red, green, blue) rate of the colored part.
    pub chroma: [f32; 3],
    /// Rate of the neutral part.
    pub neutral: f32,
    /// How far white paper goes toward the paper color.
    pub yellowing: f32,
}

/// Indoor light over years: gentle, the neutral nearly fast.
pub const INDOOR: Dyes = Dyes { chroma: [0.70, 0.90, 0.45], neutral: 0.22, yellowing: 1.0 };
/// Direct sun: everything bleaches hard.
pub const SUN: Dyes = Dyes { chroma: [0.92, 1.0, 0.65], neutral: 0.45, yellowing: 1.0 };

/// Fades every pixel by `s` (0..1 per pixel) toward the paper color.
pub fn fade(layer: &mut Layer, s: &[f32], dyes: Dyes, paper: [f32; 3], yellowing: f32) {
    let w = layer.width;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let k = s[y * w + x].clamp(0.0, 1.5);
            if k <= 0.0 {
                continue;
            }
            let px = &mut row[x * 4..x * 4 + 4];
            let a = px[3];
            if a <= 0.0 {
                continue;
            }
            let mut d = [0.0f32; 3];
            for c in 0..3 {
                d[c] = -(px[c] / a).clamp(1e-4, 1.0).ln();
            }
            let n = d[0].min(d[1]).min(d[2]);
            let keep_n = (1.0 - k * dyes.neutral).max(0.0);
            let yk = (k * yellowing * dyes.yellowing).min(1.0);
            for c in 0..3 {
                let chroma = (d[c] - n) * (1.0 - k * dyes.chroma[c]).max(0.0);
                let v = (-(chroma + n * keep_n)).exp();
                // Paper (and the light ink on it) takes the paper's color.
                let v = v * (1.0 + (paper[c] - 1.0) * yk);
                px[c] = v.clamp(0.0, 1.0) * a;
            }
        }
    });
}
