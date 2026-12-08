//! The marks wear leaves: scuffed patches, scratches, ring stains and blots, and
//! foxing spots. Each is a [`Mark`] laid down by [`crate::common::accumulate`].

use crate::common::{Fbm, Mark, smoothstep};

/// A rubbed patch: an elongated ellipse of fine parallel streaks, ragged at the rim.
pub struct Scuff {
    /// Center.
    pub c: (f64, f64),
    /// Half length along the rub and half width across it.
    pub a: f64,
    /// Half width.
    pub b: f64,
    /// Direction of the rub.
    pub cos: f64,
    /// Direction of the rub.
    pub sin: f64,
    /// Strength 0..1.
    pub k: f32,
    /// Fine streaks along the rub.
    pub streaks: Fbm,
    /// The ragged rim.
    pub rim: Fbm,
    /// A dark rubber scuff (a smear that starts hard and trails off) rather than
    /// rubbed-off ink.
    pub dark: bool,
}

impl Mark for Scuff {
    fn bounds(&self) -> [f64; 4] {
        let ex = ((self.a * self.cos).powi(2) + (self.b * self.sin).powi(2)).sqrt() * 1.3;
        let ey = ((self.a * self.sin).powi(2) + (self.b * self.cos).powi(2)).sqrt() * 1.3;
        [self.c.0 - ex, self.c.1 - ey, self.c.0 + ex, self.c.1 + ey]
    }

    #[inline]
    fn add(&self, x: f64, y: f64, acc: &mut f32) {
        let (dx, dy) = (x - self.c.0, y - self.c.1);
        let u = (dx * self.cos + dy * self.sin) / self.a;
        let v = (-dx * self.sin + dy * self.cos) / self.b;
        let r2 = u * u + v * v;
        if r2 >= 1.7 {
            return;
        }
        let r = r2.sqrt() as f32 + (self.rim.at(x, y) - 0.5) * 0.9;
        let env = smoothstep(1.0, 0.2, r);
        if env <= 0.0 {
            return;
        }
        if self.dark {
            // Rubber smears: dense where it first struck, trailing off along the
            // rub in fine parallel streaks.
            let ramp = (1.0 - (u as f32 + 1.0) * 0.5).clamp(0.0, 1.0).powf(0.6);
            let s = self.streaks.streak(x, y, self.cos, self.sin, 60.0);
            let streak = smoothstep(0.35, 0.7, s);
            *acc += self.k * env * ramp * (0.3 + 0.7 * streak);
            return;
        }
        // Worn ink goes in a mottle (the paper's high spots first), crossed by fine
        // scratches along the rub.
        let m = self.rim.at(x * 3.1 + 17.0, y * 3.1 - 5.0);
        let mottle = smoothstep(0.62 - 0.35 * env, 0.75 - 0.2 * env, m);
        let s = self.streaks.streak(x, y, self.cos, self.sin, 40.0);
        let streak = smoothstep(0.55, 0.75, s);
        *acc += self.k * env * (0.15 + 0.6 * mottle + 0.4 * streak);
    }
}

/// A scratch: a thin, slightly curved line that skips in places.
pub struct Scratch {
    /// Points along the scratch.
    pub pts: Vec<(f64, f64)>,
    /// Width at the middle (it tapers to the ends).
    pub width: f64,
    /// Document units per pixel.
    pub px: f64,
    /// Strength.
    pub k: f32,
    /// Where it skips.
    pub skip: Fbm,
}

impl Mark for Scratch {
    fn bounds(&self) -> [f64; 4] {
        let m = self.width.max(self.px) * 2.0;
        let mut b = [f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY];
        for p in &self.pts {
            b[0] = b[0].min(p.0 - m);
            b[1] = b[1].min(p.1 - m);
            b[2] = b[2].max(p.0 + m);
            b[3] = b[3].max(p.1 + m);
        }
        b
    }

    #[inline]
    fn add(&self, x: f64, y: f64, acc: &mut f32) {
        let n = self.pts.len();
        let mut best = (f64::INFINITY, 0.0);
        for i in 0..n - 1 {
            let (a, b) = (self.pts[i], self.pts[i + 1]);
            let (ex, ey) = (b.0 - a.0, b.1 - a.1);
            let l2 = (ex * ex + ey * ey).max(1e-18);
            let t = (((x - a.0) * ex + (y - a.1) * ey) / l2).clamp(0.0, 1.0);
            let (qx, qy) = (a.0 + ex * t - x, a.1 + ey * t - y);
            let d2 = qx * qx + qy * qy;
            if d2 < best.0 {
                best = (d2, (i as f64 + t) / (n - 1) as f64);
            }
        }
        let t = best.1;
        let taper = (4.0 * t * (1.0 - t)).sqrt();
        let w = self.width * taper;
        // Band-limit: below a pixel the line keeps its ink but spreads to a pixel.
        let ww = w.max(self.px);
        let cov = ((ww * 0.5 - best.0.sqrt()) / self.px + 0.5).clamp(0.0, 1.0) * (w / ww);
        if cov <= 0.0 {
            return;
        }
        let (mx, my) = self.pts[(t * (n - 1) as f64) as usize];
        let gap = smoothstep(0.62, 0.55, self.skip.at(mx, my));
        *acc += self.k * cov as f32 * gap;
    }
}

/// A ring stain or blot: an irregular circle with a dark tide line at its rim (the
/// coffee-ring effect), a faint mottled interior, and a ring that fades in places.
pub struct Ring {
    /// Center.
    pub c: (f64, f64),
    /// Radius.
    pub r: f64,
    /// How far the rim wanders, as a fraction of the radius.
    pub rough: f32,
    /// Width of the tide line.
    pub tide: f64,
    /// Interior tint 0..1 of the rim's.
    pub fill: f32,
    /// Document units per pixel.
    pub px: f64,
    /// Strength.
    pub k: f32,
    /// Rim wander, sampled around a circle.
    pub wander: Fbm,
    /// How strong the rim is around the circle.
    pub arc: Fbm,
    /// Interior mottling.
    pub mottle: Fbm,
    /// 0 a ring with a sharp outer edge; 1 a soft blot with no rim (grease).
    pub soft: f32,
}

impl Mark for Ring {
    fn bounds(&self) -> [f64; 4] {
        let m = self.r * (1.0 + self.rough as f64) + self.tide * 2.0 + self.px * 2.0;
        [self.c.0 - m, self.c.1 - m, self.c.0 + m, self.c.1 + m]
    }

    #[inline]
    fn add(&self, x: f64, y: f64, acc: &mut f32) {
        let (dx, dy) = (x - self.c.0, y - self.c.1);
        let dist = (dx * dx + dy * dy).sqrt();
        let (cs, sn) = if dist > 1e-12 { (dx / dist, dy / dist) } else { (1.0, 0.0) };
        // Sample the wander on a circle so it closes on itself.
        let q = self.r * 0.6;
        let wv = self.wander.at(self.c.0 + cs * q, self.c.1 + sn * q) - 0.5;
        let rr = self.r * (1.0 + 2.0 * self.rough as f64 * wv as f64);
        let dr = dist - rr;
        if dr > self.tide * 2.0 + self.px * 2.0 {
            return;
        }
        if self.soft > 0.0 {
            let e = smoothstep(0.0, -(rr as f32) * 0.5 * self.soft, dr as f32);
            *acc += self.k * e * (0.6 + 0.4 * self.mottle.at(x, y));
            return;
        }
        let along = 0.25 + 0.95 * smoothstep(0.35, 0.65, self.arc.at(self.c.0 + cs * q, self.c.1 + sn * q));
        let edge = ((-dr) / self.px + 0.5).clamp(0.0, 1.0) as f32;
        let tide = if dr <= 0.0 { (dr / self.tide).exp() as f32 } else { 1.0 };
        let inner = if dr < 0.0 { self.fill * (0.35 + 0.9 * self.mottle.at(x, y)) } else { 0.0 };
        *acc += self.k * edge * (tide * along + inner);
    }
}

/// A foxing spot: a rust-brown core with a paler halo, ragged at the edge.
pub struct Spot {
    /// Center.
    pub c: (f64, f64),
    /// Radius.
    pub r: f64,
    /// Strength.
    pub k: f32,
    /// The ragged edge.
    pub rough: Fbm,
}

impl Mark for Spot {
    fn bounds(&self) -> [f64; 4] {
        let m = self.r * 1.4;
        [self.c.0 - m, self.c.1 - m, self.c.0 + m, self.c.1 + m]
    }

    #[inline]
    fn add(&self, x: f64, y: f64, acc: &mut f32) {
        let (dx, dy) = (x - self.c.0, y - self.c.1);
        let d = ((dx * dx + dy * dy).sqrt() / self.r) as f32;
        if d > 1.4 {
            return;
        }
        let d = d + (self.rough.at(x, y) - 0.5) * 0.7;
        let core = smoothstep(0.55, 0.15, d);
        let halo = smoothstep(1.05, 0.3, d) * 0.4;
        *acc += self.k * (core + halo);
    }
}
