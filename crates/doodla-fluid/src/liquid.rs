//! Liquids: the physical description of what is poured, dropped or flung, and the
//! per-volume quantities the simulation carries for it.
//!
//! A liquid is described the way a painter or a chemist would: viscosity in
//! pascal-seconds, surface tension in newtons per meter, how readily it wets the
//! surface, density, pigment load, opacity, gloss and how much solid is left when
//! it dries. Everything the simulation needs is derived from those numbers:
//!
//! - **mobility** `rho / (3 mu)`, the thin-film flow coefficient (flux is
//!   `mobility * h^3 * acceleration`);
//! - **advancing thickness**, how thick the edge must be before it creeps onto dry
//!   surface: the height of a puddle at its contact angle, `2 lc sin(theta / 2)`,
//!   with `lc = sqrt(gamma / (rho g))` the capillary length;
//! - **residual film**, what a draining film leaves behind (thicker for viscous,
//!   well-wetting liquids);
//! - **capillary leveling**, an extra pull toward a level surface from surface
//!   tension over the scale of the simulation cell;
//! - **Kubelka-Munk absorption and scattering** per millimeter of liquid, so color
//!   follows thickness: thin films are pale and transparent, pools dark and rich,
//!   body paints hide what is under them.

use doodla_core::Color;
use doodla_core::color::srgb_to_linear;

/// Number of liquids tracked separately so that paints that do not mix keep crisp
/// boundaries when drawn.
pub const SLOTS: usize = 8;
/// Number of quantities carried per unit of liquid volume.
pub const NP: usize = 19 + SLOTS;
/// Absorption per mm, linear R, G, B (indices 0..3).
pub const P_K: usize = 0;
/// Scattering per mm, linear R, G, B (indices 3..6).
pub const P_S: usize = 3;
/// Natural log of the mobility `rho / (3 mu)` in mm and seconds.
pub const P_MOB: usize = 6;
/// Advancing thickness, mm.
pub const P_ADV: usize = 7;
/// Residual film thickness, mm.
pub const P_RES: usize = 8;
/// Gloss when dry, 0..1.
pub const P_GLOSS: usize = 9;
/// Share of the volume left as a solid film when dry.
pub const P_SOLID: usize = 10;
/// Granulation: how much pigment settles into the paper's valleys, 0..1.
pub const P_GRAN: usize = 11;
/// Capillary leveling acceleration, mm/s^2.
pub const P_CAP: usize = 12;
/// How strongly drying carries pigment to the edge, 0..1.
pub const P_RING: usize = 13;
/// How strongly the liquid resists mixing with others (thick paints), 0..1.
pub const P_SNAP: usize = 14;
/// Capillary length, mm.
pub const P_LC: usize = 15;
/// Advected X flow displacement, mm (tracked for multi-color immiscible pours).
pub const P_FX: usize = 16;
/// Advected Y flow displacement, mm (tracked for multi-color immiscible pours).
pub const P_FY: usize = 17;
/// Advected cumulative flow travel distance, mm (tracked for multi-color pours).
pub const P_TRAVEL: usize = 18;
/// First of the [`SLOTS`] liquid shares (each 0..1, summing to 1).
pub const P_SLOT: usize = 19;

/// Standard gravity in mm/s^2.
pub const G_MM: f64 = 9810.0;

/// Built-in liquids, by name: viscosity (Pa s), surface tension (N/m), wetting,
/// density (g/cm^3), pigment load, opacity, gloss, solids, granulation, color.
pub const PRESETS: [(&str, [f64; 9], &str); 7] = [
    ("ink", [0.003, 0.045, 0.85, 1.02, 2.0, 0.0, 0.15, 0.03, 0.0], "#1d2236"),
    ("watercolor", [0.002, 0.055, 0.9, 1.02, 0.45, 0.08, 0.0, 0.03, 0.5], "#2f6aa3"),
    ("water", [0.001, 0.072, 0.75, 1.0, 0.0, 0.0, 0.0, 0.0, 0.0], "#ffffff"),
    ("gouache", [0.08, 0.05, 0.8, 1.35, 1.0, 0.85, 0.05, 0.3, 0.1], "#d8453a"),
    ("acrylic", [1.2, 0.04, 0.8, 1.3, 0.8, 0.8, 0.5, 0.45, 0.0], "#2e6fb7"),
    ("enamel", [0.6, 0.032, 0.6, 1.25, 0.9, 0.9, 1.0, 0.5, 0.0], "#c8202d"),
    ("resin", [2.5, 0.04, 0.7, 1.1, 0.25, 0.05, 1.0, 0.95, 0.0], "#d9a441"),
];

/// Names of [`PRESETS`].
pub const LIQUID_NAMES: [&str; 7] = ["ink", "watercolor", "water", "gouache", "acrylic", "enamel", "resin"];

/// A liquid as physical numbers.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Liquid {
    /// Masstone color (sRGB): the color of a thick, full-strength layer.
    pub color: Color,
    /// Dynamic viscosity, Pa s (water 0.001, ink 0.003, pouring acrylic about 1).
    pub viscosity: f64,
    /// Surface tension, N/m (water 0.072, paints 0.03 to 0.045).
    pub tension: f64,
    /// How readily it wets the surface, 0 (beads up) to 1 (spreads flat).
    pub wetting: f64,
    /// Density, g/cm^3.
    pub density: f64,
    /// Pigment load, 0 clear to 1 full strength (up to 2 for extra strong).
    pub pigment: f64,
    /// 0 a transparent dye or glaze, 1 a body color that hides what is under it.
    pub opacity: f64,
    /// Shine of the dried film, 0 matte to 1 glassy.
    pub gloss: f64,
    /// Share of the wet volume left as a solid film when dry (0 ink to 1 resin).
    pub solids: f64,
    /// How much pigment settles into the paper's valleys, 0..1.
    pub granulation: f64,
}

impl Liquid {
    /// A built-in liquid by name (`ink` for an unknown name).
    pub fn preset(name: &str) -> Liquid {
        let (_, v, c) = PRESETS.iter().find(|p| p.0 == name).copied().unwrap_or(PRESETS[0]);
        Liquid {
            color: Color::parse(c).unwrap_or(Color::BLACK),
            viscosity: v[0],
            tension: v[1],
            wetting: v[2],
            density: v[3],
            pigment: v[4],
            opacity: v[5],
            gloss: v[6],
            solids: v[7],
            granulation: v[8],
        }
    }

    /// Capillary length in mm: below it surface tension shapes a drop, above it
    /// gravity flattens a puddle.
    pub fn capillary_length(&self) -> f64 {
        (self.tension / (self.density * 1000.0 * 9.81)).sqrt() * 1000.0
    }

    /// Contact angle in radians from `wetting`.
    pub fn contact_angle(&self) -> f64 {
        ((1.0 - self.wetting.clamp(0.0, 1.0)) * 150.0 + 3.0).to_radians()
    }

    /// Thickness of a large puddle at rest, mm: an edge thinner than this cannot
    /// advance onto dry surface.
    pub fn puddle_thickness(&self) -> f64 {
        2.0 * self.capillary_length() * (self.contact_angle() * 0.5).sin()
    }

    /// Height of a resting drop with footprint radius `r` mm: a spherical cap at the
    /// contact angle, flattened to a puddle once wider than the capillary length.
    pub fn cap_height(&self, r: f64) -> f64 {
        let cap = r * (self.contact_angle() * 0.5).tan();
        let flat = self.puddle_thickness();
        // Smooth minimum: caps for small drops, puddles for large ones.
        let k = 4.0;
        (cap.powf(-k) + flat.powf(-k)).powf(-1.0 / k)
    }

    /// Thickness of the film a draining layer leaves behind, mm.
    pub fn residual(&self) -> f64 {
        let v = ((self.viscosity / 0.001).log10() / 3.5).clamp(0.0, 1.0);
        (0.012 + 0.11 * v) * (0.5 + self.wetting.clamp(0.0, 1.0))
    }

    /// How strongly a drying spot carries pigment to its edge, 0..1 (watery liquids
    /// make coffee rings; thick paints dry in place).
    pub fn ring(&self) -> f64 {
        (1.0 - ((self.viscosity.log10() + 3.0) / 2.2)).clamp(0.0, 1.0) * 0.6
    }

    /// The carried quantities per mm of this liquid.
    pub fn carried(&self) -> [f32; NP] {
        let mut q = [0.0f32; NP];
        let (k, s) = self.km();
        q[P_K..P_K + 3].copy_from_slice(&k);
        q[P_S..P_S + 3].copy_from_slice(&s);
        let rho = self.density * 1000.0;
        q[P_MOB] = (rho * 1e-6 / (3.0 * self.viscosity.max(1e-5))).ln() as f32;
        q[P_ADV] = self.puddle_thickness() as f32;
        q[P_RES] = self.residual() as f32;
        q[P_GLOSS] = self.gloss.clamp(0.0, 1.0) as f32;
        q[P_SOLID] = self.solids.clamp(0.0, 1.0) as f32;
        q[P_GRAN] = self.granulation.clamp(0.0, 1.0) as f32;
        // Surface tension acting over about a millimeter pulls the surface level
        // like extra gravity: gamma / (rho L^2).
        let l = 1.6e-3;
        q[P_CAP] = (0.8 * self.tension / (rho * l * l) * 1000.0) as f32;
        q[P_RING] = self.ring() as f32;
        let lv = self.viscosity.log10();
        q[P_SNAP] = ((lv + 2.0) / 1.4).clamp(0.0, 1.0) as f32;
        q[P_LC] = self.capillary_length() as f32;
        q
    }

    /// Kubelka-Munk absorption and scattering per mm of liquid (linear RGB).
    ///
    /// Body paints (opacity 1) get a scattering that hides the ground within a
    /// tenth of a millimeter and an absorption that makes their thick layer exactly
    /// `color`; dyes (opacity 0) only absorb, so that a film `X_REF` thick (0.15 mm) at load 1 shows
    /// `color` over white.
    pub fn km(&self) -> ([f32; 3], [f32; 3]) {
        const S0: f64 = 40.0;
        const X_REF: f64 = 0.15;
        let o = self.opacity.clamp(0.0, 1.0);
        let p = self.pigment.max(0.0);
        let c = [self.color.r, self.color.g, self.color.b].map(|v| srgb_to_linear(v).clamp(0.004, 0.995) as f64);
        let mut k = [0.0f32; 3];
        let mut s = [0.0f32; 3];
        for i in 0..3 {
            let r = c[i];
            let ks = (1.0 - r) * (1.0 - r) / (2.0 * r);
            let sc = o * p * S0;
            let kd = (1.0 - o) * p * (-r.ln()) / (2.0 * X_REF);
            k[i] = (sc * ks + kd) as f32;
            s[i] = sc as f32;
        }
        (k, s)
    }
}

/// Reflectance of a Kubelka-Munk layer with absorption `kx` and scattering `sx`
/// (already multiplied by thickness) over a ground of reflectance `rg`.
#[inline]
pub fn km_reflect(kx: f32, sx: f32, rg: f32) -> f32 {
    if sx < 1e-4 {
        return rg * (-2.0 * kx).exp();
    }
    let a = 1.0 + kx / sx;
    let b = (a * a - 1.0).max(0.0).sqrt();
    let bs = b * sx;
    let bcoth = if bs < 1e-3 {
        1.0 / sx + b * b * sx / 3.0
    } else {
        let e = (-2.0 * bs).exp();
        b * (1.0 + e) / (1.0 - e)
    };
    ((1.0 - rg * (a - bcoth)) / (a - rg + bcoth)).clamp(0.0, 1.0)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn thick_body_paint_shows_its_color_and_thin_dye_is_pale() {
        let mut l = Liquid::preset("acrylic");
        l.color = Color::rgb(0.8, 0.2, 0.1);
        l.opacity = 1.0;
        let (k, s) = l.km();
        let r = km_reflect(k[0] * 2.0, s[0] * 2.0, 0.0);
        assert!((r - srgb_to_linear(0.8)).abs() < 0.02, "{r}");
        let ink = Liquid::preset("ink");
        let (k, s) = ink.km();
        let thin = km_reflect(k[0] * 0.005, s[0] * 0.005, 1.0);
        let thick = km_reflect(k[0] * 0.5, s[0] * 0.5, 1.0);
        assert!(thin > 0.7 && thick < 0.05, "{thin} {thick}");
    }

    #[test]
    fn physical_scales_are_sane() {
        let w = Liquid::preset("water");
        assert!((w.capillary_length() - 2.7).abs() < 0.1);
        let beads = Liquid { wetting: 0.1, ..Liquid::preset("enamel") };
        let spreads = Liquid { wetting: 0.95, ..Liquid::preset("enamel") };
        assert!(beads.puddle_thickness() > 3.0 * spreads.puddle_thickness());
        assert!(Liquid::preset("acrylic").residual() > Liquid::preset("ink").residual());
        assert!(Liquid::preset("ink").ring() > 0.3 && Liquid::preset("enamel").ring() < 0.05);
    }
}
