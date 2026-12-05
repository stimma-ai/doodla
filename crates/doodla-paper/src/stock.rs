//! The paper stocks, each described by the physical properties of the real sheet.
//!
//! Lengths are in inches. Relief depth is in millimeters, the way paper surfaces
//! are measured. Colors are sRGB.

use crate::scatter::{FiberSet, FleckSet};

/// How a sheet's surface relief is formed.
#[derive(Clone, Copy, Debug)]
pub(crate) enum Surface {
    /// Pressed against felt blankets: packed, rounded hills. `cell` is the hill size.
    Felt { cell: f64 },
    /// Coarse watercolor felt: tighter, irregular pebbled grain with crisp valleys.
    RoughFelt { cell: f64 },
    /// Calendered or plate-pressed: only fine grain.
    Smooth,
    /// Formed on a laid mould: fine laid wires `laid` apart, chain wires `chain` apart.
    Laid { laid: f64, chain: f64 },
    /// Embossed with woven linen cloth whose threads are `pitch` apart.
    Weave { pitch: f64 },
    /// Irregular lumps from uneven pulp, `cell` across.
    Lumpy { cell: f64 },
    /// Scraped animal skin: broad taut cockle with subtle hair-follicle grain.
    Skin { cell: f64, follicle: f64 },
}

/// A paper stock.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Stock {
    /// Name used by ops.
    pub name: &'static str,
    /// Natural color of the sheet.
    pub tone: [u8; 3],
    /// Color the sheet drifts toward in places (uneven pulp, sizing, bleaching).
    pub tone2: [u8; 3],
    /// How far the sheet drifts toward `tone2`, 0..1.
    pub drift: f32,
    /// Opacity of the sheet; below 1 for translucent stocks.
    pub opacity: f32,
    /// Surface relief.
    pub surface: Surface,
    /// How much the surface pattern shows in the tone as well (thin and thick spots).
    pub surface_tone: f32,
    /// Depth of the surface relief in millimeters.
    pub depth_mm: f64,
    /// Fine grain size in inches, its share of the relief, and its effect on tone.
    pub grain_in: f64,
    pub grain: f32,
    pub speckle: f32,
    /// Formation: the fine unevenness of fiber density. Size in inches, stretch
    /// along the machine direction, effect on tone and on opacity.
    pub form_in: f64,
    pub form_stretch: f64,
    pub form_tone: f32,
    pub form_alpha: f32,
    /// Subtle warm-amber branching capillary veins (skin).
    pub veins: f32,
    /// Darkening in the valleys of the relief.
    pub cavity: f32,
    /// Visible fibers.
    pub fibers: &'static [FiberSet],
    /// Flecks and inclusions.
    pub flecks: &'static [FleckSet],
    /// How readily dry media catch on the peaks, 0 (glassy) to 1 (very toothy).
    pub tooth: f32,
    /// How readily wet media soak in and spread, 0..1.
    pub absorbency: f32,
}

/// The dense mat of short fibers every sheet is made of; visible only close up.
const fn mat(per_in2: f64, len: f64, light: f32, height: f32) -> FiberSet {
    FiberSet {
        per_in2,
        len,
        width: 0.0011,
        curl: 0.4,
        align: 0.15,
        light,
        height: height * 0.5,
        alpha: 0.0,
        palette: &[],
        opacity: 0.0,
    }
}

/// Longer fibers that stand out from the mat.
const fn pale(per_in2: f64, len: f64, width: f64, curl: f32, light: f32, height: f32) -> FiberSet {
    FiberSet { per_in2, len, width, curl, align: 0.15, light, height, alpha: 0.0, palette: &[], opacity: 0.0 }
}

const fn aligned(f: FiberSet, align: f32) -> FiberSet {
    FiberSet { align, ..f }
}

const fn see_through(f: FiberSet, alpha: f32) -> FiberSet {
    FiberSet { alpha, ..f }
}

const fn speck(per_in2: f64, size: f64, aspect: f32, palette: &'static [[u8; 3]], opacity: f32) -> FleckSet {
    FleckSet { per_in2, size, aspect, palette, opacity }
}

const DARK_SPECKS: &[[u8; 3]] = &[[70, 62, 52], [96, 86, 72], [52, 48, 44]];
const BARK: &[[u8; 3]] = &[[74, 50, 30], [98, 70, 44], [56, 40, 28]];
const RECYCLED_SPECKS: &[[u8; 3]] =
    &[[60, 60, 64], [92, 92, 98], [58, 84, 150], [168, 64, 60], [120, 96, 60], [30, 30, 32]];
const RECYCLED_FIBERS: &[[u8; 3]] = &[[70, 110, 180], [190, 90, 90], [120, 120, 126], [150, 130, 90]];
const PLANT: &[[u8; 3]] = &[[120, 98, 60], [92, 84, 50], [150, 120, 80], [70, 60, 40]];
const BOARD_SPECKS: &[[u8; 3]] =
    &[[40, 36, 32], [214, 206, 190], [90, 78, 64], [70, 90, 120], [150, 70, 60], [200, 190, 150], [120, 104, 84]];
const BOARD_FIBERS: &[[u8; 3]] = &[[110, 98, 82], [186, 176, 158], [70, 62, 54], [130, 116, 92]];

const BASE: Stock = Stock {
    name: "",
    tone: [245, 241, 231],
    tone2: [238, 233, 220],
    drift: 0.2,
    opacity: 1.0,
    surface: Surface::Smooth,
    surface_tone: 0.0,
    depth_mm: 0.05,
    grain_in: 0.01,
    grain: 0.25,
    speckle: 0.012,
    form_in: 0.2,
    form_stretch: 1.0,
    form_tone: 0.012,
    form_alpha: 0.0,
    veins: 0.0,
    cavity: 0.0,
    fibers: &[],
    flecks: &[],
    tooth: 0.5,
    absorbency: 0.5,
};

/// Every stock, in the order the op lists them.
pub(crate) const STOCKS: &[Stock] = &[
    Stock {
        name: "cold_press",
        drift: 0.18,
        surface: Surface::Felt { cell: 0.075 },
        depth_mm: 0.1,
        grain_in: 0.012,
        grain: 0.15,
        form_in: 0.25,
        form_tone: 0.012,
        cavity: 0.04,
        fibers: &[mat(2500.0, 0.05, 0.03, 0.15), pale(25.0, 0.1, 0.0013, 0.5, 0.05, 0.2)],
        flecks: &[speck(0.15, 0.006, 2.0, DARK_SPECKS, 0.5)],
        tooth: 0.85,
        absorbency: 0.55,
        ..BASE
    },
    Stock {
        name: "rough",
        tone: [246, 243, 234],
        drift: 0.18,
        surface: Surface::RoughFelt { cell: 0.046 },
        depth_mm: 0.135,
        grain_in: 0.009,
        grain: 0.20,
        speckle: 0.013,
        form_in: 0.25,
        form_tone: 0.012,
        cavity: 0.048,
        fibers: &[mat(2500.0, 0.05, 0.03, 0.16), pale(30.0, 0.1, 0.0013, 0.5, 0.05, 0.22)],
        flecks: &[speck(0.18, 0.006, 2.0, DARK_SPECKS, 0.5)],
        tooth: 0.95,
        absorbency: 0.55,
        ..BASE
    },
    Stock {
        name: "hot_press",
        tone: [247, 245, 238],
        tone2: [241, 238, 229],
        drift: 0.15,
        surface: Surface::Lumpy { cell: 0.05 },
        depth_mm: 0.025,
        grain: 0.3,
        speckle: 0.01,
        form_in: 0.22,
        form_tone: 0.008,
        fibers: &[mat(2500.0, 0.05, 0.025, 0.12), pale(20.0, 0.1, 0.0013, 0.5, 0.035, 0.2)],
        flecks: &[speck(0.08, 0.005, 2.0, DARK_SPECKS, 0.45)],
        tooth: 0.3,
        absorbency: 0.45,
        ..BASE
    },
    Stock {
        name: "laid",
        tone: [241, 234, 214],
        tone2: [234, 225, 202],
        drift: 0.2,
        surface: Surface::Laid { laid: 1.0 / 26.0, chain: 1.0 },
        surface_tone: 0.018,
        depth_mm: 0.05,
        speckle: 0.015,
        form_in: 0.2,
        form_tone: 0.014,
        cavity: 0.02,
        fibers: &[mat(2000.0, 0.05, 0.03, 0.12), pale(20.0, 0.09, 0.0013, 0.4, 0.04, 0.2)],
        flecks: &[speck(0.2, 0.006, 2.0, DARK_SPECKS, 0.45)],
        tooth: 0.5,
        absorbency: 0.45,
        ..BASE
    },
    Stock {
        name: "cotton_rag",
        tone: [244, 240, 230],
        tone2: [237, 232, 220],
        drift: 0.22,
        surface: Surface::Lumpy { cell: 0.06 },
        depth_mm: 0.06,
        grain_in: 0.012,
        grain: 0.3,
        speckle: 0.015,
        form_in: 0.18,
        form_tone: 0.015,
        cavity: 0.03,
        fibers: &[mat(3000.0, 0.06, 0.035, 0.18), pale(60.0, 0.14, 0.0015, 0.6, 0.06, 0.25)],
        flecks: &[speck(0.25, 0.006, 2.5, DARK_SPECKS, 0.4)],
        tooth: 0.55,
        absorbency: 0.6,
        ..BASE
    },
    Stock {
        name: "handmade",
        tone: [238, 230, 212],
        tone2: [228, 217, 195],
        drift: 0.3,
        surface: Surface::Lumpy { cell: 0.14 },
        depth_mm: 0.22,
        grain_in: 0.016,
        grain: 0.3,
        speckle: 0.02,
        form_in: 0.24,
        form_tone: 0.028,
        cavity: 0.05,
        fibers: &[
            mat(3000.0, 0.07, 0.04, 0.2),
            pale(80.0, 0.22, 0.0018, 0.6, 0.07, 0.3),
            pale(150.0, 0.06, 0.0013, 0.4, -0.05, 0.15),
        ],
        flecks: &[speck(2.5, 0.02, 4.0, PLANT, 0.65), speck(1.0, 0.006, 1.5, DARK_SPECKS, 0.5)],
        tooth: 0.75,
        absorbency: 0.7,
        ..BASE
    },
    Stock {
        name: "kraft",
        tone: [181, 140, 98],
        tone2: [169, 129, 89],
        drift: 0.22,
        depth_mm: 0.025,
        grain_in: 0.008,
        grain: 0.22,
        speckle: 0.026,
        form_in: 0.065,
        form_stretch: 3.8,
        form_tone: 0.028,
        fibers: &[
            aligned(mat(4500.0, 0.09, 0.20, 0.1), 0.62),
            aligned(mat(4500.0, 0.075, -0.22, 0.08), 0.62),
            aligned(pale(240.0, 0.11, 0.0017, 0.3, -0.28, 0.1), 0.62),
        ],
        flecks: &[speck(7.0, 0.008, 3.0, BARK, 0.62), speck(4.0, 0.005, 1.5, DARK_SPECKS, 0.52)],
        tooth: 0.4,
        absorbency: 0.5,
        ..BASE
    },
    Stock {
        name: "newsprint",
        tone: [222, 219, 210],
        tone2: [215, 212, 202],
        drift: 0.14,
        depth_mm: 0.018,
        grain_in: 0.006,
        grain: 0.24,
        speckle: 0.024,
        form_in: 0.045,
        form_stretch: 2.2,
        form_tone: 0.015,
        fibers: &[
            aligned(mat(5000.0, 0.036, -0.15, 0.09), 0.52),
            aligned(mat(3200.0, 0.036, 0.09, 0.09), 0.52),
            aligned(pale(110.0, 0.055, 0.0013, 0.35, -0.22, 0.09), 0.52),
        ],
        flecks: &[speck(16.0, 0.0042, 2.4, DARK_SPECKS, 0.55), speck(3.0, 0.007, 2.0, BARK, 0.45)],
        tooth: 0.35,
        absorbency: 0.85,
        ..BASE
    },
    Stock {
        name: "recycled",
        tone: [233, 229, 219],
        tone2: [224, 220, 210],
        drift: 0.22,
        surface: Surface::Lumpy { cell: 0.05 },
        depth_mm: 0.04,
        grain: 0.35,
        speckle: 0.02,
        form_in: 0.15,
        form_tone: 0.018,
        cavity: 0.02,
        fibers: &[
            mat(3000.0, 0.05, -0.04, 0.15),
            FiberSet {
                per_in2: 12.0,
                len: 0.05,
                width: 0.0015,
                curl: 0.5,
                align: 0.1,
                light: 0.0,
                height: 0.2,
                alpha: 0.0,
                palette: RECYCLED_FIBERS,
                opacity: 0.6,
            },
        ],
        flecks: &[speck(22.0, 0.006, 2.0, RECYCLED_SPECKS, 0.7), speck(2.0, 0.014, 2.0, RECYCLED_SPECKS, 0.5)],
        tooth: 0.45,
        absorbency: 0.6,
        ..BASE
    },
    Stock {
        name: "cardstock",
        tone: [249, 248, 244],
        tone2: [244, 243, 238],
        drift: 0.12,
        surface: Surface::Lumpy { cell: 0.04 },
        depth_mm: 0.018,
        grain_in: 0.008,
        grain: 0.4,
        speckle: 0.008,
        form_in: 0.14,
        form_tone: 0.008,
        fibers: &[mat(2500.0, 0.04, 0.02, 0.1)],
        flecks: &[speck(0.1, 0.004, 1.5, DARK_SPECKS, 0.4)],
        tooth: 0.3,
        absorbency: 0.3,
        ..BASE
    },
    Stock {
        name: "vellum",
        tone: [248, 249, 247],
        tone2: [243, 245, 243],
        drift: 0.1,
        opacity: 0.65,
        depth_mm: 0.008,
        grain_in: 0.006,
        grain: 0.25,
        speckle: 0.006,
        form_in: 0.1,
        form_tone: 0.005,
        form_alpha: 0.02,
        fibers: &[see_through(mat(1800.0, 0.04, 0.014, 0.06), 0.03)],
        tooth: 0.12,
        absorbency: 0.06,
        ..BASE
    },
    Stock {
        name: "parchment",
        tone: [241, 229, 200],
        tone2: [227, 210, 174],
        drift: 0.42,
        opacity: 0.94,
        surface: Surface::Skin { cell: 1.4, follicle: 0.012 },
        surface_tone: 0.018,
        depth_mm: 0.075,
        grain_in: 0.008,
        grain: 0.14,
        speckle: 0.009,
        form_in: 0.24,
        form_tone: 0.01,
        form_alpha: 0.02,
        veins: 0.18,
        flecks: &[speck(0.35, 0.005, 1.5, BARK, 0.24)],
        tooth: 0.22,
        absorbency: 0.25,
        ..BASE
    },
    Stock {
        name: "washi",
        tone: [251, 247, 238],
        tone2: [245, 239, 226],
        drift: 0.14,
        opacity: 0.58,
        depth_mm: 0.026,
        grain_in: 0.01,
        grain: 0.22,
        speckle: 0.008,
        form_in: 0.18,
        form_tone: 0.016,
        form_alpha: 0.06,
        fibers: &[
            see_through(pale(140.0, 0.56, 0.0028, 0.62, 0.16, 0.42), 0.65),
            see_through(pale(220.0, 0.26, 0.0018, 0.52, 0.10, 0.26), 0.36),
            see_through(mat(2800.0, 0.09, 0.04, 0.15), 0.12),
        ],
        flecks: &[speck(0.5, 0.012, 3.5, PLANT, 0.35)],
        tooth: 0.5,
        absorbency: 0.8,
        ..BASE
    },
    Stock {
        name: "construction",
        tone: [190, 58, 46],
        tone2: [176, 52, 43],
        drift: 0.24,
        surface: Surface::Lumpy { cell: 0.07 },
        depth_mm: 0.07,
        grain: 0.45,
        speckle: 0.028,
        form_in: 0.14,
        form_tone: 0.025,
        cavity: 0.03,
        fibers: &[mat(4000.0, 0.05, 0.1, 0.15), aligned(mat(2000.0, 0.04, -0.1, 0.1), 0.3)],
        flecks: &[speck(1.5, 0.006, 2.0, DARK_SPECKS, 0.4)],
        tooth: 0.65,
        absorbency: 0.7,
        ..BASE
    },
    Stock {
        name: "linen",
        tone: [247, 245, 239],
        tone2: [242, 240, 234],
        drift: 0.14,
        surface: Surface::Weave { pitch: 1.0 / 44.0 },
        surface_tone: 0.0,
        depth_mm: 0.020,
        grain_in: 0.007,
        grain: 0.24,
        speckle: 0.007,
        form_in: 0.18,
        form_tone: 0.008,
        cavity: 0.004,
        fibers: &[mat(2200.0, 0.04, 0.018, 0.10)],
        tooth: 0.58,
        absorbency: 0.4,
        ..BASE
    },
    Stock {
        name: "chipboard",
        tone: [152, 138, 118],
        tone2: [140, 126, 108],
        drift: 0.25,
        surface: Surface::Lumpy { cell: 0.06 },
        depth_mm: 0.1,
        grain_in: 0.008,
        grain: 0.5,
        speckle: 0.038,
        form_in: 0.12,
        form_tone: 0.03,
        cavity: 0.06,
        fibers: &[
            FiberSet {
                per_in2: 3000.0,
                len: 0.05,
                width: 0.0015,
                curl: 0.4,
                align: 0.2,
                light: 0.0,
                height: 0.3,
                alpha: 0.0,
                palette: BOARD_FIBERS,
                opacity: 0.4,
            },
            mat(1500.0, 0.04, -0.12, 0.2),
        ],
        flecks: &[speck(90.0, 0.012, 2.5, BOARD_SPECKS, 0.75), speck(10.0, 0.03, 2.0, BOARD_SPECKS, 0.6)],
        tooth: 0.7,
        absorbency: 0.6,
        ..BASE
    },
];

/// Stock names, in order, for the op's choice list.
pub(crate) const STOCK_NAMES: &[&str] = &[
    "cold_press",
    "rough",
    "hot_press",
    "laid",
    "cotton_rag",
    "handmade",
    "kraft",
    "newsprint",
    "recycled",
    "cardstock",
    "vellum",
    "parchment",
    "washi",
    "construction",
    "linen",
    "chipboard",
];

/// The stock called `name`.
pub(crate) fn stock(name: &str) -> &'static Stock {
    STOCKS.iter().find(|s| s.name == name).unwrap_or(&STOCKS[0])
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn names_match_table() {
        assert_eq!(STOCK_NAMES.len(), STOCKS.len());
        for (n, s) in STOCK_NAMES.iter().zip(STOCKS) {
            assert_eq!(*n, s.name);
        }
    }
}
