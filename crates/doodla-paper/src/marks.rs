//! Printed rulings (ruled, graph, dot grid, ledger, music staves) and watermarks.

use crate::common::{Grid, Nz, lin, multiply_linear};
use crate::handling::sheet_box;
use crate::sheet::LIGHT_ANGLE;
use doodla_core::blur::{Edge, gaussian_field};
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::noise::NoiseKind;
use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Field, par};
use doodla_relief::{Light as ReliefLight, ReliefShading, shade_relief};

/// The `ruling` op.
pub const RULING: OpSpec = OpSpec {
    name: "ruling",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Prints stationery rulings on the sheet in a thin ink that sits in the paper: ruled lines with a \
          margin, graph paper, a dot grid, a ledger, or music staves. Placed on the sheet's bounding box; \
          lengths default to common real stationery.",
    params: &[
        ParamSpec::choice("style", &["ruled", "graph", "dots", "ledger", "staves"], "ruled").doc("Kind of ruling."),
        ParamSpec::length("spacing", 0.0)
            .optional()
            .range(0.0, 1e9)
            .doc("Distance between lines (between staff lines for staves). Default: ruled 0.28 in, graph and dots 0.2 in, ledger 0.25 in, staves 0.08 in."),
        ParamSpec::new("color", ParamKind::Color, DefaultValue::None)
            .doc("Ink color; default light blue (ruled), blue-gray (graph), gray (dots), green (ledger), near black (staves)."),
        ParamSpec::length("weight", 0.0)
            .optional()
            .range(0.0, 1e9)
            .doc("Line width (dot diameter for dots). Default about 0.2 mm."),
        ParamSpec::length("margin", 0.0)
            .optional()
            .range(0.0, 1e9)
            .doc("Left margin line distance from the sheet's left edge (0 for none); default 1.25 in for ruled and ledger."),
        ParamSpec::length("top", 0.0)
            .optional()
            .range(0.0, 1e9)
            .doc("Blank space above the first line; default 1 in for ruled and ledger, 0.7 in for staves, else none."),
        ParamSpec::int("major", 5)
            .range(0.0, 100.0)
            .doc("Graph and dots: every this many lines is heavier (0 for none)."),
        ParamSpec::float("opacity", 1.0).range(0.0, 1.0).sweep(0.2, 1.0).doc("Strength of the ink."),
        ParamSpec::seed("seed").doc("Random seed for the unevenness of the printing."),
    ],
    run: ruling_op,
};

/// Box-filtered coverage of a pixel spanning `[c - p/2, c + p/2]` by a band
/// `[lc - lw/2, lc + lw/2]`, all in inches.
#[inline]
fn band(c: f64, p: f64, lc: f64, lw: f64) -> f32 {
    let lo = (c - p * 0.5).max(lc - lw * 0.5);
    let hi = (c + p * 0.5).min(lc + lw * 0.5);
    ((hi - lo) / p).clamp(0.0, 1.0) as f32
}

/// Coverage of the nearest of a run of lines `start + k * step`, `k` in `0..count`.
#[inline]
fn lines(c: f64, p: f64, start: f64, step: f64, count: i64, lw: f64) -> (f32, i64) {
    if count <= 0 || step <= 0.0 {
        return (0.0, -1);
    }
    let k = ((c - start) / step).round().clamp(0.0, (count - 1) as f64) as i64;
    (band(c, p, start + k as f64 * step, lw), k)
}

fn ruling_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let style = p.s("style").to_string();
    let get = |name: &str, default_in: f64| -> f64 {
        if p.is_set(name) && p.f(name) > 0.0 { p.f(name) / inch } else { default_in }
    };
    let spacing = get(
        "spacing",
        match style.as_str() {
            "ruled" => 0.28,
            "ledger" => 0.25,
            "staves" => 0.08,
            _ => 0.2,
        },
    );
    let weight = get(
        "weight",
        match style.as_str() {
            "dots" => 0.02,
            "graph" => 0.006,
            "staves" => 0.007,
            _ => 0.008,
        },
    );
    let ruled_like = style == "ruled" || style == "ledger";
    let margin = if p.is_set("margin") {
        p.f("margin") / inch
    } else if ruled_like {
        1.25
    } else {
        0.0
    };
    let top = if p.is_set("top") {
        p.f("top") / inch
    } else if ruled_like {
        1.0
    } else if style == "staves" {
        0.7
    } else {
        0.0
    };
    let major = p.i("major");
    let opacity = p.f("opacity") as f32;
    let ink = if p.is_set("color") {
        let c = p.color("color");
        [c.r, c.g, c.b]
    } else {
        match style.as_str() {
            "ruled" => [0.50, 0.64, 0.84],
            "graph" => [0.52, 0.70, 0.78],
            "dots" => [0.58, 0.58, 0.62],
            "ledger" => [0.55, 0.72, 0.58],
            _ => [0.22, 0.22, 0.25],
        }
    };
    let accent = [0.87, 0.50, 0.53];
    let ink = lin(ink);
    let accent = lin(accent);
    let seed = p.seed("seed");
    let layer = ctx.layer()?;
    let g = Grid::of(layer, inch, false);
    let b = sheet_box(layer, &g);
    let px = 1.0 / g.ppi;
    let uneven = Nz::new(&g, seed, 90, NoiseKind::Gradient, 0.6, 0.6, 3.0, 0.6);
    let (bw, bh) = (b[2] - b[0], b[3] - b[1]);
    // Thin lines spread over the pixel they sit in, keeping their ink.
    let lw = weight.max(1e-5);
    let count = |len: f64, start: f64, step: f64| ((len - start) / step).floor() as i64 + 1;
    multiply_linear(layer, |x, y| {
        let (u, v) = g.at(x, y);
        let (lu, lv) = (u - b[0], v - b[1]);
        let mut main = 0f32;
        let mut acc = 0f32;
        match style.as_str() {
            "ruled" | "ledger" => {
                let bottom = 0.5;
                let n = count(bh - bottom, top, spacing);
                if lv > top - spacing && lv < bh - bottom + spacing {
                    main = lines(lv, px, top, spacing, n, lw).0;
                }
                if margin > 0.0 {
                    acc = band(lu, px, margin, lw * 1.2);
                    if style == "ledger" {
                        acc = acc.max(band(lu, px, margin - 0.05, lw * 1.2));
                    }
                }
                if style == "ledger" {
                    // Double rule under the heading, and money columns at the right.
                    acc = acc.max(band(lv, px, top - 0.05, lw * 1.2));
                    if lv > top - 0.05 && lv < bh - bottom {
                        for f in [0.62, 0.74, 0.86] {
                            main = main.max(band(lu, px, bw * f, lw));
                        }
                        main = main.max(band(lu, px, bw * 0.86 + 0.04, lw * 0.7));
                    }
                }
            }
            "graph" => {
                let nx = count(bw, 0.0, spacing);
                let ny = count(bh, 0.0, spacing);
                let off_x = (bw - (nx - 1) as f64 * spacing) * 0.5;
                let off_y = (bh - (ny - 1) as f64 * spacing) * 0.5;
                for (c, off, n) in [(lu, off_x, nx), (lv, off_y, ny)] {
                    let k = ((c - off) / spacing).round().clamp(0.0, (n - 1) as f64) as i64;
                    let heavy = major > 0 && k % major == 0;
                    let w = if heavy { lw * 2.0 } else { lw };
                    let cov = band(c, px, off + k as f64 * spacing, w) * if heavy { 1.0 } else { 0.7 };
                    main = main.max(cov);
                }
            }
            "dots" => {
                let nx = count(bw, 0.0, spacing);
                let ny = count(bh, 0.0, spacing);
                let off_x = (bw - (nx - 1) as f64 * spacing) * 0.5;
                let off_y = (bh - (ny - 1) as f64 * spacing) * 0.5;
                let kx = ((lu - off_x) / spacing).round().clamp(0.0, (nx - 1) as f64);
                let ky = ((lv - off_y) / spacing).round().clamp(0.0, (ny - 1) as f64);
                let (dx, dy) = (lu - (off_x + kx * spacing), lv - (off_y + ky * spacing));
                let d = (dx * dx + dy * dy).sqrt();
                let heavy = major > 0 && (kx as i64) % major == 0 && (ky as i64) % major == 0;
                let r = lw * 0.5 * if heavy { 1.4 } else { 1.0 };
                // Dots smaller than a pixel keep their area.
                main = if r >= px * 0.5 {
                    ((r - d) / px + 0.5).clamp(0.0, 1.0) as f32
                } else {
                    let area = (std::f64::consts::PI * r * r / (px * px)) as f32;
                    ((0.5 * px - d) / px + 0.5).clamp(0.0, 1.0) as f32 * area
                };
            }
            _ => {
                // Music staves: five lines, bar lines at both ends.
                let side = 0.6;
                let staff = spacing * 4.0;
                let period = staff + 0.45 + spacing * 2.0;
                let n = ((bh - top - 0.5 - staff) / period).floor() as i64 + 1;
                if lu > side - px && lu < bw - side + px && n > 0 {
                    let k = ((lv - top - staff * 0.5) / period).round().clamp(0.0, (n - 1) as f64);
                    let s0 = top + k * period;
                    if lv > s0 - spacing && lv < s0 + staff + spacing {
                        main = lines(lv, px, s0, spacing, 5, lw).0 * band(lu, px, bw * 0.5, bw - 2.0 * side).min(1.0);
                        if lv >= s0 && lv <= s0 + staff {
                            main = main.max(band(lu, px, side, lw * 1.3)).max(band(lu, px, bw - side, lw * 1.3));
                        }
                    }
                }
            }
        }
        // Printing is never perfectly even.
        let ev = 0.82 + 0.18 * uneven.at(u, v);
        let m = (main * opacity * ev).clamp(0.0, 1.0);
        let a = (acc * opacity * ev).clamp(0.0, 1.0);
        let mut k = [1f32; 3];
        for c in 0..3 {
            k[c] = (1.0 - m * (1.0 - ink[c])) * (1.0 - a * (1.0 - accent[c]));
        }
        k
    });
    Ok(Value::None)
}

/// The `watermark` op.
pub const WATERMARK: OpSpec = OpSpec {
    name: "watermark",
    family: "paper",
    kind: OpKind::Filter,
    doc: "Forms a watermark in the sheet: a wire-mark thinner area (dark against a dark ground, or light when \
          lit through) or a shaded cylinder-mold mark with soft highlight-and-shadow relief.",
    params: &[
        ParamSpec::new("shape", ParamKind::Any, DefaultValue::Required)
            .doc("Where the mark is: a Field (0..1) or a Layer, whose alpha is used."),
        ParamSpec::choice("style", &["dark", "light", "shaded"], "dark")
            .doc("dark (classic denser/shadowed mark), light (translucent bright thinning), or shaded (soft relief mold mark)."),
        ParamSpec::float("strength", 0.5).range(0.0, 2.0).sweep(0.0, 1.0).doc("How visible the mark is."),
        ParamSpec::length("softness", 0.0)
            .optional()
            .range(0.0, 1e9)
            .doc("Blur of the mark's edges; default 0.01 inch."),
        ParamSpec::angle("light_angle", LIGHT_ANGLE)
            .doc("Light direction for the shaded watermark style."),
    ],
    run: watermark_op,
};

fn watermark_op(ctx: &mut OpCtx, p: &Params) -> doodla_core::Result<Value> {
    let inch = ctx.inch;
    let style = p.s("style").to_string();
    let strength = p.f("strength") as f32;
    let soft = if p.is_set("softness") && p.f("softness") > 0.0 {
        p.f("softness") / inch
    } else if style == "shaded" {
        0.018
    } else {
        0.01
    };
    let light_angle = p.f("light_angle");
    let shape = p.get("shape").clone();
    let layer = ctx.layer()?;
    let mut m: Field = match shape {
        Value::Field(f) => f.on_grid_of(layer),
        Value::Layer(l) => Field::from_alpha(&l).on_grid_of(layer),
        v => {
            return Err(Error::type_(format!("watermark: shape expects a Field or a Layer, got {}", v.type_name())));
        }
    };
    let sigma = (soft * inch * layer.density) as f32;
    gaussian_field(&mut m, sigma, sigma, Edge::Extend);
    let w = layer.width;
    match style.as_str() {
        "dark" => {
            let md = &m.data;
            multiply_linear(layer, |x, y| {
                let k = 1.0 - 0.09 * strength * md[y * w + x].clamp(0.0, 1.0);
                [k, k, k * 0.995]
            });
        }
        "light" => {
            let md = &m.data;
            par::rows_mut(&mut layer.data, w * 4, |y, row| {
                for x in 0..w {
                    let pxl = &mut row[x * 4..x * 4 + 4];
                    let a = pxl[3];
                    if a <= 0.0 {
                        continue;
                    }
                    let v = md[y * w + x].clamp(0.0, 1.0);
                    if v <= 1e-4 {
                        continue;
                    }
                    let inv = 1.0 / a;
                    let lift = (0.14 * strength * v).clamp(0.0, 0.55);
                    let screen = (0.20 * strength * v).clamp(0.0, 0.7);
                    // Slightly warmer paper-white tint where the sheet is thinner.
                    let tint = [1.0f32, 0.995, 0.985];
                    for c in 0..3 {
                        let lin_c = srgb_to_linear_fast((pxl[c] * inv).clamp(0.0, 1.0));
                        let out = (lin_c * (1.0 + lift) + (tint[c] - lin_c).max(0.0) * screen).clamp(0.0, 1.0);
                        pxl[c] = linear_to_srgb_fast(out) * a;
                    }
                }
            });
        }
        _ => {
            // Shaded (cylinder-mold) watermark: subtle tonal lift inside the mark plus
            // soft directional relief shading along the thickness transition.
            let mut h = m.clone();
            let scale = (0.42 * soft.max(0.01) * inch * strength as f64) as f32;
            for v in &mut h.data {
                *v = v.clamp(0.0, 1.0) * scale;
            }
            let light = ReliefLight::directional(light_angle, 28.0_f64.to_radians());
            let shading = ReliefShading {
                strength: 1.0,
                ambient: 0.42,
                specular: 0.04,
                gloss: 0.16,
                shadow: 0.0,
                shadow_softness: 0.0,
                occlusion: 0.0,
                occlusion_radius: 0.0,
                keep_flat: true,
                linear: true,
                ..Default::default()
            };
            shade_relief(layer, &h, &light, &shading);

            // Gentle luminous lift in the thinned interior so the mark also reads lighter
            // like a real mold watermark, not just a blind emboss.
            let md = &m.data;
            par::rows_mut(&mut layer.data, w * 4, |y, row| {
                for x in 0..w {
                    let pxl = &mut row[x * 4..x * 4 + 4];
                    let a = pxl[3];
                    if a <= 0.0 {
                        continue;
                    }
                    let v = md[y * w + x].clamp(0.0, 1.0);
                    if v <= 1e-4 {
                        continue;
                    }
                    let inv = 1.0 / a;
                    let lift = (0.06 * strength * v).clamp(0.0, 0.35);
                    let screen = (0.10 * strength * v).clamp(0.0, 0.45);
                    for c in 0..3 {
                        let lin_c = srgb_to_linear_fast((pxl[c] * inv).clamp(0.0, 1.0));
                        let out = (lin_c * (1.0 + lift) + (1.0 - lin_c) * screen).clamp(0.0, 1.0);
                        pxl[c] = linear_to_srgb_fast(out) * a;
                    }
                }
            });
        }
    }
    // Thinner paper lets more through where the sheet is translucent.
    let md = &m.data;
    par::rows_mut(&mut layer.data, w * 4, |y, row| {
        for x in 0..w {
            let a = row[x * 4 + 3];
            if a < 0.999 && a > 0.0 {
                let k = 1.0 - 0.25 * strength * md[y * w + x].clamp(0.0, 1.0) * (1.0 - a).min(0.5) * 2.0;
                for c in &mut row[x * 4..x * 4 + 4] {
                    *c *= k.max(0.0);
                }
            }
        }
    });
    Ok(Value::None)
}
