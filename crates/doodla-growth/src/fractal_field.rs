//! Escape-time fractal fields (Julia sets, Mandelbrot and Burning Ship) rendered
//! as crisp 2x2 supersampled Fields in 0..1 using analytic distance estimation
//! (luminous silk filigree), continuous smooth escape potential, or geometric
//! orbit-trap lace.

use doodla_core::op::{DefaultValue, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Result};

/// Curated gallery fractal presets.
pub const FRACTAL_PATTERNS: &[&str] = &[
    "julia_spiral",
    "julia_lace",
    "julia_rabbit",
    "julia_frost",
    "julia_star",
    "mandelbrot",
    "burning_ship",
    "custom",
];

/// Field mapping modes.
pub const FRACTAL_MODES: &[&str] = &["filigree", "smooth", "orbit"];

/// Escape-time fractal field op.
pub const FRACTAL_FIELD: OpSpec = OpSpec {
    name: "fractal_field",
    family: "growth",
    kind: OpKind::Field,
    doc: "Computes an anti-aliased escape-time fractal Field in 0..1 (Julia spirals, Baroque lace, \
          Douady rabbit, frost dendrite, star lace, Mandelbrot, or Burning Ship). Supports three \
          visual mappings: filigree (analytic distance-estimated luminous silk threads along the \
          fractal boundary), smooth (continuous escape potential gradients), and orbit (geometric \
          orbit-trap lace). Pair with colorize() or use directly as a mask or height map.",
    params: &[
        ParamSpec::choice("pattern", FRACTAL_PATTERNS, "julia_spiral")
            .doc("Curated fractal preset, or custom to use c_re and c_im."),
        ParamSpec::choice("mode", FRACTAL_MODES, "filigree")
            .doc("Output mapping: filigree (crisp distance-estimated boundary lace), smooth (continuous depth gradient), or orbit (geometric orbit-trap filigree)."),
        ParamSpec::float("c_re", -0.74543)
            .range(-2.5, 2.5)
            .sweep(-1.2, 0.4)
            .doc("Real part of the Julia constant c (used when pattern='custom')."),
        ParamSpec::float("c_im", 0.11301)
            .range(-2.5, 2.5)
            .sweep(-0.9, 0.9)
            .doc("Imaginary part of the Julia constant c (used when pattern='custom')."),
        ParamSpec::new("center", ParamKind::Any, DefaultValue::None)
            .doc("(re, im) center in the complex plane. Default: framed for the chosen pattern."),
        ParamSpec::float("zoom", 1.0)
            .range(0.1, 1e6)
            .sweep(0.7, 4.0)
            .doc("Magnification into the complex plane (higher zooms deeper)."),
        ParamSpec::angle("rotation", 0.0).doc("Rotation of the fractal view in radians."),
        ParamSpec::int("iterations", 160)
            .range(8.0, 1000.0)
            .sweep(24.0, 220.0)
            .doc("Maximum escape iterations."),
        ParamSpec::float("detail", 1.0)
            .range(0.1, 8.0)
            .sweep(0.4, 2.5)
            .doc("Filigree stroke weight or gradient contrast."),
        ParamSpec::float("progress", 1.0)
            .range(0.0, 1.0)
            .sweep(0.15, 1.0)
            .doc("Progress from 0 to 1, gradually deepening fractal iteration detail."),
    ],
    run: fractal_field_op,
};

#[derive(Clone, Copy)]
enum Formula {
    Julia(f64, f64),
    Mandelbrot,
    BurningShip,
}

#[derive(Clone, Copy)]
enum Mode {
    Filigree,
    Smooth,
    Orbit,
}

fn preset_params(pattern: &str, c_re: f64, c_im: f64) -> (Formula, [f64; 2], f64) {
    // Returns (formula, default complex center, default half-span).
    match pattern {
        "julia_lace" => (Formula::Julia(-0.8, 0.156), [0.0, 0.0], 1.55),
        "julia_rabbit" => (Formula::Julia(-0.123, 0.745), [0.0, 0.0], 1.48),
        "julia_frost" => (Formula::Julia(-0.4, 0.6), [0.0, 0.0], 1.50),
        "julia_star" => (Formula::Julia(0.285, 0.01), [0.0, 0.0], 1.45),
        "mandelbrot" => (Formula::Mandelbrot, [-0.55, 0.0], 1.42),
        "burning_ship" => (Formula::BurningShip, [-0.45, -0.52], 1.65),
        "custom" => (Formula::Julia(c_re, c_im), [0.0, 0.0], 1.55),
        _ => (Formula::Julia(-0.74543, 0.11301), [0.0, 0.0], 1.52),
    }
}

#[inline]
fn eval_sample(x: f64, y: f64, formula: Formula, mode: Mode, max_iter: u32, px_scale: f64, detail: f64) -> f32 {
    const BAIL2: f64 = 256.0;
    let (mut zr, mut zi, cr, ci, is_mandel, is_ship) = match formula {
        Formula::Julia(a, b) => (x, y, a, b, false, false),
        Formula::Mandelbrot => (0.0, 0.0, x, y, true, false),
        Formula::BurningShip => (0.0, 0.0, x, y, true, true),
    };
    // Analytic derivative dz/dc (Mandelbrot) or dz/dz0 (Julia) for crisp distance estimation.
    let (mut dr, mut di) = if is_mandel { (0.0, 0.0) } else { (1.0, 0.0) };
    let mut trap = 1e9f64;
    let mut escaped = false;
    let mut n = 0u32;

    for i in 0..max_iter {
        let r2 = zr * zr + zi * zi;
        if r2 > BAIL2 {
            escaped = true;
            n = i;
            break;
        }
        if matches!(mode, Mode::Orbit) && i > 0 {
            // Artistic geometric orbit trap: cross axes + circle of radius 0.65.
            let d_axis = zr.abs().min(zi.abs());
            let d_ring = (r2.sqrt() - 0.65).abs();
            let d_diag = ((zr - zi).abs().min((zr + zi).abs())) * std::f64::consts::FRAC_1_SQRT_2;
            trap = trap.min(d_axis.min(d_ring * 1.15).min(d_diag * 1.35));
        }
        if is_ship {
            let azr = zr.abs();
            let azi = zi.abs();
            if matches!(mode, Mode::Filigree) {
                let sgn_r = if zr >= 0.0 { 1.0 } else { -1.0 };
                let sgn_i = if zi >= 0.0 { 1.0 } else { -1.0 };
                let ndr = 2.0 * (azr * dr * sgn_r - azi * di * sgn_i) + 1.0;
                let ndi = 2.0 * (azr * di * sgn_i + azi * dr * sgn_r);
                dr = ndr;
                di = ndi;
            }
            let nzr = azr * azr - azi * azi + cr;
            let nzi = 2.0 * azr * azi + ci;
            zr = nzr;
            zi = nzi;
        } else {
            if matches!(mode, Mode::Filigree) {
                let ndr = 2.0 * (zr * dr - zi * di) + if is_mandel { 1.0 } else { 0.0 };
                let ndi = 2.0 * (zr * di + zi * dr);
                dr = ndr;
                di = ndi;
            }
            let nzr = zr * zr - zi * zi + cr;
            let nzi = 2.0 * zr * zi + ci;
            zr = nzr;
            zi = nzi;
        }
        n = i + 1;
    }

    match mode {
        Mode::Filigree => {
            if !escaped {
                // Deep dark interior lets the luminous distance-estimated boundary filigree blaze cleanly.
                return 0.05;
            }
            let r = (zr * zr + zi * zi).sqrt().max(1.0);
            let dm = (dr * dr + di * di).sqrt().max(1e-18);
            // Analytic Hubbard-Douady distance estimator (in complex-plane units).
            let dist = (0.5 * r * r.ln() / dm).max(0.0);
            // Normalize by view scale (resolution-independent document scale, not raw pixel jitter)
            // so filigree line thickness matches across previews and finals.
            let norm = dist / (px_scale * 2.5 * detail).max(1e-12);
            // Smooth luminous boundary ridge with delicate outer aura.
            let thread = (-norm.powf(0.62)).exp();
            let nu = (n as f64 + 1.0 - (r.ln().max(1e-9) / 2.0_f64.ln()).ln() / 2.0_f64.ln()).max(0.0);
            let aura = (1.0 - (-nu * 0.032 * detail).exp()) * 0.42;
            (thread * 0.96 + aura * (1.0 - thread)).clamp(0.0, 1.0) as f32
        }
        Mode::Smooth => {
            if !escaped {
                return 1.0;
            }
            let r = (zr * zr + zi * zi).sqrt().max(1.0001);
            let nu = (n as f64 + 1.0 - (r.ln() / 2.0_f64.ln()).ln() / 2.0_f64.ln()).max(0.0);
            // Smooth sculptural tone mapping without harsh banding.
            let v = 1.0 - (-nu * 0.055 * detail).exp();
            v.powf(0.85).clamp(0.0, 1.0) as f32
        }
        Mode::Orbit => {
            let base = (-trap * 6.5 * detail).exp();
            let interior_boost = if escaped { 0.88 } else { 1.0 };
            (base * interior_boost).clamp(0.0, 1.0) as f32
        }
    }
}

fn fractal_field_op(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let pattern = p.s("pattern").to_string();
    let mode = match p.s("mode") {
        "smooth" => Mode::Smooth,
        "orbit" => Mode::Orbit,
        _ => Mode::Filigree,
    };
    let (base_formula, def_center, def_span) = preset_params(&pattern, p.f("c_re"), p.f("c_im"));
    let formula = if p.is_set("c_re") || p.is_set("c_im") {
        let (re0, im0) = match base_formula {
            Formula::Julia(a, b) => (a, b),
            _ => (p.f("c_re"), p.f("c_im")),
        };
        Formula::Julia(
            if p.is_set("c_re") { p.f("c_re") } else { re0 },
            if p.is_set("c_im") { p.f("c_im") } else { im0 },
        )
    } else {
        base_formula
    };
    let center =
        if p.is_set("center") { crate::region::point(p.get("center"), "fractal_field: center")? } else { def_center };
    let zoom = p.f("zoom").max(0.1);
    let rot = p.angle("rotation");
    let t = p.f("progress").clamp(0.0, 1.0);
    let max_iter = ((p.i("iterations") as f64) * (0.08 + 0.92 * t)).round().clamp(4.0, 1000.0) as u32;
    let detail = p.f("detail").clamp(0.1, 8.0);

    let mut field = ctx.new_field();
    if field.width == 0 || field.height == 0 {
        return Err(Error::value("fractal_field: output grid is empty"));
    }

    let canvas = ctx.canvas;
    let short = canvas.w.min(canvas.h).max(1e-9);
    let cx_doc = canvas.x + canvas.w * 0.5;
    let cy_doc = canvas.y + canvas.h * 0.5;
    let span = def_span / zoom;
    // Document-space scale for resolution-independent filigree width (1/380 of the canvas short side).
    let ref_scale = span / 380.0;
    let (sr, cr) = rot.sin_cos();

    let ext = field.extent;
    let (fw, fh) = (field.width, field.height);
    let dx_doc = ext.w / fw as f64;
    let dy_doc = ext.h / fh as f64;

    // 2x2 rotated-grid supersampling for silky anti-aliased fractal filigree.
    const OFFSETS: [(f64, f64); 4] = [(0.25, 0.375), (0.75, 0.125), (0.125, 0.875), (0.625, 0.625)];

    doodla_core::par::rows_mut(&mut field.data, fw, |y, row| {
        let y_doc_base = ext.y + y as f64 * dy_doc;
        for (x, out) in row.iter_mut().enumerate() {
            let x_doc_base = ext.x + x as f64 * dx_doc;
            let mut sum = 0.0f32;
            for &(ox, oy) in &OFFSETS {
                let u = ((x_doc_base + ox * dx_doc) - cx_doc) / (0.5 * short) * span;
                let v = ((y_doc_base + oy * dy_doc) - cy_doc) / (0.5 * short) * span;
                let re = center[0] + u * cr - v * sr;
                let im = center[1] + u * sr + v * cr;
                sum += eval_sample(re, im, formula, mode, max_iter, ref_scale, detail);
            }
            *out = sum * 0.25;
        }
    });

    Ok(Value::Field(std::sync::Arc::new(field)))
}

#[cfg(test)]
mod tests {
    use super::*;
    use doodla_core::op::{Env, Registry, Target};

    #[test]
    fn all_fractal_field_patterns_and_modes_work() {
        let mut reg = Registry::new();
        reg.add(FRACTAL_FIELD);
        for pat in FRACTAL_PATTERNS {
            for mode in FRACTAL_MODES {
                let args = vec![
                    ("pattern".to_string(), Value::Str((*pat).to_string())),
                    ("mode".to_string(), Value::Str((*mode).to_string())),
                    ("iterations".to_string(), Value::Int(60)),
                ];
                let env = Env {
                    extent: doodla_core::Rect::new(0.0, 0.0, 64.0, 64.0),
                    canvas: doodla_core::Rect::new(0.0, 0.0, 64.0, 64.0),
                    density: 1.0,
                    ..Default::default()
                };
                let Value::Field(f) = reg.call("fractal_field", Target::None, args, env).unwrap() else {
                    panic!("expected Field")
                };
                assert_eq!((f.width, f.height), (64, 64));
                let min = f.data.iter().copied().fold(f32::INFINITY, f32::min);
                let max = f.data.iter().copied().fold(f32::NEG_INFINITY, f32::max);
                assert!(min >= 0.0 && max <= 1.0, "{pat}/{mode} out of range: {min}..{max}");
                assert!(max - min > 0.1, "{pat}/{mode} was flat");
            }
        }
    }
}
