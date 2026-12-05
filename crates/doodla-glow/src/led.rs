//! LED displays: a dot matrix sign and seven-segment digits.

use crate::beam::{GLOW, WHITEN, finish};
use crate::input;
use crate::light::{LightBuf, lin, scale3};
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::op::{OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Value};
use doodla_core::{Error, Layer, Result, par};

const REGION: ParamSpec = ParamSpec::new("region", ParamKind::Any, doodla_core::op::DefaultValue::None)
    .doc("(x, y, width, height) the display fills; default the whole layer.");

/// Paints `base` (linear, with opacity) under light into a layer pixel.
#[inline]
fn paint(px: &mut [f32], base: [f32; 3], op: f32) {
    if op <= 0.0 {
        return;
    }
    let a = px[3].clamp(0.0, 1.0);
    let na = op + a * (1.0 - op);
    for k in 0..3 {
        let under = if a > 0.0 { srgb_to_linear_fast((px[k] / a).clamp(0.0, 1.0)) * a } else { 0.0 };
        let v = (base[k] * op + under * (1.0 - op)) / na.max(1e-6);
        px[k] = linear_to_srgb_fast(v.clamp(0.0, 1.0)) * na;
    }
    px[3] = na;
}

/// Samples a source (a field of brightness, or a layer of colors) at a document point:
/// linear RGB times brightness.
enum Source {
    Field(std::sync::Arc<doodla_core::Field>),
    Layer(std::sync::Arc<Layer>),
}

impl Source {
    fn sample(&self, x: f64, y: f64, color: [f32; 3]) -> [f32; 3] {
        match self {
            Source::Field(f) => scale3(color, f.sample(x, y).clamp(0.0, 1.0)),
            Source::Layer(l) => {
                let gx = ((x - l.origin.0) * l.density - 0.5).clamp(0.0, (l.width - 1) as f64);
                let gy = ((y - l.origin.1) * l.density - 0.5).clamp(0.0, (l.height - 1) as f64);
                let (i, j) = (gx.round() as usize, gy.round() as usize);
                let p = l.pixel(i, j);
                let a = p[3].clamp(0.0, 1.0);
                if a <= 0.0 {
                    return [0.0; 3];
                }
                // Straight color, decoded, then weighted by coverage.
                [0, 1, 2].map(|k| srgb_to_linear_fast((p[k] / a).clamp(0.0, 1.0)) * a)
            }
        }
    }
}

// ---------------------------------------------------------------------------
// led_matrix

/// An LED dot matrix.
pub const LED_MATRIX: OpSpec = OpSpec {
    name: "led_matrix",
    family: "glow",
    kind: OpKind::Material,
    doc: "An LED dot-matrix display showing a source: a Field of brightness (such as text_field()) lights \
          the LEDs in one color; a Layer shows its own colors, as a full-color panel. Unlit LEDs show as \
          dark lenses on a black board.",
    params: &[
        ParamSpec::new("source", ParamKind::Any, doodla_core::op::DefaultValue::Required)
            .doc("What to show: a Field of brightness 0..1, or a Layer of colors."),
        ParamSpec::length("pitch", 10.0).range(1e-3, 1e6).sweep(4.0, 30.0).doc("Distance between LED centers."),
        ParamSpec::color("color", "#ff3a1c").doc("LED color for a Field source."),
        ParamSpec::float("size", 0.7).range(0.05, 1.0).sweep(0.3, 1.0).doc("LED diameter as a fraction of the pitch."),
        ParamSpec::choice("shape", &["round", "square"], "round").doc("Shape of each LED."),
        ParamSpec::int("levels", 0).range(0.0, 256.0).doc("Brightness steps (2 is plain on and off); 0 is smooth."),
        ParamSpec::float("brightness", 1.0).range(0.0, 50.0).sweep(0.2, 3.0).doc("How bright lit LEDs are."),
        ParamSpec::float("unlit", 0.05).range(0.0, 1.0).sweep(0.0, 0.3).doc("Faint glow of LEDs that are off."),
        ParamSpec::color("board", "#0b0b0c").doc("Color of the board between LEDs; none to leave the layer."),
        REGION,
        GLOW,
        ParamSpec::length("glow_radius", 25.0).range(0.0, 1e6).sweep(4.0, 80.0).doc("Reach of the halo."),
        WHITEN,
    ],
    run: led_matrix,
};

fn led_matrix(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let source = match p.get("source") {
        Value::Field(f) => Source::Field(f.clone()),
        Value::Layer(l) => Source::Layer(l.clone()),
        v => return Err(Error::type_(format!("led_matrix: source expects a Field or a Layer, got {}", v.type_name()))),
    };
    let region = input::rect(p.get("region"), "led_matrix: region")?;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let [rx, ry, rw, rh] = input::rect_px(region, layer);
    let pitch = p.len("pitch") as f32;
    if pitch < 0.75 {
        return Err(Error::value(
            "led_matrix: pitch is smaller than a pixel at this size; render larger or raise pitch",
        ));
    }
    let nx = (rw / pitch).floor().max(1.0) as usize;
    let ny = (rh / pitch).floor().max(1.0) as usize;
    if nx * ny > 4_000_000 {
        return Err(Error::value("led_matrix: too many LEDs; raise pitch"));
    }
    let ox = rx + (rw - nx as f32 * pitch) * 0.5;
    let oy = ry + (rh - ny as f32 * pitch) * 0.5;
    let color = lin(p.color("color"));
    let levels = p.i("levels").max(0) as f32;
    let bright = p.f("brightness") as f32;
    let (d, org) = (layer.density, layer.origin);
    // One value per LED: the source averaged over four points in its cell.
    let vals: Vec<[f32; 3]> = {
        let src = &source;
        par::map(ny, |j| {
            (0..nx)
                .map(|i| {
                    let mut acc = [0.0f32; 3];
                    for (sx, sy) in [(0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7)] {
                        let x = org.0 + ((ox + (i as f32 + sx) * pitch) as f64) / d;
                        let y = org.1 + ((oy + (j as f32 + sy) * pitch) as f64) / d;
                        let s = src.sample(x, y, color);
                        (0..3).for_each(|k| acc[k] += 0.25 * s[k]);
                    }
                    if levels >= 1.0 {
                        let m = acc[0].max(acc[1]).max(acc[2]);
                        if m > 0.0 {
                            let steps = (levels - 1.0).max(1.0);
                            let q = ((m * steps).round() / steps).min(1.0);
                            acc = scale3(acc, q / m);
                        }
                    }
                    acc
                })
                .collect::<Vec<_>>()
        })
        .into_iter()
        .flatten()
        .collect()
    };
    let rr = 0.5 * pitch * p.f("size") as f32;
    let inv_rr = 1.0 / rr.max(1e-6);
    let square = p.s("shape") == "square";
    let unlit = p.f("unlit") as f32;
    let board = if p.is_set("board") { Some(lin(p.color("board"))) } else { None };
    let board_srgb = board.map(|b| [linear_to_srgb_fast(b[0]), linear_to_srgb_fast(b[1]), linear_to_srgb_fast(b[2]), 1.0]);
    // Unlit lens: a faint, tinted dome.
    let hue = crate::light::hue_of(if matches!(source, Source::Field(_)) { color } else { [1.0, 0.9, 0.85] });
    let unlit_rgb = [unlit * hue[0] * 0.15, unlit * hue[1] * 0.15, unlit * hue[2] * 0.15];
    let lens_base = [0.005 + 0.01 * hue[0], 0.005 + 0.01 * hue[1], 0.005 + 0.01 * hue[2]];
    let lens_base_srgb = [
        linear_to_srgb_fast(lens_base[0]),
        linear_to_srgb_fast(lens_base[1]),
        linear_to_srgb_fast(lens_base[2]),
        1.0,
    ];
    let mut buf = LightBuf::new(w, h);
    let x0 = rx.floor().max(0.0) as usize;
    let x1 = ((rx + rw).ceil().max(0.0) as usize).min(w);
    let y0 = ry.floor().max(0.0) as usize;
    let y1 = ((ry + rh).ceil().max(0.0) as usize).min(h);
    buf.expand_bounds(x0, y0, x1, y1);
    let inv_pitch = 1.0 / pitch;
    let r_lim = rr + 0.5;
    let r_lim2 = r_lim * r_lim;
    let inv_spec_r = 1.0 / (0.3 * rr).max(1e-6);
    if y0 < y1 && x0 < x1 {
        let lay_slice = &mut layer.data[y0 * w * 4..y1 * w * 4];
        let emit_slice = &mut buf.data[y0 * w * 4..y1 * w * 4];
        // Single fused pass over rows y0..y1 writing both layer board/lenses and emission buffer.
        // Zip mutable slices of equal row count directly via Rayon-backed rows_mut on layer and
        // disjoint row slices of emit_slice.
        let emit_ptr = emit_slice.as_mut_ptr() as usize;
        let stride = w * 4;
        let vals_ref = &vals;
        par::rows_mut(lay_slice, stride, |ry_rel, lrow| {
            let y = y0 + ry_rel;
            // SAFETY: Each row index `ry_rel` is visited once; rows in `emit_slice` are disjoint.
            let erow = unsafe { std::slice::from_raw_parts_mut((emit_ptr as *mut f32).add(ry_rel * stride), stride) };
            // Pre-fill flat opaque board across x0..x1 when board is opaque.
            if let Some(bs) = board_srgb {
                for x in x0..x1 {
                    let o = x * 4;
                    lrow[o..o + 4].copy_from_slice(&bs);
                }
            }
            let py = y as f32 + 0.5;
            let jf = ((py - oy) * inv_pitch).floor();
            if jf < 0.0 || jf >= ny as f32 {
                return;
            }
            let j = jf as usize;
            let cy = oy + (jf + 0.5) * pitch;
            let dy = py - cy;
            if dy.abs() >= r_lim {
                return;
            }
            let dy2 = dy * dy;
            let hy = (dy + 0.35 * rr) * inv_spec_r;
            let hy2 = hy * hy;
            // Only visit LED columns overlapping x0..x1.
            let i_start = (((x0 as f32 + 0.5 - ox) * inv_pitch).floor().max(0.0) as usize).min(nx);
            let i_end = (((x1 as f32 - 0.5 - ox) * inv_pitch).floor().max(-1.0) + 1.0).clamp(0.0, nx as f32) as usize;
            let row_vals = &vals_ref[j * nx..(j + 1) * nx];
            for i in i_start..i_end {
                let cx = ox + (i as f32 + 0.5) * pitch;
                let lx0 = (cx - r_lim).floor().max(x0 as f32) as usize;
                let lx1 = ((cx + r_lim).ceil().max(0.0) as usize).min(x1);
                if lx0 >= lx1 {
                    continue;
                }
                let v = row_vals[i];
                let vr = v[0] * bright;
                let vg = v[1] * bright;
                let vb = v[2] * bright;
                for x in lx0..lx1 {
                    let dx = x as f32 + 0.5 - cx;
                    let dist = if square {
                        dx.abs().max(dy.abs())
                    } else {
                        let d2 = dx * dx + dy2;
                        if d2 >= r_lim2 {
                            continue;
                        }
                        d2.sqrt()
                    };
                    let cov = (r_lim - dist).clamp(0.0, 1.0);
                    if cov <= 0.0 {
                        continue;
                    }
                    let rn = (dist * inv_rr).min(1.0);
                    let prof = 0.7 + 0.6 * (1.0 - rn * rn);
                    let o = x * 4;
                    erow[o] = cov * (vr * prof + unlit_rgb[0]);
                    erow[o + 1] = cov * (vg * prof + unlit_rgb[1]);
                    erow[o + 2] = cov * (vb * prof + unlit_rgb[2]);
                    let hx = (dx + 0.35 * rr) * inv_spec_r;
                    let spec_r = (1.0 - (hx * hx + hy2)).max(0.0);
                    let spec = spec_r * spec_r * 0.06;
                    if let Some(b) = board {
                        if cov >= 1.0 && spec == 0.0 {
                            lrow[o..o + 4].copy_from_slice(&lens_base_srgb);
                        } else {
                            let inv_c = 1.0 - cov;
                            lrow[o] = linear_to_srgb_fast((b[0] * inv_c + (lens_base[0] + spec) * cov).clamp(0.0, 1.0));
                            lrow[o + 1] =
                                linear_to_srgb_fast((b[1] * inv_c + (lens_base[1] + spec) * cov).clamp(0.0, 1.0));
                            lrow[o + 2] =
                                linear_to_srgb_fast((b[2] * inv_c + (lens_base[2] + spec) * cov).clamp(0.0, 1.0));
                            lrow[o + 3] = 1.0;
                        }
                    } else {
                        let lens = [lens_base[0] + spec, lens_base[1] + spec, lens_base[2] + spec];
                        paint(&mut lrow[o..o + 4], lens, cov);
                    }
                }
            }
        });
    }
    finish(layer, buf, p.f("glow") as f32, p.len("glow_radius") as f32, 0.0, p.f("whiten") as f32);
    Ok(Value::None)
}

// ---------------------------------------------------------------------------
// seven_segment

/// Segments a..g lit for a character, as bits 0..6, or `None` if it has no form.
fn segments(c: char) -> Option<u8> {
    const A: u8 = 1;
    const B: u8 = 2;
    const C: u8 = 4;
    const D: u8 = 8;
    const E: u8 = 16;
    const F: u8 = 32;
    const G: u8 = 64;
    Some(match c {
        '0' | 'O' | 'D' => A | B | C | D | E | F,
        '1' | 'I' => B | C,
        '2' | 'Z' | 'z' => A | B | G | E | D,
        '3' => A | B | G | C | D,
        '4' => F | G | B | C,
        '5' | 'S' | 's' => A | F | G | C | D,
        '6' => A | F | G | E | D | C,
        '7' => A | B | C,
        '8' | 'B' => A | B | C | D | E | F | G,
        '9' | 'g' => A | B | C | D | F | G,
        'A' | 'a' => A | B | C | E | F | G,
        'b' => C | D | E | F | G,
        'C' => A | D | E | F,
        'c' => D | E | G,
        'd' => B | C | D | E | G,
        'E' | 'e' => A | D | E | F | G,
        'F' | 'f' => A | E | F | G,
        'G' => A | C | D | E | F,
        'H' => B | C | E | F | G,
        'h' => C | E | F | G,
        'i' => C,
        'J' | 'j' => B | C | D | E,
        'L' | 'l' => D | E | F,
        'n' | 'N' => C | E | G,
        'o' => C | D | E | G,
        'P' | 'p' => A | B | E | F | G,
        'q' | 'Q' => A | B | C | F | G,
        'r' | 'R' => E | G,
        't' | 'T' => D | E | F | G,
        'U' => B | C | D | E | F,
        'u' | 'v' | 'V' => C | D | E,
        'y' | 'Y' => B | C | D | F | G,
        '-' => G,
        '_' => D,
        '=' => D | G,
        '°' | '*' => A | B | F | G,
        ' ' => 0,
        _ => return None,
    })
}

/// One display cell: its lit segments, decimal point, or a colon.
#[derive(Clone, Copy)]
enum Cell {
    Digit(u8, bool),
    Colon,
}

fn cells(text: &str) -> Vec<Cell> {
    let mut out: Vec<Cell> = Vec::new();
    for c in text.chars() {
        match c {
            '.' | ',' => match out.last_mut() {
                Some(Cell::Digit(_, dp)) if !*dp => *dp = true,
                _ => out.push(Cell::Digit(0, true)),
            },
            ':' => out.push(Cell::Colon),
            c => out.push(Cell::Digit(segments(c).unwrap_or(0), false)),
        }
    }
    out
}

/// Distance to an elongated hexagon (a display segment) centered at the origin along
/// x, with half-length `hl` to its points and half-thickness `hw`. Negative inside.
#[inline]
fn hex(u: f32, v: f32, hl: f32, hw: f32) -> f32 {
    let (u, v) = (u.abs(), v.abs());
    (v - hw).max((u + v - hl) * std::f32::consts::FRAC_1_SQRT_2)
}

/// Seven-segment digits.
pub const SEVEN_SEGMENT: OpSpec = OpSpec {
    name: "seven_segment",
    family: "glow",
    kind: OpKind::Material,
    doc: "Seven-segment LED digits, as on a clock, a meter or a scoreboard: 0-9, A-F and the letters the \
          segments can form, '-', '.', ':'. Unlit segments stay faintly visible.",
    params: &[
        ParamSpec::str("text", "").required().doc("What to show; '.' lights the previous digit's point."),
        ParamSpec::length("x", 0.0).range(-1e9, 1e9).doc("Left edge of the first digit."),
        ParamSpec::length("y", 0.0).range(-1e9, 1e9).doc("Top edge of the digits."),
        ParamSpec::length("size", 100.0).range(1e-3, 1e9).sweep(20.0, 300.0).doc("Height of a digit."),
        ParamSpec::color("color", "#ff2d1a").doc("Color of the lit segments."),
        ParamSpec::float("thickness", 0.13)
            .range(0.03, 0.3)
            .sweep(0.06, 0.22)
            .doc("Segment thickness as a fraction of the height."),
        ParamSpec::float("slant", 0.1).range(-1.0, 1.0).sweep(0.0, 0.25).doc("Forward lean of the digits."),
        ParamSpec::float("spacing", 0.22).range(0.0, 5.0).doc("Gap between digits, as a fraction of the height."),
        ParamSpec::float("brightness", 1.0).range(0.0, 50.0).sweep(0.2, 3.0).doc("How bright lit segments are."),
        ParamSpec::float("unlit", 0.06).range(0.0, 1.0).sweep(0.0, 0.3).doc("Faint glow of segments that are off."),
        GLOW,
        ParamSpec::length("glow_radius", 30.0).range(0.0, 1e6).sweep(4.0, 100.0).doc("Reach of the halo."),
        WHITEN,
    ],
    run: seven_segment,
};

fn seven_segment(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let cells = cells(p.s("text"));
    if cells.len() > 10_000 {
        return Err(Error::value("seven_segment: text is too long"));
    }
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let d = layer.density as f32;
    let hgt = p.len("size") as f32;
    let x0 = (p.f("x") - layer.origin.0) as f32 * d;
    let y0 = (p.f("y") - layer.origin.1) as f32 * d;
    let slant = p.f("slant") as f32;
    let hw = 0.5 * p.f("thickness") as f32 * hgt;
    let wd = 0.56 * hgt;
    let gap = (0.12 * hw).max(0.6);
    let adv = wd + p.f("spacing") as f32 * hgt;
    let colon_adv = 0.35 * hgt;
    // Left edge of every cell.
    let mut lefts = Vec::with_capacity(cells.len());
    let mut pen = x0;
    for c in &cells {
        lefts.push(pen);
        pen += if matches!(c, Cell::Colon) { colon_adv } else { adv };
    }
    let color = lin(p.color("color"));
    let bright = p.f("brightness") as f32;
    let unlit = p.f("unlit") as f32;
    // Segment geometry: (center x, center y, horizontal?, half-length to the points).
    let (xl, xr) = (hw, wd - hw);
    let (yt, ym, yb) = (hw, 0.5 * hgt, hgt - hw);
    let hlen = 0.5 * (xr - xl) - gap;
    let vlen = 0.5 * (ym - yt) - gap;
    let segs: [(f32, f32, bool, f32); 7] = [
        (0.5 * wd, yt, true, hlen),
        (xr, 0.5 * (yt + ym), false, vlen),
        (xr, 0.5 * (ym + yb), false, vlen),
        (0.5 * wd, yb, true, hlen),
        (xl, 0.5 * (ym + yb), false, vlen),
        (xl, 0.5 * (yt + ym), false, vlen),
        (0.5 * wd, ym, true, hlen),
    ];
    let lean = |yl: f32| slant * (hgt - yl);
    let reach = pen + slant.abs() * hgt + hgt;
    let (bx0, bx1) =
        ((x0 - hgt * 0.2 - slant.abs() * hgt).floor().max(0.0) as usize, (reach.ceil().max(0.0) as usize).min(w));
    let (by0, by1) = ((y0 - 2.0).floor().max(0.0) as usize, ((y0 + hgt + 2.0).ceil().max(0.0) as usize).min(h));
    let mut buf = LightBuf::new(w, h);
    buf.expand_bounds(bx0, by0, bx1, by1);
    let cells_ref = &cells;
    let lefts_ref = &lefts;
    if by0 < by1 && bx0 < bx1 {
        let slice = &mut buf.data[by0 * w * 4..by1 * w * 4];
        par::rows_mut(slice, w * 4, |rel_y, row| {
            let y = by0 + rel_y;
            let yl = y as f32 + 0.5 - y0;
            for x in bx0..bx1 {
                // Undo the lean, then find the cell.
                let xs = x as f32 + 0.5 - lean(yl);
                let ci = match lefts_ref.partition_point(|&l| l <= xs) {
                    0 => continue,
                    k => k - 1,
                };
                let xl_cell = xs - lefts_ref[ci];
                let mut lit = 0.0f32;
                let mut dim = 0.0f32;
                match cells_ref[ci] {
                    Cell::Colon => {
                        for cy in [0.33 * hgt, 0.67 * hgt] {
                            let dd = ((xl_cell - 0.12 * hgt).powi(2) + (yl - cy).powi(2)).sqrt() - hw * 1.05;
                            lit = lit.max((0.5 - dd).clamp(0.0, 1.0));
                        }
                    }
                    Cell::Digit(bits, dp) => {
                        for (k, &(cx, cy, horiz, hl)) in segs.iter().enumerate() {
                            let (u, v) = if horiz { (xl_cell - cx, yl - cy) } else { (yl - cy, xl_cell - cx) };
                            let dist = hex(u, v, hl, hw);
                            let cov = (0.5 - dist).clamp(0.0, 1.0);
                            if cov <= 0.0 {
                                continue;
                            }
                            // Lit segments are a touch hotter along their spine.
                            let inner = (-dist / hw).clamp(0.0, 1.0);
                            if bits & (1 << k) != 0 {
                                lit = lit.max(cov * (0.75 + 0.45 * inner));
                            } else {
                                dim = dim.max(cov);
                            }
                        }
                        let dd = ((xl_cell - (wd + 0.09 * hgt)).powi(2) + (yl - yb).powi(2)).sqrt() - hw * 1.1;
                        let cov = (0.5 - dd).clamp(0.0, 1.0);
                        if dp { lit = lit.max(cov) } else { dim = dim.max(cov) }
                    }
                }
                if lit > 0.0 || dim > 0.0 {
                    let e = lit * bright + dim * unlit * 0.5;
                    let o = x * 4;
                    row[o] = color[0] * e;
                    row[o + 1] = color[1] * e;
                    row[o + 2] = color[2] * e;
                }
            }
        });
    }
    finish(layer, buf, p.f("glow") as f32, p.len("glow_radius") as f32, 0.0, p.f("whiten") as f32);
    Ok(Value::None)
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::register;
    use doodla_core::Color;
    use doodla_core::op::{Env, Registry, Target};
    use std::sync::Arc;

    fn call(op: &str, l: &mut Layer, args: Vec<(&str, Value)>) {
        let mut reg = Registry::new();
        register(&mut reg);
        let args = args.into_iter().map(|(k, v)| (k.to_string(), v)).collect();
        reg.call(op, Target::Layer(l), args, Env::default()).unwrap();
    }

    #[test]
    fn eight_lights_every_segment_and_one_only_two() {
        assert_eq!(segments('8'), Some(127));
        assert_eq!(segments('1').unwrap().count_ones(), 2);
        let c = cells("12.5:0");
        assert_eq!(c.len(), 5);
        assert!(matches!(c[1], Cell::Digit(_, true)));
        assert!(matches!(c[3], Cell::Colon));
    }

    #[test]
    fn a_seven_segment_one_lights_the_right_side_only() {
        let mut l = Layer::filled(80, 120, 1.0, Color::BLACK);
        call(
            "seven_segment",
            &mut l,
            vec![
                ("text", Value::Str("1".into())),
                ("x", Value::Float(10.0)),
                ("y", Value::Float(10.0)),
                ("slant", Value::Float(0.0)),
                ("glow", Value::Float(0.0)),
                ("size", Value::Float(100.0)),
            ],
        );
        // Right vertical (b) lit, left vertical (f) only faint.
        let right = l.pixel(10 + 49, 35)[0];
        let left = l.pixel(10 + 7, 35)[0];
        assert!(right > 0.6 && left < 0.3, "{right} {left}");
    }

    #[test]
    fn an_led_matrix_lights_where_the_field_is() {
        let mut l = Layer::filled(100, 50, 1.0, Color::BLACK);
        let mut f = doodla_core::Field::new(100, 50, doodla_core::Rect::new(0.0, 0.0, 100.0, 50.0));
        for y in 0..50 {
            for x in 0..50 {
                f.data[y * 100 + x] = 1.0;
            }
        }
        call(
            "led_matrix",
            &mut l,
            vec![("source", Value::Field(Arc::new(f))), ("pitch", Value::Float(10.0)), ("glow", Value::Float(0.0))],
        );
        assert!(l.pixel(25, 25)[0] > 0.7, "{:?}", l.pixel(25, 25));
        assert!(l.pixel(75, 25)[0] < 0.3, "{:?}", l.pixel(75, 25));
        // Between LEDs the board is dark.
        assert!(l.pixel(30, 30)[0] < 0.2, "{:?}", l.pixel(30, 30));
    }
}
