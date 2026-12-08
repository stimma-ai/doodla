//! LED displays: a dot matrix sign and seven-segment digits.

use crate::beam::{GLOW, LINEAR, WHITEN, color3, finish, finish_args, glow_reach};
use crate::input;
use crate::light::{LightBuf, lin, scale3};
use doodla_core::color::{linear_to_srgb_fast, srgb_to_linear_fast};
use doodla_core::op::{MAX_PIXELS, OpCtx, OpKind, OpSpec, ParamKind, ParamSpec, Params, Reach, Registry, Value};
use doodla_core::{Error, Layer, Result, par};

const REGION: ParamSpec = ParamSpec::new("region", ParamKind::Any, doodla_core::op::DefaultValue::None)
    .doc("(x, y, width, height) the display fills; default the whole document.");

/// Paints `base` (linear, with opacity) under light into a layer pixel.
#[inline]
pub(crate) fn paint(px: &mut [f32], base: [f32; 3], op: f32) {
    if !(op > 0.0) {
        return;
    }
    let op = op.min(1.0);
    let a = px[3].clamp(0.0, 1.0);
    let na = op + a * (1.0 - op);
    for k in 0..3 {
        let under = if a > 0.0 { srgb_to_linear_fast(px[k] / a) * a } else { 0.0 };
        let v = (base[k] * op + under * (1.0 - op)) / na.max(1e-6);
        px[k] = linear_to_srgb_fast(v) * na;
    }
    px[3] = na;
}

/// A number from a source, with anything that is not a number read as dark.
#[inline]
fn unit(v: f32) -> f32 {
    if v.is_finite() { v.clamp(0.0, 1.0) } else { 0.0 }
}

/// Samples a source (a field of brightness, a layer of colors, or lettering) for one
/// LED: linear RGB times brightness.
pub(crate) enum Source {
    Field(std::sync::Arc<doodla_core::Field>),
    Layer(std::sync::Arc<Layer>),
    /// Lettering in the dot font: lit columns (7-bit masks), the LED column of the first,
    /// and the LED row of the top.
    Text {
        cols: Vec<u8>,
        x0: i64,
        row0: i64,
    },
}

impl Source {
    /// Reads `v` as a source, or `None` when it is not one.
    pub(crate) fn from_value(v: &Value) -> Option<Self> {
        match v {
            Value::Field(f) => Some(Source::Field(f.clone())),
            Value::Layer(l) => Some(Source::Layer(l.clone())),
            _ => None,
        }
    }

    /// Linear color times brightness at document point `(x, y)`, for LED `(i, j)`.
    pub(crate) fn sample(&self, x: f64, y: f64, i: i64, j: i64, color: [f32; 3], linear: bool) -> [f32; 3] {
        match self {
            Source::Field(f) => {
                if f.width == 0 || f.height == 0 {
                    return [0.0; 3];
                }
                scale3(color, unit(f.sample(x, y)))
            }
            Source::Layer(l) => {
                if l.width == 0 || l.height == 0 {
                    return [0.0; 3];
                }
                let gx = ((x - l.origin.0) * l.density - 0.5).clamp(0.0, (l.width - 1) as f64);
                let gy = ((y - l.origin.1) * l.density - 0.5).clamp(0.0, (l.height - 1) as f64);
                let (i, j) = (gx.round() as usize, gy.round() as usize);
                let p = l.pixel(i, j);
                let a = unit(p[3]);
                if a <= 0.0 {
                    return [0.0; 3];
                }
                // Straight color, decoded, then weighted by coverage.
                [0, 1, 2].map(|k| {
                    let c = unit(p[k] / a);
                    (if linear { srgb_to_linear_fast(c) } else { c }) * a
                })
            }
            Source::Text { cols, x0, row0 } => {
                let (c, r) = (i - x0, j - row0);
                let lit = c >= 0 && (c as usize) < cols.len() && (0..7).contains(&r) && cols[c as usize] >> r & 1 == 1;
                if lit { color } else { [0.0; 3] }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// The dot font

/// Rows of a 5 x 7 dot glyph, top first, each five `0`/`1` columns.
fn dot_glyph(c: char) -> Option<&'static str> {
    Some(match c.to_ascii_uppercase() {
        'A' => "01110 10001 10001 11111 10001 10001 10001",
        'B' => "11110 10001 10001 11110 10001 10001 11110",
        'C' => "01110 10001 10000 10000 10000 10001 01110",
        'D' => "11110 10001 10001 10001 10001 10001 11110",
        'E' => "11111 10000 10000 11110 10000 10000 11111",
        'F' => "11111 10000 10000 11110 10000 10000 10000",
        'G' => "01110 10001 10000 10111 10001 10001 01111",
        'H' => "10001 10001 10001 11111 10001 10001 10001",
        'I' => "01110 00100 00100 00100 00100 00100 01110",
        'J' => "00111 00010 00010 00010 00010 10010 01100",
        'K' => "10001 10010 10100 11000 10100 10010 10001",
        'L' => "10000 10000 10000 10000 10000 10000 11111",
        'M' => "10001 11011 10101 10101 10001 10001 10001",
        'N' => "10001 10001 11001 10101 10011 10001 10001",
        'O' => "01110 10001 10001 10001 10001 10001 01110",
        'P' => "11110 10001 10001 11110 10000 10000 10000",
        'Q' => "01110 10001 10001 10001 10101 10010 01101",
        'R' => "11110 10001 10001 11110 10100 10010 10001",
        'S' => "01111 10000 10000 01110 00001 00001 11110",
        'T' => "11111 00100 00100 00100 00100 00100 00100",
        'U' => "10001 10001 10001 10001 10001 10001 01110",
        'V' => "10001 10001 10001 10001 10001 01010 00100",
        'W' => "10001 10001 10001 10101 10101 10101 01010",
        'X' => "10001 10001 01010 00100 01010 10001 10001",
        'Y' => "10001 10001 01010 00100 00100 00100 00100",
        'Z' => "11111 00001 00010 00100 01000 10000 11111",
        '0' => "01110 10001 10011 10101 11001 10001 01110",
        '1' => "00100 01100 00100 00100 00100 00100 01110",
        '2' => "01110 10001 00001 00010 00100 01000 11111",
        '3' => "11111 00010 00100 00010 00001 10001 01110",
        '4' => "00010 00110 01010 10010 11111 00010 00010",
        '5' => "11111 10000 11110 00001 00001 10001 01110",
        '6' => "00110 01000 10000 11110 10001 10001 01110",
        '7' => "11111 00001 00010 00100 01000 01000 01000",
        '8' => "01110 10001 10001 01110 10001 10001 01110",
        '9' => "01110 10001 10001 01111 00001 00010 01100",
        '!' => "00100 00100 00100 00100 00100 00000 00100",
        '"' => "01010 01010 00000 00000 00000 00000 00000",
        '\'' => "00100 00100 00000 00000 00000 00000 00000",
        ',' => "00000 00000 00000 00000 01100 00100 01000",
        '-' => "00000 00000 00000 01110 00000 00000 00000",
        '.' => "00000 00000 00000 00000 00000 01100 01100",
        '/' => "00000 00001 00010 00100 01000 10000 00000",
        ':' => "00000 01100 01100 00000 01100 01100 00000",
        ';' => "00000 01100 01100 00000 01100 00100 01000",
        '?' => "01110 10001 00001 00010 00100 00000 00100",
        '+' => "00000 00100 00100 11111 00100 00100 00000",
        '=' => "00000 00000 11111 00000 11111 00000 00000",
        '(' => "00010 00100 01000 01000 01000 00100 00010",
        ')' => "01000 00100 00010 00010 00010 00100 01000",
        '*' => "00000 00100 10101 01110 10101 00100 00000",
        '#' => "01010 01010 11111 01010 11111 01010 01010",
        '$' => "00100 01111 10100 01110 00101 11110 00100",
        '%' => "11000 11001 00010 00100 01000 10011 00011",
        '&' => "01100 10010 10100 01000 10101 10010 01101",
        '@' => "01110 10001 00001 01101 10101 10101 01110",
        '<' => "00010 00100 01000 10000 01000 00100 00010",
        '>' => "01000 00100 00010 00001 00010 00100 01000",
        '_' => "00000 00000 00000 00000 00000 00000 11111",
        _ => return None,
    })
}

/// `text` in the dot font as columns of 7-bit masks (bit 0 the top row), glyphs
/// trimmed to their lit columns and separated by one dark column; a space is three.
pub(crate) fn dot_text(text: &str) -> Vec<u8> {
    let mut out: Vec<u8> = Vec::new();
    for c in text.chars() {
        if c == ' ' {
            out.extend([0, 0, 0]);
            continue;
        }
        let rows = dot_glyph(c).or_else(|| dot_glyph('?')).unwrap_or("");
        let mut cols = [0u8; 5];
        for (r, row) in rows.split(' ').enumerate() {
            for (k, b) in row.bytes().enumerate().take(5) {
                if b == b'1' {
                    cols[k] |= 1 << r;
                }
            }
        }
        let lo = cols.iter().position(|&m| m != 0).unwrap_or(0);
        let hi = cols.iter().rposition(|&m| m != 0).map_or(lo, |i| i + 1);
        if !out.is_empty() && out.last() != Some(&0) {
            out.push(0);
        }
        out.extend_from_slice(&cols[lo..hi]);
    }
    out
}

// ---------------------------------------------------------------------------
// led_matrix

/// An LED dot matrix.
pub const LED_MATRIX: OpSpec = OpSpec {
    name: "led_matrix",
    family: "glow",
    kind: OpKind::Material,
    doc: "An LED dot-matrix display showing a source: a Field of brightness (such as text_field()) lights \
          the LEDs in one color; a Layer shows its own colors, as a full-color panel; text= writes in a \
          classic 5 x 7 dot font, sized to the display's height, and scroll= runs it past as a ticker. \
          Unlit LEDs show as dark lenses on a black board.\n\n\
          Examples:\n\
          p.background(0); p.led_matrix(text=\"OPEN 24 HOURS\", region=(0, 400, 1000, 160))\n\
          p.led_matrix(text=\"NEXT TRAIN 4 MIN\", region=(0, 400, 1000, 120), scroll=12, t=t, color=\"#ffb000\")\n\
          p.led_matrix(dd.text_field(\"LED\", 500, 600, font_size=400, align=\"center\"), pitch=12)",
    params: &[
        ParamSpec::new("source", ParamKind::Any, doodla_core::op::DefaultValue::None)
            .doc("What to show: a Field of brightness 0..1, or a Layer of colors (or text= instead)."),
        ParamSpec::str("text", "").doc("Text to show in the dot font instead of a source."),
        ParamSpec::float("scroll", 0.0)
            .range(-1e6, 1e6)
            .sweep(0.0, 30.0)
            .doc("With text=: LEDs per second the text moves left, entering from the right; 0 holds it centered."),
        ParamSpec::float("t", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .sweep(0.0, 10.0)
            .doc("Time in seconds; moves scrolling text."),
        ParamSpec::length("pitch", 10.0)
            .optional()
            .range(1e-3, 1e6)
            .sweep(4.0, 30.0)
            .doc("Distance between LED centers; default 10, or with text= the height of the display over 9."),
        ParamSpec::color("color", "#ff3a1c").doc("LED color for a Field source or text."),
        ParamSpec::float("diameter_fraction", 0.7)
            .range(0.05, 1.0)
            .sweep(0.3, 1.0)
            .doc("LED diameter as a fraction of the pitch."),
        ParamSpec::choice("shape", &["round", "square"], "round").doc("Shape of each LED."),
        ParamSpec::int("levels", 0).range(0.0, 256.0).doc("Brightness steps (2 is plain on and off); 0 is smooth."),
        ParamSpec::float("brightness", 1.0).range(0.0, 50.0).sweep(0.2, 3.0).doc("How bright lit LEDs are."),
        ParamSpec::float("unlit", 0.05).range(0.0, 1.0).sweep(0.0, 0.3).doc("Faint glow of LEDs that are off."),
        ParamSpec::color("board", "#0b0b0c").doc("Color of the board between LEDs; none to leave the layer."),
        REGION,
        GLOW,
        ParamSpec::length("glow_radius", 25.0).range(0.0, 1e6).sweep(4.0, 80.0).doc("Reach of the halo."),
        WHITEN,
        LINEAR,
    ],
    run: led_matrix,
};

/// Below this pitch in pixels, single LEDs cannot be drawn: each pixel shows the
/// average of its LED cell instead (the same brightness, without the dots).
const FINE_PITCH: f64 = 2.0;

fn led_matrix(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let fin = finish_args(ctx, p, 0.0)?;
    let text = p.s("text");
    let region = input::rect(p.get("region"), "led_matrix: region")?;
    let canvas = ctx.canvas;
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let [rx, ry, rw, rh] = input::rect_px(region, canvas, layer);
    let pitch = if p.is_set("pitch") {
        p.len("pitch")
    } else if !text.is_empty() {
        rh / 9.0
    } else {
        10.0 * layer.density
    };
    let nxf = (rw / pitch).floor().max(1.0);
    let nyf = (rh / pitch).floor().max(1.0);
    let fine = pitch < FINE_PITCH;
    let (nx, ny) = if fine {
        // Only the grid's size is needed; no per-LED storage.
        (
            doodla_core::op::check_count_f64("led_matrix", "LEDs across", nxf, usize::MAX >> 16)?,
            doodla_core::op::check_count_f64("led_matrix", "LEDs down", nyf, usize::MAX >> 16)?,
        )
    } else {
        let nx = doodla_core::op::check_count_f64("led_matrix", "LEDs across", nxf, MAX_PIXELS)?;
        let ny = doodla_core::op::check_count_f64("led_matrix", "LEDs down", nyf, MAX_PIXELS)?;
        doodla_core::op::check_grid("led_matrix", "LEDs", nx, ny, MAX_PIXELS)?;
        (nx, ny)
    };
    let source = match (Source::from_value(p.get("source")), text.is_empty()) {
        (Some(s), true) => s,
        (None, false) => {
            if text.chars().count() > crate::font::MAX_TEXT {
                return Err(Error::value("led_matrix: text is too long"));
            }
            let cols = dot_text(text);
            let tw = cols.len() as i64;
            let n = nx.min(i64::MAX as usize >> 2) as i64;
            let scroll = p.f("scroll");
            let x0 = if scroll != 0.0 {
                let period = (tw + n).max(1);
                let k = ((p.f_or("t", 0.0) * scroll).floor() as i64).rem_euclid(period);
                n - k
            } else if tw <= n {
                (n - tw) / 2
            } else {
                1
            };
            Source::Text { cols, x0, row0: ((ny.min(1 << 40) as i64) - 7) / 2 }
        }
        (Some(_), false) => return Err(Error::type_("led_matrix: give a source or text, not both")),
        (None, true) => {
            return Err(Error::type_(format!(
                "led_matrix: source expects a Field or a Layer, got {}; or give text=",
                p.get("source").type_name()
            )));
        }
    };
    // The grid is centered in the region, in document pixels.
    let ox = rx + (rw - nxf * pitch) * 0.5;
    let oy = ry + (rh - nyf * pitch) * 0.5;
    let color = color3(p.color("color"), fin.linear);
    let levels = p.i("levels").max(0) as f32;
    let bright = p.f("brightness") as f32;
    let (d, org) = (layer.density, layer.origin);
    let src = &source;
    // One value per LED: the source averaged over four points in its cell.
    let led_value = |i: i64, j: i64| -> [f32; 3] {
        let mut acc = [0.0f32; 3];
        for (sx, sy) in [(0.3, 0.3), (0.7, 0.3), (0.3, 0.7), (0.7, 0.7)] {
            let x = org.0 + (ox + (i as f64 + sx) * pitch) / d;
            let y = org.1 + (oy + (j as f64 + sy) * pitch) / d;
            let s = src.sample(x, y, i, j, color, fin.linear);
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
    };
    let size = p.f("diameter_fraction") as f32;
    let pitch_f = pitch as f32;
    let rr = 0.5 * pitch_f * size;
    let inv_rr = 1.0 / rr.max(1e-6);
    let square = p.s("shape") == "square";
    let unlit = p.f("unlit") as f32;
    let board = p.is_set("board").then(|| {
        let c = p.color("board");
        (lin(doodla_core::Color { a: 1.0, ..c }), c.a.clamp(0.0, 1.0))
    });
    let opaque_board = board.filter(|b| b.1 >= 1.0).map(|b| b.0);
    let board_srgb =
        opaque_board.map(|b| [linear_to_srgb_fast(b[0]), linear_to_srgb_fast(b[1]), linear_to_srgb_fast(b[2]), 1.0]);
    // Unlit lens: a faint, tinted dome.
    let hue = crate::light::hue_of(if matches!(source, Source::Layer(_)) { [1.0, 0.9, 0.85] } else { color });
    let unlit_rgb = [unlit * hue[0] * 0.15, unlit * hue[1] * 0.15, unlit * hue[2] * 0.15];
    let lens_base = [0.005 + 0.01 * hue[0], 0.005 + 0.01 * hue[1], 0.005 + 0.01 * hue[2]];
    let lens_base_srgb =
        [linear_to_srgb_fast(lens_base[0]), linear_to_srgb_fast(lens_base[1]), linear_to_srgb_fast(lens_base[2]), 1.0];
    let mut buf = LightBuf::try_like(layer, "led_matrix")?;
    let clampx = |v: f64| v.clamp(0.0, w as f64) as usize;
    let clampy = |v: f64| v.clamp(0.0, h as f64) as usize;
    let (x0, x1) = (clampx(rx.floor()), clampx((rx + rw).ceil()));
    let (y0, y1) = (clampy(ry.floor()), clampy((ry + rh).ceil()));
    if y0 >= y1 || x0 >= x1 {
        finish(layer, buf, &fin);
        return Ok(Value::None);
    }
    buf.expand_bounds(x0, y0, x1, y1);
    let stride = w * 4;
    let emit_slice = &mut buf.data[y0 * stride..y1 * stride];
    let emit_ptr = emit_slice.as_mut_ptr() as usize;
    let lay_slice = &mut layer.data[y0 * stride..y1 * stride];
    let (oxf, oyf) = (ox as f32, oy as f32);

    if fine {
        // Each pixel shows the mean of its LED cell: lens and board mixed by the LED's
        // share of the cell, and the LED's light spread over the cell.
        let area = if square { 4.0 * rr * rr } else { std::f32::consts::PI * rr * rr };
        let fill = (area / (pitch_f * pitch_f)).min(1.0);
        par::rows_mut(lay_slice, stride, |ry_rel, lrow| {
            let y = y0 + ry_rel;
            // SAFETY: each row index `ry_rel` is visited once; rows of `emit_slice` are disjoint.
            let erow = unsafe { std::slice::from_raw_parts_mut((emit_ptr as *mut f32).add(ry_rel * stride), stride) };
            let j = ((y as f64 + 0.5 - oy) / pitch).floor();
            for x in x0..x1 {
                let i = ((x as f64 + 0.5 - ox) / pitch).floor();
                let o = x * 4;
                let inside = i >= 0.0 && j >= 0.0 && i < nxf && j < nyf;
                if let Some((b, ba)) = board {
                    let mix = if inside { [0, 1, 2].map(|k| b[k] * (1.0 - fill) + lens_base[k] * fill) } else { b };
                    paint(&mut lrow[o..o + 4], mix, ba.max(if inside { fill } else { 0.0 }));
                } else if inside {
                    paint(&mut lrow[o..o + 4], lens_base, fill);
                }
                if inside {
                    let v = led_value(i as i64, j as i64);
                    for k in 0..3 {
                        erow[o + k] = fill * (v[k] * bright + unlit_rgb[k]);
                    }
                }
            }
        });
        finish(layer, buf, &fin);
        return Ok(Value::None);
    }

    let vals: Vec<[f32; 3]> = par::map(ny, |j| (0..nx).map(|i| led_value(i as i64, j as i64)).collect::<Vec<_>>())
        .into_iter()
        .flatten()
        .collect();
    let inv_pitch = 1.0 / pitch_f;
    let r_lim = rr + 0.5;
    let r_lim2 = r_lim * r_lim;
    let inv_spec_r = 1.0 / (0.3 * rr).max(1e-6);
    let vals_ref = &vals;
    par::rows_mut(lay_slice, stride, |ry_rel, lrow| {
        let y = y0 + ry_rel;
        // SAFETY: each row index `ry_rel` is visited once; rows of `emit_slice` are disjoint.
        let erow = unsafe { std::slice::from_raw_parts_mut((emit_ptr as *mut f32).add(ry_rel * stride), stride) };
        if let Some((b, ba)) = board {
            for x in x0..x1 {
                let o = x * 4;
                match board_srgb {
                    Some(bs) => lrow[o..o + 4].copy_from_slice(&bs),
                    None => paint(&mut lrow[o..o + 4], b, ba),
                }
            }
        }
        let py = y as f32 + 0.5;
        let jf = ((py - oyf) * inv_pitch).floor();
        if jf < 0.0 || jf >= ny as f32 {
            return;
        }
        let j = jf as usize;
        let cy = oyf + (jf + 0.5) * pitch_f;
        let dy = py - cy;
        if dy.abs() >= r_lim {
            return;
        }
        let dy2 = dy * dy;
        let hy = (dy + 0.35 * rr) * inv_spec_r;
        let hy2 = hy * hy;
        // Only visit LED columns overlapping x0..x1.
        let i_start = (((x0 as f32 + 0.5 - oxf) * inv_pitch).floor().max(0.0) as usize).min(nx);
        let i_end = (((x1 as f32 - 0.5 - oxf) * inv_pitch).floor().max(-1.0) + 1.0).clamp(0.0, nx as f32) as usize;
        let row_vals = &vals_ref[j * nx..(j + 1) * nx];
        for i in i_start..i_end {
            let cx = oxf + (i as f32 + 0.5) * pitch_f;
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
                if let Some(b) = opaque_board {
                    if cov >= 1.0 && spec == 0.0 {
                        lrow[o..o + 4].copy_from_slice(&lens_base_srgb);
                    } else {
                        let inv_c = 1.0 - cov;
                        for k in 0..3 {
                            lrow[o + k] =
                                linear_to_srgb_fast((b[k] * inv_c + (lens_base[k] + spec) * cov).clamp(0.0, 1.0));
                        }
                        lrow[o + 3] = 1.0;
                    }
                } else {
                    let lens = [lens_base[0] + spec, lens_base[1] + spec, lens_base[2] + spec];
                    paint(&mut lrow[o..o + 4], lens, cov);
                }
            }
        }
    });
    finish(layer, buf, &fin);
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
          segments can form, '-', '.', ':'. Unlit segments stay faintly visible. Without x, y and size the \
          digits are fitted to the document and centered.\n\n\
          Examples:\n\
          p.background(0); p.seven_segment(\"12:45\")  # a clock filling the document\n\
          p.seven_segment(\"88.8\", x=40, y=300, height=200, color=\"#3cff6a\")",
    params: &[
        ParamSpec::str("text", "").required().doc("What to show; '.' lights the previous digit's point."),
        ParamSpec::length("x", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .geo(doodla_core::op::Geo::X)
            .doc("Left edge of the first digit; default centered on the document."),
        ParamSpec::length("y", 0.0)
            .optional()
            .range(-1e9, 1e9)
            .geo(doodla_core::op::Geo::Y)
            .doc("Top edge of the digits; default centered."),
        ParamSpec::length("height", 100.0)
            .optional()
            .range(1e-3, 1e9)
            .sweep(20.0, 300.0)
            .doc("Height of a digit; default as large as fits the document."),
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
        LINEAR,
    ],
    run: seven_segment,
};

fn seven_segment(ctx: &mut OpCtx, p: &Params) -> Result<Value> {
    let fin = finish_args(ctx, p, 0.0)?;
    let cells = cells(p.s("text"));
    if cells.len() > 10_000 {
        return Err(Error::value("seven_segment: text is too long"));
    }
    // Fit to the document unless placed: widths in digit heights.
    let spacing_f = p.f("spacing");
    let slant_f = p.f("slant").abs();
    let units: f64 = cells.iter().map(|c| if matches!(c, Cell::Colon) { 0.35 } else { 0.56 + spacing_f }).sum::<f64>()
        - if cells.is_empty() { 0.0 } else { spacing_f }
        + slant_f
        + 0.1;
    let canvas = ctx.canvas;
    let size_doc = if p.is_set("height") {
        p.f("height")
    } else {
        (0.84 * canvas.w / units.max(0.1)).min(0.6 * canvas.h).max(1e-3)
    };
    let x_doc = if p.is_set("x") {
        p.f("x")
    } else {
        canvas.x + 0.5 * (canvas.w - units * size_doc) + slant_f * size_doc * 0.5
    };
    let y_doc = if p.is_set("y") { p.f("y") } else { canvas.y + 0.5 * (canvas.h - size_doc) };
    let layer = ctx.layer()?;
    let (w, h) = (layer.width, layer.height);
    let d = layer.density as f32;
    let hgt = (size_doc * layer.density) as f32;
    let x0 = (x_doc - layer.origin.0) as f32 * d;
    let y0 = (y_doc - layer.origin.1) as f32 * d;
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
    let color = color3(p.color("color"), fin.linear);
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
    let mut buf = LightBuf::try_like(layer, "seven_segment")?;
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
                let mut lit = 0.0f32;
                let mut dim = 0.0f32;
                // A decimal point sits past its digit's advance, over the next cell: look
                // at the previous cell too.
                for cj in ci.saturating_sub(1)..=ci {
                    let xl_cell = xs - lefts_ref[cj];
                    match cells_ref[cj] {
                        Cell::Colon => {
                            if cj != ci {
                                continue;
                            }
                            for cy in [0.33 * hgt, 0.67 * hgt] {
                                let dd = ((xl_cell - 0.12 * hgt).powi(2) + (yl - cy).powi(2)).sqrt() - hw * 1.05;
                                lit = lit.max((0.5 - dd).clamp(0.0, 1.0));
                            }
                        }
                        Cell::Digit(bits, dp) => {
                            if cj == ci {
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
                            }
                            let dd = ((xl_cell - (wd + 0.09 * hgt)).powi(2) + (yl - yb).powi(2)).sqrt() - hw * 1.1;
                            let cov = (0.5 - dd).clamp(0.0, 1.0);
                            if dp { lit = lit.max(cov) } else { dim = dim.max(cov) }
                        }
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
    finish(layer, buf, &fin);
    Ok(Value::None)
}

/// Declares how far each op of this module reads around a pixel.
pub(crate) fn set_reach(reg: &mut Registry) {
    reg.set_reach("led_matrix", Reach::Fn(glow_reach));
    reg.set_reach("seven_segment", Reach::Fn(glow_reach));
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
                ("height", Value::Float(100.0)),
            ],
        );
        // Right vertical (b) lit, left vertical (f) only faint.
        let right = l.pixel(10 + 49, 35)[0];
        let left = l.pixel(10 + 7, 35)[0];
        assert!(right > 0.6 && left < 0.3, "{right} {left}");
    }

    #[test]
    fn empty_and_unreadable_sources_light_nothing() {
        // The dispatcher refuses empty arrays; sources built in Rust can still be empty.
        let field = doodla_core::Field::new(0, 0, doodla_core::Rect::new(0.0, 0.0, 1.0, 1.0));
        let layer = Layer::filled(0, 2, 1.0, Color::WHITE);
        let nan = doodla_core::Field::from_data(2, 2, doodla_core::Rect::new(0.0, 0.0, 2.0, 2.0), vec![f32::NAN; 4]);
        for src in [Source::Field(Arc::new(field)), Source::Layer(Arc::new(layer)), Source::Field(Arc::new(nan))] {
            assert_eq!(src.sample(1.0, 1.0, 0, 0, [1.0; 3], true), [0.0; 3]);
        }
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
