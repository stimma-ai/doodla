//! A single-stroke font for beams and tubes: letters drawn as center lines, the way
//! a vector display or a neon bender draws them, rather than as filled outlines.
//!
//! Glyphs sit on a grid four units wide and six tall (capital height), y down,
//! baseline at 6.

use doodla_core::op::{Array, OpCtx, OpKind, OpSpec, ParamSpec, Params, Value};
use doodla_core::{Error, Result};

/// Strokes of one glyph: polylines separated by `;`, points by spaces, `x,y` each.
fn glyph(c: char) -> Option<&'static str> {
    Some(match c.to_ascii_uppercase() {
        'A' => "0,6 0,2 2,0 4,2 4,6; 0,4 4,4",
        'B' => "0,6 0,0 3,0 4,1 4,2 3,3 0,3; 3,3 4,4 4,5 3,6 0,6",
        'C' => "4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5",
        'D' => "0,0 0,6 2,6 4,4 4,2 2,0 0,0",
        'E' => "4,0 0,0 0,6 4,6; 0,3 3,3",
        'F' => "4,0 0,0 0,6; 0,3 3,3",
        'G' => "4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5 4,3 2,3",
        'H' => "0,0 0,6; 0,3 4,3; 4,0 4,6",
        'I' => "1,0 3,0; 2,0 2,6; 1,6 3,6",
        'J' => "4,0 4,5 3,6 1,6 0,5",
        'K' => "0,0 0,6; 4,0 0,3.6; 1.5,2.7 4,6",
        'L' => "0,0 0,6 4,6",
        'M' => "0,6 0,0 2,3 4,0 4,6",
        'N' => "0,6 0,0 4,6 4,0",
        'O' => "1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0",
        'P' => "0,6 0,0 3,0 4,1 4,2 3,3 0,3",
        'Q' => "1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0; 2.4,4.4 4,6.2",
        'R' => "0,6 0,0 3,0 4,1 4,2 3,3 0,3; 2,3 4,6",
        'S' => "4,1 3,0 1,0 0,1 0,2 1,3 3,3 4,4 4,5 3,6 1,6 0,5",
        'T' => "0,0 4,0; 2,0 2,6",
        'U' => "0,0 0,5 1,6 3,6 4,5 4,0",
        'V' => "0,0 2,6 4,0",
        'W' => "0,0 1,6 2,3 3,6 4,0",
        'X' => "0,0 4,6; 4,0 0,6",
        'Y' => "0,0 2,3 4,0; 2,3 2,6",
        'Z' => "0,0 4,0 0,6 4,6",
        '0' => "1,0 3,0 4,1 4,5 3,6 1,6 0,5 0,1 1,0; 0.4,4.6 3.6,1.4",
        '1' => "1,1 2,0 2,6; 1,6 3,6",
        '2' => "0,1 1,0 3,0 4,1 4,2 0,6 4,6",
        '3' => "0,1 1,0 3,0 4,1 4,2 3,3 4,4 4,5 3,6 1,6 0,5; 1.5,3 3,3",
        '4' => "3,6 3,0 0,4 4,4",
        '5' => "4,0 0,0 0,3 3,3 4,4 4,5 3,6 0,6",
        '6' => "4,1 3,0 1,0 0,1 0,5 1,6 3,6 4,5 4,4 3,3 0,3",
        '7' => "0,0 4,0 1.5,6",
        '8' => "1,0 3,0 4,1 4,2 3,3 1,3 0,2 0,1 1,0; 1,3 0,4 0,5 1,6 3,6 4,5 4,4 3,3",
        '9' => "4,3 1,3 0,2 0,1 1,0 3,0 4,1 4,5 3,6 0,6",
        '.' => "1.8,6 2.2,6",
        ',' => "2.2,5.5 2.2,6 1.5,7",
        '!' => "2,0 2,4.2; 1.8,6 2.2,6",
        '?' => "0,1 1,0 3,0 4,1 4,2 2,3.5 2,4.2; 1.8,6 2.2,6",
        '-' => "1,3 3,3",
        '+' => "0.5,3 3.5,3; 2,1.5 2,4.5",
        ':' => "1.8,1.8 2.2,1.8; 1.8,5 2.2,5",
        ';' => "1.8,1.8 2.2,1.8; 2.2,4.5 2.2,5 1.5,6",
        '/' => "0,6 4,0",
        '\\' => "0,0 4,6",
        '\'' => "2,0 2,1.5",
        '"' => "1.3,0 1.3,1.5; 2.7,0 2.7,1.5",
        '(' => "3,0 1.5,1.5 1.5,4.5 3,6",
        ')' => "1,0 2.5,1.5 2.5,4.5 1,6",
        '[' => "3,0 1.5,0 1.5,6 3,6",
        ']' => "1,0 2.5,0 2.5,6 1,6",
        '|' => "2,-0.5 2,6.5",
        '=' => "0.5,2 3.5,2; 0.5,4 3.5,4",
        '*' => "2,1 2,5; 0.3,2 3.7,4; 0.3,4 3.7,2",
        '<' => "3.5,0.5 0.5,3 3.5,5.5",
        '>' => "0.5,0.5 3.5,3 0.5,5.5",
        '_' => "0,6.6 4,6.6",
        '#' => "1.4,0.5 1,5.5; 3,0.5 2.6,5.5; 0,2 4,2; 0,4 4,4",
        '%' => "0,6 4,0; 0.5,0.5 1.5,0.5 1.5,1.5 0.5,1.5 0.5,0.5; 2.5,4.5 3.5,4.5 3.5,5.5 2.5,5.5 2.5,4.5",
        '&' => "4,6 1,2 1,1 2,0 3,1 3,2 0,4 0,5 1,6 2,6 4,4",
        '$' => "4,1 3,0 1,0 0,1 0,2 1,3 3,3 4,4 4,5 3,6 1,6 0,5; 2,-0.7 2,6.7",
        '@' => "3,4 3,2 1.5,2 1,3 1.5,4 4,4 4,1 3,0 1,0 0,1 0,5 1,6 4,6",
        '^' => "0.5,2 2,0 3.5,2",
        '~' => "0,3.5 1,2.5 3,3.5 4,2.5",
        ' ' => "",
        _ => return None,
    })
}

/// Advance of a glyph in grid units (narrow punctuation takes less room).
fn advance(c: char) -> f64 {
    match c {
        '.' | ',' | ':' | ';' | '!' | '\'' | '|' => 2.5,
        ' ' => 3.5,
        _ => 4.0,
    }
}

/// Horizontal shift inside the advance, so narrow glyphs sit centered in it.
fn shift(c: char) -> f64 {
    if advance(c) < 4.0 && c != ' ' { -0.75 } else { 0.0 }
}

/// Strokes of `text` in document units: the top-left of the first capital at
/// `(x, y - size)`, so `y` is the baseline.
pub fn layout(
    text: &str,
    x: f64,
    y: f64,
    size: f64,
    spacing: f64,
    leading: f64,
    align: &str,
    slant: f64,
) -> Vec<Vec<[f64; 2]>> {
    let u = size / 6.0;
    let gap = spacing * 6.0;
    let mut out = Vec::new();
    for (li, line) in text.split('\n').enumerate() {
        let chars: Vec<char> = line.chars().map(|c| if glyph(c).is_some() { c } else { '?' }).collect();
        let width: f64 = chars.iter().map(|&c| advance(c)).sum::<f64>() + gap * chars.len().saturating_sub(1) as f64;
        let x0 = match align {
            "center" => x - width * u / 2.0,
            "right" => x - width * u,
            _ => x,
        };
        let base = y + li as f64 * size * leading;
        let mut pen = 0.0;
        for c in chars {
            let g = glyph(c).unwrap_or("");
            for stroke in g.split(';') {
                let pts: Vec<[f64; 2]> = stroke
                    .split_whitespace()
                    .filter_map(|p| {
                        let (a, b) = p.split_once(',')?;
                        let (gx, gy) = (a.parse::<f64>().ok()? + pen + shift(c), b.parse::<f64>().ok()?);
                        Some([x0 + (gx + slant * (6.0 - gy)) * u, base + (gy - 6.0) * u])
                    })
                    .collect();
                if pts.len() >= 2 {
                    out.push(pts);
                }
            }
            pen += advance(c) + gap;
        }
    }
    out
}

/// Longest text the lettering ops lay out, in characters.
pub const MAX_TEXT: usize = 100_000;

/// `text` in `style` lettering ("block" or "script"), scaled to fill at most `fit_w` of
/// the width and `fit_h` of the height of `area` (document units) and centered in it.
pub fn fitted(text: &str, style: &str, area: doodla_core::Rect, fit_w: f64, fit_h: f64) -> Result<Vec<Vec<[f64; 2]>>> {
    if text.chars().count() > MAX_TEXT {
        return Err(Error::value("text is too long"));
    }
    let raw = if style == "script" {
        crate::script_font::layout(text, 0.0, 0.0, 1.0, 0.0, 1.6, "center", 0.16)
    } else {
        layout(text, 0.0, 0.0, 1.0, 0.25, 1.6, "center", 0.0)
    };
    let (mut x0, mut y0, mut x1, mut y1) = (f64::INFINITY, f64::INFINITY, f64::NEG_INFINITY, f64::NEG_INFINITY);
    for q in raw.iter().flatten() {
        x0 = x0.min(q[0]);
        y0 = y0.min(q[1]);
        x1 = x1.max(q[0]);
        y1 = y1.max(q[1]);
    }
    if !(x1 > x0 || y1 > y0) {
        return Ok(Vec::new());
    }
    let k = (fit_w * area.w / (x1 - x0).max(1e-9)).min(fit_h * area.h / (y1 - y0).max(1e-9));
    let (cx, cy) = (0.5 * (x0 + x1), 0.5 * (y0 + y1));
    let (ax, ay) = (area.x + 0.5 * area.w, area.y + 0.5 * area.h);
    Ok(raw.into_iter().map(|l| l.into_iter().map(|q| [ax + (q[0] - cx) * k, ay + (q[1] - cy) * k]).collect()).collect())
}

/// Single-stroke lettering as polylines.
pub const VECTOR_TEXT: OpSpec = OpSpec {
    name: "vector_text",
    family: "glow",
    kind: OpKind::Constructor,
    doc: "Lettering as single center-line strokes, the way a vector display or a neon sign draws letters. \
          style='block' draws angular capitals (classic vector displays); style='script' draws flowing \
          connected neon script with upper, lower, digits and punctuation. Returns a list of (N, 2) point \
          arrays to pass to beam(), neon_tube() or light_trail(), and to the stroke ops for handwriting and \
          brush lettering: pen(), brush(), marker(), watercolor() (or call p.handwrite('Dear Ada,', 40, 120), which does this in \
          one step). size is the height of the capitals, about 0.7 of a text() size for the same letters. \
          Characters it has no stroke for (accents, dashes other than '-', symbols) draw as '?'; a render \
          lists them in its warnings.",
    params: &[
        ParamSpec::str("text", "").required().doc("The text; newlines start new lines."),
        ParamSpec::length("x", 0.0).range(-1e9, 1e9).doc("Left edge (or center or right edge, by align)."),
        ParamSpec::length("y", 0.0).range(-1e9, 1e9).doc("Baseline of the first line."),
        ParamSpec::length("font_size", 40.0).range(1e-6, 1e9).sweep(10.0, 200.0).doc("Height of the capitals."),
        ParamSpec::choice("style", &["block", "script"], "block")
            .doc("Lettering style: 'block' angular capitals or 'script' flowing connected neon script."),
        ParamSpec::float("spacing", 0.25)
            .optional()
            .range(-1.0, 10.0)
            .sweep(0.0, 1.0)
            .doc("Space between letters, as a fraction of font_size; default 0.25 for block, 0.0 for script."),
        ParamSpec::float("leading", 1.6)
            .range(0.0, 20.0)
            .doc("Distance between baselines, as a multiple of font_size."),
        ParamSpec::choice("align", &["left", "center", "right"], "left").doc("Which point of each line x marks."),
        ParamSpec::float("slant", 0.0)
            .optional()
            .range(-2.0, 2.0)
            .sweep(0.0, 0.4)
            .doc("Lean of the letters; default 0.0 for block, 0.16 for script."),
    ],
    run: vector_text,
};

fn vector_text(_: &mut OpCtx, p: &Params) -> Result<Value> {
    let text = p.s("text");
    if text.chars().count() > MAX_TEXT {
        return Err(Error::value("vector_text: text is too long"));
    }
    let script = p.s("style") == "script";
    let spacing = if p.is_set("spacing") {
        p.f("spacing")
    } else if script {
        0.0
    } else {
        0.25
    };
    let slant = if p.is_set("slant") {
        p.f("slant")
    } else if script {
        0.16
    } else {
        0.0
    };
    let lines = if script {
        crate::script_font::layout(
            text,
            p.f("x"),
            p.f("y"),
            p.f("font_size"),
            spacing,
            p.f("leading"),
            p.s("align"),
            slant,
        )
    } else {
        layout(text, p.f("x"), p.f("y"), p.f("font_size"), spacing, p.f("leading"), p.s("align"), slant)
    };
    Ok(Value::List(
        lines
            .into_iter()
            .map(|l| {
                Value::Array(Array {
                    shape: vec![l.len(), 2],
                    data: l.iter().flat_map(|q| [q[0] as f32, q[1] as f32]).collect(),
                })
            })
            .collect(),
    ))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn every_glyph_parses() {
        for c in (' '..='~').filter(|c| glyph(*c).is_some()) {
            for stroke in glyph(c).unwrap().split(';').filter(|s| !s.trim().is_empty()) {
                let n = stroke.split_whitespace().filter(|p| p.split_once(',').is_some()).count();
                assert!(n >= 2, "glyph {c:?} has a stroke with {n} points");
            }
        }
    }

    #[test]
    fn text_sits_on_its_baseline() {
        let l = layout("HI", 10.0, 100.0, 60.0, 0.25, 1.6, "left", 0.0);
        let ys: Vec<f64> = l.iter().flatten().map(|p| p[1]).collect();
        let (lo, hi) = ys.iter().fold((f64::MAX, f64::MIN), |(a, b), &y| (a.min(y), b.max(y)));
        assert!((lo - 40.0).abs() < 1e-9 && (hi - 100.0).abs() < 1e-9);
    }

    #[test]
    fn centered_text_is_centered() {
        let l = layout("HELLO", 500.0, 100.0, 60.0, 0.25, 1.6, "center", 0.0);
        let xs: Vec<f64> = l.iter().flatten().map(|p| p[0]).collect();
        let (lo, hi) = xs.iter().fold((f64::MAX, f64::MIN), |(a, b), &x| (a.min(x), b.max(x)));
        assert!(((lo + hi) / 2.0 - 500.0).abs() < 1e-6);
    }
}
