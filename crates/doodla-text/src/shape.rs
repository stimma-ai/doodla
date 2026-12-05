//! Shaping: split text into paragraphs and runs (bidi level, script, font with
//! fallback), and shape each run with HarfRust. Results are in ems, so one shaping
//! serves every size (fitting text to a box re-runs only the line breaking).

use crate::features::parse_features;
use crate::fonts::{Face, book};
use doodla_core::Result;
use harfrust::font::Font as HrFont;
use harfrust::{Buffer, Direction, Feature, Language, Script, ShapeOptions, ShaperFont};
use std::ops::Range;
use std::str::FromStr;
use std::sync::Arc;
use unicode_bidi::{BidiInfo, Level};
use unicode_script::UnicodeScript;

/// Which way text runs when it has no strong direction of its own.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum BaseDirection {
    /// From the first strong character (left to right if none).
    #[default]
    Auto,
    /// Left to right.
    Ltr,
    /// Right to left.
    Rtl,
}

/// What to shape with: the requested font and its settings.
#[derive(Clone, Debug)]
pub struct ShapeStyle {
    /// The requested face.
    pub face: Arc<Face>,
    /// Weight, 1..1000; drives the `wght` axis of variable faces.
    pub weight: f32,
    /// Whether italic was asked for; a face without an italic gets slanted.
    pub italic: bool,
    /// Explicit axis values, e.g. `("opsz", 32.0)`.
    pub axes: Vec<(String, f32)>,
    /// OpenType features in HarfBuzz syntax or friendly names.
    pub features: String,
    /// BCP 47 language tag, e.g. `"en"`, `"tr"`, `"ar"`.
    pub language: String,
    /// Base direction.
    pub direction: BaseDirection,
    /// Optical size in points for faces with an `opsz` axis (set from the text size).
    pub optical_size: Option<f32>,
}

impl ShapeStyle {
    /// The default style: the default face at regular weight.
    pub fn new(face: Arc<Face>) -> Self {
        Self {
            face,
            weight: 400.0,
            italic: false,
            axes: Vec::new(),
            features: String::new(),
            language: String::new(),
            direction: BaseDirection::Auto,
            optical_size: None,
        }
    }
}

/// A face at one design-space location, as used by shaped glyphs.
#[derive(Clone)]
pub struct FontInst {
    /// The face.
    pub face: Arc<Face>,
    /// The instance (variations applied).
    pub font: HrFont,
    /// `1 / units_per_em`.
    pub em: f32,
    /// Slant glyphs to fake an italic the face lacks.
    pub synth_italic: bool,
}

/// One shaped glyph. Lengths are in ems; `dy` is positive up (font convention).
#[derive(Clone, Copy, Debug, Default)]
pub struct SGlyph {
    /// Index into [`Shaped::insts`].
    pub inst: u16,
    /// Glyph id in that font.
    pub gid: u32,
    /// Byte offset in the full text of the first character this glyph shows.
    pub cluster: u32,
    /// Horizontal advance.
    pub adv: f32,
    /// Horizontal offset from the pen.
    pub dx: f32,
    /// Vertical offset from the pen, up.
    pub dy: f32,
}

/// A run of glyphs with one bidi level and one font, in visual order within itself.
#[derive(Clone, Debug)]
pub struct SRun {
    /// Byte range in the full text.
    pub text: Range<usize>,
    /// Bidi embedding level (odd is right to left).
    pub level: u8,
    /// Range in [`Shaped::glyphs`].
    pub glyphs: Range<usize>,
}

/// A paragraph: the text between line feeds.
#[derive(Clone, Debug)]
pub struct Paragraph {
    /// Byte range in the full text, without the line feed.
    pub text: Range<usize>,
    /// Range in [`Shaped::runs`], in logical order.
    pub runs: Range<usize>,
    /// Whether the paragraph's base direction is right to left.
    pub rtl: bool,
}

/// Shaped text, size independent.
#[derive(Clone)]
pub struct Shaped {
    /// The text.
    pub text: String,
    /// Fonts used by the glyphs.
    pub insts: Vec<FontInst>,
    /// Every glyph, grouped by run.
    pub glyphs: Vec<SGlyph>,
    /// Runs, grouped by paragraph, logical order.
    pub runs: Vec<SRun>,
    /// Paragraphs.
    pub paragraphs: Vec<Paragraph>,
    /// The first font instance's metrics stand for the text's line metrics.
    pub primary: usize,
}

/// Characters that attach to the one before and must share its font.
fn is_attaching(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036F | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x20D0..=0x20FF | 0xFE20..=0xFE2F
        | 0x200C | 0x200D | 0xFE00..=0xFE0F | 0xE0100..=0xE01EF | 0x1F3FB..=0x1F3FF)
}

fn is_neutral_script(s: unicode_script::Script) -> bool {
    matches!(s, unicode_script::Script::Common | unicode_script::Script::Inherited | unicode_script::Script::Unknown)
}

/// Shapes `text` with `style`, falling back to other bundled faces for characters
/// the requested face lacks.
pub fn shape(text: &str, style: &ShapeStyle) -> Result<Shaped> {
    let features: Vec<Feature> = parse_features(&style.features)?;
    let language = (!style.language.is_empty()).then(|| Language::from_str(&style.language).ok()).flatten();
    let mut out = Shaped {
        text: text.to_string(),
        insts: Vec::new(),
        glyphs: Vec::new(),
        runs: Vec::new(),
        paragraphs: Vec::new(),
        primary: 0,
    };
    let bk = book();
    let fallbacks = bk.fallbacks(style.italic);
    // Instance 0 is the requested face.
    out.insts.push(make_inst(&style.face, style, true));
    let mut start = 0usize;
    let bytes = text.as_bytes();
    let mut para_ranges = Vec::new();
    for (i, b) in bytes.iter().enumerate() {
        if *b == b'\n' {
            let end = if i > start && bytes[i - 1] == b'\r' { i - 1 } else { i };
            para_ranges.push(start..end);
            start = i + 1;
        }
    }
    para_ranges.push(start..text.len());

    for pr in para_ranges {
        let ptext = &text[pr.clone()];
        let base = match style.direction {
            BaseDirection::Auto => None,
            BaseDirection::Ltr => Some(Level::ltr()),
            BaseDirection::Rtl => Some(Level::rtl()),
        };
        let bidi = BidiInfo::new(ptext, base);
        let rtl = match bidi.paragraphs.first() {
            Some(p) => p.level.is_rtl(),
            None => matches!(style.direction, BaseDirection::Rtl),
        };
        let run_start = out.runs.len();
        // Per character: (byte offset in paragraph, char, face index into fallbacks or -1 for primary, script).
        let chars: Vec<(usize, char)> = ptext.char_indices().collect();
        let mut face_of: Vec<i32> = Vec::with_capacity(chars.len());
        let mut script_of: Vec<unicode_script::Script> = Vec::with_capacity(chars.len());
        for (k, &(_, c)) in chars.iter().enumerate() {
            let prev = if k > 0 { Some(face_of[k - 1]) } else { None };
            let face_has = |fi: i32| -> bool {
                if fi < 0 { style.face.has_char(c) } else { fallbacks[fi as usize].has_char(c) }
            };
            let sc = c.script();
            let f = if c == '\t' || c.is_control() {
                prev.unwrap_or(-1)
            } else if let Some(p) = prev.filter(|&p| (is_attaching(c) || is_neutral_script(sc)) && face_has(p)) {
                p
            } else if style.face.has_char(c) {
                -1
            } else {
                fallbacks.iter().position(|f| f.has_char(c)).map(|i| i as i32).unwrap_or(-1)
            };
            face_of.push(f);
            script_of.push(sc);
        }
        // Resolve neutral scripts to a neighbor's.
        let mut last = None;
        for s in script_of.iter_mut() {
            if is_neutral_script(*s) {
                if let Some(l) = last {
                    *s = l;
                }
            } else {
                last = Some(*s);
            }
        }
        let mut next = None;
        for s in script_of.iter_mut().rev() {
            if is_neutral_script(*s) {
                if let Some(n) = next {
                    *s = n;
                }
            } else {
                next = Some(*s);
            }
        }
        // Split into runs.
        let mut k = 0;
        while k < chars.len() {
            let (b0, _) = chars[k];
            let lvl = bidi.levels[b0];
            let f = face_of[k];
            let sc = script_of[k];
            let mut j = k + 1;
            while j < chars.len() {
                let (bj, _) = chars[j];
                if bidi.levels[bj] != lvl || face_of[j] != f || script_of[j] != sc {
                    break;
                }
                j += 1;
            }
            let end_b = if j < chars.len() { chars[j].0 } else { ptext.len() };
            let inst_idx = if f < 0 { 0 } else { inst_for(&mut out.insts, &fallbacks[f as usize], style) };
            let range = (pr.start + b0)..(pr.start + end_b);
            let rtl_run = lvl.is_rtl();
            let g0 = out.glyphs.len();
            shape_run(text, range.clone(), rtl_run, sc, language.as_ref(), &features, inst_idx, &mut out)?;
            out.runs.push(SRun { text: range, level: lvl.number(), glyphs: g0..out.glyphs.len() });
            k = j;
        }
        out.paragraphs.push(Paragraph { text: pr, runs: run_start..out.runs.len(), rtl });
    }
    Ok(out)
}

fn make_inst(face: &Arc<Face>, style: &ShapeStyle, primary: bool) -> FontInst {
    let mut axes = style.axes.clone();
    if let (Some(op), Some(_)) = (style.optical_size, face.axis("opsz")) {
        if !axes.iter().any(|(t, _)| t == "opsz") {
            axes.push(("opsz".to_string(), op));
        }
    }
    let font = face.instance(style.weight, &axes);
    FontInst {
        face: face.clone(),
        font,
        em: 1.0 / face.upem,
        synth_italic: primary && style.italic && !face.italic,
    }
}

fn inst_for(insts: &mut Vec<FontInst>, face: &Arc<Face>, style: &ShapeStyle) -> usize {
    if let Some(i) = insts.iter().position(|x| x.face.id == face.id) {
        return i;
    }
    insts.push(make_inst(face, style, false));
    insts.len() - 1
}

#[allow(clippy::too_many_arguments)]
fn shape_run(
    text: &str,
    range: Range<usize>,
    rtl: bool,
    script: unicode_script::Script,
    language: Option<&Language>,
    features: &[Feature],
    inst_idx: usize,
    out: &mut Shaped,
) -> Result<()> {
    let inst = &out.insts[inst_idx];
    let mut buf = Buffer::new();
    buf.push_str(&text[range.clone()]);
    // Context lets joining scripts connect across run boundaries.
    let pre_start = text[..range.start].char_indices().rev().nth(4).map(|(i, _)| i).unwrap_or(0);
    buf.set_pre_context(&text[pre_start..range.start]);
    let post_end = text[range.end..].char_indices().nth(5).map(|(i, _)| range.end + i).unwrap_or(text.len());
    buf.set_post_context(&text[range.end..post_end]);
    buf.set_direction(if rtl { Direction::RightToLeft } else { Direction::LeftToRight });
    if let Ok(s) = Script::from_str(script.short_name()) {
        buf.set_script(Some(s));
    }
    if let Some(l) = language {
        buf.set_language(Some(l.clone()));
    }
    buf.guess_segment_properties();
    let shaper = ShaperFont::new(&inst.font);
    harfrust::shape(&shaper, &mut buf, ShapeOptions::new().features(features))
        .map_err(|e| doodla_core::Error::runtime(format!("text shaping failed: {e:?}")))?;
    let em = inst.em;
    for (info, pos) in buf.glyph_infos().iter().zip(buf.glyph_positions()) {
        out.glyphs.push(SGlyph {
            inst: inst_idx as u16,
            gid: info.glyph_id,
            cluster: (range.start as u32) + info.cluster,
            adv: pos.x_advance as f32 * em,
            dx: pos.x_offset as f32 * em,
            dy: pos.y_offset as f32 * em,
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    fn style(family: &str) -> ShapeStyle {
        ShapeStyle::new(book().find(family, 400.0, false).unwrap())
    }

    #[test]
    fn shapes_latin_with_kerning_and_ligatures() {
        let s = shape("office AV", &style("EB Garamond")).unwrap();
        // "ffi" becomes one glyph.
        assert!(s.glyphs.len() < 9, "{} glyphs", s.glyphs.len());
        let s2 = shape("AV", &style("Inter")).unwrap();
        let a = shape("A", &style("Inter")).unwrap();
        assert!(s2.glyphs[0].adv < a.glyphs[0].adv, "kerning should tighten AV");
    }

    #[test]
    fn falls_back_for_arabic_and_orders_rtl() {
        let s = shape("abc سلام", &style("Inter")).unwrap();
        assert!(s.insts.len() >= 2);
        let rtl_runs: Vec<_> = s.runs.iter().filter(|r| r.level % 2 == 1).collect();
        assert!(!rtl_runs.is_empty());
        assert_eq!(s.paragraphs.len(), 1);
        assert!(!s.paragraphs[0].rtl);
    }

    #[test]
    fn features_change_glyphs() {
        let plain = shape("Hello 2024", &style("EB Garamond")).unwrap();
        let mut st = style("EB Garamond");
        st.features = "smcp onum".into();
        let fancy = shape("Hello 2024", &st).unwrap();
        let diff = plain.glyphs.iter().zip(&fancy.glyphs).filter(|(a, b)| a.gid != b.gid).count();
        assert!(diff >= 6, "only {diff} glyphs changed");
    }
}
