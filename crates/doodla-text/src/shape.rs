//! Shaping: split text into paragraphs and runs (bidi level, script, font with
//! fallback), and shape each run with HarfRust. Results are in ems, so one shaping
//! serves every size (fitting text to a box re-runs only the line breaking).

use crate::features::parse_features;
use crate::fonts::{CjkRegion, Face, book, canonical_lang};
use doodla_core::Result;
use harfrust::font::Font as HrFont;
use harfrust::{Buffer, Direction, Feature, Language, Script, ShapeOptions, ShaperFont};
use std::collections::HashMap;
use std::ops::Range;
use std::str::FromStr;
use std::sync::{Arc, Mutex, OnceLock};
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
    /// BCP 47 language tag, e.g. `"en"`, `"tr"`, `"ar"`, `"ja"`, `"zh-Hant"`. For
    /// Chinese characters it also picks the regional glyph forms.
    pub language: String,
    /// Base direction.
    pub direction: BaseDirection,
    /// Optical size in points for faces with an `opsz` axis (set from the text size).
    pub optical_size: Option<f32>,
    /// Disable standard Latin/Greek/Cyrillic ligatures (e.g. under wide tracking).
    pub suppress_ligatures: bool,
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
            suppress_ligatures: false,
        }
    }
}

/// A face at one design-space location, as used by shaped glyphs.
#[derive(Clone)]
pub struct FontInst {
    /// Stable process-wide identifier for `(face, weight, axes, synth_bold)`, used as
    /// a zero-allocation key for persistent glyph outline caches.
    pub inst_id: u64,
    /// The face.
    pub face: Arc<Face>,
    /// The instance (variations applied).
    pub font: HrFont,
    /// `1 / units_per_em`.
    pub em: f32,
    /// Slant glyphs to fake an italic the face lacks.
    pub synth_italic: bool,
    /// Extra stroke, in ems, that thickens glyphs to fake a weight the face cannot
    /// reach (0 for none). The outline grows by this much and so does each advance.
    pub synth_bold: f32,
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
    /// Breaking the line at this glyph's cluster may change the shaping on either
    /// side (joining scripts, ligatures, contextual forms): the pieces are re-shaped.
    pub unsafe_break: bool,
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
    /// Font instance index used by this run.
    pub inst: u16,
    /// Resolved Unicode script of this run.
    pub script: unicode_script::Script,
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
    /// Language tag used when shaping (for hyphenation and fragment re-shaping).
    pub language_tag: String,
    /// Parsed HarfRust language.
    pub language: Option<Language>,
    /// Parsed OpenType features.
    pub features: Vec<Feature>,
    /// Whether standard ligatures were suppressed for non-joining scripts.
    pub suppress_ligatures: bool,
    /// Byte offset of each character of `text`, plus `text.len()` at the end: maps
    /// the character indices of feature ranges (`"smcp[2:5]"`) to bytes.
    pub char_starts: Vec<usize>,
}

impl Shaped {
    /// Shapes a short text fragment (such as a hyphenated word piece) using the same
    /// font instance, script, direction, language, and features as this shaped block.
    /// Each glyph's cluster is offset by `base_cluster` and clamped to `max_cluster`.
    pub fn shape_fragment(
        &self,
        fragment: &str,
        inst_idx: usize,
        rtl: bool,
        script: unicode_script::Script,
        base_cluster: u32,
        max_cluster: u32,
    ) -> Vec<SGlyph> {
        let inst = &self.insts[inst_idx];
        let mut buf = Buffer::new();
        buf.push_str(fragment);
        buf.set_direction(if rtl { Direction::RightToLeft } else { Direction::LeftToRight });
        if let Ok(s) = Script::from_str(script.short_name()) {
            buf.set_script(Some(s));
        }
        if let Some(l) = &self.language {
            buf.set_language(Some(l.clone()));
        }
        buf.guess_segment_properties();
        let shaper = ShaperFont::new(&inst.font);
        let feats = effective_features(&self.features, self.suppress_ligatures, script);
        let feats = features_for_range(&feats, &self.char_starts, base_cluster as usize, fragment.len());
        if harfrust::shape(&shaper, &mut buf, ShapeOptions::new().features(&feats)).is_err() {
            return Vec::new();
        }
        let em = inst.em;
        let bold = inst.synth_bold;
        buf.glyph_infos()
            .iter()
            .zip(buf.glyph_positions())
            .map(|(info, pos)| SGlyph {
                inst: inst_idx as u16,
                gid: info.glyph_id,
                cluster: (base_cluster + info.cluster).min(max_cluster),
                adv: pos.x_advance as f32 * em + if pos.x_advance != 0 { bold } else { 0.0 },
                dx: pos.x_offset as f32 * em,
                dy: pos.y_offset as f32 * em,
                unsafe_break: info.unsafe_to_break(),
            })
            .collect()
    }

    /// Advance of a hyphen (`'-'`) in ems for font instance `inst_idx`.
    pub fn hyphen_advance(&self, inst_idx: usize) -> f32 {
        let gs = self.shape_fragment("-", inst_idx, false, unicode_script::Script::Latin, 0, 0);
        gs.iter().map(|g| g.adv).sum()
    }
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

/// Returns whether `script` uses discretionary Latin-style ligatures (`fi`, `fl`)
/// that should be disabled when wide letter spacing is applied.
fn is_non_joining_script(s: unicode_script::Script) -> bool {
    matches!(
        s,
        unicode_script::Script::Latin
            | unicode_script::Script::Greek
            | unicode_script::Script::Cyrillic
            | unicode_script::Script::Common
            | unicode_script::Script::Inherited
            | unicode_script::Script::Unknown
    )
}

fn effective_features(
    base: &[Feature],
    suppress_ligatures: bool,
    script: unicode_script::Script,
) -> std::borrow::Cow<'_, [Feature]> {
    if !suppress_ligatures || !is_non_joining_script(script) {
        return std::borrow::Cow::Borrowed(base);
    }
    let mut out = base.to_vec();
    if let Ok(f) = Feature::from_str("-liga") {
        out.push(f);
    }
    if let Ok(f) = Feature::from_str("-clig") {
        out.push(f);
    }
    std::borrow::Cow::Owned(out)
}

/// Shapes `text` with `style`, returning a cached `Arc<Shaped>` when the same text,
/// font settings, and font-book generation were shaped before.
pub fn shape_cached(text: &str, style: &ShapeStyle) -> Result<Arc<Shaped>> {
    #[derive(Clone, PartialEq, Eq, Hash)]
    struct ShapeKey {
        generation: u64,
        face_id: usize,
        weight: u32,
        italic: bool,
        axes: Vec<(String, u32)>,
        features: String,
        language: String,
        direction: u8,
        optical_size: Option<u32>,
        suppress_ligatures: bool,
        text: String,
    }
    static CACHE: OnceLock<Mutex<HashMap<ShapeKey, Arc<Shaped>>>> = OnceLock::new();

    // Avoid caching huge multi-kilobyte blocks of prose.
    if text.len() > 2048 {
        return shape(text, style).map(Arc::new);
    }

    let mut axes: Vec<(String, u32)> = style.axes.iter().map(|(t, v)| (t.clone(), v.to_bits())).collect();
    axes.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let key = ShapeKey {
        generation: book().generation(),
        face_id: style.face.id,
        weight: style.weight.to_bits(),
        italic: style.italic,
        axes,
        features: style.features.clone(),
        language: style.language.clone(),
        direction: match style.direction {
            BaseDirection::Auto => 0,
            BaseDirection::Ltr => 1,
            BaseDirection::Rtl => 2,
        },
        optical_size: style.optical_size.map(f32::to_bits),
        suppress_ligatures: style.suppress_ligatures,
        text: text.to_string(),
    };
    let cache = CACHE.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(map) = cache.lock() {
        if let Some(hit) = map.get(&key) {
            return Ok(hit.clone());
        }
    }
    let shaped = Arc::new(shape(text, style)?);
    if let Ok(mut map) = cache.lock() {
        if map.len() >= 1024 {
            map.clear();
        }
        map.insert(key, shaped.clone());
    }
    Ok(shaped)
}

/// Shapes `text` with `style`, falling back to other bundled faces for characters
/// the requested face lacks.
pub fn shape(text: &str, style: &ShapeStyle) -> Result<Shaped> {
    let features: Vec<Feature> = parse_features(&style.features)?;
    let lang_tag = canonical_lang(&style.language);
    let language = (!lang_tag.is_empty()).then(|| Language::from_str(&lang_tag).ok()).flatten();
    let mut out = Shaped {
        text: text.to_string(),
        insts: Vec::new(),
        glyphs: Vec::new(),
        runs: Vec::new(),
        paragraphs: Vec::new(),
        primary: 0,
        language_tag: lang_tag.clone(),
        language: language.clone(),
        features: features.clone(),
        suppress_ligatures: style.suppress_ligatures,
        char_starts: text.char_indices().map(|(i, _)| i).chain(std::iter::once(text.len())).collect(),
    };
    let bk = book();
    // Han characters take the region the language asks for, else the one the
    // paragraph's kana or Hangul imply, else the one the whole text implies.
    let lang_region = CjkRegion::from_lang(&style.language);
    let text_region = CjkRegion::from_text(text);
    let serif = style.face.is_serif();
    let mut fallback_sets: Vec<(CjkRegion, Vec<Arc<Face>>)> = Vec::new();
    // Instance 0 is the requested face.
    out.insts.push(make_inst(&style.face, style, true));
    let para_ranges = paragraph_ranges(text);

    const UNRESOLVED: i32 = i32::MIN;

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
        let chars: Vec<(usize, char)> = ptext.char_indices().collect();
        let all_in_primary = chars.iter().all(|&(_, c)| c == '\t' || c.is_control() || style.face.has_char(c));
        let mut face_of: Vec<i32>;
        let mut script_of: Vec<unicode_script::Script> = Vec::with_capacity(chars.len());
        let mut fallback_set_idx: Option<usize> = None;

        if all_in_primary {
            face_of = vec![-1; chars.len()];
            for &(_, c) in &chars {
                script_of.push(c.script());
            }
        } else {
            let region =
                lang_region.or_else(|| CjkRegion::from_text(ptext)).or(text_region).unwrap_or(CjkRegion::DEFAULT);
            let set = match fallback_sets.iter().position(|(r, _)| *r == region) {
                Some(i) => i,
                None => {
                    fallback_sets.push((region, bk.fallbacks_for(style.italic, serif, region)));
                    fallback_sets.len() - 1
                }
            };
            fallback_set_idx = Some(set);
            let fallbacks = &fallback_sets[set].1;
            face_of = Vec::with_capacity(chars.len());

            let face_has = |fi: i32, c: char| -> bool {
                if fi < 0 { style.face.has_char(c) } else { fallbacks[fi as usize].has_char(c) }
            };

            // Pass 1: assign strong characters and attaching marks; defer neutral punctuation/spaces.
            for (k, &(_, c)) in chars.iter().enumerate() {
                let prev = if k > 0 && face_of[k - 1] != UNRESOLVED { Some(face_of[k - 1]) } else { None };
                let sc = c.script();
                let f = if c == '\t' || c.is_control() {
                    prev.unwrap_or(-1)
                } else if is_attaching(c) {
                    if let Some(p) = prev.filter(|&p| face_has(p, c)) {
                        p
                    } else if style.face.has_char(c) {
                        -1
                    } else {
                        fallbacks.iter().position(|f| f.has_char(c)).map(|i| i as i32).unwrap_or(-1)
                    }
                } else if is_neutral_script(sc) {
                    UNRESOLVED
                } else if style.face.has_char(c) {
                    -1
                } else {
                    fallbacks.iter().position(|f| f.has_char(c)).map(|i| i as i32).unwrap_or(-1)
                };
                face_of.push(f);
                script_of.push(sc);
            }

            // Pass 2: resolve neutral characters (spaces, brackets, digits, punctuation) so
            // punctuation between a fallback run and primary text returns to the primary font,
            // while spaces/punctuation inside a fallback-script run stay in that fallback font.
            let mut prev_strong: Vec<Option<i32>> = vec![None; chars.len()];
            let mut last_f = None;
            for k in 0..chars.len() {
                if face_of[k] != UNRESOLVED {
                    last_f = Some(face_of[k]);
                }
                prev_strong[k] = last_f;
            }
            let mut next_f = None;
            for k in (0..chars.len()).rev() {
                if face_of[k] != UNRESOLVED {
                    next_f = Some(face_of[k]);
                    continue;
                }
                let c = chars[k].1;
                let pf = prev_strong[k];
                let f = if style.face.has_char(c) {
                    // Only use a fallback font for a neutral char when surrounded by that same
                    // fallback font (or trailing a fallback run at the end of a paragraph).
                    match (pf, next_f) {
                        (Some(fb), Some(nf)) if fb >= 0 && fb == nf && face_has(fb, c) => fb,
                        (Some(fb), None) if fb >= 0 && face_has(fb, c) => fb,
                        _ => -1,
                    }
                } else if let Some(fb) = pf.filter(|&fb| fb >= 0 && face_has(fb, c)) {
                    fb
                } else if let Some(fb) = next_f.filter(|&fb| fb >= 0 && face_has(fb, c)) {
                    fb
                } else {
                    fallbacks.iter().position(|f| f.has_char(c)).map(|i| i as i32).unwrap_or(-1)
                };
                face_of[k] = f;
            }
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
            let inst_idx = if f < 0 {
                0
            } else {
                let fallbacks = &fallback_sets[fallback_set_idx.unwrap()].1;
                inst_for(&mut out.insts, &fallbacks[f as usize], style)
            };
            let range = (pr.start + b0)..(pr.start + end_b);
            let rtl_run = lvl.is_rtl();
            let g0 = out.glyphs.len();
            let run_feats = effective_features(&features, style.suppress_ligatures, sc);
            shape_run(text, range.clone(), rtl_run, sc, language.as_ref(), &run_feats, inst_idx, &mut out)?;
            out.runs.push(SRun {
                text: range,
                level: lvl.number(),
                glyphs: g0..out.glyphs.len(),
                inst: inst_idx as u16,
                script: sc,
            });
            k = j;
        }
        out.paragraphs.push(Paragraph { text: pr, runs: run_start..out.runs.len(), rtl });
    }
    Ok(out)
}

/// Splits text into paragraphs at every mandatory line break (LF, CR, CR LF, VT,
/// FF, NEL, LINE SEPARATOR, PARAGRAPH SEPARATOR); the breaks themselves are dropped.
pub fn paragraph_ranges(text: &str) -> Vec<Range<usize>> {
    let mut out = Vec::new();
    let mut start = 0usize;
    let mut it = text.char_indices().peekable();
    while let Some((i, c)) = it.next() {
        if matches!(c, '\n' | '\r' | '\u{0B}' | '\u{0C}' | '\u{85}' | '\u{2028}' | '\u{2029}') {
            out.push(start..i);
            let mut next = i + c.len_utf8();
            if c == '\r' && it.peek().is_some_and(|(_, d)| *d == '\n') {
                it.next();
                next += 1;
            }
            start = next;
        }
    }
    out.push(start..text.len());
    out
}

/// The feature list for shaping the text `start..start + len` (bytes of the full
/// text) on its own: ranged features, written in character indices of the full
/// text, are moved to the buffer's byte clusters, and dropped where they miss it.
fn features_for_range(feats: &[Feature], char_starts: &[usize], start: usize, len: usize) -> Vec<Feature> {
    let n = char_starts.len().saturating_sub(1);
    let byte_of = |c: u32| -> usize { char_starts.get((c as usize).min(n)).copied().unwrap_or(0) };
    let mut out = Vec::with_capacity(feats.len());
    for f in feats {
        if f.start == Feature::GLOBAL_START && f.end == Feature::GLOBAL_END {
            out.push(*f);
            continue;
        }
        let a = byte_of(f.start).max(start);
        let b = if f.end == Feature::GLOBAL_END { start + len } else { byte_of(f.end).min(start + len) };
        if b > a {
            out.push(Feature { start: (a - start) as u32, end: (b - start) as u32, ..*f });
        }
    }
    out
}

/// How much to thicken outlines (in ems) when `weight` is heavier than `face` can
/// draw: about a twenty-fourth of an em for regular to bold.
fn synth_bold_for(face: &Face, weight: f32) -> f32 {
    let (_, hi) = face.weight_range();
    let over = weight - hi;
    if over < 50.0 { 0.0 } else { (over / 300.0 * 0.042).min(0.08) }
}

fn intern_inst_id(face: &Face, weight: f32, axes: &[(String, f32)], synth_bold: f32) -> u64 {
    #[derive(Clone, PartialEq, Eq, Hash)]
    struct InstKey {
        face_id: usize,
        weight: u32,
        axes: Vec<(String, u32)>,
        synth_bold: u32,
    }
    static INTERNER: OnceLock<Mutex<HashMap<InstKey, u64>>> = OnceLock::new();
    let mut k_axes: Vec<(String, u32)> = Vec::new();
    if let Some(a) = face.axis("wght") {
        k_axes.push(("wght".to_string(), weight.clamp(a.min, a.max).to_bits()));
    }
    for (tag, v) in axes {
        let Some(a) = face.axis(tag) else { continue };
        k_axes.retain(|x| &x.0 != tag);
        k_axes.push((tag.clone(), v.clamp(a.min, a.max).to_bits()));
    }
    k_axes.sort_unstable_by(|a, b| a.0.cmp(&b.0));
    let key = InstKey {
        face_id: face.id,
        weight: if face.axis("wght").is_some() { 0 } else { weight.to_bits() },
        axes: k_axes,
        synth_bold: synth_bold.to_bits(),
    };
    let map = INTERNER.get_or_init(|| Mutex::new(HashMap::new()));
    if let Ok(mut guard) = map.lock() {
        let next = guard.len() as u64 + 1;
        *guard.entry(key).or_insert(next)
    } else {
        0
    }
}

fn make_inst(face: &Arc<Face>, style: &ShapeStyle, primary: bool) -> FontInst {
    let mut axes = style.axes.clone();
    if let (Some(op), Some(_)) = (style.optical_size, face.axis("opsz")) {
        if !axes.iter().any(|(t, _)| t == "opsz") {
            axes.push(("opsz".to_string(), op));
        }
    }
    let font = face.instance(style.weight, &axes);
    let synth_bold = synth_bold_for(face, style.weight);
    let inst_id = intern_inst_id(face, style.weight, &axes, synth_bold);
    FontInst {
        inst_id,
        face: face.clone(),
        font,
        em: 1.0 / face.upem,
        synth_italic: primary && style.italic && !face.italic,
        synth_bold,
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
    let features = features_for_range(features, &out.char_starts, range.start, range.len());
    harfrust::shape(&shaper, &mut buf, ShapeOptions::new().features(&features))
        .map_err(|e| doodla_core::Error::runtime(format!("text shaping failed: {e:?}")))?;
    let em = inst.em;
    let bold = inst.synth_bold;
    for (info, pos) in buf.glyph_infos().iter().zip(buf.glyph_positions()) {
        out.glyphs.push(SGlyph {
            inst: inst_idx as u16,
            gid: info.glyph_id,
            cluster: (range.start as u32) + info.cluster,
            adv: pos.x_advance as f32 * em + if pos.x_advance != 0 { bold } else { 0.0 },
            dx: pos.x_offset as f32 * em,
            dy: pos.y_offset as f32 * em,
            unsafe_break: info.unsafe_to_break(),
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
        crate::fonts::ensure_test_fallback_fonts();
        let s = shape("abc سلام", &style("Inter")).unwrap();
        assert!(s.insts.len() >= 2);
        let rtl_runs: Vec<_> = s.runs.iter().filter(|r| r.level % 2 == 1).collect();
        assert!(!rtl_runs.is_empty());
        assert_eq!(s.paragraphs.len(), 1);
        assert!(!s.paragraphs[0].rtl);
    }

    #[test]
    fn punctuation_after_fallback_returns_to_primary_font() {
        crate::fonts::ensure_test_fallback_fonts();
        let s = shape("price 120 ש״ח (about 32)", &style("Inter")).unwrap();
        let paren_byte = s.text.find('(').unwrap() as u32;
        let g = s.glyphs.iter().find(|g| g.cluster == paren_byte).unwrap();
        assert_eq!(s.insts[g.inst as usize].face.family, "Inter");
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
