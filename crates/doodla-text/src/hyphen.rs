//! Pattern-based word hyphenation for book-quality justified typography.
//!
//! Uses TeX hyphenation patterns (via `hypher`) mapped from the text's BCP 47
//! language tag, defaulting to English for Latin-script words when no language is
//! specified. Enforces typographic left/right hyphen minima (at least 2 letters
//! before the break and 3 after) and skips short words, all-caps acronyms, and
//! digit-adjacent tokens. Explicit Unicode soft hyphens (U+00AD) are also honored.

use hypher::Lang;
use unicode_script::{Script, UnicodeScript};

/// Minimum characters left before a hyphenation break.
const LEFT_MIN: usize = 2;
/// Minimum characters carried to the next line after a hyphenation break.
const RIGHT_MIN: usize = 3;
/// Minimum word length (in Unicode scalar values) considered for algorithmic hyphenation.
const MIN_WORD_LEN: usize = LEFT_MIN + RIGHT_MIN;

/// A candidate hyphenation break inside a paragraph.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct HyphenPoint {
    /// Byte offset within the paragraph where the word splits.
    pub byte: usize,
    /// Byte start of the enclosing alphabetic word in the paragraph.
    pub word_start: usize,
    /// Byte end of the enclosing alphabetic word in the paragraph.
    pub word_end: usize,
    /// True when the break comes from an explicit U+00AD soft hyphen in the text.
    pub explicit_soft: bool,
}

/// Maps a BCP 47 language tag (e.g. `"en"`, `"en-GB"`, `"fr"`, `"de"`) to a
/// `hypher::Lang`, defaulting to English when `tag` is empty.
pub fn language_for(tag: &str) -> Option<Lang> {
    let primary = tag.trim().split(['-', '_']).next().unwrap_or("").to_ascii_lowercase();
    match primary.as_str() {
        "" | "en" => Some(Lang::English),
        "fr" => Some(Lang::French),
        "de" => Some(Lang::German),
        "es" => Some(Lang::Spanish),
        "it" => Some(Lang::Italian),
        "pt" => Some(Lang::Portuguese),
        "nl" => Some(Lang::Dutch),
        "la" => Some(Lang::Latin),
        "pl" => Some(Lang::Polish),
        "ru" => Some(Lang::Russian),
        "el" => Some(Lang::Greek),
        "sv" => Some(Lang::Swedish),
        "da" => Some(Lang::Danish),
        "fi" => Some(Lang::Finnish),
        "tr" => Some(Lang::Turkish),
        _ => None,
    }
}

/// Returns whether `word` uses a script compatible with `lang` when auto-detecting.
fn script_matches(word: &str, lang: Lang, explicit_tag: bool) -> bool {
    let Some(first) = word.chars().next() else {
        return false;
    };
    let sc = first.script();
    match lang {
        Lang::Russian => sc == Script::Cyrillic,
        Lang::Greek => sc == Script::Greek,
        _ => {
            if explicit_tag {
                sc == Script::Latin
            } else {
                // Default English patterns only apply to Latin-script words.
                sc == Script::Latin
            }
        }
    }
}

/// Finds all typographically valid hyphenation points in `paragraph`, sorted by
/// byte offset.
pub fn hyphen_points(paragraph: &str, lang_tag: &str) -> Vec<HyphenPoint> {
    let lang = language_for(lang_tag);
    let explicit_tag = !lang_tag.trim().is_empty();
    let mut out = Vec::new();
    let bytes = paragraph.as_bytes();
    let mut i = 0;
    while i < bytes.len() {
        let ch = paragraph[i..].chars().next().unwrap();
        if !ch.is_alphabetic() {
            i += ch.len_utf8();
            continue;
        }
        let w0 = i;
        let mut has_soft_hyphen = false;
        while i < bytes.len() {
            let c = paragraph[i..].chars().next().unwrap();
            if c.is_alphabetic() {
                i += c.len_utf8();
            } else if c == '\u{00AD}' {
                has_soft_hyphen = true;
                i += c.len_utf8();
            } else {
                break;
            }
        }
        let w1 = i;
        // Skip words touching digits (e.g. "x86", "v2alpha") or URLs/paths.
        let prev_char = paragraph[..w0].chars().next_back();
        let next_char = paragraph[w1..].chars().next();
        if prev_char.is_some_and(|c| c.is_ascii_digit() || c == '@' || c == '/')
            || next_char.is_some_and(|c| c.is_ascii_digit() || c == '@' || c == '/')
        {
            continue;
        }
        let word = &paragraph[w0..w1];
        if has_soft_hyphen {
            // Honor explicit soft hyphens inside the word rather than overriding them.
            for (rel, c) in word.char_indices() {
                if c == '\u{00AD}' && rel > 0 && rel + c.len_utf8() < word.len() {
                    out.push(HyphenPoint {
                        byte: w0 + rel + c.len_utf8(),
                        word_start: w0,
                        word_end: w1,
                        explicit_soft: true,
                    });
                }
            }
            continue;
        }
        let Some(lang) = lang else { continue };
        let total_chars = word.chars().count();
        if total_chars < MIN_WORD_LEN {
            continue;
        }
        // Skip ALL-CAPS acronyms (e.g. "NASA", "UNESCO"), but allow Title Case ("Typography").
        if word.chars().all(|c| c.is_uppercase()) {
            continue;
        }
        if !script_matches(word, lang, explicit_tag) {
            continue;
        }
        let mut offset_bytes = 0usize;
        let mut left_chars = 0usize;
        for syllable in hypher::hyphenate(word, lang) {
            offset_bytes += syllable.len();
            left_chars += syllable.chars().count();
            let right_chars = total_chars.saturating_sub(left_chars);
            if offset_bytes < word.len() && left_chars >= LEFT_MIN && right_chars >= RIGHT_MIN {
                out.push(HyphenPoint { byte: w0 + offset_bytes, word_start: w0, word_end: w1, explicit_soft: false });
            }
        }
    }
    out
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn hyphenates_english_book_words() {
        let s = "Typography is the craft of endowing language.";
        let pts = hyphen_points(s, "");
        let cuts: Vec<&str> = pts.iter().map(|p| &s[p.word_start..p.byte]).collect();
        assert!(cuts.contains(&"Ty") || cuts.contains(&"Typog") || cuts.contains(&"Typogra"), "{cuts:?}");
        assert!(cuts.contains(&"lan"), "{cuts:?}");
    }

    #[test]
    fn skips_short_words_acronyms_and_arabic() {
        assert!(hyphen_points("the fox and NASA", "").is_empty());
        assert!(hyphen_points("مرحبا بالعالم", "").is_empty());
    }

    #[test]
    fn honors_language_tag_and_soft_hyphen() {
        let fr = "typographie extraordinaire";
        assert!(!hyphen_points(fr, "fr").is_empty());
        let soft = "extra\u{00AD}ordinary";
        let pts = hyphen_points(soft, "");
        assert_eq!(pts.len(), 1);
        assert!(pts[0].explicit_soft);
        assert_eq!(&soft[pts[0].byte..], "ordinary");
    }
}
