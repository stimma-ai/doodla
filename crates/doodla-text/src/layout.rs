//! Layout: optimal-fit line breaking with pattern-based hyphenation, bidi
//! reordering per line, alignment, justification, leading, and fitting text to a
//! width or a box. Positions are in document units, y down, measured from each
//! glyph's origin on its baseline.

use crate::hyphen::{HyphenPoint, hyphen_points};
use crate::shape::{Paragraph, SGlyph, SRun, Shaped};
use std::collections::HashMap;
use std::ops::Range;
use unicode_linebreak::{BreakOpportunity, linebreaks};

/// Horizontal alignment.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum HAlign {
    /// `x` is the left edge.
    #[default]
    Left,
    /// `x` is the center (or the box is centered in).
    Center,
    /// `x` is the right edge.
    Right,
    /// Lines fill the box width; the last line of a paragraph sits at its start.
    Justify,
}

/// Vertical alignment, as in p5.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum VAlign {
    /// `y` is the first baseline (in a box: like top).
    #[default]
    Baseline,
    /// `y` is the top of the first line.
    Top,
    /// The block is centered on `y` (or in the box).
    Center,
    /// `y` is the bottom of the last line.
    Bottom,
}

/// How lines wrap in a box.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Wrap {
    /// Between words; a word longer than the line overflows.
    #[default]
    Word,
    /// Between words, and inside a word that is longer than the line.
    Char,
    /// Never; only line feeds start lines.
    None,
}

/// When words may be hyphenated at line breaks.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Hyphenate {
    /// Automatically hyphenate justified wrapped text.
    #[default]
    Auto,
    /// Hyphenate all wrapped text.
    On,
    /// Never insert hyphens.
    Off,
}

/// Where and how to lay out text.
#[derive(Clone, Copy, Debug)]
pub struct LayoutOpts {
    /// Font size (the em) in document units.
    pub size: f64,
    /// Anchor or box left.
    pub x: f64,
    /// Anchor or box top.
    pub y: f64,
    /// Box width; lines wrap to it.
    pub width: Option<f64>,
    /// Box height; lines that do not fit are dropped.
    pub height: Option<f64>,
    /// Horizontal alignment.
    pub align: HAlign,
    /// Vertical alignment.
    pub valign: VAlign,
    /// Distance between baselines in document units (default 1.25 x size).
    pub leading: Option<f64>,
    /// Extra space after each character, in thousandths of an em.
    pub tracking: f64,
    /// Wrapping.
    pub wrap: Wrap,
    /// Hyphenation mode.
    pub hyphenate: Hyphenate,
}

impl Default for LayoutOpts {
    fn default() -> Self {
        Self {
            size: 12.0,
            x: 0.0,
            y: 0.0,
            width: None,
            height: None,
            align: HAlign::Left,
            valign: VAlign::Baseline,
            leading: None,
            tracking: 0.0,
            wrap: Wrap::Word,
            hyphenate: Hyphenate::Auto,
        }
    }
}

/// A glyph placed on the page.
#[derive(Clone, Copy, Debug)]
pub struct Placed {
    /// Font instance index (into [`Shaped::insts`]).
    pub inst: u16,
    /// Glyph id.
    pub gid: u32,
    /// Byte offset of its first character in the text.
    pub cluster: u32,
    /// Origin x (pen position plus offset).
    pub x: f64,
    /// Origin y on the baseline (plus offset), y down.
    pub y: f64,
    /// Advance used for this glyph, including tracking and justification.
    pub advance: f64,
    /// Line index.
    pub line: u32,
}

/// One laid-out line.
#[derive(Clone, Debug)]
pub struct Line {
    /// Byte range of the text on the line (without trailing spaces).
    pub text: Range<usize>,
    /// Left edge of the line's content.
    pub x: f64,
    /// Baseline y.
    pub baseline: f64,
    /// Width of the content.
    pub width: f64,
    /// Range in [`Layout::glyphs`].
    pub glyphs: Range<usize>,
    /// Whether this line ends with an inserted hyphen.
    pub hyphenated: bool,
}

/// Text laid out at one size.
#[derive(Clone, Debug)]
pub struct Layout {
    /// The size used (after fitting).
    pub size: f64,
    /// Distance between baselines used.
    pub leading: f64,
    /// Ascent of the primary font at this size.
    pub ascent: f64,
    /// Descent of the primary font at this size (positive).
    pub descent: f64,
    /// Glyphs in drawing order.
    pub glyphs: Vec<Placed>,
    /// Lines, top to bottom.
    pub lines: Vec<Line>,
    /// Logical bounds `(x, y, w, h)`: line widths by ascent to descent.
    pub bounds: (f64, f64, f64, f64),
    /// Whether some text did not fit the box (lines dropped or a word too wide).
    pub overflow: bool,
}

/// A line before positioning: its text, its glyphs in visual order, its width and
/// the stretchable spaces it holds.
struct RawLine {
    text: Range<usize>,
    glyphs: Vec<SGlyph>,
    width: f64,
    spaces: usize,
    /// Gaps after Chinese, Japanese and Korean characters, which justification
    /// widens when a line has no spaces to stretch.
    cjk_gaps: usize,
    last_of_paragraph: bool,
    rtl: bool,
    hyphenated: bool,
    slot: Option<Slot>,
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum BreakKind {
    Start,
    Space,
    ExplicitHyphen,
    SoftHyphen,
    End,
}

impl BreakKind {
    fn is_hyphen(self) -> bool {
        matches!(self, BreakKind::ExplicitHyphen | BreakKind::SoftHyphen)
    }
}

/// A candidate line-break position within a paragraph.
#[derive(Clone, Copy, Debug)]
struct Bp {
    /// Byte offset in the paragraph where the next line starts.
    byte: usize,
    /// Byte offset of the visible end of a line ending here (excluding trailing spaces).
    vis_end: usize,
    /// What kind of break this is.
    kind: BreakKind,
    /// Extra width (in document units) added when breaking here (hyphen glyph + tracking).
    hyphen_w: f64,
    /// Enclosing word range `(w0, w1)` for `SoftHyphen` breaks.
    word: (usize, usize),
}

/// One chosen line slice inside a paragraph.
#[derive(Clone, Copy, Debug)]
struct LineBreak {
    start: usize,
    vis_end: usize,
    starts_after_hyphen: Option<(usize, usize)>,
    ends_with_hyphen: Option<(usize, usize)>,
}

/// Maximum fraction a justified word space may shrink before a line is considered overfull.
const MAX_SHRINK_FRAC: f64 = 0.25;
/// Comfortable stretch fraction per justified word space (adjustment ratio = 1.0).
const STRETCH_FRAC: f64 = 0.50;
/// Comfortable stretch per gap between CJK characters, in ems (adjustment ratio = 1.0).
const CJK_STRETCH_EM: f64 = 0.10;

/// Characters set on a square body (Chinese characters, kana, Bopomofo, CJK and
/// fullwidth punctuation): justification may open the gap after each one.
fn is_cjk_body(c: char) -> bool {
    let o = c as u32;
    o >= 0x2E80
        && matches!(o,
            0x2E80..=0x2FDF | 0x3001..=0x303F | 0x3040..=0x30FF | 0x3100..=0x312F | 0x3190..=0x31FF
            | 0x3400..=0x4DBF | 0x4E00..=0x9FFF | 0xF900..=0xFAFF | 0xFE30..=0xFE4F | 0xFF01..=0xFF60
            | 0xFFE0..=0xFFE6 | 0x20000..=0x3FFFF)
}

/// Stretchable CJK gaps in `text`: one after each square-body character but the last.
fn cjk_gaps_in(text: &str) -> usize {
    let n = text.chars().filter(|c| is_cjk_body(*c)).count();
    n.saturating_sub(usize::from(text.chars().next_back().is_some_and(is_cjk_body)))
}

/// A line slot inside a shape: where one line may sit and how wide it may be.
#[derive(Clone, Copy, Debug)]
pub struct Slot {
    /// Left edge.
    pub x: f64,
    /// Width available.
    pub w: f64,
    /// Baseline y.
    pub baseline: f64,
}

/// Lays out shaped text.
pub fn layout(shaped: &Shaped, opts: &LayoutOpts) -> Layout {
    layout_in(shaped, opts, None)
}

/// Lays out shaped text, flowing the lines inside the closed outline `inside` (in
/// document units) when one is given: each line takes the widest span of the shape
/// across its height, and lines too narrow for text are skipped.
pub fn layout_in(shaped: &Shaped, opts: &LayoutOpts, inside: Option<&[[f64; 2]]>) -> Layout {
    let s = opts.size;
    let m = shaped.insts[shaped.primary].face.metrics;
    let ascent = m.ascent as f64 * s;
    let descent = m.descent as f64 * s;
    let leading = opts.leading.unwrap_or(1.25 * s);
    let Some(poly) = inside.filter(|p| p.len() >= 3) else {
        let (raw, overflow) = break_lines(shaped, opts, None);
        return position(shaped, opts, raw, overflow, ascent, descent, leading);
    };
    // Slots from the top of the shape; with valign center (or bottom), move them so
    // the lines actually used sit centered in the shape (or end at its bottom) and lay
    // out again. The first lines used can start well below the top when the shape is
    // too narrow there, so both ends of the block count, not only the room below it.
    let top = poly.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
    let bottom = poly.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
    let min_w = 1.5 * s;
    let mut shift = 0.0;
    let mut best: Option<(Vec<RawLine>, bool)> = None;
    let mut best_err = f64::INFINITY;
    let mut step = 0.0;
    for _ in 0..6 {
        let slots = shape_slots(poly, top + shift, bottom, ascent, descent, leading, min_w);
        let (raw, overflow) = break_lines(shaped, opts, Some(&slots));
        let first = raw.first().and_then(|r| r.slot).map(|sl| sl.baseline - ascent);
        let last = raw.last().and_then(|r| r.slot).map(|sl| sl.baseline + descent);
        if overflow && best.is_some() {
            // The move made the text no longer fit: try half of it.
            step /= 2.0;
            shift -= step;
            if step.abs() < 0.05 * leading {
                break;
            }
            continue;
        }
        let (Some(first), Some(last)) = (first, last) else {
            best = Some((raw, overflow));
            break;
        };
        let delta = match opts.valign {
            VAlign::Center => ((top + bottom) - (first + last)) / 2.0,
            VAlign::Bottom => bottom - last,
            _ => {
                best = Some((raw, overflow));
                break;
            }
        };
        // Keep the best aligned layout seen; a move can rewrap lines and land worse.
        if best.is_none() || delta.abs() < best_err {
            best_err = delta.abs();
            best = Some((raw, overflow));
        } else {
            break;
        }
        if overflow || delta.abs() < 0.05 * leading {
            break;
        }
        // Start the slot grid where the first line should go: lines take the first
        // slot wide enough, so moving the grid does not move them by the same amount.
        let next = first + delta - top;
        step = next - shift;
        shift = next;
    }
    let (raw, overflow) = best.unwrap_or_default();
    position(shaped, opts, raw, overflow, ascent, descent, leading)
}

/// Spans of `poly` (even-odd) on the horizontal line at `y`, sorted.
fn spans_at(poly: &[[f64; 2]], y: f64) -> Vec<(f64, f64)> {
    let n = poly.len();
    let mut xs: Vec<f64> = Vec::new();
    for i in 0..n {
        let a = poly[i];
        let b = poly[(i + 1) % n];
        if (a[1] <= y && b[1] > y) || (b[1] <= y && a[1] > y) {
            xs.push(a[0] + (y - a[1]) / (b[1] - a[1]) * (b[0] - a[0]));
        }
    }
    xs.sort_by(f64::total_cmp);
    xs.chunks_exact(2).map(|c| (c[0], c[1])).collect()
}

/// Line slots inside `poly`: baselines every `leading` from `top`, each with the widest
/// span that stays inside the shape from the line's ascent to its descent.
fn shape_slots(
    poly: &[[f64; 2]],
    top: f64,
    bottom: f64,
    ascent: f64,
    descent: f64,
    leading: f64,
    min_w: f64,
) -> Vec<Slot> {
    let mut out = Vec::new();
    if leading <= 0.0 || !leading.is_finite() {
        return out;
    }
    let mut b = top + ascent;
    // A shape holds at most this many lines; a tiny leading stops here.
    let max_lines = 4096;
    while b + descent <= bottom + 1e-9 && out.len() < max_lines {
        let mut common: Vec<(f64, f64)> = vec![(f64::NEG_INFINITY, f64::INFINITY)];
        for k in 0..5 {
            let y = b - ascent + (ascent + descent) * (k as f64 / 4.0).clamp(0.002, 0.998);
            let spans = spans_at(poly, y);
            let mut next = Vec::new();
            for &(a0, a1) in &common {
                for &(b0, b1) in &spans {
                    let (lo, hi) = (a0.max(b0), a1.min(b1));
                    if hi > lo {
                        next.push((lo, hi));
                    }
                }
            }
            common = next;
            if common.is_empty() {
                break;
            }
        }
        if let Some(&(x0, x1)) = common.iter().max_by(|p, q| (p.1 - p.0).total_cmp(&(q.1 - q.0))) {
            if x1 - x0 >= min_w {
                out.push(Slot { x: x0, w: x1 - x0, baseline: b });
            }
        }
        b += leading;
    }
    out
}

/// Breaks every paragraph into lines: to the box width, to the given slots, or only at
/// line feeds. Returns the lines and whether some text did not fit.
fn break_lines(shaped: &Shaped, opts: &LayoutOpts, slots: Option<&[Slot]>) -> (Vec<RawLine>, bool) {
    let s = opts.size;
    let track = opts.tracking / 1000.0 * s;
    let max_w = match (slots, opts.wrap) {
        (Some(_), _) => None,
        (None, Wrap::None) => None,
        (None, _) => opts.width,
    };
    let use_hyphen = match opts.hyphenate {
        Hyphenate::Auto => opts.align == HAlign::Justify && opts.wrap == Wrap::Word,
        Hyphenate::On => opts.wrap != Wrap::None,
        Hyphenate::Off => false,
    };
    // Cache hyphen advance per font instance (in ems).
    let mut hyphen_em: HashMap<u16, f64> = HashMap::new();
    let mut raw: Vec<RawLine> = Vec::new();
    let mut overflow = false;
    let mut next_slot = 0usize;

    for para in &shaped.paragraphs {
        let p0 = para.text.start;
        let ptext = &shaped.text[para.text.clone()];
        let n = ptext.len();

        // Advance per byte of the paragraph, at each cluster's first byte.
        let mut adv = vec![0.0f64; n + 1];
        let mut cluster_start = vec![false; n + 1];
        for run in &shaped.runs[para.runs.clone()] {
            let gl = &shaped.glyphs[run.glyphs.clone()];
            for (i, g) in gl.iter().enumerate() {
                let c = g.cluster as usize - p0;
                cluster_start[c] = true;
                adv[c] += g.adv as f64 * s;
                let next_same = gl.get(i + 1).is_some_and(|h| h.cluster == g.cluster);
                if !next_same {
                    adv[c] += track;
                }
            }
        }
        let mut prefix = vec![0.0f64; n + 1];
        let mut space_prefix = vec![0usize; n + 1];
        let mut space_w_prefix = vec![0.0f64; n + 1];
        let cjk = CjkGaps::new(ptext);
        for i in 0..n {
            prefix[i + 1] = prefix[i] + adv[i];
            let is_sp =
                ptext.is_char_boundary(i) && ptext[i..].chars().next().is_some_and(|ch| ch == ' ' || ch == '\u{3000}');
            space_prefix[i + 1] = space_prefix[i] + usize::from(is_sp);
            let sw = if is_sp { (adv[i] - track).max(0.0) } else { 0.0 };
            space_w_prefix[i + 1] = space_w_prefix[i] + sw;
        }

        let width_of = |a: usize, b: usize| -> f64 {
            if b <= a {
                return 0.0;
            }
            (prefix[b] - prefix[a] - track).max(0.0)
        };
        let visible_end = |a: usize, b: usize| -> usize {
            let mut e = b;
            while e > a {
                let ch = ptext[..e].chars().next_back().unwrap_or('x');
                if ch.is_whitespace() {
                    e -= ch.len_utf8();
                } else {
                    break;
                }
            }
            e
        };

        let mut para_slots: Vec<Slot> = Vec::new();
        let chosen: Vec<LineBreak> = match (slots, max_w) {
            (Some(all), _) => {
                let avail = &all[next_slot.min(all.len())..];
                if avail.is_empty() {
                    overflow = true;
                    break;
                }
                let bps = build_breakpoints(shaped, para, ptext, n, s, track, use_hyphen, &visible_end, &mut hyphen_em);
                let lig_widths = compute_ligature_split_widths(shaped, para, ptext, &bps, &cluster_start, s, track);
                let widths: Vec<f64> = avail.iter().map(|sl| sl.w).collect();
                let (placed, complete) = slot_break(
                    &bps,
                    &widths,
                    s,
                    opts.align == HAlign::Justify,
                    &width_of,
                    &space_prefix,
                    &space_w_prefix,
                    &cjk,
                    &lig_widths,
                );
                if !complete {
                    overflow = true;
                }
                para_slots = placed.iter().map(|&(_, k)| avail[k]).collect();
                next_slot += placed.last().map_or(1, |&(_, k)| k + 1);
                placed.into_iter().map(|(lb, _)| lb).collect()
            }
            (None, None) => vec![LineBreak {
                start: 0,
                vis_end: visible_end(0, n),
                starts_after_hyphen: None,
                ends_with_hyphen: None,
            }],
            (None, Some(w)) => {
                // Build candidate breakpoints.
                let mut bps =
                    build_breakpoints(shaped, para, ptext, n, s, track, use_hyphen, &visible_end, &mut hyphen_em);
                // Refine hyphen width estimates for any soft hyphen that splits a ligature cluster.
                let lig_widths = compute_ligature_split_widths(shaped, para, ptext, &bps, &cluster_start, s, track);
                // Ragged CJK text fills each line in turn, as CJK typesetting does; the
                // line-start and line-end rules are already in the breakpoints.
                let mut lines = if opts.align != HAlign::Justify && cjk.dominant(ptext) {
                    greedy_break(&bps, w, &width_of, &lig_widths)
                } else {
                    optimal_break(
                        &bps,
                        w,
                        s,
                        opts.align == HAlign::Justify,
                        &width_of,
                        &space_prefix,
                        &space_w_prefix,
                        &cjk,
                        &lig_widths,
                    )
                };
                // Handle Wrap::Char for any single unbreakable word that still overflows `w`.
                if opts.wrap == Wrap::Char {
                    lines = split_overflowing_lines(lines, ptext, w, &width_of, &adv, &cluster_start, track);
                }
                bps.clear();
                lines
            }
        };

        let count = chosen.len();
        for (li, lb) in chosen.into_iter().enumerate() {
            let glyphs = emit_line_glyphs(shaped, para, p0, ptext, &lb);
            let width = measure_glyphs(&glyphs, s, track);
            let (a, b) = (p0 + lb.start, p0 + lb.vis_end);
            let spaces = shaped.text[a..b].chars().filter(|c| *c == ' ' || *c == '\u{3000}').count();
            let cjk_gaps = cjk_gaps_in(&shaped.text[a..b]);
            let space_w_total = space_w_prefix[lb.vis_end] - space_w_prefix[lb.start];
            let last_of_paragraph = li + 1 == count;
            let slot = para_slots.get(li).copied();
            // The box width limits every line, wrapped or not.
            let limit = slot.map(|sl| sl.w).or(opts.width);
            if let Some(w) = limit {
                // Lines are chosen by summed advances; the drawn line can differ by a
                // kerning pair lost or gained at its edges, which is not an overflow.
                let slack = if slot.is_some() { 0.05 * s } else { 1e-4 };
                let allowed = if opts.align == HAlign::Justify && !last_of_paragraph && spaces > 0 {
                    w + MAX_SHRINK_FRAC * space_w_total + slack
                } else {
                    w + slack
                };
                if width > allowed {
                    overflow = true;
                }
            }
            raw.push(RawLine {
                text: a..b,
                glyphs,
                width,
                spaces,
                cjk_gaps,
                last_of_paragraph,
                rtl: para.rtl,
                hyphenated: lb.ends_with_hyphen.is_some(),
                slot,
            });
        }
    }
    (raw, overflow)
}

/// Places broken lines: baselines, alignment and justification, glyph positions, bounds.
fn position(
    shaped: &Shaped,
    opts: &LayoutOpts,
    raw: Vec<RawLine>,
    overflow: bool,
    ascent: f64,
    descent: f64,
    leading: f64,
) -> Layout {
    let s = opts.size;
    let track = opts.tracking / 1000.0 * s;
    let in_shape = raw.iter().any(|r| r.slot.is_some());
    let n_lines = raw.len().max(1);
    let block_h = ascent + descent + leading * (n_lines as f64 - 1.0);
    let mut first = match (opts.height, opts.valign) {
        (Some(h), VAlign::Center) if block_h <= h => opts.y + (h - block_h) / 2.0 + ascent,
        (Some(h), VAlign::Bottom) if block_h <= h => opts.y + h - descent - leading * (n_lines as f64 - 1.0),
        (Some(_), _) => opts.y + ascent,
        (None, VAlign::Baseline) => opts.y,
        (None, VAlign::Top) => opts.y + ascent,
        (None, VAlign::Center) => opts.y - block_h / 2.0 + ascent,
        (None, VAlign::Bottom) => opts.y - descent - leading * (n_lines as f64 - 1.0),
    };
    if opts.width.is_some() && opts.height.is_none() && opts.valign == VAlign::Baseline {
        // p5: text in a box without a height starts at the box top.
        first = opts.y + ascent;
    }
    if let Some(sl) = raw.first().and_then(|r| r.slot) {
        first = sl.baseline;
    }
    let mut out = Layout {
        size: s,
        leading,
        ascent,
        descent,
        glyphs: Vec::new(),
        lines: Vec::new(),
        bounds: (0.0, 0.0, 0.0, 0.0),
        overflow,
    };
    let (mut x0, mut x1) = (f64::INFINITY, f64::NEG_INFINITY);
    for (li, rl) in raw.iter().enumerate() {
        let baseline = rl.slot.map(|sl| sl.baseline).unwrap_or(first + leading * li as f64);
        if let (Some(h), false) = (opts.height, in_shape) {
            // Lines that do not fit the box height are dropped, the first one too.
            if baseline + descent > opts.y + h + 1e-6 {
                out.overflow = true;
                break;
            }
        }
        let (box_x, box_w) = match rl.slot {
            Some(sl) => (sl.x, Some(sl.w)),
            None => (opts.x, opts.width),
        };
        let justify =
            opts.align == HAlign::Justify && !rl.last_of_paragraph && rl.spaces + rl.cjk_gaps > 0 && box_w.is_some();
        let lw = if justify { box_w.unwrap_or(rl.width) } else { rl.width };
        let start_side_right = rl.rtl;
        let lx = match (box_w, opts.align) {
            (Some(_), HAlign::Left) => box_x,
            (Some(w), HAlign::Center) => box_x + (w - lw) / 2.0,
            (Some(w), HAlign::Right) => box_x + w - lw,
            (Some(w), HAlign::Justify) => {
                if !justify && start_side_right {
                    box_x + w - lw
                } else {
                    box_x
                }
            }
            (None, HAlign::Left | HAlign::Justify) => box_x,
            (None, HAlign::Center) => box_x - lw / 2.0,
            (None, HAlign::Right) => box_x - lw,
        };
        // Extra room goes to word spaces and CJK gaps alike; only spaces shrink.
        let cjk_stretch = justify && lw >= rl.width && rl.cjk_gaps > 0;
        let units = rl.spaces + if cjk_stretch { rl.cjk_gaps } else { 0 };
        let stretch = if justify && units > 0 { (lw - rl.width) / units as f64 } else { 0.0 };
        let g0 = out.glyphs.len();
        let mut pen = lx;
        let n = rl.glyphs.len();
        for (i, g) in rl.glyphs.iter().enumerate() {
            let mut a = g.adv as f64 * s;
            let last_of_cluster = rl.glyphs.get(i + 1).is_none_or(|h| h.cluster != g.cluster);
            if last_of_cluster && i + 1 < n {
                a += track;
            }
            if stretch != 0.0 {
                let ch = shaped.text[g.cluster as usize..].chars().next().unwrap_or('x');
                if (ch == ' ' || ch == '\u{3000}') && last_of_cluster {
                    a = (a + stretch).max(a * 0.4);
                } else if cjk_stretch && last_of_cluster && i + 1 < n && is_cjk_body(ch) {
                    a += stretch;
                }
            }
            out.glyphs.push(Placed {
                inst: g.inst,
                gid: g.gid,
                cluster: g.cluster,
                x: pen + g.dx as f64 * s,
                y: baseline - g.dy as f64 * s,
                advance: a,
                line: out.lines.len() as u32,
            });
            pen += a;
        }
        x0 = x0.min(lx);
        x1 = x1.max(lx + lw);
        out.lines.push(Line {
            text: rl.text.clone(),
            x: lx,
            baseline,
            width: lw,
            glyphs: g0..out.glyphs.len(),
            hyphenated: rl.hyphenated,
        });
    }
    match (out.lines.first(), out.lines.last()) {
        (Some(f), Some(l)) => {
            let top = f.baseline - ascent;
            out.bounds = (x0, top, (x1 - x0).max(0.0), l.baseline + descent - top);
        }
        _ => {
            // Nothing drawn: an empty box at the anchor.
            out.bounds = (opts.x, first - ascent, 0.0, 0.0);
        }
    }
    out
}

/// Line breaking into lines of varying width (slots in a shape): the same demerits as
/// [`optimal_break`] without fitness classes, minimized over breakpoints and slots. A
/// slot may stay empty (a narrow tip of the shape that no word fits). Returns each
/// line with the index of its slot, and whether the whole paragraph fit.
#[allow(clippy::too_many_arguments)]
fn slot_break(
    bps: &[Bp],
    widths: &[f64],
    s: f64,
    justify: bool,
    width_of: &impl Fn(usize, usize) -> f64,
    space_prefix: &[usize],
    space_w_prefix: &[f64],
    cjk: &CjkGaps,
    lig_widths: &HashMap<usize, (f64, f64)>,
) -> (Vec<(LineBreak, usize)>, bool) {
    let m = bps.len();
    let k_max = widths.len();
    let empty = LineBreak { start: 0, vis_end: 0, starts_after_hyphen: None, ends_with_hyphen: None };
    if m <= 1 || k_max == 0 {
        return (vec![(empty, 0)], m <= 1);
    }
    // State (j, k): the text up to breakpoint j set in the first k slots.
    const SKIP: usize = usize::MAX;
    const SKIP_COST: f64 = 1e7;
    let idx = |j: usize, k: usize| j * (k_max + 1) + k;
    let mut cost = vec![f64::INFINITY; m * (k_max + 1)];
    let mut prev = vec![0usize; m * (k_max + 1)];
    cost[idx(0, 0)] = 0.0;
    for i in 0..m - 1 {
        let start = bps[i].byte;
        let post_delta = lig_widths.get(&i).map(|x| x.1).unwrap_or(0.0);
        for k in 0..k_max {
            let ci = cost[idx(i, k)];
            if !ci.is_finite() {
                continue;
            }
            // Leave slot k empty.
            if ci + SKIP_COST < cost[idx(i, k + 1)] {
                cost[idx(i, k + 1)] = ci + SKIP_COST;
                prev[idx(i, k + 1)] = SKIP;
            }
            let w = widths[k];
            for j in i + 1..m {
                let end = bps[j].vis_end;
                if end < start {
                    continue;
                }
                let pre_delta = lig_widths.get(&j).map(|x| x.0).unwrap_or(0.0);
                let raw_w = (width_of(start, end) + bps[j].hyphen_w + pre_delta + post_delta).max(0.0);
                let spaces = space_prefix[end].saturating_sub(space_prefix[start]);
                let space_w = (space_w_prefix[end] - space_w_prefix[start]).max(0.0);
                let is_last = bps[j].kind == BreakKind::End;
                let forced = j == i + 1;
                let gaps = cjk.between(start, end);
                let shrink = if justify && !is_last { MAX_SHRINK_FRAC * space_w } else { 0.0 };
                let too_wide = raw_w > w + shrink + 1e-6;
                if too_wide && !forced {
                    break;
                }
                let demerit = if too_wide {
                    1e11
                } else if is_last {
                    1.0
                } else {
                    let diff = w - raw_w;
                    let r = if justify {
                        if diff >= 0.0 {
                            diff / (STRETCH_FRAC * space_w + CJK_STRETCH_EM * s * gaps as f64).max(0.15 * s)
                        } else {
                            -diff / shrink.max(1e-9)
                        }
                    } else {
                        (diff / w.max(1e-6)).max(0.0) * 3.0
                    };
                    let badness = if justify && spaces + gaps == 0 && diff > 1e-6 {
                        1e5
                    } else {
                        (100.0 * r * r * r.max(1.0)).min(1e5)
                    };
                    let penalty = match bps[j].kind {
                        BreakKind::SoftHyphen => 50.0,
                        BreakKind::ExplicitHyphen => 15.0,
                        _ => 0.0,
                    };
                    (1.0 + badness + penalty).powi(2)
                };
                let extra = if bps[i].kind.is_hyphen() && bps[j].kind.is_hyphen() { 3000.0 } else { 0.0 };
                let total = ci + demerit + extra;
                if total < cost[idx(j, k + 1)] {
                    cost[idx(j, k + 1)] = total;
                    prev[idx(j, k + 1)] = i;
                }
                if too_wide {
                    break;
                }
            }
        }
    }
    // The cheapest way to the end, or, when the slots run out first, the furthest point
    // reached.
    let mut end = (m - 1, SKIP);
    let mut best = f64::INFINITY;
    for k in 1..=k_max {
        if cost[idx(m - 1, k)] < best {
            best = cost[idx(m - 1, k)];
            end = (m - 1, k);
        }
    }
    let complete = end.1 != SKIP;
    if !complete {
        'outer: for j in (1..m - 1).rev() {
            for k in (1..=k_max).rev() {
                if cost[idx(j, k)].is_finite() {
                    end = (j, k);
                    break 'outer;
                }
            }
        }
        if end.1 == SKIP {
            return (Vec::new(), false);
        }
    }
    let mut lines = Vec::new();
    let (mut j, mut k) = end;
    while k > 0 {
        let i = prev[idx(j, k)];
        k -= 1;
        if i == SKIP {
            continue;
        }
        let (a, b) = (bps[i], bps[j]);
        lines.push((
            LineBreak {
                start: a.byte,
                vis_end: b.vis_end,
                starts_after_hyphen: (a.kind == BreakKind::SoftHyphen).then_some(a.word),
                ends_with_hyphen: (b.kind == BreakKind::SoftHyphen).then_some(b.word),
            },
            k,
        ));
        j = i;
    }
    lines.reverse();
    (lines, complete)
}

/// Where a paragraph's square-body CJK characters are, to count the gaps
/// justification may open on a line.
struct CjkGaps {
    /// Square-body characters before each byte.
    prefix: Vec<usize>,
    /// Whether the character ending at each byte is square-body.
    ends: Vec<bool>,
}

impl CjkGaps {
    fn new(ptext: &str) -> Self {
        let n = ptext.len();
        let mut prefix = vec![0usize; n + 1];
        let mut ends = vec![false; n + 1];
        let mut count = 0;
        let mut last = 0;
        for (i, c) in ptext.char_indices() {
            for p in &mut prefix[last + 1..=i] {
                *p = count;
            }
            let sq = is_cjk_body(c);
            count += usize::from(sq);
            let e = i + c.len_utf8();
            for p in &mut prefix[i + 1..=e] {
                *p = count;
            }
            ends[e] = sq;
            last = e;
        }
        CjkGaps { prefix, ends }
    }

    /// Whether square-body characters are most of the paragraph's visible text.
    fn dominant(&self, ptext: &str) -> bool {
        let visible = ptext.chars().filter(|c| !c.is_whitespace()).count();
        2 * self.prefix[ptext.len()] > visible
    }

    /// Gaps on the line from byte `start` to `end`: one after each square-body
    /// character but the line's last.
    fn between(&self, start: usize, end: usize) -> usize {
        if end <= start {
            return 0;
        }
        (self.prefix[end] - self.prefix[start]).saturating_sub(usize::from(self.ends[end]))
    }
}

/// Builds the sorted list of candidate breakpoints (Unicode linebreaks + hyphenation points).
#[allow(clippy::too_many_arguments)]
fn build_breakpoints(
    shaped: &Shaped,
    para: &Paragraph,
    ptext: &str,
    n: usize,
    s: f64,
    track: f64,
    use_hyphen: bool,
    visible_end: &impl Fn(usize, usize) -> usize,
    hyphen_em: &mut HashMap<u16, f64>,
) -> Vec<Bp> {
    let mut bps = Vec::new();
    bps.push(Bp { byte: 0, vis_end: 0, kind: BreakKind::Start, hyphen_w: 0.0, word: (0, 0) });

    let mut uax: Vec<usize> = linebreaks(ptext)
        .filter(|(_, o)| matches!(o, BreakOpportunity::Allowed | BreakOpportunity::Mandatory))
        .map(|(i, _)| i)
        .filter(|&i| i > 0)
        .collect();
    if uax.last() != Some(&n) {
        uax.push(n);
    }

    let hpts: Vec<HyphenPoint> = if use_hyphen { hyphen_points(ptext, &shaped.language_tag) } else { Vec::new() };
    let mut ui = 0;
    let mut hi = 0;

    let mut get_hyphen_w = |byte_in_para: usize| -> f64 {
        let abs_b = para.text.start + byte_in_para;
        let inst = find_run_for_byte(shaped, para, abs_b).map(|r| r.inst).unwrap_or(0);
        let em_w = *hyphen_em.entry(inst).or_insert_with(|| shaped.hyphen_advance(inst as usize) as f64);
        (em_w * s + track).max(0.0)
    };

    while ui < uax.len() || hi < hpts.len() {
        let next_u = uax.get(ui).copied().unwrap_or(usize::MAX);
        let next_h = hpts.get(hi).map(|h| h.byte).unwrap_or(usize::MAX);
        if next_u <= next_h {
            ui += 1;
            if next_u == next_h {
                hi += 1;
            }
            let ve = visible_end(0, next_u);
            let kind = if next_u == n {
                BreakKind::End
            } else {
                let before_b = ptext[..next_u].chars().next_back();
                let before_ve = ptext[..ve].chars().next_back();
                if before_b.is_some_and(char::is_whitespace) {
                    BreakKind::Space
                } else if matches!(before_ve, Some('-' | '\u{2010}' | '\u{2013}' | '\u{2014}' | '/')) {
                    BreakKind::ExplicitHyphen
                } else {
                    BreakKind::Space
                }
            };
            bps.push(Bp { byte: next_u, vis_end: ve, kind, hyphen_w: 0.0, word: (0, 0) });
        } else {
            let hp = hpts[hi];
            hi += 1;
            if hp.byte > 0 && hp.byte < n {
                let hw = get_hyphen_w(hp.byte.saturating_sub(1));
                bps.push(Bp {
                    byte: hp.byte,
                    vis_end: hp.byte,
                    kind: BreakKind::SoftHyphen,
                    hyphen_w: hw,
                    word: (hp.word_start, hp.word_end),
                });
            }
        }
    }
    bps
}

/// For any soft hyphen that falls strictly inside a multi-char ligature cluster (such as
/// `of-fice` splitting `ffi`), precomputes exact `(pre_delta, post_delta)` width adjustments
/// by shaping the two halves once.
fn compute_ligature_split_widths(
    shaped: &Shaped,
    para: &Paragraph,
    ptext: &str,
    bps: &[Bp],
    cluster_start: &[bool],
    s: f64,
    track: f64,
) -> HashMap<usize, (f64, f64)> {
    let mut map = HashMap::new();
    let p0 = para.text.start;
    for (bi, bp) in bps.iter().enumerate() {
        if bp.kind != BreakKind::SoftHyphen {
            continue;
        }
        // Only needed when the split point is not a cluster start (i.e. inside a ligature).
        if cluster_start[bp.byte] {
            continue;
        }
        let (w0, w1) = bp.word;
        let Some(run) = find_run_for_byte(shaped, para, p0 + w0) else {
            continue;
        };
        let rtl = run.level % 2 == 1;
        let pre_str = format!("{}-", strip_soft_hyphens(&ptext[w0..bp.byte]));
        let post_str = strip_soft_hyphens(&ptext[bp.byte..w1]);
        let pre_g = shaped.shape_fragment(
            &pre_str,
            run.inst as usize,
            rtl,
            run.script,
            (p0 + w0) as u32,
            (p0 + bp.byte) as u32,
        );
        let post_g = shaped.shape_fragment(
            &post_str,
            run.inst as usize,
            rtl,
            run.script,
            (p0 + bp.byte) as u32,
            (p0 + w1) as u32,
        );
        let orig_g: Vec<SGlyph> = shaped.glyphs[run.glyphs.clone()]
            .iter()
            .filter(|g| (g.cluster as usize) >= p0 + w0 && (g.cluster as usize) < p0 + w1)
            .copied()
            .collect();
        let pre_actual = measure_glyphs(&pre_g, s, track);
        let post_actual = measure_glyphs(&post_g, s, track);
        let orig_before: Vec<SGlyph> = orig_g.iter().filter(|g| (g.cluster as usize) < p0 + bp.byte).copied().collect();
        let orig_after: Vec<SGlyph> = orig_g.iter().filter(|g| (g.cluster as usize) >= p0 + bp.byte).copied().collect();
        let approx_pre = measure_glyphs(&orig_before, s, track) + bp.hyphen_w;
        let approx_post = measure_glyphs(&orig_after, s, track);
        map.insert(bi, (pre_actual - approx_pre, post_actual - approx_post));
    }
    map
}

/// Optimal-fit Knuth-Plass dynamic programming line breaker.
///
/// Tracks 4 TeX fitness classes (tight, normal, loose, very loose) so adjacent lines
/// avoid jarring spacing jumps, penalizes consecutive hyphens (ladders) and hyphens on
/// the penultimate line, and discourages single-word widows on the final line.
#[allow(clippy::too_many_arguments)]
fn optimal_break(
    bps: &[Bp],
    w: f64,
    s: f64,
    justify: bool,
    width_of: &impl Fn(usize, usize) -> f64,
    space_prefix: &[usize],
    space_w_prefix: &[f64],
    cjk: &CjkGaps,
    lig_widths: &HashMap<usize, (f64, f64)>,
) -> Vec<LineBreak> {
    let m = bps.len();
    if m <= 1 {
        return vec![LineBreak { start: 0, vis_end: 0, starts_after_hyphen: None, ends_with_hyphen: None }];
    }

    // 4 fitness classes per breakpoint: 0=tight, 1=normal, 2=loose, 3=very-loose.
    const CLASSES: usize = 4;
    let mut cost = vec![[f64::INFINITY; CLASSES]; m];
    let mut prev = vec![[(0usize, 0usize); CLASSES]; m];
    cost[0][1] = 0.0;

    for i in 0..m - 1 {
        let any_reachable = cost[i].iter().any(|c| c.is_finite());
        if !any_reachable {
            continue;
        }
        let start = bps[i].byte;
        let prev_hyph = bps[i].kind.is_hyphen();
        let post_delta = lig_widths.get(&i).map(|x| x.1).unwrap_or(0.0);

        for j in i + 1..m {
            let end = bps[j].vis_end;
            if end < start {
                continue;
            }
            let pre_delta = lig_widths.get(&j).map(|x| x.0).unwrap_or(0.0);
            let raw_w = (width_of(start, end) + bps[j].hyphen_w + pre_delta + post_delta).max(0.0);
            let spaces = space_prefix[end].saturating_sub(space_prefix[start]);
            let space_w = (space_w_prefix[end] - space_w_prefix[start]).max(0.0);
            let gaps = cjk.between(start, end);
            let is_last = bps[j].kind == BreakKind::End;
            let forced = j == i + 1;

            let (line_demerit, fit_class, too_wide) = if justify {
                if is_last {
                    if raw_w > w + 1e-6 {
                        if !forced {
                            break;
                        }
                        (1e12, 0usize, true)
                    } else {
                        // Last line is ragged; gently discourage a tiny one-word widow.
                        let widow = if i > 0 && spaces == 0 && raw_w < 0.15 * w { 4000.0 } else { 0.0 };
                        (1.0 + widow, 1usize, false)
                    }
                } else {
                    let diff = w - raw_w;
                    let stretch_cap = (STRETCH_FRAC * space_w + CJK_STRETCH_EM * s * gaps as f64).max(0.15 * s);
                    let shrink_cap = MAX_SHRINK_FRAC * space_w;
                    if diff < -shrink_cap - 1e-6 {
                        if !forced {
                            break;
                        }
                        (1e12, 0usize, true)
                    } else if spaces + gaps == 0 && diff > 1e-6 {
                        // A single word on a non-last justified line cannot be justified by word
                        // spacing; penalize it above any multi-word line so it is only chosen when
                        // no multi-word break exists.
                        let slack = diff / w.max(1.0);
                        (1e10 + slack * 1e10, 3usize, false)
                    } else {
                        let ratio = if diff >= 0.0 {
                            diff / stretch_cap
                        } else if shrink_cap > 1e-9 {
                            diff / shrink_cap
                        } else {
                            0.0
                        };
                        let r = ratio.abs();
                        // TeX cubic badness up to r ≈ 4.64, then monotonic linear ramp so very
                        // narrow measures still distinguish loose lines from very loose ones.
                        let badness = if r <= 4.64 { 100.0 * r * r * r } else { 10_000.0 + 2_000.0 * (r - 4.64) };
                        let penalty = match bps[j].kind {
                            BreakKind::SoftHyphen => 50.0,
                            BreakKind::ExplicitHyphen => 15.0,
                            _ => 0.0,
                        };
                        let fc = if ratio < -0.5 {
                            0
                        } else if ratio <= 0.5 {
                            1
                        } else if ratio <= 1.0 {
                            2
                        } else {
                            3
                        };
                        ((1.0 + badness + penalty).powi(2), fc, false)
                    }
                }
            } else {
                // Ragged alignment (Left / Center / Right): never exceed `w` unless forced.
                if raw_w > w + 1e-6 {
                    if !forced {
                        break;
                    }
                    (1e11, 1usize, true)
                } else if is_last {
                    let widow = if i > 0 && spaces == 0 && raw_w < 0.12 * w { 3000.0 } else { 0.0 };
                    (1.0 + widow, 1usize, false)
                } else {
                    let slack = ((w - raw_w) / w.max(1e-6)).max(0.0);
                    let badness = (100.0 * (slack * 3.0).powi(2)).min(10_000.0);
                    let penalty = match bps[j].kind {
                        BreakKind::SoftHyphen => 50.0,
                        BreakKind::ExplicitHyphen => 15.0,
                        _ => 0.0,
                    };
                    ((1.0 + badness + penalty).powi(2), 1usize, false)
                }
            };

            let mut extra = 0.0;
            if prev_hyph && bps[j].kind.is_hyphen() {
                // Strongly discourage consecutive hyphenated lines (ladders).
                extra += 3000.0;
            }
            if prev_hyph && is_last {
                // Discourage hyphenating the penultimate line of a paragraph.
                extra += 2000.0;
            }

            for fi in 0..CLASSES {
                let ci = cost[i][fi];
                if !ci.is_finite() {
                    continue;
                }
                let fit_pen = if justify && i > 0 && !is_last && (fit_class as isize - fi as isize).abs() > 1 {
                    1000.0
                } else {
                    0.0
                };
                let total = ci + line_demerit + extra + fit_pen;
                if total < cost[j][fit_class] {
                    cost[j][fit_class] = total;
                    prev[j][fit_class] = (i, fi);
                }
            }

            if too_wide {
                break;
            }
        }
    }

    // Reconstruct optimal path from the best fitness class at the final breakpoint.
    let mut best_fc = 0;
    for fc in 1..CLASSES {
        if cost[m - 1][fc] < cost[m - 1][best_fc] {
            best_fc = fc;
        }
    }
    let mut chain: Vec<usize> = Vec::new();
    let mut cur = (m - 1, best_fc);
    chain.push(cur.0);
    while cur.0 > 0 {
        let p = prev[cur.0][cur.1];
        chain.push(p.0);
        cur = p;
    }
    chain.reverse();

    let mut out = Vec::with_capacity(chain.len().saturating_sub(1));
    for win in chain.windows(2) {
        let (bi, bj) = (win[0], win[1]);
        let start_bp = bps[bi];
        let end_bp = bps[bj];
        out.push(LineBreak {
            start: start_bp.byte,
            vis_end: end_bp.vis_end,
            starts_after_hyphen: (start_bp.kind == BreakKind::SoftHyphen).then_some(start_bp.word),
            ends_with_hyphen: (end_bp.kind == BreakKind::SoftHyphen).then_some(end_bp.word),
        });
    }
    out
}

/// Line breaking that fills each line before starting the next (the way CJK text is
/// set): every line takes the furthest breakpoint that fits, or the nearest one when
/// none does.
fn greedy_break(
    bps: &[Bp],
    w: f64,
    width_of: &impl Fn(usize, usize) -> f64,
    lig_widths: &HashMap<usize, (f64, f64)>,
) -> Vec<LineBreak> {
    let m = bps.len();
    if m <= 1 {
        return vec![LineBreak { start: 0, vis_end: 0, starts_after_hyphen: None, ends_with_hyphen: None }];
    }
    let mut out = Vec::new();
    let mut i = 0;
    while i < m - 1 {
        let start = bps[i].byte;
        let post_delta = lig_widths.get(&i).map(|x| x.1).unwrap_or(0.0);
        let mut best = i + 1;
        for j in i + 1..m {
            let end = bps[j].vis_end;
            if end < start {
                continue;
            }
            let pre_delta = lig_widths.get(&j).map(|x| x.0).unwrap_or(0.0);
            if width_of(start, end) + bps[j].hyphen_w + pre_delta + post_delta > w + 1e-6 {
                break;
            }
            best = j;
        }
        let (a, b) = (bps[i], bps[best]);
        out.push(LineBreak {
            start: a.byte,
            vis_end: b.vis_end,
            starts_after_hyphen: (a.kind == BreakKind::SoftHyphen).then_some(a.word),
            ends_with_hyphen: (b.kind == BreakKind::SoftHyphen).then_some(b.word),
        });
        i = best;
    }
    out
}

/// For `Wrap::Char`, breaks any single unbreakable word that overflows `w` at cluster boundaries.
fn split_overflowing_lines(
    lines: Vec<LineBreak>,
    ptext: &str,
    w: f64,
    width_of: &impl Fn(usize, usize) -> f64,
    adv: &[f64],
    cluster_start: &[bool],
    track: f64,
) -> Vec<LineBreak> {
    // Per-character widths: a cluster of several characters (a ligature) shares its
    // advance among them, so a cut inside it is measured fairly; the pieces are
    // re-shaped when the line is emitted.
    let n = ptext.len();
    let mut char_prefix = vec![0.0f64; n + 1];
    {
        let mut i = 0;
        while i < n {
            let mut j = i + 1;
            while j < n && !cluster_start[j] {
                j += 1;
            }
            let chars: Vec<usize> = ptext[i..j].char_indices().map(|(k, _)| i + k).collect();
            let share = adv[i] / chars.len().max(1) as f64;
            for (k, &c) in chars.iter().enumerate() {
                let next = chars.get(k + 1).copied().unwrap_or(j);
                char_prefix[next] = char_prefix[c] + share;
                for b in c + 1..next {
                    char_prefix[b] = char_prefix[c];
                }
            }
            i = j;
        }
    }
    let char_width =
        |a: usize, b: usize| -> f64 { if b <= a { 0.0 } else { (char_prefix[b] - char_prefix[a] - track).max(0.0) } };
    let mut out = Vec::with_capacity(lines.len());
    for lb in lines {
        if lb.ends_with_hyphen.is_some()
            || lb.starts_after_hyphen.is_some()
            || width_of(lb.start, lb.vis_end) <= w + 1e-9
        {
            out.push(lb);
            continue;
        }
        let mut ls = lb.start;
        while ls < lb.vis_end {
            if width_of(ls, lb.vis_end) <= w + 1e-9 {
                out.push(LineBreak {
                    start: ls,
                    vis_end: lb.vis_end,
                    starts_after_hyphen: None,
                    ends_with_hyphen: None,
                });
                break;
            }
            if char_width(ls, lb.vis_end) <= w + 1e-9 {
                out.push(LineBreak {
                    start: ls,
                    vis_end: lb.vis_end,
                    starts_after_hyphen: None,
                    ends_with_hyphen: None,
                });
                break;
            }
            let mut cut = ls;
            for (ci, ch) in ptext[ls..lb.vis_end].char_indices() {
                let end = ls + ci + ch.len_utf8();
                if char_width(ls, end) > w && cut > ls {
                    break;
                }
                cut = end;
            }
            // Keep combining marks with their base letter.
            while cut < lb.vis_end && ptext[cut..].chars().next().is_some_and(is_mark) {
                cut += ptext[cut..].chars().next().map_or(1, char::len_utf8);
            }
            if cut == ls {
                cut = lb.vis_end;
            }
            out.push(LineBreak { start: ls, vis_end: cut, starts_after_hyphen: None, ends_with_hyphen: None });
            ls = cut;
        }
    }
    out
}

/// Combining marks and joiners that never start a line.
fn is_mark(c: char) -> bool {
    matches!(c as u32,
        0x0300..=0x036F | 0x0483..=0x0489 | 0x0591..=0x05BD | 0x05BF | 0x05C1..=0x05C2 | 0x05C4..=0x05C5
        | 0x05C7 | 0x0610..=0x061A | 0x064B..=0x065F | 0x0670 | 0x06D6..=0x06DC | 0x06DF..=0x06E4
        | 0x06E7..=0x06E8 | 0x06EA..=0x06ED | 0x0900..=0x0903 | 0x093A..=0x094F | 0x0951..=0x0957
        | 0x0962..=0x0963 | 0x1AB0..=0x1AFF | 0x1DC0..=0x1DFF | 0x200C..=0x200D | 0x20D0..=0x20FF
        | 0xFE00..=0xFE0F | 0xFE20..=0xFE2F | 0x1F3FB..=0x1F3FF | 0xE0100..=0xE01EF)
}

fn find_run_for_byte<'a>(shaped: &'a Shaped, para: &Paragraph, abs_byte: usize) -> Option<&'a SRun> {
    shaped.runs[para.runs.clone()].iter().find(|r| r.text.start <= abs_byte && abs_byte < r.text.end)
}

fn strip_soft_hyphens(s: &str) -> std::borrow::Cow<'_, str> {
    if s.contains('\u{00AD}') {
        std::borrow::Cow::Owned(s.replace('\u{00AD}', ""))
    } else {
        std::borrow::Cow::Borrowed(s)
    }
}

/// Emits visual-order glyphs for one laid-out line, cleanly re-shaping split words at
/// hyphenation boundaries so ligatures split properly and kerning with `'-'` is exact.
fn emit_line_glyphs(shaped: &Shaped, para: &Paragraph, p0: usize, ptext: &str, lb: &LineBreak) -> Vec<SGlyph> {
    let a = p0 + lb.start;
    let b = p0 + lb.vis_end;

    // Ranges in absolute bytes that will be re-shaped rather than sliced from the pre-shaped run.
    let head_reshape: Option<(usize, usize)> = lb.starts_after_hyphen.map(|(_, w1)| {
        let he = w1.min(lb.vis_end);
        (p0 + lb.start, p0 + he)
    });
    let tail_reshape: Option<(usize, usize)> = lb.ends_with_hyphen.map(|(w0, _)| {
        let ts = w0.max(lb.start);
        (p0 + ts, p0 + lb.vis_end)
    });
    // When one long word is hyphenated on both ends of the same line, shape it once with trailing '-'.
    let single_double_split =
        matches!((head_reshape, tail_reshape), (Some((ha, hb)), Some((ta, tb))) if ta <= hb && ha <= tb);

    let mut parts: Vec<(u8, Vec<SGlyph>)> = Vec::new();
    for run in &shaped.runs[para.runs.clone()] {
        if run.text.end <= a || run.text.start >= b {
            continue;
        }
        let ra = run.text.start.max(a);
        let rb = run.text.end.min(b);
        let rtl_run = run.level % 2 == 1;
        let max_cl = b.saturating_sub(1).max(a) as u32;

        let mut gs: Vec<SGlyph> = Vec::new();
        if single_double_split {
            if let Some((ta, tb)) = tail_reshape {
                if ra <= ta && tb <= rb {
                    let s_frag = format!("{}-", strip_soft_hyphens(&ptext[ta - p0..tb - p0]));
                    gs.extend(shaped.shape_fragment(
                        &s_frag,
                        run.inst as usize,
                        rtl_run,
                        run.script,
                        ta as u32,
                        max_cl,
                    ));
                    if !gs.is_empty() {
                        parts.push((run.level, gs));
                    }
                    continue;
                }
            }
        }

        let mut slice_a = ra;
        let mut slice_b = rb;

        let mut head_g = Vec::new();
        if let Some((ha, hb)) = head_reshape {
            if ha >= ra && hb <= rb && hb > ha {
                let frag = strip_soft_hyphens(&ptext[ha - p0..hb - p0]);
                head_g = shaped.shape_fragment(&frag, run.inst as usize, rtl_run, run.script, ha as u32, max_cl);
                slice_a = hb;
            }
        }

        let mut tail_g = Vec::new();
        if let Some((ta, tb)) = tail_reshape {
            if ta >= slice_a && tb <= rb && tb > ta {
                let frag = format!("{}-", strip_soft_hyphens(&ptext[ta - p0..tb - p0]));
                tail_g = shaped.shape_fragment(&frag, run.inst as usize, rtl_run, run.script, ta as u32, max_cl);
                slice_b = ta;
            }
        }

        let run_g = &shaped.glyphs[run.glyphs.clone()];
        let mid_g: Vec<SGlyph> = if slice_a < slice_b {
            // A line edge inside the run that is not a safe break (inside a ligature, or
            // between letters that join or change form) needs the slice shaped on its
            // own, so the letters take the forms they have at a line end.
            let cut_a = slice_a > run.text.start && !safe_break(run_g, rtl_run, slice_a);
            let cut_b = slice_b < run.text.end && !safe_break(run_g, rtl_run, slice_b);
            if cut_a || cut_b {
                let frag = strip_soft_hyphens(&ptext[slice_a - p0..slice_b - p0]);
                shaped.shape_fragment(&frag, run.inst as usize, rtl_run, run.script, slice_a as u32, max_cl)
            } else {
                run_g[cluster_slice(run_g, rtl_run, slice_a, slice_b)].to_vec()
            }
        } else {
            Vec::new()
        };

        if rtl_run {
            gs.extend(tail_g);
            gs.extend(mid_g);
            gs.extend(head_g);
        } else {
            gs.extend(head_g);
            gs.extend(mid_g);
            gs.extend(tail_g);
        }

        if !gs.is_empty() {
            parts.push((run.level, gs));
        }
    }
    reorder_visual(&mut parts);
    parts.into_iter().flat_map(|(_, g)| g).collect()
}

/// The glyphs of a run (in visual order) whose clusters lie in `a..b`. Clusters rise
/// along a left-to-right run and fall along a right-to-left one, so this is a range.
fn cluster_slice(glyphs: &[SGlyph], rtl: bool, a: usize, b: usize) -> Range<usize> {
    if rtl {
        let i0 = glyphs.partition_point(|g| g.cluster as usize >= b);
        let i1 = glyphs.partition_point(|g| g.cluster as usize >= a);
        i0..i1.max(i0)
    } else {
        let i0 = glyphs.partition_point(|g| (g.cluster as usize) < a);
        let i1 = glyphs.partition_point(|g| (g.cluster as usize) < b);
        i0..i1.max(i0)
    }
}

/// Whether a run can be cut before byte `x` and its two sides drawn with the glyphs
/// shaped for the whole run: `x` starts a cluster and the shaper did not mark the
/// cluster unsafe to break.
fn safe_break(glyphs: &[SGlyph], rtl: bool, x: usize) -> bool {
    let r = cluster_slice(glyphs, rtl, x, x + 1);
    let mut any = false;
    for g in &glyphs[r] {
        if g.cluster as usize != x {
            continue;
        }
        any = true;
        if g.unsafe_break {
            return false;
        }
    }
    any
}

/// Exact natural width of a visual glyph sequence at `size` with `track`.
fn measure_glyphs(glyphs: &[SGlyph], size: f64, track: f64) -> f64 {
    let n = glyphs.len();
    let mut w = 0.0;
    for (i, g) in glyphs.iter().enumerate() {
        w += g.adv as f64 * size;
        let last_of_cluster = glyphs.get(i + 1).is_none_or(|h| h.cluster != g.cluster);
        if last_of_cluster && i + 1 < n {
            w += track;
        }
    }
    w.max(0.0)
}

/// Orders runs for display (Unicode bidi rule L2): from the highest level down to
/// the lowest odd level, reverse every sequence of runs at that level or above.
fn reorder_visual(parts: &mut [(u8, Vec<SGlyph>)]) {
    if parts.len() < 2 {
        return;
    }
    let max = parts.iter().map(|p| p.0).max().unwrap_or(0);
    let min_odd = parts.iter().map(|p| p.0).filter(|l| l % 2 == 1).min().unwrap_or(max + 1);
    let mut level = max;
    while level >= min_odd && level > 0 {
        let mut i = 0;
        while i < parts.len() {
            if parts[i].0 >= level {
                let mut j = i;
                while j < parts.len() && parts[j].0 >= level {
                    j += 1;
                }
                parts[i..j].reverse();
                i = j;
            } else {
                i += 1;
            }
        }
        level -= 1;
    }
}

/// The widest line of `shaped` at size 1 with no wrapping.
pub fn natural_width(shaped: &Shaped, opts: &LayoutOpts) -> f64 {
    let o = LayoutOpts { size: 1.0, width: None, height: None, wrap: Wrap::None, leading: Some(1.0), ..*opts };
    layout(shaped, &o).lines.iter().map(|l| l.width).fold(0.0, f64::max)
}

/// How text is sized to its box.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Default)]
pub enum Fit {
    /// Use the given size.
    #[default]
    None,
    /// The size that makes the longest line exactly the box width (no wrapping).
    Width,
    /// The largest size at which the wrapped text fits the box.
    Box,
    /// Like `Box`, but never larger than the given size.
    Shrink,
}

/// Lays out with fitting. Leading scales with the size when it was given.
pub fn layout_fit(shaped: &Shaped, opts: &LayoutOpts, fit: Fit) -> Layout {
    layout_fit_in(shaped, opts, fit, None)
}

/// The longest piece of a paragraph that cannot be broken, at size 1.
fn longest_piece(shaped: &Shaped, opts: &LayoutOpts) -> f64 {
    let o = LayoutOpts { size: 1.0, width: Some(1e-9), height: None, leading: Some(1.0), ..*opts };
    layout(shaped, &o).lines.iter().map(|l| l.width).fold(0.0, f64::max)
}

/// Lays out with fitting, optionally flowing inside a shape (see [`layout_in`]).
pub fn layout_fit_in(shaped: &Shaped, opts: &LayoutOpts, fit: Fit, inside: Option<&[[f64; 2]]>) -> Layout {
    let base = opts.size.max(1e-6);
    let scaled = |size: f64| LayoutOpts { size, leading: opts.leading.map(|l| l * size / base), ..*opts };
    let m = shaped.insts[shaped.primary].face.metrics;
    let line_h = (m.ascent + m.descent).max(1e-3) as f64;
    let inside = inside.filter(|p| p.len() >= 3);
    match fit {
        Fit::None => layout_in(shaped, opts, inside),
        Fit::Width => {
            let Some(w) = opts.width else { return layout_in(shaped, opts, inside) };
            let nw = natural_width(shaped, opts);
            let size = if nw > 0.0 { w / nw } else { base };
            let o = LayoutOpts { wrap: Wrap::None, ..scaled(size) };
            layout(shaped, &o)
        }
        Fit::Box | Fit::Shrink => {
            let longest = longest_piece(shaped, opts);
            let (fits, mut hi): (Box<dyn Fn(f64) -> bool>, f64) = match (inside, opts.width) {
                (Some(poly), _) => {
                    let top = poly.iter().map(|p| p[1]).fold(f64::INFINITY, f64::min);
                    let bottom = poly.iter().map(|p| p[1]).fold(f64::NEG_INFINITY, f64::max);
                    let f = move |size: f64| !layout_in(shaped, &scaled(size), Some(poly)).overflow;
                    (Box::new(f), (bottom - top).max(0.0) / line_h)
                }
                (None, Some(w)) => {
                    let h = opts.height;
                    let f = move |size: f64| -> bool {
                        let o = LayoutOpts { height: None, ..scaled(size) };
                        let l = layout(shaped, &o);
                        let tall = h.is_none_or(|h| l.bounds.3 <= h + 1e-9);
                        tall && !l.overflow && l.lines.iter().all(|ln| ln.width <= w + 1e-9)
                    };
                    // No word may be wider than the box; nor a line taller than it.
                    let mut hi = if longest > 0.0 { w / longest } else { base * 4.0 };
                    if let Some(h) = h {
                        hi = hi.min(h / line_h);
                    }
                    (Box::new(f), hi)
                }
                (None, None) => return layout(shaped, opts),
            };
            if fit == Fit::Shrink {
                hi = hi.min(base);
            }
            let size = if fits(hi) {
                hi
            } else {
                let mut lo = 0.0;
                for _ in 0..40 {
                    let mid = 0.5 * (lo + hi);
                    if fits(mid) {
                        lo = mid;
                    } else {
                        hi = mid;
                    }
                    if hi - lo < 1e-4 * hi {
                        break;
                    }
                }
                if lo > 0.0 { lo } else { hi * 0.5 }
            };
            if inside.is_some() {
                return layout_in(shaped, &scaled(size), inside);
            }
            // Keep the box height so vertical alignment places the block in the box.
            layout(shaped, &LayoutOpts { height: opts.height.map(|h| h + 1e-6), ..scaled(size) })
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fonts::book;
    use crate::shape::{ShapeStyle, shape};

    fn shaped(text: &str) -> Shaped {
        shape(text, &ShapeStyle::new(book().default_face())).unwrap()
    }

    #[test]
    fn wraps_to_width_and_aligns() {
        let s = shaped("the quick brown fox jumps over the lazy dog");
        let o = LayoutOpts { size: 10.0, width: Some(60.0), ..Default::default() };
        let l = layout(&s, &o);
        assert!(l.lines.len() >= 3);
        assert!(l.lines.iter().all(|ln| ln.width <= 60.0));
        let r = layout(&s, &LayoutOpts { align: HAlign::Right, ..o });
        for ln in &r.lines {
            assert!((ln.x + ln.width - 60.0).abs() < 1e-6);
        }
        let j = layout(&s, &LayoutOpts { align: HAlign::Justify, ..o });
        let n = j.lines.len();
        for ln in &j.lines[..n - 1] {
            let last = &j.glyphs[ln.glyphs.end - 1];
            assert!((last.x + last.advance - 60.0).abs() < 0.5, "{} {}", last.x, last.advance);
        }
    }

    #[test]
    fn justified_narrow_column_hyphenates_and_evens_spacing() {
        let text = "Typography is the craft of endowing human language with a durable visual form. \
                    A well set page invites the eye to rest with quiet word spaces and even color \
                    across narrow measures.";
        let s = shape(text, &ShapeStyle::new(book().find("EB Garamond", 400.0, false).unwrap())).unwrap();
        let base = LayoutOpts { size: 16.0, width: Some(190.0), align: HAlign::Justify, ..Default::default() };
        let with_hyph = layout(&s, &LayoutOpts { hyphenate: Hyphenate::On, ..base });
        let no_hyph = layout(&s, &LayoutOpts { hyphenate: Hyphenate::Off, ..base });

        assert!(with_hyph.lines.iter().any(|l| l.hyphenated), "narrow justified measure should insert hyphens");
        // Max word-space advance on interior lines should be significantly tighter with hyphenation.
        let max_space = |lay: &Layout| -> f64 {
            let n = lay.lines.len();
            lay.lines[..n.saturating_sub(1)]
                .iter()
                .flat_map(|ln| &lay.glyphs[ln.glyphs.clone()])
                .filter(|g| s.text[g.cluster as usize..].starts_with(' '))
                .map(|g| g.advance)
                .fold(0.0, f64::max)
        };
        assert!(
            max_space(&with_hyph) < max_space(&no_hyph),
            "hyphenated max space {:.2} should be tighter than unhyphenated {:.2}",
            max_space(&with_hyph),
            max_space(&no_hyph)
        );
        // Every justified interior line lands flush on the right edge.
        let n = with_hyph.lines.len();
        for ln in &with_hyph.lines[..n - 1] {
            let last = &with_hyph.glyphs[ln.glyphs.end - 1];
            assert!((last.x + last.advance - 190.0).abs() < 0.1, "{} + {}", last.x, last.advance);
        }
    }

    #[test]
    fn hyphenation_splits_ligatures_cleanly() {
        // "office" in EB Garamond forms an "ffi" ligature; breaking at "of-fice" must split it cleanly.
        let s =
            shape("very official office", &ShapeStyle::new(book().find("EB Garamond", 400.0, false).unwrap())).unwrap();
        let o = LayoutOpts {
            size: 16.0,
            width: Some(72.0),
            align: HAlign::Justify,
            hyphenate: Hyphenate::On,
            ..Default::default()
        };
        let l = layout(&s, &o);
        assert!(l.lines.len() >= 2);
        assert!(!l.glyphs.is_empty());
    }

    #[test]
    fn fit_width_is_exact() {
        let s = shaped("POSTER");
        let o = LayoutOpts { size: 10.0, width: Some(300.0), ..Default::default() };
        let l = layout_fit(&s, &o, Fit::Width);
        assert!((l.lines[0].width - 300.0).abs() < 1e-6);
    }

    #[test]
    fn fit_box_fits() {
        let s = shaped("a few words that must fit inside a small box");
        let o = LayoutOpts { size: 10.0, width: Some(100.0), height: Some(80.0), ..Default::default() };
        let l = layout_fit(&s, &o, Fit::Box);
        assert!(l.bounds.3 <= 80.0 + 1e-6);
        assert!(l.size > 8.0, "size {}", l.size);
        assert!(!l.overflow);
    }

    #[test]
    fn rtl_line_is_reversed() {
        crate::fonts::ensure_test_fallback_fonts();
        let s = shaped("abc שלום def");
        let l = layout(&s, &LayoutOpts { size: 10.0, ..Default::default() });
        let xs: Vec<f64> = l.glyphs.iter().map(|g| g.x).collect();
        assert!(xs.windows(2).all(|w| w[1] >= w[0] - 1e-9), "glyphs placed left to right in visual order");
        // The Hebrew word's first letter (logically) is drawn to the right of its last.
        let heb: Vec<&Placed> = l.glyphs.iter().filter(|g| g.cluster >= 4 && g.cluster < 12).collect();
        assert!(heb.first().unwrap().cluster > heb.last().unwrap().cluster);
    }

    #[test]
    fn cjk_wraps_fills_and_keeps_kinsoku() {
        if !crate::fonts::test_cjk_fonts() {
            return;
        }
        let text = "「わかりました。」と彼は言った。（でも、本当は）ちょっと待って！ええ、そうです。春が来た。";
        let s = shaped(text);
        let no_start = "、。」）！ー";
        let no_end = "「（";
        for align in [HAlign::Left, HAlign::Justify] {
            for w in [70.0, 90.0, 110.0, 130.0] {
                let l = layout(&s, &LayoutOpts { size: 10.0, width: Some(w), align, ..Default::default() });
                assert!(l.lines.len() > 3);
                let texts: Vec<&str> = l.lines.iter().map(|ln| &text[ln.text.clone()]).collect();
                assert_eq!(texts.concat(), text);
                for (k, pair) in texts.windows(2).enumerate() {
                    let first = pair[1].chars().next().unwrap();
                    let last = pair[0].chars().next_back().unwrap();
                    assert!(!no_start.contains(first) && !no_end.contains(last), "{pair:?}");
                    let ln = &l.lines[k];
                    assert!(ln.width <= w + 1e-6);
                    // Filled to within two characters (one kinsoku pull-back); flush when justified.
                    assert!(ln.width >= w - 20.0 - 1e-6, "{} short in {w}: {pair:?}", ln.width);
                    if align == HAlign::Justify {
                        assert!((ln.width - w).abs() < 1e-6);
                    }
                }
            }
        }
    }
}
