//! Layout: line breaking, bidi reordering per line, alignment, justification,
//! leading, and fitting text to a width or a box. Positions are in document units,
//! y down, measured from each glyph's origin on its baseline.

use crate::shape::{SGlyph, Shaped};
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
/// the stretch to add at each space.
struct RawLine {
    text: Range<usize>,
    glyphs: Vec<SGlyph>,
    width: f64,
    spaces: usize,
    last_of_paragraph: bool,
    rtl: bool,
}

/// Lays out shaped text.
pub fn layout(shaped: &Shaped, opts: &LayoutOpts) -> Layout {
    let s = opts.size;
    let track = opts.tracking / 1000.0 * s;
    let max_w = match opts.wrap {
        Wrap::None => None,
        _ => opts.width,
    };
    let mut raw: Vec<RawLine> = Vec::new();
    let mut overflow = false;
    for para in &shaped.paragraphs {
        let p0 = para.text.start;
        let ptext = &shaped.text[para.text.clone()];
        let n = ptext.len();
        // Advance per byte of the paragraph, at each cluster's first byte.
        let mut adv = vec![0.0f64; n + 1];
        for run in &shaped.runs[para.runs.clone()] {
            let gl = &shaped.glyphs[run.glyphs.clone()];
            for (i, g) in gl.iter().enumerate() {
                let c = g.cluster as usize - p0;
                adv[c] += g.adv as f64 * s;
                let next_same = gl.get(i + 1).is_some_and(|h| h.cluster == g.cluster);
                if !next_same {
                    adv[c] += track;
                }
            }
        }
        let mut prefix = vec![0.0f64; n + 1];
        for i in 0..n {
            prefix[i + 1] = prefix[i] + adv[i];
        }
        let width_of =
            |a: usize, b: usize| -> f64 { (prefix[b] - prefix[a] - if b > a { track } else { 0.0 }).max(0.0) };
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
        let mut breaks: Vec<usize> = linebreaks(ptext)
            .filter(|(_, o)| matches!(o, BreakOpportunity::Allowed | BreakOpportunity::Mandatory))
            .map(|(i, _)| i)
            .collect();
        if breaks.last() != Some(&n) {
            breaks.push(n);
        }
        let mut lines: Vec<Range<usize>> = Vec::new();
        match max_w {
            None => lines.push(0..n),
            Some(w) => {
                let mut ls = 0usize;
                let mut last_ok: Option<usize> = None;
                let mut bi = 0;
                while bi < breaks.len() {
                    let b = breaks[bi];
                    if b <= ls {
                        bi += 1;
                        continue;
                    }
                    let wid = width_of(ls, visible_end(ls, b));
                    if wid <= w + 1e-9 {
                        last_ok = Some(b);
                        bi += 1;
                        continue;
                    }
                    if let Some(ok) = last_ok {
                        lines.push(ls..ok);
                        ls = ok;
                        last_ok = None;
                        continue;
                    }
                    // One word longer than the line.
                    if opts.wrap == Wrap::Char {
                        let mut cut = ls;
                        for (ci, ch) in ptext[ls..b].char_indices() {
                            let end = ls + ci + ch.len_utf8();
                            if width_of(ls, end) > w && cut > ls {
                                break;
                            }
                            cut = end;
                        }
                        // Keep clusters whole: move the cut to a cluster start.
                        while cut < b && cut > ls && adv[cut] == 0.0 && !ptext.is_char_boundary(cut) {
                            cut += 1;
                        }
                        lines.push(ls..cut);
                        ls = cut;
                        continue;
                    }
                    overflow = true;
                    lines.push(ls..b);
                    ls = b;
                    bi += 1;
                }
                if ls < n || lines.is_empty() {
                    lines.push(ls..n);
                }
            }
        }
        let count = lines.len();
        for (li, lr) in lines.into_iter().enumerate() {
            let ve = visible_end(lr.start, lr.end);
            let (a, b) = (p0 + lr.start, p0 + ve);
            // Glyphs of the line, per run, then runs in visual order.
            let mut parts: Vec<(u8, Vec<SGlyph>)> = Vec::new();
            for run in &shaped.runs[para.runs.clone()] {
                if run.text.end <= a || run.text.start >= b {
                    continue;
                }
                let gs: Vec<SGlyph> = shaped.glyphs[run.glyphs.clone()]
                    .iter()
                    .filter(|g| (g.cluster as usize) >= a && (g.cluster as usize) < b)
                    .copied()
                    .collect();
                if !gs.is_empty() {
                    parts.push((run.level, gs));
                }
            }
            reorder_visual(&mut parts);
            let glyphs: Vec<SGlyph> = parts.into_iter().flat_map(|(_, g)| g).collect();
            let spaces = shaped.text[a..b].chars().filter(|c| *c == ' ' || *c == '\u{3000}').count();
            if let Some(w) = max_w {
                if width_of(lr.start, ve) > w + 1e-6 {
                    overflow = true;
                }
            }
            raw.push(RawLine {
                text: a..b,
                glyphs,
                width: width_of(lr.start, ve),
                spaces,
                last_of_paragraph: li + 1 == count,
                rtl: para.rtl,
            });
        }
    }

    let m = shaped.insts[shaped.primary].face.metrics;
    let ascent = m.ascent as f64 * s;
    let descent = m.descent as f64 * s;
    let leading = opts.leading.unwrap_or(1.25 * s);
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
        let baseline = first + leading * li as f64;
        if let Some(h) = opts.height {
            if baseline + descent > opts.y + h + 1e-6 && li > 0 {
                out.overflow = true;
                break;
            }
        }
        let box_w = opts.width;
        let justify = opts.align == HAlign::Justify && !rl.last_of_paragraph && rl.spaces > 0 && box_w.is_some();
        let lw = if justify { box_w.unwrap_or(rl.width) } else { rl.width };
        let start_side_right = rl.rtl;
        let lx = match (box_w, opts.align) {
            (Some(_), HAlign::Left) => opts.x,
            (Some(w), HAlign::Center) => opts.x + (w - lw) / 2.0,
            (Some(w), HAlign::Right) => opts.x + w - lw,
            (Some(w), HAlign::Justify) => {
                if !justify && start_side_right {
                    opts.x + w - lw
                } else {
                    opts.x
                }
            }
            (None, HAlign::Left | HAlign::Justify) => opts.x,
            (None, HAlign::Center) => opts.x - lw / 2.0,
            (None, HAlign::Right) => opts.x - lw,
        };
        let stretch = if justify { (lw - rl.width) / rl.spaces as f64 } else { 0.0 };
        let g0 = out.glyphs.len();
        let mut pen = lx;
        let n = rl.glyphs.len();
        for (i, g) in rl.glyphs.iter().enumerate() {
            let mut a = g.adv as f64 * s;
            let last_of_cluster = rl.glyphs.get(i + 1).is_none_or(|h| h.cluster != g.cluster);
            if last_of_cluster && i + 1 < n {
                a += track;
            }
            if stretch > 0.0 {
                let ch = shaped.text[g.cluster as usize..].chars().next().unwrap_or('x');
                if (ch == ' ' || ch == '\u{3000}') && last_of_cluster {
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
                line: li as u32,
            });
            pen += a;
        }
        x0 = x0.min(lx);
        x1 = x1.max(lx + lw);
        out.lines.push(Line { text: rl.text.clone(), x: lx, baseline, width: lw, glyphs: g0..out.glyphs.len() });
    }
    if out.lines.is_empty() {
        x0 = opts.x;
        x1 = opts.x;
    }
    let top = first - ascent;
    let bottom = out.lines.last().map(|l| l.baseline).unwrap_or(first) + descent;
    out.bounds = (x0, top, (x1 - x0).max(0.0), bottom - top);
    out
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
    let base = opts.size.max(1e-6);
    let scaled = |size: f64| LayoutOpts { size, leading: opts.leading.map(|l| l * size / base), ..*opts };
    match fit {
        Fit::None => layout(shaped, opts),
        Fit::Width => {
            let Some(w) = opts.width else { return layout(shaped, opts) };
            let nw = natural_width(shaped, opts);
            let size = if nw > 0.0 { w / nw } else { base };
            let o = LayoutOpts { wrap: Wrap::None, ..scaled(size) };
            layout(shaped, &o)
        }
        Fit::Box | Fit::Shrink => {
            let (Some(w), h) = (opts.width, opts.height) else { return layout(shaped, opts) };
            let fits = |size: f64| -> bool {
                let o = LayoutOpts { height: None, ..scaled(size) };
                let l = layout(shaped, &o);
                let tall = h.is_none_or(|h| l.bounds.3 <= h + 1e-9);
                tall && !l.overflow && l.lines.iter().all(|ln| ln.width <= w + 1e-9)
            };
            let nw = natural_width(shaped, opts);
            let mut hi = if nw > 0.0 { w / nw } else { base * 4.0 };
            if let Some(h) = h {
                hi = hi.max(h);
            }
            if fit == Fit::Shrink {
                hi = hi.min(base);
                if fits(hi) {
                    return layout(shaped, &scaled(hi));
                }
            }
            let mut lo = 0.0;
            for _ in 0..30 {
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
            let size = if lo > 0.0 { lo } else { hi * 0.5 };
            // Keep the box height so vertical alignment places the block in the box.
            layout(shaped, &LayoutOpts { height: h.map(|h| h + 1e-6), ..scaled(size) })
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
        let s = shaped("abc שלום def");
        let l = layout(&s, &LayoutOpts { size: 10.0, ..Default::default() });
        let xs: Vec<f64> = l.glyphs.iter().map(|g| g.x).collect();
        assert!(xs.windows(2).all(|w| w[1] >= w[0] - 1e-9), "glyphs placed left to right in visual order");
        // The Hebrew word's first letter (logically) is drawn to the right of its last.
        let heb: Vec<&Placed> = l.glyphs.iter().filter(|g| g.cluster >= 4 && g.cluster < 12).collect();
        assert!(heb.first().unwrap().cluster > heb.last().unwrap().cluster);
    }
}
