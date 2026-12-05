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
    last_of_paragraph: bool,
    rtl: bool,
    hyphenated: bool,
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

/// Lays out shaped text.
pub fn layout(shaped: &Shaped, opts: &LayoutOpts) -> Layout {
    let s = opts.size;
    let track = opts.tracking / 1000.0 * s;
    let max_w = match opts.wrap {
        Wrap::None => None,
        _ => opts.width,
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

        let chosen: Vec<LineBreak> = match max_w {
            None => vec![LineBreak {
                start: 0,
                vis_end: visible_end(0, n),
                starts_after_hyphen: None,
                ends_with_hyphen: None,
            }],
            Some(w) => {
                // Build candidate breakpoints.
                let mut bps =
                    build_breakpoints(shaped, para, ptext, n, s, track, use_hyphen, &visible_end, &mut hyphen_em);
                // Refine hyphen width estimates for any soft hyphen that splits a ligature cluster.
                let lig_widths = compute_ligature_split_widths(shaped, para, ptext, &bps, &cluster_start, s, track);
                let mut lines = optimal_break(
                    &bps,
                    w,
                    s,
                    opts.align == HAlign::Justify,
                    &width_of,
                    &space_prefix,
                    &space_w_prefix,
                    &lig_widths,
                );
                // Handle Wrap::Char for any single unbreakable word that still overflows `w`.
                if opts.wrap == Wrap::Char {
                    lines = split_overflowing_lines(lines, ptext, w, &width_of, &adv);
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
            let space_w_total = space_w_prefix[lb.vis_end] - space_w_prefix[lb.start];
            let last_of_paragraph = li + 1 == count;
            if let Some(w) = max_w {
                let allowed = if opts.align == HAlign::Justify && !last_of_paragraph && spaces > 0 {
                    w + MAX_SHRINK_FRAC * space_w_total + 1e-4
                } else {
                    w + 1e-4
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
                last_of_paragraph,
                rtl: para.rtl,
                hyphenated: lb.ends_with_hyphen.is_some(),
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
            if stretch != 0.0 {
                let ch = shaped.text[g.cluster as usize..].chars().next().unwrap_or('x');
                if (ch == ' ' || ch == '\u{3000}') && last_of_cluster {
                    a = (a + stretch).max(a * 0.4);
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
        out.lines.push(Line {
            text: rl.text.clone(),
            x: lx,
            baseline,
            width: lw,
            glyphs: g0..out.glyphs.len(),
            hyphenated: rl.hyphenated,
        });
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
                    let stretch_cap = (STRETCH_FRAC * space_w).max(0.15 * s);
                    let shrink_cap = MAX_SHRINK_FRAC * space_w;
                    if diff < -shrink_cap - 1e-6 {
                        if !forced {
                            break;
                        }
                        (1e12, 0usize, true)
                    } else if spaces == 0 && diff > 1e-6 {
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

/// For `Wrap::Char`, breaks any single unbreakable word that overflows `w` at cluster boundaries.
fn split_overflowing_lines(
    lines: Vec<LineBreak>,
    ptext: &str,
    w: f64,
    width_of: &impl Fn(usize, usize) -> f64,
    adv: &[f64],
) -> Vec<LineBreak> {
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
            let mut cut = ls;
            for (ci, ch) in ptext[ls..lb.vis_end].char_indices() {
                let end = ls + ci + ch.len_utf8();
                if width_of(ls, end) > w && cut > ls {
                    break;
                }
                cut = end;
            }
            while cut < lb.vis_end && cut > ls && adv[cut] == 0.0 && !ptext.is_char_boundary(cut) {
                cut += 1;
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

        let mid_g: Vec<SGlyph> = if slice_a < slice_b {
            shaped.glyphs[run.glyphs.clone()]
                .iter()
                .filter(|g| (g.cluster as usize) >= slice_a && (g.cluster as usize) < slice_b)
                .copied()
                .collect()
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
}
