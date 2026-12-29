//! Fonts: the bundled set, registering more from bytes, and matching by family,
//! weight and style.
//!
//! The bundled fonts are compiled into the library, so a default font always exists
//! and nothing is read from disk. Fonts the program registers (from bytes the
//! frontend read) join the same book. System fonts are never scanned here; a
//! frontend may register them when asked.

use doodla_core::{Error, Result};
use harfrust::Tag;
use harfrust::font::Font as HrFont;
use harfrust::font::Variation;
use read_fonts::TableProvider;
use std::collections::HashMap;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock, RwLock};

type InstanceKey = (u32, Vec<(String, u32)>);
type InstanceCache = HashMap<InstanceKey, HrFont>;

/// A font face: one file (or one font of a collection) with what is needed to match
/// and use it.
pub struct Face {
    /// The parsed font at its default location.
    pub font: HrFont,
    /// Family name (the typographic family when the font gives one).
    pub family: String,
    /// Style name, e.g. `"Regular"`, `"Bold Italic"`.
    pub style_name: String,
    /// Weight of the default instance, 1..1000.
    pub weight: f32,
    /// Whether the face is italic or oblique.
    pub italic: bool,
    /// Variation axes.
    pub axes: Vec<AxisInfo>,
    /// Units per em.
    pub upem: f32,
    /// Whether the face is one of the bundled fonts.
    pub bundled: bool,
    /// Position in the book, a stable id for this process.
    pub id: usize,
    /// Hash and length of the source bytes and the font's index in them, so that
    /// registering the same file twice returns the same face.
    pub source: (u64, usize, u32),
    /// Metrics per em (ascent and cap height positive up).
    pub metrics: FaceMetrics,
    /// Cached variable-font instances keyed by `(weight_bits, sorted_axes_bits)`.
    instances: RwLock<InstanceCache>,
}

/// A variation axis of a face.
#[derive(Clone, Debug)]
pub struct AxisInfo {
    /// Four-letter tag, e.g. `"wght"`.
    pub tag: String,
    /// Smallest value.
    pub min: f32,
    /// Default value.
    pub default: f32,
    /// Largest value.
    pub max: f32,
}

/// Vertical metrics of a face, as fractions of the em.
#[derive(Clone, Copy, Debug, Default)]
pub struct FaceMetrics {
    /// Height above the baseline the font reserves (positive).
    pub ascent: f32,
    /// Depth below the baseline the font reserves (positive).
    pub descent: f32,
    /// Extra gap the font asks for between lines.
    pub line_gap: f32,
    /// Height of capital letters.
    pub cap_height: f32,
    /// Height of lowercase letters such as `x`.
    pub x_height: f32,
}

impl std::fmt::Debug for Face {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "Face({} {})", self.family, self.style_name)
    }
}

impl Face {
    /// Builds a face from font data. `index` picks a font in a collection.
    pub fn from_bytes(data: Arc<Vec<u8>>, index: u32, bundled: bool) -> Result<Face> {
        let source = (bytes_hash(&data), data.len(), index);
        let blob: Arc<dyn AsRef<[u8]> + Send + Sync> = data;
        let font = HrFont::new(harfrust::font::Blob::from(blob), index).ok_or_else(|| {
            Error::value("the data is not a font doodla can read (TrueType, OpenType or a collection)")
        })?;
        let mut f = Self::from_font(font, bundled);
        f.source = source;
        Ok(f)
    }

    /// Builds a face from build-time deflate-compressed static bytes.
    fn from_deflated(data: &'static [u8], bundled: bool) -> Result<Face> {
        Self::from_bytes(Arc::new(inflate(data)?), 0, bundled)
    }

    fn from_font(font: HrFont, bundled: bool) -> Face {
        use harfrust::font::name::NameId;
        let name = |id: NameId| -> Option<String> {
            let names = font.names();
            let n = names.get(id)?;
            let loc = n.english_or_first()?;
            let s: String = loc.name().chars().collect();
            (!s.trim().is_empty()).then(|| s.trim().to_string())
        };
        let family = name(NameId::TYPOGRAPHIC_FAMILY_NAME)
            .or_else(|| name(NameId::FAMILY_NAME))
            .unwrap_or_else(|| "Unnamed".to_string());
        let style_name = name(NameId::TYPOGRAPHIC_SUBFAMILY_NAME)
            .or_else(|| name(NameId::SUBFAMILY_NAME))
            .unwrap_or_else(|| "Regular".to_string());
        let attrs = font.default_attributes();
        let weight = attrs.weight.value();
        let italic = !matches!(attrs.style, harfrust::font::attribute::Style::Normal)
            || style_name.to_ascii_lowercase().contains("italic");
        let axes = font
            .axes()
            .iter()
            .map(|a| AxisInfo {
                tag: a.tag().to_string(),
                min: a.min_value(),
                default: a.default_value(),
                max: a.max_value(),
            })
            .collect();
        let m = font.metrics();
        let upem = m.units_per_em.max(1) as f32;
        let (ascent, descent, line_gap) = match m.h_line() {
            Some(l) => (l.ascender.to_f32(), -l.descender.to_f32(), l.line_gap.to_f32()),
            None => (0.8 * upem, 0.2 * upem, 0.0),
        };
        let cap = m.cap_height.map(|v| v.to_f32()).unwrap_or(0.7 * upem);
        let xh = m.x_height.map(|v| v.to_f32()).unwrap_or(0.5 * upem);
        let metrics = FaceMetrics {
            ascent: ascent / upem,
            descent: descent / upem,
            line_gap: line_gap / upem,
            cap_height: cap / upem,
            x_height: xh / upem,
        };
        Face {
            font,
            family,
            style_name,
            weight,
            italic,
            axes,
            upem,
            bundled,
            id: 0,
            source: (0, 0, 0),
            metrics,
            instances: RwLock::new(HashMap::new()),
        }
    }

    /// The axis with this tag, if the face is variable along it.
    pub fn axis(&self, tag: &str) -> Option<&AxisInfo> {
        self.axes.iter().find(|a| a.tag == tag)
    }

    /// Smallest and largest weight this face can draw.
    pub fn weight_range(&self) -> (f32, f32) {
        match self.axis("wght") {
            Some(a) => (a.min, a.max),
            None => (self.weight, self.weight),
        }
    }

    /// Whether the face has serifs: the bundled serif families, a family named as a
    /// serif, or a font that declares a serif class. Picks serif or sans CJK fallbacks.
    pub fn is_serif(&self) -> bool {
        let fam = self.family.to_ascii_lowercase();
        if fam.contains("sans") || fam.contains("mono") || fam.contains("gothic") {
            return false;
        }
        if BUNDLED_SERIF.iter().any(|f| f.eq_ignore_ascii_case(&self.family))
            || fam.contains("serif")
            || fam.contains("mincho")
            || fam.contains("myeongjo")
        {
            return true;
        }
        // OS/2 family classes 1 to 5 and 7 are the serif classes.
        let class = self.font.tables().os2().map(|t| t.s_family_class() >> 8).unwrap_or(0);
        matches!(class, 1..=5 | 7)
    }

    /// Whether the face maps `c` to a glyph.
    pub fn has_char(&self, c: char) -> bool {
        self.font.charmap().map_unicode(c as u32).is_some()
    }

    /// OpenType layout feature tags the face offers (GSUB and GPOS), sorted.
    pub fn feature_tags(&self) -> Vec<String> {
        let tables = self.font.tables();
        let mut out: Vec<String> = Vec::new();
        if let Ok(gsub) = tables.gsub() {
            if let Ok(list) = gsub.feature_list() {
                out.extend(list.feature_records().iter().map(|r| r.feature_tag().to_string()));
            }
        }
        if let Ok(gpos) = tables.gpos() {
            if let Ok(list) = gpos.feature_list() {
                out.extend(list.feature_records().iter().map(|r| r.feature_tag().to_string()));
            }
        }
        out.sort();
        out.dedup();
        out
    }

    /// A font instance at a weight (and other axis values). Axes the face lacks are
    /// ignored; values are clamped to each axis range.
    pub fn instance(&self, weight: f32, axes: &[(String, f32)]) -> HrFont {
        if self.axes.is_empty() {
            return self.font.clone();
        }
        let mut vars: Vec<(String, f32)> = Vec::new();
        if let Some(a) = self.axis("wght") {
            vars.push(("wght".to_string(), weight.clamp(a.min, a.max)));
        }
        for (tag, v) in axes {
            let Some(a) = self.axis(tag) else { continue };
            vars.retain(|x| &x.0 != tag);
            vars.push((tag.clone(), v.clamp(a.min, a.max)));
        }
        let all_default = vars.iter().all(|(t, v)| self.axis(t).is_some_and(|a| a.default == *v));
        if all_default {
            return self.font.clone();
        }
        let mut key_axes: Vec<(String, u32)> = vars.iter().map(|(t, v)| (t.clone(), v.to_bits())).collect();
        key_axes.sort_unstable_by(|a, b| a.0.cmp(&b.0));
        let key = (weight.to_bits(), key_axes);
        if let Ok(cache) = self.instances.read() {
            if let Some(cached) = cache.get(&key) {
                return cached.clone();
            }
        }
        let vars: Vec<Variation> =
            vars.iter().filter_map(|(t, v)| tag_from_str(t).map(|t| Variation::new(t, *v))).collect();
        let built = self.font.instance_builder().variations(vars).build();
        if let Ok(mut cache) = self.instances.write() {
            if cache.len() >= 128 {
                cache.clear();
            }
            cache.insert(key, built.clone());
        }
        built
    }
}

/// A 64-bit FNV-1a hash of font bytes (deterministic across runs and machines).
fn bytes_hash(data: &[u8]) -> u64 {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for &b in data {
        h ^= b as u64;
        h = h.wrapping_mul(0x0100_0000_01b3);
    }
    h
}

/// A four-letter tag from text, padded with spaces.
pub fn tag_from_str(s: &str) -> Option<Tag> {
    let b = s.as_bytes();
    if b.is_empty() || b.len() > 4 || !b.iter().all(|c| c.is_ascii_graphic() || *c == b' ') {
        return None;
    }
    let mut t = [b' '; 4];
    t[..b.len()].copy_from_slice(b);
    Some(Tag::new(&t))
}

/// One bundled font file (deflate-compressed by `build.rs`) with static metadata so
/// it can be matched without decompressing unrelated fonts at startup.
struct Bundled {
    family: &'static str,
    italic: bool,
    weight_min: f32,
    weight_max: f32,
    data: &'static [u8],
}

macro_rules! bundled {
    ($name:literal, $family:literal, $italic:expr, $wmin:expr, $wmax:expr) => {
        Bundled {
            family: $family,
            italic: $italic,
            weight_min: $wmin,
            weight_max: $wmax,
            data: include_bytes!(concat!(env!("OUT_DIR"), "/", $name, ".ttf.deflate")),
        }
    };
}

/// The bundled fonts: always the five core families, plus the three Noto
/// fallback script fonts when the `fallback-fonts` feature is enabled (otherwise
/// frontends register them on demand with [`bundled_fallback_font`]).
fn bundled_files() -> Vec<Bundled> {
    let mut files = vec![
        bundled!("inter_roman", "Inter", false, 100.0, 900.0),
        bundled!("inter_italic", "Inter", true, 100.0, 900.0),
        bundled!("ebgaramond_roman", "EB Garamond", false, 400.0, 800.0),
        bundled!("ebgaramond_italic", "EB Garamond", true, 400.0, 800.0),
        bundled!("playfair_roman", "Playfair Display", false, 400.0, 900.0),
        bundled!("playfair_italic", "Playfair Display", true, 400.0, 900.0),
        bundled!("greatvibes_regular", "Great Vibes", false, 400.0, 400.0),
        bundled!("jetbrainsmono_roman", "JetBrains Mono", false, 100.0, 800.0),
        bundled!("jetbrainsmono_italic", "JetBrains Mono", true, 100.0, 800.0),
    ];
    if cfg!(feature = "fallback-fonts") {
        let meta = [
            ("Noto Naskh Arabic", 400.0, 700.0),
            ("Noto Sans Hebrew", 100.0, 900.0),
            ("Noto Sans Devanagari", 100.0, 900.0),
        ];
        for (&(_, data), (family, wmin, wmax)) in FALLBACK_DATA.iter().zip(meta) {
            files.push(Bundled { family, italic: false, weight_min: wmin, weight_max: wmax, data });
        }
    }
    files
}

/// The Noto fallback script fonts, deflate-compressed by `build.rs`, by script.
/// They are always compiled in, so an installed wheel needs no font files on disk.
const FALLBACK_DATA: &[(&str, &[u8])] = &[
    ("arabic", include_bytes!(concat!(env!("OUT_DIR"), "/noto_arabic.ttf.deflate"))),
    ("hebrew", include_bytes!(concat!(env!("OUT_DIR"), "/noto_hebrew.ttf.deflate"))),
    ("devanagari", include_bytes!(concat!(env!("OUT_DIR"), "/noto_devanagari.ttf.deflate"))),
];

/// The font file of the bundled fallback font for `script` ("arabic", "hebrew"
/// or "devanagari"), uncompressed and ready to register, or `None` for any
/// other script.
pub fn bundled_fallback_font(script: &str) -> Option<Vec<u8>> {
    let &(_, data) = FALLBACK_DATA.iter().find(|(s, _)| *s == script)?;
    inflate(data).ok()
}

fn inflate(data: &[u8]) -> Result<Vec<u8>> {
    use flate2::read::DeflateDecoder;
    use std::io::Read;
    let mut raw = Vec::with_capacity(data.len() * 2);
    DeflateDecoder::new(data)
        .read_to_end(&mut raw)
        .map_err(|e| Error::runtime(format!("a bundled font failed to decompress: {e}")))?;
    Ok(raw)
}

/// Generic family names and the bundled family each stands for.
pub const GENERIC_FAMILIES: &[(&str, &str)] = &[
    ("sans", "Inter"),
    ("sans-serif", "Inter"),
    ("sans_serif", "Inter"),
    ("default", "Inter"),
    ("serif", "EB Garamond"),
    ("text", "EB Garamond"),
    ("display", "Playfair Display"),
    ("script", "Great Vibes"),
    ("cursive", "Great Vibes"),
    ("calligraphy", "Great Vibes"),
    ("mono", "JetBrains Mono"),
    ("monospace", "JetBrains Mono"),
    ("code", "JetBrains Mono"),
];

/// The default family.
pub const DEFAULT_FAMILY: &str = "Inter";

/// Bundled families with serifs (their CJK fallback is the serif CJK face).
const BUNDLED_SERIF: &[&str] = &["EB Garamond", "Playfair Display"];

/// A regional standard for Chinese characters. Han unification gives Chinese,
/// Japanese and Korean the same code points, drawn a little differently in each
/// region, so the fallback face is picked by region.
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum CjkRegion {
    /// Simplified Chinese (mainland China, Singapore).
    Sc,
    /// Traditional Chinese (Taiwan).
    Tc,
    /// Traditional Chinese (Hong Kong).
    Hk,
    /// Japanese.
    Jp,
    /// Korean.
    Kr,
}

impl CjkRegion {
    /// The region used when neither a language nor the text says otherwise.
    pub const DEFAULT: CjkRegion = CjkRegion::Sc;

    /// The suffix of the Noto CJK family for this region, e.g. `"JP"`.
    pub fn code(self) -> &'static str {
        match self {
            CjkRegion::Sc => "SC",
            CjkRegion::Tc => "TC",
            CjkRegion::Hk => "HK",
            CjkRegion::Jp => "JP",
            CjkRegion::Kr => "KR",
        }
    }

    /// Regions to try after this one, closest forms first.
    fn order(self) -> [CjkRegion; 5] {
        use CjkRegion::*;
        match self {
            Sc => [Sc, Tc, Hk, Jp, Kr],
            Tc => [Tc, Hk, Sc, Jp, Kr],
            Hk => [Hk, Tc, Sc, Jp, Kr],
            Jp => [Jp, Tc, Kr, Sc, Hk],
            Kr => [Kr, Tc, Jp, Hk, Sc],
        }
    }

    /// The region a BCP 47 language tag asks for: `ja` Japanese, `ko` Korean, `zh`
    /// Simplified Chinese unless the script (`Hant`) or region (`TW`, `HK`, `MO`) says
    /// Traditional. `jp` is taken for `ja`. Other languages give `None`.
    pub fn from_lang(tag: &str) -> Option<CjkRegion> {
        let low = tag.trim().to_ascii_lowercase().replace('_', "-");
        let mut parts = low.split('-');
        let primary = parts.next().unwrap_or("");
        let rest: Vec<&str> = parts.collect();
        let has = |s: &str| rest.contains(&s);
        match primary {
            "ja" | "jp" | "jpn" => Some(CjkRegion::Jp),
            "ko" | "kor" => Some(CjkRegion::Kr),
            "zh" | "zho" | "chi" | "cmn" | "yue" | "nan" | "hak" | "wuu" => Some(if has("hk") || has("mo") {
                CjkRegion::Hk
            } else if has("tw") {
                CjkRegion::Tc
            } else if has("hant") {
                if primary == "yue" { CjkRegion::Hk } else { CjkRegion::Tc }
            } else if has("hans") || has("cn") || has("sg") || has("my") {
                CjkRegion::Sc
            } else if primary == "yue" {
                CjkRegion::Hk
            } else {
                CjkRegion::Sc
            }),
            _ => None,
        }
    }

    /// The region the characters of `text` imply: kana mean Japanese and Hangul
    /// Korean, whichever comes first. Chinese characters alone imply nothing.
    pub fn from_text(text: &str) -> Option<CjkRegion> {
        for c in text.chars() {
            let o = c as u32;
            if o < 0x1100 {
                continue;
            }
            if is_kana(o) {
                return Some(CjkRegion::Jp);
            }
            if is_hangul(o) {
                return Some(CjkRegion::Kr);
            }
        }
        None
    }
}

fn is_kana(o: u32) -> bool {
    matches!(o, 0x3041..=0x309F | 0x30A0..=0x30FA | 0x30FD..=0x30FF | 0x31F0..=0x31FF | 0xFF66..=0xFF9D | 0x1B000..=0x1B16F)
}

fn is_hangul(o: u32) -> bool {
    matches!(o, 0x1100..=0x11FF | 0x3131..=0x318E | 0xA960..=0xA97F | 0xAC00..=0xD7AF | 0xD7B0..=0xD7FF | 0xFFA0..=0xFFDC)
}

/// The Noto CJK family for a region, sans or serif (`"Noto Serif CJK JP"`).
pub fn cjk_family(region: CjkRegion, serif: bool) -> String {
    format!("Noto {} CJK {}", if serif { "Serif" } else { "Sans" }, region.code())
}

/// A language tag as HarfRust reads it: `jp` becomes `ja`; anything else is kept.
pub fn canonical_lang(tag: &str) -> String {
    let t = tag.trim();
    let low = t.to_ascii_lowercase();
    if low == "jp" || low.starts_with("jp-") || low.starts_with("jp_") {
        return format!("ja{}", &t[2..]);
    }
    t.to_string()
}

/// One lazily-inflated bundled font slot.
struct BundledSlot {
    id: usize,
    family: &'static str,
    norm_family: String,
    italic: bool,
    weight_min: f32,
    weight_max: f32,
    data: &'static [u8],
    face: OnceLock<Option<Arc<Face>>>,
}

impl BundledSlot {
    fn get(&self) -> Option<Arc<Face>> {
        self.face
            .get_or_init(|| {
                Face::from_deflated(self.data, true).ok().map(|mut f| {
                    f.id = self.id;
                    Arc::new(f)
                })
            })
            .clone()
    }

    fn score(&self, weight: f32, italic: bool) -> f32 {
        let wd = if weight < self.weight_min {
            self.weight_min - weight
        } else if weight > self.weight_max {
            weight - self.weight_max
        } else {
            0.0
        };
        let style = if self.italic == italic { 0.0 } else { 10_000.0 };
        style + wd
    }
}

/// Every face this process knows: the bundled set first (decompressed lazily on first
/// use), then registered fonts.
pub struct FontBook {
    bundled: Vec<BundledSlot>,
    registered: RwLock<Vec<Arc<Face>>>,
    generation: AtomicU64,
    find_cache: RwLock<HashMap<(String, u32, bool), Arc<Face>>>,
}

/// The process-wide font book. Registering a font is idempotent for the same bytes.
pub fn book() -> &'static FontBook {
    static BOOK: OnceLock<FontBook> = OnceLock::new();
    BOOK.get_or_init(|| {
        let bundled = bundled_files()
            .into_iter()
            .enumerate()
            .map(|(id, b)| BundledSlot {
                id,
                family: b.family,
                norm_family: norm(b.family),
                italic: b.italic,
                weight_min: b.weight_min,
                weight_max: b.weight_max,
                data: b.data,
                face: OnceLock::new(),
            })
            .collect();
        FontBook {
            bundled,
            registered: RwLock::new(Vec::new()),
            generation: AtomicU64::new(0),
            find_cache: RwLock::new(HashMap::new()),
        }
    })
}

fn norm(s: &str) -> String {
    s.chars().filter(|c| c.is_alphanumeric()).flat_map(|c| c.to_lowercase()).collect()
}

impl FontBook {
    /// Monotonic counter incremented whenever a new font is registered.
    #[inline]
    pub fn generation(&self) -> u64 {
        self.generation.load(Ordering::Acquire)
    }

    /// Every face, bundled first.
    pub fn faces(&self) -> Vec<Arc<Face>> {
        let mut out: Vec<Arc<Face>> = self.bundled.iter().filter_map(BundledSlot::get).collect();
        if let Ok(reg) = self.registered.read() {
            out.extend(reg.iter().cloned());
        }
        out
    }

    /// The face with this id.
    pub fn face(&self, id: usize) -> Option<Arc<Face>> {
        if let Some(slot) = self.bundled.get(id) {
            return slot.get();
        }
        let idx = id - self.bundled.len();
        self.registered.read().ok()?.get(idx).cloned()
    }

    /// Adds every font in `data` (one font or a collection). Returns the faces added,
    /// or the existing faces when the same data was registered before.
    pub fn register(&self, data: Vec<u8>) -> Result<Vec<Arc<Face>>> {
        let data = Arc::new(data);
        let mut added = Vec::new();
        let mut index = 0u32;
        loop {
            match Face::from_bytes(data.clone(), index, false) {
                Ok(f) => added.push(f),
                Err(e) => {
                    if index == 0 {
                        return Err(e);
                    }
                    break;
                }
            }
            index += 1;
            if index > 256 {
                break;
            }
        }
        let mut reg = self.registered.write().map_err(|_| Error::runtime("font book is poisoned"))?;
        let mut out = Vec::new();
        let mut changed = false;
        for mut f in added {
            // Only identical bytes are the same face; a different file that happens to
            // share the names (an edited or older version) is a face of its own.
            if let Some(existing) = reg.iter().find(|g| g.source == f.source) {
                out.push(existing.clone());
                continue;
            }
            f.id = self.bundled.len() + reg.len();
            let f = Arc::new(f);
            reg.push(f.clone());
            out.push(f);
            changed = true;
        }
        if changed {
            self.generation.fetch_add(1, Ordering::Release);
            if let Ok(mut cache) = self.find_cache.write() {
                cache.clear();
            }
        }
        Ok(out)
    }

    /// Family names, in book order, without repeats.
    pub fn families(&self) -> Vec<String> {
        let mut out: Vec<String> = Vec::new();
        for b in &self.bundled {
            if !out.iter().any(|x| x == b.family) {
                out.push(b.family.to_string());
            }
        }
        if let Ok(reg) = self.registered.read() {
            for f in reg.iter() {
                if !out.contains(&f.family) {
                    out.push(f.family.clone());
                }
            }
        }
        out
    }

    /// The face of `family` closest to `weight` and `italic`. `family` may be a family
    /// name (any case, spaces optional), a family plus style (`"Inter Bold"`), or a
    /// generic name (`"serif"`, `"sans"`, `"script"`, `"mono"`, `"display"`).
    pub fn find(&self, family: &str, weight: f32, italic: bool) -> Result<Arc<Face>> {
        let cache_key = (family.to_string(), weight.to_bits(), italic);
        if let Ok(cache) = self.find_cache.read() {
            if let Some(hit) = cache.get(&cache_key) {
                return Ok(hit.clone());
            }
        }
        let found = self.find_uncached(family, weight, italic)?;
        if let Ok(mut cache) = self.find_cache.write() {
            if cache.len() >= 512 {
                cache.clear();
            }
            cache.insert(cache_key, found.clone());
        }
        Ok(found)
    }

    fn find_uncached(&self, family: &str, weight: f32, italic: bool) -> Result<Arc<Face>> {
        let raw_want = norm(family);
        let generic_target = GENERIC_FAMILIES.iter().find(|(g, _)| norm(g) == raw_want).map(|(_, f)| norm(f));
        let generic = generic_target.is_some();
        let want = generic_target.unwrap_or(raw_want);

        // Fast path: match bundled slots by static metadata without inflating unrelated fonts.
        let reg_matches: Vec<Arc<Face>> = if generic {
            Vec::new()
        } else {
            self.registered
                .read()
                .map(|reg| reg.iter().rev().filter(|f| norm(&f.family) == want).cloned().collect())
                .unwrap_or_default()
        };
        let bundled_slots: Vec<&BundledSlot> = self.bundled.iter().rev().filter(|b| b.norm_family == want).collect();
        if !bundled_slots.is_empty() && reg_matches.is_empty() {
            if let Some(slot) = bundled_slots.iter().copied().min_by(|a, b| {
                a.score(weight, italic).partial_cmp(&b.score(weight, italic)).unwrap_or(std::cmp::Ordering::Equal)
            }) {
                if let Some(face) = slot.get() {
                    return Ok(face);
                }
            }
        }
        if !bundled_slots.is_empty() || !reg_matches.is_empty() {
            let mut pool: Vec<Arc<Face>> = reg_matches;
            for slot in bundled_slots {
                if let Some(face) = slot.get() {
                    pool.push(face);
                }
            }
            let cands: Vec<&Arc<Face>> = pool.iter().collect();
            return best_match(&cands, weight, italic).ok_or_else(|| Error::lookup("no font"));
        }

        // Slow path: "Family Style" written as one name, or prefix match.
        let faces = self.faces();
        let faces: Vec<Arc<Face>> = if generic { faces.into_iter().filter(|f| f.bundled).collect() } else { faces };
        let full: Vec<&Arc<Face>> =
            faces.iter().rev().filter(|f| norm(&format!("{}{}", f.family, f.style_name)) == want).collect();
        if let Some(f) = full.first() {
            return Ok((*f).clone());
        }
        let cands: Vec<&Arc<Face>> =
            faces.iter().rev().filter(|f| want.starts_with(&norm(&f.family)) && !f.family.is_empty()).collect();
        if cands.is_empty() {
            let names = self.families();
            let mut all: Vec<&str> = names.iter().map(|s| s.as_str()).collect();
            all.extend(GENERIC_FAMILIES.iter().map(|(g, _)| *g));
            let hint = did_you_mean(family, &all);
            return Err(Error::lookup(format!(
                "there is no font family '{family}'.{hint} Known families: {}. Register more with load_font().",
                names.join(", ")
            )));
        }
        best_match(&cands, weight, italic).ok_or_else(|| Error::lookup("no font"))
    }

    /// The default face (Inter, upright).
    pub fn default_face(&self) -> Arc<Face> {
        self.find(DEFAULT_FAMILY, 400.0, false).unwrap_or_else(|_| self.faces()[0].clone())
    }

    /// Faces to try, in order, for characters the requested face lacks, with the
    /// default CJK region and sans CJK faces.
    pub fn fallbacks(&self, italic: bool) -> Vec<Arc<Face>> {
        self.fallbacks_for(italic, false, CjkRegion::DEFAULT)
    }

    /// Faces to try, in order, for characters the requested face lacks. CJK faces
    /// (when registered) come in `region`'s order, the `serif` or sans design first.
    pub fn fallbacks_for(&self, italic: bool, serif: bool, region: CjkRegion) -> Vec<Arc<Face>> {
        let faces = self.faces();
        let mut names: Vec<String> =
            ["Inter", "Noto Naskh Arabic", "Noto Sans Hebrew", "Noto Sans Devanagari"].map(String::from).to_vec();
        for s in [serif, !serif] {
            names.extend(region.order().iter().map(|r| cjk_family(*r, s)));
        }
        names.extend(["EB Garamond", "JetBrains Mono"].map(String::from));
        let mut out: Vec<Arc<Face>> = Vec::new();
        for fam in names {
            let want = norm(&fam);
            let cands: Vec<&Arc<Face>> = faces.iter().rev().filter(|f| norm(&f.family) == want).collect();
            if let Some(f) = best_match(&cands, 400.0, italic) {
                out.push(f);
            }
        }
        out
    }
}

/// The face among `cands` closest to `weight` and `italic`.
fn best_match(cands: &[&Arc<Face>], weight: f32, italic: bool) -> Option<Arc<Face>> {
    let score = |f: &Face| -> f32 {
        let (lo, hi) = f.weight_range();
        let wd = if weight < lo {
            lo - weight
        } else if weight > hi {
            weight - hi
        } else {
            0.0
        };
        let style = if f.italic == italic { 0.0 } else { 10_000.0 };
        // A bundled face wins a tie, so registering a font with a bundled family's
        // name only adds the weights and styles the bundled family lacks.
        let registered = if f.bundled { 0.0 } else { 0.5 };
        style + wd + registered
    };
    cands
        .iter()
        .min_by(|a, b| score(a).partial_cmp(&score(b)).unwrap_or(std::cmp::Ordering::Equal))
        .map(|f| (*f).clone())
}

/// `" Did you mean 'x'?"` for the closest of `choices`, or an empty string.
pub fn did_you_mean(word: &str, choices: &[&str]) -> String {
    let w = norm(word);
    let mut best: Option<(usize, &str)> = None;
    for c in choices {
        let d = edit_distance(&w, &norm(c));
        if best.is_none_or(|(bd, _)| d < bd) {
            best = Some((d, c));
        }
    }
    match best {
        Some((d, c)) if d <= (w.len().max(3) / 2) => format!(" Did you mean '{c}'?"),
        _ => String::new(),
    }
}

fn edit_distance(a: &str, b: &str) -> usize {
    let a: Vec<char> = a.chars().collect();
    let b: Vec<char> = b.chars().collect();
    let mut prev: Vec<usize> = (0..=b.len()).collect();
    for i in 1..=a.len() {
        let mut cur = vec![i; b.len() + 1];
        for j in 1..=b.len() {
            let cost = usize::from(a[i - 1] != b[j - 1]);
            cur[j] = (prev[j] + 1).min(cur[j - 1] + 1).min(prev[j - 1] + cost);
        }
        prev = cur;
    }
    prev[b.len()]
}

/// Registers the optional Noto fallback script fonts from `assets/fonts/` during
/// unit tests when built without the `fallback-fonts` feature, and the CJK fonts of
/// the optional data package when they have been fetched.
#[cfg(test)]
pub(crate) fn ensure_test_fallback_fonts() {
    static ONCE: std::sync::Once = std::sync::Once::new();
    ONCE.call_once(|| {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let mut files: Vec<&str> = Vec::new();
        #[cfg(not(feature = "fallback-fonts"))]
        files.extend([
            "assets/fonts/notonaskharabic/NotoNaskhArabic[wght].ttf",
            "assets/fonts/notosanshebrew/NotoSansHebrew[wdth,wght].ttf",
            "assets/fonts/notosansdevanagari/NotoSansDevanagari[wdth,wght].ttf",
        ]);
        files.extend(CJK_TEST_FONTS);
        for rel in files {
            if let Ok(bytes) = std::fs::read(root.join(rel)) {
                let _ = book().register(bytes);
            }
        }
    });
}

/// Where the optional CJK data package keeps its fonts in a checkout.
#[cfg(test)]
const CJK_TEST_FONTS: [&str; 2] = [
    "packages/doodla-fonts-cjk/src/doodla_fonts_cjk/fonts/NotoSansCJK-VF.otf.ttc",
    "packages/doodla-fonts-cjk/src/doodla_fonts_cjk/fonts/NotoSerifCJK-VF.otf.ttc",
];

/// Whether the CJK fonts are registered for tests (they are fetched, not committed).
#[cfg(test)]
pub(crate) fn test_cjk_fonts() -> bool {
    ensure_test_fallback_fonts();
    let fams = book().families();
    let ok = fams.iter().any(|f| f == "Noto Sans CJK JP") && fams.iter().any(|f| f == "Noto Serif CJK JP");
    if !ok {
        eprintln!("CJK fonts not fetched; skipping (run packages/doodla-fonts-cjk/fetch_fonts.py)");
    }
    ok
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn fallback_fonts_are_compiled_in() {
        for (script, family) in
            [("arabic", "Noto Naskh Arabic"), ("hebrew", "Noto Sans Hebrew"), ("devanagari", "Noto Sans Devanagari")]
        {
            let data = bundled_fallback_font(script).unwrap_or_else(|| panic!("no bundled {script} font"));
            let face = Face::from_bytes(Arc::new(data), 0, false).unwrap();
            assert_eq!(face.family, family);
        }
        assert!(bundled_fallback_font("latin").is_none());
    }

    #[test]
    fn bundled_fonts_load_and_match() {
        let b = book();
        let bundled_count = b.faces().iter().filter(|f| f.bundled).count();
        #[cfg(feature = "fallback-fonts")]
        assert_eq!(bundled_count, 12);
        #[cfg(not(feature = "fallback-fonts"))]
        assert_eq!(bundled_count, 9);
        let fams = b.families();
        for f in ["Inter", "EB Garamond", "Playfair Display", "Great Vibes", "JetBrains Mono"] {
            assert!(fams.iter().any(|x| x == f), "missing {f}: {fams:?}");
        }
        let f = b.find("serif", 400.0, true).unwrap();
        assert_eq!(f.family, "EB Garamond");
        assert!(f.italic);
        let f = b.find("inter", 700.0, false).unwrap();
        assert!(!f.italic);
        assert!(f.axis("wght").is_some());
        assert!(b.find("Helvetca Neue", 400.0, false).is_err());
        let e = b.find("Intr", 400.0, false).unwrap_err();
        assert!(e.message.contains("Inter"), "{}", e.message);
        for slot in &b.bundled {
            let f = slot.get().unwrap();
            assert_eq!(f.family, slot.family);
            assert_eq!(f.italic, slot.italic);
            assert_eq!(f.weight_range(), (slot.weight_min, slot.weight_max));
        }
    }

    #[test]
    fn cjk_regions_from_lang_and_text() {
        use CjkRegion::*;
        for (tag, want) in [
            ("ja", Some(Jp)),
            ("ja-JP", Some(Jp)),
            ("jp", Some(Jp)),
            ("ko-KR", Some(Kr)),
            ("zh", Some(Sc)),
            ("zh-CN", Some(Sc)),
            ("zh-Hans", Some(Sc)),
            ("zh-Hant", Some(Tc)),
            ("zh_TW", Some(Tc)),
            ("zh-HK", Some(Hk)),
            ("zh-Hant-HK", Some(Hk)),
            ("yue", Some(Hk)),
            ("en", None),
            ("", None),
        ] {
            assert_eq!(CjkRegion::from_lang(tag), want, "{tag}");
        }
        assert_eq!(CjkRegion::from_text("東京へようこそ"), Some(Jp));
        assert_eq!(CjkRegion::from_text("서울 漢字"), Some(Kr));
        assert_eq!(CjkRegion::from_text("新年快乐"), None);
        assert_eq!(CjkRegion::from_text("plain"), None);
        assert_eq!(canonical_lang("jp"), "ja");
        assert_eq!(canonical_lang("zh-Hant"), "zh-Hant");
    }

    #[test]
    fn serif_faces_are_recognized() {
        let b = book();
        assert!(b.find("serif", 400.0, false).unwrap().is_serif());
        assert!(b.find("display", 400.0, false).unwrap().is_serif());
        assert!(!b.find("sans", 400.0, false).unwrap().is_serif());
        assert!(!b.find("mono", 400.0, false).unwrap().is_serif());
    }

    #[test]
    fn cjk_fallbacks_follow_region_and_design() {
        if !test_cjk_fonts() {
            return;
        }
        let b = book();
        let first_cjk = |serif, region| {
            b.fallbacks_for(false, serif, region).into_iter().find(|f| f.family.contains("CJK")).unwrap().family.clone()
        };
        assert_eq!(first_cjk(false, CjkRegion::Jp), "Noto Sans CJK JP");
        assert_eq!(first_cjk(true, CjkRegion::Kr), "Noto Serif CJK KR");
        assert_eq!(first_cjk(false, CjkRegion::Tc), "Noto Sans CJK TC");
        assert_eq!(first_cjk(true, CjkRegion::Sc), "Noto Serif CJK SC");
    }

    #[test]
    fn features_are_listed() {
        let f = book().find("EB Garamond", 400.0, false).unwrap();
        let tags = f.feature_tags();
        assert!(tags.iter().any(|t| t == "smcp"), "{tags:?}");
        assert!(tags.iter().any(|t| t == "onum"), "{tags:?}");
    }
}
