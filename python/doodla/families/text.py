"""Hand-written parts of the ``text`` family.

- ``load_font(path_or_bytes)`` and ``register_fonts(directory)`` read font files
  (the engine never touches the disk) and add them to the font book.
- The p5 text verbs on the canvas: ``text``, ``text_size``, ``text_font``,
  ``text_align``, ``text_lang``, ``text_leading``, ``text_style``, ``text_weight``, ``text_wrap``,
  ``text_width``, ``text_ascent``, ``text_descent``, ``text_bounds``, plus
  ``text_tracking``, ``text_features``, ``text_axes``, ``text_layout``,
  ``text_paths``, ``text_to_points``, ``text_field``, ``text_on_path`` and
  ``text_on_circle``. They keep p5's text state per surface and pass it to the
  registered ops, which do the work.
"""

from __future__ import annotations

import functools
import os
import sys
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import numpy as np

from .. import _native
from .._ops import _wrap, camel

_Layer = _native.Layer

#: p5 constants accepted by the text verbs (strings, any case, also work).
LEFT, CENTER, RIGHT, JUSTIFY = "left", "center", "right", "justify"
TOP, BOTTOM, BASELINE = "top", "bottom", "baseline"
NORMAL, ITALIC, BOLD, BOLDITALIC = "normal", "italic", "bold", "bolditalic"
WORD, CHAR = "word", "char"

FONT_SUFFIXES = (".ttf", ".otf", ".ttc", ".otc")

#: Optional fallback script fonts loaded lazily on demand when not compiled in.
_FALLBACK_SCRIPTS: dict[str, tuple[str, str]] = {
    "arabic": ("Noto Naskh Arabic", "notonaskharabic/NotoNaskhArabic[wght].ttf"),
    "hebrew": ("Noto Sans Hebrew", "notosanshebrew/NotoSansHebrew[wdth,wght].ttf"),
    "devanagari": ("Noto Sans Devanagari", "notosansdevanagari/NotoSansDevanagari[wdth,wght].ttf"),
}
_FALLBACK_CHECKED: set[str] = set()

#: The optional data package with the Chinese, Japanese and Korean fonts.
CJK_PACKAGE = "doodla-fonts-cjk"
_CJK_FILES = {"sans": "NotoSansCJK-VF.otf.ttc", "serif": "NotoSerifCJK-VF.otf.ttc"}
#: Generic names and bundled families whose CJK fallback is the serif design.
_SERIF_NAMES = {"serif", "text", "display", "ebgaramond", "playfairdisplay"}
_CJK_MISSING_WARNING = (
    "text has Chinese, Japanese or Korean characters but the CJK fonts are not installed, so they draw as "
    f"empty boxes; install them with: pip install {CJK_PACKAGE}")
#: CJK designs already loaded ("sans", "serif") and whether the package is missing.
_CJK_LOADED: set[str] = set()
_CJK_STATE: dict[str, bool] = {"missing": False, "warned": False}


def _is_cjk(o: int) -> bool:
    """Whether a code point needs a CJK font: Chinese characters, kana, Hangul,
    Bopomofo, and CJK and fullwidth punctuation."""
    return (0x2E80 <= o <= 0x9FFF or 0xAC00 <= o <= 0xD7AF or 0xF900 <= o <= 0xFAFF or 0xFE30 <= o <= 0xFE4F
            or 0xFF01 <= o <= 0xFF60 or 0xFFE0 <= o <= 0xFFE6 or 0x1100 <= o <= 0x11FF or 0xA960 <= o <= 0xA97F
            or 0xD7B0 <= o <= 0xD7FF or 0x1B000 <= o <= 0x1B16F or 0x20000 <= o <= 0x3FFFF)


def _has_cjk(text: Any) -> bool:
    if not isinstance(text, str) or text.isascii():
        return False
    return any(_is_cjk(ord(ch)) for ch in text if ord(ch) >= 0x1100)


def _cjk_font_files() -> dict[str, Path] | None:
    """The CJK font files from the data package (or ``DOODLA_FONT_DIR``), or None."""
    env_dir = os.environ.get("DOODLA_FONT_DIR")
    if env_dir:
        d = Path(env_dir).expanduser()
        found = {k: d / f for k, f in _CJK_FILES.items() if (d / f).is_file()}
        if found:
            return found
    try:
        import doodla_fonts_cjk  # noqa: PLC0415 - optional, imported on first use
    except ImportError:
        return None
    return {k: Path(v) for k, v in doodla_fonts_cjk.font_paths().items() if Path(v).is_file()} or None


def _fallback_font_roots() -> list[Path]:
    roots: list[Path] = []
    env_dir = os.environ.get("DOODLA_FONT_DIR")
    if env_dir:
        roots.append(Path(env_dir).expanduser())
    here = Path(__file__).resolve()
    # Repo checkout: python/doodla/families/text.py -> parents[3]/assets/fonts
    if len(here.parents) > 3:
        roots.append(here.parents[3] / "assets" / "fonts")
    roots.append(here.parent / "fonts")
    return roots


def _needed_fallback_scripts(text: Any = None, font: Any = None) -> set[str]:
    if len(_FALLBACK_CHECKED) == len(_FALLBACK_SCRIPTS):
        return set()
    needed: set[str] = set()
    if isinstance(font, str) and font:
        low = font.lower()
        for key in _FALLBACK_SCRIPTS:
            if key not in _FALLBACK_CHECKED and key in low:
                needed.add(key)
    if isinstance(text, str) and not text.isascii():
        need_ar = "arabic" not in _FALLBACK_CHECKED and "arabic" not in needed
        need_he = "hebrew" not in _FALLBACK_CHECKED and "hebrew" not in needed
        need_deva = "devanagari" not in _FALLBACK_CHECKED and "devanagari" not in needed
        for ch in text:
            o = ord(ch)
            if o < 0x0590:
                continue
            if need_he and ((0x0590 <= o <= 0x05FF) or (0xFB1D <= o <= 0xFB4F)):
                needed.add("hebrew")
                need_he = False
            elif need_ar and (
                (0x0600 <= o <= 0x06FF)
                or (0x0750 <= o <= 0x077F)
                or (0x08A0 <= o <= 0x08FF)
                or (0xFB50 <= o <= 0xFDFF)
                or (0xFE70 <= o <= 0xFEFF)
            ):
                needed.add("arabic")
                need_ar = False
            elif need_deva and ((0x0900 <= o <= 0x097F) or (0xA8E0 <= o <= 0xA8FF)):
                needed.add("devanagari")
                need_deva = False
            if not (need_ar or need_he or need_deva):
                break
    return needed


@dataclass
class TextState:
    """p5's text settings for one drawing surface."""

    font: Any = "sans"
    size: float = 12.0
    leading: float | None = None
    align: str = "left"
    valign: str = "baseline"
    #: None until ``text_style`` is called, so a Font passed to ``text_font`` keeps
    #: its own style and weight.
    style: str | None = None
    wrap: str = "word"
    hyphenate: str = "auto"
    tracking: float = 0.0
    features: str = ""
    axes: dict = field(default_factory=dict)
    lang: str = ""

    weight: float | None = None

    def kwargs(self) -> dict:
        """The state as keyword arguments for the text ops."""
        weight = self.weight if self.weight is not None else (700.0 if self.style in ("bold", "bolditalic") else None)
        kw = dict(font=self.font, font_size=self.size, align=self.align, valign=self.valign, wrap=self.wrap,
                  hyphenate=self.hyphenate, tracking=self.tracking, features=self.features, lang=self.lang)
        if self.style is not None:
            kw["style"] = "italic" if self.style in ("italic", "bolditalic") else "normal"
        if weight is not None:
            kw["weight"] = weight
        if self.leading is not None:
            kw["leading"] = self.leading
        if self.axes:
            kw["axes"] = dict(self.axes)
        return kw


_STATES: dict[int, TextState] = {}


def _state(surface) -> TextState:
    st = getattr(surface, "_text_state", None)
    if isinstance(st, TextState):
        return st
    st = TextState()
    try:
        object.__setattr__(surface, "_text_state", st)
    except (AttributeError, TypeError):
        st = _STATES.setdefault(id(surface), st)
    return st


def push_text_state(surface) -> TextState:
    """Saves the text state (for the canvas's ``push``); returns the saved copy."""
    st = _state(surface)
    return replace(st, axes=dict(st.axes))


def pop_text_state(surface, saved: TextState) -> None:
    """Restores a state saved by :func:`push_text_state` (for the canvas's ``pop``)."""
    st = _state(surface)
    for k, v in saved.__dict__.items():
        setattr(st, k, v)


def _paint(surface) -> dict:
    """Fill, stroke and transform from the canvas's drawing state, when the canvas
    shares it through ``_paint_state()``. The stroke is left out until the program
    has called ``stroke()``: the default p5 stroke does not outline text."""
    get = getattr(surface, "_paint_state", None)
    if callable(get):
        try:
            paint = dict(get())
        except Exception:  # noqa: BLE001 - a canvas without paint state draws in black
            return {}
        explicit = getattr(surface, "_text_stroke", None)
        if not (callable(explicit) and explicit()):
            paint["stroke"] = None
        return paint
    return {}


def _unwrap(v: Any) -> Any:
    return getattr(v, "_handle", v)


def _install(ns: dict) -> None:
    register_font = ns["register_font"]
    fonts_op = ns["fonts"]

    def _wants_serif(font: Any) -> bool:
        if isinstance(font, str):
            key = "".join(ch for ch in font.lower() if ch.isalnum())
            if key in _SERIF_NAMES:
                return True
            try:
                return bool(ns["font"](font).info().get("serif"))
            except (LookupError, ValueError, TypeError, AttributeError):
                return False
        info = getattr(font, "info", None)
        if callable(info):
            try:
                return bool(info().get("serif"))
            except Exception:  # noqa: BLE001 - an unreadable font gets the sans design
                return False
        return False

    def _ensure_cjk(text: Any, font: Any) -> None:
        if not _has_cjk(text):
            return
        if _CJK_STATE["missing"]:
            _warn_cjk_missing()
            return
        designs = ["sans"]
        if "serif" not in _CJK_LOADED and _wants_serif(font):
            designs.append("serif")
        designs = [d for d in designs if d not in _CJK_LOADED]
        if not designs:
            return
        files = _cjk_font_files()
        if not files:
            _CJK_STATE["missing"] = True
            _warn_cjk_missing()
            return
        for d in designs:
            _CJK_LOADED.add(d)
            path = files.get(d) or files.get("sans")
            try:
                register_font(np.frombuffer(path.read_bytes(), np.uint8))
            except (ValueError, OSError):
                pass

    def _warn_cjk_missing() -> None:
        from .._ops import WARNINGS, warn

        if WARNINGS.get() is not None:
            warn(_CJK_MISSING_WARNING)
        elif not _CJK_STATE["warned"]:
            _CJK_STATE["warned"] = True
            import warnings

            warnings.warn(_CJK_MISSING_WARNING, stacklevel=4)

    def _ensure_fallbacks(text: Any = None, font: Any = None) -> None:
        _ensure_cjk(text, font)
        needed = _needed_fallback_scripts(text, font)
        if not needed:
            return
        loaded_families = {f["family"] for f in fonts_op()}
        roots = _fallback_font_roots()
        for key in needed:
            _FALLBACK_CHECKED.add(key)
            family, rel = _FALLBACK_SCRIPTS[key]
            if family in loaded_families:
                continue
            for root in roots:
                p = root / rel
                if p.is_file():
                    try:
                        register_font(np.frombuffer(p.read_bytes(), np.uint8))
                    except (ValueError, OSError):
                        pass
                    break
            else:
                data = _native.bundled_fallback_font(key)
                if data:
                    try:
                        register_font(np.frombuffer(data, np.uint8))
                    except ValueError:
                        pass

    def _wrap_text_fn(orig):
        @functools.wraps(orig)
        def wrapped(*args, **kwargs):
            text_arg = args[0] if args else kwargs.get("text")
            _ensure_fallbacks(text_arg, kwargs.get("font"))
            return orig(*args, **kwargs)

        return wrapped

    def _wrap_layer_text_method(orig):
        @functools.wraps(orig)
        def wrapped(self, *args, **kwargs):
            text_arg = args[0] if args else kwargs.get("text")
            _ensure_fallbacks(text_arg, kwargs.get("font"))
            return orig(self, *args, **kwargs)

        return wrapped

    for name in ("text", "text_on_path", "text_on_circle"):
        wrapped_methods = {}
        for n in {name, camel(name)}:
            orig = getattr(_Layer, n)
            wrapped_methods[n] = _wrap_layer_text_method(orig)
        for n, fn in wrapped_methods.items():
            setattr(_Layer, n, fn)

    for name in ("text_layout", "text_paths", "text_field"):
        for n in {name, camel(name)}:
            if n in ns:
                ns[n] = _wrap_text_fn(ns[n])

    def _field_needs_grid(orig):
        @functools.wraps(orig)
        def wrapped(*args, **kwargs):
            from .._ops import ENV

            if kwargs.get("like") is None and kwargs.get("extent") is None and "_like" not in ENV.get():
                raise TypeError(
                    "text_field() needs a canvas grid: pass like=<layer> or extent=(width, height), or call it on a "
                    "canvas as p.text_field(...)")
            if len(args) < 3 and "y" not in kwargs and "valign" not in kwargs:
                # No baseline given: the text starts at the top of the field.
                kwargs["valign"] = "top"
            return orig(*args, **kwargs)

        return wrapped

    for n in ("text_field", "textField"):
        if n in ns:
            ns[n] = _field_needs_grid(ns[n])

    if "font" in ns:
        orig_font = ns["font"]

        @functools.wraps(orig_font)
        def font_with_fallback(*args, **kwargs):
            fam = args[0] if args else kwargs.get("family")
            _ensure_fallbacks(None, fam)
            return orig_font(*args, **kwargs)

        ns["font"] = font_with_fallback

    text_layout_op = ns["text_layout"]
    text_paths_op = ns["text_paths"]
    text_field_op = ns["text_field"]

    # ------------------------------------------------------------------
    # Fonts from files

    def load_font(source, index: int = 0):
        """Loads a font from a file path or bytes and returns a ``Font`` to pass as
        ``font=`` or to ``text_font()``. Its family name also works by name
        afterwards. ``index`` picks a font in a collection (.ttc)."""
        if isinstance(source, (bytes, bytearray, memoryview)):
            data = bytes(source)
        else:
            path = Path(os.fspath(source)).expanduser()
            if not path.is_file():
                raise FileNotFoundError(f"load_font: no font file at '{path}'")
            data = path.read_bytes()
        faces = [_wrap(f) for f in register_font(np.frombuffer(data, np.uint8))]
        if not faces:
            raise ValueError("load_font: the file holds no fonts")
        if not 0 <= index < len(faces):
            raise IndexError(f"load_font: the file holds {len(faces)} fonts; index {index} is out of range")
        return faces[index]

    def register_fonts(directory=None, system: bool = False) -> list[str]:
        """Registers every font file in ``directory`` (recursively), and the system's
        font folders when ``system=True``. Returns the family names added. System
        fonts are never scanned unless asked."""
        dirs: list[Path] = []
        if directory is not None:
            dirs.append(Path(os.fspath(directory)).expanduser())
        if system:
            dirs += _system_font_dirs()
        families: list[str] = []
        for d in dirs:
            if not d.is_dir():
                continue
            for p in sorted(d.rglob("*")):
                if p.suffix.lower() in FONT_SUFFIXES and p.is_file():
                    try:
                        for f in register_font(np.frombuffer(p.read_bytes(), np.uint8)):
                            fam = _wrap(f).info()["family"]
                            if fam not in families:
                                families.append(fam)
                    except (ValueError, OSError):
                        continue
        return families

    ns["load_font"] = load_font
    ns["loadFont"] = load_font
    ns["register_fonts"] = register_fonts
    ns["registerFonts"] = register_fonts

    # ------------------------------------------------------------------
    # p5 text state

    def text_size(self, size: float | None = None):
        """Sets the font size in document units, or returns it."""
        st = _state(self)
        if size is None:
            return st.size
        st.size = float(size)
        return self

    def text_font(self, font=None, size: float | None = None, lang: str | None = None):
        """Sets the font (a family name, a generic name such as 'serif', or a Font),
        and optionally the size and language (see ``text_lang``). Without arguments,
        returns the current font."""
        st = _state(self)
        if font is None and size is None and lang is None:
            return st.font
        if font is not None:
            st.font = font
        if size is not None:
            st.size = float(size)
        if lang is not None:
            st.lang = str(lang)
        return self

    def text_lang(self, lang: str | None = None):
        """Sets the language of the text as a tag ('en', 'tr', 'ja', 'ko', 'zh-Hans',
        'zh-Hant', 'zh-HK'), or returns it. It picks language-specific letter forms,
        hyphenation, and the regional forms of Chinese characters, which Chinese,
        Japanese and Korean draw differently. Without it, kana mean Japanese, Hangul
        Korean, and other Chinese characters Simplified Chinese."""
        st = _state(self)
        if lang is None:
            return st.lang
        st.lang = str(lang)
        return self

    def text_align(self, horizontal: str | None = None, vertical: str | None = None):
        """Sets horizontal ('left', 'center', 'right', 'justify') and vertical ('top',
        'center', 'bottom', 'baseline') alignment. Without arguments, returns both."""
        st = _state(self)
        if horizontal is None and vertical is None:
            return {"horizontal": st.align, "vertical": st.valign}
        if horizontal is not None:
            st.align = str(horizontal).lower()
        if vertical is not None:
            st.valign = str(vertical).lower()
        return self

    def text_leading(self, leading: float | str | None = None):
        """Sets the distance between baselines in document units (or relative to the
        text size, '1.1em' or '110%'), or returns it."""
        st = _state(self)
        if leading is None:
            return st.leading if st.leading is not None else 1.25 * st.size
        st.leading = leading if isinstance(leading, str) else float(leading)
        return self

    def text_style(self, style: str | None = None):
        """Sets 'normal', 'italic', 'bold' or 'bolditalic', or returns it."""
        st = _state(self)
        if style is None:
            return st.style or "normal"
        s = str(style).lower().replace(" ", "").replace("_", "")
        if s not in ("normal", "italic", "bold", "bolditalic"):
            raise ValueError(f"text_style takes 'normal', 'italic', 'bold' or 'bolditalic', got '{style}'")
        st.style = s
        return self

    def text_weight(self, weight: float | None = None):
        """Sets the weight (100 thin .. 400 regular .. 700 bold .. 900 black), or
        returns it. Variable fonts take any value."""
        st = _state(self)
        if weight is None:
            return st.weight if st.weight is not None else (700.0 if "bold" in (st.style or "") else 400.0)
        st.weight = float(weight)
        return self

    def text_wrap(self, mode: str | None = None):
        """Sets how boxed text wraps: 'word' or 'char' (p5 WORD, CHAR), or returns it."""
        st = _state(self)
        if mode is None:
            return st.wrap
        st.wrap = str(mode).lower()
        return self

    def text_hyphenate(self, mode: str | bool | None = None):
        """Sets hyphenation in wrapped boxes: 'auto' (justified text), 'on' or 'off',
        or returns it."""
        st = _state(self)
        if mode is None:
            return st.hyphenate
        if isinstance(mode, bool):
            st.hyphenate = "on" if mode else "off"
        else:
            st.hyphenate = str(mode).lower()
        return self

    def text_tracking(self, tracking: float | None = None):
        """Sets letter spacing in thousandths of an em (100 = 0.1 em), or returns it."""
        st = _state(self)
        if tracking is None:
            return st.tracking
        st.tracking = float(tracking)
        return self

    def text_features(self, features: str | None = None):
        """Sets OpenType features ('smcp onum', 'small_caps', 'swash', '-liga'), or
        returns them."""
        st = _state(self)
        if features is None:
            return st.features
        st.features = str(features)
        return self

    def text_axes(self, axes: dict | None = None, **more):
        """Sets variable font axes (``text_axes(wght=650, opsz=32)``), or returns them."""
        st = _state(self)
        if axes is None and not more:
            return dict(st.axes)
        st.axes = {**(axes or {}), **more}
        return self

    # ------------------------------------------------------------------
    # Drawing and measuring

    def _kw(self, overrides: dict) -> dict:
        kw = _state(self).kwargs()
        kw.update({k: _unwrap(v) for k, v in overrides.items()})
        return kw

    def _measure_kw(self, overrides: dict) -> dict:
        """Text settings plus this surface's density, so lengths such as '20px'
        measure as they draw."""
        kw = _kw(self, overrides)
        d = getattr(self, "density", None)
        if d:
            kw.setdefault("_density", float(d))
        return kw

    def text(self, text, x: float = 0.0, y: float = 0.0, width: float | None = None, height: float | None = None,
             **options):
        """Draws text at ``(x, y)`` with the current text settings and the canvas's
        fill. With ``width`` (and ``height``) the text wraps in that box, starting at
        ``x`` whatever the alignment; with ``inside=`` it flows inside a shape. Any
        keyword of ``doodla.help('text')`` overrides the settings for this call.

        Text is outlined only after the program calls ``stroke()`` (then as in p5,
        until ``no_stroke()``); the default stroke does not outline text, so
        ``fill(color); text(...)`` comes out exactly that color. For handwriting
        with a pen or brush use ``handwrite()``."""
        kw = _kw(self, options)
        for k, v in _paint(self).items():
            kw.setdefault(k, v)
        return _Layer.text(self, str(text), x, y, width, height, **kw)

    def text_layout(self, text, x: float = 0.0, y: float = 0.0, width: float | None = None,
                    height: float | None = None, **options) -> dict:
        """Lays out text with the current settings without drawing. Returns bounds,
        ink bounds, size, lines and glyph positions (see ``doodla.help('text_layout')``)."""
        return text_layout_op(str(text), x, y, width, height, **_measure_kw(self, options))

    def text_bounds(self, text, x: float = 0.0, y: float = 0.0, width: float | None = None,
                    height: float | None = None, **options) -> dict:
        """The box ``{'x', 'y', 'w', 'h'}`` the text would take (p5 textBounds)."""
        r = text_layout_op(str(text), x, y, width, height, glyphs=False, **_measure_kw(self, options))
        bx, by, bw, bh = r["bounds"]
        return {"x": bx, "y": by, "w": bw, "h": bh}

    def text_width(self, text, **options) -> float:
        """Width of the text's widest line with the current settings."""
        kw = _measure_kw(self, options)
        kw["wrap"] = "none"
        r = text_layout_op(str(text), 0.0, 0.0, None, None, glyphs=False, **kw)
        return max((ln["width"] for ln in r["lines"]), default=0.0)

    def text_ascent(self, **options) -> float:
        """Height of the font above the baseline at the current size."""
        return text_layout_op("x", glyphs=False, **_measure_kw(self, options))["ascent"]

    def text_descent(self, **options) -> float:
        """Depth of the font below the baseline at the current size (positive)."""
        return text_layout_op("x", glyphs=False, **_measure_kw(self, options))["descent"]

    def text_paths(self, text, x: float = 0.0, y: float = 0.0, width: float | None = None,
                   height: float | None = None, **options) -> dict:
        """Letter outlines as point contours, one entry per glyph (see
        ``doodla.help('text_paths')``)."""
        return text_paths_op(str(text), x, y, width, height, **_measure_kw(self, options))

    def text_to_points(self, text, x: float = 0.0, y: float = 0.0, spacing: float = 2.0, **options) -> list:
        """Evenly spaced points along the letter outlines (p5 textToPoints), as a
        list of ``(x, y)``."""
        r = text_paths_op(str(text), x, y, spacing=spacing, **_measure_kw(self, options))
        pts: list = []
        for g in r["glyphs"]:
            for c in g["contours"]:
                pts.extend(map(tuple, np.asarray(c).tolist()))
        return pts

    def text_field(self, text, x: float = 0.0, y: float | None = None, width: float | None = None,
                   height: float | None = None, kind: str = "coverage", spread: float = 4.0, **options):
        """Text as a Field on this surface's grid: 'coverage', 'distance', 'bevel' or
        'halo' (see ``doodla.help('text_field')``). Without ``y`` the text starts at
        the top of the field."""
        kw = _kw(self, options)
        if y is None:
            y = 0.0
            if "valign" not in options:
                kw["valign"] = "top"
        tf = _paint(self).get("transform")
        if tf is not None:
            kw.setdefault("transform", tf)
        return text_field_op(str(text), x, y, width, height, kind=kind, spread=spread, like=self, **kw)

    def _one_line_kw(self, options: dict) -> dict:
        kw = _kw(self, options)
        for k in ("align", "valign", "wrap", "hyphenate"):
            if k not in options:
                kw.pop(k, None)
        for k, v in _paint(self).items():
            kw.setdefault(k, v)
        return kw

    def text_on_path(self, text, path, **options):
        """Draws text along ``path`` (a list of (x, y) points) with the current text
        settings and paint; line feeds start further lines one leading below (see
        ``doodla.help('text_on_path')``)."""
        kw = _one_line_kw(self, options)
        if "align" not in options:
            kw["align"] = "start"
        return _Layer.text_on_path(self, str(text), path, **kw)

    def text_on_circle(self, text, center, radius: float, **options):
        """Draws text around a circle at ``center=(x, y)`` with the current text
        settings and paint (see ``doodla.help('text_on_circle')``)."""
        kw = _one_line_kw(self, options)
        return _Layer.text_on_circle(self, str(text), center, radius, **kw)

    verbs = {
        "text": text,
        "text_size": text_size,
        "text_font": text_font,
        "text_lang": text_lang,
        "text_align": text_align,
        "text_leading": text_leading,
        "text_style": text_style,
        "text_weight": text_weight,
        "text_wrap": text_wrap,
        "text_hyphenate": text_hyphenate,
        "text_tracking": text_tracking,
        "text_features": text_features,
        "text_axes": text_axes,
        "text_width": text_width,
        "text_ascent": text_ascent,
        "text_descent": text_descent,
        "text_bounds": text_bounds,
        "text_layout": text_layout,
        "text_paths": text_paths,
        "text_to_points": text_to_points,
        "text_field": text_field,
        "text_on_path": text_on_path,
        "text_on_circle": text_on_circle,
    }
    canvas = ns["Canvas"]

    for name, fn in verbs.items():
        for n in {name, camel(name)}:
            fn.__name__ = name
            fn.__qualname__ = f"Canvas.{name}"
            setattr(canvas, n, fn)


def _system_font_dirs() -> list[Path]:
    home = Path.home()
    if sys.platform == "darwin":
        return [Path("/System/Library/Fonts"), Path("/Library/Fonts"), home / "Library/Fonts"]
    if sys.platform.startswith("win"):
        windir = Path(os.environ.get("WINDIR", "C:/Windows"))
        local = Path(os.environ.get("LOCALAPPDATA", home / "AppData/Local"))
        return [windir / "Fonts", local / "Microsoft/Windows/Fonts"]
    return [Path("/usr/share/fonts"), Path("/usr/local/share/fonts"), home / ".local/share/fonts", home / ".fonts"]
