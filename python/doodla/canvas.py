"""The canvas: a Layer with the p5 drawing verbs.

The verbs (``background``, ``fill``, ``ellipse``, ...) are bound in
``crates/doodla-py/src/canvas.rs``. This module adds the parts of p5 that are plain
Python (math, ``random``, ``noise``, ``color`` values, pixels, ``image`` argument
handling), the p5 constants as attributes, and the ``camelCase`` spelling of every
name. Filters and materials come from ``Layer``.
"""

from __future__ import annotations

import math
import random as _random
from typing import Any

import numpy as np

from . import _native
from ._native import Gradient, Layer, Path, Pattern
from .families import vector as _v
from .families.vector import *  # noqa: F403 - the p5 constants
from .families.vector import CONSTANTS, Color, lerp_color

__all__ = ["Canvas", "Gradient", "Path", "Pattern", "lerp_color"] + CONSTANTS


def _camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(p[:1].upper() + p[1:] for p in rest)


def to_layer(src: Any, density: float = 1.0) -> Layer:
    """A Layer from a Layer, a file path, a numpy array (``(h, w[, 3|4])``, floats
    0..1 or ``uint8``), or a Pillow image."""
    if isinstance(src, Layer):
        return src
    if isinstance(src, (str, bytes)) or hasattr(src, "__fspath__"):
        return _native.load_image(src, density)
    if isinstance(src, np.ndarray):
        return Layer.from_numpy(src, density=density)
    if hasattr(src, "convert") and hasattr(src, "size"):  # Pillow
        return Layer.from_numpy(np.asarray(src.convert("RGBA")), density=density)
    raise TypeError(f"cannot make an image from {type(src).__name__}; use a path, numpy array, Pillow image or Layer")


class _Lcg:
    """p5's seeded random generator (a 32-bit linear congruential generator)."""

    __slots__ = ("state", "spare")

    def __init__(self, seed: float) -> None:
        seed = float(seed)
        if not math.isfinite(seed):
            raise ValueError(f"a seed must be a finite number, got {seed}")
        self.state = int(seed) % 4294967296
        self.spare: float | None = None

    def next(self) -> float:
        self.state = (1664525 * self.state + 1013904223) % 4294967296
        return self.state / 4294967296


class Canvas(_native.Canvas):
    """A drawing surface ``width x height`` document units at ``density`` pixels per
    unit, with the p5 drawing API: ``Canvas(w, h, density=1, background=None)``.

    ``p.width`` and ``p.height`` are in document units, as in p5. Every name also
    works in ``camelCase``; the p5 constants are attributes (``p.CENTER``)."""

    # -- Size --------------------------------------------------------------------

    def __init__(self, width: float, height: float, density: float = 1.0, background: Any = None) -> None:
        # The document size as given: the pixel grid is rounded, the document is not.
        self.__dict__["_doc_size"] = (float(width), float(height))

    @property
    def width(self) -> float:
        """Width in document units."""
        doc = self.__dict__.get("_doc_size")
        return doc[0] if doc is not None and self._doc_size_valid(doc) else self.extent[2]

    @property
    def height(self) -> float:
        """Height in document units."""
        doc = self.__dict__.get("_doc_size")
        return doc[1] if doc is not None and self._doc_size_valid(doc) else self.extent[3]

    def _doc_size_valid(self, doc: tuple[float, float]) -> bool:
        # Still the grid this size was rounded to (not replaced or resized since).
        d = self.density
        return abs(self.extent[2] - doc[0]) * d < 1 and abs(self.extent[3] - doc[1]) * d < 1

    @property
    def pixel_width(self) -> int:
        """Width in pixels."""
        return self.size[0]

    @property
    def pixel_height(self) -> int:
        """Height in pixels."""
        return self.size[1]

    def pixel_density(self) -> float:
        """Pixels per document unit."""
        return self.density

    # -- State stack -----------------------------------------------------------------

    def push(self) -> None:
        """Saves the style, transform, clip and text settings; ``pop()`` restores
        them."""
        _native.Canvas.push(self)
        from .families import text as _text

        self.__dict__.setdefault("_text_stack", []).append(
            (_text.push_text_state(self), self.__dict__.get("_stroke_set", False)))

    def pop(self) -> None:
        """Restores what the matching ``push()`` saved."""
        _native.Canvas.pop(self)
        stack = self.__dict__.get("_text_stack")
        if stack:
            from .families import text as _text

            saved, stroke_set = stack.pop()
            _text.pop_text_state(self, saved)
            self.__dict__["_stroke_set"] = stroke_set

    # -- Stroke ------------------------------------------------------------------------

    def stroke(self, *args: Any) -> None:
        """Sets the stroke color (any fill argument works: colors, gradients, images).

        Text is outlined only after the program has called ``stroke()``: unlike p5,
        the untouched default stroke (black, weight 1) does not outline text, so
        ``fill(color); text(...)`` draws the text in exactly that color. Shapes use
        the default stroke as in p5."""
        _native.Canvas.stroke(self, *args)
        self.__dict__["_stroke_set"] = True

    def no_stroke(self) -> None:
        """No stroke: shapes are only filled, and text is not outlined."""
        _native.Canvas.no_stroke(self)
        self.__dict__["_stroke_set"] = True

    def _text_stroke(self) -> bool:
        """Whether text drawn now takes the canvas stroke: only once ``stroke()`` has
        been called (and a stroke with positive weight is active)."""
        return bool(self.__dict__.get("_stroke_set")) and self._has_stroke()

    # -- Randomness ----------------------------------------------------------------

    def random_seed(self, seed: float) -> None:
        """Seeds ``random`` and ``random_gaussian`` (a render seeds them from the
        program seed). The same seed gives the same numbers as p5."""
        self.__dict__["_rng"] = _Lcg(seed)

    def _rand(self) -> "_Lcg":
        r = self.__dict__.get("_rng")
        if r is None:
            r = self.__dict__["_rng"] = _Lcg(0)
        return r

    def random(self, a: Any = None, b: Any = None) -> Any:
        """``random()`` 0..1, ``random(hi)`` 0..hi, ``random(lo, hi)``, or
        ``random(list)`` for one element. The same numbers as p5 for the same
        seed."""
        r = self._rand().next()
        if a is None:
            return r
        if b is None:
            if isinstance(a, (list, tuple, str)) or (hasattr(a, "__len__") and not isinstance(a, (int, float))):
                return a[math.floor(r * len(a))]
            return r * a
        if a > b:
            a, b = b, a
        return r * (b - a) + a

    def random_gaussian(self, mean: float = 0.0, sd: float = 1.0) -> float:
        """A normally distributed random number (p5's polar method, so seeded
        sequences match p5)."""
        g = self._rand()
        if g.spare is not None:
            y1, g.spare = g.spare, None
        else:
            while True:
                x1 = self.random(2) - 1
                x2 = self.random(2) - 1
                w = x1 * x1 + x2 * x2
                if w < 1:
                    break
            w = math.sqrt(-2 * math.log(w) / w)
            y1, g.spare = x1 * w, x2 * w
        return y1 * sd + (mean or 0)

    def shuffle(self, items: Any, modify: bool = False) -> list:
        """A shuffled copy of ``items`` (seeded like ``random``, in p5's order);
        ``modify=True`` shuffles a list in place."""
        out = items if modify and isinstance(items, list) else list(items)
        i = len(out)
        while i > 1:
            k = int(self.random(0, 1) * i)
            i -= 1
            out[i], out[k] = out[k], out[i]
        return out

    # -- Curves ------------------------------------------------------------------

    def bezier_point(self, a: float, b: float, c: float, d: float, t: float) -> float:
        """One coordinate of the cubic Bézier with coordinates ``a, b, c, d`` at
        ``t`` (0..1)."""
        u = 1 - t
        return u * u * u * a + 3 * u * u * t * b + 3 * u * t * t * c + t * t * t * d

    def bezier_tangent(self, a: float, b: float, c: float, d: float, t: float) -> float:
        """One coordinate of the Bézier's tangent (derivative) at ``t``."""
        u = 1 - t
        return 3 * u * u * (b - a) + 6 * u * t * (c - b) + 3 * t * t * (d - c)

    def curve_point(self, a: float, b: float, c: float, d: float, t: float) -> float:
        """One coordinate of the ``curve`` segment from ``b`` to ``c`` (steered by
        ``a`` and ``d``, following ``curve_tightness``) at ``t``."""
        s = self._curve_tightness()
        t2, t3 = t * t, t * t * t
        f1 = (s - 1) / 2 * t3 + (1 - s) * t2 + (s - 1) / 2 * t
        f2 = (s + 3) / 2 * t3 + (-5 - s) / 2 * t2 + 1.0
        f3 = (-3 - s) / 2 * t3 + (s + 2) * t2 + (1 - s) / 2 * t
        f4 = (1 - s) / 2 * t3 + (s - 1) / 2 * t2
        return a * f1 + b * f2 + c * f3 + d * f4

    def curve_tangent(self, a: float, b: float, c: float, d: float, t: float) -> float:
        """One coordinate of the ``curve`` segment's tangent at ``t``."""
        s = self._curve_tightness()
        tt3, t2 = t * t * 3, t * 2
        f1 = (s - 1) / 2 * tt3 + (1 - s) * t2 + (s - 1) / 2
        f2 = (s + 3) / 2 * tt3 + (-5 - s) / 2 * t2
        f3 = (-3 - s) / 2 * tt3 + (s + 2) * t2 + (1 - s) / 2
        f4 = (1 - s) / 2 * tt3 + (s - 1) / 2 * t2
        return a * f1 + b * f2 + c * f3 + d * f4

    # -- Color values --------------------------------------------------------------

    def color(self, *args: Any) -> Color:
        """A color value from p5 arguments in the current color mode: gray,
        ``(gray, alpha)``, ``(a, b, c[, alpha])``, a name or ``#hex``."""
        return Color(*self._color(*args))

    def lerp_color(self, c1: Any, c2: Any, amt: float) -> Color:
        """The color ``amt`` (0..1) of the way from ``c1`` to ``c2``, mixed in the
        current color mode as p5 does: RGB channels in RGB mode, hue, saturation and
        brightness (or lightness) in HSB (HSL) mode."""
        a, b = self._ch(c1), self._ch(c2)
        t = min(1.0, max(0.0, float(amt)))
        space = self._color_mode()[0]
        if space == "rgb":
            return lerp_color(a, b, t)
        conv = _v._hsb if space == "hsb" else _v._hsl
        fa = (*conv(a), a[3] / 255)
        fb = (*conv(b), b[3] / 255)
        h, s_, x, al = (u + (v - u) * t for u, v in zip(fa, fb))
        m = self._color_maxes(space)
        return Color(*self._color(h / 360 * m[0], s_ * m[1], x * m[2], al * m[3]))

    def _ch(self, c: Any) -> Color:
        return c if isinstance(c, Color) else self.color(c)

    def red(self, c: Any) -> float:
        """Red of a color in the RGB range (0..255 unless ``color_mode`` changed it)."""
        return self._ch(c)[0] / 255 * self._color_maxes("rgb")[0]

    def green(self, c: Any) -> float:
        """Green of a color in the RGB range."""
        return self._ch(c)[1] / 255 * self._color_maxes("rgb")[1]

    def blue(self, c: Any) -> float:
        """Blue of a color in the RGB range."""
        return self._ch(c)[2] / 255 * self._color_maxes("rgb")[2]

    def alpha(self, c: Any) -> float:
        """Alpha of a color in the current color mode's alpha range."""
        return self._ch(c)[3] / 255 * self._color_mode()[4]

    def hue(self, c: Any) -> float:
        """Hue in the HSB range in HSB mode, otherwise in the HSL range (0..360 by
        default)."""
        space = "hsb" if self._color_mode()[0] == "hsb" else "hsl"
        return _v._hsb(self._ch(c))[0] / 360 * self._color_maxes(space)[0]

    def saturation(self, c: Any) -> float:
        """HSB saturation in HSB mode, otherwise HSL saturation (0..100 by default)."""
        if self._color_mode()[0] == "hsb":
            return _v._hsb(self._ch(c))[1] * self._color_maxes("hsb")[1]
        return _v._hsl(self._ch(c))[1] * self._color_maxes("hsl")[1]

    def brightness(self, c: Any) -> float:
        """HSB brightness, 0..100 by default."""
        return _v._hsb(self._ch(c))[2] * self._color_maxes("hsb")[2]

    def lightness(self, c: Any) -> float:
        """HSL lightness, 0..100 by default."""
        return _v._hsl(self._ch(c))[2] * self._color_maxes("hsl")[2]

    # -- Angles in the angle mode ----------------------------------------------------

    def _to_rad(self, a: float) -> float:
        return math.radians(a) if self._angle_mode() == "degrees" else a

    def _from_rad(self, a: float) -> float:
        return math.degrees(a) if self._angle_mode() == "degrees" else a

    def sin(self, a: float) -> float:
        """Sine of an angle in the angle mode."""
        return math.sin(self._to_rad(a))

    def cos(self, a: float) -> float:
        """Cosine of an angle in the angle mode."""
        return math.cos(self._to_rad(a))

    def tan(self, a: float) -> float:
        """Tangent of an angle in the angle mode."""
        return math.tan(self._to_rad(a))

    def asin(self, v: float) -> float:
        """Arc sine, in the angle mode."""
        return self._from_rad(math.asin(v))

    def acos(self, v: float) -> float:
        """Arc cosine, in the angle mode."""
        return self._from_rad(math.acos(v))

    def atan(self, v: float) -> float:
        """Arc tangent, in the angle mode."""
        return self._from_rad(math.atan(v))

    def atan2(self, y: float, x: float) -> float:
        """Angle of the vector ``(x, y)``, in the angle mode."""
        return self._from_rad(math.atan2(y, x))

    # -- Clipping ------------------------------------------------------------------

    def clip(self, draw: Any, invert: bool = False) -> None:
        """Clips later drawing to the shapes ``draw()`` makes (outside them with
        ``invert``). Same as ``begin_clip(); draw(); end_clip()``."""
        self.begin_clip(invert)
        try:
            draw()
        finally:
            self.end_clip()

    # -- Images ----------------------------------------------------------------------

    def image(self, img: Any, *args: Any, fit: str | None = None, xalign: str | None = None,
              yalign: str | None = None, linear: bool = True) -> None:
        """Draws an image (a Layer, Canvas, file path, numpy array or Pillow image)
        with p5's argument forms: ``image(img, x, y)`` at its own size,
        ``image(img, x, y, w[, h])`` scaled (a missing or zero size is the image's
        own), ``image(img, dx, dy, dw, dh, sx, sy[, sw, sh])`` from a source
        rectangle in the image's own units (pixels for loaded images), optionally
        followed by ``fit`` (CONTAIN or COVER, keeping the aspect ratio inside the
        box) and its alignment (LEFT, CENTER or RIGHT, then TOP, CENTER or
        BOTTOM). Follows ``image_mode`` and ``tint``. Resampling is filtered in
        linear light; ``linear=False`` interpolates the stored sRGB values, as a
        browser does."""
        nums = list(args)
        words: list[str] = []
        while nums and isinstance(nums[-1], str):
            words.insert(0, nums.pop())
        if len(words) > 3:
            raise TypeError("image() takes at most a fit and two alignments after the numbers")
        fit = words[0] if words else fit
        xalign = words[1] if len(words) > 1 else xalign
        yalign = words[2] if len(words) > 2 else yalign
        self._image(to_layer(img), *nums, fit=fit, xalign=xalign, yalign=yalign, linear=linear)

    def load_image(self, src: Any, density: float = 1.0) -> "Canvas":
        """An image from a file path, numpy array or Pillow image, as a Canvas you
        can draw with ``image()`` and draw on. One image pixel is one document unit
        unless ``density`` says otherwise."""
        return Canvas.wrap(to_layer(src, density))

    @classmethod
    def wrap(cls, layer: Layer) -> "Canvas":
        """A Canvas sharing a Layer's pixels (copied on the first change)."""
        c = Canvas(1, 1)
        c.__dict__.pop("_doc_size", None)
        c._assign(layer)
        c._set_origin(0.0, 0.0)
        return c

    def create_graphics(self, w: float, h: float) -> "Canvas":
        """An offscreen canvas ``w x h`` document units at this canvas's density.
        Draw it with ``image(g, x, y)``."""
        return Canvas(w, h, density=self.density)

    def get(self, x: float | None = None, y: float | None = None, w: float | None = None,
            h: float | None = None) -> Any:
        """``get()``: a copy of the whole canvas. ``get(x, y)``: the Color under that
        point. ``get(x, y, w, h)``: a copy of that region (document units)."""
        if x is None:
            return Canvas.wrap(Layer.copy(self))
        if w is None:
            return Color(*self._get_pixel(x, y))
        d = self.density
        ox, oy = self.extent[0], self.extent[1]
        px = int(math.floor((x - ox) * d))
        py = int(math.floor((y - oy) * d))
        pw = max(1, int(math.ceil(w * d)))
        ph = max(1, int(math.ceil((h if h is not None else w) * d)))
        # Parts of the rectangle past the canvas edge read as transparent, as in p5.
        return Canvas.wrap(self._get_region(px, py, pw, ph))

    def set(self, x: float, y: float, c: Any) -> None:
        """Sets the pixels at ``(x, y)`` (p5 ``set``): a gray level 0..255, a list of
        levels 0..255 (whatever the color mode, as in p5): ``[gray]``,
        ``[gray, alpha]``, ``[r, g, b]`` or ``[r, g, b, a]``, a ``color()`` value or
        color name, or an image placed with its top-left corner there at its own
        size, replacing what is under it."""
        if isinstance(c, Layer):
            self.push()
            try:
                self.reset_matrix()
                self.image_mode("corner")
                self.blend_mode("replace")
                self.no_tint()
                self.image(c, x, y)
            finally:
                self.pop()
            self.__dict__.pop("_pixels", None)
            return
        if isinstance(c, (int, float)) and not isinstance(c, bool):
            c = Color(c, c, c, 255)
        elif isinstance(c, (list, tuple, np.ndarray)) and not isinstance(c, Color):
            v = [float(t) for t in c]
            if len(v) == 1:
                v = [v[0], v[0], v[0]]
            elif len(v) == 2:
                v = [v[0], v[0], v[0], v[1]]
            if len(v) not in (3, 4):
                raise ValueError(f"set() takes a pixel as [gray], [gray, alpha], [r, g, b] or [r, g, b, a] levels "
                                 f"0..255, got {len(v)} values")
            c = Color(*v)
        self._set_pixel(x, y, c)
        self.__dict__.pop("_pixels", None)

    def load_pixels(self) -> np.ndarray:
        """Reads the pixels into ``p.pixels``: a ``uint8`` array of shape
        ``(height_px, width_px, 4)``, straight-alpha RGBA. Change it, then call
        ``update_pixels()``."""
        a = np.clip(self.numpy() * 255.0 + 0.5, 0, 255).astype(np.uint8)
        self.__dict__["_pixels"] = a
        return a

    @property
    def pixels(self) -> np.ndarray:
        """The pixel array (see ``load_pixels``), loaded on first use."""
        a = self.__dict__.get("_pixels")
        return a if a is not None else self.load_pixels()

    @pixels.setter
    def pixels(self, value: np.ndarray) -> None:
        self.__dict__["_pixels"] = np.asarray(value)

    def update_pixels(self, x: float | None = None, y: float | None = None, w: float | None = None,
                      h: float | None = None) -> None:
        """Writes ``p.pixels`` back to the canvas: all of it, or only the rectangle
        ``x, y, w, h`` (document units)."""
        a = self.__dict__.get("_pixels")
        if a is None:
            return
        a = np.asarray(a)
        if x is None:
            self._put_pixels(np.ascontiguousarray(a))
            return
        if y is None or w is None or h is None:
            raise TypeError("update_pixels() takes no arguments or x, y, w, h")
        d = self.density
        ox, oy = self.extent[0], self.extent[1]
        x0 = max(0, int(math.floor((x - ox) * d)))
        y0 = max(0, int(math.floor((y - oy) * d)))
        x1 = min(a.shape[1], int(math.ceil((x + w - ox) * d)))
        y1 = min(a.shape[0], int(math.ceil((y + h - oy) * d)))
        if x0 >= x1 or y0 >= y1:
            return
        cur = self.load_pixels() if a.dtype == np.uint8 else self.numpy()
        cur = np.array(cur, dtype=a.dtype)
        cur[y0:y1, x0:x1] = a[y0:y1, x0:x1]
        self._put_pixels(np.ascontiguousarray(cur))
        self.__dict__["_pixels"] = a

    def copy(self, *args: Any) -> Any:
        """``copy()``: an independent copy. ``copy(sx, sy, sw, sh, dx, dy, dw, dh)``
        copies a region of this canvas onto itself, scaled;
        ``copy(src, sx, sy, sw, sh, dx, dy, dw, dh)`` copies from another image (or
        this canvas). Source rectangles are in the source's own units (pixels for
        loaded images; document units for this canvas); the copy is drawn through the
        transform and blend mode."""
        if not args:
            _track_reach(self, math.inf)  # the copy leaves the program's hands
            return Canvas.wrap(Layer.copy(self))
        if len(args) == 9:
            src, rest = to_layer(args[0]), args[1:]
            own = args[0] is self
        elif len(args) == 8:
            src, rest = Layer.copy(self), args
            own = True
        else:
            raise TypeError("copy() takes no arguments, 8 numbers, or an image and 8 numbers")
        try:
            sx, sy, sw, sh, dx, dy, dw, dh = (float(v) for v in rest)
        except (TypeError, ValueError):
            raise TypeError("copy() positions and sizes must be numbers") from None
        if own:
            # This canvas's own rectangle is in document units from its corner, which
            # sits at its origin (a region of the document starts away from 0, 0).
            _track_reach(self, self._copy_reach(sx, sy, sw, sh, dx, dy, dw, dh))
            sx -= self.extent[0]
            sy -= self.extent[1]
        elif _is_region_cut(args[0]):
            _track_reach(self, math.inf)  # another layer of a region render
        # As p5: drawn through the current transform and blend mode, without tint.
        self.push()
        try:
            self.image_mode("corner")
            self.no_tint()
            self._image(src, dx, dy, dw, dh, sx, sy, sw, sh)
        finally:
            self.pop()
        self.__dict__.pop("_pixels", None)

    def _copy_reach(self, sx: float, sy: float, sw: float, sh: float, dx: float, dy: float, dw: float,
                    dh: float) -> float:
        """How far (document units) ``copy`` carries pixels: the largest distance from a
        destination corner (through the transform) to its source corner, plus the
        resampling filter's reach in the source."""
        dst = [self.to_document(dx + u * dw, dy + v * dh) for u, v in ((0, 0), (1, 0), (0, 1), (1, 1))]
        src = [(sx + u * sw, sy + v * sh) for u, v in ((0, 0), (1, 0), (0, 1), (1, 1))]
        move = max(math.hypot(a[0] - b[0], a[1] - b[1]) for a, b in zip(dst, src))
        out_w = math.hypot(dst[1][0] - dst[0][0], dst[1][1] - dst[0][1])
        out_h = math.hypot(dst[2][0] - dst[0][0], dst[2][1] - dst[0][1])
        shrink = max(1.0, abs(sw) / max(out_w, 1e-9), abs(sh) / max(out_h, 1e-9))
        return move + (3.0 * shrink + 2.0) / self.density

    def resize(self, w: float, h: float) -> None:
        """Resizes the image to ``w x h`` document units (0 keeps the aspect ratio),
        resampling its pixels (Lanczos, in linear light)."""
        _track_reach(self, math.inf)  # resamples the whole surface
        cw, ch = self.extent[2], self.extent[3]
        if w == 0 and h == 0:
            return
        if w == 0:
            w = cw * h / ch
        if h == 0:
            h = ch * w / cw
        d = self.density
        self._resize_pixels(max(1, round(w * d)), max(1, round(h * d)), True)
        self.__dict__["_doc_size"] = (float(w), float(h))
        self.__dict__.pop("_pixels", None)

    def pattern(
        self,
        img: Any,
        scale: float | tuple[float, float] | None = None,
        rotation: float = 0.0,
        offset: tuple[float, float] = (0.0, 0.0),
        repeat: bool = True,
        filter: str = "bilinear",
        tint: Any = None,
    ) -> Pattern:
        """A tiled image fill (a ``Pattern``) for ``fill()``, ``stroke()`` or
        ``background()``, from a Layer, Canvas, file path, numpy array or Pillow
        image. ``scale`` (number or ``(sx, sy)``), ``rotation`` (in the angle mode)
        and ``offset`` transform the tile in user space."""
        if _is_region_cut(img):
            _track_reach(self, math.inf)  # the tile would be the region, not the layer
        return self._pattern(to_layer(img), scale, rotation, offset, repeat, filter, tint)

    def filter(self, kind: str, param: float | None = None, **kwargs: Any) -> "Canvas":
        """Applies a p5 filter to the canvas in place, as p5 does: ``THRESHOLD``
        (level 0..1, default 0.5), ``GRAY`` (p5's 0.30, 0.59, 0.11 weights),
        ``OPAQUE``, ``INVERT``, ``POSTERIZE`` (levels, default 4), ``BLUR`` (radius,
        default 1), ``ERODE`` or ``DILATE`` (each pixel becomes the darkest or brightest
        of itself and its four neighbors, as a whole pixel; a parameter repeats it).
        The named ops (``blur``, ``black_and_white``, ``erode``, ``dilate``) offer more
        control."""
        k = str(kind).lower().strip()
        if k == "threshold":
            self.threshold(level=0.5 if param is None else float(param), **kwargs)
        elif k in ("gray", "grey"):
            self.channel_mixer(red=_P5_GRAY, monochrome=True, linear=False, **kwargs)
        elif k == "opaque":
            self._opaque_filter()
        elif k == "invert":
            self.invert(**kwargs)
        elif k == "posterize":
            self.posterize(levels=4 if param is None else max(2, int(round(param))), **kwargs)
        elif k == "blur":
            self.blur(radius=1.0 if param is None else float(param), **kwargs)
        elif k in ("erode", "dilate"):
            if kwargs:
                raise TypeError(f"filter({k.upper()}) takes no options; use {k}() for more control")
            passes = 1 if param is None else max(1, int(round(float(param))))
            self._p5_morphology(brighter=k == "dilate", passes=passes)
        else:
            raise ValueError(
                f"filter() takes THRESHOLD, GRAY, OPAQUE, INVERT, POSTERIZE, BLUR, ERODE or DILATE, got '{kind}'"
            )
        self.__dict__.pop("_pixels", None)
        return self

    def _p5_morphology(self, brighter: bool, passes: int) -> None:
        """p5's ERODE and DILATE: each pixel takes the whole color of whichever of
        itself and its four neighbors is darkest (or brightest) by p5's brightness,
        compared strictly in the order left, right, up, down. Past the edge a pixel
        has no neighbor."""
        _track_reach(self, passes / self.density)
        a = np.array(self.numpy(), dtype=np.float32)
        if a.size == 0:
            return
        for _ in range(passes):
            lum = a[..., :3] @ np.asarray(_P5_GRAY, np.float32)
            out, best = a.copy(), lum.copy()
            for nb in (_shift(a, 0, -1), _shift(a, 0, 1), _shift(a, -1, 0), _shift(a, 1, 0)):
                nl = nb[..., :3] @ np.asarray(_P5_GRAY, np.float32)
                take = nl > best if brighter else nl < best
                out[take] = nb[take]
                best = np.where(take, nl, best)
            a = out
        self._put_pixels(np.ascontiguousarray(a))

    def mask(self, mask: Any) -> None:
        """Multiplies the alpha by a mask: a Field (0..1) or another layer's alpha,
        stretched to this canvas."""
        if isinstance(mask, Layer) and _is_region_cut(self) and tuple(mask.extent) != tuple(self.extent):
            # A picture is stretched over this surface, which in a region render is
            # only part of the document.
            _track_reach(self, math.inf)
        return super().mask(mask)


# p5's GRAY and ERODE/DILATE brightness weights (77, 151, 28 out of 256).
_P5_GRAY = (77 / 256, 151 / 256, 28 / 256)


def _shift(a: np.ndarray, dy: int, dx: int) -> np.ndarray:
    """Each pixel's neighbor ``(dx, dy)`` away; at the edge, the pixel itself."""
    h, w = a.shape[:2]
    ys = np.clip(np.arange(h) + dy, 0, h - 1)
    xs = np.clip(np.arange(w) + dx, 0, w - 1)
    return a[ys][:, xs]


def _is_region_cut(obj: Any) -> bool:
    """Whether ``obj`` is a surface of a region render (part of the document only)."""
    return isinstance(obj, Canvas) and getattr(obj, "_document", None) is not None


def _track_reach(surface: Any, reach: float) -> None:
    """Adds how far (document units) a canvas verb on a region render's surface reads
    around each pixel, so the region gets enough margin (infinite: the whole
    document is rendered and cropped). Does nothing outside region renders."""
    if not _is_region_cut(surface):
        return
    from . import _ops

    track = _ops.ENV.get().get("_track")
    if track is not None:
        track.append(float(reach))


_UNSET = object()


def _is_rich_source(v: Any) -> bool:
    return isinstance(v, (Gradient, Pattern, Layer))


def _after_install() -> None:
    """Wraps text verbs installed on ``Canvas`` so gradients, patterns, blend modes,
    erasing and clipping work on text just as they do on vector shapes."""
    from .families import text as _text

    # The text constants are canvas attributes too (``p.LEFT``), as in p5.
    for name in ("LEFT", "RIGHT", "TOP", "BOTTOM", "BASELINE", "JUSTIFY", "NORMAL", "ITALIC", "BOLD", "BOLDITALIC",
                 "WORD", "CHAR"):
        if hasattr(_text, name) and not hasattr(Canvas, name):
            setattr(Canvas, name, getattr(_text, name))

    orig_text = getattr(Canvas, "text", None)
    orig_on_path = getattr(Canvas, "text_on_path", None)
    orig_on_circle = getattr(Canvas, "text_on_circle", None)
    if orig_text is None:
        return

    def _base_kw(canvas: Canvas, options: dict, one_line: bool) -> tuple[dict, dict]:
        kw = _text._state(canvas).kwargs()
        kw.update({k: _text._unwrap(v) for k, v in options.items() if k not in ("fill", "stroke")})
        if one_line:
            # The same settings the flat-color text verbs keep for text on a path or
            # circle: everything but box layout (leading spaces extra lines).
            for k in ("align", "valign", "wrap", "hyphenate"):
                if k not in options:
                    kw.pop(k, None)
        paint = canvas._paint_state()
        for k in ("stroke_weight", "stroke_join", "transform"):
            if k in paint:
                kw.setdefault(k, paint[k])
        return kw, paint

    def _needs_rich(canvas: Canvas, options: dict) -> bool:
        fill_opt = options.get("fill", _UNSET)
        stroke_opt = options.get("stroke", _UNSET)
        if _is_rich_source(fill_opt) or _is_rich_source(stroke_opt):
            return True
        if fill_opt is _UNSET and canvas._has_rich_paint(False):
            return True
        if stroke_opt is _UNSET and canvas._has_rich_paint(True) and canvas._text_stroke():
            return True
        return False

    def _paint_passes(canvas: Canvas, options: dict, paint: dict, kw: dict, render_fn: Any) -> Canvas:
        fill_opt = options.get("fill", _UNSET)
        stroke_opt = options.get("stroke", _UNSET)
        if fill_opt is _UNSET:
            do_fill, fill_src = canvas._has_fill(), None
        elif fill_opt is None:
            do_fill, fill_src = False, None
        else:
            do_fill, fill_src = True, fill_opt

        sw = kw.get("stroke_weight", paint.get("stroke_weight", 1.0))
        if stroke_opt is _UNSET:
            do_stroke, stroke_src = canvas._text_stroke() and sw > 0, None
        elif stroke_opt is None:
            do_stroke, stroke_src = False, None
        else:
            do_stroke, stroke_src = sw > 0, stroke_opt

        def run_fill() -> None:
            if not do_fill:
                return
            m = canvas._blank_mask_layer()
            render_fn(m, fill=(255, 255, 255, 255), stroke=None)
            canvas._paint_mask(m, stroke=False, source=fill_src)

        def run_stroke() -> None:
            if not do_stroke:
                return
            m = canvas._blank_mask_layer()
            render_fn(m, fill=None, stroke=(255, 255, 255, 255))
            canvas._paint_mask(m, stroke=True, source=stroke_src)

        if kw.get("stroke_behind"):
            run_stroke()
            run_fill()
        else:
            run_fill()
            run_stroke()
        canvas.__dict__.pop("_pixels", None)
        return canvas

    def _note(canvas: Canvas, s: str, options: dict, one_line: bool, draw_mask: Any, box_args: tuple | None) -> None:
        """Inside a render that measures facts, records a text run for the facts
        (its ink, color and contrast) and warns about characters no font has."""
        from . import _facts_text

        runs = _facts_text.runs_of(canvas)
        if runs is None:
            return
        kw, _paint = _base_kw(canvas, options, one_line)
        _facts_text.note(canvas, runs, s, kw, options, draw_mask, box_args)

    def text(
        self: Canvas,
        text_val: Any,
        x: float = 0.0,
        y: float = 0.0,
        width: float | None = None,
        height: float | None = None,
        **options: Any,
    ):
        s = str(text_val)
        if self._recording_clip():
            layout_opts = {
                k: v for k, v in options.items()
                if k not in ("fill", "stroke", "stroke_weight", "stroke_join", "stroke_behind", "mask", "amount")
            }
            paths = self.text_paths(s, x, y, width, height, **layout_opts)
            clip_p = Path()
            any_pts = False
            for g in paths["glyphs"]:
                for c in g["contours"]:
                    if len(c) >= 3:
                        clip_p.move_to(float(c[0][0]), float(c[0][1]))
                        for pt in c[1:]:
                            clip_p.line_to(float(pt[0]), float(pt[1]))
                        clip_p.close()
                        any_pts = True
            if any_pts:
                self.draw_path(clip_p)
            return self
        if not _needs_rich(self, options):
            out = orig_text(self, text_val, x, y, width, height, **options)
        else:
            kw, paint = _base_kw(self, options, one_line=False)
            out = _paint_passes(
                self,
                options,
                paint,
                kw,
                lambda m, **p: Layer.text(m, s, x, y, width, height, **kw, **p),
            )
        _note(self, s, options, False, lambda m, kw, **p: Layer.text(m, s, x, y, width, height, **kw, **p),
              (x, y, width, height))
        return out

    text.__doc__ = orig_text.__doc__
    text.__name__ = "text"
    text.__qualname__ = "Canvas.text"
    Canvas.text = text

    if orig_on_path is not None:

        def text_on_path(self: Canvas, text_val: Any, path: Any, **options: Any):
            s = str(text_val)
            if not _needs_rich(self, options):
                out = orig_on_path(self, text_val, path, **options)
            else:
                kw, paint = _base_kw(self, options, one_line=True)
                if "align" not in options:
                    kw["align"] = "start"
                out = _paint_passes(
                    self,
                    options,
                    paint,
                    kw,
                    lambda m, **p: Layer.text_on_path(m, s, path, **kw, **p),
                )

            def mask(m: Any, kw: dict, **p: Any) -> Any:
                if "align" not in options:
                    kw["align"] = "start"
                return Layer.text_on_path(m, s, path, **kw, **p)

            _note(self, s, options, True, mask, None)
            return out

        text_on_path.__doc__ = orig_on_path.__doc__
        text_on_path.__name__ = "text_on_path"
        text_on_path.__qualname__ = "Canvas.text_on_path"
        Canvas.text_on_path = text_on_path
        Canvas.textOnPath = text_on_path

    if orig_on_circle is not None:

        def text_on_circle(self: Canvas, text_val: Any, center: Any, radius: float, **options: Any):
            s = str(text_val)
            if not _needs_rich(self, options):
                out = orig_on_circle(self, text_val, center, radius, **options)
            else:
                kw, paint = _base_kw(self, options, one_line=True)
                out = _paint_passes(
                    self,
                    options,
                    paint,
                    kw,
                    lambda m, **p: Layer.text_on_circle(m, s, center, radius, **kw, **p),
                )
            _note(self, s, options, True, lambda m, kw, **p: Layer.text_on_circle(m, s, center, radius, **kw, **p),
                  None)
            return out

        text_on_circle.__doc__ = orig_on_circle.__doc__
        text_on_circle.__name__ = "text_on_circle"
        text_on_circle.__qualname__ = "Canvas.text_on_circle"
        Canvas.text_on_circle = text_on_circle
        Canvas.textOnCircle = text_on_circle


def _install() -> None:
    for name in CONSTANTS:
        setattr(Canvas, name, getattr(_v, name))
    for name, fn in _v.MATH.items():
        if not hasattr(Canvas, name) or name in ("map", "min", "max", "abs", "round", "pow"):
            setattr(Canvas, name, staticmethod(fn))
    for name in dir(Canvas):
        if name.startswith("_") or "_" not in name or name.isupper():
            continue
        alias = _camel(name)
        if alias != name and alias not in Canvas.__dict__:
            setattr(Canvas, alias, getattr(Canvas, name) if not isinstance(Canvas.__dict__.get(name), property)
                    else Canvas.__dict__[name])
    for cls in (Path, Pattern):
        for name in dir(cls):
            if name.startswith("_") or "_" not in name:
                continue
            alias = _camel(name)
            if not hasattr(cls, alias):
                try:
                    setattr(cls, alias, getattr(cls, name))
                except (AttributeError, TypeError):
                    pass


_install()
