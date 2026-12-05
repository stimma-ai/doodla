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


class Canvas(_native.Canvas):
    """A drawing surface ``width x height`` document units at ``density`` pixels per
    unit, with the p5 drawing API: ``Canvas(w, h, density=1, background=None)``.

    ``p.width`` and ``p.height`` are in document units, as in p5. Every name also
    works in ``camelCase``; the p5 constants are attributes (``p.CENTER``)."""

    # -- Size --------------------------------------------------------------------

    @property
    def width(self) -> float:
        """Width in document units."""
        return self.extent[2]

    @property
    def height(self) -> float:
        """Height in document units."""
        return self.extent[3]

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

        self.__dict__.setdefault("_text_stack", []).append(_text.push_text_state(self))

    def pop(self) -> None:
        """Restores what the matching ``push()`` saved."""
        _native.Canvas.pop(self)
        stack = self.__dict__.get("_text_stack")
        if stack:
            from .families import text as _text

            _text.pop_text_state(self, stack.pop())

    # -- Randomness ----------------------------------------------------------------

    def _rand(self) -> _random.Random:
        r = self.__dict__.get("_rng")
        if r is None:
            r = self.__dict__["_rng"] = _random.Random(0)
        return r

    def random_seed(self, seed: int) -> None:
        """Seeds ``random`` and ``random_gaussian`` (a render seeds them from the
        program seed)."""
        self.__dict__["_rng"] = _random.Random(int(seed))

    def random(self, a: Any = None, b: Any = None) -> Any:
        """``random()`` 0..1, ``random(hi)`` 0..hi, ``random(lo, hi)``, or
        ``random(list)`` for one element."""
        r = self._rand()
        if a is None:
            return r.random()
        if b is None:
            if isinstance(a, (list, tuple, str)) or (hasattr(a, "__len__") and not isinstance(a, (int, float))):
                return a[r.randrange(len(a))]
            return r.random() * a
        return a + r.random() * (b - a)

    def random_gaussian(self, mean: float = 0.0, sd: float = 1.0) -> float:
        """A normally distributed random number."""
        return self._rand().gauss(mean, sd)

    def shuffle(self, items: list) -> list:
        """A shuffled copy of ``items`` (seeded like ``random``)."""
        out = list(items)
        self._rand().shuffle(out)
        return out

    # -- Color values --------------------------------------------------------------

    def color(self, *args: Any) -> Color:
        """A color value from p5 arguments in the current color mode: gray,
        ``(gray, alpha)``, ``(a, b, c[, alpha])``, a name or ``#hex``."""
        return Color(*self._color(*args))

    def lerp_color(self, c1: Any, c2: Any, amt: float) -> Color:
        """The color ``amt`` (0..1) of the way from ``c1`` to ``c2`` (sRGB, as p5)."""
        return lerp_color(self.color(c1), self.color(c2), amt)

    def _ch(self, c: Any) -> Color:
        return c if isinstance(c, Color) else self.color(c)

    def _scale(self, i: int) -> float:
        return self._color_mode()[1 + i]

    def red(self, c: Any) -> float:
        """Red of a color, 0..255."""
        return self._ch(c)[0]

    def green(self, c: Any) -> float:
        """Green of a color, 0..255."""
        return self._ch(c)[1]

    def blue(self, c: Any) -> float:
        """Blue of a color, 0..255."""
        return self._ch(c)[2]

    def alpha(self, c: Any) -> float:
        """Alpha of a color in the color mode's alpha range."""
        return self._ch(c)[3] / 255 * self._scale(3)

    def hue(self, c: Any) -> float:
        """Hue in degrees (0..360) in HSB/HSL modes, scaled to the mode's maximum."""
        h = _v._hsb(self._ch(c))[0]
        mode = self._color_mode()
        return h if mode[0] == "rgb" else h / 360 * mode[1]

    def saturation(self, c: Any) -> float:
        """HSB saturation (HSL saturation in HSL mode), 0..100 by default."""
        mode = self._color_mode()
        s = _v._hsl(self._ch(c))[1] if mode[0] == "hsl" else _v._hsb(self._ch(c))[1]
        return s * (mode[2] if mode[0] != "rgb" else 100)

    def brightness(self, c: Any) -> float:
        """HSB brightness, 0..100 by default."""
        mode = self._color_mode()
        return _v._hsb(self._ch(c))[2] * (mode[3] if mode[0] != "rgb" else 100)

    def lightness(self, c: Any) -> float:
        """HSL lightness, 0..100 by default."""
        mode = self._color_mode()
        return _v._hsl(self._ch(c))[2] * (mode[3] if mode[0] != "rgb" else 100)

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

    def image(self, img: Any, *args: float, fit: str | None = None) -> None:
        """Draws an image (a Layer, Canvas, file path, numpy array or Pillow image):
        ``image(img, x, y)`` at its own size, ``image(img, x, y, w, h)`` scaled,
        ``image(img, dx, dy, dw, dh, sx, sy, sw, sh)`` from a source rectangle in
        image pixels. Follows ``image_mode`` and ``tint``. ``fit`` CONTAIN or COVER
        keeps the aspect ratio inside the box."""
        self._image(to_layer(img), *args, fit=fit)

    def load_image(self, src: Any, density: float = 1.0) -> "Canvas":
        """An image from a file path, numpy array or Pillow image, as a Canvas you
        can draw with ``image()`` and draw on. One image pixel is one document unit
        unless ``density`` says otherwise."""
        return Canvas.wrap(to_layer(src, density))

    @classmethod
    def wrap(cls, layer: Layer) -> "Canvas":
        """A Canvas sharing a Layer's pixels (copied on the first change)."""
        c = Canvas(1, 1)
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
        return Canvas.wrap(_native.crop(self, max(px, 0), max(py, 0), pw, ph))

    def set(self, x: float, y: float, c: Any) -> None:
        """Sets the pixels at ``(x, y)`` to a color, or draws an image there at its own
        size, unblended (p5 ``set``)."""
        if isinstance(c, Layer):
            self.push()
            self.reset_matrix()
            self.blend_mode("replace")
            self.no_tint()
            self.image(c, x, y)
            self.pop()
            return
        args = tuple(c) if isinstance(c, (list, tuple)) and not isinstance(c, Color) else (c,)
        self._set_pixel(x, y, *args)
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

    def update_pixels(self) -> None:
        """Writes ``p.pixels`` back to the canvas."""
        a = self.__dict__.get("_pixels")
        if a is not None:
            self._put_pixels(np.ascontiguousarray(a))

    def copy(self, *args: Any) -> Any:
        """``copy()``: an independent copy. ``copy(sx, sy, sw, sh, dx, dy, dw, dh)``
        copies a region of this canvas onto itself, scaled;
        ``copy(src, sx, sy, sw, sh, dx, dy, dw, dh)`` copies from another image.
        Source rectangles are in the source's pixels, destinations in document
        units."""
        if not args:
            return Canvas.wrap(Layer.copy(self))
        if len(args) == 9:
            src, rest = to_layer(args[0]), args[1:]
        elif len(args) == 8:
            src, rest = Layer.copy(self), args
        else:
            raise TypeError("copy() takes no arguments, 8 numbers, or an image and 8 numbers")
        sx, sy, sw, sh, dx, dy, dw, dh = rest
        self.push()
        self.reset_matrix()
        self.image_mode("corner")
        self.blend_mode("replace")
        self.no_tint()
        self._image(src, dx, dy, dw, dh, sx, sy, sw, sh)
        self.pop()

    def resize(self, w: float, h: float) -> None:
        """Resizes the image to ``w x h`` document units (0 keeps the aspect ratio),
        resampling its pixels (Lanczos, in linear light)."""
        cw, ch = self.extent[2], self.extent[3]
        if w == 0 and h == 0:
            return
        if w == 0:
            w = cw * h / ch
        if h == 0:
            h = ch * w / cw
        d = self.density
        self._resize_pixels(max(1, round(w * d)), max(1, round(h * d)), True)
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
        return self._pattern(to_layer(img), scale, rotation, offset, repeat, filter, tint)

    def filter(self, kind: str, param: float | None = None, **kwargs: Any) -> "Canvas":
        """Applies a p5 filter to the canvas in place: ``THRESHOLD``, ``GRAY``,
        ``OPAQUE``, ``INVERT``, ``POSTERIZE``, ``BLUR``, ``ERODE`` or ``DILATE``
        (with an optional parameter such as blur radius, threshold level 0..1, or
        posterize levels)."""
        k = str(kind).lower().strip()
        if k == "threshold":
            self.threshold(level=0.5 if param is None else float(param), **kwargs)
        elif k in ("gray", "grey"):
            self.black_and_white(**kwargs)
        elif k == "opaque":
            self._opaque_filter()
        elif k == "invert":
            self.invert(**kwargs)
        elif k == "posterize":
            self.posterize(levels=4 if param is None else max(2, int(round(param))), **kwargs)
        elif k == "blur":
            if param is None:
                self.blur(**kwargs)
            else:
                self.blur(radius=float(param), **kwargs)
        elif k == "erode":
            self.erode(radius=1.0 if param is None else float(param), **kwargs)
        elif k == "dilate":
            self.dilate(radius=1.0 if param is None else float(param), **kwargs)
        else:
            raise ValueError(
                f"filter() takes THRESHOLD, GRAY, OPAQUE, INVERT, POSTERIZE, BLUR, ERODE or DILATE, got '{kind}'"
            )
        self.__dict__.pop("_pixels", None)
        return self


_UNSET = object()


def _is_rich_source(v: Any) -> bool:
    return isinstance(v, (Gradient, Pattern, Layer))


def _after_install() -> None:
    """Wraps text verbs installed on ``Canvas`` so gradients, patterns, blend modes,
    erasing and clipping work on text just as they do on vector shapes."""
    from .families import text as _text

    orig_text = getattr(Canvas, "text", None)
    orig_on_path = getattr(Canvas, "text_on_path", None)
    orig_on_circle = getattr(Canvas, "text_on_circle", None)
    if orig_text is None:
        return

    def _base_kw(canvas: Canvas, options: dict, one_line: bool) -> tuple[dict, dict]:
        kw = _text._state(canvas).kwargs()
        kw.update({k: _text._unwrap(v) for k, v in options.items() if k not in ("fill", "stroke")})
        if one_line:
            for k in ("align", "valign", "wrap", "leading", "hyphenate"):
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
        if stroke_opt is _UNSET and canvas._has_rich_paint(True):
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
            do_stroke, stroke_src = canvas._has_stroke() and sw > 0, None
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

    def text(
        self: Canvas,
        text_val: Any,
        x: float = 0.0,
        y: float = 0.0,
        width: float | None = None,
        height: float | None = None,
        **options: Any,
    ):
        if not _needs_rich(self, options):
            return orig_text(self, text_val, x, y, width, height, **options)
        kw, paint = _base_kw(self, options, one_line=False)
        s = str(text_val)
        return _paint_passes(
            self,
            options,
            paint,
            kw,
            lambda m, **p: Layer.text(m, s, x, y, width, height, **kw, **p),
        )

    text.__doc__ = orig_text.__doc__
    text.__name__ = "text"
    text.__qualname__ = "Canvas.text"
    Canvas.text = text

    if orig_on_path is not None:

        def text_on_path(self: Canvas, text_val: Any, path: Any, **options: Any):
            if not _needs_rich(self, options):
                return orig_on_path(self, text_val, path, **options)
            kw, paint = _base_kw(self, options, one_line=True)
            if "align" not in options:
                kw["align"] = "start"
            s = str(text_val)
            return _paint_passes(
                self,
                options,
                paint,
                kw,
                lambda m, **p: Layer.text_on_path(m, s, path, **kw, **p),
            )

        text_on_path.__doc__ = orig_on_path.__doc__
        text_on_path.__name__ = "text_on_path"
        text_on_path.__qualname__ = "Canvas.text_on_path"
        Canvas.text_on_path = text_on_path
        Canvas.textOnPath = text_on_path

    if orig_on_circle is not None:

        def text_on_circle(self: Canvas, text_val: Any, cx: float, cy: float, radius: float, **options: Any):
            if not _needs_rich(self, options):
                return orig_on_circle(self, text_val, cx, cy, radius, **options)
            kw, paint = _base_kw(self, options, one_line=True)
            s = str(text_val)
            return _paint_passes(
                self,
                options,
                paint,
                kw,
                lambda m, **p: Layer.text_on_circle(m, s, cx, cy, radius, **kw, **p),
            )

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
