"""Hand-written parts of the ``strokes`` family.

Accepts ``dd.Path`` objects (and lists containing them) everywhere a stroke op
accepts a polyline or shape by forwarding their SVG path data to the Rust engine,
which flattens curves adaptively for the target layer's density.
"""

from __future__ import annotations

from typing import Any

from .. import _native
from .._ops import camel, renamed_error

_Layer = _native.Layer
_Path = _native.Path

_POINT_OPS = (
    "pen",
    "brush",
    "pencil",
    "charcoal",
    "pastel",
    "crayon",
    "marker",
    "highlighter",
    "airbrush",
    "watercolor",
    "smudge",
    "erase",
)
_SHAPE_LAYER_OPS = ("wash", "hatch")
_SHAPE_FUNC_OPS = ("hatch_lines",)


def _normalize_geom(val: Any) -> Any:
    """Converts ``dd.Path`` (or sequences containing ``dd.Path``) to SVG path strings."""
    if isinstance(val, _Path):
        return val.svg()
    if isinstance(val, (list, tuple)) and any(isinstance(x, _Path) for x in val):
        return [x.svg() if isinstance(x, _Path) else x for x in val]
    return val


def _grown_to_pressure(val: Any, kwargs: dict, tip_given: bool = False) -> Any:
    """Grown lines (``GrownLines``: x, y and width per point) as stroke input: the
    width column becomes pressure, and the widest width becomes ``tip_width`` unless
    the call sets one. Other input passes through."""
    from .growth import GrownLines, as_pressure

    if not isinstance(val, GrownLines):
        return val
    pts, widest = as_pressure(val)
    if not tip_given and "tip_width" not in kwargs and "tipWidth" not in kwargs:
        kwargs["tip_width"] = widest
    return pts


def _wrap_method(op, param: str):
    names = list(op.__signature__.parameters)[1:]
    tip_at = names.index("tip_width") if "tip_width" in names else len(names)

    def wrapped(self, *args, **kwargs):
        if args:
            args = (_grown_to_pressure(_normalize_geom(args[0]), kwargs, len(args) > tip_at),) + args[1:]
        elif param in kwargs:
            kwargs[param] = _grown_to_pressure(_normalize_geom(kwargs[param]), kwargs)
        return op(self, *args, **kwargs)

    wrapped.__signature__ = op.__signature__
    wrapped.__doc__ = op.__doc__
    wrapped.__name__ = op.__name__
    wrapped.__qualname__ = op.__qualname__
    return wrapped


def _wrap_func(op, param: str):
    def wrapped(*args, **kwargs):
        if args:
            args = (_normalize_geom(args[0]),) + args[1:]
        elif param in kwargs:
            kwargs[param] = _normalize_geom(kwargs[param])
        return op(*args, **kwargs)

    wrapped.__signature__ = op.__signature__
    wrapped.__doc__ = op.__doc__
    wrapped.__name__ = op.__name__
    wrapped.__qualname__ = op.__qualname__
    return wrapped


#: Stroke width of each medium for handwriting, as a fraction of the text size, and
#: the options that make it read as written rather than traced.
_HANDS = {
    "pen": (0.055, {"nib": "pointed", "flex": 0.45, "profile": "script"}),
    "fineliner": (0.04, {"nib": "fine"}),
    "brush": (0.13, {"pressure": "direction", "profile": "script"}),
    "brush_pen": (0.09, {"nib": "brush", "profile": "script"}),
    "marker": (0.09, {}),
    "watercolor": (0.12, {"profile": "script"}),
    "pencil": (0.045, {}),
    "crayon": (0.08, {}),
    "chalk": (0.09, {}),
}
_HAND_OPS = {"fineliner": "pen", "brush_pen": "pen", "chalk": "pastel"}

#: Capital height of the single-stroke letters for a text size (``font_size`` is
#: measured like ``text_size``, the em).
_CAP = 0.7


def handwrite(self, text: str, x: float = 0.0, y: float = 0.0, font_size: float | None = None, medium: str = "pen",
              style: str = "script", color: Any = None, align: str = "left", **options: Any):
    """Writes ``text`` by hand: single-stroke letters (``vector_text``) drawn with a
    real medium, ``'pen'`` (pointed dip pen), ``'fineliner'``, ``'brush'``,
    ``'brush_pen'``, ``'marker'``, ``'watercolor'``, ``'pencil'``, ``'crayon'`` or
    ``'chalk'``. ``(x, y)`` is the first baseline's left end (center or right end
    with ``align``); ``font_size`` is measured like ``text_size`` (default the canvas's
    text size); ``style`` is ``'script'`` (joined handwriting) or ``'block'``
    (printed capitals). ``color`` defaults to the canvas fill; ``tip_width`` sets the
    stroke width (default in proportion to the font size). Other keywords go to the
    medium's op, such as ``paper="cotton_rag"``. Follows the canvas transform. Characters the letters
    lack are swapped for the nearest (an accented letter for the plain one) or drawn
    as a question mark, and listed in the render's warnings.

    Example: ``p.handwrite("Dear Ada,", 60, 140, font_size=28, medium="pen")``."""
    import doodla as dd

    from .text import _state as _text_state

    for old, new in (("size", "font_size"), ("width", "tip_width")):
        if old in options:
            raise renamed_error("handwrite", old, new)
    key = str(medium).lower().replace("-", "_").replace(" ", "_")
    if key not in _HANDS:
        raise ValueError(f"handwrite: medium must be one of {', '.join(_HANDS)}, got {medium!r}")
    size = float(_text_state(self).size if font_size is None else font_size)
    width, defaults = _HANDS[key]
    letters = dd.vector_text(str(text), x, y, font_size=size * _CAP, style=style, align=align)
    kw = dict(defaults)
    kw["tip_width"] = options.pop("tip_width", width * size)
    if color is None:
        fill = self._paint_state().get("fill") if hasattr(self, "_paint_state") else None
        color = fill if fill is not None else "#1d1d24"
    kw["color"] = color
    kw.update(options)
    getattr(self, _HAND_OPS.get(key, key))(letters, **kw)
    return self


def _install(ns: dict) -> None:
    canvas = ns.get("Canvas")
    if canvas is not None:
        canvas.handwrite = handwrite
    for name in _POINT_OPS:
        for alias in {name, camel(name)}:
            setattr(_Layer, alias, _wrap_method(getattr(_Layer, alias), "points"))
    for name in _SHAPE_LAYER_OPS:
        for alias in {name, camel(name)}:
            setattr(_Layer, alias, _wrap_method(getattr(_Layer, alias), "shape"))
    for name in _SHAPE_FUNC_OPS:
        for alias in {name, camel(name)}:
            ns[alias] = _wrap_func(ns[alias], "shape")
