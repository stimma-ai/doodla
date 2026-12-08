"""Carries a canvas's current transform into the ops called on it.

``translate``, ``rotate``, ``scale``, ``apply_matrix`` and ``push``/``pop`` move
everything drawn through a canvas, as in p5: shapes, text, and every op called on
the canvas whose schema marks placement parameters (see ``Geo`` in the op
registry). For such an op, points, paths and shapes are mapped through the matrix,
``x``/``y`` and ``center`` positions and ``rect`` corners move, orientation angles turn, and its lengths are multiplied
by the transform's scale. Ops with no placement parameters (blur, paper, tone
filters and other whole-layer filters) are not affected by the transform.

The roles come from the op schema, so every family gets this from one place.
"""

from __future__ import annotations

import math
import re
from typing import Any

import numpy as np

from . import _native

_IDENTITY = (1.0, 0.0, 0.0, 1.0, 0.0, 0.0)
_SVG = re.compile(r"^\s*[Mm]\s*[-+.\d]")
# Keys of a dict that hold coordinates (letter outlines from ``text_paths``).
_COORD_KEYS = ("glyphs", "contours", "points", "lines", "paths")


class Roles:
    """Which parameters of one op are placement, position, angle and length."""

    __slots__ = ("points", "x", "y", "positions", "rects", "angles", "lengths", "defaults")

    def __init__(self, spec: dict) -> None:
        self.points: list[str] = []
        self.x = self.y = None
        self.positions: list[str] = []
        self.rects: list[str] = []
        self.angles: list[str] = []
        self.lengths: list[str] = []
        self.defaults: dict[str, Any] = {}
        for p in spec["params"]:
            geo, kind, name = p.get("geo"), p["kind"], p["name"]
            self.defaults[name] = p["default"]
            if geo == "points":
                self.points.append(name)
            elif geo == "x":
                self.x = name
            elif geo == "y":
                self.y = name
            elif geo == "point":
                self.positions.append(name)
            elif geo == "rect":
                self.rects.append(name)
            elif geo == "angle":
                self.angles.append(name)
            elif kind == "length" and geo != "fixed":
                self.lengths.append(name)

    @property
    def placed(self) -> bool:
        return (bool(self.points) or bool(self.positions) or bool(self.rects)
                or (self.x is not None and self.y is not None))


def roles(spec: dict) -> Roles | None:
    """The transform roles of an op, or None when the transform does not apply to it."""
    if "transform" in {p["name"] for p in spec["params"]}:
        return None  # the op takes the matrix itself (text)
    r = Roles(spec)
    return r if r.placed else None


def matrix_of(surface: Any) -> tuple | None:
    """The surface's current transform ``(a, b, c, d, e, f)``, or None when it has no
    transform state or the transform is the identity."""
    get = getattr(surface, "get_matrix", None)
    if get is None:
        return None
    m = tuple(float(v) for v in get())
    if m == _IDENTITY:
        return None
    return m


def scale_of(m: tuple) -> float:
    """The transform's length scale: the square root of the area it scales by."""
    a, b, c, d = m[:4]
    return math.sqrt(abs(a * d - b * c))


def point(m: tuple, x: float, y: float) -> tuple[float, float]:
    a, b, c, d, e, f = m
    return a * x + c * y + e, b * x + d * y + f


def turn(m: tuple, angle: float) -> float:
    """The direction ``angle`` (radians) points in after the transform."""
    a, b, c, d = m[:4]
    ux, uy = math.cos(angle), math.sin(angle)
    return math.atan2(b * ux + d * uy, a * ux + c * uy)


def _rows(arr: np.ndarray, m: tuple) -> np.ndarray:
    """``arr`` with the first two columns of its last axis mapped as (x, y)."""
    out = np.array(arr, dtype=np.float64 if arr.dtype == np.float64 else np.float32, copy=True)
    x = out[..., 0].astype(np.float64)
    y = out[..., 1].astype(np.float64)
    a, b, c, d, e, f = m
    out[..., 0] = a * x + c * y + e
    out[..., 1] = b * x + d * y + f
    return out


def _is_number(v: Any) -> bool:
    return isinstance(v, (int, float, np.integer, np.floating)) and not isinstance(v, bool)


def _layer_through(layer: Any, m: tuple, target: Any) -> Any:
    """A shape given as a picture (a Layer or canvas), drawn through ``m`` onto a
    transparent layer on ``target``'s grid, as ``image()`` would draw it."""
    from .canvas import Canvas

    ex = target.extent
    out = Canvas(ex[2], ex[3], density=target.density)
    if (ex[0], ex[1]) != (0.0, 0.0):
        _native.set_origin(out, ex[0], ex[1])
    out.apply_matrix(*m)
    lx, ly, lw, lh = layer.extent
    out.image(layer, lx, ly, lw, lh)
    return _native.Layer.copy(out)


def geometry(value: Any, m: tuple, target: Any = None) -> Any:
    """``value`` (points, polylines, paths, shapes, letter outlines, or lists of
    them) with every coordinate mapped through ``m``. A Layer used as a shape is
    redrawn through ``m`` onto ``target``'s grid when ``target`` is given. Fields and
    anything without coordinates come back unchanged."""
    if isinstance(value, _native.Layer):
        return _layer_through(value, m, target) if target is not None else value
    if value is None or isinstance(value, (bool, _native.Field)):
        return value
    if isinstance(value, _native.Path):
        return value.transform(*m)
    if isinstance(value, str):
        if _SVG.match(value):
            return _native.Path(value).transform(*m).svg()
        return value
    if isinstance(value, np.ndarray):
        if value.ndim >= 1 and value.shape[-1] >= 2 and value.dtype.kind in "fiu":
            return _rows(value, m)
        return value
    if isinstance(value, dict):
        return {k: (geometry(v, m, target) if k in _COORD_KEYS else v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        if 2 <= len(value) <= 5 and all(_is_number(v) for v in value):
            x, y = point(m, float(value[0]), float(value[1]))
            row = [x, y, *value[2:]]
            return tuple(row) if isinstance(value, tuple) else row
        out = [geometry(v, m, target) for v in value]
        return tuple(out) if isinstance(value, tuple) else out
    return value


def _length(value: Any, k: float, inch: float, density: float) -> Any:
    if value is None or isinstance(value, (_native.Field, bool)):
        return value
    if isinstance(value, str):
        return _native.parse_length(value, inch, density) * k
    if _is_number(value):
        return float(value) * k
    return value


def _angle(value: Any, m: tuple) -> Any:
    if value is None or isinstance(value, (_native.Field, bool)):
        return value
    if isinstance(value, str) or _is_number(value):
        return turn(m, _native.parse_angle(value))
    return value


def apply(r: Roles, kwargs: dict, m: tuple, inch: float, density: float, target: Any = None) -> None:
    """Maps the op's placement arguments in ``kwargs`` (already keyed by parameter
    name) through the matrix ``m``, in place."""
    from ._ops import snake

    for k in list(kwargs):
        if not k.islower():
            sk = snake(k)
            if sk != k and sk not in kwargs:
                kwargs[sk] = kwargs.pop(k)
    for name in r.points:
        if name in kwargs:
            kwargs[name] = geometry(kwargs[name], m, target)
    if r.x is not None and r.y is not None:
        x = kwargs.get(r.x, r.defaults.get(r.x))
        y = kwargs.get(r.y, r.defaults.get(r.y))
        if x is not None and y is not None:
            kwargs[r.x], kwargs[r.y] = point(m, _native.parse_length(x, inch, density),
                                             _native.parse_length(y, inch, density))
    for name in r.positions:
        v = kwargs.get(name)
        if v is not None and len(v) == 2:
            kwargs[name] = point(m, _native.parse_length(v[0], inch, density), _native.parse_length(v[1], inch, density))
    k = scale_of(m)
    for name in r.rects:
        v = kwargs.get(name)
        if isinstance(v, np.ndarray):
            v = v.ravel().tolist()  # [[x, y], [w, h]] is a rectangle too
        if v is not None and len(v) == 2:
            v = (0.0, 0.0, *v)  # (width, height) sits at the origin
        if v is not None and len(v) == 4:
            x, y = point(m, _native.parse_length(v[0], inch, density), _native.parse_length(v[1], inch, density))
            kwargs[name] = (x, y, _native.parse_length(v[2], inch, density) * k,
                            _native.parse_length(v[3], inch, density) * k)
    for name in r.angles:
        v = kwargs.get(name, r.defaults.get(name))
        if v is not None:
            kwargs[name] = _angle(v, m)
    if abs(k - 1.0) > 1e-12:
        for name in r.lengths:
            v = kwargs.get(name, r.defaults.get(name))
            if v is not None:
                kwargs[name] = _length(v, k, inch, density)
