"""Hand-written parts of the ``relief`` family.

Every relief material takes its ``shape=`` the same ways: a Layer (its alpha, or its
dark ink with ``source="darkness"``), a Field (coverage or signed distance), or
paths: a list of closed ``(x, y)`` polygons, a ``Path``, or the dict ``text_paths()``
returns. Paths become a signed distance field on the layer's grid here, so they
emboss with crisp, resolution-independent edges.
"""

from __future__ import annotations

import functools

import numpy as np

from .. import _native
from .._ops import camel

_Layer = _native.Layer

#: Relief ops whose first argument is a shape.
SHAPE_OPS = ("emboss", "deboss", "foil", "holo_foil", "chrome", "plastic", "inflate", "clay", "enamel", "gel",
             "spot_gloss")


def _is_paths(v) -> bool:
    if isinstance(v, _native.Path):
        return True
    if isinstance(v, dict):
        return "outlines" in v or "glyphs" in v
    if isinstance(v, np.ndarray):
        return v.ndim == 2 and v.shape[1] >= 2
    if isinstance(v, (list, tuple)) and v:
        first = v[0]
        if isinstance(first, (_native.Path, np.ndarray, list, tuple)):
            return True
    return False


def _polygons(v) -> list:
    if isinstance(v, _native.Path):
        return [np.asarray(s.flatten(0.25), np.float64)[:, :2] for s in v.subpaths()]
    if isinstance(v, dict):
        if "outlines" in v:
            return [np.asarray(c, np.float64)[:, :2] for c in v["outlines"]]
        return [np.asarray(c, np.float64)[:, :2] for g in v["glyphs"] for c in g["contours"]]
    if isinstance(v, np.ndarray) or (len(v) and isinstance(v[0][0], (int, float, np.integer, np.floating))):
        return [np.asarray(v, np.float64)[:, :2]]
    out = []
    for item in v:
        out.extend(_polygons(item))
    return out


def shape_field(shape, like):
    """Paths as a signed distance Field on ``like``'s grid (negative inside)."""
    import doodla as dd

    polys = [p for p in _polygons(shape) if len(p) >= 3]
    if not polys:
        raise ValueError("shape: the paths have no closed polygon with at least three points")
    return dd.distance(source=polys, signed=True, closed=True, like=like)


def _placed(shape, surface):
    """``shape`` (paths) mapped through ``surface``'s canvas transform, as every other
    shape drawn on a canvas is."""
    from .. import _transform

    m = _transform.matrix_of(surface)
    if m is None:
        return shape
    if isinstance(shape, _native.Path):
        return shape.transform(*m)
    if isinstance(shape, dict):
        return [_transform.geometry(np.asarray(p), m) for p in _polygons(shape)]
    return _transform.geometry(shape, m)


def _wrap(op):
    @functools.wraps(op)
    def method(self, *args, **kwargs):
        if args and _is_paths(args[0]) and not isinstance(args[0], str):
            args = (shape_field(_placed(args[0], self), self),) + args[1:]
            kwargs.setdefault("source", "distance")
        elif "shape" in kwargs and _is_paths(kwargs["shape"]) and not isinstance(kwargs["shape"], str):
            kwargs["shape"] = shape_field(_placed(kwargs["shape"], self), self)
            kwargs.setdefault("source", "distance")
        return op(self, *args, **kwargs)

    method.__wrapped_op__ = getattr(op, "__wrapped_op__", op.__name__)
    return method


def _install(ns: dict) -> None:
    for name in SHAPE_OPS:
        for alias in {name, camel(name)}:
            op = getattr(_Layer, alias, None)
            if op is not None:
                setattr(_Layer, alias, _wrap(op))
