"""Hand-written parts of the ``strokes`` family.

Accepts ``dd.Path`` objects (and lists containing them) everywhere a stroke op
accepts a polyline or shape by forwarding their SVG path data to the Rust engine,
which flattens curves adaptively for the target layer's density.
"""

from __future__ import annotations

from typing import Any

from .. import _native
from .._ops import camel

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


def _wrap_method(op, param: str):
    def wrapped(self, *args, **kwargs):
        if args:
            args = (_normalize_geom(args[0]),) + args[1:]
        elif param in kwargs:
            kwargs[param] = _normalize_geom(kwargs[param])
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


def _install(ns: dict) -> None:
    for name in _POINT_OPS:
        for alias in {name, camel(name)}:
            setattr(_Layer, alias, _wrap_method(getattr(_Layer, alias), "points"))
    for name in _SHAPE_LAYER_OPS:
        for alias in {name, camel(name)}:
            setattr(_Layer, alias, _wrap_method(getattr(_Layer, alias), "shape"))
    for name in _SHAPE_FUNC_OPS:
        for alias in {name, camel(name)}:
            ns[alias] = _wrap_func(ns[alias], "shape")
