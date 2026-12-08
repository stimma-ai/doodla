"""Hand-written parts of the ``smoke`` family.

The engine takes sources as points, polylines and Fields. This module lets a
``Path``, or the letter outlines ``text_paths`` returns, stand in for polylines
anywhere a source is accepted: ``smoke_path(path)`` and
``layer.smoke(sources=path)`` flatten it into one polyline per subpath (closed
where the Path is closed) or per letter contour.
"""

from __future__ import annotations

import functools
from typing import Any

import numpy as np

from .. import _native

_Layer = _native.Layer
_Path = _native.Path


def _is_outline(v: Any) -> bool:
    return isinstance(v, _Path) or (isinstance(v, dict) and "glyphs" in v)


def _polylines(shape: Any) -> list:
    """Polylines of a Path (one per subpath) or of ``text_paths`` letter outlines
    (one per contour), as ``((n, 2) array, closed)`` pairs. A closed subpath
    flattens with its first point repeated at the end, so it is passed on as is; an
    open one stays open. Letter contours are always closed."""
    if isinstance(shape, dict):
        return [(np.asarray(c, np.float64), True) for g in shape["glyphs"] for c in g["contours"] if len(c) >= 2]
    subs = shape.subpaths() if hasattr(shape, "subpaths") else [shape]
    flat = [s.flatten(0.25) for s in subs]
    return [(f, False) for f in flat if len(f) >= 2]


#: Letter outlines emit along every edge of every glyph, so by default each edge
#: gives a light emission, and the smoke spreads enough to merge into one veil.
TEXT_AMOUNT = 0.035
TEXT_LOOK = {"spread": 0.12, "turbulence": 0.35, "puff": 0.8}


def _is_text(v: Any) -> bool:
    return isinstance(v, dict) and "glyphs" in v


def _has_text(sources: Any) -> bool:
    return _is_text(sources) or (isinstance(sources, (list, tuple)) and any(_is_text(s) for s in sources))


def _convert(sources: Any, path_fn) -> Any:
    if _is_outline(sources):
        extra = {"emission": TEXT_AMOUNT} if _is_text(sources) else {}
        return [path_fn(pl, closed=closed, **extra) for pl, closed in _polylines(sources)]
    if isinstance(sources, (list, tuple)) and any(_is_outline(s) for s in sources):
        out: list = []
        for s in sources:
            out.extend(_convert(s, path_fn) if _is_outline(s) else [s])
        return out
    return sources


def _install(ns: dict) -> None:
    raw_path = ns["smoke_path"]

    @functools.wraps(raw_path)
    def smoke_path(points, *args, **kwargs):
        if _is_outline(points):
            if _is_text(points):
                kwargs.setdefault("emission", TEXT_AMOUNT)
            parts = [raw_path(pl, *args, **{"closed": closed, **kwargs}) for pl, closed in _polylines(points)]
            return parts[0] if len(parts) == 1 else parts
        return raw_path(points, *args, **kwargs)

    ns["smoke_path"] = ns["smokePath"] = smoke_path

    raw_smoke = _Layer.smoke

    @functools.wraps(raw_smoke)
    def smoke(self, sources, *args, **kwargs):
        if _has_text(sources) and "kind" not in kwargs:
            for k, v in TEXT_LOOK.items():
                kwargs.setdefault(k, v)
        return raw_smoke(self, _convert(sources, raw_path), *args, **kwargs)

    _Layer.smoke = smoke
