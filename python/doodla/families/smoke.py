"""Hand-written parts of the ``smoke`` family.

The engine takes sources as points, polylines and Fields. This module lets a
``Path``, or the letter outlines ``text_paths`` returns, stand in for polylines
anywhere a source is accepted: ``smoke_path(path)`` and
``layer.smoke(sources=path)`` flatten it into one closed polyline per contour.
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
    (one per contour), as ``(n, 2)`` arrays."""
    if isinstance(shape, dict):
        return [np.asarray(c, np.float64) for g in shape["glyphs"] for c in g["contours"] if len(c) >= 2]
    subs = shape.subpaths() if hasattr(shape, "subpaths") else [shape]
    flat = [s.flatten(0.25) for s in subs]
    return [f for f in flat if len(f) >= 2]


def _convert(sources: Any, path_fn) -> Any:
    if _is_outline(sources):
        return [path_fn(pl, closed=True) for pl in _polylines(sources)]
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
            if isinstance(points, dict):
                kwargs.setdefault("closed", True)
            parts = [raw_path(pl, *args, **kwargs) for pl in _polylines(points)]
            return parts[0] if len(parts) == 1 else parts
        return raw_path(points, *args, **kwargs)

    ns["smoke_path"] = ns["smokePath"] = smoke_path

    raw_smoke = _Layer.smoke

    @functools.wraps(raw_smoke)
    def smoke(self, sources, *args, **kwargs):
        return raw_smoke(self, _convert(sources, raw_path), *args, **kwargs)

    _Layer.smoke = smoke
