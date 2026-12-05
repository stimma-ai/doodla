"""Hand-written parts of the ``glow`` family.

The engine reads paths as point arrays. Here the path arguments of the glow ops
also accept ``Path`` objects, SVG path data strings (each subpath becomes its own
line), and lists that mix them with point arrays.
"""

from __future__ import annotations

import functools

import numpy as np

from .. import _native

_Layer = _native.Layer

#: Ops and the argument that takes paths.
_PATH_ARGS = {"beam": "points", "light_trail": "points", "neon_tube": "points"}


def path_lines(path, tolerance: float = 0.25) -> list[np.ndarray]:
    """A ``Path`` or SVG path string as a list of ``(N, 2)`` polylines, one per subpath."""
    if isinstance(path, str):
        path = _native.Path(path)
    out = []
    for sub in path.subpaths():
        pts = np.asarray(sub.flatten(tolerance), np.float32)
        if len(pts) >= 2:
            out.append(pts)
    return out


def _convert(value):
    if isinstance(value, (_native.Path, str)):
        return path_lines(value)
    if isinstance(value, (list, tuple)) and any(isinstance(v, (_native.Path, str)) for v in value):
        out = []
        for v in value:
            out.extend(path_lines(v) if isinstance(v, (_native.Path, str)) else [v])
        return out
    return value


def _wrap(name: str, arg: str) -> None:
    for attr in {name, "".join(w if i == 0 else w.title() for i, w in enumerate(name.split("_")))}:
        op = getattr(_Layer, attr, None)
        if op is None:
            continue

        @functools.wraps(op)
        def method(self, *args, __op=op, **kwargs):
            if args:
                args = (_convert(args[0]),) + args[1:]
            if arg in kwargs:
                kwargs[arg] = _convert(kwargs[arg])
            return __op(self, *args, **kwargs)

        setattr(_Layer, attr, method)


def _install(ns: dict) -> None:
    for name, arg in _PATH_ARGS.items():
        _wrap(name, arg)
    ns["path_lines"] = path_lines
