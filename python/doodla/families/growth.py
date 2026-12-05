"""Hand-written parts of the ``growth`` family.

- The branching generators (``tree``, ``roots``, ``veins``, ``rivers``, ``vine``,
  ``wreath``, ``garland``, ``lightning``, ``frost``, ``cracks``, ``aggregate``,
  ``lsystem``, ``colonize``, ``differential_growth``) size themselves from the
  canvas. Inside a program that is the whole document, also while rendering just a
  region of it, so a region shows the same branches; elsewhere pass
  ``like=<layer>`` or ``size=(w, h)``.
- Path arguments (``along=``, ``path=``, ``shape=``...) also accept ``Path`` objects.
- ``as_pressure(lines)`` turns grown lines (x, y, width) into pen and brush input:
  ``p.pen(points=pts, size=size)``.
"""

from __future__ import annotations

import functools
import inspect

import numpy as np

from .. import _native
from .._ops import ENV, camel

#: Generators that take their extent from the canvas.
_CANVAS_OPS = ("tree", "roots", "veins", "rivers", "colonize", "vine", "wreath", "garland",
               "lightning", "frost", "cracks", "aggregate", "lsystem", "differential_growth")

_GRID = [
    ("like", "A Layer whose extent the growth fills (default: the program's canvas)."),
    ("size", "(width, height) in document units, when there is no layer or program."),
]


def _path_points(value):
    if isinstance(value, _native.Path):
        subs = [np.asarray(s.flatten(0.25), np.float32) for s in value.subpaths()]
        subs = [s for s in subs if len(s) >= 2]
        return subs[0] if len(subs) == 1 else subs
    return value


def _with_canvas(fn):
    @functools.wraps(fn)
    def wrapper(*args, like=None, size=None, **kwargs):
        kwargs = {k: _path_points(v) for k, v in kwargs.items()}
        if like is None and size is None:
            return fn(*args, **kwargs)
        env = dict(ENV.get())
        if like is not None:
            env["_like"] = like
            if "_state" not in getattr(like, "__dict__", ()):
                # A layer of its own, not the program's canvas: grow over that layer.
                env.pop("_canvas", None)
        else:
            env.pop("_like", None)
            env.pop("_canvas", None)
            env["_size"] = tuple(size)
        token = ENV.set(env)
        try:
            return fn(*args, **kwargs)
        finally:
            ENV.reset(token)

    sig = inspect.signature(fn)
    params = list(sig.parameters.values()) + [inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY, default=None)
                                              for n, _ in _GRID]
    wrapper.__signature__ = sig.replace(parameters=params)
    wrapper.__doc__ = (fn.__doc__ or "") + "".join(f"\n    {n} (keyword): {d}" for n, d in _GRID)
    return wrapper


def as_pressure(lines) -> tuple[list[np.ndarray], float]:
    """Grown lines (``(n, 3)`` arrays of x, y, width) as input for the pen and brush
    strokes: the same lines with the width column turned into pressure 0..1, and
    the ``size`` (the widest width) to draw them at.

    Example: ``pts, size = dd.as_pressure(dd.tree()); p.brush(points=pts, size=size)``
    """
    arrs = [np.asarray(a, np.float32) for a in lines]
    widest = max((float(a[:, 2].max()) for a in arrs if a.ndim == 2 and a.shape[1] >= 3 and len(a)), default=1.0)
    widest = widest if widest > 0 else 1.0
    out = []
    for a in arrs:
        b = a[:, :3].copy()
        b[:, 2] = np.clip(b[:, 2] / widest, 0.0, 1.0)
        out.append(b)
    return out, widest


def _install(ns: dict) -> list[str]:
    for name in _CANVAS_OPS:
        for n in {name, camel(name)}:
            if n in ns:
                ns[n] = _with_canvas(ns[n])
    ns["as_pressure"] = as_pressure
    ns["asPressure"] = as_pressure
    return ["as_pressure"]
