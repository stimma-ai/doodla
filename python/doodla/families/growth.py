"""Hand-written parts of the ``growth`` family.

- The branching generators (``tree``, ``roots``, ``veins``, ``rivers``, ``vine``,
  ``wreath``, ``garland``, ``lightning``, ``frost``, ``cracks``, ``aggregate``,
  ``lsystem``, ``colonize``, ``differential_growth``) size themselves from the
  canvas. Inside a program that is the whole document, also while rendering just a
  region of it, so a region shows the same branches; elsewhere pass
  ``like=<layer>`` or ``extent=(w, h)``.
- Path arguments (``along=``, ``path=``, ``shape=``...) also accept ``Path`` objects.
- Grown lines carry x, y and width per point. Stroke ops (pen, brush, pencil...)
  take them as they are: the width column becomes pressure and the widest width
  the ``tip_width``. ``as_pressure(lines)`` does that conversion by hand.
- The branching generators return :class:`GrownLines`, a list that also knows the
  fully grown structure's typical tip width; ``draw_branches`` sizes leaves from it,
  so they keep one size at every growth ``progress``.
"""

from __future__ import annotations

import functools
import inspect

import numpy as np

from .. import _native
from .._ops import ENV, camel, renamed_error

#: Generators that take their extent from the canvas.
_CANVAS_OPS = ("tree", "roots", "veins", "rivers", "colonize", "vine", "wreath", "garland",
               "lightning", "frost", "cracks", "aggregate", "lsystem", "fractal_curve", "differential_growth")

_GRID = [
    ("like", "A Layer whose extent the growth fills (default: the program's canvas)."),
    ("extent", "(width, height) or (x, y, width, height) in document units, when there is no layer or program."),
    ("density", "Pixels per document unit of the grid, with extent=."),
]


def _path_points(value):
    if isinstance(value, _native.Path):
        subs = [np.asarray(s.flatten(0.25), np.float32) for s in value.subpaths()]
        subs = [s for s in subs if len(s) >= 2]
        return subs[0] if len(subs) == 1 else subs
    return value


#: Generators whose part-grown result is a prefix of the fully grown one.
_PREFIX_OPS = tuple(n for n in _CANVAS_OPS if n != "differential_growth")


class GrownLines(list):
    """Grown lines (``(n, 3)`` arrays of x, y and width) that also carry
    ``tip_width``, the median tip width of the fully grown structure.
    ``draw_branches`` sizes leaves from it, so a part-grown frame (``progress`` below 1)
    has the same leaves as the finished one."""

    tip_width: float | None = None


def _median_tip(lines) -> float | None:
    tips = sorted(float(a[-1, 2]) for a in (np.asarray(l) for l in lines)
                  if a.ndim == 2 and a.shape[1] >= 3 and len(a) >= 2 and a[-1, 2] > 0)
    return tips[len(tips) // 2] if tips else None


def _key(v):
    """A hashable key for generator arguments; ``None`` when one is not plain data."""
    if v is None or isinstance(v, (bool, int, float, str)):
        return v
    if isinstance(v, (list, tuple)):
        parts = tuple(_key(x) for x in v)
        return None if any(p is None and x is not None for p, x in zip(parts, v)) else (type(v).__name__, parts)
    if isinstance(v, np.ndarray):
        return ("array", v.shape, v.dtype.str, v.tobytes())
    return None


_FULL_TIPS: dict = {}


def _with_tip_width(name, fn):
    """Returns the generator's lines as GrownLines with the fully grown tip width."""
    sig = inspect.signature(fn)

    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        lines = GrownLines(fn(*args, **kwargs))
        bound = sig.bind_partial(*args, **kwargs)
        t = bound.arguments.get("progress", 1.0)
        if not isinstance(t, (int, float)) or t >= 1.0:
            lines.tip_width = _median_tip(lines)
            return lines
        env = {k: v for k, v in ENV.get().items() if k != "_track"}
        key = _key((name, args, sorted(kwargs.items()), sorted((k, v) for k, v in env.items() if k != "_like")))
        like = env.get("_like")
        if key is not None and like is not None:
            key = (key, id(like), getattr(like, "extent", None))
        if key is not None and key in _FULL_TIPS:
            lines.tip_width = _FULL_TIPS[key]
            return lines
        bound.arguments["progress"] = 1.0
        full = fn(*bound.args, **bound.kwargs)
        lines.tip_width = _median_tip(full)
        if key is not None:
            if len(_FULL_TIPS) >= 64:
                _FULL_TIPS.pop(next(iter(_FULL_TIPS)))
            _FULL_TIPS[key] = lines.tip_width
        return lines

    return wrapper


def _wrap_draw_branches() -> None:
    raw = _native.Layer.draw_branches

    @functools.wraps(raw)
    def draw_branches(self, lines=None, *args, **kwargs):
        if lines is None:
            lines = kwargs.pop("lines")
        tip = getattr(lines, "tip_width", None)
        if tip is not None and "tip_width" not in kwargs and "tipWidth" not in kwargs:
            kwargs["tip_width"] = tip
        return raw(self, lines, *args, **kwargs)

    draw_branches.__wrapped_op__ = "draw_branches"
    _native.Layer.draw_branches = draw_branches
    _native.Layer.drawBranches = draw_branches


def _with_canvas(fn):
    own_density = "density" in inspect.signature(fn).parameters  # rivers, veins: branch density

    @functools.wraps(fn)
    def wrapper(*args, like=None, extent=None, **kwargs):
        density = None if own_density else kwargs.pop("density", None)
        if "size" in kwargs:
            raise renamed_error(fn.__name__, "size", "extent")
        kwargs = {k: _path_points(v) for k, v in kwargs.items()}
        if like is None and extent is None and density is None:
            return fn(*args, **kwargs)
        env = dict(ENV.get())
        if density is not None:
            env["_density"] = density
        if like is not None:
            env["_like"] = like
            if "_state" not in getattr(like, "__dict__", ()):
                # A layer of its own, not the program's canvas: grow over that layer.
                env.pop("_canvas", None)
        elif extent is not None:
            env.pop("_like", None)
            env.pop("_canvas", None)
            env["_size"] = tuple(extent)
        token = ENV.set(env)
        try:
            return fn(*args, **kwargs)
        finally:
            ENV.reset(token)

    sig = inspect.signature(fn)
    params = list(sig.parameters.values()) + [inspect.Parameter(n, inspect.Parameter.KEYWORD_ONLY, default=None)
                                              for n, _ in _GRID if n not in sig.parameters]
    wrapper.__signature__ = sig.replace(parameters=params)
    wrapper.__doc__ = (fn.__doc__ or "") + "".join(f"\n    {n} (keyword): {d}" for n, d in _GRID
                                                   if n not in sig.parameters)
    return wrapper


def as_pressure(lines) -> tuple[list[np.ndarray], float]:
    """Grown lines (``(n, 3)`` arrays of x, y, width) as input for the pen and brush
    strokes: the same lines with the width column turned into pressure 0..1, and
    the ``tip_width`` (the widest width) to draw them at. Stroke ops do this
    themselves when given grown lines directly.

    Example: ``pts, tip = dd.as_pressure(dd.tree()); p.brush(points=pts, tip_width=tip)``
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
                fn = _with_tip_width(name, ns[n]) if name in _PREFIX_OPS else ns[n]
                ns[n] = _with_canvas(fn)
    _wrap_draw_branches()
    ns["as_pressure"] = as_pressure
    ns["asPressure"] = as_pressure
    return ["as_pressure"]
