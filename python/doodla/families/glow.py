"""Hand-written parts of the ``glow`` family.

The engine reads paths as point arrays. Here the path arguments of the glow ops
also accept ``Path`` objects, SVG path data strings (each subpath becomes its own
line), and lists that mix them with point arrays. ``Layer.oscilloscope`` draws a
whole oscilloscope screen showing a function in one call.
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


def _document(layer) -> tuple[float, float, float, float]:
    """The whole document a layer is part of: a program's document (also during a
    region render), or the layer's own extent."""
    doc = getattr(layer, "_document", None)
    if doc is not None:
        return tuple(float(v) for v in doc)
    size = getattr(layer, "_doc", None)
    if size is not None:
        return (0.0, 0.0, float(size[0]), float(size[1]))
    return tuple(float(v) for v in layer.extent)


def oscilloscope(self, f, *, x_range=(0.0, 2 * np.pi), y_range=None, samples: int = 800, region=None,
                 color="#46ff7e", width=2.5, graticule: int = 10, bezel=None, t: float = 0.0, **beam_args):
    """Draws an oscilloscope screen showing ``f``: the trace in glowing phosphor over a
    graticule, behind curved glass in a bezel.

    ``f`` is a function of x (called once with an array of ``samples`` values across
    ``x_range``, or per value if that fails), a function returning ``(x, y)`` arrays for
    an X-Y figure such as a Lissajous curve (called with the parameter running over
    ``x_range``), or an array of y values. ``y_range`` defaults to the trace's peak with
    some headroom. ``region`` is ``(x, y, width, height)`` of the screen, default the
    whole document. Other arguments (``period``, ``persistence``, ``jitter``, ...) go to
    ``beam``; ``t`` drives both.

    Examples::

        p.background(0)
        p.oscilloscope(np.sin)
        p.oscilloscope(lambda x: np.sin(3 * x) * np.exp(-0.2 * x), x_range=(0, 12), color="#ffb000")
        p.oscilloscope(lambda s: (np.sin(3 * s), np.sin(2 * s)))  # a Lissajous figure
    """
    xs = np.linspace(float(x_range[0]), float(x_range[1]), int(max(2, samples)))
    if callable(f):
        try:
            ys = f(xs)
        except Exception:  # noqa: BLE001 - not vectorized: call it per value
            ys = [f(float(x)) for x in xs]
        if isinstance(ys, tuple) and len(ys) == 2:
            xs, ys = (np.broadcast_to(np.asarray(v, float), xs.shape) for v in ys)
            xy = True
        else:
            ys = np.asarray(ys, float)
            if ys.ndim == 2 and ys.shape[1] == 2:
                xs, ys, xy = ys[:, 0], ys[:, 1], True
            else:
                xy = False
    else:
        ys = np.asarray(f, float).ravel()
        xs = np.linspace(float(x_range[0]), float(x_range[1]), len(ys))
        xy = False
    ys = np.broadcast_to(np.asarray(ys, float), xs.shape)
    ok = np.isfinite(xs) & np.isfinite(ys)
    rx, ry, rw, rh = (float(v) for v in (region if region is not None else _document(self)))
    bz = float(bezel) if bezel is not None else 0.04 * min(rw, rh)
    # The graticule tube_face draws: 86% of the glass wide, whole squares down.
    fw, fh = rw - 2 * bz, rh - 2 * bz
    cols = max(int(graticule), 1)
    cell = fw * 0.86 / cols
    rows = max(int(fh * 0.86 / cell), 1)
    gw, gh = cols * cell, rows * cell
    cx, cy = rx + rw / 2, ry + rh / 2

    def span(v, given):
        if given is not None:
            return float(given[0]), float(given[1])
        v = v[ok]
        if v.size == 0:
            return -1.0, 1.0
        peak = float(np.abs(v).max())
        if xy or peak > 0:
            half = 1.2 * peak if peak > 0 else 1.0
            return -half, half
        return -1.0, 1.0

    x0, x1 = (float(x_range[0]), float(x_range[1])) if not xy else span(xs, None)
    y0, y1 = span(ys, y_range)
    px = cx - gw / 2 + (xs - x0) / ((x1 - x0) or 1.0) * gw
    py = cy + gh / 2 - (ys - y0) / ((y1 - y0) or 1.0) * gh
    pts = np.stack([px, py], 1)
    # Gaps where the function is undefined split the trace.
    runs, start = [], None
    for i, good in enumerate(ok):
        if good and start is None:
            start = i
        if (not good or i == len(ok) - 1) and start is not None:
            end = i + 1 if good else i
            if end - start >= 2:
                runs.append(pts[start:end])
            start = None
    if runs:
        self.beam(runs, color=color, width=width, t=t, **beam_args)
    self.tube_face(region=(rx, ry, rw, rh), graticule=graticule, bezel=bz)
    return self


def _install(ns: dict) -> None:
    for name, arg in _PATH_ARGS.items():
        _wrap(name, arg)
    ns["path_lines"] = path_lines
    _Layer.oscilloscope = oscilloscope
