"""Hand-written parts of the ``fields`` family.

Everything here is a thin layer over registered ops:

- every ``field_<verb>`` op is also a ``Field`` method ``f.<verb>(...)``, and
  ``colorize`` is ``f.colorize(colors)``;
- ``Field`` gets arithmetic operators (``a + b``, ``0.5 * f``, ``f ** 2``, ``-f``) and
  ``f.apply(numpy_function)``;
- ``Layer`` gets ``facts()``, ``contrast()``, ``seam_error()`` and ``field(channel)``;
- field generators that are handed a Layer or a Field (``distance(layer)``,
  ``scatter(density_field=f)``) take their canvas grid from it when ``like=``/``extent=``
  are not given;
- ``field_from_function(fn, ...)`` samples a numpy-vectorized ``fn(x, y)``.
"""

from __future__ import annotations

import functools
import inspect
from typing import Any, Callable

import numpy as np

from .. import _native
from .._ops import camel

Field = _native.Field
Layer = _native.Layer

#: Field-kind ops that can take their grid from a Layer or Field argument.
_GRID_FROM_ARGS = ("distance", "scatter", "pack_circles", "voronoi")


def _grid_from(values) -> dict:
    for v in values:
        if isinstance(v, Layer):
            return {"like": v}
        if isinstance(v, Field):
            x, y, w, h = v.extent
            # Square pixels at the finer of the field's two sample densities.
            d = max(v.width / w, v.height / h)
            if x == 0 and y == 0 and abs(v.width / w - v.height / h) <= 1e-9 * d:
                return {"extent": (w, h), "density": d}
            # Only a Layer carries an origin: lend one with the field's grid.
            like = Layer(w, h, density=d)
            _native.set_origin(like, x, y)
            return {"like": like}
    return {}


def _with_grid(fn: Callable) -> Callable:
    @functools.wraps(fn)
    def wrapper(*args, **kwargs):
        if kwargs.get("like") is None and kwargs.get("extent") is None:
            for k, v in _grid_from(list(args) + list(kwargs.values())).items():
                kwargs.setdefault(k, v)
        return fn(*args, **kwargs)

    return wrapper


def field_from_function(fn: Callable, like: Layer | None = None, extent: tuple | None = None,
                        density: float | None = None, resolution: tuple | None = None) -> Field:
    """A field from a numpy-vectorized function ``fn(x, y)`` of document coordinates.

    The grid is ``like``'s (a Layer), or ``extent=(w, h)`` (or ``(x, y, w, h)``) in document units at
    ``density`` pixels per unit (default 1), or ``resolution=(columns, rows)`` samples
    over that size. ``fn`` receives two 2D arrays of sample centers and returns an
    array (or a number) of the same shape.

    Example: ``dd.field_from_function(lambda x, y: np.sin(x / 20) * 0.5 + 0.5, like=p)``
    """
    if like is not None:
        x0, y0, w, h = like.extent
        cols, rows = like.width, like.height
    elif extent is not None:
        x0, y0, w, h = (0.0, 0.0, *extent) if len(extent) == 2 else extent
        d = 1.0 if density is None else density
        cols, rows = max(1, round(w * d)), max(1, round(h * d))
    else:
        raise TypeError("field_from_function() needs a canvas: pass like=<layer> or extent=(width, height)")
    if resolution is not None:
        cols, rows = int(resolution[0]), int(resolution[1])
    xs = x0 + (np.arange(cols, dtype=np.float64) + 0.5) * (w / cols)
    ys = y0 + (np.arange(rows, dtype=np.float64) + 0.5) * (h / rows)
    gx, gy = np.meshgrid(xs, ys)
    out = np.broadcast_to(np.asarray(fn(gx, gy), dtype=np.float32), (rows, cols))
    return Field(np.ascontiguousarray(out), extent=(x0, y0, w, h))


def _method(fn: Callable, name: str) -> Callable:
    """``fn(field, ...)`` as a Field method ``name``."""

    def method(self, *args, **kwargs):
        return fn(self, *args, **kwargs)

    sig = inspect.signature(fn)
    params = list(sig.parameters.values())
    method.__signature__ = sig.replace(parameters=[inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD)]
                                       + params[1:])
    method.__doc__ = fn.__doc__
    method.__name__ = name
    method.__qualname__ = f"Field.{name}"
    return method


def _install(ns: dict) -> list[str]:
    """Adds the methods and helpers; returns new public names for ``doodla``."""
    combine = ns["field_combine"]

    # Field methods from every field_<verb> op (and colorize).
    for spec in _native.ops():
        name = spec["name"]
        if spec["family"] != "fields" or not spec["params"] or spec["params"][0]["name"] != "field":
            continue
        verb = name[len("field_"):] if name.startswith("field_") else name
        for n in {verb, camel(verb)}:
            setattr(Field, n, _method(ns[name], n))

    def _num(v):
        return v if isinstance(v, Field) else float(v)

    def _like_array(f: Field, a) -> Field:
        return Field(np.ascontiguousarray(a, dtype=np.float32), extent=f.extent)

    Field.__add__ = lambda a, b: combine(a, _num(b), mode="add")
    Field.__radd__ = lambda a, b: combine(a, _num(b), mode="add")
    Field.__sub__ = lambda a, b: combine(a, _num(b), mode="subtract")
    Field.__rsub__ = lambda a, b: combine(combine(a, -1.0, mode="multiply"), _num(b), mode="add")
    Field.__mul__ = lambda a, b: combine(a, _num(b), mode="multiply")
    Field.__rmul__ = lambda a, b: combine(a, _num(b), mode="multiply")
    Field.__truediv__ = lambda a, b: combine(a, _num(b), mode="divide")
    Field.__rtruediv__ = lambda a, b: _like_array(a, np.divide(float(b), a.numpy(), out=np.zeros_like(a.numpy()),
                                                               where=a.numpy() != 0))
    Field.__pow__ = lambda a, b: combine(a, _num(b), mode="pow")
    Field.__neg__ = lambda a: combine(a, -1.0, mode="multiply")
    Field.__abs__ = lambda a: _like_array(a, np.abs(a.numpy()))

    def apply(self, fn: Callable[[np.ndarray], Any]) -> Field:
        """A new field from ``fn(values)``, a numpy function of the samples, e.g.
        ``f.apply(np.sqrt)``."""
        return _like_array(self, np.broadcast_to(fn(self.numpy()), (self.height, self.width)))

    Field.apply = apply

    facts, contrast, seam_error = ns["facts"], ns["contrast"], ns["seam_error"]
    field_from_layer = ns["field_from_layer"]

    def layer_facts(self, **kwargs):
        """Measures this layer; see ``doodla.help("facts")``."""
        return facts(self, **kwargs)

    def layer_contrast(self, behind=None, **kwargs):
        """WCAG contrast of this layer's ink against ``behind``; see ``doodla.help("contrast")``."""
        return contrast(self, behind=behind, **kwargs)

    def layer_seam_error(self):
        """How visible the seams are when this layer repeats; see ``doodla.help("seam_error")``."""
        return seam_error(self)

    def layer_field(self, channel: str = "luminance"):
        """One channel of this layer as a Field; see ``doodla.help("field_from_layer")``."""
        return field_from_layer(self, channel)

    Field.seam_error = layer_seam_error
    Field.seamError = layer_seam_error
    Layer.facts = layer_facts
    Layer.contrast = layer_contrast
    Layer.seam_error = layer_seam_error
    Layer.seamError = layer_seam_error
    Layer.field = layer_field

    for name in _GRID_FROM_ARGS:
        for n in {name, camel(name)}:
            if n in ns:
                ns[n] = _with_grid(ns[n])

    ns["field_from_function"] = field_from_function
    ns["fieldFromFunction"] = field_from_function
    return ["field_from_function", "fieldFromFunction"]
