"""Hand-written parts of the ``print`` family.

The print processes take ``paper=`` as the dict ``paper_sheet()`` returns, or a stock
name, so the common job is one call::

    layer.letterpress(dd.text_field("Hello", 40, 120, font_size=72), paper="cotton_rag")

A stock name lays that stock first when the layer is still clear, then prints onto
its surface. On a layer that already holds a sheet (a second plate, or a background
painted earlier) it only reads the stock's surface, so the plates of one print all
meet the same paper.
"""

from __future__ import annotations

import functools

from .. import _native

_Layer = _native.Layer

#: The process ops that take ``paper=``.
PROCESSES = ("letterpress", "riso", "screenprint", "offset_print", "newsprint", "photocopy", "stamp", "woodblock",
             "linocut")


def _stock_fields(layer, name: str, kwargs: dict) -> dict:
    """The surface Fields of stock ``name`` on ``layer``'s grid, laying the stock when
    the layer is clear."""
    from .paper import sheet_for

    extra = {k: v for k, v in kwargs.items() if k in ("_inch", "_seed", "_density")}
    if kwargs.get("seed") is not None:
        extra["seed"] = kwargs["seed"]
    if float(layer.numpy()[..., 3].max(initial=0.0)) <= 0.0:
        _Layer.paper(layer, name, **extra)
    return sheet_for(name, layer, **extra)


def _wrap(name: str) -> None:
    camel = "".join(w if i == 0 else w.title() for i, w in enumerate(name.split("_")))
    for attr in {name, camel}:
        op = getattr(_Layer, attr, None)
        if op is None:
            continue

        @functools.wraps(op)
        def method(self, *args, __op=op, **kwargs):
            if isinstance(kwargs.get("paper"), str):
                kwargs["paper"] = _stock_fields(self, kwargs["paper"], kwargs)
            return __op(self, *args, **kwargs)

        setattr(_Layer, attr, method)


def _install(ns: dict) -> None:
    for name in PROCESSES:
        _wrap(name)
