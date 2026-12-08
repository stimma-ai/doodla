"""Hand-written parts of the ``paper`` family.

Every op that meets a sheet of paper takes ``paper=`` the same way: a stock name
(``paper="cotton_rag"``) or the dict ``paper_sheet()`` returns. A stock name is
turned into that stock's sheet on the layer's grid here, with the call's seed (or
the program's), so it matches what ``p.paper(stock=...)`` painted with the same
seed. ``paper()`` itself paints and returns the layer; ``paper_sheet()`` takes the
same arguments and returns the surface without painting.
"""

from __future__ import annotations

import functools

from .. import _native
from .._ops import ENV, camel

_Layer = _native.Layer

#: Layer ops that take ``paper=`` as a sheet.
SHEET_OPS = ("airbrush", "brush", "charcoal", "crayon", "erase", "hatch", "highlighter", "marker", "pastel", "pen",
             "pencil", "smudge", "wash", "watercolor", "foil", "holo_foil")


def sheet_for(stock: str, like, seed=None) -> dict:
    """The sheet of ``stock`` on ``like``'s grid (the program canvas when None)."""
    import doodla as dd

    kw = {"stock": stock}
    if seed is not None:
        kw["seed"] = seed
    if like is not None:
        kw["like"] = like
    return dd.paper_sheet(**kw)


def _wrap_method(op):
    @functools.wraps(op)
    def method(self, *args, **kwargs):
        if isinstance(kwargs.get("paper"), str):
            kwargs["paper"] = sheet_for(kwargs["paper"], self, kwargs.get("seed"))
        return op(self, *args, **kwargs)

    method.__wrapped_op__ = getattr(op, "__wrapped_op__", op.__name__)
    return method


def _wrap_function(fn):
    @functools.wraps(fn)
    def function(*args, **kwargs):
        if isinstance(kwargs.get("paper"), str):
            like = kwargs.get("like") or ENV.get().get("_like")
            if like is None:
                raise TypeError(f"{fn.__name__}(): a stock name needs a canvas: pass like=<layer> or call it "
                                "inside a program")
            kwargs["paper"] = sheet_for(kwargs["paper"], like, kwargs.get("seed"))
        return fn(*args, **kwargs)

    return function


def _install(ns: dict) -> None:
    for name in SHEET_OPS:
        for alias in {name, camel(name)}:
            setattr(_Layer, alias, _wrap_method(getattr(_Layer, alias)))
    for alias in ("fluid",):
        ns[alias] = _wrap_function(ns[alias])
