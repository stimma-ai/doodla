"""The canvas: a Layer with the p5 drawing verbs.

The verbs (``background``, ``fill``, ``ellipse``, ``text``, ...) are bound by hand in
``crates/doodla-py/src/canvas.rs`` and wrapped here. Filters and materials come from
``Layer``.
"""

from ._native import Layer


class Canvas(Layer):
    """A drawing surface ``width x height`` document units at ``density`` pixels per
    unit. ``Canvas(w, h, density=1)``."""

    __slots__ = ()
