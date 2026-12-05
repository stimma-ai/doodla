"""Helpers shared by the showcase sheets in this folder.

Showcase modules import what they need from here::

    from _common import dd, inputs, grid, cell

``inputs`` has the standard test inputs (``scene``, ``shapes``, ``gradients``,
``photo``); ``grid`` composes a labeled sheet; ``cell(px)`` is the usual cell size.
"""

import doodla as dd
from doodla import inputs
from doodla.sheets import grid, run_op, to_pil

#: The usual cell size in pixels: large enough that texture is visible.
CELL = 512

__all__ = ["dd", "inputs", "grid", "run_op", "to_pil", "CELL", "cell"]


def cell(px: int = CELL) -> int:
    """The cell size to render at (a hook so every sheet can be scaled at once)."""
    return px
