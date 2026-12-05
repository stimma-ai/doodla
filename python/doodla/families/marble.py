"""Hand-written parts of the ``marble`` family.

- ``repr(bath)`` states what the bath holds (steps, drops, inks, size), so a printed
  bath is a fact about the pattern;
- ``bath.preview(width=512)`` renders the bath on its own transparent layer, for a
  quick look while building it up step by step.
"""

from __future__ import annotations

from .. import _native
from .._ops import _CLASSES


def _install() -> None:
    Bath = _CLASSES.get("bath")
    if Bath is None:
        return

    def __repr__(self) -> str:
        i = self.info()
        size = i.get("size")
        where = f", {size[0]:g} x {size[1]:g}" if size else ", no size"
        return f"<doodla Bath: {i['steps']} steps, {i['drops']} drops, {len(i['inks'])} inks{where}>"

    def preview(self, width: int = 512, **look):
        """Renders the bath onto a new transparent layer ``width`` pixels wide (the
        bath must have a size). Keyword arguments go to ``Layer.marble`` (``veins``,
        ``variation``, ``opacity``, ...)."""
        size = self.info().get("size")
        if not size:
            raise ValueError("preview: the bath has no size; pass width= and height= to marble_bath()")
        w, h = size
        layer = _native.Layer(w, h, density=width / w)
        return layer.marble(self, **look)

    Bath.__repr__ = __repr__
    Bath.preview = preview


_install()
