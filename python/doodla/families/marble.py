"""Hand-written parts of the ``marble`` family.

- ``repr(bath)`` states what the bath holds (steps, drops, inks, size), so a printed
  bath is a fact about the pattern;
- ``bath.preview(width_px=512)`` renders the bath on its own transparent layer, for
  a quick look while building it up step by step.
"""

from __future__ import annotations

import math

from .. import _native
from .._ops import _CLASSES, renamed_error

#: The core's limit on pixels in one raster (64 megapixels).
_MAX_PIXELS = 64 * 1024 * 1024


def _install() -> None:
    Bath = _CLASSES.get("bath")
    if Bath is None:
        return

    def __repr__(self) -> str:
        i = self.info()
        size = i.get("size")
        where = f", {size[0]:g} x {size[1]:g}" if size else ", no size"
        return f"<doodla Bath: {i['steps']} steps, {i['drops']} drops, {len(i['inks'])} inks{where}>"

    def preview(self, width_px: int = 512, **look):
        """Renders the bath onto a new transparent layer ``width_px`` pixels wide (the
        bath must have a size). Keyword arguments go to ``Layer.marble`` (``veins``,
        ``variation``, ``opacity``, ...)."""
        if "width" in look:
            raise renamed_error("preview", "width", "width_px")
        width = width_px
        size = self.info().get("size")
        if not size:
            raise ValueError("preview: the bath has no size; pass extent=(width, height) to marble_bath()")
        w, h = size
        if not (math.isfinite(w) and math.isfinite(h) and w > 0 and h > 0):
            raise ValueError(f"preview: the bath must have a positive size to preview, not {w:g} x {h:g}")
        if isinstance(width, bool) or not isinstance(width, (int, float)) or not (math.isfinite(width) and width >= 1):
            raise ValueError(f"preview: width_px must be a number of pixels, at least 1, got {width!r}")
        px_h = width * h / w
        if width * max(px_h, 1.0) > _MAX_PIXELS:
            raise ValueError(f"preview: {width:g} x {px_h:.0f} pixels is more than {_MAX_PIXELS} pixels; "
                             "pass a smaller width_px")
        layer = _native.Layer(w, h, density=width / w)
        return layer.marble(self, **look)

    Bath.__repr__ = __repr__
    Bath.preview = preview


_install()
