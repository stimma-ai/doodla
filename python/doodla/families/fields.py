"""Hand-written parts of the ``fields`` family.

Everything here is a thin layer over registered ops: ``Layer.facts()`` and friends
as methods.
"""

from __future__ import annotations

from .. import _native

_Layer = _native.Layer


def _install(ns: dict) -> None:
    facts, contrast, seam_error = ns["facts"], ns["contrast"], ns["seam_error"]

    def layer_facts(self, **kwargs):
        """Measures this layer; see ``doodla.help("facts")``."""
        return facts(self, **kwargs)

    def layer_contrast(self, behind=None, **kwargs):
        """WCAG contrast of this layer's ink against ``behind``; see ``doodla.help("contrast")``."""
        return contrast(self, behind=behind, **kwargs)

    def layer_seam_error(self):
        """How visible the seams are when this layer repeats; see ``doodla.help("seam_error")``."""
        return seam_error(self)

    _Layer.facts = layer_facts
    _Layer.contrast = layer_contrast
    _Layer.seam_error = layer_seam_error
    _Layer.seamError = layer_seam_error
