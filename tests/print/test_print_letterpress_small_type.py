"""Letterpress keeps small type crisp: thin strokes do not take the squashed-ink rim
that darkens and fattens them, while large type and solids keep it."""

from __future__ import annotations

import numpy as np
import pytest

import doodla as dd

DPI = 300


def _weight(pt: float) -> float:
    """Ink printed in the type, relative to the same art printed flat at the solid's
    density: 1.0 is the source's own stroke weight."""
    d = DPI / 72
    w, h = 120, 40
    src = dd.Canvas(w, h, density=d)
    src.fill(0)
    src.no_stroke()
    src.text_font("EB Garamond")
    src.text_size(pt)
    src.text("Raghne fine", 4, h * 0.7)
    src.rect(90, 4, 26, 32)
    out = dd.Canvas(w, h, density=d, background=255)
    out.letterpress(src, ink="black", deboss=0, _inch=72)
    alpha = src.numpy()[..., 3]
    dark = 1.0 - out.numpy()[..., :3].mean(-1)
    solid = np.median(dark[int(10 * d):int(30 * d), int(95 * d):int(110 * d)])
    tx = int(88 * d)
    return float(dark[:, :tx].sum() / (solid * alpha[:, :tx].sum()))


@pytest.mark.parametrize("pt,limit", [(8, 1.09), (10, 1.11), (12, 1.15)])
def test_small_type_keeps_its_weight(pt, limit):
    assert _weight(pt) < limit


def test_large_type_keeps_the_rim():
    # The squashed rim still darkens large type's edges beyond the flat ink.
    assert _weight(48) > 1.05
