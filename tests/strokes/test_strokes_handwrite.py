"""``p.handwrite()`` writes single-stroke letters through a real medium, and the stroke
docs point at single-stroke lettering rather than hollow outlines."""

from __future__ import annotations

import numpy as np
import pytest

import doodla as dd
from doodla import _ops


def _ink(c):
    return 1.0 - c.numpy()[..., :3].mean(-1)


@pytest.mark.parametrize("medium", ["pen", "brush", "marker", "watercolor", "pencil", "fineliner"])
def test_handwrite_draws_with_each_medium(medium):
    c = dd.Canvas(240, 80, density=2, background=255)
    c.fill("#1f2a5a")
    c.handwrite("Dear Ada,", 10, 50, font_size=28, medium=medium)
    ink = _ink(c) > 0.15
    ys, xs = np.nonzero(ink)
    assert xs.size > 200
    # Written across the line from x=10, not piled up somewhere else.
    assert 8 <= xs.min() / 2 <= 16 and xs.max() / 2 > 90


def test_handwrite_is_strokes_not_outlines():
    # A pen through single-stroke letters leaves far less ink than tracing outlines.
    a = dd.Canvas(240, 80, density=2, background=255)
    a.handwrite("mmm", 10, 50, font_size=40, medium="pen")
    b = dd.Canvas(240, 80, density=2, background=255)
    b.pen(dd.text_paths("mmm", 10, 50, font_size=40, font="Great Vibes"), tip_width=40 * 0.055)
    assert (_ink(a) > 0.3).sum() < 0.8 * (_ink(b) > 0.3).sum()


def test_handwrite_rejects_unknown_media_with_the_list():
    c = dd.Canvas(50, 50)
    with pytest.raises(ValueError, match="pen, fineliner, brush"):
        c.handwrite("x", medium="quill")


def test_stroke_docs_point_to_single_stroke_letters():
    specs = {s["name"]: s for s in _ops.ops()}
    for name in ("pen", "brush", "watercolor", "marker", "pencil"):
        doc = next(p for p in specs[name]["params"] if p["name"] == "points")["doc"]
        assert "vector_text" in doc and "handwrite" in doc, name
    assert "pen()" in specs["vector_text"]["doc"]
    from doodla import docs

    assert "handwrite" in docs.pages()["text.md"]
