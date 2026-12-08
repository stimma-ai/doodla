"""Text on a canvas is outlined only after the program calls ``stroke()``.

p5 outlines text with the default black stroke; doodla does not, so
``fill(color); text(...)`` comes out exactly that color. An explicit ``stroke()``
outlines text as in p5, and ``no_stroke()`` turns it off again.
"""

from __future__ import annotations

import numpy as np
import pytest

import doodla as dd

FILL = (124, 138, 150)


def _draw(verb, c, **kw):
    c.text_size(30)
    if verb == "text":
        c.text("Hello", 10, 60, **kw)
    elif verb == "text_on_path":
        c.text_on_path("Hello", [(10, 60), (190, 60)], **kw)
    elif verb == "text_on_circle":
        c.text_on_circle("GO OUTSIDE", (100, 100), 70, **kw)
    else:  # text flowed inside a shape
        c.text("Hello there", 0, 0, inside=[(20, 20), (180, 20), (180, 180), (20, 180)], **kw)


def _darkest(c):
    a = c.numpy()[..., :3]
    return float(a.max(-1).min())


VERBS = ["text", "text_on_path", "text_on_circle", "inside"]


@pytest.mark.parametrize("verb", VERBS)
def test_default_stroke_does_not_outline_text(verb):
    c = dd.Canvas(200, 200, density=1, background=255)
    c.fill(*FILL)
    _draw(verb, c)
    # The darkest ink is the fill itself, not a black outline.
    assert _darkest(c) > min(FILL) / 255 - 0.03


@pytest.mark.parametrize("verb", VERBS)
def test_fill_keyword_alone_gives_that_color(verb):
    c = dd.Canvas(200, 200, density=1, background=255)
    _draw(verb, c, fill="#7c8a96")
    assert _darkest(c) > min(FILL) / 255 - 0.03


@pytest.mark.parametrize("verb", VERBS)
def test_explicit_stroke_outlines_text_and_no_stroke_ends_it(verb):
    c = dd.Canvas(200, 200, density=1, background=255)
    c.fill(*FILL)
    c.stroke(0)
    c.stroke_weight(1.5)
    _draw(verb, c)
    assert _darkest(c) < 0.2
    d = dd.Canvas(200, 200, density=1, background=255)
    d.fill(*FILL)
    d.stroke(0)
    d.no_stroke()
    _draw(verb, d)
    assert _darkest(d) > min(FILL) / 255 - 0.03


def test_push_pop_restores_whether_stroke_was_set():
    c = dd.Canvas(200, 200, density=1, background=255)
    c.fill(*FILL)
    c.push()
    c.stroke(0)
    c.pop()
    _draw("text", c)
    assert _darkest(c) > min(FILL) / 255 - 0.03


def test_shapes_keep_the_p5_default_stroke():
    c = dd.Canvas(100, 100, density=4, background=255)
    c.fill(255)
    c.rect(20, 20, 50, 50)
    assert _darkest(c) < 0.1


def test_named_layer_text_in_a_render_takes_its_color():
    @dd.program(size=(200, 100))
    def card(p):
        p.background(255)
        g = p.layer("words")
        g.fill("#435348")
        g.text_size(24)
        g.text("Ada & Lin", 10, 60)

    img = dd.render(card, width=200)
    run = img.facts["text"][0]
    got = np.array([int(run["color"][i:i + 2], 16) for i in (1, 3, 5)])
    assert np.abs(got - np.array([0x43, 0x53, 0x48])).max() <= 6, run["color"]
