"""Bubble geometry: bodies, tails, text sizing and drawing."""

import numpy as np
import pytest

import doodla as dd
from doodla.families.bubbles import SHAPES, TAILS


@pytest.mark.parametrize("shape", SHAPES)
def test_body_fills_its_box(shape):
    b = dd.bubble_path(200, 150, 240, 160, shape=shape, parts=True)
    x, y, w, h = b.body.bounds()
    assert abs(x + w / 2 - 200) < 25 and abs(y + h / 2 - 150) < 25
    assert 0.8 * 240 < w < 1.15 * 240 and 0.8 * 160 < h < 1.15 * 160
    assert b.body.contains(200, 150)


@pytest.mark.parametrize("tail", [t for t in TAILS if t != "none"])
def test_tail_reaches_target(tail):
    b = dd.bubble_path(200, 150, 240, 160, to=(330, 380), tail=tail, parts=True)
    x, y, w, h = b.path.bounds()
    assert y + h > 360, tail  # the tail runs down to the speaker
    assert len(b.tails) == 1


def test_gap_and_inside_target():
    near = dd.bubble_path(200, 150, 240, 160, to=(200, 400), gap=50)
    assert abs(sum(near.bounds()[1::2]) - 350) < 2
    inside = dd.bubble_path(200, 150, 240, 160, to=(210, 150), parts=True)
    assert inside.tails == []


def test_several_tails_and_one_outline():
    b = dd.bubble_path(200, 150, 240, 160, to=[(60, 380), (340, 380)], parts=True)
    assert len(b.tails) == 2
    assert len(b.path.subpaths()) == 1  # merged with the body, no seams


def test_thought_puffs_stay_separate():
    b = dd.bubble_path(200, 150, 240, 160, to=(330, 400), shape="cloud", puffs=4, parts=True)
    assert len(b.path.subpaths()) == 5


def test_bad_names_suggest():
    with pytest.raises(ValueError, match="cloud"):
        dd.bubble_path(0, 0, 10, 10, shape="clowd")


def test_deterministic():
    a = dd.bubble_path(100, 100, 150, 100, to=(200, 260), shape="cloud", seed=3).svg()
    b = dd.bubble_path(100, 100, 150, 100, to=(200, 260), shape="cloud", seed=3).svg()
    assert a == b


def test_draws_and_sizes_to_text():
    p = dd.Canvas(400, 300)
    p.background(255)
    p.fill(255)
    p.stroke(0)
    p.text_size(20)
    b = p.bubble(200, 120, to=(300, 280), text="Hello there, friend!", shadow=True)
    assert b.w > p.text_width("Hello there, friend!")
    a = p.numpy()
    assert (a[..., 0] < 0.3).mean() > 0.005  # outline and words were drawn
    with pytest.raises(ValueError):
        p.bubble(10, 10)


def test_text_centered_in_ellipse():
    p = dd.Canvas(400, 300)
    p.background(255)
    p.no_stroke()
    p.fill(255)
    p.text_size(28)
    p.bubble(200, 150, 300, 180, text="straight wedge", text_fill=0)
    rows = np.where(p.numpy()[..., 0].min(1) < 0.5)[0]
    assert abs((rows.min() + rows.max()) / 2 - 150) < 6


def test_negative_chat_bend_keeps_one_outline():
    b = dd.bubble_path(0, 0, 180, 100, to=(0, 200), tail="chat", bend=-0.12)
    assert len(b.subpaths()) == 1


@pytest.mark.parametrize("to,gap", [((-90, -76), 10), ((-44, -37), 0)])
def test_first_puff_clears_the_body_and_trail_stops_at_tip(to, gap):
    b = dd.bubble_path(0, 0, 180, 100, to=to, shape="cloud", gap=gap, parts=True)
    for puff in b.tails[0].subpaths():
        assert b.body.intersect(puff).area() == pytest.approx(0, abs=1e-3)
    d = (to[0] ** 2 + to[1] ** 2) ** 0.5
    ux, uy = to[0] / d, to[1] / d
    x, y, w, h = b.tails[0].bounds()
    far = max((cx * ux + cy * uy) for cx in (x, x + w) for cy in (y, y + h))
    assert far <= d - gap + 4  # the last puff ends near the stopping point


def test_puffs_leave_the_body_alone():
    b = dd.bubble_path(0, 0, 180, 100, to=(150, 150), shape="cloud", puffs=3, parts=True)
    assert len(b.body.subpaths()) == 1
    assert len(b.path.subpaths()) == 4


@pytest.mark.parametrize("to", [(10, 70), (95, 95)])
def test_zigzag_stays_one_outline(to):
    b = dd.bubble_path(0, 0, 180, 100, to=to, shape="rect", tail="zigzag")
    assert len(b.subpaths()) == 1


def test_text_color_follows_stroke_with_custom_maxima():
    p = dd.Canvas(300, 200)
    p.background(255)
    p.color_mode(dd.RGB, 1)
    p.stroke(1, 0, 0)
    p.fill(1)
    p.text_size(30)
    p.bubble(150, 100, 260, 160, text="RED")
    inner = p.numpy()[70:130, 90:210]
    assert ((inner[..., 0] > 0.7) & (inner[..., 1] < 0.3)).mean() > 0.01


def test_text_color_follows_stroke_in_hsb():
    p = dd.Canvas(300, 200)
    p.background(255)
    p.color_mode(dd.HSB)
    p.stroke(0, 100, 100)  # red
    p.fill(0, 0, 100)
    p.text_size(30)
    p.bubble(150, 100, 260, 160, text="RED")
    a = p.numpy()
    inner = a[70:130, 90:210]
    reds = (inner[..., 0] > 0.7) & (inner[..., 1] < 0.3) & (inner[..., 2] < 0.3)
    assert reds.mean() > 0.01


def test_burst_single_puff_clears_the_body():
    b = dd.bubble_path(0, 0, 180, 100, to=(70, -65), shape="burst", tail="thought", puffs=1, parts=True)
    assert b.body.intersect(b.tails[0]).area() == pytest.approx(0, abs=1e-3)


def test_zigzag_toward_a_corner_stays_one_outline():
    b = dd.bubble_path(0, 0, 180, 100, to=(97, 78), shape="rect", tail="zigzag")
    assert len(b.subpaths()) == 1
