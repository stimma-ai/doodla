"""Ops called on a canvas follow its transform, as every p5 verb does.

Each case draws the same thing twice: once inside a transform, once with the
coordinates, lengths and angles the transform maps them to. The pictures must
match, so the op honored translate, rotate and scale.
"""

from __future__ import annotations

import math

import numpy as np
import pytest

import doodla as dd

SIZE = 160

TRANSFORMS = {
    "translate": [("translate", (60, 70))],
    "rotate": [("translate", (80, 80)), ("rotate", (math.pi / 2,))],
    "scale": [("translate", (20, 30)), ("scale", (2.0,))],
}


def _photo():
    g = dd.Canvas(40, 24, density=1)
    g.background(200, 40, 40)
    g.fill(30, 30, 200)
    g.no_stroke()
    g.rect(0, 0, 20, 12)
    return g


def _matrix(steps):
    c = dd.Canvas(4, 4)
    for name, args in steps:
        getattr(c, name)(*args)
    return c.get_matrix()


# Each case: draw(c, at, k, turn): ``at(x, y)`` maps a point, ``k`` a length and
# ``turn`` is added to an angle, so the same call can be made with or without a transform.
def _pen(c, at, k, turn):
    c.pen([at(10, 10), at(40, 14), at(50, 30)], tip_width=2 * k, nib="fine", seed=1)


def _brush(c, at, k, turn):
    c.brush([at(10, 10), at(45, 20)], tip_width=5 * k, seed=1)


def _wash(c, at, k, turn):
    c.wash([at(10, 10), at(40, 10), at(40, 30), at(10, 30)], seed=1)


def _hatch(c, at, k, turn):
    c.hatch([at(10, 10), at(40, 10), at(40, 30), at(10, 30)], spacing=4 * k, tip_width=0.8 * k, angle=0.3 + turn,
            seed=1)


def _branches(c, at, k, turn):
    c.draw_branches([np.array([at(10, 20), at(30, 22), at(50, 20)])], width=2 * k, leaves=0)


def _photo_op(c, at, k, turn):
    x, y = at(30, 20)
    c.place_photo(_photo(), center=(x, y), width=40 * k, angle=turn, shadow="none")


def _emboss(c, at, k, turn):
    # Relief ops take their shape as a picture, which is drawn through the transform.
    g = dd.Canvas(SIZE, SIZE, density=1)
    g.fill(255)
    g.no_stroke()
    g.begin_shape()
    for pt in (at(10, 10), at(40, 10), at(40, 30), at(10, 30)):
        g.vertex(*pt)
    g.end_shape(g.CLOSE)
    c.emboss(g, depth=2 * k)


CASES = [("pen", _pen), ("brush", _brush), ("wash", _wash), ("hatch", _hatch), ("draw_branches", _branches),
         ("place_photo", _photo_op)]


def _pair(draw, steps, background=255):
    a, b, cc, d, e, f = _matrix(steps)
    k = math.sqrt(abs(a * d - b * cc))
    turn = math.atan2(b, a)
    under = dd.Canvas(SIZE, SIZE, density=1, background=background)
    under.push()
    for name, args in steps:
        getattr(under, name)(*args)
    draw(under, lambda x, y: (x, y), 1.0, 0.0)
    under.pop()
    mapped = dd.Canvas(SIZE, SIZE, density=1, background=background)
    draw(mapped, lambda x, y: (a * x + cc * y + e, b * x + d * y + f), k, turn)
    return under.numpy(), mapped.numpy()


def _ink_box(px, background=1.0):
    ink = np.abs(px[..., :3] - background).max(-1) > 0.06
    ys, xs = np.nonzero(ink)
    return (xs.min(), ys.min(), xs.max(), ys.max()) if xs.size else None


@pytest.mark.parametrize("tname", list(TRANSFORMS))
@pytest.mark.parametrize("name,draw", CASES, ids=[c[0] for c in CASES])
def test_ops_follow_the_canvas_transform(name, draw, tname):
    under, mapped = _pair(draw, TRANSFORMS[tname])
    box_u, box_m = _ink_box(under), _ink_box(mapped)
    assert box_u is not None, f"{name} drew nothing under {tname}"
    assert np.allclose(box_u, box_m, atol=2), f"{name} under {tname}: {box_u} vs mapped {box_m}"


@pytest.mark.parametrize("tname", list(TRANSFORMS))
def test_relief_shape_layer_follows_the_transform(tname):
    # The shape is drawn in its own coordinates under the transform, and pre-mapped
    # without one: the relief must land in the same place.
    steps = TRANSFORMS[tname]
    under = dd.Canvas(SIZE, SIZE, density=1, background=200)
    under.push()
    for n, args in steps:
        getattr(under, n)(*args)
    _emboss(under, lambda x, y: (x, y), 1.0, 0.0)
    under.pop()
    a, b, cc, d, e, f = _matrix(steps)
    mapped = dd.Canvas(SIZE, SIZE, density=1, background=200)
    _emboss(mapped, lambda x, y: (a * x + cc * y + e, b * x + d * y + f), 1.0, 0.0)
    bu, bm = _ink_box(under.numpy(), 200 / 255), _ink_box(mapped.numpy(), 200 / 255)
    assert bu is not None
    assert np.allclose(bu, bm, atol=3), (bu, bm)


def test_pen_notes_do_not_pile_up_in_the_corner():
    c = dd.Canvas(200, 200, density=1, background=255)
    for i in range(3):
        c.push()
        c.translate(30 + 50 * i, 120)
        c.rotate(-0.2)
        c.pen(dd.vector_text("note", 0, 0, font_size=14, style="script"), tip_width=1.2)
        c.pop()
    box = _ink_box(c.numpy())
    assert box[0] > 25 and box[1] > 80, f"notes landed at {box}, not where the transforms put them"


@pytest.mark.parametrize("tname", list(TRANSFORMS))
@pytest.mark.parametrize("verb", ["text", "text_on_circle", "handwrite"])
def test_text_ops_follow_the_transform(tname, verb):
    def draw(c):
        c.fill(0)
        c.no_stroke()
        c.text_size(14)
        if verb == "text":
            c.text("Abc", 10, 30)
        elif verb == "text_on_circle":
            c.text_on_circle("ABCDEF", (30, 30), 18)
        else:
            c.handwrite("abc", 10, 30, font_size=14)

    plain = dd.Canvas(SIZE, SIZE, density=1, background=255)
    draw(plain)
    x0, y0, x1, y1 = _ink_box(plain.numpy())
    a, b, cc, d, e, f = _matrix(TRANSFORMS[tname])
    pts = [(a * x + cc * y + e, b * x + d * y + f) for x in (x0, x1 + 1) for y in (y0, y1 + 1)]
    want = (min(p[0] for p in pts), min(p[1] for p in pts), max(p[0] for p in pts) - 1, max(p[1] for p in pts) - 1)
    moved = dd.Canvas(SIZE, SIZE, density=1, background=255)
    for n, args in TRANSFORMS[tname]:
        getattr(moved, n)(*args)
    draw(moved)
    assert np.allclose(_ink_box(moved.numpy()), want, atol=3), (_ink_box(moved.numpy()), want)


def test_full_layer_filters_ignore_the_transform():
    a = dd.Canvas(64, 64, density=1, background=255)
    a.fill(0)
    a.rect(20, 20, 20, 20)
    b = dd.Layer.copy(a)
    a.translate(30, 30)
    a.rotate(1.0)
    a.blur(3)
    b.blur(3)
    assert np.abs(a.numpy() - b.numpy()).max() < 1e-6


def test_transform_roles_come_from_the_schema():
    from doodla import _ops, _transform

    specs = {s["name"]: s for s in _ops.ops()}
    for name in ("pen", "brush", "wash", "hatch", "draw_branches", "place_photo", "emboss", "tape", "neon_tube"):
        assert _transform.roles(specs[name]) is not None, name
    for name in ("blur", "paper", "text", "letterpress"):
        assert _transform.roles(specs[name]) is None, name
