"""Valid but extreme arguments fail fast with a clear message instead of running away."""

import math
import time

import numpy as np
import pytest

import doodla as dd

INCH = 100.0


def bath(**kw):
    return dd.marble_bath(width=200, height=200, _inch=INCH, _seed=1, **kw)


def test_huge_finite_weights_keep_their_proportions():
    t0 = time.perf_counter()
    b = dd.marble_bath(colors=["red", "blue"], weights=[1e35, 2e35], width=50, height=50)
    b.sprinkle(x=0, y=0, width=50, height=50, radius=0.5, variation=0, coverage=1, order="sequence")
    assert abs(b.info()["drops"] - 3183) <= 1
    b2 = dd.marble_bath(colors=[("red", 1e300), ("blue", 3e300)], width=50, height=50)
    b2.sprinkle(x=0, y=0, width=50, height=50, radius=2, coverage=1, order="mixed")
    assert time.perf_counter() - t0 < 2.0
    with pytest.raises(ValueError, match="finite"):
        dd.marble_bath(colors=["red", "blue"], weights=[1.0, math.inf])


def test_sprinkle_keeps_the_planned_count():
    b = dd.marble_bath(width=5, height=5)
    b.sprinkle(x=0, y=0, width=5, height=5, radius=1, variation=0, coverage=math.pi / 25)
    assert b.info()["drops"] == 1


def test_sprinkle_that_would_need_too_many_drops_is_refused():
    b = bath()
    with pytest.raises(ValueError, match="drops"):
        b.sprinkle(radius=0.001, coverage=1)
    assert b.info()["drops"] == 0


def test_thin_long_strokes_are_refused_before_any_work():
    b = bath()
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="pushes"):
        b.stylus([(0, 0), (1_000_000, 0)], width=0)
    with pytest.raises(ValueError, match="pushes"):
        b.spiral(x=0, y=0, radius=1_000_000, turns=1, width=0)
    assert time.perf_counter() - t0 < 1.0
    assert b.info()["steps"] == 0


def test_french_curl_on_a_tiny_inch_is_refused():
    t0 = time.perf_counter()
    with pytest.raises(ValueError, match="curls"):
        dd.Layer(1, 1).marble(pattern="french_curl", scale=0.05, _inch=0.0001)
    assert time.perf_counter() - t0 < 1.0


def test_preview_checks_its_size_before_allocating():
    with pytest.raises(ValueError, match="pixels"):
        dd.marble_bath(width=1, height=10_000_000).preview()
    with pytest.raises(ValueError, match="positive size"):
        dd.marble_bath(width=0, height=5).preview()
    with pytest.raises(ValueError, match="width"):
        bath().preview(width=0)
    assert bath().preview(width=16).numpy().shape == (16, 16, 4)


def test_transfer_fields_must_hold_finite_samples():
    def lay():
        return dd.Layer(4, 4, density=1)

    with pytest.raises(ValueError, match="tooth"):
        lay().marble(bath(ground="gray"), tooth=dd.Field(np.empty((1, 0), np.float32)))
    with pytest.raises(ValueError, match="absorbency"):
        lay().marble(bath(ground="gray"), absorbency=dd.Field(np.full((1, 1), np.nan, np.float32)))


def test_ink_table_is_bounded():
    with pytest.raises(ValueError, match="colors"):
        dd.marble_bath(colors=[f"#{i:06x}" for i in range(65537)])
    b = bath()
    with pytest.raises(ValueError, match="inks"):
        for i in range(5000):
            b.drop(x=1, y=1, radius=1, color=f"#{i:06x}")
    # Every ink that went in is still itself: the last of the 4096 is drop 4090's.
    inks = b.info()["inks"]
    assert len(inks) == 4096
    np.testing.assert_allclose(tuple(inks[-1])[:3], (0, 0x0f, 0xfa), atol=1e-3)


def test_unrepresentable_coordinates_and_angles_are_refused():
    with pytest.raises(ValueError, match="between"):
        bath().drop(x=1e40, y=0, radius=1)
    with pytest.raises(ValueError, match="between"):
        dd.marble_bath(ground="gray").rock(angle=1e40)
    with pytest.raises(ValueError, match="finite"):
        bath().stylus([(0, 0), (1e40, 0)])
