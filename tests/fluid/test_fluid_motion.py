"""Frames of motion: a pour, a drip and a splatter settling, 24 frames 1/24 s apart."""

import numpy as np
import pytest

import doodla as dd

FPS = 24


def scene(kind):
    layer = dd.Layer(120, 120, density=1)
    if kind == "pour":
        f = dd.fluid(like=layer, absorbency=0, roughness=0.1)
        f.pour([[40, 40], [80, 70]], volume_ml=0.6, duration=1.0, color=["#c0392b", "#f5f0e1"], cycles=2, wait=False,
               seed=1)
    elif kind == "drip":
        f = dd.fluid(like=layer, absorbency=0, roughness=0.2)
        f.drip([[15, 20], [105, 22]], width=10, color="#b5172b", duration=0, seed=1)
    else:
        f = dd.fluid(like=layer, absorbency=0.3)
        f.splatter((60, 60), diameter=80, energy=0.7, seed=2)
    return f


def frame(f):
    layer = dd.Layer(120, 120, density=1, background=255)
    layer.draw_fluid(f, finish="wet")
    return layer.numpy()[..., :3]


@pytest.mark.parametrize("kind", ["pour", "drip", "splatter"])
def test_frames_agree_whether_stepped_or_run_fresh_and_change_smoothly(kind):
    f = scene(kind)
    frames = []
    for k in range(FPS + 1):
        if k:
            f.run(1 / FPS)
        frames.append(frame(f))
    # A fresh simulation run straight to each time gives the same frame.
    for k in (1, 5, 12, 24):
        g = scene(kind)
        g.run(k / FPS)
        assert np.array_equal(frame(g), frames[k]), f"frame {k}"
    # No pops: no frame changes much more than both of its neighbors. (The first
    # frame of the pour is the stream arriving.)
    change = [float(np.abs(frames[k + 1] - frames[k]).mean()) for k in range(FPS)]
    start = 1 if kind == "pour" else 0
    for k in range(start + 1, FPS - 1):
        assert change[k] <= 4 * max(change[k - 1], change[k + 1]) + 1e-4, (k, change)
    assert max(change[start:]) < 0.05
