"""Animated glass changes smoothly with t, and a frame depends only on its t."""

import numpy as np
import pytest

import doodla as dd


@dd.program(size=(300, 300))
def scene(p, op: str = "water", t: float = 0.0):
    p.background(40, 60, 90)
    p.no_stroke()
    for i in range(9):
        p.fill((i * 61) % 255, (i * 113) % 255, 200 - i * 17)
        p.rect(i * 31 % 230, i * 47 % 240, 70, 50)
    p.fill(245, 235, 200)
    p.circle(190, 120, 90)
    kw = {"wet_glass": {"trails": 1.0, "drops": 0.7, "seed": 7}, "water": {"points": [(150, 150)]},
          "heat_haze": {"strength": "4mm"}}[op]
    getattr(p, op)(t=t, **kw)


def frames(op, t0, dt=1 / 60, n=10):
    return [dd.render(scene, density=1, facts=False, props={"op": op, "t": t0 + i * dt}).numpy() for i in range(n)]


def block_max(d, k=8):
    h, w = d.shape[0] // k * k, d.shape[1] // k * k
    return d[:h, :w].reshape(h // k, k, w // k, k).mean((1, 3)).max()


@pytest.mark.parametrize("op,t0", [("wet_glass", 1.0), ("wet_glass", 2.5), ("water", 0.5), ("heat_haze", 0.5)])
def test_frames_change_smoothly(op, t0):
    fr = frames(op, t0)
    steps = [np.abs(a - b)[..., :3].mean(-1) for a, b in zip(fr, fr[1:])]
    means = np.array([s.mean() for s in steps])
    blocks = np.array([block_max(s) for s in steps])
    assert means.min() > 0, "the picture moves"
    # No frame jumps: no step is much larger than the steps on either side of it,
    # over the whole picture or in any small block of it.
    for s in (means, blocks):
        for i in range(len(s)):
            around = max(s[max(i - 1, 0)], s[min(i + 1, len(s) - 1)]) if 0 < i < len(s) - 1 else \
                s[1] if i == 0 else s[-2]
            assert s[i] <= 2.0 * around, (i, s)


@pytest.mark.parametrize("op", ["wet_glass", "water", "heat_haze"])
def test_a_frame_is_the_same_however_it_is_reached(op):
    fresh = dd.render(scene, density=1, facts=False, props={"op": op, "t": 0.75}).numpy()
    for t in (0.0, 2.0, 0.7):
        dd.render(scene, density=1, facts=False, props={"op": op, "t": t})
    again = dd.render(scene, density=1, facts=False, props={"op": op, "t": 0.75}).numpy()
    assert np.array_equal(fresh, again)
