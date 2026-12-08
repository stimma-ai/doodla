"""Motion: frames rendered independently at 1/24 s steps play back smoothly.

Each kind is rendered as a 24-frame clip. Between consecutive frames no pixel may
change by more than a small bound, no change may be unexplained by motion of at most
a couple of pixels (content cannot appear from nothing), and no frame may differ from
its neighbors much more than they differ from each other (no pops).
"""

import numpy as np
import pytest

import doodla as dd

FPS = 24
FRAMES = 24
PX = 96


def _smoke(sources, **kw):
    return lambda layer, t: layer.smoke(sources=sources, t=t, **kw)


# name: (draw(layer, t), first frame time, largest per-pixel change, motion radius in px).
# The rolling ring has a crisp rim that travels about a pixel per frame, so its
# per-pixel bound is larger; the unexplained-change check still catches any pop.
CLIPS = {
    "wisps": (_smoke([(50, 95)], kind="wisps"), 2.0, 0.3, 2),
    "billows": (_smoke([(50, 95)], kind="billows"), 2.0, 0.25, 2),
    "steam": (_smoke([dd.smoke_ring((50, 80), 12, radius_y=3)], kind="steam"), 2.0, 0.12, 2),
    "fog": (lambda layer, t: layer.fog(kind="mist", light_position=(50, -10), dust=0.5, t=t), 2.0, 0.08, 1),
    "clouds": (lambda layer, t: layer.clouds(coverage=0.6, t=t), 2.0, 0.05, 1),
    "vortex ring": (
        _smoke([dd.smoke_ring((50, 86), 6, radius_y=2, size=3, start=0.0, stop=0.25, roll=1.0)], kind="wisps"),
        0.6,
        0.6,
        3,
    ),
}


def _clip(draw, t0):
    frames = []
    for i in range(FRAMES):
        layer = dd.Layer(100, 100, density=PX / 100)
        draw(layer, t0 + i / FPS)
        frames.append(layer.numpy(premultiplied=True))
    return frames


def _neighborhood(a, r):
    """Per-pixel min and max over a (2r+1)^2 window."""
    pad = np.pad(a, ((r, r), (r, r), (0, 0)), mode="edge")
    h, w = a.shape[:2]
    lo = np.full_like(a, np.inf)
    hi = np.full_like(a, -np.inf)
    for dy in range(2 * r + 1):
        for dx in range(2 * r + 1):
            s = pad[dy:dy + h, dx:dx + w]
            lo = np.minimum(lo, s)
            hi = np.maximum(hi, s)
    return lo, hi


def _unexplained(a, b, r):
    """How far a pixel of one frame lies outside the range of values near it in the
    other: zero for content that moved by up to `r` pixels."""
    worst = 0.0
    for x, y in ((a, b), (b, a)):
        lo, hi = _neighborhood(x, r)
        worst = max(worst, float(np.maximum(y - hi, lo - y).max()))
    return worst


@pytest.mark.parametrize("name", list(CLIPS))
def test_smoke_clip_plays_smoothly(name):
    draw, t0, bound, radius = CLIPS[name]
    frames = _clip(draw, t0)
    assert all(np.isfinite(f).all() for f in frames)
    steps = [np.abs(a - b) for a, b in zip(frames, frames[1:])]
    biggest = max(float(s.max()) for s in steps)
    assert biggest < bound, f"{name}: a pixel changed by {biggest:.3f} between frames (limit {bound})"
    assert max(float(s.mean()) for s in steps) > 0, f"{name}: nothing moves"
    unexplained = max(_unexplained(a, b, radius) for a, b in zip(frames, frames[1:]))
    assert unexplained < 0.12, f"{name}: a change of {unexplained:.3f} is not explained by motion"
    mean = np.array([float(s.mean()) for s in steps])
    assert mean.max() < 2.0 * np.median(mean), f"{name}: one frame step is much larger than the rest: {mean}"
    for i in range(1, FRAMES - 1):
        across = float(np.abs(frames[i - 1] - frames[i + 1]).mean())
        assert mean[i - 1] + mean[i] < 1.6 * across + 1e-6, f"{name}: frame {i} pops out of its neighbors"


def _alpha(t, **kw):
    layer = dd.Layer(96, 96, density=1)
    layer.smoke(t=t, **kw)
    return layer.numpy(premultiplied=True)[..., 3]


def test_texture_phase_moves_continuously():
    kw = dict(sources=(48, 70), seed=2, scale=80, rise=20, life=0.2, turbulence=0, puff=0, texture=1, spread=0, size=6)
    assert np.abs(_alpha(0.699999, **kw) - _alpha(0.700001, **kw)).max() < 1e-3


@pytest.mark.parametrize("t", [4.0, 3.0 + 2 / 3, 2.5])
def test_turbulent_plume_has_no_jumps_between_close_times(t):
    kw = dict(sources=dd.smoke_point((48, 90), start=0), kind="billows", scale=16, rise=24, detail=0, seed=2)
    assert np.abs(_alpha(t - 1e-6, **kw) - _alpha(t + 1e-6, **kw)).max() < 0.02


def test_short_puff_survives_large_timestamps():
    def peak(b):
        src = dd.smoke_point((48, 70), start=b + 0.01, stop=b + 0.02, emission=3, size=5)
        return _alpha(b + 0.1, sources=src, rise=20, spread=0, puff=0, turbulence=0, texture=0).max()

    assert peak(0.0) > 0.1
    assert abs(peak(999999.0) - peak(0.0)) < 1e-3
