"""The common jobs are one call each with good defaults (the examples in the op docs)."""

import numpy as np
import pytest

import doodla as dd


def _canvas():
    c = dd.Canvas(1000, 1000, density=0.1)
    c.background(20)
    return c


JOBS = {
    "steam from a cup": lambda p: p.smoke(sources=dd.smoke_ring((500, 640), 120, radius_y=20), kind="steam", t=2.0),
    "smoke from text": lambda p: p.smoke(sources=p.text_paths("FIRE", 500, 700), t=2.0),
    "fog over a scene": lambda p: p.fog(t=2.0),
    "clouds in a sky": lambda p: p.clouds(t=2.0),
    "a smoke ring": lambda p: p.smoke(sources=dd.smoke_ring((500, 800), 60, radius_y=18, roll=1, start=0), t=1.5),
}


@pytest.mark.parametrize("job", list(JOBS))
def test_smoke_common_job_is_one_call(job):
    layer = dd.Layer(1000, 1000, density=0.1)
    JOBS[job](_canvas())
    if job == "smoke from text":
        layer = _canvas()
    JOBS[job](layer)
    a = layer.numpy()[..., 3]
    assert np.isfinite(a).all()
    assert a.max() > 0.15, f"{job}: too faint ({a.max():.3f})"


def test_text_smoke_is_a_light_veil_not_a_wall():
    c = dd.Canvas(1000, 1000, density=0.1)
    c.text_size(250)
    c.smoke(sources=c.text_paths("SMOKE", 100, 760), t=2.5)
    a = c.numpy()[..., 3]
    assert 0.05 < a.mean() < 0.5


def test_smoke_ring_holds_together():
    layer = dd.Layer(1000, 1000, density=0.2)
    layer.smoke(sources=dd.smoke_ring((500, 800), 60, radius_y=18, roll=1, start=0), t=1.5)
    a = layer.numpy()[..., 3]
    ys, xs = np.nonzero(a > 0.1)
    # One compact rolling ring (about 360 x 160 document units), not torn into scraps.
    assert xs.max() - xs.min() < 100 and ys.max() - ys.min() < 50


@dd.program(size=(200, 200))
def chimney(p, t: float = 0.0):
    p.background(200, 210, 220)
    p.smoke(sources=[(100, 190)], kind="billows", t=t)


def test_frame_sequence_to_numbered_pngs(tmp_path):
    for i in range(3):
        dd.render(chimney, t=i / 24, width=64).save(str(tmp_path / f"frame_{i:03d}.png"))
    assert sorted(f.name for f in tmp_path.iterdir()) == ["frame_000.png", "frame_001.png", "frame_002.png"]


@pytest.mark.parametrize("draw", [
    lambda l: l.clouds(coverage=0.6, seed=3),
    lambda l: l.clouds(kind="cirrus", coverage=0.6, seed=3),
    lambda l: l.fog(kind="mist", patchiness=0.9, seed=3),
])
def test_atmosphere_preview_matches_final(draw):
    """Band-limited noise: a half-density preview is the final averaged down, with the
    same amount of variation (not a busier or calmer texture)."""

    def render(d):
        layer = dd.Layer(200, 200, density=d)
        draw(layer)
        return layer.numpy(premultiplied=True)

    lo, hi = render(0.5), render(1.0)
    down = hi.reshape(100, 2, 100, 2, 4).mean(axis=(1, 3))
    assert np.abs(lo - down).mean() < 0.006
    assert abs(lo[..., 3].std() / down[..., 3].std() - 1) < 0.05
