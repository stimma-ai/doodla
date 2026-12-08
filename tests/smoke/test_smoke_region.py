"""A region render of smoke, fog and clouds has exactly the pixels of the full render."""

import numpy as np
import pytest

import doodla as dd


def _region_matches(prog, region, density=1.0, tol=1e-5):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x, y, w, h = region
    x0, y0 = int(np.floor(x * density)), int(np.floor(y * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)
    return got


@dd.program(size=(384, 384))
def plume(p):
    p.background(20)
    p.smoke(sources=[dd.smoke_point((160, 270), size=12), dd.smoke_ring((250, 330), 20, roll=1.0)], t=2.5,
            kind="billows")


@dd.program(size=(384, 384))
def sky(p):
    p.background(80, 120, 200)
    p.clouds(scale=350, coverage=0.85, seed=2)


@dd.program(size=(768, 768))
def mist(p):
    p.background(30)
    p.fog(kind="mist", scale=12, patchiness=1, seed=2)


WALL = np.zeros((384, 384), np.float32)
WALL[50:145] = 1.0


@dd.program(size=(384, 384))
def shafts(p):
    p.background(10)
    p.fog(kind="mist", density=0.3, patchiness=0, light_position=(196, 0),
          occluder=dd.Field(WALL, extent=(0, 0, 384, 384)), dust=0.5, seed=2)


@pytest.mark.parametrize("prog, region", [
    (plume, (146, 180, 32, 32)),
    (plume, (230, 250, 40, 24)),
    (sky, (146, 146, 40, 32)),
    (mist, (300, 341, 32, 32)),
    (shafts, (180, 250, 32, 32)),
])
def test_smoke_region_matches_full_render(prog, region):
    got = _region_matches(prog, region)
    assert got[..., 3].max() > 0.5


def test_smoke_region_at_another_density():
    _region_matches(mist, (101, 57, 30, 20), density=1.5)
    _region_matches(plume, (150, 200, 30, 20), density=0.75)
