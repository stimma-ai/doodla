"""Region renders of marbling have exactly the pixels of the same area of a full render,
and stay fast: every marble op declares a local reach."""

import numpy as np
import pytest

import doodla as dd


def _region_matches(prog, region, density=1.0, tol=0.0):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x, y, w, h = region
    x0, y0 = int(np.floor(x * density)), int(np.floor(y * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol, rtol=0)
    # A local reach renders the region with its usual margin, never the whole document.
    assert part.timings.get("region_passes", 1) == 1
    return got


@dd.program(size=(256, 256), inch=25.6)
def named_stone(p, seed: int = 7):
    p.marble(pattern="stone", variation=0, opacity=1)


@dd.program(size=(256, 256), inch=25.6)
def named_stone_bath(p, seed: int = 7):
    p.marble(dd.marble_bath().pattern("stone"), variation=0, opacity=1)


@pytest.mark.parametrize("prog", [named_stone, named_stone_bath])
def test_named_pattern_is_laid_out_on_the_document_not_the_region(prog):
    _region_matches(prog, (90, 90, 16, 16))


@dd.program(size=(200, 220))
def rocked(p, seed: int = 7):
    b = dd.marble_bath(width=200, height=220, _inch=20, seed=7).pattern("stone").rock(spacing=3.1)
    p.marble(b, variation=0, opacity=1)


def test_fractional_density_samples_the_document_grid():
    _region_matches(rocked, (90, 90, 16, 16), density=1.3)


@pytest.mark.parametrize("pattern", ["nonpareil", "peacock", "french_curl", "spanish_wave", "tiger_eye",
                                     "suminagashi"])
def test_every_kind_of_pattern_matches_with_the_full_look(pattern):
    @dd.program(size=(300, 200), inch=40)
    def prog(p, seed: int = 3):
        p.background(240)
        g = p.layer("marbled")
        g.marble(pattern=pattern, veins=0.4)

    _region_matches(prog, (150, 70, 40, 30), density=1.7)
    _region_matches(prog, (0, 0, 30, 30), density=1.7)
