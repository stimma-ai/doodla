"""Reaction-diffusion: stable for any valid input, masks that hold, seamless tiles,
pattern blends that reach their ends, and the same pattern at any density."""

import numpy as np
import pytest

import doodla as dd


def F(a, extent=(0, 0, 32, 32)):
    return dd.Field(np.asarray(a, np.float32), extent=extent)


def rd(**kw):
    kw.setdefault("extent", (32, 32))
    return dd.reaction_diffusion(**kw).numpy()


@pytest.mark.parametrize(
    "kw",
    [
        {"feed": F([[1]])},
        {"kill": F([[1]])},
        {"feed": F([[-1]])},
        {"scale": F([[5, 1e30]])},
        {"scale": F([[0, -5]])},
        {"mix": F([[-3, 7]]), "pattern2": "coral"},
    ],
)
def test_field_coefficients_stay_finite(kw):
    a = rd(steps=64, output="smooth", **kw)
    assert np.isfinite(a).all()
    assert a.min() >= 0 and a.max() <= 1


def test_non_finite_fields_are_refused():
    bad = F([[np.nan, 1]])
    for name in ("feed", "kill", "scale", "mix", "inside"):
        with pytest.raises(ValueError, match="finite"):
            rd(steps=4, **{name: bad})


@pytest.mark.parametrize("feed", [0.0, 0.06, 0.12])
@pytest.mark.parametrize("kill", [0.0, 0.04, 0.08])
@pytest.mark.parametrize("pattern", ["spots", "stripes", "fingerprint"])
def test_solver_is_stable_across_the_parameter_ranges(feed, kill, pattern):
    a = rd(extent=(48, 48), pattern=pattern, feed=feed, kill=kill, scale=8, steps=1500, output="smooth")
    assert np.isfinite(a).all()


def test_nothing_grows_outside_an_empty_mask():
    zero = F(np.zeros((4, 4)))
    a = rd(scale=10, grow_from=[(16, 16)], inside=zero, progress=0)
    assert a.max() == 0
    a = rd(scale=10, grow_from=[(16, 16)], inside=zero, steps=200)
    assert a.max() == 0


def test_a_small_mask_does_not_extend_past_its_extent():
    one = F([[1]], extent=(8, 8, 16, 16))
    a = rd(steps=300, scale=5, seed=1, inside=one)
    out = np.ones_like(a, bool)
    out[8:24, 8:24] = False
    assert a[out].max() == 0
    assert a[~out].max() > 0.5


def test_tiles_without_a_seam():
    a = rd(extent=(23, 19), scale=8, tile=True, seed=2, steps=1200, output="smooth", density=8)
    # Neighbors across the wrap differ about as much as neighbors anywhere else.
    across = np.abs(a[:, 0] - a[:, -1]).mean()
    inside = np.abs(a[:, 1:] - a[:, :-1]).mean()
    assert across < inside * 2.0, (across, inside)
    down = np.abs(a[0] - a[-1]).mean()
    assert down < np.abs(a[1:] - a[:-1]).mean() * 2.0


def test_mix_of_one_is_the_second_pattern():
    a = rd(scale=12, steps=300, seed=5, output="smooth", pattern="stripes", pattern2="maze", mix=1)
    b = rd(scale=12, steps=300, seed=5, output="smooth", pattern="maze")
    np.testing.assert_allclose(a, b, atol=1e-6)


def test_fine_patterns_do_not_alias():
    lo = rd(scale=2, steps=1000, seed=7, density=1)
    hi = rd(scale=2, steps=1000, seed=7, density=4).reshape(32, 4, 32, 4).mean(axis=(1, 3))
    assert np.abs(lo - hi).mean() < 0.05
    assert np.abs(lo - hi).max() < 0.3


@pytest.mark.parametrize("pattern", ["maze", "spots", "stripes"])
def test_same_pattern_at_every_density(pattern):
    lo = rd(extent=(96, 96), pattern=pattern, scale=14, seed=4, density=1)
    for d in (2, 3):
        hi = rd(extent=(96, 96), pattern=pattern, scale=14, seed=4, density=d)
        down = hi.reshape(96, d, 96, d).mean(axis=(1, 3))
        assert np.abs(lo - down).mean() < 0.06, (pattern, d)


def test_grow_from_many_points_is_fast_and_matches_few():
    pts = np.array([(16.0, 16.0)] + [(-50.0, -50.0)] * 200_000, np.float32)
    a = rd(scale=10, grow_from=pts, steps=200)
    b = rd(scale=10, grow_from=[(16, 16)], steps=200)
    np.testing.assert_array_equal(a, b)
