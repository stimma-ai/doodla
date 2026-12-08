"""Reproductions of review findings: resource bounds, alpha, angles, empty input, density."""

import time

import numpy as np
import pytest

import doodla as dd


def _flat(n, rgba, density=1.0):
    a = np.zeros((n, n, 4), np.float32)
    a[...] = rgba
    return dd.Layer.from_numpy(a, density=density)


def test_caustics_through_a_huge_thickness_stay_bounded():
    lay = _flat(512, (0.5, 0.5, 0.5, 1.0))
    t0 = time.perf_counter()
    lay.glass(height=dd.ramp(like=lay) * 512, thickness=1_000_000, caustics=1)
    assert time.perf_counter() - t0 < 20
    assert np.isfinite(lay.numpy()).all()


def test_late_wet_glass_frames_are_quick():
    lay = _flat(256, (0.3, 0.4, 0.5, 1.0))
    t0 = time.perf_counter()
    lay.wet_glass(drop_radius=4, drops=1, trails=1, t=1_000_000)
    assert time.perf_counter() - t0 < 5
    assert np.isfinite(lay.numpy()).all()


def test_a_frost_field_beyond_its_range_is_refused():
    lay = _flat(8, (0.5, 0.5, 0.5, 1.0))
    with pytest.raises(ValueError, match="frost"):
        lay.glass(surface="clear", frost=dd.ramp(like=lay) * 1e22)


def _half_transparent():
    a = np.zeros((32, 64, 4), np.float32)
    a[:, 32:] = 1.0
    return dd.Layer.from_numpy(a)


def test_dispersion_keeps_pixels_valid_premultiplied():
    lay = _half_transparent()
    lay.glass(height=dd.ramp(like=lay) * 32, thickness=30, ior=1.5, dispersion=2, reflection=0, edges=0, frost=0)
    px = lay.numpy(premultiplied=True)
    assert np.isfinite(px).all()
    # No color without coverage: every channel stays within its pixel's alpha.
    assert (px[..., :3] <= px[..., 3:4] + 1e-4).all()


def test_reflections_over_transparency_carry_their_coverage():
    lay = dd.Layer(8, 8)
    lay.glass(surface="clear", environment="sky")
    px = lay.numpy(premultiplied=True)
    assert (px[..., :3] <= px[..., 3:4] + 1e-4).all()


def test_any_finite_angle_works():
    for op, kw in (("glass", {"surface": "clear", "light_angle": 1e40}), ("water", {"angle": 1e40}),
                   ("heat_haze", {"rise": 1e40})):
        lay = _flat(16, (0.5, 0.5, 0.5, 1.0))
        getattr(lay, op)(**kw)
        assert np.isfinite(lay.numpy()).all(), op


def test_empty_shapes_are_refused():
    with pytest.raises(ValueError):
        dd.Layer(8, 8).glass_shape(dd.Layer.from_numpy(np.zeros((0, 8, 4), np.float32)))


def test_too_many_ripple_points_are_refused():
    lay = _flat(64, (0.5, 0.5, 0.5, 1.0))
    with pytest.raises(ValueError, match="points"):
        lay.water(points=[(32, 32)] * 100_000, waves=0, ripple=128, caustics=0)
    big = _flat(1024, (0.5, 0.5, 0.5, 1.0))
    with pytest.raises(ValueError, match="ring work"):
        big.water(points=[(512, 512)] * 9_000, waves=0, ripple=128, caustics=0, t=100)


def test_caustics_light_the_page_beside_the_glass():
    # Thick glass focuses light past its own outline; that light must reach the page there.
    def bar(c):
        lay = _flat(128, (0.5, 0.5, 0.5, 1.0))
        f = np.zeros((128, 128), np.float32)
        f[20:108, 58:70] = 1
        lay.glass_shape(dd.Field(f, extent=(0.0, 0.0, 128.0, 128.0)), reflection=0, shadow=0, caustics=c,
                        light_elevation="60deg", thickness=200)
        return lay.numpy()

    off, on = bar(0), bar(1)
    outside = np.ones((128, 128), bool)
    outside[18:110, 56:72] = False
    assert np.abs(on - off)[outside].max() > 0.05


def test_frost_veil_is_the_same_at_every_density():
    vals = []
    for d in (1.0, 2.0):
        lay = _flat(int(64 * d), (128 / 255, 128 / 255, 128 / 255, 1.0), density=d)
        lay.glass(surface="clear", frost=0.2, reflection=0, ior=1, edges=0)
        vals.append(lay.numpy()[int(32 * d), int(32 * d), 0])
    assert abs(vals[0] - vals[1]) < 2e-3


def test_untouched_white_stays_white():
    for alpha in (1.0, 0.25):
        lay = _flat(16, (1.0, 1.0, 1.0, alpha))
        lay.heat_haze(strength=0)
        px = lay.numpy()
        assert abs(px[8, 8, 0] - 1.0) < 1e-3 and abs(px[8, 8, 3] - alpha) < 1e-3, alpha


def test_zero_depth_reeds_are_flat():
    lo, hi = dd.glass_surface(surface="reeded", depth=0, scale=40, irregularity=0, extent=(80, 80), density=1).min_max()
    assert lo == hi == 0


def test_linear_light_can_be_turned_off():
    a = _flat(32, (0.2, 0.6, 0.9, 1.0))
    b = _flat(32, (0.2, 0.6, 0.9, 1.0))
    a.glass(surface="frosted")
    b.glass(surface="frosted", linear=False)
    assert np.isfinite(b.numpy()).all()
    assert np.abs(a.numpy() - b.numpy()).max() > 1e-3
