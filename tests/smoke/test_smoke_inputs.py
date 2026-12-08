"""Smoke, fog and clouds stay bounded, finite and correctly premultiplied on odd input."""

import numpy as np
import pytest

import doodla as dd


def _layer(px=96):
    return dd.Layer(px, px, density=1)


def _finite(layer):
    px = layer.numpy(premultiplied=True)
    assert np.isfinite(px).all()
    return px


def test_far_off_emitter_does_not_allocate_a_huge_wind_grid():
    layer = dd.Layer(64, 64, density=1)
    layer.smoke(sources=(1e8, 32))
    assert _finite(layer)[..., 3].max() == 0.0
    with pytest.raises(ValueError):
        layer.smoke(sources=(1e13, 32))


def test_narrow_area_extent_is_cheap_and_finite():
    f = dd.Field(np.ones((4, 4), np.float32), extent=(0, 0, 4, 1e-12))
    layer = _layer()
    layer.smoke(sources=dd.smoke_area(f, size=1))
    _finite(layer)


@pytest.mark.parametrize("call", [
    lambda l: l.fog(light_position=(1e8, 48)),
    lambda l: l.clouds(light_angle=1e100),
    lambda l: l.smoke(sources=(48, 90), light_angle=1e100),
])
def test_extreme_finite_arguments_give_finite_pixels(call):
    layer = _layer()
    call(layer)
    _finite(layer)


def test_raw_source_dict_gets_the_constructor_ranges():
    with pytest.raises(ValueError):
        _layer().smoke(sources=dict(type="point", x=48, y=90, amount=1e100))


def test_bad_fields_are_rejected_not_crashed_on():
    with pytest.raises(ValueError):
        _layer().smoke(sources=(48, 90), obstacle=dd.Field(np.empty((0, 1), np.float32)))
    with pytest.raises(ValueError):
        _layer().fog(occluder=dd.Field(np.full((1, 1), np.nan, np.float32), extent=(0, 0, 96, 96)), light_position=(48, 0))


def test_source_counts_are_bounded():
    with pytest.raises(ValueError):
        _layer().smoke(sources=[(48, 70)] * 100_000)


def test_no_light_without_coverage():
    layer = _layer()
    layer.fog(kind="mist", density=0, light_position=(48, 48))
    assert np.abs(layer.numpy(premultiplied=True)).max() == 0.0

    # Thin backlit smoke: whatever light it adds comes with its coverage.
    layer = _layer()
    layer.smoke(sources=(48, 70), opacity=1e-8, backlight=4, backlight_position=(48, 69), turbulence=0)
    px = layer.numpy(premultiplied=True)
    rgb, a = px[..., :3].max(axis=2), px[..., 3]
    assert not ((rgb > 0) & (a <= 0)).any()


def test_lit_fog_and_dust_keep_light_with_coverage():
    layer = _layer()
    layer.fog(kind="mist", density=0.4, light_position=(48, 0), dust=1, seed=2)
    px = _finite(layer)
    assert not ((px[..., :3].max(axis=2) > 0) & (px[..., 3] <= 0)).any()


def test_zero_coverage_is_a_clear_sky():
    for kind in ("cumulus", "stratus", "cirrus"):
        layer = _layer()
        layer.clouds(kind=kind, coverage=0, seed=2)
        assert layer.numpy()[..., 3].max() < 0.02, kind


def test_dust_motes_are_still_there_much_later():
    def dust(t):
        on, off = _layer(), _layer()
        on.fog(kind="mist", density=0.4, light_position=(48, 48), dust=1, seed=2, t=t)
        off.fog(kind="mist", density=0.4, light_position=(48, 48), dust=0, seed=2, t=t)
        return np.abs(on.numpy() - off.numpy()).max()

    assert dust(0.0) > 0.2
    assert dust(300.0) > 0.2


def test_thin_wall_blocks_smoke():
    wall = np.zeros((96, 96), np.float32)
    wall[41] = 1.0
    ob = dd.Field(wall, extent=(0, 0, 96, 96))
    kw = dict(sources=(48, 70), scale=16, detail=0, rise=20, turbulence=0, spread=0, size=1)
    free, held = _layer(), _layer()
    free.smoke(**kw)
    held.smoke(obstacle=ob, **kw)
    assert free.numpy()[20, 48, 3] > 0.2
    assert held.numpy()[10:38, :, 3].max() < 0.05


def test_open_path_stays_open():
    path = dd.Path().move_to(25, 70).line_to(25, 50).line_to(70, 50)
    kw = dict(rise=20, turbulence=0, puff=0, spread=0, texture=0, size=1)
    direct, wrapped = _layer(), _layer()
    direct.smoke(sources=path, **kw)
    wrapped.smoke(sources=dd.smoke_path(path), **kw)
    assert direct.numpy()[60, 40, 3] < 0.01
    np.testing.assert_allclose(direct.numpy(), wrapped.numpy(), atol=1e-6)


def test_linear_switch_changes_the_light_math():
    a, b = _layer(), _layer()
    a.smoke(sources=(48, 90), kind="billows", t=3)
    b.smoke(sources=(48, 90), kind="billows", t=3, linear=False)
    pa, pb = a.numpy(), b.numpy()
    np.testing.assert_allclose(pa[..., 3], pb[..., 3], atol=1e-6)
    assert np.abs(pa[..., :3] - pb[..., :3]).max() > 0.02
