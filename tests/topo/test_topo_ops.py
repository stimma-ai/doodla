"""Topographic maps: terrain, contours, tints, shading and the one-call map."""

import numpy as np
import pytest

import doodla as dd


def _layer(n=128, color=(1, 1, 1, 1)):
    a = np.zeros((n, n, 4), np.float32)
    a[...] = color
    return dd.Layer.from_numpy(a)


def test_terrain_runs_from_sea_level_to_the_peak():
    lay = _layer()
    f = dd.terrain(like=lay, peak=800)
    a = f.numpy()
    assert a.min() >= 0.0
    assert 700 < a.max() <= 820


def test_a_sea_puts_part_of_the_land_under_water():
    lay = _layer()
    a = dd.terrain(like=lay, peak=800, sea=0.4).numpy()
    under = (a < 0).mean()
    assert 0.25 < under < 0.55


def test_terrain_is_deterministic(deterministic):
    deterministic("import numpy as np, doodla as dd; img = dd.Layer.from_numpy(np.ones((96, 96, 4), np.float32)); "
                  "f = dd.terrain(like=img, seed=3); img.topo_map(f, style='survey')")


@dd.program(size=(200, 200))
def survey(p, seed: int = 2):
    p.topo_map(dd.terrain(like=p, peak=1200, sea=0.2), style="survey")


def test_the_map_looks_the_same_at_twice_the_density():
    lo = dd.render(survey, density=1, facts=False).numpy()[..., :3]
    hi = dd.render(survey, density=2, facts=False).numpy()[..., :3]
    down = hi.reshape(200, 2, 200, 2, 3).mean(axis=(1, 3))
    assert np.abs(lo - down).mean() < 0.03


def test_contours_draw_brown_lines_and_index_lines():
    lay = _layer(160)
    f = dd.ramp(like=lay) * 1000
    lay.contours(f, interval=50, labels=False)
    a = lay.numpy()
    ink = a[..., :3].sum(-1) < 2.5
    assert ink.mean() > 0.02
    r, g, b = a[ink][:, :3].mean(0)
    assert r > g > b


def test_labels_cut_the_index_line():
    lay = _layer(400)
    yy, xx = np.mgrid[0:400, 0:400].astype(np.float32)
    f = dd.Field(xx * 2.0, extent=tuple(lay.extent))
    with_labels = lay.copy()
    with_labels.contours(f, interval=50, index_every=2, labels=True, label_size=20, label_spacing=150)
    without = lay.copy()
    without.contours(f, interval=50, index_every=2, labels=False)
    assert not np.allclose(with_labels.numpy(), without.numpy())


def test_hypsometric_tints_water_blue_and_land_green():
    lay = _layer(64)
    a = np.zeros((64, 64), np.float32)
    a[:, :32] = -100
    a[:, 32:] = 10
    f = dd.Field(a, extent=tuple(lay.extent))
    lay.hypsometric(f, high=1000)
    px = lay.numpy()
    r, g, b = px[32, 5, :3]
    assert b > r and b > 0.5
    r, g, b = px[32, 50, :3]
    assert g > r and g > b


def test_hillshade_leaves_flat_ground_unchanged():
    lay = _layer(64, (0.5, 0.6, 0.7, 1.0))
    f = dd.Field(np.zeros((64, 64), np.float32), extent=tuple(lay.extent))
    lay.hillshade(f, z_scale=1.0)
    np.testing.assert_allclose(lay.numpy()[..., :3] - [0.5, 0.6, 0.7], 0.0, atol=1e-5)


def test_hillshade_lights_slopes_that_face_the_top_left():
    lay = _layer(64, (0.5, 0.5, 0.5, 1.0))
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    # A ridge along the diagonal: the upper-left flank faces the light.
    f = dd.Field(-np.abs(xx + yy - 63), extent=tuple(lay.extent))
    lay.hillshade(f, z_scale=1.0)
    px = lay.numpy()
    assert px[10, 10, 0] > px[60, 60, 0]


def test_hillshade_strength_takes_a_field():
    lay = _layer(64, (0.5, 0.5, 0.5, 1.0))
    yy, xx = np.mgrid[0:64, 0:64].astype(np.float32)
    f = dd.Field(np.sin(xx / 5) * 10, extent=tuple(lay.extent))
    k = dd.Field((xx > 32).astype(np.float32), extent=tuple(lay.extent))
    lay.hillshade(f, strength=k, z_scale=1.0)
    px = lay.numpy()
    np.testing.assert_allclose(px[:, :30, :3], 0.5, atol=1e-5)
    assert np.abs(px[:, 40:, 0] - 0.5).max() > 0.05


@pytest.mark.parametrize("style", ["survey", "atlas", "swiss", "lines"])
def test_every_map_style_fills_the_layer(style):
    lay = _layer(96, (0, 0, 0, 0))
    lay.topo_map(dd.terrain(like=lay, sea=0.3), style=style)
    assert lay.numpy()[..., 3].min() > 0.99


def test_a_terrain_region_matches_the_full_render():
    @dd.program(size=(160, 120))
    def prog(p, seed: int = 5):
        p.hypsometric(dd.terrain(like=p), low=0, high=1000)

    full = dd.render(prog, density=1, facts=False).numpy()
    part = dd.render(prog, density=1, region=(40, 30, 50, 40), facts=False).numpy()
    np.testing.assert_allclose(part, full[30:70, 40:90], atol=1e-4)


def test_contours_refuse_a_hopeless_interval():
    lay = _layer(32)
    f = dd.ramp(like=lay) * 1e9
    with pytest.raises(ValueError, match="interval"):
        lay.contours(f, interval=1)
