"""Tests for the smoke family: sources, time, light, fog and clouds."""

import numpy as np
import pytest

import doodla as dd
from conftest import assert_deterministic


def _canvas(px=96, bg=20):
    c = dd.Canvas(100, 100, density=px / 100)
    c.background(bg)
    return c


def _alpha_layer(**kw):
    layer = dd.Layer(100, 100, density=0.96)
    layer.smoke(**kw)
    return layer.numpy()


def test_smoke_is_a_soft_transparent_layer_above_its_source():
    a = _alpha_layer(sources=[(50, 95)], kind="wisps", t=2.0)[..., 3]
    assert a.max() > 0.3
    assert a[:40].sum() > 0.0, "smoke rises up the canvas"
    assert a[:, :8].sum() < a[:, 40:60].sum(), "it stays near the plume"
    # Thin regions stay soft: many distinct low alpha levels, no hard cut-off.
    low = a[(a > 0) & (a < 0.1)]
    assert low.size > 50


def test_t_is_direct_and_smooth():
    def frame(t):
        return _alpha_layer(sources=[(50, 95)], kind="billows", t=t)

    a, b, c = frame(2.0), frame(2.04), frame(4.0)
    assert np.array_equal(a, frame(2.0))
    near = np.abs(a - b).mean()
    far = np.abs(a - c).mean()
    assert 0 < near < far * 0.5


def test_start_time_grows_the_plume():
    def height(t):
        a = _alpha_layer(sources=[dd.smoke_point(50, 95, start=0.0)], kind="billows", t=t)[..., 3]
        rows = np.nonzero(a.max(axis=1) > 0.05)[0]
        return 100 - rows.min() if rows.size else 0

    assert height(0.0) == 0
    assert 0 < height(0.5) < height(2.0)


def test_sources_accept_points_lines_rings_paths_fields_and_paths():
    c = _canvas()
    f = dd.Field(np.ones((4, 4), np.float32), extent=(40.0, 85.0, 20.0, 10.0))
    path = dd.Path().move_to(30, 90).line_to(70, 90) if hasattr(dd.Path(), "move_to") else [(30, 90), (70, 90)]
    c.smoke(sources=[(50, 90), dd.smoke_line(20, 95, 40, 95), dd.smoke_ring(70, 90, 8), dd.smoke_area(f),
                     dd.smoke_path([(10, 90), (20, 80), (30, 90)])], kind="steam", t=1.0)
    assert np.isfinite(c.numpy()).all()
    c.smoke(sources=dd.smoke_path(path), t=1.0)
    with pytest.raises((TypeError, ValueError)):
        c.smoke(sources="chimney")


def test_obstacle_keeps_smoke_out():
    ball = np.zeros((96, 96), np.float32)
    yy, xx = np.mgrid[0:96, 0:96]
    ball[(xx - 48) ** 2 + (yy - 50) ** 2 < 15 ** 2] = 1.0
    ob = dd.Field(ball, extent=(0.0, 0.0, 100.0, 100.0))
    free = _alpha_layer(sources=[(50, 95)], kind="billows", t=3.0, turbulence=0.0)[..., 3]
    held = _alpha_layer(sources=[(50, 95)], kind="billows", t=3.0, turbulence=0.0, obstacle=ob)[..., 3]
    inside = ball > 0
    assert held[inside].mean() < 0.5 * free[inside].mean()


def test_backlight_makes_thin_smoke_glow():
    plain = _alpha_layer(sources=[(50, 95)], kind="wisps", t=2.0, ambient="black", light_color="black")
    lit = _alpha_layer(sources=[(50, 95)], kind="wisps", t=2.0, ambient="black", light_color="black",
                       backlight=3.0, backlight_x=50, backlight_y=40)
    assert lit[..., :3].sum() > plain[..., :3].sum() * 2 + 1.0


def test_fog_shafts_follow_the_openings():
    occ = np.ones((96, 96), np.float32)
    occ[:, 40:56] = 0.0  # one gap
    c = _canvas(bg=0)
    c.fog(kind="haze", density=0.5, light_x=48, light_y=-200, occluder=dd.Field(occ, extent=(0.0, 0.0, 100.0, 100.0)),
          shafts=2.0)
    px = c.numpy()
    lum = px[60:90, :, :3].mean(axis=(0, 2))
    assert lum[40:56].mean() > 1.5 * lum[:20].mean()


def test_clouds_cover_more_with_coverage():
    def cover(v):
        layer = dd.Layer(100, 100, density=0.96)
        layer.clouds(coverage=v, seed=2)
        return (layer.numpy()[..., 3] > 0.2).mean()

    assert cover(0.2) < cover(0.5) < cover(0.85)


def test_deterministic_across_threads():
    assert_deterministic(
        """
        import doodla as dd
        img = dd.Canvas(120, 120, density=1)
        img.background(30)
        img.smoke(sources=[(60, 115)], kind="billows", t=2.5, backlight=1.0)
        img.fog(kind="ground", t=1.0, light_x=100, light_y=0, dust=0.5)
        """
    )


def test_preview_matches_final():
    def render(d):
        layer = dd.Layer(200, 200, density=d)
        layer.smoke(sources=[(100, 195)], kind="billows", t=3.0)
        return layer.numpy()

    lo = render(0.5)
    hi = render(1.0)
    down = hi.reshape(100, 2, 100, 2, 4).mean(axis=(1, 3))
    assert np.abs(lo[..., 3] - down[..., 3]).mean() < 0.02
