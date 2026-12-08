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
        a = _alpha_layer(sources=[dd.smoke_point((50, 95), start=0.0)], kind="billows", t=t)[..., 3]
        rows = np.nonzero(a.max(axis=1) > 0.05)[0]
        return 100 - rows.min() if rows.size else 0

    assert height(0.0) == 0
    assert 0 < height(0.5) < height(2.0)


def test_sources_accept_points_lines_rings_paths_fields_and_paths():
    c = _canvas()
    f = dd.Field(np.ones((4, 4), np.float32), extent=(40.0, 85.0, 20.0, 10.0))
    path = dd.Path().move_to(30, 90).line_to(70, 90) if hasattr(dd.Path(), "move_to") else [(30, 90), (70, 90)]
    c.smoke(sources=[(50, 90), dd.smoke_line([(20, 95), (40, 95)]), dd.smoke_ring((70, 90), 8), dd.smoke_area(f),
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
                       backlight=3.0, backlight_position=(50, 40))
    assert lit[..., :3].sum() > plain[..., :3].sum() * 2 + 1.0


def test_fog_shafts_follow_the_openings():
    occ = np.ones((96, 96), np.float32)
    occ[:, 40:56] = 0.0  # one gap
    c = _canvas(bg=0)
    c.fog(kind="haze", density=0.5, light_position=(48, -200), occluder=dd.Field(occ, extent=(0.0, 0.0, 100.0, 100.0)),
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
        img.fog(kind="ground", t=1.0, light_position=(100, 0), dust=0.5)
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
    assert np.abs(lo[..., 3] - down[..., 3]).mean() < 0.008


def test_shelf_blocks_tunneling_and_spreads_smoke():
    yy, xx = np.mgrid[0:96, 0:96]
    shelf_arr = ((np.abs(yy - 44) < 3) & (xx >= 16) & (xx <= 80)).astype(np.float32)
    shelf = dd.Field(shelf_arr, extent=(0.0, 0.0, 100.0, 100.0))
    free = _alpha_layer(sources=[dd.smoke_point((50, 94), size=5)], kind="billows", t=4.5, turbulence=0.0)[..., 3]
    held = _alpha_layer(sources=[dd.smoke_point((50, 94), size=5)], kind="billows", t=4.5, turbulence=0.0,
                        obstacle=shelf)[..., 3]
    # Above center of shelf stays clear (no tunneling).
    assert held[16:38, 34:62].mean() < 0.03
    assert free[16:38, 34:62].mean() > 0.12
    # Under the shelf, smoke spreads wider horizontally than the unobstructed column.
    under_free = free[47:58]
    under_held = held[47:58]
    assert under_held[:, 20:35].mean() + under_held[:, 61:76].mean() > (
        under_free[:, 20:35].mean() + under_free[:, 61:76].mean()
    ) * 1.4


def test_vortex_ring_travels_and_widens():
    def measure(t):
        a = _alpha_layer(
            sources=[dd.smoke_ring((50, 86), 5, radius_y=1.6, size=2.0, start=0.0, stop=0.25, roll=1.0)],
            kind="wisps",
            t=t,
            turbulence=0.0,
            spread=0.015,
            rise=18,
            life=6.0,
        )[..., 3]
        ys, xs = np.mgrid[0:96, 0:96]
        w = a.sum()
        assert w > 0.5
        cy = (a * ys).sum() / w
        cx = (a * xs).sum() / w
        wx = np.sqrt(((xs - cx) ** 2 * a).sum() / w)
        return cy, wx

    y1, w1 = measure(0.8)
    y2, w2 = measure(2.2)
    assert y2 < y1 - 8.0, f"expected ring to travel upward: y1={y1:.1f}, y2={y2:.1f}"
    assert w2 > w1 * 1.25, f"expected ring to widen with travel: w1={w1:.2f}, w2={w2:.2f}"


def test_temperature_affects_rise_and_spread():
    def stats(y0, temp, t):
        a = _alpha_layer(
            sources=[dd.smoke_point((50, y0), size=3, temperature=temp, start=0.0)],
            kind="billows",
            t=t,
            turbulence=0.0,
            spread=0.14,
            rise=20,
            life=6.0,
        )[..., 3]
        ys, xs = np.mgrid[0:96, 0:96]
        w = a.sum()
        assert w > 0.5
        cy = (a * ys).sum() / w
        # Measure horizontal spread ~30 px downstream where turbulent/thermal spread dominates.
        band = a[int(y0 * 0.96) - 38:int(y0 * 0.96) - 22] if temp > 0 else a[int(y0 * 0.96) + 16:int(y0 * 0.96) + 32]
        bw = band.sum()
        assert bw > 0.1
        bxs = np.broadcast_to(np.arange(96), band.shape)
        bx = (band * bxs).sum() / bw
        spread = np.sqrt(((bxs - bx) ** 2 * band).sum() / bw)
        return cy, spread

    cy_hot, sp_hot = stats(88, 2.2, 2.0)
    cy_norm, sp_norm = stats(88, 1.0, 2.0)
    cy_cool, sp_cool = stats(20, -0.65, 3.0)
    assert cy_hot < cy_norm - 6.0, "hot smoke rises faster than normal"
    assert sp_hot < sp_norm * 0.85, f"hot smoke stays tighter ({sp_hot:.2f} vs {sp_norm:.2f})"
    assert cy_cool > 20 * 0.96 + 8.0, "cool smoke sinks below its source"
    assert sp_cool > sp_norm * 1.15, f"cool smoke spreads wider ({sp_cool:.2f} vs {sp_norm:.2f})"


def test_cirrus_is_thin_and_translucent():
    cum = dd.Layer(100, 100, density=0.96)
    cum.clouds(kind="cumulus", coverage=0.65, seed=8)
    cir = dd.Layer(100, 100, density=0.96)
    cir.clouds(kind="cirrus", coverage=0.65, seed=8)
    ac = cir.numpy()[..., 3]
    am = cum.numpy()[..., 3]
    assert 0.12 < ac.max() < 0.75
    assert ac.mean() < am.mean() * 0.55


def test_premultiplied_alpha_and_clean_compositing(tmp_path):
    cases = [
        lambda l: l.smoke(sources=[(50, 94)], kind="wisps", t=2.5),
        lambda l: l.smoke(sources=[dd.smoke_ring((50, 72), 14, radius_y=4)], kind="steam", t=1.8),
        lambda l: l.clouds(kind="cirrus", coverage=0.6, seed=4),
        lambda l: l.fog(kind="ground", top=60, height=18, density=1.8),
    ]
    for fn in cases:
        lyr = dd.Layer(100, 100, density=0.96)
        fn(lyr)
        pm = lyr.numpy(premultiplied=True)
        a = pm[..., 3]
        rgb = pm[..., :3]
        assert np.isfinite(pm).all()
        assert pm.min() >= 0.0
        assert a.max() <= 1.0 + 1e-6
        assert (rgb - a[..., None]).max() <= 1e-5
        for bg in (0.0, 0.5, 1.0):
            c = dd.Canvas(100, 100, density=0.96)
            c.background(bg * 255.0)
            fn(c)
            expected = rgb + bg * (1.0 - a[..., None])
            assert np.abs(c.numpy()[..., :3] - expected).max() < 1e-5

    # 8-bit PNG output of thin smoke has smooth low-alpha gradation without hard steps.
    lyr = dd.Layer(100, 100, density=1.28)
    lyr.smoke(sources=[(50, 94)], kind="wisps", t=2.5)
    out_png = tmp_path / "thin_wisp.png"
    lyr.save(str(out_png))
    from PIL import Image
    a8 = np.asarray(Image.open(out_png))[..., 3]
    low_vals = np.unique(a8[(a8 > 0) & (a8 < 40)])
    assert low_vals.size >= 25

