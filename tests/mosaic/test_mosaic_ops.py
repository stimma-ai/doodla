"""Mosaic and stained glass."""

import numpy as np
import pytest

import doodla as dd


def _split(n=160):
    a = np.zeros((n, n, 4), np.float32)
    a[..., 3] = 1
    a[:, : n // 2, :3] = (0.85, 0.2, 0.1)
    a[:, n // 2 :, :3] = (0.1, 0.25, 0.8)
    return dd.Layer.from_numpy(a)


def test_tesserae_keep_colors_and_lay_grout():
    lay = _split()
    lay.tesserae(size=16, colors=0, grout_color="white")
    px = lay.numpy()
    assert px[80, 30, 0] > px[80, 30, 2]
    assert px[80, 130, 2] > px[80, 130, 0]
    # Grout lines: some near-white pixels between tiles.
    white = (px[..., :3].min(-1) > 0.85).mean()
    assert 0.03 < white < 0.4


def test_tiles_do_not_straddle_a_strong_edge():
    lay = _split(200)
    lay.tesserae(size=20, colors=0, jitter=0.0)
    px = lay.numpy()
    # Right next to the edge each side keeps its own color.
    assert px[100, 96, 0] > px[100, 96, 2] or px[100, 96, :3].min() > 0.5
    assert px[100, 104, 2] > px[100, 104, 0] or px[100, 104, :3].min() > 0.5


@pytest.mark.parametrize("material", ["stone", "smalti", "gold", "ceramic", "pebble"])
@pytest.mark.parametrize("layout", ["outline", "rows", "rings", "crazy"])
def test_every_material_and_layout_fills_the_layer(material, layout):
    lay = _split(96)
    lay.tesserae(size=12, material=material, layout=layout)
    px = lay.numpy()
    assert np.isfinite(px).all() and px[..., 3].min() > 0.999


def test_a_source_layer_is_set_onto_another():
    src = _split(120)
    lay = dd.Layer.from_numpy(np.ones((120, 120, 4), np.float32))
    lay.tesserae(src, size=12)
    px = lay.numpy()
    assert px[60, 20, 0] > px[60, 20, 2]


@pytest.mark.parametrize("pattern", ["picture", "diamonds", "rose", "cells"])
@pytest.mark.parametrize("kind", ["cathedral", "antique", "opalescent", "flat"])
def test_stained_glass_patterns_and_kinds(pattern, kind):
    lay = _split(96)
    lay.stained_glass(pattern=pattern, glass=kind, size=24, lead=2.5)
    px = lay.numpy()
    assert np.isfinite(px).all()
    # Lead: some very dark pixels; glass: some bright ones.
    lum = px[..., :3].mean(-1)
    assert (lum < 0.2).mean() > 0.02
    assert np.quantile(px[..., :3].max(-1), 0.9) > 0.5


def test_glass_follows_the_picture_colors():
    lay = _split(160)
    lay.stained_glass(size=40, paint=0.0)
    px = lay.numpy()
    left = px[20:140, 10:60, :3].reshape(-1, 3)
    right = px[20:140, 100:150, :3].reshape(-1, 3)
    assert np.median(left[:, 0]) > np.median(left[:, 2])
    assert np.median(right[:, 2]) > np.median(right[:, 0])


def test_backlight_dims_the_glass():
    a = _split(80)
    a.stained_glass(pattern="diamonds", size=20, backlight=1.0)
    b = _split(80)
    b.stained_glass(pattern="diamonds", size=20, backlight=0.3)
    assert a.numpy()[..., :3].mean() > b.numpy()[..., :3].mean() + 0.1


def test_mosaic_is_deterministic(deterministic):
    deterministic("import numpy as np, doodla as dd; a = np.random.default_rng(1).random((96, 96, 4)).astype(np.float32); "
                  "a[..., 3] = 1; img = dd.Layer.from_numpy(a); img.tesserae(size=10); "
                  "img.stained_glass(size=30)")


@dd.program(size=(160, 160))
def window(p, seed: int = 2):
    p.background(255)
    p.no_stroke()
    p.fill("#c03030")
    p.circle(80, 80, 90)
    p.stained_glass(size=30)


def test_glass_looks_the_same_at_twice_the_density():
    lo = dd.render(window, density=1, facts=False).numpy()[..., :3]
    hi = dd.render(window, density=2, facts=False).numpy()[..., :3]
    down = hi.reshape(160, 2, 160, 2, 3).mean(axis=(1, 3))
    assert np.abs(lo - down).mean() < 0.05


def test_tiny_tiles_are_refused():
    lay = _split(32)
    with pytest.raises(ValueError):
        lay.tesserae(size=1e-3)
