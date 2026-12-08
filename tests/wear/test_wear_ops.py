"""Wear and aging: each op changes what it should, keeps pixels valid, and is
deterministic and density-independent."""

import numpy as np
import pytest

import doodla as dd


def _layer(n=128, rgba=(0.12, 0.25, 0.55, 1.0), h=None):
    a = np.zeros((h or n, n, 4), np.float32)
    a[...] = rgba
    return dd.Layer.from_numpy(a)


def _valid(lay):
    px = lay.numpy(premultiplied=True)
    assert np.isfinite(px).all()
    assert (px[..., :3] <= px[..., 3:4] + 1e-5).all()
    assert px.min() >= -1e-6


OPS = [
    ("scuffs", {}),
    ("scuffs", {"kind": "dark"}),
    ("scuffs", {"kind": "scratches"}),
    ("creases", {}),
    ("creases", {"pattern": "quarters"}),
    ("stains", {}),
    ("stains", {"kind": "water"}),
    ("stains", {"kind": "grease"}),
    ("fade", {}),
    ("foxing", {"density": 1.0}),
    ("sun_bleach", {}),
    ("edge_wear", {}),
    ("wear", {"style": "attic"}),
    ("wear", {"style": "pocket"}),
]


@pytest.mark.parametrize("op,kw", OPS)
def test_every_op_changes_the_layer_and_keeps_it_valid(op, kw):
    lay = _layer(160)
    before = lay.numpy().copy()
    getattr(lay, op)(**kw)
    _valid(lay)
    assert np.abs(lay.numpy() - before).max() > 0.02


def test_worn_ink_shows_the_paper_or_leaves_the_layer():
    a = _layer(200)
    a.scuffs(count=40, size=80, strength=1.0, paper_color="white")
    b = _layer(200)
    b.scuffs(count=40, size=80, strength=1.0, erase=True)
    assert a.numpy()[..., 2].max() > 0.9
    assert b.numpy()[..., 3].min() < 0.5
    assert a.numpy()[..., 3].min() > 0.999


def test_a_coffee_ring_is_darkest_at_its_rim():
    lay = _layer(240, (1, 1, 1, 1))
    lay.stains("coffee", center=(120, 120), diameter=160, strength=1.0)
    lum = lay.numpy()[..., :3].mean(-1)
    rim = min(lum[120, 40:46].min(), lum[120, 194:200].min(), lum[40:46, 120].min(), lum[194:200, 120].min())
    inside = lum[110:130, 110:130].mean()
    assert rim < inside - 0.05


def test_fade_drains_color_but_keeps_black_dark():
    lay = _layer(32, (0.85, 0.1, 0.2, 1.0))
    lay.fade(1.0, uneven=0.0)
    r, g, b = lay.numpy()[16, 16, :3]
    assert g > 0.3 and b > 0.3
    blk = _layer(32, (0.02, 0.02, 0.02, 1.0))
    blk.fade(1.0, uneven=0.0)
    assert blk.numpy()[16, 16, :3].mean() < 0.35


def test_sun_bleach_spares_what_was_covered():
    lay = _layer(200, (0.1, 0.2, 0.8, 1.0))
    lay.sun_bleach(strength=1.0, falloff=0.0, covered=(50, 50, 100, 100))
    px = lay.numpy()
    np.testing.assert_allclose(px[100, 100, :3], [0.1, 0.2, 0.8], atol=1e-4)
    assert px[10, 10, 0] > 0.3


def test_strength_takes_a_field():
    lay = _layer(128)
    ramp = dd.ramp(like=lay)
    lay.fade(ramp, uneven=0.0)
    px = lay.numpy()
    assert abs(px[64, 1, 0] - 0.12) < 0.02
    assert px[64, 126, 0] > 0.3


def test_edge_wear_follows_a_shape_on_transparency():
    a = np.zeros((120, 120, 4), np.float32)
    a[20:100, 20:100] = (0.8, 0.1, 0.1, 1.0)
    lay = dd.Layer.from_numpy(a)
    lay.edge_wear(strength=1.0, paper_color="white", chips=0.0)
    px = lay.numpy()
    assert px[21, 60, 1] > px[60, 60, 1] + 0.2
    np.testing.assert_allclose(px[60, 60], [0.8, 0.1, 0.1, 1.0], atol=1e-4)


def test_wear_is_deterministic(deterministic):
    deterministic("import numpy as np, doodla as dd; img = dd.Layer.from_numpy(np.full((96, 96, 4), 0.5, np.float32)); "
                  "img.wear(style='pocket', seed=4); img.stains(seed=4); img.foxing(seed=4)")


@dd.program(size=(200, 250))
def handled(p, seed: int = 2):
    p.background("#24456e")
    p.stains("coffee", center=(100, 120), diameter=120)
    p.foxing(0.6)
    p.creases("half")


def test_looks_the_same_at_twice_the_density():
    lo = dd.render(handled, density=1, facts=False).numpy()[..., :3]
    hi = dd.render(handled, density=2, facts=False).numpy()[..., :3]
    down = hi.reshape(250, 2, 200, 2, 3).mean(axis=(1, 3))
    assert np.abs(lo - down).mean() < 0.02


def test_a_region_matches_the_full_render():
    full = dd.render(handled, density=1, facts=False).numpy()
    part = dd.render(handled, density=1, region=(40, 60, 80, 70), facts=False).numpy()
    np.testing.assert_allclose(part, full[60:130, 40:120], atol=1e-4)


def test_foxing_refuses_an_absurd_spot_count():
    lay = dd.Layer.from_numpy(np.ones((8, 8, 4), np.float32), density=1e-4)
    with pytest.raises(ValueError):
        lay.foxing(1.0)
