"""Ornament: knotwork, star patterns, rosettes, borders and interlace."""

import numpy as np
import pytest

import doodla as dd


def _paper(n=200):
    a = np.zeros((n, n, 4), np.float32)
    a[...] = (0.95, 0.93, 0.88, 1.0)
    return dd.Layer.from_numpy(a)


def _changed(lay, before):
    return np.abs(lay.numpy() - before).max(-1) > 0.05


def _circle(cx, cy, r, n=200):
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([cx + r * np.cos(t), cy + r * np.sin(t)], 1).astype(np.float32)


def test_interlaced_rings_alternate_over_and_under():
    lay = _paper(240)
    rings = [_circle(100, 120, 60), _circle(140, 120, 60)]
    lay.interlace(rings, width=12, colors=["#ff0000", "#0000ff"], outline_color="black")
    px = lay.numpy()
    # The two crossings of two rings: one red over blue, one blue over red.
    top = px[69, 120, :3]
    bottom = px[171, 120, :3]
    tops = {("red" if c[0] > c[2] else "blue") for c in (top, bottom)}
    assert tops == {"red", "blue"}


@pytest.mark.parametrize("pattern", ["knot", "plait", "chain", "frame"])
def test_knotwork_patterns_draw(pattern):
    lay = _paper()
    before = lay.numpy().copy()
    lay.knotwork(pattern=pattern, cells=6)
    assert _changed(lay, before).mean() > 0.1


def test_a_knotwork_frame_leaves_the_middle_clear():
    lay = _paper()
    before = lay.numpy().copy()
    lay.knotwork(pattern="frame", cells=12)
    assert not _changed(lay, before)[90:110, 90:110].any()


@pytest.mark.parametrize("pattern", ["octagon", "hexagon", "dodecagon", "girih", "square"])
def test_star_patterns_fill_their_rect(pattern):
    lay = _paper()
    lay.star_pattern(pattern, size=60, rect=(20, 20, 160, 160), ground_color="#204060", color="#ff3300")
    ch = np.abs(lay.numpy() - _paper().numpy()).max(-1) > 0.05
    assert ch[30:170, 30:170].mean() > 0.9
    assert not ch[:15].any() and not ch[185:].any()


@pytest.mark.parametrize("style", ["star", "petal", "lotus", "compass"])
def test_rosettes_draw_about_their_center(style):
    lay = _paper()
    before = lay.numpy().copy()
    lay.rosette(style=style, center=(100, 100), radius=60)
    ch = _changed(lay, before)
    assert ch.any()
    ys, xs = np.nonzero(ch)
    assert abs(xs.mean() - 100) < 8 and abs(ys.mean() - 100) < 8
    assert not ch[:30].any()


@pytest.mark.parametrize("style", ["meander", "rope", "braid", "knot", "beads", "dentil", "chevron", "scallop"])
def test_borders_stay_near_the_edge(style):
    lay = _paper()
    before = lay.numpy().copy()
    lay.border(style, width=20, margin=6)
    ch = _changed(lay, before)
    assert ch[:40].mean() > 0.05
    assert not ch[60:140, 60:140].any()


def test_a_border_follows_a_path():
    lay = _paper()
    before = lay.numpy().copy()
    path = np.array([[20, 100], [180, 100]], np.float32)
    lay.border("rope", path=path, width=20, rules=False)
    ch = _changed(lay, before)
    assert ch[90:110, 30:170].mean() > 0.3
    assert not ch[:70].any() and not ch[130:].any()


def test_ornament_is_deterministic(deterministic):
    deterministic("import numpy as np, doodla as dd; img = dd.Layer.from_numpy(np.ones((120, 120, 4), np.float32)); "
                  "img.knotwork(cells=5); img.star_pattern('girih', size=40); img.border('braid', width=12)")


@dd.program(size=(200, 200))
def panel(p, seed: int = 1):
    p.background(240)
    p.knotwork(cells=6)
    p.rosette(center=(100, 100), radius=40, style="lotus")


def test_a_region_matches_the_full_render():
    full = dd.render(panel, density=1, facts=False).numpy()
    part = dd.render(panel, density=1, region=(50, 60, 70, 50), facts=False).numpy()
    np.testing.assert_allclose(part, full[60:110, 50:120], atol=2e-3)


def test_tiny_repeats_are_refused():
    lay = _paper(32)
    with pytest.raises(ValueError):
        lay.star_pattern(size=1e-3)
