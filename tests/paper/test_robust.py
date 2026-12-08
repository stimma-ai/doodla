"""Paper ops on awkward input: absurd lengths, empty or non-finite shapes and points,
zero strengths, highlights, previews at very low density, and the shape of folds."""

import time

import numpy as np
import pytest

import doodla as dd


def white(w=64, h=64, value=1.0):
    a = np.zeros((h, w, 4), np.float32)
    a[..., :3] = value
    a[..., 3] = 1
    return dd.Layer.from_numpy(a)


def test_tiny_perforation_pitch_is_refused_quickly():
    layer = white()
    t = time.perf_counter()
    with pytest.raises(ValueError, match="pitch"):
        layer.perforate(points=[(0, 32), (64, 32)], pitch=1e-9)
    assert time.perf_counter() - t < 1.0


def test_collapsed_perforation_path_is_refused():
    layer = white(32, 32)
    with pytest.raises(ValueError, match="no length"):
        layer.perforate(points=[(16, 16), (16, 16)], size=4)
    # Repeated points inside a longer path are fine.
    layer.perforate(points=[(2, 16), (16, 16), (16, 16), (30, 16)], size=2, pitch=6)
    px = layer.numpy()
    assert np.isfinite(px).all()
    assert px[16, :, 3].min() < 0.5


@pytest.mark.parametrize("op", ["punch", "perforate"])
def test_non_finite_points_are_refused(op):
    layer = white(16, 16)
    pts = [(float("nan"), 8.5), (12.0, 8.5)]
    with pytest.raises(ValueError, match="finite"):
        getattr(layer, op)(points=pts, size=6)
    assert np.isfinite(layer.numpy()).all()


def test_subpixel_punch_removes_only_its_area():
    layer = white(16, 16)
    layer.punch(points=[(8.5, 8.5)], size=0.001)
    assert layer.numpy()[8, 8, 3] > 0.999


def test_punch_wall_is_lit_in_linear_light():
    layer = white(16, 16, value=0x80 / 255)
    layer.punch(points=[(8.5, 8.5)], size=3, light_angle=0, _inch=100)
    r = float(layer.numpy()[8, 6, 0])
    # The wall multiplier applied to linear light, then encoded (not to encoded values: 0.536).
    assert abs(r - 0.517) < 0.006, r


def test_huge_watermark_softness_finishes_fast():
    layer = white()
    mark = np.zeros((64, 64), np.float32)
    mark[20:44, 20:44] = 1
    t = time.perf_counter()
    layer.watermark(shape=dd.Field(mark), softness=1e9)
    assert time.perf_counter() - t < 1.0
    assert np.isfinite(layer.numpy()).all()


def test_empty_watermark_is_a_clear_error():
    layer = white(10, 10)
    with pytest.raises(ValueError, match="empty"):
        layer.watermark(dd.Field(np.zeros((0, 0), np.float32)))


def test_watermark_ignores_non_finite_samples():
    layer = white(16, 16)
    mark = np.full((16, 16), np.nan, np.float32)
    layer.watermark(shape=dd.Field(mark), strength=1)
    assert np.isfinite(layer.numpy()).all()


def test_small_watermark_stays_where_it_is():
    layer = white()
    layer.watermark(dd.Layer(1, 1, background="white"), softness="1px", strength=1)
    px = layer.numpy()
    assert px[32, 32, 0] > 0.9999
    assert px[0, 0, 0] < 0.999


def test_zero_strength_watermark_changes_nothing():
    layer = white()
    before = layer.numpy().copy()
    layer.watermark(dd.Field(np.zeros((4, 4), np.float32)), strength=0)
    assert np.array_equal(layer.numpy(), before)


def test_zero_strength_filters_keep_highlights():
    for op, kw in [("fold", {"strength": 0}), ("ruling", {"opacity": 0}), ("age", {"strength": 0})]:
        layer = white(16, 16)
        a = layer.numpy()
        a[..., 0] = 1.25
        layer = dd.Layer.from_numpy(a)
        getattr(layer, op)(**kw)
        assert np.allclose(layer.numpy()[..., 0], 1.25), op


def test_ruling_keeps_highlights_between_lines():
    a = np.ones((40, 40, 4), np.float32)
    a[..., 0] = 1.25
    layer = dd.Layer.from_numpy(a)
    layer.ruling(style="ruled", top=0, margin=0, spacing=10, weight=1)
    assert layer.numpy()[..., 0].max() > 1.2


def test_dense_ruling_keeps_its_ink_in_previews():
    # 0.1 in apart and 0.04 in wide: 40% ink, whatever the density.
    def red(dpi):
        layer = dd.Layer(1000, 1000, density=dpi / 100)
        layer.paper("hot_press", color="white", tooth=0, fibers=0, flecks=0, mottle=0, light_strength=0, _inch=100)
        layer.ruling(style="ruled", color="black", top=0, margin=0, spacing="0.1in", weight="0.04in", _inch=100)
        px = layer.numpy()
        h, w = px.shape[:2]
        return float(px[h // 4 : 3 * h // 4, w // 4 : 3 * w // 4, 0].mean())

    fine, coarse = red(100), red(2)
    assert abs(coarse - fine) < 0.06, (coarse, fine)
    assert coarse < 0.85


def test_ruling_color_alpha_lightens_the_ink():
    def draw(color):
        layer = white()
        layer.ruling(style="graph", spacing=8, weight=1, major=0, color=color)
        return layer.numpy()

    assert np.allclose(draw("#00000000")[..., :3], 1.0)
    assert draw("#000000ff")[..., 0].min() < 0.9


def test_flat_paper_has_flat_fields():
    flat = dd.Layer(96, 96)
    flat.paper("rough", tooth=0, seed=3)
    f0 = dd.paper_sheet("rough", tooth=0, seed=3, like=flat)
    lo, hi = f0["relative_height"].min_max()
    assert hi - lo < 1e-6
    full = dd.Layer(96, 96)
    full.paper("rough", tooth=1, seed=3)
    f1 = dd.paper_sheet("rough", tooth=1, seed=3, like=full)
    lo1, hi1 = f1["relative_height"].min_max()
    assert hi1 - lo1 > 0.3


def test_fringe_works_without_roughness():
    def edge(fringe):
        layer = dd.Layer(320, 320, density=1)
        layer.paper("cold_press", seed=1, _inch=100)
        layer.paper_edge(style="deckle", margin="0.2in", roughness=0, fringe=fringe, _inch=100, _seed=2)
        return layer.numpy()

    assert not np.array_equal(edge(0), edge(5))


@pytest.mark.parametrize("op", ["fold", "crumple", "wrinkle", "curl"])
def test_handling_takes_linear(op):
    def run(linear):
        layer = dd.Layer(96, 96)
        layer.paper("newsprint", seed=2)
        getattr(layer, op)(linear=linear)
        return layer.numpy()

    assert not np.allclose(run(True), run(False))


def test_disabled_fibers_and_flecks_render():
    layer = dd.Layer(64, 64)
    layer.paper("kraft", fibers=0, flecks=0)
    assert np.isfinite(layer.numpy()).all()


def _fold_row(pattern, y, w=400, h=300):
    layer = dd.Layer(w, h, density=1)
    layer.paper("hot_press", color="white", tooth=0, fibers=0, flecks=0, mottle=0, light_strength=0, _inch=100)
    layer.fold(pattern=pattern, _inch=100, _seed=1)
    px = layer.numpy()
    return px[y, :, :3].mean(-1), px[:, w // 8, :3].mean(-1)


def test_map_fold_is_crisp_creases_between_flat_panels():
    row, _ = _fold_row("map", 75)
    panels = [row[15:85], row[115:185], row[215:285], row[315:385]]
    # Panels are nearly flat: no broad bands across them.
    for p in panels:
        assert np.ptp(p) < 0.02, np.ptp(p)
    # Neighboring panels differ slightly: the tonal step of a tilted panel.
    means = [float(p.mean()) for p in panels]
    steps = [abs(a - b) for a, b in zip(means, means[1:])]
    assert min(steps) > 0.004, steps
    assert max(steps) < 0.08, steps
    # Each fold is a narrow line: its contrast sits within a few pixels of the fold.
    for x in (100, 200, 300):
        near = row[x - 3 : x + 4]
        side = np.concatenate([row[x - 14 : x - 7], row[x + 8 : x + 15]])
        assert np.ptp(near) > 2 * np.ptp(side), (x, np.ptp(near), np.ptp(side))


@pytest.mark.parametrize("pattern", ["letter", "gate"])
def test_letter_and_gate_folds_show_a_crease(pattern):
    if pattern == "letter":
        _, col = _fold_row(pattern, 0)
        line, n = col, 300
    else:
        line, _ = _fold_row(pattern, 150)
        n = 400
    for f in ((1 / 3, 2 / 3) if pattern == "letter" else (0.25, 0.75)):
        c = int(round(n * f))
        near = line[c - 3 : c + 4]
        side = np.concatenate([line[c - 14 : c - 7], line[c + 8 : c + 15]])
        assert np.ptp(near) > 2 * np.ptp(side), (pattern, c)
