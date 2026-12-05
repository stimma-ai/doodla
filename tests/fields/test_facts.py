import numpy as np
import pytest

import doodla as dd


def _layer(w, h, density=1.0):
    return np.zeros((h, w, 4), np.float32), density


def test_facts_of_a_transparent_layer():
    a = np.zeros((50, 100, 4), np.float32)
    a[20:50, 10:30] = (1, 0, 0, 1)
    layer = dd.Layer.from_numpy(a, density=2)
    f = layer.facts()
    assert f["ink_box"] == [5.0, 10.0, 10.0, 15.0]
    assert f["mean_color"] == "#ff0000"
    assert f["leaves_canvas"] and f["touches"] == ["bottom"]
    assert f["clear_rect"] == [15.0, 0.0, 35.0, 25.0]
    assert abs(f["coverage"] - 0.12) < 1e-3
    assert f == dd.facts(layer)


def test_facts_of_an_opaque_canvas():
    a = np.ones((64, 64, 4), np.float32)
    a[..., :3] = (0.95, 0.94, 0.9)
    a[20:30, 20:40, :3] = (0.1, 0.1, 0.3)
    f = dd.Layer.from_numpy(a).facts()
    assert f["background"] == "#f2f0e6"
    assert f["ink_box"] == [20.0, 20.0, 20.0, 10.0]
    assert not f["leaves_canvas"]
    assert f["margins"]["left"] == 20.0
    assert len(f["dominant_colors"]) == 1


def test_contrast_of_text_on_a_background():
    text = np.zeros((20, 20, 4), np.float32)
    text[5:15, 5:15] = (0, 0, 0, 1)
    back = np.ones((20, 20, 4), np.float32)
    r = dd.Layer.from_numpy(text).contrast(behind=dd.Layer.from_numpy(back))
    assert r["ratio"] == 21.0 and r["passes"] == "AAA"
    gray = back.copy()
    gray[..., :3] = 0.45
    r = dd.Layer.from_numpy(text).contrast(behind=dd.Layer.from_numpy(gray))
    assert 3 < r["ratio"] < 5


def test_contrast_between_regions():
    a = np.ones((20, 40, 4), np.float32)
    a[:, 20:, :3] = 0
    r = dd.contrast(dd.Layer.from_numpy(a), region=(0, 0, 20, 20), against=(20, 0, 20, 20))
    assert r["ratio"] == 21.0


def test_contrast_large_region_percentiles():
    # Exercises the >32768-pixel histogram path and verifies it matches the exact sort path.
    ink = np.zeros((256, 256, 4), np.float32)
    ink[:, :] = (0, 0, 0, 1)
    back = np.ones((256, 256, 4), np.float32)
    # 12.5% of pixels on mid-gray background (lower contrast), 87.5% on white (21:1).
    back[:32, :, :3] = 0.45
    big = dd.Layer.from_numpy(ink).contrast(behind=dd.Layer.from_numpy(back))

    ink_s = np.zeros((64, 64, 4), np.float32)
    ink_s[:, :] = (0, 0, 0, 1)
    back_s = np.ones((64, 64, 4), np.float32)
    back_s[:8, :, :3] = 0.45
    small = dd.Layer.from_numpy(ink_s).contrast(behind=dd.Layer.from_numpy(back_s))

    assert abs(big["ratio"] - small["ratio"]) < 0.02
    assert abs(big["worst"] - small["worst"]) < 0.05
    assert big["passes"] == small["passes"] == "AA large text"


def test_seam_error():
    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    smooth = dd.Field(np.tile(np.sin(x), (64, 1)))
    ramp = dd.Field(np.tile(np.linspace(0, 1, 64), (64, 1)))
    assert dd.seam_error(smooth) < 1.5
    assert dd.seam_error(ramp) > 10


def test_contrast_judges_the_worst_part_of_the_ink():
    # 100 black pixels; the first four sit on black, the rest on white.
    ink = np.zeros((10, 10, 4), np.float32)
    ink[..., 3] = 1
    back = np.ones((10, 10, 4), np.float32)
    back[0, :4, :3] = 0
    r = dd.Layer.from_numpy(ink).contrast(behind=dd.Layer.from_numpy(back))
    assert r["worst"] == 1.0 and r["passes"] == "fails"
    assert r["worst_at"] == [0.5, 0.5]


def test_contrast_of_translucent_and_antialiased_ink():
    # 49% opaque black over white is ink, at its own opacity.
    ink = np.zeros((10, 10, 4), np.float32)
    ink[..., 3] = 0.49
    back = np.ones((10, 10, 4), np.float32)
    r = dd.Layer.from_numpy(ink).contrast(behind=dd.Layer.from_numpy(back))
    assert 3.5 < r["worst"] < 4.2 and r["passes"] == "AA large text"
    # Antialiased edges of solid black text count as the black they belong to.
    text = np.zeros((20, 20, 4), np.float32)
    text[5:15, 5:15, 3] = 1
    text[4, 5:15, 3] = 0.6
    text[15, 5:15, 3] = 0.3
    r = dd.Layer.from_numpy(text).contrast(behind=dd.Layer.from_numpy(np.ones((20, 20, 4), np.float32)))
    assert r["worst"] == 21.0 and r["passes"] == "AAA"


def test_clear_rect_finds_thin_clear_space():
    a = np.zeros((1, 1024, 4), np.float32)
    a[0, ::2, 3] = 1
    r = dd.Layer.from_numpy(a).facts()["clear_rect"]
    assert r is not None and r[2] * r[3] == 1
    b = np.zeros((1, 4096, 4), np.float32)
    b[0, ::2, 3] = 1
    r = dd.Layer.from_numpy(b).facts()["clear_rect"]
    assert r is not None and r[2] * r[3] == 1


def test_dominant_colors_see_a_thin_line():
    a = np.zeros((1024, 1024, 4), np.float32)
    a[:, 101] = (1, 0, 0, 1)
    dom = dd.Layer.from_numpy(a).facts()["dominant_colors"]
    assert dom and dom[0]["color"] == "#ff0000"


def test_thin_tiles_measure_their_seams():
    f = dd.Field(np.tile(np.array([[0, 1]], np.float32), (4, 1)), extent=(0, 0, 2, 4))
    assert f.seam_error() == pytest.approx(1.0)
    g = dd.Field(np.array([[0, 0.1, 0.2, 1.0]], np.float32), extent=(0, 0, 4, 1))
    assert g.seam_error() > 2
