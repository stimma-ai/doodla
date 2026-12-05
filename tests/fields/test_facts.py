import numpy as np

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


def test_seam_error():
    x = np.linspace(0, 2 * np.pi, 64, endpoint=False)
    smooth = dd.Field(np.tile(np.sin(x), (64, 1)))
    ramp = dd.Field(np.tile(np.linspace(0, 1, 64), (64, 1)))
    assert dd.seam_error(smooth) < 1.5
    assert dd.seam_error(ramp) > 10
