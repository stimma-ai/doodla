import numpy as np

import doodla as dd
from doodla import inputs, sheets


def test_standard_inputs():
    s = inputs.scene(128)
    assert s.size == (128, 128) and s.extent[2] == inputs.DOC
    assert np.allclose(s.numpy()[..., 3], 1)
    sh = inputs.shapes(128).numpy()
    assert sh[..., 3].min() == 0 and sh[..., 3].max() > 0.99
    assert inputs.gradients(64).size == (64, 64)
    for name in inputs.photos():
        assert inputs.photo(name, 64).size == (64, 64)


def test_grid_composes_labeled_cells():
    cells = [inputs.scene(64), inputs.shapes(64), dd.noise(scale=20, size=(64, 64)), None]
    pic = sheets.grid(cells, ["a", "b", "c", ""], cols=2, cell=64, title="t")
    assert pic.width > 128 and pic.height > 128


def test_sweep_any_op():
    pic = sheets.sweep("blur", steps=3, px=48)
    assert pic.width > 3 * 48


def test_look_and_compare(tmp_path):
    a = dd.Layer.from_numpy(np.ones((40, 60, 4), np.float32) * 0.5)
    b = a.copy().blur(3)
    view = dd.look(a, grid=True, path=tmp_path / "look.png")
    assert (tmp_path / "look.png").is_file() and view.width > 60
    crop = dd.look(a, region=(10, 10, 20, 10), grid=False)
    assert crop.width >= 20
    cmp = dd.compare(a, b)
    assert cmp.width > 3 * 60


def test_nice_step():
    from doodla.look import nice_step

    assert nice_step(1000) == 100
    assert nice_step(504) == 100
    assert nice_step(7.2) == 1
