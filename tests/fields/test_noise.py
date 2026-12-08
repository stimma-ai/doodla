import numpy as np
import pytest

import doodla as dd


def test_noise_is_seeded_and_in_range():
    a = dd.noise(scale=16, extent=(64, 48), seed=3).numpy()
    b = dd.noise(scale=16, extent=(64, 48), seed=3).numpy()
    c = dd.noise(scale=16, extent=(64, 48), seed=4).numpy()
    assert a.shape == (48, 64)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.min() > -0.1 and a.max() < 1.1 and a.max() - a.min() > 0.3


def test_noise_follows_a_layer_grid():
    layer = dd.Layer(32, 16, density=2)
    f = dd.noise(scale="4px", like=layer, kind="cellular")
    assert f.size == (64, 32) and f.extent == (0, 0, 32, 16)


def test_noise_needs_a_grid():
    with pytest.raises(TypeError, match="needs a canvas"):
        dd.noise(scale=10)


def test_noise_drives_a_blur():
    layer = dd.Layer(64, 64, background="#336699")
    layer.blur(radius=1, mask=dd.noise(scale=20, like=layer))


def test_tiled_3d_simplex_is_seamless_and_varies_with_z():
    a = dd.noise(scale=32, kind="simplex", z=0.4, tile=True, extent=(128, 128), seed=5)
    b = dd.noise(scale=32, kind="simplex", z=1.1, tile=True, extent=(128, 128), seed=5)
    assert a.seam_error() < 1.5
    assert b.seam_error() < 1.5
    assert np.abs(a.numpy() - b.numpy()).mean() > 0.05

