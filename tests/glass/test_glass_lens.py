"""A clear magnifier shows the magnified picture without veiling it."""

import numpy as np

import doodla as dd


def _luma(a):
    return 0.2126 * a[..., 0] + 0.7152 * a[..., 1] + 0.0722 * a[..., 2]


def _dark_picture(n=256):
    yy, xx = np.mgrid[0:n, 0:n]
    a = np.zeros((n, n, 4), np.float32)
    a[..., 3] = 1
    base = 0.10 + 0.05 * np.sin(xx / 7.0) * np.cos(yy / 9.0)
    a[..., 0], a[..., 1], a[..., 2] = base * 1.1, base, base * 0.8
    return a


def test_magnifier_over_a_dark_picture_is_not_milky():
    a = _dark_picture()
    lens = dd.Layer.from_numpy(a.copy())
    lens.magnifier(center=(128, 128), radius=80)
    yy, xx = np.mgrid[0:256, 0:256]
    r = np.hypot(xx + 0.5 - 128, yy + 0.5 - 128)
    inside = r < 0.85 * 80
    src, out = _luma(a), _luma(lens.numpy())
    # The texture is statistically even, so magnifying it keeps its mean: the lens may
    # add a small highlight, never a gray haze over the whole picture.
    assert abs(out[inside].mean() - src[inside].mean()) < 0.02, (out[inside].mean(), src[inside].mean())
    # The rim still catches a thin bright line.
    rim = (r > 80 - 3) & (r < 80)
    assert out[rim].mean() > src[inside].mean() + 0.03
