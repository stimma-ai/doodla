"""Regression tests for smoothing and sharpening on artwork with transparency."""

import numpy as np

import doodla as dd


def layer(a):
    return dd.Layer.from_numpy(np.ascontiguousarray(a, np.float32), premultiplied=True)


def px(x):
    return x.numpy(premultiplied=True)


def test_surface_blur_keeps_a_flat_paint_color_on_transparency():
    a = np.zeros((1, 3, 4), np.float32)
    a[0, 1] = [0.4, 0, 0, 1]
    x = layer(a)
    x.surface_blur(radius=1, threshold=0.5)
    p = px(x)[0]
    covered = p[:, 3] > 1e-6
    assert np.allclose(p[covered, 0] / p[covered, 3], 0.4, atol=1e-4)


def test_surface_blur_of_a_cutout_keeps_its_colors():
    a = np.zeros((32, 32, 4), np.float32)
    a[8:24, 8:16] = [0.8, 0.2, 0.1, 1]
    a[8:24, 16:24] = [0.1, 0.3, 0.7, 1]
    x = layer(a)
    x.surface_blur(radius=4, threshold=0.1)
    p = px(x)
    s = p[..., :3] / np.maximum(p[..., 3:], 1e-6)
    assert np.allclose(s[16, 9], [0.8, 0.2, 0.1], atol=0.02)
    assert np.allclose(s[16, 22], [0.1, 0.3, 0.7], atol=0.02)


def test_denoise_spreads_no_color_into_empty_pixels():
    a = np.zeros((21, 21, 4), np.float32)
    a[10, 10] = [1, 0, 0, 1]
    x = layer(a)
    x.denoise()
    p = px(x)
    empty = p[..., 3] <= 0
    assert np.abs(p[empty][:, :3]).max() == 0


def test_unsharp_mask_puts_no_rim_on_a_flat_cutout():
    a = np.zeros((1, 3, 4), np.float32)
    a[0, 1] = [0.5, 0.5, 0.5, 1]
    for op, kw in [("sharpen", {"radius": 1}), ("clarity", {"radius": 3}), ("smart_sharpen", {"radius": 1})]:
        x = layer(a)
        getattr(x, op)(**kw)
        assert abs(px(x)[0, 1, 0] - 0.5) < 0.01, op


def test_remove_dust_with_no_radius_does_nothing():
    a = np.zeros((1, 5, 4), np.float32)
    a[..., 3] = 1
    a[0, 2, :3] = 1
    x = layer(a)
    x.remove_dust(radius=0)
    assert px(x)[0, 2, 0] == 1.0


def test_median_of_a_lone_dot_is_empty():
    a = np.zeros((1, 5, 4), np.float32)
    a[0, 2] = [1, 0, 0, 1]
    x = layer(a)
    x.median(radius=1)
    assert np.abs(px(x)).max() == 0
