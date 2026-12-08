"""Regression tests for blur behavior: symmetry, paths that leave the layer, Field radii."""

import time

import numpy as np
import pytest

import doodla as dd


def layer(a):
    return dd.Layer.from_numpy(np.ascontiguousarray(a, np.float32), premultiplied=True)


def opaque(h, w, v=0.0):
    a = np.zeros((h, w, 4), np.float32)
    a[..., :3] = v
    a[..., 3] = 1.0
    return a


@pytest.mark.parametrize("radius", [7.99, 8.0, 12.5, 40.0])
@pytest.mark.parametrize("width", [17, 16, 33])
def test_gaussian_is_mirror_symmetric(radius, width):
    a = opaque(3, width)
    a[1, 0, :3] = 1.0
    b = a[:, ::-1].copy()
    x, y = layer(a), layer(b)
    x.blur(radius=radius, edges="extend", linear=False)
    y.blur(radius=radius, edges="extend", linear=False)
    assert np.abs(x.numpy(premultiplied=True)[:, ::-1] - y.numpy(premultiplied=True)).max() < 1e-5


def test_huge_gaussian_radius_on_a_tiny_layer_returns_quickly():
    x = layer(opaque(1, 1, 0.5))
    t = time.perf_counter()
    x.blur(radius=65536, edges="extend")
    assert time.perf_counter() - t < 0.1
    assert abs(x.numpy(premultiplied=True)[0, 0, 0] - 0.5) < 1e-3


@pytest.mark.parametrize("op", ["blur", "lens_blur"])
def test_absurd_radius_field_is_clamped_not_hung(op):
    x = layer(opaque(4, 4, 0.25))
    t = time.perf_counter()
    getattr(x, op)(radius=dd.Field(np.full((4, 4), 1e20, np.float32)))
    assert time.perf_counter() - t < 2.0
    assert np.isfinite(x.numpy(premultiplied=True)).all()


def test_flat_radius_field_matches_the_number():
    a = opaque(1, 9)
    a[0, 4, :3] = 1.0
    for r in (1.0, 8.0):
        x, y = layer(a), layer(a)
        x.blur(radius=r, edges="extend", linear=False)
        y.blur(radius=dd.Field(np.full((1, 9), r, np.float32)), edges="extend", linear=False)
        assert np.abs(x.numpy(premultiplied=True) - y.numpy(premultiplied=True)).max() < 1e-6


@pytest.mark.parametrize("r", [0.7, 1.0, 2.0, 5.0, 13.0, 33.0])
def test_varying_radius_kernel_stays_close_to_the_gaussian(r):
    a = opaque(1, 257)
    a[0, 128, :3] = 1.0
    f = np.full((1, 257), r, np.float32)
    f[0, 0] += 0.01  # not flat, so the varying path runs
    x, y = layer(a), layer(a)
    x.blur(radius=r, edges="extend", linear=False)
    y.blur(radius=dd.Field(f), edges="extend", linear=False)
    px, py = x.numpy(premultiplied=True)[0, :, 0], y.numpy(premultiplied=True)[0, :, 0]
    assert np.abs(px - py).max() / px.max() < 0.08


def test_path_blurs_keep_coverage_that_leaves_the_layer():
    one = np.ones((1, 1, 4), np.float32)
    x = layer(one)
    x.motion_blur(distance=8, edges="transparent")
    # A uniform streak of length 8 through the pixel center covers it for 1/8 of the time.
    assert abs(x.numpy(premultiplied=True)[0, 0, 3] - 0.125) < 0.01
    y = layer(one)
    y.spin_blur(angle=3.14, center=(-2, 0.5), edges="transparent")
    assert y.numpy(premultiplied=True)[0, 0, 3] > 0.05
    z = layer(one)
    z.zoom_blur(strength=4, center=(-5, 0.5), edges="transparent")
    assert z.numpy(premultiplied=True)[0, 0, 3] > 0.05


def test_motion_blur_of_a_dot_is_a_uniform_streak():
    a = np.zeros((9, 64, 4), np.float32)
    a[4, 32] = 1.0
    x = layer(a)
    x.motion_blur(distance=20, edges="transparent", linear=False)
    row = x.numpy(premultiplied=True)[4, :, 3]
    assert abs(row.sum() - 1.0) < 1e-3
    inner = row[24:41]
    assert inner.max() / inner.min() < 1.3
