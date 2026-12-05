"""Regression tests for convolution, morphology and alpha edits (premultiplied pixels)."""

import numpy as np

import doodla as dd


def layer(a):
    return dd.Layer.from_numpy(np.ascontiguousarray(a, np.float32), premultiplied=True)


def opaque(h, w, v=0.0):
    a = np.zeros((h, w, 4), np.float32)
    a[..., :3] = v
    a[..., 3] = 1.0
    return a


def test_signed_convolution_leaves_no_color_without_coverage():
    a = np.zeros((1, 3, 4), np.float32)
    a[0, 0] = [1, 0, 0, 1]
    a[0, 1] = [0, 0, 1, 1]
    x = layer(a)
    x.convolve(kernel=[[1, -1, 0]], alpha=True, edges="transparent")
    px = x.numpy(premultiplied=True)[0]
    assert np.all(px[px[:, 3] <= 0] == 0)


def test_signed_convolution_vector_path_leaves_no_color_without_coverage():
    # Wide enough for the vector interior path.
    a = np.zeros((3, 40, 4), np.float32)
    a[:, ::2] = [1, 0, 0, 1]
    a[:, 1::2] = [0, 0, 1, 1]
    x = layer(a)
    x.convolve(kernel=[[1, -1, 0]], alpha=True, edges="transparent")
    px = x.numpy(premultiplied=True)
    assert np.all(px[px[..., 3] <= 0] == 0)


def test_convolution_turns_the_kernel():
    a = opaque(1, 5)
    a[0, 2, :3] = 1.0
    x = layer(a)
    x.convolve(kernel=[[1, 0, 0]], edges="extend")
    # The left-hand tap of a true convolution moves the impulse left.
    assert x.numpy(premultiplied=True)[0, :, 0].tolist() == [0, 1, 0, 0, 0]


def test_fractional_opening_never_brightens_and_closing_never_darkens():
    a = opaque(1, 5)
    a[0, 2, :3] = 1.0
    x = layer(a)
    x.opening(radius=0.5, shape="square")
    assert np.all(x.numpy(premultiplied=True)[..., 0] <= a[..., 0] + 1e-6)
    b = opaque(1, 5, 1.0)
    b[0, 2, :3] = 0.0
    y = layer(b)
    y.closing(radius=0.5, shape="square")
    assert np.all(y.numpy(premultiplied=True)[..., 0] >= b[..., 0] - 1e-6)


def test_shrink_removes_a_one_pixel_line():
    for h, w in [(1, 3), (9, 3)]:
        a = np.zeros((h, w, 4), np.float32)
        a[:, 1] = 1.0
        x = layer(a)
        x.shrink(distance=0.5)
        assert x.numpy(premultiplied=True)[h // 2, 1, 3] < 0.02
        y = layer(a)
        y.shrink(distance=0.25)
        assert abs(y.numpy(premultiplied=True)[h // 2, 1, 3] - 0.5) < 0.1


def test_shrink_of_a_thick_bar_moves_each_edge():
    a = np.zeros((9, 12, 4), np.float32)
    a[:, 3:9] = 1.0
    x = layer(a)
    x.shrink(distance=1.5)
    al = x.numpy(premultiplied=True)[4, :, 3]
    assert abs(al.sum() - 3.0) < 0.05


def test_tiny_grow_keeps_fringe_color():
    a = np.zeros((1, 5, 4), np.float32)
    a[0, :3] = [1, 0, 0, 1]
    a[0, 3] = [0, 0, 0.05, 0.05]
    x = layer(a)
    x.grow(distance=0.01)
    px = x.numpy(premultiplied=True)[0, 3]
    assert px[2] >= 0.049 and px[0] < 0.02


def test_fill_transparent_composites_the_original_once():
    a = np.zeros((1, 3, 4), np.float32)
    a[0, 0] = [1, 0, 0, 1]
    a[0, 1] = [0, 0, 0.5, 0.5]
    x = layer(a)
    x.fill_transparent()
    px = x.numpy(premultiplied=True)[0]
    assert np.allclose(px[:, 3], 1.0)
    # Straight blue at half coverage over a background mixed from the neighbors.
    assert np.allclose(px[1], [1 / 3, 0, 2 / 3, 1], atol=1e-5)
    assert np.all(px[0] == [1, 0, 0, 1])


def test_lens_highlight_threshold_reads_encoded_values_in_encoded_mode():
    a = opaque(9, 9)
    a[4, 4, :3] = 0.5
    x, y = layer(a), layer(a)
    x.lens_blur(radius=2, threshold=0.6, highlights=1, linear=False)
    y.lens_blur(radius=2, threshold=0.6, highlights=0, linear=False)
    assert np.allclose(x.numpy(premultiplied=True), y.numpy(premultiplied=True))
