"""p5's filter() verb: each mode matches p5's documented behavior."""

import numpy as np
import pytest

import doodla as dd


def _canvas(px):
    """A canvas from a list of rows of (r, g, b) levels, opaque."""
    a = np.asarray(px, np.uint8)
    h, w = a.shape[:2]
    c = dd.Canvas(w, h, density=1)
    c.load_pixels()
    c.pixels[..., :3] = a
    c.pixels[..., 3] = 255
    c.update_pixels()
    return c


def _rgb(c, x, y):
    return tuple(int(v) for v in c.load_pixels()[y, x, :3])


def test_blur_without_a_parameter_is_radius_one():
    rng = np.random.default_rng(3)
    px = rng.integers(0, 256, (24, 24, 3))
    a, b = _canvas(px), _canvas(px)
    a.filter("BLUR")
    b.blur(radius=1)
    np.testing.assert_array_equal(a.numpy(), b.numpy())
    c = _canvas(px)
    c.blur(radius=4)
    assert np.abs(c.numpy() - a.numpy()).max() > 0.05


def test_gray_uses_p5_weights_on_encoded_values():
    c = _canvas([[(255, 0, 0), (0, 255, 0), (0, 0, 255), (200, 100, 50)]])
    c.filter("GRAY")
    got = c.numpy()[0, :, :3]
    assert np.allclose(got, got[:, :1], atol=1e-6), "gray"
    want = [77 / 256, 151 / 256, 28 / 256, (77 * 200 + 151 * 100 + 28 * 50) / 256 / 255]
    np.testing.assert_allclose(got[:, 0], want, atol=2e-3)


def test_erode_takes_the_darkest_whole_pixel():
    # Red (brightness 60) next to blue (brightness 28): the darker neighbor wins whole;
    # a per-channel minimum would give black.
    red, blue, white = (200, 0, 0), (0, 0, 255), (255, 255, 255)
    c = _canvas([[white, white, white], [white, red, blue], [white, white, white]])
    c.filter("ERODE")
    assert _rgb(c, 1, 1) == blue
    assert _rgb(c, 0, 0) == white  # only white around it (diagonals do not count)
    assert _rgb(c, 0, 1) == red  # its right neighbor


def test_dilate_takes_the_brightest_whole_pixel():
    blue, gray, black = (0, 0, 255), (100, 100, 100), (0, 0, 0)
    c = _canvas([[black, black, black], [gray, blue, black], [black, black, black]])
    c.filter("DILATE")
    assert _rgb(c, 1, 1) == gray  # a per-channel maximum would give (100, 100, 255)
    assert _rgb(c, 2, 1) == blue
    assert _rgb(c, 2, 0) == black


def test_erode_parameter_repeats_and_edges_have_no_outside():
    px = [[(255, 255, 255)] * 5 for _ in range(5)]
    px[2][4] = (0, 0, 0)
    c = _canvas(px)
    c.filter("ERODE", 2)
    a = c.load_pixels()[..., 0]
    # Two steps of the four-neighbor cross from the dark pixel on the right edge.
    want = np.full((5, 5), 255)
    for y in range(5):
        for x in range(5):
            if abs(y - 2) + abs(x - 4) <= 2:
                want[y, x] = 0
    np.testing.assert_array_equal(a, want)


def test_named_ops_keep_their_own_behavior():
    c = _canvas([[(255, 255, 255)] * 6 for _ in range(6)])
    with pytest.raises(TypeError):
        c.filter("ERODE", amount=0.5)
    c.erode(radius=1.0)  # the richer op is still there
