"""The common jobs are one call each, with defaults that put the growth in the right
place: a vine border, a wreath around text, a garland across the top, a tree here,
coral inside letters, lightning from here to there, frost from the corners, and
crackle over an image."""

import numpy as np

import doodla as dd

W, H = 400, 300


def pts(lines):
    return np.concatenate([np.asarray(l)[:, :2] for l in lines])


def test_vine_border_around_the_page():
    p = pts(dd.vine(extent=(W, H), seed=1))
    edge = np.minimum.reduce([p[:, 0], W - p[:, 0], p[:, 1], H - p[:, 1]])
    assert np.median(edge) < 0.15 * H
    assert (edge > 0.3 * H).mean() < 0.02


def test_wreath_around_text():
    title = dd.text_field("Hello", x=200, y=170, font_size=60, align="center", weight=800, like=dd.Layer(W, H))
    a = title.numpy()
    ys, xs = np.nonzero(a > 0.5)
    x0, x1, y0, y1 = xs.min(), xs.max() + 1, ys.min(), ys.max() + 1
    lines = dd.wreath(around=title, extent=(W, H), seed=2)
    p = pts(lines)
    # Centered on the text, and the stems stay clear of the letters.
    assert abs(np.median(p[:, 0]) - (x0 + x1) / 2) < 15
    assert abs(np.median(p[:, 1]) - (y0 + y1) / 2) < 15
    inside = (p[:, 0] > x0) & (p[:, 0] < x1) & (p[:, 1] > y0) & (p[:, 1] < y1)
    assert inside.mean() < 0.02
    # A wide title gets a wide wreath.
    assert np.ptp(p[:, 0]) > np.ptp(p[:, 1]) * 1.3
    # A rectangle works the same way.
    q = pts(dd.wreath(around=(100, 120, 200, 60), extent=(W, H), seed=2))
    assert abs(np.median(q[:, 0]) - 200) < 15 and abs(np.median(q[:, 1]) - 150) < 15


def test_garland_across_the_top():
    p = pts(dd.garland(extent=(W, H), seed=1))
    assert p[:, 1].max() < H * 0.75
    assert p[:, 0].min() < W * 0.15 and p[:, 0].max() > W * 0.85


def test_tree_here():
    lines = dd.tree(base=(120, 280), height=150, extent=(W, H), seed=1)
    trunk = np.asarray(lines[0])
    np.testing.assert_allclose(trunk[0, :2], (120, 280), atol=1e-3)
    p = pts(lines)
    assert p[:, 1].min() > 280 - 160 and abs(np.median(p[:, 0]) - 120) < 40


def test_coral_inside_letters():
    letters = dd.text_field("OK", x=200, y=230, font_size=200, align="center", weight=900, like=dd.Layer(W, H))
    f = dd.reaction_diffusion(pattern="coral", inside=letters, scale=8, like=dd.Layer(W, H)).numpy()
    m = letters.numpy()
    assert f[m < 0.01].max() == 0
    assert f[m > 0.99].mean() > 0.2


def test_lightning_from_here_to_there():
    lines = dd.lightning(start=(50, 20), end=(330, 280), seed=3)
    np.testing.assert_allclose(np.asarray(lines[0])[0, :2], (50, 20), atol=1e-3)
    ends = np.array([np.asarray(l)[-1, :2] for l in lines])
    assert np.hypot(*(ends - (330, 280)).T).min() < 1e-3


def test_frost_from_the_corners():
    p = pts(dd.frost(corners=True, extent=(W, H), seed=1))
    cx, cy = np.abs(p[:, 0] - W / 2), np.abs(p[:, 1] - H / 2)
    # Ice near every corner, the middle clear.
    for sx in (0, W):
        for sy in (0, H):
            assert (np.hypot(p[:, 0] - sx, p[:, 1] - sy) < 0.25 * H).sum() > 20
    assert ((cx < W * 0.12) & (cy < H * 0.12)).sum() == 0


def test_crackle_over_an_image():
    photo = dd.Canvas(W, H)
    photo.no_stroke()
    photo.fill(200, 150, 90)
    photo.rect(100, 60, 200, 180)
    p = pts(dd.cracks(style="glaze", inside=photo, extent=(W, H), seed=1))
    assert p[:, 0].min() > 95 and p[:, 0].max() < 305
    assert p[:, 1].min() > 55 and p[:, 1].max() < 245
    assert len(p) > 200
