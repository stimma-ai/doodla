import numpy as np
import pytest

import doodla as dd


def disc(n=128, r=0.3, color=(0.2, 0.4, 0.8)):
    """A colored disc on transparency."""
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    a = np.zeros((n, n, 4), np.float32)
    a[..., :3] = color
    a[..., 3] = np.clip(n * r - np.hypot(xx - n / 2, yy - n / 2) + 0.5, 0, 1)
    return dd.Layer.from_numpy(a)


def picture(w=96, h=128):
    """An opaque picture: a horizontal ramp with a blue block."""
    a = np.ones((h, w, 4), np.float32)
    a[..., 0] = np.linspace(0.1, 0.9, w)[None, :]
    a[..., 1] = 0.5
    a[..., 2] = 0.3
    a[h // 3 : h // 2, w // 3 : w // 2, :3] = (0.1, 0.2, 0.9)
    return dd.Layer.from_numpy(a)


def bounds(px, thr=0.5):
    ys, xs = np.nonzero(px[..., 3] > thr)
    return xs.min(), ys.min(), xs.max() + 1, ys.max() + 1


def test_sticker_adds_a_white_border_and_keeps_the_picture_in_place():
    lay = disc()
    before = lay.extent
    lay.sticker(border=6, shadow=0.0)
    after = lay.extent
    assert lay.width > 128 and after[0] < before[0]
    px = lay.numpy()
    # The picture's center is unchanged in the document.
    cx = int(round((64 - after[0]) * lay.density))
    assert np.allclose(px[cx, cx, :3], (0.2, 0.4, 0.8), atol=0.02)
    # A white border about 6 units beyond the disc.
    ring = int(round((64 + 128 * 0.3 + 3 - after[0]) * lay.density))
    assert px[cx, ring, 3] > 0.99 and px[cx, ring, :3].min() > 0.9
    far = int(round((64 + 128 * 0.3 + 12 - after[0]) * lay.density))
    assert px[cx, far, 3] < 0.05


def test_sticker_is_deterministic_and_peels():
    a, b = disc(), disc()
    a.sticker(peel=0.25, gloss=0.5, seed=3)
    b.sticker(peel=0.25, gloss=0.5, seed=3)
    assert np.array_equal(a.numpy(), b.numpy())
    c = disc()
    c.sticker(seed=3)
    assert np.abs(a.numpy() - c.numpy()).max() > 0.2


@pytest.mark.parametrize("style", ["torn", "scissor", "deckle", "pinking", "rounded"])
def test_trim_cuts_inward_and_keeps_size(style):
    lay = picture()
    lay.trim(style=style, size=8, seed=2)
    px = lay.numpy()
    assert lay.size == (96, 128)
    assert px[64, 48, 3] > 0.99
    if style in ("torn", "rounded"):
        assert px[0, 0, 3] < 0.05 and px[-1, -1, 3] < 0.05
    if style != "rounded":
        edge = np.concatenate([px[0, :, 3], px[-1, :, 3], px[:, 0, 3], px[:, -1, 3]])
        assert edge.mean() < 0.6


def test_torn_edge_shows_a_white_core():
    a = np.ones((128, 128, 4), np.float32)
    a[..., :3] = 0.05
    lay = dd.Layer.from_numpy(a)
    lay.trim(style="torn", size=12, seed=1)
    px = lay.numpy()
    rgb = px[..., :3] / np.maximum(px[..., 3:4], 1e-6)
    core = (px[..., 3] > 0.9) & (rgb.mean(-1) > 0.8)
    assert core.sum() > 200


def test_trim_sides_and_bad_side():
    lay = picture()
    lay.trim(style="torn", size=10, sides="top")
    px = lay.numpy()
    assert px[-1, 48, 3] > 0.99 and px[0, 48, 3] < 0.5
    with pytest.raises(ValueError, match="top"):
        picture().trim(sides="tpo")


@pytest.mark.parametrize("style", ["instant", "print", "film", "slide", "stamp", "mat"])
def test_frames_grow_around_the_picture(style):
    lay = picture()
    lay.frame(style=style)
    assert lay.width > 96 and lay.height > 128
    x0, y0, w, h = lay.extent
    assert x0 < 0 and y0 < 0 and x0 + w > 96 and y0 + h > 128
    px = lay.numpy()
    # The picture itself is still there, at its old document position.
    cx, cy = int(round((60 - x0) * lay.density)), int(round((40 - y0) * lay.density))
    assert abs(px[cy, cx, 1] - 0.5) < 0.12


def test_instant_frame_is_wider_at_the_bottom():
    lay = picture()
    lay.frame(style="instant")
    x0, y0, w, h = lay.extent
    assert (y0 + h - 128) > 2.5 * (-y0)


@pytest.mark.parametrize("style", ["drop", "contact", "long", "lifted"])
def test_shadows_fall_down_and_right(style):
    lay = picture(64, 64)
    lay.shadow(style=style)
    x0, y0, w, h = lay.extent
    px = lay.numpy()
    below = int(round((64 + 2 - y0) * lay.density))
    col = int(round((48 - x0) * lay.density))
    assert px[below, col, 3] > 0.05
    assert px[below, col, :3].max() < 0.05


def test_palette_has_roles_and_finds_small_vivid_colors():
    a = np.ones((100, 100, 4), np.float32)
    a[..., :3] = (0.12, 0.1, 0.08)
    a[:30, :, :3] = (0.92, 0.9, 0.85)
    a[60:68, 40:60, :3] = (0.1, 0.3, 0.85)
    pal = dd.palette(image=dd.Layer.from_numpy(a), n=3)
    assert len(pal["colors"]) == 3 and abs(sum(pal["weights"]) - 1) < 1e-4
    assert pal["darkest"] == pal["colors"][0]
    assert pal["accent"].startswith("#")
    r, g, b = (int(pal["accent"][i : i + 2], 16) / 255 for i in (1, 3, 5))
    assert b > r + 0.3


def test_palette_feeds_the_color_filters():
    pal = dd.palette(image=picture(), n=4)
    lay = picture()
    lay.match_color(palette=pal["colors"])
    lay.duotone(dark=pal["darkest"], light=pal["lightest"])
    assert lay.numpy()[..., 3].min() > 0.99


def test_paste_defaults_to_the_pictures_own_position():
    page = dd.Layer(200, 200)
    page.paste(image=picture(40, 20))
    b = bounds(page.numpy())
    assert b == (0, 0, 40, 20)
    page = dd.Layer(200, 200)
    page.paste(image=picture(40, 20), x=100, y=100)
    assert bounds(page.numpy()) == (80, 90, 120, 110)


@pytest.mark.parametrize("layout", ["scatter", "stack", "grid", "fan"])
def test_collage_layouts(layout):
    imgs = [picture(48, 64), disc(64), picture(64, 48)]
    a = dd.collage(images=imgs, layout=layout, seed=5)
    b = dd.collage(images=imgs, layout=layout, seed=5)
    assert np.array_equal(a.numpy(), b.numpy())
    assert a.numpy()[..., 3].mean() > 0.1


def test_fixings_draw_where_asked():
    for op, kw in [
        ("tape", dict(x=100, y=100)),
        ("paper_clip", dict(x=100, y=100)),
        ("push_pin", dict(x=100, y=100)),
        ("photo_corners", dict(x=40, y=40, width=120, height=120)),
    ]:
        page = dd.Layer(200, 200)
        getattr(page, op)(**kw, _inch=100.0)
        px = page.numpy()
        assert px[..., 3].max() > 0.5, op
        x0, y0, x1, y1 = bounds(px, 0.2)
        assert x0 < 100 < x1 or op == "photo_corners", op
