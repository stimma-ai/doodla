import numpy as np
import pytest

import doodla as dd
from doodla import _native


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
    # A peel needs more room; compare the two on the unpeeled sticker's grid.
    ox = round((c.extent[0] - a.extent[0]) * a.density)
    oy = round((c.extent[1] - a.extent[1]) * a.density)
    pa = a.numpy()[oy : oy + c.height, ox : ox + c.width]
    assert np.abs(pa - c.numpy()).max() > 0.2


@pytest.mark.parametrize("style", ["torn", "scissor", "deckle", "pinking", "rounded"])
def test_trim_cuts_inward_and_keeps_size(style):
    lay = picture()
    lay.trim(style=style, size=8, seed=2)
    px = lay.numpy()
    assert lay.size == (96, 128)
    assert px[64, 48, 3] > 0.99
    if style in ("torn", "rounded", "pinking", "scissor"):
        assert px[0, 0, 3] < 0.05 and px[-1, -1, 3] < 0.05
        assert px[0, -1, 3] < 0.05 and px[-1, 0, 3] < 0.05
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
    lay.duotone(dark_color=pal["darkest"], light_color=pal["lightest"])
    assert lay.numpy()[..., 3].min() > 0.99


def test_paste_defaults_to_the_pictures_own_position():
    page = dd.Layer(200, 200)
    page.paste(image=picture(40, 20))
    b = bounds(page.numpy())
    assert b == (0, 0, 40, 20)
    page = dd.Layer(200, 200)
    page.paste(image=picture(40, 20), center=(100, 100))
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
        ("tape", dict(center=(100, 100))),
        ("paper_clip", dict(center=(100, 100))),
        ("push_pin", dict(center=(100, 100))),
        ("photo_corners", dict(rect=(40, 40, 120, 120))),
    ]:
        page = dd.Layer(200, 200)
        getattr(page, op)(**kw, _inch=100.0)
        px = page.numpy()
        assert px[..., 3].max() > 0.5, op
        x0, y0, x1, y1 = bounds(px, 0.2)
        assert x0 < 100 < x1 or op == "photo_corners", op


def test_sticker_gloss_preserves_dark_picture_contrast():
    # A near-black square: glossy specular sweep should stay localized near the corner
    # without turning the rest of the picture hazy gray.
    a = np.ones((128, 128, 4), np.float32)
    a[..., :3] = 0.04
    lay = dd.Layer.from_numpy(a)
    lay.sticker(border=8, gloss=0.7, shadow=0.0, seed=1)
    px = lay.numpy()
    h, w = px.shape[:2]
    # Center and lower-right quadrant remain dark.
    assert px[h // 2, w // 2, :3].mean() < 0.12
    assert px[int(h * 0.72), int(w * 0.72), :3].mean() < 0.08
    # Upper-left corner catches a noticeable specular highlight.
    assert px[int(h * 0.18), int(w * 0.18), :3].mean() > px[int(h * 0.72), int(w * 0.72), :3].mean() + 0.05


def test_film_frame_has_translucent_base_and_edge_marks():
    lay = picture(160, 108)
    lay.frame(style="film", seed=3)
    px = lay.numpy()
    # Solid strip area (between sprocket holes and window) is slightly translucent (< 0.96).
    top_strip = px[1 : px.shape[0] // 8, :, 3]
    solid = top_strip[top_strip > 0.5]
    assert solid.size > 0
    assert solid.mean() < 0.95


def test_collage_jitter_varies_layout():
    imgs = [picture(48, 64), picture(64, 48), picture(56, 56), picture(48, 64)]
    tight = dd.collage(images=imgs, layout="scatter", jitter=0.0, seed=4)
    loose = dd.collage(images=imgs, layout="scatter", jitter=0.4, seed=4)
    assert tight.size != loose.size or np.abs(tight.numpy()[:64, :64] - loose.numpy()[:64, :64]).max() > 0.1


def test_preview_fidelity_across_densities():
    def render(density):
        n = int(round(128 * density))
        a = np.ones((n, n, 4), np.float32)
        a[..., :3] = (0.18, 0.35, 0.55)
        lay = dd.Layer.from_numpy(a, density=density)
        _native.set_origin(lay, 36, 36)
        lay.trim(style="pinking", _inch=100.0, _seed=2)
        lay.sticker(border=8, gloss=0.6, peel=0.18, _inch=100.0, _seed=2)
        page = dd.Layer(200, 200, density=density)
        # Where the picture sits in the document: the grown layer's own extent depends on
        # how its margins round at each density.
        page.paste(image=lay)
        return page

    lo = render(0.5).numpy()
    hi = render(1.0).numpy()
    h, w = lo.shape[:2]
    hi_ds = hi.reshape(h, 2, w, 2, 4).mean(axis=(1, 3))
    assert np.abs(lo - hi_ds).mean() < 0.015
