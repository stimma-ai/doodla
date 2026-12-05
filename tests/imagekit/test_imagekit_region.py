"""Region renders of image-helper programs match the same area of the full render."""

import numpy as np
import pytest

import doodla as dd

REGIONS = [(0, 0, 30, 22), (226, 168, 30, 24), (101.5, 77.25, 3, 3), (0, 60, 256, 5), (130, 0, 4, 192)]


def region_matches(prog, region, density=2.0, tol=1e-4):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x0, y0 = int(np.floor(region[0] * density)), int(np.floor(region[1] * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)
    return part


def photo(w=60, h=44, density=1.0):
    y, x = np.mgrid[0:h, 0:w] / np.array([h, w], np.float32)[:, None, None]
    a = np.ones((h, w, 4), np.float32)
    a[..., 0], a[..., 1], a[..., 2] = x, y, 0.5 + 0.5 * np.sin(9 * x * y)
    return dd.Layer.from_numpy(a, density=density)


@dd.program(size=(256, 192))
def desk(p):
    p.background(214, 200, 180)
    p.paste(photo(), x=60, y=50, angle=0.2, shadow="drop")
    p.paste(photo(80, 50), x=250, y=180, shadow="contact", scale=0.8)
    p.paste(photo(), x=120, y=150, angle=-0.1, shadow="lifted")
    p.paste(photo(30, 30), x=10, y=185)
    p.place_photo(photo(), x=180, y=60, fix="tape", seed=3)
    p.place_photo(photo(50, 70), x=40, y=130, fix="corners", seed=4)
    p.place_photo(photo(), x=200, y=130, fix="pin", seed=5)
    p.place_photo(photo(), x=110, y=40, fix="clip", seed=6, width=50)
    p.tape(x=128, y=96, angle="-20deg", style="washi", pattern="stripes")
    p.tape(x=0, y=10, width=12, style="clear")
    p.photo_corners(x=150, y=100, width=60, height=40, angle=0.1)
    p.paper_clip(x=240, y=20, angle=1.2)
    p.push_pin(x=20, y=60)
    g = p.layer("cutout")
    g.no_stroke()
    g.fill(200, 40, 60)
    g.circle(90, 100, 50)
    g.rect(200, 150, 70, 30)
    g.shadow(style="drop", distance=6, blur=4)
    h = p.layer("contact")
    h.fill(40, 90, 200)
    h.circle(170, 170, 40)
    h.shadow(style="contact", distance=3, blur=5)
    k = p.layer("long")
    k.fill(250)
    k.rect(30, 20, 20, 20)
    k.shadow(style="long", distance=25, blur=1, angle="45deg")


@pytest.mark.parametrize("region", REGIONS)
@pytest.mark.parametrize("density,tol", [(1.0, 1e-4), (2.0, 2e-3)])
def test_placed_pictures_and_fixings_match_in_regions(region, density, tol):
    # Shadow blurs wider than 8 px run on the shared pyramid, anchored to each buffer's
    # corner, so at the higher density the match is within half an 8-bit level.
    part = region_matches(desk, region, density=density, tol=tol)
    assert part.timings.get("region_passes", 1) <= 2


@dd.program(size=(256, 192))
def scrapbook(p):
    p.background(240)
    g = p.layer("sticker")
    g.image(photo(), 40, 30)
    g.sticker()
    t = p.layer("trimmed")
    t.image(photo(), 150, 30)
    t.trim("torn")
    f = p.layer("framed")
    f.image(photo(), 60, 110)
    f.frame("instant")
    s = p.layer("shadowed")
    s.fill(0, 120, 90)
    s.circle(200, 140, 40)
    s.shadow()
    colors = dd.palette(photo())
    assert colors
    p.paste(dd.collage([photo(), photo(40, 40)], layout="fan"), x=128, y=96, scale=0.5)


@pytest.mark.parametrize("region", REGIONS[:3])
def test_whole_picture_ops_fall_back_to_the_full_render(region):
    region_matches(scrapbook, region)
