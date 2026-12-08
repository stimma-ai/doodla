"""Region renders of paper programs match the same area of the full render."""

import numpy as np
import pytest

import doodla as dd

# Near each corner, a thin strip, and regions much smaller than the ops' reach.
REGIONS = [(0, 0, 24, 18), (230, 170, 26, 22), (101.5, 77.25, 3, 3), (0, 90, 256, 6), (190, 0, 5, 192)]


def region_matches(prog, region, density=2.0, tol=1e-4):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x, y = region[:2]
    x0, y0 = int(np.floor(x * density)), int(np.floor(y * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)
    return part


@dd.program(size=(256, 192))
def stationery(p):
    p.background(40, 60, 90)
    p.paper("cold_press", seed=4)
    p.perforate([(10, 150), (246, 150)])
    p.punch([(20, 20), (236, 172)], size=9)
    mark = dd.Canvas(256, 192, density=p.density)
    mark.fill(255)
    mark.no_stroke()
    mark.circle(128, 96, 70)
    p.watermark(mark, softness=4, style="shaded")
    p.watermark(dd.text_field("ab", x=60, y=120, font_size=90), strength=1.0)


@dd.program(size=(256, 192))
def handled(p):
    p.paper("laid", seed=1)
    p.crumple(strength=0.8, scale=60)
    p.wrinkle(scale=40)
    p.crumple()


@pytest.mark.parametrize("region", REGIONS)
@pytest.mark.parametrize("density", [1.0, 2.5])
def test_local_paper_ops_match_in_regions(region, density):
    part = region_matches(stationery, region, density=density)
    assert part.timings.get("region_passes", 1) <= 2


@pytest.mark.parametrize("region", REGIONS)
def test_crumple_and_wrinkle_match_in_regions(region):
    # Their ambient occlusion blurs on the relief family's own pyramid, anchored to the
    # corner of the buffer, which moves with the region, so the match is within half an
    # 8-bit level rather than bit-exact. The declared reach is what keeps it that close.
    part = region_matches(handled, region, density=3.0, tol=2e-3)
    assert part.timings.get("region_passes", 1) <= 2


@dd.program(size=(256, 192))
def whole_sheet(p):
    p.paper("kraft", tile=True)
    p.paper_edge("deckle", margin=8)
    p.fold("letter")
    p.curl(size=60)
    p.ruling("ruled")
    p.age(strength=0.8)


@pytest.mark.parametrize("region", REGIONS[:3])
def test_whole_sheet_ops_fall_back_to_the_full_render(region):
    region_matches(whole_sheet, region)
