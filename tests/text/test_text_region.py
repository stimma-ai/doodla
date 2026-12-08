"""Region renders of text programs match the same area of the full render."""

import math

import numpy as np
import pytest

import doodla as dd

REGIONS = [(0, 0, 30, 20), (220, 160, 36, 32), (61.5, 40.25, 2, 2), (0, 95, 256, 4), (140, 0, 3, 192)]


def region_matches(prog, region, density=2.0, tol=1e-4):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x0, y0 = int(np.floor(region[0] * density)), int(np.floor(region[1] * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)
    return part


@dd.program(size=(256, 192))
def card(p):
    p.background(250, 246, 238)
    p.fill(30, 30, 60)
    p.stroke(200, 40, 40)
    p.stroke_weight(1.5)
    p.text_size(64)
    p.text("Ada & Lin", 4, 70)
    p.no_stroke()
    p.text_size(14)
    p.text("a long line of type that runs past the right edge of the card", 10, 186)
    pts = [(20 + 2 * i, 140 - 30 * math.sin(i / 12)) for i in range(110)]
    p.text_on_path("along a curve", pts, font_size=16)
    p.text_on_circle("round and round we go", (200, 60), 50, font_size=12)
    box = p.text_layout("measured", x=10, y=100, font_size=20)
    assert box
    p.text_paths("outlined", x=120, y=120, font_size=30)
    p.fill(40, 120, 90)
    p.text("big", 150, 190, font_size=120)
    # Fields drawn through layer masks: a halo, and a bevel from the exact distance.
    for i, kind in enumerate(["halo", "bevel", "coverage"]):
        g = p.layer(kind)
        g.background(200, 60 * i, 90)
        g.mask(p.text_field("field", x=10 + 80 * i, y=170, font_size=40, kind=kind, spread=6))
    p.fill(0, 0, 255, 120)
    p.text("font", 120, 40, font=dd.font("serif"), font_size=30)


@pytest.mark.parametrize("region", REGIONS)
def test_text_matches_in_regions(region):
    part = region_matches(card, region)
    assert part.timings.get("region_passes", 1) == 1


@pytest.mark.parametrize("density", [1.0, 3.7])
def test_text_matches_at_other_densities(density):
    region_matches(card, (101.3, 33.3, 17, 11), density=density)
