"""Region renders of stroke programs match the same area of the full render."""

import numpy as np
import pytest

import doodla as dd

REGIONS = [(0, 0, 30, 22), (226, 168, 30, 24), (101.5, 77.25, 3, 3), (0, 60, 256, 5), (130, 0, 4, 192)]


def region_matches(prog, region, density=2.0, tol=2e-4):
    # Stroke geometry is carried in f32 relative to the layer, so a region's own origin
    # rounds positions differently: a few 1e-5 at most.
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x0, y0 = int(np.floor(region[0] * density)), int(np.floor(region[1] * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)
    return part


def wave(x0, x1, y, amp, n=90):
    x = np.linspace(x0, x1, n)
    return np.stack([x, y + amp * np.sin((x - x0) / 37.0)], 1)


@dd.program(size=(256, 192))
def sketch(p):
    p.background(250, 248, 240)
    p.paper("hot_press", seed=2, light_strength=0.3)
    sheet = dd.paper_sheet("hot_press", seed=2, light_strength=0.3, like=p)
    # Long strokes cross the whole sheet, so a region sees them trimmed far from it.
    p.pencil(wave(-20, 280, 30, 14), paper=sheet, smooth=0.6, wobble=0.5)
    p.charcoal(wave(-10, 270, 60, 10), tip_width=5, paper=sheet)
    p.pastel(wave(0, 256, 90, 8), color="#c0392b", paper=sheet, side=0.5)
    p.crayon(wave(5, 250, 110, 12), color="#2c5fb4", tooth=0.8)
    p.airbrush(wave(-30, 290, 130, 20), color="#16a085", tip_width=18)
    p.pen(wave(-5, 262, 150, 18), absorbency=0.6, pressure="direction")
    p.marker(wave(10, 240, 170, 6), color="#8e44ad", absorbency=0.4)
    p.highlighter([(20, 100), (230, 112)])
    p.brush(wave(-10, 266, 45, 25), water=0.7, absorbency=0.5, tip_width=7)
    p.brush(wave(0, 256, 120, -20), paint="gouache", color="#f1c40f", tip_width=9)
    p.hatch([(30, 20), (120, 30), (110, 120), (20, 100)], medium="pencil", style="crosshatch", spacing=4)
    p.hatch([(140, 120), (240, 110), (230, 185), (150, 180)], medium="brush", spacing=6)
    p.smudge([(60, 40), (90, 70), (140, 80)], tip_width=14)
    dd.Layer.erase(p, [(150, 10), (250, 60)], tip_width=8)  # p.erase is the p5 verb


@dd.program(size=(256, 192))
def wet(p):
    p.background(255)
    p.paper("cold_press", seed=3)
    sheet = dd.paper_sheet("cold_press", seed=3, like=p)
    p.watercolor(wave(-10, 266, 60, 20), color="#2e86c1", paper=sheet, water=0.6)
    p.watercolor(wave(-10, 266, 130, 15), color="#c0392b", paper_wetness=1, tip_width=10)
    p.wash([(20, 20), (200, 10), (240, 180), (40, 170)], color="#f39c12", water=0.5, paper=sheet)
    p.wash([(120, 60), (250, 80), (230, 190)], color="#27ae60", paper_wetness=1)


@dd.program(size=(256, 192))
def ink_on_a_sheet(p):
    p.paper("cotton_rag", seed=5)
    sheet = dd.paper_sheet("cotton_rag", seed=5, like=p)
    p.pen(wave(-10, 266, 90, 30), paper=sheet, tip_width=2)
    p.brush(wave(-10, 266, 40, 20), paper=sheet, water=0.6)


@pytest.mark.parametrize("region", REGIONS)
@pytest.mark.parametrize("density", [1.0, 2.0])
def test_strokes_match_in_regions(region, density):
    part = region_matches(sketch, region, density=density)
    assert part.timings.get("region_passes", 1) <= 2


@pytest.mark.parametrize("region", REGIONS)
def test_wet_media_match_in_regions(region):
    region_matches(wet, region, density=1.0)


@pytest.mark.parametrize("region", REGIONS[:3])
def test_ink_that_spreads_with_a_sheet_falls_back_to_the_full_render(region):
    region_matches(ink_on_a_sheet, region)


@pytest.mark.parametrize("region", REGIONS[:3])
def test_wet_media_match_at_print_density(region):
    region_matches(wet, region, density=3.0)
