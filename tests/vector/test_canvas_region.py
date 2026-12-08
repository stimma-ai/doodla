"""Region renders of programs that read their canvas back match the full render."""

import sys

import numpy as np
import pytest

import doodla as dd

REGIONS = [(0, 0, 30, 22), (226, 168, 30, 24), (171.5, 41.25, 3, 3), (0, 60, 256, 5), (130, 0, 4, 192)]


def region_matches(prog, region, density=2.0, tol=1e-4):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x0, y0 = int(np.floor(region[0] * density)), int(np.floor(region[1] * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    got = part.numpy(premultiplied=True)
    assert got.shape == want.shape
    np.testing.assert_allclose(got, want, atol=tol)
    return part


def pads(monkeypatch, prog, region, density):
    """The pixel rectangles a region render draws, pass by pass."""
    mod = sys.modules["doodla.render"]
    seen = []
    run = mod._run

    def spy(prog, values, d, pad, *args, **kwargs):
        seen.append(pad)
        return run(prog, values, d, pad, *args, **kwargs)

    monkeypatch.setattr(mod, "_run", spy)
    dd.render(prog, density=density, region=region, facts=False)
    return seen


def checks(w=40, h=30):
    a = np.zeros((h, w, 4), np.float32)
    a[..., 3] = 1
    a[::4, :, 0] = 1
    a[:, ::5, 2] = 1
    return dd.Layer.from_numpy(a)


@dd.program(size=(256, 192))
def copies(p):
    p.background(245)
    p.no_stroke()
    p.fill(220, 40, 40)
    p.circle(40, 40, 50)
    p.fill(40, 90, 220)
    p.rect(10, 120, 60, 50)
    # Moved far, scaled down, and through a rotation.
    p.copy(10, 10, 60, 60, 150, 20, 60, 60)
    p.copy(0, 110, 80, 70, 200, 140, 40, 35)
    p.push()
    p.translate(128, 100)
    p.rotate(0.4)
    p.copy(p, 15, 15, 50, 50, -20, -20, 40, 40)
    p.pop()
    # From a picture that is not the canvas: nothing is read back.
    p.copy(checks(), 0, 0, 40, 30, 90, 150, 60, 30)
    # A Field mask on a named layer is sampled where each pixel is.
    g = p.layer("veil")
    g.background(0, 120, 90)
    g.mask(dd.text_field("veil", x=20, y=100, font_size=60))


@pytest.mark.parametrize("region", REGIONS)
@pytest.mark.parametrize("density", [1.0, 2.0])
def test_copies_match_in_regions(region, density):
    region_matches(copies, region, density=density)


def test_a_copy_reaches_only_as_far_as_it_moves(monkeypatch):
    @dd.program(size=(2000, 40))
    def far(p):
        p.background(255)
        p.fill(0)
        p.rect(0, 0, 50, 40)
        p.copy(0, 0, 50, 40, 1000, 0, 50, 40)

    part = region_matches(far, (1010, 10, 10, 10), density=1.0)
    assert part.numpy()[0, 0, 0] < 0.01
    # The second pass has about 1000 units of margin, not the whole document.
    x0, _, x1, _ = pads(monkeypatch, far, (1010, 10, 10, 10), 1.0)[-1]
    assert 0 < x0 < 20 and x1 == 2000
    x0, _, x1, _ = pads(monkeypatch, far, (300, 10, 10, 10), 1.0)[-1]
    assert x0 == 0 and 1300 < x1 < 1330

@dd.program(size=(256, 192))
def reads_back(p):
    p.background(250)
    p.fill(0, 0, 200)
    p.circle(60, 60, 80)
    snap = p.get(20, 20, 80, 80)
    p.image(snap, 150, 90)
    g = p.layer("stretched")
    g.background(200, 0, 0)
    g.mask(checks())
    p.fill(p.pattern(p.copy(), scale=0.5))
    p.rect(180, 0, 60, 60)
    c = p.get(60, 60)
    p.fill(c)
    p.rect(0, 170, 40, 20)


@pytest.mark.parametrize("region", REGIONS[:3])
def test_reading_pixels_back_falls_back_to_the_full_render(region, monkeypatch):
    region_matches(reads_back, region)
    assert pads(monkeypatch, reads_back, region, 2.0)[-1] == (0, 0, 512, 384)
