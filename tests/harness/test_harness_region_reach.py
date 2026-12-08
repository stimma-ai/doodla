"""Only ops that touch the document's region surfaces widen a region render."""

import numpy as np

import doodla as dd


def _photo(w=64, h=48):
    y, x = np.mgrid[0:h, 0:w].astype(np.float32)
    a = np.dstack([x / w, y / h, 0.5 + 0.4 * np.sin(x * 0.3) * np.cos(y * 0.2), np.ones_like(x)])
    return dd.Layer.from_numpy(a.astype(np.float32))


def _matches(prog, region, density=1.0, tol=1e-5):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x0, y0 = int(np.floor(region[0] * density)), int(np.floor(region[1] * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    np.testing.assert_allclose(part.numpy(premultiplied=True), want, atol=tol)
    return part


@dd.program(size=(256, 192))
def scrapbook(p):
    p.background(240)
    s = _photo()
    s.sticker()  # made apart from the document: reaches the region only by the paste
    p.paste(s, center=(60, 40))
    p.paste(_photo(40, 30).blur(radius=3, edges="extend"), center=(150, 110))
    p.fill(dd.palette(_photo())["accent"])  # taking a palette touches no region surface
    p.rect(10, 150, 30, 30)


def test_a_sticker_made_apart_from_the_document_does_not_force_the_whole_render():
    for region in [(70, 50, 30, 20), (0, 0, 40, 40), (150, 110, 20, 20), (200, 160, 56, 32)]:
        part = _matches(scrapbook, region)
        assert part.timings.get("region_passes", 1) == 1, region


@dd.program(size=(128, 96))
def blurred_layer(p):
    p.background(255)
    g = p.layer("ink")
    g.fill(0)
    g.circle(64, 48, 30)
    g.blur(radius=12)  # a layer of the document: its reach still counts


def test_ops_on_document_layers_still_widen_the_region():
    part = _matches(blurred_layer, (90, 40, 10, 10))
    assert part.timings.get("region_passes", 1) >= 1
