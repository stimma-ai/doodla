"""Every glass op declares its reach: a region render equals the same crop of a full render."""

import numpy as np
import pytest

import doodla as dd


def _scene(p):
    """A picture with hard edges and color everywhere, so any misplaced ray shows."""
    p.background(70, 70, 80)
    p.no_stroke()
    for i in range(14):
        p.fill((i * 53) % 255, (i * 97) % 255, (i * 31 + 90) % 255)
        p.rect(i * 37 % 360, i * 29 % 330, 60 + i * 7 % 50, 40 + i * 11 % 60)
    p.fill(255)
    p.rect(280, 0, 232, 512)
    p.fill(10)
    for k in range(10):
        p.rect(20 + k * 48, 400, 16, 100)


def _program(op, **kw):
    @dd.program(size=(512, 512))
    def prog(p):
        _scene(p)
        getattr(p, op)(**kw)

    return prog


CASES = [
    ("glass", {}),
    ("glass", {"surface": "frosted"}),
    ("glass", {"surface": "reeded", "scale": 24, "thickness": 110}),
    ("glass", {"surface": "dimpled", "dispersion": 1.0}),
    ("glass", {"surface": "blocks", "scale": 32}),
    ("glass", {"surface": "hammered", "irregularity": 1.0, "frost": 3}),
    ("glass", {"surface": "prism", "depth": 0.5, "scale": 512, "irregularity": 0, "thickness": 512,
               "reflection": 0, "dispersion": 0, "edges": 0, "frost": 0}),
    ("glass", {"surface": "clear", "frost": 8, "environment": "sky"}),
    ("glass", {"height": "noise", "thickness": 20}),
    ("glass_panel", {"x": 120, "y": 120, "w": 280, "h": 200}),
    ("glass_panel", {"x": 120, "y": 120, "w": 280, "h": 200, "frost": 3, "tint": "#bcd6ff"}),
    ("magnifier", {"x": 300, "y": 260, "radius": 110, "rim": 6}),
    ("glass_shape", {"shape": "disk", "bevel": 20, "caustics": 0}),
    ("wet_glass", {"size": 10, "t": 0.75}),
    ("wet_glass", {"size": 6, "fog": 1.0, "trails": 1.0, "t": 3.0, "seed": 3}),
    ("water", {"scale": 35, "depth": 40, "t": 0.75}),
    ("water", {"scale": 35, "depth": 40, "points": [(200, 220), (330, 300)], "t": 1.5}),
    ("heat_haze", {"strength": 16, "scale": 24, "t": 0.75}),
    ("heat_haze", {"strength": 6, "dispersion": 1.0, "blur": 0.5}),
]

REGIONS = [(137, 175, 64, 64), (150, 200, 32, 32), (400, 160, 64, 64), (0, 440, 48, 72)]


def _resolve(kw):
    kw = dict(kw)
    lay = dd.Layer(512.0, 512.0, density=1.0)
    if kw.get("height") == "noise":
        kw["height"] = dd.noise(scale=60, octaves=2, like=lay) * 14.0
    if kw.get("shape") == "disk":
        yy, xx = np.mgrid[0:512, 0:512].astype(np.float32)
        kw["shape"] = dd.Field(((xx - 260) ** 2 + (yy - 250) ** 2 < 120**2).astype(np.float32),
                               extent=(0.0, 0.0, 512.0, 512.0))
    return kw


@pytest.mark.parametrize("op,kw", CASES, ids=[f"{op}-{i}" for i, (op, _) in enumerate(CASES)])
def test_region_matches_the_full_render(op, kw):
    prog = _program(op, **_resolve(kw))
    full = dd.render(prog, density=1, facts=False).numpy(premultiplied=True)
    for region in REGIONS:
        part = dd.render(prog, density=1, region=region, facts=False)
        x, y = region[:2]
        want = full[y:y + part.height, x:x + part.width]
        got = part.numpy(premultiplied=True)
        np.testing.assert_allclose(got, want, atol=2e-3, err_msg=f"{op} {region}")


def test_regions_of_ordinary_glass_do_not_render_everything():
    prog = _program("glass", surface="reeded", scale=12)
    img = dd.render(prog, density=1, region=(200, 200, 16, 16), facts=False)
    assert img.timings.get("region_passes", 1) <= 2
    reach = dd._native.op_info("glass")["reach"] if hasattr(dd._native, "op_info") else None
    assert reach is None or reach != "unknown"


def test_panel_and_lens_defaults_belong_to_the_document():
    # Size and placement defaults come from the document, not from the region.
    for op, kw in (("glass_panel", {"x": 120, "y": 120}), ("magnifier", {})):
        prog = _program(op, tint="black", reflection=0, shadow=0, **kw)
        full = dd.render(prog, density=1, facts=False).numpy(premultiplied=True)
        for region in ((400, 160, 64, 64), (320, 320, 64, 64)):
            part = dd.render(prog, density=1, region=region, facts=False).numpy(premultiplied=True)
            x, y = region[:2]
            np.testing.assert_allclose(part, full[y:y + part.shape[0], x:x + part.shape[1]], atol=2e-3)
