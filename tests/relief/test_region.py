"""Region renders match the same crop of a full render for every relief op (the
reach each op declares gives the region enough margin)."""

import numpy as np
import pytest

import doodla as dd

W, H = 360, 160


def _disc(cx, cy, r):
    yy, xx = np.mgrid[0:H, 0:W].astype(np.float32) + 0.5
    return dd.Field(np.clip(r - np.hypot(xx - cx, yy - cy) + 0.5, 0, 1).astype(np.float32), extent=(0, 0, W, H))


def _program(op, **kw):
    @dd.program(size=(W, H), inch=100)
    def prog(p):
        p.background(205, 200, 190)
        p.fill(40, 90, 160)
        p.no_stroke()
        p.rect(0, 70, W, 20)
        shape = _disc(90, 80, 45)
        if op == "relief":
            h = dd.relief_height(shape, width=8, depth=6)
            p.relief(h, light_elevation="25deg")
        elif op == "relief_long":
            # A tall relief under grazing light: its shadow runs far past the default margin.
            p.emboss(shape, depth=25, width=6, light_angle="180deg", light_elevation="7deg", shadow=1)
        elif op == "relief_height":
            h = dd.relief_height(shape, width=8, depth=6, profile="pillow")
            p.relief(h, shadow=0, occlusion=0)
        elif op == "wax_seal":
            p.wax_seal(design=_disc(90, 80, 15), center=(90, 80), radius=40)
        else:
            getattr(p, op)(shape, **kw)
        # A second, distant shape so the region must not see the first.
        p.fill(250)
        p.circle(300, 80, 30)

    return prog


CASES = [
    ("relief", {}),
    ("relief_long", {}),
    ("relief_height", {}),
    ("emboss", {}),
    ("deboss", {"light_elevation": "15deg"}),
    ("foil", {"wear": 0.5}),
    ("holo_foil", {"pattern": "mosaic"}),
    ("spot_gloss", {}),
    ("chrome", {"horizon": 80}),
    ("chrome", {}),
    ("plastic", {}),
    ("enamel", {}),
    ("inflate", {}),
    ("gel", {}),
    ("clay", {}),
    ("wax_seal", {}),
]


@pytest.mark.parametrize("op,kw", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_region_matches_full_render(op, kw):
    prog = _program(op, **kw)
    full = dd.render(prog, density=1, facts=False).numpy(premultiplied=True)
    # Near the shape, beside it, and far from it where only shadows could reach.
    for region in ((60, 50, 40, 40), (130, 90, 40, 40), (200, 20, 40, 40), (300, 70, 20, 20)):
        part = dd.render(prog, density=1, region=region, facts=False)
        x, y, w, h = region
        got = part.numpy(premultiplied=True)
        want = full[y : y + got.shape[0], x : x + got.shape[1]]
        err = np.abs(got - want).max()
        assert err < 4e-3, (op, region, err)
