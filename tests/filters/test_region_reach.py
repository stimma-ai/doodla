"""Every filter's declared reach: a region render equals the same crop of a full render."""

import numpy as np
import pytest

import doodla as dd

KW = {
    "blur": [{"radius": 6}, {"radius": 14, "edges": "transparent"}],
    "box_blur": [{"radius": 5, "passes": 2}],
    "motion_blur": [{"distance": 30, "angle": 0.4}],
    "lens_blur": [{"radius": 9, "blades": 6}],
    "sharpen": [{"radius": 3, "strength": 2}],
    "high_pass": [{"radius": 4}],
    "grow": [{"distance": 6}],
    "shrink": [{"distance": 3}],
    "feather": [{"radius": 5}],
    "defringe": [{"width": 3}],
    "convolve": [{"kernel": [[-1, -1, 0], [-1, 0, 1], [0, 1, 1]], "bias": 0.5}],
    "dilate": [{"radius": 4}],
    "erode": [{"radius": 3.5}],
    "opening": [{"radius": 3}],
    "closing": [{"radius": 2.5, "shape": "square"}],
    "gradient_map": [{"colors": ["#102030", "#f0e0a0"]}],
    "lut": [{"look": "teal_orange"}],
    "add_noise": [{"seed": 3}],
    "salt_and_pepper": [{"density": 0.05, "seed": 3}],
}


def program(op, kw, opaque):
    @dd.program(size=(240, 160))
    def prog(p):
        if opaque:
            p.background(30, 60, 90)
        p.no_stroke()
        for i in range(9):
            p.fill(40 + 25 * i, 200 - 18 * i, 90 + 15 * i, 255 if i % 3 else 140)
            p.circle(20 + 26 * i, 40 + 60 * ((i * 7) % 3) / 2, 22 + 3 * i)
        p.fill(250, 240, 200)
        p.rect(0, 120, 240, 8)
        p.fill(10, 10, 20)
        p.rect(118, 0, 3, 160)
        getattr(p, op)(**kw)

    return prog


def cases():
    names = sorted(s["name"] for s in dd.ops() if s["family"] == "filters")
    out = []
    for n in names:
        for kw in KW.get(n, [{}]):
            for opaque in (True, False):
                out.append(pytest.param(n, kw, opaque, id=f"{n}-{len(out)}-{'opaque' if opaque else 'clear'}"))
    return out


@pytest.mark.parametrize("op,kw,opaque", cases())
def test_region_matches_full_render(op, kw, opaque):
    if op == "match_color":
        kw = {"palette": ["#264653", "#e9c46a", "#e76f51"]}
    prog = program(op, kw, opaque)
    full = dd.render(prog, density=1.0, facts=False).numpy(premultiplied=True)
    for region in [(100, 50, 40, 30), (0, 110, 30, 30)]:
        part = dd.render(prog, density=1.0, region=region, facts=False)
        x, y = region[:2]
        want = full[y : y + part.height, x : x + part.width]
        got = part.numpy(premultiplied=True)
        assert got.shape == want.shape
        np.testing.assert_allclose(got, want, atol=2e-5, err_msg=f"{op} {kw} region {region}")
