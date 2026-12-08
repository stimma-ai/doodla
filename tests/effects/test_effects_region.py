"""Region renders match the same crop of a full render for every effect (the reach
each op declares gives the region enough margin), and every op declares one."""

import numpy as np
import pytest

import doodla as dd

W, H = 420, 300


def _scene(p):
    """A photo-like scene: a gradient sky, shapes with hard and soft edges, fine
    stripes, and bright lights."""
    for y in range(0, H, 6):
        p.no_stroke()
        p.fill(30 + y * 0.4, 50 + y * 0.3, 90 + y * 0.2)
        p.rect(0, y, W, 6)
    p.fill(220, 120, 40)
    p.circle(140, 150, 90)
    p.fill(40, 160, 90)
    p.rect(250, 90, 80, 120)
    p.stroke(250)
    p.stroke_weight(1)
    for x in range(260, 330, 3):
        p.line(x, 100, x + 10, 200)
    p.no_stroke()
    p.fill(255)
    for x, y in ((90, 110), (300, 60), (210, 230)):
        p.circle(x, y, 6)


def _icon(g):
    g.no_stroke()
    g.fill(240, 80, 60)
    g.rect(150, 100, 120, 90, 18)
    g.fill(250, 220, 90)
    g.triangle(170, 210, 230, 120, 290, 210)


def _program(op, kw, style):
    @dd.program(size=(W, H))
    def prog(p):
        _scene(p)
        if style:
            g = p.layer("icon")
            _icon(g)
            getattr(g, op)(**kw)
        else:
            getattr(p, op)(**kw)

    return prog


FILTERS = [
    ("displace", dict(field=dd.Field(np.linspace(0, 1, 64 * 64, dtype=np.float32).reshape(64, 64),
                                     extent=(0, 0, W, H)), distance=12)),
    ("wave", dict(amplitude=6, wavelength=50, angle=0.4)),
    ("ripple", dict(amplitude=4, wavelength=30)),
    ("twirl", dict(angle=2, radius=60, center=(200, 150))),
    ("pinch", dict(strength=0.6, radius=70, center=(180, 140))),
    ("bulge", dict(strength=0.6, radius=70, center=(180, 140))),
    ("spherize", dict(strength=0.8, radius=70, center=(180, 140), edges="transparent")),
    ("mesh_warp", dict(jitter=12, cols=4, rows=3, seed=3)),
    ("offset", dict(dx=17.5, dy=-9, edges="extend")),
    ("turbulent_displace", dict(distance=10, scale=80, seed=2)),
    ("liquify", dict(path=[(60, 60), (200, 160), (360, 120)], distance=20, radius=30)),
    ("bloom", dict(radius=8, threshold=0.6)),
    ("glow", dict(radius=10, strength=0.5)),
    ("halation", dict(radius=8, threshold=0.5)),
    ("light_leak", dict(size=200)),
    ("vignette", dict()),
    ("chromatic_aberration", dict(strength=6)),
    ("chromatic_aberration", dict(strength=5, mode="lateral", angle=0.5)),
    ("anamorphic_streaks", dict(length=40, threshold=0.6)),
    ("anamorphic_streaks", dict(length=40, threshold=0.6, angle=0.3)),
    ("soft_focus", dict(radius=9)),
    ("lens_flare", dict()),
    ("dither", dict(method="ordered", levels=3)),
    ("dither", dict(method="blue_noise", palette=["#102030", "#f0e0c0", "#c04030"])),
    ("pixelate", dict(size=14)),
    ("pixelate", dict(size=11, shape="hexagon")),
    ("mosaic", dict(size=16)),
    ("crystallize", dict(size=18)),
    ("find_edges", dict(width=2)),
    ("gray_emboss", dict(distance=3)),
    ("pointillize", dict(size=8)),
    ("solarize", dict()),
]

STYLES = [
    ("drop_shadow", dict(shadow_offset=(8, 10), blur=6)),
    ("drop_shadow", dict(shadow_offset=(-5, 6), blur=12, spread=3)),
    ("inner_shadow", dict(blur=5)),
    ("outer_glow", dict(radius=14)),
    ("inner_glow", dict(radius=14)),
    ("outline", dict(width=5)),
    ("outline", dict(width=4, corners="sharp", position="center")),
    ("bevel", dict(size=8)),
    ("bevel", dict(size=6, side="outside", style="chisel")),
    ("color_overlay", dict()),
    ("gradient_overlay", dict(fit="layer")),
    ("pattern_overlay", dict(pattern="checks", size=9)),
    ("pattern_overlay", dict(pattern="grain")),
    ("long_shadow", dict(length=60)),
    ("neon", dict(glow=12)),
] + [("layer_style", dict(look=look, size=3)) for look in
     ("sticker", "badge", "neon_sign", "long_shadow", "embossed", "glow_title")]

CASES = [(op, kw, False) for op, kw in FILTERS] + [(op, kw, True) for op, kw in STYLES]
REGIONS = ((120, 120, 40, 30), (205, 95, 37, 41), (290, 190, 30, 30))


@pytest.mark.parametrize("op,kw,style", CASES, ids=[f"{c[0]}-{i}" for i, c in enumerate(CASES)])
def test_region_matches_full_render(op, kw, style):
    prog = _program(op, kw, style)
    full = dd.render(prog, density=1, facts=False).numpy(premultiplied=True)
    for region in REGIONS:
        part = dd.render(prog, density=1, region=region, facts=False)
        x, y = region[:2]
        got = part.numpy(premultiplied=True)
        want = full[y:y + got.shape[0], x:x + got.shape[1]]
        err = np.abs(got - want).max()
        # Sharp corners fit their walls from nearby edge points; where two are equally
        # near, a region may pick the other one, a difference of a few thousandths.
        # Mesh warp places its grid in the layer's own pixels (32-bit floats), which
        # round a little differently when the layer starts elsewhere.
        tol = 4e-3 if kw.get("corners") == "sharp" else 5e-4 if op == "mesh_warp" else 1e-4
        assert err < tol, (op, kw, region, err)


def test_region_matches_at_another_density():
    for op, kw in (("bloom", dict(radius=8, threshold=0.6)), ("twirl", dict(angle=2, radius=60, center=(200, 150))),
                   ("pointillize", dict(size=8)), ("anamorphic_streaks", dict(length=40, threshold=0.6, angle=0.3))):
        prog = _program(op, kw, False)
        full = dd.render(prog, density=1.5, facts=False).numpy(premultiplied=True)
        region = (205, 95, 37, 41)
        part = dd.render(prog, density=1.5, region=region, facts=False).numpy(premultiplied=True)
        x0, y0 = int(np.floor(region[0] * 1.5)), int(np.floor(region[1] * 1.5))
        want = full[y0:y0 + part.shape[0], x0:x0 + part.shape[1]]
        assert np.abs(part - want).max() < 1e-4, op


def test_every_effect_declares_its_reach():
    specs = [s for s in dd.ops() if s["family"] == "effects"]
    assert len(specs) == 51  # 50 effects and layer_style
    unknown = [s["name"] for s in specs if s["reach"] == "unknown"]
    assert not unknown, unknown


def test_bounded_reach_renders_less_than_the_document():
    # A region far from the document's edges, with a small reach, takes one pass and
    # does not render the whole document.
    prog = _program("drop_shadow", dict(shadow_offset=(4, 4), blur=3), True)
    img = dd.render(prog, density=1, region=(200, 140, 10, 10), facts=False)
    assert img.timings.get("region_passes", 1) == 1
