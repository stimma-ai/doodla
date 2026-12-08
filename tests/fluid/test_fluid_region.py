"""A region render of a fluid program has exactly the pixels of the full render."""

import numpy as np

import doodla as dd


def region_matches(prog, region, density=1.0, tol=1e-5):
    full = dd.render(prog, density=density, facts=False).numpy(premultiplied=True)
    part = dd.render(prog, density=density, region=region, facts=False)
    x, y = region[:2]
    x0, y0 = int(np.floor(x * density)), int(np.floor(y * density))
    want = full[y0:y0 + part.height, x0:x0 + part.width]
    np.testing.assert_allclose(part.numpy(premultiplied=True), want, atol=tol)
    return part


@dd.program(size=(200, 160), inch=100)
def busy(p, seed: int = 4):
    p.background(245, 242, 236)
    f = dd.fluid(paper="cold_press", tilt="40deg")
    f.splatter((60, 60), diameter=90, energy=0.6)
    f.drop((150, 50), diameter=30, liquid="watercolor", color="#2f6aa3")
    f.pour([[110, 110], [160, 120]], volume_ml=0.3, duration=1, color=["#c0392b", "#f2c14e"])
    f.run(2)
    p.draw_fluid(f)
    g = dd.fluid(like=p, absorbency=0)
    g.drop((40, 130), diameter=20, liquid="enamel")
    g.run(0.5)
    p.draw_fluid(g)


def test_region_renders_match_the_full_render():
    part = region_matches(busy, (40, 40, 50, 40))
    assert part.numpy()[..., :3].std() > 0.01
    region_matches(busy, (130, 100, 30, 30), density=1.5)
