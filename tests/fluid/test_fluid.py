import numpy as np
import pytest

import doodla as dd


@dd.program(size=(200, 200), inch=100)
def one_drop(p, seed: int = 1, dry: bool = True):
    p.background(255)
    f = dd.fluid(absorbency=0.3)
    f.drop((100, 100), diameter=40, color="#1b2d6b")
    f.run(1)
    p.draw_fluid(f, finish="dry" if dry else "wet")
    out = dd.fluid_film(f, like=p, finish="dry" if dry else "wet")
    assert set(out) == {"height", "coverage"}


@dd.program(size=(200, 200), inch=100)
def mixed(p, seed: int = 2):
    p.background(250, 248, 240)
    f = dd.fluid(absorbency=0, tilt="60deg")
    f.splatter((60, 60), diameter=90, energy=0.6)
    f.pour([[100, 40], [150, 60]], volume_ml=0.4, duration=1.0, color=["#c0392b", "#2e6fb7"])
    f.brush(np.array([[30, 160], [170, 150]], float), tip_width=14, liquid="enamel", color="#2a9d8f")
    f.run(4)
    p.draw_fluid(f)


def test_a_drop_darkens_only_where_it_lands():
    img = dd.render(one_drop, width=200).numpy()
    assert img[100, 100, :3].mean() < 0.5
    assert img[10, 10, :3].min() > 0.99
    # A rounded spot about 40 units across.
    dark = img[..., :3].mean(-1) < 0.8
    ys, xs = np.nonzero(dark)
    assert 30 < xs.max() - xs.min() < 60 and 30 < ys.max() - ys.min() < 60


def test_wet_and_dry_differ():
    wet = dd.render(one_drop, props={"dry": False}, width=160).numpy()
    dry = dd.render(one_drop, props={"dry": True}, width=160).numpy()
    assert np.abs(wet - dry).mean() > 1e-3


def test_renders_are_deterministic():
    a = dd.render(mixed, width=160).numpy()
    b = dd.render(mixed, width=160).numpy()
    assert np.array_equal(a, b)


def test_preview_matches_final():
    small = dd.render(mixed, width=128).numpy()[..., :3]
    big = dd.render(mixed, width=512).numpy()[..., :3]
    down = big.reshape(128, 4, 128, 4, 3).mean((1, 3))
    assert np.abs(small - down).mean() < 0.03


def test_simulation_state_fields_and_volume():
    layer = dd.Layer(200, 200, density=1, background=255)
    f = dd.fluid(like=layer, absorbency=0)
    f.drop((100, 100), diameter=50, liquid="acrylic")
    h0 = f.field("thickness_mm")
    f.run(2)
    h1 = f.field("thickness_mm")
    assert isinstance(h1, dd.Field)
    v0, v1 = np.asarray(h0.numpy()).sum(), np.asarray(h1.numpy()).sum()
    assert v0 > 0 and abs(v1 - v0) / v0 < 0.05


def test_tilt_runs_paint_downhill():
    layer = dd.Layer(200, 200, density=1, background=255)
    f = dd.fluid(like=layer, absorbency=0)
    f.fill(np.array([[40, 20], [160, 20], [160, 40], [40, 40]], float), depth="2.5mm", liquid="enamel")
    f.run(15, tilt="90deg")
    h = np.asarray(f.field("thickness_mm").numpy())
    rows = np.nonzero(h.sum(1) > 0)[0]
    assert rows.max() > 0.3 * h.shape[0]


def test_helpful_errors():
    layer = dd.Layer(100, 100, density=1)
    f = dd.fluid(like=layer)
    with pytest.raises(ValueError, match="Did you mean 'enamel'"):
        f.drop((50, 50), liquid="enamle")
    with pytest.raises(TypeError, match="needs a canvas"):
        dd.fluid()


def test_same_pixels_on_any_thread_count():
    from conftest import assert_deterministic

    assert_deterministic(
        """
        import numpy as np, doodla as dd
        layer = dd.Layer(120, 120, density=1, background=250)
        layer.paper("cold_press")
        sheet = dd.paper_sheet("cold_press", like=layer)
        f = dd.fluid(like=layer, paper=sheet, tilt="50deg")
        f.splatter((40, 40), diameter=70, energy=0.7, seed=2)
        f.pour([[60, 30], [90, 50]], volume_ml=0.2, duration=1, color=["#c0392b", "#2e6fb7"], seed=3)
        f.drop((80, 90), diameter=20, liquid="watercolor")
        f.run(3)
        layer.draw_fluid(f)
        img = layer
        """
    )


def test_enamel_bead_forms_smooth_round_dome():
    layer = dd.Layer(200, 200, density=1, background=28)
    f = dd.fluid(like=layer, absorbency=0, roughness=0.05)
    f.drop((100, 100), diameter=36, liquid="enamel", wetting=0.15, color="#d62839")
    f.run(1)
    layer.draw_fluid(f, relief=1.2)
    out = dd.fluid_film(f, like=layer)
    h = np.asarray(out["height"].numpy())
    # Dome peaks at the center and is radially smooth (nearly identical along cardinal and diagonal axes).
    center = float(h[100, 100])
    assert center > 0.0
    card = np.mean([h[100, 110], h[100, 90], h[110, 100], h[90, 100]])
    diag = np.mean([h[107, 107], h[107, 93], h[93, 107], h[93, 93]])
    assert center > card > 0.2 * center
    assert abs(card - diag) / center < 0.15


def test_wet_paper_feathers_and_backruns():
    @dd.program(size=(200, 200), inch=100)
    def ink_drop(p, seed: int = 1, wet: float = 0.0):
        p.paper("cold_press")
        sheet = dd.paper_sheet("cold_press", like=p)
        f = dd.fluid(paper=sheet, paper_wetness=wet)
        f.drop((100, 100), diameter=36, liquid="ink", color="#1b2d6b", pigment=1.2)
        f.run(4)
        p.draw_fluid(f)

    dry = dd.render(ink_drop, props={"wet": 0.0}, width=200).numpy()[..., :3]
    wet = dd.render(ink_drop, props={"wet": 1.0}, width=200).numpy()[..., :3]
    # Wet paper spreads ink farther and creates richer feathered edge texture than dry paper.
    dry_ink = dry.mean(-1) < 0.80
    wet_ink = wet.mean(-1) < 0.80
    assert wet_ink.sum() > dry_ink.sum() * 1.2
    # Perimeter-to-sqrt(area) ratio is higher on feathered wet drops than smooth dry drops.
    def isoperimetric(mask):
        perim = np.abs(np.diff(mask.astype(int), axis=0)).sum() + np.abs(np.diff(mask.astype(int), axis=1)).sum()
        return perim / max(np.sqrt(mask.sum()), 1.0)

    assert isoperimetric(wet_ink) > isoperimetric(dry_ink) * 1.15


def test_preview_matches_final_for_wet_paper_and_drips():
    @dd.program(size=(200, 200), inch=100)
    def wet_and_drip(p, seed: int = 3):
        p.paper("cold_press")
        sheet = dd.paper_sheet("cold_press", like=p)
        f = dd.fluid(paper=sheet, paper_wetness=0.9)
        f.drop((70, 100), diameter=34, liquid="ink", color="#1b2d6b", pigment=1.1)
        f.run(3)
        p.draw_fluid(f)
        g = dd.fluid(absorbency=0, roughness=0.2, tilt="80deg")
        g.drop((145, 45), diameter=28, liquid="enamel", color="#c0392b")
        g.run(15)
        p.draw_fluid(g)

    small = dd.render(wet_and_drip, width=128).numpy()[..., :3]
    big = dd.render(wet_and_drip, width=512).numpy()[..., :3]
    down = big.reshape(128, 4, 128, 4, 3).mean((1, 3))
    assert np.abs(small - down).mean() < 0.03


def test_golden_mixed_program():
    from conftest import assert_golden

    # Contact lines are cut at the pixel scale, so a change in a shared kernel can
    # move a few edge pixels; the mean holds the picture as a whole.
    assert_golden(dd.render(mixed, width=128), "fluid-mixed", tol=32.0 / 255, mean_tol=0.6 / 255)
