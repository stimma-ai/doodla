"""Conservation, time stepping and guards of the fluid simulation."""

import numpy as np
import pytest

import doodla as dd

EVAPORATION = 0.0006  # mm per second from every wet cell, at most


def totals(f):
    h = np.asarray(f.field("thickness_mm").numpy(), np.float64)
    pig = np.asarray(f.field("pigment").numpy(), np.float64) + np.asarray(f.field("stain").numpy(), np.float64)
    return h.sum(), pig.sum(), h.size


def box(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def test_volume_and_pigment_are_conserved_through_drops_pours_runs_and_tilts():
    layer = dd.Layer(160, 160, density=1)
    f = dd.fluid(like=layer, absorbency=0, roughness=0.3, cell=2)
    f.drop(list(zip([50, 90], [50, 60])), diameter=30, liquid="acrylic", color="#c0392b")
    f.fill(box(70, 90, 130, 120), depth="1mm", liquid="ink", color="#1b2d6b")
    f.pour([[100, 50], [120, 70]], volume_ml=0.4, duration=1, color=["#f2c14e", "#2e6fb7"], cycles=2)
    for tilt, direction, t in [(0, 0, 1), ("70deg", "90deg", 3), ("40deg", "200deg", 2), ("90deg", "0deg", 2)]:
        h0, p0, n = totals(f)
        f.run(t, tilt=tilt, direction=direction)
        h1, p1, _ = totals(f)
        assert h1 <= h0 * (1 + 1e-4), f"liquid created: {h0} -> {h1}"
        assert h1 >= h0 - EVAPORATION * t * n - 1e-3 * h0, f"liquid lost: {h0} -> {h1}"
        assert abs(p1 - p0) <= 2e-3 * p0, f"pigment changed: {p0} -> {p1}"


def test_a_fast_column_beside_slow_ones_does_not_create_liquid():
    layer = dd.Layer(3, 2, density=100)
    f = dd.fluid(like=layer, cell=0.1, absorbency=0, roughness=0, tilt="90deg", direction="180deg")
    f.fill(box(0, 0, 0.1, 2), depth="10mm", liquid="water", viscosity=0.0005, wetting=1)
    f.fill(box(0.1, 0, 0.3, 2), depth="10mm", liquid="water", viscosity=0.01, wetting=0.1)
    h0, _, _ = totals(f)
    f.run(0.02)
    h1, _, _ = totals(f)
    assert h1 <= h0 * (1 + 1e-5)


def test_steep_paper_relief_does_not_create_liquid():
    layer = dd.Layer(20, 20, density=1)
    f = dd.fluid(like=layer, cell=2, roughness=1, absorbency=0, paper={"relative_height": dd.ramp(like=layer) * 1000})
    f.fill(box(0, 0, 20, 20), depth="1mm", liquid="water")
    h0, _, _ = totals(f)
    f.run(0.02)
    h1, _, _ = totals(f)
    assert h1 <= h0 * (1 + 1e-5)


def sheet_after(splits, pour=False):
    layer = dd.Layer(80, 80, density=1)
    f = dd.fluid(like=layer, cell=2, absorbency=0, tilt="32deg")
    f.drop((40, 30), diameter=30, liquid="ink")
    if pour:
        f.pour([[30, 40], [50, 50]], volume_ml=0.2, duration=1.5, color=["red", "gold"], wait=False, seed=4)
    for t in splits:
        f.run(t)
    return np.asarray(f.field("thickness_mm").numpy()), np.asarray(f.field("pigment").numpy())


@pytest.mark.parametrize("pour", [False, True])
def test_the_state_after_a_time_does_not_depend_on_how_it_was_split(pour):
    whole = sheet_after([2.0], pour)
    for splits in ([1.0, 1.0], [0.5, 0.5, 0.5, 0.5], [0.3, 1.7], [0.25, 0.75, 0.6, 0.4], [1 / 24] * 48):
        parts = sheet_after(splits, pour)
        assert np.array_equal(whole[0], parts[0]), splits
        assert np.array_equal(whole[1], parts[1]), splits


def test_a_pour_in_progress_lands_all_its_liquid():
    layer = dd.Layer(80, 80, density=1)
    f = dd.fluid(like=layer, cell=2, absorbency=0)
    f.pour([[40, 40]], volume_ml=0.5, duration=2, wait=False)
    f.run(1)
    half, _, _ = totals(f)
    f.run(1)
    full, _, n = totals(f)
    f.run(1)
    after, _, _ = totals(f)
    assert half == pytest.approx(0.5 * full, rel=0.02)
    assert full - EVAPORATION * n <= after <= full * (1 + 1e-4)


def test_long_runs_and_pours_do_not_panic():
    layer = dd.Layer(80, 80, density=1)
    f = dd.fluid(like=layer, cell=2)
    f.drop((40, 40), diameter=20)
    assert f.run(101) is f  # methods return the sheet
    f.pour([[40, 40]], duration=101, volume_ml=1)
    f.run(1)
    assert np.isfinite(np.asarray(f.field("thickness_mm").numpy())).all()


def test_a_clear_pour_pushes_paint_aside_instead_of_erasing_it():
    layer = dd.Layer(80, 80, density=1)
    f = dd.fluid(like=layer, cell=2, absorbency=0)
    f.fill(box(30, 30, 50, 50), depth="1mm", liquid="acrylic", color="red")
    _, p0, _ = totals(f)
    f.pour([[40, 40]], liquid="water", width=12, volume_ml=0.1, duration=0.02)
    _, p1, _ = totals(f)
    assert abs(p1 - p0) < 1e-3 * p0
    out = dd.Layer(80, 80, density=1, background=255)
    out.draw_fluid(f, finish="wet", ring=0, relief=0)
    r, g, _ = out.numpy()[40, 40, :3]
    assert r > 0.6 and g < 0.4, "the red is still there"


def test_more_than_eight_liquids_never_recolor_existing_paint():
    def center(extra):
        layer = dd.Layer(100, 100, density=1, background=255)
        f = dd.fluid(like=layer, cell=2, absorbency=0)
        f.drop((50, 50), diameter=30, liquid="acrylic", color="#d01010")
        for i in range(extra):
            f.drop((95, 95), diameter=0, liquid="acrylic", color=f"#{10 * i:02x}11f8")
        layer.draw_fluid(f, ring=0, relief=0)
        return layer.numpy()[50, 50, :3]

    assert np.allclose(center(0), center(9), atol=0.02)


def test_droplets_too_small_for_the_grid_soak_in_and_dry():
    layer = dd.Layer(80, 80, density=1)
    f = dd.fluid(like=layer, cell=2, absorbency=1)
    f.drop((41, 41), diameter=3, liquid="ink")
    a = dd.Layer(80, 80, density=1, background=255)
    a.draw_fluid(f, finish="wet", relief=0)
    f.run(10)
    b = dd.Layer(80, 80, density=1, background=255)
    b.draw_fluid(f, finish="wet", relief=0)
    assert not np.array_equal(a.numpy(), b.numpy())
    assert np.asarray(f.field("paper_wetness").numpy()).max() > 0, "its water went into the paper"


def test_the_grid_does_not_depend_on_the_pixel_density():
    seen = []

    @dd.program(size=(65, 39), inch=100)
    def prog(p):
        f = dd.fluid(like=p, cell=1, roughness=0, absorbency=0, tilt="90deg")
        f.fill(box(0, 32, 65, 44), depth="1mm", liquid="acrylic")
        f.run(0.1)
        seen.append(np.asarray(f.field("thickness_mm").numpy()))

    for width in (32, 256):
        dd.render(prog, width=width)
    assert seen[0].shape == seen[1].shape
    assert np.allclose(seen[0], seen[1])


def test_clear_resin_keeps_its_glossy_relief():
    layer = dd.Layer(80, 80, density=1, background=30)
    f = dd.fluid(like=layer, cell=2, absorbency=0)
    f.drop((40, 40), diameter=25, liquid="resin", pigment=0)
    f.run(1)
    layer.draw_fluid(f)
    out = dd.fluid_film(f, like=layer)
    assert np.asarray(out["height"].numpy()).max() > 0
    assert np.asarray(out["coverage"].numpy()).max() > 0.9


def test_paint_stops_at_the_edge_of_its_sheet():
    sheet = dd.Layer(20, 20, density=1)
    f = dd.fluid(like=sheet, cell=2, roughness=0, absorbency=0)
    f.fill(box(0, 0, 20, 20), depth="1mm", liquid="acrylic", color="red")
    layer = dd.Layer(40, 40, density=1, background=255)
    layer.draw_fluid(f, ring=0, relief=0)
    assert layer.numpy()[10, 18, 1] < 0.5 and layer.numpy()[10, 21, 1] > 0.99


@pytest.mark.parametrize("wet", [False, True])
def test_drawn_on_transparency_composites_like_drawn_on_white(wet):
    def draw(bg):
        layer = dd.Layer(40, 40, density=1, background=bg) if bg is not None else dd.Layer(40, 40, density=1)
        f = dd.fluid(like=layer, cell=2, roughness=0, absorbency=0)
        f.fill(box(4, 4, 36, 36), depth="0.02mm", liquid="ink", color="#cc2200")
        layer.draw_fluid(f, ring=0, relief=0, finish="wet" if wet else "dry")
        return layer.numpy(premultiplied=True)[20, 20]

    direct, clear = draw(255), draw(None)
    assert np.allclose(direct[:3], clear[:3] + (1 - clear[3]), atol=0.01)


def test_specks_smaller_than_a_pixel_show_in_previews():
    @dd.program(size=(64, 64), inch=64)
    def speck(p):
        p.background(255)
        f = dd.fluid(cell=4, roughness=0)
        f.drop((32, 32), diameter=0.9, liquid="acrylic")
        p.draw_fluid(f, ring=0, relief=0)

    small = dd.render(speck, width=32).numpy()[..., :3]
    big = dd.render(speck, width=512).numpy()[..., :3]
    down = (big ** 2.2).reshape(32, 16, 32, 16, 3).mean((1, 3)) ** (1 / 2.2)
    assert small.min() < 0.995
    assert np.abs(small - down).max() < 0.01


def test_bad_sizes_and_inputs_are_errors_not_panics():
    layer = dd.Layer(80, 80, density=1)
    f = dd.fluid(like=layer, cell=2)
    with pytest.raises(ValueError, match="diameter"):
        f.drop((40, 40), diameter=[])
    with pytest.raises(ValueError, match="one per drop"):
        f.drop(list(zip([10, 20, 30], [10, 20, 30])), diameter=[5, 6])
    with pytest.raises(ValueError):
        dd.fluid(like=dd.Layer(512, 512), cell=0)
    with pytest.raises(ValueError, match="exceeds"):
        dd.fluid(like=dd.Layer(1024, 1024), cell=0.1)
    with pytest.raises(ValueError, match="finite"):
        dd.fluid(like=layer, paper={"relative_height": dd.Field(np.full((2, 2), np.nan, np.float32), extent=(0, 0, 80, 80))})
    with pytest.raises(ValueError, match="empty"):
        f.fill(dd.Field(np.empty((0, 8), np.float32)))
    # Nothing above poisoned the sheet.
    f.pour([[10000, 40]], duration=0.02)
    f.splatter((40, 40), diameter=0)
    f.drop((0.5, 0.5), diameter=2)
    f.drop((40, 40), diameter=20)
    f.run(0.5)
    assert np.asarray(f.field("thickness_mm").numpy()).sum() > 0


def test_a_zero_size_splatter_lays_nothing():
    layer = dd.Layer(80, 80, density=1)
    f = dd.fluid(like=layer, cell=8)
    f.splatter((40, 40), diameter=0)
    out = dd.Layer(80, 80, density=1, background=255)
    out.draw_fluid(f, finish="wet")
    cov = np.asarray(dd.fluid_film(f, like=out, finish="wet")["coverage"].numpy())
    assert cov.max() == 0
