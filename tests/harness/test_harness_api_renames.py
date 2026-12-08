"""The 0.2 API: one spelling per idea, old keywords fail with an error that names the
new one, and the program's time reaches every animated op."""

from __future__ import annotations

import numpy as np
import pytest

import doodla as dd
from doodla import _native, _ops


def _specs() -> dict:
    return {s["name"]: s for s in _ops.ops()}


def test_rename_table_points_at_real_ops_and_names():
    specs = _specs()
    for ops, old, new in _native.renamed():
        for op in ops:
            assert op in specs, f"renamed: no op named {op!r}"
            names = {p["name"] for p in specs[op]["params"]}
            assert old not in names, f"{op}() still has {old!r}"
            if all(c.islower() or c.isdigit() or c == "_" for c in new):
                assert new in names, f"{op}() has no {new!r} for {old!r}"


def test_old_keywords_fail_naming_the_new_one():
    with pytest.raises(TypeError, match=r"tree\(\) has no argument 't': it is called 'progress' now"):
        dd.tree(extent=(100, 100), t=0.5)
    f = dd.noise(extent=(16, 16))
    with pytest.raises(TypeError, match="'mix'"):
        f.mix(f, t=0.5)


def test_program_time_reaches_animated_ops():
    def prog(explicit: bool):
        @dd.program(size=(128, 96))
        def art(p, t=0.0):
            p.background("#161a28")
            if explicit:
                p.clouds(wind=6, t=t)
            else:
                p.clouds(wind=6)

        return art

    for explicit in (False, True):
        a = dd.render(prog(explicit), t=0, width=128).numpy()
        b = dd.render(prog(explicit), t=2, width=128).numpy()
        assert np.abs(a - b).max() > 0.05, f"clouds did not move with explicit={explicit}"
    # Implicit and explicit time draw the same frame.
    a = dd.render(prog(False), t=2, width=128).numpy()
    b = dd.render(prog(True), t=2, width=128).numpy()
    assert np.array_equal(a, b)


def test_time_outside_a_program_is_zero():
    a = dd.Canvas(64, 48)
    b = dd.Canvas(64, 48)
    a.clouds(seed=1)
    b.clouds(seed=1, t=0)
    assert np.array_equal(a.numpy(), b.numpy())


def test_effects_conventions():
    layer = dd.Canvas(80, 60)
    layer.background("white")
    with pytest.raises(TypeError, match="needs dx=, dy= or both"):
        layer.offset()
    layer.offset(dx=10)  # one axis is enough
    with pytest.raises(TypeError, match="'shadow_offset'"):
        layer.drop_shadow(dx=3, dy=4)
    with pytest.raises(TypeError, match="'center'"):
        layer.twirl(x=10, y=10)
    a = dd.Canvas(80, 60)
    a.fill("black")
    a.circle(20, 30, 20)
    b = a.copy()
    a.twirl(angle=2, radius=30, center=(20, 30))
    b.twirl(angle=2, radius=30, center=("20px", "30px"))
    assert np.array_equal(a.numpy(), b.numpy())


def test_grown_lines_draw_as_pressure_strokes():
    lines = dd.tree(extent=(200, 200), seed=3)
    a = dd.Layer(200, 200)
    b = dd.Layer(200, 200)
    a.brush(lines, seed=1)
    pts, tip = dd.as_pressure(lines)
    b.brush(pts, tip_width=tip, seed=1)
    assert np.array_equal(a.numpy(), b.numpy())
    with pytest.raises(TypeError, match="'tip_width'"):
        a.pencil([(0, 0), (10, 10)], size=3)


def test_draw_fluid_returns_the_layer_and_fluid_film_reports():
    layer = dd.Layer(120, 120, density=1)
    f = dd.fluid(like=layer, cell=2)
    f.drop((60, 60), diameter=30)
    f.run(duration=1)
    assert layer.draw_fluid(f) is layer
    film = dd.fluid_film(f, like=layer)
    assert set(film) == {"height", "coverage"}
    mm = f.field("thickness_mm").numpy().max()
    units = f.field("height").numpy().max()
    assert mm > 0 and units > 0 and not np.isclose(mm, units)


def test_smoke_sources_take_center_and_emission():
    p = dd.smoke_point((50, 90), emission=2)
    assert p["center"] == [50.0, 90.0] and p["emission"] == 2.0
    line = dd.smoke_line([(20, 95), (40, 95)])
    assert len(line["points"]) == 2
    with pytest.raises(TypeError, match="'emission'"):
        dd.smoke_point((1, 2), amount=2)
    layer = dd.Layer(96, 96)
    layer.smoke(sources=[p, line, dd.smoke_ring((48, 60), 8)], t=1.0)
    assert layer.numpy()[..., 3].max() > 0


def test_text_field_without_y_starts_at_the_top():
    layer = dd.Layer(128, 96)
    top = dd.text_field("Default", like=layer, font_size=20)
    assert float(top.numpy().max()) > 0.9  # whole letters, not clipped descenders
    on_baseline = dd.text_field("Default", 0, 0, like=layer, font_size=20)
    assert float(on_baseline.numpy().max()) < 0.5
    c = dd.Canvas(128, 96)
    assert float(c.text_field("Default", font_size=20).numpy().max()) > 0.9


def test_text_paths_has_flat_outlines_and_grouped_glyphs():
    r = dd.text_paths("Hi", 10, 40, font_size=30)
    assert len(r["outlines"]) == sum(len(g["contours"]) for g in r["glyphs"])
    with pytest.raises(TypeError, match="'font_size'"):
        dd.text_paths("Hi", 10, 40, size=30)


def test_bath_spiral_turns_sign_sets_direction():
    a = dd.marble_bath(extent=(200, 200), seed=1).sprinkle().spiral(center=(100, 100), radius=80, turns=2)
    b = dd.marble_bath(extent=(200, 200), seed=1).sprinkle().spiral(center=(100, 100), radius=80, turns=-2)
    la, lb = a.preview(width_px=100).numpy(), b.preview(width_px=100).numpy()
    assert not np.array_equal(la, lb)
    # Mirrored across the vertical through the center: a clockwise spiral is a
    # counterclockwise one seen in a mirror only if the ink was symmetric, so just
    # check both wind ink, and that the old flag names the new spelling.
    with pytest.raises(TypeError, match="sign"):
        dd.marble_bath(extent=(200, 200)).spiral(center=(100, 100), radius=80, clockwise=True)


def test_builders_share_a_transforms_key():
    sym = dd.symmetry("kaleidoscope", n=6, center=(50, 50))
    border = dd.along_path([(0, 0), (100, 0), (100, 100), (0, 100)], spacing=20)
    assert set(sym) == {"transforms"} and "transforms" in border and "corners" in border
    leaf = [(0, 0), (6, 2), (2, 6)]
    assert len(dd.place(leaf, sym)) == len(sym["transforms"])
    assert len(dd.place(leaf, border)) >= len(border["transforms"])


def test_relief_shapes_take_paths_and_dark_ink():
    import doodla as dd

    sheet = dd.Layer(120, 80, density=1, background="white")
    square = [(30, 20), (90, 20), (90, 60), (30, 60)]
    a = sheet.copy().emboss(square)
    assert not np.array_equal(a.numpy(), sheet.numpy())
    drawing = dd.Canvas(120, 80)
    drawing.background("white")
    drawing.fill("black")
    drawing.rect(30, 20, 60, 40)
    whole = sheet.copy().emboss(drawing)  # alpha: the whole opaque sheet
    ink = sheet.copy().emboss(drawing, source="darkness")  # only the dark ink
    assert not np.array_equal(whole.numpy(), ink.numpy())


def test_color_conventions():
    # Ink presets live in ink=; color parameters are plain colors.
    c = dd.Canvas(8, 8)
    c.set(1, 1, [200, 128])  # gray and alpha, as p5 accepts
    px = c.numpy()[1, 1]
    assert abs(px[3] - 128 / 255) < 0.01
    ht = dd.Layer(40, 40, background="white").halftone(paper_color="transparent")
    assert ht.numpy()[..., 3].min() < 1.0

    @dd.program(size=(32, 32))
    def prog(p):
        p.color_mode(p.RGB, 1)
        p.background(1, 0, 0)
        p.color_overlay(color=(1, 0, 0))

    img = dd.render(prog, width=32)
    assert any("color_mode() applies only to p5" in w for w in img.facts["warnings"])


def test_review_fixes_for_grids_renames_and_strokes():
    @dd.program(size=(100, 100))
    def prog(p):
        n = dd.noise(extent=(64, 64), density=2)
        assert (n.width, n.height) == (128, 128)  # explicit density wins over the canvas
        lines = dd.tree(extent=(100, 100), density=2, seed=1)
        assert len(lines) > 0
        p.background(255)

    dd.render(prog, width=50)
    with pytest.raises(TypeError, match="'font_size'"):
        dd.text_field("A", extent=(64, 64), size=12)
    with pytest.raises(TypeError, match="'radius_field'"):
        dd.pack_circles(extent=(64, 64), size=dd.noise(extent=(64, 64)))
    lines = dd.tree(extent=(120, 120), seed=2)
    a, b = dd.Layer(120, 120), dd.Layer(120, 120)
    a.pencil(lines, "#222", 3, seed=1)
    b.pencil(lines, color="#222", tip_width=3, seed=1)
    assert np.array_equal(a.numpy(), b.numpy())


def test_rect_given_as_size_follows_the_transform():
    a, b = dd.Canvas(200, 200), dd.Canvas(200, 200)
    for c in (a, b):
        c.background(240)
        c.fill(30)
        c.rect(20, 20, 60, 60)
        c.translate(40, 40)
    a.glass_panel(rect=(100, 100), reflection=0)
    b.glass_panel(rect=(0, 0, 100, 100), reflection=0)
    assert np.array_equal(a.numpy(), b.numpy())


def test_rect_as_array_rows_follows_the_transform():
    a, b = dd.Canvas(120, 120), dd.Canvas(120, 120)
    for c in (a, b):
        c.background(240)
        c.translate(10, 10)
    a.glass_panel(rect=np.array([[0, 0], [60, 60]]), reflection=0)
    b.glass_panel(rect=(0, 0, 60, 60), reflection=0)
    assert np.array_equal(a.numpy(), b.numpy())
