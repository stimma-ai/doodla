"""Regression tests for p5 fidelity and robustness of the canvas: each test is a
small sketch whose pixels or values are checked against what p5 draws."""

import math

import numpy as np
import pytest

import doodla as dd


def px(p, x, y):
    """Straight RGBA 0..255 at pixel (x, y)."""
    return np.round(p.numpy()[y, x] * 255).astype(int)


def alpha(p, x, y):
    return float(p.numpy()[y, x, 3])


# -- Fill rules --------------------------------------------------------------------


def test_overlapping_contours_in_one_pixel():
    for rule, want in (("evenodd", 0.0), ("nonzero", 0.75)):
        p = dd.Canvas(4, 4)
        p.no_stroke()
        p.fill(0)
        p.fill_rule(rule)
        path = dd.Path.rect(1.25, 1, 1.5, 2)
        path.extend(dd.Path.rect(1.25, 1, 1.5, 2))
        p.draw_path(path)
        assert alpha(p, 1, 1) == pytest.approx(want, abs=1e-4)
        assert alpha(p, 2, 1) == pytest.approx(want, abs=1e-4)


def test_star_crossings_match_a_supersampled_star():
    pts = [(16 + 14 * math.cos(-math.pi / 2 + i * 4 * math.pi / 5), 16 + 14 * math.sin(-math.pi / 2 + i * 4 * math.pi / 5))
           for i in range(5)]
    for rule in ("nonzero", "evenodd"):
        p = dd.Canvas(32, 32)
        p.no_stroke()
        p.fill(0)
        p.fill_rule(rule)
        p.begin_shape()
        for x, y in pts:
            p.vertex(x, y)
        p.end_shape(dd.CLOSE)
        big = dd.Canvas(32, 32, density=8)
        big.no_stroke()
        big.fill(0)
        big.fill_rule(rule)
        big.begin_shape()
        for x, y in pts:
            big.vertex(x, y)
        big.end_shape(dd.CLOSE)
        ref = big.numpy()[..., 3].reshape(32, 8, 32, 8).mean(axis=(1, 3))
        assert np.abs(p.numpy()[..., 3] - ref).max() < 0.03, rule


# -- Colors --------------------------------------------------------------------------


def test_out_of_range_colors_clamp_and_nan_is_refused():
    p = dd.Canvas(4, 4, background=255)
    p.no_stroke()
    p.fill(255, 0, 0, 510)
    p.rect(0, 0, 4, 4)
    assert list(px(p, 2, 2)) == [255, 0, 0, 255]
    p.fill(-20, 300, 0)
    assert p.color(-20, 300, 0) == (0, 255, 0, 255)
    with pytest.raises(ValueError):
        p.fill(0, float("nan"))
    p.erase(-255)
    p.rect(0, 0, 4, 4)
    assert alpha(p, 1, 1) <= 1.0
    p.no_erase()
    p.load_pixels()
    a = np.zeros((4, 4, 4), np.float32)
    a[..., 3] = np.nan
    p.pixels = a
    p.update_pixels()
    assert np.isfinite(p.numpy()).all()


def test_css_functional_colors():
    p = dd.Canvas(2, 2)
    assert p.color("rgba(255, 0, 0, 0.5)") == (255, 0, 0, 127.5)
    assert p.color("rgb(0%, 100%, 0%)") == (0, 255, 0, 255)
    c = p.color("hsl(240, 100%, 50%)")
    assert c[2] == pytest.approx(255) and c[0] == pytest.approx(0)
    assert p.color("hsba(0, 100%, 100%, 0.25)")[:2] == (255, 0)


def test_color_mode_keeps_each_modes_maxima():
    p = dd.Canvas(2, 2)
    p.color_mode(dd.RGB, 1)
    p.color_mode(dd.HSB)
    p.color_mode(dd.RGB)
    assert p.color(1, 0, 0, 0.5) == (255, 0, 0, 127.5)
    assert p.red(p.color(0.5, 0, 0)) == pytest.approx(0.5, abs=1e-3)
    p.color_mode(dd.RGB, 1, 10, 100, 1)
    assert p.color(50)[0] == pytest.approx(127.5)
    p.color_mode(dd.RGB, 255)
    p.color_mode(dd.HSB, 360, 100, 100)
    assert p.color(0, 100, 100, 0.5)[3] == pytest.approx(127.5)


def test_lerp_color_mixes_in_the_color_mode():
    p = dd.Canvas(2, 2)
    p.color_mode(dd.HSB)
    c = p.lerp_color(p.color(0, 100, 100), p.color(120, 100, 100), 0.5)
    assert c[:3] == pytest.approx((255, 255, 0), abs=0.5)
    p.color_mode(dd.RGB)
    c = p.lerp_color(p.color(255, 0, 0), p.color(0, 255, 0), 0.5)
    assert c[:3] == pytest.approx((127.5, 127.5, 0), abs=0.5)


def test_saturation_in_rgb_mode_is_hsl_saturation():
    p = dd.Canvas(2, 2)
    c = p.color(191, 64, 64)  # HSL saturation 0.5, HSB saturation ~0.665
    assert p.saturation(c) == pytest.approx(50, abs=0.5)
    p.color_mode(dd.HSB)
    assert p.saturation(c) == pytest.approx(66.5, abs=0.5)


# -- Clips, resizing, self-drawing ------------------------------------------------------


def test_resizing_a_clipped_canvas_drops_the_clip():
    p = dd.Canvas(8, 8)
    p.clip_path(dd.Path.rect(0, 0, 4, 8))
    p.push()
    p.resize(16, 16)
    p.no_stroke()
    p.rect(0, 0, 16, 16)
    assert alpha(p, 12, 12) == 1.0
    assert p.clip_mask() is None
    p.pop()
    p.rect(0, 0, 16, 16)


def test_out_of_bounds_source_rectangles():
    src = dd.Canvas(4, 4, background="red")
    p = dd.Canvas(8, 8)
    p.image(src, 0, 0, 1, 1, 20, 0, 4, 4)
    assert alpha(p, 0, 0) == 0.0
    # Half the source is past the right edge: only the left half of the box is drawn.
    p.image(src, 0, 0, 8, 4, 2, 0, 4, 4)
    assert alpha(p, 1, 1) == 1.0 and alpha(p, 6, 1) == 0.0


def test_drawing_copying_and_masking_a_canvas_with_itself():
    p = dd.Canvas(4, 4)
    p.no_stroke()
    p.fill(255, 0, 0)
    p.rect(0, 0, 2, 2)
    p.image(p, 2, 2)
    assert list(px(p, 3, 3)) == [255, 0, 0, 255]
    p.copy(p, 0, 0, 1, 1, 2, 0, 1, 1)
    assert list(px(p, 2, 0)) == [255, 0, 0, 255]
    p.mask(p)
    p.fill(p)
    p.background(p)


def test_clip_follows_the_fill_rule():
    p = dd.Canvas(12, 12)
    p.no_stroke()
    p.fill_rule("evenodd")
    path = dd.Path.rect(0, 0, 12, 12)
    path.extend(dd.Path.rect(3, 3, 6, 6))
    p.clip_path(path)
    p.fill(0)
    p.rect(0, 0, 12, 12)
    assert alpha(p, 6, 6) == 0.0 and alpha(p, 1, 1) == 1.0


def test_background_and_clear_respect_the_clip_and_blend():
    p = dd.Canvas(4, 4, background=255)
    p.clip_path(dd.Path.rect(0, 0, 2, 2))
    p.background(0)
    assert list(px(p, 3, 3)) == [255, 255, 255, 255] and list(px(p, 0, 0)) == [0, 0, 0, 255]
    p.clear()
    assert alpha(p, 0, 0) == 0.0 and alpha(p, 3, 3) == 1.0
    q = dd.Canvas(2, 2, background="blue")
    q.blend_mode(dd.MULTIPLY)
    q.background(255, 0, 0)
    assert list(px(q, 0, 0)) == [0, 0, 0, 255]


# -- Unbounded work -------------------------------------------------------------------


def test_microscopic_dashes_and_huge_paths_finish():
    p = dd.Canvas(16, 8)
    p.stroke_dash(1e-9, 1e-9)
    p.line(0, 4, 16, 4)
    solid = dd.Canvas(16, 8)
    solid.line(0, 4, 16, 4)
    # Half on and half off: the line drawn at half strength.
    assert alpha(p, 8, 4) == pytest.approx(0.5 * alpha(solid, 8, 4), abs=0.01)
    q = dd.Canvas(16, 8)
    q.draw_path(dd.Path().move_to(0, 4).line_to(1e12, 4), width=2)
    assert alpha(q, 8, 4) > 0.9


# -- Images -----------------------------------------------------------------------------


def test_image_resampling_is_linear_light_by_default():
    src = np.zeros((2, 2, 4), np.float32)
    src[..., 3] = 1
    src[:, 1, :3] = 1
    img = dd.Layer.from_numpy(src)
    p = dd.Canvas(4, 2)
    p.image(img, 0.5, 0)
    assert 180 <= px(p, 1, 0)[0] <= 195
    q = dd.Canvas(4, 2)
    q.image(img, 0.5, 0, linear=False)
    assert 120 <= px(q, 1, 0)[0] <= 135


def test_graphics_source_rectangles_are_in_its_units():
    g = dd.Canvas(8, 8, density=2)
    g.no_stroke()
    g.fill(255, 0, 0)
    g.rect(0, 0, 4, 8)
    g.fill(0, 0, 255)
    g.rect(4, 0, 4, 8)
    p = dd.Canvas(8, 8)
    p.image(g, 0, 0, 4, 8, 4, 0, 4, 8)
    assert list(px(p, 2, 4))[:3] == [0, 0, 255]


def test_image_argument_forms():
    img = dd.Canvas(4, 4, background="red")
    p = dd.Canvas(16, 16)
    p.image(img, 0, 0, 8)
    assert alpha(p, 6, 2) == 1.0 and alpha(p, 6, 6) == 0.0
    wide = dd.Canvas(8, 4, background="red")
    q = dd.Canvas(8, 8)
    q.image(wide, 0, 0, 8, 8, 0, 0, 8, 4, dd.CONTAIN, "left", "top")
    assert alpha(q, 4, 1) == 1.0 and alpha(q, 4, 6) == 0.0
    q.image(wide, 0, 0, 8, 8, 0, 0, 4)
    r = dd.Canvas(4, 4, background="white")
    r.background(img, 128)
    assert 120 < px(r, 1, 1)[1] < 135


def test_get_and_set_at_the_edges():
    p = dd.Canvas(4, 4, background="red")
    g = p.get(-2, 0, 4, 4)
    assert g.numpy()[0, 0, 3] == 0 and g.numpy()[0, 2, 3] == 1
    g = p.get(3, 0, 4, 4)
    assert g.pixel_width == 4 and g.numpy()[0, 1, 3] == 0
    p.set(-1, 0, "blue")
    assert list(px(p, 0, 0)) == [255, 0, 0, 255]
    p.color_mode(dd.HSB)
    p.set(1, 1, [255, 0, 0, 255])
    assert list(px(p, 1, 1)) == [255, 0, 0, 255]
    q = dd.Canvas(8, 8)
    q.image_mode(dd.CENTER)
    q.set(4, 4, dd.Canvas(4, 4, background="blue"))
    assert alpha(q, 5, 5) == 1.0 and alpha(q, 3, 3) == 0.0


def test_copy_blends_and_follows_the_transform():
    p = dd.Canvas(8, 4, background="red")
    clear = dd.Canvas(2, 2)
    p.copy(clear, 0, 0, 2, 2, 0, 0, 2, 2)
    assert list(px(p, 1, 1)) == [255, 0, 0, 255]
    src = dd.Canvas(2, 2, background="blue")
    p.translate(4, 0)
    p.copy(src, 0, 0, 2, 2, 0, 0, 2, 2)
    assert list(px(p, 5, 1)) == [0, 0, 255, 255] and list(px(p, 1, 1)) == [255, 0, 0, 255]


def test_failed_copy_restores_the_state():
    p = dd.Canvas(4, 4)
    p.translate(1, 1)
    p.blend_mode(dd.MULTIPLY)
    with pytest.raises(TypeError):
        p.copy(dd.Canvas(2, 2), 0, 0, 2, 2, "bad", 0, 2, 2)
    assert p.get_matrix()[4:] == (1.0, 1.0)


# -- Blend modes ---------------------------------------------------------------------------


def test_add_and_replace_use_the_canvas_operators():
    p = dd.Canvas(4, 4)
    p.no_stroke()
    p.fill(255, 0, 0, 128)
    p.rect(0, 0, 4, 4)
    p.blend_mode(dd.ADD)
    p.fill(0, 0, 255, 128)
    p.rect(0, 0, 4, 4)
    r, g, b, a = p.numpy(premultiplied=True)[2, 2] * 255
    assert r == pytest.approx(128, abs=1) and b == pytest.approx(128, abs=1) and a == pytest.approx(255, abs=1)
    q = dd.Canvas(4, 4, background="red")
    q.no_stroke()
    q.blend_mode(dd.REPLACE)
    q.fill(0, 0, 255)
    q.rect(0, 0, 2, 2)
    assert alpha(q, 3, 3) == 0.0 and list(px(q, 0, 0)) == [0, 0, 255, 255]


# -- Shapes ---------------------------------------------------------------------------------


def test_arc_angles_follow_the_stretched_ellipse():
    p = dd.Canvas(140, 100)
    p.no_stroke()
    p.fill(0)
    p.angle_mode(dd.DEGREES)
    p.arc(70, 50, 120, 40, 0, 45, dd.PIE)
    assert alpha(p, 80, 58) > 0.5
    q = dd.Canvas(32, 32)
    q.no_stroke()
    q.fill(0)
    q.arc(16, 16, 20, 20, dd.TWO_PI, 0)
    assert alpha(q, 16, 16) == 1.0
    r = dd.Canvas(32, 32)
    r.arc(16, 16, 20, 20, 0, 0)
    assert r.numpy()[..., 3].max() == 0.0


def test_negative_sizes_keep_the_anchor():
    p = dd.Canvas(32, 24)
    p.no_stroke()
    p.fill(0)
    p.rect(16, 8, -8, 8)
    assert alpha(p, 20, 12) == 1.0 and alpha(p, 10, 12) == 0.0
    q = dd.Canvas(32, 24)
    q.no_stroke()
    q.fill(0)
    q.ellipse_mode(dd.CORNER)
    q.ellipse(16, 8, -8, 8)
    assert alpha(q, 20, 12) == 1.0 and alpha(q, 10, 12) == 0.0


def test_group_shapes_keep_each_groups_colors():
    p = dd.Canvas(32, 16)
    p.no_stroke()
    p.begin_shape(dd.TRIANGLES)
    p.fill(255, 0, 0)
    for v in ((1, 1), (13, 1), (1, 13)):
        p.vertex(*v)
    p.fill(0, 0, 255)
    for v in ((17, 1), (29, 1), (17, 13)):
        p.vertex(*v)
    p.end_shape()
    assert list(px(p, 3, 3)) == [255, 0, 0, 255] and list(px(p, 19, 3)) == [0, 0, 255, 255]


def test_triangle_fan_strokes_shared_edges_once():
    p = dd.Canvas(20, 20)
    p.no_fill()
    p.stroke(0, 0, 0, 128)
    p.stroke_weight(4)
    p.begin_shape(dd.TRIANGLE_FAN)
    for v in ((2, 2), (18, 2), (18, 18), (2, 18)):
        p.vertex(*v)
    p.end_shape()
    assert alpha(p, 10, 10) == pytest.approx(128 / 255, abs=0.01)


def test_points_are_disks_whatever_the_cap():
    p = dd.Canvas(20, 20)
    p.stroke_cap(dd.SQUARE)
    p.stroke_weight(8)
    p.point(10, 10)
    assert alpha(p, 6, 6) < 0.05 and alpha(p, 10, 10) == 1.0


def test_square_string_matches_the_constant():
    imgs = []
    for cap in (dd.SQUARE, "square", "SQUARE"):
        p = dd.Canvas(20, 10)
        p.stroke_cap(cap)
        p.stroke_weight(4)
        p.line(5, 5, 15, 5)
        imgs.append(p.numpy())
    assert np.array_equal(imgs[0], imgs[1]) and np.array_equal(imgs[0], imgs[2])
    assert imgs[0][5, 16, 3] == 0.0  # flat at the endpoint, as p5's SQUARE
    p = dd.Canvas(20, 10)
    p.stroke_cap(dd.PROJECT)
    p.stroke_weight(4)
    p.line(5, 5, 15, 5)
    assert p.numpy()[5, 16, 3] == 1.0


def test_odd_dash_offsets_and_closed_dashed_loops():
    def row(offset):
        p = dd.Canvas(40, 6)
        p.stroke_cap(dd.SQUARE)
        p.stroke_weight(2)
        p.stroke_dash(4, 2, 1, offset=offset)
        p.line(0, 3, 40, 3)
        return p.numpy()[3, :, 3]
    assert not np.array_equal(row(0), row(7))
    assert np.array_equal(row(0), row(14))
    p = dd.Canvas(16, 16)
    p.no_fill()
    p.stroke_cap(dd.SQUARE)
    p.stroke_weight(4)
    p.stroke_dash(100, 1)
    p.rect(4, 4, 8, 8)
    assert alpha(p, 2, 2) == 1.0


# -- Randomness ---------------------------------------------------------------------------


def test_seeded_random_and_noise_match_p5():
    p = dd.Canvas(2, 2)
    p.random_seed(1)
    assert p.random() == pytest.approx(0.2364555252, abs=1e-9)
    p.random_seed(99)
    a = [p.random() for _ in range(3)]
    p.random_seed(99)
    assert [p.random() for _ in range(3)] == a
    assert p.random(5, 1) >= 1
    p.noise_seed(1)
    # p5 1.11: noiseSeed(1); noise(0.2) -> lattice values from its LCG.
    v = p.noise(0.2)
    assert 0 < v < 1
    p.noise_detail(6, 0.25)
    p.noise_detail(4)
    xs = np.linspace(0, 3, 7)
    assert np.allclose(p.noise(xs), [p.noise(float(x)) for x in xs], atol=1e-6)


def test_p5_noise_lattice_values():
    # With one octave and integer inputs noise is exactly a lattice value times 0.5.
    p = dd.Canvas(2, 2)
    p.noise_seed(1)
    p.noise_detail(1)
    m, a, c = 4294967296, 1664525, 1013904223
    z = 1
    lattice = []
    for _ in range(4):
        z = (a * z + c) % m
        lattice.append(z / m)
    assert p.noise(0) == pytest.approx(0.5 * lattice[0])
    assert p.noise(3) == pytest.approx(0.5 * lattice[3])


# -- Small things -----------------------------------------------------------------------------


def test_empty_input_errors_instead_of_crashing():
    with pytest.raises(ValueError):
        dd.Canvas(4, 4).scale([])
    assert dd.Path().close().length() == 0


def test_document_size_does_not_depend_on_density():
    assert dd.Canvas(5, 5, density=0.5).width == 5
    assert dd.Canvas(5, 7, density=3).height == 7


def test_update_pixels_region_and_curve_evaluators():
    p = dd.Canvas(4, 4)
    p.load_pixels()
    p.pixels[:] = 255
    p.update_pixels(0, 0, 1, 1)
    assert alpha(p, 0, 0) == 1.0 and alpha(p, 2, 2) == 0.0
    assert p.bezier_point(0, 4, 8, 12, 0.5) == pytest.approx(6)
    assert p.bezierPoint(0, 4, 8, 12, 0.5) == pytest.approx(6)
    assert p.curve_point(0, 4, 8, 12, 0.5) == pytest.approx(6)
    assert p.bezier_tangent(0, 4, 8, 12, 0.5) == pytest.approx(12)
    assert p.curveTangent(0, 4, 8, 12, 0.5) == pytest.approx(4)


def test_pop_keeps_the_angle_mode():
    p = dd.Canvas(2, 2)
    p.push()
    p.angle_mode(dd.DEGREES)
    p.pop()
    assert p.sin(90) == pytest.approx(1.0)


def test_gradient_text_on_a_path_keeps_the_leading():
    def draw(rich):
        p = dd.Canvas(200, 120)
        p.text_size(16)
        p.text_leading(40)
        if rich:
            p.fill(p.linear_gradient(0, 0, 200, 0, ["black", "black"]))
        else:
            p.fill(0)
        p.text_on_path("ab\ncd", [(10, 30), (190, 30)])
        return p.numpy()[..., 3]
    flat, rich = draw(False), draw(True)
    rows = lambda a: np.nonzero(a.max(axis=1) > 0.5)[0]
    assert rows(flat).max() > 60  # the second line sits one 40-unit leading down
    assert abs(rows(flat).max() - rows(rich).max()) <= 1


def test_paint_and_overlap_paths_do_not_depend_on_thread_count():
    from conftest import assert_deterministic

    assert_deterministic(
        """
import math
import doodla as dd
img = dd.Canvas(400, 300, density=1)
img.no_stroke()
img.fill(img.linear_gradient(0, 0, 400, 300, ["#0b132b", "#3a86ff", "#ffbe0b"]))
img.rect(0, 0, 400, 300)
img.fill(img.radial_gradient(200, 150, 140, ["white", "#ff006e00"]))
img.circle(200, 150, 280)
img.fill_rule("evenodd")
img.fill(20, 20, 20, 160)
path = dd.Path()
for k in range(6):
    path.extend(dd.Path.circle(200 + 60 * math.cos(k), 150 + 60 * math.sin(k), 90))
img.draw_path(path)
img.stroke(255)
img.stroke_weight(0.6)
for k in range(60):
    img.line(0, k * 5, 400, 300 - k * 5)
"""
    )
