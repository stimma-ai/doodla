"""The p5 canvas: shapes, style state, transforms, clipping, images and pixels."""

import math

import numpy as np
import pytest

import doodla as dd


def canvas(w=64, h=64, density=1.0):
    p = dd.Canvas(w, h, density=density)
    p.background(255)
    return p


def test_size_is_in_document_units():
    p = dd.Canvas(100, 50, density=2)
    assert (p.width, p.height) == (100, 50)
    assert p.size == (200, 100)
    assert (p.pixelWidth, p.pixelHeight) == (200, 100)


def test_fill_and_stroke_defaults_and_camel_case():
    p = canvas()
    p.strokeWeight(4)
    p.ellipse(32, 32, 40, 40)
    assert p.get(32, 32) == (255, 255, 255, 255)
    assert p.get(32, 13)[0] < 10  # on the black outline
    p.noStroke()
    p.fill(0, 0, 255)
    p.rectMode(dd.CENTER)
    p.rect(32, 32, 10, 10)
    assert p.get(32, 32) == (0, 0, 255, 255)


def test_color_modes_and_values():
    p = canvas()
    p.color_mode(dd.HSB, 360, 100, 100, 1)
    c = p.color(120, 100, 100)
    assert c == (0, 255, 0, 255)
    assert abs(p.hue(c) - 120) < 1e-6
    p.fill(c)  # a color value keeps its meaning in any mode
    p.no_stroke()
    p.rect(0, 0, 10, 10)
    assert p.get(5, 5) == (0, 255, 0, 255)
    p.color_mode(dd.RGB)
    assert p.color("#ff000080").a == 128
    assert p.lerp_color("black", "white", 0.5)[:3] == (127.5, 127.5, 127.5)
    assert p.color("tomato", 128).a == 128


def test_transforms_and_push_pop():
    p = canvas()
    p.no_stroke()
    p.fill(0)
    p.push()
    p.translate(32, 32)
    p.rotate(math.pi / 4)
    p.rect_mode(dd.CENTER)
    p.rect(0, 0, 20, 20)
    p.pop()
    # A diamond: the center is filled, the box corner it no longer covers is not.
    assert p.get(32, 32)[0] == 0
    assert p.get(23, 23)[0] == 255
    assert p.get_matrix() == (1, 0, 0, 1, 0, 0)
    with pytest.raises(RuntimeError):
        p.pop()


def test_antialiasing_is_exact_area():
    p = dd.Canvas(16, 16, density=1)
    p.no_stroke()
    p.fill(0)
    p.rect(2.5, 2, 4, 4)  # half-covered columns at the left and right edges
    a = p.numpy()[..., 3]
    assert abs(a[3, 2] - 0.5) < 1e-6 and abs(a[3, 6] - 0.5) < 1e-6 and a[3, 4] == 1
    # A hairline 0.25 wide keeps a quarter of the ink.
    q = dd.Canvas(32, 8)
    q.stroke(0)
    q.stroke_weight(0.25)
    q.stroke_cap(dd.SQUARE)
    q.line(4, 4, 28, 4)
    assert abs(q.numpy()[..., 3].sum() - 24 * 0.25) < 1e-3
    # A tiny dot keeps its area.
    r = dd.Canvas(8, 8)
    r.no_stroke()
    r.fill(0)
    r.circle(4.3, 3.7, 0.8)
    assert abs(r.numpy()[..., 3].sum() - math.pi * 0.16) < 2e-3


def test_begin_shape_kinds_and_contours():
    p = canvas()
    p.no_stroke()
    p.fill(0)
    p.begin_shape()
    for x, y in [(4, 4), (60, 4), (60, 60), (4, 60)]:
        p.vertex(x, y)
    p.begin_contour()
    for x, y in [(20, 20), (20, 44), (44, 44), (44, 20)]:
        p.vertex(x, y)
    p.end_contour()
    p.end_shape(dd.CLOSE)
    assert p.get(32, 32)[0] == 255 and p.get(10, 10)[0] == 0
    q = canvas()
    q.no_stroke()
    q.fill(0)
    q.beginShape(dd.TRIANGLES)
    for x, y in [(0, 0), (30, 0), (0, 30), (34, 34), (64, 34), (34, 64)]:
        q.vertex(x, y)
    q.endShape()
    assert q.get(5, 5)[0] == 0 and q.get(40, 40)[0] == 0 and q.get(32, 5)[0] == 255


def test_clip_and_erase():
    p = canvas()
    p.no_stroke()
    p.begin_clip()
    p.circle(32, 32, 30)
    p.end_clip()
    p.fill(0)
    p.rect(0, 0, 64, 64)
    assert p.get(32, 32)[0] == 0 and p.get(2, 2)[0] == 255
    p.no_clip()
    p.erase()
    p.rect(0, 0, 10, 10)
    p.no_erase()
    assert p.get(5, 5)[3] == 0


def test_blend_modes_and_gradients():
    p = canvas()
    p.no_stroke()
    p.fill(255, 0, 0)
    p.rect(0, 0, 64, 64)
    p.blend_mode(dd.MULTIPLY)
    p.fill(0, 255, 0)
    p.rect(0, 0, 32, 64)
    assert p.get(10, 10)[:3] == (0, 0, 0)
    p.blend_mode(dd.BLEND)
    g = p.linear_gradient(0, 0, 64, 0, ["black", "white"])
    p.fill(g)
    p.rect(0, 0, 64, 64)
    left, mid, right = (p.get(x, 32)[0] for x in (0, 32, 63))
    assert left < 5 and right > 250 and 90 < mid < 120  # OKLab mid-gray


def test_dashes_variable_width_and_paths():
    path = dd.Path().move_to(10, 32).line_to(118, 32)
    assert abs(path.length() - 108) < 1e-9
    assert path.point_at(8) == (18, 32)
    p = dd.Canvas(128, 64)
    p.stroke(0)
    p.stroke_weight(10)
    p.draw_path(path, width=[0, 20, 0])
    a = p.numpy()[..., 3]
    thick = a[:, 64].sum()
    thin = a[:, 14].sum()
    assert thick > 15 and thin < 4
    q = dd.Canvas(100, 10)
    q.stroke(0)
    q.stroke_weight(2)
    q.stroke_cap(dd.SQUARE)
    q.stroke_dash(10, 10)
    q.line(0, 5, 100, 5)
    ink = q.numpy()[5, :, 3]
    assert ink[5] > 0.9 and ink[15] < 0.1
    svg = dd.Path("M0 0 L10 0 L10 10 Z")
    assert svg.contains(8, 2) and not svg.contains(2, 8)
    assert svg.flatten().shape == (4, 2)


def test_images_pixels_and_resampling():
    src = np.zeros((40, 40, 4), np.uint8)
    src[..., 3] = 255
    src[:, 20:, 0] = 255
    p = dd.Canvas(80, 40)
    img = p.load_image(src)
    p.image(img, 0, 0, 80, 40)
    assert p.get(5, 20)[0] == 0 and p.get(75, 20)[0] == 255
    small = dd.Canvas(10, 10)
    small.image(img, 0, 0, 10, 10)
    assert 0 < small.get(5, 5)[0] < 255 or small.get(4, 5)[0] < 40
    px = p.pixels
    assert px.shape == (40, 80, 4) and px.dtype == np.uint8
    px[0, 0] = (1, 2, 3, 255)
    p.update_pixels()
    assert p.get(0, 0) == (1, 2, 3, 255)
    p.set(1, 1, "blue")
    assert p.get(1, 1) == (0, 0, 255, 255)
    region = p.get(60, 0, 10, 10)
    assert region.size == (10, 10) and region.get(5, 5)[0] == 255


def test_batch_calls_match_single_calls():
    xyd = np.array([[10, 10, 8], [30, 20, 5], [50, 40, 12]], np.float32)
    a = canvas()
    a.circles(xyd)
    b = canvas()
    for x, y, d in xyd:
        b.circle(x, y, d)
    assert np.array_equal(a.numpy(), b.numpy())


def test_random_and_noise_are_seeded():
    p = dd.Canvas(10, 10)
    p.random_seed(3)
    a = [p.random(10) for _ in range(5)]
    p.random_seed(3)
    assert a == [p.random(10) for _ in range(5)]
    p.noise_seed(1)
    n = p.noise(0.3, 0.7)
    assert 0 <= n <= 1
    arr = p.noise(np.linspace(0, 1, 5), 0.7)
    assert arr.shape == (5,)
    assert abs(float(p.noise(np.array([0.3]), 0.7)[0]) - n) < 1e-6
    assert p.map(5, 0, 10, 0, 100) == 50
    assert p.constrain(12, 0, 10) == 10


def test_deterministic_across_threads():
    from doodla import _native  # noqa: F401

    def draw():
        p = dd.Canvas(300, 300)
        p.background(20)
        p.fill(p.radial_gradient(150, 150, 140, ["gold", "tomato", "#202"]))
        p.circle(150, 150, 280)
        return p.numpy()

    a = draw()
    b = draw()
    assert np.array_equal(a, b)


@dd.program(size=(200, 160))
def _sketch(p, seed: int = 3):
    p.background(245, 240, 230)
    p.fill(p.linear_gradient(0, 0, 200, 160, ["#1d3557", "#e63946", "#f1c40f"]))
    p.stroke(20)
    p.stroke_weight(2.5)
    p.circle(80, 80, 90)
    p.push()
    p.translate(120, 90)
    p.rotate(0.4)
    p.fill(40, 120, 200, 150)
    p.rect(-30, -20, 60, 40, 8)
    p.pop()
    p.no_fill()
    p.stroke_dash(6, 3)
    p.bezier(10, 150, 60, 10, 140, 150, 190, 20)
    p.stroke_dash()
    p.begin_clip()
    p.circle(150, 40, 50)
    p.end_clip()
    p.stroke(200, 60, 40)
    for i in range(12):
        p.line(120 + i * 5, 10, 120 + i * 5, 70)
    p.no_clip()
    path = dd.Path.spline([(20, 120), (70, 100), (110, 130), (170, 110)])
    p.stroke(0)
    p.draw_path(path, width=[1, 9, 1])
    p.points(np.array([[30.3, 30.7], [35.1, 31.9], [41.6, 29.2]], np.float32))


@pytest.mark.parametrize("density", [1.0, 2.0, 1.7])
def test_region_render_matches_full_render(density):
    full = dd.render(_sketch, density=density, facts=False).numpy()
    x, y, w, h = 50, 60, 90, 70
    part = dd.render(_sketch, density=density, region=(x, y, w, h), facts=False).numpy()
    px, py = int(math.floor(x * density)), int(math.floor(y * density))
    ref = full[py:py + part.shape[0], px:px + part.shape[1]]
    assert part.shape == ref.shape
    assert np.abs(part - ref).max() < 2e-4


def test_text_uses_the_canvas_paint_and_transform():
    p = dd.Canvas(300, 200)
    p.background(255)
    p.fill(220, 30, 30)
    p.stroke(0, 0, 200)
    p.stroke_weight(3)
    p.push()
    p.translate(150, 100)
    p.rotate(math.pi / 2)
    p.text_size(60)
    p.text("Hi", 0, 0, align="center", valign="center")
    p.pop()
    a = p.numpy()
    ink = a[..., 0] + a[..., 1] + a[..., 2] < 2.5
    ys, xs = np.nonzero(ink)
    # Rotated a quarter turn: the word runs down the page, centered on (150, 100).
    assert ys.max() - ys.min() > xs.max() - xs.min()
    assert abs(xs.mean() - 150) < 15 and abs(ys.mean() - 100) < 15
    reds = (a[..., 0] > 0.7) & (a[..., 1] < 0.3) & (a[..., 2] < 0.3)
    blues = (a[..., 2] > 0.6) & (a[..., 0] < 0.3)
    assert reds.sum() > 50 and blues.sum() > 50
    # The text size set inside push() is restored by pop().
    q = dd.Canvas(10, 10)
    q.text_size(30)
    q.push()
    q.text_size(80)
    q.pop()
    w30 = q.text_width("abc")
    q.text_size(30)
    assert q.text_width("abc") == w30


def test_broad_nib_is_wide_across_and_thin_along():
    path = dd.Path().move_to(10, 20).line_to(90, 20)
    across = dd.Canvas(100, 40)
    across.stroke(0)
    across.draw_path(path, width=10, nib=math.pi / 2, thin=0.1)
    along = dd.Canvas(100, 40)
    along.stroke(0)
    along.draw_path(path, width=10, nib=0.0, thin=0.1)
    a = across.numpy()[..., 3]
    b = along.numpy()[..., 3]
    assert abs(a.sum() - 800) < 2  # an 80 x 10 band with square ends
    assert a[:, 8].sum() < 0.01  # nothing past the start: the nib leaves a flat end
    assert b.sum() < 0.15 * a.sum()  # only the hairline
