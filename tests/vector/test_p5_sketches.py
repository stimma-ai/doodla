"""Classic p5 sketches transliterated line by line.

Each sketch is written once with the ``snake_case`` names and runs twice: as
written, and through a proxy that turns every name into its ``camelCase`` spelling
(``p.rect_mode`` becomes ``p.rectMode``). Both runs must give the same pixels, and
those pixels are kept as golden images (``DOODLA_BLESS=1`` re-records them). The
sketches use p5's own coordinates (mostly a 400 x 400 canvas) drawn at a small
density so the goldens stay small. Assertions inside sketches pin down the p5
behavior each one exercises.
"""

from __future__ import annotations

import math

import numpy as np
import pytest
from conftest import assert_golden

import doodla as dd

DENSITY = 0.2


def camel(name: str) -> str:
    head, *rest = name.split("_")
    return head + "".join(w[:1].upper() + w[1:] for w in rest)


def unwrap(v):
    return v._p if isinstance(v, Camel) else v


class Camel:
    """Calls every snake_case name of a canvas by its camelCase spelling."""

    def __init__(self, p):
        object.__setattr__(self, "_p", p)

    def __getattr__(self, name):
        p = object.__getattribute__(self, "_p")
        if "_" in name and not name.isupper() and not name.startswith("_"):
            alias = camel(name)
            assert hasattr(type(p), alias), f"no camelCase spelling {alias} for {name}"
            name = alias
        v = getattr(p, name)
        if not callable(v):
            return v

        def call(*args, **kw):
            out = v(*[unwrap(a) for a in args], **{k: unwrap(a) for k, a in kw.items()})
            return Camel(out) if isinstance(out, dd.Canvas) else out

        return call


SKETCHES = {}


def sketch(size=(400, 400)):
    def deco(fn):
        SKETCHES[fn.__name__] = (fn, size)
        return fn
    return deco


# ---------------------------------------------------------------------------
# The sketches


@sketch()
def bouncing_ball(p):
    p.background(220)
    x, y, vx, vy = 60.0, 80.0, 7.0, 4.5
    p.no_stroke()
    for i in range(40):
        x += vx
        y += vy
        if x > p.width - 25 or x < 25:
            vx = -vx
        if y > p.height - 25 or y < 25:
            vy = -vy
        p.fill(255, 80, 60, map_alpha(p, i))
        p.ellipse(x, y, 50, 50)


def map_alpha(p, i):
    return p.map(i, 0, 39, 20, 255)


@sketch()
def recursive_tree(p):
    p.background(51)
    p.stroke(255)
    p.stroke_weight(2)
    angle = p.PI / 5

    def branch(length):
        p.line(0, 0, 0, -length)
        p.translate(0, -length)
        if length > 6:
            p.push()
            p.rotate(angle)
            branch(length * 0.67)
            p.pop()
            p.push()
            p.rotate(-angle)
            branch(length * 0.67)
            p.pop()

    p.translate(200, p.height)
    branch(110)


@sketch()
def perlin_flow_field(p):
    p.background(255)
    p.noise_seed(3)
    p.random_seed(3)
    p.stroke(0, 30)
    p.stroke_weight(2)
    for _ in range(300):
        x, y = p.random(p.width), p.random(p.height)
        for _ in range(25):
            a = p.noise(x * 0.005, y * 0.005) * p.TWO_PI * 2
            nx, ny = x + p.cos(a) * 4, y + p.sin(a) * 4
            p.line(x, y, nx, ny)
            x, y = nx, ny


@sketch()
def hsb_concentric(p):
    p.color_mode(p.HSB)
    p.background(0, 0, 10)
    p.no_stroke()
    for i in range(12):
        p.fill(i * 30, 80, 95)
        p.ellipse(200, 200, 380 - i * 30)
    assert p.hue(p.color(120, 100, 100)) == pytest.approx(120)


@sketch()
def rect_center_grid(p):
    p.background(240)
    p.rect_mode(p.CENTER)
    p.stroke(20)
    p.no_fill()
    for gx in range(8):
        for gy in range(8):
            x, y = 25 + gx * 50, 25 + gy * 50
            d = p.dist(x, y, 200, 200)
            p.push()
            p.translate(x, y)
            p.rotate(p.map(d, 0, 280, 0, p.HALF_PI))
            p.rect(0, 0, 34, 34)
            p.pop()


@sketch()
def arc_pie_chart(p):
    p.background(255)
    data = [30, 10, 45, 35, 60, 38, 75, 67]
    total = sum(data)
    last = 0.0
    p.no_stroke()
    for i, v in enumerate(data):
        gray = p.map(i, 0, len(data), 0, 255)
        p.fill(gray)
        a = p.radians(v / total * 360)
        p.arc(200, 200, 300, 300, last, last + a, p.PIE)
        last += a


def star(p, x, y, r1, r2, n):
    a = p.TWO_PI / n
    p.begin_shape()
    t = 0.0
    while t < p.TWO_PI - 1e-9:
        p.vertex(x + p.cos(t) * r2, y + p.sin(t) * r2)
        p.vertex(x + p.cos(t + a / 2) * r1, y + p.sin(t + a / 2) * r1)
        t += a
    p.end_shape(p.CLOSE)


@sketch()
def begin_shape_stars(p):
    p.background(102)
    p.fill(255, 204, 0)
    p.push()
    p.translate(100, 200)
    p.rotate(0.3)
    star(p, 0, 0, 30, 70, 5)
    p.pop()
    p.push()
    p.translate(300, 200)
    p.rotate(-0.2)
    star(p, 0, 0, 80, 100, 40)
    p.pop()
    # A pentagram in one outline: the middle is filled (nonzero), as in p5.
    p.fill(0, 120, 255)
    p.begin_shape()
    for i in range(5):
        t = -p.HALF_PI + i * 4 * p.PI / 5
        p.vertex(200 + 60 * p.cos(t), 330 + 60 * p.sin(t))
    p.end_shape(p.CLOSE)


@sketch()
def curve_vertex_blob(p):
    p.background(255)
    p.fill(150, 210, 255)
    p.stroke(0)
    p.stroke_weight(4)
    p.random_seed(9)
    pts = []
    for i in range(10):
        t = p.TWO_PI * i / 10
        r = 120 + p.random(-40, 40)
        pts.append((200 + r * p.cos(t), 200 + r * p.sin(t)))
    p.begin_shape()
    for x, y in pts[-1:] + pts + pts[:2]:
        p.curve_vertex(x, y)
    p.end_shape()


@sketch()
def nested_transforms(p):
    p.background(255)
    p.rect_mode(p.CENTER)
    p.translate(200, 200)
    for i in range(6):
        p.push()
        p.rotate(i * p.PI / 3)
        p.translate(110, 0)
        p.fill(255, 120, 0)
        p.rect(0, 0, 60, 30)
        p.push()
        p.scale(0.5)
        p.rotate(p.QUARTER_PI)
        p.fill(0, 90, 200)
        p.rect(0, 0, 60, 60)
        p.pop()
        p.pop()
    p.ellipse(0, 0, 40)


@sketch()
def lerp_color_ramp(p):
    p.background(255)
    p.no_stroke()
    a, b = p.color(218, 165, 32), p.color(72, 61, 139)
    for i in range(20):
        p.fill(p.lerp_color(a, b, i / 19))
        p.rect(i * 20, 0, 20, 200)
    p.color_mode(p.HSB)
    a, b = p.color(0, 100, 100), p.color(240, 100, 100)
    for i in range(20):
        p.fill(p.lerp_color(a, b, i / 19))
        p.rect(i * 20, 200, 20, 200)
    mid = p.lerp_color(a, b, 0.5)
    assert mid[:3] == pytest.approx((0, 255, 0), abs=1)


@sketch()
def blend_add_glow(p):
    p.background(0)
    p.blend_mode(p.ADD)
    p.no_stroke()
    for i in range(8, 0, -1):
        p.fill(255, 120, 30, 40)
        p.ellipse(200, 200, i * 40)
    p.fill(30, 120, 255, 90)
    p.ellipse(150, 150, 160)
    p.ellipse(250, 150, 160)
    p.blend_mode(p.BLEND)


@sketch()
def text_align_sketch(p):
    p.background(230)
    p.fill(0)
    p.text_size(48)
    p.text_align(p.CENTER, p.CENTER)
    p.text("p5", 200, 120)
    p.text_size(24)
    p.text_align(p.LEFT)
    p.text("left", 40, 260)
    p.text_align(p.RIGHT)
    p.text("right", 360, 320)
    p.stroke(255, 0, 0)
    p.line(200, 0, 200, 400)


@sketch()
def bezier_curves(p):
    p.background(255)
    p.no_fill()
    for i in range(0, 200, 20):
        p.stroke(255 - i, 50, i)
        p.bezier(80 + i, 40, 400, 40 + i, 0, 360 - i, 320, 360)
    p.stroke(0)
    p.stroke_weight(6)
    x = p.bezier_point(80, 400, 0, 320, 0.5)
    y = p.bezier_point(40, 40, 360, 360, 0.5)
    p.point(x, y)


@sketch()
def random_walk(p):
    p.background(255)
    p.random_seed(5)
    x, y = 200.0, 200.0
    p.stroke(0, 0, 255, 120)
    p.stroke_weight(3)
    for _ in range(400):
        nx = p.constrain(x + p.random(-12, 12), 0, p.width)
        ny = p.constrain(y + p.random(-12, 12), 0, p.height)
        p.line(x, y, nx, ny)
        x, y = nx, ny


@sketch()
def contour_hole(p):
    p.background(200)
    p.translate(50, 50)
    p.stroke(255, 0, 0)
    p.stroke_weight(4)
    p.fill(255)
    p.begin_shape()
    for v in ((-40, -40), (340, -40), (340, 340), (-40, 340)):
        p.vertex(*v)
    p.begin_contour()
    for v in ((60, 60), (60, 240), (240, 240), (240, 60)):
        p.vertex(*v)
    p.end_contour()
    p.end_shape(p.CLOSE)


@sketch()
def sine_wave_points(p):
    p.background(10)
    p.stroke(255, 220, 0)
    p.stroke_weight(8)
    for x in range(0, 400, 12):
        p.point(x, 200 + 120 * p.sin(x * 0.03))
    p.stroke(0, 200, 255)
    p.stroke_weight(4)
    p.begin_shape(p.POINTS)
    for x in range(0, 400, 8):
        p.vertex(x, 200 + 80 * p.cos(x * 0.05))
    p.end_shape()


@sketch()
def ellipse_modes(p):
    p.background(255)
    p.ellipse_mode(p.RADIUS)
    p.fill(255)
    p.ellipse(200, 200, 120, 120)
    p.ellipse_mode(p.CENTER)
    p.fill(100)
    p.ellipse(200, 200, 120, 120)
    p.ellipse_mode(p.CORNER)
    p.fill(200, 0, 0)
    p.ellipse(20, 20, 80, 60)
    p.ellipse_mode(p.CORNERS)
    p.fill(0, 0, 200)
    p.ellipse(380, 380, 300, 320)


@sketch()
def triangle_strip_ring(p):
    p.background(240)
    p.fill(204, 102, 0)
    p.stroke(0)
    p.begin_shape(p.TRIANGLE_STRIP)
    for i in range(25):
        t = p.TWO_PI * i / 24
        p.vertex(200 + 160 * p.cos(t), 200 + 160 * p.sin(t))
        p.vertex(200 + 100 * p.cos(t + 0.13), 200 + 100 * p.sin(t + 0.13))
    p.end_shape()


@sketch()
def quad_strip_bars(p):
    p.background(255)
    p.stroke(0)
    p.begin_shape(p.QUAD_STRIP)
    for i in range(8):
        p.fill(i * 30, 120, 255 - i * 30)
        x = 40 + i * 45
        p.vertex(x, 80 + i * 10)
        p.vertex(x, 320 - i * 10)
    p.end_shape()


@sketch()
def lines_and_quads(p):
    p.background(255)
    p.stroke_weight(3)
    p.begin_shape(p.LINES)
    for i in range(10):
        p.stroke(i * 25, 0, 0)
        p.vertex(20, 20 + i * 18)
        p.vertex(380, 20 + i * 18)
    p.end_shape()
    p.no_stroke()
    p.begin_shape(p.QUADS)
    for i in range(4):
        p.fill(0, i * 60, 200)
        x = 30 + i * 90
        for v in ((x, 230), (x + 70, 230), (x + 70, 380), (x, 380)):
            p.vertex(*v)
    p.end_shape()


@sketch()
def shear_and_matrix(p):
    p.background(255)
    p.translate(100, 100)
    p.shear_x(p.PI / 6)
    p.fill(255, 0, 0)
    p.rect(0, 0, 80, 80)
    p.reset_matrix()
    p.apply_matrix(1, 0.3, -0.2, 1, 220, 220)
    p.fill(0, 0, 255)
    p.rect(0, 0, 100, 100)
    p.reset_matrix()
    p.translate(300, 100)
    p.scale(-1, 1)
    p.fill(0, 160, 0)
    p.triangle(0, 0, 60, 30, 0, 60)


@sketch()
def caps_and_joins(p):
    p.background(255)
    p.stroke_weight(24)
    for i, cap in enumerate((p.ROUND, p.SQUARE, p.PROJECT)):
        p.stroke_cap(cap)
        p.line(80, 60 + i * 50, 320, 60 + i * 50)
    p.no_fill()
    p.stroke_cap(p.ROUND)
    for i, join in enumerate((p.MITER, p.BEVEL, p.ROUND)):
        p.stroke_join(join)
        x = 60 + i * 120
        p.begin_shape()
        p.vertex(x, 360)
        p.vertex(x + 40, 240)
        p.vertex(x + 80, 360)
        p.end_shape()


@sketch()
def arc_modes_degrees(p):
    p.background(255)
    p.angle_mode(p.DEGREES)
    p.stroke_weight(4)
    p.fill(255, 200, 0)
    p.arc(100, 100, 140, 140, 0, 270)
    p.arc(300, 100, 140, 140, 0, 270, p.OPEN)
    p.arc(100, 300, 140, 140, 0, 270, p.CHORD)
    p.arc(300, 300, 180, 100, 30, 300, p.PIE)


@sketch()
def noise_terrain(p):
    p.background(255)
    p.noise_seed(11)
    p.no_fill()
    p.stroke(0, 90, 160)
    for row in range(12):
        p.begin_shape()
        for x in range(0, 401, 10):
            h = p.noise(x * 0.01, row * 0.25) * 140
            p.vertex(x, 60 + row * 28 - h + 70)
        p.end_shape()


@sketch()
def mapped_colors(p):
    p.no_stroke()
    for x in range(0, 400, 20):
        for y in range(0, 400, 20):
            p.fill(p.map(x, 0, 400, 0, 255), p.map(y, 0, 400, 0, 255), 160)
            p.rect(x, y, 20, 20)


@sketch()
def gaussian_scatter(p):
    p.background(255)
    p.random_seed(42)
    p.no_stroke()
    p.fill(0, 30)
    for _ in range(600):
        p.ellipse(p.random_gaussian(200, 60), p.random_gaussian(200, 30), 10)


@sketch()
def bezier_and_quadratic_vertices(p):
    p.background(255)
    p.fill(255, 150, 150)
    p.begin_shape()
    p.vertex(120, 80)
    p.bezier_vertex(320, 20, 320, 300, 120, 300)
    p.bezier_vertex(200, 220, 200, 160, 120, 80)
    p.end_shape()
    p.fill(150, 150, 255)
    p.begin_shape()
    p.vertex(40, 360)
    p.quadratic_vertex(200, 200, 360, 360)
    p.end_shape(p.CLOSE)


@sketch()
def erase_holes(p):
    p.background(100, 170, 255)
    p.fill(255)
    p.no_stroke()
    p.rect(40, 40, 320, 320)
    p.erase()
    p.ellipse(200, 200, 160)
    p.erase(128)
    p.rect(60, 60, 80, 80)
    p.no_erase()
    p.fill(0)
    p.ellipse(320, 320, 60)


@sketch()
def graphics_and_tint(p):
    g = p.create_graphics(100, 100)
    g.background(255, 0, 0)
    g.fill(255)
    g.ellipse(50, 50, 60)
    p.background(255)
    p.image(g, 20, 20)
    p.tint(0, 153, 204)
    p.image(g, 140, 20, 200, 100)
    p.tint(255, 127)
    p.image(g, 20, 160, 360, 220)
    p.no_tint()


@sketch()
def rounded_rects(p):
    p.background(230)
    p.rect(30, 30, 160, 120, 20)
    p.rect(210, 30, 160, 120, 0, 40, 10, 60)
    p.square(30, 190, 160, 50)
    p.fill(0)
    p.square(210, 190, 160)


@sketch()
def ten_print(p):
    p.background(0, 0, 120)
    p.random_seed(10)
    p.stroke(255)
    p.stroke_weight(4)
    s = 25
    for y in range(0, 400, s):
        for x in range(0, 400, s):
            if p.random(1) < 0.5:
                p.line(x, y, x + s, y + s)
            else:
                p.line(x, y + s, x + s, y)


@sketch()
def spirograph(p):
    p.background(255)
    p.stroke(0, 60)
    p.no_fill()
    p.translate(200, 200)
    for i in range(0, 360, 6):
        p.push()
        p.rotate(p.radians(i))
        p.ellipse(60, 0, 200, 80)
        p.pop()


@sketch()
def triangles_mosaic(p):
    p.background(255)
    p.random_seed(2)
    p.stroke(255)
    p.stroke_weight(2)
    p.begin_shape(p.TRIANGLES)
    for gy in range(5):
        for gx in range(5):
            x, y = gx * 80, gy * 80
            p.fill(p.random(255), 100, 180)
            p.vertex(x, y)
            p.vertex(x + 80, y)
            p.vertex(x, y + 80)
            p.fill(60, p.random(255), 120)
            p.vertex(x + 80, y)
            p.vertex(x + 80, y + 80)
            p.vertex(x, y + 80)
    p.end_shape()


@sketch()
def olympic_rings(p):
    p.background(255)
    p.no_fill()
    p.stroke_weight(12)
    colors = ["#0081c8", "#000000", "#ee334e", "#fcb131", "#00a651"]
    centers = [(90, 160), (200, 160), (310, 160), (145, 230), (255, 230)]
    for c, (x, y) in zip(colors, centers):
        p.stroke(c)
        p.circle(x, y, 100)


@sketch()
def pixels_gradient(p):
    p.load_pixels()
    h, w = p.pixels.shape[:2]
    for y in range(h):
        for x in range(w):
            p.pixels[y, x] = (x * 255 // w, y * 255 // h, 128, 255)
    p.update_pixels()
    p.fill(255)
    p.circle(200, 200, 120)
    c = p.get(10, 390)
    assert c[2] == 128


@sketch()
def triangle_fan_wheel(p):
    p.background(255)
    p.stroke(0)
    p.stroke_weight(2)
    p.begin_shape(p.TRIANGLE_FAN)
    p.fill(255, 220, 0)
    p.vertex(200, 200)
    for i in range(13):
        t = p.TWO_PI * i / 12
        p.fill(255, 220, 0) if i % 2 else p.fill(255, 100, 0)
        p.vertex(200 + 170 * p.cos(t), 200 + 170 * p.sin(t))
    p.end_shape()


# ---------------------------------------------------------------------------


def render(name: str, use_camel: bool) -> np.ndarray:
    fn, (w, h) = SKETCHES[name]
    p = dd.Canvas(w, h, density=DENSITY)
    fn(Camel(p) if use_camel else p)
    return p.numpy()


def test_there_are_at_least_thirty_sketches():
    assert len(SKETCHES) >= 30


@pytest.mark.parametrize("name", sorted(SKETCHES))
def test_sketch(name):
    snake = render(name, False)
    camel_ = render(name, True)
    assert np.array_equal(snake, camel_), "camelCase and snake_case drew different pixels"
    assert snake[..., 3].max() > 0
    assert_golden(snake, f"vector-p5-{name.replace('_', '-')}")


def test_sketch_semantics():
    # Pie chart slices meet at the center and cover the whole disk.
    a = render("arc_pie_chart", False)
    c = int(200 * DENSITY)
    assert a[c, c + 10, 3] == 1.0 and a[c - 25, c, 3] == 1.0
    # The contour is a hole.
    h = render("contour_hole", False)
    assert h[int(200 * DENSITY), int(200 * DENSITY)][:3] == pytest.approx([200 / 255] * 3, abs=1 / 255)
    # Erase cut a hole through the white square.
    e = render("erase_holes", False)
    assert e[int(200 * DENSITY), int(200 * DENSITY), 3] == 0.0
    # The pentagram's middle is filled under nonzero.
    s = render("begin_shape_stars", False)
    assert s[int(330 * DENSITY), int(200 * DENSITY)][:3] == pytest.approx([0, 120 / 255, 1], abs=2 / 255)
    # SQUARE caps end at the endpoint; PROJECT caps go past it by half the weight.
    cj = render("caps_and_joins", False)
    assert cj[int(110 * DENSITY), int(328 * DENSITY), 0] == 1.0  # SQUARE row: background past the end
    assert cj[int(160 * DENSITY), int(328 * DENSITY), 0] < 0.2  # PROJECT row: ink past the end
    # ADD brightens where the blue circles overlap the orange glow.
    g = render("blend_add_glow", False)
    assert g[int(150 * DENSITY), int(200 * DENSITY)][:3].min() > 0.5
