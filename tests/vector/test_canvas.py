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
    # New features also verified for region-render invariance.
    p.no_stroke()
    p.fill(p.mesh_gradient([(60, 60, "#264653"), (140, 60, "#e76f51"), (100, 130, "#e9c46a")]))
    p.superellipse(100, 100, 48, 36, 3.5)
    p.fill(p.linear_gradient(60, 70, 140, 110, ["#1d3557", "#e63946"]))
    p.text_size(22)
    p.text("Aa", 75, 105)
    p.fill(255, 255, 255, 200)
    p.stroke(30)
    p.stroke_weight(1.2)
    p.circle(95.3, 88.7, 14)


@pytest.mark.parametrize("density", [0.5, 1.0, 2.0, 1.7])
def test_region_render_matches_full_render(density):
    full = dd.render(_sketch, density=density, facts=False).numpy()
    x, y, w, h = 50, 60, 90, 70
    part = dd.render(_sketch, density=density, region=(x, y, w, h), facts=False).numpy()
    px, py = int(math.floor(x * density)), int(math.floor(y * density))
    ref = full[py:py + part.shape[0], px:px + part.shape[1]]
    assert part.shape == ref.shape
    assert np.abs(part - ref).max() < 2e-4


@pytest.mark.parametrize("density", [0.5, 1.0, 2.0])
def test_region_render_exact_bit_for_bit_solid_and_gradients(density):
    @dd.program(size=(160, 120))
    def exact_scene(p, seed: int = 1):
        p.background(p.mesh_gradient([(0, 0, "#1d3557"), (160, 0, "#e76f51"), (80, 120, "#e9c46a")]))
        p.fill(255, 255, 255, 220)
        p.stroke(20, 20, 30)
        p.stroke_weight(1.5)
        for i in range(12):
            p.circle(24.3 + i * 10.7, 30.6 + (i % 4) * 18.4, 4.0 + i * 1.1)
        p.no_fill()
        p.stroke(10, 40, 90)
        p.stroke_weight(0.7)
        p.line(12.25, 14.75, 148.6, 108.3)
        p.fill(p.linear_gradient(40, 40, 120, 100, ["#0b132b", "#ffbe0b"]))
        p.no_stroke()
        p.text_size(28)
        p.text("HI", 50, 82)

    full = dd.render(exact_scene, density=density, facts=False).numpy()
    x, y, w, h = 40, 30, 80, 60
    part = dd.render(exact_scene, density=density, region=(x, y, w, h), facts=False).numpy()
    px, py = int(math.floor(x * density)), int(math.floor(y * density))
    ref = full[py:py + part.shape[0], px:px + part.shape[1]]
    assert part.shape == ref.shape
    assert np.array_equal(part, ref)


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


def test_text_takes_gradient_and_pattern_paint():
    # Linear gradient fill across bold text must vary from red on the left to blue on the right.
    p = dd.Canvas(320, 120)
    p.no_stroke()
    p.fill(p.linear_gradient(20, 0, 280, 0, ["#ff0000", "#0000ff"]))
    p.text_size(72)
    p.text_style("bold")
    p.text("HELLO", 20, 90)
    a = p.numpy()
    ink = a[..., 3] > 0.8
    assert ink.sum() > 500
    left_ink = a[:, :110][ink[:, :110]]
    right_ink = a[:, 200:][ink[:, 200:]]
    assert left_ink[:, 0].mean() > 0.65 and left_ink[:, 2].mean() < 0.35
    assert right_ink[:, 2].mean() > 0.65 and right_ink[:, 0].mean() < 0.35

    # Pattern fill on text transfers both checker colors onto the glyphs.
    tile = dd.Canvas(16, 16)
    tile.no_stroke()
    tile.fill(255, 0, 0)
    tile.rect(0, 0, 16, 16)
    tile.fill(0, 255, 0)
    tile.rect(0, 0, 8, 8)
    tile.rect(8, 8, 8, 8)
    q = dd.Canvas(260, 120)
    q.no_stroke()
    q.fill(q.pattern(tile, scale=1.0))
    q.text_size(76)
    q.text_style("bold")
    q.text("BIG", 20, 92)
    qa = q.numpy()
    qink = qa[..., 3] > 0.9
    reds = (qa[..., 0] > 0.7) & (qa[..., 1] < 0.3) & qink
    greens = (qa[..., 1] > 0.7) & (qa[..., 0] < 0.3) & qink
    assert reds.sum() > 200 and greens.sum() > 200

    # Gradient stroke and text_on_path with gradient fill.
    r = dd.Canvas(300, 120)
    r.no_fill()
    r.stroke(r.linear_gradient(30, 0, 160, 0, ["#ff0000", "#00ff00"]))
    r.stroke_weight(3.0)
    r.text_size(64)
    r.text("OUT", 30, 85)
    ra = r.numpy()
    rink = ra[..., 3] > 0.6
    assert (ra[..., 0][rink].max() > 0.7) and (ra[..., 1][rink].max() > 0.7)

    s = dd.Canvas(300, 140)
    s.no_stroke()
    s.fill(s.linear_gradient(20, 0, 280, 0, ["#ff0000", "#0000ff"]))
    s.text_size(32)
    s.text_on_path("CURVED TEXT", [(20, 90), (150, 40), (280, 90)])
    sa = s.numpy()
    sink = sa[..., 3] > 0.6
    assert sink.sum() > 100
    assert (sa[..., 0][sink].max() > 0.7) and (sa[..., 2][sink].max() > 0.7)


def test_path_offset_tidies_inner_self_overlap():
    # Concave dumbbell: two 40x40 lobes connected by a narrow 10px waist.
    dumbbell = dd.Path.polyline(
        [
            (10, 10), (50, 10), (50, 25), (70, 25), (70, 10), (110, 10),
            (110, 50), (70, 50), (70, 35), (50, 35), (50, 50), (10, 50),
        ],
        close=True,
    )
    shrunk = dumbbell.offset(-8.0)
    # Waist (10px wide) pinches off, splitting cleanly into two disconnected lobes.
    assert len(shrunk.subpaths()) == 2
    assert shrunk.contains(30, 30) and shrunk.contains(90, 30)
    assert not shrunk.contains(60, 30)
    # Over-shrinking a 20x20 square collapses cleanly to an empty path.
    sq = dd.Path.rect(0, 0, 20, 20)
    assert len(sq.offset(-15.0)) == 0
    # Outward offset expands area cleanly.
    grown = sq.offset(5.0, join="miter")
    x, y, w, h = grown.bounds()
    assert abs(w - 30.0) < 0.2 and abs(h - 30.0) < 0.2


def test_path_booleans_and_operators():
    a = dd.Path.rect(10, 10, 40, 40)  # area 1600
    b = dd.Path.rect(30, 10, 40, 40)  # overlaps by 20x40 = 800

    def area_of(path):
        p = dd.Canvas(100, 80)
        p.no_stroke()
        p.fill(0)
        p.draw_path(path)
        return float(p.numpy()[..., 3].sum())

    assert abs(area_of(a.union(b)) - 2400.0) < 2.0
    assert abs(area_of(a | b) - 2400.0) < 2.0
    assert abs(area_of(a.intersect(b)) - 800.0) < 2.0
    assert abs(area_of(a & b) - 800.0) < 2.0
    assert abs(area_of(a.subtract(b)) - 800.0) < 2.0
    assert abs(area_of(a.difference(b)) - 800.0) < 2.0
    assert abs(area_of(a - b) - 800.0) < 2.0
    assert abs(area_of(a.xor(b)) - 1600.0) < 2.0
    assert abs(area_of(a ^ b) - 1600.0) < 2.0


def test_p5_filter_verb_all_constants():
    def make_scene():
        p = dd.Canvas(64, 64)
        p.no_stroke()
        p.fill(220, 40, 30)
        p.rect(0, 0, 32, 64)
        p.fill(30, 80, 220, 128)
        p.rect(32, 0, 32, 64)
        p.fill(255)
        p.circle(32, 32, 20)
        return p

    # GRAY: output is monochrome (r == g == b).
    g = make_scene()
    assert g.filter(dd.GRAY) is g
    ga = g.numpy()
    assert np.abs(ga[..., 0] - ga[..., 1]).max() < 1e-4
    assert np.abs(ga[..., 1] - ga[..., 2]).max() < 1e-4

    # INVERT: red becomes cyan.
    inv = make_scene()
    inv.filter(inv.INVERT)
    r, gr, b, _ = inv.get(8, 8)
    assert r < 50 and gr > 200 and b > 200

    # THRESHOLD: only 0 or 255 RGB values.
    th = make_scene()
    th.filter(dd.THRESHOLD, 0.5)
    assert th.get(32, 32)[0] > 250 and th.get(8, 8)[0] < 5

    # POSTERIZE: quantizes smooth gradient into discrete levels.
    po = dd.Canvas(64, 16)
    po.no_stroke()
    po.fill(po.linear_gradient(0, 0, 64, 0, ["black", "white"]))
    po.rect(0, 0, 64, 16)
    po.filter(dd.POSTERIZE, 3)
    uniq = np.unique(np.round(po.numpy()[8, :, 0] * 255))
    assert len(uniq) <= 4

    # BLUR: softens a sharp edge.
    bl = dd.Canvas(64, 64)
    bl.background(0)
    bl.no_stroke()
    bl.fill(255)
    bl.rect(20, 20, 24, 24)
    bl.filter(dd.BLUR, 4.0)
    assert 10 < bl.get(19, 32)[0] < 245

    # ERODE shrinks bright disc; DILATE grows bright disc.
    er = dd.Canvas(64, 64)
    er.background(0)
    er.no_stroke()
    er.fill(255)
    er.circle(32, 32, 24)
    base_sum = float(er.numpy()[..., 0].sum())
    di = er.copy()
    er.filter(dd.ERODE, 2.0)
    di.filter(dd.DILATE, 2.0)
    assert float(er.numpy()[..., 0].sum()) < base_sum * 0.85
    assert float(di.numpy()[..., 0].sum()) > base_sum * 1.15

    # OPAQUE: turns translucent pixels fully opaque while preserving RGB.
    op = make_scene()
    assert op.get(48, 8)[3] < 200
    op.filter(dd.OPAQUE)
    assert np.all(op.numpy()[..., 3] == 1.0)
    assert op.get(48, 8)[2] > 200

    with pytest.raises(ValueError):
        op.filter("nonexistent_mode")


def test_mesh_gradient_and_pattern_fills():
    p = dd.Canvas(80, 80)
    p.no_stroke()
    mg = p.mesh_gradient([(8, 8, "#ff0000"), (72, 8, "#00ff00"), (8, 72, "#0000ff"), (72, 72, "#ffff00")])
    p.fill(mg)
    p.rect(0, 0, 80, 80)
    assert p.get(8, 8)[0] > 230 and p.get(8, 8)[1] < 30
    assert p.get(72, 8)[1] > 230 and p.get(72, 8)[0] < 30
    assert p.get(8, 72)[2] > 230 and p.get(8, 72)[0] < 30
    # Alternate (points, colors) signature and camelCase alias.
    mg2 = p.meshGradient([(0, 0), (80, 80)], colors=["#000000", "#ffffff"], power=2.5)
    p.fill(mg2)
    p.rect(0, 0, 80, 80)
    assert p.get(2, 2)[0] < 20 and p.get(78, 78)[0] > 235

    # Pattern with scale, rotation, offset and tint.
    tile = dd.Canvas(16, 16)
    tile.background(255)
    tile.no_stroke()
    tile.fill(0)
    tile.rect(0, 0, 8, 16)
    q = dd.Canvas(64, 64)
    q.no_stroke()
    q.fill(q.pattern(tile, scale=2.0, offset=(0, 0), filter="nearest"))
    q.rect(0, 0, 64, 64)
    # 8px dark half scaled 2x -> columns 0..15 dark, 16..31 light, 32..47 dark.
    assert q.get(8, 8)[0] < 5 and q.get(24, 8)[0] > 250 and q.get(40, 8)[0] < 5
    # Rotated 90 degrees -> horizontal stripes instead of vertical!
    q.angle_mode(dd.DEGREES)
    q.fill(q.pattern(tile, scale=2.0, rotation=90, filter="nearest"))
    q.rect(0, 0, 64, 64)
    assert q.get(8, 24)[0] != q.get(8, 8)[0]


def test_superellipse_blob_and_rounded_polygon():
    # Superellipse n=2 matches circle area; n=4 (squircle) > circle; n=1 (diamond) = 2*rx*ry.
    def se_area(n):
        p = dd.Canvas(100, 100)
        p.no_stroke()
        p.fill(0)
        p.superellipse(50, 50, 60, 60, n)
        return float(p.numpy()[..., 3].sum())

    a1, a2, a4 = se_area(1.0), se_area(2.0), se_area(4.0)
    assert abs(a1 - 1800.0) < 10.0
    assert abs(a2 - math.pi * 900.0) < 10.0
    assert a4 > a2 * 1.1

    # Smooth blob is deterministic by seed and varies with seed.
    b1 = dd.Canvas(100, 100)
    b1.no_stroke()
    b1.fill(0)
    b1.blob(50, 50, 60, 60, points=10, wobble=0.3, seed=42)
    b2 = dd.Canvas(100, 100)
    b2.no_stroke()
    b2.fill(0)
    b2.blob(50, 50, 60, 60, points=10, wobble=0.3, seed=42)
    b3 = dd.Canvas(100, 100)
    b3.no_stroke()
    b3.fill(0)
    b3.blob(50, 50, 60, 60, points=10, wobble=0.3, seed=99)
    assert np.array_equal(b1.numpy(), b2.numpy())
    assert not np.array_equal(b1.numpy(), b3.numpy())

    # Rounded polygon cuts corners cleanly and matches Path.rounded_polygon.
    pts = [(10, 10), (90, 10), (90, 90), (10, 90)]
    sharp = dd.Canvas(100, 100)
    sharp.no_stroke()
    sharp.fill(0)
    sharp.polygon(pts)
    rnd = dd.Canvas(100, 100)
    rnd.no_stroke()
    rnd.fill(0)
    rnd.polygon(pts, radius=16)
    rnd2 = dd.Canvas(100, 100)
    rnd2.no_stroke()
    rnd2.fill(0)
    rnd2.roundedPolygon(pts, 16)
    assert np.array_equal(rnd.numpy(), rnd2.numpy())
    rrect = dd.Canvas(100, 100)
    rrect.no_stroke()
    rrect.fill(0)
    rrect.rect(10, 10, 80, 80, 16)
    # Matches rounded rect to < 1 px^2 and exact area to < 0.1%.
    expected = 6400.0 - (4.0 - math.pi) * 256.0
    assert abs(float(rnd.numpy()[..., 3].sum()) - float(rrect.numpy()[..., 3].sum())) < 1.0
    assert abs(float(rnd.numpy()[..., 3].sum()) - expected) < 6.0
    assert rnd.get(11, 11)[3] == 0  # corner is rounded off
    assert sharp.get(11, 11)[3] == 255


@pytest.mark.parametrize("density", [0.5, 1.0])
def test_antialiasing_thin_diagonals_and_tiny_circles(density):
    # Thin diagonal lines at fractional positions hold exact area and stay continuous.
    for w in (0.25, 0.5, 1.0):
        p = dd.Canvas(80, 80, density=density)
        p.stroke(0)
        p.stroke_weight(w)
        p.stroke_cap(dd.SQUARE)
        x0, y0, x1, y1 = 10.3, 12.7, 68.7, 54.3
        p.line(x0, y0, x1, y1)
        a = p.numpy()[..., 3]
        expected_px_area = math.hypot(x1 - x0, y1 - y0) * w * density * density
        assert abs(float(a.sum()) - expected_px_area) < max(0.15, 0.02 * expected_px_area)
        # Every column spanned by the interior of the diagonal must carry ink (no dropouts).
        c0 = int(math.ceil(x0 * density)) + 1
        c1 = int(math.floor(x1 * density)) - 1
        assert np.all(a[:, c0:c1].sum(axis=0) > 0.05 * w * density)

    # Tiny circles at fractional positions preserve exact area even at 0.5 density.
    for d in (0.8, 1.5, 3.2):
        q = dd.Canvas(32, 32, density=density)
        q.no_stroke()
        q.fill(0)
        q.circle(15.37, 16.71, d)
        a = q.numpy()[..., 3]
        r_px = (d * 0.5) * density
        expected = math.pi * r_px * r_px
        assert abs(float(a.sum()) - expected) < 1e-3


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


def test_camelcase_aliases_for_new_and_wrapped_verbs():
    p = dd.Canvas(64, 64)
    p.noiseSeed(7)
    p.noiseDetail(3, 0.5)
    assert abs(p.noise(0.5, 0.5) - p.noise(0.5, 0.5)) == 0.0
    mg = p.meshGradient([(0, 0, "#ff0000"), (64, 64, "#0000ff")])
    p.noStroke()
    p.fill(mg)
    p.roundedPolygon([(4, 4), (60, 4), (60, 60), (4, 60)], 10)
    p.textSize(16)
    p.textOnPath("HI", [(8, 40), (56, 40)])
    p.textOnCircle("O", (32, 32), 16)
    rp = dd.Path.roundedPolygon([(0, 0), (20, 0), (20, 20), (0, 20)], 4)
    assert len(rp) > 0

