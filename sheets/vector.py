"""Showcase for vector drawing: the p5 canvas and what doodla adds to it."""

import math

import numpy as np
from _common import dd, grid

TITLE = "vector: the p5 canvas, gradients, clipping, variable strokes"

W = 512
PAPER = "#f6f2ea"
INK = "#1f1d24"
MUTED = "#8a8490"
PALETTE = ["#264653", "#2a9d8f", "#e9c46a", "#f4a261", "#e76f51"]


def canvas(bg=PAPER, w=W, h=W, density=1.0):
    p = dd.Canvas(w, h, density=density)
    if bg is not None:
        p.background(bg)
    return p


def label(p, s, x, y, size=13, align="center", color=MUTED):
    p.push()
    p.no_stroke()
    p.fill(color)
    p.text(s, x, y, font_size=size, align=align)
    p.pop()


# ---------------------------------------------------------------------------
# Cells


def shapes():
    p = canvas()
    p.stroke(INK)
    p.stroke_weight(3)
    cells = [(96 + 160 * (i % 3), 92 + 168 * (i // 3)) for i in range(9)]
    fills = PALETTE * 2
    names = ["point, line", "rect, radii", "square", "ellipse", "circle", "arc OPEN / CHORD / PIE", "triangle",
             "quad", "begin_shape + contour"]
    for i, ((x, y), name) in enumerate(zip(cells, names)):
        p.fill(fills[i])
        if i == 0:
            p.stroke_weight(14)
            p.point(x - 40, y - 30)
            p.stroke_weight(3)
            p.line(x - 50, y + 30, x + 50, y - 40)
        elif i == 1:
            p.rect(x - 60, y - 40, 120, 80, 4, 24, 4, 24)
        elif i == 2:
            p.rect_mode(dd.CENTER)
            p.square(x, y, 90)
            p.rect_mode(dd.CORNER)
        elif i == 3:
            p.ellipse(x, y, 130, 80)
        elif i == 4:
            p.circle(x, y, 100)
        elif i == 5:
            for k, mode in enumerate((dd.OPEN, dd.CHORD, dd.PIE)):
                p.fill(PALETTE[k + 1])
                p.arc(x - 48 + k * 48, y, 56, 56, 0.4, math.pi * 1.6, mode)
        elif i == 6:
            p.triangle(x, y - 50, x + 55, y + 45, x - 55, y + 45)
        elif i == 7:
            p.quad(x - 50, y - 35, x + 60, y - 50, x + 35, y + 45, x - 60, y + 30)
        else:
            p.begin_shape()
            for k in range(10):
                r = 62 if k % 2 == 0 else 30
                a = -math.pi / 2 + k * math.pi / 5
                p.vertex(x + r * math.cos(a), y + r * math.sin(a))
            p.begin_contour()
            for k in range(24, -1, -1):
                a = k * math.tau / 24
                p.vertex(x + 14 * math.cos(a), y + 14 * math.sin(a))
            p.end_contour()
            p.end_shape(dd.CLOSE)
        label(p, name, x, y + 76)
    return p


def caps_joins_dashes():
    p = canvas()
    p.no_fill()
    caps = [(dd.SQUARE, "SQUARE"), (dd.PROJECT, "PROJECT"), (dd.ROUND, "ROUND")]
    for i, (cap, name) in enumerate(caps):
        y = 50 + i * 44
        p.stroke(INK)
        p.stroke_weight(22)
        p.stroke_cap(cap)
        p.line(70, y, 300, y)
        p.stroke("#e76f51")
        p.stroke_weight(1.5)
        p.line(70, y, 300, y)
        label(p, name, 380, y + 5, align="left")
    p.stroke_cap(dd.ROUND)
    joins = [(dd.MITER, "MITER"), (dd.BEVEL, "BEVEL"), (dd.ROUND, "ROUND")]
    for i, (join, name) in enumerate(joins):
        x0 = 40 + i * 160
        p.stroke("#264653")
        p.stroke_weight(18)
        p.stroke_join(join)
        p.stroke_cap(dd.SQUARE)
        p.begin_shape()
        for k, (dx, dy) in enumerate([(0, 90), (40, 20), (80, 90), (120, 30)]):
            p.vertex(x0 + dx, 200 + dy)
        p.end_shape()
        label(p, name, x0 + 60, 318)
    p.stroke_join(dd.MITER)
    patterns = [((18, 8), dd.SQUARE), ((2, 10), dd.ROUND), ((24, 6, 4, 6), dd.SQUARE), ((40, 12), dd.PROJECT)]
    for i, (pat, cap) in enumerate(patterns):
        p.stroke(PALETTE[i])
        p.stroke_weight(6)
        p.stroke_cap(cap)
        p.stroke_dash(*pat)
        y = 360 + i * 32
        p.bezier(40, y, 180, y - 40, 330, y + 40, 470, y)
    p.stroke_dash()
    return p


def curves():
    p = canvas()
    p.no_fill()
    # Bezier with its control polygon.
    pts = [(40, 200), (90, 30), (230, 40), (250, 190)]
    p.stroke(MUTED)
    p.stroke_weight(1)
    p.stroke_dash(4, 4)
    for a, b in zip(pts, pts[1:]):
        p.line(*a, *b)
    p.stroke_dash()
    p.stroke(INK)
    p.stroke_weight(4)
    p.bezier(*[v for q in pts for v in q])
    p.fill(PAPER)
    p.stroke_weight(2)
    for x, y in pts:
        p.circle(x, y, 9)
    p.no_fill()
    label(p, "bezier", 150, 228)
    # curve() through the same points at several tightness values.
    ctrl = [(280, 210), (300, 60), (400, 160), (480, 40)]
    for k, t in enumerate((-0.6, 0.0, 0.6)):
        p.curve_tightness(t)
        p.stroke(PALETTE[k + 1])
        p.stroke_weight(3)
        p.begin_shape()
        for x, y in [ctrl[0]] + ctrl + [ctrl[-1]]:
            p.curve_vertex(x, y)
        p.end_shape()
    p.curve_tightness(0)
    p.fill(INK)
    p.no_stroke()
    for x, y in ctrl:
        p.circle(x, y, 7)
    label(p, "curve_vertex, tightness -0.6 / 0 / 0.6", 380, 240)
    # Quadratic vertices: a wave, and a closed curve_vertex blob.
    p.no_fill()
    p.stroke("#264653")
    p.stroke_weight(5)
    p.begin_shape()
    p.vertex(30, 330)
    for k in range(6):
        x = 30 + k * 40
        p.quadratic_vertex(x + 20, 270 if k % 2 == 0 else 390, x + 40, 330)
    p.end_shape()
    label(p, "quadratic_vertex", 150, 420)
    p.fill("#f4a261")
    p.stroke(INK)
    p.stroke_weight(3)
    p.begin_shape()
    blob = [(380 + 80 * math.cos(a) * (1 + 0.25 * math.sin(3 * a)), 345 + 70 * math.sin(a) * (1 + 0.2 * math.cos(5 * a)))
            for a in np.linspace(0, math.tau, 12, endpoint=False)]
    for x, y in blob + blob[:3]:
        p.curve_vertex(x, y)
    p.end_shape()
    label(p, "closed curve_vertex", 380, 460)
    return p


def gradients():
    p = canvas()
    p.no_stroke()
    p.fill(p.linear_gradient(30, 0, 482, 0, ["#0b132b", "#3a86ff", "#ffbe0b"]))
    p.rect(30, 24, 452, 52, 10)
    label(p, "linear, OKLab", 256, 96)
    p.fill(p.linear_gradient(30, 0, 482, 0, ["#0b132b", "#3a86ff", "#ffbe0b"], space="srgb"))
    p.rect(30, 108, 452, 52, 10)
    label(p, "same stops mixed in sRGB: muddier middle", 256, 180)
    p.fill(p.radial_gradient(130, 330, 110, ["#fff6d5", "#ff9f1c", "#c1121f", "#3d0814"], focal=(100, 290)))
    p.circle(130, 330, 220)
    label(p, "radial, off-center focus", 130, 462)
    p.fill(p.conic_gradient(380, 330, ["#ff006e", "#fb5607", "#ffbe0b", "#3a86ff", "#8338ec", "#ff006e"]))
    p.circle(380, 330, 200)
    p.fill(PAPER)
    p.circle(380, 330, 90)
    label(p, "conic", 380, 462)
    # A gradient stroke.
    p.no_fill()
    p.stroke(p.linear_gradient(260, 240, 500, 240, ["#2a9d8f", "#e76f51"]))
    p.stroke_weight(10)
    p.bezier(250, 222, 310, 190, 420, 250, 500, 205)
    return p


def blend_grid():
    modes = ["blend", "multiply", "screen", "overlay", "darkest", "lightest", "difference", "exclusion",
             "hard_light", "soft_light", "dodge", "burn", "add", "hue", "color", "luminosity"]
    p = canvas("#ffffff")
    s = W / 4
    for i, mode in enumerate(modes):
        x, y = (i % 4) * s, (i // 4) * s
        p.push()
        p.translate(x, y)
        p.no_stroke()
        p.fill(p.linear_gradient(0, 0, s, s, ["#14213d", "#2a9d8f", "#e9c46a"]))
        p.rect(4, 4, s - 8, s - 8)
        p.blend_mode(mode)
        for k, c in enumerate(["#e63946", "#f1fa8c", "#4361ee"]):
            a = -math.pi / 2 + k * math.tau / 3
            p.fill(c)
            p.circle(s / 2 + 18 * math.cos(a), s / 2 - 6 + 18 * math.sin(a), 56)
        p.blend_mode(dd.BLEND)
        p.fill(255, 230)
        p.rect(4, s - 26, s - 8, 22)
        label(p, mode.upper(), s / 2, s - 10, size=12, color=INK)
        p.pop()
    return p


def clipping():
    p = canvas()
    photo = dd.inputs.photo(px=512)
    # An image clipped to a circle.
    p.push()
    p.begin_clip()
    p.circle(130, 130, 210)
    p.end_clip()
    p.image(photo, 20, 20, 220, 220, fit=dd.COVER)
    p.pop()
    label(p, "image clipped to a circle", 130, 262)
    # Stripes clipped to a star; the same star inverted.
    star = dd.Path()
    for k in range(10):
        r = 100 if k % 2 == 0 else 42
        a = -math.pi / 2 + k * math.pi / 5
        (star.move_to if k == 0 else star.line_to)(385 + r * math.cos(a), 135 + r * math.sin(a))
    star.close()
    p.push()
    p.clip_path(star)
    p.stroke("#e76f51")
    p.stroke_weight(7)
    for k in range(-10, 30):
        p.line(260 + k * 12, 20, 260 + k * 12 - 120, 260)
    p.pop()
    label(p, "lines clipped to a star", 385, 262)
    p.push()
    p.clip_path(star.translate(-255, 245), invert=True)
    p.no_stroke()
    p.fill("#264653")
    p.rect(20, 290, 220, 190, 16)
    p.pop()
    label(p, "inverted clip", 130, 500)
    # Even-odd fill of overlapping rings.
    p.fill_rule(dd.EVENODD)
    p.no_stroke()
    p.fill("#2a9d8f")
    path = dd.Path()
    for k in range(5):
        path.extend(dd.Path.circle(385, 385, 100 - k * 18))
    p.draw_path(path)
    p.fill_rule(dd.NONZERO)
    label(p, "even-odd rings", 385, 500)
    return p


def transforms():
    p = canvas("#14213d")
    p.no_fill()
    p.translate(W / 2, W / 2)
    p.color_mode(dd.HSB, 360, 100, 100, 1)
    for k in range(36):
        p.push()
        p.rotate(k * 0.17)
        p.scale(1 - k * 0.024)
        p.stroke((k * 9) % 360, 70, 95, 0.9)
        p.stroke_weight(2.5)
        p.rect_mode(dd.CENTER)
        p.rect(0, 0, 330, 330, 18)
        p.pop()
    p.color_mode(dd.RGB)
    p.reset_matrix()
    p.push()
    p.translate(60, 470)
    p.shear_x(-0.5)
    p.no_stroke()
    p.fill("#e9c46a")
    p.rect(0, -20, 70, 20)
    p.pop()
    label(p, "push / rotate / scale / shear", 330, 490, color="#c9c4d0")
    return p


def alpha_stacking():
    p = canvas("#101014")
    p.no_stroke()
    p.blend_mode(dd.ADD)
    for k, c in enumerate([(255, 40, 40), (40, 255, 40), (60, 90, 255)]):
        a = -math.pi / 2 + k * math.tau / 3
        p.fill(*c)
        p.circle(150 + 55 * math.cos(a), 160 + 55 * math.sin(a), 170)
    p.blend_mode(dd.BLEND)
    label(p, "ADD: light mixing", 150, 320, color="#aaa")
    # Many faint strokes building density.
    p.random_seed(4)
    p.no_fill()
    p.stroke(255, 200, 120, 14)
    p.stroke_weight(1.2)
    for _ in range(400):
        x0 = 300 + p.random_gaussian(0, 18)
        p.bezier(x0, 40, x0 + p.random(-80, 80), 140, x0 + p.random(-80, 80), 230, 400 + p.random_gaussian(0, 30), 300)
    label(p, "400 strokes at alpha 14", 400, 320, color="#aaa")
    # Translucent squares stacking.
    p.no_stroke()
    for k in range(8):
        p.fill(42, 157, 143, 60)
        p.rect(40 + k * 50, 360, 120, 110, 8)
    label(p, "alpha 60 stacking", 256, 498, color="#aaa")
    return p


def variable_width():
    p = canvas()
    p.stroke(INK)
    p.no_fill()
    # Broad-nib calligraphy along a looping path.
    pts = []
    for k in range(140):
        t = k / 139
        x = 40 + 430 * t
        y = 110 + 40 * math.sin(t * math.tau * 2.5) + 18 * math.sin(t * math.tau * 7)
        pts.append((x - 25 * math.sin(t * math.tau * 5), y))
    p.draw_path(dd.Path.spline(pts), width=16, nib=dd.QUARTER_PI, thin=0.06)
    label(p, "broad nib at 45 degrees", 256, 190)
    # Tapered brush marks.
    p.stroke("#e76f51")
    for k in range(5):
        y = 230 + k * 20
        path = dd.Path().move_to(40, y).curve_to(140, y - 30, 260, y + 30, 470 - k * 30, y - 5)
        p.draw_path(path, width=[0, 12 - k * 1.5, 9 - k, 0])
    label(p, "tapered: width=[0, 12, 9, 0]", 256, 345)
    # A swelling spiral and a pressure line from a function.
    sp = dd.Path.spline([(130 + 6 * a * math.cos(a), 425 + 6 * a * math.sin(a)) for a in np.linspace(0, 4 * math.pi, 120)])
    p.stroke("#264653")
    p.draw_path(sp, width=lambda t: 1 + 14 * math.sin(math.pi * t) ** 2)
    p.stroke("#2a9d8f")
    wave = dd.Path.spline([(270 + 210 * t, 430 + 30 * math.sin(t * 9)) for t in np.linspace(0, 1, 40)])
    p.draw_path(wave, width=lambda t: 2 + 10 * (0.5 + 0.5 * math.sin(t * 30)))
    label(p, "width as a function of t", 380, 500)
    return p


def aa_closeup():
    src = canvas("#ffffff", 128, 128)
    src.stroke(INK)
    src.no_fill()
    for k, w in enumerate([0.1, 0.25, 0.5, 0.75, 1, 1.5, 2, 3]):
        src.stroke_weight(w)
        y = 8 + k * 7.3
        src.line(6, y, 122, y + 4 + k * 0.6)
    src.no_stroke()
    src.fill(INK)
    for k, d in enumerate([0.4, 0.7, 1, 1.5, 2, 3, 4, 6]):
        src.circle(10 + k * 15, 82, d)
    src.no_fill()
    src.stroke("#e76f51")
    src.stroke_weight(1)
    src.circle(40, 108, 30)
    src.stroke_weight(0.5)
    src.circle(90, 108, 30)
    from PIL import Image

    a = (np.clip(src.numpy()[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8)
    return Image.fromarray(a).resize((W, W), Image.Resampling.NEAREST)


def flow_field():
    p = canvas("#0d1b2a")
    p.noise_seed(7)
    p.random_seed(7)
    p.no_fill()
    for i in range(700):
        x, y = p.random(-20, W + 20), p.random(-20, W + 20)
        pts = []
        for _ in range(40):
            pts.append((x, y))
            a = p.noise(x * 0.004, y * 0.004) * math.tau * 2
            x += 3.5 * math.cos(a)
            y += 3.5 * math.sin(a)
        c = p.lerp_color("#e0fbfc", "#ee6c4d", p.noise(x * 0.01, y * 0.01, 3))
        p.stroke(c.with_alpha(150))
        p.stroke_weight(p.random(0.4, 1.6))
        p.polyline(np.array(pts, np.float32))
    return p


def truchet():
    p = canvas("#f1faee")
    p.random_seed(11)
    s = 32
    p.no_fill()
    p.stroke("#1d3557")
    p.stroke_weight(7)
    p.stroke_cap(dd.SQUARE)
    for gy in range(0, W, s):
        for gx in range(0, W, s):
            if p.random() < 0.5:
                p.arc(gx, gy, s, s, 0, dd.HALF_PI)
                p.arc(gx + s, gy + s, s, s, math.pi, math.pi * 1.5)
            else:
                p.arc(gx + s, gy, s, s, dd.HALF_PI, math.pi)
                p.arc(gx, gy + s, s, s, math.pi * 1.5, math.tau)
    return p


def tree():
    p = canvas("#fefae0")
    p.random_seed(5)

    def branch(length, depth):
        p.stroke_weight(max(0.6, depth * 1.4))
        p.stroke(p.lerp_color("#3d2b1f", "#606c38", 1 - depth / 10))
        p.line(0, 0, 0, -length)
        p.translate(0, -length)
        if depth == 0:
            p.no_stroke()
            p.fill(p.random(["#bc6c25", "#dda15e", "#e76f51"]) )
            p.circle(0, 0, 7)
            return
        for side in (-1, 1):
            p.push()
            p.rotate(side * p.random(0.25, 0.55))
            branch(length * p.random(0.66, 0.8), depth - 1)
            p.pop()

    p.translate(W / 2, W - 30)
    branch(105, 9)
    return p


def packing():
    p = canvas("#22223b")
    p.random_seed(3)
    circles = []
    for _ in range(4000):
        x, y = p.random(W), p.random(W)
        r = min([math.hypot(x - cx, y - cy) - cr for cx, cy, cr in circles] + [x, y, W - x, W - y, 60.0]) - 2
        if r > 2:
            circles.append((x, y, r))
    p.no_stroke()
    cols = ["#4a4e69", "#9a8c98", "#c9ada7", "#f2e9e4"]
    for x, y, r in circles:
        p.fill(p.radial_gradient(x - r * 0.3, y - r * 0.3, r * 1.3, [cols[int(r) % 4], "#22223b"]))
        p.circle(x, y, 2 * r)
    return p


def mesh_and_patterns():
    p = canvas()
    # Soft multi-point OKLab mesh gradient in the upper half.
    p.no_stroke()
    mg = p.mesh_gradient(
        [
            (40, 40, "#ff595e"),
            (256, 30, "#ffca3a"),
            (472, 55, "#8ac926"),
            (110, 210, "#1982c4"),
            (420, 220, "#6a4c93"),
        ],
        power=2.2,
    )
    p.fill(mg)
    p.rect(20, 20, 472, 205, 16)
    label(p, "mesh_gradient (5 OKLab points)", 256, 246)

    # Diagonal stripe pattern tile.
    tile1 = dd.Canvas(24, 24)
    tile1.background("#f4e8c1")
    tile1.no_stroke()
    tile1.fill("#264653")
    tile1.rect(0, 0, 10, 24)
    pat1 = p.pattern(tile1, scale=1.1, rotation=0.55)

    # Polka-dot pattern tile.
    tile2 = dd.Canvas(24, 24)
    tile2.background("#2a9d8f")
    tile2.no_stroke()
    tile2.fill("#e9c46a")
    tile2.circle(6, 6, 8)
    tile2.circle(18, 18, 8)
    pat2 = p.pattern(tile2, scale=1.25, rotation=-0.25)

    p.stroke(INK)
    p.stroke_weight(2.5)
    p.fill(pat1)
    p.circle(136, 368, 178)
    label(p, "pattern (rotated)", 136, 486)

    p.fill(pat2)
    p.rect(264, 280, 216, 174, 24)
    label(p, "pattern (scaled tile)", 372, 486)
    return p


def gradient_text():
    p = canvas("#161822")
    # Linear gradient fill + crisp light outline.
    p.text_size(84)
    p.text_style("bold")
    p.fill(p.linear_gradient(36, 40, 476, 110, ["#ffbe0b", "#fb5607", "#ff006e", "#3a86ff"]))
    p.stroke("#f6f2ea")
    p.stroke_weight(2.0)
    p.text("DOODLA", 256, 116, align="center")
    label(p, "linear gradient fill + stroke", 256, 148, color="#b8b3c2")

    # Pattern fill on bold display letters.
    tile = dd.Canvas(20, 20)
    tile.background("#2a9d8f")
    tile.no_stroke()
    tile.fill("#e9c46a")
    tile.rect(0, 0, 10, 10)
    tile.rect(10, 10, 10, 10)
    tile.fill("#e76f51")
    tile.circle(10, 10, 7)
    p.no_stroke()
    p.fill(p.pattern(tile, scale=0.85, rotation=0.35))
    p.text_size(94)
    p.text_style("bold")
    p.text("INK", 256, 266, align="center")
    label(p, "pattern-filled glyphs", 256, 296, color="#b8b3c2")

    # Gradient text along a curve.
    p.text_size(34)
    p.text_style("bold")
    p.no_stroke()
    p.fill(p.linear_gradient(40, 340, 472, 420, ["#8ecae6", "#219ebc", "#ffb703", "#fb8500"]))
    arc_pts = [(48 + 416 * t, 425 - 68 * math.sin(math.pi * t)) for t in np.linspace(0, 1, 48)]
    p.text_on_path("GRADIENTS ALONG A PATH", arc_pts, align="center")
    label(p, "text_on_path with gradient fill", 256, 480, color="#b8b3c2")
    return p


def booleans_and_offsets():
    p = canvas()
    # Top row: path boolean operators (|, &, -, ^).
    ops = [
        ("union |", lambda a, b: a | b, "#2a9d8f"),
        ("intersect &", lambda a, b: a & b, "#e76f51"),
        ("subtract -", lambda a, b: a - b, "#264653"),
        ("xor ^", lambda a, b: a ^ b, "#e9c46a"),
    ]
    for i, (name, fn, col) in enumerate(ops):
        cx = 74 + i * 122
        cy = 96
        a = dd.Path.circle(cx - 18, cy, 36)
        b = dd.Path.rect(cx - 8, cy - 30, 52, 60, 10)
        p.no_fill()
        p.stroke(MUTED)
        p.stroke_weight(1.0)
        p.stroke_dash(3, 3)
        p.draw_path(a)
        p.draw_path(b)
        p.stroke_dash()
        p.fill(col)
        p.stroke(INK)
        p.stroke_weight(2.0)
        p.draw_path(fn(a, b))
        label(p, name, cx, 162)

    # Bottom left: concave dumbbell with tidied inward offsets splitting cleanly.
    dumbbell = dd.Path.polyline(
        [
            (30, 225), (120, 225), (120, 275), (156, 275), (156, 225), (246, 225),
            (246, 375), (156, 375), (156, 325), (120, 325), (120, 375), (30, 375),
        ],
        close=True,
    )
    p.fill("#e9c46a")
    p.stroke(INK)
    p.stroke_weight(2.0)
    p.draw_path(dumbbell)
    p.no_fill()
    for k, d in enumerate([8, 16, 24, 32]):
        p.stroke(PALETTE[k % len(PALETTE)])
        p.stroke_weight(2.0)
        p.draw_path(dumbbell.offset(-d))
    label(p, "tidied inner offset (pinch split)", 138, 412)

    # Bottom right: star with outward and tidied inward offsets.
    star_pts = []
    for k in range(10):
        r = 88 if k % 2 == 0 else 38
        a = -math.pi / 2 + k * math.pi / 5
        star_pts.append((384 + r * math.cos(a), 312 + r * math.sin(a)))
    star = dd.Path.polyline(star_pts, close=True)
    p.fill("#f4a261")
    p.stroke(INK)
    p.stroke_weight(2.0)
    p.draw_path(star.offset(10))
    p.fill("#264653")
    p.draw_path(star)
    p.no_fill()
    for k, d in enumerate([8, 16, 24]):
        p.stroke("#f6f2ea")
        p.stroke_weight(1.8)
        p.draw_path(star.offset(-d))
    label(p, "star outward & inward offsets", 384, 434)
    return p


def superellipse_blob_rounded():
    p = canvas()
    # Top row: superellipse exponents.
    exps = [(0.6, "n=0.6"), (1.0, "n=1"), (2.0, "n=2"), (4.0, "n=4"), (8.0, "n=8")]
    p.stroke(INK)
    p.stroke_weight(2.0)
    for i, (n, name) in enumerate(exps):
        cx = 58 + i * 98
        p.fill(PALETTE[i])
        p.superellipse(cx, 88, 76, 76, n)
        label(p, name, cx, 152)

    # Bottom left: smooth seeded blobs.
    p.no_stroke()
    for seed, col, cx, cy, sz in [
        (3, "#264653", 120, 315, 165),
        (11, "#2a9d8f", 162, 345, 145),
        (29, "#e76f51", 108, 365, 120),
    ]:
        p.fill(p.color(col).with_alpha(200))
        p.blob(cx, cy, sz, sz, points=9, wobble=0.28, seed=seed)
    label(p, "smooth seeded blobs", 136, 476)

    # Bottom right: rounded polygons (uniform and per-vertex radii).
    pent = [(384 + 92 * math.cos(-math.pi / 2 + k * math.tau / 5), 296 + 92 * math.sin(-math.pi / 2 + k * math.tau / 5))
            for k in range(5)]
    p.no_fill()
    p.stroke(MUTED)
    p.stroke_weight(1.2)
    p.stroke_dash(4, 4)
    p.polygon(pent)
    p.stroke_dash()
    p.fill("#e9c46a")
    p.stroke(INK)
    p.stroke_weight(2.5)
    p.polygon(pent, radius=22)

    star = [(384 + (54 if k % 2 == 0 else 26) * math.cos(-math.pi / 2 + k * math.pi / 5),
             296 + (54 if k % 2 == 0 else 26) * math.sin(-math.pi / 2 + k * math.pi / 5)) for k in range(10)]
    p.fill("#264653")
    p.stroke(PAPER)
    p.stroke_weight(2.0)
    p.rounded_polygon(star, [10, 4] * 5)
    label(p, "polygon(radius=) & per-corner", 384, 476)
    return p


def p5_filters():
    p = canvas("#ffffff")
    modes = [
        ("THRESHOLD", dd.THRESHOLD, 0.48),
        ("GRAY", dd.GRAY, None),
        ("INVERT", dd.INVERT, None),
        ("POSTERIZE 4", dd.POSTERIZE, 4),
        ("BLUR 3", dd.BLUR, 3.0),
        ("ERODE", dd.ERODE, 2.0),
        ("DILATE", dd.DILATE, 2.0),
        ("OPAQUE", dd.OPAQUE, None),
    ]
    cw, ch = 120, 232
    for i, (name, mode, param) in enumerate(modes):
        col, row = i % 4, i // 4
        x0, y0 = 10 + col * 124, 10 + row * 246
        sub = dd.Canvas(cw, ch - 28)
        sub.no_stroke()
        sub.fill(sub.linear_gradient(0, 0, cw, ch - 28, ["#1d3557", "#2a9d8f", "#f4a261"]))
        sub.rect(0, 0, cw, ch - 28)
        sub.fill("#e63946")
        sub.circle(cw * 0.5, 62, 58)
        sub.fill(255, 255, 255, 160)
        sub.rect(18, 96, 84, 52, 10)
        sub.fill("#111111")
        sub.circle(cw * 0.5, 122, 26)
        if mode == dd.OPAQUE:
            # Show semi-transparent strip becoming solid opaque.
            sub.clear()
            sub.fill(42, 157, 143, 120)
            sub.rect(0, 0, cw, ch - 28)
            sub.fill(231, 111, 81, 140)
            sub.circle(cw * 0.5, 92, 68)
        if param is None:
            sub.filter(mode)
        else:
            sub.filter(mode, param)
        p.image(sub, x0, y0)
        p.no_fill()
        p.stroke("#d8d3dd")
        p.stroke_weight(1.0)
        p.rect(x0, y0, cw, ch - 28)
        label(p, name, x0 + cw * 0.5, y0 + ch - 8, size=11, color=INK)
    return p


def aa_half_density():
    from PIL import Image

    def draw_probe(density):
        # 64x128 logical units; at density=0.5 -> 32x64 px, at density=1.0 -> 64x128 px.
        src = canvas("#ffffff", 64, 128, density=density)
        src.stroke(INK)
        src.no_fill()
        for k, w in enumerate([0.25, 0.5, 0.75, 1.0, 1.5]):
            src.stroke_weight(w)
            y = 10.3 + k * 9.7
            src.line(4.3, y, 59.7, y + 14.6)
        src.no_stroke()
        src.fill(INK)
        for k, d in enumerate([0.8, 1.2, 1.8, 2.5, 3.6]):
            src.circle(8.37 + k * 11.7, 82.63, d)
        src.no_fill()
        src.stroke("#e76f51")
        src.stroke_weight(0.75)
        src.circle(32.3, 108.7, 26)
        a = (np.clip(src.numpy()[..., :3], 0, 1) * 255 + 0.5).astype(np.uint8)
        return Image.fromarray(a).resize((W // 2, W), Image.Resampling.NEAREST)

    left = draw_probe(0.5)
    right = draw_probe(1.0)
    out = Image.new("RGB", (W, W))
    out.paste(left, (0, 0))
    out.paste(right, (W // 2, 0))
    p = canvas("#ffffff")
    p.image(out, 0, 0)
    p.stroke("#2a9d8f")
    p.stroke_weight(2.0)
    p.line(W / 2, 0, W / 2, W)
    p.no_stroke()
    p.fill(255, 225)
    p.rect(8, W - 30, W / 2 - 16, 22, 4)
    p.rect(W / 2 + 8, W - 30, W / 2 - 16, 22, 4)
    label(p, "density = 0.5 (8x)", W * 0.25, W - 14, size=12, color=INK)
    label(p, "density = 1.0 (4x)", W * 0.75, W - 14, size=12, color=INK)
    return p


def sheet():
    cells = [
        ("Shapes", shapes()),
        ("Caps, joins and dashes", caps_joins_dashes()),
        ("Curves", curves()),
        ("Gradients (fill and stroke)", gradients()),
        ("Mesh gradients & patterns", mesh_and_patterns()),
        ("Gradient & pattern text", gradient_text()),
        ("Path booleans & tidied offsets", booleans_and_offsets()),
        ("Superellipse, blobs & rounded poly", superellipse_blob_rounded()),
        ("p5 filter() modes", p5_filters()),
        ("Blend modes", blend_grid()),
        ("Clipping and even-odd", clipping()),
        ("Transforms", transforms()),
        ("Alpha stacking and ADD", alpha_stacking()),
        ("Variable-width strokes", variable_width()),
        ("AA: 0.1-3 px lines, 0.4-6 px dots, 4x", aa_closeup()),
        ("AA: density 0.5 vs 1.0 (fractional)", aa_half_density()),
        ("Sketch: noise flow field", flow_field()),
        ("Sketch: truchet arcs", truchet()),
        ("Sketch: recursive tree", tree()),
        ("Sketch: circle packing", packing()),
    ]
    return grid([c for _, c in cells], [lab for lab, _ in cells], cols=5, cell=W, title=TITLE,
                notes="Every cell is drawn with the p5 canvas verbs at its final pixel size.")


@dd.program(size=(1000, 1000))
def shapes_100k(p, seed: int = 1):
    """100,000 small filled and stroked circles, one call each."""
    p.background(250)
    p.stroke_weight(0.8)
    r = np.random.default_rng(seed).random((100_000, 3)) * [1000, 1000, 8] + [0, 0, 3]
    for x, y, d in r.tolist():
        p.circle(x, y, d)


@dd.program(size=(1000, 1000))
def gradient_fill(p, seed: int = 1):
    """A full-canvas OKLab gradient."""
    p.no_stroke()
    p.fill(p.linear_gradient(0, 0, 1000, 1000, ["#0b132b", "#3a86ff", "#ffbe0b"]))
    p.rect(0, 0, 1000, 1000)


@dd.program(size=(1000, 1000))
def flow_sketch(p, seed: int = 7):
    """A noise flow field of 700 polylines."""
    p.background("#0d1b2a")
    p.no_fill()
    for _ in range(700):
        x, y = p.random(1000), p.random(1000)
        pts = []
        for _ in range(40):
            pts.append((x, y))
            a = p.noise(x * 0.002, y * 0.002) * math.tau * 2
            x += 7 * math.cos(a)
            y += 7 * math.sin(a)
        p.stroke(224, 251, 252, 150)
        p.polyline(np.array(pts, np.float32))


PROGRAMS = {"shapes_100k": shapes_100k, "gradient_fill": gradient_fill, "flow_sketch": flow_sketch}
