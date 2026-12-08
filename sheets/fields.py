"""Showcase sheet for the fields family: generators, field math, flows, contours,
structure helpers and measurement.

Lines and fills are drawn with the native vector Canvas and the family's own
distance fields.
"""

import math

import numpy as np
from _common import dd, grid, inputs

TITLE = "fields"

#: Benchmark targets at 1024 x 1024 (ms) from the design contract.
TARGETS = {"noise": 15.0, "distance": 40.0, "facts": 30.0}


def _star(cx=500.0, cy=500.0, r1=380.0, r2=160.0, n=6):
    return [(cx + (r1 if k % 2 == 0 else r2) * math.cos(k * math.pi / n - math.pi / 2),
             cy + (r1 if k % 2 == 0 else r2) * math.sin(k * math.pi / n - math.pi / 2)) for k in range(2 * n)]


#: Arguments for sweeps and benchmarks where the defaults are not enough.
ARGS = {
    "distance": {"source": inputs.shapes(1024, inputs.DOC), "signed": True},
    "contrast": {"region": (0, 0, 500, 1000), "against": (500, 0, 500, 1000)},
    "symmetry": {"group": "p6m", "cell": 120, "region": (0, 0, 1000, 1000)},
    "along_path": {"path": [(100, 100), (900, 100), (900, 900), (100, 900)]},
    "place": {"motif": [(0, 0), (10, 5), (0, 10)], "transforms": [[1, 0, 0, 1, 50, 50], [0, 1, -1, 0, 200, 200]]},
    "voronoi": {"points": [(100 + 97 * (k % 9), 100 + 89 * (k // 9)) for k in range(81)]},
    "delaunay": {"points": [(100 + 97 * (k % 9) + (k * 37) % 23, 100 + 89 * (k // 9)) for k in range(81)]},
    "colorize": {"colors": ["#10243e", "#3d6e8f", "#f2c14e", "#fff6e0"]},
    "field_curve": {"points": [(0, 0), (0.4, 0.15), (0.6, 0.85), (1, 1)]},
    "field_warp": {"flow": dd.curl_flow(scale=250, extent=(1000, 1000), density=0.25)._handle, "distance": 40},
    "flow.add": {"other": dd.direction_flow(angle=0.5, extent=(1000, 1000), density=0.25)._handle},
    "flow.trace": {"points": [(50 + 90 * k, 120 + 70 * k) for k in range(11)], "length": 600},
    "flow.streamlines": {"spacing": 14},
}

#: Objects that method benchmarks run on: a curl flow over the standard input's grid.
OBJECTS = {"flow": lambda base: dd.curl_flow(scale=250, like=base)._handle}

PAPER = np.array([0.957, 0.937, 0.902], np.float32)
PAPER_HEX = "#f4efe6"
INK = "#1d2433"
PALETTE = ["#1d2433", "#2e5e7e", "#e0a33a", "#c8553d", "#6b8f71", "#f4efe6"]


def hexrgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i:i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


def rgbhex(rgb) -> str:
    if isinstance(rgb, str):
        return rgb
    r, g, b = (int(np.clip(v, 0.0, 1.0) * 255 + 0.5) for v in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def board(px: int = 384, doc: float = 400.0, h: float | None = None):
    """An empty layer whose grid the fields fill: ``doc`` units across at ``px``."""
    return dd.Layer(doc, doc if h is None else h, density=px / doc)


def stroke(lines, width: float, like) -> np.ndarray:
    """Antialiased stroke coverage of polylines from their exact distance field."""
    if not len(lines):
        return np.zeros((like.height, like.width), np.float32)
    d = dd.distance(list(lines), like=like, closed=False)
    return ((d * -1 + width / 2) * like.density + 0.5).clamp(0, 1).numpy()


def fill_ink(polys, like) -> np.ndarray:
    """Antialiased fill coverage of closed polygons (even-odd) from a signed distance."""
    d = dd.distance(list(polys), like=like, signed=True, closed=True)
    return (d * -like.density + 0.5).clamp(0, 1).numpy()


def paint(like, *layers, paper=PAPER) -> np.ndarray:
    """Composites (coverage, color) pairs over paper."""
    rgb = np.broadcast_to(np.asarray(paper, np.float32), (like.height, like.width, 3)).copy()
    for cov, color in layers:
        a = np.asarray(cov, np.float32)[..., None]
        rgb = rgb * (1 - a) + hexrgb(color) * a
    return rgb


def polygons(like, items, outline=None, width: float = 1.0, paper=PAPER) -> np.ndarray:
    """Fills ``(points, color)`` polygons natively with ``dd.Canvas``."""
    _, _, w, h = like.extent
    c = dd.Canvas(w, h, density=like.density, background=rgbhex(paper))
    c.no_stroke()
    for pts, color in items:
        if len(pts) >= 3:
            c.fill(color)
            c.polygon(pts)
    if outline is not None:
        c.no_fill()
        c.stroke(outline)
        c.stroke_weight(width)
        c.stroke_join(c.ROUND)
        polys = [pts for pts, _ in items if len(pts) >= 2]
        if polys:
            c.polylines(polys, close=True)
    return c.numpy()[..., :3]


def circle(x, y, r, n=None):
    n = n or max(12, min(64, int(r * 2)))
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.stack([x + r * np.cos(t), y + r * np.sin(t)], 1)


# ---------------------------------------------------------------------------
# Sections


def generators():
    g = board()
    photo = inputs.photo("pearl-earring", 384, 400.0)
    shapes = inputs.shapes(384, 400.0)
    cells = [
        ("noise fbm", dd.noise(scale=120, like=g, seed=3)),
        ("noise ridged", dd.noise(scale=160, style="ridged", like=g, seed=3)),
        ("noise billow", dd.noise(scale=120, style="billow", like=g, seed=3)),
        ("noise turbulence", dd.noise(scale=160, style="turbulence", like=g, seed=3)),
        ("noise warp=60", dd.noise(scale=140, warp=60, like=g, seed=4)),
        ("stretch=10 angle=30deg", dd.noise(scale=60, stretch=10, angle="30deg", octaves=7, like=g, seed=5)),
        ("noise simplex", dd.noise(scale=90, kind="simplex", like=g, seed=3)),
        ("noise value", dd.noise(scale=90, kind="value", like=g, seed=3)),
        ("noise cellular ridged", dd.noise(scale=120, kind="cellular", style="ridged", like=g, seed=3)),
        ("cells edge", dd.cells(scale=60, like=g, seed=2)),
        ("cells center", dd.cells(scale=60, measure="center", like=g, seed=2)),
        ("cells id", dd.cells(scale=60, measure="id", like=g, seed=2)),
        ("cells crackle", dd.cells(scale=45, measure="crackle", like=g, seed=2)),
        ("cells jitter=0.3", dd.cells(scale=50, jitter=0.3, like=g, seed=2)),
        ("ramp linear 30deg", dd.ramp(angle="30deg", like=g)),
        ("ramp radial", dd.ramp("radial", like=g)),
        ("ramp angular", dd.ramp("angular", like=g)),
        ("ramp square, mirror", dd.ramp("square", radius=60, repeat="mirror", like=g)),
        ("ramp diamond, repeat", dd.ramp("diamond", radius=80, repeat="repeat", like=g)),
        ("stripes 45deg", dd.pattern("stripes", spacing=24, angle="45deg", like=g)),
        ("dots", dd.pattern("dots", spacing=28, thickness=0.6, like=g)),
        ("grid", dd.pattern("grid", spacing=40, like=g)),
        ("checkers 15deg", dd.pattern("checkers", spacing=50, angle="15deg", like=g)),
        ("waves", dd.pattern("waves", spacing=22, thickness=0.35, amplitude=0.6, like=g)),
        ("rings, soft", dd.pattern("rings", spacing=26, softness=6, like=g)),
        ("spiral arms=3", dd.pattern("spiral", spacing=24, arms=3, like=g)),
        ("signed distance from a shape", dd.distance(shapes, signed=True).apply(
            lambda d: 0.5 + 0.5 * np.tanh(d / 30) * (0.82 + 0.18 * np.cos(d / 3.5))).colorize(
            ["#1d3557", "#457b9d", "#f1faee", "#e9c46a", "#e76f51"])),
        ("distance bands (star)", dd.distance(_star(200, 200, 160, 70), signed=True, closed=True, like=g)
         .apply(lambda d: 0.5 + 0.5 * np.cos(d / 7)) * dd.distance(_star(200, 200, 160, 70), like=g).smoothstep(0, 30)
         .invert().remap(0.25, 1, 0, 1)),
        ("field from image", photo.field("lightness")),
        ("field from function", dd.field_from_function(
            lambda x, y: 0.5 + 0.25 * (np.sin(np.hypot(x - 120, y - 150) / 9) + np.sin(np.hypot(x - 290, y - 230) / 9)),
            like=g)),
    ]
    return grid([c for _, c in cells], [lab for lab, _ in cells], cols=6, cell=300,
                title="Generators: noise, cells, ramps, patterns, distance, from images and functions")


def math_section():
    g = board()
    n = dd.noise(scale=120, like=g, seed=8)
    flow = dd.curl_flow(scale=200, like=g, seed=2)
    stripes = dd.pattern("stripes", spacing=18, like=g)
    pal = ["#10243e", "#2e5e7e", "#7fb3c4", "#f2e3c6", "#e0a33a", "#8c3b2a"]
    pairs = [
        ("noise", n, "levels 0.35..0.65", n.levels(black=0.35, white=0.65)),
        ("noise", n, "curve (S)", n.curve([(0, 0), (0.42, 0.1), (0.58, 0.9), (1, 1)])),
        ("noise", n, "threshold soft", n.threshold(0.5, softness=0.04)),
        ("noise", n, "terraces (apply floor)", n.normalize().apply(lambda a: np.floor(a * 7) / 6)),
        ("checkers", dd.pattern("checkers", spacing=40, like=g), "blur 6",
         dd.pattern("checkers", spacing=40, like=g).blur(6)),
        ("soft photo", inputs.photo("pearl-earring", 384, 400.0).field("lightness").blur(2.5), "sharpen",
         inputs.photo("pearl-earring", 384, 400.0).field("lightness").blur(2.5).sharpen(radius=3, strength=2.5)),
        ("stripes", stripes, "warp by curl flow", stripes.warp(flow, distance=35)),
        ("noise, 3 octaves", dd.noise(scale=150, octaves=3, like=g, seed=8), "slope",
         dd.noise(scale=150, octaves=3, like=g, seed=8).slope().normalize()),
        ("ramp x noise", dd.ramp(like=g) * n, "screen with rings",
         (dd.ramp(like=g) * n).combine(dd.pattern("rings", spacing=40, softness=10, like=g), mode="screen")),
        ("radial", dd.ramp("radial", like=g), "mix(noise, mix=radial)", n.mix(dd.cells(scale=50, like=g), mix=dd.ramp("radial", like=g))),
        ("warped ridged noise", dd.noise(scale=180, style="ridged", warp=70, like=g, seed=11),
         "colorize (OKLab ramp)", dd.noise(scale=180, style="ridged", warp=70, like=g, seed=11).colorize(pal)),
        ("cells id", dd.cells(scale=45, measure="id", like=g), "colorize, mixed with edges",
         dd.cells(scale=45, measure="id", like=g).colorize(pal[1:5]).numpy()[..., :3]
         * dd.cells(scale=45, like=g).smoothstep(0.0, 0.25).numpy()[..., None]),
    ]
    cells, labels = [], []
    for a_lab, a, b_lab, b in pairs:
        cells += [a, b]
        labels += [a_lab, "-> " + b_lab]
    return grid(cells, labels, cols=6, cell=300, title="Field math: before and after")


def flow_drawing():
    px, doc = 900, 600.0
    g = board(px, doc)
    flow = dd.curl_flow(scale=260, octaves=2, like=g, seed=21)
    flow = flow.add(dd.direction_flow(angle="-20deg", like=g), weight=0.35)
    spacing = dd.noise(scale=300, like=g, seed=5).remap(3.5, 11)
    lines = flow.streamlines(spacing=spacing, separation=0.55, min_length=20, region=(34, 34, 532, 532), seed=3)
    ink = stroke(lines, 1.3, g)
    frame = stroke([[(24, 24), (576, 24), (576, 576), (24, 576), (24, 24)]], 1.6, g)
    return paint(g, (ink, INK), (frame, INK)), f"flow field: {len(lines)} streamlines, spacing varies with noise"


def topo_drawing():
    px, doc = 900, 600.0
    g = board(px, doc)
    h = dd.noise(scale=420, octaves=4, warp=90, like=g, seed=7) * 0.8 + dd.noise(
        scale=260, octaves=3, style="ridged", like=g, seed=9) * 0.2
    h = h.normalize()
    levels = [i / 32 for i in range(1, 32)]
    cs = h.contours(levels, min_length=6)
    minor = [ln for c in cs for ln in c["lines"] if round(c["level"] * 32) % 4]
    major = [ln for c in cs for ln in c["lines"] if round(c["level"] * 32) % 4 == 0]
    tint = h.colorize(["#dfe7d8", "#efe6cf", "#e7d2b4", "#d8bfa6", "#f6f2ee"]).numpy()[..., :3]
    rgb = paint(g, (stroke(minor, 0.7, g), "#6d5a4a"), (stroke(major, 1.6, g), "#4a3528"), paper=PAPER)
    rgb = rgb * 0.55 + rgb * tint * 0.45
    return rgb, f"topographic: {len(minor) + len(major)} contour lines at 31 levels"


def _border_botanical():
    """Botanical laurel & berry stationery frame: alternating leaves, mirrored tapering sides, bisected rosettes."""
    doc, density = 400.0, 1.5
    c = dd.Canvas(doc, doc, density=density, background="#f7f3ea")
    forest, sage, stem_ink, berry, gold = "#2f5339", "#5c7d56", "#1f3024", "#a83831", "#c5983e"

    # Outer and inner engraved framing hairlines.
    c.no_fill()
    c.stroke("#7a8a78")
    c.stroke_weight(0.75)
    c.rect(20, 20, 360, 360)
    c.rect(70, 70, 260, 260)
    c.stroke(gold)
    c.stroke_weight(0.65)
    c.rect(75, 75, 250, 250)

    rect = [(45, 45), (355, 45), (355, 355), (45, 355)]
    # Stem segments trimmed back from corners so rosettes breathe cleanly.
    c.stroke(stem_ink)
    c.stroke_weight(1.25)
    c.stroke_cap(c.ROUND)
    m_trim = 24.0
    for (x0, y0), (x1, y1) in zip(rect, rect[1:] + rect[:1]):
        dx, dy = x1 - x0, y1 - y0
        l = math.hypot(dx, dy)
        ux, uy = dx / l, dy / l
        c.line(x0 + ux * m_trim, y0 + uy * m_trim, x1 - ux * m_trim, y1 - uy * m_trim)

    # Laurel leaves: alternating sides, bilaterally mirrored per side, tapering into corners.
    b = dd.along_path(
        rect,
        spacing=18.5,
        corner_margin=32,
        corner_mode="bisect",
        alternate="flip_y",
        mirror_sides=True,
        taper=0.66,
    )
    leaf_path = (
        dd.Path()
        .move_to(0.0, 0.0)
        .curve_to(3.5, -6.5, 11.0, -8.2, 16.0, -4.4)
        .curve_to(10.5, 1.0, 4.5, 1.8, 0.0, 0.0)
        .close()
    )
    vein = dd.Path().move_to(1.2, -0.3).quad_to(7.8, -3.5, 13.5, -4.0)

    def near_side_mid(t, rad=12.0):
        x, y = t[4], t[5]
        return any(math.hypot(x - mx, y - my) < rad for mx, my in ((200, 45), (355, 200), (200, 355), (45, 200)))

    for grp, fill_col in ((b["even"], forest), (b["odd"], sage)):
        for t in grp:
            if near_side_mid(t, 11.0):
                continue
            c.push()
            c.apply_matrix(t)
            c.fill(fill_col)
            c.stroke(stem_ink)
            c.stroke_weight(0.7)
            c.draw_path(leaf_path)
            c.no_fill()
            c.stroke("#dce5d5")
            c.stroke_weight(0.5)
            c.draw_path(vein)
            c.pop()

    # Crimson berry clusters tucked along the stem at alternating nodes.
    berries = dd.along_path(
        rect, spacing=37.0, corner_margin=44, alternate="flip_y", mirror_sides=True, taper=0.78
    )
    for t in berries["transforms"]:
        if near_side_mid(t, 14.0):
            continue
        c.push()
        c.apply_matrix(t)
        c.stroke(stem_ink)
        c.stroke_weight(0.7)
        c.line(0, 0, 4.6, 4.8)
        c.no_stroke()
        c.fill(berry)
        c.circle(5.2, 5.4, 4.2)
        c.circle(7.8, 3.4, 3.2)
        c.fill("#e0887e")
        c.circle(4.6, 4.8, 1.1)
        c.pop()

    # Small central gold-and-berry ribbon knot where mirrored branches meet on each side.
    for mx, my, ang in ((200, 45, 0.0), (355, 200, math.pi / 2), (200, 355, math.pi), (45, 200, -math.pi / 2)):
        c.push()
        c.translate(mx, my)
        c.rotate(ang)
        c.fill(gold)
        c.stroke(stem_ink)
        c.stroke_weight(0.7)
        c.polygon([(-7.5, 0), (0, -4.5), (7.5, 0), (0, 4.5)])
        c.no_stroke()
        c.fill(berry)
        c.circle(0.0, 0.0, 3.6)
        c.pop()

    # Bisected botanical corner rosettes with inward calyx leaves.
    calyx = (
        dd.Path()
        .move_to(6.0, 0.0)
        .curve_to(11.0, -5.5, 19.0, -5.0, 25.0, 0.0)
        .curve_to(19.0, 5.0, 11.0, 5.5, 6.0, 0.0)
        .close()
    )
    petal = (
        dd.Path()
        .move_to(0.0, 0.0)
        .curve_to(4.0, -4.8, 10.5, -4.4, 13.5, 0.0)
        .curve_to(10.5, 4.4, 4.0, 4.8, 0.0, 0.0)
        .close()
    )
    for t in b["corners"]:
        c.push()
        c.apply_matrix(t)
        # Inward diagonal accent leaf pointing along +x (the inward bisector).
        c.fill(sage)
        c.stroke(stem_ink)
        c.stroke_weight(0.75)
        c.draw_path(calyx)
        # 8-petal corner blossom.
        for k in range(8):
            c.push()
            c.rotate(k * math.pi / 4.0)
            c.fill(forest if k % 2 == 0 else "#ebe2cf")
            c.stroke(stem_ink)
            c.stroke_weight(0.7)
            c.draw_path(petal)
            c.pop()
        c.fill(gold)
        c.stroke(stem_ink)
        c.stroke_weight(0.75)
        c.circle(0, 0, 8.2)
        c.no_stroke()
        c.fill(berry)
        c.circle(0, 0, 3.6)
        c.pop()

    return c.numpy()[..., :3], "botanical laurel & berry"


def _border_art_deco():
    """Geometric Art-Deco fretwork frame: stretched seamless edge key + mitered L-corners."""
    doc, density = 400.0, 1.5
    c = dd.Canvas(doc, doc, density=density, background="#f6f1e6")
    navy, brass, cream = "#162742", "#c3933b", "#f6f1e6"

    rect = [(46, 46), (354, 46), (354, 354), (46, 354)]
    # Concentric frame rules.
    c.no_fill()
    for inset, col, w in [(29, navy, 2.2), (34, brass, 0.9), (58, brass, 0.9), (63, navy, 1.7), (69, "#6a798f", 0.6)]:
        c.stroke(col)
        c.stroke_weight(w)
        c.rect(inset, inset, doc - 2 * inset, doc - 2 * inset)

    b = dd.along_path(rect, spacing=22.0, stretch=True, corner_margin=22.0, corner_mode="miter")

    # Continuous stepped Art-Deco fretwork spanning exact x in [-11, 11].
    top_step = [(-11.0, -8.0), (-5.5, -8.0), (-5.5, -4.5), (5.5, -4.5), (5.5, -8.0), (11.0, -8.0)]
    bot_step = [(x, -y) for x, y in top_step]
    dia_even = [(0.0, -4.2), (4.6, 0.0), (0.0, 4.2), (-4.6, 0.0)]
    dia_odd = [(0.0, -5.8), (3.0, 0.0), (0.0, 5.8), (-3.0, 0.0)]

    for t in b["transforms"]:
        c.push()
        c.apply_matrix(t)
        c.no_fill()
        c.stroke(brass)
        c.stroke_weight(0.85)
        c.line(-11.0, 0.0, 11.0, 0.0)
        c.stroke(navy)
        c.stroke_weight(1.45)
        c.stroke_join(c.MITER)
        c.polyline(top_step)
        c.polyline(bot_step)
        c.pop()

    for t in b["even"]:
        c.push()
        c.apply_matrix(t)
        c.fill(brass)
        c.stroke(navy)
        c.stroke_weight(0.85)
        c.polygon(dia_even)
        c.pop()

    for t in b["odd"]:
        c.push()
        c.apply_matrix(t)
        c.fill(navy)
        c.no_stroke()
        c.polygon(dia_odd)
        c.fill(cream)
        c.circle(0.0, 0.0, 2.2)
        c.pop()

    # Crisp mitered Art-Deco corner blocks (+x along leaving side, +y along arriving side).
    for t in b["corners"]:
        c.push()
        c.apply_matrix(t)
        # Background plaque clearing the corner junction.
        c.fill(cream)
        c.stroke(navy)
        c.stroke_weight(1.8)
        c.rect(-17.0, -17.0, 34.0, 34.0)
        # Stepped brass inner frame.
        c.no_fill()
        c.stroke(brass)
        c.stroke_weight(1.3)
        c.rect(-12.5, -12.5, 25.0, 25.0)
        # Mitered L-connectors joining flush onto the edge fretwork at x=22 and y=22.
        c.stroke(navy)
        c.stroke_weight(1.45)
        c.line(17.0, -8.0, 22.0, -8.0)
        c.line(17.0, 8.0, 22.0, 8.0)
        c.line(-8.0, 17.0, -8.0, 22.0)
        c.line(8.0, 17.0, 8.0, 22.0)
        c.stroke(brass)
        c.stroke_weight(0.85)
        c.line(12.5, 0.0, 22.0, 0.0)
        c.line(0.0, 12.5, 0.0, 22.0)
        # Center Art-Deco sunburst diamond jewel.
        c.fill(navy)
        c.no_stroke()
        c.polygon([(0, -9.5), (9.5, 0), (0, 9.5), (-9.5, 0)])
        c.fill(brass)
        c.polygon([(0, -5.5), (5.5, 0), (0, 5.5), (-5.5, 0)])
        c.fill(cream)
        c.circle(0.0, 0.0, 2.6)
        c.pop()

    return c.numpy()[..., :3], "geometric Art-Deco fretwork"


def _border_rope_oval():
    """Braided twisted-rope oval medallion: exact closed-loop spacing with bead & hairline tracks."""
    doc, density = 400.0, 1.5
    c = dd.Canvas(doc, doc, density=density, background="#f5efe2")
    ink, bronze, sheen, cream = "#281d18", "#b37d3e", "#e3be79", "#f5efe2"

    ts = np.linspace(0.0, 2.0 * np.pi, 240, endpoint=False)
    oval = np.column_stack([200.0 + 132.0 * np.cos(ts), 200.0 + 162.0 * np.sin(ts)])

    # Concentric engraved oval hairlines.
    c.no_fill()
    c.stroke("#8d7b66")
    c.stroke_weight(0.7)
    c.ellipse(200, 200, 298, 358)
    c.stroke(ink)
    c.stroke_weight(1.1)
    c.ellipse(200, 200, 232, 292)
    c.stroke(bronze)
    c.stroke_weight(0.75)
    c.ellipse(200, 200, 218, 278)

    # Outer bronze micro-beads and inner espresso pearl ring via mitered offset.
    outer_dots = dd.along_path(oval, spacing=10.5, offset=-13.0)
    c.no_stroke()
    c.fill(bronze)
    for t in outer_dots["transforms"]:
        c.circle(t[4], t[5], 2.5)

    inner_dots = dd.along_path(oval, spacing=11.0, offset=12.0)
    c.fill(ink)
    for t in inner_dots["transforms"]:
        c.circle(t[4], t[5], 2.7)

    # Twisted rope braid: exact closed-loop stretch with shingled S-strands.
    rope = dd.along_path(oval, spacing=12.0, stretch=True)
    strand = dd.Path().move_to(-8.6, -5.0).curve_to(-2.6, -5.4, 2.6, 5.4, 8.6, 5.0)
    strand_hi = dd.Path().move_to(-5.8, -4.3).curve_to(-1.6, -3.5, 1.6, 2.8, 5.8, 3.6)

    def draw_strand(t):
        c.push()
        c.apply_matrix(t)
        c.no_fill()
        c.stroke_cap(c.ROUND)
        c.stroke(cream)
        c.stroke_weight(7.0)
        c.draw_path(strand)
        c.stroke(ink)
        c.stroke_weight(5.4)
        c.draw_path(strand)
        c.stroke(bronze)
        c.stroke_weight(3.4)
        c.draw_path(strand)
        c.stroke(sheen)
        c.stroke_weight(1.1)
        c.draw_path(strand_hi)
        c.pop()

    edges = rope["transforms"]
    # Draw in reverse so each strand's head overlaps the next strand's tail cleanly.
    for t in reversed(edges):
        draw_strand(t)
    # Close the loop weave seamlessly: clip to y > 192 around the 3 o'clock seam so
    # the last strand's head overlaps strand 0's tail without touching its own tail.
    if len(edges):
        c.push()
        c.clip(lambda: c.rect(300, 192, 65, 30))
        draw_strand(edges[-1])
        c.pop()

    return c.numpy()[..., :3], "braided rope oval medallion"


def _border_double_ruled():
    """Dotted-and-ruled engraved double border: mitered rules, alternating pearl/lozenge track, corner quatrefoils."""
    doc, density = 400.0, 1.5
    c = dd.Canvas(doc, doc, density=density, background="#f8f5ee")
    navy, burgundy, gold, cream = "#1b2a4a", "#8c2d3b", "#c29642", "#f8f5ee"

    # Outer and inner engraved rules.
    c.no_fill()
    for inset, col, w in [
        (26, navy, 2.3),
        (31.5, gold, 0.8),
        (56.5, gold, 0.8),
        (62, navy, 1.6),
        (68, "#8c96a8", 0.55),
    ]:
        c.stroke(col)
        c.stroke_weight(w)
        c.rect(inset, inset, doc - 2 * inset, doc - 2 * inset)

    mid = [(44, 44), (356, 44), (356, 356), (44, 356)]
    # Odd motif count per side (19) so every side starts and ends symmetrically with a navy pearl.
    b = dd.along_path(mid, spacing=14.0, corner_margin=24.0, corner_mode="bisect")

    # Alternating pearls and burgundy lozenges along the bead channel.
    loz = [(-3.8, 0.0), (0.0, -2.0), (3.8, 0.0), (0.0, 2.0)]
    for t in b["even"]:
        c.push()
        c.apply_matrix(t)
        c.fill(navy)
        c.stroke(gold)
        c.stroke_weight(0.65)
        c.circle(0.0, 0.0, 5.2)
        c.pop()

    for t in b["odd"]:
        c.push()
        c.apply_matrix(t)
        c.fill(burgundy)
        c.no_stroke()
        c.polygon(loz)
        c.fill(gold)
        c.circle(-5.8, 0.0, 1.5)
        c.circle(5.8, 0.0, 1.5)
        c.pop()

    # Engraved square corner plaques with burgundy quatrefoil rosettes and inward finials.
    petal = (
        dd.Path()
        .move_to(0.0, 0.0)
        .curve_to(3.0, -4.6, 8.2, -4.6, 10.5, 0.0)
        .curve_to(8.2, 4.6, 3.0, 4.6, 0.0, 0.0)
        .close()
    )
    for t in b["corners"]:
        c.push()
        c.apply_matrix(t)
        # Rotate -45deg so the corner box aligns cleanly with the horizontal/vertical rules.
        c.push()
        c.rotate(-math.pi / 4.0)
        c.fill(cream)
        c.stroke(navy)
        c.stroke_weight(1.6)
        c.rect(-18.0, -18.0, 36.0, 36.0)
        c.no_fill()
        c.stroke(gold)
        c.stroke_weight(0.85)
        c.rect(-14.0, -14.0, 28.0, 28.0)
        c.pop()
        # Quatrefoil rosette aligned along the corner diagonals.
        for k in range(4):
            c.push()
            c.rotate(k * math.pi / 2.0)
            c.fill(burgundy)
            c.stroke(navy)
            c.stroke_weight(0.65)
            c.draw_path(petal)
            c.pop()
        c.fill(gold)
        c.stroke(navy)
        c.stroke_weight(0.75)
        c.circle(0.0, 0.0, 6.0)
        # Delicate graduated finial dots stepping inward along +x (bisector).
        c.no_stroke()
        c.fill(navy)
        c.circle(31.0, 0.0, 3.6)
        c.fill(gold)
        c.circle(37.5, 0.0, 2.4)
        c.fill(burgundy)
        c.circle(42.5, 0.0, 1.6)
        c.pop()

    return c.numpy()[..., :3], "dotted-and-ruled double border"


def _border_filigree():
    """Ornate corner-piece filigree frame: sweeping mitered L-scrolls + mirrored tapering edge trim."""
    doc, density = 400.0, 1.5
    c = dd.Canvas(doc, doc, density=density, background="#f6f0e3")
    burgundy, gold, ink, cream = "#5c1e2a", "#b58634", "#261f1d", "#f6f0e3"

    rect = [(44, 44), (356, 44), (356, 356), (44, 356)]
    margin = 68.0
    b = dd.along_path(
        rect,
        spacing=18.5,
        corner_margin=margin,
        corner_mode="miter",
        mirror_sides=True,
        taper=0.72,
    )

    # Fine twin side rules spanning cleanly between the ornate corner pieces.
    c.no_fill()
    for (x0, y0), (x1, y1) in zip(rect, rect[1:] + rect[:1]):
        dx, dy = x1 - x0, y1 - y0
        l = math.hypot(dx, dy)
        ux, uy = dx / l, dy / l
        nx, ny = -uy, ux
        ax, ay = x0 + ux * margin, y0 + uy * margin
        bx, by = x1 - ux * margin, y1 - uy * margin
        for off, col, w in [(-5.0, burgundy, 1.15), (5.0, burgundy, 1.15), (-9.0, gold, 0.65), (9.0, gold, 0.65)]:
            c.stroke(col)
            c.stroke_weight(w)
            c.line(ax + nx * off, ay + ny * off, bx + nx * off, by + ny * off)

    # Mirrored, tapering scalloped edge filigree along the center spans (leaving clean space for the midpoint clasp).
    scallop = (
        dd.Path()
        .move_to(-6.5, 0.0)
        .curve_to(-2.5, -4.6, 2.5, -4.6, 6.5, 0.0)
        .curve_to(2.5, 4.6, -2.5, 4.6, -6.5, 0.0)
        .close()
    )
    mids = ((200, 44), (356, 200), (200, 356), (44, 200))
    for t in b["transforms"]:
        if any(math.hypot(t[4] - mx, t[5] - my) < 15.0 for mx, my in mids):
            continue
        c.push()
        c.apply_matrix(t)
        c.fill(cream)
        c.stroke(gold)
        c.stroke_weight(0.95)
        c.draw_path(scallop)
        c.no_stroke()
        c.fill(burgundy)
        c.circle(0.0, 0.0, 2.8)
        c.pop()

    # Central clasp medallions at the midpoint of each side.
    for mx, my, ang in [(200, 44, 0.0), (356, 200, math.pi / 2), (200, 356, math.pi), (44, 200, -math.pi / 2)]:
        c.push()
        c.translate(mx, my)
        c.rotate(ang)
        c.fill(burgundy)
        c.stroke(gold)
        c.stroke_weight(1.0)
        c.polygon([(-13, 0), (0, -7.5), (13, 0), (0, 7.5)])
        c.fill(gold)
        c.no_stroke()
        c.polygon([(-6, 0), (0, -3.5), (6, 0), (0, 3.5)])
        c.pop()

    # Ornate sweeping L-scroll corner piece in miter coordinates (+x leaving side, +y arriving side).
    scroll_outer = (
        dd.Path()
        .move_to(0.0, -9.0)
        .curve_to(24.0, -13.5, 48.0, -9.0, 68.0, -9.0)
    )
    scroll_main = (
        dd.Path()
        .move_to(-4.0, -4.0)
        .curve_to(14.0, -10.0, 34.0, -15.0, 50.0, -7.0)
        .curve_to(60.0, -2.0, 56.0, 8.5, 46.5, 7.0)
        .curve_to(39.0, 5.8, 39.0, -1.5, 45.5, -2.2)
    )
    scroll_inner = (
        dd.Path()
        .move_to(14.0, 14.0)
        .curve_to(24.0, 2.0, 44.0, 14.0, 68.0, 5.0)
    )
    curl_accent = (
        dd.Path()
        .move_to(18.0, 5.0)
        .curve_to(26.0, -6.0, 38.0, 0.0, 33.0, 8.5)
        .curve_to(29.0, 14.5, 21.0, 11.5, 23.0, 7.0)
    )
    fleuron = (
        dd.Path()
        .move_to(2.0, 2.0)
        .curve_to(14.0, 4.0, 26.0, 16.0, 32.0, 32.0)
        .curve_to(16.0, 26.0, 4.0, 14.0, 2.0, 2.0)
        .close()
    )
    fleuron_inner = (
        dd.Path()
        .move_to(8.0, 8.0)
        .curve_to(15.0, 10.0, 22.0, 17.0, 25.0, 25.0)
        .curve_to(17.0, 22.0, 10.0, 15.0, 8.0, 8.0)
        .close()
    )
    bud = (
        dd.Path()
        .move_to(12.0, 0.0)
        .curve_to(17.0, -3.5, 24.0, -2.5, 28.0, 0.0)
        .curve_to(24.0, 2.5, 17.0, 3.5, 12.0, 0.0)
        .close()
    )

    def draw_arm():
        c.no_fill()
        c.stroke_cap(c.ROUND)
        c.stroke(gold)
        c.stroke_weight(0.65)
        c.draw_path(scroll_outer)
        c.stroke(burgundy)
        c.stroke_weight(1.9)
        c.draw_path(scroll_main)
        c.stroke(burgundy)
        c.stroke_weight(1.15)
        c.draw_path(scroll_inner)
        c.stroke(gold)
        c.stroke_weight(1.1)
        c.draw_path(curl_accent)
        # Bridging rail into the straight edge trim.
        c.stroke(burgundy)
        c.stroke_weight(1.15)
        c.line(54.0, -5.0, 68.0, -5.0)
        c.stroke(gold)
        c.stroke_weight(0.65)
        c.line(56.0, 9.0, 68.0, 9.0)
        # Small gold accent bud & pearl.
        c.fill(gold)
        c.stroke(ink)
        c.stroke_weight(0.55)
        c.draw_path(bud)
        c.no_stroke()
        c.fill(burgundy)
        c.circle(46.0, 1.5, 2.8)
        c.fill(gold)
        c.circle(63.0, 0.0, 3.2)

    for t in b["corners"]:
        c.push()
        c.apply_matrix(t)
        # Draw the +x arm, then mirror across x=y to draw the symmetric +y arm!
        draw_arm()
        c.push()
        c.apply_matrix(0.0, 1.0, 1.0, 0.0, 0.0, 0.0)
        draw_arm()
        c.pop()
        # Diagonal acanthus fleuron blooming inward along (1, 1).
        c.fill(burgundy)
        c.stroke(ink)
        c.stroke_weight(0.8)
        c.draw_path(fleuron)
        c.fill(gold)
        c.no_stroke()
        c.draw_path(fleuron_inner)
        # Corner finial jewel & outer tip pearl.
        c.fill(cream)
        c.stroke(burgundy)
        c.stroke_weight(1.2)
        c.circle(0.0, 0.0, 11.0)
        c.fill(gold)
        c.no_stroke()
        c.circle(0.0, 0.0, 5.5)
        c.fill(burgundy)
        c.circle(-9.0, -9.0, 4.0)
        c.fill(gold)
        c.circle(37.5, 37.5, 3.8)
        c.circle(43.0, 43.0, 2.2)
        c.pop()

    return c.numpy()[..., :3], "ornate corner-piece filigree"


def borders():
    return [
        _border_botanical(),
        _border_art_deco(),
        _border_rope_oval(),
        _border_double_ruled(),
        _border_filigree(),
    ]


def motif(a: float):
    """An asymmetric, filled motif (no mirror or turn maps it to itself), about 0.4a."""
    pts = np.array([(0.05, 0.08), (0.55, 0.02), (0.92, 0.22), (0.62, 0.30), (0.80, 0.58), (0.42, 0.46),
                    (0.26, 0.86), (0.14, 0.42)])
    return pts * 0.40 * a + np.array([0.06, 0.05]) * a


def symmetry_section():
    cells, labels = [], []
    px, doc = 300, 300.0
    g = board(px, doc)
    groups = ["rotate", "mirror", "kaleidoscope", "p1_frieze", "p11g", "p1m1", "p2_frieze", "p2mg", "p11m", "p2mm",
              "p1", "p2", "pm", "pg", "cm", "pmm", "pmg", "pgg", "cmm", "p4", "p4m", "p4g", "p3", "p3m1", "p31m",
              "p6", "p6m"]
    for gname in groups:
        if gname in ("rotate", "mirror", "kaleidoscope"):
            a = 300
            m = motif(a) * 0.75 + np.array([10, -120])
            ts = dd.symmetry(gname, n=7 if gname == "rotate" else 6, center=(150, 150))
        elif gname in ("p1_frieze", "p11g", "p1m1", "p2_frieze", "p2mg", "p11m", "p2mm"):
            a = 100
            m = motif(a) * 1.1 + np.array([0.0, 2.0])
            ts = dd.symmetry(gname, cell=a, center=(0, 150), region=(0, 0, 300, 300))
        else:
            hexa = gname in ("p3", "p3m1", "p31m", "p6", "p6m")
            a = 110 if hexa else 100
            m = motif(a) * (0.8 if gname in ("p6m", "p4m", "p4g", "cmm", "p3m1", "p31m", "p6") else 1.0)
            ts = dd.symmetry(gname, cell=a, center=(0, 0), region=(0, 0, 300, 300), ratio=1.2 if gname in
                             ("pm", "pg", "pmm", "pmg", "pgg", "cm", "cmm", "p1", "p2") else 1.0)
        items = []
        for t in ts:
            pts = m @ np.array([[t[0], t[1]], [t[2], t[3]]]) + np.array([t[4], t[5]])
            det = t[0] * t[3] - t[1] * t[2]
            items.append((pts, "#2e5e7e" if det > 0 else "#e0a33a"))
        cells.append(polygons(g, items, outline="#1d2433", width=0.8))
        labels.append(gname)
    return grid(cells, labels, cols=9, cell=240,
                title="Symmetry: 3 rosettes, 7 frieze groups, 17 wallpaper groups (blue: turned copies, gold: mirrored)")


def scatter_section():
    cells, labels = [], []
    g = board(384, 400.0)
    photo = inputs.photo("pearl-earring", 384, 400.0)
    for kind in ["poisson", "jitter", "hex", "sunflower"]:
        pts = dd.scatter(kind, spacing=14, like=g, seed=4)
        dots = [circle(x, y, r * 0.55, 12) for x, y, r in pts]
        cells.append(paint(g, (fill_ink(dots, g), INK)))
        labels.append(f"scatter {kind} ({len(pts)})")
    # Stippling: Poisson disk with density from the photo's darkness.
    dens = photo.field("lightness").invert().levels(black=0.3, white=0.95, gamma=0.9)
    pts = dd.scatter(spacing=2.6, density_field=dens, seed=2)
    dots = [circle(x, y, 1.05, 8) for x, y, r in pts]
    cells.append(paint(g, (fill_ink(dots, g), "#141414")))
    labels.append(f"poisson stipple, density from a photo ({len(pts)})")
    # Packing: plain, field-driven, inside a shape.
    pal = ["#2e5e7e", "#e0a33a", "#c8553d", "#6b8f71", "#7fb3c4"]
    c = dd.pack_circles(min_radius=2, max_radius=40, padding=1.5, like=g, seed=3)
    cells.append(polygons(g, [(circle(x, y, r), pal[i % 5]) for i, (x, y, r) in enumerate(c)]))
    labels.append(f"pack_circles ({len(c)})")
    size = dd.ramp("radial", like=g).invert()
    c = dd.pack_circles(min_radius=2, max_radius=26, extent=size, padding=1, like=g, seed=3)
    cells.append(polygons(g, [(circle(x, y, r), pal[int(r) % 5]) for x, y, r in c], outline="#1d2433", width=0.6))
    labels.append("pack_circles, size from a radial field")
    shape = dd.distance(_star(200, 200, 185, 85), signed=True, closed=True, like=g).threshold(0, softness=0.01).invert()
    c = dd.pack_circles(min_radius=1.5, max_radius=22, mask=shape, padding=1, like=g, seed=5)
    cells.append(polygons(g, [(circle(x, y, r), pal[(i * 7) % 5]) for i, (x, y, r) in enumerate(c)]))
    labels.append("pack_circles inside a mask")
    # Voronoi: raw and relaxed, as stained glass; Delaunay low-poly.
    pts = dd.scatter("random", spacing=34, like=g, seed=8)
    raw = dd.voronoi(pts, like=g)
    cells.append(polygons(g, [(c, PALETTE[1 + i % 4]) for i, c in enumerate(raw)], outline="#1d2433", width=2.0))
    labels.append("voronoi (random points)")
    rel = dd.voronoi(dd.scatter(spacing=11, like=g, seed=8), like=g, relax=3)
    pf = photo.numpy()
    items = []
    for c in rel:
        cx, cy = c.mean(0)
        col = pf[min(383, int(cy * 0.96)), min(383, int(cx * 0.96)), :3]
        items.append((c, "#%02x%02x%02x" % tuple(int(v * 255) for v in col)))
    cells.append(polygons(g, items, outline="#1d2433", width=0.6))
    labels.append(f"voronoi relax=3, colored from a photo ({len(rel)})")
    pts = dd.scatter(spacing=16, density_field=photo.field("lightness").slope().normalize().levels(0, 0.4) + 0.08, seed=1)
    corners = [(0, 0), (400, 0), (400, 400), (0, 400)]
    tris = dd.delaunay(np.vstack([pts[:, :2], corners]))
    items = []
    for t in tris:
        cx, cy = t.mean(0)
        col = pf[min(383, int(cy * 0.96)), min(383, int(cx * 0.96)), :3]
        items.append((t, "#%02x%02x%02x" % tuple(int(v * 255) for v in col)))
    cells.append(polygons(g, items))
    labels.append(f"delaunay low-poly ({len(tris)} triangles)")
    return grid(cells, labels, cols=6, cell=300, title="Scatter, packing, Voronoi and Delaunay")


def tiles_section():
    cells, labels = [], []
    g = board(256, 256.0)
    pal = ["#0f2a3a", "#1f6f78", "#f4d58d", "#bf4342"]
    a = dd.noise(scale=64, warp=40, style="ridged", tile=True, like=g, seed=3)
    b = dd.cells(scale=40, measure="crackle", tile=True, like=g, seed=6)
    tile = a.colorize(pal).numpy()
    tile[..., :3] *= b.numpy()[..., None] * 0.8 + 0.2
    for arr, lab in [(tile, "tile=True")]:
        mosaic = np.tile(arr[..., :3], (2, 2, 1))
        cells.append(mosaic)
        layer = dd.Layer.from_numpy(np.ascontiguousarray(arr))
        labels.append(f"{lab}: 2 x 2, seam_error {layer.seam_error():.2f}")
    plain = dd.noise(scale=64, warp=40, style="ridged", like=g, seed=3)
    cells.append(np.tile(plain.colorize(pal).numpy()[..., :3], (2, 2, 1)))
    labels.append(f"without tile: seam_error {plain.seam_error():.2f}")
    fixed = plain.seamless(overlap=0.3)
    cells.append(np.tile(fixed.colorize(pal).numpy()[..., :3], (2, 2, 1)))
    labels.append(f"field_seamless: seam_error {fixed.seam_error():.2f}")
    simp = dd.noise(scale=40, kind="simplex", z=0.4, tile=True, like=g, seed=9)
    cells.append(np.tile(simp.colorize(["#20123a", "#a23b72", "#f18f01", "#fff1d0"]).numpy()[..., :3], (2, 2, 1)))
    labels.append(f"simplex 3D tile=True: seam_error {simp.seam_error():.2f}")
    return grid(cells, labels, cols=4, cell=300, title="Seamless tiles, each shown 2 x 2")


def facts_section():
    cells, labels = [], []
    for name in ["pearl-earring", "blue-marble"]:
        ph = inputs.photo(name, 384, 400.0)
        f = ph.facts(colors=6)
        c = dd.Canvas(400.0, 450.0, density=384 / 400.0, background="#f4f2ee")
        c.image(ph, 0, 0, 400.0, 400.0)
        c.no_stroke()
        x = 0.0
        for d in f["dominant_colors"]:
            w = max(1.0, d["share"] * 400.0)
            c.fill(d["color"])
            c.rect(x, 400.0, w, 50.0)
            x += w
        cells.append(c.numpy()[..., :3])
        labels.append(f"{name}: dominant colors (OKLab)")
    # Ink box and the largest clear rectangle of a drawn layer.
    g = board(384, 400.0)
    layer = dd.Canvas(400.0, 400.0, density=g.density)
    layer.no_stroke()
    layer.fill("#c8553d")
    layer.polygon(_star(150, 230, 110, 50, 5))
    layer.circle(330, 90, 80)
    f = layer.facts()
    view = dd.Canvas(400.0, 400.0, density=g.density, background=PAPER_HEX)
    view.image(layer, 0, 0, 400.0, 400.0)
    view.no_fill()
    x, y, w, h = f["ink_box"]
    view.stroke("#1d2433")
    view.stroke_weight(2.0)
    view.rect(x, y, w, h)
    x, y, w, h = f["clear_rect"]
    view.stroke("#2e5e7e")
    view.stroke_weight(3.0)
    view.rect(x + 3.0, y + 3.0, max(0.0, w - 6.0), max(0.0, h - 6.0))
    cells.append(view.numpy()[..., :3])
    labels.append(f"ink box (dark), clear rect (blue), coverage {f['coverage']:.2f}")
    # Contrast of text-like marks against two backgrounds.
    for bgc, name in [("#f4efe6", "on paper"), ("#7a8a99", "on slate")]:
        back = dd.Canvas(400.0, 400.0, density=g.density, background=bgc)
        ink = dd.Canvas(400.0, 400.0, density=g.density)
        ink.stroke("#1d2433")
        ink.stroke_weight(10.0)
        ink.stroke_cap(ink.ROUND)
        for i in range(5):
            ink.line(60, 120 + 40 * i, 340, 120 + 40 * i)
        r = ink.contrast(behind=back)
        back.image(ink, 0, 0, 400.0, 400.0)
        cells.append(back.numpy()[..., :3])
        labels.append(f"contrast {name}: {r['ratio']:.1f} ({r['passes']})")
    return grid(cells, labels, cols=5, cell=300, title="Measurement: facts and contrast")


def sheet():
    from PIL import Image

    flow_rgb, flow_lab = flow_drawing()
    topo_rgb, topo_lab = topo_drawing()
    border_cells = borders()
    drawings = grid([flow_rgb, topo_rgb], [flow_lab, topo_lab], cols=2, cell=900,
                    title="Drawings from flows and contours")
    border_sheet = grid([c for c, _ in border_cells], [lab for _, lab in border_cells], cols=5, cell=440,
                        title="Stationery borders: motifs along paths, mitered and bisected corners")
    parts = [generators(), math_section(), drawings, border_sheet, symmetry_section(), scatter_section(),
             tiles_section(), facts_section()]
    w = max(p.width for p in parts)
    h = sum(p.height for p in parts)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for p in parts:
        out.paste(p, ((w - p.width) // 2, y))
        y += p.height
    return out
