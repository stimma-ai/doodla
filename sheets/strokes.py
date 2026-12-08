"""Showcase for the strokes family: every medium at several pressures and speeds,
a flourish, a hatched patch and a fill, on white and on toned paper; washes with
glazing, wet edges and granulation; close-ups at high density; a calligraphic
border built from curves."""

import math

import numpy as np
from _common import dd, grid

TITLE = "strokes: ink, dry media and wash"

#: Document units per inch for every cell: a 300-unit cell is 3 inches across.
INCH = 100.0
CELL_DOC = 300.0
PX = 512

# ---------------------------------------------------------------------------
# Paths (document units)


def arc(x0, x1, y, bend=6.0, n=40):
    """A short, slightly bowed stroke."""
    t = np.linspace(0, 1, n)
    return np.stack([x0 + (x1 - x0) * t, y - bend * np.sin(np.pi * t) + 2.0 * t], 1)


def flourish(x0, x1, y, amp, loops=3, n=600, grow=0.0):
    """Loops (a prolate trochoid) that swell and shrink between an entry and an exit
    swash. `grow` > 0 makes the loops grow toward the end instead."""
    t = np.linspace(0, 1, n)
    env = np.sin(np.pi * t) ** 0.7 if grow == 0 else (0.25 + 0.75 * t ** grow)
    a = amp * env
    phi = 2 * np.pi * loops * t
    x = x0 + (x1 - x0) * t - 1.15 * a * np.sin(phi)
    y = y + a * (1 - np.cos(phi)) * 0.9 - amp * np.sin(np.pi * t) * 0.6
    return np.stack([x, y], 1)


def blob(cx, cy, r, n=48, seed=0):
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 2 * np.pi, n, endpoint=False)
    k = 1 + 0.08 * np.sin(3 * t + rng.uniform(0, 6)) + 0.05 * np.sin(5 * t + rng.uniform(0, 6))
    return np.stack([cx + r * k * np.cos(t), cy + r * 0.85 * k * np.sin(t)], 1)


def rect(x0, y0, x1, y1):
    return np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)


def zigzag(shape, spacing, angle=-0.3, seed=1):
    """Back-and-forth fill paths for a shape (scribble)."""
    return dd.hatch_lines(shape, style="scribble", spacing=spacing, angle=angle, jitter=0.6, seed=seed,
                          _inch=INCH)


# ---------------------------------------------------------------------------
# Cells


def page(bg, doc=CELL_DOC, px=PX):
    return dd.Layer(doc, doc, density=px / doc, background=bg)


def draw(layer, op, points, seed=1, **kw):
    dd.sheets.call(op, layer, seed=seed, inch=INCH, points=points, **kw)


def fill(layer, op, shape, seed=1, **kw):
    dd.sheets.call(op, layer, seed=seed, inch=INCH, shape=shape, **kw)


PATCH = rect(22, 200, 135, 285)
BLOB = blob(218, 243, 46, seed=2)

KRAFT = "#c9b28c"
SLATE = "#36404d"


def tinted(kw, col):
    """Options with the color replaced by `col` when one is given (for toned paper)."""
    return {**kw, **({"color": col} if col else {})}


def hatch_with(medium, style="crosshatch", **kw):
    return lambda layer, col: fill(layer, "hatch", PATCH, medium=medium, style=style, **tinted(kw, col))


def lines_with(op, style="hatch", spacing=9.0, angle=-0.785, **kw):
    def go(layer, col):
        paths = dd.hatch_lines(PATCH, style=style, spacing=spacing, angle=angle, seed=4, _inch=INCH)
        draw(layer, op, paths, smooth=0.7 if style == "scribble" else 0.0, **tinted(kw, col))
    return go


def scribble_with(op, spacing, **kw):
    def go(layer, col):
        draw(layer, op, zigzag(BLOB, spacing), smooth=0.8, **tinted(kw, col))
    return go


def stipple_with(medium):
    return lambda layer, col: fill(layer, "hatch", BLOB, medium=medium, style="stipple",
                                   **({"color": col} if col else {}))


def wash_fill(layer, col):
    fill(layer, "wash", BLOB, grade=0.6, **({"color": col} if col else {}))


def side_shade(op, **kw):
    def go(layer, col):
        paths = dd.hatch_lines(BLOB, style="hatch", spacing=11, angle=-0.5, jitter=0.4, seed=6, _inch=INCH)
        draw(layer, op, paths, side=1.0, pressure=0.6, **tinted(kw, col))
    return go


#: (label, op, options, flourish profile, patch fill, shape fill, toned ground,
#:  color on toned ground)
MEDIA = [
    ("pen: pointed nib", "pen", {}, "script", hatch_with("pen"), stipple_with("pen"), KRAFT, None),
    ("pen: broad nib", "pen", {"nib": "broad"}, "natural", lines_with("pen", nib="broad", tip_width=4),
     scribble_with("pen", 12, nib="broad", tip_width=6), KRAFT, None),
    ("pen: brush pen", "pen", {"nib": "brush"}, "script", lines_with("pen", nib="brush", tip_width=4),
     scribble_with("pen", 10, nib="brush", tip_width=7), KRAFT, None),
    ("pen: technical", "pen", {"nib": "fine"}, "natural", hatch_with("fineliner"), stipple_with("fineliner"),
     KRAFT, None),
    ("pen: dry nib (load 0.25)", "pen", {"load": 0.25}, "script", lines_with("pen", load=0.3, tip_width=3),
     scribble_with("pen", 8, load=0.3, tip_width=5), KRAFT, None),
    ("brush: sumi ink", "brush", {}, "script", hatch_with("brush", "hatch", spacing=12),
     scribble_with("brush", 16, tip_width=16), KRAFT, None),
    ("brush: dry brush (load 0.35)", "brush", {"load": 0.35, "speed": 0.8}, "natural",
     lines_with("brush", spacing=16, load=0.35, speed=0.8, tip_width=14),
     scribble_with("brush", 18, load=0.4, speed=0.8, tip_width=20), KRAFT, None),
    ("brush: gouache", "brush", {"paint": "gouache", "color": "#d4552b"}, "natural",
     lines_with("brush", spacing=14, paint="gouache", color="#2f6b8f", tip_width=14),
     scribble_with("brush", 16, paint="gouache", color="#e8c547", tip_width=18), SLATE, "#f0e6d0"),
    ("pencil", "pencil", {}, "natural", hatch_with("pencil"), side_shade("pencil", tip_width=3), KRAFT, None),
    ("charcoal", "charcoal", {}, "natural", hatch_with("charcoal", spacing=7), side_shade("charcoal", tip_width=6),
     KRAFT, None),
    ("pastel", "pastel", {"color": "#c8553d"}, "natural", hatch_with("pastel", color="#3d7a8c"),
     side_shade("pastel", tip_width=6, color="#e8b04a"), SLATE, "#f3efe4"),
    ("crayon", "crayon", {}, "natural", hatch_with("crayon", "hatch", color="#c8402c"),
     scribble_with("crayon", 7, color="#3c8f4a"), KRAFT, None),
    ("marker: bullet", "marker", {}, "natural", hatch_with("marker", "hatch", spacing=8),
     scribble_with("marker", 7, color="#e05a8a"), KRAFT, None),
    ("marker: chisel", "marker", {"tip": "chisel", "color": "#3a9a6a"}, "natural",
     lines_with("marker", spacing=12, tip="chisel", color="#e0902a"),
     scribble_with("marker", 14, tip="chisel", color="#7a5ad0"), KRAFT, None),
    ("highlighter", "highlighter", {}, "natural", lines_with("highlighter", spacing=14, angle=0.0),
     scribble_with("highlighter", 14, color="#7af0a0"), KRAFT, None),
    ("airbrush", "airbrush", {"color": "#3a5fb0", "tip_width": 22}, "natural",
     lines_with("airbrush", spacing=16, color="#c0392b", tip_width=16),
     scribble_with("airbrush", 16, color="#2a2a30", tip_width=18), SLATE, "#f4d36b"),
    ("spray can", "airbrush", {"spray": 1.0, "color": "#d6336c", "tip_width": 26}, "natural",
     lines_with("airbrush", spacing=16, spray=1.0, color="#1d1d24", tip_width=16),
     scribble_with("airbrush", 18, spray=1.0, color="#2a9d8f", tip_width=20), SLATE, "#f4d36b"),
    ("watercolor", "watercolor", {}, "natural", lines_with("watercolor", spacing=16, color="#b5482f"),
     wash_fill, KRAFT, None),
]


def medium_cell(op, opts, profile, patch, shape_fill, bg, toned_color=None):
    layer = page(bg)
    o = dict(opts)
    if toned_color:
        o["color"] = toned_color
    # Pressure (light, medium, heavy) then speed (slow, medium, fast).
    for i, p in enumerate([0.25, 0.55, 0.95]):
        draw(layer, op, arc(18 + 92 * i, 92 + 92 * i, 32), seed=10 + i, **{**o, "pressure": p})
    for i, s in enumerate([0.05, 0.5, 0.95]):
        draw(layer, op, arc(18 + 92 * i, 92 + 92 * i, 72), seed=20 + i, **{**o, "speed": s})
    draw(layer, op, flourish(26, 274, 140, 34), seed=5, **{"pressure": 0.85, **o, "profile": profile})
    patch(layer, toned_color)
    shape_fill(layer, toned_color)
    return layer


def media_section():
    cells, labels = [], []
    for label, op, opts, profile, patch, shape_fill, toned, toned_color in MEDIA:
        cells.append(medium_cell(op, opts, profile, patch, shape_fill, "white"))
        labels.append(label)
        cells.append(medium_cell(op, opts, profile, patch, shape_fill, toned, toned_color))
        labels.append(f"{label}, toned paper")
    return grid(cells, labels, cols=6, cell=PX, title=TITLE,
                notes="each cell: pressure 0.25 / 0.55 / 0.95, then speed slow / medium / fast, a flourish, "
                      "a hatched patch and a fill; 3 x 3 inches")


# ---------------------------------------------------------------------------
# Washes


def wash_cells():
    out = []
    a = page("white")
    fill(a, "wash", rect(20, 20, 140, 280), color="#2f6aa3", seed=1)
    fill(a, "wash", rect(160, 20, 280, 280), color="#2f6aa3", grade=0.95, pigment=0.9, seed=2)
    out.append((a, "flat and graded wash"))

    b = page("white")
    for i, (col, c) in enumerate([("#e8b631", (120, 120)), ("#c23b3b", (180, 120)), ("#2d5fa8", (150, 175))]):
        fill(b, "wash", blob(*c, 62, seed=i), color=col, pigment=0.7, seed=i)
    out.append((b, "glazing: three dry washes"))

    c = page("white")
    # Two crossing strokes in one call merge; drawn apart they glaze where they cross.
    draw(c, "watercolor", [arc(20, 140, 70, 10), np.array([[80, 20], [80, 125]])], tip_width=26, color="#3a7d44",
         seed=3)
    draw(c, "watercolor", arc(160, 280, 70, 10), tip_width=26, color="#3a7d44", seed=4)
    draw(c, "watercolor", np.array([[220, 20], [220, 125]]), tip_width=26, color="#3a7d44", seed=5)
    # A blue wash with red dropped in wet: soft blooms.
    fill(c, "wash", rect(25, 170, 275, 280), color="#3a6fb0", seed=6)
    for i, x in enumerate((70, 150, 230)):
        draw(c, "watercolor", np.array([[x - 6, 220], [x + 6, 230]]), tip_width=36, color="#c0304a", paper_wetness=1,
             water=0.9, pigment=1.2, seed=7 + i)
    out.append((c, "merged vs glazed; red dropped into wet blue"))

    d = page("white")
    for i, w in enumerate([0.1, 0.5, 0.95]):
        draw(d, "watercolor", arc(25, 275, 55 + 90 * i, 15), tip_width=40, water=w, color="#6b3fa0", seed=6 + i)
    out.append((d, "water 0.1 / 0.5 / 0.95"))

    e = page("#f6f1e4")
    fill(e, "wash", blob(150, 150, 120, seed=7), color="#3b4fa8", granulation=1.0, pigment=0.9, tooth=0.9, seed=8)
    out.append((e, "granulation on rough paper"))

    f = page("white")
    for i, edge in enumerate([0.0, 0.5, 1.0]):
        fill(f, "wash", blob(55 + 95 * i, 150, 42, seed=10 + i), color="#c0602a", edge=edge, seed=11 + i)
    out.append((f, "dried edge 0 / 0.5 / 1"))
    g = page("white")
    sq = rect(30, 40, 270, 260)
    fill(g, "hatch", sq, medium="charcoal", style="crosshatch", spacing=9, seed=12)
    for i, y in enumerate(np.linspace(70, 230, 6)):
        draw(g, "smudge", arc(40, 260, y, 10 * (-1) ** i), tip_width=40, strength=0.75, seed=13 + i)
    out.append((g, "charcoal hatching smudged with a finger"))

    h = page("white")
    fill(h, "hatch", sq, medium="pencil", style="crosshatch", spacing=4, pressure=0.9, seed=14)
    draw(h, "erase", flourish(50, 250, 120, 40, loops=2), tip_width=14, ground="white", seed=15)
    draw(h, "erase", arc(50, 250, 230, 6), tip_width=24, strength=0.5, ground="white", seed=16)
    out.append((h, "pencil lifted with an eraser: full and light passes"))
    return out


# ---------------------------------------------------------------------------
# Close-ups: a 0.6-inch square at about 850 pixels per inch


def closeups():
    doc = 60.0

    def cu(bg="white"):
        return dd.Layer(doc, doc, density=PX / doc, background=bg)

    out = []
    a = cu()
    draw(a, "pencil", arc(4, 56, 20, 3), pressure=0.9, softness=0.8)
    draw(a, "pencil", arc(4, 56, 42, -3), side=1.0, tip_width=1.6, pressure=0.6)
    out.append((a, "close-up: pencil point and side"))
    b = cu()
    draw(b, "charcoal", arc(-5, 65, 30, 6), tip_width=12, pressure=0.6)
    out.append((b, "close-up: charcoal"))
    c = cu()
    draw(c, "brush", arc(-5, 65, 30, 4), tip_width=34, load=0.35, speed=0.85)
    out.append((c, "close-up: dry brush"))
    d = cu()
    fill(d, "wash", blob(40, 40, 32, seed=3), color="#2f6aa3", granulation=0.7)
    out.append((d, "close-up: wash edge and granulation"))
    e = cu()
    draw(e, "pen", flourish(8, 52, 22, 13, loops=2, n=300), profile="script", tip_width=2.2, pool=1.0)
    out.append((e, "close-up: pointed pen, ink pooling"))
    f = cu(KRAFT)
    draw(f, "crayon", [arc(0, 60, 18 + 9 * i, 2) for i in range(4)], color="#c8402c", tip_width=4)
    draw(f, "pastel", arc(0, 60, 52, -2), color="#f3efe4", tip_width=6)
    out.append((f, "close-up: crayon and chalk on kraft"))
    return out


# ---------------------------------------------------------------------------
# A calligraphic border built from curves


def _cubic_svg(segs, sx=1.0, sy=1.0, ox=0.0, oy=0.0, reverse=False):
    """Build an SVG path string from cubic Bezier segments [(p0, c1, c2, p3), ...].

    When reflecting vertically (`sy < 0`), pass `reverse=True` so downward sweeps remain
    downward and direction-aware script swells stay mirror-symmetric top to bottom.
    """
    if reverse:
        segs = [(p3, c2, c1, p0) for (p0, c1, c2, p3) in reversed(segs)]

    def pt(p):
        return (ox + sx * p[0], oy + sy * p[1])

    x0, y0 = pt(segs[0][0])
    parts = [f"M {x0:.2f} {y0:.2f}"]
    for _, c1, c2, p3 in segs:
        a, b, c = pt(c1), pt(c2), pt(p3)
        parts.append(f"C {a[0]:.2f} {a[1]:.2f} {b[0]:.2f} {b[1]:.2f} {c[0]:.2f} {c[1]:.2f}")
    return " ".join(parts)


def _notched_frame_svg(w, h, inset, notch_r, anchor):
    """A closed rectangular frame with exact concave circular corner notches centered
    on `(anchor, anchor)` (and its three reflections), so nested rules stay truly parallel."""
    d = inset - anchor
    a0 = math.asin(min(max(d / notch_r, 0.0), 0.999))
    a1 = math.pi / 2 - a0
    n_arc = 18

    def arc_pts(cx, cy, t_start, t_end):
        ts = np.linspace(t_start, t_end, n_arc)
        return [(cx + notch_r * math.cos(t), cy + notch_r * math.sin(t)) for t in ts]

    pts = []
    # Top-right concave corner: (w - anchor - off, inset) -> (w - inset, anchor + off)
    pts.extend(arc_pts(w - anchor, anchor, math.pi - a0, math.pi / 2 + a0))
    # Bottom-right concave corner: (w - inset, h - anchor - off) -> (w - anchor - off, h - inset)
    pts.extend(arc_pts(w - anchor, h - anchor, 1.5 * math.pi - a0, math.pi + a0))
    # Bottom-left concave corner: (anchor + off, h - inset) -> (inset, h - anchor - off)
    pts.extend(arc_pts(anchor, h - anchor, -a0, -math.pi / 2 + a0))
    # Top-left concave corner: (inset, anchor + off) -> (anchor + off, inset)
    pts.extend(arc_pts(anchor, anchor, math.pi / 2 - a0, a0))

    parts = [f"M {pts[0][0]:.2f} {pts[0][1]:.2f}"]
    for x, y in pts[1:]:
        parts.append(f"L {x:.2f} {y:.2f}")
    parts.append("Z")
    return " ".join(parts)


def border(w=1500.0, h=640.0, px_w=3000):
    layer = dd.Layer(w, h, density=px_w / w, background="#fbf8f1")
    ink, red, gold = "#1a192a", "#8e282a", "#b8872b"
    m = 32.0
    cx, cy = w / 2, h / 2

    # 1. Parallel concave-notched double frame with a delicate inner gold hairline.
    for inset, nr, size, col in (
        (m, 34.0, 2.3, ink),
        (m + 9.5, 43.5, 1.0, ink),
        (m + 15.5, 49.5, 0.85, gold),
    ):
        svg = _notched_frame_svg(w, h, inset, nr, m)
        draw(layer, "pen", svg, nib="fine", tip_width=size, color=col, profile="even", seed=1)

    # Corner medallions tucked cleanly inside each concave notch pocket.
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        px_c = cx - sx * (cx - m - 12.5)
        py_c = cy - sy * (cy - m - 12.5)
        dia = (f"M {px_c:.1f} {py_c - 6.0:.1f} L {px_c + 6.0:.1f} {py_c:.1f} "
               f"L {px_c:.1f} {py_c + 6.0:.1f} L {px_c - 6.0:.1f} {py_c:.1f} Z")
        draw(layer, "pen", dia, nib="broad", angle=0.78, tip_width=3.2, color=red, profile="even", seed=3)
        # Fine gold corner accent arc echoing the concave notch inside the frame.
        nx = cx - sx * (cx - m)
        ny = cy - sy * (cy - m)
        ts = np.linspace(0.32, math.pi / 2 - 0.32, 24)
        arc_in = np.stack([nx + sx * 60.0 * np.cos(ts), ny + sy * 60.0 * np.sin(ts)], 1)
        draw(layer, "pen", arc_in, nib="fine", tip_width=1.1, color=gold, profile="taper", seed=4)

    # 2. Symmetrical corner scrolls (Spencerian pointed-pen thick-and-thin swells).
    # Horizontal rail scroll: sweeps gracefully from near the corner notch into an airy
    # oval loop and a poised S-wave along the top/bottom rail, clear of the inner rule.
    h_scroll = [
        ((0, 34), (24, 6), (78, -6), (128, 10)),
        ((128, 10), (178, 26), (154, 60), (108, 54)),
        ((108, 54), (66, 48), (76, 12), (144, 8)),
        ((144, 8), (220, 4), (272, 36), (348, 22)),
        ((348, 22), (386, 15), (404, 2), (388, -5)),
    ]
    # Delicate gold counter-scroll intertwining the primary corner scroll.
    h_accent = [
        ((16, 46), (48, 62), (96, 46), (78, 24)),
        ((78, 24), (62, 6), (118, -2), (174, 18)),
        ((174, 18), (224, 36), (262, 22), (288, 6)),
    ]
    # Vertical side scroll sweeping cleanly down/up toward the mid-side finial without colliding.
    v_scroll = [
        ((34, 0), (8, 22), (-2, 64), (14, 100)),
        ((14, 100), (30, 136), (52, 118), (44, 86)),
        ((44, 86), (36, 56), (12, 70), (10, 116)),
        ((10, 116), (8, 152), (24, 178), (12, 198)),
    ]

    for idx, (sx, sy) in enumerate(((1, 1), (-1, 1), (1, -1), (-1, -1))):
        ox = cx - sx * (cx - m - 72.0)
        oy = cy - sy * (cy - m - 42.0)
        rev = sy < 0
        draw(layer, "pen", _cubic_svg(h_scroll, sx, sy, ox, oy, reverse=rev),
             tip_width=5.8, flex=0.92, color=ink, profile="script", seed=10 + idx)
        draw(layer, "pen", _cubic_svg(h_accent, sx, sy, ox, oy, reverse=rev),
             tip_width=2.8, flex=0.88, color=gold, profile="script", seed=20 + idx)

        vox = cx - sx * (cx - m - 42.0)
        voy = cy - sy * (cy - m - 72.0)
        draw(layer, "pen", _cubic_svg(v_scroll, sx, sy, vox, voy, reverse=rev),
             tip_width=4.6, flex=0.90, color=ink, profile="script", seed=30 + idx)

    # 3. Top & bottom centered calligraphic crests bridging the left and right corner scrolls.
    crest_wing = [
        ((8, 16), (30, -6), (78, -12), (124, 6)),
        ((124, 6), (166, 22), (196, 24), (222, 8)),
        ((222, 8), (240, -3), (226, -16), (206, -8)),
    ]
    crest_under = [
        ((14, 18), (50, 34), (106, 30), (146, 14)),
    ]
    for sy_idx, sy in enumerate((1, -1)):
        oy = cy - sy * (cy - m - 48.0)
        rev = sy < 0
        for sx in (1, -1):
            draw(layer, "pen", _cubic_svg(crest_wing, sx, sy, cx, oy, reverse=rev),
                 tip_width=5.2, flex=0.90, color=ink, profile="script", seed=50 + sy_idx)
            draw(layer, "pen", _cubic_svg(crest_under, sx, sy, cx, oy, reverse=rev),
                 tip_width=3.0, flex=0.85, color=gold, profile="script", seed=60 + sy_idx)
        # Centered broad-nib carmine lozenge finial with tiny gold heart.
        ky = oy + sy * 14.0
        fin = np.array([[cx, ky - 9], [cx + 11, ky], [cx, ky + 9], [cx - 11, ky], [cx, ky - 9]])
        draw(layer, "pen", fin, nib="broad", angle=0.78, tip_width=3.8, color=red, profile="even", seed=70 + sy_idx)

    # 4. Left & right mid-side finials with poised breathing room between vertical scrolls.
    side_brace = [
        ((0, -28), (12, -14), (16, -6), (6, 0)),
        ((6, 0), (16, 6), (12, 14), (0, 28)),
    ]
    for sx in (1, -1):
        mx = cx - sx * (cx - m - 54.0)
        dia = np.array([[mx, cy - 10], [mx + 7.5, cy], [mx, cy + 10], [mx - 7.5, cy], [mx, cy - 10]])
        draw(layer, "pen", dia, nib="broad", angle=0.78, tip_width=3.4, color=red, profile="even", seed=75)
        draw(layer, "pen", _cubic_svg(side_brace, sx, 1.0, mx + sx * 12.0, cy),
             tip_width=3.2, flex=0.86, color=gold, profile="script", seed=76)

    # 5. Poised centerpiece cartouche: luminous oval gold wash behind an engraved
    # copperplate quatrefoil emblem and sweeping mirrored Spencerian wings.
    t_oval = np.linspace(0, 2 * math.pi, 48, endpoint=False)
    oval_wash = np.stack([cx + 46.0 * np.cos(t_oval), cy + 32.0 * np.sin(t_oval)], 1)
    fill(layer, "wash", oval_wash, color=gold, water=0.72, pigment=0.30, edge=0.45, seed=80)

    # Sweeping mirrored main Spencerian wings emerging cleanly from the oval clasp.
    wing_main = [
        ((36, -6), (78, -60), (172, -80), (246, -34)),
        ((246, -34), (316, 10), (288, 78), (210, 68)),
        ((210, 68), (142, 59), (148, -14), (240, -18)),
        ((240, -18), (328, -22), (384, 32), (450, 12)),
        ((450, 12), (482, 2), (488, -18), (468, -24)),
    ]
    wing_lower = [
        ((36, 8), (94, 66), (186, 88), (270, 48)),
        ((270, 48), (338, 16), (378, -12), (418, -2)),
    ]
    wing_gold = [
        ((42, -16), (108, -90), (236, -98), (318, -42)),
        ((318, -42), (358, -15), (346, 18), (318, 10)),
    ]
    # Graceful broad-nib carmine acanthus leaves bracketing the central oval.
    leaf_up = [((34, -8), (52, -26), (76, -34), (94, -22))]
    leaf_dn = [((34, 8), (52, 26), (76, 34), (94, 22))]
    for sx in (1, -1):
        draw(layer, "pen", _cubic_svg(wing_main, sx, 1.0, cx, cy, reverse=False),
             tip_width=6.8, flex=0.93, color=ink, profile="script", seed=90 + sx)
        draw(layer, "pen", _cubic_svg(wing_lower, sx, 1.0, cx, cy, reverse=False),
             tip_width=4.6, flex=0.90, color=ink, profile="script", seed=95 + sx)
        draw(layer, "pen", _cubic_svg(wing_gold, sx, 1.0, cx, cy, reverse=False),
             tip_width=3.2, flex=0.88, color=gold, profile="script", seed=100 + sx)
        draw(layer, "pen", _cubic_svg(leaf_up, sx, 1.0, cx, cy),
             nib="broad", angle=0.52 if sx > 0 else -0.52, tip_width=6.0, color=red, profile="taper", seed=110 + sx)
        draw(layer, "pen", _cubic_svg(leaf_dn, sx, 1.0, cx, cy),
             nib="broad", angle=-0.52 if sx > 0 else 0.52, tip_width=6.0, color=red, profile="taper", seed=112 + sx)

    # Central engraved double-oval cartouche frame + delicate quatrefoil fleuron inside.
    # Draw the outer oval as two mirrored top-to-bottom halves so its swells are perfectly symmetric.
    ts_half = np.linspace(-math.pi / 2, math.pi / 2, 48)
    for sx in (1, -1):
        ov_h = np.stack([cx + sx * 38.0 * np.cos(ts_half), cy + 26.0 * np.sin(ts_half)], 1)
        draw(layer, "pen", ov_h, tip_width=3.8, flex=0.85, color=ink, profile="script", seed=120 + sx)
    ts_in = np.linspace(0, 2 * math.pi, 96)
    ov_in = np.stack([cx + 31.0 * np.cos(ts_in), cy + 20.0 * np.sin(ts_in)], 1)
    draw(layer, "pen", ov_in, tip_width=1.4, color=gold, profile="even", seed=122)

    # Interlaced 4-petal carmine & ink fleuron inside the central oval.
    petal = [((0, 0), (10, -14), (22, -6), (22, 0)), ((22, 0), (22, 6), (10, 14), (0, 0))]
    for sx in (1, -1):
        draw(layer, "pen", _cubic_svg(petal, sx, 1.0, cx, cy),
             tip_width=3.2, flex=0.88, color=red, profile="script", seed=124 + sx)
    petal_v = [((0, 0), (-9, -7), (-5, -16), (0, -16)), ((0, -16), (5, -16), (9, -7), (0, 0))]
    for sy in (1, -1):
        draw(layer, "pen", _cubic_svg(petal_v, 1.0, sy, cx, cy, reverse=sy < 0),
             tip_width=3.0, flex=0.88, color=ink, profile="script", seed=128 + sy)
    # Crisp tiny central gold diamond.
    jd = np.array([[cx, cy - 4.5], [cx + 4.5, cy], [cx, cy + 4.5], [cx - 4.5, cy], [cx, cy - 4.5]])
    draw(layer, "pen", jd, nib="broad", angle=0.78, tip_width=2.4, color=gold, profile="even", seed=130)

    # Delicate symmetrical hairline brackets crowning above and below the cartouche.
    crown = [
        ((0, -64), (34, -92), (96, -92), (144, -70)),
        ((144, -70), (174, -56), (198, -64), (192, -76)),
    ]
    for sy in (1, -1):
        rev = sy < 0
        for sx in (1, -1):
            draw(layer, "pen", _cubic_svg(crown, sx, sy, cx, cy, reverse=rev),
                 tip_width=4.0, flex=0.90, color=ink, profile="script", seed=140 + sy)
        ay = cy - sy * 92.0
        ad = np.array([[cx, ay - 6.5], [cx + 6.5, ay], [cx, ay + 6.5], [cx - 6.5, ay], [cx, ay - 6.5]])
        draw(layer, "pen", ad, nib="broad", angle=0.78, tip_width=3.2, color=red, profile="even", seed=145)

    return layer


def on_stocks():
    """The same marks on sheets from paper(): its tooth and absorbency drive them."""
    out = []
    for stock in ["cold_press", "rough", "hot_press", "kraft", "newsprint", "laid"]:
        layer = page("white")
        sheet = dd.sheets.call("paper", layer, stock=stock, inch=INCH)
        draw(layer, "pencil", arc(20, 280, 40, 8), paper=sheet, softness=0.8, pressure=0.9)
        draw(layer, "pencil", arc(20, 280, 85, 8), paper=sheet, side=1.0, tip_width=4, pressure=0.6)
        draw(layer, "charcoal", arc(20, 280, 135, 8), paper=sheet, tip_width=10)
        draw(layer, "pen", flourish(30, 270, 170, 18, loops=3), paper=sheet, profile="script", tip_width=4)
        draw(layer, "watercolor", arc(20, 280, 255, 8), paper=sheet, tip_width=40, granulation=0.7)
        out.append((layer, f"paper(stock='{stock}')"))
    return out


def sheet():
    from PIL import Image

    parts = [media_section()]
    washes = wash_cells()
    parts.append(grid([c for c, _ in washes], [lab for _, lab in washes], cols=6, cell=PX,
                      title="washes: flat, graded, glazing, wet-in-wet, water, granulation, edges; smudge and erase"))
    stocks = on_stocks()
    parts.append(grid([c for c, _ in stocks], [lab for _, lab in stocks], cols=6, cell=PX,
                      title="on paper() stocks: pencil point and side, charcoal, pointed pen, watercolor"))
    cu = closeups()
    parts.append(grid([c for c, _ in cu], [lab for _, lab in cu], cols=6, cell=PX,
                      title="close-ups at about 850 pixels per inch"))
    b = border()
    parts.append(grid([b], ["border: concave-notched frame, symmetrical pointed-pen scrolls, broad-nib crests, watercolor medallion"],
                      cols=1, cell=(b.size[0], b.size[1]), title="a calligraphic border built from curves"))
    width = max(p.width for p in parts)
    out = Image.new("RGB", (width, sum(p.height for p in parts)), (244, 242, 238))
    y = 0
    for p in parts:
        out.paste(p, (0, y))
        y += p.height
    return out


# ---------------------------------------------------------------------------
# Sweeps and benchmarks


def _long_wave(length=2000.0, doc=1000.0, n=400):
    """A wave across the standard 1000-unit input whose length is about `length`."""
    x = np.linspace(80, doc - 80, n)
    span = doc - 160
    # Choose an amplitude so the arc length is close to `length`.
    for amp in np.linspace(10, 400, 400):
        y = doc / 2 + amp * np.sin((x - 80) / span * 2 * np.pi * 3)
        if np.hypot(np.diff(x), np.diff(y)).sum() >= length:
            break
    return np.stack([x, y], 1).astype(np.float32)


_WAVE = _long_wave()
_SQUARE = rect(150, 150, 850, 850)
_CANVAS = rect(0, 0, 1000, 1000)

_STROKE_OPS = ["pen", "brush", "pencil", "charcoal", "pastel", "crayon", "marker", "highlighter", "airbrush",
               "watercolor", "smudge", "erase"]

#: Standard arguments: a 2000-unit stroke for every stroke op, a full-canvas wash,
#: a hatched square.
_SIZES = {"pen": 12, "brush": 40, "pencil": 8, "charcoal": 25, "pastel": 25, "crayon": 18, "marker": 15,
          "highlighter": 30, "airbrush": 50, "watercolor": 40, "smudge": 40, "erase": 30}
ARGS = {op: {"points": _WAVE, "tip_width": _SIZES[op]} for op in _STROKE_OPS}
ARGS.update({
    "wash": {"shape": _CANVAS},
    "hatch": {"shape": _SQUARE},
    "hatch_lines": {"shape": _SQUARE},
})
INPUTS = {op: "gradients" for op in ARGS}

#: Targets at 1024 x 1024: a 2000-unit stroke under 20 ms, a full-canvas wash under
#: 300 ms.
TARGETS = {op: 20.0 for op in _STROKE_OPS}
TARGETS.update({"wash": 300.0, "hatch": 500.0, "hatch_lines": 20.0})


@dd.program(size=(1000, 1000))
def five_hundred_strokes(p, seed: int = 1):
    """500 pencil, pen and marker strokes, about 120 units each, across the page."""
    rng = np.random.default_rng(seed)
    ops = ["pencil", "pen", "marker", "crayon"]
    for i in range(500):
        x, y = rng.uniform(60, 940, 2)
        a = rng.uniform(0, 2 * np.pi)
        t = np.linspace(0, 1, 12)[:, None]
        bend = rng.uniform(-15, 15)
        pts = np.hstack([x + 120 * t * np.cos(a) - bend * np.sin(np.pi * t) * np.sin(a),
                         y + 120 * t * np.sin(a) + bend * np.sin(np.pi * t) * np.cos(a)])
        getattr(p, ops[i % 4])(pts, seed=i)


@dd.program(size=(1000, 1000))
def full_wash(p, seed: int = 1):
    """One flat watercolor wash over the whole canvas."""
    p.wash(_CANVAS, color="#2f6aa3")


@dd.program(size=(1000, 1000))
def border_program(p, seed: int = 1):
    """A small calligraphic frame: ruled lines, broad-nib waves and script loops."""
    r = rect(60, 60, 940, 940)
    p.pen(np.vstack([r, r[:1]]), nib="fine", tip_width=2)
    t = np.linspace(0, 1, 400)
    for y in (120, 880):
        p.pen(np.stack([120 + 760 * t, y + 18 * np.sin(t * 2 * np.pi * 8)], 1), nib="broad", tip_width=8)
    p.pen(flourish(200, 800, 500, 120), profile="script", tip_width=5)


PROGRAMS = {"five_hundred_strokes": five_hundred_strokes, "full_wash": full_wash, "border": border_program}
