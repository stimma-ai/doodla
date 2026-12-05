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
    ("pen: broad nib", "pen", {"nib": "broad"}, "natural", lines_with("pen", nib="broad", size=4),
     scribble_with("pen", 12, nib="broad", size=6), KRAFT, None),
    ("pen: brush pen", "pen", {"nib": "brush"}, "script", lines_with("pen", nib="brush", size=4),
     scribble_with("pen", 10, nib="brush", size=7), KRAFT, None),
    ("pen: technical", "pen", {"nib": "fine"}, "natural", hatch_with("fineliner"), stipple_with("fineliner"),
     KRAFT, None),
    ("pen: dry nib (load 0.25)", "pen", {"load": 0.25}, "script", lines_with("pen", load=0.3, size=3),
     scribble_with("pen", 8, load=0.3, size=5), KRAFT, None),
    ("brush: sumi ink", "brush", {}, "script", hatch_with("brush", "hatch", spacing=12),
     scribble_with("brush", 16, size=16), KRAFT, None),
    ("brush: dry brush (load 0.35)", "brush", {"load": 0.35, "speed": 0.8}, "natural",
     lines_with("brush", spacing=16, load=0.35, speed=0.8, size=14),
     scribble_with("brush", 18, load=0.4, speed=0.8, size=20), KRAFT, None),
    ("brush: gouache", "brush", {"paint": "gouache", "color": "#d4552b"}, "natural",
     lines_with("brush", spacing=14, paint="gouache", color="#2f6b8f", size=14),
     scribble_with("brush", 16, paint="gouache", color="#e8c547", size=18), SLATE, "#f0e6d0"),
    ("pencil", "pencil", {}, "natural", hatch_with("pencil"), side_shade("pencil", size=3), KRAFT, None),
    ("charcoal", "charcoal", {}, "natural", hatch_with("charcoal", spacing=7), side_shade("charcoal", size=6),
     KRAFT, None),
    ("pastel", "pastel", {"color": "#c8553d"}, "natural", hatch_with("pastel", color="#3d7a8c"),
     side_shade("pastel", size=6, color="#e8b04a"), SLATE, "#f3efe4"),
    ("crayon", "crayon", {}, "natural", hatch_with("crayon", "hatch", color="#c8402c"),
     scribble_with("crayon", 7, color="#3c8f4a"), KRAFT, None),
    ("marker: bullet", "marker", {}, "natural", hatch_with("marker", "hatch", spacing=8),
     scribble_with("marker", 7, color="#e05a8a"), KRAFT, None),
    ("marker: chisel", "marker", {"tip": "chisel", "color": "#3a9a6a"}, "natural",
     lines_with("marker", spacing=12, tip="chisel", color="#e0902a"),
     scribble_with("marker", 14, tip="chisel", color="#7a5ad0"), KRAFT, None),
    ("highlighter", "highlighter", {}, "natural", lines_with("highlighter", spacing=14, angle=0.0),
     scribble_with("highlighter", 14, color="#7af0a0"), KRAFT, None),
    ("airbrush", "airbrush", {"color": "#3a5fb0", "size": 22}, "natural",
     lines_with("airbrush", spacing=16, color="#c0392b", size=16),
     scribble_with("airbrush", 16, color="#2a2a30", size=18), SLATE, "#f4d36b"),
    ("spray can", "airbrush", {"spray": 1.0, "color": "#d6336c", "size": 26}, "natural",
     lines_with("airbrush", spacing=16, spray=1.0, color="#1d1d24", size=16),
     scribble_with("airbrush", 18, spray=1.0, color="#2a9d8f", size=20), SLATE, "#f4d36b"),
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
    draw(c, "watercolor", [arc(20, 140, 70, 10), np.array([[80, 20], [80, 125]])], size=26, color="#3a7d44",
         seed=3)
    draw(c, "watercolor", arc(160, 280, 70, 10), size=26, color="#3a7d44", seed=4)
    draw(c, "watercolor", np.array([[220, 20], [220, 125]]), size=26, color="#3a7d44", seed=5)
    # A blue wash with red dropped in wet: soft blooms.
    fill(c, "wash", rect(25, 170, 275, 280), color="#3a6fb0", seed=6)
    for i, x in enumerate((70, 150, 230)):
        draw(c, "watercolor", np.array([[x - 6, 220], [x + 6, 230]]), size=36, color="#c0304a", wet=True,
             water=0.9, pigment=1.2, seed=7 + i)
    out.append((c, "merged vs glazed; red dropped into wet blue"))

    d = page("white")
    for i, w in enumerate([0.1, 0.5, 0.95]):
        draw(d, "watercolor", arc(25, 275, 55 + 90 * i, 15), size=40, water=w, color="#6b3fa0", seed=6 + i)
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
        draw(g, "smudge", arc(40, 260, y, 10 * (-1) ** i), size=40, strength=0.75, seed=13 + i)
    out.append((g, "charcoal hatching smudged with a finger"))

    h = page("white")
    fill(h, "hatch", sq, medium="pencil", style="crosshatch", spacing=4, pressure=0.9, seed=14)
    draw(h, "erase", flourish(50, 250, 120, 40, loops=2), size=14, ground="white", seed=15)
    draw(h, "erase", arc(50, 250, 230, 6), size=24, strength=0.5, ground="white", seed=16)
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
    draw(a, "pencil", arc(4, 56, 42, -3), side=1.0, size=1.6, pressure=0.6)
    out.append((a, "close-up: pencil point and side"))
    b = cu()
    draw(b, "charcoal", arc(-5, 65, 30, 6), size=12, pressure=0.6)
    out.append((b, "close-up: charcoal"))
    c = cu()
    draw(c, "brush", arc(-5, 65, 30, 4), size=34, load=0.35, speed=0.85)
    out.append((c, "close-up: dry brush"))
    d = cu()
    fill(d, "wash", blob(40, 40, 32, seed=3), color="#2f6aa3", granulation=0.7)
    out.append((d, "close-up: wash edge and granulation"))
    e = cu()
    draw(e, "pen", flourish(8, 52, 22, 13, loops=2, n=300), profile="script", size=2.2, pool=1.0)
    out.append((e, "close-up: pointed pen, ink pooling"))
    f = cu(KRAFT)
    draw(f, "crayon", [arc(0, 60, 18 + 9 * i, 2) for i in range(4)], color="#c8402c", size=4)
    draw(f, "pastel", arc(0, 60, 52, -2), color="#f3efe4", size=6)
    out.append((f, "close-up: crayon and chalk on kraft"))
    return out


# ---------------------------------------------------------------------------
# A calligraphic border built from curves


def border(w=1500.0, h=640.0, px_w=3000):
    layer = dd.Layer(w, h, density=px_w / w, background="#fbf8f1")
    ink, red, gold = "#1d1b2e", "#9b2f2f", "#c8952a"
    m = 36.0
    # Ruled frame with a technical pen, doubled inside.
    for inset, size in ((m, 2.4), (m + 11, 1.0)):
        r = rect(inset, inset, w - inset, h - inset)
        draw(layer, "pen", np.vstack([r, r[:1]]), nib="fine", size=size, color=ink, profile="even", seed=1)
    # Corner ornaments: a broad-nib spiral and a looping pointed-pen swash running
    # along each edge from the corner.
    for sx, sy in ((1, 1), (-1, 1), (1, -1), (-1, -1)):
        cx = w / 2 - sx * (w / 2 - m - 48)
        cy = h / 2 - sy * (h / 2 - m - 48)
        t = np.linspace(0, 1, 300)
        r = 30 * (1 - t) ** 1.1 + 3
        a = t * 2.7 * np.pi + (0 if sx * sy > 0 else np.pi / 2)
        pts = np.stack([cx + sx * r * np.cos(a), cy + sy * r * np.sin(a)], 1)
        draw(layer, "pen", pts, nib="broad", size=9, color=red, profile="taper_out", seed=7)
        f = flourish(0, 300, 0, 22, loops=3, grow=0)
        f[:, 0] = cx + sx * (40 + f[:, 0])
        f[:, 1] = cy + sy * (f[:, 1] - 4)
        draw(layer, "pen", f, size=4.5, color=ink, profile="script", seed=8)
    # A vine along the long edges between the swashes: broad-nib waves with brush-pen
    # leaves on alternate sides.
    for y in (m + 48, h - m - 48):
        x0, x1 = m + 400, w - m - 400
        t = np.linspace(0, 1, 500)
        k = 5
        xs = x0 + (x1 - x0) * t
        ys = y + 10 * np.sin(2 * np.pi * k * t)
        draw(layer, "pen", np.stack([xs, ys], 1), nib="broad", size=6, color=ink, seed=11, profile="taper")
        for j in range(2 * k):
            u = (j + 0.25) / (2 * k)
            lx = x0 + (x1 - x0) * u
            side = 1 if j % 2 else -1
            ly = y + 10 * np.sin(2 * np.pi * k * u)
            leaf = np.array([[lx, ly], [lx + 9, ly + side * 12], [lx + 22, ly + side * 18]])
            draw(layer, "pen", leaf, nib="brush", size=7, color=red if j % 2 else gold, smooth=1.0,
                 profile="taper", seed=200 + j)
    # The centerpiece: mirrored script flourishes around a watercolor rosette.
    cx, cy = w / 2, h / 2
    for side in (-1, 1):
        f = flourish(0, 420, 0, 46, loops=4)
        f[:, 0] = cx + side * (60 + f[:, 0])
        f[:, 1] = cy - 6 + f[:, 1] * 1.0
        draw(layer, "pen", f, size=5.5, color=ink, profile="script", seed=30 + side)
        g = flourish(0, 260, 0, 26, loops=2)
        g[:, 0] = cx + side * (50 + g[:, 0])
        g[:, 1] = cy + 92 - g[:, 1]
        draw(layer, "pen", g, nib="broad", size=7, color=red, seed=40 + side, profile="taper")
    for k in range(8):
        a = k * np.pi / 4 + np.pi / 8
        p = np.array([[cx, cy], [cx + 44 * np.cos(a), cy + 44 * np.sin(a)]])
        draw(layer, "watercolor", p, size=24, color=red if k % 2 else gold, seed=50 + k, profile="taper_out")
    draw(layer, "brush", blob(cx, cy, 9, seed=3), size=7, color=ink, seed=60, smooth=0.5)
    return layer


def on_stocks():
    """The same marks on sheets from paper(): its tooth and absorbency drive them."""
    out = []
    for stock in ["cold_press", "rough", "hot_press", "kraft", "newsprint", "laid"]:
        layer = page("white")
        sheet = dd.sheets.call("paper", layer, stock=stock, inch=INCH)
        draw(layer, "pencil", arc(20, 280, 40, 8), paper=sheet, softness=0.8, pressure=0.9)
        draw(layer, "pencil", arc(20, 280, 85, 8), paper=sheet, side=1.0, size=4, pressure=0.6)
        draw(layer, "charcoal", arc(20, 280, 135, 8), paper=sheet, size=10)
        draw(layer, "pen", flourish(30, 270, 170, 18, loops=3), paper=sheet, profile="script", size=4)
        draw(layer, "watercolor", arc(20, 280, 255, 8), paper=sheet, size=40, granulation=0.7)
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
    parts.append(grid([b], ["border: ruled frame, broad-nib vine, spirals, script flourishes, watercolor rosette"],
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
ARGS = {op: {"points": _WAVE, "size": _SIZES[op]} for op in _STROKE_OPS}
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
    p.pen(np.vstack([r, r[:1]]), nib="fine", size=2)
    t = np.linspace(0, 1, 400)
    for y in (120, 880):
        p.pen(np.stack([120 + 760 * t, y + 18 * np.sin(t * 2 * np.pi * 8)], 1), nib="broad", size=8)
    p.pen(flourish(200, 800, 500, 120), profile="script", size=5)


PROGRAMS = {"five_hundred_strokes": five_hundred_strokes, "full_wash": full_wash, "border": border_program}
