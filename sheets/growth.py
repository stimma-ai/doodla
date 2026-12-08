"""Showcase for the growth family: the reaction-diffusion patterns as swatches, a
pattern that changes across the canvas, stripes that follow a flow, coral grown
out of text, a vine border with leaves and blossoms, trees, roots, leaf veins,
rivers, lightning, frost on glass, craquelure on a painting, mud, glaze and
shattered glass, aggregation, L-system plants, differential growth, and growth
sequences over time."""

import math

import numpy as np
from _common import dd, grid, inputs

TITLE = "growth: reaction-diffusion, branching, cracks, differential growth and fractals"

#: Every cell is a 500-unit square (5 inches) rendered at PX pixels.
DOC = 500.0
PX = 512
INCH = 100.0

# ---------------------------------------------------------------------------
# Benchmarks and sweeps

_TREE_LINES = None


def _tree_lines():
    global _TREE_LINES
    if _TREE_LINES is None:
        _TREE_LINES = dd.tree(extent=(1000, 1000), seed=3)
    return _TREE_LINES


ARGS = {
    "draw_branches": {"lines": _tree_lines(), "leaves": 0.8, "blossoms": 0.1},
    # The design target: a branching structure of 20,000 segments.
    "aggregate": {"start": None, "particles": 20000},
    "colonize": {"start": (500, 990), "spacing": 6.0},
    "tree": {"base": None, "branches": 3.0, "twigs": 1.0},
    "roots": {"base": None, "branches": 4.0},
    "veins": {"base": None, "density": 4.0},
    "rivers": {"mouths": None, "density": 4.0},
    "frost": {"feathery": 1.0, "specks": 1.5},
    "cracks": {"style": "paint"},
    "lightning": {"start": None, "branches": 2.0},
    "vine": {"path": None, "spacing": 12.0},
    "wreath": {"center": None, "radius": 380.0, "spacing": 14.0},
    "garland": {"start": None, "end": None, "spacing": 14.0},
    "differential_growth": {"shape": None},
    "lsystem": {"plant": "fern", "iterations": 7},
    "leaf_outline": {"base": (500, 900), "tip": (500, 100)},
    "fern": {"kind": "spleenwort", "depth": 3},
    "apollonian": {"arrangement": "classic", "style": "jewel", "depth": 7},
    "fractal_curve": {"kind": "dragon", "depth": 12},
    "dendrite": {"seed_shape": "point", "particles": 8000, "symmetry": 6},
    "fractal_field": {"pattern": "julia_spiral", "mode": "filigree", "iterations": 160},
}
INPUTS = {"draw_branches": "paper", "fern": "paper", "apollonian": "paper", "dendrite": "paper"}
TARGETS = {
    "reaction_diffusion": 500.0,
    "leaf_outline": 5.0,
    "tree": 300.0,
    "roots": 300.0,
    "veins": 300.0,
    "rivers": 300.0,
    "colonize": 300.0,
    "vine": 300.0,
    "wreath": 300.0,
    "garland": 300.0,
    "lightning": 300.0,
    "frost": 300.0,
    "cracks": 300.0,
    "aggregate": 300.0,
    "lsystem": 300.0,
    "differential_growth": 300.0,
    "draw_branches": 500.0,
    "fern": 500.0,
    "apollonian": 500.0,
    "fractal_curve": 150.0,
    "dendrite": 500.0,
    "fractal_field": 150.0,
}

# ---------------------------------------------------------------------------
# Helpers


def page(bg="#f3eee3", stock=None, **paper):
    """A 5-inch canvas, on real paper when a stock is given."""
    c = dd.Canvas(DOC, DOC, density=PX / DOC, background=bg)
    if stock:
        dd.sheets.call("paper", c, stock=stock, tone=bg, seed=3, inch=INCH, **paper)
    return c


def swatch(field, colors):
    return dd.colorize(field, colors)


def board():
    return dd.Layer(DOC, DOC, density=PX / DOC)


# ---------------------------------------------------------------------------
# Reaction-diffusion

RD_SWATCHES = [
    ("spots", ["#f4ead7", "#c0442b"], {}),
    ("stripes", ["#1d2a3a", "#e8d9b5"], {"angle": 0.25}),
    ("maze", ["#f1efe8", "#22313f"], {}),
    ("coral", ["#0f3b47", "#ef8a6b"], {}),
    ("cells", ["#fbf4e6", "#3d7a5a"], {"progress": 0.55}),
    ("fingerprint", ["#f6f1e9", "#2a2a2e"], {}),
    ("worms", ["#2b1c33", "#f2c14e"], {}),
    ("holes", ["#e9e2d0", "#6b4226"], {}),
]


def rd_cells():
    out = []
    for name, colors, kw in RD_SWATCHES:
        f = dd.reaction_diffusion(pattern=name, scale=18, like=board(), seed=4, **kw)
        out.append((f"reaction_diffusion: {name}", swatch(f, colors)))
    return out


def rd_varying():
    out = []
    b = board()
    # Spots that open into a maze from left to right.
    mix = dd.ramp(kind="linear", like=b).smoothstep(0.25, 0.75)
    f = dd.reaction_diffusion(pattern="spots", pattern2="maze", mix=mix, scale=16, like=b, seed=2)
    out.append(("spots into maze across the canvas", swatch(f, ["#f5efe2", "#20384f"])))
    # Scale growing from the center outward.
    scale = dd.ramp(kind="radial", like=b) * 22 + 8
    f = dd.reaction_diffusion(pattern="maze", scale=scale, like=b, seed=3)
    out.append(("maze, scale varying by a Field", swatch(f, ["#fbf3e4", "#9c3d2e"])))
    # Stripes following a swirling flow.
    flow = dd.curl_flow(scale=260, like=b, seed=5)
    f = dd.reaction_diffusion(pattern="stripes", flow=flow, scale=15, like=b, seed=1)
    out.append(("stripes following a curl flow", swatch(f, ["#16241f", "#d9c27a"])))
    # A pattern kept inside a shape, holes in a heart.
    t = np.linspace(0, 2 * np.pi, 200)
    heart = np.stack([250 + 190 * np.sin(t) ** 3,
                      260 - (150 * np.cos(t) - 60 * np.cos(2 * t) - 25 * np.cos(3 * t) - 10 * np.cos(4 * t))], 1)
    f = dd.reaction_diffusion(pattern="spots", scale=13, inside=dd.distance(heart, like=b, signed=True, closed=True)
                              .threshold(0.0).invert(), like=b, seed=6)
    layer = swatch(f, ["#fbeee9", "#c2264e"])
    out.append(("spots inside a shape", layer))
    return out


def coral_text(t=1.0):
    """Coral grown inside the letters from their cores outward."""
    b = board()
    style = dict(x=250, y=330, size=185, align="center", font="Playfair Display", weight=900, like=b)
    dist = dd.text_field("grow", kind="distance", **style)
    core = (dist * -1 - 5).clamp(0, 1)
    shape = (dist * -1 + 5).clamp(0, 1)
    f = dd.reaction_diffusion(pattern="coral", scale=8, grow_from=core, inside=shape, progress=t, seed=3, like=b)
    return swatch(f, ["#0d3540", "#ff8a6e"])


# ---------------------------------------------------------------------------
# Branching


def tree_cell(autumn=False):
    layer = page("#f1ead8", stock="cold_press", tooth=0.6)
    lines = dd.tree(like=layer, seed=11 if autumn else 3, branches=1.4, twigs=0.8)
    if autumn:
        layer.draw_branches(lines, color="#3b2a1e", leaves=0.75, leaf_color="#c8662a", variety=0.8, seed=2)
    else:
        layer.draw_branches(lines, color="#2f2218", leaves=0.85, leaf_color="#5b8a3c", blossoms=0.12,
                            blossom_color="#f4c6d2", seed=3)
    return layer


def vine_border():
    layer = page("#f6f0e2", stock="cotton_rag")
    lines = dd.vine(like=layer, seed=7, spacing=20, tendrils=0.3, shoots=0.2)
    layer.draw_branches(lines, color="#4a3b23", leaves=0.9, leaf_color="#5f8f43", leaf_shape="pointed",
                        blossoms=0.18, blossom_color="#e9a0b3", seed=7)
    layer.fill("#3d3324")
    layer.no_stroke()
    layer.text_font("Great Vibes")
    layer.text_size(58)
    layer.text_align("center", "center")
    layer.text("Ada & Lin", 250, 240)
    layer.text_font("EB Garamond")
    layer.text_size(17)
    layer.text("the ninth of June", 250, 300)
    return layer


def heart_vine():
    layer = page("#f7efe9", stock="cotton_rag")
    t = np.linspace(0, 2 * np.pi, 160, endpoint=False)
    heart = np.stack([250 + 175 * np.sin(t) ** 3,
                      235 - (140 * np.cos(t) - 55 * np.cos(2 * t) - 22 * np.cos(3 * t) - 9 * np.cos(4 * t))], 1)
    lines = dd.vine(path=heart, closed=True, like=layer, spacing=18, seed=4, tendrils=0.35)
    layer.draw_branches(lines, color="#5a3d2b", leaves=0.8, leaf_shape="heart", leaf_color="#4f8a55",
                        blossoms=0.25, blossom_color="#d9587a", seed=4)
    return layer


def rd_off_axis():
    b = board()
    f = dd.reaction_diffusion(pattern="stripes", scale=18, angle=math.pi / 5, anisotropy=0.95, like=b, seed=4)
    return swatch(f, ["#1d2a3a", "#e8d9b5"])


def wreath_olive():
    layer = page("#f6f0e2", stock="cotton_rag")
    lines = dd.wreath(like=layer, seed=5, spacing=17, tendrils=0.25, shoots=0.18)
    layer.draw_branches(lines, color="#4a3b23", leaves=0.92, leaf_shape="olive", leaf_color="#6b8352",
                        blossoms=0.24, blossom_shape="berry", blossom_color="#7e2c3e", seed=5)
    return layer


def wreath_title():
    """A wreath around a title, in one call: around= takes the text's own field."""
    layer = page("#f4efe4", stock="cotton_rag")
    title = dd.text_field("Juniper", x=250, y=270, font_size=92, align="center", font="Great Vibes", like=layer)
    layer.draw_branches(dd.wreath(around=title, like=layer, seed=4), color="#4a3b23", leaves=0.9,
                        leaf_shape="eucalyptus", leaf_color="#6f8f7a", blossoms=0.12, blossom_shape="berry",
                        blossom_color="#8a2f45", seed=4)
    layer.fill("#3d3324")
    layer.no_stroke()
    layer.text_font("Great Vibes")
    layer.text_size(92)
    layer.text_align("center", "baseline")
    layer.text("Juniper", 250, 270)
    return layer


def wreath_eucalyptus():
    layer = page("#f5f1e8", stock="cold_press", tooth=0.4)
    lines = dd.wreath(like=layer, seed=9, spacing=18, tendrils=0.18, shoots=0.22)
    layer.draw_branches(lines, color="#495343", leaves=0.92, leaf_shape="eucalyptus", leaf_color="#5f867b",
                        blossoms=0.22, blossom_shape="rose", blossom_color="#d97b8a", seed=9)
    return layer


def garland_ivy():
    layer = page("#f6f0e2", stock="cotton_rag")
    lines = dd.garland(like=layer, seed=6, spacing=17, tendrils=0.35, shoots=0.2)
    layer.draw_branches(lines, color="#443823", leaves=0.9, leaf_shape="ivy", leaf_color="#3e723d",
                        blossoms=0.24, blossom_shape="daisy", blossom_color="#f7f2e3", seed=6)
    return layer


def garland_fern():
    layer = page("#f2efe4", stock="hot_press")
    lines = dd.garland(like=layer, start=(35, 190), end=(465, 190), sag=110, seed=11, spacing=18,
                       tendrils=0.2, shoots=0.15)
    layer.draw_branches(lines, color="#3b4d2b", leaves=0.9, leaf_shape="fern", leaf_color="#497d3c",
                        blossoms=0.18, blossom_shape="wild", blossom_color="#e89bb0", seed=11)
    return layer


def roots_cell():
    layer = page("#3b2a20")
    layer.draw_branches(dd.roots(like=layer, base=(250, 20), seed=5, branches=1.6), color="#e7d3b0")
    return layer


def veins_cell():
    layer = page("#e9efe0")
    base, tip = (250, 478), (250, 26)
    layer.fill("#86b764")
    layer.no_stroke()
    layer.polygon(dd.leaf_outline(base, tip, width=300))
    layer.draw_branches(dd.veins(like=layer, base=base, tip=tip, width=300, density=1.8, seed=2),
                        color="#e9f4d8", thickness=0.9)
    return layer


def rivers_cell():
    layer = page("#efe6cf", stock="laid")
    lines = dd.rivers(like=layer, mouths=[(40, 470), (470, 330)], seed=8, density=1.6, meander=0.7)
    layer.draw_branches(lines, color="#3d6f99")
    return layer


def lightning_cell():
    layer = dd.Layer(DOC, DOC, density=PX / DOC, background="#0b0e1d")
    for s, (a, b) in enumerate([((230, 0), (300, 500)), ((420, 0), (470, 260))]):
        layer.draw_branches(dd.lightning(start=a, end=b, like=layer, seed=9 + s, branches=1.1 - 0.4 * s),
                            color="#eef2ff", fade=0.82)
    layer.glow(strength=0.75, radius=14)
    return layer


def frost_cell():
    layer = dd.Layer(DOC, DOC, density=PX / DOC, background="#1c3550")
    layer.draw_branches(dd.frost(like=layer, seed=5, feathery=0.9, specks=1.1), color="#eef6fcdd", fade=0.45)
    layer.glow(strength=0.25, radius=5)
    return layer


def frost_corners_cell():
    layer = dd.Layer(DOC, DOC, density=PX / DOC, background="#22384f")
    layer.draw_branches(dd.frost(corners=True, like=layer, seed=2, feathery=0.9), color="#eef6fcdd", fade=0.45)
    layer.glow(strength=0.25, radius=5)
    return layer


def craquelure_cell():
    layer = inputs.photo("pearl-earring", PX, DOC)
    lines = dd.cracks(style="paint", like=layer, seed=3)
    layer.draw_branches(lines, color="#20150cbb")
    return layer


def cracks_cell(style, bg, ink, **kw):
    layer = page(bg)
    layer.draw_branches(dd.cracks(style=style, like=layer, seed=5, **kw), color=ink)
    return layer


def dla_cell():
    layer = dd.Layer(DOC, DOC, density=PX / DOC, background="#101820")
    layer.draw_branches(dd.aggregate(like=layer, particles=9000, seed=2), color="#bfe3f0")
    return layer


def coral_dla_cell():
    layer = page("#e7eef0")
    layer.draw_branches(dd.aggregate(like=layer, edge="bottom", particles=11000, drift=0.35, seed=4),
                        color="#cf5a43")
    return layer


def fern_herb_cell():
    layer = page("#f2efe4", stock="hot_press")
    layer.draw_branches(dd.lsystem(plant="fern", base=(135, 475), height=390, like=layer, seed=2), color="#356835")
    layer.draw_branches(dd.lsystem(plant="herb", base=(365, 475), height=360, like=layer, seed=4), color="#4a6b33")
    return layer


def plants_cell():
    layer = page("#f2efe4", stock="hot_press")
    for x, name, col, seed in [(145, "weed", "#566b2f", 2), (360, "seaweed", "#2f6b62", 3)]:
        layer.draw_branches(dd.lsystem(plant=name, base=(x, 480), height=370 if name == "weed" else 340,
                                       like=layer, seed=seed), color=col)
    return layer


def dg_cell():
    layer = page("#f6ece6")
    lines = dd.differential_growth(like=layer, steps=700, seed=3, irregular=0.7)
    layer.draw_branches(lines, color="#b33a3a")
    return layer


def sequence(fn, ts):
    return [fn(t) for t in ts]


def tree_at(t):
    layer = page("#f1ead8")
    # Leaves keep their fully grown size at every t.
    layer.draw_branches(dd.tree(like=layer, seed=3, progress=t), color="#2f2218", leaves=0.85, leaf_color="#5b8a3c", seed=3)
    return layer


def dg_at(t):
    layer = page("#f6ece6")
    layer.draw_branches(dd.differential_growth(like=layer, steps=700, seed=3, progress=t), color="#b33a3a")
    return layer


def vine_at(t):
    layer = page("#f6f0e2")
    layer.draw_branches(dd.vine(like=layer, seed=7, spacing=20, progress=t), color="#4a3b23", leaves=0.9,
                        leaf_color="#5f8f43", seed=7)
    return layer


# ---------------------------------------------------------------------------
# Fractal growth


def fern_cell(kind, bg="#f4efe4", stock="cotton_rag", **kw):
    layer = page(bg, stock=stock)
    layer.fern(kind=kind, seed=5, **kw)
    return layer


def dendrite_cell(seed_shape, bg, color, tip_color, **kw):
    layer = dd.Layer(DOC, DOC, density=PX / DOC, background=bg)
    layer.dendrite(seed_shape=seed_shape, color=color, tip_color=tip_color, seed=4, **kw)
    return layer


def apollonian_cell(arrangement, style, bg="#f5f0e4", stock="cotton_rag", **kw):
    layer = page(bg, stock=stock)
    layer.apollonian(arrangement=arrangement, style=style, seed=3, **kw)
    return layer


def fractal_curve_cell(kind, bg, color, tip_color=None, stock=None, curve_kw=None, draw_kw=None):
    layer = page(bg, stock=stock) if stock else dd.Layer(DOC, DOC, density=PX / DOC, background=bg)
    lines = dd.fractal_curve(kind=kind, like=layer, **(curve_kw or {}))
    dk = dict(draw_kw or {})
    if tip_color is not None:
        dk["tip_color"] = tip_color
    layer.draw_branches(lines, color=color, **dk)
    return layer


def fractal_field_cell(pattern, mode, colors, **kw):
    f = dd.fractal_field(pattern=pattern, mode=mode, like=board(), **kw)
    return swatch(f, colors)


def fractal_cells():
    return [
        # Botanical / IFS fractals
        ("fern: spleenwort (Barnsley)", fern_cell("spleenwort", curl=0.38, depth=3,
                                                  color="#27562b", tip_color="#98c94b", stem_color="#19331b")),
        ("fern: maidenhair fan", fern_cell("maidenhair", curl=0.25, depth=3,
                                           color="#2b6138", tip_color="#8cc456", stem_color="#231c18")),
        ("fern: tree fern frond", fern_cell("tree_fern", bg="#172420", stock=None, curl=0.28, depth=3,
                                            color="#2b6e49", tip_color="#b8e27c", stem_color="#1d3b2b")),
        ("fern: romanesco spiral", fern_cell("romanesco", bg="#1a221b", stock=None, curl=0.35, depth=3,
                                             color="#2d632c", tip_color="#c6e35c", stem_color="#122114")),
        # Dendritic DLA crystals
        ("dendrite: 6-fold crystal star", dendrite_cell("star", "#0b1322", "#3a7bd5", "#e8f8ff",
                                                        particles=9000, symmetry=6, anisotropy=0.82, fade=0.3)),
        ("dendrite: inward crystal geode", dendrite_cell("geode", "#141024", "#5d3fd3", "#f0b8ff",
                                                         particles=8500, symmetry=6, anisotropy=0.65, fade=0.2)),
        ("dendrite: moss agate mineral", dendrite_cell("point", "#efe6d4", "#24190f", "#9e6b35",
                                                       particles=9000, symmetry=0, stickiness=0.75, fade=0.15)),
        ("dendrite: sea-fan coral ring", dendrite_cell("ring", "#0e2230", "#b8362a", "#f7b267",
                                                       particles=9000, symmetry=0, stickiness=0.9, fade=0.2)),
        # Apollonian circle gaskets
        ("apollonian: classic jewel", apollonian_cell("classic", "jewel", color="#1b3a5c", accent="#e3a84f",
                                                      stroke_color="#f8f3e8", depth=7)),
        ("apollonian: triad brass rings", apollonian_cell("triad", "rings", bg="#f3ece0", stock="laid",
                                                          color="#24324a", accent="#b57a2e", stroke_width=1.8, depth=7)),
        ("apollonian: spiral nested jewel", apollonian_cell("spiral", "jewel", bg="#161b22", stock=None,
                                                            color="#1f5e58", accent="#e07a5f", stroke_color="#f2e9dc",
                                                            depth=7)),
        ("apollonian: asymmetric etched", apollonian_cell("asymmetric", "etched", bg="#f6f1e6", stock="cotton_rag",
                                                          color="#222a38", accent="#8c4a2f", stroke_width=1.35, depth=7)),
        # Geometric fractal curves
        ("fractal_curve: Koch snowflake", fractal_curve_cell("koch", "#0e1d30", "#d8ecff",
                                                             curve_kw={"depth": 4, "round": 0.0, "width": 2.1})),
        ("fractal_curve: Heighway dragon", fractal_curve_cell("dragon", "#f6f0e4", "#1b2e63", tip_color="#c93b2b",
                                                              stock="cotton_rag",
                                                              curve_kw={"depth": 11, "taper": 0.48, "round": 0.28, "width": 2.9})),
        ("fractal_curve: Hilbert labyrinth", fractal_curve_cell("hilbert", "#f5efe2", "#1f4d43", tip_color="#c88a2e",
                                                                stock="laid",
                                                                curve_kw={"depth": 5, "taper": 0.6, "round": 0.22, "width": 4.2})),
        ("fractal_curve: Gosper flowsnake", fractal_curve_cell("gosper", "#121c26", "#2ea89c", tip_color="#f2c96b",
                                                               curve_kw={"depth": 4, "taper": 0.65, "round": 0.24, "width": 3.2})),
        ("fractal_curve: Minkowski island", fractal_curve_cell("minkowski", "#f4ede0", "#5a2434",
                                                               stock="hot_press",
                                                               curve_kw={"depth": 3, "round": 0.08, "width": 1.8})),
        ("fractal_curve: Pythagoras canopy", fractal_curve_cell("pythagoras", "#f5f0e3", "#2b2118", tip_color="#4e8c44",
                                                                stock="cold_press",
                                                                curve_kw={"depth": 9, "taper": 0.45})),
        # Escape-time fractal fields
        ("fractal_field: Julia spiral filigree", fractal_field_cell("julia_spiral", "filigree",
                                                                    ["#0c1424", "#24577a", "#f0c869"])),
        ("fractal_field: Julia Baroque lace", fractal_field_cell("julia_lace", "filigree",
                                                                 ["#1a0f1f", "#8a2e5c", "#f6d6b8"])),
        ("fractal_field: Julia orbit-trap lace", fractal_field_cell("julia_frost", "orbit",
                                                                    ["#0f241f", "#3e8c6e", "#f4eedc"], detail=1.15)),
        ("fractal_field: Mandelbrot filigree", fractal_field_cell("mandelbrot", "filigree",
                                                                  ["#0c1220", "#2f5f98", "#f7e0a3"],
                                                                  center=(-0.745, 0.115), zoom=4.8, detail=1.25)),
    ]


# ---------------------------------------------------------------------------
# Programs (timed by the benchmark)


@dd.program(size=(1000, 700))
def botanical_border(p, seed: int = 7, t: float = 1.0):
    p.background("#f6f0e2")
    lines = dd.vine(seed=seed, progress=t)
    p.draw_branches(lines, color="#4a3b23", leaves=0.9, leaf_color="#5f8f43", blossoms=0.15, seed=seed)


@dd.program(size=(1000, 1000))
def coral_letters(p, seed: int = 3, t: float = 1.0):
    letters = dd.text_field("grow", x=500, y=600, font_size=380, align="center", weight=900)
    f = dd.reaction_diffusion(pattern="coral", scale=16, grow_from=letters, progress=0.3 + 0.7 * t, seed=seed)
    p.image(dd.colorize(f, ["#0d3540", "#ff8a6e"]), 0, 0)


@dd.program(size=(1000, 1000))
def fractal_medallion(p, seed: int = 3, t: float = 1.0):
    p.background("#f5f0e4")
    p.apollonian(arrangement="spiral", style="jewel", color="#1b3a5c", accent="#e3a84f",
                 stroke_color="#f8f3e8", depth=7, progress=t, seed=seed)


PROGRAMS = {
    "botanical_border": botanical_border,
    "coral_letters": coral_letters,
    "fractal_medallion": fractal_medallion,
}


# ---------------------------------------------------------------------------
# The sheet


def sheet():
    cells = []
    cells += rd_cells()
    cells += rd_varying()
    cells.append(("stripes at 36 deg, strong alignment", rd_off_axis()))
    cells.append(("coral grown from text", coral_text()))
    cells.append(("vine border with leaves and blossoms", vine_border()))
    cells.append(("vine around a heart, heart leaves", heart_vine()))
    cells.append(("wreath: olive leaves & berries", wreath_olive()))
    cells.append(("wreath: eucalyptus & roses", wreath_eucalyptus()))
    cells.append(("wreath around a title", wreath_title()))
    cells.append(("garland: ivy & daisies", garland_ivy()))
    cells.append(("garland: fern & wild blossoms", garland_fern()))
    cells.append(("tree with leaves and blossoms", tree_cell()))
    cells.append(("autumn tree", tree_cell(autumn=True)))
    cells.append(("roots", roots_cell()))
    cells.append(("leaf veins", veins_cell()))
    cells.append(("rivers draining to the sea", rivers_cell()))
    cells.append(("lightning, with glow", lightning_cell()))
    cells.append(("frost on glass", frost_cell()))
    cells.append(("frost from the corners", frost_corners_cell()))
    cells.append(("craquelure on a painting", craquelure_cell()))
    cells.append(("mud cracks", cracks_cell("mud", "#b58c5c", "#3b2716")))
    cells.append(("glaze crackle", cracks_cell("glaze", "#d7e3dc", "#4b5a55")))
    cells.append(("shattered glass", cracks_cell("shatter", "#9fb6c4", "#f5fbff")))
    cells.append(("aggregation from a point", dla_cell()))
    cells.append(("aggregation from an edge, drifting", coral_dla_cell()))
    cells.append(("L-system: fern and herb", fern_herb_cell()))
    cells.append(("L-system: weed and seaweed", plants_cell()))
    cells.append(("differential growth", dg_cell()))
    for t, c in zip((0.15, 0.35, 0.6, 1.0), sequence(tree_at, (0.15, 0.35, 0.6, 1.0))):
        cells.append((f"tree, progress = {t}", c))
    for t, c in zip((0.15, 0.45, 1.0), sequence(dg_at, (0.15, 0.45, 1.0))):
        cells.append((f"differential growth, progress = {t}", c))
    for t in (0.15, 0.4, 1.0):
        cells.append((f"coral text, progress = {t}", coral_text(t)))
    for t in (0.3, 0.65):
        cells.append((f"vine, t = {t}", vine_at(t)))
    cells += fractal_cells()
    return grid([c for _, c in cells], [lab for lab, _ in cells], cols=6, cell=PX, title=TITLE,
                notes="every cell 5 x 5 inches; reaction-diffusion and fractal fields colorized with palettes")
