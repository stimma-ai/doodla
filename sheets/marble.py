"""Marbling: every traditional pattern in two palettes, a pattern built step by step,
each bath tool on its own, suminagashi, high-density close-ups, and endpapers on
real paper stock."""

import math

import numpy as np
from _common import dd, grid

from doodla import _native
from doodla.sheets import INCH

TITLE = "marble"

PATTERNS = [c for s in dd.ops() if s["name"] == "marble" for p in s["params"] if p["name"] == "pattern"
            for c in p["choices"]]

#: Palettes as (color, weight) lists. The first color floods the bath; the last is
#: sprinkled last and sits on top as round stones.
PALETTES = {
    "classic": None,  # the built-in indigo, verdigris, madder, ochre and cream
    "venetian": [("#2a1b2e", 0.6), ("#6e2a43", 0.8), ("#b9783f", 1.0), ("#e5bd72", 1.0), ("#f4e9d6", 1.3)],
    "harbor": [("#0e3a4f", 0.6), ("#1f7a8c", 0.9), ("#d0795a", 0.7), ("#a9cfe0", 1.0), ("#eef1ec", 1.2)],
    "moss": [("#22281f", 0.6), ("#55623a", 0.9), ("#a8a05a", 1.0), ("#c9b48a", 0.8), ("#ebe4cf", 1.2)],
    "rose": [("#3b1e2a", 0.6), ("#9c4a5e", 0.9), ("#7f9c8a", 0.6), ("#e6a6aa", 1.0), ("#f6e4dc", 1.2)],
}
ALT = ["venetian", "harbor", "moss", "rose"]
SUMI = [("#141414", 1.0)]
SUMI_INDIGO = [("#141414", 1.0), ("#23395b", 1.0)]

ARGS = {
    "marble": {"pattern": "nonpareil"},
    "marble_bath": {"colors": ["#1c2a4a", "#d2a04a", "#ece2c8"]},
    "bath.drop": {"x": 500.0, "y": 500.0, "radius": 60.0},
    "bath.spiral": {"x": 500.0, "y": 500.0, "radius": 200.0, "width": 30.0},
}
OBJECTS = {"bath": lambda base: dd.marble_bath(width=base.extent[2], height=base.extent[3])._handle}
TARGETS = {"marble": 300.0, "marble_bath": 5.0}
SKIP_SWEEP = ["marble_bath"]


def square(inches: float, px: int, at=(0.0, 0.0)) -> dd.Layer:
    """A transparent layer `inches` square, `px` pixels wide, its top left at `at`."""
    lay = dd.Layer(inches * INCH, inches * INCH, density=px / (inches * INCH))
    if at != (0.0, 0.0):
        _native.set_origin(lay, at[0], at[1])
    return lay


def bath(size, colors=None, seed=4, **kw):
    """A bath `size` = (w, h) in document units, at physical scale."""
    w, h = size
    return dd.marble_bath(colors=colors, width=w, height=h, _inch=INCH, _seed=seed, **kw)


def marbled(pattern, colors=None, inches=4.0, px=420, seed=4, **kw):
    lay = square(inches, px)
    lay.marble(pattern=pattern, colors=colors, _inch=INCH, _seed=seed, **kw)
    return lay


def pattern_cells(px):
    cells, labels = [], []
    for i, name in enumerate(PATTERNS):
        alt = ALT[i % len(ALT)]
        for pal in ("classic", alt):
            colors = PALETTES[pal]
            if name == "suminagashi":
                colors = SUMI_INDIGO if pal == "classic" else [("#7a1f1f", 1.0), ("#141414", 1.0)]
                pal = "sumi and indigo" if pal == "classic" else "sumi and red"
            cells.append(marbled(name, colors, px=px, seed=4 + i))
            labels.append(f"{name}, {pal}")
    return cells, labels


def steps(px):
    """A peacock built one stage at a time with the bath methods."""
    u = INCH
    size = (4 * u, 4 * u)
    pal = PALETTES["venetian"]
    d = math.pi / 2

    def stage(k):
        b = bath(size, pal, seed=9, ground=pal[0][0])
        stages = [
            lambda: b.sprinkle(radius=0.42 * u, coverage=0.5, colors=pal[1:2]),
            lambda: b.sprinkle(radius=0.42 * u, coverage=1.6, colors=pal[2:]),
            lambda: (b.comb(angle=0, spacing=1.2 * u, shift=0.7 * u, width=0.2 * u),
                     b.comb(angle=0, spacing=1.2 * u, shift=-0.7 * u, width=0.2 * u, offset=0.6 * u)),
            lambda: (b.comb(angle=d, spacing=0.6 * u, shift=0.45 * u, width=0.1 * u),
                     b.comb(angle=d, spacing=0.6 * u, shift=-0.45 * u, width=0.1 * u, offset=0.3 * u)),
            lambda: b.comb(angle=0, spacing=0.13 * u, shift=0.55 * u, width=0.045 * u),
            lambda: (b.comb(angle=d, spacing=0.7 * u, shift=0.24 * u, width=0.18 * u),
                     b.bouquet_comb(angle=d, spacing=0.7 * u, wavelength=0.65 * u, radius=0.182 * u,
                                    separation=0.14 * u, turns=1.25),
                     b.comb(angle=d, spacing=0.35 * u, shift=0.16 * u, width=0.08 * u)),
        ]
        for f in stages[:k]:
            f()
        lay = square(4, px)
        lay.marble(b, _inch=INCH)
        return lay

    labels = ["1 ground, first drops", "2 every color sprinkled", "3 rake back and forth",
              "4 rake the other way", "5 fine comb: nonpareil", "6 bouquet comb: peacock"]
    return [stage(k + 1) for k in range(6)], labels


def bullseyes(b, u, pal):
    """Rows of concentric targets to show what each tool does."""
    inks = [c for c, _ in pal[1:]]
    for j in range(3):
        for i in range(3):
            b.rings(x=(0.7 + 1.3 * i) * u, y=(0.7 + 1.3 * j) * u, count=14, radius=0.17 * u, colors=inks,
                    variation=0.0)


def tools(px):
    u = INCH
    pal = PALETTES["harbor"]
    d = math.pi / 2
    demos = {
        "rings (drops on one spot)": lambda b: None,
        "tine": lambda b: b.tine(x=2 * u, y=2 * u, angle=d, shift=1.2 * u, width=0.12 * u),
        "comb": lambda b: b.comb(angle=0, spacing=0.5 * u, shift=0.5 * u, width=0.12 * u),
        "comb back and forth": lambda b: (b.comb(angle=d, spacing=1.0 * u, shift=0.6 * u),
                                          b.comb(angle=d, spacing=1.0 * u, shift=-0.6 * u, offset=0.5 * u)),
        "wavy comb": lambda b: b.comb(angle=d, spacing=0.6 * u, shift=0.6 * u, width=0.15 * u, wave=0.2 * u,
                                      wavelength=0.8 * u),
        "bouquet comb": lambda b: b.bouquet_comb(angle=d, spacing=0.85 * u, wavelength=0.85 * u, turns=0.95),
        "stir": lambda b: b.stir(x=2 * u, y=2 * u, radius=1.1 * u, shift=1.4 * u, width=0.25 * u),
        "vortex": lambda b: b.vortex(x=2 * u, y=2 * u, radius=0.9 * u, turns=1.2),
        "stylus": lambda b: b.stylus([(0.3 * u + t * 3.4 * u, 2 * u + 1.1 * u * math.sin(t * 2 * math.pi * 1.5))
                                      for t in [i / 80 for i in range(81)]], width=0.1 * u),
        "spiral": lambda b: b.spiral(x=2 * u, y=2 * u, radius=1.6 * u, turns=3, width=0.12 * u),
        "blow": lambda b: b.blow(strength=1.0, scale=2.0 * u),
        "sprinkle over it": lambda b: b.sprinkle(radius=0.12 * u, coverage=0.5, colors=[pal[3][0], pal[2][0]],
                                                 order="mixed", veins=0.8),
    }
    cells = []
    for f in demos.values():
        b = bath((4 * u, 4 * u), pal, seed=3, ground=pal[4][0])
        bullseyes(b, u, pal)
        f(b)
        lay = square(4, px)
        lay.marble(b, _inch=INCH, variation=0.2)
        cells.append(lay)
    return cells, list(demos)


def suminagashi(px):
    u = INCH
    cells, labels = [], []
    # Washi is translucent: back it with white.
    lay = dd.Layer.from_numpy(np.ones((px, px, 4), np.float32), density=px / (6 * INCH))
    lay.paper("washi", _inch=INCH, _seed=2)
    lay.marble(pattern="suminagashi", colors=SUMI, _inch=INCH, _seed=12, variation=0.5)
    cells.append(lay)
    labels.append("sumi on washi")
    lay = square(6, px)
    f = lay.paper("hot_press", _inch=INCH, _seed=3)
    lay.marble(pattern="suminagashi", colors=SUMI_INDIGO, _inch=INCH, _seed=5, tooth=f["tooth"],
               absorbency=f["absorbency"])
    cells.append(lay)
    labels.append("sumi and indigo on hot press")
    # By hand: a few spots dropped on many times, a stylus drawn through, a breath.
    b = bath((6 * u, 6 * u), [("#141414", 1.0)], seed=21)
    for (x, y, n) in [(2.0, 2.2, 90), (4.3, 3.6, 70), (2.6, 4.6, 50)]:
        b.rings(x=x * u, y=y * u, count=n, radius=0.15 * u, colors=["#141414", "clear"], variation=0.5)
    b.stylus([(0.4 * u + t * 5.2 * u, 3.0 * u + 0.8 * u * math.sin(t * 7.0)) for t in [i / 120 for i in range(121)]],
             width=0.15 * u, carry=0.6)
    b.blow(strength=0.7, scale=3.0 * u)
    lay = square(6, px)
    lay.paper("cotton_rag", _inch=INCH, _seed=4)
    lay.marble(b, _inch=INCH, variation=0.5)
    cells.append(lay)
    labels.append("by hand: rings, stylus, blow")
    return cells, labels


def closeups(px):
    cells, labels = [], []
    for name, at, size, pal in [("nonpareil", (180.0, 140.0), 0.6, "classic"),
                                ("peacock", (90.0, 210.0), 0.6, "venetian"),
                                ("french_curl", (100.0, 100.0), 0.8, "rose")]:
        # The pattern is laid out for a 4-inch sheet; this cell shows a small window
        # of it at high density, as sharp as the math allows.
        b = bath((4 * INCH, 4 * INCH), PALETTES[pal], seed=4)
        b.pattern(name)
        lay = square(size, px, at=at)
        lay.marble(b, _inch=INCH)
        cells.append(lay)
        labels.append(f"{name}, {size} inch at {px / size:.0f} px/in")
    b = bath((4 * INCH, 4 * INCH), PALETTES["moss"], seed=6)
    b.pattern("stone")
    lay = square(0.8, px, at=(120.0, 150.0))
    lay.paper("cotton_rag", _inch=INCH, _seed=8)
    lay.marble(b, _inch=INCH, veins=0.7, variation=0.5)
    cells.append(lay)
    labels.append(f"veined stone on rag, 0.8 inch at {px / 0.8:.0f} px/in")
    return cells, labels


@dd.program(size=("6in", "9in"))
def endpaper(p, pattern: str = "nonpareil", stock: str = "laid", seed: int = 7):
    """A marbled endpaper: the pattern lifted onto real paper, ink sitting in its tooth."""
    sheet = p.paper(stock)
    b = dd.marble_bath(colors=PALETTES["venetian"])
    b.pattern(pattern)
    p.marble(b, tooth=sheet["tooth"], absorbency=sheet["absorbency"])
    p.paper_edge(style="deckle", margin="0.12in")


@dd.program(size=("8in", "8in"))
def nonpareil_sheet(p, seed: int = 3):
    """A full 8-inch nonpareil sheet: about 450 bath operations."""
    p.background(250)
    p.marble(pattern="nonpareil")


@dd.program(size=("8in", "8in"))
def french_curl_sheet(p, seed: int = 3):
    """A full 8-inch French curl sheet: stones, two rakes and a field of curls."""
    p.background(250)
    p.marble(pattern="french_curl")


PROGRAMS = {"endpaper": endpaper, "nonpareil_sheet": nonpareil_sheet, "french_curl_sheet": french_curl_sheet}


def endpapers(px):
    out, labels = [], []
    for pattern, stock, seed in [("nonpareil", "laid", 7), ("stone", "cotton_rag", 3), ("spanish_wave", "handmade", 5)]:
        img = dd.render(endpaper, props={"pattern": pattern, "stock": stock}, width=px, seed=seed)
        out.append(img)
        labels.append(f"{pattern} endpaper on {stock}")
    return out, labels


def sheet():
    from PIL import Image

    px = 420
    sections = []
    c, l = pattern_cells(px)
    sections.append(grid(c, l, cols=6, cell=px, title="Traditional patterns, two palettes each (4 inches)"))
    c, l = steps(px)
    sections.append(grid(c, l, cols=6, cell=px, title="Step by step: drops, rakes, combs"))
    c, l = tools(px)
    sections.append(grid(c, l, cols=6, cell=px, title="The bath tools, each on the same targets"))
    c, l = suminagashi(int(px * 1.4))
    sections.append(grid(c, l, cols=3, cell=int(px * 1.4), title="Suminagashi"))
    c, l = closeups(int(px * 1.4))
    sections.append(grid(c, l, cols=4, cell=int(px * 1.4), title="High-density close-ups"))
    c, l = endpapers(int(px * 1.6))
    sections.append(grid(c, l, cols=3, cell=(int(px * 1.6), int(px * 2.4)), title="Endpapers on paper stock",
                         backdrop="white"))
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out
