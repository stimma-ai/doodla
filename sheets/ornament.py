"""Ornamental geometry: knotwork panels and frames; Islamic star patterns from five
tilings; rosettes; borders and frames with their corners; any lines interlaced; a
composed certificate; and close-ups at print density.
"""

import numpy as np
from _common import dd, grid

TITLE = "ornament"
PX = 460
SIDE = 5.0
PAPER = "#f4eee0"


def cell(fx, bg=PAPER, px=PX, size=SIDE):
    @dd.program(size=(f"{size}in", f"{size}in"))
    def prog(p, seed: int = 3):
        p.background(bg)
        fx(p)

    return dd.render(prog, width=px, facts=False).layer


def section(title, cases, cols=4, bg=PAPER):
    cells = [cell(fx, bg if len(c) < 3 else c[2]) for c in cases for fx in [c[1]]]
    return grid(cells, [c[0] for c in cases], cols=cols, cell=PX, title=title)


KNOTS = [
    ("knotwork knot", lambda p: p.knotwork(cells=8)),
    ("plait, cord", lambda p: p.knotwork(pattern="plait", cells=6, strap="cord", color="#c9a227")),
    ("chain, double strap", lambda p: p.knotwork(pattern="chain", cells=8, strap="double", color="#f1e7cf")),
    ("frame", lambda p: p.knotwork(pattern="frame", cells=12)),
    ("knot on a dark ground, colors per knot",
     lambda p: p.knotwork(cells=7, breaks=0.5, colors=["#d4a73a", "#4f8a5b", "#b8432f", "#3b6fa0"],
                          ground_color="#14110d", outline_color="#14110d", seed=5)),
    ("line, gaps at crossings", lambda p: p.knotwork(cells=9, strap="line", color="#1f2a44", seed=2)),
    ("a long band (rect=)", lambda p: p.knotwork(rect=(30, 140, 300, 80), cells=11, breaks=0.6, seed=8)),
    ("fine knot, 14 cells", lambda p: p.knotwork(cells=14, breaks=0.3, color="#c8b27a", seed=4)),
]

STARS = [
    ("star_pattern octagon", lambda p: p.star_pattern()),
    ("hexagon", lambda p: p.star_pattern("hexagon", size="1.3in")),
    ("dodecagon", lambda p: p.star_pattern("dodecagon", size="2.2in")),
    ("girih (decagons and bow ties)", lambda p: p.star_pattern("girih", size="1.8in")),
    ("square", lambda p: p.star_pattern("square", size="0.9in", colors=["#8e2c2c"])),
    ("octagon, double strap, turned", lambda p: p.star_pattern(strap="double", angle="22.5deg", size="1.6in",
                                                          colors=["#1d5c4f", "#d9b25b"], ground_color="#efe6cf")),
    ("girih as lines", lambda p: p.star_pattern("girih", size="2.2in", strap="line", color="#24324f", colors=[],
                                                ground_color=PAPER)),
    ("hexagon, contact 70 degrees", lambda p: p.star_pattern("hexagon", contact="70deg", size="1.4in",
                                                             colors=["#7a2f3b", "#c79a3a"])),
]

ROSETTES = [
    ("rosette star", lambda p: p.rosette()),
    ("star, 12 points, cord", lambda p: p.rosette(count=12, strap="cord", color="#c9a227")),
    ("petal, double strap", lambda p: p.rosette(style="petal", strap="double")),
    ("petal, 8", lambda p: p.rosette(style="petal", count=8, color="#3b6fa0", outline_color="#132033")),
    ("lotus", lambda p: p.rosette(style="lotus")),
    ("lotus, 16 petals, 4 rings", lambda p: p.rosette(style="lotus", count=16, layers=4,
                                                      colors=["#2f5d50", "#5f8f6a", "#c9a227", "#f1e7cf"])),
    ("compass", lambda p: p.rosette(style="compass")),
    ("compass, 32 rays", lambda p: p.rosette(style="compass", count=32, colors=["#1f2a44", "#a8432f"])),
]


def _wave(p):
    t = np.linspace(0, 1, 200)
    return np.stack([p.width * (0.08 + 0.84 * t), p.height * (0.5 + 0.25 * np.sin(t * 2 * np.pi))], 1)


BORDERS = [
    ("border meander", lambda p: p.border()),
    ("meander, rosette corners", lambda p: p.border(corner="rosette", color="#8e2c2c", width="0.4in")),
    ("rope", lambda p: p.border("rope", corner="round", color="#b48a3c")),
    ("braid", lambda p: p.border("braid", corner="round", color="#7a4b2a", width="0.4in")),
    ("knot", lambda p: p.border("knot", color="#e2b54a", strap="ribbon", width="0.45in")),
    ("beads, rosette corners", lambda p: p.border("beads", corner="rosette", color="#a8781f")),
    ("dentil", lambda p: p.border("dentil")),
    ("chevron", lambda p: p.border("chevron", color="#8e2c2c")),
    ("scallop", lambda p: p.border("scallop", corner="round", color="#2f6f73")),
    ("rope along a path", lambda p: p.border("rope", path=_wave(p), width="0.35in", color="#b48a3c", rules=False)),
    ("meander along a path", lambda p: p.border(path=_wave(p), width="0.4in", rules=False)),
    ("nested frames", lambda p: (p.border("dentil", width="0.25in", margin="0.15in"),
                                 p.border("rope", corner="round", width="0.25in", margin="0.5in", color="#b48a3c"),
                                 p.border(width="0.3in", margin="0.85in", corner="rosette"))),
]


def _rings(p):
    c = np.array([p.width / 2, p.height / 2])
    r = p.width * 0.2
    t = np.linspace(0, 2 * np.pi, 200)
    out = []
    for k in range(3):
        a = 2 * np.pi * k / 3 - np.pi / 2
        cc = c + r * 0.62 * np.array([np.cos(a), np.sin(a)])
        out.append(np.stack([cc[0] + r * np.cos(t), cc[1] + r * np.sin(t)], 1))
    return out


def _lissajous(p):
    t = np.linspace(0, 2 * np.pi, 800)
    return [np.stack([p.width * (0.5 + 0.4 * np.sin(3 * t)), p.height * (0.5 + 0.4 * np.sin(4 * t + 0.3))], 1)]


ANY = [
    ("interlace: three rings", lambda p: p.interlace(_rings(p), width="0.18in",
                                                     colors=["#b8432f", "#3b6fa0", "#d4a73a"])),
    ("interlace: one long curve, cord", lambda p: p.interlace(_lissajous(p), width="0.12in", strap="cord",
                                                             color="#c9a227")),
]


@dd.program(size=("7in", "5in"))
def certificate(p, seed: int = 2):
    """A certificate: rope and meander frames, knotwork corners, a rosette seal."""
    p.background("#f6f0df")
    p.border("rope", corner="round", width="0.18in", margin="0.12in", color="#9c7a3c")
    p.border(width="0.28in", margin="0.42in", corner="rosette", color="#22304f")
    p.star_pattern("girih", rect=(72 * 1.0, 72 * 1.0, 72 * 5.0, 72 * 0.45), size="0.5in",
                   colors=["#22304f", "#9c7a3c"], ground_color="#efe4c8")
    p.fill("#22304f")
    p.text_font("display")
    p.text_size(34)
    p.text_align("center", "center")
    p.text("Certificate of Merit", p.width / 2, p.height * 0.48)
    p.rosette(style="compass", center=(p.width * 0.78, p.height * 0.73), radius=44, count=16,
              colors=["#22304f", "#9c7a3c"])
    p.knotwork(rect=(p.width * 0.12, p.height * 0.64, 140, 50), cells=9, color="#9c7a3c", seed=3)


def compositions():
    cells = [cell(fx) for _, fx in ANY]
    cert = dd.render(certificate, width=PX * 2, facts=False).layer
    left = grid(cells, [n for n, _ in ANY], cols=2, cell=PX)
    right = grid([cert], ["certificate: borders, girih band, compass seal, knot"], cols=1, cell=(PX * 2, int(PX * 2 * 5 / 7)))
    from PIL import Image

    out = Image.new("RGB", (left.width + right.width, max(left.height, right.height)), (244, 242, 238))
    out.paste(left, (0, 0))
    out.paste(right, (left.width, 0))
    return out


def zoom(fx, cx, cy, inches, px=PX, bg=PAPER):
    @dd.program(size=(f"{SIDE}in", f"{SIDE}in"))
    def prog(p, seed: int = 3):
        p.background(bg)
        fx(p)

    w = inches * 72
    x, y = cx * SIDE * 72 - w / 2, cy * SIDE * 72 - w / 2
    return dd.render(prog, density=px / w, region=(x, y, w, w), facts=False).layer


def closeups():
    cases = [
        ("knot crossings, 1 in", KNOTS[0][1], 0.3, 0.3, 1.0),
        ("cord plait, 1 in", KNOTS[1][1], 0.5, 0.5, 1.0),
        ("girih straps, 1.2 in", STARS[3][1], 0.5, 0.5, 1.2),
        ("meander corner, 1 in", BORDERS[0][1], 0.1, 0.1, 1.0),
    ]
    cells = [zoom(fx, cx, cy, w) for _, fx, cx, cy, w in cases]
    return grid(cells, [c[0] for c in cases], cols=4, cell=PX, title="close-ups at print density")


def sheet():
    from PIL import Image

    sections = [
        section("knotwork", KNOTS),
        section("star patterns", STARS),
        section("rosettes", ROSETTES),
        section("borders and frames", BORDERS),
        compositions(),
        closeups(),
    ]
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out


# ---------------------------------------------------------------------------
# Sweeps and benchmarks: each op draws on paper.

INPUTS = {op: "paper" for op in ("interlace", "knotwork", "star_pattern", "rosette", "border")}


class _Args(dict):
    def get(self, op, default=None):
        if op == "interlace":
            t = np.linspace(0, 2 * np.pi, 300)
            return {"paths": [np.stack([500 + 300 * np.cos(t + k), 500 + 300 * np.sin(2 * t + k)], 1).astype(np.float32)
                              for k in range(3)], "width": 20}
        return super().get(op, default)


ARGS = _Args()
TARGETS = {"interlace": 150.0, "knotwork": 150.0, "star_pattern": 200.0, "rosette": 100.0, "border": 150.0}
PROGRAMS = {"certificate": certificate}
