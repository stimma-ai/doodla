"""Topographic maps: the four map styles on one island coast; the range of terrain
(rolling hills to sharp ranges, raw noise to fully carved, a coast and islands); the
building blocks one at a time; contours of fields that are not terrain; and
close-ups at print density where the labels and fine contours can be read.
"""

from _common import dd, grid

TITLE = "topo"
PX = 560  # cell size in pixels
SIDE = 5.0  # cell size in inches


def _map(style=None, land=None, after=None, **kw):
    land = {"peak": 2400, "sea": 0.25, **(land or {})}

    @dd.program(size=(f"{SIDE}in", f"{SIDE}in"))
    def prog(p, seed: int = 7):
        f = dd.terrain(like=p, **land)
        if style:
            p.topo_map(f, style=style, **kw)
        if after:
            after(p, f)

    return prog


def full(prog, px=PX):
    return dd.render(prog, width=px, facts=False).layer


def zoom(prog, cx, cy, inches, px=PX):
    """The region ``inches`` wide centered at (cx, cy) (fractions of the cell)."""
    w = inches * 72
    x, y = cx * SIDE * 72 - w / 2, cy * SIDE * 72 - w / 2
    return dd.render(prog, density=px / w, region=(x, y, w, w), facts=False).layer


def styles():
    cells = [full(_map(s)) for s in ("survey", "atlas", "swiss", "lines")]
    labels = ["topo_map survey", "topo_map atlas", "topo_map swiss", "topo_map lines"]
    return grid(cells, labels, cols=4, cell=PX, title="topo: one call, four kinds of map")


def terrains():
    kinds = [
        ("terrain: rolling hills (ridges=0, erosion=0.4)", dict(ridges=0.0, erosion=0.4, sea=0.0)),
        ("terrain: sharp ranges (ridges=1)", dict(ridges=1.0, sea=0.0)),
        ("terrain: raw, uncarved (erosion=0)", dict(erosion=0.0, sea=0.0)),
        ("terrain: islands (sea=0.6)", dict(sea=0.6)),
    ]
    cells = [full(_map("survey" if "islands" in k else "lines", land=kw)) for k, kw in kinds]
    shade = [full(_map(None, land=kw, after=lambda p, f: p.hillshade(f, style="gray", strength=1.0)))
             for _, kw in kinds]
    return grid(cells + shade, [k for k, _ in kinds] + ["hillshade gray: " + k.split(": ")[1] for k, _ in kinds],
                cols=4, cell=PX, title="terrain: carved by running water into branching valleys")


def _blocks():
    def tints(p, f):
        p.hypsometric(f)

    def stepped(p, f):
        p.hypsometric(f, palette="alpine", interval=200)

    def swiss(p, f):
        p.hypsometric(f, palette="relief")
        p.hillshade(f, style="swiss", strength=1.0)

    def arid(p, f):
        p.hypsometric(f, palette="arid", water=False)
        p.hillshade(f, strength=0.9, light_elevation="30deg")
        p.contours(f, interval=100, color="#5a3a22", labels=False)

    return [
        ("hypsometric atlas", tints),
        ("hypsometric alpine, bands every 200", stepped),
        ("hypsometric relief + hillshade swiss", swiss),
        ("arid tints, low sun, contours every 100", arid),
    ]


def blocks():
    cells = [full(_map(None, land=dict(sea=0.0 if "arid" in k else 0.25), after=fn)) for k, fn in _blocks()]
    return grid(cells, [k for k, _ in _blocks()], cols=4, cell=PX, title="building blocks")


def any_field():
    @dd.program(size=(f"{SIDE}in", f"{SIDE}in"))
    def word(p, seed: int = 1):
        p.background("#f6f2e7")
        g = p.create_graphics(p.width, p.height)
        g.fill(0)
        g.text_size(p.width * 0.32)
        g.text_align("center", "center")
        g.text_font("display")
        g.text("Ridge", p.width / 2, p.height / 2)
        d = dd.distance(g, like=p)
        p.contours(d * -1, interval=4, index_every=5, color="#2f5c8a", label_size="0.1in")

    @dd.program(size=(f"{SIDE}in", f"{SIDE}in"))
    def clouds(p, seed: int = 4):
        n = dd.noise(like=p, scale=p.width / 2.5, octaves=4) * 1000
        p.hypsometric(n, palette="gray", water=False)
        p.hillshade(n, strength=0.6)
        p.contours(n, interval=25, color="#202020")

    @dd.program(size=(f"{SIDE}in", f"{SIDE}in"))
    def volcano(p, seed: int = 9):
        r = dd.ramp(like=p, kind="radial", radius=p.width * 0.45)
        cone = (r * -1 + 1) ** 3 * 3000 + dd.terrain(like=p, peak=400, erosion=0.6) - 300
        p.topo_map(cone, style="atlas")

    @dd.program(size=(f"{SIDE}in", f"{SIDE}in"))
    def night(p, seed: int = 11):
        f = dd.terrain(like=p, peak=1600, ridges=0.8, sea=0.0)
        p.background("#0e1726")
        p.hillshade(f, strength=0.6)
        p.contours(f, interval=50, color="#7fd4ff", width="0.004in", label_size="0.07in")

    cells = [full(x) for x in (word, clouds, volcano, night)]
    labels = ["contours of a distance field (a word)", "noise field: gray tints, shade, lines",
              "a cone plus terrain, atlas", "contours in light on a dark ground"]
    return grid(cells, labels, cols=4, cell=PX, title="any field")


def closeups():
    survey = _map("survey")
    lines = _map("lines")
    swiss = _map("swiss")
    cells = [zoom(survey, 0.45, 0.55, 1.2), zoom(survey, 0.7, 0.35, 0.8), zoom(lines, 0.5, 0.5, 1.2),
             zoom(swiss, 0.5, 0.6, 1.2)]
    labels = ["survey, 1.2 in at print density", "survey, 0.8 in: labels and woods", "lines, 1.2 in",
              "swiss, 1.2 in"]
    return grid(cells, labels, cols=4, cell=PX, title="close-ups")


def sheet():
    from PIL import Image

    sections = [styles(), terrains(), blocks(), any_field(), closeups()]
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out


# ---------------------------------------------------------------------------
# Sweeps and benchmarks.

# The ops that take an elevation field get the standard noise field in sweeps.
TARGETS = {"terrain": 150.0, "contours": 200.0, "hypsometric": 30.0, "hillshade": 30.0, "topo_map": 500.0}


@dd.program(size=("8in", "8in"))
def survey_sheet(p, seed: int = 7):
    """A survey map of an island coast."""
    p.topo_map(dd.terrain(like=p, peak=2400, sea=0.25), style="survey")


@dd.program(size=("8in", "8in"))
def atlas_page(p, seed: int = 7):
    """An atlas map with tints, shading and fine contours."""
    p.topo_map(dd.terrain(like=p, peak=2400, sea=0.25), style="atlas")


PROGRAMS = {"survey_sheet": survey_sheet, "atlas_page": atlas_page}
