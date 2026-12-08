"""Mosaic and stained glass: the portrait and the Earth set in tiles every way; a
bold drawn scene in tiles and in glass; leaded windows without a picture (quarry
diamonds, a rose window, cells); kinds of glass; and close-ups at print density.
"""

from _common import dd, grid, inputs

TITLE = "mosaic"
PX = 460
SIDE = 5.0


def scene(g):
    """A bold drawn scene: sky, sun, hills, a tree and flowers."""
    w, h = g.width, g.height
    g.background("#5b8fd6")
    g.no_stroke()
    g.fill("#9cc4ef")
    g.rect(0, h * 0.25, w, h * 0.3)
    g.fill("#f6c544")
    g.circle(w * 0.72, h * 0.22, w * 0.22)
    g.fill("#3f8f4a")
    g.ellipse(w * 0.25, h * 0.85, w * 1.1, h * 0.7)
    g.fill("#2f6f3a")
    g.ellipse(w * 0.85, h * 0.92, w * 0.9, h * 0.6)
    g.fill("#6b4423")
    g.rect(w * 0.18, h * 0.38, w * 0.05, h * 0.28)
    g.fill("#2c7a3a")
    g.circle(w * 0.205, h * 0.36, w * 0.24)
    for i, (x, y) in enumerate([(0.45, 0.78), (0.58, 0.84), (0.7, 0.76), (0.36, 0.88), (0.82, 0.86)]):
        g.fill(["#d8323a", "#f0a12b", "#c2337a", "#f6f0e0", "#d8323a"][i])
        for k in range(6):
            import math
            a = math.tau * k / 6
            g.circle(w * x + math.cos(a) * w * 0.022, h * y + math.sin(a) * w * 0.022, w * 0.03)
        g.fill("#f6d23a")
        g.circle(w * x, h * y, w * 0.022)


def picture(kind):
    def draw(p):
        g = p.create_graphics(p.width, p.height)
        if kind == "scene":
            scene(g)
        else:
            g.image(inputs.photo(kind, 1000), 0, 0, p.width, p.height, fit="cover")
        return g

    return draw


def cell(kind, fx, px=PX):
    pic = picture(kind) if kind else None

    @dd.program(size=(f"{SIDE}in", f"{SIDE}in"))
    def prog(p, seed: int = 3):
        p.background(255)
        fx(p, pic(p) if pic else None)

    return prog


def render(prog, px=PX):
    return dd.render(prog, width=px, facts=False).layer


TILES = [
    ("tesserae stone, outline rows", "pearl-earring", lambda p, g: p.tesserae(g)),
    ("smalti with gold leaf", "pearl-earring", lambda p, g: p.tesserae(g, material="smalti", gold=0.8)),
    ("glazed ceramic, straight rows", "pearl-earring", lambda p, g: p.tesserae(g, layout="rows", material="ceramic",
                                                                                size="0.14in")),
    ("pebbles, crazy paving", "pearl-earring", lambda p, g: p.tesserae(g, layout="crazy", material="pebble",
                                                                         size="0.2in")),
    ("the Earth in stone, fine", "blue-marble", lambda p, g: p.tesserae(g, size="0.08in")),
    ("the Earth in rings of smalti", "blue-marble", lambda p, g: p.tesserae(g, layout="rings", material="smalti")),
    ("a scene in stone", "scene", lambda p, g: p.tesserae(g, size="0.12in")),
    ("a scene in gold and smalti", "scene", lambda p, g: p.tesserae(g, material="smalti", gold=1.0, size="0.12in")),
]

GLASS = [
    ("stained_glass of the scene", "scene", lambda p, g: p.stained_glass(g)),
    ("antique glass", "scene", lambda p, g: p.stained_glass(g, glass="antique")),
    ("opalescent glass", "scene", lambda p, g: p.stained_glass(g, glass="opalescent")),
    ("the portrait, painted detail", "pearl-earring", lambda p, g: p.stained_glass(g, size="0.4in", colors=12)),
    ("quarry diamonds", None, lambda p, g: p.stained_glass(pattern="diamonds")),
    ("rose window", None, lambda p, g: p.stained_glass(pattern="rose", glass="antique")),
    ("cells, flat glass", None, lambda p, g: p.stained_glass(pattern="cells", glass="flat", size="0.7in")),
    ("dusk: backlight 0.45", "scene", lambda p, g: p.stained_glass(g, backlight=0.45)),
]


def section(title, cases):
    cells = [render(cell(k, fx)) for _, k, fx in cases]
    return grid(cells, [c[0] for c in cases], cols=4, cell=PX, title=title)


def zoom(prog, cx, cy, inches, px=PX):
    w = inches * 72
    x, y = cx * SIDE * 72 - w / 2, cy * SIDE * 72 - w / 2
    return dd.render(prog, density=px / w, region=(x, y, w, w), facts=False).layer


def closeups():
    cases = [
        ("stone tiles and grout, 1 in", cell("pearl-earring", TILES[0][2]), 0.35, 0.4, 1.0),
        ("gold leaf, 1 in", cell("scene", TILES[7][2]), 0.72, 0.22, 1.0),
        ("lead and solder, 1 in", cell("scene", GLASS[0][2]), 0.5, 0.8, 1.0),
        ("antique glass, 1 in", cell("scene", GLASS[1][2]), 0.7, 0.25, 1.0),
    ]
    cells = [zoom(pr, cx, cy, w) for _, pr, cx, cy, w in cases]
    return grid(cells, [c[0] for c in cases], cols=4, cell=PX, title="close-ups at print density")


def sheet():
    from PIL import Image

    sections = [section("tesserae", TILES), section("stained glass", GLASS), closeups()]
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out


# ---------------------------------------------------------------------------
# Sweeps and benchmarks: each op sets the portrait.

INPUTS = {"tesserae": "pearl-earring", "stained_glass": "pearl-earring"}
TARGETS = {"tesserae": 300.0, "stained_glass": 300.0}
PROGRAMS = {"stone_portrait": cell("pearl-earring", TILES[0][2]), "glass_scene": cell("scene", GLASS[0][2])}
