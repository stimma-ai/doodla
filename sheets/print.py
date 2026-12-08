"""Print processes: each process printing solid shapes in two inks, type and a
separated photograph on its usual stock, with close-ups; a registration sweep; the
riso overprint chart; halftone close-ups at high density; letterpress pressed into
soft paper under raking light.

Every cell is an ordinary program: ``p.paper()`` lays the stock and ``paper_sheet()`` gives its
Fields, art is drawn with p5 verbs or ``text_field``, and each process call prints
one plate (or a separation) onto the sheet.
"""

import numpy as np
from _common import dd, grid, inputs

TITLE = "print"

PROCESSES = ["letterpress", "riso", "screenprint", "offset_print", "newsprint", "photocopy", "stamp",
             "woodblock", "linocut"]

# Per process: the stock (and its tone), the two inks of the shapes, the ink of the
# type, and how the photograph prints. Light inks on screenprint need a dark stock.
SETUP = {
    "letterpress": dict(stock="cotton_rag", inks=("red", "black"), type_ink="black",
                        photo={}),
    "riso": dict(stock="recycled", inks=("pink", "blue"), type_ink="teal", photo={}),
    "screenprint": dict(stock="construction", tone="#27304a", inks=("white", "yellow"), type_ink="orange",
                        photo={}, photo_stock="cardstock"),
    "offset_print": dict(stock="hot_press", inks=("cyan", "magenta"), type_ink="process_black", photo={}),
    "newsprint": dict(stock="newsprint", inks=("process_black", "magenta"), type_ink="process_black", photo={}),
    "photocopy": dict(stock="cardstock", inks=("black", "black"), type_ink="black", photo={}),
    "stamp": dict(stock="kraft", inks=("red", "navy"), type_ink="purple",
                  photo=dict(ink="navy")),
    "woodblock": dict(stock="washi", inks=("red", "black"), type_ink="black",
                      photo=dict(lpi=26, angle="35deg")),
    "linocut": dict(stock="handmade", inks=("orange", "black"), type_ink="black",
                    photo=dict(lpi=30, angle="-20deg")),
}

TRANSLUCENT = {"washi", "vellum"}
CELL_W, CELL_H = 3.0, 2.25  # inches
PX = 512  # cell width in pixels
ZOOM_IN = 0.75  # width of a close-up, inches (so about 4x)


def _photo(name="pearl-earring"):
    return inputs.photo(name, 1024)


def _art(p):
    """A blank offscreen surface the size of the canvas, ready for black art."""
    g = p.create_graphics(p.width, p.height)
    g.no_stroke()
    g.fill(0)
    return g


def _shapes(p):
    """Two plates: a disc with hairlines of rising weight, and a rounded square with
    dots of rising size. They overlap in the middle."""
    w, h = p.width, p.height
    a = _art(p)
    a.circle(w * 0.3, h * 0.42, h * 0.62)
    for i, wt in enumerate([0.25, 0.5, 1.0, 2.0, 4.0]):
        a.rect(w * 0.06, h * (0.8 + i * 0.035), w * 0.5, wt)
    b = _art(p)
    b.rect(w * 0.4, h * 0.16, w * 0.52, h * 0.52, h * 0.06)
    for j in range(3):
        for i in range(6):
            b.circle(w * (0.62 + i * 0.055), h * (0.8 + j * 0.06), 0.8 + i * 1.4 + j * 0.8)
    return a, b


def _type(p):
    w, h = p.width, p.height
    g = _art(p)
    g.text_font("serif")
    g.text_weight(700)
    g.text_size(h * 0.5)
    g.text("Ag", w * 0.05, h * 0.47)
    g.text_font("sans")
    g.text_weight(800)
    g.text_size(h * 0.15)
    g.text("PRINT", w * 0.54, h * 0.26)
    g.text_font("serif")
    g.text_weight(400)
    g.text_style("italic")
    g.text_size(h * 0.12)
    g.text("& paper", w * 0.55, h * 0.43)
    g.text_style("normal")
    for i, size in enumerate([12, 9, 7, 5.5]):
        g.text_size(size)
        g.text("Sphinx of black quartz, judge my vow.", w * 0.05, h * (0.72 + i * 0.075))
    return g


def card(process, content, **over):
    """The program for one cell: ``content`` is 'shapes', 'type' or 'photo'."""
    cfg = dict(SETUP[process], **over)

    @dd.program(size=(f"{CELL_W}in", f"{CELL_H}in"))
    def prog(p, seed: int = 7):
        stock = cfg.get("photo_stock", cfg["stock"]) if content == "photo" else cfg["stock"]
        tone = cfg.get("tone") if stock == cfg["stock"] else None
        if stock in TRANSLUCENT:
            p.background(255)
        p.paper(stock, **({"color": tone} if tone else {}))
        fields = stock
        do = getattr(p, process)
        if content == "shapes":
            a, b = _shapes(p)
            do(a, ink=cfg["inks"][0], paper=fields, **cfg.get("plate", {}))
            do(b, ink=cfg["inks"][1], paper=fields, **cfg.get("plate", {}))
        elif content == "type":
            do(_type(p), ink=cfg["type_ink"], paper=fields, **cfg.get("plate", {}))
        else:
            g = p.create_graphics(p.width, p.height)
            g.image(_photo(cfg.get("photo_name", "pearl-earring")), 0, 0, p.width, p.height, fit="cover")
            do(g, paper=fields, **cfg["photo"])

    return prog


def zoom(prog, cx, cy, inches=ZOOM_IN):
    """A close-up: the region ``inches`` wide centered at (cx, cy) (fractions of the
    cell) rendered at PX pixels across."""
    w, h = inches * 72, inches * 72 * CELL_H / CELL_W
    x, y = cx * CELL_W * 72 - w / 2, cy * CELL_H * 72 - h / 2
    return dd.render(prog, density=PX / w, region=(x, y, w, h), facts=False).layer


def full(prog, props=None):
    return dd.render(prog, props, width=PX, facts=False).layer


def processes():
    cells, labels = [], []
    for proc in PROCESSES:
        shapes, typ, photo = card(proc, "shapes"), card(proc, "type"), card(proc, "photo")
        cells += [full(shapes), full(typ), full(photo), zoom(shapes, 0.47, 0.45), zoom(typ, 0.2, 0.36),
                  zoom(photo, 0.5, 0.36)]
        labels += [f"{proc}: shapes", "type", "photograph", "shapes, 4x", "type, 4x", "photograph, 4x"]
    return grid(cells, labels, cols=6, cell=(PX, int(PX * CELL_H / CELL_W)),
                title="Processes: the same shapes, type and photograph, each on its usual stock",
                row_labels=PROCESSES)


@dd.program(size=(f"{CELL_W}in", f"{CELL_H}in"))
def two_color(p, misregister: float = 0.0, seed: int = 11):
    """A two-color riso design whose plates are meant to fit: a pink fill inside a
    blue keyline, and blue type knocked out of a pink band."""
    p.paper("recycled")
    fields = dd.paper_sheet("recycled", like=p)
    w, h = p.width, p.height
    mis = f"{misregister}mm"
    fill, line = _art(p), p.create_graphics(w, h)
    fill.circle(w * 0.27, h * 0.45, h * 0.62)
    fill.rect(w * 0.52, h * 0.18, w * 0.42, h * 0.27)
    line.no_fill()
    line.stroke(0)
    line.stroke_weight(h * 0.025)
    line.circle(w * 0.27, h * 0.45, h * 0.62)
    line.no_stroke()
    line.fill(0)
    for k in range(4):
        line.rect(w * 0.52, h * (0.55 + k * 0.09), w * (0.42 - k * 0.07), h * 0.035)
    line.text_font("sans")
    line.text_weight(900)
    line.text_size(h * 0.17)
    line.text("RISO", w * 0.56, h * 0.385)
    p.riso(fill, ink="pink", misregister=mis, paper=fields)
    p.riso(line, ink="blue", misregister=mis, paper=fields)


def registration():
    cells, labels = [], []
    for mm in [0.0, 0.2, 0.45, 0.8, 1.4, 2.5]:
        cells.append(full(two_color, {"misregister": mm}))
        labels.append(f"riso, misregister {mm} mm")
    for mm in [0.0, 0.05, 0.12, 0.25, 0.5, 1.0]:
        cells.append(zoom(card("offset_print", "photo", photo=dict(misregister=f"{mm}mm", lpi=85, seed=5)),
                          0.5, 0.36, inches=1.5))
        labels.append(f"offset, misregister {mm} mm")
    return grid(cells, labels, cols=6, cell=(PX, int(PX * CELL_H / CELL_W)),
                title="Registration error: each plate drifts and turns at random, up to the given distance")


RISO_INKS = ["yellow", "orange", "red", "pink", "purple", "aqua", "teal", "blue", "green", "black"]


@dd.program(size=("6in", "6in"))
def overprint_chart(p, seed: int = 3):
    """Each riso ink as a row (full strength fading to a 20% tint), then each again
    as a column on top, so every crossing shows the two inks' overprint."""
    p.paper("cardstock")
    fields = dd.paper_sheet("cardstock", like=p)
    n = len(RISO_INKS)
    m = p.width * 0.14
    cell = (p.width - m - p.width * 0.02) / n
    xx = np.linspace(0.0, 1.0, 256, dtype=np.float32)[None, :]
    for i, ink in enumerate(RISO_INKS):
        g = p.create_graphics(p.width, p.height)
        ramp = np.zeros((8, 256, 4), np.float32)
        ramp[..., 3] = 1.0 - 0.8 * xx
        g.image(ramp, m, m + i * cell + cell * 0.12, n * cell, cell * 0.76)
        p.riso(g, ink=ink, misregister=0, paper=fields, seed=3 + i)
    for j, ink in enumerate(RISO_INKS):
        g = _art(p)
        g.rect(m + j * cell + cell * 0.3, m * 0.9, cell * 0.4, n * cell + m * 0.1)
        p.riso(g, ink=ink, misregister=0, paper=fields, seed=40 + j)
    p.fill(60)
    p.no_stroke()
    p.text_font("sans")
    p.text_size(cell * 0.2)
    for i, ink in enumerate(RISO_INKS):
        p.text_align("right", "center")
        p.text(ink, m - cell * 0.1, m + (i + 0.5) * cell)
        p.text_align("center", "baseline")
        p.text(ink, m + (i + 0.5) * cell, m * 0.8)


def overprint():
    big = 1080
    return grid([dd.render(overprint_chart, width=big, facts=False).layer,
                 dd.render(riso_poster, width=big, facts=False).layer,
                 dd.render(riso_poster, density=big / (2.0 * 72), region=(3.4 * 72, 1.6 * 72, 2.0 * 72, 2.0 * 72),
                           facts=False).layer],
                ["overprint chart: rows printed first, columns over them",
                 "two-color riso of a photograph, inks chosen automatically", "the same, 4x"],
                cols=3, cell=big, title="Riso inks")


def _ramp_program(**kw):
    @dd.program(size=("1in", "0.66in"))
    def prog(p, seed: int = 2):
        ramp = np.ones((8, 512, 4), np.float32)
        ramp[..., :3] = np.linspace(0.98, 0.02, 512, dtype=np.float32)[None, :, None]
        p.image(ramp, 0, 0, p.width, p.height)
        p.halftone(**kw)

    return prog


def _photo_detail(process, name="pearl-earring", at=(0.52, 0.47), zoom=4.0, **kw):
    """A small piece of a photograph, ``at`` (fractions of the photo) in the middle,
    printed by ``process`` (or the halftone filter)."""

    @dd.program(size=("1in", "0.66in"))
    def prog(p, seed: int = 2):
        stock = {"newsprint": "newsprint", "riso": "recycled"}.get(process, "hot_press")
        if process != "halftone":
            p.paper(stock)
        fields = stock if process != "halftone" else None
        g = p.create_graphics(p.width, p.height)
        s = p.width * zoom
        g.image(_photo(name), p.width / 2 - at[0] * s, p.height / 2 - at[1] * s, s, s)
        if process == "halftone":
            p.image(g, 0, 0)
            p.halftone(**kw)
        else:
            getattr(p, process)(g, paper=fields, **kw)

    return prog


def halftones():
    cells, labels = [], []
    for dot in ["round", "ellipse", "square", "diamond", "line"]:
        cells.append(full(_ramp_program(lpi=30, dot=dot, paper="white")))
        labels.append(f"{dot} dot, 30 lpi")
    cells.append(full(_ramp_program(lpi=30, screen="stochastic", paper="white")))
    labels.append("stochastic screen")
    for label, proc, kw in [("CMYK rosette, 50 lpi", "halftone", dict(mode="cmyk", lpi=50)),
                            ("offset, 150 lpi", "offset_print", {}),
                            ("newsprint, 75 lpi", "newsprint", {}),
                            ("riso grain, orange and blue", "riso", dict(ink=["orange", "blue"])),
                            ("photocopy toner", "photocopy", {}),
                            ("earth, CMYK 60 lpi", "halftone", dict(mode="cmyk", lpi=60, name="blue-marble",
                                                                    at=(0.5, 0.5), zoom=1.2))]:
        extra = {k: kw.pop(k) for k in ("name", "at", "zoom") if k in kw}
        cells.append(full(_photo_detail(proc, **extra, **kw)))
        labels.append(label)
    return grid(cells, labels, cols=6, cell=(PX, int(PX * 0.66)), title="Halftones and grain at high density")


def _letterpress(depth, light, ink, word="Impress", stock="cotton_rag", **kw):
    @dd.program(size=("3in", "1.5in"))
    def prog(p, seed: int = 4):
        p.paper(stock, light_angle=light, light_strength=0.8)
        fields = dd.paper_sheet(stock, light_angle=light, light_strength=0.8, like=p)
        big = p.text_field(word, p.width * 0.06, p.height * 0.62, font_size=p.height * 0.5, font="serif", weight=700)
        small = p.text_field("PRESSED INTO SOFT COTTON", p.width * 0.065, p.height * 0.86, font_size=p.height * 0.085,
                             font="sans", weight=600, tracking=0.12)
        for art in (big, small):
            p.letterpress(art, ink=ink, deboss=depth, light_angle=light, paper=fields, **kw)

    return prog


def letterpress():
    specs = [
        ("inked, 0.12 mm deep, light from the upper left", dict(depth="0.12mm", light="-135deg", ink="black")),
        ("inked, 0.3 mm deep, light from the left", dict(depth="0.3mm", light="180deg", ink="navy")),
        ("kiss impression, no deboss", dict(depth=0, light="-135deg", ink="red")),
        ("blind deboss, 0.3 mm, light from the top", dict(depth="0.3mm", light="-90deg", ink="white", opacity=0.0,
                                                          strength=0.0)),
        ("0.4 mm into handmade paper, light from the upper right", dict(depth="0.4mm", light="-45deg", ink="teal",
                                                                         stock="handmade")),
        ("0.3 mm, 4x", None),
    ]
    big = 1080
    cells, labels = [], []
    for label, kw in specs:
        if kw is None:
            prog = _letterpress("0.3mm", "180deg", "navy")
            w = 0.75 * 72
            cells.append(dd.render(prog, density=big / w, region=(0.15 * 72, 0.3 * 72, w, w / 2), facts=False).layer)
        else:
            kw = dict(kw)
            prog = _letterpress(kw.pop("depth"), kw.pop("light"), kw.pop("ink"), **kw)
            cells.append(dd.render(prog, width=big, facts=False).layer)
        labels.append(label)
    return grid(cells, labels, cols=3, cell=(big, big // 2), title="Letterpress pressed into soft paper, raking light")


def sheet():
    from PIL import Image

    sections = [processes(), registration(), overprint(), halftones(), letterpress()]
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out


# ---------------------------------------------------------------------------
# Sweeps and benchmarks: processes print the standard shapes as one plate.

_SHAPES = None


def _shapes_field():
    global _SHAPES
    if _SHAPES is None:
        a = inputs.shapes(512).numpy()[..., 3].copy()
        _SHAPES = dd.Field(a, extent=(0.0, 0.0, inputs.DOC, inputs.DOC))
    return _SHAPES


class _Args(dict):
    """ARGS, built on first use so importing the module stays cheap."""

    def get(self, op, default=None):
        if op in PROCESSES:
            return {"art": _shapes_field()}
        return super().get(op, default)


ARGS = _Args()
INPUTS = {"separate": "pearl-earring", "halftone": "pearl-earring"}
TARGETS = {**{p: 60.0 for p in PROCESSES}, "halftone": 60.0, "separate": 100.0}


@dd.program(size=("8in", "8in"))
def offset_photo(p, seed: int = 1):
    """A photograph printed in four process plates."""
    g = p.create_graphics(p.width, p.height)
    g.image(_photo(), 0, 0, p.width, p.height)
    p.background(250)
    p.offset_print(g)


@dd.program(size=("8in", "8in"))
def riso_poster(p, seed: int = 1):
    """A two-color riso of a photograph on recycled stock, inks chosen automatically,
    with a line of type in a third ink on the bare paper below it."""
    p.paper("recycled")
    fields = dd.paper_sheet("recycled", like=p)
    w, h = p.width, p.height
    g = p.create_graphics(w, h)
    g.image(_photo("blue-marble"), w * 0.14, h * 0.06, w * 0.72, w * 0.72)
    p.riso(g, paper=fields)
    t = p.text_field("THE BLUE MARBLE", w / 2, h * 0.93, font_size=h * 0.085, font="sans", weight=900, align="center")
    p.riso(t, ink="orange", paper=fields)


PROGRAMS = {"offset_photo": offset_photo, "riso_poster": riso_poster}
