"""Relief: one relief under a sweep of lights, every profile, blind emboss and
deboss of type and ornaments on real papers, every foil on light and dark stock
with close-ups, and spot gloss over print."""

import math

import numpy as np
from _common import dd, grid, inputs
from PIL import Image

from doodla.sheets import INCH, call

TITLE = "relief"

# ---------------------------------------------------------------------------
# Benchmark and sweep inputs: type over the standard 1000-unit document.

_DOC = dd.Layer(1000.0, 1000.0, density=1.024)
_WORD = dd.text_field("Relief", x=500, y=600, font_size=300, align="center", font="display", like=_DOC)
_HEIGHT = call("relief_height", None, like=_DOC, shape=_WORD, profile="round")

ARGS = {
    "relief": {"height": _HEIGHT},
    "relief_height": {"shape": _WORD},
    "emboss": {"shape": _WORD},
    "deboss": {"shape": _WORD},
    "foil": {"shape": _WORD},
    "spot_gloss": {"shape": _WORD},
    "chrome": {"shape": _WORD},
    "plastic": {"shape": _WORD},
    "enamel": {"shape": _WORD},
    "inflate": {"shape": _WORD},
    "gel": {"shape": _WORD},
    "holo_foil": {"shape": _WORD},
    "wax_seal": {"design": dd.text_field("R", x=500, y=500, font_size=420, align="center", valign="center", like=_DOC)},
    "clay": {"shape": _WORD},
}
TARGETS = {
    "relief": 40.0,
    "relief_height": 40.0,
    "emboss": 80.0,
    "deboss": 80.0,
    "foil": 100.0,
    "spot_gloss": 100.0,
    "chrome": 150.0,
    "plastic": 150.0,
    "enamel": 200.0,
    "inflate": 250.0,
    "gel": 250.0,
    "holo_foil": 150.0,
    "wax_seal": 250.0,
    "clay": 300.0,
}


@dd.program(size=("3.5in", "2in"))
def card(p, name: str = "Ada Lin", metal: str = "gold"):
    """A business card: the name foil stamped, a blind embossed rule and seal."""
    p.paper("cotton_rag", color="#f3efe6")
    sheet = dd.paper_sheet("cotton_rag", color="#f3efe6", like=p)
    w, h = p.width, p.height
    name_f = p.text_field(name, w / 2, h * 0.52, font_size=h * 0.2, align="center", font="serif")
    p.foil(name_f, metal=metal, paper=sheet)
    seal = p.text_field("A", w / 2, h * 0.3, font_size=h * 0.2, align="center", font="display", weight=800)
    p.emboss(seal)


PROGRAMS = {"card": card}

# ---------------------------------------------------------------------------
# Helpers


def sheet_of(stock: str, w_in: float, h_in: float, px: int, tone=None, seed: int = 3) -> dd.Layer:
    """A sheet of real paper w_in x h_in inches, px pixels on its long edge."""
    lay = dd.Layer(w_in * INCH, h_in * INCH, density=px / (max(w_in, h_in) * INCH))
    kw = {"color": tone} if tone is not None else {}
    call("paper", lay, stock=stock, seed=seed, **kw)
    fields = dd.paper_sheet(stock=stock, seed=seed, like=lay, **kw)
    _LAST[:] = [lay, fields["relative_height"]]
    return lay


#: The most recent sheet made by sheet_of and its surface height.
_LAST: list = [None, None]


def height_of(lay: dd.Layer) -> dd.Field | None:
    """The surface height of the sheet most recently made by sheet_of, if `lay` is it."""
    return _LAST[1] if _LAST[0] is lay else None


def tooth(lay: dd.Layer) -> dict:
    """The height= argument for foil on the sheet just made by sheet_of."""
    h = height_of(lay)
    return {"height": h} if h is not None else {}


def plain(w_in: float, h_in: float, px: int, color) -> dd.Layer:
    """A plain, flat ground (for lighting studies where paper texture would distract)."""
    lay = dd.Layer(w_in * INCH, h_in * INCH, density=px / (max(w_in, h_in) * INCH))
    a = np.ones((lay.size[1], lay.size[0], 4), np.float32)
    a[..., :3] = color
    return dd.Layer.from_numpy(a, density=lay.density)


def words(lay: dd.Layer, text: str, size_in: float, font: str = "serif", dy: float = 0.0, **kw) -> dd.Field:
    """Coverage of centered type on the layer's grid; size in inches."""
    x0, y0, w, h = lay.extent
    return dd.text_field(
        text, x=x0 + w / 2, y=y0 + h / 2 + dy * INCH, font_size=size_in * INCH, align="center", valign="center",
        font=font, like=lay, **kw,
    )


def _supersample(fn, lay: dd.Layer, ss: int = 4) -> dd.Field:
    """Coverage of the region where fn(u, v) is true, u and v in -1..1 across the
    layer's shorter side, box-filtered."""
    w, h = lay.size
    s = min(w, h)
    yy, xx = np.mgrid[0 : h * ss, 0 : w * ss].astype(np.float32)
    u = ((xx + 0.5) / ss - w / 2) / (s / 2)
    v = ((yy + 0.5) / ss - h / 2) / (s / 2)
    cov = fn(u, v).astype(np.float32).reshape(h, ss, w, ss).mean((1, 3))
    return dd.Field(cov, extent=lay.extent)


def rosette(lay: dd.Layer, scale: float = 0.85) -> dd.Field:
    """A rosette: eight pointed petals around a boss, inside a beaded ring."""

    def fn(u, v):
        r = np.hypot(u, v) / scale
        t = np.arctan2(v, u)
        # Petals: lens shapes that taper to points, with gaps between them.
        c = np.abs(np.cos(4 * t))
        petals = (r > 0.2) & (r < 0.2 + 0.52 * c**1.6)
        inner = (r > 0.33) & (r < 0.2 + 0.52 * c**1.6 - 0.08)
        boss = r < 0.14
        ring = (r > 0.86) & (r < 0.92)
        k = np.round(t / (2 * np.pi / 32)) * (2 * np.pi / 32)
        beads = np.hypot(u / scale - 0.79 * np.cos(k), v / scale - 0.79 * np.sin(k)) < 0.035
        return (petals & ~inner) | boss | ring | beads

    return _supersample(fn, lay)


def laurel(lay: dd.Layer, scale: float = 0.8) -> dd.Field:
    """Two sprays of leaves curving round into a wreath."""

    def fn(u, v):
        out = np.zeros(u.shape, bool)
        for side in (-1, 1):
            for i in range(8):
                a = math.radians(78 - i * 20) if side > 0 else math.radians(102 + i * 20)
                cx, cy = scale * 0.8 * math.cos(a), scale * 0.8 * math.sin(a)
                ang = a + side * math.pi / 2 + side * 0.5
                du, dv = u - cx, v - cy
                ca, sa = math.cos(ang), math.sin(ang)
                p, q = du * ca + dv * sa, -du * sa + dv * ca
                for off in (1, -1):
                    pp, qq = p, q - off * 0.07 * scale
                    out |= (pp / (0.13 * scale)) ** 2 + (qq / (0.05 * scale)) ** 2 < 1
        r = np.hypot(u, v)
        stem = (np.abs(r - 0.8 * scale) < 0.012 * scale) & (v > -0.45 * scale)
        return out | stem

    return _supersample(fn, lay)


def seal(lay: dd.Layer, letter: str = "M", font: str = "display") -> dd.Field:
    """A monogram in a double ring, the classic stationery seal."""

    def ring(u, v):
        r = np.hypot(u, v)
        return ((r > 0.84) & (r < 0.92)) | ((r > 0.76) & (r < 0.78))

    a = _supersample(ring, lay).numpy()
    x0, y0, w, h = lay.extent
    t = dd.text_field(
        letter, x=x0 + w / 2, y=y0 + h / 2, font_size=min(w, h) * 0.62, align="center", valign="center", font=font,
        like=lay,
    ).numpy()
    return dd.Field(np.maximum(a, t), extent=lay.extent)


def star(lay: dd.Layer, points: int = 5, scale: float = 0.85) -> dd.Field:
    def fn(u, v):
        r = np.hypot(u, v) / scale
        t = np.arctan2(v, u) + math.pi / 2
        c = math.cos(math.pi / points)
        k = c / np.cos((t % (2 * math.pi / points)) - math.pi / points)
        return r < 0.45 + 0.55 * (k - c) / (1 - c)

    return _supersample(fn, lay)


def ink(lay: dd.Layer, cov: dd.Field, color) -> dd.Layer:
    """Prints flat ink (multiplied into the sheet) in the shape of `cov`."""
    a = lay.numpy()
    c = cov.numpy()[..., None]
    a[..., :3] = a[..., :3] * (1 - c) + a[..., :3] * np.asarray(color, np.float32) * c
    return dd.Layer.from_numpy(a, density=lay.density)


def crop(lay: dd.Layer, x: float, y: float, w: float, h: float) -> np.ndarray:
    """A fractional crop of a layer (for close-ups)."""
    a = lay.numpy()
    H, W = a.shape[:2]
    return a[int(y * H) : int((y + h) * H), int(x * W) : int((x + w) * W)]


# ---------------------------------------------------------------------------
# Sections


def lighting(px):
    """One relief under different lights."""
    cells, labels = [], []
    base = plain(2.4, 2.4, px, (0.80, 0.78, 0.74))
    orn = rosette(base)
    h = call("relief_height", None, like=base, shape=orn, profile="pillow", width="1.6mm", depth="0.7mm", inch=INCH)
    for deg in range(-180, 180, 45):
        lay = base.copy()
        call("relief", lay, height=h, light_angle=f"{deg}deg", inch=INCH)
        cells.append(lay)
        labels.append(f"light from {deg}°")
    for deg in (8, 20, 35, 55, 80):
        lay = base.copy()
        call("relief", lay, height=h, light_elevation=f"{deg}deg", inch=INCH)
        cells.append(lay)
        labels.append(f"elevation {deg}°")
    extras = [
        ("warm key, blue ambient", dict(light_color="#ffc080", ambient_color="#7090e0", ambient=0.45,
                                        light_elevation="25deg")),
        ("positioned light, top left", dict(light_position=(0.1 * INCH, 0.1 * INCH, 1.2 * INCH))),
        ("no shadow, no occlusion", dict(shadow=0.0, occlusion=0.0)),
        ("deep shadow and occlusion", dict(shadow=1.0, occlusion=0.9, light_elevation="15deg")),
        ("strength 2.5", dict(strength=2.5)),
    ]
    for lab, kw in extras:
        lay = base.copy()
        call("relief", lay, height=h, inch=INCH, **kw)
        cells.append(lay)
        labels.append(lab)
    red = plain(2.4, 2.4, px, (0.55, 0.08, 0.07))
    call("relief", red, height=h, specular=1.2, gloss=0.8, inch=INCH)
    cells.append(red)
    labels.append("glossy lacquer")
    grn = plain(2.4, 2.4, px, (0.12, 0.30, 0.22))
    call("relief", grn, height=h, specular=0.5, gloss=0.5, keep_flat=False, light_elevation="50deg", inch=INCH)
    cells.append(grn)
    labels.append("keep_flat off")
    extra = [
        ("soft: ambient 0.75", base, dict(height=h, ambient=0.75)),
        ("red light from below", base, dict(height=h, light_angle="90deg", light_color="#ff6050", light_elevation="20deg")),
    ]
    for lab, ground, kw in extra:
        lay = ground.copy()
        call("relief", lay, inch=INCH, **kw)
        cells.append(lay)
        labels.append(lab)
    art = plain(2.4, 2.4, px, (0.97, 0.95, 0.90))
    art = ink(art, _supersample(lambda u, v: ((u - v) * 5) % 2 < 1, art), (0.15, 0.55, 0.60))
    call("relief", art, height=h, inch=INCH)
    cells.append(art)
    labels.append("relief over printed stripes")
    sheet = sheet_of("handmade", 2.4, 2.4, px, seed=5)
    flat = plain(2.4, 2.4, px, (0.85, 0.83, 0.79))
    call("relief", flat, height=height_of(sheet), strength=3.0, light_elevation="20deg", inch=INCH)
    cells.append(flat)
    labels.append("a paper's height field, raking light")
    return grid(cells, labels, cols=6, cell=px, title="Relief lighting: one rosette, light angle, elevation, color")


def profiles(px):
    cells, labels = [], []
    base = plain(2.4, 2.4, int(px * 1.5), (0.78, 0.76, 0.72))
    shape = words(base, "Rg", 1.4, font="display", dy=-0.05, weight=800)
    widths = {"chisel": "2mm", "pillow": "2mm", "ridge": "0.7mm"}
    for prof in ("flat", "round", "chisel", "pillow", "ridge", "cove"):
        h = call("relief_height", None, like=base, shape=shape, profile=prof, width=widths.get(prof, "1.2mm"),
                 depth="0.6mm", inch=INCH)
        lay = base.copy()
        call("relief", lay, height=h, light_elevation="30deg", inch=INCH)
        cells.append(lay)
        labels.append(prof)
    h = call("relief_height", None, like=base, shape=shape, profile="chisel", width="2mm", depth="-0.6mm", inch=INCH)
    lay = base.copy()
    call("relief", lay, height=h, light_elevation="30deg", inch=INCH)
    cells.append(lay)
    labels.append("chisel, carved in (negative depth)")
    h = call("relief_height", None, like=base, shape=shape, profile="pillow", width="2mm", depth="0.6mm", inch=INCH)
    cells.append(h)
    labels.append("the pillow height field")
    return grid(cells, labels, cols=4, cell=int(px * 1.5),
                title="Profiles: relief_height(shape, profile=...) lit by relief()")


PAPERS = [
    ("cotton rag", "cotton_rag", None),
    ("bright card", "cardstock", "#f6f5f1"),
    ("laid", "laid", None),
    ("kraft", "kraft", None),
    ("handmade", "handmade", None),
    ("gray blue card", "cardstock", "#7d8fa3"),
    ("black card", "cardstock", "#1d1d20"),
    ("linen", "linen", None),
]


def blind(px):
    cells, labels = [], []
    for i, (lab, stock, tone) in enumerate(PAPERS):
        lay = sheet_of(stock, 2.4, 2.4, px, tone, seed=10 + i)
        call("emboss", lay, shape=words(lay, "Ivy", 0.95, font="serif", weight=600), inch=INCH)
        cells.append(lay)
        labels.append(f"emboss, {lab}")
        lay = sheet_of(stock, 2.4, 2.4, px, tone, seed=20 + i)
        orn = laurel(lay) if i % 2 else rosette(lay)
        call("deboss", lay, shape=orn, inch=INCH)
        cells.append(lay)
        labels.append(f"deboss, {lab}")
    lay = sheet_of("cotton_rag", 2.4, 2.4, px, seed=31)
    call("emboss", lay, shape=seal(lay, "A"), profile="round", inch=INCH)
    cells.append(lay)
    labels.append("seal, round profile")
    lay = sheet_of("cardstock", 2.4, 2.4, px, "#f6f5f1", seed=32)
    call("deboss", lay, shape=seal(lay, "B"), depth="0.5mm", light_elevation="20deg", inch=INCH)
    cells.append(lay)
    labels.append("deep deboss, low light")
    big = sheet_of("cotton_rag", 0.8, 0.8, px, seed=33)
    call("emboss", big, shape=words(big, "Ivy", 0.34, font="serif", weight=600), inch=INCH)
    cells.append(big)
    labels.append("close-up, 0.8 inch")
    big = sheet_of("cotton_rag", 0.8, 0.8, px, seed=34)
    call("deboss", big, shape=words(big, "Ivy", 0.34, font="serif", weight=600), inch=INCH)
    cells.append(big)
    labels.append("deboss close-up")
    lay = sheet_of("cotton_rag", 2.4, 2.4, px, seed=35)
    call("emboss", lay, shape=laurel(lay), profile="pillow", width="0.8mm", inch=INCH)
    cells.append(lay)
    labels.append("laurel, pillow profile")
    lay = sheet_of("cardstock", 2.4, 2.4, px, "#ece6da", seed=36)
    border = _supersample(lambda u, v: (np.maximum(np.abs(u), np.abs(v)) > 0.86) & (np.maximum(np.abs(u), np.abs(v)) < 0.88), lay)
    call("emboss", lay, shape=border, profile="ridge", width="0.5mm", inch=INCH)
    call("deboss", lay, shape=words(lay, "No. 7", 0.5, font="serif", weight=600), inch=INCH)
    cells.append(lay)
    labels.append("ridge border, debossed type")
    lay = sheet_of("cotton_rag", 2.4, 2.4, px, seed=37)
    call("emboss", lay, shape=rosette(lay), light_elevation="12deg", inch=INCH)
    cells.append(lay)
    labels.append("raking light, 12°")
    lay = sheet_of("cardstock", 2.4, 2.4, px, "#1f3554", seed=38)
    s_ = seal(lay, "D")
    call("deboss", lay, shape=s_, depth="0.4mm", inch=INCH)
    call("foil", lay, shape=s_, metal="gold", deboss="0.3mm", inch=INCH, **tooth(lay))
    cells.append(lay)
    labels.append("deboss and gold foil together")
    main = grid(cells, labels, cols=6, cell=px, title="Blind emboss and deboss on real papers")

    # High-resolution studio close-ups: stationery monograms, typography, and botanical crests.
    cw, ch = 2 * px, int(1.25 * px)
    close_cells, close_labels = [], []

    # 1. Cotton rag: blind-embossed monogram seal and serif typography.
    lay = sheet_of("cotton_rag", 2.0, 1.25, cw, seed=101)
    emblem = _supersample(
        lambda u, v: (
            (np.hypot(u + 0.56, v) > 0.56) & (np.hypot(u + 0.56, v) < 0.61)
            | (np.hypot(u + 0.56, v) > 0.49) & (np.hypot(u + 0.56, v) < 0.515)
        ),
        lay,
    ).numpy()
    x0, y0, w, h = lay.extent
    mono = dd.text_field(
        "M", x=x0 + w * 0.325, y=y0 + h * 0.50, font_size=h * 0.44, align="center", valign="center", font="display",
        like=lay,
    ).numpy()
    title = dd.text_field(
        "ATELIER", x=x0 + w * 0.72, y=y0 + h * 0.45, font_size=h * 0.16, align="center", valign="center", font="serif",
        weight=600, like=lay,
    ).numpy()
    sub = dd.text_field(
        "Est. 1894", x=x0 + w * 0.72, y=y0 + h * 0.63, font_size=h * 0.11, align="center", valign="center", font="serif",
        like=lay,
    ).numpy()
    call("emboss", lay, shape=dd.Field(np.maximum.reduce([emblem, mono, title, sub]), extent=lay.extent), inch=INCH)
    close_cells.append(lay)
    close_labels.append("cotton rag: blind-embossed monogram & serif")

    # 2. Laid paper: letterpress-debossed botanical crest and monogram.
    lay = sheet_of("laid", 2.0, 1.25, cw, seed=102)
    wreath = laurel(lay, scale=0.86).numpy()
    x0, y0, w, h = lay.extent
    crest_m = dd.text_field(
        "V", x=x0 + w * 0.50, y=y0 + h * 0.48, font_size=h * 0.44, align="center", valign="center", font="serif",
        weight=600, like=lay,
    ).numpy()
    call("deboss", lay, shape=dd.Field(np.maximum(wreath, crest_m), extent=lay.extent), depth="0.42mm", inch=INCH)
    close_cells.append(lay)
    close_labels.append("laid: letterpress-debossed botanical crest")

    # 3. Dark matte cardstock: blind-embossed botanical rosette and debossed monogram.
    lay = sheet_of("cardstock", 2.0, 1.25, cw, "#1d222b", seed=103)
    x0, y0, w, h = lay.extent
    rule = _supersample(
        lambda u, v: (np.maximum(np.abs(u) / 1.48, np.abs(v) / 0.86) > 0.94)
        & (np.maximum(np.abs(u) / 1.48, np.abs(v) / 0.86) < 0.975),
        lay,
    ).numpy()
    left_rose = _supersample(
        lambda u, v: (
            (lambda r, t: (
                ((r > 0.16) & (r < 0.16 + 0.44 * np.abs(np.cos(4 * t)) ** 1.6))
                & ~((r > 0.27) & (r < 0.16 + 0.44 * np.abs(np.cos(4 * t)) ** 1.6 - 0.065))
                | (r < 0.11)
                | ((r > 0.66) & (r < 0.71))
            ))(np.hypot(u + 0.56, v), np.arctan2(v, u + 0.56))
        ),
        lay,
    ).numpy()
    right_word = dd.text_field(
        "Noir", x=x0 + w * 0.72, y=y0 + h * 0.46, font_size=h * 0.27, align="center", valign="center", font="serif",
        weight=600, like=lay,
    ).numpy()
    right_sub = dd.text_field(
        "PRESS", x=x0 + w * 0.72, y=y0 + h * 0.66, font_size=h * 0.11, align="center", valign="center", font="serif",
        like=lay,
    ).numpy()
    call("emboss", lay, shape=dd.Field(np.maximum(rule, left_rose), extent=lay.extent), inch=INCH)
    call("deboss", lay, shape=dd.Field(np.maximum(right_word, right_sub), extent=lay.extent), depth="0.40mm", inch=INCH)
    close_cells.append(lay)
    close_labels.append("dark cardstock: matte emboss crest & debossed type")

    closeups = grid(close_cells, close_labels, cols=3, cell=(cw, ch), title="Blind press close-ups, 2 inches wide")
    return [main, closeups]


METALS = ["gold", "silver", "rose_gold", "copper", "bronze", "pewter"]


def foils(px):
    sections = []
    cells, labels = [], []
    for i, m in enumerate(METALS):
        lay = sheet_of("cotton_rag", 2.4, 2.4, px, "#f3efe6", seed=40 + i)
        call("foil", lay, shape=words(lay, "Gilt", 0.85, font="display"), metal=m, inch=INCH, **tooth(lay))
        cells.append(lay)
        labels.append(f"{m}, cream rag")
        lay = sheet_of("cardstock", 2.4, 2.4, px, "#18191d", seed=50 + i)
        call("foil", lay, shape=seal(lay, "M"), metal=m, inch=INCH, **tooth(lay))
        cells.append(lay)
        labels.append(f"{m}, black card")
    sections.append(grid(cells, labels, cols=6, cell=px, title="Foil: every metal on light and dark stock"))

    cells, labels = [], []
    for col, name, stock, tone in (
        ("#1f4fb8", "blue", "cotton_rag", "#f3efe6"),
        ("#b81f2e", "red", "laid", None),
        ("#1f7a4c", "green", "kraft", None),
        ("#121212", "black", "cotton_rag", "#f3efe6"),
        ("#f4f2ee", "white", "cardstock", "#1f3554"),
        ("#7a2a8a", "violet", "cotton_rag", "#e8e2d4"),
    ):
        lay = sheet_of(stock, 2.4, 2.4, px, tone, seed=60)
        call("foil", lay, shape=seal(lay, "C"), color=col, inch=INCH, **tooth(lay))
        cells.append(lay)
        labels.append(f"{name} foil")
    for fin in ("mirror", "bright", "satin", "matte"):
        lay = sheet_of("cotton_rag", 2.4, 2.4, px, "#20302b", seed=61)
        call("foil", lay, shape=seal(lay, "F"), finish=fin, inch=INCH, **tooth(lay))
        cells.append(lay)
        labels.append(f"gold, {fin}")
    for env in ("studio", "softbox", "window", "dark", "sky"):
        lay = sheet_of("cardstock", 2.4, 2.4, px, "#232326", seed=62)
        call("foil", lay, shape=star(lay), metal="silver", environment=env, inch=INCH, **tooth(lay))
        cells.append(lay)
        labels.append(f"silver, {env}")
    for wear in (0.4, 1.0):
        lay = sheet_of("kraft", 2.4, 2.4, px, seed=63)
        call("foil", lay, shape=seal(lay, "W"), wear=wear, seed=4, inch=INCH, **tooth(lay))
        cells.append(lay)
        labels.append(f"gold on kraft, wear {wear}")
    lay = sheet_of("cardstock", 2.4, 2.4, px, "#141414", seed=64)
    call("foil", lay, shape=rosette(lay), metal="copper", sheen_angle="90deg", inch=INCH, **tooth(lay))
    cells.append(lay)
    labels.append("copper, studio turned 90°")
    sections.append(grid(cells, labels, cols=6, cell=px, title="Colored foils, finishes, environments, wear"))

    cells, labels = [], []
    lay = sheet_of("cotton_rag", 1.2, 0.6, 3 * px, "#f3efe6", seed=70)
    call("foil", lay, shape=words(lay, "Gold", 0.42, font="display"), wear=0.25, inch=INCH, **tooth(lay))
    cells.append(lay)
    labels.append("gold on cotton rag, a little wear")
    lay = sheet_of("cardstock", 1.2, 0.6, 3 * px, "#18191d", seed=71)
    call("foil", lay, shape=words(lay, "Silver", 0.34, font="display"), metal="silver", finish="satin", inch=INCH, **tooth(lay))
    cells.append(lay)
    labels.append("satin silver on black card")
    sections.append(grid(cells, labels, cols=2, cell=(3 * px, int(1.5 * px)), title="Close-ups, 1.2 inches wide"))
    return sections


def gloss(px):
    cells, labels = [], []
    photo = inputs.photo("pearl-earring", px, 2.4 * INCH)
    sg = photo.copy()
    call("spot_gloss", sg, shape=_supersample(lambda u, v: np.hypot(u + 0.05, v + 0.1) < 0.55, sg), inch=INCH)
    cells.append(sg)
    labels.append("spot gloss over a photo")
    lay = sheet_of("cardstock", 2.4, 2.4, px, "#111214", seed=80)
    call("spot_gloss", lay, shape=words(lay, "Gloss", 0.62, font="display"), inch=INCH)
    cells.append(lay)
    labels.append("gloss black on matte black")
    lay = sheet_of("cardstock", 2.4, 2.4, px, "#f6f5f1", seed=81)
    lay = ink(lay, _supersample(lambda u, v: np.abs(u) < 2, lay), (0.12, 0.18, 0.40))
    call("spot_gloss", lay, shape=rosette(lay), inch=INCH)
    cells.append(lay)
    labels.append("over navy ink")
    lay = sheet_of("cardstock", 2.4, 2.4, px, "#f6f5f1", seed=82)
    stripes = _supersample(lambda u, v: ((u + v) * 6) % 2 < 1, lay)
    lay = ink(lay, stripes, (0.95, 0.50, 0.12))
    call("spot_gloss", lay, shape=star(lay), inch=INCH)
    cells.append(lay)
    labels.append("over a printed pattern")
    lay = sheet_of("cardstock", 2.4, 2.4, px, "#f6f5f1", seed=83)
    lay = ink(lay, _supersample(lambda u, v: np.abs(u) < 2, lay), (0.62, 0.08, 0.10))
    call("spot_gloss", lay, shape=seal(lay, "S"), roughness=0.25, inch=INCH)
    cells.append(lay)
    labels.append("satin varnish, roughness 0.25")
    lay = sheet_of("cardstock", 2.4, 2.4, px, "#f6f5f1", seed=84)
    lay = ink(lay, _supersample(lambda u, v: np.abs(u) < 2, lay), (0.62, 0.08, 0.10))
    call("spot_gloss", lay, shape=seal(lay, "S"), thickness="0.15mm", environment="window", inch=INCH)
    cells.append(lay)
    labels.append("thick coat, window light")
    return grid(cells, labels, cols=6, cell=px, title="Spot gloss over print")


# ---------------------------------------------------------------------------
# Shaded materials: each on type and an emblem, light and dark grounds, a close-up.

LIGHT = ("cotton_rag", "#f3efe6")
DARK = ("cardstock", "#1b1c20")


def heart(lay: dd.Layer, scale: float = 0.8) -> dd.Field:
    def fn(u, v):
        x, y = u / scale, -v / scale + 0.15
        return (x * x + y * y - 0.45) ** 3 - x * x * y**3 * 1.2 < 0

    return _supersample(fn, lay)


def badge(lay: dd.Layer, letter: str = "A") -> dd.Field:
    """A round badge: a disc with a ring cut into it and a letter cut out."""

    def fn(u, v):
        r = np.hypot(u, v)
        return (r < 0.82) & ~((r > 0.66) & (r < 0.71))

    disc = _supersample(fn, lay).numpy()
    x0, y0, w, h = lay.extent
    t = dd.text_field(letter, x=x0 + w / 2, y=y0 + h / 2, font_size=min(w, h) * 0.5, align="center", valign="center",
                      font="display", weight=800, like=lay).numpy()
    return dd.Field(np.clip(disc - t, 0, 1), extent=lay.extent)


def paint(lay: dd.Layer, cov: dd.Field, color) -> dd.Layer:
    """Flat opaque color (as the artwork for an enamel pin) in the shape of `cov`."""
    a = lay.numpy()
    c = np.clip(cov.numpy(), 0, 1)[..., None]
    a[..., :3] = a[..., :3] * (1 - c) + np.asarray(color, np.float32) * c
    return dd.Layer.from_numpy(a, density=lay.density)


def ground(dark: bool, px: int, seed: int, w: float = 2.4, h: float = 2.4) -> dd.Layer:
    stock, tone = DARK if dark else LIGHT
    return sheet_of(stock, w, h, px, tone, seed=seed)


def material_section(px, title, op, cells_spec, close):
    """cells_spec: (label, dark, shape_fn, kwargs, prep) where prep(lay, shape) may
    paint artwork first; close: the same for the close-up, 1.2 x 0.6 inches."""
    cells, labels = [], []
    for i, (lab, dark, shape_fn, kw, prep) in enumerate(cells_spec):
        lay = ground(dark, px, seed=90 + i)
        shape = shape_fn(lay)
        if prep is not None:
            lay = prep(lay, shape)
        call(op, lay, inch=INCH, **({"shape": shape} if op != "wax_seal" else {"design": shape}), **kw)
        cells.append(lay)
        labels.append(lab)
    top = grid(cells, labels, cols=6, cell=px, title=title)
    lab, dark, shape_fn, kw, prep = close
    lay = ground(dark, 3 * px, seed=99, w=1.2, h=0.6)
    shape = shape_fn(lay)
    if prep is not None:
        lay = prep(lay, shape)
    call(op, lay, inch=INCH, **({"shape": shape} if op != "wax_seal" else {"design": shape}), **kw)
    bottom = grid([lay], [lab], cols=1, cell=(3 * px, int(1.5 * px)))
    return [top, bottom]


def _type(text, size=0.8, font="display", weight=800, dy=0.0):
    return lambda lay: words(lay, text, size, font=font, weight=weight, dy=dy)


def chrome(px):
    t = _type("Moto", 0.62)
    return material_section(px, "Chrome and polished metals: chrome(shape, metal=...)", "chrome", [
        ("chrome type, light", False, t, {}, None),
        ("chrome star, dark", True, star, {}, None),
        ("gold type, dark", True, t, {"metal": "gold"}, None),
        ("gold badge, light", False, badge, {"metal": "gold"}, None),
        ("brass badge, dark", True, badge, {"metal": "brass", "profile": "chisel", "bevel": "1.2mm"}, None),
        ("gunmetal star, light", False, star, {"metal": "gunmetal"}, None),
    ], ("close-up: chrome lettering", True, _type("Chrome", 0.3), {"bevel": "0.5mm"}, None))


def plastic(px):
    t = _type("Toy", 0.85, font="sans")
    return material_section(px, "Glossy plastic: plastic(shape, color=...)", "plastic", [
        ("red type, light", False, t, {}, None),
        ("yellow heart, dark", True, heart, {"color": "#f4c21a"}, None),
        ("blue type, dark", True, t, {"color": "#1f5fd6"}, None),
        ("green star, light", False, star, {"color": "#1fa25a", "profile": "pillow", "bevel": "3mm"}, None),
        ("white badge, dark", True, badge, {"color": "#f2f0ea"}, None),
        ("satin black type, light", False, t, {"color": "#202024", "gloss": 0.4}, None),
    ], ("close-up: glossy red", False, _type("Gloss", 0.32), {"bevel": "0.6mm"}, None))


def _pin_art(colors):
    """Artwork for a pin: bands of color across the shape."""

    def prep(lay, shape):
        h = lay.size[1]
        out = lay
        for k, col in enumerate(colors):
            band = np.zeros((h, lay.size[0]), np.float32)
            band[int(k * h / len(colors)) : int((k + 1) * h / len(colors))] = 1
            out = paint(out, dd.Field(band * shape.numpy(), extent=lay.extent), col)
        return out

    return prep


def _pin_star(lay, shape):
    """A star pin: a pale field with a red heart in the middle."""
    out = paint(lay, shape, (0.97, 0.93, 0.80))
    return paint(out, heart(lay, scale=0.32), (0.86, 0.16, 0.22))


def enamel(px):
    t = _type("Pin", 0.85)
    return material_section(px, "Enamel pins: enamel(outline) over flat-colored artwork", "enamel", [
        ("gold, soft enamel, light", False, t, {}, _pin_art([(0.93, 0.27, 0.33), (0.16, 0.42, 0.86)])),
        ("gold star, dark", True, star, {}, _pin_star),
        ("silver, hard enamel, dark", True, t, {"metal": "silver", "style": "hard"},
         _pin_art([(0.98, 0.78, 0.18), (0.10, 0.60, 0.45), (0.12, 0.14, 0.30)])),
        ("black nickel heart, light", False, heart, {"metal": "black_nickel"},
         _pin_art([(0.96, 0.45, 0.62), (0.98, 0.80, 0.86)])),
        ("rose gold badge, dark", True, badge, {"metal": "rose_gold"}, _pin_art([(0.40, 0.75, 0.90), (0.98, 0.95, 0.9)])),
        ("copper star, light", False, star, {"metal": "copper"}, _pin_art([(0.12, 0.30, 0.22), (0.95, 0.66, 0.20)])),
    ], ("close-up: soft enamel", False, _type("Pin", 0.4), {"rim": "0.35mm"},
        _pin_art([(0.93, 0.27, 0.33), (0.16, 0.42, 0.86)])))


def inflate(px):
    t = _type("Puff", 0.75, font="sans", weight=800)
    return material_section(px, "Inflated letterforms: inflate(shape, finish=...)", "inflate", [
        ("glossy pink type, light", False, t, {}, None),
        ("glossy star, dark", True, star, {"color": "#ffb020"}, None),
        ("matte blue type, dark", True, t, {"finish": "matte", "color": "#4a8dff"}, None),
        ("matte heart, light", False, heart, {"finish": "matte", "color": "#ff7a6a"}, None),
        ("metallic type, dark", True, t, {"finish": "metallic", "color": "#d8c0ff"}, None),
        ("metallic heart, light", False, heart, {"finish": "metallic", "color": "#ff4f8a"}, None),
    ], ("close-up: glossy balloon type", False, _type("Hi!", 0.42, font="sans"), {"color": "#30c0a0"}, None))


def _printed(lay, shape):
    """Printed stripes and type under a clear gel, so the refraction shows."""
    stripes = _supersample(lambda u, v: ((u * 0.8 + v * 0.3) * 7) % 2 < 1, lay)
    return ink(lay, stripes, (0.25, 0.35, 0.62))


def gel(px):
    t = _type("Gel", 0.85, font="sans")
    return material_section(px, "Clear gel and glass: gel(shape, tint_color=...)", "gel", [
        ("clear, over stripes", False, t, {}, _printed),
        ("aqua gel star, light", False, star, {"tint": "#3fb6ff"}, None),
        ("green gel star, dark", True, star, {"tint": "#52e07a", "saturation": 0.6}, None),
        ("ruby heart, over stripes", False, heart, {"tint": "#e0203a"}, _printed),
        ("clear glass badge, flat top", True, badge, {"profile": "round", "bevel": "1.5mm"}, None),
        ("frosted amber star", False, star, {"tint": "#ffa020", "frost": 0.6}, _printed),
    ], ("close-up: clear gel over print", False, _type("Clear", 0.3, font="sans"), {"tint": "#bfe8ff"}, _printed))


def holo(px):
    t = _type("Holo", 0.62)
    return material_section(px, "Holographic and iridescent foil: holo_foil(shape, style=..., pattern=...)", "holo_foil", [
        ("rainbow type, light", False, t, {}, None),
        ("rainbow mosaic star, dark", True, star, {"pattern": "mosaic"}, None),
        ("pearl type, dark", True, t, {"style": "pearl"}, None),
        ("oil-slick badge, light", False, badge, {"style": "oil"}, None),
        ("rainbow lines, dark", True, badge, {"pattern": "lines"}, None),
        ("sparkle heart, light", False, heart, {"pattern": "sparkle"}, None),
    ], ("close-up: rainbow mosaic", True, _type("Holo", 0.36), {"pattern": "mosaic", "cell": "0.3mm"}, None))


def wax(px):
    def letter(ch):
        return lambda lay: words(lay, ch, 0.95, font="serif", weight=700)

    def small_star(lay):
        return star(lay, scale=0.42)

    return material_section(px, "Wax seals: wax_seal(design=...)", "wax_seal", [
        ("red seal, light", False, letter("R"), {}, None),
        ("red star seal, dark", True, small_star, {}, None),
        ("navy seal, dark", True, letter("M"), {"color": "#1d2f5c", "irregular": 0.8}, None),
        ("gold wax, light", False, small_star, {"color": "#c99a3a", "gloss": 0.8}, None),
        ("forest green, light", False, letter("A"), {"color": "#1f4a33", "seed": 5}, None),
        ("black wax, dark", True, letter("B"), {"color": "#1a1a1c", "gloss": 0.9, "seed": 9}, None),
    ], ("close-up: pressed design", False, lambda lay: words(lay, "W", 0.3, font="serif", weight=700), {}, None))


def clay(px):
    t = _type("Clay", 0.7, font="sans")
    return material_section(px, "Clay and plasticine: clay(shape, color=...)", "clay", [
        ("terracotta type, light", False, t, {}, None),
        ("yellow star, dark", True, star, {"color": "#f2c230"}, None),
        ("blue type, dark", True, t, {"color": "#3f74d8"}, None),
        ("green heart, light", False, heart, {"color": "#5cb04a"}, None),
        ("pink badge, dark", True, badge, {"color": "#f07aa8"}, None),
        ("white star, smooth, light", False, star, {"color": "#f2eee6", "fingerprints": 0.2, "texture": 0.4}, None),
    ], ("close-up: fingerprints", False, _type("Clay", 0.34, font="sans"), {"fingerprints": 1.0}, None))


SECTIONS = {
    "lighting": lighting,
    "profiles": profiles,
    "blind": blind,
    "foils": foils,
    "gloss": gloss,
    "chrome": chrome,
    "plastic": plastic,
    "enamel": enamel,
    "inflate": inflate,
    "gel": gel,
    "holo": holo,
    "wax": wax,
    "clay": clay,
}


def sheet(only=None, px=400):
    parts = []
    for name, fn in SECTIONS.items():
        if only and name not in only:
            continue
        r = fn(px)
        parts += r if isinstance(r, list) else [r]
    w = max(s.width for s in parts)
    h = sum(s.height for s in parts)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in parts:
        out.paste(s, (0, y))
        y += s.height
    return out
