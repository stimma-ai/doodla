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
_WORD = dd.text_field("Relief", x=500, y=600, size=300, align="center", font="display", like=_DOC)
_HEIGHT = call("relief_height", None, like=_DOC, shape=_WORD, profile="round")

ARGS = {
    "relief": {"height": _HEIGHT},
    "relief_height": {"shape": _WORD},
    "emboss": {"shape": _WORD},
    "deboss": {"shape": _WORD},
    "foil": {"shape": _WORD},
    "spot_gloss": {"shape": _WORD},
}
TARGETS = {
    "relief": 40.0,
    "relief_height": 40.0,
    "emboss": 80.0,
    "deboss": 80.0,
    "foil": 100.0,
    "spot_gloss": 100.0,
}


@dd.program(size=("3.5in", "2in"))
def card(p, name: str = "Ada Lin", metal: str = "gold"):
    """A business card: the name foil stamped, a blind embossed rule and seal."""
    sheet = p.paper("cotton_rag", tone="#f3efe6")
    w, h = p.width, p.height
    name_f = p.text_field(name, w / 2, h * 0.52, size=h * 0.2, align="center", font="serif")
    p.foil(name_f, metal=metal, paper=sheet["height"])
    seal = p.text_field("A", w / 2, h * 0.3, size=h * 0.2, align="center", font="display", weight=800)
    p.emboss(seal)


PROGRAMS = {"card": card}

# ---------------------------------------------------------------------------
# Helpers


def sheet_of(stock: str, w_in: float, h_in: float, px: int, tone=None, seed: int = 3) -> dd.Layer:
    """A sheet of real paper w_in x h_in inches, px pixels on its long edge."""
    lay = dd.Layer(w_in * INCH, h_in * INCH, density=px / (max(w_in, h_in) * INCH))
    kw = {"tone": tone} if tone is not None else {}
    fields = call("paper", lay, stock=stock, seed=seed, **kw)
    _LAST[:] = [lay, fields["height"]]
    return lay


#: The most recent sheet made by sheet_of and its surface height.
_LAST: list = [None, None]


def height_of(lay: dd.Layer) -> dd.Field | None:
    """The surface height of the sheet most recently made by sheet_of, if `lay` is it."""
    return _LAST[1] if _LAST[0] is lay else None


def tooth(lay: dd.Layer) -> dict:
    """The paper= argument for foil on the sheet just made by sheet_of."""
    h = height_of(lay)
    return {"paper": h} if h is not None else {}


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
        text, x=x0 + w / 2, y=y0 + h / 2 + dy * INCH, size=size_in * INCH, align="center", valign="center",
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
        letter, x=x0 + w / 2, y=y0 + h / 2, size=min(w, h) * 0.62, align="center", valign="center", font=font,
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
    return grid(cells, labels, cols=6, cell=px, title="Blind emboss and deboss on real papers")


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
        ("#b81f2e", "red", "cardstock", "#f6f5f1"),
        ("#1f7a4c", "green", "kraft", None),
        ("#121212", "black", "cotton_rag", "#f3efe6"),
        ("#f4f2ee", "white", "cardstock", "#1f3554"),
        ("#7a2a8a", "violet", "cardstock", "#e8e2d4"),
    ):
        lay = sheet_of(stock, 2.4, 2.4, px, tone, seed=60)
        call("foil", lay, shape=seal(lay, "C"), color=col, inch=INCH, **tooth(lay))
        cells.append(lay)
        labels.append(f"{name} foil")
    for fin in ("mirror", "bright", "satin", "matte"):
        lay = sheet_of("cardstock", 2.4, 2.4, px, "#20302b", seed=61)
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


SECTIONS = {"lighting": lighting, "profiles": profiles, "blind": blind, "foils": foils, "gloss": gloss}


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
