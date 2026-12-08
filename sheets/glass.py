"""Glass: a photograph through every patterned glass, type behind reeded and
frosted glass, a wet window with running drops, water with ripples and caustics,
heat shimmer, glass panels and a magnifier over a busy picture, and glass letters."""

import math

import numpy as np
from _common import dd, grid, inputs
from PIL import Image

from doodla.sheets import INCH, call

TITLE = "glass"

# ---------------------------------------------------------------------------
# Benchmark and sweep inputs: the standard 1000-unit document (10 inches).

_DOC = dd.Layer(1000.0, 1000.0, density=1.024)
_WORD = dd.text_field("Glass", x=500, y=620, font_size=340, align="center", font="display", like=_DOC)

INPUTS = {
    "glass": "pearl-earring",
    "glass_panel": "pearl-earring",
    "glass_shape": "pearl-earring",
    "magnifier": "pearl-earring",
}
ARGS = {
    "glass_shape": {"shape": _WORD},
    "glass_panel": {"rect": (150, 300, 700, 400)},
    "water": {"points": [(300, 300), (700, 650)]},
}
TARGETS = {
    "glass": 80.0,
    "glass_surface": 30.0,
    "glass_panel": 80.0,
    "glass_shape": 120.0,
    "magnifier": 80.0,
    "wet_glass": 300.0,
    "water": 150.0,
    "heat_haze": 60.0,
}



@dd.program(size=(1000, 1000))
def frosted_sign(p, word: str = "OPEN"):
    """A sign seen through frosted glass."""
    p.background("#f4efe4")
    p.text(word, 500, 520, font_size=300, font="Inter", weight=900, align="center", valign="center", fill="#d2382b")
    p.glass(surface="frosted")


@dd.program(size=(1000, 1000))
def rainy_window(p, t: float = 0.0):
    """A sunset through a wet window."""
    p.background("#2b4a8c")
    p.fill("#f6b48a")
    p.no_stroke()
    p.rect(0, 550, 1000, 450)
    p.fill("#fff1c8")
    p.circle(700, 420, 150)
    p.wet_glass(t=t)


PROGRAMS = {"frosted_sign": frosted_sign, "rainy_window": rainy_window}

# ---------------------------------------------------------------------------
# Inputs


def photo(name: str, px: int) -> dd.Layer:
    return inputs.photo(name, px)


def _straight(rgb: np.ndarray, px: int) -> dd.Layer:
    a = np.ones((rgb.shape[0], rgb.shape[1], 4), np.float32)
    a[..., :3] = np.clip(rgb, 0, 1)
    return dd.Layer.from_numpy(a, density=px / 1000.0)


def _rgb(h: str) -> np.ndarray:
    h = h.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


def type_card(px: int, words=("OPEN", "late"), ground="#f4efe4") -> dd.Layer:
    """A card of bold colored type and rules: the thing seen behind the glass."""
    lay = dd.Layer(1000.0, 1000.0, density=px / 1000.0, background=ground)
    lay.text(words[0], 500, 400, font_size=300, font="Inter", weight=900, align="center", valign="center", fill="#d2382b")
    lay.text(words[1], 500, 690, font_size=230, font="Playfair Display", style="italic", weight=700, align="center",
             valign="center", fill="#1f3a6b")
    a = lay.numpy()
    n = a.shape[0]
    for y0, col in ((0.1, "#e2a92b"), (0.88, "#2a7a5a")):
        a[int(y0 * n) : int((y0 + 0.025) * n), int(0.1 * n) : int(0.9 * n), :3] = _rgb(col)
    return dd.Layer.from_numpy(a, density=lay.density)


def busy(px: int) -> dd.Layer:
    """A busy picture: bright diagonal bands, scattered dots and big type."""
    n = px
    y, x = (np.mgrid[0:n, 0:n].astype(np.float32) + 0.5) / n
    pal = np.stack([_rgb(c) for c in ("#f25f5c", "#ffe066", "#247ba0", "#70c1b3", "#50514f", "#f7a072")])
    u = (x + y) * 7.0
    fw = np.hypot(7.0, 7.0) / n
    b0 = np.floor(u).astype(int) % len(pal)
    f = u - np.floor(u)
    lo = np.clip(0.5 - f / fw, 0.0, 1.0)[..., None]
    hi = np.clip(0.5 - (1.0 - f) / fw, 0.0, 1.0)[..., None]
    img = pal[b0] * (1.0 - lo - hi) + pal[(b0 - 1) % len(pal)] * lo + pal[(b0 + 1) % len(pal)] * hi
    rng = np.random.default_rng(5)
    for _ in range(60):
        cx, cy, r = rng.random(), rng.random(), 0.015 + 0.05 * rng.random() ** 2
        cov = np.clip((r - np.hypot(x - cx, y - cy)) * n + 0.5, 0.0, 1.0)[..., None]
        col = pal[rng.integers(len(pal))] * 0.6 + 0.4
        img = img * (1.0 - cov) + col * cov
    lay = _straight(img, px)
    lay.text("glass", 500, 520, font_size=330, font="Inter", weight=900, align="center", valign="center", fill="#ffffff")
    lay.text("over everything", 500, 760, font_size=80, font="Inter", weight=700, align="center", valign="center",
             fill="#1b1b2a")
    return lay


def pool(px: int) -> dd.Layer:
    """The bottom of a swimming pool: pale tiles, grout lines and a lane stripe."""
    n = px
    y, x = (np.mgrid[0:n, 0:n].astype(np.float32) + 0.5) / n
    tile = 1 / 14
    gx = np.abs(((x / tile) % 1) - 0.5)
    gy = np.abs(((y / tile) % 1) - 0.5)
    grout = np.clip((np.maximum(gx, gy) - 0.44) / 0.02, 0, 1)
    rng = np.random.default_rng(3)
    shade = rng.random((15, 15)).astype(np.float32)
    var = shade[(y / tile).astype(int) % 15, (x / tile).astype(int) % 15][..., None]
    base = _rgb("#7fd0dc") * (0.93 + 0.1 * var)
    img = base * (1 - grout[..., None]) + _rgb("#e9f4f2") * grout[..., None]
    lane = np.clip((0.035 - np.abs(x - 0.62)) * n + 0.5, 0.0, 1.0) * np.clip((y - 0.08) * n + 0.5, 0.0, 1.0)
    img = img * (1.0 - lane[..., None]) + _rgb("#1c3f7a") * lane[..., None]
    return _straight(img, px)


def stripes(px: int) -> dd.Layer:
    """Fine black and white stripes with a colored band: shows bending plainly."""
    n = px
    y, x = (np.mgrid[0:n, 0:n].astype(np.float32) + 0.5) / n
    phase = (x * 18.0 + 0.3 * y) % 1.0
    fw = np.hypot(18.0, 0.3) / n
    d_white = np.minimum(phase, 0.5 - phase)
    d_dark = np.minimum(phase - 0.5, 1.0 - phase)
    sd = np.where(phase < 0.5, d_white, -d_dark)
    s = np.clip(sd / fw + 0.5, 0.0, 1.0)
    img = np.stack([s, s, s], -1) * 0.9 + 0.05
    band = np.clip((y - 0.42) * n + 0.5, 0.0, 1.0) * np.clip((0.58 - y) * n + 0.5, 0.0, 1.0)
    img = img * (1.0 + (_rgb("#ff9f43") - 1.0) * band[..., None])
    return _straight(img, px)


def words(lay: dd.Layer, text: str, size: float, font: str = "display", dy: float = 0.0, **kw) -> dd.Field:
    """Coverage of centered type on the layer's grid; size in document units."""
    return dd.text_field(text, x=500, y=500 + dy, font_size=size, align="center", valign="center", font=font, like=lay,
                         **kw)


def glass(lay: dd.Layer, op: str = "glass", **kw) -> dd.Layer:
    call(op, lay, inch=INCH, **kw)
    return lay


def crop(lay: dd.Layer, x: float, y: float, w: float, h: float) -> np.ndarray:
    """A fractional crop of a layer (for close-ups)."""
    a = lay.numpy()
    H, W = a.shape[:2]
    return a[int(y * H) : int((y + h) * H), int(x * W) : int((x + w) * W)]


# ---------------------------------------------------------------------------
# Sections


def surfaces(px):
    cells, labels = [], []
    for s, kw, lab in (
        ("clear", {}, "clear, window reflected"),
        ("frosted", {}, "frosted"),
        ("reeded", {}, "reeded"),
        ("reeded", {"depth": -0.8}, "fluted (depth -0.8)"),
        ("reeded", {"angle": "45deg", "scale": "5mm"}, "fine reeds at 45°"),
        ("dimpled", {}, "dimpled"),
        ("hammered", {}, "hammered"),
        ("pebbled", {}, "pebbled"),
        ("seeded", {}, "seeded (antique, bubbles)"),
        ("blocks", {}, "glass blocks"),
        ("prism", {}, "prisms"),
        ("hammered", {"tint_color": "#8fc9a8", "irregularity": 0.6}, "green cathedral glass"),
    ):
        lay = glass(photo("pearl-earring", px), surface=s, **kw)
        cells.append(lay)
        labels.append(lab)
    return grid(cells, labels, cols=6, cell=px, title="A photograph through every glass")


def type_behind(px):
    cells, labels = [], []
    for kw, lab in (
        ({"surface": "reeded"}, "reeded, 9 mm"),
        ({"surface": "reeded", "scale": "4mm"}, "reeded, 4 mm"),
        ({"surface": "reeded", "angle": "90deg", "scale": "6mm"}, "reeds across"),
        ({"surface": "reeded", "frost": "0.6mm"}, "reeded, lightly frosted"),
        ({"surface": "frosted"}, "frosted"),
        ({"surface": "frosted", "frost": "0.5mm"}, "light acid etch"),
    ):
        lay = glass(type_card(px), **kw)
        cells.append(lay)
        labels.append(lab)
    # Frost that varies: a Field fades it in, or leaves a clear band.
    lay = type_card(px)
    ramp = dd.ramp(like=lay, angle=0.0)
    glass(lay, surface="frosted", frost=(ramp**2) * 25.0)
    cells.append(lay)
    labels.append("frost fading in (a Field)")
    lay = type_card(px)
    band = dd.Field(np.where(np.abs(np.linspace(-1, 1, lay.size[1]) + 0.2)[:, None] < 0.17, 0.0, 1.0)
                    * np.ones((1, lay.size[0])), extent=lay.extent).blur(4)
    glass(lay, surface="frosted", frost=band * 16.0)
    cells.append(lay)
    labels.append("frosted with a clear band")
    lay = type_card(px)
    glass(lay, surface="pebbled")
    cells.append(lay)
    labels.append("pebbled")
    lay = type_card(px)
    glass(lay, surface="seeded")
    cells.append(lay)
    labels.append("seeded")
    lay = type_card(px)
    glass(lay, surface="reeded", caustics=0.7)
    cells.append(lay)
    labels.append("reeds casting caustics")
    lay = type_card(px)
    glass(lay, surface="blocks", scale="250", frost="0.3mm")
    cells.append(lay)
    labels.append("glass blocks")
    return grid(cells, labels, cols=6, cell=px, title="Type behind reeded and frosted glass")


def reeded_gap(px):
    """How far the picture lies behind 9 mm reeds: close it reads through soft ribbing,
    far each reed shows its own squeezed, mirrored sliver."""
    cells, labels = [], []
    for subject in ("type", "photo"):
        for gap in ("6mm", "10mm", "20mm", "40mm"):
            lay = type_card(px) if subject == "type" else photo("pearl-earring", px)
            glass(lay, surface="reeded", thickness=gap)
            cells.append(lay)
            labels.append(f"{subject}, {gap} behind")
    return grid(cells, labels, cols=4, cell=px, title="Reeded glass: how far the picture lies behind it")


def wet(px):
    cells, labels = [], []
    lay = glass(inputs.scene(px), "wet_glass")
    cells.append(lay)
    labels.append("rain on a window")
    lay = glass(photo("pearl-earring", px), "wet_glass", drop_radius="5mm", fog=0.7)
    cells.append(lay)
    labels.append("big drops, misted")
    lay = glass(inputs.scene(px), "wet_glass", drops=0.25, fog=1.0, trails=0.7, seed=3)
    cells.append(lay)
    labels.append("condensation, drips")
    for t in (0.0, 1.0, 2.0):
        lay = glass(inputs.scene(px), "wet_glass", trails=1.0, drops=0.5, t=t, seed=7)
        cells.append(lay)
        labels.append(f"running drops, t={t:g}")
    sec = grid(cells, labels, cols=6, cell=px, title="A wet window")
    # Close-ups: each drop is a small upside-down view.
    big = glass(inputs.scene(px * 5), "wet_glass", seed=2)
    big2 = glass(photo("pearl-earring", px * 5), "wet_glass", fog=0.8, trails=0.6, seed=4)
    close = grid([crop(big, 0.08, 0.5, 0.35, 0.35), crop(big, 0.5, 0.45, 0.35, 0.35),
                  crop(big2, 0.3, 0.12, 0.35, 0.35)],
                 ["each drop shows the house upside down", "drops over hills and sunlight", "a trail through the mist"],
                 cols=3, cell=2 * px)
    return [sec, close]


def water(px):
    cells, labels = [], []
    lay = glass(pool(px), "water")
    cells.append(lay)
    labels.append("pool: waves and caustics")
    lay = glass(pool(px), "water", waves=0.15, points=[(320, 340), (690, 640)])
    cells.append(lay)
    labels.append("rings from two drops")
    lay = glass(pool(px), "water", waves=0.9, depth="180mm")
    cells.append(lay)
    labels.append("choppy, deeper")
    for t in (0.0, 0.5, 1.0):
        lay = glass(pool(px), "water", waves=0.35, points=[(500, 500)], t=t)
        cells.append(lay)
        labels.append(f"a ring spreading, t={t:g}")
    lay = glass(photo("pearl-earring", px), "water", waves=0.4, depth="60mm", points=[(560, 420)], caustics=0.5)
    cells.append(lay)
    labels.append("a painting under water")
    lay = glass(inputs.scene(px), "water", waves=0.4, depth="80mm", tint_color="#9fc7b8", murk=0.25)
    cells.append(lay)
    labels.append("green, murky")
    lay = glass(inputs.scene(px), "heat_haze", strength="4mm")
    cells.append(lay)
    labels.append("heat haze over a landscape")
    lay = glass(stripes(px), "heat_haze", strength="2mm")
    cells.append(lay)
    labels.append("heat haze on stripes")
    lay = glass(stripes(px), "heat_haze", strength="2mm", t=0.5)
    cells.append(lay)
    labels.append("heat haze, t=0.5")
    lay = glass(stripes(px), "heat_haze", strength="2.5mm", falloff=0.0, dispersion=1.0, blur=0.5)
    cells.append(lay)
    labels.append("even shimmer, fringed")
    return grid(cells, labels, cols=6, cell=px, title="Water, ripples, caustics and heat shimmer")


def panels(px):
    cells, labels = [], []
    lay = glass(busy(px), "glass_panel", rect=(120, 300, 760, 400))
    cells.append(lay)
    labels.append("clear panel")
    lay = glass(busy(px), "glass_panel", rect=(120, 300, 760, 400), frost="2mm")
    cells.append(lay)
    labels.append("frosted panel")
    lay = glass(busy(px), "glass_panel", rect=(120, 300, 760, 400), frost="1.5mm", tint_color="#bcd6ff")
    cells.append(lay)
    labels.append("frosted, tinted blue")
    lay = busy(px)
    for i, xx in enumerate((90, 380, 670)):
        glass(lay, "glass_panel", rect=(xx, 420, 240, 160), radius=80, bezel=40)
    cells.append(lay)
    labels.append("pill buttons")
    lay = glass(busy(px), "magnifier", center=(520, 540), radius=230, power=2.2, rim="10")
    cells.append(lay)
    labels.append("magnifier, 2.2x")
    lay = glass(busy(px), "magnifier", center=(500, 500), radius=280, power=0.5, rim="6", rim_color="#b08d57")
    cells.append(lay)
    labels.append("reducing lens, brass rim")
    return grid(cells, labels, cols=6, cell=px, title="Glass panels and lenses over a busy picture")


def letters(px):
    cells, labels = [], []
    lay = photo("pearl-earring", px)
    glass(lay, "glass_shape", shape=words(lay, "Glass", 330, font="Inter", weight=900))
    cells.append(lay)
    labels.append("glass letters on a painting")
    lay = stripes(px)
    glass(lay, "glass_shape", shape=words(lay, "Lens", 380, font="Inter", weight=800))
    cells.append(lay)
    labels.append("on stripes")
    lay = type_card(px, ("abc", "xyz"))
    glass(lay, "glass_shape", shape=words(lay, "&", 700, font="serif"))
    cells.append(lay)
    labels.append("on type")
    lay = dd.Layer(1000.0, 1000.0, density=px / 1000.0, background="#f3efe6")
    glass(lay, "glass_shape", shape=words(lay, "Aa", 520, font="serif", weight=700), tint_color="#5fae7a", caustics=1.0)
    cells.append(lay)
    labels.append("green glass, caustics")
    lay = busy(px)
    glass(lay, "glass_shape", shape=words(lay, "ice", 420, font="Inter", weight=900), profile="round", frost="1mm")
    cells.append(lay)
    labels.append("frosted, round profile")
    lay = photo("blue-marble", px)
    glass(lay, "glass_shape", shape=words(lay, "Earth", 300, font="Inter", weight=900), profile="chisel",
          tint_color="#a9d4ff")
    cells.append(lay)
    labels.append("chiseled, pale blue")
    return grid(cells, labels, cols=6, cell=px, title="Glass letterforms")


FINE_PRINT = (
    "Glass bends light where its surface slopes. A lens is a smooth dome, so every point is "
    "shifted toward the middle by the same fraction, and what lies beneath looks larger. "
    "Toward the rim the slope grows faster than a perfect lens would need, so lines bow "
    "outward and colors part a little, red bending less than blue. Reeds are a row of "
    "narrow lenses side by side; hammered glass is a crowd of tiny ones; a drop on a window "
    "is a lens so strong it turns the street upside down."
)


def any_field(px):
    cells, labels = [], []
    lay = photo("pearl-earring", px)
    n = dd.noise(scale=140, octaves=2, like=lay)
    glass(lay, height=n * 14.0)
    cells.append(lay)
    labels.append("a noise Field as the glass")
    lay = photo("pearl-earring", px)
    ridges = dd.noise(scale=90, octaves=3, style="ridged", stretch=4, angle="90deg", like=lay)
    glass(lay, height=ridges * 9.0, thickness="15mm")
    cells.append(lay)
    labels.append("ridged noise: streaked glass")
    lay = inputs.scene(px)
    etched = words(lay, "Café", 330, font="Playfair Display", style="italic", weight=700, dy=170)
    glass(lay, surface="clear", frost=etched * 12.0)
    cells.append(lay)
    labels.append("etched letters (frost from a Field)")
    lay = type_card(px)
    pressed = words(lay, "Rx", 520, font="serif", weight=700)
    glass(lay, height=pressed.blur(6) * -30.0, thickness="20mm", dispersion=0.8, reflection=1.5)
    cells.append(lay)
    labels.append("letters pressed into a pane")
    lay = type_card(px)
    glass(lay, surface="prism", scale="40mm", dispersion=1.2, irregularity=0, angle="90deg")
    cells.append(lay)
    labels.append("prisms across, strong dispersion")
    lay = dd.Layer(1000.0, 1000.0, density=px / 1000.0, background="#f4efe4")
    lay.text(FINE_PRINT + " " + FINE_PRINT, 60, 70, 880, 880, font_size=40, font="EB Garamond", leading=50,
             fill="#2a2622")
    glass(lay, "magnifier", center=(560, 330), radius=210, power=3.0, rim="14", rim_color="#3b2f22")
    cells.append(lay)
    labels.append("fine print under a 3x lens")
    return grid(cells, labels, cols=6, cell=px, title="Any Field is glass")


def jobs(px):
    """The common jobs, one call each with the defaults."""
    cells, labels = [], []
    cells.append(glass(photo("pearl-earring", px), surface="frosted"))
    labels.append('glass(surface="frosted")')
    cells.append(glass(photo("pearl-earring", px)))
    labels.append("glass(): reeded")
    cells.append(glass(inputs.scene(px), "wet_glass"))
    labels.append("wet_glass()")
    cells.append(glass(busy(px), "glass_panel", rect=(120, 300, 760, 400), frost="2mm", text="Hello"))
    labels.append('glass_panel(..., text="Hello")')
    cells.append(glass(photo("pearl-earring", px), "glass_panel", rect=(150, 120, 700, 760), surface="reeded"))
    labels.append('glass_panel(..., surface="reeded")')
    cells.append(glass(photo("pearl-earring", px), "glass_shape", shape="Glass"))
    labels.append('glass_shape("Glass")')
    return grid(cells, labels, cols=6, cell=px, title="One call each")


SECTIONS = {
    "jobs": jobs,
    "surfaces": surfaces,
    "type": type_behind,
    "gap": reeded_gap,
    "wet": wet,
    "water": water,
    "panels": panels,
    "field": any_field,
    "letters": letters,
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


if __name__ == "__main__":
    import sys

    only = sys.argv[1:] or None
    path = "out/sheets/glass.png" if not only else f"out/sheets/glass-{'-'.join(only)}.png"
    sheet(only).save(path)
    print(path)
