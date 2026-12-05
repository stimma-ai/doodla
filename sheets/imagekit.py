"""Imagekit: one picture treated every way, a scrapbook page, palettes with matched
variants, and contact sheets laid out by the collage helpers. Everything sits on
real paper from the paper family."""

from __future__ import annotations

import numpy as np
from _common import dd, grid, inputs

from doodla import _native

TITLE = "imagekit"

#: Document units per inch for every cell (a 1000-unit cell is 10 inches).
INCH = 100.0
#: Pixels per document unit for the cells.
D = 0.6


# ---------------------------------------------------------------------------
# Inputs


def photo(name: str, width: float, crop=None, at=(0.0, 0.0), density: float = D) -> dd.Layer:
    """A test photograph ``width`` document units wide, keeping its aspect (or cropped
    to ``crop`` = (x0, y0, x1, y1) in 0..1 fractions), with its top-left at ``at``."""
    from PIL import Image

    im = Image.open(inputs.ASSETS / "test" / f"{name}.jpg").convert("RGB")
    if crop:
        W, H = im.size
        im = im.crop((round(crop[0] * W), round(crop[1] * H), round(crop[2] * W), round(crop[3] * H)))
    wpx = max(1, round(width * density))
    hpx = max(1, round(wpx * im.height / im.width))
    im = im.resize((wpx, hpx), Image.Resampling.LANCZOS)
    a = np.ones((hpx, wpx, 4), np.float32)
    a[..., :3] = np.asarray(im, np.float32) / 255
    lay = dd.Layer.from_numpy(a, density=density)
    _native.set_origin(lay, *at)
    return lay


def scene(width: float, at=(0.0, 0.0), density: float = D) -> dd.Layer:
    """The procedural landscape ``width`` units square."""
    px = max(1, round(width * density))
    lay = dd.Layer.from_numpy(inputs.scene(px).numpy(), density=density)
    _native.set_origin(lay, *at)
    return lay


def earth(width: float, at=(0.0, 0.0), density: float = D) -> dd.Layer:
    """The Earth from the Blue Marble photograph, cut out of the black of space."""
    lay = photo("blue-marble", width, at=at, density=density)
    a = lay.numpy()
    n = a.shape[0]
    yy, xx = np.mgrid[0:n, 0:n] + 0.5
    r = np.hypot(xx - n / 2, yy - n / 2)
    a[..., 3] = np.clip(n * 0.457 - r + 0.5, 0, 1)
    out = dd.Layer.from_numpy(a, density=density)
    _native.set_origin(out, *at)
    return out


def word(text: str, size: float, color: str, at=(0.0, 0.0), density: float = D) -> dd.Layer:
    """Bold type on transparency, a natural sticker cutout."""
    w, h = size * (0.62 * len(text) + 0.4), size * 1.35
    c = dd.Canvas(w, h, density=density)
    c.no_stroke()
    c.fill(color)
    c.text_font("Inter")
    c.text_weight(900)
    c.text_size(size)
    c.text_align(dd.CENTER, dd.CENTER)
    c.text(text, w / 2, h / 2)
    lay = dd.Layer.from_numpy(c.numpy(), density=density)
    _native.set_origin(lay, *at)
    return lay


def desk(stock: str = "cardstock", w: float = 1000.0, h: float = 1000.0, seed: int = 1, density: float = D):
    """A sheet of real paper to put things on."""
    lay = dd.Layer(w, h, density=density)
    lay.paper(stock, _inch=INCH, _seed=seed)
    return lay


def on(stock, *items, w=1000.0, h=1000.0, seed=1):
    """Pastes each item, where it sits in the document, onto a sheet of paper."""
    page = desk(stock, w, h, seed)
    for it in items:
        page.paste(image=it)
    return page


def ik(layer, op, seed=3, **kw):
    """Runs an imagekit op with the physical scale and seed a program would set."""
    getattr(layer, op)(_inch=INCH, _seed=seed, **kw)
    return layer


# ---------------------------------------------------------------------------
# One picture, every way

PW = 560.0  # picture width in the cells, document units


def portrait(at=None):
    at = at or ((1000 - PW) / 2, (1000 - PW * 1.185) / 2)
    return photo("pearl-earring", PW, at=at)


def every_way():
    cells = []

    def add(label, item, stock="cardstock", seed=1):
        cells.append((label, on(stock, item, seed=seed)))

    add("photo, as is", portrait())
    add("sticker", ik(ik(portrait(), "trim", style="rounded"), "sticker"))
    add("sticker, gloss, peeling corner", ik(ik(portrait(), "trim", style="rounded"), "sticker", gloss=0.7, peel=0.22))
    add("trim torn", ik(portrait(), "trim", style="torn"), "kraft")
    add("trim torn, top only", ik(portrait(), "trim", style="torn", sides="top"), "kraft")
    add("trim scissor", ik(portrait(), "trim", style="scissor"))
    add("trim deckle", ik(portrait(), "trim", style="deckle"))
    add("trim pinking", ik(portrait(), "trim", style="pinking"))
    add("trim rounded", ik(portrait(), "trim", style="rounded"))
    small = PW * 0.82
    sat = ((1000 - small) / 2, (1000 - small * 1.185) / 2 - 40)
    add("frame instant", ik(photo("pearl-earring", small, crop=(0, 0.08, 1, 0.92), at=sat), "frame", style="instant"),
        "kraft")
    add("frame print, aged", ik(photo("pearl-earring", small, at=sat), "frame", style="print"), "kraft")
    # 36 x 24 mm: a full frame of 35mm film.
    add("frame film", ik(photo("pearl-earring", 600, crop=(0, 0.15, 1, 0.713), at=(200, 300)), "frame", style="film"))
    add("frame slide", ik(photo("pearl-earring", 420, crop=(0, 0.12, 1, 0.81), at=(290, 330)), "frame",
                          style="slide"))
    add("frame stamp", ik(photo("pearl-earring", 440, at=(280, 220)), "frame", style="stamp"), "kraft")
    add("frame mat", ik(photo("pearl-earring", 420, at=(290, 250)), "frame", style="mat"))
    for st in ["drop", "contact", "lifted", "long"]:
        add(f"shadow {st}", ik(portrait(), "shadow", style=st))
    # Fixings
    for st, pat in [("masking", "plain"), ("washi", "dots"), ("clear", "plain")]:
        p = portrait()
        page = on("cardstock", p)
        ik(page, "tape", x=500, y=175, angle="-6deg", style=st, pattern=pat, length=240)
        cells.append((f"tape {st}" + (f", {pat}" if pat != "plain" else ""), page))
    page = desk("cardstock")
    page.paste(image=portrait(), angle="5deg", shadow="lifted")
    x0, y0 = (1000 - PW) / 2, (1000 - PW * 1.185) / 2
    ik(page, "photo_corners", x=x0, y=y0, width=PW, height=PW * 1.185, angle="5deg")
    cells.append(("photo corners", page))
    page = on("cardstock", ik(portrait(), "shadow", style="contact"))
    ik(page, "paper_clip", x=x0 + 120, y=y0 + 10, angle="94deg", size=150)
    cells.append(("paper clip", page))
    page = on("cork" if False else "kraft", ik(portrait(), "shadow", style="lifted"))
    ik(page, "push_pin", x=500, y=y0 + 40, size=60)
    cells.append(("push pin", page))
    # Color
    add("duotone", ik(portrait(), "duotone"))
    add("tritone", ik(portrait(), "tritone"))
    add("matched to the Earth", ik(portrait(), "match_color", reference=photo("blue-marble", 300)))
    add("matched to a palette", ik(portrait(), "match_color", palette=["#264653", "#2a9d8f", "#e9c46a", "#f4a261",
                                                                       "#e76f51"]))
    # Cutouts as stickers
    add("sticker, cutout", ik(earth(560, at=(220, 220)), "sticker", border=18))
    t = ik(word("doodla", 190, "#e63946"), "sticker", border=22, gloss=0.5)
    page = desk("cardstock")
    page.paste(image=t, x=500, y=500, angle="-6deg")
    cells.append(("sticker, type", page))
    return cells


# ---------------------------------------------------------------------------
# Scrapbook page


def scrapbook(px_width=1600):
    W, H = 1400.0, 1000.0
    d = px_width / W
    page = desk("kraft", W, H, seed=11, density=d)
    # An instant print, tilted, taped at the top.
    inst = ik(photo("pearl-earring", 330, crop=(0, 0.06, 1, 0.9), at=(90, 110), density=d), "frame", style="instant")
    page.paste(image=inst, angle="-7deg", shadow="lifted")
    ik(page, "tape", x=250, y=105, angle="-12deg", style="washi", pattern="stripes", color="#7fb7be", length=170)
    # An aged print with photo corners.
    pr = ik(photo("blue-marble", 330, at=(520, 90), density=d), "frame", style="print", age=0.5)
    page.paste(image=pr, angle="3deg", shadow="contact")
    e = pr.extent
    ik(page, "photo_corners", x=e[0], y=e[1], width=e[2], height=e[3], angle="3deg", size=48)
    # A torn scrap of landscape held with masking tape.
    sc = ik(scene(360, at=(960, 120), density=d), "trim", style="torn", seed=5)
    page.paste(image=sc, angle="4deg", shadow="drop")
    ik(page, "tape", x=1150, y=125, angle="9deg", style="masking", length=150, seed=2)
    ik(page, "tape", x=1150, y=470, angle="-7deg", style="masking", length=140, seed=6)
    # A film strip across the bottom.
    film = ik(photo("pearl-earring", 210, crop=(0.05, 0.25, 0.95, 0.85), at=(140, 640), density=d), "frame",
              style="film", seed=2)
    page.paste(image=film, angle="-3deg", shadow="drop")
    # A stamp, clipped.
    st = ik(photo("pearl-earring", 150, crop=(0.25, 0.15, 0.85, 0.7), at=(590, 600), density=d), "frame",
            style="stamp")
    page.paste(image=st, angle="-5deg", shadow="drop")
    ik(page, "paper_clip", x=640, y=595, angle="86deg", size=110, color="#d9a62e")
    # Stickers.
    ik(page, "paste", image=ik(earth(210, at=(860, 560), density=d), "sticker", border=9, gloss=0.6))
    ik(page, "paste", image=ik(word("hello", 110, "#e76f51", at=(930, 770), density=d), "sticker", border=12,
                               peel=0.12), angle="-8deg")
    # A deckled snapshot pinned to the page.
    dk = ik(photo("pearl-earring", 200, crop=(0.0, 0.5, 1.0, 1.0), at=(820, 400), density=d), "trim",
            style="deckle")
    page.paste(image=ik(dk, "frame", style="print", size=10, age=0.2), angle="10deg", shadow="lifted")
    ik(page, "push_pin", x=930, y=420, size=30, color="#2a9d8f")
    return page


# ---------------------------------------------------------------------------
# Palettes


def swatches(pal, w, h):
    """The palette as stacked bands, tallest for the most common color, each with its
    hex value, share of the picture and role."""
    from PIL import Image, ImageDraw

    from doodla.sheets import _font

    im = Image.new("RGB", (w, h), (244, 242, 238))
    dr = ImageDraw.Draw(im)
    n = len(pal["colors"])
    font = _font(max(11, h // 16))
    roles = {pal["lightest"]: "lightest", pal["darkest"]: "darkest", pal["accent"]: "accent"}
    tot = sum(pal["weights"])
    heights = [0.5 / n + 0.5 * wt / tot for wt in pal["weights"]]
    y = 0.0
    for c, wt, hh in zip(pal["colors"], pal["weights"], heights):
        y1 = y + hh * h
        rgb = tuple(int(c[i : i + 2], 16) for i in (1, 3, 5))
        dr.rectangle([0, round(y), w, round(y1)], fill=rgb)
        lum = 0.3 * rgb[0] + 0.59 * rgb[1] + 0.11 * rgb[2]
        ink = (20, 20, 20) if lum > 140 else (240, 240, 240)
        text = f"{c}  {100 * wt / tot:.0f}%" + (f"  {roles[c]}" if c in roles else "")
        dr.text((10, (y + y1) / 2), text, fill=ink, font=font, anchor="lm")
        y = y1
    return np.asarray(im, np.float32) / 255


def palettes():
    srcs = [
        ("pearl-earring", photo("pearl-earring", 500, crop=(0, 0.08, 1, 0.92))),
        ("blue-marble", photo("blue-marble", 500)),
        ("scene", scene(500)),
    ]
    pals = {n: dd.palette(image=l, n=6) for n, l in srcs}
    cells, labels = [], []
    for n, l in srcs:
        cells += [l, swatches(pals[n], 300, 300)]
        labels += [n, f"palette of {n}"]
        others = [m for m, _ in srcs if m != n]
        for m in others:
            x = l.copy()
            x.match_color(reference=dict(srcs)[m])
            cells.append(x)
            labels.append(f"matched to {m}")
        x = l.copy()
        x.match_color(palette=pals[others[0]]["colors"])
        cells.append(x)
        labels.append(f"on the {others[0]} palette")
        x = l.copy()
        x.duotone(dark=pals[n]["darkest"], light=pals[n]["lightest"])
        cells.append(x)
        labels.append("duotone, own dark and light")
        x = l.copy()
        x.tritone(dark=pals[n]["darkest"], mid=pals[n]["accent"], light=pals[n]["lightest"])
        cells.append(x)
        labels.append("tritone, own palette")
    return cells, labels


# ---------------------------------------------------------------------------
# Collage


def crops(n_side=200, density=1.6):
    """A dozen pictures: crops of the photographs and the scene."""
    out = []
    for c in [(0.1, 0.1, 0.9, 0.6), (0.25, 0.3, 0.75, 0.6), (0.4, 0.45, 0.9, 0.85), (0.0, 0.5, 1.0, 1.0)]:
        out.append(photo("pearl-earring", n_side, crop=c, density=density))
    for c in [(0, 0, 1, 1), (0.1, 0.4, 0.6, 0.8), (0.4, 0.1, 0.9, 0.5), (0.2, 0.55, 0.9, 0.95)]:
        out.append(photo("blue-marble", n_side, crop=c, density=density))
    sc = inputs.scene(round(n_side * density * 2)).numpy()
    for (y0, y1, x0, x1) in [(0.0, 0.7, 0.0, 1.0), (0.3, 0.8, 0.0, 0.6), (0.35, 0.95, 0.4, 1.0), (0.5, 1.0, 0.1, 0.9)]:
        h, w = sc.shape[:2]
        a = np.ascontiguousarray(sc[int(y0 * h):int(y1 * h), int(x0 * w):int(x1 * w)])
        out.append(dd.Layer.from_numpy(a, density=a.shape[1] / n_side))
    return out


def collages():
    pics = crops()
    prints = [ik(p.copy(), "frame", style="print", size=8, age=0.15, seed=i) for i, p in enumerate(pics)]
    cells, labels = [], []
    for layout, src, kw in [
        ("grid", prints, dict(jitter=0.5)),
        ("scatter", prints, dict(overlap=0.3)),
        ("stack", prints[:6], {}),
        ("fan", prints[:7], {}),
    ]:
        col = dd.collage(images=src, layout=layout, size=200, shadow="lifted" if layout != "grid" else "drop",
                         seed=4, **kw)
        page = desk("cold_press", *col.extent[2:], seed=21, density=col.density)
        page.paste(image=col, x=col.extent[2] / 2, y=col.extent[3] / 2)
        cells.append(page)
        labels.append(f"collage {layout}")
    return cells, labels


# ---------------------------------------------------------------------------
# Harness hooks

ARGS = {
    "tape": {"x": 500.0, "y": 80.0, "angle": "-8deg"},
    "photo_corners": {"x": 150.0, "y": 150.0, "width": 700.0, "height": 700.0},
    "paper_clip": {"x": 200.0, "y": 60.0, "angle": "80deg"},
    "push_pin": {"x": 500.0, "y": 90.0},
    "paste": {"x": 500.0, "y": 500.0, "scale": 0.6, "angle": "6deg", "shadow": "lifted"},
    "collage": {"images": [inputs.photo("pearl-earring", 512), inputs.photo("blue-marble", 512), inputs.scene(512),
                           inputs.photo("pearl-earring", 512)]},
}
INPUTS = {
    "sticker": "shapes",
    "trim": "pearl-earring",
    "frame": "pearl-earring",
    "shadow": "pearl-earring",
    "palette": "pearl-earring",
    "paste": "pearl-earring",
}
TARGETS = {
    "sticker": 50.0,
    "trim": 80.0,
    "palette": 30.0,
    "frame": 150.0,
    "shadow": 150.0,
    "paste": 150.0,
    "collage": 150.0,
}


def sheet():
    from PIL import Image

    px = 480
    ew = every_way()
    sections = [grid([c for _, c in ew], [lab for lab, _ in ew], cols=5, cell=px,
                     title="One picture, every way, on real paper")]
    sb = scrapbook(px * 5)
    sections.append(grid([sb], ["kraft page: instant print with washi tape, aged print in photo corners, torn "
                                "scrap under masking tape, film strip, clipped stamp, stickers, pinned deckle print"],
                         cols=1, cell=(px * 5, round(px * 5 * 1000 / 1400)), title="A scrapbook page"))
    pc, pl = palettes()
    sections.append(grid(pc, pl, cols=7, cell=round(px * 5 / 7), title="Palettes from three pictures, matched variants"))
    cc, cl = collages()
    sections.append(grid(cc, cl, cols=2, cell=round(px * 2.5), title="Collage layouts: grid, scatter, stack, fan"))
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out
