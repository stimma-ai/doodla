"""Imagekit: one picture treated every way, a scrapbook page, palettes with matched
variants, and contact sheets laid out by the collage helpers. Everything sits on
real paper from the paper family."""

from __future__ import annotations

import math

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


def camera_cutout(width: float, at=(0.0, 0.0), density: float = D) -> dd.Layer:
    """A procedural vintage film camera cut-out on clean transparency."""
    w, h = width, width * 0.78
    u = width / 100.0
    c = dd.Canvas(w, h, density=density)
    c.no_stroke()

    # Strap lugs protruding from the left and right edges.
    c.fill("#98948a")
    c.rect(2.5 * u, 35.0 * u, 6.0 * u, 8.5 * u, 2.5 * u)
    c.rect(91.5 * u, 35.0 * u, 6.0 * u, 8.5 * u, 2.5 * u)

    # Top dials & shutter button (non-rectangular top silhouette).
    c.fill("#b2ada2")
    c.rect(14.0 * u, 16.5 * u, 13.5 * u, 7.5 * u, 1.5 * u)  # rewind knob
    c.fill("#d8d4ca")
    c.rect(15.2 * u, 17.5 * u, 11.0 * u, 3.0 * u, 1.0 * u)
    c.fill("#9f9a90")
    c.rect(71.5 * u, 16.0 * u, 11.5 * u, 7.5 * u, 1.5 * u)  # speed dial
    c.fill("#e24c38")
    c.rect(84.0 * u, 17.8 * u, 6.0 * u, 6.0 * u, 2.0 * u)   # red shutter release

    # Pentaprism / viewfinder hump.
    c.fill("#cfcac0")
    c.polygon([
        (33.0 * u, 24.0 * u),
        (38.5 * u, 9.0 * u),
        (61.5 * u, 9.0 * u),
        (67.0 * u, 24.0 * u),
    ])
    c.fill("#e6e2d9")
    c.polygon([
        (39.5 * u, 10.2 * u),
        (60.5 * u, 10.2 * u),
        (64.0 * u, 17.5 * u),
        (36.0 * u, 17.5 * u),
    ])
    # Hot shoe accent on prism crest.
    c.fill("#6f6b64")
    c.rect(44.5 * u, 7.2 * u, 11.0 * u, 2.8 * u, 0.8 * u)

    # Main camera body: brushed metal top/bottom plates + leatherette grip.
    c.fill("#d9d5cb")
    c.rect(6.5 * u, 22.0 * u, 87.0 * u, 50.0 * u, 5.5 * u)
    # Subtle lower bevel shadow on metal plate.
    c.fill("#b5b0a5")
    c.rect(6.5 * u, 64.0 * u, 87.0 * u, 8.0 * u, 4.5 * u)
    # Dark leatherette wrap across the mid-body.
    c.fill("#26292e")
    c.rect(6.5 * u, 32.5 * u, 87.0 * u, 33.5 * u, 1.5 * u)
    # Subtle leatherette sheen strip.
    c.fill("#343941")
    c.rect(8.5 * u, 34.0 * u, 83.0 * u, 2.2 * u, 0.8 * u)

    # Viewfinder window & rangefinder patch on top plate.
    c.fill("#1d2630")
    c.rect(14.5 * u, 25.0 * u, 11.0 * u, 5.2 * u, 1.0 * u)
    c.fill("#84b7d6")
    c.rect(16.0 * u, 26.0 * u, 4.2 * u, 1.6 * u, 0.5 * u)
    c.fill("#e6a23c")
    c.circle(77.5 * u, 27.6 * u, 2.3 * u)
    # Self-timer lever on left grip.
    c.fill("#c8c3b8")
    c.rect(17.0 * u, 42.0 * u, 4.5 * u, 13.5 * u, 2.0 * u)
    c.fill("#e24c38")
    c.circle(19.2 * u, 44.5 * u, 1.6 * u)

    # Multi-ring lens assembly (dd.Canvas.circle takes diameter).
    lcx, lcy = 50.0 * u, 49.5 * u
    c.fill("#181b1f")
    c.circle(lcx, lcy, 36.5 * u)
    c.fill("#d5d1c7")
    c.circle(lcx, lcy, 33.6 * u)
    # Knurled dark focus ring.
    c.fill("#2a2e35")
    c.circle(lcx, lcy, 29.8 * u)
    c.fill("#b8b3a8")
    c.circle(lcx, lcy, 24.4 * u)
    c.fill("#161b24")
    c.circle(lcx, lcy, 22.4 * u)
    # Deep coated glass front element.
    c.fill("#122b45")
    c.circle(lcx, lcy, 19.0 * u)
    c.fill("#1c4a6e")
    c.circle(lcx - 1.6 * u, lcy - 1.6 * u, 13.8 * u)
    c.fill("#0b1826")
    c.circle(lcx, lcy, 8.2 * u)
    # Lens coating reflections & catchlights.
    c.fill("#58c4c6")
    c.ellipse(lcx + 4.0 * u, lcy + 3.8 * u, 6.4 * u, 3.2 * u)
    c.fill("#d6efff")
    c.circle(lcx - 4.2 * u, lcy - 4.4 * u, 4.2 * u)
    c.fill("#ffffff")
    c.circle(lcx - 4.8 * u, lcy - 5.0 * u, 2.0 * u)
    c.circle(lcx + 3.4 * u, lcy - 2.6 * u, 1.5 * u)

    lay = dd.Layer.from_numpy(c.numpy(), density=density)
    _native.set_origin(lay, *at)
    return lay


def emblem_mark(width: float, at=(0.0, 0.0), density: float = D) -> dd.Layer:
    """A crisp geometric starburst-and-peaks logo mark on clean transparency."""
    w = h = width
    u = width / 100.0
    cx = cy = 50.0 * u
    c = dd.Canvas(w, h, density=density)
    c.no_stroke()

    # 14-point scalloped seal crest (non-circular graphic silhouette).
    pts = []
    n_pts = 14
    for i in range(n_pts * 2):
        ang = -math.pi / 2 + i * math.pi / n_pts
        r = (47.5 if i % 2 == 0 else 41.2) * u
        pts.append((cx + r * math.cos(ang), cy + r * math.sin(ang)))
    c.fill("#1d3557")
    c.polygon(pts)

    # Warm cream inner badge border & terracotta sky disc (circle takes diameter).
    c.fill("#f6efe2")
    c.circle(cx, cy, 2.0 * 35.8 * u)
    c.fill("#1d3557")
    c.circle(cx, cy, 2.0 * 32.8 * u)
    c.fill("#d95d39")
    c.circle(cx, cy, 2.0 * 29.6 * u)

    # Golden rising sun inside the crest.
    c.fill("#f2c14e")
    c.circle(cx, cy - 6.0 * u, 2.0 * 11.4 * u)
    c.fill("#fae08c")
    c.circle(cx, cy - 6.0 * u, 2.0 * 6.8 * u)

    # Layered geometric mountain peaks sitting on the horizon chord inside r=29.6.
    y_hor = 59.0
    dx_hor = math.sqrt(29.4 ** 2 - (y_hor - 50.0) ** 2)
    c.fill("#2b4c73")
    c.polygon([
        ((50.0 - dx_hor) * u, y_hor * u),
        (38.5 * u, 37.5 * u),
        (53.0 * u, 54.5 * u),
        (64.5 * u, 41.5 * u),
        ((50.0 + dx_hor) * u, y_hor * u),
    ])
    c.fill("#162842")
    c.polygon([
        ((50.0 - dx_hor) * u, y_hor * u),
        (45.5 * u, 44.5 * u),
        (58.5 * u, 56.0 * u),
        ((50.0 + dx_hor) * u, y_hor * u),
    ])
    # Crisp snow cap on the main peak.
    c.fill("#f6efe2")
    c.polygon([
        (38.5 * u, 37.5 * u),
        (34.0 * u, 43.8 * u),
        (37.6 * u, 42.1 * u),
        (40.2 * u, 44.3 * u),
        (43.2 * u, 43.0 * u),
    ])

    # Lower navy circular segment (clipped exactly to the inner disc).
    a0 = math.asin((y_hor - 50.0) / 29.6)
    a1 = math.pi - a0
    arc_pts = [
        (cx + 29.6 * u * math.cos(a), cy + 29.6 * u * math.sin(a))
        for a in np.linspace(a0, a1, 32)
    ]
    c.fill("#1d3557")
    c.polygon(arc_pts)
    # Crisp horizon divider bar.
    c.fill("#f6efe2")
    c.rect((50.0 - dx_hor + 1.0) * u, (y_hor - 1.0) * u, (2.0 * dx_hor - 2.0) * u, 2.2 * u, 0.8 * u)

    # 4-point compass star and flanking dots in the lower navy band.
    scx, scy = cx, 69.2 * u
    star = []
    for i in range(8):
        ang = -math.pi / 2 + i * math.pi / 4
        r = (6.4 if i % 2 == 0 else 2.1) * u
        star.append((scx + r * math.cos(ang), scy + r * math.sin(ang)))
    c.fill("#f2c14e")
    c.polygon(star)
    c.fill("#f6efe2")
    c.circle(36.5 * u, 68.5 * u, 2.0 * 1.9 * u)
    c.circle(63.5 * u, 68.5 * u, 2.0 * 1.9 * u)

    lay = dd.Layer.from_numpy(c.numpy(), density=density)
    _native.set_origin(lay, *at)
    return lay


def doodle_cactus(width: float, at=(0.0, 0.0), density: float = D) -> dd.Layer:
    """A hand-drawn potted cactus doodle built with the stroke engine on clean alpha."""
    w, h = width, width * 1.15
    u = width / 100.0
    lay = dd.Layer(w, h, density=density)

    def poly(pts):
        return np.array([(x * u, y * u) for x, y in pts], float)

    def oval_pts(cx, cy, rx, ry, n=36, rot=0.0):
        t = np.linspace(0, 2 * math.pi, n, endpoint=False)
        cr, sr = math.cos(rot), math.sin(rot)
        px = rx * np.cos(t)
        py = ry * np.sin(t)
        return np.stack([(cx + px * cr - py * sr) * u, (cy + px * sr + py * cr) * u], 1)

    def stroke(op, pts, seed=1, **kw):
        dd.sheets.call(op, lay, seed=seed, inch=INCH, points=pts, **kw)

    def fill_shape(shape, color, seed=1, **kw):
        dd.sheets.call("wash", lay, seed=seed, inch=INCH, shape=shape, color=color, **kw)

    ink = "#231b17"

    # Organic branching cactus lobes (drawn behind the pot rim).
    main_pad = oval_pts(50, 47, 13.5, 24.0)
    left_arm = oval_pts(31, 46, 9.2, 13.5, rot=-0.42)
    right_arm = oval_pts(69, 52, 8.8, 12.2, rot=0.48)
    for sh, col, sd in [
        (left_arm, "#52945a", 11),
        (left_arm, "#45824d", 12),
        (right_arm, "#579b5f", 13),
        (right_arm, "#45824d", 14),
        (main_pad, "#4e9156", 15),
        (main_pad, "#3f7d47", 16),
    ]:
        fill_shape(sh, col, seed=sd, grade=0.45, edge=0.55)

    # Gouache highlight and hand-drawn ink outlines on cactus lobes & ribs.
    stroke("brush", poly([(44, 30), (42, 46), (43, 62)]), seed=51, paint="gouache", color="#9ad18b", size=3.4 * u)
    for pts, sd in [
        (np.vstack([left_arm, left_arm[:2]]), 61),
        (np.vstack([right_arm, right_arm[:2]]), 62),
        (np.vstack([main_pad, main_pad[:2]]), 63),
    ]:
        stroke("pen", pts, seed=sd, nib="brush", color=ink, size=2.5 * u, pressure=0.72)

    for pts, sd in [
        (poly([(50, 26), (50, 64)]), 71),
        (poly([(43, 30), (42, 64)]), 72),
        (poly([(57, 30), (58, 64)]), 73),
        (poly([(30, 38), (33, 52)]), 74),
        (poly([(70, 44), (67, 57)]), 75),
    ]:
        stroke("pen", pts, seed=sd, nib="fine", color="#2d4c31", size=1.4 * u, pressure=0.55)
    spines = [
        [(37, 35), (34, 33)], [(63, 36), (66, 34)], [(37, 54), (34, 53)],
        [(63, 47), (66, 46)], [(24, 39), (21, 36)], [(76, 45), (79, 42)],
        [(49, 36), (51, 34)], [(49, 49), (51, 47)], [(49, 59), (51, 57)],
    ]
    for i, sp in enumerate(spines):
        stroke("pen", poly(sp), seed=80 + i, nib="fine", color=ink, size=1.5 * u, pressure=0.7)

    # Terracotta pot body and rim drawn in front of the cactus base.
    pot_body = poly([(28, 74), (72, 74), (65, 105), (35, 105)])
    pot_rim = poly([(23, 66), (77, 66), (75, 76), (25, 76)])
    for sh, col, sd in [
        (pot_body, "#cf6340", 21),
        (pot_body, "#bd5231", 22),
        (pot_rim, "#de734d", 23),
        (pot_rim, "#c75b38", 24),
        (pot_rim, "#cf6440", 25),
    ]:
        fill_shape(sh, col, seed=sd, grade=0.35, edge=0.45)
    stroke("brush", poly([(28, 70.5), (46, 70), (62, 70.5)]), seed=52, paint="gouache", color="#f2b89b", size=2.8 * u)
    for pts, sd in [
        (poly([(28, 75), (35, 105), (65, 105), (72, 75)]), 64),
        (poly([(23, 66), (77, 66), (75, 76), (25, 76), (23, 66)]), 65),
    ]:
        stroke("pen", pts, seed=sd, nib="brush", color=ink, size=2.5 * u, pressure=0.72)

    # Blooming coral flower perched on top of the main stem.
    for cx, cy, rx, ry, rot, sd in [
        (41, 21, 7.5, 5.2, -0.45, 31),
        (59, 21, 7.5, 5.2, 0.45, 32),
        (50, 16, 6.8, 8.2, 0.0, 33),
    ]:
        p = oval_pts(cx, cy, rx, ry, n=28, rot=rot)
        fill_shape(p, "#e85d75", seed=sd, grade=0.35, edge=0.5)
        fill_shape(p, "#dc4863", seed=sd + 10, grade=0.3, edge=0.4)
    center = oval_pts(50, 21, 4.8, 4.4, n=24)
    fill_shape(center, "#f4c95d", seed=41, grade=0.25, edge=0.3)
    stroke(
        "pen",
        poly([(37, 24), (35, 18), (43, 16), (47, 10), (53, 10), (57, 16), (65, 18), (63, 24)]),
        seed=66,
        nib="brush",
        color=ink,
        size=2.4 * u,
        pressure=0.7,
    )

    _native.set_origin(lay, *at)
    return lay


def desk(stock: str = "cardstock", w: float = 1000.0, h: float = 1000.0, seed: int = 1, density: float = D):
    """A sheet of real paper to put things on."""
    lay = dd.Layer(w, h, density=density)
    lay.paper(stock, _inch=INCH, _seed=seed)
    return lay


def on(stock, *items, w=1000.0, h=1000.0, seed=1, shadow="none"):
    """Pastes each item, where it sits in the document, onto a sheet of paper."""
    page = desk(stock, w, h, seed)
    for it in items:
        page.paste(image=it, shadow=shadow)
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

    def add(label, item, stock="cardstock", seed=1, shadow="none"):
        cells.append((label, on(stock, item, seed=seed, shadow=shadow)))

    add("photo, as is", portrait())
    add("sticker", ik(ik(portrait(), "trim", style="rounded"), "sticker"))
    add("sticker, gloss, peeling corner", ik(ik(portrait(), "trim", style="rounded"), "sticker", gloss=0.7, peel=0.22))
    add("trim torn", ik(portrait(), "trim", style="torn"), "kraft", shadow="contact")
    add("trim torn, top only", ik(portrait(), "trim", style="torn", sides="top"), "kraft", shadow="contact")
    add("trim scissor", ik(portrait(), "trim", style="scissor"), shadow="contact")
    add("trim deckle", ik(portrait(), "trim", style="deckle"), shadow="contact")
    add("trim pinking", ik(portrait(), "trim", style="pinking"), shadow="contact")
    add("trim rounded", ik(portrait(), "trim", style="rounded"), shadow="contact")
    small = PW * 0.82
    sat = ((1000 - small) / 2, (1000 - small * 1.185) / 2 - 40)
    add("frame instant", ik(photo("pearl-earring", small, crop=(0, 0.08, 1, 0.92), at=sat), "frame", style="instant"),
        "kraft", shadow="contact")
    add("frame print, aged", ik(photo("pearl-earring", small, at=sat), "frame", style="print"), "kraft",
        shadow="contact")
    # 36 x 24 mm: a full frame of 35mm film.
    add("frame film", ik(photo("pearl-earring", 600, crop=(0, 0.15, 1, 0.713), at=(200, 300)), "frame", style="film"),
        shadow="contact")
    add("frame slide", ik(photo("pearl-earring", 420, crop=(0, 0.12, 1, 0.81), at=(290, 330)), "frame",
                          style="slide"), shadow="contact")
    add("frame stamp", ik(photo("pearl-earring", 440, at=(280, 220)), "frame", style="stamp"), "kraft",
        shadow="contact")
    add("frame mat", ik(photo("pearl-earring", 420, at=(290, 250)), "frame", style="mat"), shadow="drop")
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
    page = on("kraft", ik(portrait(), "shadow", style="lifted"))
    ik(page, "push_pin", x=500, y=y0 + 40, size=60)
    cells.append(("push pin", page))
    # Color
    add("duotone", ik(portrait(), "duotone"))
    add("tritone", ik(portrait(), "tritone"))
    add("matched to the Earth", ik(portrait(), "match_color", reference=photo("blue-marble", 300)))
    add("matched to a palette", ik(portrait(), "match_color", palette=["#264653", "#2a9d8f", "#e9c46a", "#f4a261",
                                                                       "#e76f51"]))
    # Cutouts and procedural subjects as stickers
    add("sticker, cutout", ik(earth(560, at=(220, 220)), "sticker", border=18))
    t = ik(word("doodla", 190, "#e63946"), "sticker", border=22, gloss=0.5)
    page = desk("cardstock")
    page.paste(image=t, center=(500, 500), angle="-6deg")
    cells.append(("sticker, type", page))
    cam = ik(camera_cutout(620, at=(190, 260)), "sticker", border=18, gloss=0.6)
    page = desk("kraft")
    page.paste(image=cam, center=(500, 500), angle="-4deg")
    cells.append(("sticker, camera cutout", page))
    mark = ik(emblem_mark(580, at=(210, 210)), "sticker", border=18, gloss=0.75, peel=0.18)
    page = desk("cardstock")
    page.paste(image=mark, center=(500, 500), angle="3deg")
    cells.append(("sticker, logo mark", page))
    dood = ik(doodle_cactus(540, at=(230, 190)), "sticker", border=18, gloss=0.35)
    page = desk("kraft")
    page.paste(image=dood, center=(500, 500), angle="-3deg")
    cells.append(("sticker, stroke doodle", page))
    cam_sh = ik(camera_cutout(620, at=(190, 260)), "shadow", style="drop")
    page = desk("cardstock")
    page.paste(image=cam_sh, center=(500, 500), angle="4deg")
    cells.append(("cutout object, shadow", page))
    return cells


# ---------------------------------------------------------------------------
# Common jobs, one call each


def jobs():
    """Each common job as the one call an agent would write."""
    cells = []

    def snap(w=420.0, crop=(0, 0.06, 1, 0.9)):
        return photo("pearl-earring", w, crop=crop)

    page = desk("cardstock")
    page.paste(image=ik(snap(), "sticker"), center=(500, 500))
    cells.append(("photo.sticker()", page))
    page = desk("cardstock")
    ik(page, "place_photo", image=ik(snap(), "frame", style="print"), x=500, y=500)
    cells.append(("p.place_photo(print)", page))
    page = desk("kraft")
    ik(page, "place_photo", image=ik(snap(), "frame", style="print"), x=500, y=520, fix="tape", seed=4)
    cells.append(("p.place_photo(print, fix='tape')", page))
    page = desk("cardstock")
    ik(page, "place_photo", image=snap(), x=500, y=520, fix="tapes", seed=2)
    cells.append(("p.place_photo(photo, fix='tapes')", page))
    page = desk("kraft")
    ik(page, "place_photo", image=snap(), x=500, y=500, fix="corners", seed=3)
    cells.append(("p.place_photo(photo, fix='corners')", page))
    page = desk("cardstock")
    ik(page, "place_photo", image=ik(snap(), "frame", style="print", age=0.3), x=500, y=520, fix="pin", seed=5)
    cells.append(("p.place_photo(print, fix='pin')", page))
    page = desk("cardstock")
    ik(page, "place_photo", image=ik(snap(), "frame", style="print"), x=500, y=520, fix="clip", seed=6)
    cells.append(("p.place_photo(print, fix='clip')", page))
    page = desk("kraft")
    inst = ik(snap(380, crop=(0, 0.06, 1, 0.9)), "frame", style="instant", caption="summer '24")
    ik(page, "place_photo", image=inst, x=500, y=500, seed=7)
    cells.append(("photo.frame(style='instant', caption=...)", page))
    page = desk("kraft")
    ik(page, "place_photo", image=ik(snap(), "frame", style="instant", caption="Delft, 1665", caption_color="#1a1a1a"),
       x=500, y=500, fix="tapes", seed=8)
    cells.append(("instant, black ink, corner tapes", page))
    page = desk("cardstock")
    ik(page, "place_photo", image=ik(ik(snap(), "trim", style="torn"), "frame", style="print", size=0.1), x=500, y=500,
       fix="tape", seed=9)
    cells.append(("torn scrap, taped", page))
    return cells


def scrapbook_one_call(px_width):
    """``dd.collage(images, layout='scrapbook')`` on a kraft page: the whole job in one call."""
    W, H = 1400.0, 1000.0
    d = px_width / W
    page = desk("kraft", W, H, seed=12, density=d)
    pics = crops(density=d * 1.2)[:9]
    col = dd.collage(images=pics, layout="scrapbook", like=page, seed=3, _inch=INCH)
    page.paste(image=col)
    return page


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
    # A film strip across the bottom left.
    film = ik(photo("pearl-earring", 210, crop=(0.05, 0.25, 0.95, 0.85), at=(140, 640), density=d), "frame",
              style="film", seed=2)
    page.paste(image=film, angle="-3deg", shadow="drop")
    # A stamp, clipped.
    st = ik(photo("pearl-earring", 150, crop=(0.25, 0.15, 0.85, 0.7), at=(560, 600), density=d), "frame",
            style="stamp")
    page.paste(image=st, angle="-5deg", shadow="drop")
    ik(page, "paper_clip", x=610, y=595, angle="86deg", size=110, color="#d9a62e")
    # Non-rectangular cutout stickers: logo mark, stroke doodle, camera, and type.
    ik(page, "paste", image=ik(emblem_mark(200, at=(770, 560), density=d), "sticker", border=9, gloss=0.65, peel=0.16),
       angle="6deg")
    ik(page, "paste", image=ik(doodle_cactus(210, at=(1090, 560), density=d), "sticker", border=10, gloss=0.35),
       angle="-5deg")
    ik(page, "paste", image=ik(word("hello", 100, "#e76f51", at=(840, 800), density=d), "sticker", border=11,
                               peel=0.12), angle="-8deg")
    ik(page, "paste", image=ik(camera_cutout(195, at=(380, 740), density=d), "sticker", border=8, gloss=0.55),
       angle="8deg")
    # A deckled snapshot pinned to the page.
    dk = ik(photo("pearl-earring", 200, crop=(0.0, 0.5, 1.0, 1.0), at=(810, 380), density=d), "trim",
            style="deckle")
    page.paste(image=ik(dk, "frame", style="print", size=10, age=0.2), angle="10deg", shadow="lifted")
    ik(page, "push_pin", x=920, y=400, size=30, color="#2a9d8f")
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
        x.duotone(dark_color=pals[n]["darkest"], light_color=pals[n]["lightest"])
        cells.append(x)
        labels.append("duotone, own dark and light")
        x = l.copy()
        x.tritone(dark_color=pals[n]["darkest"], mid_color=pals[n]["accent"], light_color=pals[n]["lightest"])
        cells.append(x)
        labels.append("tritone, own palette")
        cells.append(card(l, pals[n], n))
        labels.append("a card in its colors")
    return cells, labels


def card(pic, pal, title):
    """Elements that match a picture: a gradient from its palette behind it, the title in
    its darkest color, a rule in its accent, and a second picture graded to it."""
    W = 500.0
    c = dd.Canvas(W, W, density=pic.density)
    c.no_stroke()
    c.background(c.linear_gradient(0, 0, 0, W, [pal["lightest"], pal["colors"][1]]))
    c.paste(image=pic, center=(W / 2, W * 0.42), width=W * 0.62)
    c.fill(pal["darkest"])
    c.text_font("Playfair Display")
    c.text_size(W * 0.075)
    c.text_align(dd.CENTER, dd.CENTER)
    c.text(title.replace("-", " "), W / 2, W * 0.86)
    c.fill(pal["accent"])
    c.rect(W * 0.38, W * 0.92, W * 0.24, W * 0.012)
    return c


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
        page.paste(image=col, center=(col.extent[2] / 2, col.extent[3] / 2))
        cells.append(page)
        labels.append(f"collage {layout}")
    return cells, labels


# ---------------------------------------------------------------------------
# Harness hooks

ARGS = {
    "tape": {"center": (500.0, 80.0), "angle": "-8deg"},
    "photo_corners": {"rect": (150.0, 150.0, 700.0, 700.0)},
    "paper_clip": {"center": (200.0, 60.0), "angle": "80deg"},
    "push_pin": {"center": (500.0, 90.0)},
    "paste": {"center": (500.0, 500.0), "scale": 0.6, "angle": "6deg", "shadow": "lifted"},
    "place_photo": {"center": (500.0, 500.0), "width": 600.0, "fix": "tape"},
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
    "place_photo": "pearl-earring",
}
TARGETS = {
    "sticker": 50.0,
    "trim": 80.0,
    "palette": 30.0,
    "frame": 150.0,
    "shadow": 150.0,
    "paste": 150.0,
    "place_photo": 150.0,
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
    sections.append(grid(pc, pl, cols=8, cell=round(px * 5 / 8),
                         title="Palettes from three pictures, matched variants, and a card in each one's colors"))
    cc, cl = collages()
    sections.append(grid(cc, cl, cols=2, cell=round(px * 2.5), title="Collage layouts: grid, scatter, stack, fan"))
    jb = jobs()
    sections.append(grid([c for _, c in jb], [lab for lab, _ in jb], cols=5, cell=px, title="Common jobs, one call each"))
    sections.append(grid([scrapbook_one_call(px * 5)], ["dd.collage(photos, layout='scrapbook', like=page)"], cols=1,
                         cell=(px * 5, round(px * 5 * 1000 / 1400)), title="Scrapbook these photos, one call"))
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out
