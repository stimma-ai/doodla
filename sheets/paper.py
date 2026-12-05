"""Paper: every stock under the same light, close-ups, edges, handling, rulings,
age, and a seamless tile."""

import numpy as np
from _common import dd, grid

from doodla.sheets import INCH

TITLE = "paper"

STOCKS = [c for s in dd.ops() if s["name"] == "paper" for c in s["params"][0]["choices"]]
DARK = (0.16, 0.16, 0.18)


def _disc_field(n=200):
    yy, xx = np.mgrid[0:n, 0:n] / n
    r = np.hypot(xx - 0.5, yy - 0.5)
    ring = ((r > 0.3) & (r < 0.36)) | ((np.abs(xx - 0.5) < 0.03) & (r < 0.3)) | ((np.abs(yy - 0.5) < 0.03) & (r < 0.3))
    return dd.Field(ring.astype(np.float32), extent=(250.0, 250.0, 500.0, 500.0))


ARGS = {
    "perforate": {"points": [(80.0, 500.0), (920.0, 500.0)]},
    "punch": {"points": [(120.0, 250.0), (120.0, 500.0), (120.0, 750.0)]},
    "watermark": {"shape": _disc_field()},
    "fold": {"pattern": "letter"},
}
TARGETS = {
    "paper": 300.0,
    "paper_edge": 150.0,
    "fold": 150.0,
    "crumple": 150.0,
    "wrinkle": 150.0,
    "curl": 150.0,
    "ruling": 150.0,
    "watermark": 150.0,
    "age": 150.0,
}


@dd.program(size=("8.5in", "11in"))
def letter(p, stock: str = "cotton_rag"):
    """A letter on deckled rag paper, ruled, folded in thirds, a little aged."""
    p.paper(stock)
    p.paper_edge(style="deckle", margin="0.25in")
    p.ruling(style="ruled")
    p.fold(pattern="letter")
    p.age(strength=0.4)


PROGRAMS = {"letter": letter}


def blank(w_in, h_in, px_long):
    """A transparent layer w_in x h_in inches with its long edge px_long pixels."""
    return dd.Layer(w_in * INCH, h_in * INCH, density=px_long / (max(w_in, h_in) * INCH))


def on(layer, op, *args, seed=1, **kw):
    """Runs a paper op with physical scale set (the program renderer does this)."""
    return getattr(layer, op)(*args, _inch=INCH, _seed=seed, **kw)


def on_dark(layer):
    """The layer composited over a dark table."""
    a = layer.numpy()
    out = np.empty_like(a)
    out[..., :3] = a[..., :3] * a[..., 3:4] + np.array(DARK, np.float32) * (1 - a[..., 3:4])
    out[..., 3] = 1
    return out


def on_light(layer, bg=(0.95, 0.94, 0.91)):
    """The layer composited over a light table."""
    a = layer.numpy()
    out = np.empty_like(a)
    out[..., :3] = a[..., :3] * a[..., 3:4] + np.array(bg, np.float32) * (1 - a[..., 3:4])
    out[..., 3] = 1
    return out


def on_underlay(layer, zoom: bool = False, ground=(244, 241, 235)):
    """Composites a translucent sheet over a light ground with type and shapes
    underneath so translucency, milkiness, and fiber structure read clearly."""
    from PIL import Image, ImageDraw
    from doodla.sheets import _font

    a = layer.numpy()
    h, w = a.shape[:2]
    bg_img = Image.new("RGB", (w, h), ground)
    draw = ImageDraw.Draw(bg_img)
    ink = (34, 33, 38)
    accent = (158, 56, 48)
    s = min(w, h)
    if zoom:
        # Close-up: a bold stroke and dark geometric band passing underneath so
        # fibers and milkiness read against both light and dark grounds.
        draw.rectangle([int(w * 0.08), int(h * 0.56), int(w * 0.92), int(h * 0.72)], fill=ink)
        draw.ellipse([int(w * 0.56), int(h * 0.14), int(w * 0.88), int(h * 0.46)], fill=accent)
        draw.text((int(w * 0.10), int(h * 0.12)), "Aa", fill=ink, font=_font(int(s * 0.34)))
    else:
        # 3-inch swatch: specimen typography, fine rule, and an ink seal beneath.
        draw.line([(int(w * 0.10), int(h * 0.24)), (int(w * 0.90), int(h * 0.24))], fill=ink, width=max(2, s // 160))
        draw.text((int(w * 0.10), int(h * 0.28)), "Aa", fill=ink, font=_font(int(s * 0.28)))
        draw.text((int(w * 0.11), int(h * 0.62)), "SPECIMEN 120", fill=ink, font=_font(int(s * 0.08)))
        draw.line([(int(w * 0.10), int(h * 0.76)), (int(w * 0.90), int(h * 0.76))], fill=ink, width=max(2, s // 180))
        cx, cy, r = int(w * 0.74), int(h * 0.46), int(s * 0.14)
        draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=accent)
        r2 = int(r * 0.55)
        draw.ellipse([cx - r2, cy - r2, cx + r2, cy + r2], outline=ground, width=max(2, s // 140))

    bg = np.asarray(bg_img, np.float32) / 255.0
    out = np.empty_like(a)
    out[..., :3] = a[..., :3] * a[..., 3:4] + bg * (1 - a[..., 3:4])
    out[..., 3] = 1
    return out


def stock_cells(inches, px):
    cells = []
    zoom = inches < 1.0
    for s in STOCKS:
        lay = blank(inches, inches, px)
        on(lay, "paper", s, seed=4)
        if s in ("vellum", "washi"):
            cells.append(on_underlay(lay, zoom=zoom))
        elif s == "parchment":
            cells.append(on_light(lay))
        else:
            cells.append(on_dark(lay))
    return cells


def edges(px):
    out = []
    specs = [
        ("deckle, cold press", "cold_press", dict(style="deckle")),
        ("deckle on two sides, handmade", "handmade", dict(style="deckle", sides="top right")),
        ("torn, construction", "construction", dict(style="torn")),
        ("torn, kraft", "kraft", dict(style="torn", sides="right bottom")),
        ("cut, rounded corners", "cardstock", dict(style="cut", radius=0.3 * INCH)),
        ("torn, washi", "washi", dict(style="torn", roughness=0.7, fringe=2.0)),
    ]
    for label, stock, kw in specs:
        lay = blank(4, 3, px)
        on(lay, "paper", stock, seed=2)
        on(lay, "paper_edge", margin=0.35 * INCH, seed=3, **kw)
        if stock == "washi":
            out.append((label, on_underlay(lay, ground=(176, 168, 155))))
        else:
            out.append((label, on_dark(lay)))
    lay = blank(4, 3, px)
    on(lay, "paper", "laid", seed=5)
    on(lay, "paper_edge", style="cut", margin=0.35 * INCH, seed=3)
    on(lay, "perforate", points=[(2.9 * INCH, 0.3 * INCH), (2.9 * INCH, 2.7 * INCH)])
    out.append(("perforated stub", on_dark(lay)))
    lay = blank(4, 3, px)
    on(lay, "paper", "hot_press", seed=6)
    on(lay, "paper_edge", style="cut", margin=0.35 * INCH, seed=3)
    on(lay, "ruling", style="ruled", spacing=0.22 * INCH, top=0.7 * INCH, margin=1.0 * INCH)
    on(lay, "punch", points=[(0.65 * INCH, y * INCH) for y in (0.75, 1.5, 2.25)])
    out.append(("punched, ruled", on_dark(lay)))
    return out


def handling(px):
    out = []
    lay = blank(3.4, 4.4, px)
    on(lay, "paper", "cotton_rag", seed=7)
    on(lay, "paper_edge", style="cut", margin=0.2 * INCH)
    on(lay, "fold", pattern="letter")
    out.append(("letter fold", on_dark(lay)))
    lay = blank(4.4, 3.4, px)
    on(lay, "paper", "cardstock", seed=8)
    on(lay, "paper_edge", style="cut", margin=0.2 * INCH)
    on(lay, "fold", pattern="gate")
    out.append(("gate fold", on_dark(lay)))
    lay = blank(4.4, 3.4, px)
    on(lay, "paper", "newsprint", seed=9)
    on(lay, "paper_edge", style="cut", margin=0.2 * INCH)
    on(lay, "fold", pattern="map")
    out.append(("map fold", on_dark(lay)))
    lay = blank(4, 4, px)
    on(lay, "paper", "recycled", seed=10)
    on(lay, "paper_edge", style="cut", margin=0.2 * INCH)
    on(lay, "crumple", seed=11)
    out.append(("crumpled", on_dark(lay)))
    lay = blank(4, 4, px)
    on(lay, "paper", "kraft", seed=12)
    on(lay, "paper_edge", style="cut", margin=0.2 * INCH)
    on(lay, "wrinkle", seed=13)
    out.append(("wrinkled kraft", on_dark(lay)))
    lay = blank(4, 4, px)
    on(lay, "paper", "hot_press", seed=14)
    on(lay, "paper_edge", style="cut", margin=0.2 * INCH)
    on(lay, "fold", pattern="quarter", sharpness=0.0, strength=0.8)
    out.append(("soft creases", on_dark(lay)))
    lay = blank(4, 4, px)
    on(lay, "paper", "cardstock", seed=15)
    on(lay, "paper_edge", style="cut", margin=0.45 * INCH)
    on(lay, "curl", side="bottom_right", size=1.6 * INCH)
    out.append(("curled corner", on_dark(lay)))
    lay = blank(3.4, 4.4, px)
    on(lay, "paper", "laid", seed=16)
    on(lay, "paper_edge", style="deckle", margin=0.15 * INCH, seed=17)
    on(lay, "ruling", style="ruled", spacing=0.3 * INCH)
    on(lay, "fold", pattern="half", strength=0.6)
    on(lay, "age", strength=0.8, seed=18)
    out.append(("aged letter", on_dark(lay)))
    return out


def rulings(px):
    out = []
    for style, stock in [("ruled", "cardstock"), ("graph", "hot_press"), ("dots", "cotton_rag"),
                         ("ledger", "laid"), ("staves", "cold_press")]:
        lay = blank(4, 4, px)
        on(lay, "paper", stock, seed=20)
        on(lay, "ruling", style=style)
        out.append((style, lay))
    yy, xx = np.mgrid[0:256, 0:256] / 256
    r = np.hypot(xx - 0.5, yy - 0.5)
    crest = (((r > 0.28) & (r < 0.33)) | ((np.abs(yy - 0.5) < 0.035) & (r < 0.28))
             | ((np.abs(xx - 0.5) < 0.035) & (r < 0.28))).astype(np.float32)
    mark = dd.Field(crest, extent=(1.0 * INCH, 1.0 * INCH, 2.0 * INCH, 2.0 * INCH))
    for wstyle, stock, strength in [
        ("dark", "laid", 0.9),
        ("light", "kraft", 1.1),
        ("shaded", "laid", 1.1),
    ]:
        lay = blank(4, 4, px)
        on(lay, "paper", stock, seed=21)
        on(lay, "watermark", shape=mark, style=wstyle, strength=strength)
        out.append((f"watermark ({wstyle})", lay))
    return out


def tiles(px):
    out = []
    for stock in ["cold_press", "kraft", "linen", "washi"]:
        lay = blank(2, 2, px // 2)
        on(lay, "paper", stock, tile=True, seed=30)
        a = on_light(lay, bg=(0.90, 0.88, 0.84)) if stock == "washi" else on_dark(lay)
        big = np.concatenate([np.concatenate([a, a], 1)] * 2, 0)
        err = lay.seam_error() if hasattr(lay, "seam_error") else None
        lab = f"{stock} tile 2x2" + (f", seam {err:.2f}" if isinstance(err, float) else "")
        out.append((lab, big))
    return out


def sheet():
    from PIL import Image

    px = 480
    sections = [
        grid(stock_cells(3.0, px), STOCKS, cols=4, cell=px, title="Stocks, 3 inches, same light"),
        grid(stock_cells(0.45, px), STOCKS, cols=4, cell=px, title="Close-ups, 0.45 inch"),
    ]
    e = edges(px)
    sections.append(grid([c for _, c in e], [l for l, _ in e], cols=4, cell=(px, int(px * 0.75)), title="Edges"))
    hnd = handling(px)
    sections.append(grid([c for _, c in hnd], [l for l, _ in hnd], cols=4, cell=px, title="Folds and handling, age"))
    r = rulings(px)
    sections.append(grid([c for _, c in r], [l for l, _ in r], cols=4, cell=px, title="Rulings and watermarks"))
    t = tiles(px)
    sections.append(grid([c for _, c in t], [l for l, _ in t], cols=4, cell=px, title="Seamless tiles"))
    w = max(s.width for s in sections)
    h = sum(s.height for s in sections)
    out = Image.new("RGB", (w, h), (244, 242, 238))
    y = 0
    for s in sections:
        out.paste(s, (0, y))
        y += s.height
    return out
