"""Showcase contact sheet for the relief family.

    python sheets/relief.py [out/sheets/relief.png]

Lighting sweeps on one relief, every profile, blind emboss and deboss of type and an
ornament on several grounds, every foil on dark and light stock with a close-up, and
spot gloss. Shapes are drawn here with numpy and Pillow so the sheet stands alone.
"""

from __future__ import annotations

import math
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import doodla as dd

INCH = 200.0  # document units per inch; one unit is one pixel at density 1
CELL = 300
GAP = 14
LABEL_H = 22
SHEET_W = 2200


# ---------------------------------------------------------------------------
# Shapes


def font(size: int, serif: bool = True) -> ImageFont.ImageFont:
    names = ["DejaVuSerif-Bold.ttf", "LiberationSerif-Bold.ttf"] if serif else ["DejaVuSans-Bold.ttf"]
    for n in names:
        try:
            return ImageFont.truetype(n, size)
        except OSError:
            pass
    return ImageFont.load_default(size)


def text_alpha(text: str, w: int, h: int, size: int, serif: bool = True, ss: int = 4) -> np.ndarray:
    """Antialiased coverage of centered text, supersampled `ss` times."""
    img = Image.new("L", (w * ss, h * ss), 0)
    d = ImageDraw.Draw(img)
    f = font(size * ss, serif)
    box = d.textbbox((0, 0), text, font=f)
    x = (w * ss - (box[2] - box[0])) / 2 - box[0]
    y = (h * ss - (box[3] - box[1])) / 2 - box[1]
    d.text((x, y), text, fill=255, font=f)
    a = np.asarray(img, np.float32) / 255.0
    return a.reshape(h, ss, w, ss).mean((1, 3))


def supersample(fn, w: int, h: int, ss: int = 4) -> np.ndarray:
    """Coverage of the region where fn(x, y) is True, box-filtered."""
    yy, xx = np.mgrid[0 : h * ss, 0 : w * ss].astype(np.float32)
    inside = fn((xx + 0.5) / ss, (yy + 0.5) / ss)
    return inside.astype(np.float32).reshape(h, ss, w, ss).mean((1, 3))


def rosette(w: int, h: int, scale: float = 1.0) -> np.ndarray:
    """An eight-petal ornament with a ring and a center boss."""
    cx, cy = w / 2, h / 2
    rr = min(w, h) * 0.42 * scale

    def fn(x, y):
        dx, dy = x - cx, y - cy
        r = np.hypot(dx, dy)
        t = np.arctan2(dy, dx)
        petals = r < rr * (0.62 + 0.38 * np.abs(np.cos(4 * t)) ** 0.7)
        hole = (r > rr * 0.30) & (r < rr * 0.40)
        ring = (r > rr * 0.88) & (r < rr * 0.98)
        return (petals & ~hole) | ring

    return supersample(fn, w, h)


def star(w: int, h: int, points: int = 5) -> np.ndarray:
    cx, cy = w / 2, h / 2
    rr = min(w, h) * 0.42

    def fn(x, y):
        dx, dy = x - cx, y - cy
        r = np.hypot(dx, dy)
        t = np.arctan2(dy, dx) + math.pi / 2
        k = np.cos(math.pi / points) / np.cos((t % (2 * math.pi / points)) - math.pi / points)
        return r < rr * (0.45 + 0.55 * (k - np.cos(math.pi / points)) / (1 - np.cos(math.pi / points)))

    return supersample(fn, w, h)


def monogram(w: int, h: int, letters: str = "R") -> np.ndarray:
    """A letter in a ring, the classic stationery seal."""
    cx, cy = w / 2, h / 2
    rr = min(w, h) * 0.44
    ring = supersample(lambda x, y: (np.hypot(x - cx, y - cy) > rr * 0.86) & (np.hypot(x - cx, y - cy) < rr), w, h)
    return np.maximum(ring, text_alpha(letters, w, h, int(min(w, h) * 0.5)))


def shape_layer(alpha: np.ndarray, density: float = 1.0) -> dd.Layer:
    h, w = alpha.shape
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., 3] = alpha
    return dd.Layer.from_numpy(rgba, density=density)


# ---------------------------------------------------------------------------
# Grounds


def ground(w: int, h: int, color, grain: float = 0.02, seed: int = 1, density: float = 1.0) -> dd.Layer:
    """A plain toned sheet with a faint, soft grain."""
    rng = np.random.default_rng(seed)
    c = np.asarray(color, np.float32)
    if c.max() > 1:
        c = c / 255.0
    n = rng.standard_normal((h, w)).astype(np.float32)
    g = dd.Layer.from_numpy(np.dstack([n * 0.5 + 0.5] * 3 + [np.ones_like(n)]), density=density)
    g.blur(0.7 / density, linear=False, edges="wrap")
    n = (g.numpy()[..., 0] - 0.5) * 2
    rgba = np.ones((h, w, 4), np.float32)
    rgba[..., :3] = np.clip(c[None, None, :] * (1 + grain * n[..., None]), 0, 1)
    return dd.Layer.from_numpy(rgba, density=density)


PAPERS = {
    "cream": (0.95, 0.93, 0.87),
    "bright white": (0.97, 0.97, 0.96),
    "gray blue": (0.62, 0.68, 0.74),
    "kraft": (0.68, 0.54, 0.39),
    "black": (0.10, 0.10, 0.11),
}


def to_image(layer: dd.Layer) -> Image.Image:
    a = layer.numpy()
    rgb = a[..., :3] * a[..., 3:4] + (1 - a[..., 3:4])
    return Image.fromarray((np.clip(rgb, 0, 1) * 255 + 0.5).astype(np.uint8), "RGB")


def kw(**k):
    """Keyword arguments for every op call: the sheet's physical scale."""
    k["_inch"] = INCH
    return k


# ---------------------------------------------------------------------------
# Sheet layout


class Sheet:
    def __init__(self, title: str):
        self.title = title
        self.sections: list[tuple[str, list[tuple[str, Image.Image]]]] = []

    def section(self, name: str):
        self.sections.append((name, []))

    def add(self, label: str, img: Image.Image):
        self.sections[-1][1].append((label, img))

    def render(self) -> Image.Image:
        lab = font(15, serif=False)
        head = font(22, serif=False)
        y = 60
        layout = []
        for name, cells in self.sections:
            layout.append(("head", name, y))
            y += 34
            x = GAP
            row_h = 0
            for label, img in cells:
                if x + img.width > SHEET_W - GAP:
                    x = GAP
                    y += row_h + LABEL_H + GAP
                    row_h = 0
                layout.append(("cell", (label, img), (x, y)))
                x += img.width + GAP
                row_h = max(row_h, img.height)
            y += row_h + LABEL_H + GAP * 2
        out = Image.new("RGB", (SHEET_W, y), (236, 236, 234))
        d = ImageDraw.Draw(out)
        d.text((GAP, 16), self.title, fill=(30, 30, 30), font=font(28, serif=False))
        for kind, item, pos in layout:
            if kind == "head":
                d.text((GAP, pos), item, fill=(40, 40, 40), font=head)
            else:
                label, img = item
                x, yy = pos
                out.paste(img, (x, yy))
                d.text((x + 2, yy + img.height + 3), label, fill=(60, 60, 60), font=lab)

        return out


# ---------------------------------------------------------------------------
# Content


def lighting(sheet: Sheet):
    sheet.section("Relief lighting: one relief, light angle sweep (elevation 35 deg)")
    s = 220
    shape = shape_layer(rosette(s, s))
    h = dd.relief_height(shape, profile="round", width="1.6mm", depth="0.6mm", _inch=INCH)
    for deg in range(-180, 180, 45):
        layer = ground(s, s, PAPERS["cream"]).relief(h, **kw(light_angle=f"{deg}deg"))
        sheet.add(f"angle {deg}", to_image(layer))
    sheet.section("Elevation sweep, then colored and positioned light, gloss, shadow and occlusion")
    for deg in (10, 25, 45, 70):
        layer = ground(s, s, PAPERS["cream"]).relief(h, **kw(light_elevation=f"{deg}deg"))
        sheet.add(f"elevation {deg}", to_image(layer))
    layer = ground(s, s, (0.8, 0.8, 0.8)).relief(
        h, **kw(light_color="#ffb070", ambient_color="#5070c0", ambient=0.45, light_elevation="25deg")
    )
    sheet.add("warm key, cool ambient", to_image(layer))
    layer = ground(s, s, PAPERS["cream"]).relief(h, **kw(light_position=(30, 30, 90)))
    sheet.add("positioned light", to_image(layer))
    layer = ground(s, s, (0.55, 0.15, 0.12)).relief(h, **kw(specular=1.0, gloss=0.75, strength=1.5))
    sheet.add("glossy, strength 1.5", to_image(layer))
    layer = ground(s, s, PAPERS["cream"]).relief(h, **kw(shadow=0.0, occlusion=0.0))
    sheet.add("no shadow, no occlusion", to_image(layer))
    layer = ground(s, s, PAPERS["cream"]).relief(h, **kw(shadow=1.0, occlusion=0.8, light_elevation="18deg"))
    sheet.add("deep shadow + occlusion", to_image(layer))


def profiles(sheet: Sheet):
    sheet.section("Profiles: heights from a shape (relief_height), lit with relief()")
    s = 240
    alpha = np.maximum(text_alpha("Rg", s, s, 150), 0)
    shape = shape_layer(alpha)
    for prof in ("flat", "round", "chisel", "pillow", "ridge", "cove"):
        width = {"chisel": "2.5mm", "pillow": "1.6mm"}.get(prof, "1.0mm")
        h = dd.relief_height(shape, profile=prof, width=width, depth="0.5mm", _inch=INCH)
        layer = ground(s, s, (0.78, 0.76, 0.72)).relief(h, **kw(light_elevation="30deg"))
        sheet.add(prof, to_image(layer))
    h = dd.relief_height(shape, profile="chisel", width="2.5mm", depth="-0.5mm", _inch=INCH)
    layer = ground(s, s, (0.78, 0.76, 0.72)).relief(h, **kw(light_elevation="30deg"))
    sheet.add("chisel, carved in", to_image(layer))
    hf = dd.relief_height(shape, profile="flat", width="1mm", depth="0.4mm", _inch=INCH)
    img = Image.fromarray((np.clip(hf.numpy() / hf.min_max()[1], 0, 1) * 255).astype(np.uint8), "L").convert("RGB")
    sheet.add("the height field itself", img)


def blind(sheet: Sheet):
    sheet.section("Blind emboss and deboss of type and an ornament on several grounds")
    w, h = CELL, CELL
    word = shape_layer(text_alpha("Ivy", w, h, 120))
    orn = shape_layer(rosette(w, h, 0.9))
    seal = shape_layer(monogram(w, h, "A"))
    for name, col in PAPERS.items():
        sheet.add(f"emboss, {name}", to_image(ground(w, h, col).emboss(word, **kw())))
        sheet.add(f"deboss, {name}", to_image(ground(w, h, col).deboss(orn, **kw())))
    sheet.add("emboss seal, round", to_image(ground(w, h, PAPERS["cream"]).emboss(seal, **kw(profile="round"))))
    sheet.add(
        "deep deboss, low light",
        to_image(ground(w, h, PAPERS["bright white"]).deboss(seal, **kw(depth="0.5mm", light_elevation="20deg"))),
    )


def foils(sheet: Sheet):
    sheet.section("Foil on light and dark stock")
    w, h = CELL, CELL
    word = shape_layer(np.maximum(text_alpha("Gilt", w, h, 110), 0))
    seal = shape_layer(monogram(w, h, "M"))
    metals = ["gold", "silver", "rose_gold", "copper", "bronze", "pewter"]
    for m in metals:
        sheet.add(f"{m}, cream", to_image(ground(w, h, PAPERS["cream"]).foil(word, **kw(metal=m))))
        sheet.add(f"{m}, black", to_image(ground(w, h, (0.08, 0.09, 0.12)).foil(seal, **kw(metal=m))))
    sheet.section("Colored and matte foils, finishes, environments, wear")
    for col, name in (("#1f4fb8", "blue"), ("#b81f2e", "red"), ("#1f8a4c", "green"), ("#111111", "black")):
        base = PAPERS["cream"] if name != "black" else (0.86, 0.84, 0.80)
        sheet.add(f"{name} foil", to_image(ground(w, h, base).foil(seal, **kw(color=col))))
    for fin in ("mirror", "bright", "satin", "matte"):
        sheet.add(f"gold, {fin}", to_image(ground(w, h, (0.13, 0.2, 0.18)).foil(seal, **kw(finish=fin))))
    for env in ("softbox", "window", "dark", "sky"):
        sheet.add(f"silver, {env}", to_image(ground(w, h, (0.15, 0.15, 0.18)).foil(word, **kw(metal="silver", environment=env))))
    for wear in (0.4, 1.0):
        sheet.add(f"gold, wear {wear}", to_image(ground(w, h, PAPERS["kraft"]).foil(seal, **kw(wear=wear, seed=4))))
    sheet.add("copper, sheen turned", to_image(ground(w, h, (0.1, 0.1, 0.1)).foil(seal, **kw(metal="copper", sheen_angle="90deg"))))
    sheet.add("gold, no texture", to_image(ground(w, h, PAPERS["cream"]).foil(seal, **kw(texture=0))))

    sheet.section("Close-up: gold foil at 4x density (crop)")
    d = 4.0
    cw, ch = 220, 110
    big = shape_layer(text_alpha("Gold", int(cw * d), int(ch * d), int(80 * d)), density=d)
    g = ground(int(cw * d), int(ch * d), PAPERS["cream"], density=d).foil(big, **kw(wear=0.3))
    img = to_image(g)
    sheet.add("gold, crop at 4x", img.crop((60, 60, 60 + 760, 60 + 380)))
    s2 = shape_layer(text_alpha("Gold", int(cw * d), int(ch * d), int(80 * d)), density=d)
    g = ground(int(cw * d), int(ch * d), (0.08, 0.09, 0.12), density=d).foil(s2, **kw(metal="silver", finish="satin"))
    sheet.add("silver satin, crop at 4x", to_image(g).crop((60, 60, 60 + 760, 60 + 380)))


def gloss(sheet: Sheet):
    sheet.section("Spot gloss over print")
    w, h = CELL, CELL
    for name, col, shp in (
        ("on red", (0.72, 0.12, 0.12), shape_layer(monogram(w, h, "G"))),
        ("on navy", (0.08, 0.13, 0.28), shape_layer(rosette(w, h, 0.9))),
        ("on black", (0.06, 0.06, 0.06), shape_layer(text_alpha("Gloss", w, h, 90))),
    ):
        sheet.add(f"spot gloss {name}", to_image(ground(w, h, col).spot_gloss(shp, **kw())))
    stripes = ground(w, h, PAPERS["bright white"])
    a = stripes.numpy()
    yy, xx = np.mgrid[0:h, 0:w]
    band = ((xx + yy) // 24) % 2 == 0
    a[band, :3] = (0.95, 0.55, 0.15)
    stripes = dd.Layer.from_numpy(a)
    sheet.add("spot gloss on pattern", to_image(stripes.spot_gloss(shape_layer(star(w, h)), **kw())))
    sheet.add("satin varnish", to_image(ground(w, h, (0.72, 0.12, 0.12)).spot_gloss(shape_layer(monogram(w, h, "S")), **kw(roughness=0.25))))


def main():
    out = Path(sys.argv[1] if len(sys.argv) > 1 else "out/sheets/relief.png")
    out.parent.mkdir(parents=True, exist_ok=True)
    t = time.perf_counter()
    sheet = Sheet("doodla relief: lighting, profiles, emboss, deboss, foil, spot gloss")
    lighting(sheet)
    profiles(sheet)
    blind(sheet)
    foils(sheet)
    gloss(sheet)
    sheet.render().save(out)
    print(f"wrote {out} in {time.perf_counter() - t:.1f}s")


if __name__ == "__main__":
    main()
