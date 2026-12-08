"""Showcase for the effects family: distortions, stylize, light, layer styles.

``./dev sheet effects`` writes one sheet per group to
``out/sheets/effects-<group>.png``; ``python sheets/effects.py [group ...]`` writes
some of them.
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

import doodla as dd

ROOT = Path(__file__).resolve().parents[1]

TITLE = "effects: distort, stylize, light, layer styles"

_STYLES = ("drop_shadow", "inner_shadow", "outer_glow", "inner_glow", "outline", "bevel", "color_overlay",
           "gradient_overlay", "pattern_overlay", "long_shadow", "neon")
_STYLIZE = ("dither", "pixelate", "mosaic", "crystallize", "find_edges", "gray_emboss", "oil_paint", "cartoon",
            "pointillize", "solarize", "glitch", "crt", "vhs")
_LIGHT = ("bloom", "glow", "halation", "light_leak", "vignette", "chromatic_aberration", "light_rays",
          "anamorphic_streaks", "soft_focus", "lens_flare")


def _flow_field():
    n = 128
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n
    return dd.Field((0.5 + 0.25 * np.sin(7 * x + 3 * np.cos(5 * y)) * np.cos(4 * y)).astype(np.float32),
                    extent=(0.0, 0.0, 1000.0, 1000.0))


#: Standard inputs for sweeps and benchmarks: styles read alpha, so they get shapes.
INPUTS = {**{n: "shapes" for n in _STYLES}, **{n: "pearl-earring" for n in _STYLIZE}}

#: Arguments for sweeps and benchmarks.
ARGS = {
    "offset": {"dx": 120, "dy": 80},
    "liquify": {"flow": _flow_field(), "distance": 40},
    "gradient_overlay": {"colors": ["#ffe08a", "#f08a24", "#a8321a"]},
    "dither": {"palette": None},
}

#: Benchmark targets at 1024 x 1024, in milliseconds: distortions 30, bloom and
#: layer styles 40, oil paint 200, other heavy stylize filters 150.
TARGETS = {
    **{n: 40.0 for n in _STYLES},
    **{n: 40.0 for n in _LIGHT},
    "oil_paint": 200.0,
    "cartoon": 150.0,
    "dither": 150.0,
    "mosaic": 60.0,
    "crystallize": 60.0,
    "pointillize": 60.0,
    "vhs": 60.0,
    # A stack of up to three layer styles.
    "layer_style": 120.0,
}
OUT = ROOT / "out" / "sheets"
DOC = 1000.0
CELL = 400


# ---------------------------------------------------------------------------
# Inputs


def _photo_array(px: int, name: str | None = "pearl-earring") -> np.ndarray:
    """A photograph as straight RGBA floats: the standard test photo when there is
    one, else a procedural stand-in."""
    try:
        from doodla import inputs  # type: ignore

        names = inputs.photos()
        if names:
            return inputs.photo(name if name in names else names[0], px).numpy()
    except Exception:
        pass
    local = sorted((ROOT / "out" / "local").glob("*.jpg"))
    if local:
        im = Image.open(local[0]).convert("RGB")
        s = min(im.size)
        im = im.crop(((im.width - s) // 2, (im.height - s) // 2, (im.width + s) // 2, (im.height + s) // 2))
        im = im.resize((px, px), Image.Resampling.LANCZOS)
        a = np.ones((px, px, 4), np.float32)
        a[..., :3] = np.asarray(im, np.float32) / 255
        return a
    y, x = np.mgrid[0:px, 0:px] / px
    a = np.ones((px, px, 4), np.float32)
    a[..., 0] = 0.3 + 0.6 * x
    a[..., 1] = 0.4 + 0.4 * np.sin(6 * y)
    a[..., 2] = 0.8 - 0.5 * y
    return a


def photo(px: int = CELL, name: str | None = "pearl-earring") -> dd.Layer:
    return dd.Layer.from_numpy(_photo_array(px, name), density=px / DOC)


def portrait(px: int = CELL) -> dd.Layer:
    return photo(px, "pearl-earring")


def grid_photo(px: int = CELL) -> dd.Layer:
    """The photograph with a crisp white grid over it: distortions show on both."""
    a = _photo_array(px).copy()
    n = px * 4
    t = (np.arange(n) + 0.5) / n * DOC
    on = ((t % 100) < 6).astype(np.float32)
    line = np.maximum(on[:, None], on[None, :]).reshape(px, 4, px, 4).mean(axis=(1, 3))
    a[..., :3] = a[..., :3] * (1 - line[..., None] * 0.85) + line[..., None] * 0.85
    return dd.Layer.from_numpy(a, density=px / DOC)


def night(px: int = CELL) -> dd.Layer:
    """A dark scene with bright points: city lights, a lamp, a moon, a neon bar."""
    rng = np.random.default_rng(3)
    ss = 3
    n = px * ss
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n
    rgb = np.zeros((n, n, 3), np.float32)
    sky = np.array([0.02, 0.03, 0.08]) + (1 - y[..., None]) * np.array([0.03, 0.04, 0.12])
    rgb[:] = sky
    ground = y > 0.72
    rgb[ground] = [0.015, 0.015, 0.02]
    # Buildings with lit windows.
    for i in range(14):
        bx, bw = rng.uniform(0, 1), rng.uniform(0.04, 0.09)
        top = rng.uniform(0.38, 0.65)
        m = (x > bx) & (x < bx + bw) & (y > top) & (y < 0.8)
        rgb[m] = [0.03, 0.03, 0.045]
        wx = ((x - bx) * 120 % 1 < 0.45) & ((y - top) * 110 % 1 < 0.4) & m
        lit = rng.uniform(0, 1, size=(n, n)) > 2  # placeholder, filled below
        del lit
        rgb[wx & (np.sin(x * 900 + y * 1300 + i) > 0.1)] = [1.0, 0.78, 0.45]
    # Moon, lamp, neon bar, a few stars.
    def disc(cx, cy, r, col, soft=0.004):
        d = np.sqrt((x - cx) ** 2 + (y - cy) ** 2)
        k = np.clip((r - d) / soft + 0.5, 0, 1)
        rgb[:] = rgb * (1 - k[..., None]) + np.array(col) * k[..., None]

    disc(0.78, 0.2, 0.06, [1.0, 0.97, 0.88])
    disc(0.2, 0.55, 0.012, [1.0, 0.9, 0.7])
    disc(0.32, 0.6, 0.008, [0.6, 0.85, 1.0])
    for _ in range(40):
        disc(rng.uniform(0, 1), rng.uniform(0, 0.4), rng.uniform(0.001, 0.0025), [1, 1, 1], 0.002)
    bar = (np.abs(y - 0.86) < 0.008) & (x > 0.15) & (x < 0.6)
    rgb[bar] = [1.0, 0.25, 0.6]
    a = np.ones((px, px, 4), np.float32)
    a[..., :3] = rgb.reshape(px, ss, px, ss, 3).mean(axis=(1, 3))
    return dd.Layer.from_numpy(a, density=px / DOC)


def _font(size: int, bold: bool = True):
    """Inter from the repo's fonts (bold for type samples), else Pillow's default."""
    f = ROOT / "assets" / "fonts" / "inter" / "Inter[opsz,wght].ttf"
    try:
        font = ImageFont.truetype(str(f), size)
        try:
            font.set_variation_by_axes([min(32, max(14, size)), 760 if bold else 450])
        except Exception:
            pass
        return font
    except OSError:
        return ImageFont.load_default(size)


def type_layer(text: str = "Ag", px: int = CELL, size: float = 0.5, font: str = "Inter", weight: float = 800,
               style: str | None = None) -> dd.Layer:
    """White type centered on a clear layer, set with doodla's own text."""
    layer = dd.Layer(DOC, DOC, density=px / DOC)
    kw = {"style": style} if style else {}
    layer.text(text, DOC / 2, DOC / 2, font_size=DOC * size, font=font, weight=weight, align="center", valign="center",
               fill="white", **kw)
    return layer


def icon_layer(px: int = CELL, color=(0.98, 0.76, 0.2)) -> dd.Layer:
    """A simple icon: a five-pointed star with a round hole, on transparency."""
    ss = 4
    n = px * ss
    y, x = (np.mgrid[0:n, 0:n] + 0.5) / n - 0.5
    ang = np.arctan2(y, x) + np.pi / 2
    r = np.sqrt(x * x + y * y)
    k = 5
    a0 = (ang % (2 * np.pi / k)) - np.pi / k
    ro, ri = 0.36, 0.16
    # Distance to a star boundary via polar interpolation between tip and notch.
    t = np.abs(a0) / (np.pi / k)
    edge = ro * ri / (ri * (1 - t) + ro * t + 1e-9) * 1.0
    inside = (r < edge) & (r > 0.07)
    cov = inside.astype(np.float32).reshape(px, ss, px, ss).mean(axis=(1, 3))
    a = np.zeros((px, px, 4), np.float32)
    a[..., :3] = color
    a[..., 3] = cov
    return dd.Layer.from_numpy(a, density=px / DOC)


def over(layer: dd.Layer, bg) -> Image.Image:
    """Flattens a layer over a solid color or a checkerboard, framed on ``(0, 0, DOC, DOC)``."""
    a = layer.numpy()
    h, w = a.shape[:2]
    cw = max(1, round(DOC * layer.density))
    ch = max(1, round(DOC * layer.density))
    ox = round(layer.extent[0] * layer.density)
    oy = round(layer.extent[1] * layer.density)
    if (ox, oy, w, h) != (0, 0, cw, ch):
        canvas = np.zeros((ch, cw, 4), np.float32)
        dx0 = max(0, ox)
        dy0 = max(0, oy)
        dx1 = min(cw, ox + w)
        dy1 = min(ch, oy + h)
        if dx1 > dx0 and dy1 > dy0:
            canvas[dy0:dy1, dx0:dx1] = a[dy0 - oy:dy1 - oy, dx0 - ox:dx1 - ox]
        a = canvas
        h, w = ch, cw
    rgb = np.clip(a[..., :3], 0, 1)
    al = np.clip(a[..., 3:4], 0, 1)
    if bg == "checker":
        yy, xx = np.mgrid[0:h, 0:w]
        c = (((yy // 12) + (xx // 12)) % 2).astype(np.float32)
        back = (0.8 + 0.1 * c)[..., None].repeat(3, axis=2)
    else:
        back = np.ones((h, w, 3), np.float32) * np.array(bg, np.float32)
    out = rgb * al + back * (1 - al)
    return Image.fromarray((np.clip(out, 0, 1) * 255 + 0.5).astype(np.uint8))


def sheet(cells: list[tuple[str, Image.Image]], cols: int, title: str) -> Image.Image:
    pad, lab = 14, 30
    w = cols * (CELL + pad) + pad
    rows = (len(cells) + cols - 1) // cols
    h = 56 + rows * (CELL + lab + pad) + pad
    im = Image.new("RGB", (w, h), (24, 24, 27))
    d = ImageDraw.Draw(im)
    d.text((pad, 14), title, fill=(240, 240, 240), font=_font(26))
    f = _font(17, bold=False)
    for i, (name, c) in enumerate(cells):
        cx = pad + (i % cols) * (CELL + pad)
        cy = 56 + (i // cols) * (CELL + lab + pad)
        im.paste(c.resize((CELL, CELL), Image.Resampling.LANCZOS) if c.size != (CELL, CELL) else c, (cx, cy + lab))
        d.text((cx, cy + 4), name, fill=(200, 200, 205), font=f)
    return im


def save(im: Image.Image, name: str) -> Path:
    OUT.mkdir(parents=True, exist_ok=True)
    p = OUT / f"effects-{name}.png"
    im.save(p)
    print(p)
    return p


# ---------------------------------------------------------------------------
# Sections


def distort() -> Path:
    base = grid_photo
    flow = dd.noise(scale=260, octaves=3, like=base())
    sel = lambda: base()  # noqa: E731
    cells = [
        ("original", base()),
        ("displace(noise, 30)", sel().displace(dd.noise(scale=120, like=sel()), distance=30, angle=0.8)),
        ("displace(refract)", sel().displace(dd.noise(scale=180, octaves=2, like=sel()), distance=40, mode="refract")),
        ("wave(12, 160)", sel().wave(amplitude=12, wavelength=160, angle=0.3)),
        ("ripple(10, 70)", sel().ripple(amplitude=10, wavelength=70, decay=350)),
        ("twirl(180deg)", sel().twirl(angle="180deg", radius=420)),
        ("pinch(0.8)", sel().pinch(0.8, radius=450)),
        ("bulge(0.8)", sel().bulge(0.8, radius=420)),
        ("spherize(1)", sel().spherize(1.0, radius=480)),
        ("spherize(horizontal)", sel().spherize(0.9, shape="horizontal")),
        ("polar(to_polar)", sel().polar()),
        ("polar(to_rect)", sel().polar(mode="to_rect")),
        ("perspective", sel().perspective([(220, 120), (800, 40), (960, 900), (60, 760)])),
        ("perspective (wrap)", sel().perspective([(380, 300), (620, 300), (1000, 1000), (0, 1000)], edges="wrap")),
        ("mesh_warp(jitter 70)", sel().mesh_warp(cols=4, rows=4, jitter=70, seed=4)),
        ("lens_distortion(0.8)", sel().lens_distortion(0.8)),
        ("lens_distortion(-0.8)", sel().lens_distortion(-0.8)),
        ("kaleidoscope(8)", sel().kaleidoscope(8, zoom=1.4)),
        ("mirror(both)", sel().mirror("both")),
        ("offset(300, 200)", sel().offset(300, 200)),
        ("turbulent_displace", sel().turbulent_displace(distance=25, scale=200)),
        ("turbulent_displace(swirl)", sel().turbulent_displace(distance=60, scale=300, kind="swirl")),
        ("liquify(flow)", sel().liquify(flow=flow, distance=60)),
        ("liquify(path)", sel().liquify(path=[(100, 700), (350, 450), (650, 520), (900, 250)], distance=120, radius=70)),
    ]
    return save(sheet([(n, over(l, (0, 0, 0))) for n, l in cells], 6, "effects: distort"), "distort")


def light() -> Path:
    n = night
    cells = [
        ("original", n()),
        ("bloom", n().bloom()),
        ("bloom(strong, wide)", n().bloom(threshold=0.6, strength=1.6, radius=90)),
        ("glow", n().glow(strength=0.5, radius=25)),
        ("halation", n().halation(strength=1.2, radius=12)),
        ("anamorphic_streaks", n().anamorphic_streaks()),
        ("light_rays(through clouds)", photo().light_rays(center=(620, 120), length=0.8, threshold=0.75, strength=1.2)),
        ("lens_flare", n().lens_flare(center=(780, 200))),
        ("chromatic_aberration", photo().chromatic_aberration(30)),
        ("chromatic_aberration(lateral)", photo().chromatic_aberration(16, mode="lateral", angle=0.5)),
        ("vignette", photo().vignette()),
        ("vignette(rect, warm)", photo().vignette(0.8, clear_fraction=0.6, feather=0.5, shape="rectangle", color="#3a1d08")),
        ("light_leak", photo().light_leak(seed=3)),
        ("light_leak(left, strong)", photo().light_leak(angle=3.14, strength=1.2, size=600, seed=8)),
        ("soft_focus", photo().soft_focus()),
        ("soft_focus(strong)", photo().soft_focus(radius=30, strength=0.9)),
        ("bloom on photo", photo().bloom(threshold=0.7, strength=1.0)),
        ("flare + streaks + bloom", n().bloom(strength=0.8).anamorphic_streaks(strength=0.6).lens_flare(center=(780, 200), strength=0.8)),
    ]
    return save(sheet([(nm, over(l, (0, 0, 0))) for nm, l in cells], 6, "effects: light"), "light")


def styles() -> Path:
    T = lambda: type_layer("Ag", size=0.62)  # noqa: E731
    serif = lambda: type_layer("Ag", size=0.66, font="Playfair Display", weight=900)  # noqa: E731
    script = lambda: type_layer("Neon", size=0.4, font="Great Vibes", weight=400)  # noqa: E731
    I = icon_layer  # noqa: E741
    light_bg, dark_bg = (0.93, 0.92, 0.89), (0.09, 0.1, 0.13)
    ink = lambda l, c="#1f6feb": l.color_overlay(c)  # noqa: E731
    cells = [
        ("drop_shadow", ink(T()).drop_shadow(shadow_offset=(10, 14), blur=10), light_bg),
        ("inner_shadow", ink(T(), "#d94d2b").inner_shadow(shadow_offset=(6, 8), blur=6), light_bg),
        ("outer_glow", ink(T(), "#2a2140").outer_glow(radius=30, color="#ffcf5a"), dark_bg),
        ("inner_glow", ink(T(), "#3b2a6b").inner_glow(radius=24, color="#ffe08a"), dark_bg),
        ("outline(outside, 10)", ink(T(), "#f5c542").outline(10, color="#1a1a1a"), light_bg),
        ("outline(center, sharp)", ink(serif(), "#f5c542").outline(14, position="center", corners="sharp", color="#c0392b"), light_bg),
        ("outline(inside)", ink(T(), "#f5c542").outline(12, position="inside", color="#1a1a1a"), light_bg),
        ("outline(effect_only)", T().outline(8, color="white", effect_only=True), dark_bg),
        ("bevel(smooth)", ink(T(), "#c0392b").bevel(size=14), light_bg),
        ("bevel(chisel, gloss)", ink(serif(), "#2c7be5").bevel(size=16, style="chisel", gloss=0.6), light_bg),
        ("bevel(both)", ink(T(), "#9aa3ad").bevel(size=10, side="both"), light_bg),
        ("bevel(down)", ink(T(), "#7b8a5a").bevel(size=10, direction="down"), light_bg),
        ("color_overlay", T().color_overlay("#16a085"), light_bg),
        ("gradient_overlay", T().gradient_overlay(["#ffe08a", "#f08a24", "#a8321a"]), dark_bg),
        ("gradient_overlay(radial)", T().gradient_overlay(["#ffffff", "#5ec8ff", "#1440a0"], kind="radial"), dark_bg),
        ("pattern_overlay(stripes)", ink(T(), "#e74c3c").pattern_overlay(opacity=0.3), light_bg),
        ("long_shadow", ink(T(), "#ffffff").long_shadow(length=500, color="#00000055"), (0.95, 0.35, 0.3)),
        ("long_shadow(fade)", ink(T(), "#fdf6e3").long_shadow(shadow_angle=2.36, length=400, fade=1, color="#000000aa"), (0.16, 0.5, 0.73)),
        ("neon(script)", script().neon(color="#ff2fd0", width=5), (0.04, 0.03, 0.06)),
        ("neon(filled, cyan)", T().neon(color="#2fe6ff", tube=False, width=5, glow=30), (0.04, 0.03, 0.06)),
        ("icon: bevel+outline+shadow", I().bevel(size=12, gloss=0.4).outline(6, color="#5a3a00").drop_shadow(shadow_offset=(8, 10), blur=8), light_bg),
        ("icon: same on dark", I().bevel(size=12, gloss=0.4).outline(6, color="#5a3a00").drop_shadow(shadow_offset=(8, 10), blur=8, opacity=0.9), dark_bg),
        ("type: gold stack", serif().gradient_overlay(["#fff2b0", "#e0a526", "#8a5a0c"]).bevel(size=10, style="chisel", gloss=0.5).outline(5, color="#3d2606").drop_shadow(shadow_offset=(8, 10), blur=6), light_bg),
        ("type: sticker", ink(T(), "#ff5e7e").inner_glow(radius=10, color="white", opacity=0.5).outline(14, color="white").outline(3, color="#2b2b2b").drop_shadow(shadow_offset=(6, 8), blur=8, opacity=0.4), dark_bg),
        # One-call looks (layer_style).
        ("look: sticker", ink(T(), "#ff5e7e").layer_style("sticker"), (0.16, 0.5, 0.73)),
        ("look: badge", I().layer_style("badge", color="#5a3a00"), light_bg),
        ("look: neon_sign", script().layer_style("neon_sign", color="#2fe6ff"), (0.04, 0.03, 0.06)),
        ("look: long_shadow", ink(I(), "#fdf6e3").layer_style("long_shadow"), (0.95, 0.35, 0.3)),
        ("look: embossed", T().layer_style("embossed"), (0.95, 0.94, 0.9)),
        ("look: glow_title", ink(serif(), "#fff3d6").layer_style("glow_title"), dark_bg),
    ]
    return save(sheet([(n, over(l, bg)) for n, l, bg in cells], 6, "effects: layer styles"), "styles")


def stylize() -> Path:
    P = portrait
    gb = ["#0f380f", "#306230", "#8bac0f", "#9bbc0f"]
    cells = [
        ("original", P()),
        ("dither(blue_noise, mono)", P().dither(monochrome=True)),
        ("dither(atkinson, mono, size 3)", P().dither("atkinson", monochrome=True, size=3)),
        ("dither(ordered, 4-color palette)", P().dither("ordered", palette=gb, size=3)),
        ("dither(floyd_steinberg, levels 2)", P().dither("floyd_steinberg")),
        ("pixelate(24)", P().pixelate(24)),
        ("pixelate(hexagon)", P().pixelate(30, shape="hexagon")),
        ("mosaic", P().mosaic(22)),
        ("crystallize", P().crystallize(30, seed=2)),
        ("find_edges", P().find_edges(1.5)),
        ("find_edges(black)", P().find_edges(1.5, strength=1.5, background="black")),
        ("gray_emboss", P().gray_emboss()),
        ("oil_paint", P().oil_paint()),
        ("oil_paint(brush 12, relief 1)", P().oil_paint(brush=12, relief=1.0)),
        ("cartoon", P().cartoon()),
        ("pointillize", P().pointillize(18, seed=3)),
        ("solarize", P().solarize()),
        ("glitch", P().glitch(seed=5)),
        ("crt", P().crt(pitch=10)),
        ("vhs", P().vhs(seed=2)),
    ]
    return save(sheet([(n, over(l, (0, 0, 0))) for n, l in cells], 5, "effects: stylize"), "stylize")


SECTIONS = {"distort": distort, "light": light, "styles": styles, "stylize": stylize}


def main(argv: list[str]) -> None:
    names = argv or list(SECTIONS)
    for n in names:
        SECTIONS[n]()


if __name__ == "__main__":
    main(sys.argv[1:])
