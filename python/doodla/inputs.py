"""Standard test inputs for sheets, benchmarks and tests.

Every input is a ``Layer`` covering a square document ``doc`` units on a side at
``px`` pixels across, so the same op arguments mean the same thing at any size.
Inputs are deterministic and cached per size.

- ``scene``: a procedural landscape with smooth gradients, hard edges, fine
  stripes and saturated color. Opaque.
- ``shapes``: colored shapes and type on transparency, with soft and hard alpha.
- ``gradients``: hue, gray and radial ramps, for banding and tone curves. Opaque.
- ``paper``: a plain off-white sheet, the ground for strokes and washes.
- ``photo(name)``: a public-domain photograph from ``assets/test/`` (see
  ``assets/test/SOURCES.md``), center-cropped to a square.

Building them needs numpy, and Pillow for type and photographs.
"""

from __future__ import annotations

import functools
from pathlib import Path

import numpy as np

from ._native import Layer, load_image

#: Default document size, in units, of every standard input.
DOC = 1000.0

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "assets"


def _ss_coords(n: int, ss: int = 3):
    """Pixel-center coordinates of an ``n x n`` grid supersampled ``ss`` times, in
    0..1 document fractions, shaped for broadcasting (y column, x row)."""
    t = (np.arange(n * ss, dtype=np.float32) + 0.5) / (n * ss)
    return t[:, None], t[None, :]


def _down(a: np.ndarray, ss: int) -> np.ndarray:
    """Box-downsamples the first two axes by ``ss``."""
    h, w = a.shape[0] // ss, a.shape[1] // ss
    return a.reshape(h, ss, w, ss, *a.shape[2:]).mean(axis=(1, 3))


def _layer(straight: np.ndarray, px: int, doc: float) -> Layer:
    return Layer.from_numpy(np.ascontiguousarray(straight, dtype=np.float32), density=px / doc)


def _mix(a, b, t):
    return a + (b - a) * t


def _rgb(hexstr: str) -> np.ndarray:
    h = hexstr.lstrip("#")
    return np.array([int(h[i : i + 2], 16) / 255 for i in (0, 2, 4)], np.float32)


@functools.lru_cache(maxsize=8)
def _scene(px: int) -> np.ndarray:
    ss = 2 if px > 1024 else 3
    y, x = _ss_coords(px, ss)
    n = px * ss
    img = np.empty((n, n, 3), np.float32)
    # Sky: deep blue to warm peach toward the horizon.
    t = np.clip(y / 0.62, 0, 1) ** 1.4
    img[:] = _mix(_rgb("#1d3f8a"), _rgb("#f6b48a"), t[..., None])
    # Sun with a soft halo.
    d = np.hypot(x - 0.70, y - 0.42)
    halo = np.exp(-((d / 0.16) ** 2)) * 0.55
    img = _mix(img, _rgb("#fff1c8"), halo[..., None])
    sun = (d < 0.075).astype(np.float32)
    img = _mix(img, _rgb("#fff8e6"), sun[..., None])
    # Three hill ranges, back to front.
    for base, amp, freq, phase, color in [
        (0.55, 0.05, 7.0, 0.3, "#7b6fa3"),
        (0.63, 0.06, 4.0, 1.7, "#4f7c63"),
        (0.72, 0.04, 9.0, 4.1, "#2f5a3c"),
    ]:
        ridge = base - amp * (np.sin(x * freq * 2 * np.pi * 0.5 + phase) + 0.4 * np.sin(x * freq * 5.3 + phase * 2))
        img = np.where((y > ridge)[..., None], _rgb(color) * (1 - 0.25 * (y - ridge)[..., None]), img)
    # A white house with a red roof: hard edges at several angles.
    hx, hy, hw, hh = 0.16, 0.60, 0.16, 0.12
    body = (x > hx) & (x < hx + hw) & (y > hy) & (y < hy + hh)
    img = np.where(body[..., None], _rgb("#f2efe8"), img)
    roof = (y < hy) & (y > hy - 0.08 + np.abs(x - (hx + hw / 2)) * 1.0) & (x > hx - 0.02) & (x < hx + hw + 0.02)
    img = np.where(roof[..., None], _rgb("#c0392b"), img)
    door = (x > hx + 0.06) & (x < hx + 0.095) & (y > hy + 0.05) & (y < hy + hh)
    img = np.where(door[..., None], _rgb("#2b2b3a"), img)
    win = (x > hx + 0.015) & (x < hx + 0.045) & (y > hy + 0.025) & (y < hy + 0.055)
    img = np.where(win[..., None], _rgb("#f9d65c"), img)
    # Foreground: a field of fine stripes (high frequencies) and a bold checker band.
    field = y > 0.80
    stripes = 0.5 + 0.5 * np.sin((x * 120 + y * 30) * 2 * np.pi)
    img = np.where(field[..., None], _mix(_rgb("#c9a227"), _rgb("#8a5a12"), stripes[..., None]), img)
    band = (y > 0.92)
    check = ((np.floor(x * 24) + np.floor(y * 24)) % 2).astype(np.float32)
    img = np.where(band[..., None], _mix(_rgb("#111111"), _rgb("#eeeeee"), check[..., None]), img)
    # Primary swatches in the top-left corner.
    for i, c in enumerate(["#e63946", "#2a9d8f", "#264653", "#ffb703", "#8338ec", "#ffffff"]):
        sw = (x > 0.04 + i * 0.05) & (x < 0.08 + i * 0.05) & (y > 0.05) & (y < 0.09)
        img = np.where(sw[..., None], _rgb(c), img)
    out = np.ones((n, n, 4), np.float32)
    out[..., :3] = img
    return _down(out, ss)


def _font(size: int):
    from PIL import ImageFont

    fonts = sorted((ASSETS / "fonts").glob("*.[ot]tf")) if (ASSETS / "fonts").is_dir() else []
    for f in fonts:
        if "bold" in f.name.lower():
            return ImageFont.truetype(str(f), size)
    if fonts:
        return ImageFont.truetype(str(fonts[0]), size)
    return ImageFont.load_default(size)


def _text_mask(text: str, n: int, size_frac: float, at: tuple[float, float]) -> np.ndarray:
    """Coverage of ``text`` on an ``n x n`` grid, centered at ``at`` (fractions)."""
    from PIL import Image, ImageDraw

    im = Image.new("L", (n, n), 0)
    d = ImageDraw.Draw(im)
    d.text((at[0] * n, at[1] * n), text, fill=255, font=_font(max(8, int(size_frac * n))), anchor="mm")
    return np.asarray(im, np.float32) / 255.0


@functools.lru_cache(maxsize=8)
def _shapes(px: int) -> np.ndarray:
    ss = 2 if px > 1024 else 3
    y, x = _ss_coords(px, ss)
    n = px * ss
    prem = np.zeros((n, n, 4), np.float32)

    def over(cov, color, alpha=1.0):
        a = (cov * alpha)[..., None]
        c = np.concatenate([_rgb(color), [1.0]]).astype(np.float32)
        prem[:] = c * a + prem * (1 - a)

    over(((x - 0.30) ** 2 + (y - 0.30) ** 2 < 0.18**2).astype(np.float32), "#e63946")
    over(((x > 0.42) & (x < 0.85) & (y > 0.12) & (y < 0.42)).astype(np.float32), "#2a9d8f", 0.8)
    tri = (y < 0.90) & (y > 0.52 + np.abs(x - 0.27) * 1.3)
    over(tri.astype(np.float32), "#ffb703")
    r = np.hypot(x - 0.70, y - 0.68)
    over(((r < 0.17) & (r > 0.11)).astype(np.float32), "#264653")
    soft = np.clip(1 - np.hypot(x - 0.70, y - 0.68) / 0.10, 0, 1) ** 1.5
    over(soft, "#8338ec")
    over((np.abs((x - y) + 0.05) < 0.012).astype(np.float32) * ((x > 0.05) & (x < 0.95)), "#1b1b3a")
    try:
        over(_text_mask("Aa doodla", n, 0.11, (0.5, 0.5)), "#1b1b3a")
    except Exception:  # noqa: BLE001 - type is optional without Pillow
        pass
    prem = _down(prem, ss)
    a = prem[..., 3:4]
    straight = np.where(a > 0, prem / np.maximum(a, 1e-8), 0.0)
    straight[..., 3] = prem[..., 3]
    return straight


@functools.lru_cache(maxsize=8)
def _gradients(px: int) -> np.ndarray:
    y, x = _ss_coords(px, 1)
    y = np.broadcast_to(y, (px, px))
    x = np.broadcast_to(x, (px, px))
    out = np.ones((px, px, 4), np.float32)
    # Top third: full hue sweep, fading to white at the top edge.
    h = x * 6.0
    k = lambda s: np.clip(np.abs((h + s) % 6.0 - 3.0) - 1.0, 0, 1)  # noqa: E731
    hue = np.stack([k(0.0), k(4.0), k(2.0)], -1)
    top = y < 1 / 3
    sat = np.clip(y * 3 * 1.6, 0, 1)[..., None]
    out[..., :3] = np.where(top[..., None], _mix(np.ones(3, np.float32), hue, sat), 0)
    # Middle third: a smooth gray ramp over a dark-to-light stepped ramp.
    mid = (y >= 1 / 3) & (y < 2 / 3)
    gray = np.where(y < 0.5, x, np.floor(x * 16) / 15)
    out[..., :3] = np.where(mid[..., None], gray[..., None], out[..., :3])
    # Bottom third: a radial glow, the classic banding trap.
    bot = y >= 2 / 3
    d = np.clip(np.hypot(x - 0.5, (y - 5 / 6) * 2.0) / 0.55, 0, 1)
    glow = _mix(_rgb("#ffd9a0"), _rgb("#0b1026"), d[..., None])
    out[..., :3] = np.where(bot[..., None], glow, out[..., :3])
    return out


def scene(px: int = 512, doc: float = DOC) -> Layer:
    """The procedural test scene, ``px`` pixels across a ``doc``-unit square."""
    return _layer(_scene(px), px, doc)


def shapes(px: int = 512, doc: float = DOC) -> Layer:
    """Shapes and type on transparency, ``px`` pixels across a ``doc``-unit square."""
    return _layer(_shapes(px), px, doc)


def gradients(px: int = 512, doc: float = DOC) -> Layer:
    """Hue, gray and radial ramps, ``px`` pixels across a ``doc``-unit square."""
    return _layer(_gradients(px), px, doc)


def paper(px: int = 512, doc: float = DOC) -> Layer:
    """A plain warm off-white sheet: the ground for strokes, washes and type."""
    return Layer(doc, doc, density=px / doc, background="#f6f1e7")


def photos() -> list[str]:
    """Names of the photographs available under ``assets/test/``."""
    d = ASSETS / "test"
    if not d.is_dir():
        return []
    return sorted(p.stem for p in d.iterdir() if p.suffix.lower() in (".jpg", ".jpeg", ".png"))


@functools.lru_cache(maxsize=16)
def _photo(name: str, px: int) -> np.ndarray:
    from PIL import Image

    d = ASSETS / "test"
    matches = [p for p in d.iterdir() if p.stem == name and p.suffix.lower() in (".jpg", ".jpeg", ".png")]
    if not matches:
        raise ValueError(f"no test photograph named '{name}'; available: {', '.join(photos()) or 'none'}")
    im = Image.open(matches[0]).convert("RGB")
    s = min(im.size)
    left, top = (im.width - s) // 2, (im.height - s) // 2
    im = im.crop((left, top, left + s, top + s)).resize((px, px), Image.Resampling.LANCZOS)
    a = np.ones((px, px, 4), np.float32)
    a[..., :3] = np.asarray(im, np.float32) / 255.0
    return a


def photo(name: str | None = None, px: int = 512, doc: float = DOC) -> Layer:
    """A test photograph by name (default: the first available), center-cropped to a
    square ``px`` pixels across a ``doc``-unit square."""
    names = photos()
    if name is None:
        if not names:
            raise ValueError("no test photographs under assets/test/")
        name = names[0]
    return _layer(_photo(name, px), px, doc)


def standard(px: int = 512, doc: float = DOC) -> dict[str, Layer]:
    """Every standard input by name: scene, shapes, gradients and the photographs."""
    out = {"scene": scene(px, doc), "shapes": shapes(px, doc), "gradients": gradients(px, doc)}
    for n in photos():
        out[n] = photo(n, px, doc)
    return out


def load(path: str | Path, density: float = 1.0) -> Layer:
    """Reads an image file into a Layer (a thin alias of ``doodla.load_image``)."""
    return load_image(str(path), density)
