"""Inspection views for looking at renders.

- ``look(img, grid=True)``: the picture with a coordinate grid in document units
  and labeled ticks, so positions can be read off and fed back into a program.
- ``look(img, region=(x, y, w, h))``: a crop, enlarged so single pixels are
  visible; with ``density=`` the region is re-rendered at that density.
- ``look(img, only="border")``: one named layer alone on a checkerboard.
- ``compare(a, b)``: side by side with a difference panel.

Each returns a Pillow image (``.save(path)``, or pass ``path=``). Needs Pillow.
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

import numpy as np

from ._native import Layer, load_image

INK = (32, 30, 40)
BG = (244, 242, 238)
MAX_VIEW = 1600
MIN_VIEW = 800


def _as_layer(img: Any) -> tuple[Layer, Any]:
    """``(layer, image_or_None)`` from an Image, a Layer or a path."""
    if isinstance(img, (str, Path)):
        return load_image(str(img)), None
    if isinstance(img, Layer):
        return img, None
    if hasattr(img, "layer") and isinstance(img.layer, Layer):
        return img.layer, img
    raise TypeError(f"look() expects an Image, a Layer or a path, not {type(img).__name__}")


def nice_step(span: float, target: int = 10) -> float:
    """A round grid step (1, 2 or 5 times a power of ten) giving about ``target``
    lines across ``span``."""
    raw = span / max(1, target)
    p = 10 ** math.floor(math.log10(raw))
    for m in (1, 2, 5, 10):
        if m * p >= raw:
            return m * p
    return 10 * p


def _fmt(v: float) -> str:
    return f"{v:g}" if abs(v) >= 1 or v == 0 else f"{v:.2g}"


def _font(size: int):
    from .inputs import _font

    return _font(size)


def _to_pil(layer: Layer, backdrop: str = "checker"):
    from .sheets import to_pil

    return to_pil(layer, backdrop)


def _with_grid(pic, extent: tuple[float, float, float, float], step: float | None):
    """Draws a document-unit grid over ``pic`` with labeled ticks in a margin."""
    from PIL import Image, ImageDraw

    x0, y0, w, h = extent
    sx, sy = pic.width / w, pic.height / h
    step = step or nice_step(max(w, h))
    fs = max(11, min(16, pic.width // 70))
    font = _font(fs)
    m = int(fs * 3.4)
    out = Image.new("RGB", (pic.width + m + 8, pic.height + m + 8), BG)
    out.paste(pic, (m, m))
    overlay = Image.new("RGBA", out.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(overlay)
    dt = ImageDraw.Draw(out)
    major = 5 if (max(w, h) / step) > 12 else 1

    def lines(start, span, scale, vertical):
        k0 = math.ceil(start / step - 1e-9)
        k1 = math.floor((start + span) / step + 1e-9)
        for k in range(k0, k1 + 1):
            v = k * step
            pos = m + (v - start) * scale
            strong = k % major == 0
            col = (255, 40, 90, 150) if strong else (255, 40, 90, 70)
            if vertical:
                d.line([(pos, m), (pos, m + pic.height)], fill=col, width=1)
                d.line([(pos, m - 6), (pos, m)], fill=(*INK, 255), width=1)
                if strong:
                    dt.text((pos, m - 8), _fmt(v), fill=INK, font=font, anchor="ms")
            else:
                d.line([(m, pos), (m + pic.width, pos)], fill=col, width=1)
                d.line([(m - 6, pos), (m, pos)], fill=(*INK, 255), width=1)
                if strong:
                    dt.text((m - 9, pos), _fmt(v), fill=INK, font=font, anchor="rm")

    lines(x0, w, sx, True)
    lines(y0, h, sy, False)
    out = Image.alpha_composite(out.convert("RGBA"), overlay).convert("RGB")
    return out


def _fit(pic, enlarge: bool):
    from PIL import Image

    big = max(pic.width, pic.height)
    if big > MAX_VIEW:
        k = MAX_VIEW / big
        return pic.resize((max(1, round(pic.width * k)), max(1, round(pic.height * k))), Image.Resampling.LANCZOS)
    if enlarge and big < MIN_VIEW:
        k = max(1, MIN_VIEW // big)
        return pic.resize((pic.width * k, pic.height * k), Image.Resampling.NEAREST)
    return pic


_BOX_COLORS = [(230, 57, 70), (42, 157, 143), (131, 56, 236), (255, 183, 3), (38, 70, 83), (244, 162, 97)]


def _with_facts(pic, layer: Layer, image) -> Any:
    """Draws each named layer's ink box and the canvas's largest clear rectangle."""
    from PIL import ImageDraw

    x0, y0, w, h = layer.extent
    sx, sy = pic.width / w, pic.height / h
    out = pic.convert("RGB").copy()
    d = ImageDraw.Draw(out)
    font = _font(max(11, min(15, pic.width // 60)))

    def rect(r, color, label, dashed=False):
        if not r:
            return
        a = ((r[0] - x0) * sx, (r[1] - y0) * sy)
        b = ((r[0] + r[2] - x0) * sx - 1, (r[1] + r[3] - y0) * sy - 1)
        if dashed:
            for i in range(4):
                p0 = [a, (b[0], a[1]), b, (a[0], b[1])][i]
                p1 = [(b[0], a[1]), b, (a[0], b[1]), a][i]
                n = max(1, int(math.hypot(p1[0] - p0[0], p1[1] - p0[1]) // 8))
                for k in range(0, n, 2):
                    t0, t1 = k / n, min(1, (k + 1) / n)
                    d.line([(p0[0] + (p1[0] - p0[0]) * t0, p0[1] + (p1[1] - p0[1]) * t0),
                            (p0[0] + (p1[0] - p0[0]) * t1, p0[1] + (p1[1] - p0[1]) * t1)], fill=color, width=2)
        else:
            d.rectangle([a, b], outline=color, width=2)
        tw = font.getlength(label)
        d.rectangle([a[0], a[1], a[0] + tw + 8, a[1] + font.size + 6], fill=color)
        d.text((a[0] + 4, a[1] + 3), label, fill=(255, 255, 255), font=font)

    facts = getattr(image, "facts", None) or {}
    for i, (name, f) in enumerate((facts.get("layers") or {}).items()):
        rect(f.get("ink_box"), _BOX_COLORS[i % len(_BOX_COLORS)], name)
    canvas = facts.get("canvas") or {}
    rect(canvas.get("clear_rect"), (20, 20, 20), "clear", dashed=True)
    return out


def look(img: Any, grid: bool = True, region: tuple | None = None, only: str | None = None,
         density: float | None = None, step: float | None = None, backdrop: str = "checker",
         facts: bool = False, path: str | Path | None = None):
    """An inspection view of a render (an Image, a Layer or an image path).

    ``grid`` overlays a coordinate grid in document units every ``step`` units
    (default: a round step giving about ten lines). ``region=(x, y, w, h)`` in
    document units crops to that rectangle, enlarged so pixels show; with
    ``density=`` and a rendered Image, the region is re-rendered at that density.
    ``only`` shows one named layer alone on a checkerboard. ``facts`` outlines each
    named layer's ink box and the largest clear rectangle (dashed). Returns a
    Pillow image, also saved to ``path`` when given."""
    layer, image = _as_layer(img)
    if only is not None:
        if image is None or only not in image.layers:
            names = ", ".join(image.layers) if image is not None else "none"
            raise ValueError(f"no layer named '{only}' to look at; layers: {names}")
        layer = image.layers[only]
        backdrop = "checker"
    if region is not None:
        x, y, w, h = (float(v) for v in region)
        if density is not None and image is not None and image.program is not None:
            from .render import render

            re = render(image.program, image.props, density=density, region=(x, y, w, h), only=only, facts=False)
            layer = re.layer
        else:
            from . import _native

            ox, oy = layer.extent[:2]
            d = layer.density
            x0, y0 = max(0, math.floor((x - ox) * d)), max(0, math.floor((y - oy) * d))
            x1 = min(layer.width, math.ceil((x + w - ox) * d))
            y1 = min(layer.height, math.ceil((y + h - oy) * d))
            if x1 <= x0 or y1 <= y0:
                ex = layer.extent
                raise ValueError(f"region {tuple(region)} lies outside the image ({ex[0]:g}, {ex[1]:g}, "
                                 f"{ex[2]:g} x {ex[3]:g})")
            layer = _native.crop(layer, x0, y0, x1 - x0, y1 - y0)
    pic = _fit(_to_pil(layer, backdrop), enlarge=region is not None)
    if facts and image is not None and region is None:
        pic = _with_facts(pic, layer, image)
    if grid:
        pic = _with_grid(pic, layer.extent, step)
    if path is not None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        pic.save(path)
    return pic


def compare(a: Any, b: Any, labels: tuple[str, str] = ("a", "b"), path: str | Path | None = None):
    """``a`` and ``b`` side by side with a difference panel (brighter means more
    different, amplified so small changes show) and the mean and largest
    difference. ``b`` is resized to ``a`` if their sizes differ. Returns a Pillow
    image, also saved to ``path`` when given."""
    from PIL import Image

    from .sheets import grid as sheet_grid

    la, _ = _as_layer(a)
    lb, _ = _as_layer(b)
    pa, pb = _to_pil(la), _to_pil(lb)
    if pb.size != pa.size:
        pb = pb.resize(pa.size, Image.Resampling.LANCZOS)
    xa = np.asarray(pa, np.float32) / 255
    xb = np.asarray(pb, np.float32) / 255
    diff = np.abs(xa - xb).max(axis=-1)
    mean, worst = float(diff.mean()), float(diff.max())
    gain = 1.0 / max(worst, 1e-3)
    heat = np.clip(diff * gain, 0, 1)
    vis = np.stack([heat, heat * 0.35, heat * 0.6], -1) * 0.9 + 0.05
    pd = Image.fromarray((vis * 255).astype(np.uint8))
    cell = min(640, max(pa.size))
    note = f"mean difference {mean * 255:.2f}/255, largest {worst * 255:.0f}/255"
    return sheet_grid([pa, pb, pd], [labels[0], labels[1], f"difference (x{gain:.0f})"], cols=3, cell=cell,
                      title="compare", notes=note, path=path)
