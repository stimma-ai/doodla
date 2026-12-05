"""Facts about what a program drew, measured from pixels.

For each named layer and for the whole canvas: the ink bounding box, coverage,
mean and dominant colors, which canvas edges ink touches, and the largest clear
rectangle (in document units). When a ``facts`` op is registered (the fields
family), its results are merged over these.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _native
from ._native import Layer

#: Alpha above which a pixel counts as ink.
INK_ALPHA = 1.0 / 255.0


def _hex(rgb) -> str:
    r, g, b = (int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _round(v: float, nd: int = 2) -> float:
    return float(round(float(v), nd))


def _bbox_doc(mask: np.ndarray, layer: Layer) -> list[float] | None:
    rows = np.flatnonzero(mask.any(axis=1))
    if rows.size == 0:
        return None
    cols = np.flatnonzero(mask.any(axis=0))
    d = layer.density
    ox, oy = layer.extent[:2]
    x0, x1 = cols[0], cols[-1] + 1
    y0, y1 = rows[0], rows[-1] + 1
    return [_round(ox + x0 / d), _round(oy + y0 / d), _round((x1 - x0) / d), _round((y1 - y0) / d)]


def _largest_rect(free: np.ndarray) -> tuple[int, int, int, int]:
    """Largest all-True axis-aligned rectangle ``(x, y, w, h)`` in a boolean grid
    (the histogram method, O(rows x cols))."""
    h, w = free.shape
    heights = np.zeros(w + 1, np.int64)
    best = (0, 0, 0, 0)
    best_area = 0
    for y in range(h):
        heights[:w] = np.where(free[y], heights[:w] + 1, 0)
        stack: list[int] = []
        for x in range(w + 1):
            hx = heights[x]
            start = x
            while stack and heights[stack[-1]] >= hx:
                top = stack.pop()
                height = heights[top]
                left = stack[-1] + 1 if stack else 0
                area = height * (x - left)
                if area > best_area:
                    best_area = area
                    best = (left, y - height + 1, x - left, int(height))
                start = left
            stack.append(x)
            _ = start
    return best


def _clear_rect(clear: np.ndarray, layer: Layer, cells: int = 96) -> list[float] | None:
    """Largest clear rectangle in document units, measured on a coarse grid."""
    h, w = clear.shape
    k = max(1, int(np.ceil(max(h, w) / cells)))
    hh, ww = -(-h // k), -(-w // k)
    padded = np.ones((hh * k, ww * k), bool)
    padded[:h, :w] = clear
    coarse = padded.reshape(hh, k, ww, k).all(axis=(1, 3))
    x, y, rw, rh = _largest_rect(coarse)
    if rw == 0 or rh == 0:
        return None
    d = layer.density
    ox, oy = layer.extent[:2]
    x0, y0 = x * k, y * k
    x1, y1 = min(w, (x + rw) * k), min(h, (y + rh) * k)
    return [_round(ox + x0 / d), _round(oy + y0 / d), _round((x1 - x0) / d), _round((y1 - y0) / d)]


def measure(layer: Layer, opaque_background: bool = False) -> dict[str, Any]:
    """Facts for one layer. With ``opaque_background`` (the composited canvas),
    "ink" means differing from the most common color rather than having alpha."""
    a = layer.numpy()
    h, w = a.shape[:2]
    alpha = a[..., 3]
    step = max(1, int(np.sqrt(h * w / 250_000)))
    sub = a[::step, ::step]
    sub_a = sub[..., 3]
    # Dominant colors: 4 bits per channel over mostly opaque pixels.
    solid = sub[sub_a > 0.5]
    dominant: list[dict] = []
    bg = None
    if solid.size:
        q = np.clip((solid[:, :3] * 15 + 0.5).astype(np.int32), 0, 15)
        keys = q[:, 0] * 256 + q[:, 1] * 16 + q[:, 2]
        counts = np.bincount(keys, minlength=4096)
        order = np.argsort(counts)[::-1][:5]
        total = counts.sum()
        for key in order:
            if counts[key] == 0 or counts[key] / total < 0.01:
                continue
            sel = keys == key
            dominant.append({"color": _hex(solid[sel, :3].mean(axis=0)), "share": _round(counts[key] / total, 3)})
        bg = solid[keys == order[0], :3].mean(axis=0)
    if opaque_background and bg is not None:
        ink = (np.abs(a[..., :3] - bg).max(axis=-1) > 0.06) & (alpha > 0.5)
    else:
        ink = alpha > INK_ALPHA
    coverage = float(ink.mean()) if not opaque_background else float(ink.mean())
    wsum = float(sub_a.sum())
    mean = (sub[..., :3] * sub_a[..., None]).reshape(-1, 3).sum(axis=0) / wsum if wsum > 0 else np.zeros(3)
    touches = []
    if ink.any():
        if ink[0].any():
            touches.append("top")
        if ink[-1].any():
            touches.append("bottom")
        if ink[:, 0].any():
            touches.append("left")
        if ink[:, -1].any():
            touches.append("right")
    out = {
        "coverage": _round(coverage, 4),
        "ink_box": _bbox_doc(ink, layer),
        "touches": touches,
        "mean_color": _hex(mean) if wsum > 0 else None,
        "dominant_colors": dominant,
        "clear_rect": _clear_rect(~ink, layer),
    }
    return out


def _facts_op(layer: Layer) -> dict | None:
    """Results of a registered ``facts`` op on the layer, if there is one."""
    spec = next((s for s in _native.ops() if s["name"] == "facts"), None)
    if spec is None:
        return None
    try:
        if spec["kind"] in ("filter", "material"):
            out = _native.call_op("facts", layer.copy())
        else:
            lp = next((p["name"] for p in spec["params"] if p["kind"] == "layer"), None)
            out = _native.call_op("facts", None, **({lp: layer} if lp else {}), _like=layer)
    except Exception:  # noqa: BLE001 - facts are best effort
        return None
    return out if isinstance(out, dict) else None


def layer_facts(layer: Layer, opaque_background: bool = False) -> dict[str, Any]:
    """Facts for one layer: the ``facts`` op when registered, else measured here.

    A named layer (``opaque_background`` false) is measured by its alpha even when it
    is fully opaque: everything on it is ink, there is no paper color to subtract."""
    f = _facts_op(layer)
    if f is not None and not opaque_background and f.get("background") is not None:
        f = None  # the op took the layer for an opaque canvas and subtracted its color
    if f is None:
        f = measure(layer, opaque_background)
    # Rounded coverage can be 0 for a few pixels of ink; an ink box means ink.
    f["empty"] = not f.get("coverage") and not f.get("ink_box")
    return f



#: Share of the canvas a layer must cover, touching all four edges, to count as a
#: deliberate full-bleed background (paper, a wall, a photo) rather than foreground.
FULL_BLEED = 0.97


def _full_bleed(f: dict) -> bool:
    return (f.get("coverage") or 0.0) >= FULL_BLEED and len(f.get("touches") or ()) == 4


def collect(canvas: Layer, layers: dict[str, Layer], doc_size: tuple[float, float], base: Layer | None = None,
            region: bool = False) -> dict[str, Any]:
    """Facts for the composited canvas and each named layer.

    Each named layer gets ``full_bleed``: True when it covers the whole canvas (a
    background such as paper), so ink at its edges is deliberate. When the base
    canvas (``base``, the canvas before named layers) is such a background, the
    canvas facts say ``full_bleed_background`` and their ``leaves_canvas`` and
    ``touches`` describe the foreground: the named layers that are not backgrounds."""
    out: dict[str, Any] = {"canvas": layer_facts(canvas, opaque_background=True), "layers": {}}
    out["canvas"]["size"] = [_round(doc_size[0]), _round(doc_size[1])]
    out["canvas"]["pixels"] = list(canvas.size)
    for name, layer in layers.items():
        f = layer_facts(layer)
        f["full_bleed"] = _full_bleed(f)
        out["layers"][name] = f
    if base is not None and not region:
        alpha = base.numpy()[..., 3]
        bleed = alpha.size > 0 and float((alpha > 0.5).mean()) >= FULL_BLEED
        if not bleed:
            bleed = any(f["full_bleed"] for f in out["layers"].values())
        out["canvas"]["full_bleed_background"] = bleed
        if bleed and layers:
            edges: list[str] = []
            for f in out["layers"].values():
                if not f["full_bleed"]:
                    edges += [e for e in f.get("touches") or () if e not in edges]
            out["canvas"]["touches"] = edges
            out["canvas"]["leaves_canvas"] = bool(edges)
    return out
