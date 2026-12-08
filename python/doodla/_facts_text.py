"""Text runs for a render's facts.

While a program renders with facts on, every ``text``, ``text_on_path`` and
``text_on_circle`` call on the canvas or a named layer is recorded: the text, the
layer, where its letters landed, and which pixels they cover. After compositing,
:func:`measure` reports each run's ink box, the color it came out, the color behind
it and their contrast ratio, and warns about text off the canvas, text that is hard
to read, and characters no loaded font has.
"""

from __future__ import annotations

import math
from typing import Any

import numpy as np

from . import _native

#: Contrast below which a run is reported as hard to read (WCAG large-text level).
LOW_CONTRAST = 3.0
#: Ink further than this (document units) past an edge counts as leaving the canvas.
EDGE_SLACK = 0.5

_LAYOUT_PARAMS: set[str] | None = None


def _layout_params() -> set[str]:
    global _LAYOUT_PARAMS
    if _LAYOUT_PARAMS is None:
        spec = next(s for s in _native.ops() if s["name"] == "text_layout")
        _LAYOUT_PARAMS = {p["name"] for p in spec["params"]}
    return _LAYOUT_PARAMS


def runs_of(canvas: Any) -> list | None:
    """The render's list of text runs when ``canvas`` is a surface of a render that
    measures facts, else None."""
    d = getattr(canvas, "__dict__", None)
    state = d.get("_state") if d else None
    return state.get("text_runs") if isinstance(state, dict) else None


def _short(s: str, n: int = 40) -> str:
    one = " ".join(s.split())
    return repr(one if len(one) <= n else one[: n - 1] + "…")


def _hex(rgb: Any) -> str:
    r, g, b = (int(round(float(np.clip(c, 0, 1)) * 255)) for c in rgb[:3])
    return f"#{r:02x}{g:02x}{b:02x}"


def _paint_hex(c: Any) -> str | None:
    if c is None:
        return None
    try:
        r, g, b, _a = _native.parse_color(c)
    except Exception:  # noqa: BLE001 - gradients and images have no single color
        return None
    return f"#{int(round(r)):02x}{int(round(g)):02x}{int(round(b)):02x}"


def note(canvas: Any, runs: list, s: str, kw: dict, options: dict, draw_mask: Any, box_args: tuple | None) -> None:
    """Records one text run (see the module doc). ``draw_mask(layer, kw, fill=,
    stroke=)`` draws the run's letters into a blank layer; ``box_args`` is
    ``(x, y, width, height)`` for block text, None for text on a path or circle."""
    from . import _ops

    allowed = _layout_params()
    style = {k: v for k, v in kw.items() if k in allowed and k not in ("text", "x", "y", "width", "height")}
    try:
        lay = _native.call_op("text_layout", None, text=s, **({"x": box_args[0], "y": box_args[1],
                                                                 "width": box_args[2], "height": box_args[3]}
                                                                if box_args else {}), **style)
    except Exception:  # noqa: BLE001 - measuring never breaks a render
        lay = None
    if lay is not None:
        missing = sorted({g["text"] for g in lay.get("glyphs", []) if g.get("missing") and g["text"].strip()})
        if missing:
            chars = ", ".join(repr(c) for c in missing)
            _ops.warn(f"text {_short(s)}: no loaded font has {chars}, so it draws as an empty box; register a font "
                      f"that has it (dd.register_font) or change the text")
    # A stroke set for shapes outlines later text too (as in p5); thick enough, it
    # bloats the letters.
    if "stroke" not in options and getattr(canvas, "_text_stroke", lambda: False)():
        size = float(kw.get("font_size") or 12.0)
        weight = float(canvas._paint_state().get("stroke_weight") or 0.0)
        if size > 0 and weight >= 0.05 * size:
            _ops.warn(f"text {_short(s)} is outlined by the canvas stroke (weight {weight:g} at size {size:g}), "
                      f"which thickens the letters; call no_stroke() before the text if it should not be "
                      f"outlined")
    key = canvas.__dict__.get("_key")
    if key is None or key == "(offscreen)":
        return  # an offscreen surface is not in the document until image() draws it
    m = tuple(float(v) for v in canvas.get_matrix())
    box = None
    if box_args is not None and lay is not None and lay.get("ink"):
        x, y, w, h = lay["ink"]
        corners = [(x, y), (x + w, y), (x, y + h), (x + w, y + h)]
        a, b, c, d, e, f = m
        pts = [(a * px + c * py + e, b * px + d * py + f) for px, py in corners]
        xs, ys = [p[0] for p in pts], [p[1] for p in pts]
        box = [min(xs), min(ys), max(xs) - min(xs), max(ys) - min(ys)]
    crop = origin = None
    try:
        layer = canvas._blank_mask_layer()
        draw_mask(layer, dict(kw), fill=(255, 255, 255, 255), stroke=None)
        alpha = layer.numpy()[..., 3]
        rows = np.flatnonzero(alpha.max(axis=1) > 0.02)
        if rows.size:
            cols = np.flatnonzero(alpha.max(axis=0) > 0.02)
            y0, y1, x0, x1 = rows[0], rows[-1] + 1, cols[0], cols[-1] + 1
            crop = np.ascontiguousarray(alpha[y0:y1, x0:x1])
            dens = layer.density
            ox, oy = layer.extent[:2]
            origin = (ox + x0 / dens, oy + y0 / dens)
            if box is None:
                box = [origin[0], origin[1], (x1 - x0) / dens, (y1 - y0) / dens]
    except Exception:  # noqa: BLE001 - measuring never breaks a render
        crop = None
    fill = options.get("fill", None)
    if fill is None:
        fill = canvas._paint_state().get("fill")
    runs.append({"text": s, "layer": key, "box": box, "mask": crop, "origin": origin,
                 "density": float(canvas.density), "fill": _paint_hex(fill)})


def _luminance(rgb: np.ndarray) -> float:
    c = np.clip(np.asarray(rgb, np.float64), 0, 1)
    lin = np.where(c <= 0.04045, c / 12.92, ((c + 0.055) / 1.055) ** 2.4)
    return float(0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2])


def contrast_ratio(a: Any, b: Any) -> float:
    """WCAG contrast ratio of two sRGB colors (0..1): 1 (none) to 21 (black on white)."""
    la, lb = _luminance(a), _luminance(b)
    hi, lo = max(la, lb), min(la, lb)
    return (hi + 0.05) / (lo + 0.05)


def _edges_off(box: list, doc: tuple) -> tuple[list[str], bool]:
    """The canvas edges ``box`` crosses, and whether it lies entirely outside."""
    x, y, w, h = box
    W, H = doc
    outside = x + w <= 0 or y + h <= 0 or x >= W or y >= H
    edges = []
    if x < -EDGE_SLACK:
        edges.append("left")
    if y < -EDGE_SLACK:
        edges.append("top")
    if x + w > W + EDGE_SLACK:
        edges.append("right")
    if y + h > H + EDGE_SLACK:
        edges.append("bottom")
    return edges, outside


def measure(runs: list, out: Any, doc: tuple, warnings: list, with_contrast: bool = True) -> list[dict]:
    """Facts for every recorded text run, measured on the composited picture ``out``,
    adding warnings for runs off the canvas or hard to read."""
    facts = []
    if not runs:
        return facts
    px = out.numpy() if with_contrast else None
    d = out.density
    gx, gy = out.extent[:2]
    for run in runs:
        s, box = run["text"], run["box"]
        f: dict[str, Any] = {"text": s, "layer": run["layer"],
                             "ink_box": [round(float(v), 2) for v in box] if box else None, "fill": run["fill"]}
        if not s.strip():
            continue
        if box is None:
            warnings.append(f"text {_short(s)} on '{run['layer']}' drew nothing on the canvas")
            facts.append(f)
            continue
        edges, outside = _edges_off(box, doc)
        if outside:
            warnings.append(f"text {_short(s)} on '{run['layer']}' is entirely off the canvas (ink box "
                            f"{[round(float(v), 1) for v in box]}, canvas {doc[0]:g} x {doc[1]:g})")
        elif edges:
            warnings.append(f"text {_short(s)} on '{run['layer']}' runs off the canvas at the {' and '.join(edges)} "
                            f"edge{'s' if len(edges) > 1 else ''}")
        f["off_canvas"] = edges if not outside else ["all"]
        mask = run["mask"]
        if px is not None and mask is not None:
            ox, oy = run["origin"]
            sx = int(round((ox - gx) * d))
            sy = int(round((oy - gy) * d))
            if abs(run["density"] - d) > 1e-9 * d:
                facts.append(f)
                continue
            mh, mw = mask.shape
            pad = max(2, int(math.ceil(0.2 * mh)))
            H, W = px.shape[:2]
            x0, y0 = max(0, sx - pad), max(0, sy - pad)
            x1, y1 = min(W, sx + mw + pad), min(H, sy + mh + pad)
            if x1 > x0 and y1 > y0:
                win = px[y0:y1, x0:x1, :3]
                cover = np.zeros((y1 - y0, x1 - x0), np.float32)
                # The mask in window coordinates.
                mx0, my0 = x0 - sx, y0 - sy
                cx0, cy0 = max(0, mx0), max(0, my0)
                cx1, cy1 = min(mw, mx0 + (x1 - x0)), min(mh, my0 + (y1 - y0))
                if cx1 > cx0 and cy1 > cy0:
                    cover[cy0 - my0:cy1 - my0, cx0 - mx0:cx1 - mx0] = mask[cy0:cy1, cx0:cx1]
                core = cover > 0.6
                # Keep clear of antialiased letter edges when sampling the background.
                near = cover > 0.01
                grow = near.copy()
                for _ in range(2):
                    g = grow.copy()
                    g[1:] |= grow[:-1]
                    g[:-1] |= grow[1:]
                    g[:, 1:] |= grow[:, :-1]
                    g[:, :-1] |= grow[:, 1:]
                    grow = g
                behind = ~grow
                if core.sum() >= 4 and behind.sum() >= 4:
                    ink = np.median(win[core], axis=0)
                    bg = np.median(win[behind], axis=0)
                    ratio = contrast_ratio(ink, bg)
                    f["color"] = _hex(ink)
                    f["background"] = _hex(bg)
                    f["contrast"] = round(ratio, 2)
                    if ratio < LOW_CONTRAST:
                        warnings.append(f"text {_short(s)} on '{run['layer']}' has low contrast against what is "
                                        f"behind it ({ratio:.1f}:1, {_hex(ink)} on {_hex(bg)}); 4.5:1 reads "
                                        f"easily")
        facts.append(f)
    return facts
