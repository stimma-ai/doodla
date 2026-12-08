"""Print checks for a render's facts: the trim, the bleed and the safe area.

A printed piece is cut along its trim. The cut can wander by a millimeter or two,
so anything meant to run off the edge is drawn past the trim into the bleed, and
text and key art stay inside the safe area, a margin inside the trim.

:func:`collect` reports the boxes and warns about text or named layers closer to
the trim than the safe margin and, on a bleed render, about art that stops at the
trim instead of running into the bleed. :func:`fill_bleed` fills any bleed the
program left empty by repeating the trim's edge pixels.
"""

from __future__ import annotations

from typing import Any

import numpy as np

from . import _native
from ._native import Layer

#: Ink this far (document units) past the safe line still counts as inside.
SAFE_SLACK = 0.5
#: Segments each edge is split into when comparing the trim's edge with the bleed's.
SEGMENTS = 24
#: A segment whose mean color (premultiplied RGBA, 0..1) changes more than this
#: between the trim edge and the bleed edge does not continue into the bleed.
SEGMENT_CHANGE = 0.1
#: Share of an edge's segments that must stop for the art to count as stopping there.
STOPS_SHARE = 0.25


def _length(v: float, prog: Any) -> str:
    """A margin for a message: in inches for a physical document, else in units."""
    if prog.physical:
        return f"{v / prog.inch:.3g} in"
    return f"{v:.3g} units"


def _short(s: str, n: int = 40) -> str:
    one = " ".join(s.split())
    return repr(one if len(one) <= n else one[: n - 1] + "…")


def _outside(box: list[float], safe: tuple[float, float, float, float]) -> list[str]:
    """Edges of the safe box that a document-unit box ``(x, y, w, h)`` crosses."""
    x, y, w, h = box
    sx, sy, sw, sh = safe
    edges = []
    if x < sx - SAFE_SLACK:
        edges.append("left")
    if y < sy - SAFE_SLACK:
        edges.append("top")
    if x + w > sx + sw + SAFE_SLACK:
        edges.append("right")
    if y + h > sy + sh + SAFE_SLACK:
        edges.append("bottom")
    return edges


def _edges(edges: list[str]) -> str:
    names = edges[0] if len(edges) == 1 else f"{', '.join(edges[:-1])} and {edges[-1]}"
    return f"{names} edge{'s' if len(edges) > 1 else ''}"


def stops_at_trim(out: Layer, bleed_px: int) -> list[str]:
    """Edges where the art stops at the trim: the strip at the outer edge of the bleed
    differs from the strip just inside the trim (paper showing, a box drawn to the
    trim, a picture placed on the trim only)."""
    a = out.numpy(premultiplied=True)
    h, w = a.shape[:2]
    b = bleed_px
    k = max(1, b // 4)
    stopped = []
    strips = {
        "top": (a[b:b + k, b:w - b], a[0:k, b:w - b], 1),
        "bottom": (a[h - b - k:h - b, b:w - b], a[h - k:h, b:w - b], 1),
        "left": (a[b:h - b, b:b + k], a[b:h - b, 0:k], 0),
        "right": (a[b:h - b, w - b - k:w - b], a[b:h - b, w - k:w], 0),
    }
    for side, (inner, outer, along) in strips.items():
        n = inner.shape[along]
        if n == 0:
            continue
        cuts = np.linspace(0, n, min(SEGMENTS, n) + 1).astype(int)
        changed = 0
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            sl = (slice(None), slice(c0, c1)) if along == 1 else (slice(c0, c1), slice(None))
            mi = inner[sl].reshape(-1, 4).mean(axis=0)
            mo = outer[sl].reshape(-1, 4).mean(axis=0)
            if float(np.abs(mi - mo).max()) > SEGMENT_CHANGE:
                changed += 1
        if changed >= STOPS_SHARE * (len(cuts) - 1):
            stopped.append(side)
    return stopped


def collect(prog: Any, facts: dict, density: float, bleed_px: int, stopped: list[str] | None,
            warnings: list[str]) -> dict[str, Any]:
    """The ``print`` section of the facts: ``trim``, ``safe`` and ``bleed`` boxes in
    document units, ``outside_safe`` (text and named layers closer to the trim than
    the safe margin) and, for a bleed render, ``stops_at_trim`` (from
    :func:`stops_at_trim`). Adds warnings for both."""
    w, h = prog.width, prog.height
    s = prog.safe
    safe = (s, s, w - 2 * s, h - 2 * s)
    b = bleed_px / density
    rnd = lambda v: [round(float(x), 2) for x in v]  # noqa: E731
    res: dict[str, Any] = {"trim": rnd((0, 0, w, h)), "safe": rnd(safe), "bleed": round(b, 3),
                           "bleed_box": rnd((-b, -b, w + 2 * b, h + 2 * b)), "outside_safe": []}
    margin = _length(s, prog)
    for run in facts.get("text") or []:
        box = run.get("ink_box")
        if not box or run.get("off_canvas"):
            continue  # already warned about as off the canvas
        edges = _outside(box, safe)
        if edges:
            res["outside_safe"].append({"text": run["text"], "layer": run["layer"], "ink_box": box, "edges": edges})
            warnings.append(f"text {_short(run['text'])} on '{run['layer']}' is closer than the safe margin "
                            f"({margin}) to the {_edges(edges)}, where the cut can clip it; keep text inside "
                            f"p.safe_box")
    for name, f in (facts.get("layers") or {}).items():
        box = f.get("ink_box")
        # A background, or art that runs off the edge on purpose, is not key art.
        if not box or f.get("full_bleed") or f.get("touches"):
            continue
        edges = _outside(box, safe)
        if edges:
            res["outside_safe"].append({"layer": name, "ink_box": box, "edges": edges})
            warnings.append(f"layer '{name}' is closer than the safe margin ({margin}) to the {_edges(edges)}; "
                            f"keep key art inside p.safe_box, or run it off the edge into the bleed")
    if stopped is not None:
        res["stops_at_trim"] = stopped
        if stopped:
            warnings.append(f"the art stops at the trim on the {_edges(stopped)} instead of running into the "
                            f"bleed, so the bleed repeats the edge pixels there; draw backgrounds and edge-to-edge "
                            f"art over p.bleed_box (p.background() already covers it)")
    return res


def fill_bleed(out: Layer, bleed_px: int, sides: list[str]) -> Layer:
    """The picture with the bleed on ``sides`` (where the art stops at the trim)
    replaced by the trim's edge pixels stretched outward, so the art runs on past the
    cut instead of stopping at it."""
    if not sides:
        return out
    a = out.numpy(premultiplied=True)
    b = bleed_px
    h, w = a.shape[:2]
    if h <= 2 * b or w <= 2 * b:
        return out
    ext = np.pad(a[b:h - b, b:w - b], ((b, b), (b, b), (0, 0)), mode="edge")
    band = np.zeros((h, w), bool)
    if "top" in sides:
        band[:b] = True
    if "bottom" in sides:
        band[h - b:] = True
    if "left" in sides:
        band[:, :b] = True
    if "right" in sides:
        band[:, w - b:] = True
    filled = a.copy()
    filled[band] = ext[band]
    res = Layer.from_numpy(np.ascontiguousarray(filled, dtype=np.float32), density=out.density, premultiplied=True)
    _native.set_origin(res, *out.extent[:2])
    return res
