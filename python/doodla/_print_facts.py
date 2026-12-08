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
#: A jump in mean color (premultiplied RGBA, 0..1) between neighboring strips at or
#: past the trim larger than this (and than the change inside the trim) is where the
#: art stops.
SEGMENT_CHANGE = 0.1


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


def stops_at_trim(out: Layer, bleed_px: int) -> dict[str, list[tuple[int, int]]]:
    """Where the art stops at the trim instead of running into the bleed (paper
    showing, a box drawn to the trim, a picture placed on the trim only).

    Each edge is split into stretches about as long as the bleed is deep. Walking
    outward from just inside the trim to the edge of the bleed a few pixels at a
    time, a stretch stops where the color jumps by much more than it changes from one
    step to the next inside the trim, so a gradient or texture that carries on into
    the bleed does not count, whichever way it runs. Returns each such edge with its
    stopped stretches as ``(start, end)`` pixel ranges along it."""
    a = out.numpy(premultiplied=True)
    h, w = a.shape[:2]
    b = bleed_px
    k = max(1, b // 4)
    depth = b + 2 * k
    if b <= 0 or h <= 2 * depth or w <= 2 * depth:
        return {}
    # Each edge as rows from the outer edge of the bleed (row 0) inward past the trim.
    sides = {
        "top": a[:depth],
        "bottom": a[h - depth:][::-1],
        "left": a[:, :depth].transpose(1, 0, 2),
        "right": a[:, w - depth:][:, ::-1].transpose(1, 0, 2),
    }
    # Strips k rows deep: two just inside the trim, then outward to the bleed's edge.
    bounds = [(b + k, b + 2 * k), (b, b + k)]
    top = b
    while top > 0:
        bounds.append((max(0, top - k), top))
        top -= k
    stopped: dict[str, list[tuple[int, int]]] = {}
    for side, rows in sides.items():
        n = rows.shape[1]
        count = max(1, round((n - 2 * b) / b))
        cuts = np.linspace(b, n - b, count + 1).round().astype(int)
        ranges = []
        for c0, c1 in zip(cuts[:-1], cuts[1:]):
            means = [rows[r0:r1, c0:c1].reshape(-1, 4).mean(axis=0) for r0, r1 in bounds]
            local = float(np.abs(means[1] - means[0]).max())
            jump = max(float(np.abs(cur - prev).max()) for prev, cur in zip(means[1:], means[2:]))
            if jump > SEGMENT_CHANGE and jump > 2 * local + 0.02:
                if ranges and ranges[-1][1] == c0:
                    ranges[-1] = (ranges[-1][0], int(c1))
                else:
                    ranges.append((int(c0), int(c1)))
        if ranges:
            stopped[side] = ranges
    return stopped


def collect(prog: Any, facts: dict, density: float, bleed_px: int,
            stopped: dict[str, list[tuple[int, int]]] | None, warnings: list[str]) -> dict[str, Any]:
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
        edges = [side for side in ("top", "bottom", "left", "right") if side in stopped]
        res["stops_at_trim"] = edges
        if edges:
            warnings.append(f"the art stops at the trim on the {_edges(edges)} instead of running into the "
                            f"bleed, so the bleed repeats the edge pixels there; draw backgrounds and edge-to-edge "
                            f"art over p.bleed_box (p.background() already covers it)")
    return res


def fill_bleed(out: Layer, bleed_px: int, stopped: dict[str, list[tuple[int, int]]]) -> Layer:
    """The picture with the bleed beside each stopped stretch (see
    :func:`stops_at_trim`) replaced by the trim's edge pixels stretched outward, so
    the art runs on past the cut there. The rest of the bleed is left as drawn."""
    if not stopped:
        return out
    a = out.numpy(premultiplied=True)
    b = bleed_px
    h, w = a.shape[:2]
    ext = np.pad(a[b:h - b, b:w - b], ((b, b), (b, b), (0, 0)), mode="edge")
    band = np.zeros((h, w), bool)
    for side, ranges in stopped.items():
        for c0, c1 in ranges:
            # A stretch at either end of an edge takes the corner beside it too.
            c0 = 0 if c0 <= b else c0
            c1 = (w if side in ("top", "bottom") else h) if c1 >= (w if side in ("top", "bottom") else h) - b else c1
            if side == "top":
                band[:b, c0:c1] = True
            elif side == "bottom":
                band[h - b:, c0:c1] = True
            elif side == "left":
                band[c0:c1, :b] = True
            else:
                band[c0:c1, w - b:] = True
    filled = a.copy()
    filled[band] = ext[band]
    res = Layer.from_numpy(np.ascontiguousarray(filled, dtype=np.float32), density=out.density, premultiplied=True)
    _native.set_origin(res, *out.extent[:2])
    return res
